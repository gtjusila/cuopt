/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "fix_and_propagate_naive.cuh"

#include <cuopt/error.hpp>

#include <mip_heuristics/mip_constants.hpp>
#include <mip_heuristics/utils.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace cuopt::mathematical_optimization::mip {
namespace {

// Row activities alpha_min/max split into the sum of finite contributions and the
// number of infinite ones, so a residual never evaluates infinity - infinity.
template <typename i_t, typename f_t>
struct naive_activity_t {
  f_t minimum_finite{0};
  f_t maximum_finite{0};
  i_t minimum_infinite_count{0};
  i_t maximum_infinite_count{0};

  f_t minimum() const
  {
    return minimum_infinite_count > 0 ? -std::numeric_limits<f_t>::infinity() : minimum_finite;
  }
  f_t maximum() const
  {
    return maximum_infinite_count > 0 ? std::numeric_limits<f_t>::infinity() : maximum_finite;
  }
};

template <typename i_t, typename f_t>
naive_activity_t<i_t, f_t> compute_naive_activity(const propagation_problem_t<i_t, f_t>& problem,
                                                  const std::vector<f_t>& lower,
                                                  const std::vector<f_t>& upper,
                                                  i_t row,
                                                  f_t coefficient_zero,
                                                  propagation_result_t& result)
{
  std::vector<f_t> coefficients, minimum_bounds, maximum_bounds;
  naive_activity_t<i_t, f_t> activity;
  for (i_t k = problem.offsets[row]; k < problem.offsets[row + 1]; ++k) {
    ++result.activity_entries_scanned;
    const f_t coeff = problem.coefficients[k];
    // Never evaluate 0 * infinity; a coefficient below coefficient_zero is absent from the row.
    if (coeff == 0 || std::abs(coeff) < coefficient_zero) { continue; }
    const i_t idx  = problem.variables[k];
    const f_t low  = coeff > 0 ? lower[idx] : upper[idx];
    const f_t high = coeff > 0 ? upper[idx] : lower[idx];
    activity.minimum_infinite_count += !std::isfinite(low);
    activity.maximum_infinite_count += !std::isfinite(high);
    coefficients.push_back(coeff);
    minimum_bounds.push_back(std::isfinite(low) ? low : 0);
    maximum_bounds.push_back(std::isfinite(high) ? high : 0);
  }
  activity.minimum_finite =
    compensated_dot2(coefficients.data(), minimum_bounds.data(), coefficients.size());
  activity.maximum_finite =
    compensated_dot2(coefficients.data(), maximum_bounds.data(), coefficients.size());
  return activity;
}

// One term of equations (4a)/(4b): (beta - alpha) / a_j + own_bound, where alpha is the
// activity paired with the row side beta and own_bound (u_j for a lower bound, l_j for an
// upper bound) is the bound of x_j that alpha contains.
// If own_bound is the only infinite term, alpha's finite part already excludes it.
// No deduction when beta is infinite or another term of alpha is infinite.
// The row check accepts alpha_min > beta_upper and alpha_max < beta_lower within the row
// tolerance. Such a side has no slack left, so beta - alpha is taken as zero and x_j is pushed
// to own_bound instead of past it.
enum class row_side_t { lower, upper };

template <typename i_t, typename f_t>
std::optional<f_t> naive_candidate(row_side_t side,
                                   f_t beta_side,
                                   f_t activity_finite,
                                   i_t activity_infinite_count,
                                   f_t coeff,
                                   f_t own_bound)
{
  if (!std::isfinite(beta_side)) { return std::nullopt; }
  const bool own_infinite = !std::isfinite(own_bound);
  if (activity_infinite_count > static_cast<i_t>(own_infinite)) { return std::nullopt; }
  f_t slack = beta_side - activity_finite;
  if (activity_infinite_count == 0) {
    slack = side == row_side_t::upper ? std::max(slack, f_t{0}) : std::min(slack, f_t{0});
  }
  const f_t candidate = slack / coeff;
  return own_infinite ? candidate : candidate + own_bound;
}

}  // namespace

template <typename i_t, typename f_t>
naive_domain_propagator_t<i_t, f_t>::naive_domain_propagator_t(
  propagation_problem_t<i_t, f_t>& problem, propagation_tolerances_t<f_t> tolerances)
  : p_(&problem), tolerances_(tolerances)
{
  cuopt_expects(std::isfinite(tolerances.absolute) && tolerances.absolute >= 0 &&
                  std::isfinite(tolerances.relative) && tolerances.relative >= 0 &&
                  std::isfinite(tolerances.integrality) && tolerances.integrality >= 0 &&
                  std::isfinite(tolerances.bound_update) && tolerances.bound_update >= 0 &&
                  std::isfinite(tolerances.zero) && tolerances.zero >= 0 &&
                  std::isfinite(tolerances.coefficient_zero) && tolerances.coefficient_zero >= 0 &&
                  std::isfinite(tolerances.min_deduction_coefficient) &&
                  tolerances.min_deduction_coefficient >= 0 &&
                  tolerances.min_continuous_reduction >= 0 &&
                  tolerances.min_continuous_reduction <= 1,
                error_type_t::ValidationError,
                "Invalid propagation tolerance");
  for (i_t idx = 0; idx < p_->n_variables(); ++idx) {
    if (p_->types[idx] == var_t::INTEGER) {
      // Round the endpoint itself; max/min with the unrounded endpoint could
      // preserve a fractional integer bound within the rounding tolerance.
      p_->lower[idx] = std::ceil(p_->lower[idx] - tolerances.integrality);
      p_->upper[idx] = std::floor(p_->upper[idx] + tolerances.integrality);
    }
    if (p_->lower[idx] > p_->upper[idx] + tolerances.absolute) {
      infeasible_ = true;
      return;
    }
    // Lower and upper bounds are equal up to numerical tolerance; store a fixed domain.
    if (p_->lower[idx] > p_->upper[idx]) { p_->lower[idx] = p_->upper[idx]; }
  }
}

template <typename i_t, typename f_t>
propagation_result_t naive_domain_propagator_t<i_t, f_t>::propagate(int max_rounds)
{
  cuopt_expects(max_rounds >= -1,
                error_type_t::ValidationError,
                "Use -1 for unlimited rounds or a nonnegative round limit");
  const auto& tolerances = tolerances_;
  propagation_result_t result{propagation_status_t::converged};
  if (infeasible_) {
    result.status = propagation_status_t::infeasible;
    return result;
  }
  if (p_->n_constraints() == 0) { return result; }

  std::vector<naive_activity_t<i_t, f_t>> activities(p_->n_constraints());
  while (max_rounds < 0 || result.rounds < max_rounds) {
    ++result.rounds;
    result.bound_changes_per_round.push_back(0);
    // Jacobi rounds: every activity and deduction reads the bounds from the start of the round.
    const std::vector<f_t> lower_start = p_->lower;
    const std::vector<f_t> upper_start = p_->upper;

    for (i_t row = 0; row < p_->n_constraints(); ++row) {
      ++result.rows_processed;
      activities[row] = compute_naive_activity(
        *p_, lower_start, upper_start, row, tolerances.coefficient_zero, result);
      const f_t feasibility_tolerance = get_cstr_tolerance<i_t, f_t>(
        p_->row_lower[row], p_->row_upper[row], tolerances.absolute, tolerances.relative);
      if (p_->row_lower[row] > p_->row_upper[row] + feasibility_tolerance ||
          activities[row].minimum() > p_->row_upper[row] + feasibility_tolerance ||
          activities[row].maximum() < p_->row_lower[row] - feasibility_tolerance) {
        infeasible_   = true;
        result.status = propagation_status_t::infeasible;
        return result;
      }
    }

    // Tightest candidate over all rows, before the bound_update threshold.
    std::vector<f_t> new_lower = lower_start;
    std::vector<f_t> new_upper = upper_start;
    for (i_t row = 0; row < p_->n_constraints(); ++row) {
      const f_t feasibility_tolerance = get_cstr_tolerance<i_t, f_t>(
        p_->row_lower[row], p_->row_upper[row], tolerances.absolute, tolerances.relative);
      // A side that every point of the domain satisfies cannot tighten any bound.
      const auto& activity       = activities[row];
      const bool lower_redundant = activity.minimum() > p_->row_lower[row] - feasibility_tolerance;
      const bool upper_redundant = activity.maximum() < p_->row_upper[row] + feasibility_tolerance;
      if (lower_redundant && upper_redundant) { continue; }
      for (i_t k = p_->offsets[row]; k < p_->offsets[row + 1]; ++k) {
        const f_t coeff = p_->coefficients[k];
        if (coeff == 0 || std::abs(coeff) < tolerances.coefficient_zero) { continue; }
        // The term stays in the activity, but dividing by it would amplify rounding error.
        if (std::abs(coeff) <= tolerances.min_deduction_coefficient) { continue; }
        const i_t idx = p_->variables[k];
        const f_t l_j = lower_start[idx];
        const f_t u_j = upper_start[idx];
        // A variable without room is fixed.
        if (u_j - l_j <= 0 || u_j - l_j < tolerances.zero) { continue; }
        std::optional<f_t> lower_candidate, upper_candidate;
        if (coeff > 0) {
          // (4a) lower: (beta_lower - alpha_max) / a_j + u_j
          //      upper: (beta_upper - alpha_min) / a_j + l_j
          if (!lower_redundant) {
            lower_candidate = naive_candidate(row_side_t::lower,
                                              p_->row_lower[row],
                                              activity.maximum_finite,
                                              activity.maximum_infinite_count,
                                              coeff,
                                              u_j);
          }
          if (!upper_redundant) {
            upper_candidate = naive_candidate(row_side_t::upper,
                                              p_->row_upper[row],
                                              activity.minimum_finite,
                                              activity.minimum_infinite_count,
                                              coeff,
                                              l_j);
          }
        } else {
          // (4b) lower: (beta_upper - alpha_min) / a_j + u_j
          //      upper: (beta_lower - alpha_max) / a_j + l_j
          if (!upper_redundant) {
            lower_candidate = naive_candidate(row_side_t::upper,
                                              p_->row_upper[row],
                                              activity.minimum_finite,
                                              activity.minimum_infinite_count,
                                              coeff,
                                              u_j);
          }
          if (!lower_redundant) {
            upper_candidate = naive_candidate(row_side_t::lower,
                                              p_->row_lower[row],
                                              activity.maximum_finite,
                                              activity.maximum_infinite_count,
                                              coeff,
                                              l_j);
          }
        }

        const bool is_integer = p_->types[idx] == var_t::INTEGER;
        if (lower_candidate) {
          const f_t lower =
            is_integer ? std::ceil(*lower_candidate - tolerances.integrality) : *lower_candidate;
          new_lower[idx] = std::max(new_lower[idx], lower);
        }
        if (upper_candidate) {
          const f_t upper =
            is_integer ? std::floor(*upper_candidate + tolerances.integrality) : *upper_candidate;
          new_upper[idx] = std::min(new_upper[idx], upper);
        }
      }
    }

    for (i_t idx = 0; idx < p_->n_variables(); ++idx) {
      if (new_lower[idx] > new_upper[idx] + tolerances.absolute) {
        infeasible_   = true;
        result.status = propagation_status_t::infeasible;
        return result;
      }
      // Reconcile a tolerated crossing without storing an inverted interval.
      const f_t lower = std::min(new_lower[idx], upper_start[idx]);
      const f_t upper = std::max(new_upper[idx], lower);
      f_t threshold   = tolerances.bound_update;
      if (p_->types[idx] != var_t::INTEGER && tolerances.min_continuous_reduction > 0) {
        threshold = std::max(
          threshold, tolerances.min_continuous_reduction * (upper_start[idx] - lower_start[idx]));
      }
      if (std::abs(lower - lower_start[idx]) > threshold) {
        p_->lower[idx] = lower;
        ++result.bound_changes;
        ++result.bound_changes_per_round.back();
      }
      if (std::abs(upper - upper_start[idx]) > threshold) {
        p_->upper[idx] = upper;
        ++result.bound_changes;
        ++result.bound_changes_per_round.back();
      }
    }
    if (result.bound_changes_per_round.back() == 0) { return result; }
  }
  result.status = propagation_status_t::round_limit;
  return result;
}

template <typename i_t, typename f_t>
propagation_result_t propagate_domains_naive(propagation_problem_t<i_t, f_t>& p,
                                             int max_rounds,
                                             propagation_tolerances_t<f_t> tolerances)
{
  naive_domain_propagator_t<i_t, f_t> propagator(p, tolerances);
  return propagator.propagate(max_rounds);
}

template <typename i_t, typename f_t>
propagation_result_t propagate_domains_naive(propagation_problem_t<i_t, f_t>& p,
                                             int max_rounds,
                                             f_t tolerance)
{
  propagation_tolerances_t<f_t> tolerances{tolerance, f_t{0}, tolerance, tolerance};
  tolerances.coefficient_zero          = f_t{0};
  tolerances.min_deduction_coefficient = f_t{0};
  return propagate_domains_naive(p, max_rounds, tolerances);
}

#if MIP_INSTANTIATE_FLOAT
template class naive_domain_propagator_t<int, float>;
template propagation_result_t propagate_domains_naive<int, float>(
  propagation_problem_t<int, float>&, int, float);
template propagation_result_t propagate_domains_naive<int, float>(
  propagation_problem_t<int, float>&, int, propagation_tolerances_t<float>);
#endif

#if MIP_INSTANTIATE_DOUBLE
template class naive_domain_propagator_t<int, double>;
template propagation_result_t propagate_domains_naive<int, double>(
  propagation_problem_t<int, double>&, int, double);
template propagation_result_t propagate_domains_naive<int, double>(
  propagation_problem_t<int, double>&, int, propagation_tolerances_t<double>);
#endif

}  // namespace cuopt::mathematical_optimization::mip
