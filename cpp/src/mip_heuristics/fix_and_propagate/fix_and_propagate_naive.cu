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
// Implementation details of the naive propagator.
namespace cpu_naive_propagation::detail {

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
                                                  f_t coeff_activity_zero,
                                                  propagation_result_t& result)
{
  std::vector<f_t> coefficients, minimum_bounds, maximum_bounds;
  naive_activity_t<i_t, f_t> activity;
  for (i_t k = problem.offsets[row]; k < problem.offsets[row + 1]; ++k) {
    ++result.activity_entries_scanned;
    const f_t coeff = problem.coefficients[k];
    // Never evaluate 0 * infinity; a coefficient below coeff_activity_zero is absent from the row.
    if (coeff == 0 || std::abs(coeff) < coeff_activity_zero) { continue; }
    const i_t idx  = problem.variables[k];
    const f_t low  = coeff > 0 ? lower[idx] : upper[idx];
    const f_t high = coeff > 0 ? upper[idx] : lower[idx];
    // isfinite is false for +-infinity. An infinite bound is counted and enters the finite
    // sum as 0; a term with both bounds infinite adds nothing to either sum.
    const bool low_finite  = std::isfinite(low);
    const bool high_finite = std::isfinite(high);
    if (!low_finite && !high_finite) {
      ++activity.minimum_infinite_count;
      ++activity.maximum_infinite_count;
      continue;
    }
    coefficients.push_back(coeff);
    if (low_finite) {
      minimum_bounds.push_back(low);
    } else {
      ++activity.minimum_infinite_count;
      minimum_bounds.push_back(0);
    }
    if (high_finite) {
      maximum_bounds.push_back(high);
    } else {
      ++activity.maximum_infinite_count;
      maximum_bounds.push_back(0);
    }
  }
  activity.minimum_finite =
    compensated_dot2(coefficients.data(), minimum_bounds.data(), coefficients.size());
  activity.maximum_finite =
    compensated_dot2(coefficients.data(), maximum_bounds.data(), coefficients.size());
  return activity;
}

// For a row beta_lower <= sum_k a_k x_k <= beta_upper with bounds l_k <= x_k <= u_k, the
// activities are
//   alpha_min = sum_{a_k > 0} a_k l_k + sum_{a_k < 0} a_k u_k
//   alpha_max = sum_{a_k > 0} a_k u_k + sum_{a_k < 0} a_k l_k
// Removing x_j's own term from alpha and solving the row side for x_j gives
//   a_j > 0:  x_j >= (beta_lower - alpha_max) / a_j + u_j
//             x_j <= (beta_upper - alpha_min) / a_j + l_j
//   a_j < 0:  x_j >= (beta_upper - alpha_min) / a_j + u_j
//             x_j <= (beta_lower - alpha_max) / a_j + l_j
// This returns an equation of the form: (beta - alpha) / a_j + own_bound, where alpha is the
// activity paired with the row side beta (alpha_max with beta_lower, alpha_min with beta_upper) and
// own_bound (u_j for a lower bound, l_j for an upper bound) is the bound of x_j that alpha
// contains.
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
  // Several infinite terms: the residual of every variable is infinite, no candidate.
  if (activity_infinite_count > 1) { return std::nullopt; }
  // One infinite term: only the variable that owns it gets a candidate. activity_finite
  // already excludes its term, so beta - activity_finite is its residual slack.
  if (activity_infinite_count == 1) {
    if (std::isfinite(own_bound)) { return std::nullopt; }
    return (beta_side - activity_finite) / coeff;
  }
  // No infinite term: every variable gets a candidate. beta - activity_finite is the slack of
  // the whole row; a row the check accepted within tolerance has none left.
  const f_t slack = beta_side - activity_finite;
  if (side == row_side_t::upper ? slack <= 0 : slack >= 0) { return own_bound; }
  // Subtract the own term before solving for x_j: when it dominates the activity the subtraction
  // is exact, while slack / coeff + own_bound would lose the row side to rounding.
  return (beta_side - (activity_finite - coeff * own_bound)) / coeff;
}

// Throws a ValidationError unless every tolerance is finite and nonnegative,
// coeff_activity_zero <= coeff_deduction_zero,
// min_continuous_reduction lies in [0, 1] and max_candidate_bound is nonnegative (it may be
// infinite).
template <typename f_t>
inline void check_tolerances(const propagation_tolerances_t<f_t>& tolerances)
{
  const auto finite_nonnegative = [](f_t value) { return std::isfinite(value) && value >= 0; };
  cuopt_expects(
    finite_nonnegative(tolerances.absolute) && finite_nonnegative(tolerances.relative) &&
      finite_nonnegative(tolerances.integrality) && finite_nonnegative(tolerances.bound_update) &&
      finite_nonnegative(tolerances.zero) && finite_nonnegative(tolerances.coeff_activity_zero) &&
      finite_nonnegative(tolerances.coeff_deduction_zero) &&
      tolerances.coeff_activity_zero <= tolerances.coeff_deduction_zero &&
      tolerances.min_continuous_reduction >= 0 && tolerances.min_continuous_reduction <= 1 &&
      tolerances.max_candidate_bound >= 0,
    error_type_t::ValidationError,
    "Invalid propagation tolerance");
}

// True when the row sides cross, or no point of the domain satisfies a side, beyond the row
// feasibility tolerance (absolute + relative).
template <typename i_t, typename f_t>
bool is_row_infeasible(f_t row_lower,
                       f_t row_upper,
                       const naive_activity_t<i_t, f_t>& activity,
                       const propagation_tolerances_t<f_t>& tolerances)
{
  const f_t feasibility_tolerance =
    get_cstr_tolerance<i_t, f_t>(row_lower, row_upper, tolerances.absolute, tolerances.relative);
  return row_lower > row_upper + feasibility_tolerance ||
         activity.minimum() > row_upper + feasibility_tolerance ||
         activity.maximum() < row_lower - feasibility_tolerance;
}

// Sets lower_candidates/upper_candidates to the tightest candidate bound per variable over all
// rows, starting from lower/upper and before the bound_update threshold. Integer candidates are
// rounded with the integrality tolerance.
template <typename i_t, typename f_t>
void get_update_candidates(const propagation_problem_t<i_t, f_t>& p,
                           const std::vector<f_t>& lower,
                           const std::vector<f_t>& upper,
                           const std::vector<naive_activity_t<i_t, f_t>>& activities,
                           const propagation_tolerances_t<f_t>& tolerances,
                           std::vector<f_t>& lower_candidates,
                           std::vector<f_t>& upper_candidates)
{
  lower_candidates = lower;
  upper_candidates = upper;
  for (i_t row = 0; row < p.n_constraints(); ++row) {
    const f_t feasibility_tolerance = get_cstr_tolerance<i_t, f_t>(
      p.row_lower[row], p.row_upper[row], tolerances.absolute, tolerances.relative);
    // A side that every point of the domain satisfies cannot tighten any bound.
    const auto& activity       = activities[row];
    const bool lower_redundant = activity.minimum() > p.row_lower[row] - feasibility_tolerance;
    const bool upper_redundant = activity.maximum() < p.row_upper[row] + feasibility_tolerance;
    if (lower_redundant && upper_redundant) { continue; }
    for (i_t k = p.offsets[row]; k < p.offsets[row + 1]; ++k) {
      const f_t coeff = p.coefficients[k];
      if (coeff == 0 || std::abs(coeff) < tolerances.coeff_activity_zero) { continue; }
      // The term stays in the activity, but dividing by it would amplify rounding error.
      if (std::abs(coeff) <= tolerances.coeff_deduction_zero) { continue; }
      const i_t idx = p.variables[k];
      const f_t l_j = lower[idx];
      const f_t u_j = upper[idx];
      // A variable without room is fixed.
      if (u_j - l_j <= 0 || u_j - l_j < tolerances.zero) { continue; }
      std::optional<f_t> lower_candidate, upper_candidate;
      if (coeff > 0) {
        // x_j >= (beta_lower - alpha_max) / a_j + u_j
        // x_j <= (beta_upper - alpha_min) / a_j + l_j
        if (!lower_redundant) {
          lower_candidate = naive_candidate(row_side_t::lower,
                                            p.row_lower[row],
                                            activity.maximum_finite,
                                            activity.maximum_infinite_count,
                                            coeff,
                                            u_j);
        }
        if (!upper_redundant) {
          upper_candidate = naive_candidate(row_side_t::upper,
                                            p.row_upper[row],
                                            activity.minimum_finite,
                                            activity.minimum_infinite_count,
                                            coeff,
                                            l_j);
        }
      } else {
        // x_j >= (beta_upper - alpha_min) / a_j + u_j  (dividing by a_j < 0 flips the side)
        // x_j <= (beta_lower - alpha_max) / a_j + l_j
        if (!upper_redundant) {
          lower_candidate = naive_candidate(row_side_t::upper,
                                            p.row_upper[row],
                                            activity.minimum_finite,
                                            activity.minimum_infinite_count,
                                            coeff,
                                            u_j);
        }
        if (!lower_redundant) {
          upper_candidate = naive_candidate(row_side_t::lower,
                                            p.row_lower[row],
                                            activity.maximum_finite,
                                            activity.maximum_infinite_count,
                                            coeff,
                                            l_j);
        }
      }

      // A huge candidate is most likely cancellation noise from a row with a huge activity.
      if (tolerances.max_candidate_bound > 0) {
        if (lower_candidate && std::abs(*lower_candidate) > tolerances.max_candidate_bound) {
          lower_candidate.reset();
        }
        if (upper_candidate && std::abs(*upper_candidate) > tolerances.max_candidate_bound) {
          upper_candidate.reset();
        }
      }

      const bool is_integer = p.types[idx] == var_t::INTEGER;
      if (lower_candidate) {
        const f_t candidate =
          is_integer ? std::ceil(*lower_candidate - tolerances.integrality) : *lower_candidate;
        lower_candidates[idx] = std::max(lower_candidates[idx], candidate);
      }
      if (upper_candidate) {
        const f_t candidate =
          is_integer ? std::floor(*upper_candidate + tolerances.integrality) : *upper_candidate;
        upper_candidates[idx] = std::min(upper_candidates[idx], candidate);
      }
    }
  }
}

// Writes each candidate whose change from the round-start bound exceeds the update threshold
// (bound_update, or min_continuous_reduction of the domain width for a continuous variable if
// larger) into p, and counts it in result. Sets result.status to infeasible and stops,
// possibly after committing earlier variables, when a variable's candidates cross by more
// than the absolute tolerance.
template <typename i_t, typename f_t>
void commit_update_candidates(propagation_problem_t<i_t, f_t>& p,
                              const std::vector<f_t>& lower_start,
                              const std::vector<f_t>& upper_start,
                              const std::vector<f_t>& lower_candidates,
                              const std::vector<f_t>& upper_candidates,
                              const propagation_tolerances_t<f_t>& tolerances,
                              propagation_result_t& result)
{
  for (i_t idx = 0; idx < p.n_variables(); ++idx) {
    if (lower_candidates[idx] > upper_candidates[idx] + tolerances.absolute) {
      result.status = propagation_status_t::infeasible;
      return;
    }
    // Reconcile a tolerated crossing without storing an inverted interval.
    const f_t lower = std::min(lower_candidates[idx], upper_start[idx]);
    const f_t upper = std::max(upper_candidates[idx], lower);
    f_t threshold   = tolerances.bound_update;
    if (p.types[idx] != var_t::INTEGER && tolerances.min_continuous_reduction > 0) {
      threshold = std::max(
        threshold, tolerances.min_continuous_reduction * (upper_start[idx] - lower_start[idx]));
    }
    if (std::abs(lower - lower_start[idx]) > threshold) {
      p.lower[idx] = lower;
      ++result.bound_changes;
      ++result.bound_changes_per_round.back();
    }
    if (std::abs(upper - upper_start[idx]) > threshold) {
      p.upper[idx] = upper;
      ++result.bound_changes;
      ++result.bound_changes_per_round.back();
    }
  }
}

}  // namespace cpu_naive_propagation::detail

template <typename i_t, typename f_t>
naive_domain_propagator_t<i_t, f_t>::naive_domain_propagator_t(
  propagation_problem_t<i_t, f_t>& problem, propagation_tolerances_t<f_t> tolerances)
  : p_(&problem), tolerances_(tolerances)
{
  cpu_naive_propagation::detail::check_tolerances(tolerances);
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
  namespace detail = cpu_naive_propagation::detail;
  cuopt_expects(max_rounds >= -1,
                error_type_t::ValidationError,
                "Use -1 for unlimited rounds or a nonnegative round limit");
  propagation_result_t result{propagation_status_t::converged};
  if (infeasible_) {
    result.status = propagation_status_t::infeasible;
    return result;
  }
  if (p_->n_constraints() == 0) { return result; }

  std::vector<detail::naive_activity_t<i_t, f_t>> activities(p_->n_constraints());
  while (max_rounds < 0 || result.rounds < max_rounds) {
    ++result.rounds;
    result.bound_changes_per_round.push_back(0);
    // Jacobi rounds: every activity and deduction reads the bounds from the start of the round.
    const std::vector<f_t> lower_start = p_->lower;
    const std::vector<f_t> upper_start = p_->upper;

    for (i_t row = 0; row < p_->n_constraints(); ++row) {
      ++result.rows_processed;
      activities[row] = detail::compute_naive_activity(
        *p_, lower_start, upper_start, row, tolerances_.coeff_activity_zero, result);
      if (detail::is_row_infeasible(
            p_->row_lower[row], p_->row_upper[row], activities[row], tolerances_)) {
        infeasible_   = true;
        result.status = propagation_status_t::infeasible;
        return result;
      }
    }

    std::vector<f_t> lower_candidates, upper_candidates;
    detail::get_update_candidates(
      *p_, lower_start, upper_start, activities, tolerances_, lower_candidates, upper_candidates);

    detail::commit_update_candidates(
      *p_, lower_start, upper_start, lower_candidates, upper_candidates, tolerances_, result);
    if (result.status == propagation_status_t::infeasible) {
      infeasible_ = true;
      return result;
    }
    if (result.bound_changes_per_round.back() == 0) { return result; }
  }
  result.status = propagation_status_t::round_limit;
  return result;
}

#if MIP_INSTANTIATE_FLOAT
template class naive_domain_propagator_t<int, float>;
#endif

#if MIP_INSTANTIATE_DOUBLE
template class naive_domain_propagator_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::mip
