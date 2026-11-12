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
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::mip {
namespace {

// Paper notation: alpha_min/max when excluded == -1, otherwise residual
// activities alpha_min/max_j. Deliberately rescan the row for every variable.
template <typename i_t, typename f_t>
std::pair<f_t, f_t> recompute_naive_activities(const propagation_problem_t<i_t, f_t>& p,
                                               i_t row,
                                               i_t excluded,
                                               propagation_result_t& result)
{
  std::vector<f_t> coefficients, minimum_bounds, maximum_bounds;
  bool minimum_infinite = false, maximum_infinite = false;
  for (i_t k = p.offsets[row]; k < p.offsets[row + 1]; ++k) {
    ++result.activity_entries_scanned;
    const f_t a = p.coefficients[k];
    if (k == excluded || a == 0) { continue; }  // Never evaluate 0 * infinity.
    const i_t v    = p.variables[k];
    const f_t low  = a > 0 ? p.lower[v] : p.upper[v];
    const f_t high = a > 0 ? p.upper[v] : p.lower[v];
    minimum_infinite |= !std::isfinite(low);
    maximum_infinite |= !std::isfinite(high);
    coefficients.push_back(a);
    minimum_bounds.push_back(std::isfinite(low) ? low : 0);
    maximum_bounds.push_back(std::isfinite(high) ? high : 0);
  }
  // Numerical safeguards: sum finite products with the existing compensated dot
  // routine; handle infinite contributions separately, without infinity-infinity.
  const f_t inf = std::numeric_limits<f_t>::infinity();
  const f_t minimum =
    minimum_infinite
      ? -inf
      : compensated_dot2(coefficients.data(), minimum_bounds.data(), coefficients.size());
  const f_t maximum =
    maximum_infinite
      ? inf
      : compensated_dot2(coefficients.data(), maximum_bounds.data(), coefficients.size());
  return {minimum, maximum};
}

}  // namespace

template <typename i_t, typename f_t>
propagation_result_t propagate_domains_naive(propagation_problem_t<i_t, f_t>& p,
                                             int max_rounds,
                                             propagation_tolerances_t<f_t> tolerances)
{
  cuopt_expects(max_rounds >= -1,
                error_type_t::ValidationError,
                "Use -1 for unlimited rounds or a nonnegative round limit");
  cuopt_expects(std::isfinite(tolerances.absolute) && tolerances.absolute >= 0 &&
                  std::isfinite(tolerances.relative) && tolerances.relative >= 0 &&
                  std::isfinite(tolerances.integrality) && tolerances.integrality >= 0 &&
                  std::isfinite(tolerances.bound_update) && tolerances.bound_update >= 0,
                error_type_t::ValidationError,
                "Invalid propagation tolerance");
  propagation_result_t result{propagation_status_t::converged};
  for (std::size_t v = 0; v < p.lower.size(); ++v) {
    if (p.types[v] == var_t::INTEGER) {
      // Round the endpoint itself; max/min with the unrounded endpoint could
      // preserve a fractional integer bound within the rounding tolerance.
      p.lower[v] = std::ceil(p.lower[v] - tolerances.integrality);
      p.upper[v] = std::floor(p.upper[v] + tolerances.integrality);
    }
    if (p.lower[v] > p.upper[v] + tolerances.absolute) {
      result.status = propagation_status_t::infeasible;
      return result;
    }
    if (p.lower[v] > p.upper[v]) { p.lower[v] = p.upper[v]; }
  }
  if (p.row_lower.empty()) { return result; }

  while (max_rounds < 0 || result.rounds < max_rounds) {
    ++result.rounds;
    result.bound_changes_per_round.push_back(0);
    for (i_t row = 0; row < static_cast<i_t>(p.row_lower.size()); ++row) {
      ++result.rows_processed;
      const auto [minimum, maximum]   = recompute_naive_activities(p, row, i_t{-1}, result);
      const f_t feasibility_tolerance = get_cstr_tolerance<i_t, f_t>(
        p.row_lower[row], p.row_upper[row], tolerances.absolute, tolerances.relative);
      if (p.row_lower[row] > p.row_upper[row] + feasibility_tolerance ||
          minimum > p.row_upper[row] + feasibility_tolerance ||
          maximum < p.row_lower[row] - feasibility_tolerance) {
        result.status = propagation_status_t::infeasible;
        return result;
      }
      for (i_t k = p.offsets[row]; k < p.offsets[row + 1]; ++k) {
        const f_t a = p.coefficients[k];
        if (a == 0) { continue; }
        const i_t v                             = p.variables[k];
        const auto [residual_min, residual_max] = recompute_naive_activities(p, row, k, result);
        f_t lower = p.lower[v], upper = p.upper[v];

        // beta_lower <= a*x + residual <= beta_upper.
        // Isolate x using the opposite residual extreme; division by a negative
        // coefficient reverses the inequality. These are the propagation formulas.
        if (std::isfinite(p.row_lower[row]) && std::isfinite(residual_max)) {
          f_t candidate = (p.row_lower[row] - residual_max) / a;
          if (p.types[v] == var_t::INTEGER) {
            candidate = a > 0 ? std::ceil(candidate - tolerances.integrality)
                              : std::floor(candidate + tolerances.integrality);
          }
          if (a > 0) {
            lower = std::max(lower, candidate);
          } else {
            upper = std::min(upper, candidate);
          }
        }
        if (std::isfinite(p.row_upper[row]) && std::isfinite(residual_min)) {
          f_t candidate = (p.row_upper[row] - residual_min) / a;
          if (p.types[v] == var_t::INTEGER) {
            candidate = a > 0 ? std::floor(candidate + tolerances.integrality)
                              : std::ceil(candidate - tolerances.integrality);
          }
          if (a > 0) {
            upper = std::min(upper, candidate);
          } else {
            lower = std::max(lower, candidate);
          }
        }
        if (lower > upper + tolerances.absolute) {
          result.status = propagation_status_t::infeasible;
          return result;
        }
        // Reconcile a tolerated crossing without storing an inverted interval.
        lower = std::min(lower, p.upper[v]);
        upper = std::max(upper, lower);
        if (std::abs(lower - p.lower[v]) > tolerances.bound_update) {
          p.lower[v] = lower;
          ++result.bound_changes;
          ++result.bound_changes_per_round.back();
        }
        if (std::abs(upper - p.upper[v]) > tolerances.bound_update) {
          p.upper[v] = upper;
          ++result.bound_changes;
          ++result.bound_changes_per_round.back();
        }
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
                                             f_t tolerance)
{
  return propagate_domains_naive(
    p, max_rounds, propagation_tolerances_t<f_t>{tolerance, f_t{0}, tolerance, tolerance});
}

#if MIP_INSTANTIATE_FLOAT
template propagation_result_t propagate_domains_naive<int, float>(
  propagation_problem_t<int, float>&, int, float);
template propagation_result_t propagate_domains_naive<int, float>(
  propagation_problem_t<int, float>&, int, propagation_tolerances_t<float>);
#endif

#if MIP_INSTANTIATE_DOUBLE
template propagation_result_t propagate_domains_naive<int, double>(
  propagation_problem_t<int, double>&, int, double);
template propagation_result_t propagate_domains_naive<int, double>(
  propagation_problem_t<int, double>&, int, propagation_tolerances_t<double>);
#endif

}  // namespace cuopt::mathematical_optimization::mip
