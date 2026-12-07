/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Numerical rules of linear bound propagation on the GPU, used by the block-per-fixing
// propagator. They are the rules of the naive CPU propagator (fix_and_propagate_naive.cuh), which
// has the full derivation of the bound formulas.
//
// The thresholds are the fields of propagation_tolerances_t, normally filled by
// naive_propagation_tolerances(); min_continuous_reduction is not supported and must be 0.
//
// A row activity is stored as {x: sum of the finite terms, y: number of infinite terms}.

#include "fix_and_propagate_cpu_reference.cuh"

#include <mip_heuristics/utils.hpp>
#include <utilities/type_2.hpp>

#include <limits>

namespace cuopt::mathematical_optimization::mip {

template <typename f_t>
inline __device__ bool is_coeff_activity_zero(f_t coeff,
                                              const propagation_tolerances_t<f_t>& tolerances)
{
  return abs(coeff) < tolerances.coeff_activity_zero;
}

template <typename f_t>
inline __device__ bool is_coeff_deduction_zero(f_t coeff,
                                               const propagation_tolerances_t<f_t>& tolerances)
{
  return abs(coeff) <= tolerances.coeff_deduction_zero;
}

template <typename f_t>
inline __device__ bool is_var_fixed(f_t lb, f_t ub, const propagation_tolerances_t<f_t>& tolerances)
{
  return ub - lb < tolerances.zero;
}

template <typename f_t>
inline __device__ f_t min_act_of_var(f_t coeff, f_t var_lb, f_t var_ub)
{
  return (coeff < 0.) ? coeff * var_ub : coeff * var_lb;
}

template <typename f_t>
inline __device__ f_t max_act_of_var(f_t coeff, f_t var_lb, f_t var_ub)
{
  return (coeff < 0.) ? coeff * var_lb : coeff * var_ub;
}

template <typename f_t, typename f_t2>
inline __device__ void add_activity_term(f_t2& activity, f_t term)
{
  if (isinf(term)) {
    activity.y += 1;
  } else if (!isnan(term)) {
    activity.x += term;
  }
}

template <typename f_t2>
inline __host__ __device__ auto min_activity_value(const f_t2& activity) -> decltype(activity.x)
{
  using f_t = decltype(activity.x);
  return activity.y > 0 ? -std::numeric_limits<f_t>::infinity() : activity.x;
}

template <typename f_t2>
inline __host__ __device__ auto max_activity_value(const f_t2& activity) -> decltype(activity.x)
{
  using f_t = decltype(activity.x);
  return activity.y > 0 ? std::numeric_limits<f_t>::infinity() : activity.x;
}

// True when the row sides cross or no point of the domain satisfies a side, beyond row_tolerance.
template <typename f_t, typename f_t2>
inline __device__ bool is_row_infeasible(
  f_t2 min_act, f_t2 max_act, f_t cnst_lb, f_t cnst_ub, f_t row_tolerance)
{
  return cnst_lb > cnst_ub + row_tolerance ||
         min_activity_value(min_act) > cnst_ub + row_tolerance ||
         max_activity_value(max_act) < cnst_lb - row_tolerance;
}

// Bound of x_j implied by one side of a row: (beta - activity) / a_j + own_bound, where activity
// is the one paired with the row side beta (maximum with the lower side, minimum with the upper
// side) and own_bound is the bound of x_j that activity contains. Returns no_candidate when the
// side implies nothing:
// - beta is infinite, or another term of the activity is infinite;
// - exactly one term is infinite and it is not x_j's.
// A side violated within the row tolerance has no slack left, so x_j is pushed to own_bound.
template <typename f_t, typename f_t2>
inline __device__ f_t bound_candidate(
  bool is_upper_side, f_t beta, f_t2 activity, f_t coeff, f_t own_bound, f_t no_candidate)
{
  if (!isfinite(beta) || activity.y > 1) { return no_candidate; }
  if (activity.y == 1) { return isfinite(own_bound) ? no_candidate : (beta - activity.x) / coeff; }
  const f_t slack = beta - activity.x;
  if (is_upper_side ? slack <= 0 : slack >= 0) { return own_bound; }
  // Subtract the own term first: exact when it dominates the activity.
  return (beta - (activity.x - coeff * own_bound)) / coeff;
}

// False for a candidate whose magnitude exceeds max_candidate_bound (0 disables the cap). Such a
// candidate is most likely cancellation noise from a row with a huge activity. Also false for an
// absent (infinite) candidate when the cap is enabled.
template <typename f_t>
inline __device__ bool within_candidate_cap(f_t candidate,
                                            const propagation_tolerances_t<f_t>& tolerances)
{
  return tolerances.max_candidate_bound <= 0 || abs(candidate) <= tolerances.max_candidate_bound;
}

}  // namespace cuopt::mathematical_optimization::mip
