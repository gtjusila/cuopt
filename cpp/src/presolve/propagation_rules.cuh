/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

#pragma once

// Numerical rules of linear bound propagation on the GPU, shared by bound_presolve_t,
// multi_probe_t and the block-per-fixing prober. They are the rules of the naive CPU
// propagator (mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh), which has the full
// derivation of the bound formulas.
//
// A row activity is stored as {x: sum of the finite terms, y: number of infinite terms}.

#include <mip_heuristics/utils.hpp>
#include <utilities/type_2.hpp>

#include <thrust/pair.h>

#include <limits>

namespace cuopt::mathematical_optimization::mip {

// Thresholds that do not come from the solver tolerances; the values are those of
// naive_propagation_tolerances().
template <typename f_t>
struct propagation_rules_t {
  // A coefficient with |a| < coefficient_zero is absent from its row.
  static constexpr f_t coefficient_zero = 1e-9;
  // A coefficient with |a| <= min_deduction_coefficient counts in the row activity but derives no
  // bound for its variable.
  static constexpr f_t min_deduction_coefficient = 1e-5;
  // A variable with upper - lower < fixed_width is fixed and gets no new bound.
  static constexpr f_t fixed_width = 1e-9;
  // A new bound is stored when it differs from the current one by more than bound_update.
  static constexpr f_t bound_update = 1e-5;
};

template <typename f_t>
inline __device__ bool is_in_activity(f_t coeff)
{
  return abs(coeff) >= propagation_rules_t<f_t>::coefficient_zero;
}

template <typename f_t>
inline __device__ bool can_deduce_bound(f_t coeff)
{
  return abs(coeff) > propagation_rules_t<f_t>::min_deduction_coefficient;
}

template <typename f_t>
inline __device__ bool is_fixed(f_t lb, f_t ub)
{
  return ub - lb < propagation_rules_t<f_t>::fixed_width;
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

// Tolerances the rules take from the solver.
template <typename f_t>
struct propagation_tolerances_view_t {
  f_t absolute;
  f_t relative;
  f_t integrality;
  // absolute / largest accepted candidate magnitude; a candidate bound b is kept when
  // |b| * candidate_bound_scale <= absolute.
  f_t candidate_bound_scale;
};

// Tightens bnd = (lower, upper) of x_j with the candidates of one row. old_bnd holds the bounds
// the row activities were computed from. Integer candidates are rounded with the integrality
// tolerance.
template <typename i_t, typename f_t, typename f_t2>
inline __device__ thrust::pair<f_t, f_t> tighten_with_row(
  const propagation_tolerances_view_t<f_t>& tolerances,
  f_t coeff,
  f_t2 min_act,
  f_t2 max_act,
  f_t cnst_lb,
  f_t cnst_ub,
  bool is_int,
  thrust::pair<f_t, f_t> bnd,
  thrust::pair<f_t, f_t> old_bnd)
{
  if (!can_deduce_bound(coeff)) { return bnd; }
  constexpr f_t inf = std::numeric_limits<f_t>::infinity();
  const f_t row_tolerance =
    get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, tolerances.absolute, tolerances.relative);
  // A side that every point of the domain satisfies cannot tighten any bound.
  const bool lower_side_active = !(min_activity_value(min_act) > cnst_lb - row_tolerance);
  const bool upper_side_active = !(max_activity_value(max_act) < cnst_ub + row_tolerance);
  const f_t old_lb             = thrust::get<0>(old_bnd);
  const f_t old_ub             = thrust::get<1>(old_bnd);

  f_t lb_cand = -inf;
  f_t ub_cand = inf;
  if (coeff > 0) {
    if (lower_side_active) {
      lb_cand = bound_candidate(false, cnst_lb, max_act, coeff, old_ub, -inf);
    }
    if (upper_side_active) {
      ub_cand = bound_candidate(true, cnst_ub, min_act, coeff, old_lb, inf);
    }
  } else {
    if (upper_side_active) {
      lb_cand = bound_candidate(true, cnst_ub, min_act, coeff, old_ub, -inf);
    }
    if (lower_side_active) {
      ub_cand = bound_candidate(false, cnst_lb, max_act, coeff, old_lb, inf);
    }
  }
  // A huge candidate is most likely cancellation noise from a row with a huge activity. The
  // comparison is also false for an infinite (absent) candidate.
  const bool keep_lb = abs(lb_cand) * tolerances.candidate_bound_scale <= tolerances.absolute;
  const bool keep_ub = abs(ub_cand) * tolerances.candidate_bound_scale <= tolerances.absolute;
  if (keep_lb) {
    if (is_int) { lb_cand = ceil(lb_cand - tolerances.integrality); }
    thrust::get<0>(bnd) = max(thrust::get<0>(bnd), lb_cand);
  }
  if (keep_ub) {
    if (is_int) { ub_cand = floor(ub_cand + tolerances.integrality); }
    thrust::get<1>(bnd) = min(thrust::get<1>(bnd), ub_cand);
  }
  return bnd;
}

// Outcome of committing the tightest candidates of one variable.
template <typename f_t>
struct bound_commit_t {
  f_t lb;  // bounds to store; equal to the old ones where *_changed is false
  f_t ub;
  bool lb_changed;
  bool ub_changed;
  bool infeasible;  // the candidates cross by more than the absolute tolerance
};

// Decides which of the candidate bounds bnd replace old_bnd. A tolerated crossing is reconciled
// without storing an inverted interval.
template <typename f_t>
inline __device__ bound_commit_t<f_t> commit_bounds(
  const propagation_tolerances_view_t<f_t>& tolerances,
  thrust::pair<f_t, f_t> bnd,
  thrust::pair<f_t, f_t> old_bnd)
{
  const f_t old_lb = thrust::get<0>(old_bnd);
  const f_t old_ub = thrust::get<1>(old_bnd);
  bound_commit_t<f_t> commit{old_lb, old_ub, false, false, false};
  if (thrust::get<0>(bnd) > thrust::get<1>(bnd) + tolerances.absolute) {
    commit.infeasible = true;
    return commit;
  }
  const f_t new_lb  = min(thrust::get<0>(bnd), old_ub);
  const f_t new_ub  = max(thrust::get<1>(bnd), new_lb);
  commit.lb_changed = abs(new_lb - old_lb) > propagation_rules_t<f_t>::bound_update;
  commit.ub_changed = abs(new_ub - old_ub) > propagation_rules_t<f_t>::bound_update;
  if (commit.lb_changed) { commit.lb = new_lb; }
  if (commit.ub_changed) { commit.ub = new_ub; }
  return commit;
}

}  // namespace cuopt::mathematical_optimization::mip
