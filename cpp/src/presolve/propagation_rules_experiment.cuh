/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// FIX_AND_PROPAGATE_EXPERIMENT: pair-based forms of the rules in
// mip_heuristics/fix_and_propagate/propagation_rules.cuh, for the experimental presolve helpers
// (bounds_update_helpers.cuh) and the probing harness's reference propagators. The block-per-fixing
// kernel does not use them. Not for production.

#include <mip_heuristics/fix_and_propagate/propagation_rules.cuh>
#include <mip_heuristics/utils.hpp>

#include <thrust/pair.h>

#include <limits>

namespace cuopt::mathematical_optimization::mip {

// Tightens bnd = (lower, upper) of x_j with the candidates of one row. old_bnd holds the bounds
// the row activities were computed from. Integer candidates are rounded with the integrality
// tolerance.
template <typename i_t, typename f_t, typename f_t2>
inline __device__ thrust::pair<f_t, f_t> tighten_with_row(
  const propagation_tolerances_t<f_t>& tolerances,
  f_t coeff,
  f_t2 min_act,
  f_t2 max_act,
  f_t cnst_lb,
  f_t cnst_ub,
  bool is_int,
  thrust::pair<f_t, f_t> bnd,
  thrust::pair<f_t, f_t> old_bnd)
{
  if (is_coeff_deduction_zero(coeff, tolerances)) { return bnd; }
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
  const bool keep_lb = within_candidate_cap(lb_cand, tolerances);
  const bool keep_ub = within_candidate_cap(ub_cand, tolerances);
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

// FIX_AND_PROPAGATE_EXPERIMENT
// Outcome of committing the tightest candidates of one variable.
template <typename f_t>
struct bound_commit_t {
  f_t lb;  // bounds to store; equal to the old ones where *_changed is false
  f_t ub;
  bool lb_changed;
  bool ub_changed;
  bool infeasible;  // the candidates cross by more than the absolute tolerance
};

// FIX_AND_PROPAGATE_EXPERIMENT
// Decides which of the candidate bounds bnd replace old_bnd. A tolerated crossing is reconciled
// without storing an inverted interval.
template <typename f_t>
inline __device__ bound_commit_t<f_t> commit_bounds(const propagation_tolerances_t<f_t>& tolerances,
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
  commit.lb_changed = abs(new_lb - old_lb) > tolerances.bound_update;
  commit.ub_changed = abs(new_ub - old_ub) > tolerances.bound_update;
  if (commit.lb_changed) { commit.lb = new_lb; }
  if (commit.ub_changed) { commit.ub = new_ub; }
  return commit;
}

}  // namespace cuopt::mathematical_optimization::mip
