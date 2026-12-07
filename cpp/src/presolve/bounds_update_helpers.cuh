/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <thrust/pair.h>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/utils.cuh>
#include "bounds_update_data.cuh"
#include "propagation_rules_experiment.cuh"

#include <limits>

namespace cuopt::mathematical_optimization::mip {

// FIX_AND_PROPAGATE_EXPERIMENT: the numerical rules (activity terms, bound candidates, thresholds)
// are the naive propagator's, in fix_and_propagate/propagation_rules.cuh. Not for production.

// naive_propagation_tolerances() of the solver tolerances, with bound_presolve_t's candidate cap
// (absolute / candidate_bound_scale = semi_continuous_big_m). Built on the device, so every field
// is given explicitly.
template <typename i_t, typename f_t>
inline __device__ propagation_tolerances_t<f_t> rule_tolerances(
  const typename problem_t<i_t, f_t>::view_t& pb, f_t candidate_bound_scale)
{
  return {.absolute                 = pb.tolerances.absolute_tolerance,
          .relative                 = pb.tolerances.relative_tolerance,
          .integrality              = pb.tolerances.integrality_tolerance,
          .bound_update             = f_t{1e-5},
          .zero                     = f_t{1e-9},
          .min_continuous_reduction = f_t{0},
          .coeff_activity_zero      = f_t{1e-9},
          .coeff_deduction_zero     = f_t{1e-5},
          .max_candidate_bound      = pb.tolerances.absolute_tolerance / candidate_bound_scale};
}

// FIX_AND_PROPAGATE_EXPERIMENT: stop at an infeasible row.
// Raises the infeasible flag of upd when the row cannot be satisfied.
template <typename i_t, typename f_t, typename f_t2>
inline __device__ void flag_infeasible_row(typename problem_t<i_t, f_t>::view_t pb,
                                           typename bounds_update_data_t<i_t, f_t>::view_t upd,
                                           i_t cnst_idx,
                                           f_t2 min_act,
                                           f_t2 max_act)
{
  const f_t cnst_lb       = pb.constraint_lower_bounds[cnst_idx];
  const f_t cnst_ub       = pb.constraint_upper_bounds[cnst_idx];
  const f_t row_tolerance = get_cstr_tolerance<i_t, f_t>(
    cnst_lb, cnst_ub, pb.tolerances.absolute_tolerance, pb.tolerances.relative_tolerance);
  if (is_row_infeasible(min_act, max_act, cnst_lb, cnst_ub, row_tolerance)) {
    atomicExch(upd.infeasible, 1);
  }
}

// Activity calculation

template <typename i_t, typename f_t, i_t BDIM>
__global__ void calc_activity_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_0,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_1)
{
  using f_t2        = typename type_2<f_t>::type;
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t cnst_idx    = blockIdx.x;
  i_t cnst_offset = pb.offsets[cnst_idx];
  i_t cnst_degree = pb.offsets[cnst_idx + 1] - cnst_offset;
  f_t2 min_act_0{0, 0}, max_act_0{0, 0};
  f_t2 min_act_1{0, 0}, max_act_1{0, 0};
  bool changed_0 = upd_0.changed_constraints[cnst_idx] == 1;
  bool changed_1 = upd_1.changed_constraints[cnst_idx] == 1;
  if (!changed_0 && !changed_1) { return; }

  for (i_t i = threadIdx.x; i < cnst_degree; i += blockDim.x) {
    auto coeff   = pb.coefficients[cnst_offset + i];
    auto var_idx = pb.variables[cnst_offset + i];
    // FIX_AND_PROPAGATE_EXPERIMENT
    if (is_coeff_activity_zero(coeff, rule_tolerances<i_t, f_t>(pb, upd_0.candidate_bound_scale))) {
      continue;
    }
    if (changed_0) {
      auto var_lb_0 = upd_0.lb[var_idx];
      auto var_ub_0 = upd_0.ub[var_idx];
      add_activity_term(min_act_0, min_act_of_var(coeff, var_lb_0, var_ub_0));
      add_activity_term(max_act_0, max_act_of_var(coeff, var_lb_0, var_ub_0));
      atomicExch(&upd_0.changed_variables[var_idx], 1);
    }
    if (changed_1) {
      auto var_lb_1 = upd_1.lb[var_idx];
      auto var_ub_1 = upd_1.ub[var_idx];
      add_activity_term(min_act_1, min_act_of_var(coeff, var_lb_1, var_ub_1));
      add_activity_term(max_act_1, max_act_of_var(coeff, var_lb_1, var_ub_1));
      atomicExch(&upd_1.changed_variables[var_idx], 1);
    }
  }
  if (changed_0) {
    min_act_0.x = BlockReduce(temp_storage).Sum(min_act_0.x);
    __syncthreads();
    min_act_0.y = BlockReduce(temp_storage).Sum(min_act_0.y);
    __syncthreads();
    max_act_0.x = BlockReduce(temp_storage).Sum(max_act_0.x);
    __syncthreads();
    max_act_0.y = BlockReduce(temp_storage).Sum(max_act_0.y);
    __syncthreads();
  }
  if (changed_1) {
    min_act_1.x = BlockReduce(temp_storage).Sum(min_act_1.x);
    __syncthreads();
    min_act_1.y = BlockReduce(temp_storage).Sum(min_act_1.y);
    __syncthreads();
    max_act_1.x = BlockReduce(temp_storage).Sum(max_act_1.x);
    __syncthreads();
    max_act_1.y = BlockReduce(temp_storage).Sum(max_act_1.y);
  }

  if (threadIdx.x == 0) {
    if (changed_0) {
      upd_0.min_activity[cnst_idx] = min_act_0;
      upd_0.max_activity[cnst_idx] = max_act_0;
      flag_infeasible_row<i_t, f_t>(pb, upd_0, cnst_idx, min_act_0, max_act_0);
    }
    if (changed_1) {
      upd_1.min_activity[cnst_idx] = min_act_1;
      upd_1.max_activity[cnst_idx] = max_act_1;
      flag_infeasible_row<i_t, f_t>(pb, upd_1, cnst_idx, min_act_1, max_act_1);
    }
  }
}

template <typename i_t, typename f_t, i_t BDIM>
__global__ void calc_activity_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd)
{
  using f_t2        = typename type_2<f_t>::type;
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t cnst_idx    = blockIdx.x;
  i_t cnst_offset = pb.offsets[cnst_idx];
  i_t cnst_degree = pb.offsets[cnst_idx + 1] - cnst_offset;
  f_t2 min_act{0, 0}, max_act{0, 0};
  if (upd.changed_constraints[cnst_idx] == 0) { return; }

  for (i_t i = threadIdx.x; i < cnst_degree; i += blockDim.x) {
    auto coeff   = pb.coefficients[cnst_offset + i];
    auto var_idx = pb.variables[cnst_offset + i];
    // FIX_AND_PROPAGATE_EXPERIMENT
    if (is_coeff_activity_zero(coeff, rule_tolerances<i_t, f_t>(pb, upd.candidate_bound_scale))) {
      continue;
    }
    auto var_lb = upd.lb[var_idx];
    auto var_ub = upd.ub[var_idx];
    add_activity_term(min_act, min_act_of_var(coeff, var_lb, var_ub));
    add_activity_term(max_act, max_act_of_var(coeff, var_lb, var_ub));
    atomicExch(&upd.changed_variables[var_idx], 1);
  }
  min_act.x = BlockReduce(temp_storage).Sum(min_act.x);
  __syncthreads();
  min_act.y = BlockReduce(temp_storage).Sum(min_act.y);
  __syncthreads();
  max_act.x = BlockReduce(temp_storage).Sum(max_act.x);
  __syncthreads();
  max_act.y = BlockReduce(temp_storage).Sum(max_act.y);

  if (threadIdx.x == 0) {
    upd.min_activity[cnst_idx] = min_act;
    upd.max_activity[cnst_idx] = max_act;
    flag_infeasible_row<i_t, f_t>(pb, upd, cnst_idx, min_act, max_act);
  }
}

// Update bounds

template <typename i_t, typename f_t>
inline __device__ bool check_infeasibility(f_t min_a, f_t max_a, f_t cnst_lb, f_t cnst_ub, f_t eps)
{
  return (min_a > cnst_ub + eps) || (max_a < cnst_lb - eps);
}

template <typename i_t, typename f_t>
inline __device__ bool check_infeasibility(
  f_t min_a, f_t max_a, f_t cnst_lb, f_t cnst_ub, f_t abs_tol, f_t rel_tol)
{
  auto eps = get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, abs_tol, rel_tol);
  return (min_a > cnst_ub + eps) || (max_a < cnst_lb - eps);
}

template <typename i_t, typename f_t>
inline __device__ bool check_redundancy(
  f_t min_a, f_t max_a, f_t cnst_lb, f_t cnst_ub, f_t abs_tol, f_t rel_tol)
{
  auto eps = get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, abs_tol, rel_tol);
  return (min_a > cnst_lb + eps) && (max_a < cnst_ub - eps);
}

// FIX_AND_PROPAGATE_EXPERIMENT: candidates follow propagation_rules.cuh.
// Tightens bnd with the candidates of constraint cnst_idx for a variable with coefficient coeff.
template <typename i_t, typename f_t>
inline __device__ thrust::pair<f_t, f_t> update_bounds_per_cnst(
  typename problem_t<i_t, f_t>::view_t pb,
  f_t coeff,
  i_t cnst_idx,
  f_t cnst_lb,
  f_t cnst_ub,
  bool is_int,
  typename bounds_update_data_t<i_t, f_t>::view_t upd,
  thrust::pair<f_t, f_t> bnd,
  thrust::pair<f_t, f_t> old_bnd)
{
  return tighten_with_row<i_t, f_t>(rule_tolerances<i_t, f_t>(pb, upd.candidate_bound_scale),
                                    coeff,
                                    upd.min_activity[cnst_idx],
                                    upd.max_activity[cnst_idx],
                                    cnst_lb,
                                    cnst_ub,
                                    is_int,
                                    bnd,
                                    old_bnd);
}

// FIX_AND_PROPAGATE_EXPERIMENT: update threshold and crossing check follow propagation_rules.cuh.
// Stores the candidate bounds that pass the update threshold and returns whether one was stored.
// Candidates that cross raise the infeasible flag and store nothing.
template <typename i_t, typename f_t>
inline __device__ bool write_updated_bounds(typename problem_t<i_t, f_t>::view_t pb,
                                            i_t var_idx,
                                            typename bounds_update_data_t<i_t, f_t>::view_t upd,
                                            thrust::pair<f_t, f_t> bnd,
                                            thrust::pair<f_t, f_t> old_bnd)
{
  const auto commit =
    commit_bounds(rule_tolerances<i_t, f_t>(pb, upd.candidate_bound_scale), bnd, old_bnd);
  if (commit.infeasible) {
    atomicExch(upd.infeasible, 1);
    return false;
  }
  if (commit.lb_changed) { upd.lb[var_idx] = commit.lb; }
  if (commit.ub_changed) { upd.ub[var_idx] = commit.ub; }
  const bool changed = commit.lb_changed || commit.ub_changed;
  if (changed) { atomicAdd(upd.bounds_changed, 1); }
  return changed;
}

template <typename i_t, typename f_t, i_t BDIM>
__device__ void update_bounds(typename problem_t<i_t, f_t>::view_t pb,
                              i_t var_idx,
                              i_t var_offset,
                              i_t var_degree,
                              bool is_int,
                              typename bounds_update_data_t<i_t, f_t>::view_t upd_0,
                              thrust::pair<f_t, f_t> old_bnd_0,
                              typename bounds_update_data_t<i_t, f_t>::view_t upd_1,
                              thrust::pair<f_t, f_t> old_bnd_1)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  auto bnd_0        = old_bnd_0;
  auto bnd_1        = old_bnd_1;
  i_t var_changed_0 = upd_0.changed_variables[var_idx];
  i_t var_changed_1 = upd_1.changed_variables[var_idx];
  if (!var_changed_0 && !var_changed_1) { return; }
  __syncthreads();
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    auto a        = pb.reverse_coefficients[var_offset + i];
    auto cnst_ub  = pb.constraint_upper_bounds[cnst_idx];
    auto cnst_lb  = pb.constraint_lower_bounds[cnst_idx];
    if (var_changed_0) {
      bool cstr_changed_0 = upd_0.changed_constraints[cnst_idx] == 1;
      if (cstr_changed_0) {
        bnd_0 = update_bounds_per_cnst(
          pb, a, cnst_idx, cnst_lb, cnst_ub, is_int, upd_0, bnd_0, old_bnd_0);
      }
    }
    if (var_changed_1) {
      bool cstr_changed_1 = upd_1.changed_constraints[cnst_idx] == 1;
      if (cstr_changed_1) {
        bnd_1 = update_bounds_per_cnst(
          pb, a, cnst_idx, cnst_lb, cnst_ub, is_int, upd_1, bnd_1, old_bnd_1);
      }
    }
  }
  __syncthreads();
  if (var_changed_0) {
    thrust::get<0>(bnd_0) =
      BlockReduce(temp_storage).Reduce(thrust::get<0>(bnd_0), cuda::maximum());
    __syncthreads();
    thrust::get<1>(bnd_0) =
      BlockReduce(temp_storage).Reduce(thrust::get<1>(bnd_0), cuda::minimum());
    __syncthreads();
  }
  if (var_changed_1) {
    thrust::get<0>(bnd_1) =
      BlockReduce(temp_storage).Reduce(thrust::get<0>(bnd_1), cuda::maximum());
    __syncthreads();
    thrust::get<1>(bnd_1) =
      BlockReduce(temp_storage).Reduce(thrust::get<1>(bnd_1), cuda::minimum());
  }
  __shared__ bool changed_0, changed_1;
  if (threadIdx.x == 0) {
    changed_0 = var_changed_0 && write_updated_bounds(pb, var_idx, upd_0, bnd_0, old_bnd_0);
    changed_1 = var_changed_1 && write_updated_bounds(pb, var_idx, upd_1, bnd_1, old_bnd_1);
  }
  __syncthreads();
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    if (changed_0) { atomicExch(&upd_0.next_changed_constraints[cnst_idx], 1); }
    if (changed_1) { atomicExch(&upd_1.next_changed_constraints[cnst_idx], 1); }
  }
}

template <typename i_t, typename f_t, i_t BDIM>
__device__ void update_bounds(typename problem_t<i_t, f_t>::view_t pb,
                              i_t var_idx,
                              i_t var_offset,
                              i_t var_degree,
                              bool is_int,
                              typename bounds_update_data_t<i_t, f_t>::view_t upd,
                              thrust::pair<f_t, f_t> old_bnd)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t var_changed = upd.changed_variables[var_idx];
  if (!var_changed) { return; }

  auto bnd = old_bnd;
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    bool changed  = upd.changed_constraints[cnst_idx] == 1;
    if (!changed) { continue; }
    auto a       = pb.reverse_coefficients[var_offset + i];
    auto cnst_ub = pb.constraint_upper_bounds[cnst_idx];
    auto cnst_lb = pb.constraint_lower_bounds[cnst_idx];
    bnd = update_bounds_per_cnst(pb, a, cnst_idx, cnst_lb, cnst_ub, is_int, upd, bnd, old_bnd);
  }

  thrust::get<0>(bnd) = BlockReduce(temp_storage).Reduce(thrust::get<0>(bnd), cuda::maximum());
  __syncthreads();
  thrust::get<1>(bnd) = BlockReduce(temp_storage).Reduce(thrust::get<1>(bnd), cuda::minimum());
  __shared__ bool changed;
  if (threadIdx.x == 0) { changed = write_updated_bounds(pb, var_idx, upd, bnd, old_bnd); }
  __syncthreads();
  for (i_t i = threadIdx.x; i < var_degree; i += blockDim.x) {
    auto cnst_idx = pb.reverse_constraints[var_offset + i];
    if (changed) { atomicExch(&upd.next_changed_constraints[cnst_idx], 1); }
  }
}

template <typename i_t, typename f_t, i_t BDIM>
__global__ void update_bounds_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t var_idx    = blockIdx.x;
  i_t var_offset = pb.reverse_offsets[var_idx];
  i_t var_degree = pb.reverse_offsets[var_idx + 1] - var_offset;
  bool is_int    = (pb.variable_types[var_idx] == var_t::INTEGER);

  auto old_bnd = thrust::make_pair(upd.lb[var_idx], upd.ub[var_idx]);

  // FIX_AND_PROPAGATE_EXPERIMENT: a fixed variable (width below 1e-9) gets no new bound
  auto skip = is_var_fixed(thrust::get<0>(old_bnd),
                           thrust::get<1>(old_bnd),
                           rule_tolerances<i_t, f_t>(pb, upd.candidate_bound_scale));
  if (skip) {
    return;
  } else {
    update_bounds<i_t, f_t, BDIM>(pb, var_idx, var_offset, var_degree, is_int, upd, old_bnd);
  }
}

template <typename i_t, typename f_t, i_t BDIM>
__global__ void update_bounds_kernel(typename problem_t<i_t, f_t>::view_t pb,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_0,
                                     typename bounds_update_data_t<i_t, f_t>::view_t upd_1)
{
  using BlockReduce = cub::BlockReduce<f_t, BDIM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  i_t var_idx    = blockIdx.x;
  i_t var_offset = pb.reverse_offsets[var_idx];
  i_t var_degree = pb.reverse_offsets[var_idx + 1] - var_offset;
  bool is_int    = (pb.variable_types[var_idx] == var_t::INTEGER);

  auto old_bnd_0 = thrust::make_pair(upd_0.lb[var_idx], upd_0.ub[var_idx]);
  auto old_bnd_1 = thrust::make_pair(upd_1.lb[var_idx], upd_1.ub[var_idx]);

  // FIX_AND_PROPAGATE_EXPERIMENT: a fixed variable (width below 1e-9) gets no new bound
  auto skip_0 = is_var_fixed(thrust::get<0>(old_bnd_0),
                             thrust::get<1>(old_bnd_0),
                             rule_tolerances<i_t, f_t>(pb, upd_0.candidate_bound_scale));
  auto skip_1 = is_var_fixed(thrust::get<0>(old_bnd_1),
                             thrust::get<1>(old_bnd_1),
                             rule_tolerances<i_t, f_t>(pb, upd_1.candidate_bound_scale));
  if (skip_0 && skip_1) {
    return;
  } else if (skip_0) {
    update_bounds<i_t, f_t, BDIM>(pb, var_idx, var_offset, var_degree, is_int, upd_1, old_bnd_1);
  } else if (skip_1) {
    update_bounds<i_t, f_t, BDIM>(pb, var_idx, var_offset, var_degree, is_int, upd_0, old_bnd_0);
  } else {
    update_bounds<i_t, f_t, BDIM>(
      pb, var_idx, var_offset, var_degree, is_int, upd_0, old_bnd_0, upd_1, old_bnd_1);
  }
}

}  // namespace cuopt::mathematical_optimization::mip
