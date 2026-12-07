/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "block_per_fixing_propagation.cuh"
#include "fix_and_propagate_naive.cuh"

#include <cuopt/error.hpp>

#include <mip_heuristics/mip_constants.hpp>
#include <mip_heuristics/utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <cub/util_ptx.cuh>
#include <cub/warp/warp_reduce.cuh>

#include <thrust/fill.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuopt::mathematical_optimization::mip {
namespace block_per_fixing_detail {

constexpr int warp_size = 32;
constexpr int max_warps = 32;

// Fixing i owns [i * n, (i + 1) * n) of each array.
template <typename i_t, typename f_t>
struct scratch_t {
  using bool_t = i_t;  // a flag, stored as i_t for atomicExch
  bool_t* row_affected;
  i_t* var_state;
  i_t* changed_rows_list;
  i_t* candidate_vars_list;
  i_t* changed_vars_list;
  f_t* next_round_lb;
  f_t* next_round_ub;
};

template <typename i_t, typename f_t>
struct block_view_t {
  using bool_t = i_t;
  f_t* lb;
  f_t* ub;
  f_t* min_activity_finite_sum;
  i_t* min_activity_infinite_count;
  f_t* max_activity_finite_sum;
  i_t* max_activity_infinite_count;
  bool_t* row_affected;
  i_t* var_state;          // a var_state_t
  i_t* changed_rows_list;  // short rows from the front, long rows from the back
  i_t* candidate_vars_list;
  i_t* changed_vars_list;
  f_t* next_round_lb;
  f_t* next_round_ub;
};

template <typename i_t>
struct block_state_t {
  using bool_t = i_t;
  i_t n_changed;
  i_t n_short_rows;
  i_t n_long_rows;
  i_t n_candidates;
  bool_t infeasible;
};

enum var_state_t : int {
  no_candidate       = 0,
  has_candidate      = 1,
  ub_became_finite   = 2,
  lb_became_finite   = 3,
  both_became_finite = 4,
};

inline __device__ void atomic_min(double* address, double value)
{
  auto* bits                  = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old_bits = *bits;
  while (value < __longlong_as_double(old_bits)) {
    const unsigned long long seen = atomicCAS(bits, old_bits, __double_as_longlong(value));
    if (seen == old_bits) { return; }
    old_bits = seen;
  }
}

inline __device__ void atomic_min(float* address, float value)
{
  auto* bits            = reinterpret_cast<unsigned int*>(address);
  unsigned int old_bits = *bits;
  while (value < __uint_as_float(old_bits)) {
    const unsigned int seen = atomicCAS(bits, old_bits, __float_as_uint(value));
    if (seen == old_bits) { return; }
    old_bits = seen;
  }
}

inline __device__ void atomic_max(double* address, double value)
{
  auto* bits                  = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old_bits = *bits;
  while (value > __longlong_as_double(old_bits)) {
    const unsigned long long seen = atomicCAS(bits, old_bits, __double_as_longlong(value));
    if (seen == old_bits) { return; }
    old_bits = seen;
  }
}

inline __device__ void atomic_max(float* address, float value)
{
  auto* bits            = reinterpret_cast<unsigned int*>(address);
  unsigned int old_bits = *bits;
  while (value > __uint_as_float(old_bits)) {
    const unsigned int seen = atomicCAS(bits, old_bits, __float_as_uint(value));
    if (seen == old_bits) { return; }
    old_bits = seen;
  }
}

template <typename f_t>
struct activity_sums_t {
  f_t min;
  f_t max;
};

// Every lane of the warp must call it.
template <typename f_t>
__device__ activity_sums_t<f_t> warp_compute_two_sided_activity(f_t min_part,
                                                                f_t max_part,
                                                                int valid_lanes = warp_size)
{
  using warp_reduce_t = cub::WarpReduce<f_t, warp_size>;
  __shared__ typename warp_reduce_t::TempStorage temp_storage[max_warps];
  constexpr unsigned full_mask = 0xffffffffu;
  auto& storage                = temp_storage[threadIdx.x / warp_size];
  // A full-warp reduction does not use the storage, so the two sums need no barrier between them.
  f_t min_sum = warp_reduce_t(storage).Sum(min_part, valid_lanes);
  min_sum     = cub::ShuffleIndex<warp_size>(min_sum, 0, full_mask);
  f_t max_sum = warp_reduce_t(storage).Sum(max_part, valid_lanes);
  max_sum     = cub::ShuffleIndex<warp_size>(max_sum, 0, full_mask);
  return {min_sum, max_sum};
}

template <typename f_t>
__device__ f_t warp_compute_one_sided_activity(f_t part)
{
  using warp_reduce_t = cub::WarpReduce<f_t, warp_size>;
  __shared__ typename warp_reduce_t::TempStorage temp_storage[max_warps];
  const f_t sum = warp_reduce_t(temp_storage[threadIdx.x / warp_size]).Sum(part, warp_size);
  return cub::ShuffleIndex<warp_size>(sum, 0, 0xffffffffu);
}

template <typename i_t, typename f_t>
struct row_share_t {
  f_t min_sum{0};
  f_t max_sum{0};
  i_t min_owner{-1};  // entry of the side's infinite term this thread met, -1 if none
  i_t max_owner{-1};
};

// Branch-free: a thread without an entry in an iteration reads the row's last entry and adds 0.
template <typename i_t, typename f_t, bool sum_min, bool sum_max>
__device__ row_share_t<i_t, f_t> thread_compute_activity(
  const typename problem_t<i_t, f_t>::view_t& pb,
  const propagation_tolerances_t<f_t>& tolerances,
  const block_view_t<i_t, f_t>& fixing_data,
  i_t row,
  i_t min_count,
  i_t max_count,
  i_t first,
  i_t stride)
{
  row_share_t<i_t, f_t> thread_activity;
  const i_t row_end = pb.offsets[row + 1];
  for (i_t base = pb.offsets[row]; base < row_end; base += stride) {
    const bool has_entry   = base + first < row_end;
    const i_t k            = has_entry ? base + first : row_end - 1;
    const f_t coeff        = pb.coefficients[k];
    const bool in_activity = has_entry && !(std::abs(coeff) < tolerances.coeff_activity_zero);
    const i_t var          = pb.variables[k];
    if constexpr (sum_min) {
      const f_t term            = coeff * (coeff < 0 ? fixing_data.ub[var] : fixing_data.lb[var]);
      const bool single_inf     = in_activity && min_count == 1 && isinf(term);
      thread_activity.min_owner = single_inf ? k : thread_activity.min_owner;
      cuopt_assert(!in_activity || single_inf || isfinite(term),
                   "A summed minimum activity has no infinite term besides the counted one");
      thread_activity.min_sum += (in_activity && !single_inf) ? term : f_t{0};
    }
    if constexpr (sum_max) {
      const f_t term            = coeff * (coeff < 0 ? fixing_data.lb[var] : fixing_data.ub[var]);
      const bool single_inf     = in_activity && max_count == 1 && isinf(term);
      thread_activity.max_owner = single_inf ? k : thread_activity.max_owner;
      cuopt_assert(!in_activity || single_inf || isfinite(term),
                   "A summed maximum activity has no infinite term besides the counted one");
      thread_activity.max_sum += (in_activity && !single_inf) ? term : f_t{0};
    }
  }
  return thread_activity;
}

// Step 1.
template <typename i_t, typename f_t>
__device__ void collect_changed_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                     const propagation_tolerances_t<f_t>& tolerances,
                                     const block_view_t<i_t, f_t>& fixing_data,
                                     block_state_t<i_t>& block_state,
                                     i_t long_row_threshold)
{
  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = warp; i < block_state.n_changed; i += n_warps) {
    const i_t var        = fixing_data.changed_vars_list[i];
    const i_t state      = fixing_data.var_state[var];
    const bool lb_finite = state == lb_became_finite || state == both_became_finite;
    const bool ub_finite = state == ub_became_finite || state == both_became_finite;
    for (i_t k = pb.reverse_offsets[var] + lane; k < pb.reverse_offsets[var + 1]; k += warp_size) {
      const i_t row = pb.reverse_constraints[k];
      // Process change of finiteness status
      if (lb_finite || ub_finite) {
        const f_t coeff = pb.reverse_coefficients[k];
        if (std::abs(coeff) >= tolerances.coeff_activity_zero) {
          if (coeff > 0 ? lb_finite : ub_finite) {
            atomicSub(&fixing_data.min_activity_infinite_count[row], 1);
          }
          if (coeff > 0 ? ub_finite : lb_finite) {
            atomicSub(&fixing_data.max_activity_infinite_count[row], 1);
          }
        }
      }
      // Process changed row
      if (atomicExch(&fixing_data.row_affected[row], 1) == 1) { continue; }
      const i_t row_length = pb.offsets[row + 1] - pb.offsets[row];
      if (row_length > long_row_threshold) {
        fixing_data
          .changed_rows_list[pb.n_constraints - 1 - atomicAdd(&block_state.n_long_rows, 1)] = row;
      } else {
        fixing_data.changed_rows_list[atomicAdd(&block_state.n_short_rows, 1)] = row;
      }
    }
    // Reset var_state
    if (lane == 0) { fixing_data.var_state[var] = no_candidate; }
  }
}

// Step 2. (upper, lower) are the row's useful sides: finite bound, at most one infinite term.

template <typename f_t>
struct row_sides_t {
  using f_t2 = typename type_2<f_t>::type;
  f_t cnst_lb;
  f_t cnst_ub;
  // {finite sum, number of infinite terms}
  f_t2 min_act;
  f_t2 max_act;
  bool upper_can_tighten;
  bool lower_can_tighten;
};

template <typename i_t, typename f_t, bool upper, bool lower>
__device__ void push_entry_bounds(const typename problem_t<i_t, f_t>::view_t& pb,
                                  const propagation_tolerances_t<f_t>& tolerances,
                                  const block_view_t<i_t, f_t>& fixing_data,
                                  block_state_t<i_t>& block_state,
                                  const row_sides_t<f_t>& row,
                                  i_t k)
{
  constexpr f_t inf = std::numeric_limits<f_t>::infinity();
  const f_t coeff   = pb.coefficients[k];
  if (is_coeff_deduction_zero(coeff, tolerances)) { return; }
  const i_t var    = pb.variables[k];
  const f_t old_lb = fixing_data.lb[var];
  const f_t old_ub = fixing_data.ub[var];
  if (is_var_fixed(old_lb, old_ub, tolerances)) { return; }
  f_t lb_candidate = -inf;
  f_t ub_candidate = inf;
  if constexpr (upper) {
    if (row.upper_can_tighten && coeff > 0) {
      ub_candidate = bound_candidate(true, row.cnst_ub, row.min_act, coeff, old_lb, inf);
    } else if (row.upper_can_tighten) {
      lb_candidate = bound_candidate(true, row.cnst_ub, row.min_act, coeff, old_ub, -inf);
    }
  }
  if constexpr (lower) {
    if (row.lower_can_tighten && coeff > 0) {
      lb_candidate = bound_candidate(false, row.cnst_lb, row.max_act, coeff, old_ub, -inf);
    } else if (row.lower_can_tighten) {
      ub_candidate = bound_candidate(false, row.cnst_lb, row.max_act, coeff, old_lb, inf);
    }
  }
  if (!within_candidate_cap(lb_candidate, tolerances)) { lb_candidate = -inf; }
  if (!within_candidate_cap(ub_candidate, tolerances)) { ub_candidate = inf; }
  if (pb.variable_types[var] == var_t::INTEGER) {
    lb_candidate = ceil(lb_candidate - tolerances.integrality);
    ub_candidate = floor(ub_candidate + tolerances.integrality);
  }
  const bool push_lb = lb_candidate > old_lb;
  const bool push_ub = ub_candidate < old_ub;
  if (push_lb) { atomic_max(&fixing_data.next_round_lb[var], lb_candidate); }
  if (push_ub) { atomic_min(&fixing_data.next_round_ub[var], ub_candidate); }
  if ((push_lb || push_ub) &&
      atomicExch(&fixing_data.var_state[var], i_t{has_candidate}) == i_t{no_candidate}) {
    fixing_data.candidate_vars_list[atomicAdd(&block_state.n_candidates, 1)] = var;
  }
}

template <typename i_t, typename f_t, bool upper, bool lower>
__device__ void push_row_bounds(const typename problem_t<i_t, f_t>::view_t& pb,
                                const propagation_tolerances_t<f_t>& tolerances,
                                const block_view_t<i_t, f_t>& fixing_data,
                                block_state_t<i_t>& block_state,
                                i_t row,
                                i_t min_count,
                                i_t max_count,
                                f_t cnst_lb,
                                f_t cnst_ub,
                                f_t min_sum,
                                f_t max_sum,
                                const row_share_t<i_t, f_t>& thread_activity,
                                bool is_leader,
                                i_t first,
                                i_t stride)
{
  using f_t2 = typename type_2<f_t>::type;
  row_sides_t<f_t> sides;
  sides.cnst_lb = cnst_lb;
  sides.cnst_ub = cnst_ub;
  sides.min_act = upper ? f_t2{min_sum, f_t(min_count)} : f_t2{0, 2};
  sides.max_act = lower ? f_t2{max_sum, f_t(max_count)} : f_t2{0, 2};
  const f_t row_tolerance =
    get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, tolerances.absolute, tolerances.relative);
  sides.upper_can_tighten = upper && !(max_activity_value(sides.max_act) < cnst_ub + row_tolerance);
  sides.lower_can_tighten = lower && !(min_activity_value(sides.min_act) > cnst_lb - row_tolerance);
  if (is_leader) {
    if constexpr (upper) { fixing_data.min_activity_finite_sum[row] = min_sum; }
    if constexpr (lower) { fixing_data.max_activity_finite_sum[row] = max_sum; }
    if (is_row_infeasible(sides.min_act, sides.max_act, cnst_lb, cnst_ub, row_tolerance)) {
      block_state.infeasible = 1;
    }
  }
  if ((sides.upper_can_tighten && min_count == 0) || (sides.lower_can_tighten && max_count == 0)) {
    for (i_t k = pb.offsets[row] + first; k < pb.offsets[row + 1]; k += stride) {
      push_entry_bounds<i_t, f_t, upper, lower>(pb, tolerances, fixing_data, block_state, sides, k);
    }
  } else {
    const bool min_pushed =
      sides.upper_can_tighten && min_count == 1 && thread_activity.min_owner >= 0;
    if (min_pushed) {
      push_entry_bounds<i_t, f_t, upper, lower>(
        pb, tolerances, fixing_data, block_state, sides, thread_activity.min_owner);
    }
    if (sides.lower_can_tighten && max_count == 1 && thread_activity.max_owner >= 0 &&
        !(min_pushed && thread_activity.max_owner == thread_activity.min_owner)) {
      push_entry_bounds<i_t, f_t, upper, lower>(
        pb, tolerances, fixing_data, block_state, sides, thread_activity.max_owner);
    }
  }
}

template <typename i_t, typename f_t, bool upper, bool lower>
__device__ void process_short_row_inner(const typename problem_t<i_t, f_t>::view_t& pb,
                                        const propagation_tolerances_t<f_t>& tolerances,
                                        const block_view_t<i_t, f_t>& fixing_data,
                                        block_state_t<i_t>& block_state,
                                        i_t row,
                                        i_t min_count,
                                        i_t max_count,
                                        f_t cnst_lb,
                                        f_t cnst_ub)
{
  const i_t lane             = threadIdx.x % warp_size;
  const auto thread_activity = thread_compute_activity<i_t, f_t, upper, lower>(
    pb, tolerances, fixing_data, row, min_count, max_count, lane, warp_size);
  f_t min_sum = 0;
  f_t max_sum = 0;
  if constexpr (upper && lower) {
    const auto sums =
      warp_compute_two_sided_activity(thread_activity.min_sum, thread_activity.max_sum);
    min_sum = sums.min;
    max_sum = sums.max;
  } else if constexpr (upper) {
    min_sum = warp_compute_one_sided_activity(thread_activity.min_sum);
  } else {
    max_sum = warp_compute_one_sided_activity(thread_activity.max_sum);
  }
  push_row_bounds<i_t, f_t, upper, lower>(pb,
                                          tolerances,
                                          fixing_data,
                                          block_state,
                                          row,
                                          min_count,
                                          max_count,
                                          cnst_lb,
                                          cnst_ub,
                                          min_sum,
                                          max_sum,
                                          thread_activity,
                                          lane == 0,
                                          lane,
                                          static_cast<i_t>(warp_size));
}

template <typename i_t, typename f_t>
__device__ void process_short_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                   const propagation_tolerances_t<f_t>& tolerances,
                                   const block_view_t<i_t, f_t>& fixing_data,
                                   block_state_t<i_t>& block_state)
{
  const i_t warp    = threadIdx.x / warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = warp; i < block_state.n_short_rows; i += n_warps) {
    const i_t row                = fixing_data.changed_rows_list[i];
    const i_t min_count          = fixing_data.min_activity_infinite_count[row];
    const i_t max_count          = fixing_data.max_activity_infinite_count[row];
    const f_t cnst_lb            = pb.constraint_lower_bounds[row];
    const f_t cnst_ub            = pb.constraint_upper_bounds[row];
    const bool upper_side_useful = isfinite(cnst_ub) && min_count <= 1;
    const bool lower_side_useful = isfinite(cnst_lb) && max_count <= 1;
    if (!upper_side_useful && !lower_side_useful) { continue; }
    if (upper_side_useful && lower_side_useful) {
      process_short_row_inner<i_t, f_t, true, true>(
        pb, tolerances, fixing_data, block_state, row, min_count, max_count, cnst_lb, cnst_ub);
    } else if (upper_side_useful) {
      process_short_row_inner<i_t, f_t, true, false>(
        pb, tolerances, fixing_data, block_state, row, min_count, max_count, cnst_lb, cnst_ub);
    } else {
      process_short_row_inner<i_t, f_t, false, true>(
        pb, tolerances, fixing_data, block_state, row, min_count, max_count, cnst_lb, cnst_ub);
    }
    // Reconverge the warp: the next row's shuffles are several times slower on a divided warp.
    __syncwarp();
  }
}

// Called by every thread of the block: it contains __syncthreads().
template <typename i_t, typename f_t, bool upper, bool lower>
__device__ void process_long_row_inner(const typename problem_t<i_t, f_t>::view_t& pb,
                                       const propagation_tolerances_t<f_t>& tolerances,
                                       const block_view_t<i_t, f_t>& fixing_data,
                                       block_state_t<i_t>& block_state,
                                       i_t row,
                                       i_t min_count,
                                       i_t max_count,
                                       f_t cnst_lb,
                                       f_t cnst_ub,
                                       f_t* warp_min_sum,
                                       f_t* warp_max_sum)
{
  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  const auto thread_activity =
    thread_compute_activity<i_t, f_t, upper, lower>(pb,
                                                    tolerances,
                                                    fixing_data,
                                                    row,
                                                    min_count,
                                                    max_count,
                                                    static_cast<i_t>(threadIdx.x),
                                                    static_cast<i_t>(blockDim.x));
  const auto warp_sums =
    warp_compute_two_sided_activity(thread_activity.min_sum, thread_activity.max_sum);
  if (lane == 0) {
    warp_min_sum[warp] = warp_sums.min;
    warp_max_sum[warp] = warp_sums.max;
  }
  __syncthreads();
  const auto row_activity =
    warp_compute_two_sided_activity(lane < n_warps ? warp_min_sum[lane] : f_t{0},
                                    lane < n_warps ? warp_max_sum[lane] : f_t{0},
                                    n_warps);
  push_row_bounds<i_t, f_t, upper, lower>(pb,
                                          tolerances,
                                          fixing_data,
                                          block_state,
                                          row,
                                          min_count,
                                          max_count,
                                          cnst_lb,
                                          cnst_ub,
                                          row_activity.min,
                                          row_activity.max,
                                          thread_activity,
                                          threadIdx.x == 0,
                                          static_cast<i_t>(threadIdx.x),
                                          static_cast<i_t>(blockDim.x));
  __syncthreads();  // warp_min_sum and warp_max_sum are reused by the next row
}

template <typename i_t, typename f_t>
__device__ void process_long_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                  const propagation_tolerances_t<f_t>& tolerances,
                                  const block_view_t<i_t, f_t>& fixing_data,
                                  block_state_t<i_t>& block_state)
{
  __shared__ f_t warp_min_sum[max_warps];
  __shared__ f_t warp_max_sum[max_warps];

  for (i_t i = 0; i < block_state.n_long_rows; ++i) {
    const i_t row                = fixing_data.changed_rows_list[pb.n_constraints - 1 - i];
    const i_t min_count          = fixing_data.min_activity_infinite_count[row];
    const i_t max_count          = fixing_data.max_activity_infinite_count[row];
    const f_t cnst_lb            = pb.constraint_lower_bounds[row];
    const f_t cnst_ub            = pb.constraint_upper_bounds[row];
    const bool upper_side_useful = isfinite(cnst_ub) && min_count <= 1;
    const bool lower_side_useful = isfinite(cnst_lb) && max_count <= 1;
    if (!upper_side_useful && !lower_side_useful) { continue; }
    if (upper_side_useful && lower_side_useful) {
      process_long_row_inner<i_t, f_t, true, true>(pb,
                                                   tolerances,
                                                   fixing_data,
                                                   block_state,
                                                   row,
                                                   min_count,
                                                   max_count,
                                                   cnst_lb,
                                                   cnst_ub,
                                                   warp_min_sum,
                                                   warp_max_sum);
    } else if (upper_side_useful) {
      process_long_row_inner<i_t, f_t, true, false>(pb,
                                                    tolerances,
                                                    fixing_data,
                                                    block_state,
                                                    row,
                                                    min_count,
                                                    max_count,
                                                    cnst_lb,
                                                    cnst_ub,
                                                    warp_min_sum,
                                                    warp_max_sum);
    } else {
      process_long_row_inner<i_t, f_t, false, true>(pb,
                                                    tolerances,
                                                    fixing_data,
                                                    block_state,
                                                    row,
                                                    min_count,
                                                    max_count,
                                                    cnst_lb,
                                                    cnst_ub,
                                                    warp_min_sum,
                                                    warp_max_sum);
    }
  }
}

// Step 3.
template <typename i_t, typename f_t>
__device__ void commit_next_round_bounds(const propagation_tolerances_t<f_t>& tolerances,
                                         const block_view_t<i_t, f_t>& fixing_data,
                                         block_state_t<i_t>& block_state)
{
  constexpr f_t inf = std::numeric_limits<f_t>::infinity();
  for (i_t i = threadIdx.x; i < block_state.n_candidates; i += blockDim.x) {
    const i_t var                  = fixing_data.candidate_vars_list[i];
    const f_t old_lb               = fixing_data.lb[var];
    const f_t old_ub               = fixing_data.ub[var];
    f_t new_lb                     = max(old_lb, fixing_data.next_round_lb[var]);
    f_t new_ub                     = min(old_ub, fixing_data.next_round_ub[var]);
    fixing_data.next_round_lb[var] = -inf;
    fixing_data.next_round_ub[var] = inf;

    if (new_lb > new_ub + tolerances.absolute) {
      block_state.infeasible = 1;
      continue;
    }
    // A crossing within the tolerance must not be stored as an inverted interval.
    new_lb = min(new_lb, old_ub);
    new_ub = max(new_ub, new_lb);

    const bool lb_changed = new_lb - old_lb > tolerances.bound_update;
    const bool ub_changed = old_ub - new_ub > tolerances.bound_update;
    if (!lb_changed && !ub_changed) {
      fixing_data.var_state[var] = no_candidate;
      continue;
    }
    const bool lb_finite = isinf(old_lb) && !isinf(new_lb);
    const bool ub_finite = isinf(old_ub) && !isinf(new_ub);
    if (lb_finite || ub_finite) {
      fixing_data.var_state[var] = lb_finite && ub_finite ? both_became_finite
                                   : lb_finite            ? lb_became_finite
                                                          : ub_became_finite;
    }
    if (lb_changed) { fixing_data.lb[var] = new_lb; }
    if (ub_changed) { fixing_data.ub[var] = new_ub; }
    fixing_data.changed_vars_list[atomicAdd(&block_state.n_changed, 1)] = var;
  }
}

// Step 4.
template <typename i_t, typename f_t>
__device__ void clear_row_flags(const typename problem_t<i_t, f_t>::view_t& pb,
                                const block_view_t<i_t, f_t>& fixing_data,
                                const block_state_t<i_t>& block_state)
{
  for (i_t i = threadIdx.x; i < block_state.n_short_rows; i += blockDim.x) {
    fixing_data.row_affected[fixing_data.changed_rows_list[i]] = 0;
  }
  for (i_t i = threadIdx.x; i < block_state.n_long_rows; i += blockDim.x) {
    fixing_data.row_affected[fixing_data.changed_rows_list[pb.n_constraints - 1 - i]] = 0;
  }
}

template <typename i_t, typename f_t>
__global__ void block_per_fixing_kernel(
  typename problem_t<i_t, f_t>::view_t pb,
  propagation_tolerances_t<f_t> tolerances,
  typename block_per_fixing_propagator_t<i_t, f_t>::result_t result,
  scratch_t<i_t, f_t> scratch,
  const typename block_per_fixing_propagator_t<i_t, f_t>::fixing_t* fixings,
  i_t max_rounds,
  i_t long_row_threshold)
{
  using propagator_t = block_per_fixing_propagator_t<i_t, f_t>;
  __shared__ block_state_t<i_t> block_state;

  const std::size_t fixing_index = blockIdx.x;
  const std::size_t var_begin    = fixing_index * pb.n_variables;
  const std::size_t row_begin    = fixing_index * pb.n_constraints;
  const block_view_t<i_t, f_t> fixing_data{result.lb + var_begin,
                                           result.ub + var_begin,
                                           result.min_activity_finite_sum + row_begin,
                                           result.min_activity_infinite_count + row_begin,
                                           result.max_activity_finite_sum + row_begin,
                                           result.max_activity_infinite_count + row_begin,
                                           scratch.row_affected + row_begin,
                                           scratch.var_state + var_begin,
                                           scratch.changed_rows_list + row_begin,
                                           scratch.candidate_vars_list + var_begin,
                                           scratch.changed_vars_list + var_begin,
                                           scratch.next_round_lb + var_begin,
                                           scratch.next_round_ub + var_begin};

  if (threadIdx.x == 0) {
    const auto fixed                      = fixings[fixing_index];
    const bool lb_finite                  = isinf(fixing_data.lb[fixed.variable]);
    const bool ub_finite                  = isinf(fixing_data.ub[fixed.variable]);
    fixing_data.var_state[fixed.variable] = lb_finite && ub_finite ? both_became_finite
                                            : lb_finite            ? lb_became_finite
                                            : ub_finite            ? ub_became_finite
                                                                   : no_candidate;
    fixing_data.lb[fixed.variable]        = fixed.value;
    fixing_data.ub[fixed.variable]        = fixed.value;
    fixing_data.changed_vars_list[0]      = fixed.variable;
    block_state.n_changed                 = 1;
    block_state.infeasible                = 0;
  }
  __syncthreads();

  i_t status = propagator_t::round_limit;
  i_t round  = 0;
  while (round < max_rounds) {
    ++round;
    if (threadIdx.x == 0) {
      block_state.n_short_rows = 0;
      block_state.n_long_rows  = 0;
      block_state.n_candidates = 0;
    }
    __syncthreads();

    collect_changed_rows<i_t, f_t>(pb, tolerances, fixing_data, block_state, long_row_threshold);
    __syncthreads();

    // Step 1 has read n_changed; step 2 does not use it.
    if (threadIdx.x == 0) { block_state.n_changed = 0; }
    process_short_rows<i_t, f_t>(pb, tolerances, fixing_data, block_state);
    process_long_rows<i_t, f_t>(pb, tolerances, fixing_data, block_state);
    __syncthreads();

    if (block_state.infeasible) {
      status = propagator_t::infeasible;
      break;
    }

    commit_next_round_bounds<i_t, f_t>(tolerances, fixing_data, block_state);
    __syncthreads();
    if (block_state.infeasible) {
      status = propagator_t::infeasible;
      break;
    }
    if (block_state.n_changed == 0) {
      status = propagator_t::converged;
      break;
    }
    clear_row_flags<i_t, f_t>(pb, fixing_data, block_state);
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    result.status[fixing_index] = status;
    result.rounds[fixing_index] = round;
  }
}

}  // namespace block_per_fixing_detail

template <typename i_t, typename f_t>
block_per_fixing_propagator_t<i_t, f_t>::block_per_fixing_propagator_t(problem_t<i_t, f_t>& problem,
                                                                       i_t max_fixings,
                                                                       settings_t settings)
  : problem_(&problem),
    max_fixings_(max_fixings),
    settings_(settings),
    tolerances_(naive_propagation_tolerances<f_t>(problem.tolerances)),
    row_affected_(std::size_t(max_fixings) * problem.n_constraints,
                  problem.handle_ptr->get_stream()),
    var_state_(std::size_t(max_fixings) * problem.n_variables, problem.handle_ptr->get_stream()),
    changed_rows_list_(std::size_t(max_fixings) * problem.n_constraints,
                       problem.handle_ptr->get_stream()),
    candidate_vars_list_(std::size_t(max_fixings) * problem.n_variables,
                         problem.handle_ptr->get_stream()),
    changed_vars_list_(std::size_t(max_fixings) * problem.n_variables,
                       problem.handle_ptr->get_stream()),
    next_round_lb_(std::size_t(max_fixings) * problem.n_variables,
                   problem.handle_ptr->get_stream()),
    next_round_ub_(std::size_t(max_fixings) * problem.n_variables, problem.handle_ptr->get_stream())
{
  cuopt_expects(settings.threads_per_block > 0 &&
                  settings.threads_per_block % block_per_fixing_detail::warp_size == 0 &&
                  settings.threads_per_block <=
                    block_per_fixing_detail::warp_size * block_per_fixing_detail::max_warps,
                error_type_t::ValidationError,
                "threads_per_block must be a multiple of 32 and at most 1024");
  cuopt_assert(tolerances_.coeff_activity_zero <= tolerances_.coeff_deduction_zero,
               "A coefficient left out of the activity must also be left out of the deductions");
  cuopt_expects(settings.max_rounds >= 0 && settings.long_row_threshold >= 0,
                error_type_t::ValidationError,
                "Invalid block-per-fixing_data propagation settings");
}

template <typename i_t, typename f_t>
void block_per_fixing_propagator_t<i_t, f_t>::set_initial_state(const initial_state_t& initial)
{
  initial_ = initial;
}

template <typename i_t, typename f_t>
void block_per_fixing_propagator_t<i_t, f_t>::setup(const result_t& result, i_t n_fixings)
{
  cuopt_expects(n_fixings <= max_fixings_,
                error_type_t::ValidationError,
                "More fixings than the propagator was allocated for");
  cuopt_expects(initial_.lb != nullptr,
                error_type_t::ValidationError,
                "set_initial_state() must be called before setup()");
  const auto& initial      = initial_;
  const auto* handle       = problem_->handle_ptr;
  const auto stream        = handle->get_stream();
  const std::size_t n_vars = problem_->n_variables;
  const std::size_t n_rows = problem_->n_constraints;
  for (std::size_t i = 0; i < std::size_t(n_fixings); ++i) {
    raft::copy(result.lb + i * n_vars, initial.lb, n_vars, stream);
    raft::copy(result.ub + i * n_vars, initial.ub, n_vars, stream);
    raft::copy(
      result.min_activity_finite_sum + i * n_rows, initial.min_activity_finite_sum, n_rows, stream);
    raft::copy(result.min_activity_infinite_count + i * n_rows,
               initial.min_activity_infinite_count,
               n_rows,
               stream);
    raft::copy(
      result.max_activity_finite_sum + i * n_rows, initial.max_activity_finite_sum, n_rows, stream);
    raft::copy(result.max_activity_infinite_count + i * n_rows,
               initial.max_activity_infinite_count,
               n_rows,
               stream);
  }
  thrust::fill_n(handle->get_thrust_policy(),
                 next_round_lb_.begin(),
                 n_fixings * n_vars,
                 -std::numeric_limits<f_t>::infinity());
  thrust::fill_n(handle->get_thrust_policy(),
                 next_round_ub_.begin(),
                 n_fixings * n_vars,
                 std::numeric_limits<f_t>::infinity());
  thrust::fill_n(handle->get_thrust_policy(), row_affected_.begin(), n_fixings * n_rows, bool_t(0));
  thrust::fill_n(handle->get_thrust_policy(), var_state_.begin(), n_fixings * n_vars, i_t(0));
  handle->sync_stream();
}

template <typename i_t, typename f_t>
void block_per_fixing_propagator_t<i_t, f_t>::propagate(const std::vector<fixing_t>& fixings,
                                                        const result_t& result)
{
  cuopt_expects(fixings.size() <= std::size_t(max_fixings_),
                error_type_t::ValidationError,
                "More fixings than the propagator was allocated for");
  if (fixings.empty()) { return; }
  const auto* handle   = problem_->handle_ptr;
  const auto stream    = handle->get_stream();
  const auto d_fixings = cuopt::device_copy(fixings, stream);

  const block_per_fixing_detail::scratch_t<i_t, f_t> scratch{row_affected_.data(),
                                                             var_state_.data(),
                                                             changed_rows_list_.data(),
                                                             candidate_vars_list_.data(),
                                                             changed_vars_list_.data(),
                                                             next_round_lb_.data(),
                                                             next_round_ub_.data()};

  block_per_fixing_detail::block_per_fixing_kernel<i_t, f_t>
    <<<fixings.size(), settings_.threads_per_block, 0, stream.get()>>>(
      problem_->view(),
      tolerances_,
      result,
      scratch,
      d_fixings.data(),
      settings_.max_rounds,
      settings_.long_row_threshold);
  RAFT_CHECK_CUDA(stream.get());
  handle->sync_stream();
}

#if MIP_INSTANTIATE_FLOAT
template class block_per_fixing_propagator_t<int, float>;
#endif

#if MIP_INSTANTIATE_DOUBLE
template class block_per_fixing_propagator_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::mip
