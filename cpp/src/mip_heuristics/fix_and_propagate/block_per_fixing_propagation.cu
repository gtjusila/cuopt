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
#include <thrust/pair.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuopt::mathematical_optimization::mip {
namespace block_per_fixing_detail {

constexpr int warp_size = 32;
constexpr int max_warps = 32;  // 1024 threads

// Scratch memory of all fixings: what a block needs while it propagates, not part of the
// result. Fixing s owns [s * n, (s + 1) * n) of each array, with n the number of rows
// (row_affected, changed_rows_list) or variables (the others).
template <typename i_t, typename f_t>
struct scratch_t {
  i_t* row_affected;
  i_t* var_is_tightened;
  i_t* changed_rows_list;
  i_t* tightened_vars_list;
  i_t* changed_vars_list;
  f_t* next_round_lb;
  f_t* next_round_ub;
};

// The result and the scratch memory of the fixing a block propagates.
template <typename i_t, typename f_t>
struct block_view_t {
  f_t* lb;
  f_t* ub;
  f_t* min_activity_finite_sum;
  i_t* min_activity_infinite_count;
  f_t* max_activity_finite_sum;
  i_t* max_activity_infinite_count;
  // 1 while the row is on this round's `changed_rows_list` list, else 0. Reset at the end of the
  // round.
  i_t* row_affected;
  // 1 while the variable is on this round's `tightened_vars_list` list, else 0. Reset at the end of
  // the round.
  i_t* var_is_tightened;
  i_t* changed_rows_list;  // rows of this round: short ones from the front, long ones from the back
  i_t* tightened_vars_list;  // variables that received a tighter bound this round
  i_t* changed_vars_list;    // variables whose bounds changed in the previous round
  // Per variable: tightest bounds the rows of this round imply, -inf / +inf when none.
  f_t* next_round_lb;
  f_t* next_round_ub;
};

// Block-wide state in shared memory. The list sizes are advanced with atomicAdd by the threads
// that append; every thread reads them only after a __syncthreads().
template <typename i_t>
struct block_state_t {
  i_t n_changed;
  i_t n_short_rows;
  i_t n_long_rows;
  i_t n_tightened;
  i_t infeasible;
};

// State of a variable in var_is_tightened. Step 2 sets tightened when the variable joins
// tightened_vars_list. Step 3 resets it to not_tightened when the variable's bounds do not
// change, and overwrites it when a committed bound went from infinite to finite. Step 1 of the
// next round reads it while walking the changed variable's column and resets it after the walk,
// so every flag is not_tightened again when step 2 starts.
enum var_state_t : int {
  not_tightened      = 0,
  tightened          = 1,
  ub_became_finite   = 2,
  lb_became_finite   = 3,
  both_became_finite = 4,
};

// *address = min(*address, value), atomically.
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

// *address = max(*address, value), atomically.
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

// The finite sums of a row's minimum and maximum activity.
template <typename f_t>
struct activity_sums_t {
  f_t min;
  f_t max;
};

// Computes the row's activity sums from the partial sums of the first valid_lanes lanes of the
// calling warp and distributes them: every lane of the warp must call it and gets the totals.
// The order of the additions is fixed, so warps that sum the same values get the same totals.
template <typename f_t>
__device__ activity_sums_t<f_t> warp_compute_activity_and_distribute(f_t min_part,
                                                                     f_t max_part,
                                                                     int valid_lanes = warp_size)
{
  using warp_reduce_t = cub::WarpReduce<f_t, warp_size>;
  __shared__ typename warp_reduce_t::TempStorage temp_storage[max_warps];
  constexpr unsigned full_mask = 0xffffffffu;
  auto& storage                = temp_storage[threadIdx.x / warp_size];
  // cub leaves each sum in lane 0 only: ShuffleIndex hands it to every lane. The reduction of a
  // full warp works with shuffles and does not use the storage, so the two sums need no
  // barrier between them.
  f_t min_sum = warp_reduce_t(storage).Sum(min_part, valid_lanes);
  min_sum     = cub::ShuffleIndex<warp_size>(min_sum, 0, full_mask);
  f_t max_sum = warp_reduce_t(storage).Sum(max_part, valid_lanes);
  max_sum     = cub::ShuffleIndex<warp_size>(max_sum, 0, full_mask);
  return {min_sum, max_sum};
}

// The same for one activity: the sum of the lanes' partial sums, in every lane of the warp.
template <typename f_t>
__device__ f_t warp_compute_activity_and_distribute(f_t part)
{
  using warp_reduce_t = cub::WarpReduce<f_t, warp_size>;
  __shared__ typename warp_reduce_t::TempStorage temp_storage[max_warps];
  const f_t sum = warp_reduce_t(temp_storage[threadIdx.x / warp_size]).Sum(part, warp_size);
  return cub::ShuffleIndex<warp_size>(sum, 0, 0xffffffffu);
}

// A thread's share of a row in step 2: the sums of the finite terms of the entries it visits and,
// per side, the entry of an infinite term it met (-1 if none). When a side has exactly one
// infinite term, the thread that met it is the only one with an entry there.
template <typename i_t, typename f_t>
struct row_share_t {
  f_t min_sum{0};
  f_t max_sum{0};
  i_t min_owner{-1};
  i_t max_owner{-1};
};

// Sums the calling thread's share of a row: its entries are first, first + stride, ... of the
// row. sum_min / sum_max choose at compile time which activities are summed, so each case is its
// own loop, and a case with one activity reads one bound per entry: the minimum activity holds
// lb for a positive coefficient and ub for a negative one, the maximum activity the other bound.
// A summed activity has at most one infinite term by the row's stored counts: with none, every
// term is finite and is added; with exactly one, the infinite term is left out and remembered
// by its entry.
// Every thread runs the same number of iterations and the loop body has no branch: a thread
// without an entry in an iteration reads the row's last entry and adds 0.
template <typename i_t, typename f_t, bool sum_min, bool sum_max>
__device__ row_share_t<i_t, f_t> thread_compute_activity(
  const typename problem_t<i_t, f_t>::view_t& pb,
  const propagation_tolerances_t<f_t>& tolerances,
  const block_view_t<i_t, f_t>& fixing,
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
    const bool in_activity = has_entry && !(std::abs(coeff) < tolerances.coefficient_zero);
    const i_t var          = pb.variables[k];
    if constexpr (sum_min) {
      const f_t term            = coeff * (coeff < 0 ? fixing.ub[var] : fixing.lb[var]);
      const bool single_inf     = in_activity && min_count == 1 && isinf(term);
      thread_activity.min_owner = single_inf ? k : thread_activity.min_owner;
      cuopt_assert(!in_activity || single_inf || isfinite(term),
                   "A summed minimum activity has no infinite term besides the counted one");
      thread_activity.min_sum += (in_activity && !single_inf) ? term : f_t{0};
    }
    if constexpr (sum_max) {
      const f_t term            = coeff * (coeff < 0 ? fixing.lb[var] : fixing.ub[var]);
      const bool single_inf     = in_activity && max_count == 1 && isinf(term);
      thread_activity.max_owner = single_inf ? k : thread_activity.max_owner;
      cuopt_assert(!in_activity || single_inf || isfinite(term),
                   "A summed maximum activity has no infinite term besides the counted one");
      thread_activity.max_sum += (in_activity && !single_inf) ? term : f_t{0};
    }
  }
  return thread_activity;
}

// The same with the summed activities chosen at run time; at least one is summed.
template <typename i_t, typename f_t>
__device__ row_share_t<i_t, f_t> thread_compute_activity(
  const typename problem_t<i_t, f_t>::view_t& pb,
  const propagation_tolerances_t<f_t>& tolerances,
  const block_view_t<i_t, f_t>& fixing,
  i_t row,
  bool sum_min,
  bool sum_max,
  i_t min_count,
  i_t max_count,
  i_t first,
  i_t stride)
{
  if (sum_min && sum_max) {
    return thread_compute_activity<i_t, f_t, true, true>(
      pb, tolerances, fixing, row, min_count, max_count, first, stride);
  }
  if (sum_min) {
    return thread_compute_activity<i_t, f_t, true, false>(
      pb, tolerances, fixing, row, min_count, max_count, first, stride);
  }
  return thread_compute_activity<i_t, f_t, false, true>(
    pb, tolerances, fixing, row, min_count, max_count, first, stride);
}

// Step 1. Collects every row that contains a changed variable, once, and takes one off the
// stored infinite count of every row side where a bound of the variable went from infinite to
// finite (the minimum activity holds lb for a positive coefficient, ub for a negative one). One
// warp per changed variable; its lanes stride over the variable's column.
template <typename i_t, typename f_t>
__device__ void collect_changed_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                     const propagation_tolerances_t<f_t>& tolerances,
                                     const block_view_t<i_t, f_t>& fixing,
                                     block_state_t<i_t>& block_state,
                                     i_t long_row_threshold)
{
  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = warp; i < block_state.n_changed; i += n_warps) {
    const i_t var        = fixing.changed_vars_list[i];
    const i_t state      = fixing.var_is_tightened[var];
    const bool lb_finite = state == lb_became_finite || state == both_became_finite;
    const bool ub_finite = state == ub_became_finite || state == both_became_finite;
    for (i_t k = pb.reverse_offsets[var] + lane; k < pb.reverse_offsets[var + 1]; k += warp_size) {
      const i_t row = pb.reverse_constraints[k];
      if (lb_finite || ub_finite) {
        const f_t coeff = pb.reverse_coefficients[k];
        if (std::abs(coeff) >= tolerances.coefficient_zero) {
          if (coeff > 0 ? lb_finite : ub_finite) {
            atomicSub(&fixing.min_activity_infinite_count[row], 1);
          }
          if (coeff > 0 ? ub_finite : lb_finite) {
            atomicSub(&fixing.max_activity_infinite_count[row], 1);
          }
        }
      }
      // The first thread to flag the row appends it.
      if (atomicExch(&fixing.row_affected[row], 1) == 1) { continue; }
      const i_t row_length = pb.offsets[row + 1] - pb.offsets[row];
      if (row_length > long_row_threshold) {
        fixing.changed_rows_list[pb.n_constraints - 1 - atomicAdd(&block_state.n_long_rows, 1)] =
          row;
      } else {
        fixing.changed_rows_list[atomicAdd(&block_state.n_short_rows, 1)] = row;
      }
    }
    // The first lane of the warp resets the flag: every lane has read it above.
    if (lane == 0) { fixing.var_is_tightened[var] = not_tightened; }
  }
}

// Step 2, short rows. One warp per row: its lanes stride over the row's entries to sum the finite
// terms, then push the bounds the row implies.
template <typename i_t, typename f_t>
__device__ void process_short_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                   const propagation_tolerances_t<f_t>& tolerances,
                                   const block_view_t<i_t, f_t>& fixing,
                                   block_state_t<i_t>& block_state)
{
  using f_t2        = typename type_2<f_t>::type;
  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = warp; i < block_state.n_short_rows; i += n_warps) {
    const i_t row       = fixing.changed_rows_list[i];
    const i_t min_count = fixing.min_activity_infinite_count[row];
    const i_t max_count = fixing.max_activity_infinite_count[row];
    const f_t cnst_lb   = pb.constraint_lower_bounds[row];
    const f_t cnst_ub   = pb.constraint_upper_bounds[row];
    // A side of the row is useful when it can tighten a bound or be violated: its bound is
    // finite and its activity has at most one infinite term. The upper side works with the
    // minimum activity, the lower side with the maximum activity. Only the activity of a useful
    // side is computed.
    const bool upper_side_useful = isfinite(cnst_ub) && min_count <= 1;
    const bool lower_side_useful = isfinite(cnst_lb) && max_count <= 1;
    if (!upper_side_useful && !lower_side_useful) { continue; }
    row_share_t<i_t, f_t> thread_activity;
    activity_sums_t<f_t> row_activity{0, 0};
    if (upper_side_useful && lower_side_useful) {
      thread_activity = thread_compute_activity<i_t, f_t, true, true>(
        pb, tolerances, fixing, row, min_count, max_count, lane, warp_size);
      row_activity =
        warp_compute_activity_and_distribute(thread_activity.min_sum, thread_activity.max_sum);
    } else if (upper_side_useful) {
      thread_activity = thread_compute_activity<i_t, f_t, true, false>(
        pb, tolerances, fixing, row, min_count, max_count, lane, warp_size);
      row_activity.min = warp_compute_activity_and_distribute(thread_activity.min_sum);
    } else {
      thread_activity = thread_compute_activity<i_t, f_t, false, true>(
        pb, tolerances, fixing, row, min_count, max_count, lane, warp_size);
      row_activity.max = warp_compute_activity_and_distribute(thread_activity.max_sum);
    }
    // The row's activities, each {finite sum, number of infinite terms}. An activity that was
    // not computed is given two infinite terms: it then implies no bound and proves no side
    // satisfied or violated.
    const f_t2 min_act = upper_side_useful ? f_t2{row_activity.min, f_t(min_count)} : f_t2{0, 2};
    const f_t2 max_act = lower_side_useful ? f_t2{row_activity.max, f_t(max_count)} : f_t2{0, 2};
    const f_t row_tolerance =
      get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, tolerances.absolute, tolerances.relative);
    // A useful side can tighten unless the other activity, when it was computed, shows that
    // every point of the domain satisfies it.
    const bool upper_side =
      upper_side_useful && !(max_activity_value(max_act) < cnst_ub + row_tolerance);
    const bool lower_side =
      lower_side_useful && !(min_activity_value(min_act) > cnst_lb - row_tolerance);
    if (lane == 0) {
      if (upper_side_useful) { fixing.min_activity_finite_sum[row] = row_activity.min; }
      if (lower_side_useful) { fixing.max_activity_finite_sum[row] = row_activity.max; }
      if (is_row_infeasible(min_act, max_act, cnst_lb, cnst_ub, row_tolerance)) {
        block_state.infeasible = 1;
      }
    }
    // Merges the bounds the row implies for the variable of matrix entry k into the variable's
    // next-round bounds, and collects the variable, once, if they tighten it.
    const auto push_bounds = [&](i_t k) {
      const f_t coeff = pb.coefficients[k];
      if (!is_in_activity(coeff, tolerances) || !can_deduce_bound(coeff, tolerances)) { return; }
      const i_t var      = pb.variables[k];
      const auto old_bnd = thrust::make_pair(fixing.lb[var], fixing.ub[var]);
      if (is_fixed(thrust::get<0>(old_bnd), thrust::get<1>(old_bnd), tolerances)) { return; }
      const bool is_int = pb.variable_types[var] == var_t::INTEGER;
      const auto bnd    = tighten_with_row<i_t, f_t>(
        tolerances, coeff, min_act, max_act, cnst_lb, cnst_ub, is_int, old_bnd, old_bnd);
      const bool lb_tighter = thrust::get<0>(bnd) > thrust::get<0>(old_bnd);
      const bool ub_tighter = thrust::get<1>(bnd) < thrust::get<1>(old_bnd);
      if (lb_tighter) { atomic_max(&fixing.next_round_lb[var], thrust::get<0>(bnd)); }
      if (ub_tighter) { atomic_min(&fixing.next_round_ub[var], thrust::get<1>(bnd)); }
      if ((lb_tighter || ub_tighter) &&
          atomicExch(&fixing.var_is_tightened[var], i_t{tightened}) == i_t{not_tightened}) {
        fixing.tightened_vars_list[atomicAdd(&block_state.n_tightened, 1)] = var;
      }
    };
    if ((upper_side && min_count == 0) || (lower_side && max_count == 0)) {
      // Some side has no infinite term: every variable of the row may get a bound.
      for (i_t k = pb.offsets[row] + lane; k < pb.offsets[row + 1]; k += warp_size) {
        push_bounds(k);
      }
    } else {
      // A side with exactly one infinite term can tighten the variable of that term only: the
      // thread that met the term pushes it, once when the same entry is single on both sides.
      const bool min_pushed = upper_side && min_count == 1 && thread_activity.min_owner >= 0;
      if (min_pushed) { push_bounds(thread_activity.min_owner); }
      if (lower_side && max_count == 1 && thread_activity.max_owner >= 0 &&
          !(min_pushed && thread_activity.max_owner == thread_activity.min_owner)) {
        push_bounds(thread_activity.max_owner);
      }
    }
    // The lanes that pushed and the lanes that had nothing to push leave the row as separate
    // groups, and nothing below brings them together before the next row's reduction, whose
    // shuffles are several times slower on a divided warp.
    __syncwarp();
  }
}

// Step 2, long rows. One row at a time; all threads of the block stride over its entries.
// Called by every thread of the block: it contains __syncthreads().
template <typename i_t, typename f_t>
__device__ void process_long_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                  const propagation_tolerances_t<f_t>& tolerances,
                                  const block_view_t<i_t, f_t>& fixing,
                                  block_state_t<i_t>& block_state)
{
  using f_t2 = typename type_2<f_t>::type;
  __shared__ f_t warp_min_sum[max_warps];
  __shared__ f_t warp_max_sum[max_warps];

  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = 0; i < block_state.n_long_rows; ++i) {
    const i_t row       = fixing.changed_rows_list[pb.n_constraints - 1 - i];
    const i_t min_count = fixing.min_activity_infinite_count[row];
    const i_t max_count = fixing.max_activity_infinite_count[row];
    const f_t cnst_lb   = pb.constraint_lower_bounds[row];
    const f_t cnst_ub   = pb.constraint_upper_bounds[row];
    // As for the short rows: only the activity of a useful side is computed. What follows is
    // the same for every thread of the block up to the pushes, so all threads take the same
    // exits and barriers.
    const bool upper_side_useful = isfinite(cnst_ub) && min_count <= 1;
    const bool lower_side_useful = isfinite(cnst_lb) && max_count <= 1;
    if (!upper_side_useful && !lower_side_useful) { continue; }
    const auto thread_activity = thread_compute_activity<i_t, f_t>(pb,
                                                                   tolerances,
                                                                   fixing,
                                                                   row,
                                                                   upper_side_useful,
                                                                   lower_side_useful,
                                                                   min_count,
                                                                   max_count,
                                                                   static_cast<i_t>(threadIdx.x),
                                                                   static_cast<i_t>(blockDim.x));
    const auto warp_sums =
      warp_compute_activity_and_distribute(thread_activity.min_sum, thread_activity.max_sum);
    if (lane == 0) {
      warp_min_sum[warp] = warp_sums.min;
      warp_max_sum[warp] = warp_sums.max;
    }
    __syncthreads();
    // Every warp sums the warp totals in the same order, so all threads get the same total.
    const auto row_activity =
      warp_compute_activity_and_distribute(lane < n_warps ? warp_min_sum[lane] : f_t{0},
                                           lane < n_warps ? warp_max_sum[lane] : f_t{0},
                                           n_warps);
    // The row's activities, each {finite sum, number of infinite terms}; one that was not
    // computed is given two infinite terms, as for the short rows.
    const f_t2 min_act = upper_side_useful ? f_t2{row_activity.min, f_t(min_count)} : f_t2{0, 2};
    const f_t2 max_act = lower_side_useful ? f_t2{row_activity.max, f_t(max_count)} : f_t2{0, 2};
    const f_t row_tolerance =
      get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, tolerances.absolute, tolerances.relative);
    // A useful side can tighten unless the other activity, when it was computed, shows that
    // every point of the domain satisfies it.
    const bool upper_side =
      upper_side_useful && !(max_activity_value(max_act) < cnst_ub + row_tolerance);
    const bool lower_side =
      lower_side_useful && !(min_activity_value(min_act) > cnst_lb - row_tolerance);
    if (threadIdx.x == 0) {
      if (upper_side_useful) { fixing.min_activity_finite_sum[row] = row_activity.min; }
      if (lower_side_useful) { fixing.max_activity_finite_sum[row] = row_activity.max; }
      if (is_row_infeasible(min_act, max_act, cnst_lb, cnst_ub, row_tolerance)) {
        block_state.infeasible = 1;
      }
    }
    // Merges the bounds the row implies for the variable of matrix entry k into the variable's
    // next-round bounds, and collects the variable, once, if they tighten it.
    const auto push_bounds = [&](i_t k) {
      const f_t coeff = pb.coefficients[k];
      if (!is_in_activity(coeff, tolerances) || !can_deduce_bound(coeff, tolerances)) { return; }
      const i_t var      = pb.variables[k];
      const auto old_bnd = thrust::make_pair(fixing.lb[var], fixing.ub[var]);
      if (is_fixed(thrust::get<0>(old_bnd), thrust::get<1>(old_bnd), tolerances)) { return; }
      const bool is_int = pb.variable_types[var] == var_t::INTEGER;
      const auto bnd    = tighten_with_row<i_t, f_t>(
        tolerances, coeff, min_act, max_act, cnst_lb, cnst_ub, is_int, old_bnd, old_bnd);
      const bool lb_tighter = thrust::get<0>(bnd) > thrust::get<0>(old_bnd);
      const bool ub_tighter = thrust::get<1>(bnd) < thrust::get<1>(old_bnd);
      if (lb_tighter) { atomic_max(&fixing.next_round_lb[var], thrust::get<0>(bnd)); }
      if (ub_tighter) { atomic_min(&fixing.next_round_ub[var], thrust::get<1>(bnd)); }
      if ((lb_tighter || ub_tighter) &&
          atomicExch(&fixing.var_is_tightened[var], i_t{tightened}) == i_t{not_tightened}) {
        fixing.tightened_vars_list[atomicAdd(&block_state.n_tightened, 1)] = var;
      }
    };
    if ((upper_side && min_count == 0) || (lower_side && max_count == 0)) {
      // Some side has no infinite term: every variable of the row may get a bound.
      for (i_t k = pb.offsets[row] + threadIdx.x; k < pb.offsets[row + 1]; k += blockDim.x) {
        push_bounds(k);
      }
    } else {
      // A side with exactly one infinite term can tighten the variable of that term only: the
      // thread that met the term pushes it, once when the same entry is single on both sides.
      const bool min_pushed = upper_side && min_count == 1 && thread_activity.min_owner >= 0;
      if (min_pushed) { push_bounds(thread_activity.min_owner); }
      if (lower_side && max_count == 1 && thread_activity.max_owner >= 0 &&
          !(min_pushed && thread_activity.max_owner == thread_activity.min_owner)) {
        push_bounds(thread_activity.max_owner);
      }
    }
    __syncthreads();  // warp_min_sum and warp_max_sum are reused by the next row
  }
}

// Step 3. Commits the next-round bounds of every collected variable that pass the update
// threshold and clears the next-round bounds. One thread per variable. It leaves in
// var_is_tightened what step 1 of the next round needs: not_tightened when the bounds did not
// change, else which bounds went from infinite to finite.
template <typename i_t, typename f_t>
__device__ void commit_next_round_bounds(const propagation_tolerances_t<f_t>& tolerances,
                                         const block_view_t<i_t, f_t>& fixing,
                                         block_state_t<i_t>& block_state)
{
  constexpr f_t inf = std::numeric_limits<f_t>::infinity();
  for (i_t i = threadIdx.x; i < block_state.n_tightened; i += blockDim.x) {
    const i_t var      = fixing.tightened_vars_list[i];
    const auto old_bnd = thrust::make_pair(fixing.lb[var], fixing.ub[var]);
    const auto bnd     = thrust::make_pair(max(thrust::get<0>(old_bnd), fixing.next_round_lb[var]),
                                       min(thrust::get<1>(old_bnd), fixing.next_round_ub[var]));
    fixing.next_round_lb[var] = -inf;
    fixing.next_round_ub[var] = inf;

    const auto commit = commit_bounds(tolerances, bnd, old_bnd);
    if (commit.infeasible) {
      block_state.infeasible = 1;
      continue;
    }
    if (!commit.lb_changed && !commit.ub_changed) {
      fixing.var_is_tightened[var] = not_tightened;
      continue;
    }
    const bool lb_finite = isinf(thrust::get<0>(old_bnd)) && !isinf(commit.lb);
    const bool ub_finite = isinf(thrust::get<1>(old_bnd)) && !isinf(commit.ub);
    if (lb_finite || ub_finite) {
      fixing.var_is_tightened[var] = lb_finite && ub_finite ? both_became_finite
                                     : lb_finite            ? lb_became_finite
                                                            : ub_became_finite;
    }
    fixing.lb[var]                                                 = commit.lb;
    fixing.ub[var]                                                 = commit.ub;
    fixing.changed_vars_list[atomicAdd(&block_state.n_changed, 1)] = var;
  }
}

// Step 4. Clears the flags of the rows on this round's list, so step 1 of the next round starts
// with all row flags 0. The variable flags are reset by steps 3 and 1.
template <typename i_t, typename f_t>
__device__ void clear_row_flags(const typename problem_t<i_t, f_t>::view_t& pb,
                                const block_view_t<i_t, f_t>& fixing,
                                const block_state_t<i_t>& block_state)
{
  for (i_t i = threadIdx.x; i < block_state.n_short_rows; i += blockDim.x) {
    fixing.row_affected[fixing.changed_rows_list[i]] = 0;
  }
  for (i_t i = threadIdx.x; i < block_state.n_long_rows; i += blockDim.x) {
    fixing.row_affected[fixing.changed_rows_list[pb.n_constraints - 1 - i]] = 0;
  }
}

// One block per fixing: block b propagates fixings[b] into part b of the result.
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
  const block_view_t<i_t, f_t> fixing{result.lb + var_begin,
                                      result.ub + var_begin,
                                      result.min_activity_finite_sum + row_begin,
                                      result.min_activity_infinite_count + row_begin,
                                      result.max_activity_finite_sum + row_begin,
                                      result.max_activity_infinite_count + row_begin,
                                      scratch.row_affected + row_begin,
                                      scratch.var_is_tightened + var_begin,
                                      scratch.changed_rows_list + row_begin,
                                      scratch.tightened_vars_list + var_begin,
                                      scratch.changed_vars_list + var_begin,
                                      scratch.next_round_lb + var_begin,
                                      scratch.next_round_ub + var_begin};

  // The fixing is the first bound change, committed like those of step 3: it is the only changed
  // variable of round 0, flagged with the bounds that went from infinite to finite.
  if (threadIdx.x == 0) {
    const auto fixed                        = fixings[fixing_index];
    const bool lb_finite                    = isinf(fixing.lb[fixed.variable]);
    const bool ub_finite                    = isinf(fixing.ub[fixed.variable]);
    fixing.var_is_tightened[fixed.variable] = lb_finite && ub_finite ? both_became_finite
                                              : lb_finite            ? lb_became_finite
                                              : ub_finite            ? ub_became_finite
                                                                     : tightened;
    fixing.lb[fixed.variable]               = fixed.value;
    fixing.ub[fixed.variable]               = fixed.value;
    fixing.changed_vars_list[0]             = fixed.variable;
    block_state.n_changed                   = 1;
    block_state.infeasible                  = 0;
  }
  __syncthreads();

  i_t status = propagator_t::round_limit;
  i_t round  = 0;
  while (round < max_rounds) {
    ++round;
    if (threadIdx.x == 0) {
      block_state.n_short_rows = 0;
      block_state.n_long_rows  = 0;
      block_state.n_tightened  = 0;
    }
    __syncthreads();

    collect_changed_rows<i_t, f_t>(pb, tolerances, fixing, block_state, long_row_threshold);
    __syncthreads();

    process_short_rows<i_t, f_t>(pb, tolerances, fixing, block_state);
    process_long_rows<i_t, f_t>(pb, tolerances, fixing, block_state);
    __syncthreads();

    if (block_state.infeasible) {
      status = propagator_t::infeasible;
      break;
    }

    // The changed_vars_list was consumed by step 1; step 3 refills it for the next round.
    if (threadIdx.x == 0) { block_state.n_changed = 0; }
    __syncthreads();
    commit_next_round_bounds<i_t, f_t>(tolerances, fixing, block_state);
    __syncthreads();
    if (block_state.infeasible) {
      status = propagator_t::infeasible;
      break;
    }
    if (block_state.n_changed == 0) {
      status = propagator_t::converged;
      break;
    }
    clear_row_flags<i_t, f_t>(pb, fixing, block_state);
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
    var_is_tightened_(std::size_t(max_fixings) * problem.n_variables,
                      problem.handle_ptr->get_stream()),
    changed_rows_list_(std::size_t(max_fixings) * problem.n_constraints,
                       problem.handle_ptr->get_stream()),
    tightened_vars_list_(std::size_t(max_fixings) * problem.n_variables,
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
  cuopt_expects(settings.max_rounds >= 0 && settings.long_row_threshold >= 0,
                error_type_t::ValidationError,
                "Invalid block-per-fixing propagation settings");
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
  for (std::size_t s = 0; s < std::size_t(n_fixings); ++s) {
    raft::copy(result.lb + s * n_vars, initial.lb, n_vars, stream);
    raft::copy(result.ub + s * n_vars, initial.ub, n_vars, stream);
    raft::copy(
      result.min_activity_finite_sum + s * n_rows, initial.min_activity_finite_sum, n_rows, stream);
    raft::copy(result.min_activity_infinite_count + s * n_rows,
               initial.min_activity_infinite_count,
               n_rows,
               stream);
    raft::copy(
      result.max_activity_finite_sum + s * n_rows, initial.max_activity_finite_sum, n_rows, stream);
    raft::copy(result.max_activity_infinite_count + s * n_rows,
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
  // All flags start at 0; each round clears the ones it set.
  thrust::fill_n(handle->get_thrust_policy(), row_affected_.begin(), n_fixings * n_rows, i_t(0));
  thrust::fill_n(
    handle->get_thrust_policy(), var_is_tightened_.begin(), n_fixings * n_vars, i_t(0));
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
                                                             var_is_tightened_.data(),
                                                             changed_rows_list_.data(),
                                                             tightened_vars_list_.data(),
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
