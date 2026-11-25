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

#include <thrust/fill.h>
#include <thrust/pair.h>
#include <cub/warp/warp_reduce.cuh>
#include <cuda/functional>

#include <cstddef>

namespace cuopt::mathematical_optimization::mip {
namespace block_per_fixing_detail {

constexpr int warp_size = 32;
constexpr int max_warps = 32;  // 1024 threads

// Reductions over the 32 lanes of a warp use cub::WarpReduce; the result is valid in lane 0
// only. Each warp of the block has its own temporary storage.
template <typename f_t>
using warp_reduce_t = cub::WarpReduce<f_t>;
template <typename f_t>
using warp_storage_t = typename warp_reduce_t<f_t>::TempStorage;

// Scratch memory of all fixings: what a block needs while it propagates, not part of the
// result. Fixing s owns [s * n, (s + 1) * n) of each array, with n the number
// of rows (row_affected, rows) or variables (var_is_candidate, candidates, changed).
template <typename i_t>
struct scratch_t {
  i_t* row_affected;
  i_t* var_is_candidate;
  i_t* rows;
  i_t* candidates;
  i_t* changed;
};

// The result and the scratch memory of the fixing a block propagates.
template <typename i_t, typename f_t>
struct fixing_view_t {
  using f_t2 = typename type_2<f_t>::type;
  f_t* lb;
  f_t* ub;
  f_t2* min_activity;
  f_t2* max_activity;
  // 1 while the row is on this round's `rows` list, else 0. Reset at the end of the round.
  i_t* row_affected;
  // 1 while the variable is on this round's `candidates` list, else 0. Reset at the end of the
  // round.
  i_t* var_is_candidate;
  i_t* rows;        // rows of this round: short ones from the front, long ones from the back
  i_t* candidates;  // variables of the rows of this round
  i_t* changed;     // variables whose bounds changed in the previous round
};

// Block-wide state in shared memory. The list sizes are advanced with atomicAdd by the threads
// that append; every thread reads them only after a __syncthreads().
template <typename i_t>
struct block_counters_t {
  i_t n_changed;
  i_t n_short_rows;
  i_t n_long_rows;
  i_t n_candidates;
  i_t infeasible;
};

// Minimum and maximum activity of a row, each {finite sum, number of infinite terms}.
template <typename f_t2>
struct row_activity_t {
  f_t2 min;
  f_t2 max;
};

// Sums the per-lane partial activities of the calling warp; the total is valid in lane 0 only.
template <typename f_t>
__device__ row_activity_t<typename type_2<f_t>::type> warp_sum_activity(
  warp_storage_t<f_t>& storage, row_activity_t<typename type_2<f_t>::type> activity)
{
  activity.min.x = warp_reduce_t<f_t>(storage).Sum(activity.min.x);
  activity.min.y = warp_reduce_t<f_t>(storage).Sum(activity.min.y);
  activity.max.x = warp_reduce_t<f_t>(storage).Sum(activity.max.x);
  activity.max.y = warp_reduce_t<f_t>(storage).Sum(activity.max.y);
  return activity;
}

// Step 1. Collects every row that contains a changed variable, once. One warp per changed
// variable; its lanes stride over the variable's column.
template <typename i_t, typename f_t>
__device__ void collect_changed_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                     const fixing_view_t<i_t, f_t>& fixing,
                                     block_counters_t<i_t>& counters,
                                     i_t long_row_threshold)
{
  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = warp; i < counters.n_changed; i += n_warps) {
    const i_t var = fixing.changed[i];
    for (i_t k = pb.reverse_offsets[var] + lane; k < pb.reverse_offsets[var + 1]; k += warp_size) {
      const i_t row = pb.reverse_constraints[k];
      // The first thread to flag the row appends it.
      if (atomicExch(&fixing.row_affected[row], 1) == 1) { continue; }
      const i_t row_length = pb.offsets[row + 1] - pb.offsets[row];
      if (row_length > long_row_threshold) {
        fixing.rows[pb.n_constraints - 1 - atomicAdd(&counters.n_long_rows, 1)] = row;
      } else {
        fixing.rows[atomicAdd(&counters.n_short_rows, 1)] = row;
      }
    }
  }
}

// Adds entry k of the constraint matrix to the activity of its row, and collects its variable
// as a candidate for a new bound, once.
template <typename i_t, typename f_t>
__device__ void add_row_entry(const typename problem_t<i_t, f_t>::view_t& pb,
                              const propagation_tolerances_t<f_t>& tolerances,
                              const fixing_view_t<i_t, f_t>& fixing,
                              block_counters_t<i_t>& counters,
                              i_t k,
                              row_activity_t<typename type_2<f_t>::type>& activity)
{
  const f_t coeff = pb.coefficients[k];
  if (!is_in_activity(coeff, tolerances)) { return; }
  const i_t var = pb.variables[k];
  add_activity_term(activity.min, min_act_of_var(coeff, fixing.lb[var], fixing.ub[var]));
  add_activity_term(activity.max, max_act_of_var(coeff, fixing.lb[var], fixing.ub[var]));
  if (can_deduce_bound(coeff, tolerances) && atomicExch(&fixing.var_is_candidate[var], 1) == 0) {
    fixing.candidates[atomicAdd(&counters.n_candidates, 1)] = var;
  }
}

// Stores the recomputed activity of a row and flags the fixing if the row cannot be satisfied.
template <typename i_t, typename f_t>
__device__ void store_row_activity(const typename problem_t<i_t, f_t>::view_t& pb,
                                   const propagation_tolerances_t<f_t>& tolerances,
                                   const fixing_view_t<i_t, f_t>& fixing,
                                   block_counters_t<i_t>& counters,
                                   i_t row,
                                   const row_activity_t<typename type_2<f_t>::type>& activity)
{
  fixing.min_activity[row] = activity.min;
  fixing.max_activity[row] = activity.max;
  const f_t cnst_lb        = pb.constraint_lower_bounds[row];
  const f_t cnst_ub        = pb.constraint_upper_bounds[row];
  const f_t row_tolerance =
    get_cstr_tolerance<i_t, f_t>(cnst_lb, cnst_ub, tolerances.absolute, tolerances.relative);
  if (is_row_infeasible(activity.min, activity.max, cnst_lb, cnst_ub, row_tolerance)) {
    counters.infeasible = 1;
  }
}

// Step 2, short rows. One warp per row; its lanes stride over the row's entries.
template <typename i_t, typename f_t>
__device__ void recompute_short_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                     const propagation_tolerances_t<f_t>& tolerances,
                                     const fixing_view_t<i_t, f_t>& fixing,
                                     block_counters_t<i_t>& counters,
                                     warp_storage_t<f_t>* warp_storage)
{
  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = warp; i < counters.n_short_rows; i += n_warps) {
    const i_t row = fixing.rows[i];
    row_activity_t<typename type_2<f_t>::type> activity{{0, 0}, {0, 0}};
    for (i_t k = pb.offsets[row] + lane; k < pb.offsets[row + 1]; k += warp_size) {
      add_row_entry(pb, tolerances, fixing, counters, k, activity);
    }
    activity = warp_sum_activity<f_t>(warp_storage[warp], activity);
    if (lane == 0) { store_row_activity(pb, tolerances, fixing, counters, row, activity); }
  }
}

// Step 2, long rows. One row at a time; all threads of the block stride over its entries.
// Called by every thread of the block: it contains __syncthreads().
template <typename i_t, typename f_t>
__device__ void recompute_long_rows(const typename problem_t<i_t, f_t>::view_t& pb,
                                    const propagation_tolerances_t<f_t>& tolerances,
                                    const fixing_view_t<i_t, f_t>& fixing,
                                    block_counters_t<i_t>& counters,
                                    warp_storage_t<f_t>* warp_storage)
{
  using f_t2 = typename type_2<f_t>::type;
  __shared__ row_activity_t<f_t2> warp_activity[max_warps];

  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = 0; i < counters.n_long_rows; ++i) {
    const i_t row = fixing.rows[pb.n_constraints - 1 - i];
    row_activity_t<f_t2> activity{{0, 0}, {0, 0}};
    for (i_t k = pb.offsets[row] + threadIdx.x; k < pb.offsets[row + 1]; k += blockDim.x) {
      add_row_entry(pb, tolerances, fixing, counters, k, activity);
    }
    activity = warp_sum_activity<f_t>(warp_storage[warp], activity);
    if (lane == 0) { warp_activity[warp] = activity; }
    __syncthreads();
    if (threadIdx.x == 0) {
      row_activity_t<f_t2> total{{0, 0}, {0, 0}};
      for (i_t w = 0; w < n_warps; ++w) {
        total.min.x += warp_activity[w].min.x;
        total.min.y += warp_activity[w].min.y;
        total.max.x += warp_activity[w].max.x;
        total.max.y += warp_activity[w].max.y;
      }
      store_row_activity(pb, tolerances, fixing, counters, row, total);
    }
    __syncthreads();
  }
}

// Step 3. Derives new bounds for every candidate variable from the rows of this round and
// stores the ones that pass the update threshold. One warp per variable; its lanes stride over
// the variable's column. A thread reads the bounds of its own variable only, so the bounds
// written here do not affect other candidates in the same round.
template <typename i_t, typename f_t>
__device__ void update_candidates(const typename problem_t<i_t, f_t>::view_t& pb,
                                  const propagation_tolerances_t<f_t>& tolerances,
                                  const fixing_view_t<i_t, f_t>& fixing,
                                  block_counters_t<i_t>& counters,
                                  warp_storage_t<f_t>* warp_storage)
{
  const i_t warp    = threadIdx.x / warp_size;
  const i_t lane    = threadIdx.x % warp_size;
  const i_t n_warps = blockDim.x / warp_size;
  for (i_t i = warp; i < counters.n_candidates; i += n_warps) {
    const i_t var      = fixing.candidates[i];
    const auto old_bnd = thrust::make_pair(fixing.lb[var], fixing.ub[var]);
    if (is_fixed(thrust::get<0>(old_bnd), thrust::get<1>(old_bnd), tolerances)) { continue; }
    const bool is_int = pb.variable_types[var] == var_t::INTEGER;

    auto bnd = old_bnd;
    for (i_t k = pb.reverse_offsets[var] + lane; k < pb.reverse_offsets[var + 1]; k += warp_size) {
      const i_t row = pb.reverse_constraints[k];
      if (!fixing.row_affected[row]) { continue; }  // not recomputed this round
      bnd = tighten_with_row<i_t, f_t>(tolerances,
                                       pb.reverse_coefficients[k],
                                       fixing.min_activity[row],
                                       fixing.max_activity[row],
                                       pb.constraint_lower_bounds[row],
                                       pb.constraint_upper_bounds[row],
                                       is_int,
                                       bnd,
                                       old_bnd);
    }
    // Tightest bounds over the warp; valid in lane 0, which commits them.
    thrust::get<0>(bnd) =
      warp_reduce_t<f_t>(warp_storage[warp]).Reduce(thrust::get<0>(bnd), cuda::maximum<>{});
    thrust::get<1>(bnd) =
      warp_reduce_t<f_t>(warp_storage[warp]).Reduce(thrust::get<1>(bnd), cuda::minimum<>{});
    if (lane != 0) { continue; }

    const auto commit = commit_bounds(tolerances, bnd, old_bnd);
    if (commit.infeasible) {
      counters.infeasible = 1;
      continue;
    }
    if (!commit.lb_changed && !commit.ub_changed) { continue; }
    fixing.lb[var]                                    = commit.lb;
    fixing.ub[var]                                    = commit.ub;
    fixing.changed[atomicAdd(&counters.n_changed, 1)] = var;
  }
}

// Step 4. Clears the flags of the rows and variables on this round's lists, so the next round
// starts with all flags 0.
template <typename i_t, typename f_t>
__device__ void clear_round_flags(const typename problem_t<i_t, f_t>::view_t& pb,
                                  const fixing_view_t<i_t, f_t>& fixing,
                                  const block_counters_t<i_t>& counters)
{
  for (i_t i = threadIdx.x; i < counters.n_short_rows; i += blockDim.x) {
    fixing.row_affected[fixing.rows[i]] = 0;
  }
  for (i_t i = threadIdx.x; i < counters.n_long_rows; i += blockDim.x) {
    fixing.row_affected[fixing.rows[pb.n_constraints - 1 - i]] = 0;
  }
  for (i_t i = threadIdx.x; i < counters.n_candidates; i += blockDim.x) {
    fixing.var_is_candidate[fixing.candidates[i]] = 0;
  }
}

// One block per fixing: block b propagates fixings[b] into part b of the result.
template <typename i_t, typename f_t>
__global__ void block_per_fixing_kernel(
  typename problem_t<i_t, f_t>::view_t pb,
  propagation_tolerances_t<f_t> tolerances,
  typename block_per_fixing_propagator_t<i_t, f_t>::result_t result,
  scratch_t<i_t> scratch,
  const typename block_per_fixing_propagator_t<i_t, f_t>::fixing_t* fixings,
  i_t max_rounds,
  i_t long_row_threshold)
{
  using propagator_t = block_per_fixing_propagator_t<i_t, f_t>;
  __shared__ block_counters_t<i_t> counters;
  __shared__ warp_storage_t<f_t> warp_storage[max_warps];

  const std::size_t fixing_index = blockIdx.x;
  const std::size_t var_begin    = fixing_index * pb.n_variables;
  const std::size_t row_begin    = fixing_index * pb.n_constraints;
  const fixing_view_t<i_t, f_t> fixing{result.lb + var_begin,
                                       result.ub + var_begin,
                                       result.min_activity + row_begin,
                                       result.max_activity + row_begin,
                                       scratch.row_affected + row_begin,
                                       scratch.var_is_candidate + var_begin,
                                       scratch.rows + row_begin,
                                       scratch.candidates + var_begin,
                                       scratch.changed + var_begin};

  // The fixing is the first bound change.
  if (threadIdx.x == 0) {
    const auto fixed          = fixings[fixing_index];
    fixing.lb[fixed.variable] = fixed.value;
    fixing.ub[fixed.variable] = fixed.value;
    fixing.changed[0]         = fixed.variable;
    counters.n_changed        = 1;
    counters.infeasible       = 0;
  }
  __syncthreads();

  i_t status = propagator_t::round_limit;
  i_t round  = 0;
  while (round < max_rounds) {
    ++round;
    if (threadIdx.x == 0) {
      counters.n_short_rows = 0;
      counters.n_long_rows  = 0;
      counters.n_candidates = 0;
    }
    __syncthreads();

    collect_changed_rows<i_t, f_t>(pb, fixing, counters, long_row_threshold);
    __syncthreads();

    recompute_short_rows<i_t, f_t>(pb, tolerances, fixing, counters, warp_storage);
    recompute_long_rows<i_t, f_t>(pb, tolerances, fixing, counters, warp_storage);
    __syncthreads();
    if (counters.infeasible) {
      status = propagator_t::infeasible;
      break;
    }

    // The changed list was consumed by step 1; step 3 refills it for the next round.
    if (threadIdx.x == 0) { counters.n_changed = 0; }
    __syncthreads();
    update_candidates<i_t, f_t>(pb, tolerances, fixing, counters, warp_storage);
    __syncthreads();
    if (counters.infeasible) {
      status = propagator_t::infeasible;
      break;
    }
    if (counters.n_changed == 0) {
      status = propagator_t::converged;
      break;
    }
    clear_round_flags<i_t, f_t>(pb, fixing, counters);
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
    var_is_candidate_(std::size_t(max_fixings) * problem.n_variables,
                      problem.handle_ptr->get_stream()),
    rows_(std::size_t(max_fixings) * problem.n_constraints, problem.handle_ptr->get_stream()),
    candidates_(std::size_t(max_fixings) * problem.n_variables, problem.handle_ptr->get_stream()),
    changed_(std::size_t(max_fixings) * problem.n_variables, problem.handle_ptr->get_stream())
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
void block_per_fixing_propagator_t<i_t, f_t>::setup(const initial_state_t& initial,
                                                    const result_t& result,
                                                    i_t n_fixings)
{
  cuopt_expects(n_fixings <= max_fixings_,
                error_type_t::ValidationError,
                "More fixings than the propagator was allocated for");
  const auto* handle       = problem_->handle_ptr;
  const auto stream        = handle->get_stream();
  const std::size_t n_vars = problem_->n_variables;
  const std::size_t n_rows = problem_->n_constraints;
  for (std::size_t s = 0; s < std::size_t(n_fixings); ++s) {
    raft::copy(result.lb + s * n_vars, initial.lb, n_vars, stream);
    raft::copy(result.ub + s * n_vars, initial.ub, n_vars, stream);
    raft::copy(result.min_activity + s * n_rows, initial.min_activity, n_rows, stream);
    raft::copy(result.max_activity + s * n_rows, initial.max_activity, n_rows, stream);
  }
  // All flags start at 0; each round clears the ones it set.
  thrust::fill_n(handle->get_thrust_policy(), row_affected_.begin(), n_fixings * n_rows, i_t(0));
  thrust::fill_n(
    handle->get_thrust_policy(), var_is_candidate_.begin(), n_fixings * n_vars, i_t(0));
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

  const block_per_fixing_detail::scratch_t<i_t> scratch{row_affected_.data(),
                                                        var_is_candidate_.data(),
                                                        rows_.data(),
                                                        candidates_.data(),
                                                        changed_.data()};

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
