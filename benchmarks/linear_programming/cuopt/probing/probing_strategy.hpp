/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

#pragma once

// Interface of the probing test harness (run_probing_harness.cu).
//
// The use case: from one propagated root, fix one binary, propagate, return to the root, repeat.
// A strategy is one way of evaluating a list of such fixings. Every strategy gets the same root
// and the same fixings, writes each fixing's final state into its slot of the results, and
// returns how long that took.

#include <mip_heuristics/fix_and_propagate/block_per_fixing_propagation.cuh>
#include <mip_heuristics/fix_and_propagate/fix_and_propagate_cpu_reference.cuh>
#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <presolve/bounds_update_data.cuh>
#include <utilities/type_2.hpp>

#include <raft/util/cudart_utils.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

namespace cuopt_benchmarks {

using i_t     = int;
using f_t     = double;
using f_t2    = cuopt::type_2<f_t>::type;
namespace mip = cuopt::mathematical_optimization::mip;

// One probe: variable fixed to value, everything else at the root.
struct fixing_t {
  i_t variable;
  f_t value;
};

enum probe_status_t : i_t { converged = 0, infeasible = 1, round_limit = 2 };

// Row activities of one or more slots, on the device, in the layout of
// block_per_fixing_propagator_t: per side the sum of the finite terms and the encoded infinite
// terms (mip::infinite_term_count). Slot s occupies [s * n_constraints, (s + 1) * n_constraints).
struct activities_t {
  activities_t(std::size_t n, cuda::stream_ref stream)
    : min_sum(n, stream), min_infinite(n, stream), max_sum(n, stream), max_infinite(n, stream)
  {
  }

  rmm::device_uvector<f_t> min_sum;
  rmm::device_uvector<i_t> min_infinite;
  rmm::device_uvector<f_t> max_sum;
  rmm::device_uvector<i_t> max_infinite;
};

// Stores the activities {finite sum, number of infinite terms} of n_slots consecutive slots, as
// bound_presolve_t keeps them, into activities from slot first_slot on. The sums are kept; the
// infinite terms are encoded from the slot's bounds lb, ub with the propagator's rule, which also
// finds the entry of a single infinite term. Returns the number of rows whose count from the
// bounds differs from the given one: activities of a propagation that stopped before converging
// can be older than its final bounds.
inline std::size_t encode_activities(mip::problem_t<i_t, f_t>& problem,
                                     const f_t* lb,
                                     const f_t* ub,
                                     const f_t2* min_activity,
                                     const f_t2* max_activity,
                                     std::size_t n_slots,
                                     activities_t& activities,
                                     std::size_t first_slot)
{
  const auto stream        = problem.handle_ptr->get_stream();
  const auto pb            = problem.view();
  const auto tolerances    = mip::naive_propagation_tolerances<f_t>(problem.tolerances);
  const std::size_t n_rows = problem.n_constraints;
  const std::size_t n_vars = problem.n_variables;
  f_t* min_sum             = activities.min_sum.data() + first_slot * n_rows;
  i_t* min_infinite        = activities.min_infinite.data() + first_slot * n_rows;
  f_t* max_sum             = activities.max_sum.data() + first_slot * n_rows;
  i_t* max_infinite        = activities.max_infinite.data() + first_slot * n_rows;
  rmm::device_scalar<unsigned long long> mismatches(stream);
  mismatches.set_value_to_zero_async(stream);
  unsigned long long* n_mismatches = mismatches.data();
  thrust::for_each(problem.handle_ptr->get_thrust_policy(),
                   thrust::counting_iterator<std::size_t>(0),
                   thrust::counting_iterator<std::size_t>(n_slots * n_rows),
                   [=] __device__(std::size_t i) {
                     const std::size_t slot = i / n_rows;
                     const i_t row          = static_cast<i_t>(i % n_rows);
                     const f_t* slot_lb     = lb + slot * n_vars;
                     const f_t* slot_ub     = ub + slot * n_vars;
                     i_t min_inf            = mip::no_infinite_term<i_t>;
                     i_t max_inf            = mip::no_infinite_term<i_t>;
                     for (i_t k = pb.offsets[row]; k < pb.offsets[row + 1]; ++k) {
                       const f_t coeff = pb.coefficients[k];
                       if (!mip::is_in_activity(coeff, tolerances)) { continue; }
                       const i_t var = pb.variables[k];
                       if (isinf(mip::min_act_of_var(coeff, slot_lb[var], slot_ub[var]))) {
                         min_inf = mip::combine_infinite_terms(min_inf, k);
                       }
                       if (isinf(mip::max_act_of_var(coeff, slot_lb[var], slot_ub[var]))) {
                         max_inf = mip::combine_infinite_terms(max_inf, k);
                       }
                     }
                     min_sum[i]      = min_activity[i].x;
                     min_infinite[i] = min_inf;
                     max_sum[i]      = max_activity[i].x;
                     max_infinite[i] = max_inf;
                     if (mip::infinite_term_count(min_inf) != i_t(min_activity[i].y) ||
                         mip::infinite_term_count(max_inf) != i_t(max_activity[i].y)) {
                       atomicAdd(n_mismatches, 1ull);
                     }
                   });
  return mismatches.value(stream);
}

// The inverse layout change: activities {finite sum, number of infinite terms} of n entries,
// for propagators that keep that layout.
inline void decode_activities(const activities_t& activities,
                              std::size_t first,
                              std::size_t n,
                              f_t2* min_activity,
                              f_t2* max_activity,
                              const raft::handle_t& handle)
{
  const f_t* min_sum      = activities.min_sum.data() + first;
  const i_t* min_infinite = activities.min_infinite.data() + first;
  const f_t* max_sum      = activities.max_sum.data() + first;
  const i_t* max_infinite = activities.max_infinite.data() + first;
  thrust::for_each(handle.get_thrust_policy(),
                   thrust::counting_iterator<std::size_t>(0),
                   thrust::counting_iterator<std::size_t>(n),
                   [=] __device__(std::size_t i) {
                     min_activity[i] = {min_sum[i], f_t(mip::infinite_term_count(min_infinite[i]))};
                     max_activity[i] = {max_sum[i], f_t(mip::infinite_term_count(max_infinite[i]))};
                   });
}

// The propagated root every fixing starts from.
struct probing_root_t {
  // Host copy of the problem with the root bounds.
  const mip::propagation_problem_t<i_t, f_t>& host;
  // Root bounds and the row activities of those bounds, on the device.
  rmm::device_uvector<f_t> lb;
  rmm::device_uvector<f_t> ub;
  activities_t activities;
};

// Final state of every fixing, on the device. Slot s occupies [s * n, (s + 1) * n) of each
// array, with n the number of variables (bounds) or rows (activities).
struct probing_results_t {
  probing_results_t(std::size_t n_fixings,
                    std::size_t n_variables,
                    std::size_t n_constraints,
                    cuda::stream_ref stream)
    : n_fixings(n_fixings),
      n_variables(n_variables),
      n_constraints(n_constraints),
      lb(n_fixings * n_variables, stream),
      ub(n_fixings * n_variables, stream),
      activities(n_fixings * n_constraints, stream),
      status(n_fixings, stream),
      rounds(n_fixings, stream)
  {
  }

  static double gigabytes(std::size_t n_fixings, std::size_t n_variables, std::size_t n_constraints)
  {
    return n_fixings *
           (2.0 * n_variables * sizeof(f_t) + 2.0 * n_constraints * (sizeof(f_t) + sizeof(i_t))) /
           1e9;
  }

  // Copies the bounds and activities a GPU propagator ended with into a slot.
  void save(std::size_t slot,
            const mip::bounds_update_data_t<i_t, f_t>& upd,
            mip::problem_t<i_t, f_t>& problem)
  {
    const auto stream = problem.handle_ptr->get_stream();
    raft::copy(lb.data() + slot * n_variables, upd.lb.data(), n_variables, stream);
    raft::copy(ub.data() + slot * n_variables, upd.ub.data(), n_variables, stream);
    stale_activity_rows += encode_activities(problem,
                                             upd.lb.data(),
                                             upd.ub.data(),
                                             upd.min_activity.data(),
                                             upd.max_activity.data(),
                                             1,
                                             activities,
                                             slot);
  }

  std::size_t n_fixings;
  std::size_t n_variables;
  std::size_t n_constraints;
  rmm::device_uvector<f_t> lb;
  rmm::device_uvector<f_t> ub;
  activities_t activities;
  rmm::device_uvector<i_t> status;  // probe_status_t
  rmm::device_uvector<i_t> rounds;
  // Rows whose saved activity counts more or fewer infinite terms than the slot's bounds give
  // (encode_activities).
  std::size_t stale_activity_rows{0};
};

struct probing_timing_t {
  // Time to evaluate all fixings. Copying a result into its slot is not counted when the
  // strategy would not otherwise keep it.
  double propagation_seconds{0};
  // Preparation that depends on the number of fixings and is not propagation.
  double setup_seconds{0};
};

class probing_strategy_t {
 public:
  virtual ~probing_strategy_t()                            = default;
  virtual std::string name() const                         = 0;
  virtual probing_timing_t run(const probing_root_t& root,
                               const std::vector<fixing_t>& fixings,
                               probing_results_t& results) = 0;
};

// Stopwatch for the strategies.
class stopwatch_t {
 public:
  stopwatch_t() : start_(std::chrono::steady_clock::now()) {}
  double seconds() const
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  }

 private:
  std::chrono::steady_clock::time_point start_;
};

}  // namespace cuopt_benchmarks
