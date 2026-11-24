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

#include <mip_heuristics/fix_and_propagate/fix_and_propagate_cpu_reference.cuh>
#include <presolve/bounds_update_data.cuh>
#include <utilities/type_2.hpp>

#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>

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

// The propagated root every fixing starts from.
struct probing_root_t {
  // Host copy of the problem with the root bounds.
  const mip::propagation_problem_t<i_t, f_t>& host;
  // Root bounds and the row activities of those bounds, on the device. An activity is
  // {finite sum, number of infinite terms}.
  rmm::device_uvector<f_t> lb;
  rmm::device_uvector<f_t> ub;
  rmm::device_uvector<f_t2> min_activity;
  rmm::device_uvector<f_t2> max_activity;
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
      min_activity(n_fixings * n_constraints, stream),
      max_activity(n_fixings * n_constraints, stream),
      status(n_fixings, stream),
      rounds(n_fixings, stream)
  {
  }

  static double gigabytes(std::size_t n_fixings, std::size_t n_variables, std::size_t n_constraints)
  {
    return n_fixings * (2.0 * n_variables * sizeof(f_t) + 2.0 * n_constraints * sizeof(f_t2)) / 1e9;
  }

  // Copies the bounds and activities a GPU propagator ended with into a slot.
  void save(std::size_t slot,
            const mip::bounds_update_data_t<i_t, f_t>& upd,
            cuda::stream_ref stream)
  {
    raft::copy(lb.data() + slot * n_variables, upd.lb.data(), n_variables, stream);
    raft::copy(ub.data() + slot * n_variables, upd.ub.data(), n_variables, stream);
    raft::copy(
      min_activity.data() + slot * n_constraints, upd.min_activity.data(), n_constraints, stream);
    raft::copy(
      max_activity.data() + slot * n_constraints, upd.max_activity.data(), n_constraints, stream);
  }

  std::size_t n_fixings;
  std::size_t n_variables;
  std::size_t n_constraints;
  rmm::device_uvector<f_t> lb;
  rmm::device_uvector<f_t> ub;
  rmm::device_uvector<f_t2> min_activity;
  rmm::device_uvector<f_t2> max_activity;
  rmm::device_uvector<i_t> status;  // probe_status_t
  rmm::device_uvector<i_t> rounds;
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
