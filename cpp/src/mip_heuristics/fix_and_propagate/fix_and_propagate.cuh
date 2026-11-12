/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <raft/core/device_span.hpp>
#include <rmm/device_uvector.hpp>

namespace cuopt::mathematical_optimization::mip {

// The input problem and context must outlive this object and its asynchronous work.
// Call start()/stop() from the same OpenMP task, as for early_gpufj_t.
// Propagated bounds are owned by this object; the input problem is unchanged.
template <typename i_t, typename f_t>
class fix_and_propagate_t {
 public:
  fix_and_propagate_t(problem_t<i_t, f_t>& problem, mip_solver_context_t<i_t, f_t>& context);
  ~fix_and_propagate_t();

  static constexpr const char* name() { return "Fix and propagate"; }

  void start();
  // Initial propagation uses the propagator time limit; cancellation is a no-op.
  void request_stop();
  void stop();

  // Read after stop(); flat lower/upper pairs in original variable order.
  raft::device_span<const f_t> propagated_bounds() const
  {
    return {d_bounds_.data(), d_bounds_.size()};
  }

 private:
  void run();

  int device_id_{0};
  problem_t<i_t, f_t>* problem;
  mip_solver_context_t<i_t, f_t>& context_;
  rmm::device_uvector<f_t> d_bounds_;
  bool task_started_{false};
};

}  // namespace cuopt::mathematical_optimization::mip
