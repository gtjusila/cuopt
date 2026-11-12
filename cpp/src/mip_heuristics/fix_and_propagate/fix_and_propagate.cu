/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "fix_and_propagate.cuh"

#include <mip_heuristics/mip_constants.hpp>
#include <mip_heuristics/problem/load_balanced_problem.cuh>
#include <presolve/load_balanced_bounds_presolve.cuh>

#include <raft/core/device_setter.hpp>
#include <raft/util/cudart_utils.hpp>

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
fix_and_propagate_t<i_t, f_t>::fix_and_propagate_t(problem_t<i_t, f_t>& problem,
                                                   mip_solver_context_t<i_t, f_t>& context)
  : problem(&problem),
    context_(context),
    d_bounds_(2 * problem.n_variables, problem.handle_ptr->get_stream())
{
  RAFT_CUDA_TRY(cudaGetDevice(&device_id_));
}

template <typename i_t, typename f_t>
fix_and_propagate_t<i_t, f_t>::~fix_and_propagate_t()
{
  stop();
}

template <typename i_t, typename f_t>
void fix_and_propagate_t<i_t, f_t>::start()
{
  if (task_started_) { return; }
  task_started_    = true;
  auto* task_token = &task_started_;

#pragma omp task default(none) priority(CUOPT_DEFAULT_TASK_PRIORITY) depend(out : *task_token)
  {
    this->run();
  }
}

template <typename i_t, typename f_t>
void fix_and_propagate_t<i_t, f_t>::run()
{
  raft::device_setter guard(device_id_);
  load_balanced_problem_t<i_t, f_t> lb_problem(*problem);
  load_balanced_bounds_presolve_t<i_t, f_t> propagation(lb_problem, context_);
  const auto termination = propagation.solve();
  raft::copy(d_bounds_.data(),
             propagation.vars_bnd.data(),
             propagation.vars_bnd.size(),
             problem->handle_ptr->get_stream());
  problem->handle_ptr->sync_stream();
  CUOPT_LOG_INFO(
    "[Fix and propagate] Initial propagation: termination %d, "
    "infeasible constraints %d, iterations %d",
    static_cast<int>(termination),
    propagation.infeas_constraints_count,
    propagation.solve_iter);
}

template <typename i_t, typename f_t>
void fix_and_propagate_t<i_t, f_t>::request_stop()
{
}

template <typename i_t, typename f_t>
void fix_and_propagate_t<i_t, f_t>::stop()
{
  if (!task_started_) { return; }
  request_stop();
  auto* task_token = &task_started_;
#pragma omp taskwait depend(in : *task_token)
  task_started_ = false;
}

#if MIP_INSTANTIATE_FLOAT
template class fix_and_propagate_t<int, float>;
#endif

#if MIP_INSTANTIATE_DOUBLE
template class fix_and_propagate_t<int, double>;
#endif

}  // namespace cuopt::mathematical_optimization::mip
