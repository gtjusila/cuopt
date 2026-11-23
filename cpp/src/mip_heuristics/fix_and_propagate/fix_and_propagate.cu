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
fix_and_propagate_t<i_t, f_t>::fix_and_propagate_t(problem_t<i_t, f_t>& problem)
  : problem(&problem), d_bounds_(2 * problem.n_variables, problem.handle_ptr->get_stream())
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
  // Use fp_fom's tolerances and minimum continuous-domain reduction for this heuristic.
  // Feasibility and integrality live on this heuristic's own copy of the problem, so the
  // shared propagator and its other callers keep their defaults.
  load_balanced_problem_t<i_t, f_t> lb_problem(*problem);
  lb_problem.tolerances.absolute_tolerance    = f_t{1e-5};
  lb_problem.tolerances.relative_tolerance    = f_t{0};
  lb_problem.tolerances.integrality_tolerance = f_t{1e-5};
  using propagator_t                          = load_balanced_bounds_presolve_t<i_t, f_t>;
  typename propagator_t::settings_t settings;
  settings.bound_update_tolerance   = f_t{1e-5};
  settings.zero_tolerance           = f_t{1e-9};
  settings.min_continuous_reduction = f_t{0.1};
  propagator_t propagation(lb_problem, settings);
  const auto termination = propagation.solve();
  raft::copy(d_bounds_.data(),
             propagation.vars_bnd.data(),
             propagation.vars_bnd.size(),
             problem->handle_ptr->get_stream());
  problem->handle_ptr->sync_stream();
  CUOPT_LOG_INFO(
    "[Fix and propagate] Initial propagation: termination %s, "
    "infeasible constraints %d, rounds %d",
    termination_criterion_to_string(termination),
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
