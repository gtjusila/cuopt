/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

#pragma once

#include "probing_strategy.hpp"

#include <presolve/bounds_presolve.cuh>

#include <limits>

namespace cuopt_benchmarks {

// Sequential probing: one bound_presolve_t::solve call per fixing. The device problem must hold
// the root bounds, which every call reloads.
class sequential_strategy_t : public probing_strategy_t {
 public:
  sequential_strategy_t(mip::problem_t<i_t, f_t>& problem,
                        mip::bound_presolve_t<i_t, f_t>& bp,
                        int max_rounds)
    : problem_(problem), bp_(bp), max_rounds_(max_rounds)
  {
  }
  std::string name() const override { return "sequential"; }

  probing_timing_t run(const probing_root_t&,
                       const std::vector<fixing_t>& fixings,
                       probing_results_t& results) override
  {
    const auto* handle           = problem_.handle_ptr;
    const auto stream            = handle->get_stream();
    bp_.settings.time_limit      = std::numeric_limits<f_t>::infinity();
    bp_.settings.iteration_limit = max_rounds_;
    std::vector<i_t> status(fixings.size()), rounds(fixings.size());
    probing_timing_t timing;
    for (std::size_t s = 0; s < fixings.size(); ++s) {
      handle->sync_stream();
      const stopwatch_t watch;
      const auto termination =
        bp_.solve(problem_, fixings[s].value, fixings[s].value, fixings[s].variable);
      handle->sync_stream();
      timing.propagation_seconds += watch.seconds();

      rounds[s] = bp_.solve_iter;
      status[s] = bp_.infeas_constraints_count > 0                               ? infeasible
                  : termination == mip::termination_criterion_t::ITERATION_LIMIT ? round_limit
                                                                                 : converged;
      results.save(s, bp_.upd, *problem_.handle_ptr);
    }
    raft::copy(results.status.data(), status.data(), status.size(), stream);
    raft::copy(results.rounds.data(), rounds.data(), rounds.size(), stream);
    handle->sync_stream();
    return timing;
  }

 private:
  mip::problem_t<i_t, f_t>& problem_;
  mip::bound_presolve_t<i_t, f_t>& bp_;
  int max_rounds_;
};

}  // namespace cuopt_benchmarks
