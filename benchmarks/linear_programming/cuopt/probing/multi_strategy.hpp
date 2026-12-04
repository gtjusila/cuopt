/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

#pragma once

#include "probing_strategy.hpp"

#include <presolve/multi_probe.cuh>

#include <limits>
#include <tuple>
#include <utility>

namespace cuopt_benchmarks {

// Sequential multi probing: multi_probe_t::solve_for_interval, the call the probing cache
// makes, propagates two fixings of one variable together. Consecutive fixings of the same
// variable share a call; a fixing without such a partner is probed alone. Set up like the
// probing cache's multi_probe_t objects (compute_stats on). The device problem must hold the
// root bounds.
class multi_strategy_t : public probing_strategy_t {
 public:
  multi_strategy_t(mip::problem_t<i_t, f_t>& problem,
                   mip::mip_solver_context_t<i_t, f_t>& context,
                   int max_rounds)
    : problem_(problem), multi_(context)
  {
    multi_.resize(problem);
    multi_.compute_stats            = true;
    multi_.settings.time_limit      = std::numeric_limits<f_t>::infinity();
    multi_.settings.iteration_limit = max_rounds;
  }
  std::string name() const override { return "multi"; }

  probing_timing_t run(const probing_root_t&,
                       const std::vector<fixing_t>& fixings,
                       probing_results_t& results) override
  {
    const auto* handle = problem_.handle_ptr;
    const auto stream  = handle->get_stream();
    // The call reports no rounds per fixing; they stay 0.
    std::vector<i_t> status(fixings.size()), rounds(fixings.size(), 0);
    probing_timing_t timing;
    for (std::size_t s = 0; s < fixings.size();) {
      const bool paired  = s + 1 < fixings.size() && fixings[s + 1].variable == fixings[s].variable;
      const auto& first  = fixings[s];
      const auto& second = paired ? fixings[s + 1] : fixings[s];
      const std::tuple<i_t, std::pair<f_t, f_t>, std::pair<f_t, f_t>> intervals{
        first.variable, {first.value, first.value}, {second.value, second.value}};

      handle->sync_stream();
      const stopwatch_t watch;
      const auto termination = multi_.solve_for_interval(problem_, intervals, handle);
      handle->sync_stream();
      timing.propagation_seconds += watch.seconds();

      const bool limit = termination == mip::termination_criterion_t::ITERATION_LIMIT;
      status[s]        = multi_.infeas_constraints_count_0 > 0 ? infeasible
                         : limit                               ? round_limit
                                                               : converged;
      results.save(s, multi_.upd_0, *problem_.handle_ptr);
      if (paired) {
        status[s + 1] = multi_.infeas_constraints_count_1 > 0 ? infeasible
                        : limit                               ? round_limit
                                                              : converged;
        results.save(s + 1, multi_.upd_1, *problem_.handle_ptr);
      }
      s += paired ? 2 : 1;
    }
    raft::copy(results.status.data(), status.data(), status.size(), stream);
    raft::copy(results.rounds.data(), rounds.data(), rounds.size(), stream);
    handle->sync_stream();
    return timing;
  }

 private:
  mip::problem_t<i_t, f_t>& problem_;
  mip::multi_probe_t<i_t, f_t> multi_;
};

}  // namespace cuopt_benchmarks
