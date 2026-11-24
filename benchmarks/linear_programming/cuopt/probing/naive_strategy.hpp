/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

#pragma once

#include "probing_strategy.hpp"

#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>

namespace cuopt_benchmarks {

// CPU reference: naive_domain_propagator_t on a host copy of the root, one run per fixing.
// It keeps no row activities, so the activity part of its slots is left unset.
class naive_strategy_t : public probing_strategy_t {
 public:
  naive_strategy_t(const raft::handle_t* handle,
                   mip::propagation_tolerances_t<f_t> tolerances,
                   int max_rounds)
    : handle_(handle), tolerances_(tolerances), max_rounds_(max_rounds)
  {
  }
  std::string name() const override { return "naive"; }

  probing_timing_t run(const probing_root_t& root,
                       const std::vector<fixing_t>& fixings,
                       probing_results_t& results) override
  {
    const auto stream = handle_->get_stream();
    std::vector<i_t> status(fixings.size()), rounds(fixings.size());
    probing_timing_t timing;
    for (std::size_t s = 0; s < fixings.size(); ++s) {
      // The copy of the root is not propagation and is not timed.
      auto problem                       = root.host;
      problem.lower[fixings[s].variable] = fixings[s].value;
      problem.upper[fixings[s].variable] = fixings[s].value;

      const stopwatch_t watch;
      mip::naive_domain_propagator_t<i_t, f_t> propagator(problem, tolerances_);
      const auto result = propagator.propagate(max_rounds_);
      timing.propagation_seconds += watch.seconds();

      rounds[s] = result.rounds;
      status[s] = result.status == mip::propagation_status_t::infeasible    ? infeasible
                  : result.status == mip::propagation_status_t::round_limit ? round_limit
                                                                            : converged;
      raft::copy(results.lb.data() + s * results.n_variables,
                 problem.lower.data(),
                 results.n_variables,
                 stream);
      raft::copy(results.ub.data() + s * results.n_variables,
                 problem.upper.data(),
                 results.n_variables,
                 stream);
      handle_->sync_stream();  // the host vectors go out of scope
    }
    raft::copy(results.status.data(), status.data(), status.size(), stream);
    raft::copy(results.rounds.data(), rounds.data(), rounds.size(), stream);
    handle_->sync_stream();
    return timing;
  }

 private:
  const raft::handle_t* handle_;
  mip::propagation_tolerances_t<f_t> tolerances_;
  int max_rounds_;
};

}  // namespace cuopt_benchmarks
