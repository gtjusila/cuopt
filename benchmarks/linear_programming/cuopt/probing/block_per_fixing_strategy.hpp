/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

#pragma once

#include "probing_strategy.hpp"

#include <mip_heuristics/fix_and_propagate/block_per_fixing_propagation.cuh>

namespace cuopt_benchmarks {

// One kernel launch with one block per fixing (block_per_fixing_propagator_t). Setup time is
// the copy of the initial state into every fixing's result. Outside both timings: allocating
// the propagator's scratch memory and set_initial_state(), which depends on the root only.
class block_per_fixing_strategy_t : public probing_strategy_t {
 public:
  using propagator_t = mip::block_per_fixing_propagator_t<i_t, f_t>;

  block_per_fixing_strategy_t(mip::problem_t<i_t, f_t>& problem, propagator_t::settings_t settings)
    : problem_(problem), settings_(settings)
  {
  }
  std::string name() const override { return "block_per_fixing"; }

  probing_timing_t run(const probing_root_t& root,
                       const std::vector<fixing_t>& fixings,
                       probing_results_t& results) override
  {
    propagator_t propagator(problem_, static_cast<i_t>(fixings.size()), settings_);
    const propagator_t::result_t result{results.lb.data(),
                                        results.ub.data(),
                                        results.activities.min_sum.data(),
                                        results.activities.min_infinite_count.data(),
                                        results.activities.max_sum.data(),
                                        results.activities.max_infinite_count.data(),
                                        results.status.data(),
                                        results.rounds.data()};
    const propagator_t::initial_state_t initial{root.lb.data(),
                                                root.ub.data(),
                                                root.activities.min_sum.data(),
                                                root.activities.min_infinite_count.data(),
                                                root.activities.max_sum.data(),
                                                root.activities.max_infinite_count.data()};
    std::vector<propagator_t::fixing_t> propagator_fixings;
    for (const auto& fixing : fixings) {
      propagator_fixings.push_back({fixing.variable, fixing.value});
    }
    propagator.set_initial_state(initial);
    problem_.handle_ptr->sync_stream();

    probing_timing_t timing;
    const stopwatch_t setup_watch;
    propagator.setup(result, static_cast<i_t>(fixings.size()));
    timing.setup_seconds = setup_watch.seconds();

    const stopwatch_t watch;
    propagator.propagate(propagator_fixings, result);
    timing.propagation_seconds = watch.seconds();
    return timing;
  }

 private:
  mip::problem_t<i_t, f_t>& problem_;
  propagator_t::settings_t settings_;
};

}  // namespace cuopt_benchmarks
