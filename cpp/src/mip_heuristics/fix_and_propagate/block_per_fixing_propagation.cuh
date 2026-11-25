/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include "propagation_rules.cuh"

#include <mip_heuristics/problem/problem.cuh>
#include <utilities/type_2.hpp>

#include <rmm/device_uvector.hpp>

#include <vector>

namespace cuopt::mathematical_optimization::mip {

// Propagates many independent single-variable fixings from one initial state, in one kernel
// launch with one CUDA block per fixing.
//
// Every fixing has its own part of the result: a private copy of the initial bounds and row
// activities. Its block fixes the variable there and propagates incrementally, in rounds:
//   1. collect the rows that contain a variable whose bound changed in the previous round
//      (in the first round: the fixed variable);
//   2. recompute the activity of those rows from the fixing's bounds, and collect their
//      variables;
//   3. for each collected variable, derive its tightest bounds from those rows and store the
//      ones that pass the update threshold.
// The block stops when a round stores no bound (converged), a row cannot be satisfied or a
// variable's new bounds cross (infeasible), or after max_rounds rounds (round limit). On return
// the result holds the fixing's final bounds and activities; for an infeasible fixing it holds the
// state at detection.
//
// Rounds are Jacobi rounds as in bound_presolve_t: step 3 reads the activities of step 2 and
// each variable's own bounds from the start of the round. The numerical rules are those of
// propagation_rules.cuh. Work per round is proportional to the rows and columns the
// changed variables reach, not to the size of the problem.
//
// Threads: a warp handles one row or one column at a time, its 32 lanes striding over the
// entries. Rows longer than long_row_threshold are handled after the others, one at a time, by
// all threads of the block.
template <typename i_t, typename f_t>
class block_per_fixing_propagator_t {
 public:
  using f_t2 = typename type_2<f_t>::type;

  struct settings_t {
    i_t max_rounds{50};
    i_t threads_per_block{256};  // multiple of 32, at most 1024
    i_t long_row_threshold{1024};
  };

  struct fixing_t {
    i_t variable;
    f_t value;
  };

  enum status_t : i_t { converged = 0, infeasible = 1, round_limit = 2 };

  // Device arrays with the result of every fixing. Fixing s has the variables at
  // [s * n_variables, (s + 1) * n_variables) of lb and ub, the rows at [s * n_constraints,
  // (s + 1) * n_constraints) of the activities, and entry s of status and rounds. An activity is
  // {finite sum, number of infinite terms}.
  struct result_t {
    f_t* lb;
    f_t* ub;
    f_t2* min_activity;
    f_t2* max_activity;
    i_t* status;  // status_t per fixing
    i_t* rounds;  // rounds run per fixing
  };

  // Bounds and row activities every fixing starts from, typically a propagated root. The
  // activities must be those of the bounds.
  struct initial_state_t {
    const f_t* lb;
    const f_t* ub;
    const f_t2* min_activity;
    const f_t2* max_activity;
  };

  // Allocates the per-fixing scratch memory for up to max_fixings fixings. The problem is
  // referenced, not copied, and must outlive the propagator.
  block_per_fixing_propagator_t(problem_t<i_t, f_t>& problem,
                                i_t max_fixings,
                                settings_t settings = settings_t{});

  // Copies the initial state into the result of the first n_fixings fixings and clears the
  // scratch memory.
  // Must be called before every propagate().
  void setup(const initial_state_t& initial, const result_t& result, i_t n_fixings);

  // Propagates fixings[s] into its part s of result. Returns when the kernel has finished.
  void propagate(const std::vector<fixing_t>& fixings, const result_t& result);

 private:
  problem_t<i_t, f_t>* problem_;
  i_t max_fixings_;
  settings_t settings_;
  // naive_propagation_tolerances() of the problem's solver tolerances.
  propagation_tolerances_t<f_t> tolerances_;
  // Per fixing: 1 while a row / variable is on the current round's list, else 0.
  rmm::device_uvector<i_t> row_affected_;
  rmm::device_uvector<i_t> var_is_candidate_;
  // Per fixing: rows collected this round (short rows from the front, long rows from the back),
  // variables collected this round, and variables whose bounds changed in the previous round.
  rmm::device_uvector<i_t> rows_;
  rmm::device_uvector<i_t> candidates_;
  rmm::device_uvector<i_t> changed_;
};

}  // namespace cuopt::mathematical_optimization::mip
