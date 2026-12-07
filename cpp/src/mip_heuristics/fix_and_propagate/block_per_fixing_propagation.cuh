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

#include <cstdint>
#include <vector>

namespace cuopt::mathematical_optimization::mip {

// Propagates many independent single-variable fixings from one initial state, in one kernel
// launch with one CUDA block per fixing.
//
// Every fixing has its own part of the result: a private copy of the initial bounds and row
// activities. Its block fixes the variable there and propagates in rounds:
//   1. collect the rows that contain a variable whose bound changed in the previous round (in
//      the first round: the fixed variable), and take one off the stored infinite count of every
//      row side where such a bound went from infinite to finite, so the counts are those of the
//      current bounds;
//   2. for each collected row, find its useful sides: a side is useful when its bound is finite
//      and its activity has at most one infinite term by the stored counts (the upper side works
//      with the minimum activity, the lower side with the maximum activity). A row without a
//      useful side can do nothing and is not read. Otherwise sum the finite terms of the useful
//      sides' activities at the fixing's bounds, one activity or both; the thread that meets the
//      single infinite term of a side knows its entry. Then push the bounds the row implies: to
//      every variable of the row when a side that can tighten has no infinite term, to the
//      variable of the infinite term when it has exactly one. A pushed bound is merged into the
//      variable's next-round bounds with an atomic minimum / maximum, and a variable is collected
//      when it receives a bound tighter than its current one;
//   3. for each collected variable, store its next-round bounds if they pass the update threshold,
//      noting which bounds went from infinite to finite for step 1 of the next round.
// The block stops when a round stores no bound (converged), a row cannot be satisfied or a
// variable's new bounds cross (infeasible), or after max_rounds rounds (round limit). On return
// the result holds the fixing's final bounds and infinite counts; for an infeasible fixing it
// holds the state at detection. A finite sum in the result is the row's current one only where
// step 2 last found that side useful; elsewhere it is the initial sum or an earlier round's.
//
// Rounds are Jacobi rounds as in bound_presolve_t: step 2 reads each variable's bounds from the
// start of the round. The numerical rules are those of propagation_rules.cuh. Work per round is
// proportional to the rows the changed variables reach, not to the size of the problem.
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
  // (s + 1) * n_constraints) of the activities, and entry s of status and rounds. Each side of
  // an activity is two arrays: the sum of the finite terms and the number of infinite terms.
  // The finite sums are not kept current for every row side: see the description above.
  struct result_t {
    f_t* lb;
    f_t* ub;
    f_t* min_activity_finite_sum;
    i_t* min_activity_infinite_count;
    f_t* max_activity_finite_sum;
    i_t* max_activity_infinite_count;
    i_t* status;  // status_t per fixing
    i_t* rounds;  // rounds run per fixing
  };

  // Bounds and row activities every fixing starts from, typically a propagated root. The
  // activities must be those of the bounds.
  struct initial_state_t {
    const f_t* lb;
    const f_t* ub;
    const f_t* min_activity_finite_sum;
    const i_t* min_activity_infinite_count;
    const f_t* max_activity_finite_sum;
    const i_t* max_activity_infinite_count;
  };

  // Allocates the per-fixing scratch memory for up to max_fixings fixings. The problem is
  // referenced, not copied, and must outlive the propagator.
  block_per_fixing_propagator_t(problem_t<i_t, f_t>& problem,
                                i_t max_fixings,
                                settings_t settings = settings_t{});

  // Sets the state every fixing starts from. The arrays are referenced, not copied, and must
  // stay unchanged while the state is in use. Must be called before the first setup().
  void set_initial_state(const initial_state_t& initial);

  // Copies the initial state into the result of the first n_fixings fixings and prepares the
  // scratch memory.
  // Must be called before every propagate().
  void setup(const result_t& result, i_t n_fixings);

  // Propagates fixings[s] into its part s of result. Returns when the kernel has finished.
  void propagate(const std::vector<fixing_t>& fixings, const result_t& result);

 private:
  problem_t<i_t, f_t>* problem_;
  i_t max_fixings_;
  settings_t settings_;
  // naive_propagation_tolerances() of the problem's solver tolerances.
  propagation_tolerances_t<f_t> tolerances_;
  using bool_t = i_t;  // a flag, stored as i_t for atomicExch
  // Per fixing: 1 while a row is on the current round's list, else 0.
  rmm::device_uvector<bool_t> row_affected_;
  // Per fixing: the state of a variable in the current round.
  rmm::device_uvector<i_t> var_state_;
  // Per fixing: rows collected this round (short rows from the front, long rows from the back),
  // variables collected this round, and variables whose bounds changed in the previous round.
  rmm::device_uvector<i_t> changed_rows_list_;
  rmm::device_uvector<i_t> candidate_vars_list_;
  rmm::device_uvector<i_t> changed_vars_list_;
  // Per fixing and variable: tightest bounds pushed this round, -inf / +inf outside a round.
  rmm::device_uvector<f_t> next_round_lb_;
  rmm::device_uvector<f_t> next_round_ub_;
  // The state every fixing starts from.
  initial_state_t initial_{};
};

}  // namespace cuopt::mathematical_optimization::mip
