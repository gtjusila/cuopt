/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuopt/mathematical_optimization/mip/solver_settings.hpp>
#include <cuopt/mathematical_optimization/optimization_problem_interface.hpp>

#include <cstdint>
#include <vector>

namespace cuopt::mathematical_optimization::mip {

template <typename i_t, typename f_t>
struct mip_solver_context_t;

template <typename i_t, typename f_t>
class problem_t;

template <typename i_t, typename f_t>
class solution_t;

// Host CSR model: row_lower <= A * x <= row_upper, lower <= x <= upper.
template <typename i_t, typename f_t>
struct propagation_problem_t {
  std::vector<i_t> offsets, variables;
  std::vector<f_t> coefficients, row_lower, row_upper, lower, upper;
  std::vector<var_t> types;

  i_t n_constraints() const { return static_cast<i_t>(row_lower.size()); }
  i_t n_variables() const { return static_cast<i_t>(lower.size()); }
};

// Match the load-balanced GPU defaults while keeping each numerical role separate.
template <typename f_t>
struct propagation_tolerances_t {
  using solver_tolerances_t = typename mip_solver_settings_t<int, f_t>::tolerances_t;
  f_t absolute{solver_tolerances_t{}.absolute_tolerance};
  f_t relative{solver_tolerances_t{}.relative_tolerance};
  f_t integrality{solver_tolerances_t{}.integrality_tolerance};
  f_t bound_update{f_t{1000} * absolute};
  // Naive propagator treats a variable as fixed when upper - lower < zero; the CPU reference
  // ignores it.
  f_t zero{integrality};
  // Naive propagator only. Continuous updates must also exceed this fraction of the domain
  // width, so a continuous variable with an infinite bound is never tightened; 0 disables.
  f_t min_continuous_reduction{0};
  // Naive propagator only. A coefficient with |a| < coefficient_zero is treated as absent from
  // its row; 0 keeps every nonzero coefficient.
  f_t coefficient_zero{f_t{1e-9}};
  // Naive propagator only. A coefficient with |a| <= min_deduction_coefficient still counts in
  // the row activity but derives no bound for its variable: dividing the rounding error of the
  // activity by a small coefficient can exceed the integrality tolerance. 0 disables.
  f_t min_deduction_coefficient{f_t{1e-5}};
  // Naive propagator and CPU reference. A candidate bound with |bound| > max_candidate_bound is
  // discarded before integer rounding and before it is merged with the current bound, mirroring
  // the semi_continuous_big_m guard of bound_presolve_t (which instead checks the merged bound).
  // Such bounds typically come from cancellation in rows with huge activities. 0 disables.
  f_t max_candidate_bound{0};
};

enum class propagation_status_t { converged, infeasible, round_limit };

struct propagation_result_t {
  propagation_status_t status;
  int rounds{0};
  int bound_changes{0};
  // Accepted lower/upper bound updates, including a final zero-update round.
  std::vector<int> bound_changes_per_round;
  std::int64_t rows_processed{0};
  // CSR entries scanned when initializing/rebuilding activities or residual fallbacks.
  std::int64_t activity_entries_scanned{0};
  // Changed variable contributions applied to cached row activities.
  std::int64_t activity_updates{0};
};

enum class fixing_status_t {
  solution_found,
  search_exhausted,
  backtrack_limit,
  infeasible,
  round_limit,
  unfixed_integer,
  completion_failed,
  interrupted
};

struct fixing_settings_t {
  int max_backtracks{32};
};

struct fixing_pass_t {
  int pinned_variable{-1};
  double pinned_value{0};
  int decisions{0};
  // Trail-based backtracking preserves ancestors without replaying decisions.
  int replayed_decisions{0};
  int depth{0};
  propagation_result_t propagation{propagation_status_t::converged};
  bool leaf{false};
  int unfixed_integers{0};
  bool completed{false};
  double objective{0};
  double propagation_seconds{0};
  double lp_seconds{0};
};

struct fixing_result_t {
  fixing_status_t status{fixing_status_t::search_exhausted};
  int leaves{0};
  int backtracks{0};
  std::vector<fixing_pass_t> passes;
};

// Algorithm 1 of https://arxiv.org/abs/2009.07785. Tightens host bounds in place.
template <typename i_t, typename f_t>
propagation_result_t propagate_domains_cpu(propagation_problem_t<i_t, f_t>& problem,
                                           int max_rounds                           = 1000,
                                           propagation_tolerances_t<f_t> tolerances = {});

// Explicit scalar tolerance retains the strict reference behavior for every role.
template <typename i_t, typename f_t>
propagation_result_t propagate_domains_cpu(propagation_problem_t<i_t, f_t>& problem,
                                           int max_rounds,
                                           f_t tolerance);

template <typename i_t, typename f_t>
propagation_problem_t<i_t, f_t> copy_propagation_problem_to_host(
  const problem_t<i_t, f_t>& problem);

// Binary DFS stopping at the first feasible LP completion.
// Propagate after every decision and complete continuous variables at leaves.
// Backtracking undoes the discarded bound-change suffix to a propagated parent.
template <typename i_t, typename f_t>
fixing_result_t fix_and_propagate_cpu_reference(mip_solver_context_t<i_t, f_t>& context,
                                                solution_t<i_t, f_t>& solution,
                                                const fixing_settings_t& settings = {});

}  // namespace cuopt::mathematical_optimization::mip
