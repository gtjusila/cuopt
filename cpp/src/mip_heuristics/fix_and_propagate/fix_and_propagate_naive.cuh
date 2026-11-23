/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "fix_and_propagate_cpu_reference.cuh"

namespace cuopt::mathematical_optimization::mip {

// Default rounds for the naive propagator. Every intermediate result is a valid domain, so
// the limit only decides when to stop.
inline constexpr int naive_propagation_default_rounds = 50;

// Tolerances the naive propagator uses unless the caller overrides them. Row feasibility and
// integrality follow the solver tolerances. A variable is fixed when upper - lower < 1e-9, a
// bound is stored when it improves by more than 1e-5, and there is no minimum reduction for
// continuous variables.
template <typename f_t>
propagation_tolerances_t<f_t> naive_propagation_tolerances(
  const typename propagation_tolerances_t<f_t>::solver_tolerances_t& solver = {})
{
  propagation_tolerances_t<f_t> tolerances;
  tolerances.absolute                  = solver.absolute_tolerance;
  tolerances.relative                  = solver.relative_tolerance;
  tolerances.integrality               = solver.integrality_tolerance;
  tolerances.bound_update              = f_t{1e-5};
  tolerances.zero                      = f_t{1e-9};
  tolerances.min_continuous_reduction  = f_t{0};
  tolerances.coefficient_zero          = f_t{1e-9};
  tolerances.min_deduction_coefficient = f_t{1e-5};
  return tolerances;
}

// Serial reference for linear domain propagation with Jacobi rounds: each round
// first computes all row activities, then derives every bound from the bounds at
// the start of the round and applies the tightest candidate per variable.
// Activities keep finite sums and infinite-term counts, so deductions follow
// equations (4a)/(4b) without infinity - infinity; no state survives a round.
//
// Requires valid host CSR with finite coefficients and unique variables per row.
// Integer bounds are canonicalized with tolerant ceil/floor. Convergence means
// a complete pass accepts no improvement greater than bound_update (or, for
// continuous variables, min_continuous_reduction of the domain width), not an exact
// real-arithmetic fixpoint. max_rounds == -1 runs without a round limit; zero
// performs only initial domain checks. Bounds are tightened in place, including
// on round_limit; bounds on an infeasible return are not a feasible domain.
// Diagnostic bound changes exclude initial integer-domain canonicalization.
//
// Numerical policy:
// - A coefficient below coefficient_zero is treated as absent from its row.
// - A coefficient at or below min_deduction_coefficient counts in the row activity but derives
//   no bound for its variable.
// - A row whose minimum (maximum) activity violates a side within the row tolerance is treated
//   as having no slack on that side: its variables are pushed to the bounds that attain that
//   activity, and the row is not reported infeasible.
// - Only IEEE infinities count as infinite bounds.
//
// Deductions are reliable while the row activity divided by the coefficient of the bounded
// variable stays below about 1e10, and while no single term dwarfs the rest of its row: each
// residual is the row total minus the variable's own term.
template <typename i_t, typename f_t>
class naive_domain_propagator_t {
 public:
  // Validates tolerances, canonicalizes integer bounds and checks the initial domains.
  // The problem is referenced, not copied, and must outlive the propagator.
  explicit naive_domain_propagator_t(
    propagation_problem_t<i_t, f_t>& problem,
    propagation_tolerances_t<f_t> tolerances = naive_propagation_tolerances<f_t>());

  // Runs full passes until convergence, infeasibility or max_rounds; rounds are per call.
  // Once infeasible, every later call returns infeasible without propagating.
  propagation_result_t propagate(int max_rounds = naive_propagation_default_rounds);

 private:
  propagation_problem_t<i_t, f_t>* p_;
  propagation_tolerances_t<f_t> tolerances_;
  bool infeasible_{false};
};

// Constructs a naive_domain_propagator_t and runs propagate(max_rounds).
template <typename i_t, typename f_t>
propagation_result_t propagate_domains_naive(
  propagation_problem_t<i_t, f_t>& problem,
  int max_rounds                           = naive_propagation_default_rounds,
  propagation_tolerances_t<f_t> tolerances = naive_propagation_tolerances<f_t>());

// Explicit scalar tolerance applies to the feasibility, integrality, bound-update and
// fixed-variable roles, with no relative term. The coefficient thresholds are disabled, so
// every nonzero coefficient is used.
template <typename i_t, typename f_t>
propagation_result_t propagate_domains_naive(propagation_problem_t<i_t, f_t>& problem,
                                             int max_rounds,
                                             f_t tolerance);

}  // namespace cuopt::mathematical_optimization::mip
