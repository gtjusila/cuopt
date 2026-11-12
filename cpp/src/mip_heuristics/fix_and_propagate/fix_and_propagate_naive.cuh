/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "fix_and_propagate_cpu_reference.cuh"

namespace cuopt::mathematical_optimization::mip {

// Serial reference for linear domain propagation. Recomputes every residual from
// the other terms and applies bounds immediately, scanning all rows each round.
// No activities, incidence lists, or pending-row state survive a deduction.
//
// Requires valid host CSR with finite coefficients and unique variables per row.
// Integer bounds are canonicalized with tolerant ceil/floor. Convergence means
// a complete pass accepts no improvement greater than tolerance, not an exact
// real-arithmetic fixpoint. max_rounds == -1 runs without a round limit; zero
// performs only initial domain checks. Bounds are tightened in place, including
// on round_limit; bounds on an infeasible return are not a feasible domain.
// Diagnostic bound changes exclude initial integer-domain canonicalization.
template <typename i_t, typename f_t>
propagation_result_t propagate_domains_naive(propagation_problem_t<i_t, f_t>& problem,
                                             int max_rounds = -1,
                                             f_t tolerance  = f_t{1e-9});

}  // namespace cuopt::mathematical_optimization::mip
