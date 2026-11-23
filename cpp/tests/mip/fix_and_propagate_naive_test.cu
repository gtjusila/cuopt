/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "fix_and_propagate_naive_momentum1.cuh"

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <cuopt/mathematical_optimization/utilities/internals.hpp>
#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <utilities/common_utils.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace cuopt::fix_and_propagate::test {
namespace opt                  = cuopt::mathematical_optimization;
namespace mip                  = opt::mip;
using propagation_problem_t    = mip::propagation_problem_t<int, double>;
using propagation_tolerances_t = mip::propagation_tolerances_t<double>;
using mip::propagation_status_t;

namespace {

// Constructs a naive_domain_propagator_t and runs propagate(max_rounds).
mip::propagation_result_t propagate_domains_naive(
  propagation_problem_t& p,
  int max_rounds                      = mip::naive_propagation_default_rounds,
  propagation_tolerances_t tolerances = mip::naive_propagation_tolerances<double>())
{
  mip::naive_domain_propagator_t<int, double> propagator(p, tolerances);
  return propagator.propagate(max_rounds);
}

// Explicit scalar tolerance applies to the feasibility, integrality, bound-update and
// fixed-variable roles, with no relative term. The coefficient thresholds and the candidate
// magnitude cap are disabled, so every nonzero coefficient and every candidate is used.
mip::propagation_result_t propagate_domains_naive(propagation_problem_t& p,
                                                  int max_rounds,
                                                  double tolerance)
{
  propagation_tolerances_t tolerances{tolerance, 0.0, tolerance, tolerance};
  tolerances.coefficient_zero          = 0.0;
  tolerances.min_deduction_coefficient = 0.0;
  return propagate_domains_naive(p, max_rounds, tolerances);
}

propagation_problem_t load_momentum1()
{
  raft::handle_t handle;
  const auto path = cuopt::test::get_rapids_dataset_root_dir() + "/mip/momentum1.mps";
  const auto mps  = opt::io::read_mps<int, double>(path, false);
  auto op_problem = opt::mps_data_model_to_optimization_problem(&handle, mps);
  const mip::problem_t<int, double> problem(op_problem);
  return mip::copy_propagation_problem_to_host(problem);
}

template <std::size_t count>
void apply_bound_ranges(propagation_problem_t& p, const bound_range_t (&ranges)[count])
{
  for (const auto& range : ranges) {
    ASSERT_GE(range.first, 0);
    ASSERT_LT(range.last, p.lower.size());
    for (int v = range.first; v <= range.last; ++v) {
      p.lower[v] = range.lower;
      p.upper[v] = range.upper;
    }
  }
}

void expect_matching_bounds(const propagation_problem_t& actual,
                            const propagation_problem_t& expected)
{
  ASSERT_EQ(actual.lower.size(), expected.lower.size());
  for (std::size_t v = 0; v < actual.lower.size(); ++v) {
    SCOPED_TRACE(v);
    // Convergence is not an exact fixpoint: on long continuous chains, Jacobi rounds
    // stop at a different point than the fixtures' immediate-update order.
    EXPECT_NEAR(actual.lower[v], expected.lower[v], 1e-7);
    EXPECT_NEAR(actual.upper[v], expected.upper[v], 1e-7);
  }
}

}  // namespace

// Historical fixtures below explicitly retain their original strict tolerance.
TEST(NaiveDomainPropagation, GpuDefaultsSeparateUpdateAndIntegerTolerances)
{
  propagation_problem_t original;
  original.offsets      = {0, 1, 2};
  original.variables    = {0, 1};
  original.coefficients = {1, 1};
  original.row_lower    = {5e-4, 1.0001};
  original.row_upper    = {std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::infinity()};
  original.lower        = {0, 0};
  original.upper        = {1, 10};
  original.types        = {opt::var_t::CONTINUOUS, opt::var_t::INTEGER};
  auto naive            = original;
  auto cached           = original;
  ASSERT_EQ(propagate_domains_naive(naive, -1, propagation_tolerances_t{}).status,
            propagation_status_t::converged);
  ASSERT_EQ(mip::propagate_domains_cpu(cached).status, propagation_status_t::converged);
  // The continuous deduction is below the update threshold. Integer rounding
  // uses 1e-5, so the second deduction is y >= 2, rather than y >= 1.
  EXPECT_EQ(naive.lower[0], 0);
  EXPECT_EQ(naive.lower[1], 2);
  expect_matching_bounds(naive, cached);
}

TEST(NaiveDomainPropagation, GpuDefaultsKeepFeasibilitySeparateFromUpdateThreshold)
{
  propagation_problem_t original;
  original.offsets      = {0, 1};
  original.variables    = {0};
  original.coefficients = {1};
  original.row_lower    = {5e-5};
  original.row_upper    = {std::numeric_limits<double>::infinity()};
  original.lower        = {0};
  original.upper        = {0};
  original.types        = {opt::var_t::CONTINUOUS};
  auto cached           = original;
  EXPECT_EQ(propagate_domains_naive(original, -1, propagation_tolerances_t{}).status,
            propagation_status_t::infeasible);
  EXPECT_EQ(mip::propagate_domains_cpu(cached).status, propagation_status_t::infeasible);
}

TEST(NaiveDomainPropagation, Momentum1OriginalBounds)
{
  auto p      = load_momentum1();
  auto cached = p;
  ASSERT_EQ(mip::propagate_domains_cpu(cached, 1000, 1e-9).status, propagation_status_t::converged);
  const auto result = propagate_domains_naive(p, -1, 1e-9);
  ASSERT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.rounds, 21);
  EXPECT_EQ(result.bound_changes, 2650);
  expect_matching_bounds(p, cached);
  EXPECT_EQ(propagate_domains_naive(p, -1, 1e-9).bound_changes, 0);
}

TEST(NaiveDomainPropagation, Momentum1CapturedDecision105)
{
  const auto original = load_momentum1();
  ASSERT_EQ(original.lower.size(), 5174);
  ASSERT_EQ(original.row_lower.size(), 42680);
  ASSERT_EQ(original.coefficients.size(), 103198);
  auto p = original;
  apply_bound_ranges(p, momentum1_input);
  const auto input = p;
  auto expected    = input;
  apply_bound_ranges(expected, momentum1_expected);
  const auto result = propagate_domains_naive(p, -1, 1e-9);
  ASSERT_EQ(result.status, propagation_status_t::converged);
  EXPECT_GT(result.rounds, 1);
  EXPECT_EQ(result.bound_changes, 714);
  expect_matching_bounds(p, expected);
  int changed_variables = 0, newly_fixed = 0;
  for (std::size_t v = 0; v < p.lower.size(); ++v) {
    changed_variables += p.lower[v] != input.lower[v] || p.upper[v] != input.upper[v];
    newly_fixed += input.lower[v] != input.upper[v] && p.lower[v] == p.upper[v];
  }
  EXPECT_EQ(changed_variables, 202);
  EXPECT_EQ(newly_fixed, 45);
  EXPECT_EQ(propagate_domains_naive(p, -1, 1e-9).bound_changes, 0);
}

TEST(NaiveDomainPropagation, Momentum1RestartsWithOnlyExplicitDecisions)
{
  auto restart = load_momentum1();
  ASSERT_EQ(std::size(momentum1_fixings), 105);
  auto continuation = restart;
  apply_bound_ranges(continuation, momentum1_input);
  auto expected = continuation;
  apply_bound_ranges(expected, momentum1_expected);
  apply_bound_ranges(expected, momentum1_restart_expected);
  for (const auto& fixing : momentum1_fixings) {
    ASSERT_GE(fixing.value, restart.lower[fixing.variable]);
    ASSERT_LE(fixing.value, restart.upper[fixing.variable]);
    restart.lower[fixing.variable] = restart.upper[fixing.variable] = fixing.value;
  }
  ASSERT_EQ(propagate_domains_naive(restart, -1, 1e-9).status, propagation_status_t::converged);
  expect_matching_bounds(restart, expected);
  EXPECT_EQ(propagate_domains_naive(restart, -1, 1e-9).bound_changes, 0);

  // Different propagation histories may stop at different tolerant fixpoints.
  // A tighter tolerance substantially reduces the difference; do not loosen
  // the golden-output comparison to make the two original outcomes match.
  ASSERT_EQ(propagate_domains_naive(continuation, -1, 1e-12).status,
            propagation_status_t::converged);
  ASSERT_EQ(propagate_domains_naive(restart, -1, 1e-12).status, propagation_status_t::converged);
  for (std::size_t v = 0; v < restart.lower.size(); ++v) {
    EXPECT_NEAR(restart.lower[v], continuation.lower[v], 1e-9);
    EXPECT_NEAR(restart.upper[v], continuation.upper[v], 1e-9);
  }
}

TEST(NaiveDomainPropagation, PropagatesChainToFixpointAndCanResumeAfterLimit)
{
  // x=y, y=z, z=1. The last constraint triggers deductions in earlier rows.
  propagation_problem_t p;
  p.offsets      = {0, 2, 4, 5};
  p.variables    = {0, 1, 1, 2, 2};
  p.coefficients = {1, -1, 1, -1, 1};
  p.row_lower = p.row_upper = {0, 0, 1};
  p.lower                   = {0, 0, 0};
  p.upper                   = {1, 1, 1};
  p.types.assign(3, opt::var_t::INTEGER);
  const auto limited = propagate_domains_naive(p, 1, 1e-9);
  EXPECT_EQ(limited.status, propagation_status_t::round_limit);
  EXPECT_EQ(p.lower, (std::vector<double>{0, 0, 1}));
  const auto result = propagate_domains_naive(p, -1, 1e-9);
  EXPECT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(p.lower, (std::vector<double>{1, 1, 1}));
  EXPECT_EQ(p.lower, p.upper);
  EXPECT_EQ(result.bound_changes_per_round.back(), 0);
  EXPECT_EQ(result.activity_updates, 0);
  EXPECT_EQ(propagate_domains_naive(p, -1, 1e-9).bound_changes, 0);
}

TEST(NaiveDomainPropagation, AppliesBothRowSidesAndCoefficientSigns)
{
  for (double a : {2.0, -2.0}) {
    for (auto type : {opt::var_t::INTEGER, opt::var_t::CONTINUOUS}) {
      // 1 <= a*x <= 9. Integer bounds round inward after isolating x.
      propagation_problem_t p;
      p.offsets      = {0, 1};
      p.variables    = {0};
      p.coefficients = {a};
      p.row_lower    = {1};
      p.row_upper    = {9};
      p.lower        = {-10};
      p.upper        = {10};
      p.types        = {type};
      ASSERT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::converged);
      const double low  = type == opt::var_t::INTEGER ? 1 : 0.5;
      const double high = type == opt::var_t::INTEGER ? 4 : 4.5;
      EXPECT_DOUBLE_EQ(p.lower[0], a > 0 ? low : -high);
      EXPECT_DOUBLE_EQ(p.upper[0], a > 0 ? high : -low);
    }
  }
}

TEST(NaiveDomainPropagation, HandlesFreeVariablesAndZeroTerms)
{
  const double inf = std::numeric_limits<double>::infinity();
  // x-y+0*z=3 with y=2 fixes x=5, even though x and z start free.
  propagation_problem_t p;
  p.offsets      = {0, 3};
  p.variables    = {0, 1, 2};
  p.coefficients = {1, -1, 0};
  p.row_lower = p.row_upper = {3};
  p.lower                   = {-inf, 2, -inf};
  p.upper                   = {inf, 2, inf};
  p.types.assign(3, opt::var_t::CONTINUOUS);
  ASSERT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower, (std::vector<double>{5, 2, -inf}));
  EXPECT_EQ(p.upper, (std::vector<double>{5, 2, inf}));
  p.lower[0] = p.lower[1] = -inf;
  p.upper[0] = p.upper[1] = inf;
  const auto result       = propagate_domains_naive(p, -1, 1e-9);
  EXPECT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.bound_changes, 0);
}

TEST(NaiveDomainPropagation, UsesSingleInfiniteContributionOnlyForItsOwner)
{
  const double inf = std::numeric_limits<double>::infinity();
  // Row 0: x1 + x2 + x3 >= 1 with x1, x2 in [0, 1] and x3 free. alpha_max has one
  // infinite term, owned by x3, so only x3 is tightened: x3 >= 1 - (1 + 1) = -1.
  // Row 1: w - y <= 3 with w in [5, 6] and y in [0, inf). alpha_min has one infinite
  // term, -y at u_y = inf. It is y's own, so y >= (beta_upper - finite part of alpha_min) / a_y
  // = (3 - 5) / -1 = 2; w is not tightened.
  propagation_problem_t p;
  p.offsets      = {0, 3, 5};
  p.variables    = {0, 1, 2, 3, 4};
  p.coefficients = {1, 1, 1, 1, -1};
  p.row_lower    = {1, -inf};
  p.row_upper    = {inf, 3};
  p.lower        = {0, 0, -inf, 5, 0};
  p.upper        = {1, 1, inf, 6, inf};
  p.types.assign(5, opt::var_t::CONTINUOUS);
  const auto result = propagate_domains_naive(p, -1, 1e-9);
  ASSERT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.bound_changes, 2);
  EXPECT_EQ(p.lower, (std::vector<double>{0, 0, -1, 5, 2}));
  EXPECT_EQ(p.upper, (std::vector<double>{1, 1, inf, 6, inf}));
}

TEST(NaiveDomainPropagation, PreservesSmallResidualUnderCancellation)
{
  propagation_problem_t p;
  p.offsets      = {0, 3};
  p.variables    = {0, 1, 2};
  p.coefficients = {1e16, 1, -1e16};
  p.row_lower = p.row_upper = {1};
  p.lower                   = {1, 0, 1};
  p.upper                   = {1, 2, 1};
  p.types.assign(3, opt::var_t::CONTINUOUS);
  ASSERT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::converged);
  EXPECT_DOUBLE_EQ(p.lower[1], 1);
  EXPECT_DOUBLE_EQ(p.upper[1], 1);
}

TEST(NaiveDomainPropagation, KeepsResidualPrecisionWithDominantOwnTerm)
{
  // x + y <= 1 with x in [-2^54, 10] and y in [0, 1]. The minimum activity is dominated by x's
  // own term, so x <= 1 must not lose the 1 to rounding (1 + 2^54 - 2^54 would give x <= 0).
  const double big = std::ldexp(1.0, 54);
  const double inf = std::numeric_limits<double>::infinity();
  propagation_problem_t p;
  p.offsets      = {0, 2};
  p.variables    = {0, 1};
  p.coefficients = {1, 1};
  p.row_lower    = {-inf};
  p.row_upper    = {1};
  p.lower        = {-big, 0};
  p.upper        = {10, 1};
  p.types.assign(2, opt::var_t::CONTINUOUS);
  ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower, (std::vector<double>{-big, 0}));
  EXPECT_EQ(p.upper, (std::vector<double>{1, 1}));
}

TEST(NaiveDomainPropagation, RoundsIntegerCandidatesAndReconcilesToleratedCrossings)
{
  propagation_problem_t p;
  p.offsets      = {0, 1};
  p.variables    = {0};
  p.coefficients = {1};
  p.row_lower    = {-std::numeric_limits<double>::infinity()};
  p.row_upper    = {1 - 5e-10};
  p.lower        = {0};
  p.upper        = {2};
  p.types        = {opt::var_t::INTEGER};
  ASSERT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::converged);
  EXPECT_DOUBLE_EQ(p.upper[0], 1);

  p.types[0]  = opt::var_t::CONTINUOUS;
  p.row_lower = {1 + 5e-10};
  p.row_upper = {std::numeric_limits<double>::infinity()};
  ASSERT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::converged);
  EXPECT_DOUBLE_EQ(p.lower[0], 1);
  EXPECT_DOUBLE_EQ(p.upper[0], 1);
}

TEST(NaiveDomainPropagation, DetectsInfeasibleRowsAndDomains)
{
  propagation_problem_t p;
  p.offsets      = {0, 1};
  p.variables    = {0};
  p.coefficients = {1};
  p.row_lower = p.row_upper = {0.5};
  p.lower                   = {0};
  p.upper                   = {1};
  p.types                   = {opt::var_t::INTEGER};
  EXPECT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::infeasible);
  p.lower = {2};
  p.upper = {1};
  EXPECT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::infeasible);

  p.offsets = {0, 0};
  p.variables.clear();
  p.coefficients.clear();
  p.lower.clear();
  p.upper.clear();
  p.types.clear();
  p.row_lower = p.row_upper = {1};  // An empty row cannot satisfy 0=1.
  EXPECT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::infeasible);
}

TEST(NaiveDomainPropagation, PreservesEveryFeasibleSmallBinaryAssignment)
{
  // Exhaustive feasibility is an oracle independent of either propagator.
  constexpr int variables = 6, rows = 5;
  for (int model = 0; model < 16; ++model) {
    propagation_problem_t p;
    p.lower.assign(variables, 0);
    p.upper.assign(variables, 1);
    p.types.assign(variables, opt::var_t::INTEGER);
    p.offsets.push_back(0);
    for (int row = 0; row < rows; ++row) {
      double planted = 0;
      for (int v = 0; v < variables; ++v) {
        const int a = (row * 7 + v * 3 + model) % 5 - 2;
        p.variables.push_back(v);
        p.coefficients.push_back(a);
        planted += a * ((model >> v) & 1);
      }
      p.offsets.push_back(p.variables.size());
      p.row_lower.push_back(planted - row % 2);
      p.row_upper.push_back(planted + (row + 1) % 2);
    }
    const auto original = p;
    ASSERT_EQ(propagate_domains_naive(p, -1, 1e-9).status, propagation_status_t::converged);
    int feasible_assignments = 0;
    for (int bits = 0; bits < (1 << variables); ++bits) {
      bool feasible = true;
      for (int row = 0; row < rows; ++row) {
        double activity = 0;
        for (int k = original.offsets[row]; k < original.offsets[row + 1]; ++k) {
          activity += original.coefficients[k] * ((bits >> original.variables[k]) & 1);
        }
        feasible &= activity >= original.row_lower[row] && activity <= original.row_upper[row];
      }
      if (!feasible) { continue; }
      ++feasible_assignments;
      for (int v = 0; v < variables; ++v) {
        const double value = (bits >> v) & 1;
        EXPECT_GE(value, p.lower[v]);
        EXPECT_LE(value, p.upper[v]);
      }
    }
    EXPECT_GT(feasible_assignments, 0);
  }
}

// The tests below use the naive propagator's own defaults: propagate_domains_naive(p) runs
// naive_propagation_default_rounds rounds with naive_propagation_tolerances().
TEST(NaiveDomainPropagation, DefaultTolerancesFollowSolverTolerances)
{
  propagation_tolerances_t::solver_tolerances_t solver;
  auto tolerances = mip::naive_propagation_tolerances<double>();
  EXPECT_EQ(tolerances.absolute, solver.absolute_tolerance);
  EXPECT_EQ(tolerances.relative, solver.relative_tolerance);
  EXPECT_EQ(tolerances.integrality, solver.integrality_tolerance);
  EXPECT_EQ(tolerances.bound_update, 1e-5);
  EXPECT_EQ(tolerances.zero, 1e-9);
  EXPECT_EQ(tolerances.min_continuous_reduction, 0);
  EXPECT_EQ(tolerances.coefficient_zero, 1e-9);
  EXPECT_EQ(tolerances.min_deduction_coefficient, 1e-5);
  EXPECT_EQ(tolerances.max_candidate_bound, 1e10);
  EXPECT_EQ(propagation_tolerances_t{}.max_candidate_bound, 0);

  solver.absolute_tolerance    = 1e-4;
  solver.relative_tolerance    = 1e-7;
  solver.integrality_tolerance = 1e-3;
  tolerances                   = mip::naive_propagation_tolerances<double>(solver);
  EXPECT_EQ(tolerances.absolute, 1e-4);
  EXPECT_EQ(tolerances.relative, 1e-7);
  EXPECT_EQ(tolerances.integrality, 1e-3);
  EXPECT_EQ(tolerances.bound_update, 1e-5);
}

TEST(NaiveDomainPropagation, TreatsCoefficientBelowZeroToleranceAsAbsent)
{
  const double inf = std::numeric_limits<double>::infinity();
  // 1e-10 * x + y <= 1 with x free and y in [0, 5]. The x term is absent, so alpha_min has no
  // infinite term and y <= 1; x gets no bound.
  propagation_problem_t original;
  original.offsets      = {0, 2};
  original.variables    = {0, 1};
  original.coefficients = {1e-10, 1};
  original.row_lower    = {-inf};
  original.row_upper    = {1};
  original.lower        = {-inf, 0};
  original.upper        = {inf, 5};
  original.types.assign(2, opt::var_t::CONTINUOUS);
  auto p = original;
  ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower, (std::vector<double>{-inf, 0}));
  EXPECT_EQ(p.upper, (std::vector<double>{inf, 1}));

  // With the threshold disabled the infinite term of x blocks the deduction on y.
  auto keep_all                      = mip::naive_propagation_tolerances<double>();
  keep_all.coefficient_zero          = 0;
  keep_all.min_deduction_coefficient = 0;
  p                                  = original;
  ASSERT_EQ(propagate_domains_naive(p, -1, keep_all).status, propagation_status_t::converged);
  EXPECT_EQ(p.upper[1], 5);
}

TEST(NaiveDomainPropagation, DiscardsCandidatesAboveMaxCandidateBound)
{
  const double inf = std::numeric_limits<double>::infinity();
  // -2e10 <= x <= 2e10 with x free: both candidates exceed the 1e10 cap and are discarded.
  propagation_problem_t original;
  original.offsets      = {0, 1};
  original.variables    = {0};
  original.coefficients = {1};
  original.row_lower    = {-2e10};
  original.row_upper    = {2e10};
  original.lower        = {-inf};
  original.upper        = {inf};
  original.types        = {opt::var_t::CONTINUOUS};
  auto p                = original;
  ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower[0], -inf);
  EXPECT_EQ(p.upper[0], inf);

  // With the cap disabled the same row tightens x.
  auto uncapped                = mip::naive_propagation_tolerances<double>();
  uncapped.max_candidate_bound = 0;
  p                            = original;
  ASSERT_EQ(propagate_domains_naive(p, -1, uncapped).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower[0], -2e10);
  EXPECT_EQ(p.upper[0], 2e10);

  // Only the candidate is checked: a free variable and a variable whose current bound already
  // exceeds the cap are both tightened by a candidate below it.
  for (double upper : {inf, 1e12}) {
    p           = original;
    p.row_lower = {-5e9};
    p.row_upper = {5e9};
    p.upper     = {upper};
    ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
    EXPECT_EQ(p.lower[0], -5e9);
    EXPECT_EQ(p.upper[0], 5e9);
  }
}

TEST(NaiveDomainPropagation, SmallCoefficientCountsInActivityButDerivesNoBound)
{
  const double inf = std::numeric_limits<double>::infinity();
  // 1e-6 * x + y >= 1 with x in [0, 1e6] and y in [0, 5]. The x term contributes up to 1 to
  // alpha_max, so y >= 1 - 6 + 5 = 0 is no improvement; without it y >= 1 would be deduced.
  propagation_problem_t p;
  p.offsets      = {0, 2};
  p.variables    = {0, 1};
  p.coefficients = {1e-6, 1};
  p.row_lower    = {1};
  p.row_upper    = {inf};
  p.lower        = {0, 0};
  p.upper        = {1e6, 5};
  p.types.assign(2, opt::var_t::CONTINUOUS);
  const auto result = propagate_domains_naive(p);
  ASSERT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.bound_changes, 0);
  EXPECT_EQ(p.lower, (std::vector<double>{0, 0}));

  // 1e-6 * x + y <= 0 with integer x in [0, 10] and y fixed at 0 implies x <= 0, but the
  // coefficient is in the band that derives no bound.
  propagation_problem_t original;
  original.offsets      = {0, 2};
  original.variables    = {0, 1};
  original.coefficients = {1e-6, 1};
  original.row_lower    = {-inf};
  original.row_upper    = {0};
  original.lower        = {0, 0};
  original.upper        = {10, 0};
  original.types        = {opt::var_t::INTEGER, opt::var_t::CONTINUOUS};
  p                     = original;
  ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
  EXPECT_EQ(p.upper[0], 10);

  auto no_band                      = mip::naive_propagation_tolerances<double>();
  no_band.min_deduction_coefficient = 0;
  p                                 = original;
  ASSERT_EQ(propagate_domains_naive(p, -1, no_band).status, propagation_status_t::converged);
  EXPECT_EQ(p.upper[0], 0);
}

TEST(NaiveDomainPropagation, KeepsFeasibleBinaryWithSmallCoefficientInLargeRow)
{
  // -1e6 * x1 - 0.1 * x2 + x3 - 1e-6 * x0 = 2999998 holds exactly at x0 = 0, x1 = -3, x2 = 0,
  // x3 = -2. The rounding error of an activity near 3e6, divided by 1e-6, is far above the
  // integrality tolerance: deducing a bound for x0 from this row fixed it to 1.
  propagation_problem_t p;
  p.offsets      = {0, 4};
  p.variables    = {1, 2, 3, 0};
  p.coefficients = {-1e6, -0.1, 1, -1e-6};
  p.row_lower = p.row_upper = {2999998};
  p.lower                   = {0, -3, -3, -2};
  p.upper                   = {1, 0, 0, -2};
  p.types.assign(4, opt::var_t::INTEGER);
  ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower, (std::vector<double>{0, -3, 0, -2}));
  EXPECT_EQ(p.upper, (std::vector<double>{1, -3, 0, -2}));
}

TEST(NaiveDomainPropagation, TreatsToleratedRowViolationAsZeroSlack)
{
  const double inf = std::numeric_limits<double>::infinity();
  // Each row is violated by 5e-7 at its best activity, within the 1e-6 row tolerance. The row
  // is feasible, so x is pushed to the bound that attains that activity instead of past it.
  struct tolerated_case_t {
    double coefficient, row_lower, row_upper, y;
    opt::var_t type;
    double expected;
  };
  const tolerated_case_t cases[] = {
    {0.01, -inf, 1, 1.0000005, opt::var_t::INTEGER, 0},     // alpha_min > beta_upper
    {0.01, -inf, 1, 1.0000005, opt::var_t::CONTINUOUS, 0},  // same, continuous x
    {0.01, 1, inf, 0.9899995, opt::var_t::INTEGER, 1},      // alpha_max < beta_lower
    {-0.01, -inf, 1, 1.0100005, opt::var_t::INTEGER, 1},    // negative coefficient
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(&c - cases);
    propagation_problem_t p;
    p.offsets      = {0, 2};
    p.variables    = {0, 1};
    p.coefficients = {c.coefficient, 1};
    p.row_lower    = {c.row_lower};
    p.row_upper    = {c.row_upper};
    p.lower        = {0, c.y};
    p.upper        = {1, c.y};
    p.types        = {c.type, opt::var_t::CONTINUOUS};
    ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
    EXPECT_EQ(p.lower[0], c.expected);
    EXPECT_EQ(p.upper[0], c.expected);
  }
}

TEST(NaiveDomainPropagation, StoresEveryImprovementAboveBoundUpdate)
{
  const double inf = std::numeric_limits<double>::infinity();
  // x <= 95000 tightens [0, 100000] by 5% of its width; z <= 10 makes an infinite bound finite.
  propagation_problem_t original;
  original.offsets      = {0, 1, 2};
  original.variables    = {0, 1};
  original.coefficients = {1, 1};
  original.row_lower    = {-inf, -inf};
  original.row_upper    = {95000, 10};
  original.lower        = {0, 0};
  original.upper        = {100000, inf};
  original.types.assign(2, opt::var_t::CONTINUOUS);
  auto p = original;
  ASSERT_EQ(propagate_domains_naive(p).status, propagation_status_t::converged);
  EXPECT_EQ(p.upper, (std::vector<double>{95000, 10}));

  // The optional minimum reduction rejects both: 5% is below 10%, and 10% of an infinite
  // width is infinite.
  auto reduction                     = mip::naive_propagation_tolerances<double>();
  reduction.min_continuous_reduction = 0.1;
  p                                  = original;
  ASSERT_EQ(propagate_domains_naive(p, -1, reduction).status, propagation_status_t::converged);
  EXPECT_EQ(p.upper, (std::vector<double>{100000, inf}));
}

TEST(NaiveDomainPropagation, TreatsVariableAsFixedOnlyBelowZeroWidth)
{
  const double inf = std::numeric_limits<double>::infinity();
  // x in [2, 2.000005] with x >= 2.000004 and x <= 2.000001. The width is above 1e-9, so x is
  // not fixed and the two deductions cross by 3e-6, beyond the 1e-6 tolerance.
  propagation_problem_t original;
  original.offsets      = {0, 1, 2};
  original.variables    = {0, 0};
  original.coefficients = {1, 1};
  original.row_lower    = {2.000004, -inf};
  original.row_upper    = {inf, 2.000001};
  original.lower        = {2};
  original.upper        = {2.000005};
  original.types        = {opt::var_t::CONTINUOUS};
  auto p                = original;
  EXPECT_EQ(propagate_domains_naive(p).status, propagation_status_t::infeasible);

  // A fixed-variable width of 1e-5 skips x, so the crossing is never seen.
  auto wide = mip::naive_propagation_tolerances<double>();
  wide.zero = 1e-5;
  p         = original;
  EXPECT_EQ(propagate_domains_naive(p, -1, wide).status, propagation_status_t::converged);
}

TEST(NaiveDomainPropagation, StopsAtDefaultRoundLimit)
{
  const double inf = std::numeric_limits<double>::infinity();
  // x <= y - 2e-5 and y <= x shrink both upper bounds by 2e-5 per round, so the infeasibility
  // would take billions of rounds to reach. The bounds at the limit are still valid.
  propagation_problem_t p;
  p.offsets      = {0, 2, 4};
  p.variables    = {0, 1, 1, 0};
  p.coefficients = {1, -1, 1, -1};
  p.row_lower    = {-inf, -inf};
  p.row_upper    = {-2e-5, 0};
  p.lower        = {0, 0};
  p.upper        = {1e5, 1e5};
  p.types.assign(2, opt::var_t::CONTINUOUS);
  const auto result = propagate_domains_naive(p);
  EXPECT_EQ(result.status, propagation_status_t::round_limit);
  EXPECT_EQ(result.rounds, mip::naive_propagation_default_rounds);
  EXPECT_EQ(mip::naive_propagation_default_rounds, 50);
  EXPECT_LT(p.upper[0], 1e5);
  EXPECT_GT(p.upper[0], 1e5 - 1);
}

TEST(NaiveDomainPropagation, PreservesFeasibleAssignmentsOnRandomIntegerModels)
{
  const double inf = std::numeric_limits<double>::infinity();
  // Exhaustive enumeration is an oracle independent of the propagator. Coefficients span
  // twelve orders of magnitude, including the band that derives no bound, and are not exactly
  // representable, so row activities carry rounding error. An assignment that violates no row
  // by more than 1e-9 in extended precision must survive propagation.
  const double coefficients[] = {1, 0.1, 0.3, 1e-3, 1e-6, 7, 1e3, 1e6, 0.7, 2.5};
  const double slacks[]       = {0, 0, 0.5, 1, 3};
  std::mt19937 rng(20261120);
  const auto pick = [&rng](int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
  };
  long long feasible_assignments = 0;
  for (int model = 0; model < 5000; ++model) {
    SCOPED_TRACE(model);
    const int variables = pick(2, 4), rows = pick(1, 3);
    propagation_problem_t p;
    std::vector<int> planted(variables);
    for (int v = 0; v < variables; ++v) {
      const int low = pick(-3, 3), high = low + pick(0, 3);
      p.lower.push_back(low);
      p.upper.push_back(high);
      planted[v] = pick(low, high);
    }
    p.types.assign(variables, opt::var_t::INTEGER);
    p.offsets.push_back(0);
    for (int row = 0; row < rows; ++row) {
      std::vector<int> order(variables);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      const int entries    = pick(1, variables);
      long double activity = 0;
      for (int e = 0; e < entries; ++e) {
        const double a = (pick(0, 1) ? 1 : -1) * coefficients[pick(0, 9)];
        p.variables.push_back(order[e]);
        p.coefficients.push_back(a);
        activity += static_cast<long double>(a) * planted[order[e]];
      }
      p.offsets.push_back(p.variables.size());
      const int kind                = pick(0, 3);  // <=, >=, ==, ranged
      const double planted_activity = static_cast<double>(activity);
      double row_lower              = planted_activity - slacks[pick(0, 4)];
      double row_upper              = planted_activity + slacks[pick(0, 4)];
      if (kind == 0) { row_lower = -inf; }
      if (kind == 1) { row_upper = inf; }
      if (kind == 2) { row_lower = row_upper = planted_activity; }
      p.row_lower.push_back(row_lower);
      p.row_upper.push_back(row_upper);
    }
    const auto original = p;
    const auto status   = propagate_domains_naive(p).status;

    std::vector<int> x(variables);
    for (int v = 0; v < variables; ++v) {
      x[v] = static_cast<int>(original.lower[v]);
    }
    int feasible = 0;
    while (true) {
      long double violation = 0;
      for (int row = 0; row < rows; ++row) {
        long double activity = 0;
        for (int k = original.offsets[row]; k < original.offsets[row + 1]; ++k) {
          activity += static_cast<long double>(original.coefficients[k]) * x[original.variables[k]];
        }
        violation = std::max(
          {violation, original.row_lower[row] - activity, activity - original.row_upper[row]});
      }
      if (violation <= 1e-9L) {
        ++feasible;
        for (int v = 0; v < variables; ++v) {
          EXPECT_GE(x[v], p.lower[v]);
          EXPECT_LE(x[v], p.upper[v]);
        }
      }
      int v = 0;
      while (v < variables && ++x[v] > static_cast<int>(original.upper[v])) {
        x[v] = static_cast<int>(original.lower[v]);
        ++v;
      }
      if (v == variables) { break; }
    }
    if (feasible > 0) { EXPECT_NE(status, propagation_status_t::infeasible); }
    feasible_assignments += feasible;
  }
  EXPECT_GT(feasible_assignments, 5000);
}

}  // namespace cuopt::fix_and_propagate::test
