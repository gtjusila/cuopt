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

#include <cmath>
#include <iterator>
#include <limits>
#include <vector>

namespace cuopt::fix_and_propagate::test {
namespace opt               = cuopt::mathematical_optimization;
namespace mip               = opt::mip;
using propagation_problem_t = mip::propagation_problem_t<int, double>;
using mip::propagate_domains_naive;
using mip::propagation_status_t;

namespace {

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
    // Tighter than the propagation acceptance tolerance; do not hide the
    // larger continuous-bound differences observed in the restart experiment.
    EXPECT_NEAR(actual.lower[v], expected.lower[v], 1e-10);
    EXPECT_NEAR(actual.upper[v], expected.upper[v], 1e-10);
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
  ASSERT_EQ(propagate_domains_naive(naive).status, propagation_status_t::converged);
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
  EXPECT_EQ(propagate_domains_naive(original).status, propagation_status_t::infeasible);
  EXPECT_EQ(mip::propagate_domains_cpu(cached).status, propagation_status_t::infeasible);
}

TEST(NaiveDomainPropagation, Momentum1OriginalBounds)
{
  auto p      = load_momentum1();
  auto cached = p;
  ASSERT_EQ(mip::propagate_domains_cpu(cached, 1000, 1e-9).status, propagation_status_t::converged);
  const auto result = propagate_domains_naive(p, -1, 1e-9);
  ASSERT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.rounds, 11);
  EXPECT_EQ(result.bound_changes, 3510);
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
  EXPECT_EQ(result.bound_changes, 718);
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

}  // namespace cuopt::fix_and_propagate::test
