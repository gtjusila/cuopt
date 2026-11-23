/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <cuopt/mathematical_optimization/utilities/internals.hpp>
#include <mip_heuristics/fix_and_propagate/fix_and_propagate_cpu_reference.cuh>
#include <mip_heuristics/problem/load_balanced_problem.cuh>
#include <mip_heuristics/solution/solution.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <pdlp/utilities/problem_checking.cuh>
#include <presolve/bounds_presolve.cuh>
#include <presolve/load_balanced_bounds_presolve.cuh>
#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace cuopt::fix_and_propagate::test {
namespace opt = cuopt::mathematical_optimization;
namespace mip = opt::mip;

using propagation_problem_t = mip::propagation_problem_t<int, double>;
using mip::propagate_domains_cpu;
using mip::propagation_status_t;

// Exercise the original-model setup used by early GPU heuristics.
class FixAndPropagateTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    const auto path = cuopt::test::get_rapids_dataset_root_dir() + "/mip/fix_and_propagate.mps";
    const auto mps  = opt::io::read_mps<int, double>(path, false);
    op_problem_     = std::make_unique<opt::optimization_problem_t<int, double>>(
      opt::mps_data_model_to_optimization_problem(&handle_, mps));
    opt::problem_checking_t<int, double>::check_problem_representation(*op_problem_);
    problem_ =
      std::make_unique<mip::problem_t<int, double>>(*op_problem_, settings_.get_tolerances());
    problem_->preprocess_problem();
    context_ =
      std::make_unique<mip::mip_solver_context_t<int, double>>(&handle_, problem_.get(), settings_);
    solution_ = std::make_unique<mip::solution_t<int, double>>(*problem_);
  }

  bool validate_assignment(const std::vector<double>& assignment)
  {
    if (assignment.size() != static_cast<size_t>(problem_->n_variables)) { return false; }
    solution_->copy_new_assignment(assignment);
    // compute_feasibility checks rows and integrality; check variable bounds too.
    const bool feasible = solution_->compute_feasibility();
    return feasible && solution_->compute_max_variable_violation() <=
                         settings_.get_tolerances().absolute_tolerance;
  }

  // Declaration order keeps the handle and original model alive for all dependents.
  raft::handle_t handle_;
  opt::mip_solver_settings_t<int, double> settings_;
  std::unique_ptr<opt::optimization_problem_t<int, double>> op_problem_;
  std::unique_ptr<mip::problem_t<int, double>> problem_;
  std::unique_ptr<mip::mip_solver_context_t<int, double>> context_;
  std::unique_ptr<mip::solution_t<int, double>> solution_;
};

TEST_F(FixAndPropagateTest, LoadsOriginalModelWithoutPresolve)
{
  EXPECT_EQ(problem_->n_variables, 3);
  EXPECT_EQ(problem_->n_constraints, 2);
  EXPECT_EQ(context_->problem_ptr, problem_.get());
  EXPECT_EQ(context_->handle_ptr, &handle_);
  EXPECT_FALSE(context_->preempt_heuristic_solver_.load());
}

TEST_F(FixAndPropagateTest, PreservesExistingFeasibleAssignment)
{
  const std::vector<double> initial_assignment{1, 0, 0};
  solution_->copy_new_assignment(initial_assignment);

  const auto result = mip::fix_and_propagate_cpu_reference(*context_, *solution_);
  EXPECT_EQ(result.status, mip::fixing_status_t::solution_found);
  EXPECT_TRUE(result.passes.empty());

  EXPECT_EQ(solution_->get_host_assignment(), initial_assignment);
}

TEST_F(FixAndPropagateTest, PropagationUpdatesSolutionWhenAllVariablesBecomeFixed)
{
  problem_->update_variable_bounds({0}, {0}, {0});
  solution_->copy_new_assignment(std::vector<double>{0, 0, 0});

  mip::fix_and_propagate_cpu_reference(*context_, *solution_);

  EXPECT_EQ(solution_->get_host_assignment(), (std::vector<double>{0, 1, 1}));
  EXPECT_TRUE(solution_->get_feasible());
}

TEST_F(FixAndPropagateTest, AcceptsBothFeasibleChainAssignments)
{
  ASSERT_TRUE(validate_assignment({1, 0, 0}));
  EXPECT_DOUBLE_EQ(solution_->get_user_objective(), 1);
  ASSERT_TRUE(validate_assignment({0, 1, 1}));
  EXPECT_DOUBLE_EQ(solution_->get_user_objective(), 5);
}

TEST_F(FixAndPropagateTest, RejectsInvalidCandidates)
{
  EXPECT_FALSE(validate_assignment({0, 0, 0}));        // Violates CHOOSE.
  EXPECT_FALSE(validate_assignment({1, 0, 1}));        // Violates LINK.
  EXPECT_FALSE(validate_assignment({0.5, 0.5, 0.5}));  // Satisfies rows, violates integrality.
  EXPECT_FALSE(validate_assignment({-1, 2, 2}));       // Satisfies rows, violates bounds.
  EXPECT_FALSE(validate_assignment({1, 0}));           // Wrong assignment size.
}

TEST_F(FixAndPropagateTest, CpuPropagationWithoutFixingLeavesChainUnchanged)
{
  auto p           = mip::copy_propagation_problem_to_host(*problem_);
  const auto lower = p.lower, upper = p.upper;
  const auto result = propagate_domains_cpu(p, 1000, 1e-9);
  EXPECT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.bound_changes, 0);
  EXPECT_EQ(p.lower, lower);
  EXPECT_EQ(p.upper, upper);
}

TEST_F(FixAndPropagateTest, CpuPropagationCompletesEitherChainFixing)
{
  for (double x : {0.0, 1.0}) {
    auto p     = mip::copy_propagation_problem_to_host(*problem_);
    p.lower[0] = p.upper[0] = x;
    const auto result       = propagate_domains_cpu(p, 1000, 1e-9);
    ASSERT_EQ(result.status, propagation_status_t::converged);
    EXPECT_GT(result.bound_changes, 0);
    EXPECT_EQ(p.lower, (std::vector<double>{x, 1 - x, 1 - x}));
    EXPECT_EQ(p.lower, p.upper);
    EXPECT_TRUE(validate_assignment(p.lower));
    EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).bound_changes, 0);
  }
}

TEST(CpuDomainPropagation, RevisitsEarlierRowsAfterBoundChanges)
{
  // x = y, y = z, z = 1. The last row triggers the earlier rows again.
  propagation_problem_t p;
  p.offsets      = {0, 2, 4, 5};
  p.variables    = {0, 1, 1, 2, 2};
  p.coefficients = {1, -1, 1, -1, 1};
  p.row_lower = p.row_upper = {0, 0, 1};
  p.lower                   = {0, 0, 0};
  p.upper                   = {1, 1, 1};
  p.types.assign(3, opt::var_t::INTEGER);
  const auto result = propagate_domains_cpu(p, 1000, 1e-9);
  EXPECT_EQ(result.status, propagation_status_t::converged);
  EXPECT_GE(result.rounds, 3);
  EXPECT_EQ(p.lower, (std::vector<double>{1, 1, 1}));
  EXPECT_EQ(p.lower, p.upper);
}

TEST(CpuDomainPropagation, TightensBothSidesWithEitherCoefficientSign)
{
  for (double a : {2.0, -2.0}) {
    // 1 <= a*x <= 9: continuous bounds are [0.5, 4.5] or [-4.5, -0.5].
    for (auto type : {opt::var_t::INTEGER, opt::var_t::CONTINUOUS}) {
      propagation_problem_t p;
      p.offsets      = {0, 1};
      p.variables    = {0};
      p.coefficients = {a};
      p.row_lower    = {1};
      p.row_upper    = {9};
      p.lower        = {-10};
      p.upper        = {10};
      p.types        = {type};
      ASSERT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::converged);
      const double low  = type == opt::var_t::INTEGER ? 1 : 0.5;
      const double high = type == opt::var_t::INTEGER ? 4 : 4.5;
      EXPECT_DOUBLE_EQ(p.lower[0], a > 0 ? low : -high);
      EXPECT_DOUBLE_EQ(p.upper[0], a > 0 ? high : -low);
    }
  }
}

TEST(CpuDomainPropagation, DiscardsCandidatesAboveMaxCandidateBound)
{
  const double inf = std::numeric_limits<double>::infinity();
  // -2e10 <= x <= 2e10 with x free.
  propagation_problem_t original;
  original.offsets      = {0, 1};
  original.variables    = {0};
  original.coefficients = {1};
  original.row_lower    = {-2e10};
  original.row_upper    = {2e10};
  original.lower        = {-inf};
  original.upper        = {inf};
  original.types        = {opt::var_t::CONTINUOUS};

  // The default tolerances leave the cap disabled.
  auto p = original;
  ASSERT_EQ(propagate_domains_cpu(p).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower[0], -2e10);
  EXPECT_EQ(p.upper[0], 2e10);

  mip::propagation_tolerances_t<double> capped;
  capped.max_candidate_bound = 1e10;
  p                          = original;
  ASSERT_EQ(propagate_domains_cpu(p, 1000, capped).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower[0], -inf);
  EXPECT_EQ(p.upper[0], inf);

  // Only the candidate is checked, so bounds above the cap are still tightened below it.
  for (double upper : {inf, 1e12}) {
    p           = original;
    p.row_lower = {-5e9};
    p.row_upper = {5e9};
    p.upper     = {upper};
    ASSERT_EQ(propagate_domains_cpu(p, 1000, capped).status, propagation_status_t::converged);
    EXPECT_EQ(p.lower[0], -5e9);
    EXPECT_EQ(p.upper[0], 5e9);
  }
}

TEST(CpuDomainPropagation, HandlesInfiniteBoundsAndZeroCoefficients)
{
  const double inf = std::numeric_limits<double>::infinity();
  // x - y + 0*z = 3, y = 2. Both x and z start free; only x becomes fixed.
  propagation_problem_t p;
  p.offsets      = {0, 3};
  p.variables    = {0, 1, 2};
  p.coefficients = {1, -1, 0};
  p.row_lower = p.row_upper = {3};
  p.lower                   = {-inf, 2, -inf};
  p.upper                   = {inf, 2, inf};
  p.types.assign(3, opt::var_t::CONTINUOUS);
  ASSERT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::converged);
  EXPECT_DOUBLE_EQ(p.lower[0], 5);
  EXPECT_DOUBLE_EQ(p.upper[0], 5);
  EXPECT_EQ(p.lower[2], -inf);
  EXPECT_EQ(p.upper[2], inf);

  // With two free nonzero variables, neither can be tightened.
  p.lower[0] = p.lower[1] = -inf;
  p.upper[0] = p.upper[1] = inf;
  const auto result       = propagate_domains_cpu(p, 1000, 1e-9);
  EXPECT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.bound_changes, 0);
}

TEST(CpuDomainPropagation, DetectsInfeasibilityIncludingEmptyRowsAndIntegerDomains)
{
  propagation_problem_t p;
  p.offsets      = {0, 1};
  p.variables    = {0};
  p.coefficients = {1};
  p.row_lower = p.row_upper = {0.5};
  p.lower                   = {0};
  p.upper                   = {1};
  p.types                   = {opt::var_t::INTEGER};
  EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::infeasible);

  p.lower = {2};
  p.upper = {1};
  EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::infeasible);

  p.offsets = {0, 0};
  p.variables.clear();
  p.coefficients.clear();
  p.row_lower = p.row_upper = {1};  // Impossible empty row: 0 = 1.
  p.lower.clear();
  p.upper.clear();
  p.types.clear();
  EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::infeasible);
}

TEST(CpuDomainPropagation, CanonicalizesInitiallyNearIntegralBounds)
{
  propagation_problem_t p;
  p.offsets = {0};
  p.lower   = {5e-10, 1 + 5e-10};
  p.upper   = {1 - 5e-10, 2 - 5e-10};
  p.types.assign(2, opt::var_t::INTEGER);
  EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::converged);
  EXPECT_EQ(p.lower, (std::vector<double>{0, 1}));
  EXPECT_EQ(p.upper, (std::vector<double>{1, 2}));
}

TEST(CpuDomainPropagation, CanonicalizesNearIntegralDeductions)
{
  const double infinity = std::numeric_limits<double>::infinity();
  for (const bool upper_side : {true, false}) {
    SCOPED_TRACE(upper_side);
    propagation_problem_t p;
    p.offsets      = {0, 1};
    p.variables    = {0};
    p.coefficients = {1};
    p.lower        = {0};
    p.upper        = {upper_side ? 2.0 : 1.0};
    p.types        = {opt::var_t::INTEGER};
    p.row_lower    = {upper_side ? -infinity : 1 + 5e-10};
    p.row_upper    = {upper_side ? 1 - 5e-10 : infinity};
    EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::converged);
    EXPECT_DOUBLE_EQ(p.lower[0], upper_side ? 0 : 1);
    EXPECT_DOUBLE_EQ(p.upper[0], 1);
    EXPECT_LE(p.lower[0], p.upper[0]);
    EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).bound_changes, 0);
  }
}

TEST(CpuDomainPropagation, ReportsRoundLimitInsteadOfConvergence)
{
  // x <= y/2, y <= x. Bounds approach zero over many rounds.
  propagation_problem_t p;
  p.offsets      = {0, 2, 4};
  p.variables    = {0, 1, 1, 0};
  p.coefficients = {1, -0.5, 1, -1};
  p.row_lower.assign(2, -std::numeric_limits<double>::infinity());
  p.row_upper = {0, 0};
  p.lower     = {0, 0};
  p.upper     = {1, 1};
  p.types.assign(2, opt::var_t::CONTINUOUS);
  const auto result = propagate_domains_cpu(p, 1, 1e-9);
  EXPECT_EQ(result.status, propagation_status_t::round_limit);
  EXPECT_EQ(result.rounds, 1);
  EXPECT_EQ(result.rows_processed, 2);
  EXPECT_LE(result.activity_entries_scanned, 16);
  EXPECT_EQ(result.activity_updates, 4);
  EXPECT_EQ(p.upper, (std::vector<double>{0.5, 0.5}));
  EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::converged);
}

TEST(CpuDomainPropagation, ReusesActivitiesAcrossVariablesInDenseRow)
{
  constexpr int variables = 512;
  propagation_problem_t p;
  p.offsets = {0, variables};
  p.variables.resize(variables);
  std::iota(p.variables.begin(), p.variables.end(), 0);
  p.coefficients.assign(variables, 1);
  p.lower.assign(variables, 0);
  p.upper.assign(variables, 1);
  p.types.assign(variables, opt::var_t::INTEGER);
  p.row_lower       = {-std::numeric_limits<double>::infinity()};
  p.row_upper       = {variables / 2};
  const auto result = propagate_domains_cpu(p, 1000, 1e-9);
  EXPECT_EQ(result.status, propagation_status_t::converged);
  EXPECT_EQ(result.bound_changes, 0);
  EXPECT_LE(result.activity_entries_scanned, 2 * variables);
}

TEST(CpuDomainPropagation, PreservesSmallResidualAfterLargeCancellation)
{
  // The large fixed terms cancel; the unfixed middle variable must equal 1.
  propagation_problem_t p;
  p.offsets      = {0, 3};
  p.variables    = {0, 1, 2};
  p.coefficients = {1e16, 1, -1e16};
  p.lower        = {1, 0, 1};
  p.upper        = {1, 2, 1};
  p.types.assign(3, opt::var_t::CONTINUOUS);
  p.row_lower = p.row_upper = {1};
  EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).status, propagation_status_t::converged);
  EXPECT_DOUBLE_EQ(p.lower[1], 1);
  EXPECT_DOUBLE_EQ(p.upper[1], 1);
  EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).bound_changes, 0);
}

TEST(CpuDomainPropagation, PreservesAllFeasibleAssignmentsOnSmallBinaryModels)
{
  constexpr int variables = 6, rows = 5;
  for (int model = 0; model < 16; ++model) {
    propagation_problem_t p;
    p.lower.assign(variables, 0);
    p.upper.assign(variables, 1);
    p.types.assign(variables, opt::var_t::INTEGER);
    p.offsets.push_back(0);
    for (int row = 0; row < rows; ++row) {
      double planted_activity = 0;
      for (int v = 0; v < variables; ++v) {
        const int coefficient = (row * 7 + v * 3 + model) % 5 - 2;
        p.variables.push_back(v);
        p.coefficients.push_back(coefficient);
        planted_activity += coefficient * ((model >> v) & 1);
      }
      p.offsets.push_back(p.variables.size());
      p.row_lower.push_back(planted_activity - row % 2);
      p.row_upper.push_back(planted_activity + (row + 1) % 2);
    }
    const auto original = p;
    const auto result   = propagate_domains_cpu(p, 1000, 1e-9);
    ASSERT_EQ(result.status, propagation_status_t::converged);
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
    EXPECT_EQ(propagate_domains_cpu(p, 1000, 1e-9).bound_changes, 0);
  }
}

TEST_F(FixAndPropagateTest, StopsAtFirstFeasibleChainAssignment)
{
  const auto result = mip::fix_and_propagate_cpu_reference(*context_, *solution_);
  EXPECT_EQ(result.status, mip::fixing_status_t::solution_found);
  EXPECT_EQ(result.leaves, 1);
  EXPECT_EQ(result.backtracks, 0);
  ASSERT_EQ(result.passes.size(), 1);
  EXPECT_TRUE(result.passes[0].completed);
  EXPECT_DOUBLE_EQ(result.passes[0].objective, 1);
  EXPECT_EQ(solution_->get_host_assignment(), (std::vector<double>{1, 0, 0}));
  EXPECT_TRUE(solution_->get_feasible());
}

// Row 0: x1 + x2 + x3 >= 1, x1, x2 in [0, 1], x3 free: only x3 tightens, to x3 >= -1.
// Row 1: w - y <= 3, w in [5, 6], y in [0, inf): only y tightens, to y >= 2.
// Same instance as NaiveDomainPropagation.UsesSingleInfiniteContributionOnlyForItsOwner.
TEST(GpuDomainPropagation, UsesSingleInfiniteContributionOnlyForItsOwner)
{
  const double inf = std::numeric_limits<double>::infinity();
  raft::handle_t handle;
  opt::optimization_problem_t<int, double> op_problem(&handle);
  const std::vector<double> coefficients{1, 1, 1, 1, -1};
  const std::vector<int> columns{0, 1, 2, 3, 4}, offsets{0, 3, 5};
  const std::vector<double> row_lower{1, -inf}, row_upper{inf, 3};
  const std::vector<double> lower{0, 0, -inf, 5, 0}, upper{1, 1, inf, 6, inf};
  const std::vector<double> objective(5, 0);
  const std::vector<opt::var_t> types(5, opt::var_t::CONTINUOUS);
  op_problem.set_csr_constraint_matrix(coefficients.data(),
                                       coefficients.size(),
                                       columns.data(),
                                       columns.size(),
                                       offsets.data(),
                                       offsets.size());
  op_problem.set_constraint_lower_bounds(row_lower.data(), row_lower.size());
  op_problem.set_constraint_upper_bounds(row_upper.data(), row_upper.size());
  op_problem.set_variable_lower_bounds(lower.data(), lower.size());
  op_problem.set_variable_upper_bounds(upper.data(), upper.size());
  op_problem.set_variable_types(types.data(), types.size());
  op_problem.set_objective_coefficients(objective.data(), objective.size());
  mip::problem_t<int, double> problem(op_problem);
  const auto stream = handle.get_stream();

  const std::vector<double> expected_lower{0, 0, -1, 5, 2}, expected_upper{1, 1, inf, 6, inf};

  {
    SCOPED_TRACE("load_balanced_bounds_presolve_t");
    mip::load_balanced_problem_t<int, double> lb_problem(problem);
    mip::load_balanced_bounds_presolve_t<int, double> propagation(lb_problem);
    propagation.solve();
    const auto bounds = host_copy(propagation.vars_bnd, stream);
    for (int v = 0; v < 5; ++v) {
      SCOPED_TRACE(v);
      EXPECT_EQ(bounds[2 * v], expected_lower[v]);
      EXPECT_EQ(bounds[2 * v + 1], expected_upper[v]);
    }
  }

  {
    SCOPED_TRACE("bound_presolve_t");
    opt::mip_solver_settings_t<int, double> settings;
    mip::mip_solver_context_t<int, double> context(&handle, &problem, settings);
    mip::bound_presolve_t<int, double> propagation(context);
    propagation.solve(problem);
    rmm::device_uvector<double> new_lower(5, stream), new_upper(5, stream);
    propagation.set_updated_bounds(&handle, make_span(new_lower), make_span(new_upper));
    EXPECT_EQ(host_copy(new_lower, stream), expected_lower);
    EXPECT_EQ(host_copy(new_upper, stream), expected_upper);
  }
}

TEST(FixAndPropagateHeuristic, RetainsAncestorsAndBacktracksAfterPropagationFailure)
{
  // x is independent; y+z <= 1, y+w <= 1, z+w = 1.
  // x=1 then y=1 fails. Retain x=1, flip y=0, and stop at (1,0,1,0).
  raft::handle_t handle;
  opt::optimization_problem_t<int, double> op_problem(&handle);
  const std::vector<double> coefficients{1, 1, 1, 1, 1, 1, 1};
  const std::vector<int> columns{0, 1, 2, 1, 3, 2, 3}, offsets{0, 1, 3, 5, 7};
  const std::vector<double> row_lower{0, 0, 0, 1}, row_upper{1, 1, 1, 1};
  const std::vector<double> lower{0, 0, 0, 0}, upper{1, 1, 1, 1}, objective{1, 2, 3, 4};
  const std::vector<opt::var_t> types(4, opt::var_t::INTEGER);
  op_problem.set_csr_constraint_matrix(coefficients.data(),
                                       coefficients.size(),
                                       columns.data(),
                                       columns.size(),
                                       offsets.data(),
                                       offsets.size());
  op_problem.set_constraint_lower_bounds(row_lower.data(), row_lower.size());
  op_problem.set_constraint_upper_bounds(row_upper.data(), row_upper.size());
  op_problem.set_variable_lower_bounds(lower.data(), lower.size());
  op_problem.set_variable_upper_bounds(upper.data(), upper.size());
  op_problem.set_variable_types(types.data(), types.size());
  op_problem.set_objective_coefficients(objective.data(), objective.size());
  mip::problem_t<int, double> problem(op_problem);
  opt::mip_solver_settings_t<int, double> settings;
  mip::mip_solver_context_t<int, double> context(&handle, &problem, settings);
  mip::solution_t<int, double> solution(problem);
  const auto limited = mip::fix_and_propagate_cpu_reference(context, solution, {0});
  EXPECT_EQ(limited.status, mip::fixing_status_t::backtrack_limit);
  EXPECT_EQ(limited.backtracks, 0);
  EXPECT_EQ(limited.leaves, 0);
  EXPECT_FALSE(solution.get_feasible());

  const auto result = mip::fix_and_propagate_cpu_reference(context, solution);
  EXPECT_EQ(result.status, mip::fixing_status_t::solution_found);
  EXPECT_EQ(result.leaves, 1);
  EXPECT_EQ(result.backtracks, 1);
  ASSERT_EQ(result.passes.size(), 2);
  EXPECT_EQ(result.passes[0].propagation.status, propagation_status_t::infeasible);
  EXPECT_FALSE(result.passes[0].leaf);
  EXPECT_EQ(result.passes[0].depth, 2);
  EXPECT_EQ(result.passes[1].pinned_variable, 1);
  EXPECT_DOUBLE_EQ(result.passes[1].pinned_value, 0);
  EXPECT_EQ(result.passes[1].replayed_decisions, 0);
  EXPECT_TRUE(result.passes[1].completed);
  EXPECT_DOUBLE_EQ(result.passes[1].objective, 4);
  EXPECT_EQ(solution.get_host_assignment(), (std::vector<double>{1, 0, 1, 0}));
  EXPECT_TRUE(solution.get_feasible());
  const auto after = mip::copy_propagation_problem_to_host(problem);
  EXPECT_EQ(after.lower, lower);
  EXPECT_EQ(after.upper, upper);
}

TEST(FixAndPropagateHeuristic, UndoesMultipleLevelsAndRestoresPropagatedDomains)
{
  // With x=1, y=z and y+z=1: both branches of y fail, so undo through x.
  // y=1 also makes the earlier integer g binary; undo must restore g to [0,2].
  // Root propagation bounds the initially free t through t-y+g=0, with large
  // cancelling fixed contributions exercising compensated activity restoration.
  raft::handle_t handle;
  opt::optimization_problem_t<int, double> op_problem(&handle);
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> coefficients{
    1, 1, 1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1e16, 1, -1, 1, -1e16};
  const std::vector<int> columns{0, 2, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 5, 4, 2, 0, 6};
  const std::vector<int> offsets{0, 2, 5, 8, 11, 14, 19};
  const std::vector<double> row_lower{-inf, -inf, -inf, 0, -inf, 0};
  const std::vector<double> row_upper{2, 1, 1, inf, 2, 0};
  const std::vector<double> lower{0, 0, 0, 0, -inf, 1, 1};
  const std::vector<double> upper{2, 1, 1, 1, inf, 1, 1};
  const std::vector<double> objective{1, 1, 1, 1, 0, 0, 0};
  const std::vector<opt::var_t> types{opt::var_t::INTEGER,
                                      opt::var_t::INTEGER,
                                      opt::var_t::INTEGER,
                                      opt::var_t::INTEGER,
                                      opt::var_t::CONTINUOUS,
                                      opt::var_t::CONTINUOUS,
                                      opt::var_t::CONTINUOUS};
  op_problem.set_csr_constraint_matrix(coefficients.data(),
                                       coefficients.size(),
                                       columns.data(),
                                       columns.size(),
                                       offsets.data(),
                                       offsets.size());
  op_problem.set_constraint_lower_bounds(row_lower.data(), row_lower.size());
  op_problem.set_constraint_upper_bounds(row_upper.data(), row_upper.size());
  op_problem.set_variable_lower_bounds(lower.data(), lower.size());
  op_problem.set_variable_upper_bounds(upper.data(), upper.size());
  op_problem.set_variable_types(types.data(), types.size());
  op_problem.set_objective_coefficients(objective.data(), objective.size());
  mip::problem_t<int, double> problem(op_problem);
  opt::mip_solver_settings_t<int, double> settings;
  mip::mip_solver_context_t<int, double> context(&handle, &problem, settings);
  mip::solution_t<int, double> solution(problem);

  const auto result = mip::fix_and_propagate_cpu_reference(context, solution);
  ASSERT_EQ(result.status, mip::fixing_status_t::solution_found);
  EXPECT_EQ(result.backtracks, 2);
  ASSERT_EQ(result.passes.size(), 3);
  EXPECT_EQ(result.passes[0].propagation.status, propagation_status_t::infeasible);
  EXPECT_EQ(result.passes[1].propagation.status, propagation_status_t::infeasible);
  EXPECT_EQ(result.passes[1].pinned_variable, 2);
  EXPECT_DOUBLE_EQ(result.passes[1].pinned_value, 0);
  EXPECT_EQ(result.passes[2].pinned_variable, 1);
  EXPECT_DOUBLE_EQ(result.passes[2].pinned_value, 0);
  for (const auto& pass : result.passes) {
    EXPECT_EQ(pass.replayed_decisions, 0);
  }
  EXPECT_EQ(solution.get_host_assignment(), (std::vector<double>{1, 0, 1, 1, 0, 1, 1}));
  EXPECT_TRUE(solution.get_feasible());
  const auto after = mip::copy_propagation_problem_to_host(problem);
  EXPECT_EQ(after.lower, lower);
  EXPECT_EQ(after.upper, upper);
}

TEST(FixAndPropagateHeuristic, SelectsEarlierIntegerWhenItsDomainBecomesBinary)
{
  // x is integer in [0,2], y is binary, x+y <= 2. Fixing y=1 makes x binary.
  raft::handle_t handle;
  opt::optimization_problem_t<int, double> op_problem(&handle);
  const std::vector<double> coefficients{1, 1}, lower{0, 0}, upper{2, 1}, objective{1, 2};
  const std::vector<int> columns{0, 1}, offsets{0, 2};
  const std::vector<double> row_lower{0}, row_upper{2};
  const std::vector<opt::var_t> types(2, opt::var_t::INTEGER);
  op_problem.set_csr_constraint_matrix(coefficients.data(),
                                       coefficients.size(),
                                       columns.data(),
                                       columns.size(),
                                       offsets.data(),
                                       offsets.size());
  op_problem.set_constraint_lower_bounds(row_lower.data(), row_lower.size());
  op_problem.set_constraint_upper_bounds(row_upper.data(), row_upper.size());
  op_problem.set_variable_lower_bounds(lower.data(), lower.size());
  op_problem.set_variable_upper_bounds(upper.data(), upper.size());
  op_problem.set_variable_types(types.data(), types.size());
  op_problem.set_objective_coefficients(objective.data(), objective.size());
  mip::problem_t<int, double> problem(op_problem);
  opt::mip_solver_settings_t<int, double> settings;
  mip::mip_solver_context_t<int, double> context(&handle, &problem, settings);
  mip::solution_t<int, double> solution(problem);
  solution.copy_new_assignment(std::vector<double>{-1, 0});
  const auto result = mip::fix_and_propagate_cpu_reference(context, solution);
  EXPECT_EQ(result.status, mip::fixing_status_t::solution_found);
  ASSERT_EQ(result.passes.size(), 1);
  EXPECT_EQ(result.passes[0].decisions, 2);
  EXPECT_EQ(solution.get_host_assignment(), (std::vector<double>{1, 1}));
  EXPECT_TRUE(solution.get_feasible());
}

TEST(FixAndPropagateHeuristic, MpsInstance)
{
  raft::handle_t handle;
  const char* requested_instance = std::getenv("CUOPT_FIX_AND_PROPAGATE_INSTANCE");
  const std::string instance     = requested_instance ? requested_instance : "momentum1";
  const auto path = cuopt::test::get_rapids_dataset_root_dir() + "/mip/" + instance + ".mps";
  const auto mps  = opt::io::read_mps<int, double>(path, false);
  auto op_problem = opt::mps_data_model_to_optimization_problem(&handle, mps);
  mip::problem_t<int, double> problem(op_problem);
  opt::mip_solver_settings_t<int, double> settings;
  settings.time_limit = 120;
  mip::mip_solver_context_t<int, double> context(&handle, &problem, settings);
  mip::solution_t<int, double> solution(problem);
  std::cout << instance << " model: rows=" << problem.n_constraints
            << ", variables=" << problem.n_variables << ", nnz=" << problem.nnz << '\n';
  const auto result = mip::fix_and_propagate_cpu_reference(context, solution);
  std::cout << std::setprecision(12);
  for (size_t k = 0; k < result.passes.size(); ++k) {
    const auto& pass = result.passes[k];
    std::cout << instance << " fixing pass: pass=" << k << ", pinned_variable="
              << (pass.pinned_variable < 0 ? "none" : problem.var_names[pass.pinned_variable])
              << ", pinned_value=" << pass.pinned_value << ", decisions=" << pass.decisions
              << ", replayed_decisions=" << pass.replayed_decisions << ", depth=" << pass.depth
              << ", leaf=" << pass.leaf << ", unfixed_integers=" << pass.unfixed_integers
              << ", completed=" << pass.completed;
    if (pass.completed) { std::cout << ", objective=" << pass.objective; }
    std::cout << ", rounds=" << pass.propagation.rounds
              << ", bound_changes=" << pass.propagation.bound_changes
              << ", rows_processed=" << pass.propagation.rows_processed
              << ", activity_entries_scanned=" << pass.propagation.activity_entries_scanned
              << ", activity_updates=" << pass.propagation.activity_updates
              << ", propagation_seconds=" << pass.propagation_seconds
              << ", lp_seconds=" << pass.lp_seconds << '\n';
  }
  std::cout << instance << " fixing result: status=" << static_cast<int>(result.status)
            << ", leaves=" << result.leaves << ", backtracks=" << result.backtracks
            << ", objective=" << solution.get_user_objective() << '\n';
  EXPECT_EQ(result.status, mip::fixing_status_t::solution_found);
  EXPECT_EQ(result.leaves, 1);
  ASSERT_FALSE(result.passes.empty());
  EXPECT_TRUE(result.passes.back().completed);
  EXPECT_TRUE(solution.compute_feasibility());
  EXPECT_LE(solution.compute_max_variable_violation(),
            settings.get_tolerances().absolute_tolerance);
}

}  // namespace cuopt::fix_and_propagate::test
