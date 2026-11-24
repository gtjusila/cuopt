/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

// Measures how many constraint-matrix entries propagation has to re-evaluate after fixing one
// binary variable.
//
// 1. Propagate the original problem with bound_presolve_t; its bounds are the snapshot.
// 2. Take the first N binaries (original bounds [0, 1]) that the snapshot leaves unfixed.
// 3. For each of them and each value in {0, 1}: start from the snapshot, fix the variable,
//    and run naive_domain_propagator_t one Jacobi round at a time.
//
// Touch rule (changed columns only): whenever a variable's bound changes, every nonzero in its
// column is touched once, since each of those entries is needed to update a row activity. The
// fixing itself counts as the first change. A variable whose lower and upper bound both change
// in one round counts once for that round.
//
// Usage: probing_touches <mps file> [--probes N] [--rounds R] [--root bp|naive] [--root-rounds R]
//        [--bp-rounds R] [--bp-absolute TOL] [--csv out.csv]

#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <presolve/bounds_presolve.cuh>

#include <utilities/copy_helpers.hpp>

#include "propagation_postprocess.hpp"

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using i_t     = int;
using f_t     = double;
namespace opt = cuopt::mathematical_optimization;
namespace mip = opt::mip;

// Same tolerances as solve_naive_propagation and lp_fractionality.
// Naive propagator absolute tolerance (fixed) and bound_presolve_t absolute tolerance
// (--bp-absolute). bp only stores a bound change larger than 1e3 * its absolute tolerance.
constexpr f_t naive_absolute_tolerance = 1e-6;
// Post-processing: fix when upper - lower <= fixed_tolerance, or bounds cross by at most the
// integrality tolerance; a larger crossing is an empty domain.
constexpr f_t fixed_tolerance       = 1e-9;
f_t g_bp_absolute                   = 1e-6;
std::string g_root                  = "bp";
constexpr f_t integrality_tolerance = 1e-5;

mip::propagation_tolerances_t<f_t> naive_tolerances()
{
  mip::propagation_tolerances_t<f_t> tolerances;
  tolerances.absolute                 = naive_absolute_tolerance;
  tolerances.relative                 = 0;
  tolerances.integrality              = integrality_tolerance;
  tolerances.bound_update             = 1e-5;
  tolerances.zero                     = 1e-9;
  tolerances.min_continuous_reduction = 0;
  return tolerances;
}

const char* status_name(mip::propagation_status_t status)
{
  switch (status) {
    case mip::propagation_status_t::converged: return "CONVERGED";
    case mip::propagation_status_t::infeasible: return "INFEASIBLE";
    case mip::propagation_status_t::round_limit: return "ROUND_LIMIT";
  }
  return "UNKNOWN";
}

struct probe_result_t {
  std::string status;
  int rounds{0};
  long long changed_variables{0};  // distinct variables whose bounds changed, incl. the fixed one
  long long variable_changes{0};   // (variable, round) changes, incl. the fixing
  long long distinct_entries{0};   // nonzeros touched at least once
  long long total_touches{0};      // sum over entries of times touched
  long long max_touches{0};        // most times any single entry was touched
};

probe_result_t run_probe(const mip::propagation_problem_t<i_t, f_t>& snapshot,
                         const std::vector<long long>& column_nnz,
                         i_t var,
                         f_t value,
                         int max_rounds)
{
  // var < 0: no fixing, measures the propagation the snapshot alone still triggers.
  auto problem = snapshot;
  std::vector<int> times_changed(problem.n_variables(), 0);
  if (var >= 0) {
    problem.lower[var] = value;
    problem.upper[var] = value;
    times_changed[var] = 1;  // the fixing
  }

  mip::naive_domain_propagator_t<i_t, f_t> propagator(problem, naive_tolerances());
  probe_result_t result;
  result.status = "CONVERGED";
  for (int round = 0; round < max_rounds; ++round) {
    const auto lower = problem.lower;
    const auto upper = problem.upper;
    const auto step  = propagator.propagate(1);
    ++result.rounds;
    bool changed = false;
    for (i_t v = 0; v < problem.n_variables(); ++v) {
      if (problem.lower[v] != lower[v] || problem.upper[v] != upper[v]) {
        ++times_changed[v];
        changed = true;
      }
    }
    if (step.status == mip::propagation_status_t::infeasible) {
      result.status = "INFEASIBLE";
      break;
    }
    if (!changed) { break; }
    if (round + 1 == max_rounds) { result.status = "ROUND_LIMIT"; }
  }

  for (i_t v = 0; v < problem.n_variables(); ++v) {
    if (times_changed[v] == 0) { continue; }
    ++result.changed_variables;
    result.variable_changes += times_changed[v];
    result.distinct_entries += column_nnz[v];
    result.total_touches += column_nnz[v] * times_changed[v];
    if (column_nnz[v] > 0) {
      result.max_touches = std::max<long long>(result.max_touches, times_changed[v]);
    }
  }
  return result;
}

}  // namespace

int main(int argc, char** argv)
{
  int n_probes    = 10;
  int max_rounds  = 50;
  int bp_rounds   = 50;
  int root_rounds = 1000;
  std::string csv_path;
  std::string mps_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--probes" && i + 1 < argc) {
      n_probes = std::stoi(argv[++i]);
    } else if (arg == "--rounds" && i + 1 < argc) {
      max_rounds = std::stoi(argv[++i]);
    } else if (arg == "--bp-rounds" && i + 1 < argc) {
      bp_rounds = std::stoi(argv[++i]);
    } else if (arg == "--root" && i + 1 < argc) {
      g_root = argv[++i];
    } else if (arg == "--root-rounds" && i + 1 < argc) {
      root_rounds = std::stoi(argv[++i]);
    } else if (arg == "--bp-absolute" && i + 1 < argc) {
      g_bp_absolute = std::stod(argv[++i]);
    } else if (arg == "--csv" && i + 1 < argc) {
      csv_path = argv[++i];
    } else {
      mps_path = arg;
    }
  }
  if (mps_path.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " <mps file> [--probes N] [--rounds R] [--bp-rounds R] [--csv out]\n";
    return 1;
  }

  raft::handle_t handle;
  const auto mps  = opt::io::read_mps<i_t, f_t>(mps_path, false);
  auto op_problem = opt::mps_data_model_to_optimization_problem(&handle, mps);
  mip::problem_t<i_t, f_t> problem(op_problem);
  auto snapshot             = mip::copy_propagation_problem_to_host(problem);
  const auto original_lower = snapshot.lower;
  const auto original_upper = snapshot.upper;

  // 1. Root propagation: bound_presolve_t (--root bp) or the naive propagator run to convergence
  //    (--root naive, at most --root-rounds rounds).
  if (g_root == "bp") {
    problem.tolerances.absolute_tolerance    = g_bp_absolute;
    problem.tolerances.relative_tolerance    = 0;
    problem.tolerances.integrality_tolerance = integrality_tolerance;
    opt::mip_solver_settings_t<i_t, f_t> solver_settings;
    mip::mip_solver_context_t<i_t, f_t> context(problem.handle_ptr, &problem, solver_settings);
    typename mip::bound_presolve_t<i_t, f_t>::settings_t bp_settings;
    bp_settings.time_limit      = std::numeric_limits<f_t>::infinity();
    bp_settings.iteration_limit = bp_rounds;
    mip::bound_presolve_t<i_t, f_t> bp(context, bp_settings);
    const auto termination = bp.solve(problem);
    handle.sync_stream();
    if (bp.infeas_constraints_count > 0) {
      std::cerr << "bound_presolve_t reports the root infeasible\n";
      return 1;
    }
    snapshot.lower = cuopt::host_copy(bp.upd.lb, handle.get_stream());
    snapshot.upper = cuopt::host_copy(bp.upd.ub, handle.get_stream());
    std::cout << "root bp: " << mip::termination_criterion_to_string(termination) << " after "
              << bp.solve_iter << " rounds\n";
  } else {
    mip::naive_domain_propagator_t<i_t, f_t> root(snapshot, naive_tolerances());
    const auto r = root.propagate(root_rounds);
    std::cout << "root naive: " << status_name(r.status) << " after " << r.rounds << " rounds, "
              << r.bound_changes << " bound changes\n";
    if (r.status == mip::propagation_status_t::infeasible) {
      std::cerr << "naive propagation reports the root infeasible\n";
      return 1;
    }
  }

  // Post-processing: fix variables whose bounds are within 1e-9 or cross slightly.
  {
    std::vector<bool> is_integer(snapshot.n_variables());
    for (i_t v = 0; v < snapshot.n_variables(); ++v) {
      is_integer[v] = snapshot.types[v] == opt::var_t::INTEGER;
    }
    const auto fixed = cuopt_benchmarks::fix_near_fixed_variables(
      snapshot.lower, snapshot.upper, is_integer, fixed_tolerance, integrality_tolerance);
    std::cout << "post-processing: " << fixed.crossings << " crossings, " << fixed.integers_fixed
              << " integers and " << fixed.continuous_fixed << " continuous fixed, "
              << fixed.empty_domains << " empty domains\n";
    if (fixed.infeasible()) {
      std::cerr << "post-processing found an empty domain after root propagation\n";
      return 1;
    }
  }

  // Canonicalize the snapshot once, so integer rounding of bp's bounds is not counted as a
  // probe's change; then check that naive propagation alone leaves the snapshot unchanged.
  {
    mip::naive_domain_propagator_t<i_t, f_t> canonicalize(snapshot, naive_tolerances());
  }
  {
    auto baseline = snapshot;
    mip::naive_domain_propagator_t<i_t, f_t> propagator(baseline, naive_tolerances());
    const auto r      = propagator.propagate(max_rounds);
    long long changed = 0;
    for (i_t v = 0; v < baseline.n_variables(); ++v) {
      changed += baseline.lower[v] != snapshot.lower[v] || baseline.upper[v] != snapshot.upper[v];
    }
    std::cout << "baseline naive from snapshot (no fixing): " << status_name(r.status) << ", "
              << r.rounds << " rounds, " << changed << " variables changed\n";
  }

  std::vector<long long> column_nnz(snapshot.n_variables(), 0);
  for (const auto v : snapshot.variables) {
    ++column_nnz[v];
  }

  // 2. First N binaries that the snapshot leaves unfixed.
  std::vector<i_t> probe_vars;
  for (i_t v = 0; v < snapshot.n_variables() && static_cast<int>(probe_vars.size()) < n_probes;
       ++v) {
    const bool binary =
      snapshot.types[v] == opt::var_t::INTEGER && original_lower[v] == 0 && original_upper[v] == 1;
    if (binary && snapshot.lower[v] < snapshot.upper[v]) { probe_vars.push_back(v); }
  }

  // 3. Probes.
  std::ofstream csv;
  if (!csv_path.empty()) { csv.open(csv_path); }
  const std::string header =
    "var,column_nnz,value,status,rounds,changed_variables,variable_changes,distinct_entries,"
    "total_touches,touches_per_entry,max_touches";
  std::cout << header << '\n';
  if (csv) { csv << header << '\n'; }
  std::vector<probe_result_t> results;
  {
    const auto r = run_probe(snapshot, column_nnz, -1, 0.0, max_rounds);
    std::ostringstream row;
    row << "none,0,," << r.status << ',' << r.rounds << ',' << r.changed_variables << ','
        << r.variable_changes << ',' << r.distinct_entries << ',' << r.total_touches << ','
        << (r.distinct_entries ? double(r.total_touches) / r.distinct_entries : 0.0) << ','
        << r.max_touches;
    std::cout << row.str() << "   <- no-fix baseline, not in the averages" << std::endl;
  }
  for (const auto var : probe_vars) {
    for (const f_t value : {0.0, 1.0}) {
      const auto r = run_probe(snapshot, column_nnz, var, value, max_rounds);
      std::ostringstream row;
      row << var << ',' << column_nnz[var] << ',' << value << ',' << r.status << ',' << r.rounds
          << ',' << r.changed_variables << ',' << r.variable_changes << ',' << r.distinct_entries
          << ',' << r.total_touches << ','
          << (r.distinct_entries ? double(r.total_touches) / r.distinct_entries : 0.0) << ','
          << r.max_touches;
      std::cout << row.str() << std::endl;
      if (csv) { csv << row.str() << '\n'; }
      results.push_back(r);
    }
  }

  if (results.empty()) { return 0; }
  double rounds = 0, entries = 0, touches = 0, per_entry = 0, vars = 0;
  for (const auto& r : results) {
    rounds += r.rounds;
    vars += r.changed_variables;
    entries += r.distinct_entries;
    touches += r.total_touches;
    per_entry += r.distinct_entries ? double(r.total_touches) / r.distinct_entries : 0.0;
  }
  const double n = results.size();
  std::cout << "\naverage over " << results.size() << " probes (nnz " << snapshot.variables.size()
            << "): rounds " << rounds / n << ", changed variables " << vars / n
            << ", distinct entries touched " << entries / n << ", total touches " << touches / n
            << ", touches per touched entry " << per_entry / n << '\n';
  return 0;
}
