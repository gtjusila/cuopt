/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

// Counts the rounding subproblems of the LP relaxation after bound propagation.
// For each raw MPS instance: tighten bounds with bound_presolve_t, solve the LP relaxation with
// PDLP (relative tolerance 1e-4, no crossover, no presolve), count the integer variables whose
// value is fractional, and report two subproblems (up and down rounding) per fractional variable.
// Instances where bound_presolve_t reports infeasibility, or the LP does not reach optimality, get
// no count.
// Usage: lp_fractionality <mps file or directory>... [--csv out.csv] [--time-limit S]
//        [--rounds N]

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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

using i_t     = int;
using f_t     = double;
namespace opt = cuopt::mathematical_optimization;
namespace mip = opt::mip;
namespace fs  = std::filesystem;

// Naive propagator absolute tolerance (fixed) and bound_presolve_t absolute tolerance
// (--bp-absolute). bp only stores a bound change larger than 1e3 * its absolute tolerance.
constexpr f_t naive_absolute_tolerance = 1e-6;
// Post-processing: fix when upper - lower <= fixed_tolerance, or bounds cross by at most the
// integrality tolerance; a larger crossing is an empty domain.
constexpr f_t fixed_tolerance         = 1e-9;
f_t g_bp_absolute                     = 1e-6;
constexpr f_t integrality_tolerance   = 1e-5;
constexpr f_t lp_relative_tolerance   = 1e-4;
constexpr f_t fractionality_tolerance = 1e-5;

// Diagnostic: which bounds the LP uses (bp, naive or none = original bounds).
std::string g_propagator = "bp";

bool is_mps(const fs::path& path)
{
  const auto name = path.filename().string();
  for (const char* suffix : {".mps", ".mps.bz2", ".mps.gz"}) {
    const std::string s(suffix);
    if (name.size() >= s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0) {
      return true;
    }
  }
  return false;
}

std::string instance_name(const fs::path& path)
{
  auto name = path.filename().string();
  for (const char* suffix : {".bz2", ".gz", ".mps"}) {
    const std::string s(suffix);
    if (name.size() >= s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0) {
      name.erase(name.size() - s.size());
    }
  }
  return name;
}

struct bp_result_t {
  std::string status;
  int rounds{0};
  long long bound_changes{0};
  std::vector<f_t> lower;
  std::vector<f_t> upper;
};

// Same bound_presolve_t setup as solve_naive_propagation --propagator bp.
bp_result_t run_bound_presolve(mip::problem_t<i_t, f_t>& problem,
                               const std::vector<f_t>& lower,
                               const std::vector<f_t>& upper,
                               int max_rounds)
{
  problem.tolerances.absolute_tolerance    = g_bp_absolute;
  problem.tolerances.relative_tolerance    = 0;
  problem.tolerances.integrality_tolerance = integrality_tolerance;

  opt::mip_solver_settings_t<i_t, f_t> solver_settings;
  mip::mip_solver_context_t<i_t, f_t> context(problem.handle_ptr, &problem, solver_settings);
  typename mip::bound_presolve_t<i_t, f_t>::settings_t settings;
  settings.time_limit      = std::numeric_limits<f_t>::infinity();
  settings.iteration_limit = max_rounds;
  mip::bound_presolve_t<i_t, f_t> propagation(context, settings);
  const auto termination = propagation.solve(problem);
  problem.handle_ptr->sync_stream();

  bp_result_t result;
  result.rounds = propagation.solve_iter;
  if (propagation.infeas_constraints_count > 0) {
    result.status = "INFEASIBLE";
  } else if (termination == mip::termination_criterion_t::CONVERGENCE ||
             termination == mip::termination_criterion_t::NO_UPDATE) {
    result.status = "CONVERGED";
    ++result.rounds;  // count the final no-update round, as solve_naive_propagation does
  } else if (termination == mip::termination_criterion_t::ITERATION_LIMIT) {
    result.status = "ROUND_LIMIT";
  } else {
    result.status = mip::termination_criterion_to_string(termination);
  }

  result.lower = cuopt::host_copy(propagation.upd.lb, problem.handle_ptr->get_stream());
  result.upper = cuopt::host_copy(propagation.upd.ub, problem.handle_ptr->get_stream());
  for (std::size_t v = 0; v < lower.size(); ++v) {
    result.bound_changes += std::abs(result.lower[v] - lower[v]) > 1e-5;
    result.bound_changes += std::abs(result.upper[v] - upper[v]) > 1e-5;
  }
  return result;
}

struct row_t {
  std::string text;
  std::optional<long long> subproblems;
};

row_t run_instance(const fs::path& path, int max_rounds, f_t time_limit)
{
  std::ostringstream row;
  row << instance_name(path) << ',';
  try {
    raft::handle_t handle;
    auto mps          = opt::io::read_mps<i_t, f_t>(path.string(), false);
    const auto types  = mps.get_variable_types();
    const auto n_vars = static_cast<i_t>(mps.get_variable_lower_bounds().size());
    const auto n_rows = static_cast<i_t>(mps.get_constraint_matrix_offsets().size()) - 1;
    i_t n_int         = 0;
    for (const char t : types) {
      n_int += t == 'I';
    }
    row << n_rows << ',' << n_vars << ',' << n_int << ',';

    // 1. Bound propagation on the original problem.
    bp_result_t bp;
    {
      auto op_problem = opt::mps_data_model_to_optimization_problem(&handle, mps);
      mip::problem_t<i_t, f_t> problem(op_problem);
      cuopt_expects(problem.n_variables == n_vars,
                    cuopt::error_type_t::RuntimeError,
                    "problem_t changed the number of variables");
      if (g_propagator == "bp") {
        bp = run_bound_presolve(
          problem, mps.get_variable_lower_bounds(), mps.get_variable_upper_bounds(), max_rounds);
      } else if (g_propagator == "naive") {
        auto host = mip::copy_propagation_problem_to_host(problem);
        mip::propagation_tolerances_t<f_t> tol;
        tol.absolute                 = naive_absolute_tolerance;
        tol.relative                 = 0;
        tol.integrality              = integrality_tolerance;
        tol.bound_update             = 1e-5;
        tol.zero                     = 1e-9;
        tol.min_continuous_reduction = 0;
        mip::naive_domain_propagator_t<i_t, f_t> propagator(host, tol);
        const auto r     = propagator.propagate(max_rounds);
        bp.status        = r.status == mip::propagation_status_t::infeasible    ? "INFEASIBLE"
                           : r.status == mip::propagation_status_t::round_limit ? "ROUND_LIMIT"
                                                                                : "CONVERGED";
        bp.rounds        = r.rounds;
        bp.bound_changes = r.bound_changes;
        bp.lower         = host.lower;
        bp.upper         = host.upper;
      } else {
        bp.status = "NONE";
        bp.lower  = mps.get_variable_lower_bounds();
        bp.upper  = mps.get_variable_upper_bounds();
      }
    }
    // Post-processing: fix variables whose bounds are within 1e-9 or cross by at most the
    // integrality tolerance (integers to the nearest integer, continuous to the lower bound);
    // a larger crossing is an empty domain and makes the instance INFEASIBLE.
    if (g_propagator != "none" && bp.status != "INFEASIBLE") {
      std::vector<bool> is_integer(n_vars);
      for (i_t v = 0; v < n_vars; ++v) {
        is_integer[v] = types[v] == 'I';
      }
      const auto fixed = cuopt_benchmarks::fix_near_fixed_variables(
        bp.lower, bp.upper, is_integer, fixed_tolerance, integrality_tolerance);
      std::cerr << "[" << instance_name(path) << "] post-processing: " << fixed.crossings
                << " crossings, " << fixed.integers_fixed << " integers and "
                << fixed.continuous_fixed << " continuous fixed, " << fixed.empty_domains
                << " empty domains\n";
      if (fixed.infeasible()) { bp.status = "INFEASIBLE"; }
    }
    row << bp.status << ',' << bp.rounds << ',' << bp.bound_changes << ',';
    if (bp.status == "INFEASIBLE") {
      row << ",,,,";
      return {row.str(), std::nullopt};
    }

    // 2. LP relaxation with the tightened bounds.
    mps.get_variable_lower_bounds() = bp.lower;
    mps.get_variable_upper_bounds() = bp.upper;
    mps.set_variable_types(std::vector<char>(n_vars, 'C'));

    opt::pdlp_solver_settings_t<i_t, f_t> settings;
    settings.method                               = opt::method_t::PDLP;
    settings.crossover                            = false;
    settings.presolver                            = opt::presolver_t::None;
    settings.time_limit                           = time_limit;
    settings.log_to_console                       = false;
    settings.tolerances.relative_primal_tolerance = lp_relative_tolerance;
    settings.tolerances.relative_dual_tolerance   = lp_relative_tolerance;
    settings.tolerances.relative_gap_tolerance    = lp_relative_tolerance;

    const auto start = std::chrono::steady_clock::now();
    auto solution    = opt::solve_lp(&handle, mps, settings);
    const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto status = solution.get_termination_status();
    row << solution.get_termination_status_string() << ',' << solution.get_objective_value() << ','
        << seconds << ',';
    if (status != opt::pdlp_termination_status_t::Optimal) {
      row << ',';
      return {row.str(), std::nullopt};
    }

    // 3. Count fractional integer variables.
    const auto x           = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
    long long n_fractional = 0;
    for (i_t v = 0; v < n_vars; ++v) {
      if (types[v] != 'I') { continue; }
      const f_t frac = std::min(x[v] - std::floor(x[v]), std::ceil(x[v]) - x[v]);
      n_fractional += frac > fractionality_tolerance;
    }
    row << n_fractional << ',' << 2 * n_fractional;
    return {row.str(), 2 * n_fractional};
  } catch (const std::exception& e) {
    std::cerr << "[" << instance_name(path) << "] " << e.what() << '\n';
    row << ",,,ERROR,,,,,,,";
    return {row.str(), std::nullopt};
  }
}

}  // namespace

int main(int argc, char** argv)
{
  int max_rounds = 50;
  f_t time_limit = 60;
  std::string csv_path;
  std::vector<fs::path> files;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--rounds" && i + 1 < argc) {
      max_rounds = std::stoi(argv[++i]);
    } else if (arg == "--time-limit" && i + 1 < argc) {
      time_limit = std::stod(argv[++i]);
    } else if (arg == "--propagator" && i + 1 < argc) {
      g_propagator = argv[++i];
    } else if (arg == "--bp-absolute" && i + 1 < argc) {
      g_bp_absolute = std::stod(argv[++i]);
    } else if (arg == "--csv" && i + 1 < argc) {
      csv_path = argv[++i];
    } else if (fs::is_directory(arg)) {
      for (const auto& entry : fs::directory_iterator(arg)) {
        if (entry.is_regular_file() && is_mps(entry.path())) { files.push_back(entry.path()); }
      }
    } else {
      files.emplace_back(arg);
    }
  }
  if (files.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " <mps file or directory>... [--csv out] [--time-limit S] [--rounds N]\n";
    return 1;
  }
  std::sort(files.begin(), files.end());

  std::ofstream csv;
  if (!csv_path.empty()) { csv.open(csv_path); }
  const std::string header =
    "instance,rows,cols,n_int_vars,bp_status,bp_rounds,bp_bound_changes,lp_status,lp_obj,"
    "lp_seconds,n_fractional,n_subproblems";
  std::cout << header << std::endl;
  if (csv) { csv << header << std::endl; }
  std::vector<long long> counts;
  for (const auto& file : files) {
    const auto row = run_instance(file, max_rounds, time_limit);
    std::cout << row.text << std::endl;
    if (csv) { csv << row.text << std::endl; }
    if (row.subproblems) { counts.push_back(*row.subproblems); }
  }

  std::cout << "\nsummary: " << counts.size() << " of " << files.size() << " instances counted\n";
  if (!counts.empty()) {
    std::sort(counts.begin(), counts.end());
    const auto n     = counts.size();
    const double med = n % 2 ? counts[n / 2] : 0.5 * (counts[n / 2 - 1] + counts[n / 2]);
    double mean      = 0;
    for (const auto c : counts) {
      mean += static_cast<double>(c) / n;
    }
    std::cout << "n_subproblems: min " << counts.front() << ", median " << med << ", mean " << mean
              << ", max " << counts.back() << '\n';
    std::cout << "instances with 0 subproblems: " << std::count(counts.begin(), counts.end(), 0LL)
              << '\n';
  }
  return 0;
}
