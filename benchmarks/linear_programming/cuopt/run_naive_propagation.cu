/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Times naive_domain_propagator_t::propagate or load_balanced_bounds_presolve_t::solve on raw
// (unpresolved) MPS instances.
// Usage: solve_naive_propagation <mps file or directory>... [--rounds N] [--csv out.csv]
//        [--propagator naive|lb|bp] [--bp-absolute TOL]

#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>
#include <mip_heuristics/problem/load_balanced_problem.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <presolve/bounds_presolve.cuh>
#include <presolve/load_balanced_bounds_presolve.cuh>

#include <utilities/copy_helpers.hpp>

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
#include <sstream>
#include <string>
#include <vector>

namespace {

using i_t     = int;
using f_t     = double;
namespace opt = cuopt::mathematical_optimization;
namespace mip = opt::mip;
namespace fs  = std::filesystem;

const char* status_name(mip::propagation_status_t status)
{
  switch (status) {
    case mip::propagation_status_t::converged: return "CONVERGED";
    case mip::propagation_status_t::infeasible: return "INFEASIBLE";
    case mip::propagation_status_t::round_limit: return "ROUND_LIMIT";
  }
  return "UNKNOWN";
}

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

mip::propagation_tolerances_t<f_t> benchmark_tolerances()
{
  mip::propagation_tolerances_t<f_t> tolerances;
  tolerances.absolute                 = 1e-6;
  tolerances.relative                 = 0;
  tolerances.integrality              = 1e-5;
  tolerances.bound_update             = 1e-5;
  tolerances.zero                     = 1e-9;
  tolerances.min_continuous_reduction = 0;
  return tolerances;
}

struct timing_t {
  std::string status;
  int rounds{0};
  long long bound_changes{0};
  double seconds{0};
  int free_after{0};
};

struct infinite_bounds_t {
  int free{0};
  int lower_only{0};
  int upper_only{0};
};

infinite_bounds_t count_infinite_bounds(const std::vector<f_t>& lower,
                                        const std::vector<f_t>& upper)
{
  infinite_bounds_t counts;
  for (std::size_t v = 0; v < lower.size(); ++v) {
    const bool lower_inf = std::isinf(lower[v]);
    const bool upper_inf = std::isinf(upper[v]);
    counts.free += lower_inf && upper_inf;
    counts.lower_only += lower_inf && !upper_inf;
    counts.upper_only += upper_inf && !lower_inf;
  }
  return counts;
}

timing_t time_naive(mip::propagation_problem_t<i_t, f_t>& host, int max_rounds)
{
  mip::naive_domain_propagator_t<i_t, f_t> propagator(host, benchmark_tolerances());
  const auto start  = std::chrono::steady_clock::now();
  const auto result = propagator.propagate(max_rounds);
  const double seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return {status_name(result.status),
          result.rounds,
          result.bound_changes,
          seconds,
          count_infinite_bounds(host.lower, host.upper).free};
}

// bound_changes counts final lower/upper bounds that moved by more than bound_update
// from the input, since the load-balanced propagator does not count accepted updates.
timing_t time_load_balanced(mip::problem_t<i_t, f_t>& problem,
                            const mip::propagation_problem_t<i_t, f_t>& host,
                            int max_rounds)
{
  using propagator_t = mip::load_balanced_bounds_presolve_t<i_t, f_t>;
  const auto tol     = benchmark_tolerances();
  typename propagator_t::settings_t settings;
  settings.time_limit               = std::numeric_limits<f_t>::infinity();
  settings.iteration_limit          = max_rounds;
  settings.bound_update_tolerance   = tol.bound_update;
  settings.zero_tolerance           = tol.zero;
  settings.min_continuous_reduction = tol.min_continuous_reduction;

  mip::load_balanced_problem_t<i_t, f_t> lb_problem(problem);
  lb_problem.tolerances.absolute_tolerance    = tol.absolute;
  lb_problem.tolerances.relative_tolerance    = tol.relative;
  lb_problem.tolerances.integrality_tolerance = tol.integrality;
  propagator_t propagation(lb_problem, settings);
  problem.handle_ptr->sync_stream();
  const auto start       = std::chrono::steady_clock::now();
  const auto termination = propagation.solve();
  problem.handle_ptr->sync_stream();
  const double seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  std::string status;
  if (propagation.infeas_constraints_count > 0) {
    status = "INFEASIBLE";
  } else if (termination == mip::termination_criterion_t::CONVERGENCE ||
             termination == mip::termination_criterion_t::NO_UPDATE) {
    status = "CONVERGED";
  } else if (termination == mip::termination_criterion_t::ITERATION_LIMIT) {
    status = "ROUND_LIMIT";
  } else {
    status = mip::termination_criterion_to_string(termination);
  }

  const auto bounds = cuopt::host_copy(propagation.vars_bnd, problem.handle_ptr->get_stream());
  long long changed = 0;
  int free_after    = 0;
  for (i_t v = 0; v < host.n_variables(); ++v) {
    changed += std::abs(bounds[2 * v] - host.lower[v]) > tol.bound_update;
    changed += std::abs(bounds[2 * v + 1] - host.upper[v]) > tol.bound_update;
    free_after += std::isinf(bounds[2 * v]) && std::isinf(bounds[2 * v + 1]);
  }
  return {status, propagation.solve_iter, changed, seconds, free_after};
}

// bound_presolve_t reads its tolerances from the problem: bound updates must exceed
// 1000 * absolute and the zero tolerance is the integrality tolerance.
timing_t time_bound_presolve(mip::problem_t<i_t, f_t>& problem,
                             const mip::propagation_problem_t<i_t, f_t>& host,
                             int max_rounds,
                             f_t absolute)
{
  const auto tol                           = benchmark_tolerances();
  const auto saved_tolerances              = problem.tolerances;
  problem.tolerances.absolute_tolerance    = absolute;
  problem.tolerances.relative_tolerance    = tol.relative;
  problem.tolerances.integrality_tolerance = tol.integrality;

  opt::mip_solver_settings_t<i_t, f_t> solver_settings;
  mip::mip_solver_context_t<i_t, f_t> context(problem.handle_ptr, &problem, solver_settings);
  typename mip::bound_presolve_t<i_t, f_t>::settings_t settings;
  settings.time_limit      = std::numeric_limits<f_t>::infinity();
  settings.iteration_limit = max_rounds;
  mip::bound_presolve_t<i_t, f_t> propagation(context, settings);
  problem.handle_ptr->sync_stream();
  const auto start       = std::chrono::steady_clock::now();
  const auto termination = propagation.solve(problem);
  problem.handle_ptr->sync_stream();
  const double seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  problem.tolerances = saved_tolerances;

  std::string status;
  int rounds = propagation.solve_iter;
  if (propagation.infeas_constraints_count > 0) {
    status = "INFEASIBLE";
  } else if (termination == mip::termination_criterion_t::CONVERGENCE ||
             termination == mip::termination_criterion_t::NO_UPDATE) {
    status = "CONVERGED";
  } else if (termination == mip::termination_criterion_t::ITERATION_LIMIT) {
    status = "ROUND_LIMIT";
  } else {
    status = mip::termination_criterion_to_string(termination);
  }
  // solve_iter excludes the final no-update round that the other propagators count.
  if (termination == mip::termination_criterion_t::CONVERGENCE ||
      termination == mip::termination_criterion_t::NO_UPDATE) {
    ++rounds;
  }

  const auto lower  = cuopt::host_copy(propagation.upd.lb, problem.handle_ptr->get_stream());
  const auto upper  = cuopt::host_copy(propagation.upd.ub, problem.handle_ptr->get_stream());
  long long changed = 0;
  for (i_t v = 0; v < host.n_variables(); ++v) {
    changed += std::abs(lower[v] - host.lower[v]) > tol.bound_update;
    changed += std::abs(upper[v] - host.upper[v]) > tol.bound_update;
  }
  return {status, rounds, changed, seconds, count_infinite_bounds(lower, upper).free};
}

std::string run_instance(const fs::path& path,
                         int max_rounds,
                         const std::string& propagator,
                         f_t bp_absolute)
{
  std::ostringstream row;
  row << instance_name(path) << ',';
  try {
    raft::handle_t handle;
    const auto mps  = opt::io::read_mps<i_t, f_t>(path.string(), false);
    auto op_problem = opt::mps_data_model_to_optimization_problem(&handle, mps);
    mip::problem_t<i_t, f_t> problem(op_problem);
    auto host         = mip::copy_propagation_problem_to_host(problem);
    const auto inputs = count_infinite_bounds(host.lower, host.upper);

    const auto t = propagator == "lb" ? time_load_balanced(problem, host, max_rounds)
                   : propagator == "bp"
                     ? time_bound_presolve(problem, host, max_rounds, bp_absolute)
                     : time_naive(host, max_rounds);
    row << host.n_constraints() << ',' << host.n_variables() << ',' << host.coefficients.size()
        << ',' << t.status << ',' << t.rounds << ',' << t.bound_changes << ',' << t.seconds << ','
        << (t.rounds > 0 ? t.seconds / t.rounds : 0.0) << ',' << inputs.free << ','
        << inputs.lower_only << ',' << inputs.upper_only << ',' << t.free_after;
  } catch (const std::exception& e) {
    std::cerr << "[" << instance_name(path) << "] " << e.what() << '\n';
    row << ",,,ERROR,,,,,,,,";
  }
  return row.str();
}

}  // namespace

int main(int argc, char** argv)
{
  int max_rounds = 50;
  std::string propagator{"naive"};
  f_t bp_absolute = 1e-6;
  std::string csv_path;
  std::vector<fs::path> files;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--rounds" && i + 1 < argc) {
      max_rounds = std::stoi(argv[++i]);
    } else if (arg == "--propagator" && i + 1 < argc) {
      propagator = argv[++i];
      if (propagator != "naive" && propagator != "lb" && propagator != "bp") {
        std::cerr << "--propagator must be naive, lb or bp\n";
        return 1;
      }
    } else if (arg == "--bp-absolute" && i + 1 < argc) {
      bp_absolute = std::stod(argv[++i]);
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
    std::cerr << "Usage: " << argv[0] << " <mps file or directory>... [--rounds N] [--csv out]\n";
    return 1;
  }
  std::sort(files.begin(), files.end());

  std::ofstream csv;
  if (!csv_path.empty()) { csv.open(csv_path); }
  const std::string header =
    "instance,rows,cols,nnz,status,rounds,bound_changes,propagate_seconds,seconds_per_round,"
    "free_vars,lower_inf_only,upper_inf_only,free_vars_after";
  std::cout << header << std::endl;
  if (csv) { csv << header << std::endl; }
  for (const auto& file : files) {
    const auto row = run_instance(file, max_rounds, propagator, bp_absolute);
    std::cout << row << std::endl;
    if (csv) { csv << row << std::endl; }
  }
  return 0;
}
