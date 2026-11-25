/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

// Test harness for the probing use case: from a propagated root, fix one binary, propagate,
// return to the root, repeat. Every strategy (probing/probing_strategy.hpp) evaluates the same
// fixings from the same root; the harness reports the time each one takes.
//
// 1. Root: propagate the original problem (--root naive|bp), then fix near-fixed variables.
//    The root bounds are written into the device problem and their row activities computed.
// 2. Fixings: N binaries (original bounds [0, 1]) the root leaves unfixed, either the first N by
//    index (--sample first) or N evenly spaced over all of them (--sample spread), each at 0
//    and at 1.
// 3. Each strategy in --strategies evaluates all fixings into result slots, after an untimed
//    warm-up call on the first variable.
//
// Strategies:
//   sequential        bound_presolve_t, one call per fixing
//   multi             multi_probe_t, one call per variable (both values)
//   block_per_fixing  block_per_fixing_propagator_t, one kernel launch, one block per fixing
//   naive             naive_domain_propagator_t on the CPU, one run per fixing
//
// Usage: probing_harness <mps file> [--strategies sequential,multi,block_per_fixing]
//        [--root naive|bp] [--probes N] [--sample first|spread] [--rounds R] [--root-rounds R]
//        [--threads T] [--long-row L] [--batch B] [--counts] [--check]
// --batch B evaluates the fixings B at a time, every strategy on each batch in turn, reusing the
// same B result slots, for runs whose slots would not fit in GPU memory at once; the reported
// times are sums over the batches. With --check a second set of B slots holds the reference.
// --threads and --long-row set the block size and the long-row threshold of block_per_fixing.
// --counts also prints how many fixings ended converged, infeasible and at the round limit.
// --check keeps the results of the first listed strategy and compares every later strategy with
// them, fixing by fixing: whether both call the fixing infeasible, and, when neither does, how
// many variables have a bound differing by more than compare_tolerance. Bounds of infeasible
// fixings are not compared: propagation stops at the detection, at a strategy-specific point.

#include "probing/block_per_fixing_strategy.hpp"
#include "probing/multi_strategy.hpp"
#include "probing/naive_strategy.hpp"
#include "probing/probing_strategy.hpp"
#include "probing/sequential_strategy.hpp"
#include "propagation_postprocess.hpp"

#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <presolve/bounds_presolve.cuh>

#include <utilities/copy_helpers.hpp>

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace cuopt_benchmarks;
namespace opt = cuopt::mathematical_optimization;

// Solver tolerances of the run; the propagation thresholds follow from them
// (naive_propagation_tolerances, fix_and_propagate/propagation_rules.cuh).
constexpr f_t absolute_tolerance    = 1e-6;
constexpr f_t relative_tolerance    = 0;
constexpr f_t integrality_tolerance = 1e-5;
// Root post-processing: a variable whose bounds are within fixed_tolerance, or cross by at most
// the integrality tolerance, is fixed.
constexpr f_t fixed_tolerance = 1e-9;

// --check: two strategies agree on a bound when it differs by at most this (equal infinities
// agree).
constexpr f_t compare_tolerance = 1e-6;

const std::vector<std::string> known_strategies{"sequential", "multi", "block_per_fixing", "naive"};

struct options_t {
  std::string mps_path;
  std::vector<std::string> strategies{"sequential", "multi", "block_per_fixing"};
  std::string root{"naive"};
  std::string sample{"first"};
  int n_probes{10};
  int max_rounds{50};
  int root_rounds{1000};
  int threads{256};
  int long_row{1024};
  int batch{0};  // fixings per batch; 0: all at once
  bool counts{false};
  bool check{false};
};

bool parse_options(int argc, char** argv, options_t& options)
{
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const bool has_value  = i + 1 < argc;
    if (arg == "--strategies" && has_value) {
      options.strategies.clear();
      std::stringstream list(argv[++i]);
      for (std::string name; std::getline(list, name, ',');) {
        if (std::find(known_strategies.begin(), known_strategies.end(), name) ==
            known_strategies.end()) {
          std::cerr << "Unknown strategy '" << name << "'\n";
          return false;
        }
        options.strategies.push_back(name);
      }
    } else if (arg == "--root" && has_value) {
      options.root = argv[++i];
    } else if (arg == "--sample" && has_value) {
      options.sample = argv[++i];
    } else if (arg == "--probes" && has_value) {
      options.n_probes = std::stoi(argv[++i]);
    } else if (arg == "--rounds" && has_value) {
      options.max_rounds = std::stoi(argv[++i]);
    } else if (arg == "--root-rounds" && has_value) {
      options.root_rounds = std::stoi(argv[++i]);
    } else if (arg == "--threads" && has_value) {
      options.threads = std::stoi(argv[++i]);
    } else if (arg == "--long-row" && has_value) {
      options.long_row = std::stoi(argv[++i]);
    } else if (arg == "--batch" && has_value) {
      options.batch = std::stoi(argv[++i]);
    } else if (arg == "--counts") {
      options.counts = true;
    } else if (arg == "--check") {
      options.check = true;
    } else {
      options.mps_path = arg;
    }
  }
  return !options.mps_path.empty() && !options.strategies.empty() &&
         (options.root == "naive" || options.root == "bp") &&
         (options.sample == "first" || options.sample == "spread");
}

// Propagates the original problem and returns false if it is infeasible. On success
// snapshot.lower/upper hold the root bounds.
bool propagate_root(const options_t& options,
                    mip::problem_t<i_t, f_t>& problem,
                    mip::bound_presolve_t<i_t, f_t>& bp,
                    const mip::propagation_tolerances_t<f_t>& naive_tolerances,
                    mip::propagation_problem_t<i_t, f_t>& snapshot)
{
  const auto stream = problem.handle_ptr->get_stream();
  if (options.root == "bp") {
    bp.settings.time_limit      = std::numeric_limits<f_t>::infinity();
    bp.settings.iteration_limit = options.root_rounds;
    const auto termination      = bp.solve(problem);
    problem.handle_ptr->sync_stream();
    std::cout << "root bp: " << mip::termination_criterion_to_string(termination) << " after "
              << bp.solve_iter << " rounds\n";
    if (bp.infeas_constraints_count > 0) { return false; }
    snapshot.lower = cuopt::host_copy(bp.upd.lb, stream);
    snapshot.upper = cuopt::host_copy(bp.upd.ub, stream);
  } else {
    mip::naive_domain_propagator_t<i_t, f_t> propagator(snapshot, naive_tolerances);
    const auto result = propagator.propagate(options.root_rounds);
    std::cout << "root naive: " << result.rounds << " rounds, " << result.bound_changes
              << " bound changes\n";
    if (result.status == mip::propagation_status_t::infeasible) { return false; }
  }

  std::vector<bool> is_integer(snapshot.n_variables());
  for (i_t v = 0; v < snapshot.n_variables(); ++v) {
    is_integer[v] = snapshot.types[v] == opt::var_t::INTEGER;
  }
  const auto fixed = fix_near_fixed_variables(
    snapshot.lower, snapshot.upper, is_integer, fixed_tolerance, integrality_tolerance);
  if (fixed.infeasible()) { return false; }
  // Round integer bounds once.
  {
    mip::naive_domain_propagator_t<i_t, f_t> canonicalize(snapshot, naive_tolerances);
  }
  return true;
}

// Writes the root bounds into the device problem and returns them with their row activities.
probing_root_t make_device_root(mip::problem_t<i_t, f_t>& problem,
                                mip::bound_presolve_t<i_t, f_t>& bp,
                                const mip::propagation_problem_t<i_t, f_t>& snapshot)
{
  const auto stream = problem.handle_ptr->get_stream();
  auto bounds       = cuopt::host_copy(problem.variable_bounds, stream);
  for (i_t v = 0; v < snapshot.n_variables(); ++v) {
    cuopt::get_lower(bounds[v]) = snapshot.lower[v];
    cuopt::get_upper(bounds[v]) = snapshot.upper[v];
  }
  raft::copy(problem.variable_bounds.data(), bounds.data(), bounds.size(), stream);

  bp.calculate_activity_on_problem_bounds(problem);
  probing_root_t root{snapshot,
                      cuopt::device_copy(bp.upd.lb, stream),
                      cuopt::device_copy(bp.upd.ub, stream),
                      cuopt::device_copy(bp.upd.min_activity, stream),
                      cuopt::device_copy(bp.upd.max_activity, stream)};
  problem.handle_ptr->sync_stream();
  return root;
}

// Both values of n_probes binaries the root leaves unfixed.
std::vector<fixing_t> sample_fixings(const options_t& options,
                                     const mip::propagation_problem_t<i_t, f_t>& snapshot,
                                     const std::vector<f_t>& original_lower,
                                     const std::vector<f_t>& original_upper)
{
  std::vector<i_t> unfixed_binaries;
  for (i_t v = 0; v < snapshot.n_variables(); ++v) {
    const bool binary =
      snapshot.types[v] == opt::var_t::INTEGER && original_lower[v] == 0 && original_upper[v] == 1;
    if (binary && snapshot.lower[v] < snapshot.upper[v]) { unfixed_binaries.push_back(v); }
  }
  const std::size_t n_sample =
    std::min<std::size_t>(std::max(options.n_probes, 0), unfixed_binaries.size());
  std::vector<fixing_t> fixings;
  for (std::size_t k = 0; k < n_sample; ++k) {
    const std::size_t position =
      options.sample == "spread" ? k * unfixed_binaries.size() / n_sample : k;
    fixings.push_back({unfixed_binaries[position], 0.0});
    fixings.push_back({unfixed_binaries[position], 1.0});
  }
  std::cout << "fixings: " << fixings.size() << " (" << n_sample << " of "
            << unfixed_binaries.size() << " unfixed binaries, " << options.sample
            << ", both values)\n";
  return fixings;
}

std::unique_ptr<probing_strategy_t> make_strategy(
  const std::string& name,
  const options_t& options,
  mip::problem_t<i_t, f_t>& problem,
  mip::mip_solver_context_t<i_t, f_t>& context,
  mip::bound_presolve_t<i_t, f_t>& bp,
  const mip::propagation_tolerances_t<f_t>& naive_tolerances)
{
  if (name == "sequential") {
    return std::make_unique<sequential_strategy_t>(problem, bp, options.max_rounds);
  }
  if (name == "multi") {
    return std::make_unique<multi_strategy_t>(problem, context, options.max_rounds);
  }
  if (name == "block_per_fixing") {
    block_per_fixing_strategy_t::propagator_t::settings_t settings;
    settings.max_rounds         = options.max_rounds;
    settings.threads_per_block  = options.threads;
    settings.long_row_threshold = options.long_row;
    return std::make_unique<block_per_fixing_strategy_t>(problem, settings);
  }
  return std::make_unique<naive_strategy_t>(
    problem.handle_ptr, naive_tolerances, options.max_rounds);
}

struct comparison_t {
  long long infeasibility_differs{0};  // fixings only one of the two strategies calls infeasible
  long long compared{0};               // fixings neither calls infeasible
  long long fixings_differ{0};         // of those, fixings with at least one differing bound
  long long variables_differ{0};       // differing variables summed over those fixings
};

// Compares the first n_fixings slots.
comparison_t compare_results(const probing_results_t& reference,
                             const probing_results_t& results,
                             std::size_t n_fixings,
                             const raft::handle_t& handle)
{
  const auto stream           = handle.get_stream();
  const auto reference_status = cuopt::host_copy(reference.status.data(), n_fixings, stream);
  const auto status           = cuopt::host_copy(results.status.data(), n_fixings, stream);
  const std::size_t n         = results.n_variables;
  comparison_t comparison;
  for (std::size_t s = 0; s < n_fixings; ++s) {
    const bool infeasible_a = reference_status[s] == infeasible;
    const bool infeasible_b = status[s] == infeasible;
    if (infeasible_a != infeasible_b) { ++comparison.infeasibility_differs; }
    if (infeasible_a || infeasible_b) { continue; }
    ++comparison.compared;
    const f_t* lb_a = reference.lb.data() + s * n;
    const f_t* ub_a = reference.ub.data() + s * n;
    const f_t* lb_b = results.lb.data() + s * n;
    const f_t* ub_b = results.ub.data() + s * n;
    const long long differing =
      thrust::count_if(handle.get_thrust_policy(),
                       thrust::counting_iterator<std::size_t>(0),
                       thrust::counting_iterator<std::size_t>(n),
                       [lb_a, ub_a, lb_b, ub_b] __device__(std::size_t v) {
                         const bool lb_differs =
                           lb_a[v] != lb_b[v] && !(abs(lb_a[v] - lb_b[v]) <= compare_tolerance);
                         const bool ub_differs =
                           ub_a[v] != ub_b[v] && !(abs(ub_a[v] - ub_b[v]) <= compare_tolerance);
                         return lb_differs || ub_differs;
                       });
    comparison.fixings_differ += differing > 0;
    comparison.variables_differ += differing;
  }
  return comparison;
}

}  // namespace

int main(int argc, char** argv)
{
  options_t options;
  if (!parse_options(argc, argv, options)) {
    std::cerr << "Usage: " << argv[0]
              << " <mps file> [--strategies sequential,multi,block_per_fixing,naive]"
                 " [--root naive|bp] [--probes N] [--sample first|spread] [--rounds R]"
                 " [--root-rounds R] [--threads T] [--long-row L] [--batch B] [--counts]"
                 " [--check]\n";
    return 1;
  }

  raft::handle_t handle;
  const auto stream = handle.get_stream();
  const auto mps    = opt::io::read_mps<i_t, f_t>(options.mps_path, false);
  auto op_problem   = opt::mps_data_model_to_optimization_problem(&handle, mps);
  mip::problem_t<i_t, f_t> problem(op_problem);
  problem.tolerances.absolute_tolerance    = absolute_tolerance;
  problem.tolerances.relative_tolerance    = relative_tolerance;
  problem.tolerances.integrality_tolerance = integrality_tolerance;
  opt::mip_solver_settings_t<i_t, f_t> solver_settings;
  mip::mip_solver_context_t<i_t, f_t> context(problem.handle_ptr, &problem, solver_settings);
  mip::bound_presolve_t<i_t, f_t> bp(context);
  const auto naive_tolerances = mip::naive_propagation_tolerances<f_t>(problem.tolerances);

  auto snapshot             = mip::copy_propagation_problem_to_host(problem);
  const auto original_lower = snapshot.lower;
  const auto original_upper = snapshot.upper;
  std::cout << "instance: " << snapshot.n_constraints() << " rows, " << snapshot.n_variables()
            << " columns, " << snapshot.variables.size() << " nonzeros\n";

  if (!propagate_root(options, problem, bp, naive_tolerances, snapshot)) {
    std::cerr << "the root is infeasible\n";
    return 1;
  }
  const auto root    = make_device_root(problem, bp, snapshot);
  const auto fixings = sample_fixings(options, snapshot, original_lower, original_upper);
  if (fixings.empty()) { return 0; }
  const std::size_t batch_size =
    options.batch > 0 ? std::min<std::size_t>(options.batch, fixings.size()) : fixings.size();
  std::cout << "result slots: "
            << probing_results_t::gigabytes(
                 batch_size, snapshot.n_variables(), snapshot.n_constraints())
            << " GB per strategy (" << batch_size << " fixings per batch)\n\n";

  // Every strategy gets an untimed first call on one variable, so one-time costs (loading the
  // kernels, first allocations) are not attributed to it.
  const auto make_results = [&] {
    return std::make_unique<probing_results_t>(
      batch_size, snapshot.n_variables(), snapshot.n_constraints(), stream);
  };
  auto results = make_results();
  std::vector<std::unique_ptr<probing_strategy_t>> strategies;
  for (const auto& name : options.strategies) {
    strategies.push_back(make_strategy(name, options, problem, context, bp, naive_tolerances));
    strategies.back()->run(root, {fixings[0], fixings[1]}, *results);
  }

  struct totals_t {
    probing_timing_t timing;
    long long converged{0}, infeasible{0}, round_limit{0};
    comparison_t comparison;
  };
  std::vector<totals_t> totals(strategies.size());
  // --check: the first strategy's results of the current batch.
  auto reference = options.check ? make_results() : nullptr;
  for (std::size_t begin = 0; begin < fixings.size(); begin += batch_size) {
    const std::size_t end = std::min(begin + batch_size, fixings.size());
    const std::vector<fixing_t> batch(fixings.begin() + begin, fixings.begin() + end);
    for (std::size_t k = 0; k < strategies.size(); ++k) {
      const auto timing = strategies[k]->run(root, batch, *results);
      auto& total       = totals[k];
      total.timing.propagation_seconds += timing.propagation_seconds;
      total.timing.setup_seconds += timing.setup_seconds;
      const auto status = cuopt::host_copy(results->status.data(), batch.size(), stream);
      total.converged += std::count(status.begin(), status.end(), i_t(converged));
      total.infeasible += std::count(status.begin(), status.end(), i_t(infeasible));
      total.round_limit += std::count(status.begin(), status.end(), i_t(round_limit));
      if (!options.check) { continue; }
      if (k == 0) {
        std::swap(reference, results);
        continue;
      }
      const auto c = compare_results(*reference, *results, batch.size(), handle);
      total.comparison.infeasibility_differs += c.infeasibility_differs;
      total.comparison.compared += c.compared;
      total.comparison.fixings_differ += c.fixings_differ;
      total.comparison.variables_differ += c.variables_differ;
    }
  }

  for (std::size_t k = 0; k < strategies.size(); ++k) {
    const auto& total = totals[k];
    std::cout << strategies[k]->name() << ": " << total.timing.propagation_seconds << " s for "
              << fixings.size() << " fixings";
    if (total.timing.setup_seconds > 0) {
      std::cout << " (+ " << total.timing.setup_seconds << " s setup)";
    }
    if (options.counts) {
      std::cout << "; converged " << total.converged << ", infeasible " << total.infeasible
                << ", round limit " << total.round_limit;
    }
    std::cout << '\n';
    if (options.check && k > 0) {
      const auto& c = total.comparison;
      std::cout << "  vs " << strategies[0]->name() << ": " << c.infeasibility_differs
                << " fixings differ in infeasibility; of " << c.compared << " compared, "
                << c.fixings_differ << " differ in bounds (" << c.variables_differ
                << " variables in total)\n";
    }
  }
  return 0;
}
