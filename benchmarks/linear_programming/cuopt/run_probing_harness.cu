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
//                     (rows recomputed, infinite count and owner index, rows push bounds)
//   block_per_fixing_v2  as committed in cb37c288 (rows recomputed, all their variables are
//                     candidates, column walks); from scratch/probing/, only when present
//   block_per_fixing_v4  v2 plus infinite count and owner index for the candidates; from
//                     scratch/probing/, only when present
//   naive             naive_domain_propagator_t on the CPU, one run per fixing
//
// Usage: probing_harness <mps file> [--strategies sequential,multi,block_per_fixing]
//        [--root naive|bp] [--probes N] [--sample first|spread] [--rounds R] [--root-rounds R]
//        [--threads T] [--long-row L] [--batch B] [--counts] [--check] [--checksum]
//        [--long-rows]
// --batch B evaluates the fixings B at a time, every strategy on each batch in turn, reusing the
// same B result slots, for runs whose slots would not fit in GPU memory at once; the reported
// times are sums over the batches. With --check a second set of B slots holds the reference.
// --threads and --long-row set the block size and the long-row threshold of block_per_fixing.
// A block_per_fixing strategy may carry a number, as in block_per_fixing:32, which replaces
// --threads for that entry, so one run can compare several settings.
// --per-batch also prints, per strategy, the sum and the largest of the batch propagation times
// of the last repetition and the five slowest batches; with --batch 1 these are the times of the
// single fixings, each in a launch of its own.
// --reach prints, for the first batch of the first listed strategy, how far the fixings reach:
// the rounds and the number of changed variables over all fixings, and for the five fixings
// with the most changed variables and those listed in --describe i,j,... also the matrix entries
// in the columns of the changed variables and in the rows that contain one.
// --repeat N times every strategy N times on the same fixings and prints the median, minimum
// and maximum; the counts are those of the last repetition, the --check differences are summed
// over all repetitions.
// --counts also prints how many fixings ended converged, infeasible and at the round limit.
// --check keeps the results of the first listed strategy and compares every later strategy with
// them, fixing by fixing: whether both call the fixing infeasible, and, when neither does, how
// many variables have a bound differing by more than compare_tolerance. Bounds of infeasible
// fixings are not compared: propagation stops at the detection, at a strategy-specific point.
// --checksum prints, per strategy, a checksum of the bounds, statuses and round counts of all
// fixings; two runs of a strategy gave bit-identical results when their checksums are equal.
// --long-rows prints, for every row longer than --long-row, its length, its sides and the number
// of infinite terms in its minimum and maximum activity at the root.

#include "probing/block_per_fixing_strategy.hpp"
#include "probing/multi_strategy.hpp"
#include "probing/naive_strategy.hpp"
#include "probing/probing_strategy.hpp"
#include "probing/sequential_strategy.hpp"
#include "propagation_postprocess.hpp"

// Comparison kernels kept in the untracked scratch/ folder at the repository root.
#if __has_include("../../../scratch/probing/block_per_fixing_v2_strategy.hpp") && \
                  __has_include("../../../scratch/probing/block_per_fixing_v4_strategy.hpp")
#define PROBING_HARNESS_SCRATCH_STRATEGIES 1
#include "../../../scratch/probing/block_per_fixing_v2_strategy.hpp"
#include "../../../scratch/probing/block_per_fixing_v4_strategy.hpp"
#endif

#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <presolve/bounds_presolve.cuh>

#include <utilities/copy_helpers.hpp>

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <thrust/count.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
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

const std::vector<std::string> known_strategies{"sequential",
                                                "multi",
                                                "block_per_fixing",
#ifdef PROBING_HARNESS_SCRATCH_STRATEGIES
                                                "block_per_fixing_v2",
                                                "block_per_fixing_v4",
#endif
                                                "naive"};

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
  int repeat{1};
  bool per_batch{false};
  bool reach{false};
  std::vector<std::size_t> describe;
  int batch{0};  // fixings per batch; 0: all at once
  bool counts{false};
  bool check{false};
  bool checksum{false};
  bool long_rows{false};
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
        if (std::find(known_strategies.begin(),
                      known_strategies.end(),
                      name.substr(0, name.find(':'))) == known_strategies.end()) {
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
    } else if (arg == "--repeat" && has_value) {
      options.repeat = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--batch" && has_value) {
      options.batch = std::stoi(argv[++i]);
    } else if (arg == "--reach") {
      options.reach = true;
    } else if (arg == "--describe" && has_value) {
      std::stringstream list(argv[++i]);
      for (std::string index; std::getline(list, index, ',');) {
        options.describe.push_back(std::stoull(index));
      }
    } else if (arg == "--per-batch") {
      options.per_batch = true;
    } else if (arg == "--counts") {
      options.counts = true;
    } else if (arg == "--check") {
      options.check = true;
    } else if (arg == "--checksum") {
      options.checksum = true;
    } else if (arg == "--long-rows") {
      options.long_rows = true;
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
                      activities_t(problem.n_constraints, stream)};
  const auto stale = encode_activities(problem,
                                       bp.upd.lb.data(),
                                       bp.upd.ub.data(),
                                       bp.upd.min_activity.data(),
                                       bp.upd.max_activity.data(),
                                       1,
                                       root.activities,
                                       0);
  if (stale != 0) { throw std::runtime_error("root activities disagree with the root bounds"); }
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
  const std::string& spec,
  const options_t& options,
  mip::problem_t<i_t, f_t>& problem,
  mip::mip_solver_context_t<i_t, f_t>& context,
  mip::bound_presolve_t<i_t, f_t>& bp,
  const mip::propagation_tolerances_t<f_t>& naive_tolerances)
{
  // "name" or "name:number".
  const auto colon       = spec.find(':');
  const std::string name = spec.substr(0, colon);
  const int number       = colon == std::string::npos ? -1 : std::stoi(spec.substr(colon + 1));
  if (name == "sequential") {
    return std::make_unique<sequential_strategy_t>(problem, bp, options.max_rounds);
  }
  if (name == "multi") {
    return std::make_unique<multi_strategy_t>(problem, context, options.max_rounds);
  }
  if (name == "block_per_fixing") {
    block_per_fixing_strategy_t::propagator_t::settings_t settings;
    settings.max_rounds         = options.max_rounds;
    settings.threads_per_block  = number >= 0 ? number : options.threads;
    settings.long_row_threshold = options.long_row;
    return std::make_unique<block_per_fixing_strategy_t>(problem, settings);
  }
#ifdef PROBING_HARNESS_SCRATCH_STRATEGIES
  if (name == "block_per_fixing_v2") {
    block_per_fixing_v2_strategy_t::propagator_t::settings_t settings;
    settings.max_rounds         = options.max_rounds;
    settings.threads_per_block  = number >= 0 ? number : options.threads;
    settings.long_row_threshold = options.long_row;
    return std::make_unique<block_per_fixing_v2_strategy_t>(problem, settings);
  }
  if (name == "block_per_fixing_v4") {
    block_per_fixing_v4_strategy_t::propagator_t::settings_t settings;
    settings.max_rounds         = options.max_rounds;
    settings.threads_per_block  = number >= 0 ? number : options.threads;
    settings.long_row_threshold = options.long_row;
    return std::make_unique<block_per_fixing_v4_strategy_t>(problem, settings);
  }
#endif
  return std::make_unique<naive_strategy_t>(
    problem.handle_ptr, naive_tolerances, options.max_rounds);
}

struct comparison_t {
  long long infeasibility_differs{0};  // fixings only one of the two strategies calls infeasible
  long long status_differs{0};         // fixings whose status differs in any way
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
    if (reference_status[s] != status[s]) { ++comparison.status_differs; }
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

// Order-independent checksum of n values: the sum of a 64-bit mix of each value's bits and its
// position, offset by salt.
template <typename value_t>
std::uint64_t checksum_of(const value_t* values,
                          std::size_t n,
                          std::uint64_t salt,
                          const raft::handle_t& handle)
{
  return thrust::transform_reduce(
    handle.get_thrust_policy(),
    thrust::counting_iterator<std::size_t>(0),
    thrust::counting_iterator<std::size_t>(n),
    [values, salt] __device__(std::size_t i) -> std::uint64_t {
      std::uint64_t bits  = 0;
      const value_t value = values[i];
      memcpy(&bits, &value, sizeof(value_t));
      std::uint64_t x = bits ^ ((i + salt) * 0x9E3779B97F4A7C15ull);
      x ^= x >> 30;
      x *= 0xBF58476D1CE4E5B9ull;
      x ^= x >> 27;
      x *= 0x94D049BB133111EBull;
      x ^= x >> 31;
      return x;
    },
    std::uint64_t{0},
    thrust::plus<std::uint64_t>());
}

// Checksum of the bounds, statuses and round counts of the first n_fixings slots, which start at
// fixing number first_fixing of the run.
std::uint64_t checksum_results(const probing_results_t& results,
                               std::size_t n_fixings,
                               std::size_t first_fixing,
                               const raft::handle_t& handle)
{
  const std::uint64_t salt = first_fixing * results.n_variables;
  return checksum_of(results.lb.data(), n_fixings * results.n_variables, salt, handle) +
         3 * checksum_of(results.ub.data(), n_fixings * results.n_variables, salt, handle) +
         5 * checksum_of(results.status.data(), n_fixings, first_fixing, handle) +
         7 * checksum_of(results.rounds.data(), n_fixings, first_fixing, handle);
}

// --long-rows: the rows longer than long_row, with the infinite terms of their root activities.
void print_long_rows(const probing_root_t& root, i_t long_row, const raft::handle_t& handle)
{
  const auto stream       = handle.get_stream();
  const auto min_infinite = cuopt::host_copy(root.activities.min_infinite, stream);
  const auto max_infinite = cuopt::host_copy(root.activities.max_infinite, stream);
  const auto& p           = root.host;
  std::cout << "rows longer than " << long_row
            << ": row, length, lower side, upper side, infinite terms in min activity, in max "
               "activity\n";
  for (i_t row = 0; row < p.n_constraints(); ++row) {
    const i_t length = p.offsets[row + 1] - p.offsets[row];
    if (length <= long_row) { continue; }
    std::cout << "  " << row << ", " << length << ", " << p.row_lower[row] << ", "
              << p.row_upper[row] << ", " << mip::infinite_term_count(min_infinite[row]) << ", "
              << mip::infinite_term_count(max_infinite[row]) << '\n';
  }
  std::cout << '\n';
}

}  // namespace

// --reach: see the usage comment. A variable counts as changed when a bound differs from the
// root; the fixed variable is one of them.
void print_reach(const probing_root_t& root,
                 const probing_results_t& results,
                 const std::vector<fixing_t>& fixings,
                 std::vector<std::size_t> describe,
                 const raft::handle_t& handle)
{
  const auto stream   = handle.get_stream();
  const auto& p       = root.host;
  const std::size_t n = p.n_variables();
  const auto status   = cuopt::host_copy(results.status.data(), fixings.size(), stream);
  const auto rounds   = cuopt::host_copy(results.rounds.data(), fixings.size(), stream);
  std::vector<long long> changed(fixings.size());
  const f_t* root_lb = root.lb.data();
  const f_t* root_ub = root.ub.data();
  for (std::size_t s = 0; s < fixings.size(); ++s) {
    const f_t* lb = results.lb.data() + s * n;
    const f_t* ub = results.ub.data() + s * n;
    changed[s]    = thrust::count_if(handle.get_thrust_policy(),
                                  thrust::counting_iterator<std::size_t>(0),
                                  thrust::counting_iterator<std::size_t>(n),
                                  [lb, ub, root_lb, root_ub] __device__(std::size_t v) {
                                    return lb[v] != root_lb[v] || ub[v] != root_ub[v];
                                  });
  }
  const auto quantiles = [](std::vector<long long> values) {
    std::sort(values.begin(), values.end());
    const auto at = [&](double q) { return values[std::size_t(q * (values.size() - 1))]; };
    std::cout << "median " << at(0.5) << ", 90% " << at(0.9) << ", 99% " << at(0.99) << ", max "
              << values.back();
  };
  std::cout << "reach of " << fixings.size() << " fixings\n  rounds: ";
  quantiles({rounds.begin(), rounds.end()});
  std::cout << "\n  changed variables: ";
  quantiles(changed);
  std::cout << '\n';

  std::vector<std::size_t> order(fixings.size());
  for (std::size_t s = 0; s < order.size(); ++s) {
    order[s] = s;
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return changed[a] > changed[b];
  });
  for (std::size_t k = 0; k < std::min<std::size_t>(5, order.size()); ++k) {
    if (std::find(describe.begin(), describe.end(), order[k]) == describe.end()) {
      describe.push_back(order[k]);
    }
  }
  std::vector<i_t> column_length(n, 0);
  for (const i_t v : p.variables) {
    ++column_length[v];
  }
  std::cout << "  fixing: variable=value, status, rounds, changed variables, entries in their "
               "columns (longest column), rows containing one, entries in those rows (longest "
               "row)\n";
  for (const std::size_t s : describe) {
    if (s >= fixings.size()) { continue; }
    const auto lb = cuopt::host_copy(results.lb.data() + s * n, n, stream);
    const auto ub = cuopt::host_copy(results.ub.data() + s * n, n, stream);
    std::vector<char> is_changed(n);
    long long column_entries = 0;
    i_t longest_column       = 0;
    for (std::size_t v = 0; v < n; ++v) {
      is_changed[v] = lb[v] != p.lower[v] || ub[v] != p.upper[v];
      if (!is_changed[v]) { continue; }
      column_entries += column_length[v];
      longest_column = std::max(longest_column, column_length[v]);
    }
    long long n_rows = 0, row_entries = 0;
    i_t longest_row = 0;
    for (i_t row = 0; row < p.n_constraints(); ++row) {
      bool touched = false;
      for (i_t k = p.offsets[row]; k < p.offsets[row + 1] && !touched; ++k) {
        touched = is_changed[p.variables[k]];
      }
      if (!touched) { continue; }
      const i_t length = p.offsets[row + 1] - p.offsets[row];
      ++n_rows;
      row_entries += length;
      longest_row = std::max(longest_row, length);
    }
    std::cout << "  " << s << ": x" << fixings[s].variable << '=' << fixings[s].value << ", "
              << (status[s] == converged    ? "converged"
                  : status[s] == infeasible ? "infeasible"
                                            : "round limit")
              << ", " << rounds[s] << ", " << changed[s] << ", " << column_entries << " ("
              << longest_column << "), " << n_rows << ", " << row_entries << " (" << longest_row
              << ")\n";
  }
  std::cout << '\n';
}

int main(int argc, char** argv)
{
  options_t options;
  if (!parse_options(argc, argv, options)) {
    std::cerr << "Usage: " << argv[0]
              << " <mps file> [--strategies sequential,multi,block_per_fixing,naive]"
                 " [--root naive|bp] [--probes N] [--sample first|spread] [--rounds R]"
                 " [--root-rounds R] [--threads T] [--long-row L] [--batch B] [--counts]"
                 " [--check] [--checksum] [--long-rows] [--repeat N]\n";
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
  const auto root = make_device_root(problem, bp, snapshot);
  if (options.long_rows) { print_long_rows(root, options.long_row, handle); }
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
    // The results have batch_size slots, which may be a single one.
    strategies.back()->run(
      root, {fixings.begin(), fixings.begin() + std::min<std::size_t>(2, batch_size)}, *results);
  }

  struct totals_t {
    probing_timing_t timing;
    long long converged{0}, infeasible{0}, round_limit{0};
    std::size_t stale_activity_rows{0};
    comparison_t comparison;
    std::uint64_t checksum{0};
  };
  std::vector<totals_t> totals(strategies.size());
  // Per strategy, the times of every repetition.
  std::vector<std::vector<double>> propagation_times(strategies.size());
  std::vector<std::vector<double>> setup_times(strategies.size());
  // Per strategy, the propagation time of every batch of the last repetition.
  std::vector<std::vector<double>> batch_times(strategies.size());
  // --check: the first strategy's results of the current batch.
  auto reference = options.check ? make_results() : nullptr;
  for (int repetition = 0; repetition < options.repeat; ++repetition) {
    for (auto& total : totals) {
      total.timing    = probing_timing_t{};
      total.converged = total.infeasible = total.round_limit = 0;
      total.stale_activity_rows                              = 0;
      total.checksum                                         = 0;
    }
    for (auto& times : batch_times) {
      times.clear();
    }
    for (std::size_t begin = 0; begin < fixings.size(); begin += batch_size) {
      const std::size_t end = std::min(begin + batch_size, fixings.size());
      const std::vector<fixing_t> batch(fixings.begin() + begin, fixings.begin() + end);
      for (std::size_t k = 0; k < strategies.size(); ++k) {
        results->stale_activity_rows = 0;
        const auto timing            = strategies[k]->run(root, batch, *results);
        auto& total                  = totals[k];
        total.stale_activity_rows += results->stale_activity_rows;
        total.timing.propagation_seconds += timing.propagation_seconds;
        batch_times[k].push_back(timing.propagation_seconds);
        total.timing.setup_seconds += timing.setup_seconds;
        const auto status = cuopt::host_copy(results->status.data(), batch.size(), stream);
        total.converged += std::count(status.begin(), status.end(), i_t(converged));
        total.infeasible += std::count(status.begin(), status.end(), i_t(infeasible));
        total.round_limit += std::count(status.begin(), status.end(), i_t(round_limit));
        if (options.checksum) {
          total.checksum += checksum_results(*results, batch.size(), begin, handle);
        }
        if (options.reach && k == 0 && begin == 0 && repetition == 0) {
          print_reach(root, *results, batch, options.describe, handle);
        }
        if (!options.check) { continue; }
        if (k == 0) {
          std::swap(reference, results);
          continue;
        }
        const auto c = compare_results(*reference, *results, batch.size(), handle);
        total.comparison.infeasibility_differs += c.infeasibility_differs;
        total.comparison.status_differs += c.status_differs;
        total.comparison.compared += c.compared;
        total.comparison.fixings_differ += c.fixings_differ;
        total.comparison.variables_differ += c.variables_differ;
      }
    }
    for (std::size_t k = 0; k < strategies.size(); ++k) {
      propagation_times[k].push_back(totals[k].timing.propagation_seconds);
      setup_times[k].push_back(totals[k].timing.setup_seconds);
    }
  }

  // Median (the upper one of an even number), minimum and maximum of the repetitions.
  const auto print_times = [](std::vector<double> times) {
    std::sort(times.begin(), times.end());
    std::cout << times[times.size() / 2];
    if (times.size() > 1) { std::cout << " [" << times.front() << ", " << times.back() << "]"; }
  };

  for (std::size_t k = 0; k < strategies.size(); ++k) {
    const auto& total = totals[k];
    std::cout << options.strategies[k] << ": ";
    print_times(propagation_times[k]);
    std::cout << " s for " << fixings.size() << " fixings";
    if (total.timing.setup_seconds > 0) {
      std::cout << " (+ ";
      print_times(setup_times[k]);
      std::cout << " s setup)";
    }
    if (options.repeat > 1) { std::cout << ", median [min, max] of " << options.repeat << " runs"; }
    if (options.counts) {
      std::cout << "; converged " << total.converged << ", infeasible " << total.infeasible
                << ", round limit " << total.round_limit;
    }
    if (options.checksum) { std::cout << "; checksum " << std::hex << total.checksum << std::dec; }
    if (total.stale_activity_rows > 0) {
      std::cout << "; " << total.stale_activity_rows
                << " saved row activities older than the final bounds";
    }
    std::cout << '\n';
    if (options.per_batch) {
      const auto& times = batch_times[k];
      std::vector<std::size_t> order(times.size());
      for (std::size_t b = 0; b < order.size(); ++b) {
        order[b] = b;
      }
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return times[a] > times[b];
      });
      double sum = 0;
      for (const double t : times) {
        sum += t;
      }
      std::cout << "  " << times.size() << " batches: sum " << sum << " s, median "
                << times[order[order.size() / 2]] << " s, slowest (batch: s)";
      for (std::size_t b = 0; b < std::min<std::size_t>(5, order.size()); ++b) {
        std::cout << ' ' << order[b] << ": " << times[order[b]];
      }
      std::cout << '\n';
    }
    if (options.check && k > 0) {
      const auto& c = total.comparison;
      std::cout << "  vs " << options.strategies[0] << ": " << c.infeasibility_differs
                << " fixings differ in infeasibility, " << c.status_differs << " in status; of "
                << c.compared << " compared, " << c.fixings_differ << " differ in bounds ("
                << c.variables_differ << " variables in total)\n";
    }
  }
  return 0;
}
