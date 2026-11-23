/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "fix_and_propagate_cpu_reference.cuh"

#include <cuopt/error.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <mip_heuristics/mip_constants.hpp>
#include <mip_heuristics/solution/solution.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <mip_heuristics/utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>

namespace cuopt::mathematical_optimization::mip {
namespace {

// Keep the finite part separate from infinite contributions so removing a free
// variable's contribution never requires infinity minus infinity.
template <typename f_t>
struct cached_activity_sum_t {
  f_t value{0};
  f_t correction{0};
  int infinities{0};

  f_t finite_value() const { return value + correction; }

  void update(f_t coefficient, f_t old_bound, f_t new_bound)
  {
    if (old_bound == new_bound) { return; }
    const bool old_finite = std::isfinite(old_bound);
    const bool new_finite = std::isfinite(new_bound);
    infinities += !new_finite - !old_finite;
    const f_t coefficients[]{1, -coefficient, coefficient};
    const f_t bounds[]{correction, old_finite ? old_bound : 0, new_finite ? new_bound : 0};
    value = compensated_dot2_with_correction(coefficients, bounds, 3, correction, value);
  }
};

template <typename i_t, typename f_t>
class domain_propagator_t {
 public:
  explicit domain_propagator_t(propagation_problem_t<i_t, f_t>& p,
                               propagation_tolerances_t<f_t> tolerances = {})
    : p_(p),
      tolerances_(tolerances),
      minimum_(p.row_lower.size()),
      maximum_(p.row_lower.size()),
      queued_round_(p.row_lower.size(), -1),
      entry_rows_(p.coefficients.size()),
      column_offsets_(p.lower.size() + 1, 0)
  {
    for (size_t v = 0; v < p_.lower.size(); ++v) {
      if (p_.types[v] == var_t::INTEGER) {
        p_.lower[v] = std::ceil(p_.lower[v] - tolerances_.integrality);
        p_.upper[v] = std::floor(p_.upper[v] + tolerances_.integrality);
      }
      if (p_.lower[v] > p_.upper[v] + tolerances_.absolute) {
        infeasible_ = true;
        return;
      }
      if (p_.types[v] == var_t::INTEGER && p_.lower[v] == 0 && p_.upper[v] == 1) {
        binaries_.push(v);
      }
    }
    for (size_t row = 0; row < minimum_.size(); ++row) {
      for (int k = p_.offsets[row]; k < p_.offsets[row + 1]; ++k) {
        if (p_.coefficients[k] == 0) { continue; }
        entry_rows_[k] = row;
        ++column_offsets_[p_.variables[k] + 1];
      }
      recompute_row(row);
      enqueue(row, 0);
    }
    std::partial_sum(column_offsets_.begin(), column_offsets_.end(), column_offsets_.begin());
    incident_entries_.resize(column_offsets_.back());
    auto next = column_offsets_;
    for (size_t k = 0; k < p_.coefficients.size(); ++k) {
      if (p_.coefficients[k] != 0) { incident_entries_[next[p_.variables[k]]++] = k; }
    }
  }

  bool fix_variable(int variable, f_t value)
  {
    if (value < p_.lower[variable] || value > p_.upper[variable]) {
      infeasible_ = true;
      return false;
    }
    update_bounds(variable, value, value);
    return true;
  }

  std::size_t mark()
  {
    cuopt_assert(!infeasible_ && queue_.empty(), "Trail marks require a propagated parent");
    // Standalone propagation never marks a decision and needs no change history.
    track_changes_ = true;
    return trail_.size();
  }

  void undo(std::size_t mark)
  {
    cuopt_assert(mark <= trail_.size(), "Invalid propagation trail mark");
    // All marks are at fixpoints. Discard work belonging to the failed subtree.
    while (!queue_.empty()) {
      queued_round_[queue_.top().second] = -1;
      queue_.pop();
    }
    propagating_   = false;
    infeasible_    = false;
    current_round_ = 0;
    current_row_   = -1;
    while (trail_.size() > mark) {
      const auto change = trail_.back();
      trail_.pop_back();
      // Reverse the bound changes and their incident activity contributions.
      update_bounds(change.variable, change.lower, change.upper, true);
    }
  }

  int first_unfixed_binary()
  {
    while (!binaries_.empty()) {
      const int variable = binaries_.top();
      if (p_.lower[variable] == 0 && p_.upper[variable] == 1) { return variable; }
      binaries_.pop();
    }
    return -1;
  }

  propagation_result_t propagate(int max_rounds = 1000)
  {
    propagation_result_t result{propagation_status_t::converged};
    if (infeasible_) {
      result.status = propagation_status_t::infeasible;
      return finish(result);
    }
    propagating_ = true;
    while (!queue_.empty()) {
      const auto [round, row] = queue_.top();
      if (round >= max_rounds) {
        result.status = propagation_status_t::round_limit;
        return finish(result);
      }
      queue_.pop();
      if (queued_round_[row] != round) { continue; }
      queued_round_[row] = -1;
      current_round_     = round;
      current_row_       = row;
      if (result.rounds <= round) {
        result.rounds = round + 1;
        result.bound_changes_per_round.resize(result.rounds, 0);
      }
      ++result.rows_processed;
      const f_t min_activity =
        minimum_[row].infinities ? -infinity() : minimum_[row].finite_value();
      const f_t max_activity = maximum_[row].infinities ? infinity() : maximum_[row].finite_value();
      const f_t feasibility_tolerance = get_cstr_tolerance<i_t, f_t>(
        p_.row_lower[row], p_.row_upper[row], tolerances_.absolute, tolerances_.relative);
      if (p_.row_lower[row] > p_.row_upper[row] + feasibility_tolerance ||
          min_activity > p_.row_upper[row] + feasibility_tolerance ||
          max_activity < p_.row_lower[row] - feasibility_tolerance) {
        infeasible_   = true;
        result.status = propagation_status_t::infeasible;
        return finish(result);
      }
      if (min_activity >= p_.row_lower[row] && max_activity <= p_.row_upper[row]) { continue; }
      for (int k = p_.offsets[row]; k < p_.offsets[row + 1]; ++k) {
        const int v = p_.variables[k];
        const f_t a = p_.coefficients[k];
        if (a == 0 || p_.lower[v] == p_.upper[v]) { continue; }
        const f_t residual_min =
          std::isfinite(p_.row_upper[row]) ? residual(row, k, false) : -infinity();
        const f_t residual_max =
          std::isfinite(p_.row_lower[row]) ? residual(row, k, true) : infinity();
        f_t lower = p_.lower[v], upper = p_.upper[v];
        if (std::isfinite(p_.row_lower[row]) && std::isfinite(residual_max) &&
            !exceeds_candidate_cap((p_.row_lower[row] - residual_max) / a)) {
          const f_t candidate = (p_.row_lower[row] - residual_max) / a;
          if (a > 0) {
            lower = std::max(lower, candidate);
          } else {
            upper = std::min(upper, candidate);
          }
        }
        if (std::isfinite(p_.row_upper[row]) && std::isfinite(residual_min) &&
            !exceeds_candidate_cap((p_.row_upper[row] - residual_min) / a)) {
          const f_t candidate = (p_.row_upper[row] - residual_min) / a;
          if (a > 0) {
            upper = std::min(upper, candidate);
          } else {
            lower = std::max(lower, candidate);
          }
        }
        if (p_.types[v] == var_t::INTEGER) {
          lower = std::ceil(lower - tolerances_.integrality);
          upper = std::floor(upper + tolerances_.integrality);
        }
        if (lower > upper + tolerances_.absolute) {
          infeasible_   = true;
          result.status = propagation_status_t::infeasible;
          return finish(result);
        }
        const bool lower_changed = std::abs(lower - p_.lower[v]) > tolerances_.bound_update;
        const bool upper_changed = std::abs(upper - p_.upper[v]) > tolerances_.bound_update;
        if (!lower_changed && !upper_changed) { continue; }
        const int changes = lower_changed + upper_changed;
        result.bound_changes += changes;
        result.bound_changes_per_round.back() += changes;
        update_bounds(v, lower_changed ? lower : p_.lower[v], upper_changed ? upper : p_.upper[v]);
      }
    }
    return finish(result);
  }

 private:
  static f_t infinity() { return std::numeric_limits<f_t>::infinity(); }

  // Only the raw candidate is checked, so a current bound above the cap can still be tightened.
  bool exceeds_candidate_cap(f_t candidate) const
  {
    return tolerances_.max_candidate_bound > 0 &&
           std::abs(candidate) > tolerances_.max_candidate_bound;
  }

  void enqueue(int row, int round)
  {
    if (queued_round_[row] >= 0 && queued_round_[row] <= round) { return; }
    queued_round_[row] = round;
    queue_.emplace(round, row);
  }

  void recompute_row(int row)
  {
    const int begin = p_.offsets[row], length = p_.offsets[row + 1] - begin;
    entries_scanned_ += length;
    minimum_[row] = {};
    maximum_[row] = {};
    if (length == 0) { return; }
    min_bounds_.resize(length);
    max_bounds_.resize(length);
    for (int j = 0; j < length; ++j) {
      const int k = begin + j, v = p_.variables[k];
      const f_t a    = p_.coefficients[k];
      const f_t low  = a == 0 ? 0 : (a > 0 ? p_.lower[v] : p_.upper[v]);
      const f_t high = a == 0 ? 0 : (a > 0 ? p_.upper[v] : p_.lower[v]);
      min_bounds_[j] = std::isfinite(low) ? low : 0;
      max_bounds_[j] = std::isfinite(high) ? high : 0;
      minimum_[row].infinities += !std::isfinite(low);
      maximum_[row].infinities += !std::isfinite(high);
    }
    minimum_[row].value = compensated_dot2_with_correction(
      p_.coefficients.data() + begin, min_bounds_.data(), length, minimum_[row].correction);
    maximum_[row].value = compensated_dot2_with_correction(
      p_.coefficients.data() + begin, max_bounds_.data(), length, maximum_[row].correction);
  }

  void update_bounds(int variable, f_t lower, f_t upper, bool restoring = false)
  {
    const f_t old_lower = p_.lower[variable], old_upper = p_.upper[variable];
    if (lower == old_lower && upper == old_upper) { return; }
    if (track_changes_ && !restoring) { trail_.push_back({variable, old_lower, old_upper}); }
    p_.lower[variable] = lower;
    p_.upper[variable] = upper;
    // A general integer can become binary after tightening, even before the
    // last selected index. Keep the selection order correct without full scans.
    if (p_.types[variable] == var_t::INTEGER && lower == 0 && upper == 1 &&
        (old_lower != 0 || old_upper != 1)) {
      binaries_.push(variable);
    }
    for (int pos = column_offsets_[variable]; pos < column_offsets_[variable + 1]; ++pos) {
      const int k = incident_entries_[pos], row = entry_rows_[k];
      const f_t a       = p_.coefficients[k];
      const f_t old_min = minimum_[row].finite_value(), old_max = maximum_[row].finite_value();
      minimum_[row].update(a, a > 0 ? old_lower : old_upper, a > 0 ? lower : upper);
      maximum_[row].update(a, a > 0 ? old_upper : old_lower, a > 0 ? upper : lower);
      ++activity_updates_;
      // Rebuild after a large cancellation rather than accumulating its numerical noise.
      if (std::abs(minimum_[row].finite_value()) < std::abs(old_min) * f_t{1e-3} ||
          std::abs(maximum_[row].finite_value()) < std::abs(old_max) * f_t{1e-3}) {
        recompute_row(row);
      }
      if (!restoring) {
        enqueue(row,
                propagating_ && row <= current_row_ ? current_round_ + 1
                : propagating_                      ? current_round_
                                                    : 0);
      }
    }
  }

  f_t residual(int row, int entry, bool maximum)
  {
    const auto& activity = maximum ? maximum_[row] : minimum_[row];
    const f_t a          = p_.coefficients[entry];
    const int v          = p_.variables[entry];
    const f_t bound =
      maximum ? (a > 0 ? p_.upper[v] : p_.lower[v]) : (a > 0 ? p_.lower[v] : p_.upper[v]);
    if (activity.infinities - !std::isfinite(bound) > 0) {
      return maximum ? infinity() : -infinity();
    }
    if (!std::isfinite(bound)) { return activity.finite_value(); }
    const f_t coefficients[]{1, -a};
    const f_t values[]{activity.correction, bound};
    const f_t value = compensated_dot2(coefficients, values, 2, activity.value);
    const f_t scale = std::max(std::abs(activity.value), std::abs(a * bound));
    if (scale == 0 || std::abs(value) > scale * f_t{1e-9}) { return value; }
    // A dominant own contribution can hide the residual below the activity's
    // precision. Recompute just this residual with compensated accumulation.
    const int begin = p_.offsets[row], length = p_.offsets[row + 1] - begin;
    min_bounds_.resize(length);
    entries_scanned_ += length;
    for (int j = 0; j < length; ++j) {
      const int k = begin + j, variable = p_.variables[k];
      const f_t coefficient = p_.coefficients[k];
      min_bounds_[j]        = k == entry || coefficient == 0 ? 0
                              : maximum ? (coefficient > 0 ? p_.upper[variable] : p_.lower[variable])
                                        : (coefficient > 0 ? p_.lower[variable] : p_.upper[variable]);
    }
    return compensated_dot2(p_.coefficients.data() + begin, min_bounds_.data(), length);
  }

  propagation_result_t finish(propagation_result_t result)
  {
    propagating_                    = false;
    result.activity_entries_scanned = std::exchange(entries_scanned_, 0);
    result.activity_updates         = std::exchange(activity_updates_, 0);
    return result;
  }

  propagation_problem_t<i_t, f_t>& p_;
  struct bound_change_t {
    int variable;
    f_t lower, upper;
  };
  std::vector<bound_change_t> trail_;
  propagation_tolerances_t<f_t> tolerances_;
  std::vector<cached_activity_sum_t<f_t>> minimum_, maximum_;
  std::vector<int> queued_round_, entry_rows_, column_offsets_, incident_entries_;
  std::priority_queue<std::pair<int, int>,
                      std::vector<std::pair<int, int>>,
                      std::greater<std::pair<int, int>>>
    queue_;
  std::priority_queue<int, std::vector<int>, std::greater<int>> binaries_;
  std::vector<f_t> min_bounds_, max_bounds_;
  std::int64_t entries_scanned_{0}, activity_updates_{0};
  int current_round_{0}, current_row_{-1};
  bool propagating_{false}, infeasible_{false}, track_changes_{false};
};

}  // namespace

// Standalone host propagation. The DFS below retains the same cache between fixings.
// Each CSR row must contain at most one entry per variable.
template <typename i_t, typename f_t>
propagation_result_t propagate_domains_cpu(propagation_problem_t<i_t, f_t>& p,
                                           int max_rounds,
                                           propagation_tolerances_t<f_t> tolerances)
{
  cuopt_expects(std::isfinite(tolerances.absolute) && tolerances.absolute >= 0 &&
                  std::isfinite(tolerances.relative) && tolerances.relative >= 0 &&
                  std::isfinite(tolerances.integrality) && tolerances.integrality >= 0 &&
                  std::isfinite(tolerances.bound_update) && tolerances.bound_update >= 0 &&
                  tolerances.max_candidate_bound >= 0,
                error_type_t::ValidationError,
                "Invalid propagation tolerance");
  cuopt_expects(tolerances.min_continuous_reduction == 0,
                error_type_t::ValidationError,
                "min_continuous_reduction is only supported by the naive propagator");
  domain_propagator_t<i_t, f_t> propagator(p, tolerances);
  return propagator.propagate(max_rounds);
}

template <typename i_t, typename f_t>
propagation_result_t propagate_domains_cpu(propagation_problem_t<i_t, f_t>& p,
                                           int max_rounds,
                                           f_t tolerance)
{
  return propagate_domains_cpu(
    p, max_rounds, propagation_tolerances_t<f_t>{tolerance, f_t{0}, tolerance, tolerance});
}

template <typename i_t, typename f_t>
propagation_problem_t<i_t, f_t> copy_propagation_problem_to_host(const problem_t<i_t, f_t>& problem)
{
  const auto stream = problem.handle_ptr->get_stream();
  propagation_problem_t<i_t, f_t> p;
  p.offsets      = cuopt::host_copy(problem.offsets, stream);
  p.variables    = cuopt::host_copy(problem.variables, stream);
  p.coefficients = cuopt::host_copy(problem.coefficients, stream);
  p.row_lower    = cuopt::host_copy(problem.constraint_lower_bounds, stream);
  p.row_upper    = cuopt::host_copy(problem.constraint_upper_bounds, stream);
  p.types        = cuopt::host_copy(problem.variable_types, stream);
  for (auto bounds : cuopt::host_copy(problem.variable_bounds, stream)) {
    p.lower.push_back(get_lower(bounds));
    p.upper.push_back(get_upper(bounds));
  }
  return p;
}

namespace {

void accumulate_propagation(propagation_result_t& total, const propagation_result_t& next)
{
  total.status = next.status;
  total.rounds += next.rounds;
  total.bound_changes += next.bound_changes;
  total.rows_processed += next.rows_processed;
  total.activity_entries_scanned += next.activity_entries_scanned;
  total.activity_updates += next.activity_updates;
  total.bound_changes_per_round.insert(total.bound_changes_per_round.end(),
                                       next.bound_changes_per_round.begin(),
                                       next.bound_changes_per_round.end());
}

struct binary_decision_t {
  int variable;
  int value;
  bool second_branch{false};
  std::size_t trail_mark{0};
};

bool advance_dfs_path(std::vector<binary_decision_t>& path)
{
  while (!path.empty()) {
    auto& last = path.back();
    if (!last.second_branch) {
      last.value         = 1 - last.value;
      last.second_branch = true;
      return true;
    }
    path.pop_back();
  }
  return false;
}

double remaining_search_time(std::chrono::steady_clock::time_point start, double limit)
{
  return limit - std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

template <typename i_t, typename f_t>
bool complete_fixed_domains(mip_solver_context_t<i_t, f_t>& context,
                            const propagation_problem_t<i_t, f_t>& original,
                            const propagation_problem_t<i_t, f_t>& fixed,
                            const std::vector<f_t>& objective,
                            double remaining_seconds,
                            solution_t<i_t, f_t>& candidate,
                            double& lp_seconds)
{
  bool all_fixed = true;
  for (size_t v = 0; v < fixed.lower.size(); ++v) {
    all_fixed &= std::isfinite(fixed.lower[v]) && fixed.lower[v] == fixed.upper[v];
  }
  if (all_fixed) {
    candidate.copy_new_assignment(fixed.lower);
  } else {
    // Only integer decisions survive into the LP. Continuous bounds and rows
    // come from the original model, without any objective or dual cuts.
    auto lower = original.lower, upper = original.upper;
    for (size_t v = 0; v < lower.size(); ++v) {
      if (original.types[v] == var_t::INTEGER) { lower[v] = upper[v] = fixed.lower[v]; }
    }
    optimization_problem_t<i_t, f_t> lp(context.handle_ptr);
    lp.set_csr_constraint_matrix(original.coefficients.data(),
                                 original.coefficients.size(),
                                 original.variables.data(),
                                 original.variables.size(),
                                 original.offsets.data(),
                                 original.offsets.size());
    lp.set_constraint_lower_bounds(original.row_lower.data(), original.row_lower.size());
    lp.set_constraint_upper_bounds(original.row_upper.data(), original.row_upper.size());
    lp.set_objective_coefficients(objective.data(), objective.size());
    lp.set_variable_lower_bounds(lower.data(), lower.size());
    lp.set_variable_upper_bounds(upper.data(), upper.size());
    const std::vector<var_t> continuous(lower.size(), var_t::CONTINUOUS);
    lp.set_variable_types(continuous.data(), continuous.size());
    pdlp_solver_settings_t<i_t, f_t> settings;
    settings.method     = method_t::PDLP;
    settings.presolver  = presolver_t::None;
    settings.time_limit = remaining_seconds;
    settings.set_optimality_tolerance(f_t{1e-8});
    const auto start  = std::chrono::steady_clock::now();
    const auto result = solve_lp(lp, settings);
    lp_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (result.get_termination_status() != pdlp_termination_status_t::Optimal &&
        result.get_termination_status() != pdlp_termination_status_t::PrimalFeasible) {
      return false;
    }
    candidate.copy_new_assignment(result.get_primal_solution());
  }
  return candidate.compute_feasibility() && candidate.compute_max_variable_violation() <=
                                              context.settings.get_tolerances().absolute_tolerance;
}

}  // namespace

template <typename i_t, typename f_t>
fixing_result_t fix_and_propagate_cpu_reference(mip_solver_context_t<i_t, f_t>& context,
                                                solution_t<i_t, f_t>& solution,
                                                const fixing_settings_t& settings)
{
  cuopt_expects(!context.problem_ptr->maximize,
                error_type_t::ValidationError,
                "Fix-and-propagate currently requires minimization");
  cuopt_expects(settings.max_backtracks >= 0,
                error_type_t::ValidationError,
                "DFS requires a nonnegative backtrack limit");
  fixing_result_t result;
  if (solution.compute_feasibility() && solution.compute_max_variable_violation() <=
                                          context.settings.get_tolerances().absolute_tolerance) {
    result.status = fixing_status_t::solution_found;
    return result;
  }
  const auto original = copy_propagation_problem_to_host(*context.problem_ptr);
  const auto objective =
    cuopt::host_copy(context.problem_ptr->objective_coefficients, context.handle_ptr->get_stream());
  const auto start = std::chrono::steady_clock::now();
  std::vector<binary_decision_t> path;
  auto p                 = original;
  auto propagation_start = std::chrono::steady_clock::now();
  domain_propagator_t<i_t, f_t> propagator(p);
  while (true) {
    if (context.preempt_heuristic_solver_.load() ||
        remaining_search_time(start, context.settings.time_limit) <= 0) {
      result.status = fixing_status_t::interrupted;
      return result;
    }
    result.passes.emplace_back();
    auto& pass = result.passes.back();
    if (!path.empty()) {
      pass.pinned_variable = path.back().variable;
      pass.pinned_value    = path.back().value;
    }
    if (!path.empty()) {
      // The parent domains and activities were restored by undo before this pass.
      propagator.fix_variable(path.back().variable, path.back().value);
    }
    accumulate_propagation(pass.propagation, propagator.propagate());
    int binary = propagator.first_unfixed_binary();
    while (pass.propagation.status == propagation_status_t::converged && binary >= 0) {
      if (context.preempt_heuristic_solver_.load() ||
          remaining_search_time(start, context.settings.time_limit) <= 0) {
        pass.depth = path.size();
        pass.propagation_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - propagation_start)
            .count();
        result.status = fixing_status_t::interrupted;
        return result;
      }
      const int value = objective[binary] > 0 ? 1 : 0;
      path.push_back({binary, value, false, propagator.mark()});
      propagator.fix_variable(binary, value);
      ++pass.decisions;
      accumulate_propagation(pass.propagation, propagator.propagate());
      binary = propagator.first_unfixed_binary();
    }
    pass.depth = path.size();
    pass.propagation_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - propagation_start).count();
    fixing_status_t outcome = fixing_status_t::search_exhausted;
    if (pass.propagation.status == propagation_status_t::infeasible) {
      outcome = fixing_status_t::infeasible;
    } else if (pass.propagation.status == propagation_status_t::round_limit) {
      outcome = fixing_status_t::round_limit;
    } else {
      pass.leaf = true;
      ++result.leaves;
      for (size_t v = 0; v < p.lower.size(); ++v) {
        if (p.types[v] == var_t::INTEGER && p.lower[v] != p.upper[v]) { ++pass.unfixed_integers; }
      }
      if (pass.unfixed_integers != 0) {
        outcome = fixing_status_t::unfixed_integer;
      } else {
        const double remaining = remaining_search_time(start, context.settings.time_limit);
        if (remaining <= 0 || context.preempt_heuristic_solver_.load()) {
          result.status = fixing_status_t::interrupted;
          return result;
        }
        solution_t<i_t, f_t> candidate(*context.problem_ptr);
        if (complete_fixed_domains(
              context, original, p, objective, remaining, candidate, pass.lp_seconds)) {
          pass.completed = true;
          pass.objective = candidate.get_user_objective();
          solution.copy_from(candidate);
          result.status = fixing_status_t::solution_found;
          return result;
        } else {
          outcome = fixing_status_t::completion_failed;
        }
      }
    }
    // Only failed branches reach backtracking; a feasible completion returns above.
    if (context.preempt_heuristic_solver_.load() ||
        remaining_search_time(start, context.settings.time_limit) <= 0) {
      result.status = fixing_status_t::interrupted;
      return result;
    }
    if (!advance_dfs_path(path)) {
      result.status = result.leaves > 0 ? fixing_status_t::search_exhausted : outcome;
      return result;
    }
    if (result.backtracks >= settings.max_backtracks) {
      result.status = fixing_status_t::backtrack_limit;
      return result;
    }
    ++result.backtracks;
    propagation_start = std::chrono::steady_clock::now();
    propagator.undo(path.back().trail_mark);
  }
}

#if MIP_INSTANTIATE_FLOAT
template propagation_result_t propagate_domains_cpu<int, float>(propagation_problem_t<int, float>&,
                                                                int,
                                                                propagation_tolerances_t<float>);
template propagation_result_t propagate_domains_cpu<int, float>(propagation_problem_t<int, float>&,
                                                                int,
                                                                float);
template propagation_problem_t<int, float> copy_propagation_problem_to_host<int, float>(
  const problem_t<int, float>&);
template fixing_result_t fix_and_propagate_cpu_reference<int, float>(
  mip_solver_context_t<int, float>&, solution_t<int, float>&, const fixing_settings_t&);
#endif

#if MIP_INSTANTIATE_DOUBLE
template propagation_result_t propagate_domains_cpu<int, double>(
  propagation_problem_t<int, double>&, int, propagation_tolerances_t<double>);
template propagation_result_t propagate_domains_cpu<int, double>(
  propagation_problem_t<int, double>&, int, double);
template propagation_problem_t<int, double> copy_propagation_problem_to_host<int, double>(
  const problem_t<int, double>&);
template fixing_result_t fix_and_propagate_cpu_reference<int, double>(
  mip_solver_context_t<int, double>&, solution_t<int, double>&, const fixing_settings_t&);
#endif

}  // namespace cuopt::mathematical_optimization::mip
