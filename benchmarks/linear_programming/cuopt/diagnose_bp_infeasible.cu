/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Round-by-round diagnosis of bound_presolve_t infeasibility against the naive propagator.
// Usage: diagnose_bp_infeasible <mps> [--absolute TOL] [--relative TOL] [--rounds N] [--dump-rows
// K]
//        [--dump-all-at-end 0|1]

#include <mip_heuristics/fix_and_propagate/fix_and_propagate_naive.cuh>
#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solver_context.cuh>
#include <mip_heuristics/utils.hpp>
#include <presolve/bounds_presolve.cuh>

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <utilities/copy_helpers.hpp>

#include <raft/core/handle.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using i_t     = int;
using f_t     = double;
namespace opt = cuopt::mathematical_optimization;
namespace mip = opt::mip;

struct activity_t {
  f_t min_finite{0}, max_finite{0};
  i_t min_inf{0}, max_inf{0};
  f_t min() const { return min_inf ? -std::numeric_limits<f_t>::infinity() : min_finite; }
  f_t max() const { return max_inf ? std::numeric_limits<f_t>::infinity() : max_finite; }
};

activity_t host_activity(const mip::propagation_problem_t<i_t, f_t>& p,
                         const std::vector<f_t>& lower,
                         const std::vector<f_t>& upper,
                         i_t row,
                         std::vector<f_t>& coeffs,
                         std::vector<f_t>& lows,
                         std::vector<f_t>& highs)
{
  coeffs.clear();
  lows.clear();
  highs.clear();
  activity_t a;
  for (i_t k = p.offsets[row]; k < p.offsets[row + 1]; ++k) {
    const f_t c = p.coefficients[k];
    if (c == 0) { continue; }
    const i_t j  = p.variables[k];
    const f_t lo = c > 0 ? lower[j] : upper[j];
    const f_t hi = c > 0 ? upper[j] : lower[j];
    a.min_inf += !std::isfinite(lo);
    a.max_inf += !std::isfinite(hi);
    coeffs.push_back(c);
    lows.push_back(std::isfinite(lo) ? lo : 0);
    highs.push_back(std::isfinite(hi) ? hi : 0);
  }
  a.min_finite = mip::compensated_dot2(coeffs.data(), lows.data(), coeffs.size());
  a.max_finite = mip::compensated_dot2(coeffs.data(), highs.data(), coeffs.size());
  return a;
}

f_t violation(const activity_t& a, f_t row_lower, f_t row_upper)
{
  return std::max(a.min() - row_upper, row_lower - a.max());
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 2) {
    std::fprintf(stderr,
                 "Usage: %s <mps> [--absolute TOL] [--relative TOL] [--rounds N] [--dump-rows K] "
                 "[--dump-all-at-end 0|1]\n",
                 argv[0]);
    return 1;
  }
  f_t absolute         = 1e-8;
  f_t relative         = 0;
  int max_rounds       = 50;
  int dump_rows        = 5;
  bool dump_all_at_end = false;
  i_t trace_var        = -1;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string arg = argv[i];
    if (arg == "--absolute") { absolute = std::stod(argv[i + 1]); }
    if (arg == "--relative") { relative = std::stod(argv[i + 1]); }
    if (arg == "--rounds") { max_rounds = std::stoi(argv[i + 1]); }
    if (arg == "--dump-rows") { dump_rows = std::stoi(argv[i + 1]); }
    if (arg == "--dump-all-at-end") { dump_all_at_end = std::stoi(argv[i + 1]) != 0; }
    if (arg == "--trace-var") { trace_var = std::stoi(argv[i + 1]); }
  }

  raft::handle_t handle;
  const auto mps  = opt::io::read_mps<i_t, f_t>(argv[1], false);
  auto op_problem = opt::mps_data_model_to_optimization_problem(&handle, mps);
  mip::problem_t<i_t, f_t> problem(op_problem);
  const auto input  = mip::copy_propagation_problem_to_host(problem);
  const auto& p     = input;
  const auto stream = problem.handle_ptr->get_stream();

  problem.tolerances.absolute_tolerance    = absolute;
  problem.tolerances.relative_tolerance    = relative;
  problem.tolerances.integrality_tolerance = 1e-5;

  opt::mip_solver_settings_t<i_t, f_t> solver_settings;
  mip::mip_solver_context_t<i_t, f_t> context(problem.handle_ptr, &problem, solver_settings);
  typename mip::bound_presolve_t<i_t, f_t>::settings_t bp_settings;
  bp_settings.time_limit = std::numeric_limits<f_t>::infinity();
  mip::bound_presolve_t<i_t, f_t> bp(context, bp_settings);

  // Naive with the tolerances bound_presolve_t uses for this absolute tolerance.
  mip::propagation_tolerances_t<f_t> naive_tol;
  naive_tol.absolute                 = absolute;
  naive_tol.relative                 = relative;
  naive_tol.integrality              = 1e-5;
  naive_tol.bound_update             = 1e3 * absolute;
  naive_tol.zero                     = 1e-5;
  naive_tol.min_continuous_reduction = 0;
  auto naive_problem                 = input;
  mip::naive_domain_propagator_t<i_t, f_t> naive(naive_problem, naive_tol);
  bool naive_infeasible = false;

  std::printf("p: rows %d cols %d nnz %zu, absolute %.1e\n",
              p.n_constraints(),
              p.n_variables(),
              p.coefficients.size(),
              absolute);
  std::printf(
    "round gpu_infeas host_viol>abs host_viol>1e-6 max_viol max_viol_row naive_status "
    "bp_tighter naive_tighter\n");

  std::vector<f_t> coeffs, lows, highs;
  bool dumped = false;
  for (int r = 1; r <= max_rounds; ++r) {
    bp.settings.iteration_limit = r;
    bp.solve(problem);
    problem.handle_ptr->sync_stream();
    const auto lower = cuopt::host_copy(bp.upd.lb, stream);
    const auto upper = cuopt::host_copy(bp.upd.ub, stream);

    int viol_abs = 0, viol_6 = 0, worst_row = -1;
    f_t worst = -std::numeric_limits<f_t>::infinity();
    std::vector<std::pair<f_t, i_t>> violated;
    for (i_t row = 0; row < p.n_constraints(); ++row) {
      const auto a = host_activity(p, lower, upper, row, coeffs, lows, highs);
      const f_t v  = violation(a, p.row_lower[row], p.row_upper[row]);
      if (v > absolute) {
        ++viol_abs;
        violated.emplace_back(v, row);
      }
      viol_6 += v > 1e-6;
      if (v > worst) {
        worst     = v;
        worst_row = row;
      }
    }

    if (!naive_infeasible) {
      const auto start_lower = naive_problem.lower;
      const auto start_upper = naive_problem.upper;
      naive_infeasible       = naive.propagate(1).status == mip::propagation_status_t::infeasible;
      if (trace_var >= 0 && naive_problem.lower[trace_var] != start_lower[trace_var]) {
        // Rows that bound trace_var from below: naive's add-back formula vs the residual
        // activity summed without the variable's own term.
        std::printf("trace x%d round %d: lower %.17g -> %.17g\n",
                    trace_var,
                    r,
                    start_lower[trace_var],
                    naive_problem.lower[trace_var]);
        for (i_t row = 0; row < p.n_constraints(); ++row) {
          i_t own = -1;
          for (i_t e = p.offsets[row]; e < p.offsets[row + 1]; ++e) {
            if (p.variables[e] == trace_var) { own = e; }
          }
          if (own < 0) { continue; }
          const f_t a_j  = p.coefficients[own];
          const f_t beta = a_j > 0 ? p.row_lower[row] : p.row_upper[row];
          if (!std::isfinite(beta)) { continue; }
          const auto act = host_activity(p, start_lower, start_upper, row, coeffs, lows, highs);
          const f_t own_bound  = start_upper[trace_var];
          const f_t act_finite = a_j > 0 ? act.max_finite : act.min_finite;
          const i_t act_inf    = a_j > 0 ? act.max_inf : act.min_inf;
          if (act_inf > !std::isfinite(own_bound)) { continue; }
          const f_t add_back = std::isfinite(own_bound) ? (beta - act_finite) / a_j + own_bound
                                                        : (beta - act_finite) / a_j;
          coeffs.clear();
          lows.clear();
          for (i_t e = p.offsets[row]; e < p.offsets[row + 1]; ++e) {
            if (e == own || p.coefficients[e] == 0) { continue; }
            const i_t j  = p.variables[e];
            const f_t hi = (p.coefficients[e] > 0) == (a_j > 0) ? start_upper[j] : start_lower[j];
            coeffs.push_back(p.coefficients[e]);
            lows.push_back(hi);
          }
          const f_t residual = mip::compensated_dot2(coeffs.data(), lows.data(), coeffs.size());
          const f_t direct   = (beta - residual) / a_j;
          if (add_back < start_lower[trace_var] - 1e-6) { continue; }
          std::printf(
            "  row %d [%.17g, %.17g] a_j % g own_upper %.17g act_finite %.17g\n"
            "     add-back candidate %.17g, residual-only candidate %.17g\n",
            row,
            p.row_lower[row],
            p.row_upper[row],
            a_j,
            own_bound,
            act_finite,
            add_back,
            direct);
          for (i_t e = p.offsets[row]; e < p.offsets[row + 1]; ++e) {
            const i_t j = p.variables[e];
            std::printf("    x%-8d %s a=% .17g naive[% .17g, % .17g]\n",
                        j,
                        p.types[j] == opt::var_t::INTEGER ? "I" : "C",
                        p.coefficients[e],
                        start_lower[j],
                        start_upper[j]);
          }
        }
      }
      if (naive_infeasible) {
        // The naive propagator fails either on a row check (absolute + relative) or on a
        // crossed domain (absolute only); rows violated at the round start identify the former.
        int rows_violated = 0;
        for (i_t row = 0; row < p.n_constraints(); ++row) {
          const auto a  = host_activity(p, start_lower, start_upper, row, coeffs, lows, highs);
          const f_t tol = mip::get_cstr_tolerance<i_t, f_t>(
            p.row_lower[row], p.row_upper[row], absolute, relative);
          const bool bad = p.row_lower[row] > p.row_upper[row] + tol ||
                           a.min() > p.row_upper[row] + tol || a.max() < p.row_lower[row] - tol;
          rows_violated += bad;
          if (!bad || rows_violated > 3) { continue; }
          std::printf("  naive row %d: [%.17g, %.17g] act [%.17g, %.17g] tol %.3e\n",
                      row,
                      p.row_lower[row],
                      p.row_upper[row],
                      a.min(),
                      a.max(),
                      tol);
          for (i_t e = p.offsets[row]; e < p.offsets[row + 1]; ++e) {
            const i_t j = p.variables[e];
            std::printf("    x%-8d %s a=% .17g in[% .10g, % .10g] naive[% .17g, % .17g]\n",
                        j,
                        p.types[j] == opt::var_t::INTEGER ? "I" : "C",
                        p.coefficients[e],
                        p.lower[j],
                        p.upper[j],
                        start_lower[j],
                        start_upper[j]);
          }
        }
        std::printf(
          "naive infeasible in round %d: rows violated at round start %d\n", r, rows_violated);
      }
    }
    int bp_tighter = 0, naive_tighter = 0;
    for (i_t j = 0; j < p.n_variables(); ++j) {
      bp_tighter +=
        lower[j] > naive_problem.lower[j] + 1e-6 || upper[j] < naive_problem.upper[j] - 1e-6;
      naive_tighter +=
        naive_problem.lower[j] > lower[j] + 1e-6 || naive_problem.upper[j] < upper[j] - 1e-6;
    }
    std::printf("%5d %10d %13d %14d %9.3e %12d %12s %10d %13d\n",
                r,
                bp.infeas_constraints_count,
                viol_abs,
                viol_6,
                worst,
                worst_row,
                naive_infeasible ? "INFEASIBLE" : "ok",
                bp_tighter,
                naive_tighter);
    std::fflush(stdout);

    if ((!dumped && (viol_abs > 0 || bp.infeas_constraints_count > 0)) ||
        (r == max_rounds && dump_all_at_end)) {
      dumped             = true;
      const auto gpu_min = cuopt::host_copy(bp.upd.min_activity, stream);
      const auto gpu_max = cuopt::host_copy(bp.upd.max_activity, stream);
      std::sort(violated.rbegin(), violated.rend());
      if (violated.empty()) {
        for (i_t row = 0; row < p.n_constraints(); ++row) {
          const f_t eps = absolute;
          if (mip::min_activity_value(gpu_min[row]) > p.row_upper[row] + eps ||
              mip::max_activity_value(gpu_max[row]) < p.row_lower[row] - eps) {
            violated.emplace_back(0, row);
          }
        }
      }
      for (int k = 0; k < std::min<int>(dump_rows, violated.size()); ++k) {
        const i_t row = violated[k].second;
        const auto a  = host_activity(p, lower, upper, row, coeffs, lows, highs);
        std::printf(
          "\n== row %d: [%.17g, %.17g] nnz %d\n   host act [%.17g, %.17g] (inf %d/%d), "
          "gpu act (prev bounds) [%.17g, %.17g], violation %.3e\n",
          row,
          p.row_lower[row],
          p.row_upper[row],
          p.offsets[row + 1] - p.offsets[row],
          a.min(),
          a.max(),
          a.min_inf,
          a.max_inf,
          mip::min_activity_value(gpu_min[row]),
          mip::max_activity_value(gpu_max[row]),
          violated[k].first);
        int shown = 0;
        for (i_t e = p.offsets[row]; e < p.offsets[row + 1] && shown < 40; ++e, ++shown) {
          const i_t j = p.variables[e];
          std::printf(
            "   x%-8d %s a=% .17g in[% .10g, % .10g] bp[% .17g, % .17g] naive[% .17g, % .17g]\n",
            j,
            p.types[j] == opt::var_t::INTEGER ? "I" : "C",
            p.coefficients[e],
            p.lower[j],
            p.upper[j],
            lower[j],
            upper[j],
            naive_problem.lower[j],
            naive_problem.upper[j]);
        }
      }
      std::printf("\n");
    }
  }
  return 0;
}
