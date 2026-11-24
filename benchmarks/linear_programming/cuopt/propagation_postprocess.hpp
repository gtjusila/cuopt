/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// FIX_AND_PROPAGATE_EXPERIMENT: research code of the fix-and-propagate branch, not for production.

#pragma once

// Post-processing after an initial bound propagation, for the benchmark runners.
// bound_presolve_t writes lower and upper bounds independently and never reconciles them, so
// rounding noise can leave a continuous variable at e.g. [0, -3.7e-17]; solve_lp then rejects the
// problem as primal infeasible because of the crossing bounds.
//
// A variable is fixed when its bounds are within fixed_tolerance of each other (upper - lower <=
// fixed_tolerance) or cross by at most crossing_tolerance: an integer variable to the integer
// nearest its lower bound, a continuous variable to its lower bound. Bounds that cross by more
// than crossing_tolerance mean the domain is empty, and the result is marked infeasible.

#include <cmath>
#include <vector>

namespace cuopt_benchmarks {

struct fixed_variable_stats_t {
  long long integers_fixed{0};    // integer variables whose bounds this step changed
  long long continuous_fixed{0};  // continuous variables whose bounds this step changed
  long long crossings{0};         // variables that had lower > upper before this step
  long long empty_domains{0};     // variables with lower > upper + crossing_tolerance
  bool infeasible() const { return empty_domains > 0; }
};

template <typename f_t>
fixed_variable_stats_t fix_near_fixed_variables(std::vector<f_t>& lower,
                                                std::vector<f_t>& upper,
                                                const std::vector<bool>& is_integer,
                                                f_t fixed_tolerance,
                                                f_t crossing_tolerance)
{
  fixed_variable_stats_t stats;
  for (std::size_t v = 0; v < lower.size(); ++v) {
    if (!std::isfinite(lower[v]) || !std::isfinite(upper[v])) { continue; }
    const f_t gap = upper[v] - lower[v];
    if (gap > fixed_tolerance) { continue; }
    stats.crossings += gap < 0;
    if (gap < -crossing_tolerance) {
      ++stats.empty_domains;
      continue;
    }
    const f_t value = is_integer[v] ? std::round(lower[v]) : lower[v];
    if (lower[v] == value && upper[v] == value) { continue; }
    lower[v] = value;
    upper[v] = value;
    ++(is_integer[v] ? stats.integers_fixed : stats.continuous_fixed);
  }
  return stats;
}

}  // namespace cuopt_benchmarks
