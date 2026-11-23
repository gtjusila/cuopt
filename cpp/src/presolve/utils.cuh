/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

namespace cuopt::mathematical_optimization::mip {

enum class termination_criterion_t {
  TIME_LIMIT,
  ITERATION_LIMIT,
  CONVERGENCE,
  INFEASIBLE,
  NO_UPDATE
};

inline const char* termination_criterion_to_string(termination_criterion_t criterion)
{
  switch (criterion) {
    case termination_criterion_t::TIME_LIMIT: return "TIME_LIMIT";
    case termination_criterion_t::ITERATION_LIMIT: return "ITERATION_LIMIT";
    case termination_criterion_t::CONVERGENCE: return "CONVERGENCE";
    case termination_criterion_t::INFEASIBLE: return "INFEASIBLE";
    case termination_criterion_t::NO_UPDATE: return "NO_UPDATE";
  }
  return "UNKNOWN";
}

}  // namespace cuopt::mathematical_optimization::mip
