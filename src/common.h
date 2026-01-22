// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Common utilities and debug helpers.

#ifndef QBLOCK_SRC_COMMON_H_
#define QBLOCK_SRC_COMMON_H_

#include <cstdlib>
#include <iostream>
#include <string>

namespace qblock {

// Debug flags controlled via environment variables.
inline bool IsDebugEnabled() {
  static const bool kIsDebug =
      (nullptr != std::getenv("ANN_DEBUG") &&
       std::string(std::getenv("ANN_DEBUG")) == "1");
  return kIsDebug;
}

inline bool IsAnalysisDebugEnabled() {
  static const bool kAnalysisDebug =
      (nullptr != std::getenv("ANALYSIS_DEBUG") &&
       std::string(std::getenv("ANALYSIS_DEBUG")) == "1");
  return kAnalysisDebug;
}

// Variadic print function for debug output.
template <typename... Args>
inline void DebugPrint(const Args&... args) {
  if (!IsAnalysisDebugEnabled()) return;
  (std::cout << ... << args) << std::endl;
}

}  // namespace qblock

// Legacy compatibility macros.
static const bool IS_DEBUG = qblock::IsDebugEnabled();
static const bool ANALYSIS_DEBUG = qblock::IsAnalysisDebugEnabled();

template <typename... Args>
inline void print(const Args&... args) {
  qblock::DebugPrint(args...);
}

#endif  // QBLOCK_SRC_COMMON_H_
