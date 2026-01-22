// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0

#include "stop_timer_aggregator.h"

#include <iomanip>
#include <iostream>

namespace {
// ANSI color codes for terminal output.
const std::string kReset = "\033[0m";
const std::string kGreen = "\033[32m";
const std::string kBlue = "\033[34m";
const std::string kYellow = "\033[33m";
const std::string kCyan = "\033[36m";
}  // namespace

namespace qblock {

thread_local CollectorT stop_timer_aggregator;

void StopTimerAggregator::Collect() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& [group, group_collection] : stop_timer_aggregator) {
    for (auto& [tag, duration] : group_collection) {
      collection_[group][tag] += duration;
    }
  }
}

void StopTimerAggregator::Report() {
  for (auto& [group, group_collection] : collection_) {
    std::cout << kGreen << "└── " << group << kReset << std::endl;

    double total = 0;
    for (auto& [tag, duration] : group_collection) {
      total += duration.count();
    }

    auto it = group_collection.begin();
    auto end = group_collection.end();

    for (; it != end; ++it) {
      const auto& [tag, duration] = *it;
      double percentage = (duration.count() / total) * 100;

      bool is_last = (std::next(it) == end);
      std::string prefix = is_last ? "    └── " : "    ├── ";

      std::cout << kBlue << prefix << kReset << kYellow << std::left
                << std::setw(30) << tag << kReset << kCyan << " time: "
                << std::fixed << std::setprecision(2) << duration.count()
                << " ms, " << std::setprecision(1) << percentage << "%"
                << kReset << std::endl;
    }
  }
}

}  // namespace qblock

// Legacy global variable.
thread_local collector_t stopTimerAggregator;
