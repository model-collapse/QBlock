// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Timer aggregation for performance profiling across threads.

#ifndef QBLOCK_SRC_STOP_TIMER_AGGREGATOR_H_
#define QBLOCK_SRC_STOP_TIMER_AGGREGATOR_H_

#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace qblock {

// Type alias for timer collection: group -> tag -> duration.
using CollectorT = std::unordered_map<
    std::string,
    std::unordered_map<std::string, std::chrono::duration<double, std::milli>>>;

// Thread-local timer collection.
extern thread_local CollectorT stop_timer_aggregator;

// Singleton aggregator that collects timing data from all threads.
class StopTimerAggregator {
 public:
  static std::shared_ptr<StopTimerAggregator> Instance() {
    static std::shared_ptr<StopTimerAggregator> instance{
        new StopTimerAggregator()};
    return instance;
  }

  // Collect timing data from current thread.
  void Collect();

  // Report aggregated timing statistics.
  void Report();

  // Non-copyable.
  StopTimerAggregator(const StopTimerAggregator&) = delete;
  StopTimerAggregator& operator=(const StopTimerAggregator&) = delete;

 private:
  StopTimerAggregator() = default;

  CollectorT collection_;
  mutable std::mutex mutex_;
};

}  // namespace qblock

// Legacy compatibility aliases.
using collector_t = qblock::CollectorT;
extern thread_local collector_t stopTimerAggregator;

class StopTimerAggregator {
 public:
  static std::shared_ptr<qblock::StopTimerAggregator> instance() {
    return qblock::StopTimerAggregator::Instance();
  }
};

#endif  // QBLOCK_SRC_STOP_TIMER_AGGREGATOR_H_
