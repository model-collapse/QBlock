// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Timer utilities for performance measurement and profiling.

#ifndef QBLOCK_SRC_TIMER_H_
#define QBLOCK_SRC_TIMER_H_

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "stop_timer_aggregator.h"

namespace qblock {

// Environment flag for timer debug output.
inline bool IsTimerDebugEnabled() {
  static const bool kEnabled =
      (std::getenv("TIMER_DEBUG") != nullptr &&
       std::string(std::getenv("TIMER_DEBUG")) == "1");
  return kEnabled;
}

// Duration checker with timeout support.
template <class T>
class DurationChecker {
 public:
  explicit DurationChecker(int timeout) : timeout_(timeout) {
    start_time_ = std::chrono::high_resolution_clock::now();
  }

  // Returns true if the specified duration has elapsed.
  bool IsTimeUp() const {
    if (timeout_ <= 0) {
      return false;
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto diff = std::chrono::duration_cast<T>(end - start_time_).count();
    return diff >= timeout_;
  }

 private:
  std::chrono::time_point<std::chrono::high_resolution_clock> start_time_;
  int timeout_;
};

using Duration = DurationChecker<std::chrono::microseconds>;

// RAII timer that prints elapsed time on destruction.
class Timer {
 public:
  explicit Timer(const std::string& tag, int64_t count = 0)
      : tag_(tag), count_(count) {
    start_time_ = std::chrono::high_resolution_clock::now();
  }

  ~Timer() {
    if (!IsTimerDebugEnabled()) {
      return;
    }
    auto elapsed = Get();
    if (count_) {
      std::cout << tag_ << " time: " << elapsed.count()
                << " ms, average time: " << elapsed.count() / count_ << " ms"
                << std::endl;
    } else {
      std::cout << tag_ << " time: " << elapsed.count() << " ms" << std::endl;
    }
  }

  std::chrono::duration<double, std::milli> Get() const {
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start_time_);
  }

 private:
  std::chrono::time_point<std::chrono::high_resolution_clock> start_time_;
  std::string tag_;
  int64_t count_;
};

// Get time unit string for a given ratio type.
template <class T>
std::string GetTimeUnit() {
  if constexpr (std::is_same_v<T, std::milli>) {
    return "ms";
  } else if constexpr (std::is_same_v<T, std::micro>) {
    return "us";
  } else if constexpr (std::is_same_v<T, std::nano>) {
    return "ns";
  } else if constexpr (std::is_same_v<T, std::ratio<1>>) {
    return "s";
  } else if constexpr (std::is_same_v<T, std::ratio<60>>) {
    return "min";
  } else if constexpr (std::is_same_v<T, std::ratio<3600>>) {
    return "h";
  }
  return "unknown";
}

// Reporter that logs timing to stdout.
template <class T>
class LogReporter {
 public:
  void Report(const std::string& group, const std::string& tag,
              std::chrono::duration<double, T> diff) {
    std::cout << tag << " time: " << diff.count() << " " << GetTimeUnit<T>()
              << std::endl;
  }
};

// Reporter that aggregates timing data.
template <class T>
class AggregatedReporter {
 public:
  void Report(const std::string& group, const std::string& tag,
              std::chrono::duration<double, T> diff) {
    stopTimerAggregator[group][tag] += diff;
  }
};

// Stop timer that records multiple timing points.
template <class T, template <class> class Reporter = LogReporter>
class StopTimer {
 public:
  StopTimer() : group_("default group") {}
  explicit StopTimer(const std::string& group) : group_(group) {}

  ~StopTimer() { Done(); }

  void Stop(const std::string& tag) {
    if (!IsTimerDebugEnabled()) {
      return;
    }
    auto now = std::chrono::high_resolution_clock::now();
    stops_.push_back({now, tag});
  }

  void Done() {
    if (!IsTimerDebugEnabled() || stops_.empty()) {
      return;
    }
    auto end = std::chrono::high_resolution_clock::now();
    stops_.push_back({end, "end"});

    auto [last_time, last_tag] = stops_[0];
    for (size_t i = 1; i < stops_.size(); i++) {
      auto [now_time, now_tag] = stops_[i];
      reporter_.Report(group_, last_tag, now_time - last_time);
      last_time = now_time;
      last_tag = now_tag;
    }
    stops_.clear();
  }

 private:
  using TimePoint = std::chrono::time_point<std::chrono::high_resolution_clock>;

  std::string group_;
  std::vector<std::pair<TimePoint, std::string>> stops_;
  Reporter<T> reporter_;
};

}  // namespace qblock

// Legacy compatibility aliases.
template <class T>
using DurationT = qblock::DurationChecker<T>;
using Duration = qblock::Duration;
using Timer = qblock::Timer;

template <class T>
std::string get_time_unit() {
  return qblock::GetTimeUnit<T>();
}

template <class T>
using LogReporter = qblock::LogReporter<T>;

template <class T>
using AggregatedReporter = qblock::AggregatedReporter<T>;

template <class T, template <class> class Reporter = LogReporter>
using StopTimerT = qblock::StopTimer<T, Reporter>;

#endif  // QBLOCK_SRC_TIMER_H_
