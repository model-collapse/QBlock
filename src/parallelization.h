// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Utilities for parallel execution of batch tasks.

#ifndef QBLOCK_SRC_PARALLELIZATION_H_
#define QBLOCK_SRC_PARALLELIZATION_H_

#include <algorithm>
#include <future>
#include <thread>
#include <vector>

namespace qblock {

class Parallelization {
 public:
  // Run a member function in parallel across a range [0, total).
  // Returns futures for each worker's result.
  template <typename Ret, typename Func, typename ClassPtr, typename... Args>
  static std::vector<std::future<Ret>> Run(size_t max_threads, size_t total,
                                           Func&& func, ClassPtr instance,
                                           Args&&... args) {
    const unsigned int num_workers = GetWorkers(max_threads);
    int batch_size = GetBatchSize(total, num_workers);
    std::vector<std::future<Ret>> futures;
    futures.reserve(num_workers);

    for (size_t i = 0; i <= num_workers; ++i) {
      int start = i * batch_size;
      int end = std::min(static_cast<size_t>((i + 1) * batch_size), total);
      if (start >= end) continue;
      futures.push_back(std::async(std::launch::async, std::forward<Func>(func),
                                   instance, start, end,
                                   std::forward<Args>(args)...));
    }
    return futures;
  }

  // Overload for void return type.
  template <typename Func, typename ClassPtr, typename... Args>
  static std::vector<std::future<void>> Run(size_t max_threads, size_t total,
                                            Func&& func, ClassPtr instance,
                                            Args&&... args) {
    const unsigned int num_workers = GetWorkers(max_threads);
    int batch_size = GetBatchSize(total, num_workers);
    std::vector<std::future<void>> futures;
    futures.reserve(num_workers);

    for (size_t i = 0; i <= num_workers; ++i) {
      int start = i * batch_size;
      int end = std::min(static_cast<size_t>((i + 1) * batch_size), total);
      if (start >= end) continue;
      futures.push_back(std::async(std::launch::async, std::forward<Func>(func),
                                   instance, start, end,
                                   std::forward<Args>(args)...));
    }
    return futures;
  }

 private:
  static unsigned int GetWorkers(int threads) {
    const unsigned int kOptimalThreads =
        std::max(1u, std::thread::hardware_concurrency());
    return std::min(kOptimalThreads, static_cast<unsigned int>(threads));
  }

  static int GetBatchSize(size_t size, int workers) {
    return (size + workers - 1) / workers;
  }
};

}  // namespace qblock

// Legacy alias.
using Parallelization = qblock::Parallelization;

#endif  // QBLOCK_SRC_PARALLELIZATION_H_
