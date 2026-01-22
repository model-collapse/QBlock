// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Index analysis and query metrics collection.

#ifndef QBLOCK_SRC_INDEX_ANALYZER_H_
#define QBLOCK_SRC_INDEX_ANALYZER_H_

#include <atomic>
#include <chrono>

namespace qblock {

// Singleton for collecting and reporting index statistics.
class IndexAnalyzer {
 public:
  static IndexAnalyzer* GetInstance() {
    static IndexAnalyzer* instance = new IndexAnalyzer();
    return instance;
  }

  // Record per-query metrics.
  void RecordQuery(uint64_t cluster_examined, uint64_t dp);
  void RecordBitQMetrics(long touched_docs, long score_ops,
                         long selected_blocks);

  // Reset all counters.
  void Reset();

  // Analyze and print query statistics.
  void AnalyzeQuery(std::chrono::duration<double, std::milli> milli);
  void AnalyzeBitQQuery(std::chrono::duration<double, std::milli> milli,
                        int num_queries);
  void AnalyzeBitQQueryWithWLatency(
      std::chrono::duration<double, std::milli> batch_milli,
      std::chrono::duration<double, std::milli> wall_milli, int num_queries,
      std::chrono::duration<double, std::milli> block_ranking_time =
          std::chrono::duration<double, std::milli>(0),
      std::chrono::duration<double, std::milli> scatter_add_time =
          std::chrono::duration<double, std::milli>(0),
      std::chrono::duration<double, std::milli> scatter_add_part1_time =
          std::chrono::duration<double, std::milli>(0),
      std::chrono::duration<double, std::milli> scatter_add_part2_time =
          std::chrono::duration<double, std::milli>(0),
      std::chrono::duration<double, std::milli> cleanup_time =
          std::chrono::duration<double, std::milli>(0),
      std::chrono::duration<double, std::milli> reranking_time =
          std::chrono::duration<double, std::milli>(0),
      std::chrono::duration<double, std::milli> part1_predicted_time =
          std::chrono::duration<double, std::milli>(0));

 private:
  IndexAnalyzer() = default;
  ~IndexAnalyzer() = default;

  std::atomic<uint64_t> cluster_examined_{0};
  std::atomic<uint64_t> dp_{0};
  std::atomic<uint64_t> counter_{0};
  std::atomic<uint64_t> bitq_touched_docs_{0};
  std::atomic<uint64_t> bitq_score_ops_{0};
  std::atomic<uint64_t> bitq_selected_blocks_{0};
};

}  // namespace qblock

// Legacy alias.
using IndexAnalyzer = qblock::IndexAnalyzer;

#endif  // QBLOCK_SRC_INDEX_ANALYZER_H_
