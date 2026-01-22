// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0

#include "index_analyzer.h"

#include <iostream>

#include "common.h"

namespace qblock {

void IndexAnalyzer::RecordQuery(uint64_t examined, uint64_t dp_count) {
  if (!ANALYSIS_DEBUG) return;
  ++counter_;
  cluster_examined_ += examined;
  dp_ += dp_count;
}

void IndexAnalyzer::Reset() {
  counter_ = 0;
  cluster_examined_ = 0;
  dp_ = 0;
  bitq_touched_docs_ = 0;
  bitq_score_ops_ = 0;
  bitq_selected_blocks_ = 0;
}

void IndexAnalyzer::RecordBitQMetrics(long touched_docs, long score_ops,
                                      long selected_blocks) {
  bitq_touched_docs_ += touched_docs;
  bitq_score_ops_ += score_ops;
  bitq_selected_blocks_ += selected_blocks;
}

void IndexAnalyzer::AnalyzeQuery(
    std::chrono::duration<double, std::milli> milli) {
  if (counter_ == 0) return;
  std::cout << "Query: " << counter_
            << ", average examined cluster: " << cluster_examined_ / counter_
            << ", average dp per query:" << dp_ / counter_
            << " QPS:"
            << (counter_ /
                std::chrono::duration_cast<std::chrono::duration<double>>(milli)
                    .count())
            << ", average latency per query:" << milli.count() / counter_
            << " ms" << std::endl;
}

void IndexAnalyzer::AnalyzeBitQQuery(
    std::chrono::duration<double, std::milli> milli, int num_queries) {
  if (num_queries == 0) return;
  fprintf(stderr, "=== BitQIndex Search Metrics ===\n");
  fprintf(stderr, "Average documents touched per query: %.2f\n",
          static_cast<double>(bitq_touched_docs_) / num_queries);
  fprintf(stderr, "Average score operations per query: %.2f\n",
          static_cast<double>(bitq_score_ops_) / num_queries);
  fprintf(stderr, "Average selected blocks per query: %.2f\n",
          static_cast<double>(bitq_selected_blocks_) / num_queries);
  fprintf(
      stderr, "QPS: %.2f\n",
      (num_queries /
       std::chrono::duration_cast<std::chrono::duration<double>>(milli)
           .count()));
  fprintf(stderr, "Average latency per query: %.2f ms\n",
          milli.count() / num_queries);
}

void IndexAnalyzer::AnalyzeBitQQueryWithWLatency(
    std::chrono::duration<double, std::milli> batch_milli,
    std::chrono::duration<double, std::milli> wall_milli, int num_queries,
    std::chrono::duration<double, std::milli> block_ranking_time,
    std::chrono::duration<double, std::milli> scatter_add_time,
    std::chrono::duration<double, std::milli> scatter_add_part1_time,
    std::chrono::duration<double, std::milli> scatter_add_part2_time,
    std::chrono::duration<double, std::milli> cleanup_time,
    std::chrono::duration<double, std::milli> reranking_time,
    std::chrono::duration<double, std::milli> part1_predicted_time) {
  if (num_queries == 0) return;
  fprintf(stderr, "=== BitQIndex Search Metrics ===\n");
  fprintf(stderr, "Average documents touched per query: %.2f\n",
          static_cast<double>(bitq_touched_docs_) / num_queries);
  fprintf(stderr, "Average score operations per query: %.2f\n",
          static_cast<double>(bitq_score_ops_) / num_queries);
  fprintf(stderr, "Average selected blocks per query: %.2f\n",
          static_cast<double>(bitq_selected_blocks_) / num_queries);
  fprintf(stderr, "QPS: %.2f\n",
          (num_queries /
           std::chrono::duration_cast<std::chrono::duration<double>>(batch_milli)
               .count()));
  fprintf(stderr, "BLatency (batch): %.2f ms\n",
          batch_milli.count() / num_queries);
  fprintf(stderr, "WLatency (wall-time): %.2f ms\n",
          wall_milli.count() / num_queries);

  if (block_ranking_time.count() > 0) {
    fprintf(stderr, "Fine-grained timing (avg per query):\n");
    fprintf(stderr, "  Block ranking: %.2f ms\n",
            block_ranking_time.count() / num_queries);
    fprintf(stderr, "  Scatter-add: %.2f ms\n",
            scatter_add_time.count() / num_queries);
    fprintf(stderr, "   |- Scatter-add part1: %.2f ms (actual)\n",
            scatter_add_part1_time.count() / num_queries);
    fprintf(stderr, "   |- Scatter-add part1: %.2f ms (predicted)\n",
            part1_predicted_time.count() / num_queries);
    double error_pct = (scatter_add_part1_time.count() > 0)
                           ? (part1_predicted_time.count() -
                              scatter_add_part1_time.count()) /
                                 scatter_add_part1_time.count() * 100.0
                           : 0.0;
    fprintf(stderr, "   |- Part1 prediction error: %.1f%%\n", error_pct);
    fprintf(stderr, "   `- Scatter-add part2: %.2f ms\n",
            scatter_add_part2_time.count() / num_queries);
    fprintf(stderr, "  Cleanup: %.2f ms\n",
            cleanup_time.count() / num_queries);
    fprintf(stderr, "  Reranking: %.2f ms\n",
            reranking_time.count() / num_queries);
  }
}

}  // namespace qblock
