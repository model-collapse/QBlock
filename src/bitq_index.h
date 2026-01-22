// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// BitQ index for efficient sparse vector retrieval.

#ifndef QBLOCK_SRC_BITQ_INDEX_H_
#define QBLOCK_SRC_BITQ_INDEX_H_

#include <chrono>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef ENABLE_WEIGHTED_SCORING
#if (defined(HAVE_AVX512) || defined(HAVE_AVX2) || defined(HAVE_AVX))
#include <immintrin.h>
#endif
#endif

#include "data_types.h"
#include "index.h"
#include "quant_map.h"
#include "topk_optimized.h"
#include "types.h"

namespace qblock {

// Per-query metrics for profiling.
struct QueryMetrics {
  long touched_docs = 0;
  long score_ops = 0;
  long selected_blocks = 0;
  long block_iters = 0;
  std::chrono::duration<double, std::milli> block_ranking_time{0};
  std::chrono::duration<double, std::milli> scatter_add_time{0};
  std::chrono::duration<double, std::milli> scatter_add_part1_time{0};
  std::chrono::duration<double, std::milli> scatter_add_part2_time{0};
  std::chrono::duration<double, std::milli> cleanup_time{0};
  std::chrono::duration<double, std::milli> reranking_time{0};

  double PredictPart1Ms() const {
    return (21.5 + 0.04 * block_iters + 2.26 * (score_ops / 1000.0)) / 1000.0;
  }
};

// Aggregated worker metrics.
struct WorkerMetrics {
  long touched_docs;
  long score_ops;
  long selected_blocks;
  std::chrono::duration<double, std::milli> wall_time;
  std::chrono::duration<double, std::milli> block_ranking_time;
  std::chrono::duration<double, std::milli> scatter_add_time;
  std::chrono::duration<double, std::milli> scatter_add_part1_time;
  std::chrono::duration<double, std::milli> scatter_add_part2_time;
  std::chrono::duration<double, std::milli> cleanup_time;
  std::chrono::duration<double, std::milli> reranking_time;
  std::chrono::duration<double, std::milli> part1_predicted_time;
  std::vector<uint64_t> per_query_score_ops;
  std::vector<uint64_t> per_query_selected_blocks;
  std::vector<double> per_query_part1_times_us;
  std::vector<double> per_query_part2_times_us;
  std::vector<uint64_t> per_query_block_iters;
  std::vector<double> per_query_wall_times_us;
};

// BitQ index for sparse vector retrieval.
class BitQIndex : public Index {
 public:
  // Window group block with sparse offset encoding.
  struct WindowGroupBlock {
    std::vector<uint16_t> documents;
    std::vector<uint32_t> packed_entries;
#ifdef ENABLE_WEIGHTED_SCORING
    std::vector<uint8_t> weights;
#endif

    static constexpr uint32_t Pack(uint8_t win_id, uint32_t offset) {
      return (static_cast<uint32_t>(win_id) << 24) | (offset & 0x00FFFFFF);
    }
    static constexpr uint8_t GetWinId(uint32_t packed) { return packed >> 24; }
    static constexpr uint32_t GetOffset(uint32_t packed) {
      return packed & 0x00FFFFFF;
    }

    std::pair<uint32_t, uint32_t> GetRange(int sub_win) const {
      for (size_t i = 0; i + 1 < packed_entries.size(); ++i) {
        if (GetWinId(packed_entries[i]) == sub_win) {
          return {GetOffset(packed_entries[i]),
                  GetOffset(packed_entries[i + 1])};
        }
      }
      return {0, 0};
    }
  };

  // Block with computed gain score.
  struct BlockWithScore {
    const std::vector<WindowGroupBlock>* window_groups;
    uint32_t gain;
    uint32_t term;
    uint32_t block_id;
    float weight;
    uint32_t term_weight;

    BlockWithScore(const std::vector<WindowGroupBlock>* window_groups,
                   uint32_t gain, uint32_t term, uint32_t block_id,
                   float weight, uint32_t term_weight)
        : window_groups(window_groups),
          gain(gain),
          term(term),
          block_id(block_id),
          weight(weight),
          term_weight(term_weight) {}
  };

  BitQIndex();
  explicit BitQIndex(Parameter parameter);
  virtual ~BitQIndex() = default;

  // Load document vectors from CSR file.
  void Load(const std::string& filename, int batch_size = 0);

  // Batch search interface.
  virtual std::vector<std::vector<s_size_t>> BatchSearch(
      const SparseVectorData& data, const QueryArguments& arguments) override;

  // Retrospective analysis for debugging.
  std::vector<int32_t> RetrospectiveAnalysis(
      const SparseVector& query, const QueryArguments& arguments,
      const std::vector<s_size_t>& groundtruth_doc_ids);

 protected:
  virtual void OnLoadComplete() override;

 private:
  // Type aliases for index structure.
  using QuantizedInvertedIndex =
      std::vector<std::vector<std::vector<WindowGroupBlock>>>;
  using BlockSizeIndex = std::vector<std::vector<int32_t>>;

  // Index building.
  int QuantizeWeight(float weight, term_t term);
  int QuantizeWeight(uint8_t weight, term_t term);
  void BuildQuantizedIndex();
  void IndexBuildWorker(size_t start_doc, size_t end_doc, int total_dimensions,
                        std::vector<std::mutex>& dim_mutexes);
  SparseVector ApplyDocCutAlpha(const SparseVectorView& view, float alpha);
  size_t CalculateIndexRAMConsumption() const;
  size_t CalculateForwardIndexRAMConsumption() const;

  // Query processing.
  std::pair<std::vector<std::vector<s_size_t>>, WorkerMetrics> SearchWorker(
      const SparseVectorData& query_data, int start, int end,
      const QueryArguments& arguments, int worker_id);

  std::vector<s_size_t> Query(const SparseVector& query,
                              const QueryArguments& arguments,
                              std::vector<int32_t>& score_buf, int32_t qid,
                              QueryMetrics& metrics);

  auto SelectBlocks(std::vector<BlockWithScore>& blocks_with_score,
                    const QueryArguments& arguments)
      -> std::pair<decltype(blocks_with_score.begin()),
                   decltype(blocks_with_score.begin())>;

  auto SelectBlocksWithTimeBudget(std::vector<BlockWithScore>& blocks_with_score,
                                  const QueryArguments& arguments)
      -> std::pair<decltype(blocks_with_score.begin()),
                   decltype(blocks_with_score.begin())>;

  auto BlockSelection(const SparseVector& query,
                      const QueryArguments& arguments, QueryMetrics& metrics)
      -> std::tuple<std::vector<BlockWithScore>,
                    decltype(std::vector<BlockWithScore>().begin()),
                    decltype(std::vector<BlockWithScore>().begin())>;

  void ScatterAdd(const std::vector<BlockWithScore>& blocks_with_score,
                  decltype(std::vector<BlockWithScore>().begin()) beg_block,
                  decltype(std::vector<BlockWithScore>().begin()) end_block,
                  std::vector<int32_t>& score_buf, int32_t kprime,
                  TopKHolderOptimized<s_size_t, int32_t>& topK,
                  QueryMetrics& metrics);

  void Reranking(TopKHolderOptimized<s_size_t, int32_t>& topK,
                 const SparseVector& query, int32_t k,
                 std::vector<s_size_t>& result, QueryMetrics& metrics);

#ifdef ENABLE_WEIGHTED_SCORING
  void WeightedScoreAccumulation(const WindowGroupBlock& block,
                                 int32_t query_term_weight,
                                 std::vector<int32_t>& score_buf);
#endif

  // Member variables.
  QuantizedInvertedIndex quantized_index_;
  BlockSizeIndex block_sizes_;
  float min_weight_;
  float max_weight_;
  Parameter parameter_;
  int window_size_;
  int num_windows_;
  int num_window_groups_;
  int window_group_size_;

  CsrMatrix sparse_vecs_;
};

}  // namespace qblock

// Legacy alias.
using BitQIndex = qblock::BitQIndex;
using QueryMetrics = qblock::QueryMetrics;
using WorkerMetrics = qblock::WorkerMetrics;

#endif  // QBLOCK_SRC_BITQ_INDEX_H_
