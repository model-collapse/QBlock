// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0

#include "bitq_index.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include "common.h"
#include "csr_reader.h"
#include "distance.h"
#include "index_analyzer.h"
#include "lut.h"
#include "parallelization.h"
#include "quant_map.h"
#include "ranker.h"
#include "stop_timer_aggregator.h"
#include "thread_pool.h"
#include "timer.h"
#include "topk_optimized.h"
#include "vector_processor.h"

namespace qblock {

namespace {

int GetBatchSize(int size, int workers) {
  return (size + workers - 1) / workers;
}

void DumpMetrics(const QueryArguments& args,
                 const std::vector<uint64_t>& score_ops,
                 const std::vector<uint64_t>& block_cnt,
                 const std::vector<double>& part1_times_us,
                 const std::vector<double>& part2_times_us,
                 const std::vector<uint64_t>& block_iters,
                 const std::vector<double>& wall_times_us, float alpha,
                 float doc_cut_alpha) {
  if (!args.dump_metric) return;

  std::filesystem::create_directories("dump");

  std::ostringstream filename;
  filename << "dump/metrics_alpha" << std::fixed << std::setprecision(3)
           << alpha << "_doccut" << std::fixed << std::setprecision(3)
           << doc_cut_alpha << ".csv";

  std::ofstream file(filename.str());
  file << "score_ops,block_cnt,part1_times_us,part2_times_us,block_iters,"
          "wall_time_us\n";

  size_t n = score_ops.size();
  for (size_t i = 0; i < n; ++i) {
    file << score_ops[i] << "," << block_cnt[i] << ",";
    file << (i < part1_times_us.size() ? part1_times_us[i] : 0.0) << ",";
    file << (i < part2_times_us.size() ? part2_times_us[i] : 0.0) << ",";
    file << (i < block_iters.size() ? block_iters[i] : 0) << ",";
    file << (i < wall_times_us.size() ? wall_times_us[i] : 0.0) << "\n";
  }
}

unsigned int GetWorkers(int threads) {
  const unsigned int kOptimalThreads =
      std::max(1u, std::thread::hardware_concurrency());
  return std::min(kOptimalThreads, static_cast<unsigned int>(threads));
}

void BindToCore(int core_id) {
#ifdef __linux__
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  CPU_SET(core_id % std::thread::hardware_concurrency(), &cpuset);
  pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
}

}  // namespace

BitQIndex::BitQIndex() : parameter_(1000, 0, 100, 5, 8) {}

BitQIndex::BitQIndex(Parameter parameter)
    : min_weight_(0), max_weight_(3.0), parameter_(parameter) {
  window_size_ =
      parameter.window_size > 0 ? parameter.window_size : 100000;
  window_group_size_ =
      parameter.window_group_size > 0 ? parameter.window_group_size : 1;
}

void BitQIndex::Load(const std::string& filename, int batch_size) {
  sparse_vecs_ = CsrReader::ReadAsCsrMatrix(filename);
  metadata = sparse_vecs_.metadata;
  OnLoadComplete();
}

void BitQIndex::OnLoadComplete() {
  Timer t("Time to build quantized index after load");
  BuildQuantizedIndex();
}

int BitQIndex::QuantizeWeight(float weight, term_t term) {
  uint8_t quantized = static_cast<uint8_t>(
      std::min(255.0f, std::max(0.0f, (weight / 3.0f) * 255.0f)));
#ifdef LUT
  if (term_quant_map != nullptr && term < term_quant_map_size) {
    return term_quant_map[term][quantized];
  }
#endif
  return quant_map[quantized];
}

int BitQIndex::QuantizeWeight(uint8_t weight, term_t term) {
#ifdef LUT
  if (term_quant_map != nullptr && term < term_quant_map_size) {
    return term_quant_map[term][weight];
  }
#endif
  return quant_map[weight];
}

SparseVector BitQIndex::ApplyDocCutAlpha(const SparseVectorView& view,
                                         float alpha) {
  size_t n = view.size();
  if (alpha >= 1.0f || n == 0) {
    SparseVector result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      result.emplace_back(view.indices[i], view.values[i]);
    }
    return result;
  }

  std::vector<value_t> sorted_vals(view.values.begin(), view.values.end());
  std::sort(sorted_vals.begin(), sorted_vals.end(), std::greater<value_t>());

  float total_mass = 0;
  for (auto v : sorted_vals) total_mass += v;

  float target_mass = alpha * total_mass;
  float current_mass = 0;
  value_t threshold = 0;
  for (auto v : sorted_vals) {
    current_mass += v;
    threshold = v;
    if (current_mass >= target_mass) break;
  }

  SparseVector result;
  for (size_t i = 0; i < n; ++i) {
    if (view.values[i] >= threshold) {
      result.emplace_back(view.indices[i], view.values[i]);
    }
  }
  return result;
}

void BitQIndex::BuildQuantizedIndex() {
  fprintf(stderr, "Building quantized index with contiguous window groups!\n");
  fprintf(stderr, "doc_cut_alpha: %.3f\n", parameter_.doc_cut_alpha);

  size_t num_docs = sparse_vecs_.metadata.n_row;
  num_windows_ = (num_docs + window_size_ - 1) / window_size_;
  num_window_groups_ =
      (num_windows_ + window_group_size_ - 1) / window_group_size_;

  fprintf(stderr,
          "Total docs: %zu, Window size: %d, Num windows: %d, "
          "Window group size: %d, Num window groups: %d\n",
          num_docs, window_size_, num_windows_, window_group_size_,
          num_window_groups_);

  int total_dimensions = sparse_vecs_.metadata.max_dim;

  // Temporary structure for collecting documents per window.
  std::vector<std::vector<std::vector<std::vector<uint16_t>>>> temp_index(
      total_dimensions);
  block_sizes_ = BlockSizeIndex(total_dimensions);

  for (int dim = 0; dim < total_dimensions; ++dim) {
    temp_index[dim].resize(num_quant_bins);
    for (int b = 0; b < num_quant_bins; ++b) {
      temp_index[dim][b].resize(num_windows_);
    }
    block_sizes_[dim] = std::vector<int32_t>(num_quant_bins, 0);
  }

  std::vector<std::mutex> dim_mutexes(total_dimensions);
  float doc_cut_alpha = parameter_.doc_cut_alpha;

  // Phase 1: Collect documents into temporary per-window structure.
  unsigned int n_threads =
      std::max(1u, std::min(static_cast<unsigned int>(parameter_.threads),
                           std::thread::hardware_concurrency()));
  size_t batch_size = (num_docs + n_threads - 1) / n_threads;

  std::vector<std::future<void>> futures;
  futures.reserve(n_threads);

  auto build_start = std::chrono::high_resolution_clock::now();
  for (unsigned int t = 0; t < n_threads; ++t) {
    size_t start = t * batch_size;
    size_t end = std::min(start + batch_size, num_docs);
    if (start >= end) break;

    futures.push_back(std::async(std::launch::async, [&, start, end]() {
      for (size_t doc_id = start; doc_id < end; ++doc_id) {
        int window_id = doc_id / window_size_;
        int local_doc_id = doc_id % window_size_;

        auto view = sparse_vecs_.GetSparseVector(doc_id);
        SparseVector cut_vec = ApplyDocCutAlpha(view, doc_cut_alpha);

        for (const auto& elem : cut_vec) {
          term_t term = elem.index;
          value_t value = elem.value;

#ifdef USE_FLOAT
          int block_id = QuantizeWeight(value, term);
#else
          int block_id = QuantizeWeight(uint8_t(value), term);
#endif

          if (block_id > 0 && term < total_dimensions) {
            std::lock_guard<std::mutex> lock(dim_mutexes[term]);
            temp_index[term][block_id][window_id].push_back(local_doc_id);
            block_sizes_[term][block_id]++;
          }
        }
      }
    }));
  }

  for (auto& f : futures) {
    f.get();
  }

  // Phase 2: Convert temp_index to quantized_index_ with WindowGroupBlock.
  quantized_index_.resize(total_dimensions);
  for (int term = 0; term < total_dimensions; ++term) {
    quantized_index_[term].resize(num_quant_bins);
    for (int block_id = 0; block_id < num_quant_bins; ++block_id) {
      quantized_index_[term][block_id].resize(num_window_groups_);

      for (int group_id = 0; group_id < num_window_groups_; ++group_id) {
        auto& wgb = quantized_index_[term][block_id][group_id];

        for (int sub_win = 0; sub_win < window_group_size_; ++sub_win) {
          int window_id = group_id * window_group_size_ + sub_win;
          if (window_id >= num_windows_) break;

          auto& docs = temp_index[term][block_id][window_id];
          if (!docs.empty()) {
            wgb.packed_entries.push_back(
                WindowGroupBlock::Pack(sub_win, wgb.documents.size()));
            wgb.documents.insert(wgb.documents.end(), docs.begin(), docs.end());
          }
        }
        if (!wgb.packed_entries.empty()) {
          wgb.packed_entries.push_back(
              WindowGroupBlock::Pack(0xFF, wgb.documents.size()));
        }
      }
    }
  }

  temp_index.clear();
  temp_index.shrink_to_fit();

  auto build_end = std::chrono::high_resolution_clock::now();
  double build_time_ms =
      std::chrono::duration<double, std::milli>(build_end - build_start)
          .count();
  fprintf(stderr, "Index construction time: %.2f ms (%.2f s), threads: %u\n",
          build_time_ms, build_time_ms / 1000.0, n_threads);

  size_t ram_bytes = CalculateIndexRAMConsumption();
  double ram_mb = ram_bytes / (1024.0 * 1024.0);
  fprintf(stderr, "Estimated index RAM consumption: %.2f MB (%.2f GB)\n",
          ram_mb, ram_mb / 1024.0);

  size_t forward_ram_bytes = CalculateForwardIndexRAMConsumption();
  double forward_ram_mb = forward_ram_bytes / (1024.0 * 1024.0);
  size_t num_vectors =
      sparse_vecs_.indptr.size() > 0 ? sparse_vecs_.indptr.size() - 1 : 0;
  double avg_bytes_per_vec =
      num_vectors > 0 ? static_cast<double>(forward_ram_bytes) / num_vectors
                      : 0.0;
  fprintf(stderr, "Forward index RAM consumption: %.2f MB (%.2f GB)\n",
          forward_ram_mb, forward_ram_mb / 1024.0);
  fprintf(stderr, "  Vectors indexed: %zu, Avg RAM per vector: %.2f bytes\n",
          num_vectors, avg_bytes_per_vec);
}

std::vector<std::vector<s_size_t>> BitQIndex::BatchSearch(
    const SparseVectorData& query_data, const QueryArguments& arguments) {
  fprintf(stderr, "BitQIndex::BatchSearch: %s\n",
          arguments.to_string().c_str());

  Timer t("BitQIndex::BatchSearch");
  std::vector<std::vector<s_size_t>> search_results;
  search_results.reserve(query_data.metadata.n_row);

  IndexAnalyzer::GetInstance()->Reset();

#ifdef DEBUG
  const unsigned int kNumWorkers = 1;
#else
  const unsigned int kNumWorkers = GetWorkers(arguments.threads);
#endif
  int batch_size = GetBatchSize(query_data.metadata.n_row, kNumWorkers);
  std::vector<
      std::future<std::pair<std::vector<std::vector<s_size_t>>, WorkerMetrics>>>
      futures;
  std::chrono::duration<double, std::milli> total_wall_time(0);

  for (int i = 0; i <= kNumWorkers; ++i) {
    int start = i * batch_size;
    int end = std::min((i + 1) * batch_size,
                       static_cast<int>(query_data.metadata.n_row));
    if (start >= end) break;
    futures.push_back(std::async(std::launch::async, &BitQIndex::SearchWorker,
                                 this, std::ref(query_data), start, end,
                                 arguments, i));
  }

  std::chrono::duration<double, std::milli> total_block_ranking_time(0);
  std::chrono::duration<double, std::milli> total_scatter_add_time(0);
  std::chrono::duration<double, std::milli> total_scatter_add_part1_time(0);
  std::chrono::duration<double, std::milli> total_scatter_add_part2_time(0);
  std::chrono::duration<double, std::milli> total_cleanup_time(0);
  std::chrono::duration<double, std::milli> total_reranking_time(0);
  std::chrono::duration<double, std::milli> total_part1_predicted_time(0);

  std::vector<uint64_t> all_score_ops;
  std::vector<uint64_t> all_selected_blocks;
  std::vector<double> all_part1_times_us;
  std::vector<double> all_part2_times_us;
  std::vector<uint64_t> all_block_iters;
  std::vector<double> all_wall_times_us;

  if (arguments.dump_metric) {
    all_score_ops.reserve(query_data.metadata.n_row);
    all_selected_blocks.reserve(query_data.metadata.n_row);
    all_part1_times_us.reserve(query_data.metadata.n_row);
    all_part2_times_us.reserve(query_data.metadata.n_row);
    all_block_iters.reserve(query_data.metadata.n_row);
    all_wall_times_us.reserve(query_data.metadata.n_row);
  }

  for (auto& future : futures) {
    auto [results, metrics] = future.get();
    search_results.insert(search_results.end(), results.begin(), results.end());
    IndexAnalyzer::GetInstance()->RecordBitQMetrics(
        metrics.touched_docs, metrics.score_ops, metrics.selected_blocks);
    total_wall_time += metrics.wall_time;
    total_block_ranking_time += metrics.block_ranking_time;
    total_scatter_add_time += metrics.scatter_add_time;
    total_scatter_add_part1_time += metrics.scatter_add_part1_time;
    total_scatter_add_part2_time += metrics.scatter_add_part2_time;
    total_cleanup_time += metrics.cleanup_time;
    total_reranking_time += metrics.reranking_time;
    total_part1_predicted_time += metrics.part1_predicted_time;

    if (arguments.dump_metric) {
      all_score_ops.insert(all_score_ops.end(),
                           metrics.per_query_score_ops.begin(),
                           metrics.per_query_score_ops.end());
      all_selected_blocks.insert(all_selected_blocks.end(),
                                 metrics.per_query_selected_blocks.begin(),
                                 metrics.per_query_selected_blocks.end());
      all_part1_times_us.insert(all_part1_times_us.end(),
                                metrics.per_query_part1_times_us.begin(),
                                metrics.per_query_part1_times_us.end());
      all_part2_times_us.insert(all_part2_times_us.end(),
                                metrics.per_query_part2_times_us.begin(),
                                metrics.per_query_part2_times_us.end());
      all_block_iters.insert(all_block_iters.end(),
                             metrics.per_query_block_iters.begin(),
                             metrics.per_query_block_iters.end());
      all_wall_times_us.insert(all_wall_times_us.end(),
                               metrics.per_query_wall_times_us.begin(),
                               metrics.per_query_wall_times_us.end());
    }
  }

  IndexAnalyzer::GetInstance()->AnalyzeBitQQueryWithWLatency(
      t.Get(), total_wall_time, query_data.metadata.n_row,
      total_block_ranking_time, total_scatter_add_time,
      total_scatter_add_part1_time, total_scatter_add_part2_time,
      total_cleanup_time, total_reranking_time, total_part1_predicted_time);

  DumpMetrics(arguments, all_score_ops, all_selected_blocks, all_part1_times_us,
              all_part2_times_us, all_block_iters, all_wall_times_us,
              arguments.alpha, parameter_.doc_cut_alpha);

  return search_results;
}

std::pair<std::vector<std::vector<s_size_t>>, WorkerMetrics>
BitQIndex::SearchWorker(const SparseVectorData& query_data, int start, int end,
                        const QueryArguments& arguments, int worker_id) {
  BindToCore(worker_id);
  Timer t("BitQIndex::SearchWorker: " + std::to_string(start) + " to " +
              std::to_string(end),
          end - start);
  std::vector<int32_t> score_buf(window_size_ * window_group_size_, 0);

  std::vector<std::vector<s_size_t>> search_results;
  search_results.reserve(end - start);

  WorkerMetrics metrics = {0,
                           0,
                           0,
                           std::chrono::duration<double, std::milli>(0),
                           std::chrono::duration<double, std::milli>(0),
                           std::chrono::duration<double, std::milli>(0),
                           std::chrono::duration<double, std::milli>(0),
                           std::chrono::duration<double, std::milli>(0),
                           std::chrono::duration<double, std::milli>(0),
                           std::chrono::duration<double, std::milli>(0),
                           std::chrono::duration<double, std::milli>(0),
                           {},
                           {},
                           {},
                           {},
                           {},
                           {}};

  if (arguments.dump_metric) {
    metrics.per_query_score_ops.reserve(end - start);
    metrics.per_query_selected_blocks.reserve(end - start);
    metrics.per_query_part1_times_us.reserve(end - start);
    metrics.per_query_part2_times_us.reserve(end - start);
    metrics.per_query_block_iters.reserve(end - start);
    metrics.per_query_wall_times_us.reserve(end - start);
  }

  for (int i = start; i < end; ++i) {
    auto query_start = std::chrono::high_resolution_clock::now();
    QueryMetrics query_metrics;
    auto ret = this->Query(query_data.sparse_vectors[i], arguments, score_buf,
                           i, query_metrics);
    auto query_end = std::chrono::high_resolution_clock::now();
    auto query_duration =
        std::chrono::duration<double, std::milli>(query_end - query_start);

    metrics.wall_time += query_duration;
    metrics.block_ranking_time += query_metrics.block_ranking_time;
    metrics.scatter_add_time += query_metrics.scatter_add_time;
    metrics.scatter_add_part1_time += query_metrics.scatter_add_part1_time;
    metrics.scatter_add_part2_time += query_metrics.scatter_add_part2_time;
    metrics.cleanup_time += query_metrics.cleanup_time;
    metrics.reranking_time += query_metrics.reranking_time;
    metrics.part1_predicted_time +=
        std::chrono::duration<double, std::milli>(query_metrics.PredictPart1Ms());
    search_results.emplace_back(ret);
    metrics.touched_docs += query_metrics.touched_docs;
    metrics.score_ops += query_metrics.score_ops;
    metrics.selected_blocks += query_metrics.selected_blocks;

    if (arguments.dump_metric) {
      metrics.per_query_score_ops.push_back(query_metrics.score_ops);
      metrics.per_query_selected_blocks.push_back(query_metrics.selected_blocks);
      metrics.per_query_part1_times_us.push_back(
          query_metrics.scatter_add_part1_time.count() * 1000.0);
      metrics.per_query_part2_times_us.push_back(
          query_metrics.scatter_add_part2_time.count() * 1000.0);
      metrics.per_query_block_iters.push_back(query_metrics.block_iters);
      metrics.per_query_wall_times_us.push_back(query_duration.count() * 1000.0);
    }
  }
  return {search_results, metrics};
}

std::vector<s_size_t> BitQIndex::Query(const SparseVector& query,
                                       const QueryArguments& arguments,
                                       std::vector<int32_t>& score_buf,
                                       int32_t qid, QueryMetrics& metrics) {
  // 1) Block selection.
  auto [blocks_with_score, end_block, end_block2] =
      BlockSelection(query, arguments, metrics);

  // 2) Scatter add.
  TopKHolderOptimized<s_size_t, int32_t> topK(arguments.kprime);
  ScatterAdd(blocks_with_score, blocks_with_score.begin(), end_block, score_buf,
             arguments.kprime, topK, metrics);

  // 3) Reranking.
  std::vector<s_size_t> result;
  Reranking(topK, query, arguments.k, result, metrics);

  return result;
}

auto BitQIndex::BlockSelection(const SparseVector& query,
                               const QueryArguments& arguments,
                               QueryMetrics& metrics)
    -> std::tuple<std::vector<BlockWithScore>,
                  decltype(std::vector<BlockWithScore>().begin()),
                  decltype(std::vector<BlockWithScore>().begin())> {
  std::vector<BlockWithScore> blocks_with_score;

  auto block_ranking_start = std::chrono::high_resolution_clock::now();
  for (int32_t i = 0; i < query.size(); i++) {
    auto ele = query[i];
    if (ele.value == 0) continue;

    auto& block_sizes = block_sizes_[ele.index];
    auto& posting = quantized_index_[ele.index];
#ifdef LUT
    auto lut_line = term_LUT[ele.index];
#endif

    for (int block_id = 0; block_id < posting.size(); block_id++) {
#ifdef LUT
      int gain = lut_line[block_id] * ele.value;
#else
#ifdef USE_FLOAT
      uint32_t query_weight_u8 = static_cast<uint32_t>(
          std::min(255.0f, std::max(0.0f, (ele.value / 3.0f) * 255.0f)));
      int gain = quant_val[block_id] * query_weight_u8;
#else
      int gain = quant_val[block_id] * ele.value;
#endif
#endif

      int32_t block_size = block_sizes[block_id];
      float weight = gain;
      if (block_size > 0) {
#ifdef USE_FLOAT
        uint32_t quantized_term_weight = static_cast<uint32_t>(
            std::min(255.0f, std::max(0.0f, (ele.value / 3.0f) * 255.0f)));
        blocks_with_score.emplace_back(&posting[block_id], gain,
                                       static_cast<uint32_t>(ele.index),
                                       block_id, weight, quantized_term_weight);
#else
        blocks_with_score.emplace_back(&posting[block_id], gain,
                                       static_cast<uint32_t>(ele.index),
                                       block_id, weight, ele.value);
#endif
      }
    }
  }

  auto [end_block, end_block2] = SelectBlocks(blocks_with_score, arguments);
  metrics.selected_blocks = end_block - blocks_with_score.begin();

  auto block_ranking_end = std::chrono::high_resolution_clock::now();
  metrics.block_ranking_time = std::chrono::duration<double, std::milli>(
      block_ranking_end - block_ranking_start);

  return {std::move(blocks_with_score), end_block, end_block2};
}

auto BitQIndex::SelectBlocks(std::vector<BlockWithScore>& blocks_with_score,
                             const QueryArguments& arguments)
    -> std::pair<decltype(blocks_with_score.begin()),
                 decltype(blocks_with_score.begin())> {
  if (arguments.time_budget_us > 0) {
    return SelectBlocksWithTimeBudget(blocks_with_score, arguments);
  }

  if (arguments.alpha_mass) {
    // Alpha-mass selection.
    float total_mass = 0.0f;
    for (const auto& block : blocks_with_score) {
      total_mass += block.weight;
    }
    float target_mass = total_mass * arguments.alpha;

    static constexpr int magic[] = {42, 21, 11, 5};
    auto cmp = [](const auto& a, const auto& b) { return a.gain > b.gain; };

    auto beg = blocks_with_score.begin();
    auto end = blocks_with_score.end();
    float current_mass = 0.0f;

    for (int step : magic) {
      while (beg + step <= end && current_mass < target_mass) {
        std::nth_element(beg, beg + step, end, cmp);
        for (auto it = beg; it != beg + step; ++it) {
          current_mass += it->weight;
        }
        beg += step;
        if (current_mass >= target_mass) break;
      }
      if (current_mass >= target_mass) break;
    }

    while (beg != end && current_mass < target_mass) {
      auto max_it = std::max_element(
          beg, end,
          [](const auto& a, const auto& b) { return a.gain < b.gain; });
      std::swap(*beg, *max_it);
      current_mass += beg->weight;
      ++beg;
    }

    std::sort(blocks_with_score.begin(), beg, cmp);
    float trimmed_mass = 0.0f;
    auto end_block = blocks_with_score.begin();
    for (; end_block != beg && trimmed_mass < target_mass; ++end_block) {
      trimmed_mass += end_block->weight;
    }

    return {end_block, end_block};
  } else {
    // Max-ratio selection.
    float max_gain = 0.0f;
    for (const auto& block : blocks_with_score) {
      max_gain = std::max(max_gain, block.weight);
    }
    float thres = max_gain * arguments.alpha;
    auto end_block = blocks_with_score.begin();

    for (auto it = blocks_with_score.begin(); it != blocks_with_score.end();
         ++it) {
      if (it->weight >= thres) {
        std::swap(*end_block, *it);
        ++end_block;
      }
    }

    std::sort(blocks_with_score.begin(), end_block,
              [](const auto& a, const auto& b) { return a.weight > b.weight; });

    return {end_block, end_block};
  }
}

auto BitQIndex::SelectBlocksWithTimeBudget(
    std::vector<BlockWithScore>& blocks_with_score,
    const QueryArguments& arguments)
    -> std::pair<decltype(blocks_with_score.begin()),
                 decltype(blocks_with_score.begin())> {
  // Regression coefficients with discount correction.
  const float query_overhead = 0.00f;
  const float block_overhead = 6.1456f;
  const float eta_per_op = 0.001670f;
  const float rerank_per_candidate = 0.2806f;

  std::sort(blocks_with_score.begin(), blocks_with_score.end(),
            [](const auto& a, const auto& b) { return a.gain > b.gain; });

  uint64_t cumulative_score_ops = 0;
  uint64_t cumulative_blocks = 0;

  auto end_block = blocks_with_score.begin();

  for (auto it = blocks_with_score.begin(); it != blocks_with_score.end();
       ++it) {
    uint32_t block_size = 0;
    if (it->term < block_sizes_.size() &&
        it->block_id < block_sizes_[it->term].size()) {
      block_size = block_sizes_[it->term][it->block_id];
    }

    cumulative_score_ops += block_size;
    cumulative_blocks++;

    float predicted_latency_us =
        query_overhead + block_overhead * cumulative_blocks +
        eta_per_op * cumulative_score_ops +
        rerank_per_candidate * arguments.kprime;

    if (predicted_latency_us > arguments.time_budget_us) {
      break;
    }

    end_block = it + 1;
  }

  return {end_block, end_block};
}

void BitQIndex::ScatterAdd(
    const std::vector<BlockWithScore>& blocks_with_score,
    decltype(std::vector<BlockWithScore>().begin()) beg_block,
    decltype(std::vector<BlockWithScore>().begin()) end_block,
    std::vector<int32_t>& score_buf, int32_t kprime,
    TopKHolderOptimized<s_size_t, int32_t>& topK, QueryMetrics& metrics) {
  auto scatter_add_start = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double, std::milli> part1_time(0);
  std::chrono::duration<double, std::milli> part2_time(0);

  for (int32_t group_id = 0; group_id < num_window_groups_; ++group_id) {
    int32_t base_offset = group_id * window_group_size_ * window_size_;

    // Part 1: Score accumulation.
    auto part1_start = std::chrono::high_resolution_clock::now();
    for (auto block_entry = beg_block; block_entry != end_block;
         ++block_entry) {
      if (!block_entry->window_groups ||
          group_id >= static_cast<int32_t>(block_entry->window_groups->size())) {
        continue;
      }
      const int32_t gain = block_entry->gain;
      auto& group = (*block_entry->window_groups)[group_id];

      if (group.documents.empty()) continue;

      const uint16_t* docs = group.documents.data();
      const uint32_t* packed = group.packed_entries.data();
      const size_t num_entries = group.packed_entries.size();

#ifdef ENABLE_WEIGHTED_SCORING
      WeightedScoreAccumulation(group, block_entry->term_weight, score_buf);
#else
      constexpr size_t kPrefetchDistance = 48;
      for (size_t wi = 0; wi + 1 < num_entries; ++wi) {
        uint8_t sub_win = WindowGroupBlock::GetWinId(packed[wi]);
        if (sub_win >= window_group_size_) continue;
        int32_t* __restrict buf = score_buf.data() + sub_win * window_size_;
        uint32_t sub_start = WindowGroupBlock::GetOffset(packed[wi]);
        uint32_t sub_end = WindowGroupBlock::GetOffset(packed[wi + 1]);
        if (sub_end > group.documents.size()) sub_end = group.documents.size();
        size_t n = sub_end - sub_start;

        size_t pf_count = std::min(n, kPrefetchDistance);
        for (size_t p = 0; p < pf_count; p++) {
          __builtin_prefetch(&buf[docs[sub_start + p]], 1, 0);
        }

        size_t i = 0;
        for (; i + kPrefetchDistance < n; i++) {
          __builtin_prefetch(&buf[docs[sub_start + i + kPrefetchDistance]], 1,
                             0);
          buf[docs[sub_start + i]] += gain;
        }
        for (; i < n; i++) {
          buf[docs[sub_start + i]] += gain;
        }

        metrics.score_ops += n;
      }
#endif
    }

    auto part1_end = std::chrono::high_resolution_clock::now();
    part1_time +=
        std::chrono::duration<double, std::milli>(part1_end - part1_start);

    // Part 2: TopK processing.
    auto part2_start = std::chrono::high_resolution_clock::now();
    for (auto block_entry = beg_block; block_entry != end_block;
         ++block_entry) {
      if (!block_entry->window_groups ||
          group_id >= static_cast<int32_t>(block_entry->window_groups->size())) {
        continue;
      }
      auto& group = (*block_entry->window_groups)[group_id];

      if (group.documents.empty()) continue;

      const uint16_t* docs = group.documents.data();
      const uint32_t* packed = group.packed_entries.data();
      const size_t num_entries = group.packed_entries.size();

      for (size_t wi = 0; wi + 1 < num_entries; ++wi) {
        uint8_t sub_win = WindowGroupBlock::GetWinId(packed[wi]);
        if (sub_win >= window_group_size_) continue;
        int32_t* __restrict buf = score_buf.data() + sub_win * window_size_;
        int32_t doc_offset = base_offset + sub_win * window_size_;
        uint32_t sub_start = WindowGroupBlock::GetOffset(packed[wi]);
        uint32_t sub_end = WindowGroupBlock::GetOffset(packed[wi + 1]);
        if (sub_end > group.documents.size()) sub_end = group.documents.size();

        for (uint32_t i = sub_start; i < sub_end; ++i) {
          uint16_t local_doc = docs[i];
          topK.Add_compare(buf[local_doc], doc_offset + local_doc);
          buf[local_doc] = 0;
        }
      }
    }
    topK.FitToK();

    auto part2_end = std::chrono::high_resolution_clock::now();
    part2_time +=
        std::chrono::duration<double, std::milli>(part2_end - part2_start);
  }

  auto scatter_add_end = std::chrono::high_resolution_clock::now();
  metrics.scatter_add_time = std::chrono::duration<double, std::milli>(
      scatter_add_end - scatter_add_start);
  metrics.scatter_add_part1_time = part1_time;
  metrics.scatter_add_part2_time = part2_time;
  metrics.cleanup_time = std::chrono::duration<double, std::milli>(0);
}

void BitQIndex::Reranking(TopKHolderOptimized<s_size_t, int32_t>& topK,
                          const SparseVector& query, int32_t k,
                          std::vector<s_size_t>& result, QueryMetrics& metrics) {
  auto reranking_start = std::chrono::high_resolution_clock::now();
  auto candidates = topK.TopK();
  candidates.resize(topK.size());

  DenseVector dense_query = VectorProcessor::Sparse2DenseVector(query);
  dense_query.resize(this->sparse_vecs_.metadata.max_dim, value_t(0));
  TopKHolder<s_size_t> final_topK(k);

  const size_t n = candidates.size();
  for (size_t i = 0; i < n; i++) {
    if (i + 1 < n) {
      sparse_vecs_.PrefetchSparseVector(candidates[i + 1]);
    }
    auto view = sparse_vecs_.GetSparseVector(candidates[i]);
    auto score = dot_product_without_boundary_check(
        dense_query, view.values.data(), view.indices.data(), view.size());
    final_topK.Add(score, candidates[i]);
  }

  auto reranking_end = std::chrono::high_resolution_clock::now();
  metrics.reranking_time = std::chrono::duration<double, std::milli>(
      reranking_end - reranking_start);

  result = final_topK.TopK();
}

size_t BitQIndex::CalculateForwardIndexRAMConsumption() const {
  size_t total_bytes = 0;
  total_bytes += sparse_vecs_.indptr.capacity() * sizeof(uint32_t);
  total_bytes += sparse_vecs_.indices.capacity() * sizeof(term_t);
  total_bytes += sparse_vecs_.values.capacity() * sizeof(value_t);
#ifdef USE_FLOAT
  fprintf(stderr, "  [USE_FLOAT=ON] value_t size: %zu bytes (float)\n",
          sizeof(value_t));
#else
  fprintf(stderr, "  [USE_FLOAT=OFF] value_t size: %zu bytes (uint8_t)\n",
          sizeof(value_t));
#endif
  return total_bytes;
}

#ifdef ENABLE_WEIGHTED_SCORING
void BitQIndex::WeightedScoreAccumulation(const WindowGroupBlock& block,
                                          int32_t query_term_weight,
                                          std::vector<int32_t>& score_buf) {
  const size_t num_docs = block.documents.size();
  for (size_t i = 0; i < num_docs; ++i) {
    score_buf[block.documents[i]] +=
        static_cast<int32_t>(block.weights[i]) * query_term_weight;
  }
}
#endif

std::vector<int32_t> BitQIndex::RetrospectiveAnalysis(
    const SparseVector& query, const QueryArguments& arguments,
    const std::vector<s_size_t>& groundtruth_doc_ids) {
  QueryMetrics dummy_metrics;
  auto [blocks_with_score, end_block, end_block2] =
      BlockSelection(query, arguments, dummy_metrics);

  if (blocks_with_score.size() == 0) {
    fprintf(stderr, "No blocks selected in retrospective analysis!\n");
  }
  std::vector<int32_t> histogram(blocks_with_score.size(), 0);

  for (s_size_t doc_id : groundtruth_doc_ids) {
    int window_id = doc_id / window_size_;
    int local_doc_id = doc_id % window_size_;
    int group_id = window_id / window_group_size_;
    int sub_win = window_id % window_group_size_;

    if (group_id >= num_window_groups_) continue;

    for (int block_idx = 0; block_idx < blocks_with_score.size(); ++block_idx) {
      const auto& block_entry = blocks_with_score[block_idx];
      const auto& group = block_entry.window_groups->at(group_id);

      auto [start, end] = group.GetRange(sub_win);
      for (uint16_t i = start; i < end; ++i) {
        if (group.documents[i] == local_doc_id) {
          histogram[block_idx]++;
          break;
        }
      }
    }
  }

  return histogram;
}

size_t BitQIndex::CalculateIndexRAMConsumption() const {
  constexpr size_t kVecOverhead = sizeof(std::vector<int>);
  size_t total_bytes = 0;
  size_t block_count = 0;
  size_t lut_bytes = 0;
  size_t data_bytes = 0;

  total_bytes += quantized_index_.size() * kVecOverhead;

  for (size_t term = 0; term < quantized_index_.size(); ++term) {
    total_bytes += quantized_index_[term].size() * kVecOverhead;

    for (size_t block_id = 0; block_id < quantized_index_[term].size();
         ++block_id) {
      for (size_t window_id = 0;
           window_id < quantized_index_[term][block_id].size(); ++window_id) {
        const auto& block = quantized_index_[term][block_id][window_id];
        ++block_count;
        total_bytes += kVecOverhead;
        data_bytes += block.documents.size() * sizeof(uint16_t);
        total_bytes += kVecOverhead;
        data_bytes += block.packed_entries.size() * sizeof(uint32_t);
#ifdef ENABLE_WEIGHTED_SCORING
        total_bytes += kVecOverhead;
        total_bytes += block.weights.size() * sizeof(uint8_t);
#endif
      }
    }
  }

  total_bytes += data_bytes;

  for (size_t term = 0; term < block_sizes_.size(); ++term) {
    total_bytes += block_sizes_[term].size() * sizeof(int32_t);
  }

#ifdef LUT
  if (term_LUT != nullptr) {
    size_t num_terms = quantized_index_.size();
    lut_bytes += num_terms * sizeof(int16_t*);
    lut_bytes += num_terms * num_quant_bins * sizeof(int16_t);
  }
  if (term_quant_map != nullptr) {
    lut_bytes += term_quant_map_size * sizeof(uint8_t*);
    lut_bytes += term_quant_map_size * 256 * sizeof(uint8_t);
  }
#else
  lut_bytes += 256 * sizeof(int32_t);
  lut_bytes += num_quant_bins * sizeof(int32_t);
#endif
  total_bytes += lut_bytes;

  fprintf(stderr, "  Doc ID type: %s (%zu bytes)\n",
          sizeof(s_size_t) == 4   ? "uint32_t"
          : (sizeof(s_size_t) == 2 ? "uint16_t" : "other"),
          sizeof(s_size_t));
  fprintf(stderr, "  Total blocks: %zu, Doc data: %.2f MB, LUT: %.2f MB\n",
          block_count, data_bytes / (1024.0 * 1024.0),
          lut_bytes / (1024.0 * 1024.0));

  return total_bytes;
}

}  // namespace qblock
