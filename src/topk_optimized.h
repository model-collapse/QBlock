// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Optimized top-K selection using batch processing with nth_element.

#ifndef QBLOCK_SRC_TOPK_OPTIMIZED_H_
#define QBLOCK_SRC_TOPK_OPTIMIZED_H_

#include <algorithm>
#include <utility>
#include <vector>

namespace qblock {

// Efficient top-K holder using batched partial sorting.
// Maintains candidates lazily and processes them in batches.
template <typename T, typename V = int32_t>
class TopKHolderOptimized {
 public:
  explicit TopKHolderOptimized(int k) : k_(k), threshold_(0) {
    candidates_.reserve(k * 3);
  }

  // Add item with threshold check and batch processing.
  void Add(V score, const T& item) {
    if (score > threshold_) {
      candidates_.emplace_back(score, item);
      if (candidates_.size() >= k_ * 3) {
        FitToK();
      }
    }
  }

  // Add item without any checks (for initial population).
  void AddSimple(V score, const T& item) {
    candidates_.emplace_back(score, item);
  }

  // Add item with threshold comparison only.
  void Add_compare(V score, const T& item) {
    if (score > threshold_) {
      candidates_.emplace_back(score, item);
    }
  }

  // Legacy alias for Add_compare.
  void AddWithCompare(V score, const T& item) { Add_compare(score, item); }

  // Reduce to K elements if significantly over capacity.
  void FitToK() {
    if (candidates_.size() <= 7 * k_ / 4) {
      return;
    }
    ProcessBatch();
  }

  // Return top K items (destructive operation).
  std::vector<T> TopK() {
    if (!candidates_.empty()) {
      ProcessBatch();
    }
    std::vector<T> result;
    result.reserve(candidates_.size());
    for (const auto& pair : candidates_) {
      result.push_back(pair.second);
    }
    return result;
  }

  // Return top K items with their scores.
  std::pair<std::vector<T>, std::vector<V>> TopKWithScores() {
    if (!candidates_.empty()) {
      ProcessBatch();
    }
    std::vector<T> ids;
    std::vector<V> scores;
    ids.reserve(candidates_.size());
    scores.reserve(candidates_.size());

    for (const auto& pair : candidates_) {
      scores.push_back(pair.first);
      ids.push_back(pair.second);
    }
    return {ids, scores};
  }

  size_t size() const { return candidates_.size(); }

 private:
  void ProcessBatch() {
    if (candidates_.size() <= k_) {
      return;
    }

    // Partial sort: top k elements.
    std::nth_element(
        candidates_.begin(), candidates_.begin() + k_, candidates_.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    // Keep only top k and update threshold.
    candidates_.resize(k_);
    threshold_ = candidates_.back().first;
  }

  std::vector<std::pair<V, T>> candidates_;
  int k_;
  V threshold_;
};

}  // namespace qblock

// Legacy alias.
template <typename T, typename V = int32_t>
using TopKHolderOptimized = qblock::TopKHolderOptimized<T, V>;

#endif  // QBLOCK_SRC_TOPK_OPTIMIZED_H_
