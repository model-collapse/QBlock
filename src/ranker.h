// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Priority queue based top-K holders for ranking.

#ifndef QBLOCK_SRC_RANKER_H_
#define QBLOCK_SRC_RANKER_H_

#include <algorithm>
#include <functional>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>

#include "types.h"

namespace qblock {

// Standard top-K holder using priority queue.
template <typename T, typename V = float, typename Comparator = std::greater<V>>
class TopKHolder {
  using P = std::pair<V, T>;

  struct CompareP {
    Comparator comp;
    bool operator()(const P& p1, const P& p2) const {
      return comp(p1.first, p2.first);
    }
  };

 public:
  explicit TopKHolder(int k) : k_(k) {
    std::vector<P> vec;
    vec.reserve(k);
    pq_ = std::priority_queue<P, std::vector<P>, CompareP>(CompareP(),
                                                           std::move(vec));
  }

  // Add item, maintaining top-K invariant.
  void Add(const V score, const T& item) {
    if (pq_.size() < k_) {
      pq_.push(std::make_pair(score, item));
    } else if (pq_.top().first < score) {
      pq_.pop();
      pq_.push(std::make_pair(score, item));
    }
  }

  // Replace top element if score is higher (assumes queue is full).
  void InAndOut(const V score, const T& item) {
    if (pq_.top().first < score) {
      pq_.pop();
      pq_.push(std::make_pair(score, item));
    }
  }

  // Add without checking capacity (for bulk operations).
  void AddSimple(const V score, const T& item) {
    pq_.push(std::make_pair(score, item));
  }

  // Remove excess elements to maintain exactly K items.
  void FitToK() {
    while (pq_.size() > k_) {
      pq_.pop();
    }
  }

  void PopSimple() { pq_.pop(); }

  // Extract all items (destructive operation).
  std::vector<T> TopK() {
    std::vector<T> ret;
    ret.reserve(pq_.size());
    while (!pq_.empty()) {
      ret.push_back(pq_.top().second);
      pq_.pop();
    }
    return ret;
  }

  bool empty() const { return pq_.empty(); }
  size_t size() const { return pq_.size(); }
  float PeekScore() const { return pq_.top().first; }

 private:
  size_t k_;
  std::priority_queue<P, std::vector<P>, CompareP> pq_;
};

// Top-K holder with deduplication.
template <typename T, typename IdT = size_t,
          typename Comparator = std::greater<float>>
class DedupeTopKHolder {
  using P = std::pair<float, std::pair<IdT, T>>;

  struct CompareP {
    Comparator comp;
    bool operator()(const P& p1, const P& p2) const {
      return comp(p1.first, p2.first);
    }
  };

 public:
  explicit DedupeTopKHolder(int k) : k_(k) {
    dedupe_.reserve(k);
    std::vector<P> vec;
    vec.reserve(k);
    pq_ = std::priority_queue<P, std::vector<P>, CompareP>(CompareP(),
                                                           std::move(vec));
  }

  // Add item with id-based deduplication.
  void Add(const float score, IdT id, const T& item) {
    if (pq_.size() >= k_ && score <= pq_.top().first) {
      return;
    }
    if (dedupe_.find(id) != dedupe_.end()) {
      return;
    }
    if (pq_.size() < k_) {
      pq_.emplace(std::make_pair(score, std::make_pair(id, item)));
      dedupe_.insert(id);
    } else if (pq_.top().first < score) {
      auto top = pq_.top();
      dedupe_.erase(top.second.first);
      pq_.pop();
      pq_.emplace(std::make_pair(score, std::make_pair(id, item)));
      dedupe_.insert(id);
    }
  }

  // Add with id only (item equals id).
  void Add(const float score, IdT id) {
    if (pq_.size() >= k_ && score <= pq_.top().first) {
      return;
    }
    if (dedupe_.find(id) != dedupe_.end()) {
      return;
    }
    if (pq_.size() < k_) {
      pq_.push({score, {id, id}});
      dedupe_.insert(id);
    } else if (pq_.top().first < score) {
      auto top = pq_.top();
      dedupe_.erase(top.second.first);
      pq_.pop();
      pq_.push({score, {id, id}});
      dedupe_.insert(id);
    }
  }

  bool IsFull() const { return pq_.size() == k_; }

  std::vector<T> TopK() {
    std::vector<T> ret;
    ret.reserve(pq_.size());
    while (!pq_.empty()) {
      ret.push_back(pq_.top().second.second);
      pq_.pop();
    }
    return ret;
  }

  bool empty() const { return pq_.empty(); }
  size_t size() const { return pq_.size(); }
  float PeekScore() const { return pq_.top().first; }

 private:
  size_t k_;
  std::priority_queue<P, std::vector<P>, CompareP> pq_;
  std::unordered_set<IdT> dedupe_;
};

// Bucket-based top-K holder for integer scores.
template <typename T>
class TopKHolderBucket {
 public:
  TopKHolderBucket(int k, int max_score = 10000)
      : k_(k),
        max_score_(max_score),
        total_items_(0),
        min_threshold_(0) {
    bucket_size_ = std::max(1, max_score / 100);
    buckets_.resize((max_score / bucket_size_) + 1);
  }

  void Add(int32_t score, const T& item) {
    if (score <= 0 || score < min_threshold_) return;

    int bucket_idx =
        std::min(static_cast<int>(buckets_.size()) - 1, score / bucket_size_);
    buckets_[bucket_idx].push_back(item);
    total_items_++;

    if (total_items_ > k_ * 2) {
      UpdateThreshold();
    }
  }

  std::vector<T> TopK() {
    std::vector<T> result;
    result.reserve(k_);

    for (int i = buckets_.size() - 1; i >= 0 && result.size() < k_; --i) {
      for (auto& item : buckets_[i]) {
        result.push_back(item);
        if (result.size() >= k_) break;
      }
    }
    return result;
  }

 private:
  void UpdateThreshold() {
    int count = 0;
    for (int i = buckets_.size() - 1; i >= 0; --i) {
      count += buckets_[i].size();
      if (count >= k_) {
        min_threshold_ = i * bucket_size_;
        for (int j = 0; j < i; ++j) {
          total_items_ -= buckets_[j].size();
          buckets_[j].clear();
        }
        break;
      }
    }
  }

  int k_;
  int max_score_;
  int bucket_size_;
  int total_items_;
  int min_threshold_;
  std::vector<std::vector<T>> buckets_;
};

}  // namespace qblock

// Legacy aliases.
template <typename T, typename V = float, typename Comparator = std::greater<V>>
using TopKHolder = qblock::TopKHolder<T, V, Comparator>;

template <typename T, typename IdT = size_t,
          typename Comparator = std::greater<float>>
using DedupeTopKHolder = qblock::DedupeTopKHolder<T, IdT, Comparator>;

template <typename T>
using TopKHolderBucket = qblock::TopKHolderBucket<T>;

#endif  // QBLOCK_SRC_RANKER_H_
