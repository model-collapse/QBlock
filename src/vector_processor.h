// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Utilities for processing sparse and dense vectors.

#ifndef QBLOCK_SRC_VECTOR_PROCESSOR_H_
#define QBLOCK_SRC_VECTOR_PROCESSOR_H_

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "data_types.h"
#include "ranker.h"

namespace qblock {

class VectorProcessor {
 public:
  // Cut query vector to keep only top `cut` elements by value.
  static SparseVector Cut(const SparseVector& query, int cut) {
    if (query.size() <= cut || cut <= 0) return query;
    SparseVector ret = query;
    std::sort(ret.begin(), ret.end(),
              [](const auto& a, const auto& b) { return a.value > b.value; });
    ret.resize(cut);
    std::sort(ret.begin(), ret.end(),
              [](const auto& a, const auto& b) { return a.index < b.index; });
    return ret;
  }

  // Get alpha-mass subvector (top elements comprising alpha fraction of mass).
  static SparseVector GetAlphaMassSubVector(const SparseVector& vector,
                                            float alpha) {
    if (vector.empty()) return SparseVector();
    if (alpha == 0) {
      alpha = 1.0f;
    }
    SparseVector ret = vector;
    float sum = 0.0f;
    for (auto& ele : ret) {
      sum += std::fabs(ele.value);
    }
    std::sort(ret.begin(), ret.end(), [](const auto& a, const auto& b) {
      return std::fabs(a.value) > std::fabs(b.value);
    });
    float count = 0.0f;
    for (size_t i = 0; i < ret.size(); ++i) {
      count += std::fabs(ret[i].value);
      if (count > alpha * sum) {
        ret.resize(i);
        ret.shrink_to_fit();
        break;
      }
    }
    std::sort(ret.begin(), ret.end(),
              [](const auto& a, const auto& b) { return a.index < b.index; });
    return ret;
  }

  // Convert sparse vector to dense representation.
  static DenseVector Sparse2DenseVector(const SparseVector& sparse_vector) {
    if (sparse_vector.empty()) return DenseVector();
    DenseVector dense_vector(sparse_vector.back().index + 1, 0);
    for (auto& element : sparse_vector) {
      dense_vector[element.index] = element.value;
    }
    return dense_vector;
  }

  // Convert dense vector to sparse representation.
  static SparseVector Dense2SparseVector(
      const std::vector<value_t>& dense_vector) {
    SparseVector sparse_vector;

    for (term_t i = 0; i < dense_vector.size(); ++i) {
#ifdef USE_FLOAT
      if (std::abs(dense_vector[i]) > 1e-6f) {
#else
      if (std::abs(dense_vector[i]) > 0) {
#endif
        sparse_vector.emplace_back(i, static_cast<value_t>(dense_vector[i]));
      }
    }
    return sparse_vector;
  }

  // Convert sparse vector to dense with specified size.
  template <class T>
  static std::vector<T> Sparse2DenseVector(
      const std::vector<SparseVectorElementT<T>>& sparse_vector, size_t size) {
    if (sparse_vector.empty()) return std::vector<T>(size, 0);
    std::vector<T> dense_vector(size, 0);
    for (auto& element : sparse_vector) {
      if (element.index >= size) {
        std::cerr << "Sparse2DenseVector element.index: " << element.index
                  << " is larger than size:" << size << std::endl;
      }
      dense_vector[element.index] = element.value;
    }
    return dense_vector;
  }

  // Get value at specified term in sparse vector.
  static value_t GetValue(const SparseVector& sparse_vector, term_t term_id) {
    for (auto& element : sparse_vector) {
      if (element.index == term_id) {
        return element.value;
      }
    }
    return 0;
  }

  // Sum all values in sparse vector.
  static float Sum(const SparseVector& sparse_vector) {
    float total = 0;
    for (auto& element : sparse_vector) {
      total += element.value;
    }
    return total;
  }

  // Sort query by impact (descending value).
  static SparseVector SortQueryByImpact(const SparseVector& query) {
    SparseVector sorted = query;
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.value > b.value; });
    return sorted;
  }

  // Legacy alias.
  static const SparseVector SortQueryBasedOnImpactWithBudget(
      const SparseVector& query) {
    return SortQueryByImpact(query);
  }
};

}  // namespace qblock

// Legacy alias.
using VectorProcessor = qblock::VectorProcessor;

#endif  // QBLOCK_SRC_VECTOR_PROCESSOR_H_
