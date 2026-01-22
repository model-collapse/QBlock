// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// In-memory vector storage for sparse vectors.

#ifndef QBLOCK_SRC_IN_MEM_VECTOR_STORAGE_H_
#define QBLOCK_SRC_IN_MEM_VECTOR_STORAGE_H_

#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

#include "data_types.h"

namespace qblock {

// In-memory storage for vectors with batch loading support.
template <class T>
class InMemVectorStorage {
 public:
  InMemVectorStorage() : dimension_(0) {}
  ~InMemVectorStorage() = default;

  // Add batch of vectors starting at given index.
  void AddVectors(std::vector<T> vectors, int size, int index) {
    if (size < 0 || size > vectors.size()) {
      std::cerr << "Invalid size parameter" << std::endl;
      throw std::invalid_argument("Invalid size parameter");
    }

    vectors_.reserve(vectors_.size() + size);

    try {
      vectors_.insert(vectors_.end(),
                      std::make_move_iterator(vectors.begin()),
                      std::make_move_iterator(vectors.begin() + size));
    } catch (const std::exception& e) {
      std::cerr << "Exception during vector insertion: " << e.what()
                << std::endl;
      throw;
    }
  }

  // Get range of vectors as span.
  const std::span<const T> GetRange(int start, int end) const {
    int count = end - start;
    if (start + count > vectors_.size()) {
      count = vectors_.size() - start;
    }
    return std::span<const T>(vectors_.data() + start, count);
  }

  // Get all vectors as span.
  const std::span<const T> GetAll() const {
    return std::span<const T>(vectors_.data(), vectors_.size());
  }

  // Replace all vectors with new ones.
  void UpdateVectors(const std::vector<T>& new_vectors) {
    try {
      vectors_.clear();
      vectors_.reserve(new_vectors.size());
      vectors_ = new_vectors;
    } catch (const std::exception& e) {
      std::cerr << "Exception during vector update: " << e.what() << std::endl;
      throw;
    }
  }

  void SetDimension(int dimension) { dimension_ = dimension; }
  int GetDimension() const { return dimension_; }

 private:
  std::vector<T> vectors_;
  int dimension_;
};

}  // namespace qblock

// Legacy alias.
template <class T>
using InMemVectorStorage = qblock::InMemVectorStorage<T>;

#endif  // QBLOCK_SRC_IN_MEM_VECTOR_STORAGE_H_
