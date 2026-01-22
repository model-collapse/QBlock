// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Base class for all index implementations.

#ifndef QBLOCK_SRC_INDEX_H_
#define QBLOCK_SRC_INDEX_H_

#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "csr_reader.h"
#include "data_types.h"
#include "in_mem_vector_storage.h"
#include "type_convert.h"
#include "types.h"

namespace qblock {

// Base class for sparse vector indices.
class Index {
 public:
  Index() : storage_(nullptr) {}
  virtual ~Index() = default;

  // Load sparse vector data from CSR file.
  void Load(const std::string& filename, int batch_size) {
    if (storage_ == nullptr) {
      storage_ = std::make_unique<InMemVectorStorage<SparseVector>>();
    }
    CsrReader::Read(
        filename, batch_size,
        [this](std::vector<SparseVector> vectors, int size, int index,
               bool last) {
          this->AddVectors(std::move(vectors), size, index, last);
        },
        [this](CsrMetaData meta) { this->SetMetadata(meta); });
  }

  // Load with separate index file.
  void LoadWithIndexFile(const std::string& filename, int batch_size,
                         const std::string& index_file_name) {
    if (storage_ == nullptr) {
      storage_ = std::make_unique<InMemVectorStorage<SparseVector>>();
    }
    SetIndexFile(index_file_name);
    CsrReader::Read(
        filename, batch_size,
        [this](std::vector<SparseVector> vectors, int size, int index,
               bool last) {
          this->AddVectors(std::move(vectors), size, index, last);
        },
        [this](CsrMetaData meta) { this->SetMetadata(meta); });
  }

  // Search interface for Python bindings.
  virtual std::vector<std::vector<s_size_t>> Search(
      const std::tuple<int, int>& shape, const std::vector<uint32_t>& indptr,
      const std::vector<uint32_t>& indices, const std::vector<float>& data,
      QueryArguments arguments) {
    int rows = std::get<0>(shape);
    int cols = std::get<1>(shape);
    if (indptr.size() < 1) return {};
    CsrMetaData metadata(cols, rows, data.size());
    auto vectors = std::vector<SparseVector>(rows);
    for (size_t i = 0; i < indptr.size() - 1; i++) {
      int start = indptr[i];
      int end = indptr[i + 1];
      vectors[i].resize(end - start);
      for (int j = start; j < end; j++) {
#ifdef USE_FLOAT
        vectors[i][j - start] = SparseVectorElement(indices[j], data[j]);
#else
        vectors[i][j - start] =
            SparseVectorElement(indices[j], MapPositiveFloatToUint(data[j]));
#endif
      }
    }
    SparseVectorData vector_data(metadata, std::move(vectors));
    return BatchSearch(vector_data, arguments);
  }

  virtual void FromFile(const std::string& file_name) {}
  virtual void ToFile(const std::string& file_name) {}

 protected:
  // Batch search interface (must be implemented by derived classes).
  virtual std::vector<std::vector<s_size_t>> BatchSearch(
      const SparseVectorData& data, const QueryArguments& arguments) = 0;

  // Called when all vectors have been loaded.
  virtual void OnLoadComplete() {}

  // Add batch of vectors during loading.
  virtual void AddVectors(std::vector<SparseVector> vectors, int size,
                          int index, bool last) {
    if (!storage_) {
      storage_ = std::make_unique<InMemVectorStorage<SparseVector>>();
    }
    storage_->AddVectors(std::move(vectors), size, index);
    if (last) {
      this->OnLoadComplete();
    }
  }

  virtual void SetIndexFile(const std::string& file_name) {
    index_file_name_ = file_name;
  }

  virtual void SetMetadata(CsrMetaData meta) {
    metadata = meta;
    if (storage_) {
      storage_->SetDimension(meta.n_col);
    }
  }

  CsrMetaData metadata;
  std::string index_file_name_;
  std::unique_ptr<InMemVectorStorage<SparseVector>> storage_ = nullptr;
};

}  // namespace qblock

// Legacy alias.
using Index = qblock::Index;

#endif  // QBLOCK_SRC_INDEX_H_
