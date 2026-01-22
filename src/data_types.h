// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Core data types for sparse vector indexing.

#ifndef QBLOCK_SRC_DATA_TYPES_H_
#define QBLOCK_SRC_DATA_TYPES_H_

#include <algorithm>
#include <cassert>
#include <fstream>
#include <memory>
#include <numeric>
#include <span>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "type_convert.h"
#include "types.h"

namespace qblock {

// Sparse vector element with index and value.
template <class V>
struct SparseVectorElementT {
  V value;
  term_t index;

  SparseVectorElementT() : value(0), index(0) {}
  SparseVectorElementT(term_t index, V value) : value(value), index(index) {}

  bool operator==(const SparseVectorElementT& other) const {
    return (this->index == other.index && this->value == other.value);
  }

  template <class Archive>
  void save(Archive& ar) const {
    term_t new_index = index;
    value_t new_value = value;
    ar(new_index, new_value);
  }

  template <class Archive>
  void load(Archive& ar) {
    term_t new_index;
    value_t new_value;
    ar(new_index, new_value);
    index = new_index;
    value = new_value;
  }
} __attribute__((packed, aligned(1)));

using SparseVectorElement = SparseVectorElementT<value_t>;
using DenseVector = std::vector<value_t>;

template <class T>
using SparseVectorT = std::vector<SparseVectorElementT<T>>;
using SparseVector = SparseVectorT<value_t>;
using SparseVectorPQ = SparseVectorT<uint8_t>;

// Convert sparse vector to dense representation.
inline DenseVector SparseToDense(const SparseVector& spv) {
  DenseVector dv;
  dv.resize(kDenseVectorDim);
  std::fill(dv.begin(), dv.end(), 0);

  for (auto it = spv.begin(); it != spv.end(); it++) {
    dv[it->index] = it->value;
  }
  return dv;
}

// Create sparse vector from arrays.
inline SparseVectorT<float> SparseVectorFromArrays(
    const std::vector<int32_t>& indices, const std::vector<float>& values) {
  if (indices.size() != values.size()) {
    fprintf(stderr, "%zu/%zu\n", indices.size(), values.size());
    throw std::invalid_argument(
        "indices size is not consistent with values size");
  }

  SparseVectorT<float> ret;
  for (int32_t i = 0; i < indices.size(); i++) {
    int32_t idx = indices[i];
    float val = values[i];
    SparseVectorElementT<float> ele(term_t(idx), val);
    ret.push_back(ele);
  }
  return ret;
}

// CSR matrix metadata.
struct CsrMetaData {
  metadata_t n_col;
  metadata_t n_row;
  metadata_t n_value;
  term_t max_dim;  // Maximum dimension (max value in indices)

  CsrMetaData() : n_col(0), n_row(0), n_value(0), max_dim(0) {}
  CsrMetaData(metadata_t n_col, metadata_t n_row, metadata_t n_value,
              term_t max_dim = 0)
      : n_col(n_col), n_row(n_row), n_value(n_value), max_dim(max_dim) {}
};

// View into a sparse vector (non-owning).
struct SparseVectorView {
  std::span<const term_t> indices;
  std::span<const value_t> values;

  SparseVectorView(std::span<const term_t> indices,
                   std::span<const value_t> values)
      : indices(indices), values(values) {}

  size_t size() const { return indices.size(); }
};

// CSR matrix storage.
struct CsrMatrix {
  CsrMetaData metadata;
  std::vector<uint32_t> indptr;
  std::vector<term_t> indices;
  std::vector<value_t> values;

  CsrMatrix() = default;

  CsrMatrix(CsrMetaData metadata, std::vector<uint32_t>& indptr,
            std::vector<uint32_t>& indices, std::vector<float>& values) {
    this->metadata = metadata;
    this->indptr = std::move(indptr);

    size_t size = indices.size();
    this->indices.resize(size);
    this->values.resize(size);

    term_t max_index = 0;
    for (size_t i = 0; i < size; i++) {
      this->indices[i] = indices[i];
      max_index = std::max(max_index, this->indices[i]);
#ifdef USE_FLOAT
      this->values[i] = values[i];
#else
      this->values[i] = MapPositiveFloatToUint(values[i]);
#endif
    }
    this->metadata.max_dim = max_index + 1;
  }

  inline SparseVectorView GetSparseVector(size_t i) const {
    assert(i + 1 <= indptr.size() && "The id is out of range");
    int offset = indptr[i];
    int len = indptr[i + 1] - offset;
    return SparseVectorView(
        std::span<const term_t>(indices.data() + offset, len),
        std::span<const value_t>(values.data() + offset, len));
  }

  // Legacy compatibility.
  inline SparseVectorView get_sparse_vector(size_t i) const {
    return GetSparseVector(i);
  }

  inline void PrefetchSparseVector(size_t i) const {
    if (i + 1 > indptr.size()) return;
    int offset = indptr[i];
    __builtin_prefetch(indices.data() + offset, 0, 1);
    __builtin_prefetch(values.data() + offset, 0, 1);
  }

  // Legacy compatibility.
  inline void prefetch_sparse_vector(size_t i) const {
    PrefetchSparseVector(i);
  }
};

// Collection of sparse vectors with metadata.
struct SparseVectorData {
  CsrMetaData metadata;
  std::vector<SparseVector> sparse_vectors;

  SparseVectorData(CsrMetaData metadata,
                   std::vector<SparseVector> sparse_vectors)
      : metadata(metadata), sparse_vectors(std::move(sparse_vectors)) {}
};

// Distance metric types.
enum class Distance : int { DP = 0, L1 = 1, L2 = 2, COSINE = 3 };

// Index construction parameters.
struct Parameter {
  Parameter(const Parameter& params) {
    l = params.l;
    a = params.a;
    b = params.b;
    k = params.k;
    threads = params.threads;
    window_size = params.window_size;
    doc_cut_alpha = params.doc_cut_alpha;
    doc_cut_alpha_2 = params.doc_cut_alpha_2;
    window_group_size = params.window_group_size;
  }

  Parameter& operator=(const Parameter& params) {
    l = params.l;
    a = params.a;
    b = params.b;
    k = params.k;
    threads = params.threads;
    window_size = params.window_size;
    doc_cut_alpha = params.doc_cut_alpha;
    doc_cut_alpha_2 = params.doc_cut_alpha_2;
    window_group_size = params.window_group_size;
    return *this;
  }

  Parameter(int l, float a, int b, int k, int threads, int window_size = 100000,
            float doc_cut_alpha = 1.0f, float doc_cut_alpha_2 = 1.0f,
            int window_group_size = 1)
      : l(l),
        a(a),
        b(b),
        k(k),
        threads(threads),
        window_size(window_size),
        doc_cut_alpha(doc_cut_alpha),
        doc_cut_alpha_2(doc_cut_alpha_2),
        window_group_size(window_group_size) {}

  const std::string to_string() const {
    std::ostringstream oss;
    oss << "Parameter:\n"
        << "----------------------------------------\n"
        << "l:      " << this->l << "\n"
        << "a:      " << this->a << "\n"
        << "b:      " << this->b << "\n"
        << "k:      " << this->k << "\n"
        << "threads:" << this->threads << "\n"
        << "window_size:" << this->window_size << "\n"
        << "window_group_size:" << this->window_group_size << "\n"
        << "doc_cut_alpha:" << this->doc_cut_alpha << "\n"
        << "doc_cut_alpha_2:" << this->doc_cut_alpha_2 << "\n"
        << "----------------------------------------\n";
    return oss.str();
  }

  int l;                    // Lambda, for static pruning.
  float a;                  // Alpha-mass subvector, to prune summary vector.
  int b;                    // Beta, blocks for dynamic pruning.
  int k;                    // K-means iterations.
  int threads;              // Number of threads.
  int window_size;          // Window size for document partitioning.
  int window_group_size;    // Group size for window grouping.
  float doc_cut_alpha;      // Document cut alpha parameter.
  float doc_cut_alpha_2;    // Forward index truncation alpha parameter.
};

// Query-time parameters.
struct QueryArguments {
  int k;               // Search for top k results.
  int kprime;          // k' candidates for reranking.
  int cut;             // Query cut.
  float heap_factor;   // Heap factor.
  int ip_budget;       // Time budget to run a query in micro seconds.
  int doc_limit;       // Limit of documents to probe.
  bool alpha_mass;     // Use alpha mass for truncation.
  float alpha;         // Alpha parameter.
  float alpha2;        // Secondary alpha parameter.
  int threads;         // Number of threads for query parallelization.
  bool dump_metric;    // Dump metrics to files.
  int time_budget_us;  // Time budget for latency prediction (0 = disabled).

  QueryArguments(int k, int kprime, int cut, float hf, int ip_budget,
                 int doc_limit, bool alpha_mass = true, float alpha = 0.5f,
                 float alpha2 = 0.0f, int threads = 8, bool dump_metric = false,
                 int time_budget_us = 0)
      : k(k),
        kprime(kprime),
        cut(cut),
        heap_factor(hf),
        ip_budget(ip_budget),
        doc_limit(doc_limit),
        alpha_mass(alpha_mass),
        alpha(alpha),
        alpha2(alpha2),
        threads(threads),
        dump_metric(dump_metric),
        time_budget_us(time_budget_us) {
    fprintf(stderr, "k = %d", k);
  }

  QueryArguments(int k, int kprime, int cut, float hf, int ip_budget)
      : QueryArguments(k, kprime, cut, hf, ip_budget, 0) {}

  QueryArguments(int k, int kprime, int cut, float hf)
      : QueryArguments(k, kprime, cut, hf, 0, 0) {}

  const std::string to_string() const {
    std::ostringstream oss;
    oss << "query parameters:\n"
        << "----------------------------------------\n"
        << "k:       " << this->k << "\n"
        << "kprime:  " << this->kprime << "\n"
        << "cut:     " << this->cut << "\n"
        << "hf:      " << this->heap_factor << "\n"
        << "budget:  " << this->ip_budget << "\n"
        << "doc_limit: " << this->doc_limit << "\n"
        << "alpha_mass: " << this->alpha_mass << "\n"
        << "alpha:   " << this->alpha << "\n"
        << "alpha2:  " << this->alpha2 << "\n"
        << "dump_metric: " << this->dump_metric << "\n"
        << "time_budget_us: " << this->time_budget_us << "\n"
        << "----------------------------------------\n";
    return oss.str();
  }
};

}  // namespace qblock

// Legacy compatibility aliases.
template <class V>
using SparseVectorElementT = qblock::SparseVectorElementT<V>;
using SparseVectorElement = qblock::SparseVectorElement;
using DenseVector = qblock::DenseVector;
template <class T>
using SparseVectorT = qblock::SparseVectorT<T>;
using SparseVector = qblock::SparseVector;
using SparseVectorPQ = qblock::SparseVectorPQ;
using CsrMetaData = qblock::CsrMetaData;
using SparseVectorView = qblock::SparseVectorView;
using CsrMatrix = qblock::CsrMatrix;
using SparseVectorData = qblock::SparseVectorData;
using Distance = qblock::Distance;
using Parameter = qblock::Parameter;
using QueryArguments = qblock::QueryArguments;

inline DenseVector sparse_vector_to_dense(const SparseVector& spv) {
  return qblock::SparseToDense(spv);
}

inline SparseVectorT<float> sparse_vector_from_arrays(
    const std::vector<int32_t>& indices, const std::vector<float>& values) {
  return qblock::SparseVectorFromArrays(indices, values);
}

#endif  // QBLOCK_SRC_DATA_TYPES_H_
