// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Distance and similarity functions with SIMD optimization.

#ifndef QBLOCK_SRC_DISTANCE_H_
#define QBLOCK_SRC_DISTANCE_H_

#if (defined(HAVE_AVX512) || defined(HAVE_AVX2) || defined(HAVE_AVX))
#include <immintrin.h>
#endif

#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <vector>

#include "data_types.h"
#include "type_convert.h"
#include "types.h"

namespace qblock {

// Return type based on USE_FLOAT flag.
#ifdef USE_FLOAT
using ReturnT = float;
#else
using ReturnT = int32_t;
#endif

// Distance function type aliases.
using DistanceFunc =
    std::function<float(const SparseVector&, const SparseVector&)>;
using SimilarityFunc =
    std::function<float(const SparseVector&, const SparseVector&)>;

// Sparse dot product between two sparse vectors.
template <class RT, class T>
inline RT DotProductSparse(const SparseVectorT<T>& v1,
                           const SparseVectorT<T>& v2) {
  RT result = 0;
  size_t p1 = 0, p2 = 0;
  const size_t p1_size = v1.size();
  const size_t p2_size = v2.size();
  while (p1 < p1_size && p2 < p2_size) {
    if (v1[p1].index == v2[p2].index) {
      result += RT(v1[p1].value) * v2[p2].value;
      ++p1;
      ++p2;
    } else if (v1[p1].index < v2[p2].index) {
      ++p1;
    } else {
      ++p2;
    }
  }
  return result;
}

inline ReturnT dot_product(const SparseVectorT<value_t>& v1,
                           const SparseVectorT<value_t>& v2) {
  return DotProductSparse<ReturnT, value_t>(v1, v2);
}

// Sparse-dense dot product.
inline ReturnT dot_product(const SparseVector& v1, const DenseVector& v2) {
  ReturnT result = 0;
  const size_t v2_size = v2.size();
  const size_t v1_size = v1.size();

  if (v1_size == 0 || v2_size == 0) return 0;

#pragma GCC unroll 4
  for (int i = 0; i < v1_size; ++i) {
    if (v1[i].index >= v2_size) [[unlikely]]
      break;
    result += ReturnT(v1[i].value) * v2[v1[i].index];
  }
  return result;
}

// Sparse view - dense dot product.
inline ReturnT dot_product(const SparseVectorView& v1, const DenseVector& v2) {
  ReturnT result = 0;
  const size_t v2_size = v2.size();
  const size_t v1_size = v1.size();

  if (v1_size == 0 || v2_size == 0) return 0;

#pragma GCC unroll 4
  for (size_t i = 0; i < v1_size; ++i) {
    if (v1.indices[i] >= v2_size) [[unlikely]]
      break;
    result += ReturnT(v1.values[i]) * v2[v1.indices[i]];
  }
  return result;
}

// Optimized dot product without boundary check (for reranking).
inline ReturnT dot_product_without_boundary_check(const DenseVector& dense_vector,
                                                  const value_t* values_ptr,
                                                  const term_t* indices_ptr,
                                                  size_t size) {
#ifdef USE_FLOAT
#ifdef HAVE_AVX512
  __m512 sum = _mm512_setzero_ps();
  size_t i = 0;
  const float* dense_ptr = dense_vector.data();

  for (; i + 16 <= size; i += 16) {
    __m256i idx16 = _mm256_loadu_si256((__m256i*)&indices_ptr[i]);
    __m512i idx32 = _mm512_cvtepu16_epi32(idx16);
    __m512 dense_vals = _mm512_i32gather_ps(idx32, dense_ptr, 4);
    __m512 vals = _mm512_loadu_ps(&values_ptr[i]);

#ifdef NDEBUG
    sum = _mm512_fmadd_ps(vals, dense_vals, sum);
#else
    sum = _mm512_add_ps(sum, _mm512_mul_ps(vals, dense_vals));
#endif
  }

  float result = _mm512_reduce_add_ps(sum);

  for (; i < size; ++i) {
    result += values_ptr[i] * dense_vector[indices_ptr[i]];
  }
  return result;
#elif defined(HAVE_AVX2)
  float result = 0.0f;
  size_t i = 0;
  for (size_t p = 0; p < std::min(size, size_t(8)); ++p) {
    __builtin_prefetch(&dense_vector[indices_ptr[p]], 0, 0);
  }
  for (; i + 8 < size; i++) {
    __builtin_prefetch(&dense_vector[indices_ptr[i + 8]], 0, 0);
    result += values_ptr[i] * dense_vector[indices_ptr[i]];
  }
  for (; i < size; ++i) {
    result += values_ptr[i] * dense_vector[indices_ptr[i]];
  }
  return result;
#else
  float result = 0.0f;
  for (size_t i = 0; i < size; ++i) {
    result += values_ptr[i] * dense_vector[indices_ptr[i]];
  }
  return result;
#endif
#else  // !USE_FLOAT (int8 version)
#ifdef HAVE_AVX2
  __m256i sum = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 16 <= size; i += 16) {
    int8_t gathered[16];
    for (int j = 0; j < 16; ++j)
      gathered[j] = dense_vector[indices_ptr[i + j]];
    __m128i vals_8 = _mm_loadu_si128((__m128i*)&values_ptr[i]);
    __m128i dense_8 = _mm_loadu_si128((__m128i*)gathered);
    __m256i vals_16 = _mm256_cvtepi8_epi16(vals_8);
    __m256i dense_16 = _mm256_cvtepi8_epi16(dense_8);
    __m256i prod_16 = _mm256_mullo_epi16(vals_16, dense_16);
    __m256i prod_lo =
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(prod_16, 0));
    __m256i prod_hi =
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(prod_16, 1));
    sum = _mm256_add_epi32(sum, prod_lo);
    sum = _mm256_add_epi32(sum, prod_hi);
  }
  int32_t temp[8];
  _mm256_storeu_si256((__m256i*)temp, sum);
  int32_t result = 0;
  for (int j = 0; j < 8; ++j) result += temp[j];
  for (; i < size; ++i)
    result += static_cast<int32_t>(values_ptr[i]) *
              static_cast<int32_t>(dense_vector[indices_ptr[i]]);
  return result;
#else
  int32_t result = 0;
  for (size_t i = 0; i < size; ++i) {
    result += static_cast<int32_t>(values_ptr[i]) *
              static_cast<int32_t>(dense_vector[indices_ptr[i]]);
  }
  return result;
#endif
#endif
}

// Euclidean norm of sparse vector.
inline float EuclideanNorm(const SparseVector& v) {
  float result = 0.0f;
  for (const auto& element : v) {
    result += float(element.value) * element.value;
  }
  return std::sqrt(result);
}

// Cosine similarity between sparse vectors.
inline float CosineSimilarity(const SparseVector& v1, const SparseVector& v2) {
  float result = dot_product(v1, v2);
  result /= EuclideanNorm(v1);
  result /= EuclideanNorm(v2);
  return result;
}

// Dot product distance (inverse similarity).
inline float DotProductDistance(const SparseVector& v1,
                                const SparseVector& v2) {
  return 1.0f / (float(dot_product(v1, v2)) + 0.000000001);
}

inline float DotProductDistance(const SparseVector& v1, const DenseVector& v2) {
  return 1.0f / (float(dot_product(v1, v2)) + 0.000000001);
}

// L2 (Euclidean) distance.
inline float EuclideanDistance(const SparseVector& v1, const SparseVector& v2) {
  float result = 0.0;
  size_t p1 = 0, p2 = 0;
  while (p1 < v1.size() && p2 < v2.size()) {
    if (v1[p1].index == v2[p2].index) {
      result +=
          (v1[p1].value - v2[p2].value) * (v1[p1].value - v2[p2].value);
      p1++;
      p2++;
    } else if (v1[p1].index < v2[p2].index) {
      result += v1[p1].value * v1[p1].value;
      p1++;
    } else {
      result += v2[p2].value * v2[p2].value;
      p2++;
    }
  }
  while (p1 < v1.size()) {
    result += v1[p1].value * v1[p1].value;
    p1++;
  }
  while (p2 < v2.size()) {
    result += v2[p2].value * v2[p2].value;
    p2++;
  }
  return std::sqrt(result);
}

// L1 (Manhattan) distance.
inline float L1Distance(const SparseVector& v1, const SparseVector& v2) {
  float result = 0.0;
  size_t p1 = 0, p2 = 0;
  while (p1 < v1.size() && p2 < v2.size()) {
    if (v1[p1].index == v2[p2].index) {
      result += std::fabs(v1[p1].value - v2[p2].value);
      p1++;
      p2++;
    } else if (v1[p1].index < v2[p2].index) {
      result += std::fabs(v1[p1].value);
      p1++;
    } else {
      result += std::fabs(v2[p2].value);
      p2++;
    }
  }
  while (p1 < v1.size()) {
    result += std::fabs(v1[p1].value);
    p1++;
  }
  while (p2 < v2.size()) {
    result += std::fabs(v2[p2].value);
    p2++;
  }
  return result;
}

// Compute all dot products with cluster centroids.
#ifdef USE_FLOAT
#if defined(HAVE_AVX512) || defined(HAVE_AVX2)
__attribute__((target("avx2,fma")))
#endif
inline std::vector<float> ComputeAllDotProducts(
    const float* cluster_data, const SparseVector& doc_vector,
    size_t num_clusters, size_t center_dimension) {
  std::vector<float> similarities(num_clusters, 0.0f);

  for (const auto& element : doc_vector) {
    size_t dim = element.index;
    if (dim >= center_dimension) {
      continue;
    }
    float doc_value = element.value;
    const float* centroid_values = cluster_data + dim * num_clusters;

    size_t centroid_idx = 0;

#if defined(HAVE_AVX512)
    const __m512 doc_vec_512 = _mm512_set1_ps(doc_value);

    for (; centroid_idx + 32 <= num_clusters; centroid_idx += 32) {
      __m512 centroid_vec_0 =
          _mm512_loadu_ps(centroid_values + centroid_idx);
      __m512 centroid_vec_1 =
          _mm512_loadu_ps(centroid_values + centroid_idx + 16);

      __m512 current_0 = _mm512_loadu_ps(&similarities[centroid_idx]);
      __m512 current_1 = _mm512_loadu_ps(&similarities[centroid_idx + 16]);

#ifdef NDEBUG
      current_0 = _mm512_fmadd_ps(centroid_vec_0, doc_vec_512, current_0);
      current_1 = _mm512_fmadd_ps(centroid_vec_1, doc_vec_512, current_1);
#else
      current_0 = _mm512_add_ps(current_0,
                                _mm512_mul_ps(centroid_vec_0, doc_vec_512));
      current_1 = _mm512_add_ps(current_1,
                                _mm512_mul_ps(centroid_vec_1, doc_vec_512));
#endif

      _mm512_storeu_ps(&similarities[centroid_idx], current_0);
      _mm512_storeu_ps(&similarities[centroid_idx + 16], current_1);
    }
#endif

#if defined(HAVE_AVX512) || defined(HAVE_AVX2)
    const __m256 doc_vec_256 = _mm256_set1_ps(doc_value);

    for (; centroid_idx + 8 <= num_clusters; centroid_idx += 8) {
      __m256 centroid_vec = _mm256_loadu_ps(centroid_values + centroid_idx);
      __m256 current = _mm256_loadu_ps(&similarities[centroid_idx]);

#ifdef NDEBUG
      current = _mm256_fmadd_ps(centroid_vec, doc_vec_256, current);
#else
      current =
          _mm256_add_ps(current, _mm256_mul_ps(centroid_vec, doc_vec_256));
#endif

      _mm256_storeu_ps(&similarities[centroid_idx], current);
    }
#endif

    for (; centroid_idx < num_clusters; ++centroid_idx) {
      similarities[centroid_idx] +=
          doc_value * centroid_values[centroid_idx];
    }
  }

  return similarities;
}
#else
inline std::vector<ReturnT> ComputeAllDotProducts(
    const u_value_t* cluster_data, const SparseVector& doc_vector,
    size_t num_clusters, size_t center_dimension) {
  std::vector<ReturnT> similarities(num_clusters, 0);

  for (const auto& element : doc_vector) {
    size_t dim = element.index;
    if (dim >= center_dimension) {
      continue;
    }
    u_value_t doc_value = element.value;
    const u_value_t* centroid_values = cluster_data + dim * num_clusters;

    for (size_t centroid_idx = 0; centroid_idx < num_clusters; ++centroid_idx) {
      similarities[centroid_idx] +=
          static_cast<int32_t>(doc_value) *
          static_cast<int32_t>(centroid_values[centroid_idx]);
    }
  }

  return similarities;
}
#endif

// Legacy alias.
#ifdef USE_FLOAT
inline std::vector<float> computeAllDotProducts(
    const float* cluster_data, const SparseVector& doc_vector,
    size_t num_clusters, size_t center_dimension) {
  return ComputeAllDotProducts(cluster_data, doc_vector, num_clusters,
                               center_dimension);
}
#else
inline std::vector<ReturnT> computeAllDotProducts(
    const u_value_t* cluster_data, const SparseVector& doc_vector,
    size_t num_clusters, size_t center_dimension) {
  return ComputeAllDotProducts(cluster_data, doc_vector, num_clusters,
                               center_dimension);
}
#endif

}  // namespace qblock

// Legacy compatibility aliases.
using RET_T = qblock::ReturnT;
using DistanceFunc = qblock::DistanceFunc;
using SimilarityFunc = qblock::SimilarityFunc;

template <class RT, class T>
inline RT dot_product(const qblock::SparseVectorT<T>& v1,
                      const qblock::SparseVectorT<T>& v2) {
  return qblock::DotProductSparse<RT, T>(v1, v2);
}

inline qblock::ReturnT dot_product(const qblock::SparseVectorT<value_t>& v1,
                                   const qblock::SparseVectorT<value_t>& v2) {
  return qblock::dot_product(v1, v2);
}

inline qblock::ReturnT dot_product(const qblock::SparseVector& v1,
                                   const qblock::DenseVector& v2) {
  return qblock::dot_product(v1, v2);
}

inline qblock::ReturnT dot_product(const qblock::SparseVectorView& v1,
                                   const qblock::DenseVector& v2) {
  return qblock::dot_product(v1, v2);
}

inline float euclidean_norm(const qblock::SparseVector& v) {
  return qblock::EuclideanNorm(v);
}

inline float cosine_similarity(const qblock::SparseVector& v1,
                               const qblock::SparseVector& v2) {
  return qblock::CosineSimilarity(v1, v2);
}

inline float dot_product_distance(const qblock::SparseVector& v1,
                                  const qblock::SparseVector& v2) {
  return qblock::DotProductDistance(v1, v2);
}

inline float dot_product_distance(const qblock::SparseVector& v1,
                                  const qblock::DenseVector& v2) {
  return qblock::DotProductDistance(v1, v2);
}

inline float euclidean(const qblock::SparseVector& v1,
                       const qblock::SparseVector& v2) {
  return qblock::EuclideanDistance(v1, v2);
}

inline float l1_distance(const qblock::SparseVector& v1,
                         const qblock::SparseVector& v2) {
  return qblock::L1Distance(v1, v2);
}

#endif  // QBLOCK_SRC_DISTANCE_H_
