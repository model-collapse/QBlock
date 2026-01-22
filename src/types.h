// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Core type definitions for QBlock sparse retrieval system.

#ifndef QBLOCK_SRC_TYPES_H_
#define QBLOCK_SRC_TYPES_H_

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

// Core type aliases for data storage and indexing.
using metadata_t = uint64_t;
using term_t = uint16_t;
using size32_t = uint32_t;
using s_size_t = size32_t;

// Value type depends on compile-time configuration.
// USE_FLOAT: floating-point values for higher precision
// Default: uint8_t quantized values for memory efficiency
#ifdef USE_FLOAT
using value_t = float;
using u_value_t = float;
#else
using value_t = uint8_t;
using u_value_t = uint8_t;
#endif

// Maximum dimension for dense vector representation.
constexpr int kDenseVectorDim = 30500;

// Legacy macro for backward compatibility.
#define DENSE_VECTOR_DIM kDenseVectorDim

// Index pointer type for CSR matrix format.
using indptr_t = uint64_t;

// Pair types for various index structures.
using value_term_t = std::pair<value_t, term_t>;
using term_value_t = std::pair<term_t, value_t>;
using value_size_t = std::pair<value_t, s_size_t>;
using size_value_t = std::pair<s_size_t, value_t>;

// Reverse index type: term -> list of (value, doc_id) pairs.
using rindex_t = std::unordered_map<term_t, std::vector<value_size_t>>;

#endif  // QBLOCK_SRC_TYPES_H_
