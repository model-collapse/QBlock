// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// CSR format file reader with SIMD-accelerated conversion.

#ifndef QBLOCK_SRC_CSR_READER_H_
#define QBLOCK_SRC_CSR_READER_H_

#include <functional>
#include <string>
#include <vector>

#include "data_types.h"

namespace qblock {

// Callback types for streaming CSR data.
using SparseVectorProcessor = std::function<void(
    std::vector<SparseVector>, int size, int start, bool last)>;
using MetadataSetter = std::function<void(CsrMetaData&)>;

// Reader for CSR format sparse vector files.
class CsrReader {
 public:
  // Read CSR file with streaming callback.
  static CsrMetaData Read(const std::string& file_path, int batch_size,
                          SparseVectorProcessor callback,
                          MetadataSetter set_meta, bool accelerated = true);

  // Read CSR file directly into CsrMatrix.
  static CsrMatrix ReadAsCsrMatrix(const std::string& file_path);
};

}  // namespace qblock

// Legacy compatibility aliases.
using sparse_vector_processor = qblock::SparseVectorProcessor;
using set_metadata = qblock::MetadataSetter;
using CsrReader = qblock::CsrReader;

#endif  // QBLOCK_SRC_CSR_READER_H_
