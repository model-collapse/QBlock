// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0

#include "csr_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <thread>

#include "common.h"
#include "timer.h"
#include "type_convert.h"

#ifndef USE_FLOAT
#ifdef __AVX2__
#include <immintrin.h>

// SIMD batch conversion: float array to uint8 array.
static void BatchFloatToUint8(const float* src, u_value_t* dst, size_t count,
                              float max_value = 3.0f) {
  const float scale = 255.0f / max_value;
  size_t i = 0;

  __m256 v_scale = _mm256_set1_ps(scale);
  __m256 v_zero = _mm256_setzero_ps();
  __m256 v_max = _mm256_set1_ps(255.0f);
  __m256 v_half = _mm256_set1_ps(0.5f);

  // Process 8 floats at a time.
  for (; i + 8 <= count; i += 8) {
    __m256 vals = _mm256_loadu_ps(src + i);
    vals = _mm256_mul_ps(vals, v_scale);
    vals = _mm256_max_ps(vals, v_zero);
    vals = _mm256_min_ps(vals, v_max);
    vals = _mm256_add_ps(vals, v_half);

    __m256i ints = _mm256_cvttps_epi32(vals);
    __m256i packed16 = _mm256_packs_epi32(ints, ints);
    packed16 = _mm256_permute4x64_epi64(packed16, 0xD8);

    __m128i lo = _mm256_castsi256_si128(packed16);
    __m128i packed8 = _mm_packus_epi16(lo, lo);

    _mm_storel_epi64((__m128i*)(dst + i), packed8);
  }

  // Handle remaining elements.
  for (; i < count; ++i) {
    dst[i] = MapPositiveFloatToUint(src[i], max_value);
  }
}
#else
static void BatchFloatToUint8(const float* src, u_value_t* dst, size_t count,
                              float max_value = 3.0f) {
  for (size_t i = 0; i < count; ++i) {
    dst[i] = MapPositiveFloatToUint(src[i], max_value);
  }
}
#endif
#endif

namespace qblock {

// Accelerated read using memory-mapped I/O.
static CsrMetaData ReadAccelerated(const std::string& file_path, int batch_size,
                                   SparseVectorProcessor callback,
                                   MetadataSetter set_meta) {
  auto total_start = std::chrono::high_resolution_clock::now();
  Timer t("Load file (accelerated): " + file_path);

  CsrMetaData meta_data{};

  int fd = open(file_path.c_str(), O_RDONLY);
  if (fd < 0) {
    std::cerr << "Error: Unable to open file " << file_path << std::endl;
    return meta_data;
  }

  struct stat sb;
  if (fstat(fd, &sb) < 0) {
    close(fd);
    std::cerr << "Error: Unable to stat file" << std::endl;
    return meta_data;
  }

  size_t file_size = sb.st_size;

  void* mapped =
      mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
  if (mapped == MAP_FAILED) {
    close(fd);
    std::cerr << "Error: mmap failed" << std::endl;
    return meta_data;
  }

  madvise(mapped, file_size, MADV_SEQUENTIAL);

  const char* data = static_cast<const char*>(mapped);
  size_t offset = 0;

  // Read header.
  meta_data.n_row = *reinterpret_cast<const metadata_t*>(data + offset);
  offset += sizeof(metadata_t);
  meta_data.n_col = *reinterpret_cast<const metadata_t*>(data + offset);
  offset += sizeof(metadata_t);
  meta_data.n_value = *reinterpret_cast<const metadata_t*>(data + offset);
  offset += sizeof(metadata_t);

  if (meta_data.n_row <= 0 || meta_data.n_col <= 0 || meta_data.n_value <= 0) {
    munmap(mapped, file_size);
    close(fd);
    std::cerr << "Error: Invalid matrix dimensions" << std::endl;
    return meta_data;
  }

  if (set_meta != nullptr) {
    set_meta(meta_data);
  }

  const indptr_t* index_pointers = reinterpret_cast<const indptr_t*>(data + offset);
  offset += (meta_data.n_row + 1) * sizeof(indptr_t);

  const uint32_t* all_indices = reinterpret_cast<const uint32_t*>(data + offset);
  offset += meta_data.n_value * sizeof(uint32_t);

  const float* all_values = reinterpret_cast<const float*>(data + offset);

  auto header_time = std::chrono::high_resolution_clock::now();
  auto processing_time = std::chrono::duration<double, std::milli>(0);

  unsigned int n_threads =
      std::max(1u, std::thread::hardware_concurrency());

  // Process in batches.
  for (int start = 0; start < meta_data.n_row; start += batch_size) {
    int end = std::min(start + batch_size, static_cast<int>(meta_data.n_row));
    int batch_rows = end - start;

    auto proc_start = std::chrono::high_resolution_clock::now();

    auto vectors = std::vector<SparseVector>(batch_rows);

    // Parallel vector construction.
    int rows_per_thread = (batch_rows + n_threads - 1) / n_threads;
    std::vector<std::future<void>> futures;

    for (unsigned int t = 0; t < n_threads; ++t) {
      int t_start = start + t * rows_per_thread;
      int t_end = std::min(t_start + rows_per_thread, end);
      if (t_start >= end) break;

      futures.push_back(
          std::async(std::launch::async, [&, t_start, t_end]() {
            for (int i = t_start; i < t_end; ++i) {
              indptr_t row_start = index_pointers[i];
              indptr_t row_end = index_pointers[i + 1];
              int size = row_end - row_start;

              vectors[i - start].resize(size);

#ifdef USE_FLOAT
              for (int j = 0; j < size; ++j) {
                vectors[i - start][j] = SparseVectorElement(
                    static_cast<term_t>(all_indices[row_start + j]),
                    all_values[row_start + j]);
              }
#else
              auto converted_values = std::make_unique<u_value_t[]>(size);
              BatchFloatToUint8(all_values + row_start, converted_values.get(),
                                size);

              for (int j = 0; j < size; ++j) {
                vectors[i - start][j] = SparseVectorElement(
                    static_cast<term_t>(all_indices[row_start + j]),
                    converted_values[j]);
              }
#endif
            }
          }));
    }

    for (auto& f : futures) {
      f.get();
    }

    auto proc_end = std::chrono::high_resolution_clock::now();
    processing_time +=
        std::chrono::duration<double, std::milli>(proc_end - proc_start);

    if (end == meta_data.n_row || IS_DEBUG) {
      auto total_end = std::chrono::high_resolution_clock::now();
      auto total_time =
          std::chrono::duration<double, std::milli>(total_end - total_start);
      auto header_setup_time =
          std::chrono::duration<double, std::milli>(header_time - total_start);

      fprintf(stderr, "CsrReader (accelerated) timing breakdown:\n");
      fprintf(stderr, "  Header setup + mmap: %.2f ms\n",
              header_setup_time.count());
      fprintf(stderr, "  Vector processing: %.2f ms\n",
              processing_time.count());
      fprintf(stderr, "  Total time: %.2f ms\n", total_time.count());
    }

    if (callback != nullptr) {
      if (IS_DEBUG) {
        callback(std::move(vectors), batch_rows, start, true);
      } else {
        callback(std::move(vectors), batch_rows, start,
                 end == meta_data.n_row);
      }
    }
    if (IS_DEBUG) break;
  }

  munmap(mapped, file_size);
  close(fd);

  return meta_data;
}

CsrMatrix CsrReader::ReadAsCsrMatrix(const std::string& file_path) {
  CsrMatrix result;

  int fd = open(file_path.c_str(), O_RDONLY);
  if (fd < 0) {
    std::cerr << "Error: Unable to open file " << file_path << std::endl;
    return result;
  }

  struct stat sb;
  if (fstat(fd, &sb) < 0) {
    close(fd);
    std::cerr << "Error: Unable to stat file" << std::endl;
    return result;
  }

  size_t file_size = sb.st_size;
  void* mapped =
      mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
  if (mapped == MAP_FAILED) {
    close(fd);
    std::cerr << "Error: mmap failed" << std::endl;
    return result;
  }

  madvise(mapped, file_size, MADV_SEQUENTIAL);

  const char* data = static_cast<const char*>(mapped);
  size_t offset = 0;

  result.metadata.n_row = *reinterpret_cast<const metadata_t*>(data + offset);
  offset += sizeof(metadata_t);
  result.metadata.n_col = *reinterpret_cast<const metadata_t*>(data + offset);
  offset += sizeof(metadata_t);
  result.metadata.n_value = *reinterpret_cast<const metadata_t*>(data + offset);
  offset += sizeof(metadata_t);

  const indptr_t* index_pointers = reinterpret_cast<const indptr_t*>(data + offset);
  offset += (result.metadata.n_row + 1) * sizeof(indptr_t);

  const uint32_t* all_indices = reinterpret_cast<const uint32_t*>(data + offset);
  offset += result.metadata.n_value * sizeof(uint32_t);

  const float* all_values = reinterpret_cast<const float*>(data + offset);

  result.indptr.assign(index_pointers,
                       index_pointers + result.metadata.n_row + 1);
  result.indices.resize(result.metadata.n_value);
  result.values.resize(result.metadata.n_value);

  // Parallel processing with SIMD.
  unsigned int n_threads =
      std::max(1u, std::thread::hardware_concurrency());
  size_t n_value = result.metadata.n_value;
  size_t chunk_size = (n_value + n_threads - 1) / n_threads;

  std::vector<term_t> local_max(n_threads, 0);
  std::vector<std::future<void>> futures;

  for (unsigned int t = 0; t < n_threads; ++t) {
    size_t t_start = t * chunk_size;
    size_t t_end = std::min(t_start + chunk_size, n_value);
    if (t_start >= n_value) break;

    futures.push_back(
        std::async(std::launch::async, [&, t, t_start, t_end]() {
          term_t thread_max = 0;

          for (size_t i = t_start; i < t_end; ++i) {
            result.indices[i] = static_cast<term_t>(all_indices[i]);
            thread_max = std::max(thread_max, result.indices[i]);
          }
          local_max[t] = thread_max;

#ifdef USE_FLOAT
          std::copy(all_values + t_start, all_values + t_end,
                    result.values.data() + t_start);
#else
          BatchFloatToUint8(all_values + t_start,
                            result.values.data() + t_start, t_end - t_start);
#endif
        }));
  }

  for (auto& f : futures) {
    f.get();
  }

  term_t max_index = *std::max_element(local_max.begin(), local_max.end());
  result.metadata.max_dim = max_index + 1;

  munmap(mapped, file_size);
  close(fd);

  return result;
}

CsrMetaData CsrReader::Read(const std::string& file_path, int batch_size,
                            SparseVectorProcessor callback,
                            MetadataSetter set_meta, bool accelerated) {
  if (accelerated) {
    return ReadAccelerated(file_path, batch_size, callback, set_meta);
  }

  auto total_start = std::chrono::high_resolution_clock::now();
  Timer t("Load file: " + file_path);
  std::ifstream file_data(file_path, std::ios::binary);
  std::ifstream file_index(file_path, std::ios::binary);

  const size_t buffer_size = 1024 * 1024;  // 1MB buffer.
  auto data_buffer = std::make_unique<char[]>(buffer_size);
  auto index_buffer = std::make_unique<char[]>(buffer_size);
  file_data.rdbuf()->pubsetbuf(data_buffer.get(), buffer_size);
  file_index.rdbuf()->pubsetbuf(index_buffer.get(), buffer_size);

  CsrMetaData meta_data{};
  if (!file_data.is_open() || !file_index.is_open()) {
    std::cerr << "Error: Unable to open file " << file_path << std::endl;
    return meta_data;
  }

  file_index.read(reinterpret_cast<char*>(&meta_data.n_row), sizeof(metadata_t));
  file_index.read(reinterpret_cast<char*>(&meta_data.n_col), sizeof(metadata_t));
  file_index.read(reinterpret_cast<char*>(&meta_data.n_value), sizeof(metadata_t));

  if (meta_data.n_row <= 0 || meta_data.n_col <= 0 || meta_data.n_value <= 0) {
    std::cerr << "Error: Invalid matrix dimensions" << std::endl;
    return meta_data;
  }

  if (set_meta != nullptr) {
    set_meta(meta_data);
  }

  indptr_t* index_pointers = new indptr_t[meta_data.n_row + 1];
  file_index.read(reinterpret_cast<char*>(index_pointers),
                  (meta_data.n_row + 1) * sizeof(indptr_t));

  std::streampos pos = file_index.tellg();
  std::streamoff data_offset = meta_data.n_value * sizeof(uint32_t);
  file_data.seekg(pos + data_offset);

  auto header_time = std::chrono::high_resolution_clock::now();
  auto io_time = std::chrono::duration<double, std::milli>(0);
  auto processing_time = std::chrono::duration<double, std::milli>(0);

  for (int start = 0; start < meta_data.n_row; start += batch_size) {
    int end = std::min(start + batch_size, static_cast<int>(meta_data.n_row));
    auto vectors = std::vector<SparseVector>(end - start);

    indptr_t batch_total_elements =
        index_pointers[end] - index_pointers[start];

    auto io_start = std::chrono::high_resolution_clock::now();
    auto batch_indices = std::make_unique<uint32_t[]>(batch_total_elements);
    auto batch_values = std::make_unique<float[]>(batch_total_elements);

    file_index.read(reinterpret_cast<char*>(batch_indices.get()),
                    batch_total_elements * sizeof(uint32_t));
    file_data.read(reinterpret_cast<char*>(batch_values.get()),
                   batch_total_elements * sizeof(float));
    auto io_end = std::chrono::high_resolution_clock::now();
    io_time += std::chrono::duration<double, std::milli>(io_end - io_start);

    auto proc_start = std::chrono::high_resolution_clock::now();
    indptr_t batch_offset = index_pointers[start];

    for (int i = start; i < end; i++) {
      int size = index_pointers[i + 1] - index_pointers[i];
      vectors[i - start].reserve(size);

      indptr_t row_start = index_pointers[i] - batch_offset;

      for (int j = 0; j < size; j++) {
#ifdef USE_FLOAT
        vectors[i - start].emplace_back(
            static_cast<term_t>(batch_indices[row_start + j]),
            batch_values[row_start + j]);
#else
        vectors[i - start].emplace_back(
            static_cast<term_t>(batch_indices[row_start + j]),
            MapPositiveFloatToUint(batch_values[row_start + j]));
#endif
      }
    }
    auto proc_end = std::chrono::high_resolution_clock::now();
    processing_time +=
        std::chrono::duration<double, std::milli>(proc_end - proc_start);

    if (end == meta_data.n_row || IS_DEBUG) {
      auto total_end = std::chrono::high_resolution_clock::now();
      auto total_time =
          std::chrono::duration<double, std::milli>(total_end - total_start);
      auto header_setup_time =
          std::chrono::duration<double, std::milli>(header_time - total_start);

      fprintf(stderr, "CsrReader timing breakdown:\n");
      fprintf(stderr, "  Header setup: %.2f ms\n", header_setup_time.count());
      fprintf(stderr, "  File I/O: %.2f ms\n", io_time.count());
      fprintf(stderr, "  Vector processing: %.2f ms\n", processing_time.count());
      fprintf(stderr, "  Total time: %.2f ms\n", total_time.count());
    }

    if (callback != nullptr) {
      if (IS_DEBUG) {
        callback(std::move(vectors), end - start, start, true);
      } else {
        callback(std::move(vectors), end - start, start,
                 end == meta_data.n_row);
      }
    }
    if (IS_DEBUG) break;
  }

  file_data.close();
  file_index.close();
  delete[] index_pointers;

  return meta_data;
}

}  // namespace qblock
