// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0

#include "lut.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include "quant_map.h"

namespace qblock {

int16_t** term_lut = nullptr;
uint8_t** term_quant_map = nullptr;
int term_quant_map_size = 0;

void LoadLUT(const std::string& filename) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cerr << "ERROR: Cannot open LUT file: " << filename << std::endl;
    std::exit(1);
  }

  std::string line;
  std::vector<std::vector<int16_t>> data;

  while (std::getline(file, line)) {
    std::stringstream ss(line);
    std::string cell;
    std::vector<int16_t> row;
    while (std::getline(ss, cell, ',')) {
      row.push_back(static_cast<int16_t>(std::stoi(cell)));
    }
    if (!row.empty()) data.push_back(row);
  }

#ifdef LUT
  if (data.empty()) return;
  term_lut = new int16_t*[data.size()];
  for (size_t i = 0; i < data.size(); ++i) {
    term_lut[i] = new int16_t[data[i].size()];
    for (size_t j = 0; j < data[i].size(); ++j) {
      term_lut[i][j] = data[i][j];
    }
  }
  fprintf(stderr, "Loaded term_lut: %zu terms\n", data.size());
#else
  if (data.size() >= 1) {
    int new_bins = data[0].size();
    if (quant_val_is_dynamic && new_bins != num_quant_bins) {
      std::cerr << "ERROR: LUT bins (" << new_bins << ") != quant_map bins ("
                << num_quant_bins << ")\n";
      std::exit(1);
    }
    num_quant_bins = new_bins;
    if (quant_val_is_dynamic) delete[] quant_val;
    quant_val = new int32_t[num_quant_bins];
    quant_val_is_dynamic = true;
    for (int j = 0; j < num_quant_bins; ++j) {
      quant_val[j] = data[0][j];
    }
    fprintf(stderr, "Loaded quant_val: %d bins\n", num_quant_bins);
  }
#endif
}

void LoadTermQuantMap(const std::string& filename) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cerr << "ERROR: Cannot open quant-map file: " << filename << std::endl;
    std::exit(1);
  }

  std::string line;
  std::vector<std::vector<uint8_t>> data;

  while (std::getline(file, line)) {
    std::stringstream ss(line);
    std::string cell;
    std::vector<uint8_t> row;
    while (std::getline(ss, cell, ',')) {
      row.push_back(static_cast<uint8_t>(std::stoi(cell)));
    }
    if (!row.empty()) data.push_back(row);
  }

#ifdef LUT
  if (data.empty()) return;
  term_quant_map_size = data.size();
  term_quant_map = new uint8_t*[data.size()];
  for (size_t i = 0; i < data.size(); ++i) {
    term_quant_map[i] = new uint8_t[data[i].size()];
    for (size_t j = 0; j < data[i].size(); ++j) {
      term_quant_map[i][j] = data[i][j];
    }
  }
  fprintf(stderr, "Loaded term_quant_map: %zu terms\n", data.size());
#else
  if (data.size() >= 1) {
    size_t n = std::min(data[0].size(), static_cast<size_t>(256));
    int max_bin = 0;
    for (size_t j = 0; j < n; ++j) {
      quant_map[j] = data[0][j];
      if (data[0][j] > max_bin) max_bin = data[0][j];
    }
    int new_bins = max_bin + 1;
    if (quant_val_is_dynamic && new_bins != num_quant_bins) {
      std::cerr << "ERROR: quant_map bins (" << new_bins << ") != LUT bins ("
                << num_quant_bins << ")\n";
      std::exit(1);
    }
    num_quant_bins = new_bins;
    fprintf(stderr, "Loaded quant_map: %zu values, %d bins\n", n,
            num_quant_bins);
  }
#endif
}

}  // namespace qblock

// Legacy compatibility.
int16_t** term_LUT = nullptr;
uint8_t** term_quant_map = nullptr;
int term_quant_map_size = 0;

void load_LUT(std::string filename) {
  qblock::LoadLUT(filename);
  term_LUT = qblock::term_lut;
}

void load_term_quant_map(std::string filename) {
  qblock::LoadTermQuantMap(filename);
  term_quant_map = qblock::term_quant_map;
  term_quant_map_size = qblock::term_quant_map_size;
}
