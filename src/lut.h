// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Per-term lookup tables for quantization and scoring.

#ifndef QBLOCK_SRC_LUT_H_
#define QBLOCK_SRC_LUT_H_

#include <cstdint>
#include <string>

namespace qblock {

// Per-term lookup table for bin values (used when LUT is enabled).
extern int16_t** term_lut;

// Per-term quantization map (256 input values -> bin indices).
extern uint8_t** term_quant_map;

// Number of terms in the quantization map.
extern int term_quant_map_size;

// Load per-term LUT from CSV file.
void LoadLUT(const std::string& filename);

// Load per-term quantization map from CSV file.
void LoadTermQuantMap(const std::string& filename);

}  // namespace qblock

// Legacy compatibility aliases.
extern int16_t** term_LUT;
extern uint8_t** term_quant_map;
extern int term_quant_map_size;

void load_LUT(std::string filename);
void load_term_quant_map(std::string filename);

#endif  // QBLOCK_SRC_LUT_H_
