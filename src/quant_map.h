// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Quantization map for weight discretization.

#ifndef QBLOCK_SRC_QUANT_MAP_H_
#define QBLOCK_SRC_QUANT_MAP_H_

#include <cstdint>

// Global quantization arrays.
// quant_map: maps uint8 values to bin indices.
// quant_val: maps bin indices to representative values.
extern int32_t quant_map[256];
extern int32_t* quant_val;
extern int num_quant_bins;
extern bool quant_val_is_dynamic;

#endif  // QBLOCK_SRC_QUANT_MAP_H_
