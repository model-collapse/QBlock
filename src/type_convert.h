// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Type conversion utilities for value quantization.

#ifndef QBLOCK_SRC_TYPE_CONVERT_H_
#define QBLOCK_SRC_TYPE_CONVERT_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <type_traits>

#include "types.h"

#ifdef USE_FLOAT
#define MAP_VALUE_TYPE(x) (x)
#else
#define MAP_VALUE_TYPE(x) MapPositiveFloatToUint(x)

// Maps a positive float value to uint8_t range [0, 255].
// Values are clamped to [0, max_value] before scaling.
inline u_value_t MapPositiveFloatToUint(float value, float max_value = 3.0f) {
  value = std::max(0.0f, std::min(max_value, value));
  float scaled = (value / max_value) * std::numeric_limits<u_value_t>::max();
  return static_cast<u_value_t>(std::round(scaled));
}

// Maps a float value to signed int8 range [-128, 127].
inline int8_t MapFloatToInt8Signed(float value, float max_abs_value) {
  max_abs_value = std::abs(max_abs_value);
  value = std::max(-max_abs_value, std::min(max_abs_value, value));
  return static_cast<int8_t>(std::round(value * 127.0f / max_abs_value));
}

// Maps a positive float to int8 range [0, 127].
inline int8_t MapFloatToInt8Positive(float value, float max_value) {
  value = std::max(0.0f, std::min(max_value, value));
  return static_cast<int8_t>(std::round(value * 127.0f / max_value));
}

// Generic type conversion template.
// Default implementation requires same types.
template <typename R, typename T>
inline R OneToTheOther(T value) {
  static_assert(std::is_same<R, T>::value,
                "Types must be the same unless explicitly specialized");
  return value;
}

// Specialization: float -> u_value_t
template <>
inline u_value_t OneToTheOther<u_value_t, float>(float value) {
  return MapPositiveFloatToUint(value);
}

// Specialization: double -> u_value_t
template <>
inline u_value_t OneToTheOther<u_value_t, double>(double value) {
  return MapPositiveFloatToUint(static_cast<float>(value));
}

#endif  // USE_FLOAT

#endif  // QBLOCK_SRC_TYPE_CONVERT_H_
