// Copyright 2022 Lawrence Livermore National Security, LLC and other
// saltatlas Project Developers. See the top-level COPYRIGHT file for details.
//
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>

namespace saltatlas::detail {

// \brief Returns true if a and b are equal within a relative tolerance.
//
// \tparam T      A floating-point type (float or double).
// \param a       First value.
// \param b       Second value.
// \param rel_tol Relative tolerance. Defaults to one machine epsilon, which
// covers a single rounding error. Increase it for results that accumulate error
// over many operations.
// \param abs_tol Absolute tolerance. Defaults to 0, which disables the
// absolute check. Set it to a value on the scale of the data when values near
// zero need to compare as equal.
// \return        true if a and b are equal within the given tolerances.
//
// \details
// The test is |a - b| <= max(abs_tol, rel_tol * max(|a|, |b|)). The relative
// part scales with the magnitude of the inputs, so it works for large and
// small values alike. The absolute part keeps comparisons meaningful near
// zero, where a purely relative test would require the values to be exactly
// equal.
//
// Special cases:
//   - NaN is never equal to anything, including NaN.
//   - +0.0 and -0.0 are equal.
//   - Equal infinities are equal. Unequal infinities, or an infinity and a
//   finite
//     value, are not equal.
template <std::floating_point T>
bool nearly_equal_relative(T a, T b,
                           T rel_tol = std::numeric_limits<T>::epsilon(),
                           T abs_tol = T{0}) noexcept {
  if (std::isnan(a) || std::isnan(b)) return false;
  if (a == b) return true;  // exact match, same infinities, +0 == -0
  if (std::isinf(a) || std::isinf(b))
    return false;  // unequal and one is infinite

  const T diff  = std::fabs(a - b);
  const T scale = std::max(std::fabs(a), std::fabs(b));
  return diff <= std::max(abs_tol, rel_tol * scale);
}

// \brief Returns true if x and y are nearly equal.
// Just a simple wrapper to hide the actual implementation details.
template <typename T>
bool nearly_equal(T x, T y) {
  return nearly_equal_relative(x, y);
}

// \brief Returns true if x and y are equal to within n units in the last place
// (ULP).
//
// \param x       First value.
// \param y       Second value.
// \param n       Number of ULPs tolerance.
// \return        true if x and y are equal within the given ULP tolerance.
//
// \details
// The tolerance is computed as n * eps * 2^e, where e is the binary exponent
// of the smaller-magnitude input. This is the spacing of floating-point values
// near that input, so the test is approximately "at most n representable steps
// apart". Pairs that straddle a power of two can be counted differently from
// an exact bit-pattern distance, because the spacing changes at that boundary.
//
// Special cases:
//   - NaN is never equal to anything, including NaN.
//   - +0.0 and -0.0 are equal.
//   - Equal infinities are equal. Unequal infinities, or an infinity and a
//   finite value, are not equal.
//   - Subnormal values use the fixed subnormal spacing.
//
// \note
// This function may be significantly slower than the simple comparison ('==')
// or the relative tolerance check.
template <class T>
  requires std::is_floating_point_v<T>
bool equal_within_ulps(T x, T y, std::size_t n) noexcept {
  if (std::isnan(x) || std::isnan(y)) return false;  // NaN is never equal
  if (x == y) return true;  // covers ±0 and equal infinities
  if (std::isinf(x) || std::isinf(y))
    return false;  // unequal infinities or inf vs finite

  // Use the spacing of the smaller magnitude, which is the smaller ULP.
  // Subnormals have a fixed spacing of eps * 2^(min_exponent - 1).
  const T   m   = std::min(std::fabs(x), std::fabs(y));
  const int exp = m < std::numeric_limits<T>::min()
                      ? std::numeric_limits<T>::min_exponent - 1
                      : std::ilogb(m);

  return std::fabs(x - y) <=
         static_cast<T>(n) * std::ldexp(std::numeric_limits<T>::epsilon(), exp);
}

}  // namespace saltatlas::detail
