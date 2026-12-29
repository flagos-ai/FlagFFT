// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace flagfft::v2 {

// Lay out a local Good-Thomas permutation for odd x power and combine it
// with the physical row/column permutation. The binary FFT may itself split
// into a x b, leaving the small frequency digit a in the innermost position.
template <class AppendRoots>
std::vector<float> vector_axis_table(int64_t n, int64_t pack, int64_t a, double angle,
                                     bool columns_in, bool columns_out, bool hermitian, bool packed,
                                     AppendRoots append_roots, bool complex_plane) {
  const auto power = n & -n;
  const auto odd = n / power;
  const int64_t padded = std::bit_ceil(static_cast<uint64_t>(n));
  const auto digits = padded / power, points = pack * padded;
  const auto b = power / a;
  const bool split_tail = odd != 1 && b > 1 && a >= 8;
  const bool line_tail = odd != 1 && b == 1 && pack >= 8;
  const bool unpack = packed && angle > 0;
  // With a unit-stride output digit, use a Cooley-Tukey phase to
  // produce natural frequency blocks and omit the final permutation.
  const bool bands = complex_plane && odd - 1 <= 2 &&
      ((line_tail && columns_out) || (split_tail && !columns_out && pack == 1));
  std::vector<float> table((unpack ? 6 : packed ? 5 : (hermitian || bands) ? 3 : 2) * points);
  const auto input = [&](int64_t sample, int64_t line) {
    const auto src = columns_in ? sample * pack + line : line * padded + sample;
    return std::bit_cast<float>(static_cast<int32_t>(src));
  };
  const auto output = [&](int64_t k, int64_t row) {
    const auto lane = row * digits + k % odd;
    const auto dst = split_tail ? ((k % odd * b + k % power / a) * pack + row) * a + k % a :
                     line_tail ? (k % odd * power + k % power) * pack + row :
                     b == 1 ? (k % power) * pack * digits + lane :
                              ((k % power / a) * pack * digits + lane) * a + k % a;
    return std::bit_cast<float>(static_cast<int32_t>(dst));
  };
  for (int64_t i = 0; i < points; ++i) {
    const auto line = split_tail ? i / digits % pack : i % pack;
    const auto digit = split_tail ? i % digits : line_tail ? i / pack % digits : i / (power * pack);
    const auto j = split_tail || line_tail ? i / (pack * digits) : i / pack % power;
    auto sample = (digit * (bands ? 1 : power) + j * odd) % n;
    if (hermitian) {
      table[2 * points + i] = sample == 0 || sample == n / 2 ? 0.0f : sample > n / 2 ? -1.0f : 1.0f;
      if (sample > n / 2) sample = n - sample;
    }
    const auto k = columns_out ? i / pack : i % padded;
    const auto row = columns_out ? i % pack : i / padded;
    table[i] = input(sample, line);
    if (bands) {
      const auto phase = angle * static_cast<double>((i / (power * pack)) * (i / pack % power)) / n;
      table[points + i] = static_cast<float>(std::cos(phase));
      table[2 * points + i] = static_cast<float>(std::sin(phase));
    } else {
      table[points + i] = output(k, row);
    }
    if (packed) {
      // Fold conjugate bins before the inverse or after the forward FFT.
      // Binary rows load Nyquist separately. Padded mixed rows include it.
      const auto peer = (n - sample) % padded;
      table[2 * points + i] = unpack ? input(peer, line) : output((n - k % n) % n, row);
      const double phase = angle * static_cast<double>(unpack ? sample : k) / static_cast<double>(2 * n);
      table[3 * points + i] = static_cast<float>(std::cos(phase));
      table[4 * points + i] = static_cast<float>(std::sin(phase));
      if (unpack) table[5 * points + i] = sample == 0 ? 0.0f : 1.0f;
    }
  }

  append_roots(table, a, points / a, angle);
  if (b > 1) {
    for (bool imaginary : {false, true}) {
      for (int64_t i = 0; i < points; ++i) {
        const auto j = i / (digits * pack);
        const auto phase = angle * static_cast<double>((j / b) * (j % b)) / static_cast<double>(power);
        table.push_back(static_cast<float>(imaginary ? std::sin(phase) : std::cos(phase)));
      }
    }
    append_roots(table, b, points / b, angle);
  }
  return table;
}

}  // namespace flagfft::v2
