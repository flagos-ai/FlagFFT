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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace flagfft::v2 {

constexpr bool allows_simt_plane_fusion(int64_t plane, int64_t element_bytes, int64_t warp,
                                        int64_t register_bytes_per_thread, bool supports_wave_gather,
                                        bool supports_tle_smem) {
  return plane <= 2 * warp * register_bytes_per_thread / element_bytes ||
         (!supports_wave_gather && !supports_tle_smem);
}

constexpr bool prefer_split_simt_volume(int64_t length, int64_t outer, int64_t budget, int64_t warp) {
  // A partitioned CTA rereads the input. Bound that traffic once the
  // whole volume exceeds the resident register budget.
  return length > budget && outer > std::min<int64_t>(16, warp / 2);
}

constexpr int64_t balanced_volume_chunk(int64_t batch, int64_t capacity) {
  const auto chunks = 1 + (batch - 1) / capacity;
  return 1 + (batch - 1) / chunks;
}

constexpr bool needs_single_volume_slot(int64_t batch, int64_t volume_bytes, int64_t budget) {
  const auto max_per_slot = budget / 2 / volume_bytes;
  const auto max_in_budget = budget / volume_bytes;
  // Use the full budget if it reduces the number of sequential chunks.
  return max_per_slot == 0 ||
      (batch > max_per_slot && 1 + (batch - 1) / max_in_budget < 1 + (batch - 1) / max_per_slot);
}

struct PlaneSide {
  int64_t row_pitch;
  int64_t plane_pitch;
  int64_t batch_pitch;
  int64_t element_bytes;

  int64_t row_bytes() const { return checked_product(row_pitch, element_bytes); }
  int64_t batch_bytes() const { return checked_product(batch_pitch, element_bytes); }

  int64_t span_bytes(int64_t batches) const {
    const auto full = checked_product(batch_bytes(), batches);
    return full - checked_product(batch_pitch - plane_pitch, element_bytes);
  }

  static int64_t checked_product(int64_t a, int64_t b) {
    if (a < 0 || b < 0 || (a != 0 && b > std::numeric_limits<int64_t>::max() / a)) {
      throw std::invalid_argument("2D extent exceeds signed 64-bit addressing");
    }
    return a * b;
  }
};

struct PlaneLayout {
  PlaneSide input;
  PlaneSide output;

  bool aliases_safely() const {
    return input.row_bytes() == output.row_bytes() && input.batch_bytes() == output.batch_bytes();
  }

  bool accepts(std::uintptr_t src, std::uintptr_t dst, int64_t batches) const {
    const auto src_span = static_cast<uint64_t>(input.span_bytes(batches));
    const auto dst_span = static_cast<uint64_t>(output.span_bytes(batches));
    if (src_span > std::numeric_limits<std::uintptr_t>::max() - src ||
        dst_span > std::numeric_limits<std::uintptr_t>::max() - dst) {
      return false;
    }
    if (src == dst) return aliases_safely();
    return src < dst ? dst - src >= src_span : src - dst >= dst_span;
  }
};

struct VolumeSide {
  int64_t row_pitch;
  int64_t slice_pitch;
  int64_t volume_pitch;
  int64_t batch_pitch;
  int64_t element_bytes;

  int64_t row_bytes() const { return PlaneSide::checked_product(row_pitch, element_bytes); }
  int64_t slice_bytes() const { return PlaneSide::checked_product(slice_pitch, element_bytes); }
  int64_t batch_bytes() const { return PlaneSide::checked_product(batch_pitch, element_bytes); }

  int64_t span_bytes(int64_t batches) const {
    const auto full = PlaneSide::checked_product(batch_bytes(), batches);
    return full - PlaneSide::checked_product(batch_pitch - volume_pitch, element_bytes);
  }
};

struct VolumeLayout {
  VolumeSide input;
  VolumeSide output;

  bool aliases_safely() const {
    return input.row_bytes() == output.row_bytes() &&
           input.slice_bytes() == output.slice_bytes() &&
           input.batch_bytes() == output.batch_bytes();
  }

  bool accepts(std::uintptr_t src, std::uintptr_t dst, int64_t batches) const {
    const auto src_span = static_cast<uint64_t>(input.span_bytes(batches));
    const auto dst_span = static_cast<uint64_t>(output.span_bytes(batches));
    if (src_span > std::numeric_limits<std::uintptr_t>::max() - src ||
        dst_span > std::numeric_limits<std::uintptr_t>::max() - dst) {
      return false;
    }
    if (src == dst) return aliases_safely();
    return src < dst ? dst - src >= src_span : src - dst >= dst_span;
  }
};

}  // namespace flagfft::v2
