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
#include <array>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>

namespace flagfft::v2 {

constexpr bool allows_simt_plane_fusion(int64_t plane, int64_t element_bytes, int64_t warp,
                                        int64_t register_bytes_per_thread, bool supports_wave_gather,
                                        bool supports_tle_smem) {
  return plane <= warp * register_bytes_per_thread / element_bytes ||
         (!supports_wave_gather && !supports_tle_smem);
}

constexpr bool prefer_split_simt_volume(int64_t length, int64_t outer, int64_t budget, int64_t warp) {
  // A partitioned CTA rereads the input. Bound that traffic once the
  // whole volume exceeds the resident register budget.
  return length > budget && outer > std::min<int64_t>(16, warp / 2);
}

constexpr bool prefer_register_volume_strips(int64_t outer, int64_t middle, int64_t warp,
                                             int64_t wave_register_bytes, int64_t shared_bytes,
                                             int64_t sector_bytes, bool paired_inverse) {
  // A sector of columns must survive the exchange with two CTAs resident.
  // A packed inverse also needs space for the reflected sector.
  const auto tile_bytes = shared_bytes / (paired_inverse ? 4 : 2);
  if (middle > tile_bytes / sector_bytes) return false;
  // When a wave can double-buffer the middle sector, the row schedule
  // avoids a cross-wave outer exchange at little cost.
  return outer <= warp || middle > wave_register_bytes / 2 / sector_bytes;
}

constexpr bool prefer_independent_volume_axes(int64_t plane_bytes, int64_t planes, int64_t batch,
                                              int64_t shared_bytes, int64_t cores) {
  // A plane with both the data and exchange tile live can leave only
  // one CTA per core. Split the axes when there are too few such CTAs
  // and the extra pass fits alongside an equally large exchange tile.
  if (plane_bytes <= 0 || planes <= 0 || shared_bytes <= 0 || cores <= 0 ||
      plane_bytes < shared_bytes / 2) return false;
  return batch <= (cores * (shared_bytes / 2) / plane_bytes) / planes;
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
    if (batches < 1 || element_bytes < 1 || row_pitch < 1 ||
        plane_pitch < row_pitch || batch_pitch < plane_pitch) {
      throw std::invalid_argument("Invalid 2D pitches or batch count");
    }
    const auto plane_bytes = checked_product(plane_pitch, element_bytes);
    const auto preceding = checked_product(batch_bytes(), batches - 1);
    if (preceding > std::numeric_limits<int64_t>::max() - plane_bytes) {
      throw std::invalid_argument("2D extent exceeds signed 64-bit addressing");
    }
    return preceding + plane_bytes;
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

struct AxisPitch {
  int64_t lines;
  int64_t row_pitch;
  int64_t plane_pitch;
  bool transposed;
  int64_t inner_lines = 0;
  int64_t group_pitch = 0;
  int64_t valid_inner_lines = 0;
  // Distance between the two real rows represented by one complex row.
  int64_t real_pair_stride = 0;
  // Cyclic displacement in complex elements between adjacent slices.
  int64_t slice_shift = 0;
};

struct AxisEndpoints {
  AxisPitch input;
  AxisPitch output;
};

struct VolumeAxis {
  int64_t length;
  int64_t lines;
  AxisEndpoints endpoints;
};

inline AxisPitch volume_inner_axis(const VolumeSide &side, int64_t n0, int64_t n1) {
  const auto lines = PlaneSide::checked_product(n0, n1);
  if (side.slice_pitch == PlaneSide::checked_product(n1, side.row_pitch)) {
    return {lines, side.row_pitch, side.batch_pitch, false};
  }
  return {lines, side.row_pitch, side.batch_pitch, false, n1, side.slice_pitch};
}

inline AxisPitch volume_outer_axis(const VolumeSide &side, int64_t n1, int64_t w2) {
  const auto lines = PlaneSide::checked_product(n1, w2);
  if (side.row_pitch == w2 && side.slice_pitch == lines) {
    return {lines, side.slice_pitch, side.batch_pitch, true};
  }
  return {lines, side.slice_pitch, side.batch_pitch, true, w2, side.row_pitch};
}

enum class Slice4ThreeDimMode {
  CyclicViaOutput,
  CyclicTwoBuffers,
  PlaneLocalHybrid,
  PlaneLocalHybridInverse,
  PlaneLocalCyclic,
  PlaneLocalCyclicInverse,
  PlaneLocalCyclicOuterFirst,
  PlaneLocalCyclicCompactOuterFirst,
  PlaneThenInPlace,
  StridedMidInPlace,
  InverseCyclicStore,
};

constexpr Slice4ThreeDimMode analytic_plane_local_mode(bool real_input, bool real_output,
                                                        bool coalesced_complex = false) {
  return real_output ? Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst
       : real_input || coalesced_complex ? Slice4ThreeDimMode::PlaneLocalCyclic
                    : Slice4ThreeDimMode::PlaneLocalHybrid;
}

template <class Build, class OnUnavailable>
auto build_analytic_plane_local(bool try_hybrid, Slice4ThreeDimMode hybrid, Slice4ThreeDimMode analytic_default,
                                const Build &build, const OnUnavailable &unavailable) {
  if (try_hybrid) {
    try {
      auto candidate = build(hybrid);
      if (candidate.transposes[1]) return candidate;
    } catch (const std::bad_alloc &) {
      throw;
    } catch (const std::exception &e) {
      unavailable(e.what());
    }
  }
  return build(analytic_default);
}

constexpr bool analytic_cyclic_uses_tiled_transpose(bool plane_local, int64_t legal_pack_bytes) {
  return plane_local || legal_pack_bytes < 64;
}

enum class PlaneLocalOrder {
  Forward, MiddleFirst, OuterFirst, CompactOuterFirst, RowsFirst, SlicesFirst, RotateBins
};

// The intermediate volume is still dense. Each slice rotates by a
// whole number of rows. Require a complete period per volume so the
// row and middle passes need no separate batch index.
constexpr bool can_shift_slices(int64_t slices, int64_t plane, int64_t row, int64_t shift) {
  return row > 0 && shift >= row && shift < plane && shift % row == 0 &&
         plane % shift == 0 && slices % (plane / shift) == 0;
}

// X writes shifted rows, Z updates them in place, and Y consumes the
// same shifted columns while restoring natural order on the final store.
inline std::array<VolumeAxis, 3> staggered_volume_axes(
    int64_t n0, int64_t n1, int64_t n2, int64_t shift) {
  const auto plane = PlaneSide::checked_product(n1, n2);
  const auto rows = PlaneSide::checked_product(n0, n1);
  const auto columns = PlaneSide::checked_product(n0, n2);
  const auto volume = PlaneSide::checked_product(n0, plane);
  if (!can_shift_slices(n0, plane, n2, shift)) {
    throw std::invalid_argument("slice displacement must cycle over whole rows in one volume");
  }
  const AxisPitch row_in{n1, n2, plane, false};
  auto row_out = row_in;
  AxisPitch slices{plane, plane, volume, true};
  const AxisPitch middle_out{n2, n2, plane, true};
  auto middle_in = middle_out;
  row_out.slice_shift = slices.slice_shift = middle_in.slice_shift = shift;
  return {{{n2, rows, {row_in, row_out}},
           {n0, plane, {slices, slices}},
           {n1, columns, {middle_in, middle_out}}}};
}

inline std::array<VolumeAxis, 3> plane_local_cyclic_axes(
    const VolumeLayout &layout, int64_t n0, int64_t n1, int64_t n2, int64_t w2,
    PlaneLocalOrder order, bool via_output, int64_t scratch_width = 0) {
  const auto plane_01 = PlaneSide::checked_product(n0, n1);
  const auto plane_12 = PlaneSide::checked_product(n1, w2);
  const auto plane_20 = PlaneSide::checked_product(w2, n0);
  const auto vol = PlaneSide::checked_product(n0, plane_12);
  const auto &in = layout.input;
  const auto &out = layout.output;
  const AxisPitch outer_rows{plane_12, n0, vol, false};
  const AxisPitch outer_columns{plane_12, plane_12, vol, true};
  const AxisPitch middle_columns{plane_20, plane_20, vol, true};
  if (scratch_width > w2) {
    const auto slice = PlaneSide::checked_product(n1, scratch_width);
    const auto volume = PlaneSide::checked_product(n0, slice);
    const auto middle_lines = PlaneSide::checked_product(n0, scratch_width);
    const AxisPitch rows{plane_01, scratch_width, volume, false};
    const AxisPitch columns{scratch_width, scratch_width, slice, true};
    const AxisPitch slices{slice, slice, volume, true};
    if (order == PlaneLocalOrder::SlicesFirst) {
      const AxisPitch input_slices{slice, in.slice_pitch, in.batch_pitch, true, scratch_width, in.row_pitch, w2};
      return {{{n0, slice, {input_slices, slices}},
               {n1, middle_lines, {columns, columns}},
               {n2, plane_01, {rows, volume_inner_axis(out, n0, n1)}}}};
    }
    // The row FFT writes only the Hermitian bins. Mask the padding on
    // the next load, then enumerate the terminal stores in compact order.
    auto spectrum_columns = columns;
    spectrum_columns.valid_inner_lines = w2;
    const AxisPitch padded_slices{plane_12, slice, volume, true, w2, scratch_width};
    return {{{n2, plane_01, {volume_inner_axis(in, n0, n1), rows}},
             {n1, middle_lines, {spectrum_columns, columns}},
             {n0, plane_12, {padded_slices, volume_outer_axis(out, n1, w2)}}}};
  }
  if (order == PlaneLocalOrder::RowsFirst || order == PlaneLocalOrder::SlicesFirst ||
      order == PlaneLocalOrder::RotateBins) {
    // A compact row-major scratch volume allows the column FFT to
    // process adjacent bins from one slice, even across odd row pitches.
    const AxisPitch rows{plane_01, w2, vol, false};
    const AxisPitch columns{w2, w2, plane_12, true};
    if (order == PlaneLocalOrder::SlicesFirst) {
      return {{{n0, plane_12, {volume_outer_axis(in, n1, w2), outer_columns}},
               {n1, plane_20, {columns, columns}},
               {n2, plane_01, {rows, volume_inner_axis(out, n0, n1)}}}};
    }
    // Optionally swap the slice and row dimensions while writing the
    // middle result. The frequency bins stay adjacent in both layouts.
    const bool rotate = order == PlaneLocalOrder::RotateBins;
    const AxisPitch outer_bins{w2, w2, plane_20, true};
    return {{{n2, plane_01, {volume_inner_axis(in, n0, n1), rows}},
             {n1, plane_20, {columns, rotate ? middle_columns : columns}},
             {n0, plane_12, {rotate ? outer_bins : outer_columns, volume_outer_axis(out, n1, w2)}}}};
  }
  if (order == PlaneLocalOrder::CompactOuterFirst) {
    // Keep the adjacent frequency bins together through both inverse
    // complex passes, so the last pass reads normal contiguous spectra.
    // (n0,n1,w2) -> (n1,n0,w2) -> (n0,n1,w2) -> (n0,n1,n2).
    const AxisPitch outer_bins{w2, w2, plane_20, true};
    const AxisPitch middle_bins{w2, w2, plane_12, true};
    const AxisPitch inner_rows{plane_01, w2, vol, false};
    return {{{n0, plane_12, {volume_outer_axis(in, n1, w2), outer_bins}},
             {n1, plane_20, {middle_columns, middle_bins}},
             {n2, plane_01, {inner_rows, volume_inner_axis(out, n0, n1)}}}};
  }
  if (order == PlaneLocalOrder::OuterFirst) {
    // (n0,n1,w2) -> (n1,w2,n0) -> (n0,w2,n1) -> (n0,n1,n2).
    const AxisPitch middle_rows{plane_20, plane_12, vol, false, n0, n1};
    const AxisPitch inner_columns{plane_01, n1, vol, true, n1, plane_12};
    return {{{n0, plane_12, {volume_outer_axis(in, n1, w2), outer_rows}},
             {n1, plane_20, {middle_columns, middle_rows}},
             {n2, plane_01, {inner_columns, volume_inner_axis(out, n0, n1)}}}};
  }
  if (order == PlaneLocalOrder::MiddleFirst) {
    // Preserve adjacent frequency bins when reading the original spectrum.
    // (n0,n1,w2) -> (n1,n0,w2) -> (n0,n1,w2) -> (n0,n1,n2).
    // Dense volumes can address each frequency group as a separate plane.
    // Packs can cross the plane boundary because each line maps independently.
    const auto middle_input = in.batch_pitch == n0 * in.slice_pitch
        ? AxisPitch{w2, in.row_pitch, in.slice_pitch, true}
        : AxisPitch{plane_20, in.row_pitch, in.batch_pitch, true, w2, in.slice_pitch};
    const AxisPitch outer_input{w2, w2, plane_20, true};
    const AxisPitch inner_rows{plane_01, w2, vol, false};
    return {{{n1, plane_20, {middle_input, middle_columns}},
             {n0, plane_12, {outer_input, outer_columns}},
             {n2, plane_01, {inner_rows, volume_inner_axis(out, n0, n1)}}}};
  }
  // (n0,n1,n2) -> (n0,w2,n1) -> (n1,w2,n0) -> (n0,n1,w2).
  const auto first_pitch = via_output ? out.batch_pitch : vol;
  const AxisPitch inner_columns{plane_01, n1, first_pitch, true, n1, plane_12};
  const AxisPitch middle_rows{plane_20, plane_12, first_pitch, false, n0, n1};
  return {{{n2, plane_01, {volume_inner_axis(in, n0, n1), inner_columns}},
           {n1, plane_20, {middle_rows, middle_columns}},
           {n0, plane_12, {outer_rows, volume_outer_axis(out, n1, w2)}}}};
}

}  // namespace flagfft::v2
