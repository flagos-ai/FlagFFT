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

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flagfft::v2 {

// The launchers have fixed stack slots. Check the complete mapping once,
// before binding any device pointers. Byte counts include all sub-tables.
struct StageABI {
  bool active = false;
  bool inverse_table = false;
  std::array<std::size_t, 4> bytes{};

  // Table sizes follow pointer order after the input and output buffers.
  void check_buffers(std::size_t roots, std::size_t phase_or_chirp,
                     std::size_t third = 0, std::size_t fourth = 0) const {
    if (!active || bytes != std::array{roots, phase_or_chirp, third, fourth})
      throw std::logic_error("FFT stage ABI table allocation mismatch");
  }

  bool operator==(const StageABI &) const = default;
};

inline StageABI validate_stage_abi(const nlohmann::json &meta, const nlohmann::json &spec) {
  using json = nlohmann::json;
  const auto kind = spec.value("kind", "");
  const auto layout = spec.value("io_layout", "");
  const bool middle = spec.value("bluestein_middle", false);
  if (middle && (kind != "leaf_c2c" || layout != "fourstep_row"))
    throw std::logic_error("FFT stage ABI mismatch at Bluestein middle layout");
  const bool leaf = kind == "prime_leaf";
  const bool prime = leaf || kind == "bluestein_prepare_row" || kind == "bluestein_pointwise_col" ||
                     kind == "bluestein_finish_row";
  const bool row = layout == "fourstep_row" || layout == "fourstep_real_row" ||
                   layout == "fourstep_hermitian_row";
  const bool segment = layout == "fourstep_col_prepare" || layout == "fourstep_col_finish";
  if (!prime && !(kind == "leaf_c2c" && (row || segment || layout == "fourstep_col" ||
      layout == "fourstep_c2r_col" || layout == "fourstep_r2c_col"))) return {};

  const auto &abi = meta.at("stage_abi");
  const auto &cfg = meta.at("config");
  const auto dtype = spec.value("dtype", "complex64");
  const auto length = spec.at("length").get<int64_t>();
  const auto n1 = spec.at(leaf ? "conv_length" : "n1").get<int64_t>();
  const auto n2 = leaf ? int64_t{1} : spec.at("n2").get<int64_t>();
  const auto check = [&](bool ok, const std::string &why) {
    if (!ok) throw std::logic_error("FFT stage ABI mismatch in " + (prime ? kind : layout) + " at " + why);
  };
  check(abi.at("version") == 1 && abi.at("stage") == (prime ? kind : layout) &&
        abi.at("direction") == spec.value("direction", "forward") && abi.at("dtype") == dtype &&
        abi.at("length") == length && abi.at("n1") == n1 && abi.at("n2") == n2 &&
        n1 > 0 && n2 > 0 && (prime ? spec.at("conv_length") == n1 * n2 : cfg.at("io_layout") == layout),
        "geometry");

  StageABI result;
  result.active = true;
  const bool roots = meta.at("requires_root_table").get<bool>();
  const auto &slots = abi.at("slots");
  auto names = json::array();
  std::string signature;
  using Parts = std::vector<std::pair<std::string, int64_t>>;
  const std::string pointer = dtype == "complex64" ? "*fp32" : "*fp64";
  auto slot = [&](const std::string &name, const std::string &type, Parts parts = {}, int index = 0) {
    const auto &param = slots.at(names.size());
    const auto actual = param.at("type").get<std::string>();
    check(param.at("name") == name && (actual == type || (type == pointer && actual == type + ":16")), name);
    if (!signature.empty()) signature += ',';
    signature += actual;
    names.push_back(name);
    int64_t offset = 0;
    auto expected = json::array();
    for (const auto &[role, count] : parts) {
      check(count >= 0, role);
      expected.push_back({{"role", role}, {"offset", offset}, {"count", count}});
      offset += count;
    }
    check(param.at("segments") == expected, name + " segments");
    if (!parts.empty()) result.bytes.at(index) = offset * (dtype == "complex64" ? 8 : 16);
  };

  slot("in_ptr", pointer);
  slot("out_ptr", pointer);
  if (prime) {
    check(roots && abi.at("recovery") == "none", "convolution roots");
    slot("roots_ptr", pointer, {{"convolution_roots", kind == "bluestein_pointwise_col" ? n2 : n1}});
    slot("chirp_ptr", pointer, {{"chirp", length}}, 1);
    slot("b_ptr", pointer, {{"normalized_spectrum_k1_major", n1 * n2}}, 2);
    slot("tw_ptr", pointer, {{"cross_phase", leaf ? 0 : n1 * n2}}, 3);
  } else {
    const bool inverse = spec.value("fused_packed_inverse_row", false);
    const bool forward = spec.value("fused_packed_forward_col", false);
    if (middle) {
      check(!inverse && !forward && roots && length == n1 && abi.at("direction") == "inverse" &&
            spec.value("vector_structured_axis", false) && spec.value("vector_expanded_roots", false) &&
            cfg.at("algorithm") == "vector_radix4" && cfg.at("twiddle_mode") == "table" &&
            cfg.at("fourstep_twiddle") == "table" && !spec.value("completion_signal", false) &&
            meta.at("vector_expanded_roots").get<bool>() && meta.at("vector_root_axes") == json::array({n1}),
            "Bluestein middle");
    }
    const auto &recovery = abi.at("recovery");
    result.inverse_table = inverse && recovery == "table";
    check(inverse ? (result.inverse_table ? roots : recovery == "inline")
                  : recovery == (forward ? "table" : "none"), "recovery");
    int64_t vector_roots = 0;
    if (roots) {
      if (result.inverse_table) {
        slot("roots_ptr", pointer, {{"fft_roots", n1}, {"inverse_row", n1}, {"inverse_column", n2}});
      } else if (meta.contains("vector_root_axes")) {
        int64_t count = meta.value("vector_root_prefix", int64_t{0});
        const bool ct = cfg.at("algorithm") == "vector_ct2d";
        if (ct) count += length;
        for (const auto &axis : meta.at("vector_root_axes")) {
          for (auto span = axis.get<int64_t>(); span >= 8; span /= 4) {
            const auto points = meta.value("vector_expanded_roots", false)
                ? length * (ct ? 1 : meta.at("batch_per_block").get<int64_t>()) : span;
            count += 3 * (points / 4);
          }
        }
        slot("roots_ptr", pointer, {{"vector_roots", count}});
        vector_roots = count;
      } else {
        slot("roots_ptr", pointer, {{"fft_roots", segment ? n2 : length}});
      }
    }
    if (forward) {
      slot("twiddle_ptr", pointer, {{"forward_row", n1}, {"forward_column", n2}}, 1);
    } else if (row && (cfg.at("fourstep_twiddle") == "table" || cfg.at("fourstep_twiddle") == "recurrence")) {
      const auto group = meta.at("fourstep_twiddle_group_size").get<int64_t>();
      const auto stride = meta.at("fourstep_twiddle_stride").get<int64_t>();
      const auto step = meta.at("fourstep_twiddle_crt_step").get<int64_t>();
      check(group >= 0 && stride >= 0 && (!stride || (group && n1 % stride == 0)), "phase grouping");
      const auto count = stride ? 1 + (step != 0) + ((n1 / stride + group - 1) / group) * stride
                                : group ? group + (n1 + group - 1) / group : n1;
      slot("twiddle_ptr", pointer, {{"cross_phase", count * n2}}, 1);
    }
    if (middle) {
      slot("reciprocal_roots_ptr", pointer, {{"reciprocal_vector_roots", vector_roots}}, 2);
      slot("spectrum_ptr", pointer, {{"bluestein_spectrum", n1 * n2}}, 3);
    }
  }
  slot("nbatch", "i32");
  slot("in_dist", "i64");
  slot("out_dist", "i64");
  if (spec.value("completion_signal", false)) slot("completion_ptr", "*u64");
  check(names.size() == slots.size() && names == meta.at("arg_names") && signature == meta.at("signature").get<std::string>(),
        "ordered parameters");
  return result;
}

}  // namespace flagfft::v2
