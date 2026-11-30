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

#include "flagfft/core.hpp"

#include <charconv>
#include <cstdlib>
#include <sstream>

namespace flagfft {

Factorization PlanBuilder::factorize_supported_radices(int64_t n) {
  if (n <= 0) {
    throw std::runtime_error("FFT length must be positive");
  }
  Factorization result;
  int64_t rem = n;
  while (rem > 1) {
    bool found = false;
    for (int64_t radix : kSupportedRadices) {
      if (rem % radix == 0) {
        result.factors.push_back(radix);
        rem /= radix;
        found = true;
        break;
      }
    }
    if (!found) {
      break;
    }
  }
  result.remainder = rem;
  return result;
}

std::vector<std::vector<int64_t>> PlanBuilder::enumerate_supported_factorizations(int64_t n) {
  auto it = factorization_cache_.find(n);
  if (it != factorization_cache_.end()) {
    return it->second;
  }

  std::vector<std::vector<int64_t>> result;
  for (int64_t radix : kSupportedRadices) {
    if (n % radix != 0) {
      continue;
    }
    if (n == radix) {
      result.push_back({radix});
      continue;
    }
    for (auto tail : enumerate_supported_factorizations(n / radix)) {
      std::vector<int64_t> factors = {radix};
      factors.insert(factors.end(), tail.begin(), tail.end());
      result.push_back(std::move(factors));
    }
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  factorization_cache_[n] = result;
  return result;
}

std::vector<int64_t> PlanBuilder::factorize_or_raise(int64_t n) {
  Factorization factorization = factorize_supported_radices(n);
  if (factorization.remainder != 1) {
    std::ostringstream message;
    message << "length " << n << " is not fully factorable by supported radices, "
            << "remainder=" << factorization.remainder;
    throw std::runtime_error(message.str());
  }
  if (factorization.factors.empty()) {
    throw std::runtime_error("at least one radix stage is required");
  }
  return factorization.factors;
}

int64_t PlanBuilder::choose_lanes(int64_t n, const std::vector<int64_t> &factors) {
  int64_t gcd_all = n / factors.front();
  for (std::size_t i = 1; i < factors.size(); ++i) {
    gcd_all = std::gcd(gcd_all, n / factors[i]);
  }
  const bool ix_wide_4096 = request_context_.has_value() && request_context_->device_type == "ix" &&
                            request_context_->batch == 1 && request_context_->input_dtype == "complex64" &&
                            request_context_->output_dtype == "complex64" && n == 4096;
  const char *cuda_wide = std::getenv("FLAGFFT_CUDA_WIDE_LEAF");
  const bool cuda_wide_leaf = request_context_.has_value() && request_context_->device_type == "cuda" &&
                              request_context_->device_arch == "sm_80" &&
                              request_context_->input_dtype == "complex64" && (n == 4096 || n == 8192) &&
                              cuda_wide && std::string(cuda_wide) == "1";
  int64_t upper = std::min(gcd_all, (ix_wide_4096 || cuda_wide_leaf) ? int64_t {256} : kMaxLanes);
  for (int64_t candidate = upper; candidate > 0; --candidate) {
    if (gcd_all % candidate == 0) {
      return candidate;
    }
  }
  return 1;
}

std::vector<int64_t> PlanBuilder::score_leaf_factorization(int64_t n, const std::vector<int64_t> &factors) {
  int64_t lanes = choose_lanes(n, factors);
  int64_t lane_block = lane_block_for(lanes);
  int64_t generic_stage_count = 0;
  for (int64_t radix : factors) {
    if (!contains(kSpecializedButterflyRadices, radix) &&
        !contains(kSpecializedDirectCodeletRadices, radix)) {
      ++generic_stage_count;
    }
  }
  int64_t warm_cost = static_cast<int64_t>(std::llround(estimate_leaf_warm_cost(n, factors) * 1024.0));
  std::vector<int64_t> score = {-warm_cost,
                                -static_cast<int64_t>(factors.size()),
                                lanes,
                                -lane_block,
                                -generic_stage_count};
  score.insert(score.end(), factors.begin(), factors.end());
  return score;
}

std::vector<int64_t> PlanBuilder::select_leaf_factors(int64_t n) {
  const RequestContext &context = request_context();
  if (context.hcu_fourstep_radix_cap && context.origin_rank == 1 && context.requested_n >= 65536 &&
      (context.requested_n & (context.requested_n - 1)) == 0 && n >= 64 && n <= 4096 &&
      n < context.requested_n && (n & (n - 1)) == 0) {
    // Balance the exponent across bounded register butterflies. This fills
    // HCU's 64-lane waves without a large radix-32 per-thread live set or a
    // radix-2 tail. The root-size domain excludes prime convolution children.
    int bits = 0;
    for (int64_t remaining = n; remaining > 1; remaining >>= 1) ++bits;
    const int cap_bits = context.hcu_fourstep_radix_cap == 8 ? 3 : 4;
    const int stages = (bits + cap_bits - 1) / cap_bits;
    std::vector<int64_t> factors;
    for (int stage = 0; stage < stages; ++stage) {
      factors.push_back(int64_t {1} << (bits / stages + (stage < bits % stages)));
    }
    return factors;
  }
  if (context.hcu_fourstep_radix_cap && context.origin_rank == 1 && context.requested_n >= 65536 && n >= 64 &&
      n <= 4096 && n < context.requested_n &&
      factorize_supported_radices(context.requested_n).remainder == 1) {
    const int64_t cap = context.hcu_fourstep_radix_cap;
    std::vector<int64_t> best, best_score;
    for (const auto &candidate : enumerate_supported_factorizations(n)) {
      if (!std::all_of(candidate.begin(), candidate.end(), [cap](int64_t radix) {
            if (radix <= cap) return true;
            // Irreducible supported primes cannot be split; the resource
            // bound limits composite butterflies such as 25, 27 and 28.
            for (int64_t divisor = 2; divisor <= radix / divisor; ++divisor)
              if (radix % divisor == 0) return false;
            return true;
          }))
        continue;
      auto score = score_leaf_factorization(n, candidate);
      if (best.empty() || score > best_score) {
        best = candidate;
        best_score = std::move(score);
      }
    }
    if (!best.empty()) return best;
  }
  const char *cuda_wide = std::getenv("FLAGFFT_CUDA_WIDE_LEAF");
  if (context.device_type == "cuda" && context.device_arch == "sm_80" && context.input_dtype == "complex64" &&
      cuda_wide && std::string(cuda_wide) == "1") {
    if (n == 4096) return {16, 16, 16};
    if (n == 8192) return {16, 16, 32};
  }
  if (context.device_type == "ix" && context.device_arch == "71" && context.input_dtype == "complex64" &&
      context.output_dtype == "complex64") {
    if (const char *value = std::getenv("FLAGFFT_IX_LEAF_FACTORS")) {
      const std::string text(value);
      const auto fail = []() -> void {
        throw std::runtime_error(
            "FLAGFFT_IX_LEAF_FACTORS requires <length>:<supported radices separated by x>");
      };
      const auto parse = [&](const std::string &token) {
        int64_t parsed = 0;
        const auto result = std::from_chars(token.data(), token.data() + token.size(), parsed);
        if (result.ec != std::errc {} || result.ptr != token.data() + token.size()) fail();
        return parsed;
      };
      const auto colon = text.find(':');
      if (colon == std::string::npos || text.find(':', colon + 1) != std::string::npos) fail();
      const int64_t length = parse(text.substr(0, colon));
      if (length < 2 || length > 4096) fail();
      std::vector<int64_t> factors;
      int64_t product = 1;
      std::size_t start = colon + 1;
      while (start <= text.size()) {
        auto end = text.find('x', start);
        if (end == std::string::npos) end = text.size();
        const auto radix = parse(text.substr(start, end - start));
        if (!contains(kSupportedRadices, radix) || product > length / radix) fail();
        product *= radix;
        factors.push_back(radix);
        if (end == text.size()) break;
        start = end + 1;
      }
      if (product != length) fail();
      if (length == n) return factors;
    }
  }
  if (context.device_type == "ix" && context.device_arch == "71" && context.input_dtype == "complex64" &&
      context.output_dtype == "complex64" && n >= 64 && n <= 4096 && (n & (n - 1)) == 0) {
    const char *small_radix = std::getenv("FLAGFFT_IX_RADIX8");
    if (small_radix && std::string(small_radix) != "0" && std::string(small_radix) != "1") {
      throw std::runtime_error("FLAGFFT_IX_RADIX8 must be 0 or 1");
    }
    if (small_radix && std::string(small_radix) == "1") {
      // Smaller register butterflies give each FFT more cooperating lanes.
      // Keep a radix-2/4 tail rather than putting a large codelet in one lane.
      std::vector<int64_t> factors;
      int64_t remaining = n;
      while (remaining >= 8) {
        factors.push_back(8);
        remaining /= 8;
      }
      if (remaining > 1) factors.push_back(remaining);
      return factors;
    }
  }
  if (context.device_type == "ix" && context.device_arch == "71" && context.input_dtype == "complex64" &&
      context.output_dtype == "complex64" && context.ix_fourstep_preset == 11 && n == 1024 &&
      context.requested_n == n) {
    return {16, 8, 8};
  }
  if (context.device_type == "hcu" && context.origin_rank == 3 && n == 256) {
    const char *override_value = performance_env("FLAGFFT_HCU_3D_256_FACTORS");
    if (override_value != nullptr) {
      const std::string choice(override_value);
      if (choice == "auto" || choice == "16,16") return {16, 16};
      if (choice == "8,8,4") return {8, 8, 4};
      if (choice == "4,8,8") return {4, 8, 8};
      if (choice == "8,4,8") return {8, 4, 8};
      if (choice == "4,16,4") return {4, 16, 4};
      if (choice == "4,4,4,4") return {4, 4, 4, 4};
      throw std::runtime_error(
          "FLAGFFT_HCU_3D_256_FACTORS must be auto, 16,16, 8,8,4, 4,8,8, 8,4,8, 4,16,4 or 4,4,4,4");
    }
  }
  if (context.device_type == "hcu" && context.origin_rank == 3 && n == 128) {
    if (const char *override_value = performance_env("FLAGFFT_HCU_3D_128_FACTORS")) {
      const std::string choice(override_value);
      if (choice == "4,4,8") return {4, 4, 8};
      if (choice == "4,8,4") return {4, 8, 4};
      if (choice == "8,8,2") return {8, 8, 2};
      if (choice == "16,8") return {16, 8};
      if (choice == "8,16") return {8, 16};
      if (choice != "auto") {
        throw std::runtime_error(
            "FLAGFFT_HCU_3D_128_FACTORS must be auto, 4,4,8, 4,8,4, 8,8,2, 16,8 or 8,16");
      }
    }
  }
  if (context.device_type == "hcu" && context.origin_rank == 3 && n == 2048) {
    const bool c2r_fp64 =
        (context.origin_real_transform_kind == "c2r" || context.origin_real_transform_kind == "z2d") &&
        context.input_dtype == "complex128" && context.requested_n == n;
    const bool r2c_fp64 =
        (context.origin_real_transform_kind == "r2c" || context.origin_real_transform_kind == "d2z") &&
        context.input_dtype == "complex128" && context.requested_n == n;
    const char *c2r_fp64_override =
        c2r_fp64 ? performance_env("FLAGFFT_HCU_3D_C2R_FP64_2048_FACTORS") : nullptr;
    const char *r2c_fp64_override =
        r2c_fp64 ? performance_env("FLAGFFT_HCU_3D_R2C_FP64_2048_FACTORS") : nullptr;
    const char *fp64_override = r2c_fp64_override != nullptr ? r2c_fp64_override : c2r_fp64_override;
    const char *override_value =
        fp64_override != nullptr ? fp64_override : performance_env("FLAGFFT_HCU_3D_2048_FACTORS");
    if (c2r_fp64_override != nullptr && std::string(c2r_fp64_override) != "auto" &&
        std::string(c2r_fp64_override) != "16,16,8" && std::string(c2r_fp64_override) != "8,16,16" &&
        std::string(c2r_fp64_override) != "16,8,16") {
      throw std::runtime_error(
          "FLAGFFT_HCU_3D_C2R_FP64_2048_FACTORS must be auto, 16,16,8, 8,16,16 or 16,8,16");
    }
    if (r2c_fp64_override != nullptr && std::string(r2c_fp64_override) != "auto" &&
        std::string(r2c_fp64_override) != "16,16,8" && std::string(r2c_fp64_override) != "8,16,16" &&
        std::string(r2c_fp64_override) != "16,8,16") {
      throw std::runtime_error(
          "FLAGFFT_HCU_3D_R2C_FP64_2048_FACTORS must be auto, 16,16,8, 8,16,16 or 16,8,16");
    }
    // Restrict the measured FP64 real-transform order to a direct 2048-point
    // axis. A global override also changes Bluestein's internal 2048 FFT for
    // n=997, where this factor order fails accuracy checks. An explicit "auto"
    // override retains the planner's previous choice.
    const std::string choice =
        override_value == nullptr ? ((c2r_fp64 || r2c_fp64) ? "8,16,16" : "auto") : override_value;
    if (choice == "8,16,16") return {8, 16, 16};
    if (choice == "16,8,16") return {16, 8, 16};
    if (choice == "auto" && (context.real_transform_kind == "r2c" || context.real_transform_kind == "c2r")) {
      // This order improves the measured HCU long-axis single real paths and
      // does not perturb C2C's default order.
      return {8, 16, 16};
    }
    if (choice != "auto" && choice != "16,16,8") {
      throw std::runtime_error("FLAGFFT_HCU_3D_2048_FACTORS must be auto, 16,16,8, 8,16,16 or 16,8,16");
    }
  }
  if (context.maca_3d_c2c32_single_cube && n == 32) {
    const char *more_lanes = std::getenv("FLAGFFT_MACA_3D_C2C32_MORE_LANES");
    if (more_lanes != nullptr && std::string(more_lanes) == "0") {
      return {32};
    }
    if (more_lanes != nullptr && std::string(more_lanes) != "1") {
      throw std::runtime_error("FLAGFFT_MACA_3D_C2C32_MORE_LANES must be 0 or 1");
    }
    // 1D MACA batch-1 tests found that more short radix stages can raise lane
    // participation. Enable the measured 3D single-cube variant narrowly.
    return {4, 4, 2};
  }
  if (context.device_type == "maca" && context.origin_rank == 3) {
    // This order retains the 128 collaboration lanes and 4-warps block while
    // slightly improving the direct C550 2048-point 3D axis. Keep it off the
    // Bluestein convolution used by the 997-point transform.
    if (context.device_arch == "102" && n == 2048 && context.requested_n == n) {
      return {16, 8, 16};
    }
  }
  // Use two short codelets for 32^3 axes instead of five radix-two stages.
  if ((context.device_type == "musa" || context.device_type == "hcu") && context.origin_rank == 3 &&
      n == 32) {
    return {4, 8};
  }
  const char *ix_3d_32_factors = std::getenv("FLAGFFT_IX_3D_32_FACTORS");
  if (context.device_type == "ix" && context.device_arch == "71" && context.origin_rank == 3 &&
      context.input_dtype == "complex64" && n == 32 &&
      (ix_3d_32_factors == nullptr || std::string(ix_3d_32_factors) == "1")) {
    return {4, 8};
  }
  if (context.device_type == "ix" && context.device_arch == "71" && context.origin_rank == 3 &&
      context.input_dtype == "complex64") {
    if (n == 64) {
      const char *value = std::getenv("FLAGFFT_IX_3D_64_FACTORS");
      if (value != nullptr && std::string(value) == "8x8") return {8, 8};
    }
    if (n == 128) {
      const char *value = std::getenv("FLAGFFT_IX_3D_128_FACTORS");
      if (value != nullptr && std::string(value) == "8x16") return {8, 16};
      if (value == nullptr || std::string(value) == "16x8") return {16, 8};
    }
    if (n == 256) {
      const char *value = std::getenv("FLAGFFT_IX_3D_256_FACTORS");
      if (value != nullptr && std::string(value) == "8x8x4") return {8, 8, 4};
      if (value != nullptr && std::string(value) == "4x4x4x4") return {4, 4, 4, 4};
    }
    if (n == 2048) {
      const char *value = std::getenv("FLAGFFT_IX_3D_2048_FACTORS");
      if (value != nullptr && std::string(value) == "16x8x16") return {16, 8, 16};
    }
  }
  const bool ix_fp32_real_batch =
      context.device_type == "ix" && context.device_arch == "71" && context.origin_rank <= 1 &&
      context.requested_n == n && context.batch == 64 && context.input_dtype == "complex64" &&
      context.output_dtype == "complex64" &&
      (context.real_transform_kind == "r2c" || context.real_transform_kind == "c2r");
  if (ix_fp32_real_batch && n == 1024) return {8, 4, 8, 4};
  if (ix_fp32_real_batch && n == 2048) return {16, 8, 16};
  if (context.ix_ct_batch && context.requested_n == n && n == 2048 && context.real_transform_kind.empty()) {
    // At batch 64, moving the radix-8 stage to the middle lowers both C2C
    // directions by about 14% on BI-V150 with the portable exchange.
    return {16, 8, 16};
  }
  if (context.ix_short_single && n == 1024) return {16, 8, 8};
  if (context.ix_ct_batch && context.requested_n == n && n == 1024) {
    // Four radix-8/4 stages use more lanes and avoid the slow two radix-32
    // batch leaf on V150. The code generator separately selects tensor exchange.
    return {8, 8, 4, 4};
  }
  if (context.device_type == "hcu" && (context.origin_rank <= 1 || context.origin_rank == 3) &&
      context.requested_n == n && n == 16) {
    if (context.origin_rank == 3) {
      if (const char *override_value = performance_env("FLAGFFT_HCU_3D_16_FACTORS")) {
        const std::string choice(override_value);
        if (choice == "4,4") return {4, 4};
        if (choice == "2,2,2,2") return {2, 2, 2, 2};
        if (choice == "4,2,2") return {4, 2, 2};
        if (choice == "2,2,4") return {2, 2, 4};
        if (choice == "2,8") return {2, 8};
        if (choice == "8,2") return {8, 2};
        if (choice != "16") {
          throw std::runtime_error(
              "FLAGFFT_HCU_3D_16_FACTORS must be 16, 4,4, 2,2,2,2, 4,2,2, 2,2,4, 2,8 or 8,2");
        }
      } else if (context.batch >= 10000) {
        // Long-axis 3D plans run enough short outer FFTs to amortize the
        // extra exchange; small 16^3 cubes keep the direct codelet.
        return {4, 4};
      }
    }
    // The direct radix-16 codelet avoids a shared-memory round trip.
    return {16};
  }
  if (context.device_type == "hcu" && context.origin_rank <= 1 && context.requested_n == n && n == 1024 &&
      context.batch == 64) {
    // Two radix-32 stages underuse BW1000's 64-lane wavefront for batch=64.
    return {16, 8, 8};
  }
  if (context.device_type == "ix" && context.device_arch == "71" && context.input_dtype == "complex64" &&
      context.output_dtype == "complex64" && n >= 64 && n <= 4096 && (n & (n - 1)) == 0) {
    const char *setting = std::getenv("FLAGFFT_IX_BALANCED_RADICES");
    if (setting && std::string(setting) != "0" && std::string(setting) != "1") {
      throw std::runtime_error("FLAGFFT_IX_BALANCED_RADICES must be 0 or 1");
    }
    if (setting ? std::string(setting) == "1"
                : (context.ix_fourstep_preset > 0 && context.ix_fourstep_preset < 9)) {
      // Screen smaller codelets without a radix-2 tail that greatly widens
      // cooperative stages. Existing explicitly qualified policies above
      // retain precedence; the ordinary cost model orders the remaining
      // radix-8/16 factorizations across leaf lengths and axis roles.
      std::vector<int64_t> best;
      std::vector<int64_t> best_score;
      for (const auto &candidate : enumerate_supported_factorizations(n)) {
        if (!std::all_of(candidate.begin(), candidate.end(), [](int64_t radix) {
              return radix == 8 || radix == 16;
            }))
          continue;
        auto score = score_leaf_factorization(n, candidate);
        if (best.empty() || score > best_score) {
          best = candidate;
          best_score = std::move(score);
        }
      }
      if (!best.empty()) return best;
    }
  }
  auto it = best_leaf_factors_cache_.find(n);
  if (it != best_leaf_factors_cache_.end()) {
    return it->second;
  }

  if (context.device_type == "maca" && contains(kSupportedRadices, n)) {
    // Codegen already emits one natural-order codelet for these lengths.
    best_leaf_factors_cache_[n] = {n};
    return best_leaf_factors_cache_[n];
  }
  // Batch-1 small leaves can be latency-bound with only 1-2 warps. Use
  // extra radix-4/8 stages to raise lane counts while keeping one shared-memory
  // leaf; apply as a generic heuristic first and validate per API/backend.
  if (context.device_type != "maca" && context.batch == 1 && parallel_leaf_heuristic_enabled_) {
    // More radix-4/8 stages raise lane counts to 64-128 while keeping the FFT
    // in one shared-memory leaf, which is faster than the fewest-stage choice.
    if (n == 256) {
      best_leaf_factors_cache_[n] = {4, 4, 4, 4};
      return best_leaf_factors_cache_[n];
    }
    if (n == 1024) {
      best_leaf_factors_cache_[n] = {8, 8, 4, 4};
      return best_leaf_factors_cache_[n];
    }
  }

  std::vector<std::vector<int64_t>> candidates = enumerate_supported_factorizations(n);
  std::vector<int64_t> best;
  if (candidates.empty()) {
    best = factorize_or_raise(n);
  } else {
    best = candidates.front();
    auto best_score = score_leaf_factorization(n, best);
    for (const auto &candidate : candidates) {
      auto score = score_leaf_factorization(n, candidate);
      if (score > best_score) {
        best = candidate;
        best_score = std::move(score);
      }
    }
  }
  best_leaf_factors_cache_[n] = best;
  return best;
}

int64_t PlanBuilder::choose_num_warps(int64_t lanes) {
  const bool is_maca = request_context_.has_value() && request_context_->device_type == "maca";
  const int64_t warp_size = is_maca ? 64 : 32;
  int64_t warps = std::max<int64_t>(1, ceil_div(lane_block_for(lanes), warp_size));
  int64_t choice = is_maca ? 2 : 1;
  while (choice < warps) {
    choice *= 2;
  }
  return std::min<int64_t>(choice, 8);
}

std::optional<int64_t> PlanBuilder::leaf_smem_elements(int64_t n,
                                                       const std::vector<int64_t> &factors,
                                                       const std::string &input_dtype) {
  if (input_dtype != "complex64" && input_dtype != "float32" && input_dtype != "complex128" &&
      input_dtype != "float64") {
    return std::nullopt;
  }
  if (factors.size() <= 1) {
    return 0;
  }
  return ceil_power_of_two(n);
}

std::optional<int64_t> PlanBuilder::leaf_smem_bytes(int64_t n,
                                                    const std::vector<int64_t> &factors,
                                                    const std::string &input_dtype) {
  auto elements = leaf_smem_elements(n, factors, input_dtype);
  if (!elements.has_value()) {
    return std::nullopt;
  }
  int64_t element_bytes = (input_dtype == "complex128" || input_dtype == "float64") ? 8 : 4;
  return 4 * *elements * element_bytes;
}

bool PlanBuilder::should_use_leaf(int64_t n, const std::vector<int64_t> &factors) {
  const RequestContext &context = request_context();
  auto smem_bytes = leaf_smem_bytes(n, factors, context.input_dtype);
  const char *cuda_wide = std::getenv("FLAGFFT_CUDA_WIDE_LEAF");
  const bool cuda_large_leaf = context.device_type == "cuda" && context.device_arch == "sm_80" &&
                               context.input_dtype == "complex64" && n == 8192 && cuda_wide &&
                               std::string(cuda_wide) == "1";
  return (n <= kLeafMaxN || cuda_large_leaf) && smem_bytes.has_value() &&
         *smem_bytes <= context.max_dynamic_smem_bytes;
}

PlanNodePtr PlanBuilder::make_leaf_plan(int64_t n, const std::vector<int64_t> &factors, int64_t rem) {
  const RequestContext &context = request_context();
  auto smem_elements = leaf_smem_elements(n, factors, context.input_dtype);
  if (!smem_elements.has_value()) {
    throw std::runtime_error(
        "ct_leaf shared-memory planner currently supports only float32/complex64 and float64/complex128 "
        "inputs");
  }
  int64_t lanes = choose_lanes(n, factors);
  if (context.device_type == "ix" && context.device_arch == "71" && context.input_dtype == "complex64" &&
      n >= 64 && n <= 4096 && std::getenv("FLAGFFT_IX_RADIX8") &&
      std::string(std::getenv("FLAGFFT_IX_RADIX8")) == "1" && !factors.empty() &&
      std::all_of(factors.begin(), factors.end(), [](int64_t r) { return r == 2 || r == 4 || r == 8; })) {
    lanes = n / *std::max_element(factors.begin(), factors.end());
  }
  int64_t execution_lanes = lanes;
  if (context.device_type == "maca") {
    for (int64_t radix : factors) {
      execution_lanes = std::max(execution_lanes, n / radix);
    }
  }
  std::vector<int64_t> generic_radices;
  for (int64_t radix : factors) {
    if (!contains(kSpecializedButterflyRadices, radix) &&
        !contains(kSpecializedDirectCodeletRadices, radix) &&
        std::find(generic_radices.begin(), generic_radices.end(), radix) == generic_radices.end()) {
      generic_radices.push_back(radix);
    }
  }
  std::sort(generic_radices.begin(), generic_radices.end());
  return std::make_shared<LeafPlanNode>(n,
                                        factors,
                                        rem,
                                        lanes,
                                        choose_num_warps(execution_lanes),
                                        generic_radices,
                                        *smem_elements);
}

}  // namespace flagfft
