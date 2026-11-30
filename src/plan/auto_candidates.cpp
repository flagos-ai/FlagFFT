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

#include "rader_utils.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>

namespace flagfft {
namespace {

  constexpr int64_t kBluesteinConvolutionSearchWindow = 4096;
  // vkFFT fixMaxRaderPrimeFFT: primes beyond this use Bluestein, not Rader.
  constexpr int64_t kMaxRaderPrime = 16384;
  // vkFFT fixMaxRadixBluestein=2 (CUDA default): pad Bluestein convolution to a
  // power of two for fp32 while the padded length stays at or below 1M.
  constexpr int64_t kBluesteinPow2ConvMaxLength = 1048576;
  constexpr int64_t kThreadLocalCrossRadix = 32;
  constexpr int64_t kThreadLocalColLength = 1024;
  const std::vector<int64_t> kThreadLocalRegisterRadices = {18, 20, 24, 25, 27, 28, 30, 32};

}  // namespace

std::vector<int64_t> PlanBuilder::enumerate_divisors(int64_t n) {
  auto it = divisor_cache_.find(n);
  if (it != divisor_cache_.end()) {
    return it->second;
  }
  std::vector<int64_t> divisors;
  int64_t root = static_cast<int64_t>(std::sqrt(static_cast<double>(n)));
  for (int64_t divisor = 1; divisor <= root; ++divisor) {
    if (n % divisor != 0) {
      continue;
    }
    divisors.push_back(divisor);
    int64_t mate = n / divisor;
    if (mate != divisor) {
      divisors.push_back(mate);
    }
  }
  std::sort(divisors.begin(), divisors.end());
  divisor_cache_[n] = divisors;
  return divisors;
}

int64_t PlanBuilder::next_supported_convolution_length(int64_t minimum) {
  if (minimum <= 1) {
    return 1;
  }
  int64_t power = ceil_power_of_two(minimum);
  const RequestContext &context = request_context();
  // Keep NPU convolution children on the validated small-radix path, including
  // lengths above the GPU-specific power-of-two preference threshold.
  if (context.device_type == "npu") {
    const char *smooth_setting = performance_env("FLAGFFT_NPU_2D_BLUESTEIN_SMOOTH_CONV");
    if (smooth_setting != nullptr && std::string(smooth_setting) != "0" &&
        std::string(smooth_setting) != "1" && std::string(smooth_setting) != "auto") {
      throw std::runtime_error("FLAGFFT_NPU_2D_BLUESTEIN_SMOOTH_CONV must be 0, 1 or auto");
    }
    if (context.origin_rank == 2 && smooth_setting != nullptr && std::string(smooth_setting) != "0") {
      // Bluestein only needs a convolution length >= 2*n-1. A power-of-two
      // length is safe, but can add substantial work for long transforms.
      // Generate lengths with small prime factors and choose among them using
      // the same FFT cost model used by the non-NPU convolution planner. The
      // restriction to 2/3/5/7 keeps CANN away from the large codelets that
      // are not yet qualified on this backend.
      std::vector<int64_t> candidates {1};
      for (int64_t prime : {2, 3, 5, 7}) {
        const std::vector<int64_t> previous = candidates;
        for (int64_t base : previous) {
          int64_t candidate = base;
          while (candidate <= power / prime) {
            candidate *= prime;
            candidates.push_back(candidate);
          }
        }
      }

      int64_t best = power;
      double best_cost = 3.0 * cost_for(power) + static_cast<double>(power);
      for (int64_t candidate : candidates) {
        if (candidate < minimum || candidate >= best) continue;
        const Factorization factorization = factorize_supported_radices(candidate);
        if (factorization.remainder != 1 || factorization.factors.empty()) continue;
        const double candidate_cost = 3.0 * cost_for(candidate) + static_cast<double>(candidate);
        if (candidate_cost < best_cost || (candidate_cost == best_cost && candidate < best)) {
          best = candidate;
          best_cost = candidate_cost;
        }
      }
      return best;
    }
    return power;
  }
  const bool is_fp32 = context.input_dtype == "complex64" || context.input_dtype == "float32";
  if (is_fp32 && power <= kBluesteinPow2ConvMaxLength) {
    // fp32 four-step kernels are measurably faster for power-of-two convolution
    // lengths; this mirrors vkFFT's CUDA default padding to a 2-smooth sequence.
    return power;
  }
  std::vector<int64_t> candidates;
  auto add_supported_candidate = [&](int64_t candidate) {
    if (std::find(candidates.begin(), candidates.end(), candidate) != candidates.end()) {
      return;
    }
    Factorization factorization = factorize_supported_radices(candidate);
    if (factorization.remainder == 1 && !factorization.factors.empty()) {
      candidates.push_back(candidate);
    }
  };

  int64_t local_limit = power;
  if (power - minimum > kBluesteinConvolutionSearchWindow) {
    local_limit = minimum + kBluesteinConvolutionSearchWindow;
  }
  for (int64_t candidate = minimum; candidate <= local_limit; ++candidate) {
    add_supported_candidate(candidate);
  }
  add_supported_candidate(power);

  if (candidates.empty()) {
    return power;
  }

  int64_t best = candidates.front();
  double best_cost = 3.0 * cost_for(best) + static_cast<double>(best);
  for (int64_t candidate : candidates) {
    double candidate_cost = 3.0 * cost_for(candidate) + static_cast<double>(candidate);
    if (candidate_cost < best_cost || (candidate_cost == best_cost && candidate < best)) {
      best = candidate;
      best_cost = candidate_cost;
    }
  }
  return best;
}

PlanNodePtr PlanBuilder::build_convolution_fft(int64_t length) {
  const auto &context = request_context();
  const bool wide = context.input_dtype == "complex128" || context.input_dtype == "float64";
  const bool bounded = context.hcu_fp64_convolution_radix_cap && wide && length >= 65536 &&
                       factorize_supported_radices(length).remainder == 1;
  if (bounded || context.hcu_balance_convolution) {
    // The convolution extent and prime algorithm are already selected.
    // Bound its FFT's local butterflies in an isolated planning context;
    // do not change the public prime request or process-wide settings.
    PlanBuilder convolution_builder;
    convolution_builder.request_context_ = context;
    auto &child = *convolution_builder.request_context_;
    child.hcu_balance_convolution = false;
    if (bounded) {
      child.origin_rank = 1;
      child.requested_n = length;
      child.hcu_fourstep_radix_cap = context.hcu_fp64_convolution_radix_cap;
      child.hcu_preserve_fourstep_split = false;
    }
    child.hcu_fp64_convolution_radix_cap = 0;
    auto automatic = convolution_builder.build_auto_node(length, false);
    if (!context.hcu_balance_convolution || !std::dynamic_pointer_cast<FourStepPlanNode>(automatic))
      return automatic;
    // Avoid a tiny matrix side feeding a long, poorly cooperating mixed
    // leaf. Enumerate divisors, retaining only pairs of supported leaves,
    // and minimize their aspect ratio without changing the convolution size.
    int64_t best_n1 = 0;
    PlanNodePtr best_row, best_col;
    for (int64_t n1 : convolution_builder.enumerate_divisors(length)) {
      if (n1 <= 1 || n1 > length / n1) continue;
      auto row = convolution_builder.build_auto_node(n1, false);
      auto col = convolution_builder.build_auto_node(length / n1, false);
      if (std::dynamic_pointer_cast<LeafPlanNode>(row) && std::dynamic_pointer_cast<LeafPlanNode>(col) &&
          n1 > best_n1) {
        best_n1 = n1;
        best_row = std::move(row);
        best_col = std::move(col);
      }
    }
    if (best_n1)
      return std::make_shared<FourStepPlanNode>(length,
                                                best_n1,
                                                length / best_n1,
                                                std::move(best_row),
                                                std::move(best_col));
    return automatic;
  }
  return build_auto_node(length, false);
}

PlanNodePtr PlanBuilder::make_bluestein_plan(int64_t n) {
  int64_t conv_length = next_supported_convolution_length(2 * n - 1);
  const auto &context = request_context();
  const bool maca_c550_3d_997_fp64 =
      context.device_type == "maca" && context.device_arch == "102" && context.origin_rank == 3 && n == 997 &&
      (context.input_dtype == "complex128" || context.input_dtype == "float64");
  if (maca_c550_3d_997_fp64) {
    // C550's regular radix-2 convolution is faster than the cost model's
    // 2000-point mixed-radix choice for the rank-3 FP64 prime axis.
    conv_length = 2048;
  }
  const char *balanced_override = std::getenv("FLAGFFT_MACA_BATCH_PRIME_BALANCED");
  const char *batch_policy = std::getenv("FLAGFFT_MACA_1D_BATCH");
  const bool balanced_maca_batch =
      context.device_type == "maca" && context.device_arch == "102" && context.origin_rank <= 1 &&
      context.batch == 64 && context.input_dtype == "complex128" && n == 524287 && conv_length == 1048576 &&
      (batch_policy == nullptr || std::string(batch_policy) != "0") &&
      (balanced_override == nullptr || std::string(balanced_override) != "0");
  // The 1024x1024 FP64 convolution has a measured 4x advantage over the
  // automatic 512x2048 split at batch 64. Keep the decision at the prime root
  // so unrelated 1M FFTs retain their existing plan.
  PlanNodePtr fft_plan = balanced_maca_batch
                             ? std::make_shared<FourStepPlanNode>(conv_length,
                                                                  1024,
                                                                  1024,
                                                                  build_auto_node(1024, false),
                                                                  build_auto_node(1024, false))
                             : build_convolution_fft(conv_length);
  return std::make_shared<BluesteinPlanNode>(n, conv_length, std::move(fft_plan));
}

PlanNodePtr PlanBuilder::make_rader_plan(int64_t n) {
  int64_t root = find_primitive_root(n);
  std::vector<int64_t> idx = build_rader_index_table(n, root);
  const auto &context = request_context();
  const char *batch_policy = std::getenv("FLAGFFT_MACA_1D_BATCH");
  const char *split_override = std::getenv("FLAGFFT_MACA_BATCH_RADER_SPLIT");
  const bool tuned_split = context.device_type == "maca" && context.device_arch == "102" &&
                           context.origin_rank <= 1 && context.batch == 64 && context.requested_n == n &&
                           (context.input_dtype == "complex64" || context.input_dtype == "complex128") &&
                           (n == 8191 || n == 16381) &&
                           (batch_policy == nullptr || std::string(batch_policy) != "0") &&
                           (split_override == nullptr || std::string(split_override) != "0");
  // Balanced, factorable children avoid the slow mixed-radix column leaves.
  const int64_t n1 = n == 8191 ? 90 : 91;
  const int64_t n2 = n == 8191 ? 91 : 180;
  PlanNodePtr conv_plan = tuned_split ? std::make_shared<FourStepPlanNode>(n - 1,
                                                                           n1,
                                                                           n2,
                                                                           build_auto_node(n1, false),
                                                                           build_auto_node(n2, false))
                                      : build_convolution_fft(n - 1);
  return std::make_shared<RaderPlanNode>(n, root, std::move(idx), std::move(conv_plan));
}

std::vector<PlanCandidate> PlanBuilder::build_auto_candidates(int64_t n) {
  if (n <= 0) {
    throw std::runtime_error("FFT length must be positive");
  }
  // Reuse the radix codelets through the GM Stockham mapping on Ascend.
  // CUDA shared-memory leaf layouts are not used on this path.
  if (request_context().device_type == "npu") {
    const RequestContext &context = request_context();
    // For short axes and moderate batches, one direct-DFT launch is faster
    // than launching a Stockham kernel per radix stage on Ascend. Keep the
    // measured cutover limited to complex FP32 and at most 512 axis transforms;
    // larger batches use Stockham to avoid the direct kernel's quadratic work.
    // The measured 64-point leaf is faster for small 2D C2C, and it enables
    // the compact real-row path for 2D R2C/C2R. Keep 128-point axes on the
    // existing policy until their batched performance is competitive.
    int64_t npu_2d_direct_dft_max = 128;
    if (const char *raw = performance_env("FLAGFFT_NPU_2D_DIRECT_DFT_MAX"); raw != nullptr) {
      std::size_t parsed = 0;
      try {
        npu_2d_direct_dft_max = std::stoll(raw, &parsed);
      } catch (const std::exception &) {
        throw std::runtime_error("FLAGFFT_NPU_2D_DIRECT_DFT_MAX must be 0, 64, or 128");
      }
      if (parsed != std::string(raw).size() ||
          (npu_2d_direct_dft_max != 0 && npu_2d_direct_dft_max != 64 && npu_2d_direct_dft_max != 128)) {
        throw std::runtime_error("FLAGFFT_NPU_2D_DIRECT_DFT_MAX must be 0, 64, or 128");
      }
    }
    const bool npu_2d_real_transform =
        context.real_transform_kind == "r2c" || context.real_transform_kind == "c2r";
    const bool npu_2d_c2c = context.real_transform_kind.empty();
    // Ascend Stockham stages launch once per radix and the scalar kernel
    // serialises across active butterflies, so a short 1D transform costs more
    // in stage launches than a single batch-tiled direct DFT.
    const char *npu_1d_direct_setting = performance_env("FLAGFFT_NPU_1D_DIRECT_DFT");
    const bool npu_1d_direct_enabled =
        npu_1d_direct_setting == nullptr || std::string(npu_1d_direct_setting) != "0";
    if (npu_1d_direct_enabled && context.origin_rank <= 1 && context.input_dtype == "complex64" && n > 1 &&
        n <= kDirectDftMaxN) {
      PlanNodePtr node = std::make_shared<DirectDFTPlanNode>(n);
      return {
          {node, estimate_direct_dft_cost(n), priority(node)}
      };
    }
    const char *npu_3d_leaf_setting = performance_env("FLAGFFT_NPU_3D_LEAF");
    if (npu_3d_leaf_setting != nullptr && std::string(npu_3d_leaf_setting) != "0" &&
        std::string(npu_3d_leaf_setting) != "1") {
      throw std::runtime_error("FLAGFFT_NPU_3D_LEAF must be 0 or 1");
    }
    const bool use_npu_3d_leaf = npu_3d_leaf_setting != nullptr && std::string(npu_3d_leaf_setting) == "1";
    const char *npu_3d_aiv_small_setting = performance_env("FLAGFFT_NPU_3D_AIV_SMALL");
    if (npu_3d_aiv_small_setting != nullptr && std::string(npu_3d_aiv_small_setting) != "0" &&
        std::string(npu_3d_aiv_small_setting) != "1") {
      throw std::runtime_error("FLAGFFT_NPU_3D_AIV_SMALL must be 0 or 1");
    }
    const bool use_npu_3d_aiv_small =
        npu_3d_aiv_small_setting != nullptr && std::string(npu_3d_aiv_small_setting) == "1";
    if (use_npu_3d_aiv_small && context.origin_rank == 3 && context.input_dtype == "complex64" &&
        context.output_dtype == "complex64" && (n == 16 || n == 32)) {
      const auto factors = select_leaf_factors(n);
      PlanNodePtr node = make_leaf_plan(n, factors);
      return {
          {node, estimate_leaf_warm_cost(n, factors), priority(node)}
      };
    }
    // Generic 32-point Triton leaves generated multi-megabyte MLIR and exceeded
    // the CANN 9 runner timeout. The native small-AIV route above can use a 32
    // point LeafPlan without compiling that Triton module; this fallback keeps
    // the qualified portable opt-in route at 16/256, with 64 selected by AIV64.
    if (use_npu_3d_leaf && context.origin_rank == 3 && context.input_dtype == "complex64" &&
        context.output_dtype == "complex64" && (n == 16 || n == 256)) {
      const auto factors = select_leaf_factors(n);
      if (should_use_leaf(n, factors)) {
        PlanNodePtr node = make_leaf_plan(n, factors);
        return {
            {node, estimate_leaf_warm_cost(n, factors), priority(node)}
        };
      }
    }
    const char *cube_dft_setting = performance_env("FLAGFFT_NPU_2D_CUBE_DFT");
    if (cube_dft_setting != nullptr && std::string(cube_dft_setting) != "0" &&
        std::string(cube_dft_setting) != "1") {
      throw std::runtime_error("FLAGFFT_NPU_2D_CUBE_DFT must be 0 or 1");
    }
    const bool use_cube_dft = cube_dft_setting != nullptr && std::string(cube_dft_setting) == "1";
    const Factorization cube_factorization = factorize_supported_radices(n);
    const bool cube_supported_length =
        n >= 32 && n <= 64 && cube_factorization.remainder == 1 && !cube_factorization.factors.empty();
    const bool cube_high_batch = context.batch >= 1024;
    const bool cube_small_batch_64 = n == 64 && context.batch <= 512;
    if (use_cube_dft && context.origin_rank == 2 && context.input_dtype == "complex64" &&
        context.output_dtype == "complex64" && npu_2d_c2c && cube_supported_length &&
        (cube_high_batch || cube_small_batch_64)) {
      PlanNodePtr node = std::make_shared<DirectDFTPlanNode>(n);
      return {
          {node, estimate_direct_dft_cost(n), priority(node)}
      };
    }
    const bool npu_2d_leaf_explicit = performance_env("FLAGFFT_NPU_2D_LEAF_LENGTH") != nullptr;
    const bool npu_2d_measured_leaf =
        context.origin_rank == 2 && n == 64 && (npu_2d_real_transform || npu_2d_c2c);
    int64_t npu_2d_leaf_length = npu_2d_measured_leaf ? n : 0;
    if (const char *raw = performance_env("FLAGFFT_NPU_2D_LEAF_LENGTH"); raw != nullptr) {
      std::size_t parsed = 0;
      try {
        npu_2d_leaf_length = std::stoll(raw, &parsed);
      } catch (const std::exception &) {
        throw std::runtime_error("FLAGFFT_NPU_2D_LEAF_LENGTH must be a positive integer");
      }
      if (parsed != std::string(raw).size() || npu_2d_leaf_length <= 1) {
        throw std::runtime_error("FLAGFFT_NPU_2D_LEAF_LENGTH must be a positive integer greater than one");
      }
    }
    if (context.origin_rank == 2 && context.input_dtype == "complex64" &&
        context.output_dtype == "complex64" && (npu_2d_measured_leaf || npu_2d_leaf_explicit) &&
        n == npu_2d_leaf_length) {
      std::vector<int64_t> factors = select_leaf_factors(n);
      if (n == 64) factors = {8, 8};
      if (const char *raw = performance_env("FLAGFFT_NPU_2D_LEAF_FACTORS"); raw != nullptr) {
        const std::string spec(raw);
        std::size_t start = 0;
        int64_t product = 1;
        factors.clear();
        while (start <= spec.size()) {
          const std::size_t separator = spec.find('x', start);
          const std::string token = spec.substr(start, separator - start);
          std::size_t parsed = 0;
          int64_t radix = 0;
          try {
            radix = std::stoll(token, &parsed);
          } catch (const std::exception &) {
            throw std::runtime_error("FLAGFFT_NPU_2D_LEAF_FACTORS must be radices such as 16x8");
          }
          if (parsed != token.size() || radix <= 1 || product > n / radix) {
            throw std::runtime_error("FLAGFFT_NPU_2D_LEAF_FACTORS must multiply to the selected leaf length");
          }
          factors.push_back(radix);
          product *= radix;
          if (separator == std::string::npos) break;
          start = separator + 1;
        }
        if (product != n) {
          throw std::runtime_error("FLAGFFT_NPU_2D_LEAF_FACTORS must multiply to the selected leaf length");
        }
      }
      if (!should_use_leaf(n, factors)) {
        throw std::runtime_error("FLAGFFT_NPU_2D_LEAF_LENGTH requires a supported factorization");
      }
      PlanNodePtr node = make_leaf_plan(n, factors);
      return {
          {node, estimate_leaf_warm_cost(n, factors), priority(node)}
      };
    }
    if (context.origin_rank == 2 && context.input_dtype == "complex64" &&
        context.output_dtype == "complex64" && context.batch <= 512 && n > 1 && n <= npu_2d_direct_dft_max) {
      PlanNodePtr node = std::make_shared<DirectDFTPlanNode>(n);
      return {
          {node, estimate_direct_dft_cost(n), priority(node)}
      };
    }

    Factorization factorization = factorize_supported_radices(n);
    const char *structured_pair = performance_env("FLAGFFT_NPU_STRUCTURED_FOURSTEP");
    if (structured_pair != nullptr && std::string(structured_pair) == "1" &&
        context.input_dtype == "complex64" && context.output_dtype == "complex64" && n > 2048 &&
        n <= 2048 * 2048 && (n & (n - 1)) == 0) {
      int64_t n1 = 1;
      while (n1 * n1 < n) n1 *= 2;
      const int64_t n2 = n / n1;
      PlanNodePtr node = std::make_shared<FourStepPlanNode>(n,
                                                            n1,
                                                            n2,
                                                            build_auto_node(n1, false),
                                                            build_auto_node(n2, false));
      return {
          {node, static_cast<double>(2 * n), priority(node)}
      };
    }
    const char *mixed_pair = performance_env("FLAGFFT_NPU_MIXED_FOURSTEP");
    if (mixed_pair != nullptr && std::string(mixed_pair) == "1" && context.input_dtype == "complex64" &&
        context.output_dtype == "complex64" && n > 2048 && n <= 2048 * 2048 && (n & (n - 1)) != 0 &&
        factorization.remainder == 1) {
      int64_t best_a = 0, best_b = 0;
      const char *matrix_setting = performance_env("FLAGFFT_NPU_MATRIX_FFT");
      const bool matrix_enabled = matrix_setting && std::string(matrix_setting) == "1";
      bool best_matrix = false;
      std::vector<int64_t> best_row, best_col;
      double best_cost = std::numeric_limits<double>::infinity();
      for (int64_t a : enumerate_divisors(n)) {
        const int64_t b = n / a;
        if (a < 16 || a > b || b > 2048) continue;
        auto row = select_leaf_factors(a), col = select_leaf_factors(b);
        if (!should_use_leaf(a, row) || !should_use_leaf(b, col)) continue;
        const bool matrix_candidate = matrix_enabled && a <= 256 && b <= 256;
        const double cost = matrix_candidate
                                ? static_cast<double>(a + b)
                                : estimate_leaf_warm_cost(a, row) / a + estimate_leaf_warm_cost(b, col) / b;
        if ((matrix_candidate && !best_matrix) || (matrix_candidate == best_matrix && cost < best_cost)) {
          best_matrix = matrix_candidate;
          best_cost = cost;
          best_a = a;
          best_b = b;
          best_row = std::move(row);
          best_col = std::move(col);
        }
      }
      if (best_a != 0) {
        PlanNodePtr node = std::make_shared<FourStepPlanNode>(n,
                                                              best_a,
                                                              best_b,
                                                              make_leaf_plan(best_a, best_row),
                                                              make_leaf_plan(best_b, best_col));
        return {
            {node, static_cast<double>(n) * best_cost, priority(node)}
        };
      }
    }
    // Resource-bounded experiment: reuse the portable fused leaf codelets
    // instead of one global-memory Stockham launch per radix.
    if (const char *raw = performance_env("FLAGFFT_NPU_PORTABLE_LEAF_MAX")) {
      std::size_t parsed = 0;
      const int64_t limit = std::stoll(raw, &parsed);
      if (parsed != std::string(raw).size() || limit < 0 || limit > 2048)
        throw std::runtime_error("FLAGFFT_NPU_PORTABLE_LEAF_MAX must be in [0,2048]");
      if (n > 1 && n <= limit && (n & (n - 1)) != 0 && context.input_dtype == "complex64" &&
          context.output_dtype == "complex64" && factorization.remainder == 1) {
        const auto factors = select_leaf_factors(n);
        if (should_use_leaf(n, factors)) {
          PlanNodePtr node = make_leaf_plan(n, factors);
          return {
              {node, estimate_leaf_warm_cost(n, factors), priority(node)}
          };
        }
      }
    }
    const char *factor_split_setting = performance_env("FLAGFFT_NPU_2D_FACTOR_SPLIT");
    if (factor_split_setting != nullptr && std::string(factor_split_setting) != "0" &&
        std::string(factor_split_setting) != "1") {
      throw std::runtime_error("FLAGFFT_NPU_2D_FACTOR_SPLIT must be 0 or 1");
    }
    const bool use_npu_2d_factor_split =
        factor_split_setting != nullptr && std::string(factor_split_setting) == "1" &&
        context.origin_rank == 2 && context.input_dtype == "complex64" &&
        context.output_dtype == "complex64" && n >= 1024 && factorization.remainder == 1 &&
        !factorization.factors.empty() &&
        std::any_of(factorization.factors.begin(), factorization.factors.end(), [](int64_t radix) {
          return radix != 2;
        });
    if (use_npu_2d_factor_split) {
      // A balanced Cooley-Tukey split limits each child transform's working
      // set while keeping all factors in the existing supported-radix set.
      // Build the child Stockham plans directly so the split is applied once
      // at this transform root and cannot recursively nest on each child.
      int64_t best_n1 = 0;
      int64_t best_n2 = 0;
      double best_balance = std::numeric_limits<double>::infinity();
      std::vector<int64_t> best_row_factors;
      std::vector<int64_t> best_col_factors;
      for (int64_t n1 : enumerate_divisors(n)) {
        const int64_t n2 = n / n1;
        if (n1 <= 1 || n1 >= n2) continue;
        const Factorization row_factors = factorize_supported_radices(n1);
        const Factorization col_factors = factorize_supported_radices(n2);
        if (row_factors.remainder != 1 || row_factors.factors.empty() || col_factors.remainder != 1 ||
            col_factors.factors.empty()) {
          continue;
        }
        const double balance =
            std::abs(std::log(static_cast<double>(n2)) - std::log(static_cast<double>(n1)));
        if (balance < best_balance) {
          best_balance = balance;
          best_n1 = n1;
          best_n2 = n2;
          best_row_factors = row_factors.factors;
          best_col_factors = col_factors.factors;
        }
      }
      if (best_n1 > 0) {
        PlanNodePtr row = std::make_shared<StockhamPlanNode>(best_n1, best_row_factors);
        PlanNodePtr col = std::make_shared<StockhamPlanNode>(best_n2, best_col_factors);
        PlanNodePtr node = std::make_shared<FourStepPlanNode>(n, best_n1, best_n2, row, col);
        const double split_cost =
            static_cast<double>(n) * (best_row_factors.size() + best_col_factors.size() + 2.0);
        return {
            {node, split_cost, priority(node)}
        };
      }
    }
    // Large prime codelets produce expensive compiler scheduling on CANN 9
    // (radix 13 exceeded several minutes). Keep 13/17/19 on the existing DFT
    // or Bluestein route until their vector lowering is qualified separately.
    const char *prime_mode = performance_env("FLAGFFT_NPU_STOCKHAM_PRIME");
    const bool small_radices = (prime_mode != nullptr && std::string(prime_mode) != "0") ||
                               (n % 13 != 0 && n % 17 != 0 && n % 19 != 0);
    if (n > 1 && factorization.remainder == 1 && small_radices) {
      std::vector<int64_t> factors;
      for (int64_t factor : factorization.factors) {
        // Split composite register layouts into natural-order shared codelets.
        for (int64_t radix : {19, 17, 15, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2}) {
          while (factor % radix == 0) {
            factors.push_back(radix);
            factor /= radix;
          }
        }
        if (factor != 1) throw std::runtime_error("unsupported Stockham radix");
      }
      PlanNodePtr node = std::make_shared<StockhamPlanNode>(n, factors);
      return {
          {node, static_cast<double>(n * factors.size()), priority(node)}
      };
    }
    PlanNodePtr node =
        n <= kDirectDftMaxN ? PlanNodePtr(std::make_shared<DirectDFTPlanNode>(n)) : make_bluestein_plan(n);
    return {
        {node, estimate_direct_dft_cost(n), priority(node)}
    };
  }

  std::vector<PlanCandidate> candidates;
  Factorization factorization = factorize_supported_radices(n);
  if (factorization.remainder == 1 && !factorization.factors.empty() &&
      should_use_leaf(n, factorization.factors)) {
    PlanNodePtr node = make_leaf_plan(n, select_leaf_factors(n));
    candidates.push_back({node, estimate_leaf_warm_cost(n), priority(node)});
  }

  if (n <= kDirectDftMaxN) {
    PlanNodePtr node = std::make_shared<DirectDFTPlanNode>(n);
    candidates.push_back({node, estimate_direct_dft_cost(n), priority(node)});
  }

  const RequestContext &context = request_context();
  const bool thread_local_complex =
      (context.input_dtype == "complex64" && context.output_dtype == "complex64") ||
      (context.input_dtype == "complex128" && context.output_dtype == "complex128");
  const bool hcu_bounded_fourstep = context.hcu_fourstep_radix_cap && context.origin_rank == 1 &&
                                    context.requested_n >= 65536 &&
                                    factorize_supported_radices(context.requested_n).remainder == 1;
  if (context.device_type != "maca" && thread_local_complex && n % kThreadLocalColLength == 0) {
    const int64_t n1 = n / kThreadLocalColLength;
    const int64_t register_radix = n1 / kThreadLocalCrossRadix;
    if (n1 % kThreadLocalCrossRadix == 0 && contains(kThreadLocalRegisterRadices, register_radix) &&
        !hcu_bounded_fourstep) {
      auto make_thread_local_leaf = [](int64_t local_register_radix) -> PlanNodePtr {
        const int64_t length = local_register_radix * kThreadLocalCrossRadix;
        const int64_t num_warps = local_register_radix == 32 ? 2 : 1;
        const std::vector<int64_t> generic_radices =
            local_register_radix == 32 ? std::vector<int64_t> {32} : std::vector<int64_t> {};
        return std::make_shared<LeafPlanNode>(
            length,
            std::vector<int64_t> {local_register_radix, kThreadLocalCrossRadix},
            1,
            local_register_radix,
            num_warps,
            generic_radices,
            ceil_power_of_two(length));
      };
      PlanNodePtr node = std::make_shared<FourStepPlanNode>(n,
                                                            n1,
                                                            kThreadLocalColLength,
                                                            make_thread_local_leaf(register_radix),
                                                            make_thread_local_leaf(32));
      candidates.push_back({node, four_step_cost(n1, kThreadLocalColLength) * 0.25, priority(node)});
    }
  }

  for (int64_t n1 : enumerate_divisors(n)) {
    if (n1 <= 1 || n1 >= n) {
      continue;
    }
    int64_t n2 = n / n1;
    try {
      PlanNodePtr row = build_auto_node(n1, false);
      PlanNodePtr col = build_auto_node(n2, false);
      PlanNodePtr node = std::make_shared<FourStepPlanNode>(n, n1, n2, row, col);
      double balance = std::abs(std::log(static_cast<double>(n1)) - std::log(static_cast<double>(n2)));
      candidates.push_back({node, four_step_cost(n1, n2) + balance, priority(node)});
    } catch (const std::exception &) {
    }
  }
  if (candidates.empty() && n > kDirectDftMaxN) {
    PlanNodePtr node = make_bluestein_plan(n);
    auto bluestein = std::dynamic_pointer_cast<BluesteinPlanNode>(node);
    const double bluestein_candidate_cost = bluestein_cost(n, bluestein->conv_length);
    candidates.push_back({node, bluestein_candidate_cost, priority(node)});
    const bool fp64_input = context.input_dtype == "complex128" || context.input_dtype == "float64";
    const bool fp64_output = context.output_dtype == "complex128" || context.output_dtype == "float64";
    // A100 can fuse the Bluestein boundary into a leaf convolution FFT.  Do
    // not suppress Rader for larger, Four-Step convolutions: their FP64
    // boundary kernels remain unfused and Rader is still faster there.
    const bool has_a100_fp64_fused_leaf =
        context.device_arch == "sm_80" && context.batch == 1 && fp64_input && fp64_output &&
        std::dynamic_pointer_cast<LeafPlanNode>(bluestein->fft_plan) != nullptr;
    const bool has_musa_s5000_fp64_fused_leaf =
        context.device_type == "musa" && context.device_arch == "31" && context.batch == 1 && fp64_input &&
        fp64_output && std::dynamic_pointer_cast<LeafPlanNode>(bluestein->fft_plan) != nullptr;
    // Preserve the pre-existing 8191-point policy. Other prime lengths
    // can compare both algorithms using the generic measured-plan tuner.
    // Keep the leaf Rader route (e.g. 1009) and small batches unchanged.
    const bool prefer_musa_batched_bluestein = context.device_type == "musa" && context.device_arch == "31" &&
                                               context.batch >= 16 && fp64_input && fp64_output && n == 8191;
    const bool prefer_bluestein = (context.device_type != "maca" && context.input_dtype == "complex64" &&
                                   context.output_dtype == "complex64") ||
                                  has_a100_fp64_fused_leaf || has_musa_s5000_fp64_fused_leaf ||
                                  prefer_musa_batched_bluestein;
    if (!prefer_bluestein && is_prime_length(n) && n <= kMaxRaderPrime) {
      PlanNodePtr rader = make_rader_plan(n);
      double rader_candidate_cost = rader_cost(n);
      const Factorization rader_factorization = factorize_supported_radices(n - 1);
      if (rader_factorization.remainder == 1 && !rader_factorization.factors.empty() &&
          !context.hcu_prime_cost_comparison) {
        rader_candidate_cost = std::min(rader_candidate_cost, bluestein_candidate_cost * 0.99);
      }
      candidates.push_back({rader, rader_candidate_cost, priority(rader)});
    }
  }
  return candidates;
}

}  // namespace flagfft
