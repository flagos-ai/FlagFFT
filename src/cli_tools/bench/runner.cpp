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

#include "cli_tools/bench/runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "adaptor/adaptor.h"
#include "adaptor/test_adaptor.h"
#include "cli_tools/common/cli_utils.hpp"
#include "cli_tools/common/plan_handles.hpp"
#include "cli_tools/common/runtime_raii.hpp"
#include "flagfft.h"

namespace flagfft::cli::bench {
namespace {

  double percentile(std::vector<float> times, double fraction) {
    std::sort(times.begin(), times.end());
    const std::size_t index =
        std::min(times.size() - 1, static_cast<std::size_t>(fraction * static_cast<double>(times.size())));
    return times[index];
  }

  struct BufferLayout {
    int innermost;
    int padded;
    int outer_count;
    std::size_t scalar_bytes;
    std::size_t allocation_bytes;
  };

  // Some reference libraries use host pointers and perform transfers inside
  // their execution calls. Keep aligned storage for that path.
  struct HostBuffer {
    std::vector<std::max_align_t> storage;
    std::size_t bytes = 0;

    void resize(std::size_t size) {
      bytes = size;
      const std::size_t words = (size + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t);
      storage.resize(words);
    }

    void* data() noexcept {
      return storage.empty() ? nullptr : static_cast<void*>(storage.data());
    }
  };

  BufferLayout layout_for(const CaseSpec& spec) {
    const int innermost = spec.shape.back();
    int outer = spec.batch;
    for (std::size_t i = 0; i + 1 < spec.shape.size(); ++i) outer *= spec.shape[i];

    const int half = innermost / 2 + 1;
    const int padded = 2 * half;
    const std::size_t scalar = is_double_api(spec.api) ? sizeof(double) : sizeof(float);
    const bool complex = is_complex_api(spec.api);
    const bool real_forward = is_real_forward_api(spec.api);
    const bool real_inverse = is_real_inverse_api(spec.api);

    const int in_scalars = real_forward ? innermost : (real_inverse ? padded : 2 * innermost);
    const int out_scalars = real_forward ? padded : (real_inverse ? innermost : 2 * innermost);
    const int inplace_scalars = complex ? 2 * innermost : padded;

    const int eff_in = spec.placement == Placement::InPlace ? inplace_scalars : in_scalars;
    const int eff_out = spec.placement == Placement::InPlace ? inplace_scalars : out_scalars;
    const auto in_bytes = static_cast<std::size_t>(outer) * eff_in * scalar;
    const auto out_bytes = static_cast<std::size_t>(outer) * eff_out * scalar;

    return {innermost, padded, outer, scalar, std::max(in_bytes, out_bytes)};
  }

  HostBuffer make_host_input(const BufferLayout& layout, const CaseSpec& spec) {
    HostBuffer buffer;
    buffer.resize(layout.allocation_bytes);
    const std::size_t count = layout.allocation_bytes / layout.scalar_bytes;
    const int n = layout.innermost;

    const auto seed = [&]<typename Scalar>() {
      auto* host = static_cast<Scalar*>(buffer.data());
      for (std::size_t i = 0; i < count; ++i) {
        host[i] = std::sin(static_cast<Scalar>(i + 1) * static_cast<Scalar>(0.173));
      }
      if (spec.placement == Placement::InPlace && is_real_forward_api(spec.api)) {
        for (int row = 0; row < layout.outer_count; ++row) {
          auto* start = host + static_cast<std::size_t>(row) * layout.padded;
          for (int col = 0; col < n; ++col) {
            start[col] = std::sin(static_cast<Scalar>(static_cast<int64_t>(row) * n + col + 1) *
                                  static_cast<Scalar>(0.173));
          }
          std::fill(start + n, start + layout.padded, Scalar{0});
        }
      }
      if (is_real_inverse_api(spec.api)) {
        for (int row = 0; row < layout.outer_count; ++row) {
          auto* start = host + static_cast<std::size_t>(row) * layout.padded;
          start[1] = Scalar{0};
          if (n % 2 == 0) start[n + 1] = Scalar{0};
        }
      }
    };
    if (layout.scalar_bytes == sizeof(float)) seed.operator()<float>();
    else seed.operator()<double>();
    return buffer;
  }

  void seed_input(DeviceMemory& device, const BufferLayout& layout, const CaseSpec& spec) {
    HostBuffer host = make_host_input(layout, spec);
    device.copy_from_host(host.data(), host.bytes);
  }

  FlagfftPlanHandle make_flagfft_plan(const CaseSpec& spec, const BufferLayout& layout) {
    flagfftHandle raw = nullptr;
    flagfftResult result = FLAGFFT_NOT_SUPPORTED;
    const bool real_forward = is_real_forward_api(spec.api);
    const bool real_inverse = is_real_inverse_api(spec.api);
    const bool padded = spec.placement == Placement::InPlace && (real_forward || real_inverse);
    if (spec.rank == 1 && !padded) {
      result = flagfftPlan1d(&raw, layout.innermost, flagfft_type(spec.api), spec.batch);
    } else {
      auto n = spec.shape;
      auto embed = n;
      const int width = n.back();
      int64_t rows = 1;
      for (std::size_t i = 0; i + 1 < n.size(); ++i) rows *= n[i];
      if (rows > std::numeric_limits<int>::max() / (padded ? layout.padded : width)) {
        throw CliException("FFT batch distance exceeds the C API limit", kExitSkipped);
      }
      const int distance = static_cast<int>(rows * width);
      const int compact = static_cast<int>(rows * (width / 2 + 1));
      embed.back() = layout.padded;
      const int real = padded ? static_cast<int>(rows * layout.padded) : distance;
      result = flagfftPlanMany(&raw, spec.rank, n.data(), padded && real_forward ? embed.data() : nullptr,
                               1, real_inverse ? compact : real,
                               padded && real_inverse ? embed.data() : nullptr,
                               1, real_forward ? compact : real, flagfft_type(spec.api), spec.batch);
    }
    check_flagfft(result, "create FlagFFT plan");
    return FlagfftPlanHandle(raw);
  }

  test_adaptor::RefPlanHandle make_ref_plan(const CaseSpec& spec, const BufferLayout& layout) {
    test_adaptor::RefPlanHandle plan;
    // CUDA's dense out-of-place reference uses native multidimensional
    // batching. Keep padded in-place layouts on the per-transform fallback.
    const bool cuda_inplace_multid = test_adaptor::backend_name() == "cuda" &&
        spec.rank > 1 && spec.placement == Placement::InPlace;
    plan.configure_case(spec.direction, cuda_inplace_multid ? 1 : spec.batch);
    if (spec.rank == 1) {
      test_adaptor::ref_plan_1d(plan, layout.innermost, flagfft_type(spec.api), spec.batch);
    } else if (spec.rank == 2) {
      test_adaptor::ref_plan_2d(plan, spec.shape[0], spec.shape[1], flagfft_type(spec.api));
    } else if (spec.rank == 3) {
      test_adaptor::ref_plan_3d(plan, spec.shape[0], spec.shape[1], spec.shape[2], flagfft_type(spec.api));
    }
    return plan;
  }

  void exec_flagfft(flagfftHandle plan, const CaseSpec& spec, void* input, void* output) {
    switch (spec.api) {
      case FftApi::C2C:
        check_flagfft(flagfftExecC2C(plan,
                                     static_cast<flagfftComplex*>(input),
                                     static_cast<flagfftComplex*>(output),
                                     spec.direction),
                      "flagfftExecC2C");
        break;
      case FftApi::Z2Z:
        check_flagfft(flagfftExecZ2Z(plan,
                                     static_cast<flagfftDoubleComplex*>(input),
                                     static_cast<flagfftDoubleComplex*>(output),
                                     spec.direction),
                      "flagfftExecZ2Z");
        break;
      case FftApi::R2C:
        check_flagfft(
            flagfftExecR2C(plan, static_cast<flagfftReal*>(input), static_cast<flagfftComplex*>(output)),
            "flagfftExecR2C");
        break;
      case FftApi::D2Z:
        check_flagfft(flagfftExecD2Z(plan,
                                     static_cast<flagfftDoubleReal*>(input),
                                     static_cast<flagfftDoubleComplex*>(output)),
                      "flagfftExecD2Z");
        break;
      case FftApi::C2R:
        check_flagfft(
            flagfftExecC2R(plan, static_cast<flagfftComplex*>(input), static_cast<flagfftReal*>(output)),
            "flagfftExecC2R");
        break;
      case FftApi::Z2D:
        check_flagfft(flagfftExecZ2D(plan,
                                     static_cast<flagfftDoubleComplex*>(input),
                                     static_cast<flagfftDoubleReal*>(output)),
                      "flagfftExecZ2D");
        break;
    }
  }

  void exec_ref_one(test_adaptor::RefPlanHandle& plan, const CaseSpec& spec, void* input, void* output) {
    switch (spec.api) {
      case FftApi::C2C:
        test_adaptor::ref_exec_c2c(plan,
                                   static_cast<flagfftComplex*>(input),
                                   static_cast<flagfftComplex*>(output),
                                   spec.direction);
        break;
      case FftApi::Z2Z:
        test_adaptor::ref_exec_z2z(plan,
                                   static_cast<flagfftDoubleComplex*>(input),
                                   static_cast<flagfftDoubleComplex*>(output),
                                   spec.direction);
        break;
      case FftApi::R2C:
        test_adaptor::ref_exec_r2c(plan,
                                   static_cast<flagfftReal*>(input),
                                   static_cast<flagfftComplex*>(output));
        break;
      case FftApi::D2Z:
        test_adaptor::ref_exec_d2z(plan,
                                   static_cast<flagfftDoubleReal*>(input),
                                   static_cast<flagfftDoubleComplex*>(output));
        break;
      case FftApi::C2R:
        test_adaptor::ref_exec_c2r(plan,
                                   static_cast<flagfftComplex*>(input),
                                   static_cast<flagfftReal*>(output));
        break;
      case FftApi::Z2D:
        test_adaptor::ref_exec_z2d(plan,
                                   static_cast<flagfftDoubleComplex*>(input),
                                   static_cast<flagfftDoubleReal*>(output));
        break;
    }
  }

  void exec_ref(test_adaptor::RefPlanHandle& plan, const CaseSpec& spec, void* input, void* output) {
    const bool cuda_native_batch = test_adaptor::backend_name() == "cuda" &&
                                  spec.placement == Placement::OutOfPlace;
    if (spec.rank == 1 || spec.batch == 1 || cuda_native_batch ||
        test_adaptor::backend_name() == "npu-sip") {
      exec_ref_one(plan, spec, input, output);
      return;
    }
    const std::size_t elements = std::accumulate(spec.shape.begin(), spec.shape.end(), std::size_t{1},
                                                 [](std::size_t a, int b) { return a * b; });
    const std::size_t half = elements / static_cast<std::size_t>(spec.shape.back()) *
                             static_cast<std::size_t>(spec.shape.back() / 2 + 1);
    const std::size_t scalar_bytes = is_double_api(spec.api) ? sizeof(double) : sizeof(float);
    const bool input_complex = is_complex_api(spec.api) || is_real_inverse_api(spec.api);
    const bool output_complex = is_complex_api(spec.api) || is_real_forward_api(spec.api);
    const std::size_t input_scalars = is_real_inverse_api(spec.api)
                                          ? half * 2
                                          : (input_complex ? elements * 2 : elements);
    const std::size_t output_scalars = is_real_forward_api(spec.api)
                                           ? half * 2
                                           : (output_complex ? elements * 2 : elements);
    const std::size_t input_stride = input_scalars * scalar_bytes;
    const std::size_t output_stride = output_scalars * scalar_bytes;
    const std::size_t in_place_stride = layout_for(spec).allocation_bytes / static_cast<std::size_t>(spec.batch);
    for (int b = 0; b < spec.batch; ++b) {
      void* batch_input;
      void* batch_output;
      if (spec.placement == Placement::InPlace) {
        auto* batch = static_cast<std::uint8_t*>(input) + static_cast<std::size_t>(b) * in_place_stride;
        batch_input = batch;
        batch_output = batch;
      } else {
        batch_input = static_cast<std::uint8_t*>(input) + static_cast<std::size_t>(b) * input_stride;
        batch_output = static_cast<std::uint8_t*>(output) + static_cast<std::size_t>(b) * output_stride;
      }
      exec_ref_one(plan, spec, batch_input, batch_output);
    }
  }

}  // namespace

BenchResult run_benchmark(const CaseSpec& spec, int warmup, int iters, bool include_path, bool verify) {
  const BufferLayout layout = layout_for(spec);
  const bool has_reference = test_adaptor::reference_available();
  const bool reference_uses_host_memory = has_reference && test_adaptor::reference_uses_host_memory();

  DeviceMemory ff_in(layout.allocation_bytes);
  DeviceMemory ref_in;
  HostBuffer ref_host_in;
  HostBuffer ref_host_seed;
  HostBuffer ref_host_out;
  if (has_reference && !reference_uses_host_memory) {
    ref_in.allocate(layout.allocation_bytes);
  }

  DeviceMemory ff_out;
  DeviceMemory ref_out;
  if (spec.placement == Placement::OutOfPlace) {
    ff_out.allocate(layout.allocation_bytes);
    if (has_reference && !reference_uses_host_memory) {
      ref_out.allocate(layout.allocation_bytes);
    }
  }

  seed_input(ff_in, layout, spec);
  if (has_reference) {
    if (reference_uses_host_memory) {
      ref_host_in = make_host_input(layout, spec);
      if (spec.placement == Placement::InPlace) ref_host_seed = ref_host_in;
      if (spec.placement == Placement::OutOfPlace) {
        ref_host_out.resize(layout.allocation_bytes);
      }
    } else {
      seed_input(ref_in, layout, spec);
    }
  }

  FlagfftPlanHandle ff_plan = make_flagfft_plan(spec, layout);
  std::unique_ptr<test_adaptor::RefPlanHandle> ref_plan;
  if (has_reference) {
    ref_plan = std::make_unique<test_adaptor::RefPlanHandle>(make_ref_plan(spec, layout));
  }

  auto ff_output = [&]() -> void* {
    return spec.placement == Placement::InPlace ? ff_in.get() : ff_out.get();
  };
  auto ref_output = [&]() -> void* {
    if (reference_uses_host_memory) {
      return spec.placement == Placement::InPlace ? ref_host_in.data() : ref_host_out.data();
    }
    return spec.placement == Placement::InPlace ? ref_in.get() : ref_out.get();
  };

  auto ref_input = [&]() -> void* { return reference_uses_host_memory ? ref_host_in.data() : ref_in.get(); };
  auto reset_flagfft_input = [&]() {
    if (spec.placement == Placement::InPlace) seed_input(ff_in, layout, spec);
  };
  auto reset_reference_input = [&]() {
    // SiP may modify out-of-place input for larger power-of-two horizontal FFTs.
    const int n = layout.innermost;
    const bool sip_mutates_input = test_adaptor::backend_name() == "npu-sip" &&
                                   spec.rank == 1 && n >= 16384 && (n & (n - 1)) == 0;
    if (spec.placement != Placement::InPlace && !sip_mutates_input) return;
    if (reference_uses_host_memory) {
      ref_host_in = ref_host_seed;
    } else {
      seed_input(ref_in, layout, spec);
    }
  };

  Stream stream;
  check_flagfft(flagfftSetStream(ff_plan.get(), stream.get()), "flagfftSetStream");
  if (has_reference) {
    test_adaptor::ref_set_stream(*ref_plan, stream.get());
  }
  Timer timer;

  // Warmup
  for (int i = 0; i < warmup; ++i) {
    reset_flagfft_input();
    exec_flagfft(ff_plan.get(), spec, ff_in.get(), ff_output());
    if (has_reference) {
      reset_reference_input();
      exec_ref(*ref_plan, spec, ref_input(), ref_output());
    }
  }
  adaptor::synchronize();

  // Benchmark
  std::vector<float> ff_times;
  std::vector<float> ref_times;
  ff_times.reserve(iters);
  ref_times.reserve(iters);

  for (int i = 0; i < iters; ++i) {
    if (has_reference && (i & 1) == 0) {
      reset_reference_input();
      timer.start(stream.get());
      exec_ref(*ref_plan, spec, ref_input(), ref_output());
      timer.stop(stream.get());
      ref_times.push_back(timer.elapsed_ms());

      reset_flagfft_input();
      timer.start(stream.get());
      exec_flagfft(ff_plan.get(), spec, ff_in.get(), ff_output());
      timer.stop(stream.get());
      ff_times.push_back(timer.elapsed_ms());
    } else if (has_reference) {
      reset_flagfft_input();
      timer.start(stream.get());
      exec_flagfft(ff_plan.get(), spec, ff_in.get(), ff_output());
      timer.stop(stream.get());
      ff_times.push_back(timer.elapsed_ms());

      reset_reference_input();
      timer.start(stream.get());
      exec_ref(*ref_plan, spec, ref_input(), ref_output());
      timer.stop(stream.get());
      ref_times.push_back(timer.elapsed_ms());
    } else {
      reset_flagfft_input();
      timer.start(stream.get());
      exec_flagfft(ff_plan.get(), spec, ff_in.get(), ff_output());
      timer.stop(stream.get());
      ff_times.push_back(timer.elapsed_ms());
    }
  }
  stream.sync();

  double relative_l2 = 0.0;
  if (verify) {
    if (!has_reference) throw CliException("FFT reference is unavailable", kExitSkipped);
    HostBuffer actual;
    actual.resize(layout.allocation_bytes);
    (spec.placement == Placement::InPlace ? ff_in : ff_out).copy_to_host(actual.data(), actual.bytes);
    HostBuffer expected;
    if (reference_uses_host_memory) {
      expected = spec.placement == Placement::InPlace ? ref_host_in : ref_host_out;
    } else {
      expected.resize(layout.allocation_bytes);
      (spec.placement == Placement::InPlace ? ref_in : ref_out).copy_to_host(expected.data(), expected.bytes);
    }
    const bool real_output = is_real_inverse_api(spec.api);
    const int width = real_output ? layout.innermost
                     : is_real_forward_api(spec.api) ? layout.padded : 2 * layout.innermost;
    const int pitch = real_output && spec.placement == Placement::InPlace ? layout.padded : width;
    auto compare = [&]<typename Scalar>() {
      const auto* got = static_cast<const Scalar*>(actual.data());
      const auto* ref = static_cast<const Scalar*>(expected.data());
      double delta = 0.0, norm = 0.0;
      for (int row = 0; row < layout.outer_count; ++row) {
        for (int col = 0; col < width; ++col) {
          const auto i = static_cast<std::size_t>(row) * pitch + col;
          const double error = static_cast<double>(got[i]) - ref[i];
          delta += error * error;
          norm += static_cast<double>(ref[i]) * ref[i];
        }
      }
      return norm > 0 ? std::sqrt(delta / norm) : std::sqrt(delta);
    };
    relative_l2 = layout.scalar_bytes == sizeof(double)
        ? compare.operator()<double>() : compare.operator()<float>();
    if (!std::isfinite(relative_l2) || relative_l2 > (is_double_api(spec.api) ? 1e-11 : 1e-4)) {
      throw CliException("FFT reference comparison failed, relative L2=" + std::to_string(relative_l2),
                         kExitFailed);
    }
  }

  TimingStats ff_stats {percentile(ff_times, 0.5), percentile(ff_times, 0.9), ff_times};
  TimingStats ref_stats;
  double speedup = 0.0;
  if (has_reference) {
    ref_stats = TimingStats {percentile(ref_times, 0.5), percentile(ref_times, 0.9), ref_times};
    speedup = ff_stats.median_ms > 0.0 ? ref_stats.median_ms / ff_stats.median_ms : 0.0;
  }

  BenchResult result {ff_stats, ref_stats, speedup, "", has_reference, relative_l2};
  if (include_path) {
    const char* desc = flagfftGetPlanDescription(ff_plan.get());
    result.plan_description = desc ? desc : "";
  }
  return result;
}

}  // namespace flagfft::cli::bench
