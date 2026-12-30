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

#include "v2/v2_router.hpp"
#include "exec/prepared_leaf.hpp"

#include "flagfft/base.hpp"

#include "v2/constant_table_cache.hpp"
#include "v2/plane_layout.hpp"
#include "v2/stage_abi.hpp"
#include "v2/vector_axis.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdarg>
#include <compare>
#include <complex>
#include <limits>
#include <list>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <fstream>
#include <iomanip>
#include <nlohmann/json.hpp>
#include <numeric>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <tuple>
#include <random>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>

#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
namespace flagfft::jit_witness {
uint64_t new_call() noexcept;
void emit(uint64_t call, const char *event, nlohmann::json data) noexcept;
}
#endif

namespace flagfft::v2 {
namespace {

using json = nlohmann::json;

// Plan construction only. Keep diagnostics out of descriptors and cache keys.
bool trace_planning() {
  const auto *setting = std::getenv("FLAGFFT_V2_TRACE_PLAN");
  return setting && std::string_view(setting) == "1";
}

void plan_event(const char *format, ...) {
  const int saved = errno;
  char message[768];
  va_list args;
  va_start(args, format);
  std::vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
  std::fprintf(stderr, "[flagfft-v2-plan] pid=%ld us=%lld %s\n",
               static_cast<long>(getpid()), static_cast<long long>(us), message);
  errno = saved;
}

constexpr int64_t kDirectDftMaxN = 128;
constexpr int64_t kBluesteinMaxBatchChunk = 32;

bool is_pow2(int64_t n) {
  return n > 0 && (n & (n - 1)) == 0;
}

bool is_prime_length(int64_t n) {
  if (n == 2) return true;
  if (n < 2 || n % 2 == 0) return false;
  for (int64_t d = 3; d <= n / d; d += 2) {
    if (n % d == 0) return false;
  }
  return true;
}

constexpr std::array<int64_t, 16> kV2Radices{16, 8, 4, 2, 19, 17, 15, 13, 12, 11, 10, 9, 7, 6, 5, 3};

std::vector<int64_t> factorize_v2(int64_t n) {
  if (n <= 1) return {};
  int64_t rem = n;
  std::vector<int64_t> factors;
  for (int64_t r : kV2Radices) {
    while (rem % r == 0) {
      factors.push_back(r);
      rem /= r;
    }
  }
  if (rem != 1) return {};
  return factors;
}

// Match the structural limits in flagfft_codegen.v2.config.
constexpr int64_t kMaxPower2LeafLength = 4096;
constexpr int64_t kMaxCt2dElements = 1024;
constexpr int64_t kMaxThreadLocalMixedLength = 64;

std::pair<int64_t, int64_t> register_ct_split(int64_t length) {
  const auto flat = [](int64_t n) {
    return std::find(kV2Radices.begin(), kV2Radices.end(), n) != kV2Radices.end();
  };
  std::tuple<int64_t, bool, bool, int64_t> best{kMaxCt2dElements + 1, true, true, length};
  std::pair<int64_t, int64_t> split{};
  if (length > kMaxCt2dElements) return split;
  for (int64_t a = 2; a <= length / a; ++a) {
    if (length % a != 0) continue;
    const int64_t b = length / a;
    const auto padded = ceil_power_of_two(a) * ceil_power_of_two(b);
    if (padded > kMaxCt2dElements || factorize_v2(a).empty() || factorize_v2(b).empty()) continue;
    // Keep the register codelet ordering in sync with choose_ct2d_split.
    const bool nested = !flat(a) || !flat(b);
    const bool needs_phase = std::gcd(a, b) != 1;
    const auto cost = length % 2 ? std::tuple{padded, needs_phase, nested, b - a}
                                 : std::tuple{padded, nested, needs_phase, b - a};
    if (cost < best) {
      best = cost;
      split = {a, b};
    }
  }
  return split;
}

bool has_single_cta_leaf(int64_t length) {
  if (is_pow2(length)) return length <= kMaxPower2LeafLength;
  if (length <= kMaxThreadLocalMixedLength && !factorize_v2(length).empty()) return true;
  return register_ct_split(length).first != 0;
}

struct AxisCost {
  int64_t stages;
  int64_t lanes;
  int64_t nested_prime_work;
  int64_t common_factor;
  int64_t radix_sum;
  int64_t elements;
  int64_t smallest_radix;
  int64_t largest_radix;
  int64_t peak_stage_elements = 0;
  auto operator<=>(const AxisCost &) const = default;
};

AxisCost cooperative_axis_cost(int64_t axis, int64_t remaining, int64_t max_radix) {
  if (remaining == 1) return {0, 1, 0, 1, 0, 0, 1, 1};
  AxisCost best {kMaxPower2LeafLength, axis, 0, 1, 0, 0, axis, axis};
  for (int64_t radix = 2; radix <= max_radix; ++radix) {
    if (remaining % radix != 0) continue;
    // The register codelets cover the supported primes and their two-axis
    // composites through radix 32.
    const auto factors = factorize_v2(radix);
    if (factors.empty()) continue;
    const auto tail = cooperative_axis_cost(axis, remaining / radix, radix);
    const auto padded = ceil_power_of_two(axis / radix);
    const bool nested_prime = factors.size() > 1 &&
        std::any_of(factors.begin(), factors.end(),
                    [](int64_t f) { return f >= 11 && f % 2 != 0 && f % 3 != 0; });
    const auto common = tail.stages == 1 ? std::gcd(radix, remaining / radix) : int64_t{1};
    best = std::min(best, AxisCost {tail.stages + 1, std::max(tail.lanes, padded),
                                  tail.nested_prime_work + (nested_prime ? radix : 0), common,
                                  tail.radix_sum + radix, tail.elements + radix * padded,
                                  tail.stages == 0 ? radix : tail.smallest_radix, radix,
                                  std::max(tail.peak_stage_elements, padded * radix)});
  }
  return best;
}

// Sector-wide register butterflies need conflict-free shared exchange
// and native paired loads for both supported complex precisions.
bool supports_sector_stockham(const json &caps) {
  return caps.value("warp_size", 0) == 32 && caps.value("supports_fp64", false) &&
      caps.value("supports_wave_gather", false) && caps.value("supports_fast_trig", false) &&
      caps.value("supports_tle_smem", false) && caps.value("supports_smem_swizzle", false) &&
      caps.value("supports_packed_u64_io", false) &&
      caps.value("register_file_bytes_per_thread", 0) >= 16 * static_cast<int>(sizeof(double) * 2);
}

// A natural plane pairs a fast phase producer with a shared column
// exchange. Require both edges before changing the intermediate order.
bool wide_plane_exchange(const json &caps) {
  return caps.value("warp_size", 0) > 32 && caps.value("supports_tle_smem", false) &&
      caps.value("supports_fast_trig", false) &&
      caps.value("supports_smem_swizzle", false) && caps.value("supports_packed_u64_io", false) &&
      caps.value("supports_wave_gather", false);
}

bool supports_local_exchange(const json &caps) {
  return caps.value("warp_size", 0) >= 16 && caps.value("supports_tle_smem", false) &&
      caps.value("supports_packed_u64_io", false);
}

// Schedule preference only. Keep native short-wave permutations first.
bool prefers_local_axis(const json &caps) {
  return supports_local_exchange(caps) &&
      (caps.value("warp_size", 0) > 32 || !caps.value("supports_wave_gather", false));
}

// A short wave can exchange complete packed tiles through shared memory,
// but a reflected pair needs a second live bank without an indexed shuffle.
bool short_static_exchange(const json &caps) {
  return supports_local_exchange(caps) && caps.value("warp_size", 0) <= 32 &&
      !caps.value("supports_wave_gather", false);
}

bool prefers_local_volume(const json &caps) {
  return prefers_local_axis(caps) && caps.value("supports_grouped_volume_exchange", false);
}

// When each binary axis fills two waves of register storage per
// sector, keep its wide codelet and recover the spectrum separately.
bool prefer_wide_binary_axes(const json &caps, int64_t row, int64_t col) {
  const auto bytes = caps.value("register_file_bytes_per_thread", int64_t{0});
  const auto wave = caps.value("warp_size", int64_t{1});
  return wide_plane_exchange(caps) && bytes >= 32 * int64_t{sizeof(uint64_t)} &&
      is_pow2(row) && is_pow2(col) && std::min(row, col) >= ceil_div(2 * wave * bytes, 64);
}

bool wide_register_only_exchange(const json &caps) {
  return caps.value("warp_size", int64_t{32}) > 32 &&
      !caps.value("supports_tle_smem", false) && !caps.value("supports_wave_gather", false);
}

int64_t register_ct_codelet_budget(const json &caps) {
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
  // A wide register-only exchange expands each result of the long axis
  // into separate loads, butterfly temporaries and stores. Bound that
  // expansion independently of the full CTA's padded tile residency.
  return wide_register_only_exchange(caps) ? registers + registers / 2 : 4 * registers;
}

std::pair<int64_t, int64_t> choose_balanced_four_step_split(
    int64_t n, bool fused = false, int64_t elem_bytes = 8, int64_t radix_limit = 32,
    bool prefer_balanced_grid = false, const json *caps = nullptr) {
  const bool trace = trace_planning();
  int64_t best_n1 = 0;
  int64_t best_n2 = 0;
  using SplitCost = std::tuple<int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, int64_t>;
  SplitCost best {n, n, n, n, true, n, 0, n};
  const auto first = fused ? std::max(int64_t{2}, (n - 1) / kMaxPower2LeafLength + 1) : 2;
  for (int64_t d = first; d <= n / d; ++d) {
    if (n % d != 0) continue;
    int64_t q = n / d;
    if (fused ? (!has_single_cta_leaf(d) || !has_single_cta_leaf(q))
              : (factorize_v2(d).empty() || factorize_v2(q).empty())) {
      if (trace) plan_event("split row=%ld col=%ld reject=leaf", long(d), long(q));
      continue;
    }
    SplitCost cost {0, 0, 0, 0, false, 0, 0, q - d};
    if (fused) {
      const auto row = cooperative_axis_cost(d, d, radix_limit);
      const auto col = cooperative_axis_cost(q, q, radix_limit);
      if (std::max(row.stages, col.stages) >= kMaxPower2LeafLength) {
        if (trace) plan_event("split row=%ld col=%ld reject=radices", long(d), long(q));
        continue;
      }
      if (caps) {
        const auto wave = caps->value("warp_size", int64_t{32});
        const auto threads = std::min(caps->value("max_threads_per_block", int64_t{1024}), 16 * wave);
        const auto registers = caps->value("register_file_bytes_per_thread", int64_t{128});
        const auto smem = caps->value("max_dynamic_shared_memory", int64_t{49152});
        const bool shared = caps->value("supports_tle_smem", false);
        // A register CT axis expands the two local transforms and keeps
        // padded input, output and phase tiles live through the exchange.
        const auto fits = [&](int64_t length, const AxisCost &axis) {
          const auto padded = ceil_power_of_two(length) * elem_bytes;
          // Shared exchanges separate consecutive butterflies. Count three
          // live tiles at the peak stage, not the widest lane group times
          // the largest radix of a different stage. Keep the register-only
          // emitter's expansion checks below independent of this estimate.
          const auto live = 3 * axis.peak_stage_elements * elem_bytes;
          if (trace) plan_event("axis length=%ld wave=%ld threads=%ld shared=%d smem=%ld/%ld live=%ld/%ld",
                                long(length), long(wave), long(threads), int(shared), long(padded),
                                long(smem), long(live), long(threads * registers));
          if (shared && padded <= smem && live <= threads * registers) {
            return true;
          }
          if (wave == 1) return is_pow2(length) && 12 * padded <= smem;
          if (is_pow2(length)) return 2 * padded <= threads * registers;
          const auto [a, b] = register_ct_split(length);
          if (a == 0) return length <= kMaxThreadLocalMixedLength;
          // The CT register emitter expands the long subaxis as scalar
          // codelet calls. Its live values and generated IR grow with b.
          const auto codelet_budget = register_ct_codelet_budget(*caps);
          if (b * elem_bytes > codelet_budget) {
            if (trace) plan_event("axis length=%ld reject=codelet bytes=%ld limit=%ld",
                                  long(length), long(b * elem_bytes), long(codelet_budget));
            return false;
          }
          const auto ct_tile = ceil_power_of_two(a) * ceil_power_of_two(b) * elem_bytes;
          const bool expensive_codelet = axis.nested_prime_work > 0 || axis.largest_radix * elem_bytes > registers;
          const auto tile_budget = threads * registers / (expensive_codelet ? 12 : 4);
          if (trace && ct_tile > tile_budget) {
            plan_event("axis length=%ld reject=register_tile bytes=%ld limit=%ld",
                       long(length), long(ct_tile), long(tile_budget));
          }
          return ct_tile <= tile_budget;
        };
        if (!fits(d, row) || !fits(q, col)) {
          if (trace) plan_event("split row=%ld col=%ld reject=resource", long(d), long(q));
          continue;
        }
      }
      // The final stores cover adjacent frequencies along n1. If the
      // output pitch breaks the alignment of a 32-byte sector, some stores
      // touch a second sector. Account for that alongside padded lane work.
      const int64_t sector_elements = 32 / elem_bytes;
      const int64_t extra_stores = n * (sector_elements - std::gcd(d, sector_elements)) /
                                   sector_elements;
      const int64_t imbalance = n * (q - d) / d;
      const auto padded_work = q * row.elements + d * col.elements + extra_stores / 4;
      cost = {std::max(row.stages, col.stages), std::max(row.lanes, col.lanes),
              row.stages + col.stages, radix_limit < 32 ? row.lanes : 0,
              2 * q > 3 * d, prefer_balanced_grid ? 0 : std::max(row.common_factor, col.common_factor),
              prefer_balanced_grid ? imbalance + padded_work / 16 : padded_work + imbalance, q - d};
    }
    if (cost < best) {
      best = cost;
      best_n1 = d;
      best_n2 = q;
    }
  }
  if (trace) plan_event("split length=%ld bytes=%ld fused=%d radix_limit=%ld row=%ld col=%ld",
                        long(n), long(elem_bytes), int(fused), long(radix_limit), long(best_n1), long(best_n2));
  return {best_n1, best_n2};
}

bool is_odd_composite_prime_power(int64_t radix) {
  if (radix % 2 == 0) return false;
  for (int64_t divisor = 3; divisor <= radix / divisor; divisor += 2) {
    if (radix % divisor != 0) continue;
    do {
      radix /= divisor;
    } while (radix % divisor == 0);
    return radix == 1;
  }
  return false;
}

int64_t sparse_fourstep_register_budget(int64_t column, int64_t elem_bytes, int64_t batch) {
  if (column <= 1 || elem_bytes != 16 || batch != 1) return 0;
  const auto col = cooperative_axis_cost(column, column, 32);
  if (col.stages != 2 || !is_odd_composite_prime_power(col.smallest_radix) ||
      !is_odd_composite_prime_power(col.largest_radix)) {
    return 0;
  }
  const auto device = json::parse(adaptor::device_capabilities_json());
  const int64_t lanes = device.value("warp_size", int64_t{32});
  const int64_t bytes = device.value("register_file_bytes_per_thread", int64_t{128});
  // Two large prime-power codelets retain intermediates through each
  // internal FFT. On wide waves a sparse grid cannot hide their spills.
  return lanes >= 64 && bytes > 0 && col.smallest_radix * elem_bytes > 3 * bytes
             ? bytes / 2 : 0;
}

std::string python_executable_v2() {
  const char *override_path = std::getenv("FLAGFFT_PYTHON");
  if (override_path != nullptr && std::strlen(override_path) > 0) {
    return override_path;
  }
  return "python3";
}

std::string fnv_hash_hex(const std::string &payload) {
  constexpr uint64_t prime = 1099511628211ULL;
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 7809847782465536322ULL;
  for (unsigned char b : payload) {
    h1 = (h1 ^ b) * prime;
    h2 = (h2 ^ b) * prime;
  }
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
  return oss.str();
}

std::string run_capture_stdout(const std::string &command) {
  std::array<char, 4096> buf {};
  std::string out;
  FILE *pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    throw std::runtime_error("V2 codegen failed to start: " + command);
  }
  while (fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr) {
    out += buf.data();
  }
  const int status = pclose(pipe);
  if (status != 0) {
    std::ostringstream msg;
    msg << "V2 codegen command exited with " << status << ": " << command << "\n" << out;
    throw std::runtime_error(msg.str());
  }
  return out;
}

class FileLock {
 public:
  explicit FileLock(const std::filesystem::path &path) {
    std::filesystem::create_directories(path.parent_path());
    fd_ = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (fd_ < 0) {
      throw std::runtime_error("V2 cannot open cache lock " + path.string());
    }
    while (flock(fd_, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      close(fd_);
      throw std::runtime_error("V2 cannot acquire cache lock " + path.string());
    }
  }
  ~FileLock() {
    if (fd_ >= 0) {
      flock(fd_, LOCK_UN);
      close(fd_);
    }
  }
  FileLock(const FileLock &) = delete;
  FileLock &operator=(const FileLock &) = delete;

 private:
  int fd_ = -1;
};

struct V2CompiledKernel {
  std::shared_ptr<JitKernel> kernel;
  std::shared_ptr<JitKernel> unaligned_kernel;
  int64_t outer_pack = 1;
  int64_t block_size = 128;
  int64_t tile_size = 16;
  StageABI stage_abi;
  bool requires_root_table = false;
  std::vector<int64_t> vector_root_axes;
  int64_t vector_root_prefix = 0;
  bool vector_ct2d = false;
  bool vector_expanded_roots = false;
  bool vector_io = false;
  bool prefetched_direct = false;
  int64_t blocks_per_transform = 1;
  bool requires_fourstep_twiddles = false;
  int64_t fourstep_twiddle_group_size = 0;
  int64_t fourstep_twiddle_stride = 0;
  int64_t fourstep_twiddle_crt_step = 0;
  std::string config_summary;
  std::string source_digest;

  JitKernel &for_buffers(adaptor::DevicePtr input, adaptor::DevicePtr output) const {
    return unaligned_kernel && ((input | output) & 15) != 0 ? *unaligned_kernel : *kernel;
  }

  std::string describe() const {
    return "kernel=" + kernel->kernel_name + ", " + config_summary;
  }

  json launch_fingerprint() const {
    return json::array({source_digest, kernel->num_warps, kernel->num_stages, kernel->batch_per_block});
  }
};

struct V2CacheState {
  std::mutex mutex;
  std::unordered_map<std::string, V2CompiledKernel> kernels;
};

V2CacheState &v2_cache() {
  static V2CacheState *state = new V2CacheState();
  return *state;
}

std::string env_overrides_fingerprint() {
  static constexpr const char *kEnvKeys[] = {
      "FLAGFFT_V2_OPT_ALGORITHM",
      "FLAGFFT_V2_OPT_STAGE_RADICES",
      "FLAGFFT_V2_OPT_AXIS_CONFIGS",
      "FLAGFFT_V2_OPT_PLANE_LAYOUT",
      "FLAGFFT_V2_OPT_REAL_RECOVERY",
      "FLAGFFT_V2_OPT_EXCHANGE",
      "FLAGFFT_V2_OPT_IO_MODE",
      "FLAGFFT_V2_OPT_TWIDDLE_MODE",
      "FLAGFFT_V2_OPT_FOURSTEP_TWIDDLE",
      "FLAGFFT_V2_OPT_REVERSE_FOURSTEP_AXIS",
      "FLAGFFT_V2_OPT_REAL_PAIR_EXCHANGE",
      "FLAGFFT_V2_OPT_BATCH_PACK",
      "FLAGFFT_V2_OPT_INNER_PACK",
      "FLAGFFT_V2_OPT_SMEM_BUFFERS",
      "FLAGFFT_V2_OPT_SWIZZLE_SMEM",
      "FLAGFFT_V2_OPT_REUSE_FOURSTEP_TABLE",
      "FLAGFFT_V2_OPT_BLOCK_SIZE",
      "FLAGFFT_V2_OPT_TILE_SIZE",
      "FLAGFFT_V2_OPT_NUM_WARPS",
      "FLAGFFT_V2_OPT_NUM_STAGES",
      "FLAGFFT_V2_OPT_REORDER_WAVE",
      "FLAGFFT_V2_OPT_USE_PFA",
      "FLAGFFT_V2_OPT_WAVE_RADIX",
  };
  std::ostringstream oss;
  for (const char *k : kEnvKeys) {
    if (const char *v = std::getenv(k)) {
      oss << k << "=" << v << ";";
    }
  }
  return oss.str();
}

std::string build_device_json(const std::string &device_arch) {
  json dev = json::parse(adaptor::device_capabilities_json());
  dev["target_triple"] = adaptor::triton_target(device_arch);
  const int64_t max_blocks = adaptor::max_launch_blocks();
  if (max_blocks > 0) {
    dev["max_launch_blocks"] = max_blocks;
  }
  return dev.dump();
}

class PrimeCapacityError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

std::string_view autotune_mode_v2() {
  const char *setting = std::getenv("FLAGFFT_V2_AUTOTUNE");
  const std::string_view mode = setting ? setting : "off";
  if (mode != "off" && mode != "cache" && mode != "online") {
    throw PlanRejected("FLAGFFT_V2_AUTOTUNE must be off, cache, or online");
  }
  if (const char *count = std::getenv("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES")) {
    const auto end = count + std::strlen(count);
    int parsed = 0;
    const auto [next, error] = std::from_chars(count, end, parsed);
    if (error != std::errc{} || next != end || parsed < 1 || parsed > 32) {
      throw PlanRejected("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES must be an integer in [1, 32]");
    }
  }
  if (const char *budget = std::getenv("FLAGFFT_V2_AUTOTUNE_BUDGET_MS")) {
    const auto end = budget + std::strlen(budget);
    double parsed = 0;
    const auto [next, error] = std::from_chars(budget, end, parsed);
    if (error != std::errc{} || next != end || !std::isfinite(parsed) || parsed <= 0) {
      throw PlanRejected("FLAGFFT_V2_AUTOTUNE_BUDGET_MS must be a finite positive number");
    }
  }
  return mode;
}

// On wide waves with table exchange a single timed probe can turn host
// scheduling noise into a persistent replay choice. Keep explicit replay
// requests, tuning modes and other capability classes on their own policy.
bool static_axis_submission(const json &caps, bool forced, const char *override_setting) {
  return !forced && !override_setting && caps.value("prefer_static_axis_submission", false) &&
      adaptor::supports_graph_replay() && autotune_mode_v2() == "off";
}

using TuneClock = std::chrono::steady_clock;
using TuneLaunch = std::function<void(const V2CompiledKernel &, adaptor::Stream &,
                                     adaptor::DevicePtr, adaptor::DevicePtr, int64_t, int64_t, int64_t)>;

V2CompiledKernel tune_kernel(const json &spec, const json &search, const std::string &command,
                             TuneClock::time_point started, const TuneLaunch &prime_launch);

V2CompiledKernel load_v2_kernel(const json &meta, const json &spec
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
                                , uint64_t request = 0
#endif
                                ) {
  if (meta.contains("prime_capacity_error")) {
    throw PrimeCapacityError(meta.at("prime_capacity_error").get<std::string>());
  }
  const auto abi = validate_stage_abi(meta, spec);
  auto kernel = std::make_shared<JitKernel>();
  kernel->kernel_name = meta.at("kernel_name").get<std::string>();
  kernel->module_path = meta.at("module_path").get<std::string>();
  kernel->signature = meta.at("signature").get<std::string>();
  kernel->num_warps = meta.at("num_warps").get<int64_t>();
  kernel->num_stages = meta.at("num_stages").get<int64_t>();
  kernel->warp_size = meta.at("warp_size").get<int64_t>();
  kernel->batch_per_block = meta.at("batch_per_block").get<int64_t>();
  kernel->profile_id = meta.at("profile_id").get<std::string>();
  kernel->binary_dir = meta.value("binary_dir", std::string{});
  kernel->npu_auto_blockify = meta.value("auto_schedule_grid", false);
  kernel->npu_single_buffer = meta.value("single_buffer", false);
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  if (const auto call = jit_witness::new_call()) {
    const int saved = errno;
    try {
      jit_witness::emit(call, "v2.metadata", {
          {"request", request}, {"kernel", reinterpret_cast<std::uintptr_t>(kernel.get())},
          {"entry", kernel->kernel_name}, {"source_path", kernel->module_path},
          {"source_digest", meta.at("source_digest")}, {"binary_dir", kernel->binary_dir}});
    } catch (...) {
    }
    errno = saved;
  }
#endif
  const bool trace = trace_planning();
  if (trace) plan_event("jit.begin kernel=%s", kernel->kernel_name.c_str());
  kernel->compile();
  if (trace) plan_event("jit.end kernel=%s", kernel->kernel_name.c_str());

  const json &cfg = meta.at("config");
  std::ostringstream summary;
  summary << "alg=" << cfg.at("algorithm").get<std::string>()
          << ",exch=" << cfg.at("exchange").get<std::string>()
          << ",io=" << cfg.at("io_mode").get<std::string>()
          << ",tw=" << cfg.at("twiddle_mode").get<std::string>()
          << ",pack=" << cfg.at("batch_pack").get<int64_t>()
          << ",warps=" << kernel->num_warps
          << ",stages=" << kernel->num_stages
          << ",block=" << cfg.at("block_size").get<int64_t>()
          << ",tile=" << cfg.at("tile_size").get<int64_t>()
          << ",wave_radix=" << cfg.at("wave_radix").get<int64_t>()
          << ",wave_reorder=" << cfg.at("reorder_output_in_wave").get<bool>()
          << ",allow_pfa=" << cfg.at("use_pfa").get<bool>()
          << ",use_pfa=" << meta.at("pfa_active").get<bool>()
          << ",io_layout=" << cfg.at("io_layout").get<std::string>()
          << ",real_boundary=" << cfg.at("real_boundary").get<std::string>()
          << ",inner_pack=" << cfg.at("inner_pack").get<int64_t>();

  V2CompiledKernel result;
  result.kernel = std::move(kernel);
  result.outer_pack = meta.value("outer_pack", int64_t{1});
  result.block_size = meta.at("block_size").get<int64_t>();
  result.tile_size = meta.at("tile_size").get<int64_t>();
  result.stage_abi = abi;
  result.requires_root_table = meta.at("requires_root_table").get<bool>();
  result.vector_root_axes = meta.value("vector_root_axes", std::vector<int64_t>{});
  result.vector_expanded_roots = meta.value("vector_expanded_roots", false);
  result.vector_root_prefix = meta.value("vector_root_prefix", int64_t{0});
  result.vector_ct2d = cfg.at("algorithm") == "vector_ct2d";
  result.vector_io = cfg.at("io_mode") == "vector_interleaved";
  result.prefetched_direct = cfg.at("algorithm") == "prefetched_direct";
  result.blocks_per_transform = meta.value("blocks_per_transform", int64_t{1});
  const auto args = meta.at("arg_names").get<std::vector<std::string>>();
  result.requires_fourstep_twiddles = std::find(args.begin(), args.end(), "twiddle_ptr") != args.end();
  result.fourstep_twiddle_group_size = meta.at("fourstep_twiddle_group_size").get<int64_t>();
  result.fourstep_twiddle_stride = meta.at("fourstep_twiddle_stride").get<int64_t>();
  result.fourstep_twiddle_crt_step = meta.at("fourstep_twiddle_crt_step").get<int64_t>();
  if (cfg.at("io_layout") == "fourstep_row" || cfg.at("io_layout") == "fourstep_real_row" ||
      cfg.at("io_layout") == "fourstep_hermitian_row") {
    summary << ",fourstep_twiddle=" << cfg.at("fourstep_twiddle").get<std::string>();
  }
  if (cfg.at("real_boundary") == "packed_r2c" && cfg.at("algorithm") == "coop_smem") {
    summary << ",real_pair_exchange=" << cfg.at("real_pair_exchange").get<std::string>();
  }
  if (cfg.contains("stage_radices")) summary << ",stage_radices=" << cfg.at("stage_radices").dump();
  if (result.outer_pack > 1) summary << ",outer_pack=" << result.outer_pack;
  if (meta.value("autotune_cache_hit", false)) summary << ",autotune=cache_hit";
  result.config_summary = summary.str();
  result.source_digest = meta.at("source_digest").get<std::string>();
  return result;
}

void warmup_v2_kernel(const V2CompiledKernel &compiled, const json &meta, bool bind_workspace = false) {
  const auto args = meta.at("arg_names").get<std::vector<std::string>>();

  // The JIT compiles the binary at plan time but may defer native module
  // loading until launch. Resolve that load on a private stream with a
  // zero-batch entry, before either execution stream can use the kernel.
  std::vector<JitKernelArg> warmup_args;
  warmup_args.reserve(args.size());
  for (const auto &arg : args) {
    if (arg == "nbatch" || arg == "non_aliasing") {
      warmup_args.push_back(JitKernelArg::i32(0));
    } else if (arg == "in_dist" || arg == "out_dist" || arg == "expected") {
      warmup_args.push_back(JitKernelArg::i64(0));
    } else {
      warmup_args.push_back(JitKernelArg::device(0));
    }
  }
  adaptor::Stream init;
  const bool trace = trace_planning();
  if (trace) plan_event("preflight.begin kernel=%s", compiled.kernel->kernel_name.c_str());
  adaptor::Memory workspace;
  if (bind_workspace) {
    auto bytes = compiled.kernel->device_workspace_per_program();
    if (bytes) workspace.allocate_ordered(bytes, init.get());
  }
  compiled.kernel->launch_args_with_workspace(init.get(), warmup_args, 1, 1, 1, workspace.get());
  if (workspace.get()) workspace.release_ordered(init.get());
  init.sync();
  if (trace) plan_event("preflight.end kernel=%s", compiled.kernel->kernel_name.c_str());
}

// Scalar loads keep separate component addresses live across the butterfly.
// Reserve a second tile for those temporaries on pitched register passes.
// A fused convolution also retains the product and the inverse bank.
int64_t scalar_axis_warps(const json &spec, const json &config, const json &caps) {
  const auto warps = config.at("num_warps").get<int64_t>();
  if (!spec.contains("input_axis") || !spec.contains("output_axis") ||
      spec.value("dtype", "") != "complex128" || !supports_sector_stockham(caps)) return warps;
  const bool convolution = spec.at("kind") == "prime_leaf" && config.at("algorithm") == "coop_smem";
  const bool stockham = spec.at("kind") == "leaf_c2c" && config.at("algorithm") == "stockham_reg";
  if (!convolution && !stockham) return warps;
  const auto extent = spec.at(convolution ? "conv_length" : "length").get<int64_t>();
  const auto wave = caps.at("warp_size").get<int64_t>();
  const auto registers = caps.at("register_file_bytes_per_thread").get<int64_t>();
  const auto threads = wave * warps;
  const auto live_bytes = (convolution ? 4 : 2) * extent * static_cast<int64_t>(2 * sizeof(double));
  if (live_bytes < threads * registers || 2 * threads > caps.value("max_threads_per_block", 0) ||
      warps >= 16) return warps;
  return 2 * warps;
}

void prepare_unaligned_io(V2CompiledKernel &compiled, const json &spec, const json &config, const std::string &command,
                          const json *prepared = nullptr) {
  if (config.at("io_mode") != "interleaved_pair") return;
  // The vector ABI uses sixteen-byte alignment. User pointers and real
  // batch offsets may only be eight-byte aligned. Keep the same grid
  // and tables when substituting the scalar IO variant.
  json generated;
  if (!prepared) {
    auto scalar = config;
    scalar["io_mode"] = "scalar";
    scalar["num_warps"] = scalar_axis_warps(spec, config, json::parse(adaptor::device_capabilities_json()));
    generated = json::parse(run_capture_stdout(command + " --overrides-json " + shell_quote(scalar.dump())));
    prepared = &generated;
  }
  auto fallback = load_v2_kernel(*prepared, spec);
  if (fallback.stage_abi != compiled.stage_abi ||
      fallback.requires_root_table != compiled.requires_root_table ||
      fallback.requires_fourstep_twiddles != compiled.requires_fourstep_twiddles)
    throw std::logic_error("unaligned IO variant requires different FFT tables");
  warmup_v2_kernel(fallback, *prepared);
  compiled.unaligned_kernel = std::move(fallback.kernel);
}

V2CompiledKernel compile_v2_kernel(const json &spec_json,
                                   const std::string &device_arch,
                                   V2Mode mode, const TuneLaunch &prime_launch = {},
                                   bool probe_fourstep_smem = false) {
  const bool coalesced_fourstep = spec_json.value("coalesced_fourstep", false);
  const bool resident_stockham = spec_json.value("resident_stockham_pack", int64_t{0}) > 0;
  const bool probe_volume_smem = spec_json.value("dense_volume_axis", false);
  const bool probe_smem = probe_fourstep_smem || probe_volume_smem;
  const auto autotune = coalesced_fourstep || resident_stockham ? std::string_view{"off"} : autotune_mode_v2();
  const bool analytic = autotune == "off" || spec_json.at("kind") == "stockham_stage" ||
                        probe_smem;
  const std::string mode_str =
      mode == V2Mode::Fallback || mode == V2Mode::Slice2 || mode == V2Mode::Slice3 ||
      mode == V2Mode::Slice4
          ? v2_mode_name(mode) : "auto";
  std::string device_json = build_device_json(device_arch);
  if (probe_smem) {
    const auto layout = spec_json.value("io_layout", std::string{});
    if (spec_json.at("kind") != "leaf_c2c" || (probe_fourstep_smem && !layout.starts_with("fourstep_")) ||
        !spec_json.value("preflight_launch", false)) {
      throw std::runtime_error("shared-memory probe requires an eligible FFT axis with launch preflight");
    }
    auto device = json::parse(device_json);
    // A successful preflight qualifies the requested operation only.
    device["probing_local_exchange"] = !device.value("supports_tle_smem", false);
    device["supports_tle_smem"] = true;
    device_json = device.dump();
  }
  const std::string spec_str = spec_json.dump();
  const std::string cache_key =
      "v2|" + mode_str + "|" + spec_str + "|" + device_json + "|" +
      (mode == V2Mode::Fallback ? "" : env_overrides_fingerprint());

#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  const auto request = jit_witness::new_call();
  if (request) {
    const int saved = errno;
    try {
      jit_witness::emit(request, "v2.request", {{"spec", spec_json}, {"arch", device_arch},
                                               {"mode", mode_str}, {"autotune", autotune}});
    } catch (...) {
    }
    errno = saved;
  }
  const auto selected = [request](const V2CompiledKernel &compiled, bool reused) noexcept {
    if (!request) return;
    const int saved = errno;
    try {
      jit_witness::emit(request, "v2.selected", {
          {"kernel", reinterpret_cast<std::uintptr_t>(compiled.kernel.get())},
          {"source_digest", compiled.source_digest}, {"reused", reused}});
    } catch (...) {
    }
    errno = saved;
  };
#endif
  const bool trace = trace_planning();
  if (trace) plan_event("kernel.begin mode=%s autotune=%s spec=%s",
                        mode_str.c_str(), autotune.data(), spec_str.c_str());
  auto &cache = v2_cache();
  if (analytic) {
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.kernels.find(cache_key);
    if (it != cache.kernels.end()) {
      if (trace) plan_event("kernel.reuse memory=1");
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
      selected(it->second, true);
#endif
      return it->second;
    }
  }

  const auto out_dir = default_cache_dir();
  const std::string lock_id = fnv_hash_hex(cache_key);
  if (trace) plan_event("lock.begin id=%s", lock_id.c_str());
  FileLock file_lock(out_dir / ".locks" / ("v2_" + lock_id + ".lock"));
  if (trace) plan_event("lock.end id=%s", lock_id.c_str());

  if (analytic) {
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.kernels.find(cache_key);
    if (it != cache.kernels.end()) {
      if (trace) plan_event("kernel.reuse memory=1");
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
      selected(it->second, true);
#endif
      return it->second;
    }
  }

  std::ostringstream cmd;
  cmd << shell_quote(python_executable_v2())
      << " -m flagfft_codegen.v2.cli"
      << " --spec-json " << shell_quote(spec_str)
      << " --device-json " << shell_quote(device_json)
      << " --out-dir " << shell_quote(out_dir.string())
      << " --mode " << shell_quote(mode_str);
  const auto command = cmd.str();
  if (trace) plan_event("codegen.begin id=%s", lock_id.c_str());
  const auto started = TuneClock::now();
  const auto meta = json::parse(run_capture_stdout(
      autotune == "online" && !probe_smem ? command + " --prepare-autotune"
                                         : command + " --emit-unaligned"));
  if (trace) plan_event("codegen.end id=%s search=%d hit=%d", lock_id.c_str(),
                        int(meta.contains("autotune_search")), int(meta.value("autotune_cache_hit", false)));
  if (meta.contains("autotune_search")) {
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
    auto tuned = tune_kernel(spec_json, meta.at("autotune_search"), command, started, prime_launch);
    selected(tuned, false);
    return tuned;
#else
    return tune_kernel(spec_json, meta.at("autotune_search"), command, started, prime_launch);
#endif
  }
  if (probe_fourstep_smem && meta.at("config").at("algorithm") != "coop_smem") {
    throw std::runtime_error("FFT axis has no cooperative shared-memory configuration");
  }
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  auto result = load_v2_kernel(meta, spec_json, request);
#else
  auto result = load_v2_kernel(meta, spec_json);
#endif
  if (!coalesced_fourstep) {
    prepare_unaligned_io(result, spec_json, meta.at("config"), command,
                         meta.contains("unaligned") ? &meta.at("unaligned") : nullptr);
  }
  if (mode == V2Mode::Slice3 || mode == V2Mode::Slice4 || spec_json.value("preflight_launch", false)) {
    warmup_v2_kernel(result, meta, spec_json.contains("matrix_dft") ||
                     spec_json.contains("matrix_fourstep_stage") ||
                     spec_json.contains("vector_dif_plane_pitch"));
  }
  if (!analytic) {
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
    selected(result, false);
#endif
    return result;
  }

  std::lock_guard<std::mutex> lock(cache.mutex);
  auto [it, inserted] = cache.kernels.emplace(cache_key, result);
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  selected(inserted ? result : it->second, !inserted);
#endif
  return inserted ? result : it->second;
}

template <typename Scalar>
ConstantTable upload_table(const std::vector<Scalar> &host, adaptor::Stream *init) {
  return upload_constant_table(host.data(), host.size() * sizeof(Scalar), init);
}

ConstantTable build_root_table(int64_t length, const std::string &direction,
                                  const std::string &dtype, int64_t count = 0,
                                  adaptor::Stream *init = nullptr) {
  if (count == 0) count = length;
  const double sign = direction == "inverse" ? 1.0 : -1.0;
  if (dtype == "complex128") {
    std::vector<double> host(static_cast<std::size_t>(2 * count));
    for (int64_t k = 0; k < count; ++k) {
      const double angle = sign * 2.0 * kPi * static_cast<double>(k) / static_cast<double>(length);
      host[static_cast<std::size_t>(2 * k)] = std::cos(angle);
      host[static_cast<std::size_t>(2 * k + 1)] = std::sin(angle);
    }
    return upload_table(host, init);
  }
  std::vector<float> host(static_cast<std::size_t>(2 * count));
  for (int64_t k = 0; k < count; ++k) {
    const double angle = sign * 2.0 * kPi * static_cast<double>(k) / static_cast<double>(length);
    host[static_cast<std::size_t>(2 * k)] = static_cast<float>(std::cos(angle));
    host[static_cast<std::size_t>(2 * k + 1)] = static_cast<float>(std::sin(angle));
  }
  return upload_table(host, init);
}

// Split a half-spectrum phase into the column residue and the row
// digit. The final butterfly rotates its register digits by constants.
ConstantTable build_recovery_roots(int64_t n1, int64_t n2, adaptor::Stream *init, bool inverse = false) {
  std::vector<float> host;
  host.reserve(2 * (n1 + n2 + (inverse ? n1 : 0)));
  const auto append = [&](int64_t count, double half_period) {
    const auto scale = (inverse ? kPi : -kPi) / half_period;
    for (int64_t k = 0; k < count; ++k) {
      host.push_back(static_cast<float>(std::cos(scale * k)));
      host.push_back(static_cast<float>(std::sin(scale * k)));
    }
  };
  if (inverse) {
    // The row already takes a roots pointer. Append the two factors
    // after the ordinary FFT roots to preserve the launch signature.
    append(n1, 0.5 * n1);
    append(n1, n1);
    append(n2, n1 * n2);
  } else {
    append(n1, n1 * n2);
    append(n2, n2);
  }
  return upload_table(host, init);
}

template <typename Scalar>
ConstantTable build_tensor_roots(const V2CompiledKernel &kernel, const std::string &direction,
                                    adaptor::Stream *init) {
  const double scale = (direction == "inverse" ? 2.0 : -2.0) * kPi;
  std::vector<Scalar> host;
  const auto partitions = kernel.blocks_per_transform;
  if (partitions > 1) {
    const auto width = kernel.vector_root_axes.front();
    const auto leading_axis = width * partitions;
    for (int64_t residue = 0; residue < partitions; ++residue) {
      for (int64_t slab = 0; slab < partitions; ++slab) {
        for (bool imag : {false, true}) {
          for (int64_t q = 0; q < width; ++q) {
            const double phase = scale * static_cast<double>(residue * (slab * width + q)) /
                                 static_cast<double>(leading_axis);
            host.push_back(static_cast<Scalar>(imag ? std::sin(phase) : std::cos(phase)));
          }
        }
      }
    }
  }
  for (int64_t k = 0; k < kernel.vector_root_prefix; ++k) {
    const double phase = scale * static_cast<double>(k) / static_cast<double>(kernel.vector_root_prefix);
    host.push_back(static_cast<Scalar>(std::cos(phase)));
    host.push_back(static_cast<Scalar>(std::sin(phase)));
  }
  for (const auto axis : kernel.vector_root_axes) {
    for (auto span = axis; span >= 8; span /= 4) {
      const auto quarter = span / 4;
      for (int64_t m = 1; m < 4; ++m) {
        for (bool imag : {false, true}) {
          for (int64_t j = 0; j < quarter; ++j) {
            const double phase = scale * static_cast<double>(m * j) / static_cast<double>(span);
            host.push_back(static_cast<Scalar>(imag ? std::sin(phase) : std::cos(phase)));
          }
        }
      }
    }
  }
  if (kernel.vector_ct2d) {
    const auto a = kernel.vector_root_axes.at(0), b = kernel.vector_root_axes.at(1);
    for (bool imag : {false, true}) {
      for (int64_t j = 0; j < b; ++j) {
        for (int64_t k = 0; k < a; ++k) {
          const double phase = scale * static_cast<double>(j * k) / static_cast<double>(a * b);
          host.push_back(static_cast<Scalar>(imag ? std::sin(phase) : std::cos(phase)));
        }
      }
    }
  }
  if (host.empty()) return {};
  return upload_table(host, init);
}

void append_expanded_axis_roots(std::vector<float> &host, int64_t axis, int64_t trailing,
                                double phase_scale) {
  for (auto span = axis; span >= 8; span /= 4) {
    const auto quarter = span / 4;
    for (int64_t harmonic = 1; harmonic < 4; ++harmonic) {
      for (const bool imag : {false, true}) {
        for (int64_t lane = 0; lane < axis * trailing / 4; ++lane) {
          const auto sample = lane / trailing % quarter;
          const double phase = phase_scale * static_cast<double>(harmonic * sample) /
                               static_cast<double>(span);
          host.push_back(static_cast<float>(imag ? std::sin(phase) : std::cos(phase)));
        }
      }
    }
  }
}

ConstantTable build_expanded_vector_roots(const V2CompiledKernel &kernel,
                                      const std::string &direction, adaptor::Stream *init) {
  const auto a = kernel.vector_root_axes.at(0), b = kernel.vector_ct2d ? kernel.vector_root_axes.at(1) : 1;
  const auto points = a * b;
  const double phase_scale = direction == "inverse" ? 2.0 * kPi : -2.0 * kPi;
  std::vector<float> host;
  for (int64_t k = 0; k < kernel.vector_root_prefix; ++k) {
    const double phase = phase_scale * static_cast<double>(k) / static_cast<double>(kernel.vector_root_prefix);
    host.push_back(static_cast<float>(std::cos(phase)));
    host.push_back(static_cast<float>(std::sin(phase)));
  }
  if (!kernel.vector_ct2d) {
    if (kernel.vector_root_axes.size() == 2) {
      const auto columns = kernel.vector_root_axes[1];
      append_expanded_axis_roots(host, a, columns, phase_scale);
      append_expanded_axis_roots(host, columns, a, phase_scale);
    } else {
      append_expanded_axis_roots(host, a, kernel.kernel->batch_per_block, phase_scale);
    }
    return upload_table(host, init);
  }
  append_expanded_axis_roots(host, a, b, phase_scale);
  append_expanded_axis_roots(host, b, a, phase_scale);
  for (const bool imag : {false, true}) {
    for (int64_t j = 0; j < a; ++j) {
      for (int64_t k = 0; k < b; ++k) {
        const double phase = phase_scale * static_cast<double>(j * k) / static_cast<double>(points);
        host.push_back(static_cast<float>(imag ? std::sin(phase) : std::cos(phase)));
      }
    }
  }
  return upload_table(host, init);
}

ConstantTable build_leaf_roots(const V2CompiledKernel &kernel, int64_t length,
                                  const std::string &direction, const std::string &dtype,
                                  adaptor::Stream *init) {
  if (kernel.vector_expanded_roots) return build_expanded_vector_roots(kernel, direction, init);
  if (kernel.vector_root_axes.empty()) return build_root_table(length, direction, dtype, 0, init);
  if (dtype == "complex128") return build_tensor_roots<double>(kernel, direction, init);
  return build_tensor_roots<float>(kernel, direction, init);
}

ConstantTable build_standalone_leaf_roots(const V2CompiledKernel &kernel, int64_t length,
                                              const std::string &direction, const std::string &dtype) {
  if (!adaptor::supports_ordered_memory()) return build_leaf_roots(kernel, length, direction, dtype, nullptr);
  adaptor::Stream init;
  return build_leaf_roots(kernel, length, direction, dtype, &init);
}

template <typename Scalar>
ConstantTable build_fourstep_twiddles(int64_t n1, int64_t n2, int64_t group,
                                        int64_t stride, int64_t crt_step,
                                        const std::string &direction, adaptor::Stream *init = nullptr) {
  const int64_t prefix = 1 + (crt_step != 0);
  const int64_t count = stride != 0 ? prefix + ceil_div(n1 / stride, group) * stride
                                    : group == 0 ? n1 : group + ceil_div(n1, group);
  const double scale = (direction == "inverse" ? 2.0 : -2.0) * kPi /
                       static_cast<double>(n1 * n2);
  std::vector<Scalar> host(static_cast<std::size_t>(2 * count * n2));
  for (int64_t k = 0; k < count; ++k) {
    int64_t frequency = k;
    if (stride != 0) {
      // First tile is the step in the last register butterfly. The rest
      // store exact anchors so each recurrence runs for at most group - 1 steps.
      if (crt_step != 0) {
        // The natural frequency can wrap modulo n1 during the butterfly.
        // Keep both recurrence multipliers, followed by the exact anchors.
        const int64_t crt_other = n1 + 1 - crt_step;
        if (k < prefix) {
          frequency = crt_step - k * n1;
        } else {
          const int64_t seed = k - prefix;
          frequency = (seed / stride * group * crt_step + seed % stride * crt_other) % n1;
        }
      } else {
        frequency = k == 0 ? stride : (k - 1) / stride * group * stride + (k - 1) % stride;
      }
    } else if (group != 0 && k >= group) {
      frequency = (k - group) * group;
    }
    for (int64_t row = 0; row < n2; ++row) {
      const double angle = scale * static_cast<double>(frequency * row);
      const auto index = static_cast<std::size_t>(2 * (k * n2 + row));
      host[index] = static_cast<Scalar>(std::cos(angle));
      host[index + 1] = static_cast<Scalar>(std::sin(angle));
    }
  }
  return upload_table(host, init);
}

int64_t complex_bytes_for(const std::string &dtype) {
  return dtype == "complex128" ? 16 : 8;
}

int64_t real_bytes_for(const std::string &dtype) {
  return dtype == "complex128" ? 8 : 4;
}

inline constexpr int64_t kV2MaxGridYZ = 65535;

// ---------------------------------------------------------------------------
// Composable V2 CompiledRawNode Implementations
// ---------------------------------------------------------------------------

// Scratch may be reused after enqueue on the same stream. An enqueue sequence
// keeps the slot locked so its own kernels cannot be interleaved by another caller.
struct EmptyWorkspaceState {};

std::optional<std::uint64_t> workspace_stream_id(adaptor::StreamHandle stream) noexcept {
  std::uint64_t id = 0;
  if (stream && adaptor::has_native_stream_id() && adaptor::try_stream_id(stream, id)) return id;
  return std::nullopt;
}

bool use_native_ordered_scratch() {
  if (adaptor::has_native_stream_id() || !adaptor::has_native_ordered_memory_pool()) return false;
  const char *setting = std::getenv("FLAGFFT_V2_OPT_NATIVE_ORDERED_SCRATCH");
  return !setting || std::string_view(setting) == "1";
}

template <std::size_t Count, typename Launch>
bool submit_direct_scratch(adaptor::StreamHandle stream, std::optional<std::uint64_t> stream_id,
                           bool native_ordered, const std::array<std::size_t, Count> &sizes,
                           Launch &&launch) {
  constexpr std::size_t alignment = 256;
  std::array<std::size_t, Count> offsets{};
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < Count; ++i) {
    if (sizes[i] > kMaxScratchBlockBytes - bytes) return false;
    offsets[i] = bytes;
    bytes += (sizes[i] + alignment - 1) / alignment * alignment;
  }
  if (bytes == 0) return false;
  const auto run = [&](adaptor::DevicePtr base) {
    std::array<adaptor::DevicePtr, Count> pointers{};
    for (std::size_t i = 0; i < Count; ++i) {
      if (sizes[i]) pointers[i] = base + offsets[i];
    }
    launch(pointers);
  };
  if (stream_id) {
    if (!adaptor::can_reuse_stream_scratch(stream)) return false;
    if (auto lease = acquire_scratch(*stream_id, bytes)) {
      run(lease.data());
      return true;
    }
  } else if (native_ordered) {
    DeviceAllocation buffer;
    try {
      buffer.allocate_ordered(bytes, stream);
    } catch (const std::runtime_error &) {
      return false;
    }
    try {
      run(buffer.get());
    } catch (...) {
      buffer.release_ordered(stream);
      throw;
    }
    buffer.release_ordered(stream);
    return true;
  }
  return false;
}

template <std::size_t Count, bool Ordered = false, typename State = EmptyWorkspaceState>
class StreamWorkspace {
  struct NoCompletion {};
  using Completion = std::conditional_t<Ordered, adaptor::CompletionEvent, NoCompletion>;

  struct Slot {
    std::mutex mutex;
    std::array<DeviceAllocation, Count> buffers;
    [[no_unique_address]] Completion completion;
    [[no_unique_address]] State state;
    adaptor::StreamHandle last_stream = nullptr;
    std::optional<std::uint64_t> last_stream_id;
  };

 public:
  struct Lease {
    std::unique_lock<std::mutex> lock;
    std::array<DeviceAllocation, Count> &buffers;
    Completion &completion;
    State &state;
  };

  explicit StreamWorkspace(std::size_t max_slots = 0) : max_slots_(max_slots) {}

  Lease acquire(adaptor::StreamHandle stream, const std::array<std::size_t, Count> &sizes,
                std::optional<std::uint64_t> stream_id = std::nullopt) const {
    Slot *slot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const bool can_reuse_fast_slot = !Ordered || !stream || stream_id.has_value();
      if (can_reuse_fast_slot && fast_slot_ && stream == fast_stream_) {
        slot = fast_slot_;
      } else {
        auto it = slots_.find(stream);
        if (it == slots_.end()) {
          it = max_slots_ && slots_.size() == max_slots_
                   ? slots_.begin() : slots_.try_emplace(stream).first;
        }
        slot = &it->second;
        if (can_reuse_fast_slot) {
          fast_stream_ = stream;
          fast_slot_ = slot;
        }
      }
    }
    Lease lease {std::unique_lock(slot->mutex), slot->buffers, slot->completion, slot->state};
    if constexpr (Ordered) {
      // A recyclable handle without a native ID still needs the event dependency.
      const bool changed_id = stream && (!stream_id || stream_id != slot->last_stream_id);
      if (slot->last_stream != stream || changed_id) slot->completion.wait_on(stream);
      slot->last_stream = stream;
      slot->last_stream_id = stream_id;
    } else {
      bool growing = false;
      for (std::size_t i = 0; i < Count; ++i) {
        growing |= slot->buffers[i].size() != 0 && slot->buffers[i].size() < sizes[i];
      }
      if (growing) adaptor::synchronize();
    }
    for (std::size_t i = 0; i < Count; ++i) {
      if (slot->buffers[i].size() >= sizes[i]) continue;
      if constexpr (Ordered) {
        try {
          slot->buffers[i].release_ordered(stream);
          slot->buffers[i].allocate_ordered(sizes[i], stream);
        } catch (...) {
          // Earlier buffers in the same lease may already have been allocated.
          slot->completion.record(stream);
          throw;
        }
      } else {
        slot->buffers[i] = DeviceAllocation(sizes[i]);
      }
    }
    return lease;
  }

  void retire(adaptor::StreamHandle stream) requires Ordered {
    for (auto &[_, slot] : slots_) {
      slot.completion.wait_on(stream);
      for (auto &buffer : slot.buffers) buffer.release_ordered(stream);
    }
  }

 private:
  std::size_t max_slots_;
  mutable std::mutex mutex_;
  mutable std::unordered_map<adaptor::StreamHandle, Slot> slots_;
  mutable adaptor::StreamHandle fast_stream_ = nullptr;
  mutable Slot *fast_slot_ = nullptr;
};

// Shared tables and scratch in a standalone node stay live until every
// execution stream reaches its completion marker.
template <std::size_t Count>
class NodeWorkspace {
 public:
  explicit NodeWorkspace(bool owns_buffers, bool can_reuse = false)
      : retirement_(owns_buffers && adaptor::supports_ordered_memory()
                        ? adaptor::retirement_stream() : nullptr),
        can_reuse_(can_reuse), native_ordered_(can_reuse && use_native_ordered_scratch()) {}

  template <typename Launch>
  void submit(adaptor::StreamHandle stream, const std::array<std::size_t, Count> &sizes,
              Launch &&launch) const {
    const auto launch_existing = [&](const auto &buffers) {
      std::array<adaptor::DevicePtr, Count> pointers{};
      if constexpr (Count > 0) {
        for (std::size_t i = 0; i < Count; ++i) pointers[i] = buffers[i].get();
      }
      launch(pointers);
    };
    if (!retirement_) {
      if constexpr (Count == 0) {
        launch(std::array<adaptor::DevicePtr, 0>{});
      } else {
        auto work = synchronous_.acquire(stream, sizes);
        launch_existing(work.buffers);
      }
      return;
    }
    const auto stream_id = workspace_stream_id(stream);
    if constexpr (Count > 0) {
      if (can_reuse_ && submit_direct_scratch(stream, stream_id, native_ordered_, sizes, launch)) return;
    }
    auto work = ordered_.acquire(stream, sizes, stream_id);
    try {
      launch_existing(work.buffers);
    } catch (...) {
      work.completion.record(stream);
      throw;
    }
    work.completion.record(stream);
  }

  template <typename Release>
  void retire(Release &&release) noexcept {
    if (!retirement_) return;
    try {
      ordered_.retire(retirement_);
      release(retirement_);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] Node retirement failed: %s\n", e.what());
    }
  }

 private:
  adaptor::StreamHandle retirement_;
  bool can_reuse_;
  bool native_ordered_;
  StreamWorkspace<Count, true> ordered_{2};
  StreamWorkspace<Count> synchronous_;
};

constexpr int64_t kFusedFourStepWorkspaceBytes = 512 * 1024 * 1024;
// Volume plans share this bound across their ordered workspace slots.
constexpr int64_t kVolumeWorkspaceBytes = 1024 * 1024 * 1024;

int64_t workspace_budget(int64_t default_budget = 128 * 1024 * 1024) {
  const char *raw = std::getenv("FLAGFFT_V2_WORKSPACE_BYTES");
  if (!raw) return default_budget;
  int64_t value = 0;
  const char *end = raw + std::strlen(raw);
  const auto parsed = std::from_chars(raw, end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0) {
    throw std::invalid_argument("FLAGFFT_V2_WORKSPACE_BYTES must be a positive integer");
  }
  return value;
}

int64_t max_grid_blocks() {
  return std::max<int64_t>(1, adaptor::max_launch_blocks());
}

// The fallback can still execute a transform larger than the batching
// budget, provided one transform fits in memory and the device grid.
int64_t fallback_chunk_limit(int64_t bytes_per_batch, int64_t blocks_per_batch,
                             int64_t grid_batch_limit) {
  const int64_t chunk = std::min({std::max<int64_t>(1, workspace_budget() / bytes_per_batch),
                                 max_grid_blocks() / blocks_per_batch, grid_batch_limit});
  if (chunk < 1) throw std::runtime_error("FFT transform exceeds the device grid limit");
  return chunk;
}

template <typename ExecuteChunk>
flagfftResult execute_chunks(adaptor::DevicePtr input, adaptor::DevicePtr output,
                             const RawExecutionContext &ctx, int64_t chunk,
                             int64_t input_stride_bytes, int64_t output_stride_bytes,
                             ExecuteChunk &&execute_chunk) {
  for (int64_t offset = 0; offset < ctx.batch; offset += chunk) {
    const RawExecutionContext sub {ctx.request, ctx.stream, std::min(chunk, ctx.batch - offset),
                                   ctx.input_distance, ctx.output_distance};
    const auto result = execute_chunk(input + offset * input_stride_bytes,
                                      output + offset * output_stride_bytes, sub);
    if (result != FLAGFFT_SUCCESS) return result;
  }
  return FLAGFFT_SUCCESS;
}

// Normal and prebound execution share the argument builders below. A
// prepared packet replaces only the two endpoints with symbolic slots.
// A null recorder is a compile-time choice. Ordinary plans and offline
// planners do not link the direct-launch implementation.
struct RecordEdge {
  PreparedSequence &list;
  PreparedSequence::Buffer src, dst;
};

struct StreamSequence final : PreparedSequence {
  explicit StreamSequence(std::size_t bytes, std::size_t side = 0)
      : scratch_bytes(bytes), side_offset(side) {
    submit = [](PreparedSequence &sequence, adaptor::StreamHandle stream, flagfftResult &result) {
      return static_cast<StreamSequence &>(sequence).enqueue(stream, result);
    };
  }

  bool enqueue(adaptor::StreamHandle stream, flagfftResult &result) noexcept {
    if (!scratch_bytes) return run(stream, result);
    const auto id = workspace_stream_id(stream);
    // A stream handle can be recycled. Captures must not retain an
    // address from the shared scratch arena after the lease ends.
    if (!id || !adaptor::can_reuse_stream_scratch(stream)) return false;
    try {
      if (slot && stream == last_stream && *id == last_id) {
        std::lock_guard lock(slot->mutex);
        return run(stream, result);
      }
      auto lease = acquire_scratch(*id, scratch_bytes);
      if (!lease) return false;
      // The arena retains older allocations on growth, and holds the
      // slot mutex for the whole sequence even across different plans.
      slot = lease.slot;
      last_stream = stream;
      last_id = *id;
      buffers[Scratch] = lease.data();
      buffers[Side] = buffers[Scratch] + side_offset;
      return run(stream, result);
    } catch (const std::exception &) {
      // Acquiring a lease can fail only before the first enqueue.
      return false;
    }
  }

  std::size_t scratch_bytes, side_offset;
  std::shared_ptr<ScratchSlot> slot;
  adaptor::StreamHandle last_stream = nullptr;
  std::uint64_t last_id = 0;
};

bool can_prepare_sequence(std::size_t bytes) {
  return !bytes || (bytes <= kMaxScratchBlockBytes && adaptor::has_native_stream_id() &&
                    adaptor::supports_ordered_memory());
}

// The ordinary leaf ABI is [input, output, roots?, count, idist, odist].
// Prepare only a complete, single-grid submission with cache-owned tables.
void prepare_leaf_grid(PreparedLeaf &out, const V2CompiledKernel &compiled, const ConstantTable &roots,
                       const FlagFFTPlanDesc &desc, int64_t limit) {
  if (desc.batch > limit || desc.batch > std::numeric_limits<int32_t>::max() ||
      compiled.outer_pack != 1 || compiled.requires_fourstep_twiddles || roots.owns_uncached_buffer()) return;
  const auto groups = ceil_div(desc.batch, compiled.kernel->batch_per_block) * compiled.blocks_per_transform;
  if (groups <= 0 || groups > max_grid_blocks()) return;
  const bool raw_args = !compiled.kernel->direct_launch &&
      json::parse(adaptor::device_capabilities_json()).value("supports_prebound_leaf_arguments", false);
  out.bind(*compiled.kernel, static_cast<unsigned>(groups), roots.get(), compiled.requires_root_table,
           static_cast<int32_t>(desc.batch), desc.idist, desc.odist, raw_args);
}

template <typename Record = std::nullptr_t>
void launch_leaf(const V2CompiledKernel &compiled,
                 const ConstantTable &roots,
                 adaptor::StreamHandle stream,
                 adaptor::DevicePtr input,
                 adaptor::DevicePtr output,
                 int64_t count,
                 int64_t in_dist,
                 int64_t out_dist,
                 int64_t outer_count = 1,
                 adaptor::DevicePtr twiddles = 0,
                 std::optional<adaptor::DevicePtr> completion = std::nullopt,
                 adaptor::DevicePtr workspace = 0, Record edge = nullptr) {
  std::array<JitKernelArg, 8> args;
  std::size_t used = 0;
  args[used++] = JitKernelArg::device(input);
  args[used++] = JitKernelArg::device(output);
  if (compiled.requires_root_table) args[used++] = JitKernelArg::device(roots.get());
  if (compiled.requires_fourstep_twiddles) args[used++] = JitKernelArg::device(twiddles);
  const bool group_outer = compiled.outer_pack > 1;
  const auto bound = group_outer ? outer_count : count;
  const auto grid_x = group_outer ? count : ceil_div(count, compiled.kernel->batch_per_block) *
                                             compiled.blocks_per_transform;
  args[used++] = JitKernelArg::i32(static_cast<int32_t>(bound));
  args[used++] = JitKernelArg::i64(in_dist);
  args[used++] = JitKernelArg::i64(out_dist);
  if (completion) args[used++] = JitKernelArg::device(*completion);
  if constexpr (!std::is_null_pointer_v<Record>) {
    edge->list.append(*compiled.kernel, edge->src, edge->dst, std::span(args).first(used),
                      grid_x, ceil_div(outer_count, compiled.outer_pack), 1);
    return;
  }
  compiled.for_buffers(input, output).launch_args_with_workspace(
      stream, std::span(args).first(used), grid_x, ceil_div(outer_count, compiled.outer_pack), 1, workspace);
}

struct CyclicTranspose {
  V2CompiledKernel compiled;
  int64_t blocks;
  int64_t in_dist;
  int64_t out_dist;
  int64_t slices_per_batch = 1;
  std::shared_ptr<ConstantTable> index{};

  int64_t batch_limit() const { return kV2MaxGridYZ / slices_per_batch; }

  void launch(adaptor::StreamHandle stream, adaptor::DevicePtr src, adaptor::DevicePtr dst,
              int64_t batch) const {
    if (index) {
      compiled.for_buffers(src, dst).launch(stream, {JitKernelArg::device(src), JitKernelArg::device(dst),
          JitKernelArg::device(index->get()), JitKernelArg::i32(static_cast<int32_t>(batch)),
          JitKernelArg::i64(in_dist), JitKernelArg::i64(out_dist)}, blocks, batch, 1);
      return;
    }
    compiled.for_buffers(src, dst).launch(stream, {JitKernelArg::device(src), JitKernelArg::device(dst),
        JitKernelArg::i32(static_cast<int32_t>(batch)), JitKernelArg::i64(in_dist),
        JitKernelArg::i64(out_dist)}, blocks, batch * slices_per_batch, 1);
  }
};

int64_t transpose_slices_per_batch(const json &spec) {
  if (spec.value("perm", "") != "210") return 1;
  const auto slices = spec.at("n1").get<int64_t>();
  return slices <= kV2MaxGridYZ ? slices : 1;
}

int64_t cyclic_transpose_blocks(const json &spec, int64_t tile) {
  if (spec.at("kind") == "transpose2d") {
    return PlaneSide::checked_product(ceil_div(spec.at("n1").get<int64_t>(), tile),
                                     ceil_div(spec.at("n2").get<int64_t>(), tile));
  }
  const auto n0 = spec.at("n0").get<int64_t>();
  const auto n1 = spec.at("n1").get<int64_t>();
  const auto n2 = spec.at("n2").get<int64_t>();
  if (spec.at("perm") == "210") {
    const auto tiles = PlaneSide::checked_product(ceil_div(n0, tile), ceil_div(n2, tile));
    return PlaneSide::checked_product(tiles, n1 / transpose_slices_per_batch(spec));
  }
  const bool reverse = spec.at("perm") == "120";
  const auto rows = reverse ? n0 : n0 * n1;
  const auto cols = reverse ? n1 * n2 : n2;
  return PlaneSide::checked_product(ceil_div(rows, tile), ceil_div(cols, tile));
}

struct TuneEndpoint {
  int64_t length;
  int64_t scalar_count;
  int64_t distance;
  int64_t plane_lines = 0;
  int64_t row_pitch = 0;
  int64_t plane_pitch = 0;
  int64_t inner_lines = 0;
  int64_t group_pitch = 0;
  bool transposed = false;

  TuneEndpoint(int64_t width, int64_t count, int64_t distance, const json &pitch)
      : length(width), scalar_count(count), distance(distance) {
    if (pitch.is_null()) return;
    plane_lines = pitch.at("lines").get<int64_t>();
    row_pitch = pitch.at("row_pitch").get<int64_t>();
    plane_pitch = pitch.at("plane_pitch").get<int64_t>();
    inner_lines = pitch.value("inner_lines", plane_lines);
    group_pitch = pitch.value("group_pitch", int64_t{0});
    transposed = pitch.value("transposed", false);
  }

  int64_t line_base(int64_t line) const {
    if (plane_lines == 0) return line * distance * scalar_count;
    const auto within = line % plane_lines;
    const auto group = within / inner_lines * group_pitch;
    const auto base = line / plane_lines * plane_pitch + group;
    const auto row = within % inner_lines;
    return (base + row * (transposed ? 1 : row_pitch)) * scalar_count;
  }

  int64_t index_stride() const { return (transposed ? row_pitch : 1) * scalar_count; }

  int64_t capacity(int64_t lines) const {
    auto last = line_base(lines - 1);
    if (plane_lines != 0) {
      // The final partial group may end below the preceding full group.
      const auto full_group_end = (lines - 1) / inner_lines * inner_lines - 1;
      if (full_group_end >= 0) last = std::max(last, line_base(full_group_end));
      const auto full_plane_end = (lines - 1) / plane_lines * plane_lines - 1;
      if (full_plane_end >= 0) last = std::max(last, line_base(full_plane_end));
    }
    return last + (length - 1) * index_stride() + scalar_count;
  }
};

class TuneMemory {
 public:
  explicit TuneMemory(adaptor::Stream &stream)
      : stream_(stream), ordered_(adaptor::supports_ordered_memory()) {}

  ~TuneMemory() {
    try {
      stream_.sync();
      if (ordered_) {
        for (auto &allocation : allocations_) allocation.release_ordered(stream_.get());
        for (auto &table : tables_) table.release_ordered(stream_.get());
        stream_.sync();
      }
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] autotune memory retirement failed: %s\n", e.what());
    }
  }

  DeviceAllocation &allocate(std::size_t bytes) {
    auto &buffer = allocations_.emplace_back();
    if (ordered_) {
      buffer.allocate_ordered(bytes, stream_.get());
      stream_.sync();
    } else {
      buffer.allocate(bytes);
    }
    return buffer;
  }

  const ConstantTable &keep(ConstantTable table) {
    tables_.push_back(std::move(table));
    return tables_.back();
  }

  adaptor::Stream *ordered_stream() { return ordered_ ? &stream_ : nullptr; }

 private:
  adaptor::Stream &stream_;
  bool ordered_;
  std::list<DeviceAllocation> allocations_;
  std::list<ConstantTable> tables_;
};

template <typename Scalar>
V2CompiledKernel evaluate_tune_kernel(const json &spec, const json &search,
                                     const std::string &command, TuneClock::time_point started,
                                     const TuneLaunch &prime_launch) {
  const auto elapsed = [&] { return std::chrono::duration<double, std::milli>(TuneClock::now() - started).count(); };
  const auto &budget = search.at("budget_ms");
  const auto expired = [&] { return !budget.is_null() && elapsed() >= budget.get<double>(); };
  const auto length = spec.at("length").get<int64_t>();
  const auto dtype = spec.at("dtype").get<std::string>();
  const auto direction = spec.value("direction", std::string("forward"));
  const auto layout = spec.value("io_layout", std::string("contiguous"));
  const auto boundary = spec.value("real_boundary", std::string("none"));
  const auto prime_io = spec.value("prime_io", std::string("complex"));
  const auto kind = spec.at("kind").get<std::string>();
  const bool prime_prepare = kind == "bluestein_prepare_row";
  const bool prime_pointwise = kind == "bluestein_pointwise_col";
  const bool prime_finish = kind == "bluestein_finish_row";
  const bool prime_axis = prime_prepare || prime_pointwise || prime_finish;
  const bool cyclic_transpose = spec.value("tiled_transpose", false);
  const bool fourstep = layout != "contiguous";
  const bool row = layout.ends_with("_row");
  const bool folded = spec.value("fold_hermitian_rows", false);
  const auto n1 = spec.value("n1", int64_t{0});
  const auto n2 = spec.value("n2", int64_t{0});
  const auto row_count = folded ? n2 / 2 + 1 : n2;
  const auto axis_lines = row ? row_count : n1;
  const auto extent = n1 * n2;
  int64_t in_length = length, out_length = length;
  bool real_input = false, real_output = false;
  if (fourstep) {
    in_length = row ? extent : n1 * row_count;
    out_length = row ? n1 * row_count : extent;
    if (layout == "fourstep_hermitian_row") in_length = extent / 2 + 1;
    if (layout == "fourstep_r2c_col") out_length = extent / 2 + 1;
    real_input = layout == "fourstep_real_row";
    real_output = layout == "fourstep_c2r_col";
  } else if (prime_launch) {
    real_input = prime_io == "real_forward";
    real_output = prime_io == "real_inverse";
    if (real_input) out_length = length / 2 + 1;
    if (real_output) in_length = length / 2 + 1;
    const auto conv = spec.value("conv_length", int64_t{0});
    if (prime_pointwise || prime_finish) {
      real_input = false;
      in_length = conv;
    }
    if (prime_prepare || prime_pointwise) {
      real_output = false;
      out_length = conv;
    }
  } else if (spec.value("tensor_real_forward", false)) {
    real_input = true;
    out_length = length / n2 * (n2 / 2 + 1);
  } else if (spec.value("tensor_real_inverse", false)) {
    real_output = true;
    in_length = length / n2 * (n2 / 2 + 1);
  } else if (boundary != "none") {
    real_input = boundary != "packed_c2r" && boundary != "c2r_direct";
    real_output = !real_input;
    const auto real_length = boundary.ends_with("_direct") ? length : 2 * length;
    in_length = real_input ? real_length : real_length / 2 + 1;
    out_length = real_output ? real_length : real_length / 2 + 1;
  }
  const auto endpoint = [&](const char *name, int64_t width, bool real) {
    const auto pitch = spec.value(name, json());
    return TuneEndpoint{width, real ? 1 : 2, width, pitch};
  };
  const auto in = endpoint("input_axis", in_length, real_input);
  const auto out = endpoint("output_axis", out_length, real_output);
  const auto target = std::max<int64_t>(1, spec.value("batch_hint", int64_t{1}));
  auto batch = std::min(target, max_grid_blocks());
  if (prime_axis) batch = std::min({batch, kV2MaxGridYZ, max_grid_blocks() / std::max(n1, n2)});
  if (cyclic_transpose) {
    batch = std::min({batch, kV2MaxGridYZ / transpose_slices_per_batch(spec),
                      max_grid_blocks() / cyclic_transpose_blocks(spec, 16)});
  }
  if (fourstep) {
    batch = std::clamp(target / axis_lines, int64_t{1},
                       std::max<int64_t>(1, std::min(kV2MaxGridYZ, max_grid_blocks() / axis_lines)));
    if (spec.value("single_outer_batch", false)) batch = 1;
  }
  constexpr int64_t kPreferredBufferBytes = 64 * 1024 * 1024;
  const auto hard_limit = std::min(workspace_budget(kFusedFourStepWorkspaceBytes) / 2,
                                  kFusedFourStepWorkspaceBytes);
  const auto exceeds_memory = [&](int64_t lines, int64_t limit) {
    return std::max(in.capacity(lines), out.capacity(lines)) >
           limit / static_cast<int64_t>(sizeof(Scalar));
  };
  // A short prefix of a grouped axis may touch only the first group. Give
  // these samples room to include the changes in stride between groups.
  const bool grouped = in.group_pitch > 0 || out.group_pitch > 0;
  auto limit = cyclic_transpose || grouped ? hard_limit : std::min(kPreferredBufferBytes, hard_limit);
  if (exceeds_memory(1, limit) && (in.plane_lines != 0 || out.plane_lines != 0)) {
    // Reducing the number of sampled lines cannot shrink the stride within
    // one line. Keep the real pitch and time as much of one volume as fits.
    limit = hard_limit;
    if (!fourstep) batch = std::min(batch, std::max({int64_t{1}, in.plane_lines, out.plane_lines}));
  }
  while (batch > 1 && exceeds_memory(batch, limit)) batch = batch / 2 + batch % 2;

  json evaluations = json::array();
  json winner = nullptr;
  std::optional<V2CompiledKernel> best, analytic_fallback;
  double best_ratio = 1.0;
  std::string baseline_failure;
  std::optional<adaptor::Stream> bench_stream;
  std::optional<TuneMemory> buffers;
  DeviceAllocation *in_buf = nullptr, *out_buf = nullptr;
  std::vector<Scalar> poison, reference, actual;
  const ConstantTable no_roots;
  std::unique_ptr<TuneMemory> baseline_tables;
  std::function<void()> baseline_launch;
  for (const auto &config : search.at("candidates")) {
    const auto idx = evaluations.size();
    json entry = {{"index", idx}, {"config", config}, {"batch", batch}};
    std::string_view status = "compile_error";
    try {
      if (idx != 0 && expired()) {
        status = "budget_exceeded";
        throw std::runtime_error("wall-clock budget exhausted before candidate compilation");
      }
      auto candidate_command = command + " --overrides-json " + shell_quote(config.dump());
      if (idx != 0 && !budget.is_null()) {
        const auto remaining = std::max(0.001, (budget.get<double>() - elapsed()) / 1000.0);
        candidate_command = "timeout --kill-after=1s " + std::to_string(remaining) + "s " + candidate_command;
      }
      const auto meta = json::parse(run_capture_stdout(candidate_command));
      auto compiled = load_v2_kernel(meta, spec);
      const auto &kernel = *compiled.kernel;
      entry["resources"] = {{"threads", kernel.num_warps * kernel.warp_size},
                            {"num_warps", kernel.num_warps}, {"num_stages", kernel.num_stages}};
      if (!kernel.binary_dir.empty()) {
        std::ifstream metadata(std::filesystem::path(kernel.binary_dir) / (kernel.kernel_name + ".json"));
        const auto resources = json::parse(metadata, nullptr, false);
        for (auto name : {"shared", "n_regs", "n_spills"}) {
          if (resources.is_object() && resources.contains(name)) entry["resources"][name] = resources[name];
        }
      }
      if (idx != 0 && expired()) {
        status = "budget_exceeded";
        throw std::runtime_error("wall-clock budget exhausted after candidate compilation");
      }

      status = "launch_error";
      if (!bench_stream) {
        if (exceeds_memory(batch, limit)) {
          prepare_unaligned_io(compiled, spec, config, command);
          warmup_v2_kernel(compiled, meta);
          return compiled;
        }
        bench_stream.emplace();
        buffers.emplace(*bench_stream);
        std::vector<Scalar> input(in.capacity(batch));
        std::mt19937 random(0x46544654);
        for (auto &value : input) {
          value = static_cast<Scalar>(static_cast<double>(random()) / random.max() - 0.5);
        }
        poison.assign(out.capacity(batch), std::numeric_limits<Scalar>::quiet_NaN());
        actual.resize(poison.size());
        in_buf = &buffers->allocate(input.size() * sizeof(Scalar));
        out_buf = &buffers->allocate(poison.size() * sizeof(Scalar));
        in_buf->copy_from_host(input.data(), input.size() * sizeof(Scalar));
      }
      auto tables = std::make_unique<TuneMemory>(*bench_stream);
      const auto *roots = !prime_launch && compiled.requires_root_table ?
          &tables->keep(build_leaf_roots(compiled, boundary == "none" ? length : std::max(in_length, out_length),
                                      direction, dtype, tables->ordered_stream())) : &no_roots;
      adaptor::DevicePtr twiddles = 0;
      if (compiled.requires_fourstep_twiddles) {
        twiddles = tables->keep(build_fourstep_twiddles<Scalar>(
            n1, n2, compiled.fourstep_twiddle_group_size, compiled.fourstep_twiddle_stride,
            compiled.fourstep_twiddle_crt_step, direction, tables->ordered_stream())).get();
      }
      const auto rotation = cyclic_transpose
          ? std::optional(CyclicTranspose{compiled, cyclic_transpose_blocks(spec, compiled.tile_size),
                                          in.distance, out.distance, transpose_slices_per_batch(spec)})
          : std::nullopt;
      const auto launch = [&, rotation, compiled, roots, twiddles] {
        const auto stream = bench_stream->get();
        if (rotation) {
          rotation->launch(stream, in_buf->get(), out_buf->get(), batch);
        } else if (prime_launch) {
          prime_launch(compiled, *bench_stream, in_buf->get(), out_buf->get(), batch, in.distance, out.distance);
        } else {
          launch_leaf(compiled, *roots, stream, in_buf->get(), out_buf->get(),
                      fourstep ? axis_lines : batch, in.distance, out.distance, fourstep ? batch : 1,
                      twiddles, spec.value("completion_signal", false)
                                    ? std::optional<adaptor::DevicePtr>(0) : std::nullopt);
        }
      };

      out_buf->copy_from_host(poison.data(), poison.size() * sizeof(Scalar));
      launch();
      bench_stream->sync();
      out_buf->copy_to_host(actual.data(), actual.size() * sizeof(Scalar));

      status = "accuracy_error";
      long double norm = 0, delta = 0;
      const auto stride = out.index_stride();
      for (int64_t line = 0; line < batch; ++line) {
        auto offset = out.line_base(line);
        for (int64_t index = 0; index < out.length; ++index, offset += stride) {
          for (int64_t part = 0; part < out.scalar_count; ++part) {
            const auto value = actual[offset + part];
            if (!std::isfinite(value)) throw std::runtime_error("non-finite or unwritten output");
            const long double expected = idx == 0 ? value : reference[offset + part];
            const long double diff = static_cast<long double>(value) - expected;
            norm += expected * expected;
            delta += diff * diff;
          }
        }
      }
      if (norm == 0) throw std::runtime_error("zero reference norm for nonzero input");
      const double error = std::sqrt(delta / norm);
      entry["relative_l2"] = error;
      const double tolerance = std::is_same_v<Scalar, double> ? 1e-11 : 1e-4;
      if (!std::isfinite(error) || error > tolerance) {
        throw std::runtime_error("relative L2 error exceeds the precision threshold");
      }
      if (idx == 0) {
        reference = actual;
        analytic_fallback = compiled;
      }

      status = "launch_error";
      adaptor::EventTimer timer;
      const auto sample_ms = [&](const auto &submit) {
        if (idx != 0 && expired()) {
          status = "budget_exceeded";
          throw std::runtime_error("wall-clock budget exhausted before timing");
        }
        timer.start(bench_stream->get());
        submit();
        timer.stop(bench_stream->get());
        const auto sample = timer.elapsed_ms();
        if (!std::isfinite(sample) || sample <= 0) throw std::runtime_error("invalid event latency");
        return static_cast<double>(sample);
      };
      if (idx == 0) {
        baseline_tables = std::move(tables);
        baseline_launch = launch;
      }
      std::array<double, 9> samples, baselines, ratios;
      for (std::size_t i = 0; i < samples.size(); ++i) {
        if (idx != 0 && i % 2 == 0) baselines[i] = sample_ms(baseline_launch);
        samples[i] = sample_ms(launch);
        if (idx != 0 && i % 2 != 0) baselines[i] = sample_ms(baseline_launch);
        if (idx == 0) baselines[i] = samples[i];
        ratios[i] = samples[i] / baselines[i];
      }
      std::sort(samples.begin(), samples.end());
      std::sort(baselines.begin(), baselines.end());
      std::sort(ratios.begin(), ratios.end());
      const auto mid = samples.size() / 2;
      entry["ms"] = samples[mid];
      entry["baseline_ms"] = baselines[mid];
      entry["timing_repeats"] = 1;
      entry["paired_ratio"] = ratios[mid];
      entry["status"] = "ok";
      // Require both a measurable typical gain and a stable paired improvement.
      if (idx == 0 || (ratios[mid] < best_ratio && ratios[mid] < 0.97 && ratios[6] <= 1.0)) {
        best_ratio = ratios[mid];
        winner = config;
        best.emplace(std::move(compiled));
      }
    } catch (const std::exception &e) {
      if (idx != 0 && expired()) status = "budget_exceeded";
      entry["status"] = status;
      entry["message"] = e.what();
      if (idx == 0) baseline_failure = e.what();
    }
    entry["elapsed_ms"] = elapsed();
    evaluations.push_back(std::move(entry));
    if (!baseline_failure.empty() || status == "budget_exceeded") break;
  }
  baseline_tables.reset();
  buffers.reset();
  if (best) {
    try {
      prepare_unaligned_io(*best, spec, winner, command);
    } catch (const std::runtime_error &) {
      best.reset();
      winner = nullptr;
    }
  }
  const auto result = json{{"identity", search.at("identity")}, {"config", winner},
                           {"evaluations", evaluations}};
  run_capture_stdout(command + " --save-autotune-json " + shell_quote(result.dump(-1, ' ', false, json::error_handler_t::replace)));
  if (!best) {
    if (!analytic_fallback) throw PlanRejected("V2 autotune baseline failed: " + baseline_failure);
    prepare_unaligned_io(*analytic_fallback, spec, search.at("candidates").front(), command);
    return std::move(*analytic_fallback);
  }
  best->config_summary += ",autotune=online";
  return std::move(*best);
}

V2CompiledKernel tune_kernel(const json &spec, const json &search, const std::string &command,
                             TuneClock::time_point started, const TuneLaunch &prime_launch) {
  try {
    if (spec.at("dtype") == "complex128") {
      return evaluate_tune_kernel<double>(spec, search, command, started, prime_launch);
    }
    return evaluate_tune_kernel<float>(spec, search, command, started, prime_launch);
  } catch (const PlanRejected &) {
    throw;
  } catch (const std::exception &e) {
    throw PlanRejected(std::string("V2 autotune failed: ") + e.what());
  }
}

class V2IdentityNode final : public CompiledRawNode {
 public:
  V2IdentityNode(int64_t elem_bytes) : elem_bytes_(elem_bytes) {}

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    if (input == output) return FLAGFFT_SUCCESS;
    const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance : 1;
    const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : 1;
    if (in_dist == 1 && out_dist == 1) {
      adaptor::copy_device_to_device(output, input, static_cast<std::size_t>(ctx.batch * elem_bytes_),
                                     ctx.stream);
    } else {
      for (int64_t b = 0; b < ctx.batch; ++b) {
        adaptor::copy_device_to_device(output + b * out_dist * elem_bytes_,
                                       input + b * in_dist * elem_bytes_,
                                       static_cast<std::size_t>(elem_bytes_), ctx.stream);
      }
    }
    return FLAGFFT_SUCCESS;
  }

  std::string describe() const override { return "V2Identity(n=1)"; }
  bool is_single_kernel() const override { return true; }

 private:
  int64_t elem_bytes_;
};

template <typename Binding>
class PlanGraphReplay {
 public:
  using Key = Binding;

  bool launch_bound(const Key &key, adaptor::StreamHandle stream) const {
    if (!graph_ || *key_ != key) return false;
    graph_->launch(stream);
    return true;
  }

  template <typename Launch>
  bool try_replay(Key key, adaptor::StreamHandle stream, adaptor::CompletionEvent *completion,
                  Launch &&launch) {
    const auto submit_graph = [&](auto &graph) {
      if (completion) graph.launch(stream, *completion);
      else graph.launch(stream);
    };
    if (disabled_ || (key_ && *key_ != key)) return false;
    if (!key_) {
      key_ = key;
      return false;
    }
    if (graph_) {
      submit_graph(*graph_);
      return true;
    }

    auto graph = std::make_unique<adaptor::CudaGraph>();
    try {
      graph->begin_capture(stream);
    } catch (const std::exception &) {
      disabled_ = true;
      return false;
    }
    try {
      launch();
    } catch (...) {
      try {
        graph->end_capture(stream);
      } catch (const std::exception &) {
      }
      throw;
    }
    try {
      if (completion) graph->end_capture(stream, *completion);
      else graph->end_capture(stream);
    } catch (const std::exception &) {
      disabled_ = true;
      return false;
    }
    submit_graph(*graph);
    graph_ = std::move(graph);
    return true;
  }

 private:
  std::optional<Key> key_;
  std::unique_ptr<adaptor::CudaGraph> graph_;
  bool disabled_ = kernel_profiling_enabled();
};

// The single captured kernel uses fixed addresses and owns no stream-local
// scratch or completion state. Calls sharing a destination must be ordered by
// the caller, including when a stream handle or an allocation is recycled.
struct LeafGraphReplay {
  using Key = std::tuple<adaptor::StreamHandle, adaptor::DevicePtr, adaptor::DevicePtr>;

  bool launch(adaptor::StreamHandle stream, adaptor::DevicePtr input, adaptor::DevicePtr output) {
    std::lock_guard lock(mutex);
    return graph.launch_bound(Key{stream, input, output}, stream);
  }

  template <typename Launch>
  bool submit(adaptor::StreamHandle stream, adaptor::DevicePtr input, adaptor::DevicePtr output,
              Launch &&launch) {
    std::lock_guard lock(mutex);
    return graph.try_replay(Key{stream, input, output}, stream, nullptr, launch);
  }

  std::mutex mutex;
  PlanGraphReplay<Key> graph;
};

class V2LeafNode final : public CompiledRawNode {
 public:
  V2LeafNode(int64_t length,
             std::string dtype,
             V2CompiledKernel compiled,
             ConstantTable roots,
             std::optional<PlaneLayout> tensor_layout = std::nullopt,
             std::shared_ptr<CompiledRawNode> aliased_tensor = {},
             std::optional<V2CompiledKernel> disjoint = std::nullopt)
      : length_(length),
        elem_bytes_(complex_bytes_for(dtype)),
        compiled_(std::move(compiled)),
        roots_(std::move(roots)), workspace_(roots_.owns_uncached_buffer()), tensor_layout_(tensor_layout),
        aliased_tensor_(std::move(aliased_tensor)), disjoint_(std::move(disjoint)),
        batch_limit_(std::max<int64_t>(1, std::max<int64_t>(1, compiled_.kernel->batch_per_block) *
                                           (max_grid_blocks() / compiled_.blocks_per_transform))) {}

  void prepare(PreparedLeaf &out, const FlagFFTPlanDesc &desc) const {
    if (tensor_layout_ || replay_ || aliased_tensor_) return;
    prepare_leaf_grid(out, disjoint_ ? *disjoint_ : compiled_, roots_, desc, batch_limit_);
  }

  ~V2LeafNode() override {
    replay_.reset();
    workspace_.retire([this](auto stream) { roots_.release_ordered(stream); });
  }

  bool select_tensor_replay(int64_t batch, int64_t budget, bool forced, const json &device) {
    const auto &layout = *tensor_layout_;
    const auto in_bytes = layout.input.span_bytes(batch);
    const auto out_bytes = layout.output.span_bytes(batch);
    if (batch > batch_limit_ || roots_.owns_uncached_buffer() ||
        in_bytes > budget || out_bytes > budget - in_bytes) return false;

    try {
      const auto enable = [&] {
        replay_ = std::make_unique<LeafGraphReplay>();
        replay_batch_ = batch;
        return true;
      };
      if (forced) return enable();

      // Use the same decision for equivalent plans in every autotune mode.
      // A different kernel or launch configuration gets its own measurement.
      const auto key = json::array({3, device, compiled_.source_digest, compiled_.kernel->num_warps,
          compiled_.kernel->num_stages, compiled_.kernel->batch_per_block,
          compiled_.blocks_per_transform, batch, layout.input.batch_pitch, layout.output.batch_pitch}).dump();
      const auto root = default_cache_dir();
      const auto cache = root / "v2_autotune" / ("leaf_submission_" + fnv_hash_hex(key) + ".json");
      FileLock lock(root / ".locks" / (cache.stem().string() + ".lock"));
      if (std::ifstream file(cache); file) {
        const auto saved = json::parse(file, nullptr, false);
        if (saved.is_object() && saved.contains("key") && saved["key"] == key &&
            saved.contains("graph") && saved["graph"].is_boolean()) {
          return saved["graph"].get<bool>() && enable();
        }
      }

      adaptor::Stream stream;
      TuneMemory buffers(stream);
      auto &input = buffers.allocate(in_bytes);
      auto &output = buffers.allocate(out_bytes);
      input.zero_ordered(stream.get());
      stream.sync();
      const auto direct = [&] {
        launch_leaf(compiled_, roots_, stream.get(), input.get(), output.get(), batch,
                    layout.input.batch_pitch, layout.output.batch_pitch);
      };
      LeafGraphReplay probe;
      direct();
      stream.sync();
      probe.submit(stream.get(), input.get(), output.get(), direct);
      if (!probe.submit(stream.get(), input.get(), output.get(), direct)) return false;

      const auto graph = [&] { probe.launch(stream.get(), input.get(), output.get()); };
      for (int i = 0; i < 10; ++i) {
        direct();
        graph();
      }
      stream.sync();
      adaptor::EventTimer timer;
      const auto measure = [&](const auto &submit) {
        timer.start(stream.get());
        submit();
        timer.stop(stream.get());
        return timer.elapsed_ms();
      };
      std::array<float, 191> direct_ms, graph_ms;
      for (std::size_t i = 0; i < direct_ms.size(); ++i) {
        // Reading the stop event isolates each launch. Alternate order to
        // balance frequency and host wake-up effects.
        if (i % 2 == 0) direct_ms[i] = measure(direct);
        graph_ms[i] = measure(graph);
        if (i % 2 != 0) direct_ms[i] = measure(direct);
      }
      const auto valid = [](const auto &samples) {
        return std::all_of(samples.begin(), samples.end(),
                           [](float ms) { return std::isfinite(ms) && ms > 0; });
      };
      if (!valid(direct_ms) || !valid(graph_ms)) return false;
      std::sort(direct_ms.begin(), direct_ms.end());
      std::sort(graph_ms.begin(), graph_ms.end());
      const auto direct_median = direct_ms[direct_ms.size() / 2];
      const auto graph_median = graph_ms[graph_ms.size() / 2];
      // Require enough improvement in both the typical and faster samples
      // to absorb replay's more variable submission latency.
      // The upper quartile also catches replay entering that mode more often.
      const auto lower_quartile = direct_ms.size() / 4;
      const auto upper_quartile = 3 * direct_ms.size() / 4;
      constexpr float replay_ratio_limit = 0.93f;
      const bool use_graph = graph_median < replay_ratio_limit * direct_median &&
          graph_ms[lower_quartile] < replay_ratio_limit * direct_ms[lower_quartile] &&
          graph_ms[upper_quartile] <= direct_ms[upper_quartile];
      std::filesystem::create_directories(cache.parent_path());
      const auto temp = cache.string() + ".tmp";
      {
        std::ofstream file(temp);
        file << json{{"key", key}, {"direct_ms", direct_median}, {"graph_ms", graph_median},
            {"direct_lower_quartile_ms", direct_ms[lower_quartile]},
            {"graph_lower_quartile_ms", graph_ms[lower_quartile]},
            {"direct_upper_quartile_ms", direct_ms[upper_quartile]},
            {"graph_upper_quartile_ms", graph_ms[upper_quartile]}, {"graph", use_graph}} << '\n';
        file.close();
        if (!file) throw std::runtime_error("unable to save leaf submission timings");
      }
      std::filesystem::rename(temp, cache);
      return use_graph && enable();
    } catch (const std::exception &) {
      // Keep direct launch available if probing or caching fails.
      return false;
    }
  }

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      if (input == output && aliased_tensor_) return aliased_tensor_->execute(input, output, ctx);
      const bool can_replay = replay_ && ctx.stream && input != output && ctx.batch == replay_batch_;
      if (can_replay && replay_->launch(ctx.stream, input, output)) return FLAGFFT_SUCCESS;
      if (tensor_layout_ && !tensor_layout_->accepts(input, output, ctx.batch)) {
        return FLAGFFT_INVALID_VALUE;
      }
      const int64_t in_dist = tensor_layout_ ? tensor_layout_->input.batch_pitch
                                            : ctx.input_distance > 0 ? ctx.input_distance : length_;
      const int64_t out_dist = tensor_layout_ ? tensor_layout_->output.batch_pitch
                                             : ctx.output_distance > 0 ? ctx.output_distance : length_;
      if (can_replay && replay_->submit(ctx.stream, input, output, [&] {
            launch_leaf(compiled_, roots_, ctx.stream, input, output, ctx.batch, in_dist, out_dist);
          })) return FLAGFFT_SUCCESS;

      const V2CompiledKernel *selected = &compiled_;
      int64_t limit = batch_limit_;
      if (disjoint_ && input != output) {
        const PlaneLayout placement {{length_, length_, in_dist, elem_bytes_},
                                     {length_, length_, out_dist, elem_bytes_}};
        if (placement.accepts(input, output, ctx.batch)) {
          selected = &*disjoint_;
          limit = std::min(limit, max_grid_blocks() / selected->blocks_per_transform);
        }
      }

      const int64_t in_stride = in_dist * (tensor_layout_ ? tensor_layout_->input.element_bytes : elem_bytes_);
      const int64_t out_stride = out_dist * (tensor_layout_ ? tensor_layout_->output.element_bytes : elem_bytes_);
      workspace_.submit(ctx.stream, {}, [&](const auto &) {
        for (int64_t offset = 0; offset < ctx.batch; offset += limit) {
          const int64_t chunk = std::min(limit, ctx.batch - offset);
          const adaptor::DevicePtr in_ptr = input + offset * in_stride;
          const adaptor::DevicePtr out_ptr = output + offset * out_stride;
          launch_leaf(*selected, roots_, ctx.stream, in_ptr, out_ptr, chunk, in_dist, out_dist);
        }
      });
      return FLAGFFT_SUCCESS;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] Leaf execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    std::ostringstream oss;
    if (tensor_layout_) {
      oss << "V2FusedTensor(n=" << length_ << ", workspace=0B, blocks_per_transform="
          << compiled_.blocks_per_transform << ", submission=" << (replay_ ? "graph" : "direct")
          << ", " << compiled_.describe() << ")";
    } else {
      oss << "V2Leaf(n=" << length_ << ", " << compiled_.describe();
      if (disjoint_) oss << ", disjoint_axis=[" << disjoint_->describe() << "]";
      oss << ")";
    }
    return oss.str();
  }

  bool is_single_kernel() const override { return !aliased_tensor_; }

 private:
  int64_t length_;
  int64_t elem_bytes_;
  V2CompiledKernel compiled_;
  ConstantTable roots_;
  NodeWorkspace<0> workspace_;
  std::optional<PlaneLayout> tensor_layout_;
  std::shared_ptr<CompiledRawNode> aliased_tensor_;
  std::optional<V2CompiledKernel> disjoint_;
  const int64_t batch_limit_;
  std::unique_ptr<LeafGraphReplay> replay_;
  int64_t replay_batch_ = 0;
};

enum class FourStepIO { Complex, RealForward, RealInverse };

bool has_large_exchange_tiles(const json &caps) {
  const auto wave = caps.value("warp_size", int64_t{1});
  // Budget eight square wave tiles of complex doubles in shared memory.
  return wave == 32 && caps.value("supports_tle_smem", false) &&
         caps.value("supports_smem_swizzle", false) && caps.value("supports_packed_u64_io", false) &&
         caps.value("max_dynamic_shared_memory", int64_t{0}) >= 8 * wave * wave * 16;
}

constexpr int64_t kPrimeDirectLimit = 64;

std::complex<double> prime_phase(int64_t index, int64_t length, int64_t sign) {
  const long double angle = sign * std::numbers::pi_v<long double> *
                            static_cast<long double>(index) / static_cast<long double>(length);
  return {static_cast<double>(std::cos(angle)), static_cast<double>(std::sin(angle))};
}

template <typename Scalar, typename Value>
ConstantTable upload_prime_table(adaptor::Stream &init, int64_t count, Value value) {
  std::vector<Scalar> host(static_cast<std::size_t>(2 * count));
  for (int64_t i = 0; i < count; ++i) {
    const auto z = value(i);
    host[2 * i] = static_cast<Scalar>(z.real());
    host[2 * i + 1] = static_cast<Scalar>(z.imag());
  }
  return upload_table(host, &init);
}

struct PrimeTables {
  ConstantTable roots_row;
  ConstantTable roots_col;
  ConstantTable boundary;  // Chirp or Rader index pairs.
  ConstantTable spectrum;
  ConstantTable twiddle;

  // Scalar-pair and real-matrix direct candidates can coexist during tuning.
  const ConstantTable &direct_roots(const V2CompiledKernel &kernel) const {
    return kernel.vector_io && !kernel.prefetched_direct ? roots_col : roots_row;
  }

  void release(adaptor::StreamHandle stream) {
    for (auto *table : {&roots_row, &roots_col, &boundary, &spectrum, &twiddle}) {
      table->release_ordered(stream);
    }
  }

  bool owns_uncached_buffers() const {
    for (const auto *table : {&roots_row, &roots_col, &boundary, &spectrum, &twiddle}) {
      if (table->owns_uncached_buffer()) return true;
    }
    return false;
  }

  std::size_t bytes() const {
    return roots_row.size() + roots_col.size() + boundary.size() +
           spectrum.size() + twiddle.size();
  }
};

// Unnormalized forward radix-2 host FFT used only during plan construction.
void prime_host_fft(std::vector<std::complex<double>> &data) {
  const auto n = static_cast<int64_t>(data.size());
  for (int64_t j = 1, reversed = 0; j < n; ++j) {
    int64_t bit = n / 2;
    while ((reversed & bit) != 0) {
      reversed ^= bit;
      bit /= 2;
    }
    reversed ^= bit;
    if (j < reversed) std::swap(data[j], data[reversed]);
  }
  for (int64_t span = 2; span <= n; span *= 2) {
    for (int64_t j = 0; j < span / 2; ++j) {
      const auto root = prime_phase(2 * j, span, -1);
      for (int64_t start = 0; start < n; start += span) {
        const auto left = start + j;
        const auto right = left + span / 2;
        const auto even = data[left];
        const auto odd = data[right] * root;
        data[left] = even + odd;
        data[right] = even - odd;
      }
    }
  }
}

template <typename Scalar>
PrimeTables build_prime_tables(int64_t n, int64_t m, int64_t n1, int64_t n2,
                               const std::string &direction, adaptor::Stream *stream = nullptr) {
  std::optional<adaptor::Stream> owned_stream;
  auto &init = stream ? *stream : owned_stream.emplace();
  const int64_t sign = direction == "inverse" ? 1 : -1;
  PrimeTables tables;
  std::vector<std::complex<double>> chirp(static_cast<std::size_t>(n));
  std::vector<std::complex<double>> spectrum(static_cast<std::size_t>(m));
  chirp[0] = spectrum[0] = {1.0, 0.0};
  for (int64_t t = 1; t < n; ++t) {
    chirp[t] = prime_phase((t * t) % (2 * n), n, sign);
    spectrum[t] = spectrum[m - t] = std::conj(chirp[t]);
  }
  prime_host_fft(spectrum);
  tables.boundary = upload_prime_table<Scalar>(init, n, [&](int64_t t) { return chirp[t]; });
  const double scale = 1.0 / static_cast<double>(m);
  tables.spectrum = upload_prime_table<Scalar>(init, m, [&](int64_t i) {
    const auto natural = n2 == 1 ? i : (i % n2) * n1 + i / n2;
    return spectrum[natural] * scale;
  });
  const auto roots = [&init](int64_t axis) {
    return upload_prime_table<Scalar>(init, axis, [axis](int64_t k) {
      return prime_phase(2 * k, axis, -1);
    });
  };
  tables.roots_row = roots(n1);
  if (n2 > 1) {
    if (n2 != n1) tables.roots_col = roots(n2);
    tables.twiddle = upload_prime_table<Scalar>(init, m, [&](int64_t i) {
      return prime_phase(2 * (i / n2) * (i % n2), m, -1);
    });
  }
  return tables;
}

// The caller limits n to the single-CTA range, so products fit int64_t.
int64_t prime_mod_power(int64_t base, int64_t exponent, int64_t mod) {
  int64_t out = 1;
  for (; exponent > 0; exponent /= 2) {
    if (exponent % 2) out = out * base % mod;
    base = base * base % mod;
  }
  return out;
}

std::vector<int64_t> rader_permutation(int64_t n) {
  const auto m = n - 1;
  auto remaining = m;
  std::vector<int64_t> divisors;
  for (int64_t d = 2; d <= remaining / d; ++d) {
    if (remaining % d != 0) continue;
    divisors.push_back(d);
    do {
      remaining /= d;
    } while (remaining % d == 0);
  }
  if (remaining > 1) divisors.push_back(remaining);
  int64_t generator = 2;
  const auto fails = [&](int64_t d) { return prime_mod_power(generator, m / d, n) == 1; };
  while (generator < n && std::any_of(divisors.begin(), divisors.end(), fails)) ++generator;
  if (generator == n) throw std::invalid_argument("Rader requires a prime transform length");
  std::vector<int64_t> order(static_cast<std::size_t>(m));
  int64_t power = 1;
  for (auto &index : order) {
    index = power;
    power = power * generator % n;
  }
  return order;
}

template <typename Scalar>
PrimeTables build_rader_tables(int64_t n, const std::string &direction, adaptor::Stream *stream = nullptr) {
  std::optional<adaptor::Stream> owned_stream;
  auto &init = stream ? *stream : owned_stream.emplace();
  PrimeTables tables;
  const int64_t sign = direction == "inverse" ? 1 : -1;
  const auto m = n - 1;
  const auto order = rader_permutation(n);
  tables.boundary = upload_prime_table<Scalar>(init, m, [&](int64_t j) {
    // Read x[g^-j] and write the convolution at output g^j.
    return std::complex<double>(static_cast<double>(order[(m - j) % m]),
                                static_cast<double>(order[j]));
  });
  std::vector<std::complex<double>> phases(static_cast<std::size_t>(m));
  std::vector<std::complex<double>> b(static_cast<std::size_t>(m));
  for (int64_t j = 0; j < m; ++j) {
    phases[j] = prime_phase(2 * j, m, -1);
    b[j] = prime_phase(2 * order[j], n, sign);
  }
  tables.roots_row = upload_prime_table<Scalar>(init, m, [&](int64_t k) { return phases[k]; });
  tables.spectrum = upload_prime_table<Scalar>(init, m, [&](int64_t k) {
    std::complex<long double> sum {};
    int64_t phase = 0;
    for (const auto &value : b) {
      sum += std::complex<long double>(value) * std::complex<long double>(phases[phase]);
      phase += k;
      if (phase >= m) phase -= m;
    }
    return sum / static_cast<long double>(m);
  });
  return tables;
}

template <typename Record = std::nullptr_t>
void launch_prime_stage(const V2CompiledKernel &compiled, const PrimeTables &tables, bool direct,
                        std::size_t stage, adaptor::StreamHandle stream, adaptor::DevicePtr input,
                        adaptor::DevicePtr output, int64_t gx, int64_t gy, int64_t count,
                        int64_t in_dist, int64_t out_dist, bool non_aliasing = false, Record edge = nullptr) {
  auto &kernel = compiled.for_buffers(input, output);
  const auto src = JitKernelArg::device(input);
  const auto dst = JitKernelArg::device(output);
  const auto batch = JitKernelArg::i32(static_cast<int32_t>(count));
  const auto idist = JitKernelArg::i64(in_dist);
  const auto odist = JitKernelArg::i64(out_dist);
  const auto emit = [&](const auto &args) {
    if constexpr (!std::is_null_pointer_v<Record>) edge->list.append(kernel, edge->src, edge->dst, args, gx, gy, 1);
    else kernel.launch_args(stream, args, gx, gy, 1);
  };
  if (direct) {
    if (compiled.requires_root_table) {
      const std::array args{src, dst, JitKernelArg::device(tables.direct_roots(compiled).get()),
                            batch, idist, odist, JitKernelArg::i32(non_aliasing)};
      emit(args);
    } else {
      emit(std::array{src, dst, batch, idist, odist});
    }
    return;
  }
  const auto roots = stage == 1 && tables.roots_col.size() > 0 ?
                     tables.roots_col.get() : tables.roots_row.get();
  emit(std::array{src, dst, JitKernelArg::device(roots), JitKernelArg::device(tables.boundary.get()),
                  JitKernelArg::device(tables.spectrum.get()), JitKernelArg::device(tables.twiddle.get()),
                  batch, idist, odist});
}

class V2PrimeNode final : public CompiledRawNode {
 public:
  V2PrimeNode(int64_t n, int64_t m, int64_t n1, int64_t n2, int64_t batch,
              int64_t elem_bytes, int64_t chunk, FourStepIO io, bool rader,
              std::vector<V2CompiledKernel> stages, PrimeTables tables, bool external_scratch = false,
              bool real_pair = false, std::optional<V2CompiledKernel> unpack = std::nullopt)
      : n_(n), m_(m), n1_(n1), n2_(n2), batch_(batch), elem_bytes_(elem_bytes),
        chunk_(chunk), io_(io), rader_(rader), real_pair_(real_pair), stages_(std::move(stages)), tables_(std::move(tables)),
        unpack_(std::move(unpack)), owns_uncached_buffers_(tables_.owns_uncached_buffers()),
        workspace_(!external_scratch && (stages_.size() > 1 || owns_uncached_buffers_),
                   !external_scratch && !owns_uncached_buffers_) {}

  void prepare(PreparedLeaf &out, const FlagFFTPlanDesc &desc) const {
    if (owns_uncached_buffers_ || batch_ != desc.batch || batch_ > chunk_ ||
        !stages_.front().kernel->direct_launch || stages_.size() > 3) return;
    const auto tiles = transform_count(batch_);
    const auto bytes = static_cast<std::size_t>(tiles * scratch_per_line());
    if (!can_prepare_sequence(bytes)) return;
    if (stages_.size() == 1 && (stages_.front().vector_io || stages_.front().prefetched_direct || unpack_)) return;
    auto seq = std::make_shared<StreamSequence>(bytes, unpack_ ? tiles * m_ * elem_bytes_ : 0);
    launch_lines(nullptr, 0, 0, 0, batch_, desc.idist, desc.odist, seq.get());
    if (seq->valid && seq->count == launches()) out.sequence = std::move(seq);
  }

  ~V2PrimeNode() override {
    workspace_.retire([this](auto stream) { tables_.release(stream); });
  }

  std::string axis_description() const {
    const auto name = m_ == 0 ? "PrimeDirect" : rader_ ? "RaderLeaf" :
                      stages_.size() == 2 ? "BluesteinSplitLeaf" :
                      n2_ == 1 ? "BluesteinLeaf" : "BluesteinFourStep";
    return std::string(name) + "(n=" + std::to_string(n_) + ")";
  }

  int64_t line_limit() const {
    return n2_ == 1
        ? std::min<int64_t>(std::numeric_limits<int32_t>::max(), max_grid_blocks() *
                           (stages_.size() == 2 ? std::min(pack(0), pack(1)) : pack(0)))
        : std::min(kV2MaxGridYZ, max_grid_blocks() / std::max(n1_, n2_));
  }

  int64_t scratch_per_line() const { return stages_.size() == 1 ? 0 : (m_ + (unpack_ ? n_ : 0)) * elem_bytes_; }
  int64_t launches() const { return static_cast<int64_t>(stages_.size()) + unpack_.has_value(); }
  std::string axis_source_digest() const {
    auto stages = json::array();
    for (const auto &stage : stages_) stages.push_back(stage.launch_fingerprint());
    return stages.dump();
  }
  void release_tables(adaptor::StreamHandle stream) { tables_.release(stream); }
  bool owns_uncached_tables() const { return owns_uncached_buffers_; }

  template <typename Record = std::nullptr_t>
  void launch_lines(adaptor::StreamHandle stream, adaptor::DevicePtr src, adaptor::DevicePtr scratch,
                    adaptor::DevicePtr dst, int64_t lines, int64_t in_dist, int64_t out_dist,
                    Record record = nullptr) const {
    using P = PreparedSequence;
    const auto tiles = transform_count(lines);
    const auto packed = unpack_ ? P::Side : P::Output;
    const auto packed_dist = unpack_ ? n_ : out_dist;
    const adaptor::DevicePtr addresses[] = {src, dst, scratch, unpack_ ? scratch + tiles * m_ * elem_bytes_ : 0};
    // The same schedule emits either typed descriptors or immediate launches.
    const auto emit = [&](std::size_t index, P::Buffer from, P::Buffer to, int64_t gx, int64_t gy,
                          int64_t input_pitch, int64_t output_pitch) {
      if constexpr (!std::is_null_pointer_v<Record>) {
        const RecordEdge edge{*record, from, to};
        launch_prime_stage(stages_[index], tables_, m_ == 0, index, stream, addresses[from], addresses[to],
                           gx, gy, lines, input_pitch, output_pitch, true, &edge);
      } else {
        launch(index, stream, addresses[from], addresses[to], gx, gy, lines, input_pitch, output_pitch);
      }
    };
    if (stages_.size() == 1) {
      emit(0, P::Input, P::Output, ceil_div(lines, pack(0)), 1, in_dist, out_dist);
      return;
    }
    if (stages_.size() == 2) {
      emit(0, P::Input, P::Scratch, ceil_div(tiles, pack(0)), 1, in_dist, m_);
      emit(1, P::Scratch, packed, ceil_div(tiles, pack(1)), 1, m_, packed_dist);
    } else {
      emit(0, P::Input, P::Scratch, ceil_div(n2_, pack(0)), tiles, in_dist, out_dist);
      emit(1, P::Scratch, P::Scratch, ceil_div(n1_, pack(1)), tiles, in_dist, out_dist);
      emit(2, P::Scratch, packed, ceil_div(n2_, pack(2)), tiles, in_dist, packed_dist);
    }
    if (unpack_) {
      const std::array args{JitKernelArg::device(addresses[packed]), JitKernelArg::device(dst),
          JitKernelArg::i32(static_cast<int32_t>(lines)), JitKernelArg::i64(n_), JitKernelArg::i64(out_dist)};
      const auto blocks = ceil_div(n_ / 2 + 1, unpack_->block_size);
      if constexpr (!std::is_null_pointer_v<Record>) record->append(*unpack_->kernel, packed, P::Output, args, blocks, tiles, 1);
      else unpack_->kernel->launch_args(stream, args, blocks, tiles, 1);
    }
  }

  flagfftResult execute(adaptor::DevicePtr input, adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const bool real_in = io_ == FourStepIO::RealForward;
      const bool real_out = io_ == FourStepIO::RealInverse;
      const int64_t half = n_ / 2 + 1;
      auto in_dist = ctx.input_distance;
      auto out_dist = ctx.output_distance;
      if (input == output) {
        if (real_in && in_dist == n_) in_dist = 2 * half;
        if (real_out && out_dist == n_) out_dist = 2 * half;
      }
      const auto in_bytes = real_in ? elem_bytes_ / 2 : elem_bytes_;
      const auto out_bytes = real_out ? elem_bytes_ / 2 : elem_bytes_;
      if (input == output && ctx.batch > 1 && in_dist * in_bytes != out_dist * out_bytes) {
        return FLAGFFT_NOT_SUPPORTED;
      }

      if (m_ == 0) {
        const auto dense = stages_.front().requires_root_table;
        bool non_aliasing = false;
        // Only the pair-based kernels consume the disjoint-buffer hint.
        if (dense && input != output && (!stages_.front().vector_io || stages_.front().prefetched_direct)) {
          const auto read_extent = real_out ? half : n_;
          const auto write_extent = real_in ? half : n_;
          const PlaneLayout placement {{read_extent, read_extent, in_dist, in_bytes},
                                       {write_extent, write_extent, out_dist, out_bytes}};
          non_aliasing = in_dist >= read_extent && out_dist >= write_extent &&
                         placement.accepts(input, output, ctx.batch);
        }
        if (stages_.front().prefetched_direct &&
            ((input != output && !non_aliasing) ||
             (ctx.batch > 1 && (in_dist < n_ || out_dist < n_)))) {
          return FLAGFFT_NOT_SUPPORTED;
        }
        const auto submit = [&] {
          return execute_chunks(input, output, ctx, chunk_, in_dist * in_bytes, out_dist * out_bytes,
                                [&](auto src, auto dst, const auto &sub) {
            launch(0, sub.stream, src, dst, ceil_div(sub.batch, pack(0)), 1,
                   sub.batch, in_dist, out_dist, non_aliasing);
            return FLAGFFT_SUCCESS;
          });
        };
        if (!dense || !owns_uncached_buffers_) return submit();
        flagfftResult result = FLAGFFT_SUCCESS;
        workspace_.submit(ctx.stream, {0}, [&](const auto &) { result = submit(); });
        return result;
      }

      const auto submit = [&](adaptor::DevicePtr scratch) {
        return execute_chunks(input, output, ctx, chunk_, in_dist * in_bytes, out_dist * out_bytes,
                              [&](auto src, auto dst, const auto &sub) {
          launch_lines(sub.stream, src, scratch, dst, sub.batch, in_dist, out_dist);
          return FLAGFFT_SUCCESS;
        });
      };
      const bool fused = stages_.size() == 1;
      if (fused && !owns_uncached_buffers_) return submit(0);
      const auto bytes = static_cast<std::size_t>(transform_count(chunk_) * scratch_per_line());
      flagfftResult result = FLAGFFT_SUCCESS;
      workspace_.submit(ctx.stream, {bytes}, [&](const auto &buffers) {
        result = submit(buffers[0]);
      });
      return result;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] Prime execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    const auto kind = m_ == 0 ? "V2PrimeDirect" : rader_ ? "V2RaderLeaf" :
                      stages_.size() == 2 ? "V2BluesteinSplitLeaf" :
                      n2_ == 1 ? "V2BluesteinLeaf" : "V2BluesteinFourStep";
    std::ostringstream out;
    out << kind << "(n=" << n_ << ", m=" << m_ << ", factors=" << n1_ << "x" << n2_
        << ", persistent_bytes=" << tables_.bytes()
        << ", batch_chunk=" << chunk_
        << ", workspace_bytes=" << transform_count(chunk_) * scratch_per_line()
        << ", launches_per_chunk=" << launches()
        << ", launches=" << launches() * ceil_div(batch_, chunk_);
    if (real_pair_) out << ", real_pair=2";
    for (const auto &stage : stages_) out << ", [" << stage.describe() << "]";
    if (unpack_) out << ", [" << unpack_->describe() << "]";
    out << ")";
    return out.str();
  }

 private:
  int64_t transform_count(int64_t lines) const { return real_pair_ ? ceil_div(lines, 2) : lines; }

  int64_t pack(std::size_t stage) const { return stages_[stage].kernel->batch_per_block; }

  void launch(std::size_t stage, adaptor::StreamHandle stream, adaptor::DevicePtr input,
              adaptor::DevicePtr output, int64_t gx, int64_t gy, int64_t count,
              int64_t in_dist, int64_t out_dist, bool non_aliasing = false) const {
    launch_prime_stage(stages_[stage], tables_, m_ == 0, stage, stream, input, output,
                       gx, gy, count, in_dist, out_dist, non_aliasing);
  }

  int64_t n_, m_, n1_, n2_, batch_, elem_bytes_, chunk_;
  FourStepIO io_;
  bool rader_, real_pair_;
  std::vector<V2CompiledKernel> stages_;
  PrimeTables tables_;
  std::optional<V2CompiledKernel> unpack_;
  bool owns_uncached_buffers_;
  NodeWorkspace<1> workspace_;
};

json axis_spec(const AxisPitch &axis) {
  json out = {{"lines", axis.lines}, {"row_pitch", axis.row_pitch},
              {"plane_pitch", axis.plane_pitch}, {"transposed", axis.transposed}};
  if (axis.inner_lines > 0) {
    out["inner_lines"] = axis.inner_lines;
    out["group_pitch"] = axis.group_pitch;
  }
  if (axis.slice_shift > 0) out["slice_shift"] = axis.slice_shift;
  if (axis.real_pair_stride > 0) out["real_pair_stride"] = axis.real_pair_stride;
  if (axis.valid_inner_lines > 0) out["valid_inner_lines"] = axis.valid_inner_lines;
  return out;
}

std::shared_ptr<V2PrimeNode> compile_prime(
    const FlagFFTPlanDesc &desc, FourStepIO io, const std::string &direction,
    const std::string &dtype, int64_t budget, const AxisEndpoints *endpoints = nullptr) {
  const int64_t n = desc.n[0];
  const auto elem_bytes = complex_bytes_for(dtype);
  const char *boundary = io == FourStepIO::RealForward ? "real_forward" :
                         io == FourStepIO::RealInverse ? "real_inverse" : "complex";
  int64_t m = ceil_power_of_two(2 * n - 1);
  int64_t n1 = m;
  int64_t n2 = 1;
  int64_t chunk = std::min(desc.batch, max_grid_blocks());
  auto spec = json{{"length", n}, {"direction", direction}, {"dtype", dtype},
                   {"batch_hint", desc.batch}, {"prime_io", boundary}};
  std::optional<PrimeTables> tables;
  const auto get_tables = [&](bool direct, bool rader, int64_t conv, adaptor::Stream *stream = nullptr) -> PrimeTables & {
    if (!tables) {
      if (direct) {
        tables.emplace();
      } else if (rader) {
        tables.emplace(dtype == "complex128" ? build_rader_tables<double>(n, direction, stream) :
                                               build_rader_tables<float>(n, direction, stream));
      } else {
        tables.emplace(dtype == "complex128" ? build_prime_tables<double>(n, conv, n1, n2, direction, stream) :
                                               build_prime_tables<float>(n, conv, n1, n2, direction, stream));
      }
    }
    return *tables;
  };
  const auto direct_coefficients = [&](PrimeTables &coeffs, const V2CompiledKernel &kernel, adaptor::Stream *init) {
    if (coeffs.direct_roots(kernel).size() > 0) return;
    const int64_t sign = direction == "inverse" ? 1 : -1;
    if (kernel.vector_io && !kernel.prefetched_direct) {
      // Embed the complex basis in a real matrix with both word axes
      // interleaved. One reduction then produces the final user layout.
      const bool real_in = io == FourStepIO::RealForward;
      const bool real_out = io == FourStepIO::RealInverse;
      const auto inputs = real_out ? n / 2 + 1 : n;
      const auto outputs = real_in ? n / 2 + 1 : n;
      const auto cols = ceil_power_of_two(inputs * (real_in ? 1 : 2));
      const auto rows = ceil_power_of_two(outputs * (real_out ? 1 : 2));
      std::vector<float> host(static_cast<std::size_t>(rows * cols), 0.0f);
      for (int64_t k = 0; k < outputs; ++k) {
        for (int64_t j = 0; j < inputs; ++j) {
          const auto phase = prime_phase(2 * ((j * k) % n), n, sign);
          const bool edge = real_out && (j == 0 || 2 * j == n);
          const auto weight = real_out && !edge ? 2.0 : 1.0;
          auto *entry = host.data() + k * (real_out ? 1 : 2) * cols + j * (real_in ? 1 : 2);
          entry[0] = static_cast<float>(weight * phase.real());
          if (!real_in && !edge) entry[1] = static_cast<float>(-weight * phase.imag());
          if (!real_out && !(real_in && (k == 0 || 2 * k == n))) entry[cols] = static_cast<float>(phase.imag());
          if (!real_in && !real_out) entry[cols + 1] = entry[0];
        }
      }
      coeffs.roots_col = upload_table(host, init);
      return;
    }
    const auto width = ceil_power_of_two(n);
    const auto values = [&]<typename Scalar>() {
      std::vector<Scalar> host(static_cast<std::size_t>(2 * width * width));
      for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < n; ++k) {
          const auto phase = prime_phase(2 * ((j * k) % n), n, sign);
          host[j * width + k] = static_cast<Scalar>(phase.real());
          host[width * width + j * width + k] = static_cast<Scalar>(phase.imag());
        }
      }
      return upload_table(host, init);
    };
    coeffs.roots_row = dtype == "complex128" ? values.operator()<double>() : values.operator()<float>();
  };
  const auto compile = [&](const char *kind) {
    spec["kind"] = kind;
    auto stage = spec;
    if (endpoints) {
      if (stage["kind"] != "bluestein_pointwise_col" && stage["kind"] != "bluestein_finish_row")
        stage["input_axis"] = axis_spec(endpoints->input);
      if (stage["kind"] != "bluestein_pointwise_col" && stage["kind"] != "bluestein_prepare_row")
        stage["output_axis"] = axis_spec(endpoints->output);
    }
    if (endpoints && desc.rank == 2 && stage["kind"] == "prime_leaf" &&
        wide_plane_exchange(json::parse(adaptor::device_capabilities_json())) &&
        (endpoints->input.transposed || endpoints->output.transposed)) {
      stage["plane_prime_columns"] = true;
    }
    if (endpoints && desc.rank == 3 && stage["kind"] == "prime_rader" &&
        endpoints->input.transposed && endpoints->output.transposed &&
        endpoints->input.lines == endpoints->output.lines && endpoints->input.lines < desc.batch) {
      stage["volume_prime_axis"] = true;
    }
    const bool direct = stage["kind"] == "prime_direct";
    const bool rader = stage["kind"] == "prime_rader";
    std::optional<bool> ordered_direct;
    const bool prepare = stage["kind"] == "bluestein_prepare_row";
    const bool pointwise = stage["kind"] == "bluestein_pointwise_col";
    const bool finish = stage["kind"] == "bluestein_finish_row";
    const TuneLaunch trial = [&](const auto &compiled, auto &stream, auto input, auto output,
                  auto count, auto in_dist, auto out_dist) {
      auto &coeffs = get_tables(direct, rader, stage.value("conv_length", int64_t{0}), &stream);
      const bool dense = direct && compiled.requires_root_table;
      if (dense) {
        if (!ordered_direct) ordered_direct = adaptor::supports_ordered_memory();
        direct_coefficients(coeffs, compiled, *ordered_direct ? &stream : nullptr);
      }
      const bool axis = prepare || pointwise || finish;
      const auto grid_x = ceil_div(pointwise ? n1 : axis ? n2 : count, compiled.kernel->batch_per_block);
      const auto tiles = stage.value("prime_real_pair", false) ? ceil_div(count, 2) : count;
      launch_prime_stage(compiled, coeffs, direct, pointwise ? 1 : finish ? 2 : 0,
                         stream.get(), input, output, grid_x, axis ? tiles : 1, count,
                         in_dist, out_dist, true);
    };
    // Paired forward stages use a full complex scratch output. The
    // unpaired trial describes the public compact output instead.
    if (stage.value("prime_real_pair", false) && io == FourStepIO::RealForward) {
      return compile_v2_kernel(stage, desc.device_arch, V2Mode::Slice3);
    }
    return compile_v2_kernel(stage, desc.device_arch, V2Mode::Slice3, trial);
  };
  std::vector<V2CompiledKernel> stages;
  bool rader = false;
  if (n <= kPrimeDirectLimit) {
    try {
      stages.push_back(compile("prime_direct"));
      m = n1 = 0;
    } catch (const PrimeCapacityError &) {
      // Try the Bluestein leaf if the DirectDFT reduction does not fit.
    }
  }
  if (m != 0 && !adaptor::supports_ordered_memory()) {
    throw PrimeCapacityError("Prime convolution requires stream-ordered device memory");
  }
  // If Rader needs an odd codelet wider than a live pair, try a
  // resident binary convolution before committing to that exchange.
  if (stages.empty() && !endpoints && m <= kMaxPower2LeafLength && dtype == "complex64") {
    const auto caps = json::parse(adaptor::device_capabilities_json());
    const auto wave = caps.value("warp_size", int64_t{1});
    const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
    if (prefers_local_axis(caps) && desc.batch < caps.value("multiprocessor_count", int64_t{1})
        && m * elem_bytes >= wave * registers &&
        2 * m * elem_bytes <= caps.value("max_dynamic_shared_memory", int64_t{0})) {
      auto residue = n - 1;
      const auto limit = std::min<int64_t>(8, registers / (2 * elem_bytes));
      for (int64_t digit = 2; digit <= limit; ++digit) {
        while (residue > 1 && residue % digit == 0) residue /= digit;
        // After stripping the binary digits, more than one odd butterfly
        // needs another indexed exchange in the Rader permutation.
        if (digit == 2 && residue > limit && short_static_exchange(caps)) break;
      }
      if (residue > 1) {
        spec["conv_length"] = m;
        try {
          stages.push_back(compile("prime_leaf"));
        } catch (const PrimeCapacityError &) {
          // The ordinary convolution choices still apply.
        }
      }
    }
  }
  // A large prime can still fit a single CTA when its multiplicative
  // group is smooth. Ask the generator to check the mixed digit layout
  // only if the padded permutation can reside in local storage.
  if (stages.empty() && !endpoints && desc.rank == 1 && io == FourStepIO::Complex &&
      dtype == "complex64" && m > kMaxPower2LeafLength && desc.batch > 1 &&
      autotune_mode_v2() == "off" && is_prime_length(n)) {
    const auto caps = json::parse(adaptor::device_capabilities_json());
    const auto tile = ceil_power_of_two(n - 1) * elem_bytes;
    const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
    if (prefers_local_axis(caps) && caps.value("warp_size", 32) > 32 &&
        tile <= local && local < 2 * tile && 2 * desc.batch >= caps.value("multiprocessor_count", 1)) {
      spec["conv_length"] = n - 1;
      spec["preflight_launch"] = true;
      try {
        stages.push_back(compile("prime_rader"));
        m = n1 = n - 1;
        rader = true;
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("resident Rader unavailable: %s", error.what());
      }
      spec.erase("preflight_launch");
    }
  }
  if (stages.empty() && m <= kMaxPower2LeafLength && is_prime_length(n)) {
    // Rader halves the convolution extent when N-1 fits the cooperative
    // codelets. Bluestein remains the general leaf for the other lengths.
    spec["conv_length"] = n - 1;
    try {
      stages.push_back(compile("prime_rader"));
      m = n1 = n - 1;
      rader = true;
    } catch (const PrimeCapacityError &) {
    }
  }
  if (stages.empty() && !endpoints && io == FourStepIO::Complex && dtype == "complex64" &&
      m > kMaxPower2LeafLength && autotune_mode_v2() == "off") {
    const auto caps = json::parse(adaptor::device_capabilities_json());
    const auto wave = caps.value("warp_size", int64_t{1});
    const auto cores = caps.value("multiprocessor_count", int64_t{1});
    const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
    const auto threads = std::min(16 * wave, caps.value("max_threads_per_block", int64_t{1}));
    const auto scratch = m * elem_bytes;
    if (wave > 32 && desc.batch >= 2 * cores && caps.value("supports_wave_gather", false) &&
        caps.value("supports_tle_smem", false) && caps.value("supports_fast_trig", false) &&
        caps.value("supports_packed_u64_io", false) &&
        scratch <= std::min({budget, caps.value("max_dynamic_shared_memory", int64_t{0}),
                            threads * registers / 2})) {
      spec["conv_length"] = m;
      try {
        spec["prime_phase"] = "prepare";
        auto prepare = compile("prime_leaf");
        spec["prime_phase"] = "finish";
        auto finish = compile("prime_leaf");
        stages.push_back(std::move(prepare));
        stages.push_back(std::move(finish));
        chunk = std::min(chunk, budget / scratch);
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("split prime leaf unavailable: %s", error.what());
      }
      spec.erase("prime_phase");
    }
  }
  if (stages.empty()) {
    spec["conv_length"] = m;
    if (m <= kMaxPower2LeafLength) {
      try {
        stages.push_back(compile("prime_leaf"));
      } catch (const PrimeCapacityError &) {
        // Split the convolution into independently budgeted CTA axes.
      }
    }
  }
  bool real_pair = false;
  bool paired_axes = false;
  std::optional<V2CompiledKernel> unpack;
  if (stages.empty() && !endpoints && io != FourStepIO::Complex) {
    const auto caps = json::parse(adaptor::device_capabilities_json());
    const auto wave = caps.value("warp_size", int64_t{32});
    const auto cores = caps.value("multiprocessor_count", int64_t{64});
    // Pair rows only when a compact convolution still leaves several
    // independent column tiles per core after halving the FFT count.
    real_pair = dtype == "complex64" && wave > 32 && caps.value("supports_fast_trig", false) &&
        caps.value("supports_wave_gather", false) && caps.value("supports_tle_smem", false) &&
        caps.value("supports_packed_u64_io", false) &&
        m * elem_bytes <= caps.value("max_dynamic_shared_memory", int64_t{0}) && desc.batch >= 2 * cores;
    // Pair full convolutions once the half grid still covers the cores.
    // Register-only exchanges can reuse the digit-ordered column tile.
    const auto columns = int64_t{1} << (std::bit_width(static_cast<uint64_t>(m)) / 2);
    const bool indexed_axes = wide_register_only_exchange(caps) && caps.value("supports_packed_u64_io", false) &&
        m >= 4 * wave * wave;
    // The longer axis must fit in one wave's register budget even
    // when the complete table-driven convolution spans many blocks.
    const auto lane_bytes = caps.value("register_file_bytes_per_thread", int64_t{0});
    const bool table_axes = prefers_local_axis(caps) && dtype == "complex64" &&
        m > caps.value("max_dynamic_shared_memory", int64_t{0}) / elem_bytes &&
        columns <= wave * lane_bytes / elem_bytes &&
        (4 * columns * elem_bytes <= wave * lane_bytes || lane_bytes < 2 * 16 * elem_bytes);
    paired_axes = ((has_large_exchange_tiles(caps) && m >= 16 * wave * wave) || indexed_axes || table_axes) &&
        autotune_mode_v2() == "off" && desc.batch / 2 >= ceil_div(8 * cores, columns);
    real_pair = real_pair || paired_axes;
    if (io == FourStepIO::RealForward && real_pair) {
      real_pair = autotune_mode_v2() == "off";
      const auto pair_capacity = budget / ((m + n) * elem_bytes);
      real_pair &= pair_capacity > 0;
      if (real_pair) {
        unpack = compile_v2_kernel({{"kind", "prime_pair_unpack"}, {"length", n},
            {"dtype", dtype}, {"direction", direction}, {"batch_hint", desc.batch}},
            desc.device_arch, V2Mode::Slice3);
      }
    }
    if (real_pair) {
      spec["prime_real_pair"] = true;
      const auto threads = std::min(16 * wave, caps.value("max_threads_per_block", int64_t{1}));
      const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
      const auto tile_bytes = (m + (unpack ? n : 0)) * elem_bytes;
      const auto unpack_blocks = unpack ? ceil_div(n / 2 + 1, unpack->block_size) : int64_t{1};
      const auto pairs = std::min({budget / tile_bytes, max_grid_blocks() / unpack_blocks, kV2MaxGridYZ});
      if (!paired_axes && pairs > 0 && autotune_mode_v2() == "off" &&
          m * elem_bytes <= threads * registers / 2) {
        try {
          spec["preflight_launch"] = true;
          spec["prime_phase"] = "prepare";
          auto prepare = compile("prime_leaf");
          spec["prime_phase"] = "finish";
          auto finish = compile("prime_leaf");
          stages.push_back(std::move(prepare));
          stages.push_back(std::move(finish));
          chunk = std::min(desc.batch, 2 * pairs);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("paired split prime leaf unavailable: %s", error.what());
        }
        spec.erase("prime_phase");
        spec.erase("preflight_launch");
      }
    }
  }
  if (stages.empty()) {
    n1 = int64_t{1} << ((std::bit_width(static_cast<uint64_t>(m)) - 1) / 2);
    n2 = m / n1;
    if (n1 < 2 || n2 > kMaxPower2LeafLength) {
      throw std::invalid_argument("prime convolution exceeds FourStep axis bounds");
    }
    const auto grid_tiles = std::min(kV2MaxGridYZ, max_grid_blocks() / std::max(n1, n2));
    if (unpack || (paired_axes && real_pair)) {
      const auto unzip_blocks = unpack ? ceil_div(n / 2 + 1, unpack->block_size) : int64_t{1};
      const auto pairs = std::min({grid_tiles, max_grid_blocks() / unzip_blocks,
                                  budget / ((m + (unpack ? n : 0)) * elem_bytes)});
      // Chunk boundaries stay even, except for the unpaired final input.
      chunk = std::min(desc.batch, 2 * pairs);
    } else {
      chunk = std::min({chunk, grid_tiles, endpoints ? desc.batch : budget / (m * elem_bytes)});
    }
    if (chunk < 1) throw std::invalid_argument("prime convolution exceeds workspace or grid budget");
    spec["n1"] = n1;
    spec["n2"] = n2;
    stages.push_back(compile("bluestein_prepare_row"));
    stages.push_back(compile("bluestein_pointwise_col"));
    stages.push_back(compile("bluestein_finish_row"));
  }
  auto &coeffs = get_tables(m == 0, rader, m);
  if (m && !rader) {
    for (std::size_t i = 0; i < stages.size(); ++i) {
      const auto &roots = i == 1 && coeffs.roots_col.size() ? coeffs.roots_col : coeffs.roots_row;
      stages[i].stage_abi.check_buffers(roots.size(), coeffs.boundary.size(), coeffs.spectrum.size(),
                                        coeffs.twiddle.size());
    }
  }
  if (m == 0 && stages.front().requires_root_table && coeffs.direct_roots(stages.front()).size() == 0) {
    std::optional<adaptor::Stream> init;
    if (adaptor::supports_ordered_memory()) init.emplace();
    direct_coefficients(coeffs, stages.front(), init ? &*init : nullptr);
  }
  return std::make_shared<V2PrimeNode>(n, m, n1, n2, desc.batch, elem_bytes, chunk,
                                      io, rader, std::move(stages), std::move(coeffs), endpoints != nullptr,
                                      real_pair, std::move(unpack));
}

// Use one fixed scratch allocation for all passes on a bound stream.
// Keep scratch and coefficient tables live until the final submission retires.
class FourStepSubmission {
 public:
  ~FourStepSubmission() {
    if (!completion_) return;
    try {
      completion_->wait_on(retirement_->get());
      retirement_->sync();
    } catch (const std::exception &error) {
      std::fprintf(stderr, "[flagfft-v2] FourStep submission retirement failed: %s\n", error.what());
      try {
        adaptor::synchronize();
      } catch (const std::exception &) {
      }
    }
  }

  template <typename Launch>
  bool submit(adaptor::DevicePtr src, adaptor::DevicePtr dst, adaptor::StreamHandle stream,
              std::size_t bytes, Launch &&launch) {
    if (src == dst || !stream) return false;
    std::lock_guard lock(mutex_);
    if (failed_ || (completion_ && (src != src_ || dst != dst_ || stream != stream_))) return false;
    if (!adaptor::CudaGraph::fixed_capture_available(stream)) return false;
    if (!completion_) {
      try {
        auto retirement = std::make_unique<adaptor::Stream>();
        auto completion = std::make_unique<adaptor::CompletionEvent>();
        scratch_ = DeviceAllocation(bytes);
        retirement_ = std::move(retirement);
        completion_ = std::move(completion);
        src_ = src;
        dst_ = dst;
        stream_ = stream;
      } catch (const std::exception &error) {
        failed_ = true;
        if (trace_planning()) plan_event("FourStep submission preparation unavailable: %s", error.what());
        return false;
      }
    }
    try {
      launch(scratch_.get());
      completion_->record(stream);
    } catch (...) {
      adaptor::synchronize();
      throw;
    }
    return true;
  }

 private:
  std::mutex mutex_;
  DeviceAllocation scratch_;
  std::unique_ptr<adaptor::Stream> retirement_;
  std::unique_ptr<adaptor::CompletionEvent> completion_;
  adaptor::DevicePtr src_ = 0;
  adaptor::DevicePtr dst_ = 0;
  adaptor::StreamHandle stream_ = nullptr;
  bool failed_ = false;
};

// Only a dense, out-of-place transform with fixed launch geometry can reuse this binding.
// FourStepSubmission serializes capture and replay and retains the scratch
// allocation until the last use of the captured stream has completed.
class SingleComplexSubmission {
 public:
  explicit SingleComplexSubmission(bool capture = true) : capture_(capture) {}

  template <typename Launch>
  bool submit(adaptor::DevicePtr src, adaptor::DevicePtr dst, adaptor::StreamHandle stream,
              std::size_t bytes, Launch &&launch) {
    return binding_.submit(src, dst, stream, bytes, [&](auto scratch) {
      const auto run = [&] { launch(scratch); };
      if (!capture_ || !replay_.try_replay(stream, stream, nullptr, run)) run();
    });
  }

 private:
  PlanGraphReplay<adaptor::StreamHandle> replay_;
  FourStepSubmission binding_;  // Retire work before destroying the graph.
  bool capture_;
};

class V2FusedFourStepNode final : public CompiledRawNode {
 public:
  struct PackedBoundary {
    V2CompiledKernel kernel;
    ConstantTable roots;
    std::optional<V2CompiledKernel> forward_windows;
  };
  using SplitColumn = std::vector<std::pair<int64_t, V2CompiledKernel>>;

  V2FusedFourStepNode(int64_t n1, int64_t n2, int64_t batch, int64_t elem_bytes,
                      V2CompiledKernel row, V2CompiledKernel col,
                      ConstantTable row_roots, ConstantTable col_roots,
                      ConstantTable row_twiddles, FourStepIO io,
                      std::optional<PackedBoundary> boundary, std::optional<V2CompiledKernel> aligned_edge,
                      bool fold_hermitian_rows, bool external_scratch = false,
                      SplitColumn split_column = {}, bool segmented_column = false,
                      bool use_output_for_boundary = false,
                      bool fused_packed_inverse = false, ConstantTable recovery_roots = {},
                      bool real_pairs = false)
      : n1_(n1), n2_(n2), batch_(batch), elem_bytes_(elem_bytes),
        row_(std::move(row)), col_(std::move(col)),
        row_roots_(std::move(row_roots)), col_roots_(std::move(col_roots)),
        row_twiddles_(std::move(row_twiddles)), recovery_roots_(std::move(recovery_roots)), io_(io),
        boundary_(std::move(boundary)), aligned_edge_(std::move(aligned_edge)),
        row_count_(fold_hermitian_rows ? n2_ / 2 + 1 : n2_), split_column_(std::move(split_column)),
        segmented_column_(segmented_column), use_output_for_boundary_(use_output_for_boundary),
        fused_packed_inverse_(fused_packed_inverse), real_pairs_(real_pairs),
        workspace_(!external_scratch, !external_scratch && !owns_uncached_tables()) {
    if (external_scratch) return;
    chunk_ = std::min({batch_, line_limit(),
                       workspace_budget(kFusedFourStepWorkspaceBytes) / bytes_per_batch()});
    // One plane carries a full pair. Never split a pair across scratch leases.
    if (real_pairs_) chunk_ -= chunk_ % 2;
    if (chunk_ < 1) throw std::runtime_error("FourStep transform exceeds workspace or grid limit");
  }

  void enable_single_submission() {
    if (!needs_auxiliary_buffer() && split_column_.empty())
      submission_ = std::make_unique<SingleComplexSubmission>();
  }

  void prepare(PreparedLeaf &out, const FlagFFTPlanDesc &desc) const {
    if (submission_ || !split_column_.empty() || owns_uncached_tables() || !row_.kernel->direct_launch ||
        batch_ != desc.batch || batch_ > chunk_ || (real_pairs_ && batch_ % 2)) return;
    const bool inverse = io_ == FourStepIO::RealInverse;
    const auto n = n1_ * n2_;
    const auto planes = batch_ / (real_pairs_ ? 2 : 1);
    const auto bytes = static_cast<std::size_t>(planes * scratch_length() * elem_bytes_);
    const auto side = needs_auxiliary_buffer() ? (bytes + 255) / 256 * 256 : 0;
    if (!can_prepare_sequence(bytes + side)) return;
    // Windowed recovery selects its grid from the output address.
    if (boundary_ && boundary_->forward_windows) return;
    using P = PreparedSequence;
    auto seq = std::make_shared<StreamSequence>(bytes + side, side);
    auto src = P::Input, dst = P::Output;
    auto in_dist = fused_forward() ? desc.idist / 2 : desc.idist;
    auto out_dist = fused_packed_inverse_ ? desc.odist / 2 : desc.odist;
    if (boundary_) {
      const auto intermediate = use_output_for_boundary_ ? P::Output : P::Side;
      in_dist = inverse ? (use_output_for_boundary_ ? desc.odist / 2 : n) : desc.idist / 2;
      out_dist = inverse ? desc.odist / 2 : (use_output_for_boundary_ ? desc.odist : n);
      if (inverse) {
        src = intermediate;
        const RecordEdge first{*seq, P::Input, src};
        launch_leaf(boundary_->kernel, boundary_->roots, nullptr, 0, 0, boundary_work(),
                    desc.idist, in_dist, batch_, 0, {}, 0, &first);
      } else {
        dst = intermediate;
      }
    }
    const RecordEdge axes{*seq, src, dst};
    launch_axes(nullptr, 0, 0, 0, in_dist, out_dist, batch_, 0, &axes);
    if (boundary_ && !inverse) {
      const RecordEdge last{*seq, dst, P::Output};
      launch_leaf(boundary_->kernel, boundary_->roots, nullptr, 0, 0, boundary_work(),
                  out_dist, desc.odist, batch_, 0, {}, 0, &last);
    }
    if (seq->valid && seq->count == 2u + boundary_.has_value()) out.sequence = std::move(seq);
  }

  ~V2FusedFourStepNode() override {
    submission_.reset();
    workspace_.retire([this](auto stream) { release_tables(stream); });
  }

  template <typename Record = std::nullptr_t>
  void launch_axes(adaptor::StreamHandle stream, adaptor::DevicePtr input,
                   adaptor::DevicePtr scratch, adaptor::DevicePtr output,
                   int64_t in_dist, int64_t out_dist, int64_t count,
                   adaptor::DevicePtr column_scratch = 0, Record axes = nullptr) const {
    if (real_pairs_) count /= 2;
    const auto scratch_dist = scratch_length();
    const auto &row = aligned_edge_ && io_ == FourStepIO::RealInverse && input % 16 == 0
                          ? *aligned_edge_ : row_;
    const auto &col = aligned_edge_ && io_ == FourStepIO::RealForward && output % 16 == 0
                          ? *aligned_edge_ : col_;
    const auto emit = [&](const V2CompiledKernel &kernel, const ConstantTable &roots,
                          adaptor::DevicePtr src, adaptor::DevicePtr dst, int64_t lines,
                          int64_t idist, int64_t odist, adaptor::DevicePtr phase, bool producer) {
      if constexpr (std::is_null_pointer_v<Record>) {
        launch_leaf(kernel, roots, stream, src, dst, lines, idist, odist, count, phase);
      } else {
        const RecordEdge edge{axes->list, producer ? axes->src : PreparedSequence::Scratch,
                              producer ? PreparedSequence::Scratch : axes->dst};
        launch_leaf(kernel, roots, stream, src, dst, lines, idist, odist, count, phase, {}, 0, &edge);
      }
    };
    emit(row, row_roots_, input, scratch, row_count_, in_dist, scratch_dist, row_twiddles_.get(), true);
    if (split_column_.empty()) {
      emit(col, col_roots_, scratch, output, column_count(), scratch_dist, out_dist, recovery_roots_.get(), false);
      return;
    }
    auto src = scratch;
    auto tmp = column_scratch;
    for (std::size_t i = 0; i < split_column_.size(); ++i) {
      const bool last = i + 1 == split_column_.size();
      const auto &[radix, stage] = split_column_[i];
      const auto dst = last ? output : tmp;
      if (segmented_column_) {
        launch_leaf(stage, col_roots_, stream, src, dst, scratch_dist / radix,
                    scratch_dist, last ? out_dist : scratch_dist, count);
        std::swap(src, tmp);
        continue;
      }
      std::vector<JitKernelArg> args{JitKernelArg::device(src), JitKernelArg::device(dst)};
      if (stage.requires_root_table) args.push_back(JitKernelArg::device(col_roots_.get()));
      args.push_back(JitKernelArg::i32(static_cast<int32_t>(count)));
      args.push_back(JitKernelArg::i64(scratch_dist));
      args.push_back(JitKernelArg::i64(last ? out_dist : scratch_dist));
      const auto blocks = i == 0 ? count * stage.blocks_per_transform
                                 : ceil_div(count * (scratch_dist / radix), stage.block_size);
      stage.kernel->launch(stream, args, blocks, 1, 1);
      std::swap(src, tmp);
    }
  }

  int64_t outer_limit(int64_t lines) const { return line_limit() / lines; }

  flagfftResult execute_borrowed(adaptor::DevicePtr &data, adaptor::DevicePtr &spare,
                                const RawExecutionContext &ctx) const {
    workspace_.submit(ctx.stream, {0, 0}, [&](const auto &) {
      launch_axes(ctx.stream, data, spare, data, ctx.input_distance, ctx.output_distance, ctx.batch);
    });
    return FLAGFFT_SUCCESS;
  }

  void launch_convolution_edge(adaptor::StreamHandle stream, adaptor::DevicePtr input,
                               adaptor::DevicePtr output, int64_t count, bool row) const {
    const auto distance = n1_ * n2_;
    workspace_.submit(stream, {0, 0}, [&](const auto &) {
      if (row) {
        launch_leaf(row_, row_roots_, stream, input, output, n2_, distance, distance,
                    count, row_twiddles_.get());
      } else {
        launch_leaf(col_, col_roots_, stream, input, output, n1_, distance, distance, count);
      }
    });
  }

  std::string convolution_edge_description(bool row) const {
    return (row ? row_ : col_).describe();
  }

  std::string axis_description() const {
    return "factors=" + std::to_string(n1_) + "x" + std::to_string(n2_) +
           ", row=[" + row_.describe() + "], col=[" + column_description() + "]";
  }

  std::string axis_source_digest() const {
    auto kernels = json::array({row_.launch_fingerprint()});
    if (split_column_.empty()) kernels.push_back(col_.launch_fingerprint());
    for (const auto &stage : split_column_) kernels.push_back(stage.second.launch_fingerprint());
    if (boundary_) {
      kernels.push_back(boundary_->kernel.launch_fingerprint());
      if (boundary_->forward_windows) kernels.push_back(boundary_->forward_windows->launch_fingerprint());
    }
    if (aligned_edge_) kernels.push_back(aligned_edge_->launch_fingerprint());
    return kernels.dump();
  }

  int64_t line_limit(bool forward_windows = true) const {
    const auto limit = [](int64_t count, const V2CompiledKernel &compiled) {
      const int64_t grid_x = compiled.outer_pack > 1 ? count : ceil_div(count, compiled.kernel->batch_per_block);
      return std::min(kV2MaxGridYZ, max_grid_blocks() / grid_x) * compiled.outer_pack;
    };
    auto lines = limit(row_count_, row_);
    if (split_column_.empty()) lines = std::min(lines, limit(column_count(), col_));
    for (std::size_t i = 0; i < split_column_.size(); ++i) {
      const auto &[radix, stage] = split_column_[i];
      if (segmented_column_) {
        lines = std::min(lines, limit(scratch_length() / radix, stage));
        continue;
      }
      const auto blocks = i == 0 ? stage.blocks_per_transform
                                : ceil_div(scratch_length() / radix, stage.block_size);
      lines = std::min(lines, max_grid_blocks() / blocks);
    }
    if (boundary_) {
      if (forward_windows && boundary_->forward_windows) {
        const auto per_row = ceil_div(n1_ * n2_ + 4, boundary_->forward_windows->block_size);
        lines = std::min(lines, max_grid_blocks() / per_row);
      } else {
        lines = std::min(lines, limit(boundary_work(), boundary_->kernel));
      }
    }
    return lines;
  }

  int64_t scratch_per_line() const { return bytes_per_batch(); }

  void release_tables(adaptor::StreamHandle stream) {
    for (auto *table : {&row_roots_, &col_roots_, &row_twiddles_, &recovery_roots_}) table->release_ordered(stream);
    if (boundary_) boundary_->roots.release_ordered(stream);
  }

  bool owns_uncached_tables() const {
    return row_roots_.owns_uncached_buffer() || col_roots_.owns_uncached_buffer() ||
           row_twiddles_.owns_uncached_buffer() || recovery_roots_.owns_uncached_buffer() ||
           (boundary_ && boundary_->roots.owns_uncached_buffer());
  }

  flagfftResult execute(adaptor::DevicePtr input, adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const int64_t n = n1_ * n2_;
      const int64_t length = packed_real() ? 2 * n : n;
      const bool real_input = io_ == FourStepIO::RealForward;
      const bool real_output = io_ == FourStepIO::RealInverse;
      const int64_t half = length / 2 + 1;
      int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance : real_output ? half : length;
      int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : real_input ? half : length;
      const int64_t in_bytes = real_input ? elem_bytes_ / 2 : elem_bytes_;
      const int64_t out_bytes = real_output ? elem_bytes_ / 2 : elem_bytes_;
      if (input == output && io_ != FourStepIO::Complex) {
        if (real_input && in_dist == length) in_dist = 2 * half;
        if (real_output && out_dist == length) out_dist = 2 * half;
        // With unequal row pitches, one chunk may overwrite the next chunk's inputs.
        if (ctx.batch > 1 && in_dist * in_bytes != out_dist * out_bytes) {
          return FLAGFFT_NOT_SUPPORTED;
        }
      }

      const bool vector_finish = real_input && boundary_ && boundary_->forward_windows &&
                                 out_dist == half && output % 8 == 0;
      const auto chunk = vector_finish ? chunk_ : std::min(chunk_, line_limit(false));
      if (chunk < 1) return FLAGFFT_NOT_SUPPORTED;
      if (real_pairs_ && (ctx.batch % 2 || chunk % 2)) return FLAGFFT_NOT_SUPPORTED;
      const auto planes = std::min(chunk, ctx.batch) / (real_pairs_ ? 2 : 1);
      const auto bytes = static_cast<std::size_t>(planes * scratch_length() * elem_bytes_);
      const auto axis_in_dist = fused_forward() ? in_dist / 2 : in_dist;
      const auto axis_out_dist = fused_packed_inverse_ ? out_dist / 2 : out_dist;
      if (submission_ && ctx.batch == 1 &&
          submission_->submit(input, output, ctx.stream, bytes, [&](auto scratch) {
            launch_axes(ctx.stream, input, scratch, output, axis_in_dist, axis_out_dist, 1);
          })) return FLAGFFT_SUCCESS;
      workspace_.submit(ctx.stream, {bytes, needs_auxiliary_buffer() ? bytes : 0}, [&](const auto &buffers) {
        const auto scratch = buffers[0];
        const auto auxiliary = buffers[1];
        for (int64_t offset = 0; offset < ctx.batch; offset += chunk) {
          const int64_t count = std::min(chunk, ctx.batch - offset);
          const auto src = input + offset * in_dist * in_bytes;
          const auto dst = output + offset * out_dist * out_bytes;
          if (use_output_for_boundary_) {
            // Each boundary thread owns both members of a mirrored pair.
            // The row pass finishes reading the packed output before the
            // column pass overwrites it.
            if (real_output) {
              launch_leaf(boundary_->kernel, boundary_->roots, ctx.stream, src, dst,
                          boundary_work(), in_dist, out_dist / 2, count);
              launch_axes(ctx.stream, dst, scratch, dst, out_dist / 2, out_dist / 2, count);
            } else {
              launch_axes(ctx.stream, src, scratch, dst, in_dist / 2, out_dist, count);
              launch_leaf(boundary_->kernel, boundary_->roots, ctx.stream, dst, dst,
                          boundary_work(), out_dist, out_dist, count);
            }
          } else if (boundary_ && real_output) {
            launch_leaf(boundary_->kernel, boundary_->roots, ctx.stream, src, auxiliary,
                        boundary_work(), in_dist, n, count);
            // The fused row has consumed the packed input before the
            // split column can reuse its storage.
            launch_axes(ctx.stream, auxiliary, scratch, dst, n, out_dist / 2, count, auxiliary);
          } else if (boundary_) {
            const auto spectrum = !split_column_.empty() && split_column_.size() % 2 == 0
                                      ? scratch : auxiliary;
            launch_axes(ctx.stream, src, scratch, spectrum, in_dist / 2, n, count, auxiliary);
            if (vector_finish) {
              const auto &kernel = *boundary_->forward_windows;
              const auto blocks = ceil_div(count * half + (dst % 32) / 8, kernel.block_size);
              kernel.kernel->launch(ctx.stream, {JitKernelArg::device(spectrum), JitKernelArg::device(dst),
                  JitKernelArg::device(boundary_->roots.get()), JitKernelArg::i32(static_cast<int32_t>(count)),
                  JitKernelArg::i64(n), JitKernelArg::i64(out_dist)}, blocks, 1, 1);
            } else {
              launch_leaf(boundary_->kernel, boundary_->roots, ctx.stream, spectrum, dst,
                          boundary_work(), n, out_dist, count);
            }
          } else {
            launch_axes(ctx.stream, src, scratch, dst, axis_in_dist, axis_out_dist, count, auxiliary);
          }
        }
      });
      return FLAGFFT_SUCCESS;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] FusedFourStep execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    const auto launches = 1 + static_cast<int64_t>(boundary_.has_value()) +
                          std::max(int64_t{1}, static_cast<int64_t>(split_column_.size()));
    const int64_t n = n1_ * n2_;
    std::ostringstream oss;
    const char *kind = real_pairs_ ? "V2PairedRealFourStep" :
                       packed_real() ? "V2PackedRealFourStep" :
                       io_ == FourStepIO::Complex ? "V2FusedFourStep" : "V2DirectRealFourStep";
    oss << kind << "(n=" << (packed_real() ? 2 * n : n)
        << (io_ == FourStepIO::Complex ? "=" : ", factors=") << n1_ << "x" << n2_
        << (segmented_column_ ? ", input=j1*n2+j2, scratch=j2*n1+k1, output=k2*n1+k1"
                              : ", input=j1*n2+j2, scratch=k1*n2+j2, output=k2*n1+k1")
        << ", row=[" << row_.describe() << "], col=[" << column_description() << "]";
    if (boundary_) {
      const auto &active = boundary_->forward_windows ? *boundary_->forward_windows : boundary_->kernel;
      oss << ", boundary=[" << active.describe() << "]";
    }
    if (aligned_edge_) oss << ", aligned_edge=" << aligned_edge_->kernel->kernel_name;
    if (row_count_ != n2_) oss << ", hermitian_rows=" << row_count_;
    oss << ", batch_chunk=" << chunk_
        << ", workspace_bytes=" << chunk_ * bytes_per_batch()
        << ", launches_per_chunk=" << launches << ", launches=" << launches * ceil_div(batch_, chunk_) << ")";
    return oss.str();
  }

 private:
  std::string column_description() const {
    if (split_column_.empty()) return col_.describe();
    std::ostringstream out;
    for (std::size_t i = 0; i < split_column_.size(); ++i) {
      const auto &[radix, stage] = split_column_[i];
      if (i) out << ", ";
      out << "radix=" << radix << ' ' << stage.describe();
    }
    return out.str();
  }

  int64_t boundary_work() const {
    const auto half = n1_ * n2_;
    return io_ == FourStepIO::RealInverse && boundary_->kernel.vector_io ? half : half / 2 + 1;
  }

  bool fused_forward() const { return recovery_roots_.get() != 0; }
  bool packed_real() const { return boundary_ || fused_packed_inverse_ || fused_forward(); }

  // Each self-mirrored residue occupies a pair of columns but only writes once.
  int64_t column_count() const {
    const bool mirror = fused_forward() || (real_pairs_ && io_ == FourStepIO::RealForward);
    return mirror ? 2 * (n1_ / 2 + 1) : n1_;
  }

  int64_t scratch_length() const { return n1_ * row_count_; }

  bool needs_auxiliary_buffer() const {
    return (boundary_ && !use_output_for_boundary_) || split_column_.size() > 1;
  }

  int64_t bytes_per_batch() const {
    return (1 + needs_auxiliary_buffer()) * scratch_length() * (real_pairs_ ? elem_bytes_ / 2 : elem_bytes_);
  }

  int64_t n1_;
  int64_t n2_;
  int64_t batch_;
  int64_t elem_bytes_;
  V2CompiledKernel row_;
  V2CompiledKernel col_;
  ConstantTable row_roots_;
  ConstantTable col_roots_;
  ConstantTable row_twiddles_;
  ConstantTable recovery_roots_;
  FourStepIO io_;
  std::optional<PackedBoundary> boundary_;
  std::optional<V2CompiledKernel> aligned_edge_;
  int64_t row_count_;
  SplitColumn split_column_;
  bool segmented_column_;
  bool use_output_for_boundary_;
  bool fused_packed_inverse_;
  bool real_pairs_;
  int64_t chunk_ = 0;
  NodeWorkspace<2> workspace_;
  std::unique_ptr<SingleComplexSubmission> submission_;
};

class V2PackedRealLeaf : public CompiledRawNode {
 public:
  V2PackedRealLeaf(int64_t length, int64_t batch, int64_t scalar_bytes, bool inverse,
                   V2CompiledKernel compiled, ConstantTable roots,
                   std::shared_ptr<CompiledRawNode> unaligned_or_aliased = {}, bool alias_only = false,
                   std::optional<V2CompiledKernel> disjoint = std::nullopt)
      : length_(length), batch_(batch), scalar_bytes_(scalar_bytes), inverse_(inverse),
        compiled_(std::move(compiled)), roots_(std::move(roots)),
        unaligned_or_aliased_(std::move(unaligned_or_aliased)), alias_only_(alias_only),
        disjoint_(std::move(disjoint)),
        workspace_(roots_.owns_uncached_buffer()) {
    const int64_t pack = compiled_.kernel->batch_per_block;
    const int64_t max_batch = std::numeric_limits<int32_t>::max();
    chunk_ = std::min({batch_, max_batch,
                       std::min(max_grid_blocks(), max_batch) / compiled_.blocks_per_transform * pack});
    if (disjoint_) chunk_ = std::min(chunk_, max_grid_blocks() / disjoint_->blocks_per_transform);
  }

  void prepare(PreparedLeaf &out, const FlagFFTPlanDesc &desc) const {
    if (unaligned_or_aliased_ && !alias_only_ && desc.batch != 1) return;
    prepare_leaf_grid(out, disjoint_ ? *disjoint_ : compiled_, roots_, desc, chunk_);
  }

  ~V2PackedRealLeaf() override {
    workspace_.retire([this](auto stream) { roots_.release_ordered(stream); });
  }

  flagfftResult execute(adaptor::DevicePtr input, adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      if (unaligned_or_aliased_ && (input == output || (!alias_only_ && (output % 32 || ctx.batch != 1)))) {
        return unaligned_or_aliased_->execute(input, output, ctx);
      }
      const int64_t half_spec = length_ / 2 + 1;
      const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance :
                              (inverse_ ? half_spec : length_);
      const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance :
                               (inverse_ ? length_ : half_spec);
      if (input == output && ctx.batch > 1 &&
          (inverse_ ? out_dist != 2 * in_dist : in_dist != 2 * out_dist)) {
        return FLAGFFT_NOT_SUPPORTED;
      }
      const int64_t in_bytes = scalar_bytes_ * (inverse_ ? 2 : 1);
      const int64_t out_bytes = scalar_bytes_ * (inverse_ ? 1 : 2);
      const auto before = [&](uint64_t gap, int64_t bytes, int64_t extent, int64_t distance) {
        const auto available = gap / bytes;
        return available >= static_cast<uint64_t>(extent) &&
            static_cast<uint64_t>(ctx.batch - 1) <= (available - extent) / distance;
      };
      const auto &kernel = disjoint_ &&
          (input < output ? before(output - input, in_bytes, inverse_ ? half_spec : length_, in_dist) :
           output < input && before(input - output, out_bytes, inverse_ ? length_ : half_spec, out_dist))
          ? *disjoint_ : compiled_;
      workspace_.submit(ctx.stream, {}, [&](const auto &) {
        for (int64_t offset = 0; offset < ctx.batch; offset += chunk_) {
          launch_leaf(kernel, roots_, ctx.stream, input + offset * in_dist * in_bytes,
                      output + offset * out_dist * out_bytes, std::min(chunk_, ctx.batch - offset),
                      in_dist, out_dist);
        }
      });
      return FLAGFFT_SUCCESS;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] PackedReal execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    std::ostringstream oss;
    oss << "V2PackedRealLeaf(n=" << length_ << ", half=" << length_ / 2
        << ", axis=[" << compiled_.describe() << "]";
    if (disjoint_) oss << ", disjoint_axis=[" << disjoint_->describe() << "]";
    oss << ", batch_chunk=" << chunk_ << ", workspace_bytes=0, launches_per_chunk=1, launches="
        << ceil_div(batch_, chunk_) << ")";
    return oss.str();
  }

  bool is_single_kernel() const override { return !unaligned_or_aliased_ && batch_ <= chunk_; }

 private:
  int64_t length_;
  int64_t batch_;
  int64_t scalar_bytes_;
  bool inverse_;
  V2CompiledKernel compiled_;
  ConstantTable roots_;
  std::shared_ptr<CompiledRawNode> unaligned_or_aliased_;
  bool alias_only_;
  std::optional<V2CompiledKernel> disjoint_;
  NodeWorkspace<0> workspace_;
  int64_t chunk_;
};

// The row transform, matrix rotation, column codelet and real boundary
// share one block. The packed leaf launcher owns the roots and row pitches.
class V2ResidentRealFourStep final : public V2PackedRealLeaf {
 public:
  V2ResidentRealFourStep(int64_t rows, int64_t columns, int64_t batch, bool inverse,
                         V2CompiledKernel kernel, ConstantTable roots)
      : V2PackedRealLeaf(2 * rows * columns, batch, sizeof(float), inverse,
                         std::move(kernel), std::move(roots)), rows_(rows), columns_(columns) {}

  std::string describe() const override {
    std::ostringstream oss;
    oss << "V2ResidentRealFourStep(n=" << 2 * rows_ * columns_ << ", factors=" << rows_ << "x" << columns_
        << ", scratch=shared, kernel_plan=" << V2PackedRealLeaf::describe() << ")";
    return oss.str();
  }

 private:
  int64_t rows_, columns_;
};


class V2StockhamNode final : public CompiledRawNode {
 public:
  struct Stage {
    int64_t radix = 0;
    int64_t span = 0;
    V2CompiledKernel compiled;
    int64_t grid_x = 0;
    int64_t transpose_grid_y = 0;
    bool compact = false;
    int64_t compact_plane_lines = 0;
    int64_t compact_words_per_sample = 0;
    std::size_t roots_byte_offset = 0;
    bool sector_output = false;
    bool in_place = false;
    std::optional<V2CompiledKernel> aligned{};

    int64_t blocks(int64_t length, int64_t lines) const {
      if (compact_words_per_sample)
        return ceil_div(compact_words_per_sample * length * lines + 7, compiled.block_size);
      if (compact_plane_lines) lines = ceil_div(lines, compact_plane_lines);
      if (grid_x) return ceil_div(lines, compiled.kernel->batch_per_block) *
                         grid_x * std::max(int64_t{1}, transpose_grid_y);
      return ceil_div(lines * (length / radix), compiled.block_size);
    }
  };

  V2StockhamNode(int64_t length, std::string dtype, std::vector<Stage> stages, ConstantTable roots,
                 int64_t scratch_length = 0, bool padded_vector_axes = false,
                 bool fit_matrix_workspace = false,
                 int64_t workspace_default = kFusedFourStepWorkspaceBytes)
      : length_(length),
        scratch_length_(scratch_length ? scratch_length : length),
        padded_vector_axes_(padded_vector_axes),
        fit_matrix_workspace_(fit_matrix_workspace),
        workspace_default_(workspace_default),
        dtype_(std::move(dtype)),
        stages_(std::move(stages)),
        roots_(std::move(roots)), workspace_(true, !roots_.owns_uncached_buffer()) {}

  void enable_single_submission() {
    const auto bytes = fixed_scratch_bytes();
    if (bytes > 0 && bytes <= workspace_budget(workspace_default_))
      submission_ = std::make_unique<SingleComplexSubmission>();
  }

  void set_real_edges(FourStepIO boundary, std::function<std::shared_ptr<CompiledRawNode>()> fallback) {
    boundary_ = boundary;
    make_fallback_ = std::move(fallback);
  }

  ~V2StockhamNode() override {
    submission_.reset();
    workspace_.retire([this](auto stream) { roots_.release_ordered(stream); });
  }

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      if (ctx.batch <= 0) return FLAGFFT_SUCCESS;
      const int64_t elem_bytes = complex_bytes_for(dtype_);
      const bool real_input = boundary_ == FourStepIO::RealForward;
      const bool real_output = boundary_ == FourStepIO::RealInverse;
      const int64_t input_width = real_output ? length_ / 2 + 1 : length_;
      const int64_t output_width = real_input ? length_ / 2 + 1 : length_;
      const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance : input_width;
      const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : output_width;
      if (make_fallback_ && (input == output || in_dist != input_width || out_dist != output_width ||
                             (input | output) % 8)) {
        std::call_once(fallback_once_, [&] { fallback_ = make_fallback_(); });
        return fallback_ ? fallback_->execute(input, output, ctx) : FLAGFFT_NOT_SUPPORTED;
      }
      if (submission_ && ctx.batch == 1 && in_dist == length_ && out_dist == length_ &&
          submission_->submit(input, output, ctx.stream, fixed_scratch_bytes(), [&](auto scratch) {
            launch_fixed_axes(ctx.stream, input, output, scratch);
          })) return FLAGFFT_SUCCESS;
      int64_t blocks_per_batch = 1;
      for (const auto &stage : stages_) {
        blocks_per_batch = std::max(blocks_per_batch,
            stage.blocks(length_, 1));
      }
      const auto scratch_planes = scratch_plane_count() +
          (scratch_plane_count() == 1 && (output % 32 || out_dist != length_) ? 1 : 0);
      const auto batch_limit = stages_.front().grid_x ? kV2MaxGridYZ : std::numeric_limits<int32_t>::max();
      auto chunk = padded_vector_axes_
          ? std::min({batch_limit, outer_limit(1),
                      std::max(int64_t{1}, workspace_budget(workspace_default_) /
                                           (scratch_planes * scratch_length_ * elem_bytes))})
          : fallback_chunk_limit(scratch_planes * scratch_length_ * elem_bytes, blocks_per_batch, batch_limit);
      constexpr int64_t alignment = 512;
      const auto line_bytes = scratch_length_ * elem_bytes;
      chunk = std::min(chunk, ctx.batch);
      auto device_bytes = launch_workspace(chunk);
      if (device_bytes) {
        const auto budget = workspace_budget(workspace_default_);
        if (fit_matrix_workspace_ && scratch_planes * chunk * line_bytes + device_bytes + alignment > budget) {
          int64_t low = 1, high = chunk;
          // Workspace grows in steps when a program handles several batches.
          // Recompute that component for each proposed chunk.
          while (low < high) {
            const auto trial = low + (high - low + 1) / 2;
            if (scratch_planes * trial * line_bytes + launch_workspace(trial) + alignment <= budget)
              low = trial;
            else
              high = trial - 1;
          }
          chunk = low;
          device_bytes = launch_workspace(chunk);
        }
        while (chunk > 1 && scratch_planes * chunk * line_bytes + device_bytes + alignment > budget) {
          chunk = std::clamp((budget - device_bytes - alignment) / (scratch_planes * line_bytes), int64_t{1}, chunk - 1);
          device_bytes = launch_workspace(chunk);
        }
      }
      const auto bytes = static_cast<std::size_t>(chunk * line_bytes);
      const auto extra = device_bytes ? device_bytes + alignment : 0;
      flagfftResult result = FLAGFFT_SUCCESS;
      const auto secondary = stages_.size() > 1 && scratch_planes == 2 ? bytes : 0;
      workspace_.submit(ctx.stream, {bytes, secondary + extra}, [&](const auto &buffers) {
        const auto workspace = device_bytes
            ? (buffers[1] + secondary + alignment - 1) & ~adaptor::DevicePtr{alignment - 1}
            : adaptor::DevicePtr{0};
        const auto input_bytes = in_dist * (real_input ? elem_bytes / 2 : elem_bytes);
        const auto output_bytes = out_dist * (real_output ? elem_bytes / 2 : elem_bytes);
        result = execute_chunks(input, output, ctx, chunk, input_bytes, output_bytes,
                                [&](auto in, auto out, const auto &sub) {
          return execute_chunk(in, out, sub.stream, sub.batch, in_dist, out_dist, buffers, workspace);
        });
      });
      return result;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] Stockham execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  // A FourStep axis has two dense planes available for its entire
  // lifetime. Alternate them directly, including when the radix count is odd.
  int64_t outer_limit(int64_t lines) const {
    int64_t limit = std::numeric_limits<int32_t>::max() / lines;
    for (const auto &stage : stages_) {
      const auto blocks = stage.blocks(length_, lines);
      const auto stage_limit = stage.compact_plane_lines
          ? (max_grid_blocks() / stage.blocks(length_, stage.compact_plane_lines)) *
              stage.compact_plane_lines / lines
          : padded_vector_axes_ ? max_grid_blocks() / stage.blocks(length_, 1) *
                                    stage.compiled.kernel->batch_per_block / lines
                                : max_grid_blocks() / blocks;
      limit = std::min(limit, stage_limit);
    }
    return limit;
  }

  flagfftResult execute_borrowed(adaptor::DevicePtr &data, adaptor::DevicePtr &spare,
                                const RawExecutionContext &ctx) const {
    const bool odd = stages_.size() % 2 != 0;
    flagfftResult result = FLAGFFT_SUCCESS;
    // Keep the root table ordered even though this axis allocates no scratch.
    workspace_.submit(ctx.stream, {0, 0}, [&](const auto &) {
      result = execute_chunk(data, odd ? spare : data, ctx.stream, ctx.batch, length_, length_, {spare, data});
    });
    if (odd) std::swap(data, spare);
    return result;
  }

  void launch_mapped(adaptor::StreamHandle stream, adaptor::DevicePtr src, adaptor::DevicePtr tmp,
                     adaptor::DevicePtr dst, int64_t lines, int64_t input_distance = 0) const {
    const auto bytes = scratch_length_ * complex_bytes_for(dtype_) * lines;
    if (stages_.back().compact) tmp = (tmp + 31) & ~adaptor::DevicePtr{31};
    workspace_.submit(stream, {0, 0}, [&](const auto &) {
      execute_chunk(src, dst, stream, lines, input_distance ? input_distance : length_,
                    length_, {tmp, tmp + bytes});
    });
  }

  int64_t fixed_scratch_bytes() const {
    if (!std::all_of(stages_.begin(), stages_.end(), [&](const auto &stage) {
          return stage.compiled.kernel->compiled &&
                 (padded_vector_axes_ || !stage.compiled.kernel->device_workspace_per_program());
        })) return 0;
    constexpr int64_t alignment = 512;
    return 2 * scratch_length_ * complex_bytes_for(dtype_) + launch_workspace(1) + alignment;
  }

  void launch_fixed_axes(adaptor::StreamHandle stream, adaptor::DevicePtr input,
                         adaptor::DevicePtr output, adaptor::DevicePtr scratch) const {
    constexpr adaptor::DevicePtr alignment = 512;
    const auto bytes = scratch_length_ * complex_bytes_for(dtype_);
    const auto workspace = (scratch + 2 * bytes + alignment - 1) & ~(alignment - 1);
    execute_chunk(input, output, stream, 1, length_, length_, {scratch, scratch + bytes}, workspace);
  }

  int64_t scratch_length() const { return scratch_length_; }

  int64_t scratch_plane_count() const {
    return stages_.size() == 3 && stages_[1].in_place ? 1 : 2;
  }

  int64_t launches() const { return static_cast<int64_t>(stages_.size()); }

  std::string source_digest() const {
    auto digest = json::array();
    for (const auto &stage : stages_) digest.push_back(stage.compiled.launch_fingerprint());
    return digest.dump();
  }

  std::string describe() const override {
    std::ostringstream oss;
    oss << (stages_.front().grid_x ? "V2VectorDIF(n=" : "V2Stockham(n=")
        << length_ << ", stages=" << stages_.size();
    for (const auto &stage : stages_) {
      oss << ", radix=" << stage.radix << " span=" << stage.span;
      if (stage.grid_x) oss << " grid_per_line=" << stage.blocks(length_, 1);
      if (stage.compact) oss << " compact";
      if (stage.in_place) oss << " in_place";
      oss << " [" << stage.compiled.describe() << "]";
      if (stage.aligned) oss << " aligned=[" << stage.aligned->describe() << "]";
    }
    oss << ")";
    return oss.str();
  }

 private:
  int64_t launch_workspace(int64_t batch) const {
    if (!padded_vector_axes_) return 0;
    int64_t bytes = 0;
    for (const auto &stage : stages_) {
      auto per_program = stage.compiled.kernel->device_workspace_per_program();
      if (stage.aligned) per_program = std::max(per_program, stage.aligned->kernel->device_workspace_per_program());
      bytes = std::max(bytes, PlaneSide::checked_product(static_cast<int64_t>(per_program),
                                                       stage.blocks(length_, batch)));
    }
    return bytes;
  }

  flagfftResult execute_chunk(adaptor::DevicePtr input, adaptor::DevicePtr output,
                              adaptor::StreamHandle stream, int64_t batch, int64_t in_dist, int64_t out_dist,
                              const std::array<adaptor::DevicePtr, 2> &scratch,
                              adaptor::DevicePtr launch_workspace = 0) const {
    const int64_t elem_bytes = complex_bytes_for(dtype_);
    const std::size_t bytes = static_cast<std::size_t>(batch * length_ * elem_bytes);
    adaptor::DevicePtr cur_in = input;
    int64_t cur_in_dist = in_dist;
    for (std::size_t s = 0; s < stages_.size(); ++s) {
      const bool last = (s + 1 == stages_.size());
      const auto &st = stages_[s];
      auto cur_out = last ? output : st.in_place ? cur_in : scratch[s % 2];
      if (last && (cur_out == cur_in || (st.compact && out_dist != length_) ||
                   (st.sector_output && (out_dist != length_ || cur_out % 32)))) {
        // The compact pass owns consecutive output sectors. Copy a dense
        // temporary to each destination row when the output has a pitch.
        cur_out = scratch[s % 2] == cur_in ? scratch[1 - s % 2] : scratch[s % 2];
      }
      const int64_t cur_out_dist = last && cur_out == output ? out_dist : length_;
      const int64_t grid_x = st.compact && !st.compact_plane_lines
          ? ceil_div((st.compact_words_per_sample ? st.compact_words_per_sample : 2) *
                         length_ * batch + (cur_out % 32) / sizeof(float), st.compiled.block_size)
          : st.grid_x ? st.grid_x : st.blocks(length_, batch);
      const int64_t grid_y = st.transpose_grid_y ? st.transpose_grid_y :
          st.grid_x && !st.compact ? ceil_div(batch, st.compiled.kernel->batch_per_block) : 1;
      const int64_t grid_z = st.compact_plane_lines ? batch / st.compact_plane_lines : st.transpose_grid_y ? batch : 1;
      std::vector<JitKernelArg> args;
      args.push_back(JitKernelArg::device(cur_in));
      args.push_back(JitKernelArg::device(cur_out));
      if (st.compiled.requires_root_table) {
        args.push_back(JitKernelArg::device(roots_.get() + st.roots_byte_offset));
      }
      args.push_back(JitKernelArg::i32(static_cast<int32_t>(batch)));
      args.push_back(JitKernelArg::i64(cur_in_dist));
      args.push_back(JitKernelArg::i64(cur_out_dist));
      const auto &kernel = st.aligned && (cur_in | cur_out) % 16 == 0 ? *st.aligned : st.compiled;
      kernel.kernel->launch_args_with_workspace(stream, args, grid_x, grid_y, grid_z, launch_workspace);

      if (last && cur_out != output) {
        if (out_dist == length_) {
          adaptor::copy_device_to_device(output, cur_out, bytes, stream);
        } else {
          for (int64_t b = 0; b < batch; ++b) {
            adaptor::copy_device_to_device(output + b * out_dist * elem_bytes,
                                           cur_out + b * length_ * elem_bytes,
                                           static_cast<std::size_t>(length_ * elem_bytes),
                                           stream);
          }
        }
      }
      cur_in = cur_out;
      cur_in_dist = cur_out_dist;
    }
    return FLAGFFT_SUCCESS;
  }

  int64_t length_;
  int64_t scratch_length_;
  FourStepIO boundary_ = FourStepIO::Complex;
  std::function<std::shared_ptr<CompiledRawNode>()> make_fallback_;
  mutable std::once_flag fallback_once_;
  mutable std::shared_ptr<CompiledRawNode> fallback_;
  std::unique_ptr<SingleComplexSubmission> submission_;
  bool padded_vector_axes_;
  bool fit_matrix_workspace_;
  int64_t workspace_default_;
  std::string dtype_;
  std::vector<Stage> stages_;
  ConstantTable roots_;
  NodeWorkspace<2> workspace_;
};

template <typename Axis>
class V2FourStepNode final : public CompiledRawNode {
 public:
  V2FourStepNode(int64_t n1,
                 int64_t n2,
                 std::string dtype,
                 std::shared_ptr<Axis> row_fft,
                 std::shared_ptr<Axis> col_fft,
                 V2CompiledKernel twiddle_transpose,
                 V2CompiledKernel final_transpose, bool real_boundary = false)
      : n1_(n1),
        n2_(n2),
        dtype_(std::move(dtype)),
        row_fft_(std::move(row_fft)),
        col_fft_(std::move(col_fft)),
        twiddle_transpose_(std::move(twiddle_transpose)),
        final_transpose_(std::move(final_transpose)) {
    if constexpr (std::is_same_v<Axis, V2StockhamNode>) {
      const auto tile = std::min(final_transpose_.tile_size, twiddle_transpose_.tile_size);
      const auto x = ceil_div(n1_, tile);
      const auto y = ceil_div(n2_, tile);
      // Account for the caller's complex boundary plane as well as both
      // transpose planes. No line may exceed the launch or int32 batch limit.
      const auto bytes = (real_boundary ? 3 : 2) * n1_ * n2_ * complex_bytes_for(dtype_);
      limit_ = std::min({workspace_budget() / bytes, max_grid_blocks() / (x * y),
                         kV2MaxGridYZ, row_fft_->outer_limit(n2_), col_fft_->outer_limit(n1_)});
      if (limit_ < 1 || std::max(x, y) > kV2MaxGridYZ)
        throw std::runtime_error("staged FourStep exceeds workspace or grid capacity");
    }
  }

  int64_t chunk_limit() const { return limit_; }

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const int64_t n = n1_ * n2_;
      const int64_t elem_bytes = complex_bytes_for(dtype_);
      const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance : n;
      const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : n;
      const int64_t tile = std::min(final_transpose_.tile_size, twiddle_transpose_.tile_size);
      const int64_t grid_y = std::max(ceil_div(n1_, tile), ceil_div(n2_, tile));
      if (grid_y > kV2MaxGridYZ) return FLAGFFT_NOT_SUPPORTED;
      const auto chunk = fallback_chunk_limit(2 * n * elem_bytes,
          ceil_div(n1_, tile) * ceil_div(n2_, tile), limit_);
      return execute_chunks(input, output, ctx, chunk, in_dist * elem_bytes, out_dist * elem_bytes,
                            [this](auto in, auto out, const auto &sub) {
                              return execute_chunk(in, out, sub);
                            });
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] FourStep execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    std::ostringstream oss;
    oss << "V2FourStep(n=" << (n1_ * n2_) << "=" << n1_ << "x" << n2_
        << ", row=" << row_fft_->describe() << ", col=" << col_fft_->describe()
        << ", twiddle=[" << twiddle_transpose_.describe() << "]"
        << ", transpose=[" << final_transpose_.describe() << "])";
    if constexpr (std::is_same_v<Axis, V2StockhamNode>) {
      oss << " staged_chunk_limit=" << limit_;
    }
    return oss.str();
  }

 private:
  static flagfftResult run_axis(Axis &axis, adaptor::DevicePtr &data, adaptor::DevicePtr &spare,
                                const RawExecutionContext &ctx) {
    if constexpr (std::is_same_v<Axis, V2StockhamNode>) {
      return axis.execute_borrowed(data, spare, ctx);
    } else {
      return axis.execute(data, data, ctx);
    }
  }

  flagfftResult execute_chunk(adaptor::DevicePtr input, adaptor::DevicePtr output,
                              const RawExecutionContext &ctx) const {
    // Standard Four-Step decomposition of length N = n1 * n2:
    // View input x[n1, n2] -> transpose (n1,n2)->(n2,n1) -> FFT length n1 (batch*n2)
    // -> twiddle_transpose (n2,n1)->(n1,n2) -> FFT length n2 (batch*n1)
    // -> transpose (n1,n2)->(n2,n1) (natural output order).
    const int64_t n = n1_ * n2_;
    const int64_t elem_bytes = complex_bytes_for(dtype_);
    const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance : n;
    const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : n;
    const std::size_t bytes = static_cast<std::size_t>(ctx.batch * n * elem_bytes);
    auto work = workspace_.acquire(ctx.stream, {bytes, bytes});
    auto first = work.buffers[0].get();
    auto second = work.buffers[1].get();
    // Step 1: Transpose (n1, n2) -> (n2, n1) using final_transpose_ (plain n1 x n2 -> n2 x n1)
    {
      const int64_t t = final_transpose_.tile_size;
      std::vector<JitKernelArg> args = {
          JitKernelArg::device(input),
          JitKernelArg::device(first),
          JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
          JitKernelArg::i64(in_dist),
          JitKernelArg::i64(n),
      };
      final_transpose_.kernel->launch(ctx.stream, args, ceil_div(n1_, t), ceil_div(n2_, t),
                                      ctx.batch);
    }
    // Step 2: FFT along n1 (batch * n2 transforms)
    {
      RawExecutionContext sub {ctx.request, ctx.stream, ctx.batch * n2_, n1_, n1_};
      auto res = run_axis(*row_fft_, first, second, sub);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    // Step 3: Multiply Four-Step twiddle W_N^{sign * r * c} and transpose (n2, n1) -> (n1, n2)
    {
      const int64_t t = twiddle_transpose_.tile_size;
      std::vector<JitKernelArg> args = {
          JitKernelArg::device(first),
          JitKernelArg::device(second),
          JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
          JitKernelArg::i64(n),
          JitKernelArg::i64(n),
      };
      twiddle_transpose_.kernel->launch(ctx.stream, args, ceil_div(n2_, t), ceil_div(n1_, t),
                                        ctx.batch);
    }
    // Step 4: FFT along n2 (batch * n1 transforms)
    {
      RawExecutionContext sub {ctx.request, ctx.stream, ctx.batch * n1_, n2_, n2_};
      auto res = run_axis(*col_fft_, second, first, sub);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    // Step 5: Final transpose (n1, n2) -> (n2, n1) to natural order
    {
      const int64_t t = final_transpose_.tile_size;
      std::vector<JitKernelArg> args = {
          JitKernelArg::device(second),
          JitKernelArg::device(output),
          JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
          JitKernelArg::i64(n),
          JitKernelArg::i64(out_dist),
      };
      final_transpose_.kernel->launch(ctx.stream, args, ceil_div(n1_, t), ceil_div(n2_, t),
                                      ctx.batch);
    }
    return FLAGFFT_SUCCESS;
  }

  int64_t limit_ = kV2MaxGridYZ;
  int64_t n1_;
  int64_t n2_;
  std::string dtype_;
  std::shared_ptr<Axis> row_fft_;
  std::shared_ptr<Axis> col_fft_;
  V2CompiledKernel twiddle_transpose_;
  V2CompiledKernel final_transpose_;
  StreamWorkspace<2> workspace_;
};

ConstantTable bluestein_spectrum(int64_t length, int64_t conv_length, const std::string &direction,
                                  const std::string &dtype, adaptor::Stream *init) {
  std::vector<std::complex<double>> phase(conv_length);
  phase[0] = {1.0, 0.0};
  const auto sign = direction == "inverse" ? -1 : 1;
  for (int64_t k = 1; k < length; ++k) {
    const auto value = prime_phase((k * k) % (2 * length), length, sign);
    phase[k] = phase[conv_length - k] = value;
  }
  prime_host_fft(phase);
  const auto upload = [&]<typename Scalar>() {
    std::vector<Scalar> interleaved;
    interleaved.reserve(2 * phase.size());
    for (auto value : phase) {
      interleaved.push_back(static_cast<Scalar>(value.real()));
      interleaved.push_back(static_cast<Scalar>(value.imag()));
    }
    return upload_table(interleaved, init);
  };
  return dtype == "complex128" ? upload.template operator()<double>() : upload.template operator()<float>();
}

ConstantTable build_bluestein_chirp(int64_t length, const std::string &direction,
                                     adaptor::Stream *init) {
  const auto sign = direction == "inverse" ? 1 : -1;
  std::vector<float> chirp(2 * length);
  for (int64_t k = 0; k < length; ++k) {
    const auto value = prime_phase((k * k) % (2 * length), length, sign);
    chirp[2 * k] = static_cast<float>(value.real());
    chirp[2 * k + 1] = static_cast<float>(value.imag());
  }
  return upload_table(chirp, init);
}

struct BluesteinMiddle {
  V2CompiledKernel kernel;
  ConstantTable forward_roots, inverse_roots, twiddles;
  int64_t blocks;

  void launch(adaptor::StreamHandle stream, adaptor::DevicePtr src, adaptor::DevicePtr dst,
              adaptor::DevicePtr spectrum, int64_t count, int64_t distance) const {
    kernel.kernel->launch(stream, {JitKernelArg::device(src), JitKernelArg::device(dst),
        JitKernelArg::device(forward_roots.get()), JitKernelArg::device(twiddles.get()),
        JitKernelArg::device(inverse_roots.get()), JitKernelArg::device(spectrum),
        JitKernelArg::i32(static_cast<int32_t>(count)), JitKernelArg::i64(distance),
        JitKernelArg::i64(distance)}, blocks, count, 1);
  }

  void release_ordered(adaptor::StreamHandle stream) {
    for (auto *table : {&forward_roots, &inverse_roots, &twiddles}) table->release_ordered(stream);
  }
};

template <typename Axis>
class V2BluesteinNode final : public CompiledRawNode {
 public:
  V2BluesteinNode(int64_t length,
                  int64_t conv_length,
                  std::string direction,
                  std::string dtype,
                  std::shared_ptr<Axis> child_fwd,
                  std::shared_ptr<Axis> child_inv,
                  V2CompiledKernel prepare,
                  V2CompiledKernel pointwise,
                  V2CompiledKernel finish, int64_t limit = kBluesteinMaxBatchChunk,
                  FourStepIO io = FourStepIO::Complex, std::optional<BluesteinMiddle> middle = {})
      : length_(length),
        conv_length_(conv_length),
        output_length_(io == FourStepIO::RealForward ? length / 2 + 1 : length),
        io_(io),
        dtype_(std::move(dtype)),
        child_fwd_(std::move(child_fwd)),
        child_inv_(std::move(child_inv)),
        prepare_(std::move(prepare)),
        pointwise_(std::move(pointwise)),
        finish_(std::move(finish)),
        edge_blocks_{ceil_div(conv_length_, prepare_.block_size),
                     ceil_div(conv_length_, pointwise_.block_size),
                     ceil_div(output_length_ + (io_ == FourStepIO::RealInverse ? 7 : 0), finish_.block_size)},
        limit_(limit), middle_(std::move(middle)), workspace_(true) {
    if constexpr (staged) {
      // Both convolution FFTs alternate over the same pair of dense planes.
      // The real adapter, if present, owns one more length-N complex plane.
      limit_ = std::min({limit_, kV2MaxGridYZ, max_grid_blocks() / max_edge_blocks(),
                         child_fwd_->outer_limit(1), child_inv_->outer_limit(1)});
      if (middle_) limit_ = std::min(limit_, max_grid_blocks() / middle_->blocks);
      if (limit_ < 1) throw std::runtime_error("Bluestein convolution exceeds grid capacity");
    }
    // Publish the convolution spectrum at plan creation so first use on
    // any stream follows the same ordered submission path.
    std::optional<adaptor::Stream> init;
    if (adaptor::supports_ordered_memory()) init.emplace();
    b_fft_ = bluestein_spectrum(length_, conv_length_, direction, dtype_, init ? &*init : nullptr);
    if (middle_) {
      middle_->kernel.stage_abi.check_buffers(middle_->forward_roots.size(), middle_->twiddles.size(),
                                              middle_->inverse_roots.size(), b_fft_.size());
    }
    if (prepare_.requires_root_table || finish_.requires_root_table) {
      chirp_ = build_bluestein_chirp(length_, direction, init ? &*init : nullptr);
    }
  }

  int64_t chunk_limit() const { return limit_; }

  ~V2BluesteinNode() override {
    workspace_.retire([this](auto stream) {
      b_fft_.release_ordered(stream);
      chirp_.release_ordered(stream);
      if (middle_) middle_->release_ordered(stream);
    });
  }

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const int64_t elem_bytes = complex_bytes_for(dtype_);
      const bool real_forward = io_ == FourStepIO::RealForward;
      const bool real_inverse = io_ == FourStepIO::RealInverse;
      const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance :
                             real_inverse ? length_ / 2 + 1 : length_;
      const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : output_length_;
      const int64_t input_bytes = real_forward ? elem_bytes / 2 : elem_bytes;
      const int64_t output_bytes = real_inverse ? elem_bytes / 2 : elem_bytes;
      if (real_inverse && out_dist != length_) return FLAGFFT_NOT_SUPPORTED;
      const bool reverse_chunks = real_forward && input == output && out_dist > in_dist / 2;
      const int64_t chunk_max = std::min(ctx.batch, staged ? limit_ : fallback_chunk_limit(
          planes * conv_length_ * elem_bytes, max_edge_blocks(), limit_));
      const std::size_t buf_bytes = static_cast<std::size_t>(chunk_max * conv_length_ * elem_bytes);
      const char *setting = staged ? std::getenv("FLAGFFT_V2_TRACE_BLUESTEIN") : nullptr;
      const std::string_view progress = setting ? setting : "";
      const bool trace = progress == "submit" || progress == "event";
      const auto mark = [&](const char *phase, const char *status, int64_t offset, int64_t chunk) {
        if (trace) plan_event("bluestein.%s.%s n=%ld m=%ld offset=%ld chunk=%ld", phase, status,
                              long(length_), long(conv_length_), long(offset), long(chunk));
      };
      if (trace) plan_event("bluestein.workspace.begin bytes=%zu", planes * buf_bytes);
      flagfftResult result = FLAGFFT_SUCCESS;
      workspace_.submit(ctx.stream, {planes * buf_bytes}, [&](const auto &buffers) {
        if (trace) plan_event("bluestein.workspace.end");
        std::optional<adaptor::EventTimer> timer;
        if (progress == "event") timer.emplace();
        for (int64_t processed = 0; processed < ctx.batch; processed += chunk_max) {
          const int64_t chunk = std::min(chunk_max, ctx.batch - processed);
          const int64_t offset = reverse_chunks ? ctx.batch - processed - chunk : processed;
          const auto run = [&](const char *phase, const auto &submit) {
            mark(phase, "begin", offset, chunk);
            if (timer) timer->start(ctx.stream);
            submit();
            mark(phase, "submitted", offset, chunk);
            if (timer) {
              timer->stop(ctx.stream);
              const auto ms = timer->elapsed_ms();
              plan_event("bluestein.%s.complete offset=%ld chunk=%ld device_ms=%.6f",
                         phase, long(offset), long(chunk), double(ms));
            }
          };
          const adaptor::DevicePtr in_ptr = input + offset * in_dist * input_bytes;
          const adaptor::DevicePtr out_ptr = output + offset * out_dist * output_bytes;
          auto scratch = buffers[0];
          auto spare = scratch + buf_bytes;
          const auto edge_args = [&](const V2CompiledKernel &edge, adaptor::DevicePtr src,
                                     adaptor::DevicePtr dst, int64_t source_dist, int64_t target_dist) {
            std::vector<JitKernelArg> args{JitKernelArg::device(src), JitKernelArg::device(dst)};
            if (edge.requires_root_table) args.push_back(JitKernelArg::device(chirp_.get()));
            args.push_back(JitKernelArg::i32(static_cast<int32_t>(chunk)));
            args.push_back(JitKernelArg::i64(source_dist));
            args.push_back(JitKernelArg::i64(target_dist));
            return args;
          };
          // 1. Prepare padded chirped sequence
          run("prepare", [&] {
            prepare_.kernel->launch(ctx.stream, edge_args(prepare_, in_ptr, scratch, in_dist, conv_length_),
                                    edge_blocks_[0], chunk, 1);
          });
          if constexpr (std::is_same_v<Axis, V2FusedFourStepNode>) {
            if (middle_) {
              run("forward_row", [&] {
                child_fwd_->launch_convolution_edge(ctx.stream, scratch, spare, chunk, true);
              });
              run("pointwise_middle", [&] {
                middle_->launch(ctx.stream, spare, scratch, b_fft_.get(), chunk, conv_length_);
              });
              run("inverse_column", [&] {
                child_inv_->launch_convolution_edge(ctx.stream, scratch, spare, chunk, false);
              });
              std::swap(scratch, spare);
            }
          }
          if (!middle_) {
            // 2. Forward FFT of length M
            run("forward", [&] {
              RawExecutionContext sub {ctx.request, ctx.stream, chunk, conv_length_, conv_length_};
              if constexpr (staged) result = child_fwd_->execute_borrowed(scratch, spare, sub);
              else result = child_fwd_->execute(scratch, scratch, sub);
            });
            if (result != FLAGFFT_SUCCESS) return;
            // 3. Pointwise multiply with B_fft
            run("pointwise", [&] {
              std::vector<JitKernelArg> args = {
                  JitKernelArg::device(scratch),
                  JitKernelArg::device(b_fft_.get()),
                  JitKernelArg::device(scratch),
                  JitKernelArg::i32(static_cast<int32_t>(chunk)),
              };
              pointwise_.kernel->launch(ctx.stream, args, edge_blocks_[1], chunk, 1);
            });
            // 4. Inverse FFT of length M
            run("inverse", [&] {
              RawExecutionContext sub {ctx.request, ctx.stream, chunk, conv_length_, conv_length_};
              if constexpr (staged) result = child_inv_->execute_borrowed(scratch, spare, sub);
              else result = child_inv_->execute(scratch, scratch, sub);
            });
            if (result != FLAGFFT_SUCCESS) return;
          }
          // 5. Finish (scale 1/M and multiply chirp)
          run("finish", [&] {
            const auto blocks = real_inverse
                ? ceil_div(chunk * length_ + (out_ptr % 32) / sizeof(float), finish_.block_size)
                : edge_blocks_[2];
            finish_.kernel->launch(ctx.stream, edge_args(finish_, scratch, out_ptr, conv_length_, out_dist),
                                    blocks, real_inverse ? 1 : chunk, 1);
          });
        }
      });
      return result;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] Bluestein execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    std::ostringstream oss;
    const char *kind = io_ == FourStepIO::RealForward ? "V2RealForwardBluestein" :
                       io_ == FourStepIO::RealInverse ? "V2RealInverseBluestein" : "V2Bluestein";
    oss << kind << "(n=" << length_ << ", conv=" << conv_length_;
    if constexpr (staged) {
      oss << ", batch_chunk=" << limit_ << ", planes=" << planes
          << ", workspace_bytes=" << limit_ * planes * conv_length_ * complex_bytes_for(dtype_)
          << ", edge_grid_x=" << edge_blocks_[0] << "/" << edge_blocks_[1] << "/" << edge_blocks_[2];
    }
    if constexpr (std::is_same_v<Axis, V2FusedFourStepNode>) {
      if (middle_) {
        oss << ", forward_row=[" << child_fwd_->convolution_edge_description(true)
            << "], middle=[" << middle_->kernel.describe() << "], inverse_column=["
            << child_inv_->convolution_edge_description(false) << "], launches_per_chunk=5";
      }
    }
    if (!middle_) {
      oss << ", forward=" << child_fwd_->describe() << ", inverse=" << child_inv_->describe();
    }
    oss << ", prepare=[" << prepare_.describe() << "]";
    if (!middle_) oss << ", pointwise=[" << pointwise_.describe() << "]";
    oss << ", finish=[" << finish_.describe() << "])";
    return oss.str();
  }

 private:
  static constexpr bool staged = !std::is_same_v<Axis, CompiledRawNode>;
  static constexpr int64_t planes = staged ? 2 : 1;
  int64_t max_edge_blocks() const { return *std::max_element(edge_blocks_.begin(), edge_blocks_.end()); }
  int64_t length_;
  int64_t conv_length_;
  int64_t output_length_;
  FourStepIO io_;
  std::string dtype_;
  std::shared_ptr<Axis> child_fwd_;
  std::shared_ptr<Axis> child_inv_;
  V2CompiledKernel prepare_;
  V2CompiledKernel pointwise_;
  V2CompiledKernel finish_;
  std::array<int64_t, 3> edge_blocks_;
  int64_t limit_;
  ConstantTable b_fft_;
  ConstantTable chirp_;
  std::optional<BluesteinMiddle> middle_;
  mutable NodeWorkspace<1> workspace_;
};

class V2Real1DNode final : public CompiledRawNode {
 public:
  V2Real1DNode(int64_t length,
               bool inverse,
               std::string dtype,
               V2CompiledKernel pre_kernel,
               std::shared_ptr<CompiledRawNode> complex_fft,
               V2CompiledKernel post_kernel, int64_t limit)
      : length_(length),
        inverse_(inverse),
        dtype_(std::move(dtype)),
        pre_kernel_(std::move(pre_kernel)),
        complex_fft_(std::move(complex_fft)),
        post_kernel_(std::move(post_kernel)), limit_(limit) {}

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const int64_t half = length_ / 2 + 1;
      const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance : (inverse_ ? half : length_);
      const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : (inverse_ ? length_ : half);
      const int64_t scalar_bytes = real_bytes_for(dtype_);
      const auto chunk = fallback_chunk_limit(length_ * complex_bytes_for(dtype_),
          std::max(ceil_div(input_boundary_length(), pre_kernel_.block_size),
                   ceil_div(inverse_ ? length_ : half, post_kernel_.block_size)), limit_);
      return execute_chunks(input, output, ctx, chunk, in_dist * scalar_bytes * (inverse_ ? 2 : 1),
                            out_dist * scalar_bytes * (inverse_ ? 1 : 2),
                            [this](auto in, auto out, const auto &sub) {
                              return execute_chunk(in, out, sub);
                            });
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] Real1D execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    std::ostringstream oss;
    oss << "V2Real1D(" << (inverse_ ? "c2r" : "r2c") << ", n=" << length_
        << ", pre=[" << pre_kernel_.describe() << "], child=" << complex_fft_->describe()
        << ", post=[" << post_kernel_.describe() << "])";
    return oss.str();
  }

 private:
  int64_t input_boundary_length() const {
    return inverse_ && pre_kernel_.vector_io ? length_ / 2 + 1 : length_;
  }

  flagfftResult execute_chunk(adaptor::DevicePtr input, adaptor::DevicePtr output,
                              const RawExecutionContext &ctx) const {
    const int64_t half = length_ / 2 + 1;
    const int64_t default_in = inverse_ ? half : length_;
    const int64_t default_out = inverse_ ? length_ : half;
    const int64_t in_dist = ctx.input_distance > 0 ? ctx.input_distance : default_in;
    const int64_t out_dist = ctx.output_distance > 0 ? ctx.output_distance : default_out;
    const std::size_t bytes =
        static_cast<std::size_t>(ctx.batch * length_ * complex_bytes_for(dtype_));
    auto work = workspace_.acquire(ctx.stream, {bytes});
    // 1. Pre-boundary (real->complex or hermitian expand)
    {
      const int64_t grid_x = ceil_div(input_boundary_length(), pre_kernel_.block_size);
      std::vector<JitKernelArg> args = {
          JitKernelArg::device(input),
          JitKernelArg::device(work.buffers[0].get()),
          JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
          JitKernelArg::i64(in_dist),
          JitKernelArg::i64(length_),
      };
      pre_kernel_.kernel->launch(ctx.stream, args, grid_x, ctx.batch, 1);
    }
    // 2. Full complex 1D FFT
    {
      RawExecutionContext sub {ctx.request, ctx.stream, ctx.batch, length_, length_};
      auto res = complex_fft_->execute(work.buffers[0].get(), work.buffers[0].get(), sub);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    // 3. Post-boundary (half-pack or complex->real)
    {
      const int64_t post_len = inverse_ ? length_ : half;
      const int64_t grid_x = ceil_div(post_len, post_kernel_.block_size);
      std::vector<JitKernelArg> args = {
          JitKernelArg::device(work.buffers[0].get()),
          JitKernelArg::device(output),
          JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
          JitKernelArg::i64(length_),
          JitKernelArg::i64(out_dist),
      };
      post_kernel_.kernel->launch(ctx.stream, args, grid_x, ctx.batch, 1);
    }
    return FLAGFFT_SUCCESS;
  }

  int64_t length_;
  bool inverse_;
  std::string dtype_;
  V2CompiledKernel pre_kernel_;
  std::shared_ptr<CompiledRawNode> complex_fft_;
  V2CompiledKernel post_kernel_;
  int64_t limit_;
  StreamWorkspace<1> workspace_;
};

class V2TwoDimNode final : public CompiledRawNode {
 public:
  V2TwoDimNode(int64_t n0,
               int64_t n1,
               bool real_fwd,
               bool real_inv,
               std::string dtype,
               std::shared_ptr<CompiledRawNode> row_plan,
               std::shared_ptr<CompiledRawNode> col_plan,
               V2CompiledKernel t_rc,
               V2CompiledKernel t_cr)
      : n0_(n0),
        n1_(n1),
        n1_spec_((real_fwd || real_inv) ? (n1 / 2 + 1) : n1),
        real_fwd_(real_fwd),
        real_inv_(real_inv),
        dtype_(std::move(dtype)),
        row_plan_(std::move(row_plan)),
        col_plan_(std::move(col_plan)),
        t_rc_(std::move(t_rc)),
        t_cr_(std::move(t_cr)) {}

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const int64_t spec_elems = n0_ * n1_spec_;
      const int64_t scalar_bytes = real_bytes_for(dtype_);
      const int64_t tile = std::min(t_rc_.tile_size, t_cr_.tile_size);
      const int64_t grid_y = std::max(ceil_div(n0_, tile), ceil_div(n1_spec_, tile));
      if (grid_y > kV2MaxGridYZ) return FLAGFFT_NOT_SUPPORTED;
      const auto chunk = fallback_chunk_limit(2 * spec_elems * complex_bytes_for(dtype_),
          ceil_div(n0_, tile) * ceil_div(n1_spec_, tile), kV2MaxGridYZ);
      const int64_t real_stride = n0_ * n1_ * scalar_bytes;
      const int64_t complex_stride = 2 * spec_elems * scalar_bytes;
      return execute_chunks(input, output, ctx, chunk, real_fwd_ ? real_stride : complex_stride,
                            real_inv_ ? real_stride : complex_stride,
                            [this](auto in, auto out, const auto &sub) {
                              return execute_chunk(in, out, sub);
                            });
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] 2D execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    std::ostringstream oss;
    oss << "V2TwoDim(n=" << n0_ << "x" << n1_ << ", row=" << row_plan_->describe()
        << ", col=" << col_plan_->describe()
        << ", transpose_rc=[" << t_rc_.describe() << "], transpose_cr=[" << t_cr_.describe()
        << "])";
    return oss.str();
  }

 private:
  flagfftResult execute_chunk(adaptor::DevicePtr input, adaptor::DevicePtr output,
                              const RawExecutionContext &ctx) const {
    const int64_t spec_elems = n0_ * n1_spec_;
    const std::size_t bytes =
        static_cast<std::size_t>(ctx.batch * spec_elems * complex_bytes_for(dtype_));
    auto work = workspace_.acquire(ctx.stream, {bytes, bytes});

    if (real_inv_) {
      // C2R/Z2D: transpose (n0, half_n1)->(half_n1, n0) -> col IFFT(n0) ->
      // transpose (half_n1, n0)->(n0, half_n1) -> row C2R(n1)
      const int64_t t1 = t_rc_.tile_size;
      t_rc_.kernel->launch(ctx.stream,
                           {JitKernelArg::device(input), JitKernelArg::device(work.buffers[0].get()),
                            JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
                            JitKernelArg::i64(spec_elems), JitKernelArg::i64(spec_elems)},
                           ceil_div(n0_, t1), ceil_div(n1_spec_, t1), ctx.batch);
      RawExecutionContext col_ctx {ctx.request, ctx.stream, ctx.batch * n1_spec_, n0_, n0_};
      auto res = col_plan_->execute(work.buffers[0].get(), work.buffers[0].get(), col_ctx);
      if (res != FLAGFFT_SUCCESS) return res;
      const int64_t t2 = t_cr_.tile_size;
      t_cr_.kernel->launch(ctx.stream,
                           {JitKernelArg::device(work.buffers[0].get()), JitKernelArg::device(work.buffers[1].get()),
                            JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
                            JitKernelArg::i64(spec_elems), JitKernelArg::i64(spec_elems)},
                           ceil_div(n1_spec_, t2), ceil_div(n0_, t2), ctx.batch);
      RawExecutionContext row_ctx {ctx.request, ctx.stream, ctx.batch * n0_, n1_spec_, n1_};
      return row_plan_->execute(work.buffers[1].get(), output, row_ctx);
    }

    // C2C/Z2Z/R2C/D2Z: row FFT(n1) -> transpose (n0, n1_spec)->(n1_spec, n0) ->
    // col FFT(n0) -> transpose (n1_spec, n0)->(n0, n1_spec)
    {
      RawExecutionContext row_ctx {ctx.request, ctx.stream, ctx.batch * n0_, n1_, n1_spec_};
      auto res = row_plan_->execute(input, work.buffers[0].get(), row_ctx);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    {
      const int64_t t1 = t_rc_.tile_size;
      t_rc_.kernel->launch(ctx.stream,
                           {JitKernelArg::device(work.buffers[0].get()), JitKernelArg::device(work.buffers[1].get()),
                            JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
                            JitKernelArg::i64(spec_elems), JitKernelArg::i64(spec_elems)},
                           ceil_div(n0_, t1), ceil_div(n1_spec_, t1), ctx.batch);
    }
    {
      RawExecutionContext col_ctx {ctx.request, ctx.stream, ctx.batch * n1_spec_, n0_, n0_};
      auto res = col_plan_->execute(work.buffers[1].get(), work.buffers[1].get(), col_ctx);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    {
      const int64_t t2 = t_cr_.tile_size;
      t_cr_.kernel->launch(ctx.stream,
                           {JitKernelArg::device(work.buffers[1].get()), JitKernelArg::device(output),
                            JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
                            JitKernelArg::i64(spec_elems), JitKernelArg::i64(spec_elems)},
                           ceil_div(n1_spec_, t2), ceil_div(n0_, t2), ctx.batch);
    }
    return FLAGFFT_SUCCESS;
  }

  int64_t n0_;
  int64_t n1_;
  int64_t n1_spec_;
  bool real_fwd_;
  bool real_inv_;
  std::string dtype_;
  std::shared_ptr<CompiledRawNode> row_plan_;
  std::shared_ptr<CompiledRawNode> col_plan_;
  V2CompiledKernel t_rc_;
  V2CompiledKernel t_cr_;
  StreamWorkspace<2> workspace_;
};

class V2ThreeDimNode final : public CompiledRawNode {
 public:
  V2ThreeDimNode(int64_t n0,
                 int64_t n1,
                 int64_t n2,
                 bool real_fwd,
                 bool real_inv,
                 std::string dtype,
                 std::shared_ptr<CompiledRawNode> n2_plan,
                 std::shared_ptr<CompiledRawNode> n1_plan,
                 std::shared_ptr<CompiledRawNode> n0_plan,
                 V2CompiledKernel rot_a,
                 V2CompiledKernel rot_b,
                 V2CompiledKernel rot_c)
      : n0_(n0),
        n1_(n1),
        n2_(n2),
        n2_spec_((real_fwd || real_inv) ? (n2 / 2 + 1) : n2),
        real_fwd_(real_fwd),
        real_inv_(real_inv),
        dtype_(std::move(dtype)),
        n2_plan_(std::move(n2_plan)),
        n1_plan_(std::move(n1_plan)),
        n0_plan_(std::move(n0_plan)),
        rot_a_(std::move(rot_a)),
        rot_b_(std::move(rot_b)),
        rot_c_(std::move(rot_c)) {}

  flagfftResult execute(adaptor::DevicePtr input,
                        adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const int64_t spec_elems = n0_ * n1_ * n2_spec_;
      const int64_t scalar_bytes = real_bytes_for(dtype_);
      const int64_t block = std::min({rot_a_.block_size, rot_b_.block_size, rot_c_.block_size});
      const auto chunk = fallback_chunk_limit(2 * spec_elems * complex_bytes_for(dtype_),
          ceil_div(spec_elems, block), kV2MaxGridYZ);
      const int64_t real_stride = n0_ * n1_ * n2_ * scalar_bytes;
      const int64_t complex_stride = 2 * spec_elems * scalar_bytes;
      return execute_chunks(input, output, ctx, chunk, real_fwd_ ? real_stride : complex_stride,
                            real_inv_ ? real_stride : complex_stride,
                            [this](auto in, auto out, const auto &sub) {
                              return execute_chunk(in, out, sub);
                            });
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] 3D execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override {
    std::ostringstream oss;
    oss << "V2ThreeDim(n=" << n0_ << "x" << n1_ << "x" << n2_
        << ", n2=" << n2_plan_->describe() << ", n1=" << n1_plan_->describe()
        << ", n0=" << n0_plan_->describe()
        << ", rotate_a=[" << rot_a_.describe() << "], rotate_b=[" << rot_b_.describe()
        << "], rotate_c=[" << rot_c_.describe() << "])";
    return oss.str();
  }

 private:
  flagfftResult execute_chunk(adaptor::DevicePtr input, adaptor::DevicePtr output,
                              const RawExecutionContext &ctx) const {
    // Three cyclic 201 rotations:
    // (n0, n1, n2s) --rot_a--> (n2s, n0, n1) --rot_b--> (n1, n2s, n0) --rot_c--> (n0, n1, n2s)
    const int64_t total = n0_ * n1_ * n2_spec_;
    const std::size_t bytes =
        static_cast<std::size_t>(ctx.batch * total * complex_bytes_for(dtype_));
    auto work = workspace_.acquire(ctx.stream, {bytes, bytes});

    auto launch_rot = [&](const V2CompiledKernel &k, adaptor::DevicePtr src,
                          adaptor::DevicePtr dst) {
      k.kernel->launch(ctx.stream,
                       {JitKernelArg::device(src), JitKernelArg::device(dst),
                        JitKernelArg::i32(static_cast<int32_t>(ctx.batch)),
                        JitKernelArg::i64(total), JitKernelArg::i64(total)},
                       ceil_div(total, k.block_size), ctx.batch, 1);
    };

    if (real_inv_) {
      launch_rot(rot_a_, input, work.buffers[0].get());
      RawExecutionContext c1 {ctx.request, ctx.stream, ctx.batch * n2_spec_ * n0_, n1_, n1_};
      auto res = n1_plan_->execute(work.buffers[0].get(), work.buffers[0].get(), c1);
      if (res != FLAGFFT_SUCCESS) return res;
      launch_rot(rot_b_, work.buffers[0].get(), work.buffers[1].get());
      RawExecutionContext c0 {ctx.request, ctx.stream, ctx.batch * n1_ * n2_spec_, n0_, n0_};
      res = n0_plan_->execute(work.buffers[1].get(), work.buffers[1].get(), c0);
      if (res != FLAGFFT_SUCCESS) return res;
      launch_rot(rot_c_, work.buffers[1].get(), work.buffers[0].get());
      RawExecutionContext c2 {ctx.request, ctx.stream, ctx.batch * n0_ * n1_, n2_spec_, n2_};
      return n2_plan_->execute(work.buffers[0].get(), output, c2);
    }

    {
      RawExecutionContext c2 {ctx.request, ctx.stream, ctx.batch * n0_ * n1_, n2_, n2_spec_};
      auto res = n2_plan_->execute(input, work.buffers[0].get(), c2);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    launch_rot(rot_a_, work.buffers[0].get(), work.buffers[1].get());
    {
      RawExecutionContext c1 {ctx.request, ctx.stream, ctx.batch * n2_spec_ * n0_, n1_, n1_};
      auto res = n1_plan_->execute(work.buffers[1].get(), work.buffers[1].get(), c1);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    launch_rot(rot_b_, work.buffers[1].get(), work.buffers[0].get());
    {
      RawExecutionContext c0 {ctx.request, ctx.stream, ctx.batch * n1_ * n2_spec_, n0_, n0_};
      auto res = n0_plan_->execute(work.buffers[0].get(), work.buffers[0].get(), c0);
      if (res != FLAGFFT_SUCCESS) return res;
    }
    launch_rot(rot_c_, work.buffers[0].get(), output);
    return FLAGFFT_SUCCESS;
  }

  int64_t n0_;
  int64_t n1_;
  int64_t n2_;
  int64_t n2_spec_;
  bool real_fwd_;
  bool real_inv_;
  std::string dtype_;
  std::shared_ptr<CompiledRawNode> n2_plan_;
  std::shared_ptr<CompiledRawNode> n1_plan_;
  std::shared_ptr<CompiledRawNode> n0_plan_;
  V2CompiledKernel rot_a_;
  V2CompiledKernel rot_b_;
  V2CompiledKernel rot_c_;
  StreamWorkspace<2> workspace_;
};

// ---------------------------------------------------------------------------
// Recursive V2 1D Complex / Real Plan Builders
// ---------------------------------------------------------------------------

// Keep this set in sync with the indexed shared-memory emitter's codelets.
constexpr int64_t kResidentStockhamRadices[] = {17, 15, 13, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2};

struct ResidentStockhamAxis {
  std::vector<int64_t> factors;
  int64_t pack = 0;
  double cost = std::numeric_limits<double>::infinity();
};

ResidentStockhamAxis resident_stockham_axis(int64_t length, int64_t lines, int64_t batch,
                                            int64_t bytes, const json &caps, bool fourstep,
                                            bool compact_codelets = false, bool short_binary = false) {
  if (!wide_register_only_exchange(caps)) return {};
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto cores = std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}));
  const auto shared = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto threads = std::min(fourstep ? 8 * wave : 2 * wave,
                                caps.value("max_threads_per_block", int64_t{1024}));
  if (ceil_power_of_two(length) * bytes > shared / 2) return {};
  if (!fourstep && (bytes != 16 || length <= wave || length > 4 * wave || is_pow2(length))) return {};
  ResidentStockhamAxis best;
  std::vector<int64_t> factors;
  const auto search = [&](const auto &visit, int64_t remaining, int64_t max_radix) -> void {
    if (remaining == 1) {
      if (factors.size() < (fourstep ? 2u : 3u)) return;
      // Prefer populated 64-byte exchanges. In a sparse grid, narrower
      // CTAs preserve independent work for the remaining processors.
      const auto edge_pack = short_binary ? 256 / bytes : std::min(int64_t{8}, 64 / bytes);
      const auto max_pack = fourstep ? std::max(int64_t{1}, std::min(edge_pack, (lines * batch) / cores)) : 1;
      for (int64_t pack = 1; pack <= max_pack; pack *= 2) {
        if (pack > lines) continue;
        const bool sparse = fourstep && batch == 1 && bytes > int64_t{sizeof(uint64_t)} &&
            lines < 2 * edge_pack * cores;
        int64_t padded = 0;
        int64_t work = 0;
        double codelet_work = 0;
        for (const auto radix : factors) {
          const auto lanes = ceil_power_of_two(length / radix);
          padded = std::max(padded, lanes * ceil_power_of_two(radix));
          work = std::max(work, lanes);
          // At low grid occupancy a spilled register cannot be hidden
          // by another resident block. Count both live vectors of each
          // butterfly when sparse transfers use more than one word.
          const double excess = sparse
              ? std::max(0.0, 2.0 * radix * bytes / std::max(int64_t{1}, registers) - 1.0)
              : 0.0;
          codelet_work += double(lanes * radix) * (1.0 + 0.035 * radix + 4.0 * excess);
        }
        const auto block_threads = fourstep
            ? std::min(threads, std::max((short_binary ? 2 : 4) * wave, work * pack)) : threads;
        if (padded * pack * bytes > shared || 2 * padded * pack * bytes > block_threads * registers) continue;
        // Charge each stage for butterfly work, each CTA for its scheduling
        // and each tile for edge traffic. Odd row widths can be masked.
        const double cost = codelet_work / double(length) + 8.0 / double(pack) +
                            double(lines % pack) / double(lines);
        if (cost < best.cost) best = {factors, pack, cost};
      }
      return;
    }
    if (factors.size() == 5) return;
    for (const auto radix : kResidentStockhamRadices) {
      if (!compact_codelets && (radix == 12 || radix == 15)) continue;
      if (radix > max_radix || remaining % radix != 0) continue;
      factors.push_back(radix);
      visit(visit, remaining / radix, radix);
      factors.pop_back();
    }
  };
  search(search, length, fourstep ? 17 : 7);
  return best;
}

enum class MixedAxisAccess { Aligned, Standalone, PairedRow, GatherColumns };

constexpr int64_t kColumnSectorBytes = 32;

// A register CT split pads both dimensions and can turn a short odd
// codelet into a whole unrolled sub-FFT. Instead budget each exchange
// separately. The indexed implementation pads the digit bank as well as
// the lanes; explicit shared memory only needs a single padded row.
ResidentStockhamAxis compact_mixed_axis(int64_t length, int64_t bytes, const json &caps,
                                       int64_t line_alignment = 1,
                                       MixedAxisAccess access = MixedAxisAccess::Aligned,
                                       int64_t radix_budget = 12) {
  const auto wave = caps.value("warp_size", int64_t{1});
  const auto shared = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto threads = std::min(int64_t{512}, caps.value("max_threads_per_block", int64_t{0}));
  // A standalone row never interleaves adjacent slots. On a wide wave
  // with explicit shared memory it only needs one sector of alignment.
  const bool indexed = !caps.value("supports_tle_smem", false);
  const bool single_row = access == MixedAxisAccess::Standalone;
  const auto alignment_bytes = single_row && !indexed && wave > 32 ? 32 : 64;
  const auto vector_width = access == MixedAxisAccess::PairedRow ? 2 : alignment_bytes / bytes;
  if (wave <= 1 || length <= 4 * wave || length > shared / bytes || is_pow2(length) ||
      length % vector_width != 0 || threads < 2 * wave) return {};
  ResidentStockhamAxis best;
  std::vector<int64_t> factors;
  const auto search = [&](const auto &visit, int64_t left, int64_t limit) -> void {
    if (left == 1) {
      int64_t bank = ceil_power_of_two(length);
      double work = 0;
      // All digits share one block. A short butterfly bank cannot
      // reclaim lanes from the waves needed for the real boundary.
      const bool wide = single_row && !indexed && wave > 32;
      const auto floor = wide ? std::min(2 * wave, ceil_power_of_two(length / 8)) : 1;
      for (auto radix : factors) {
        const auto lanes = ceil_power_of_two(length / radix);
        if (indexed) bank = std::max(bank, lanes * ceil_power_of_two(radix));
        work += double(std::max(lanes, floor) * radix) * (1.0 + 0.035 * radix);
        if (wide) work += 2 * wave;
        // A padded butterfly beyond the thread budget serializes its
        // second set of operands on the same physical lanes.
        if (single_row && !indexed && lanes > threads) work += double((lanes - threads) * radix);
      }
      if (bank > shared / bytes || 2 * bank * bytes > registers * threads) return;
      int64_t pack = 1;
      while (line_alignment % (2 * pack) == 0 && 2 * pack * bytes <= 64 &&
             4 * pack * bank * bytes <= std::min(shared, registers * threads)) pack *= 2;
      // A sector of adjacent columns can occupy a single CTA if
      // the padded lane bank fits in shared memory and both live
      // banks fit in the register budget of that CTA.
      if (access == MixedAxisAccess::GatherColumns && line_alignment == kColumnSectorBytes / bytes &&
          bank * kColumnSectorBytes <= std::min(shared, registers * threads / 2)) {
        pack = line_alignment;
      }
      const double cost = work / length + double(bank) / length + 1.0 / pack;
      if (cost < best.cost) best = {factors, pack, cost};
      return;
    }
    if (factors.size() >= 4) return;
    if (!indexed && limit >= 16 && left % 16 == 0) {
      // A full binary codelet can remove a round of mixed exchange
      // without padding the second digit bank in explicit memory.
      factors.push_back(16);
      visit(visit, left / 16, 16);
      factors.pop_back();
    }
    for (auto radix : kResidentStockhamRadices) {
      if (radix > limit || left % radix != 0) continue;
      factors.push_back(radix);
      visit(visit, left / radix, radix);
      factors.pop_back();
    }
  };
  search(search, length, std::min(radix_budget, registers / bytes));
  return best;
}

struct FourStepSplit {
  int64_t row;
  int64_t col;
  int64_t row_register_budget;
  int64_t col_register_budget;
  bool split_column = false;
  int64_t column_prepare = 0;
  bool resident_stockham = false;
  bool compact_codelets = false;
  bool real_pairs = false;
};

// Pairing halves the grid. On short waves, keep both odd axes in two
// single-bank stages and reserve one wave of complex values per lane
// for the vertical FFT or the final butterfly and its reflected partner.
bool short_wave_real_pairs(const json &caps, const FourStepSplit &split, int64_t pairs) {
  const auto wave = caps.value("warp_size", int64_t{0});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
  const auto cores = caps.value("multiprocessor_count", int64_t{0});
  if (wave > 32 || !supports_local_exchange(caps) || cores < 1 ||
      wave * int64_t{sizeof(uint64_t)} > registers || split.split_column ||
      split.column_prepare || split.resident_stockham || std::min(split.row, split.col) < wave ||
      pairs < ceil_div(8 * cores, std::min(split.row, split.col))) return false;
  for (const auto axis : {split.row, split.col}) {
    const auto cost = cooperative_axis_cost(axis, axis, wave);
    // A subwave first digit packs multiple strips per lane. The mirror
    // needs one strip per lane and two terminal digits in the bank.
    if (cost.stages != 2 || cost.nested_prime_work || cost.largest_radix <= wave / 2 ||
        cost.largest_radix > wave || 2 * cost.smallest_radix > wave) return false;
  }
  return true;
}

// A radix-count optimum can still leave only one strided line per
// workgroup. Seek a split whose padded axes each admit at least two
// neighboring lines and two resident workgroups. The smaller producer
// also shortens the phase recurrence on the strided input edge.
FourStepSplit table_fourstep_split(int64_t n, int64_t bytes, FourStepSplit split, const json &caps) {
  if (!prefers_local_axis(caps) || bytes != sizeof(uint64_t) || !split.row || !split.col ||
      split.split_column || split.column_prepare || split.resident_stockham) return {};
  const auto wave = caps.value("warp_size", int64_t{1});
  const auto threads = caps.value("max_threads_per_block", int64_t{0});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto limit = std::min({local / (4 * bytes), 2 * wave * registers / bytes,
                               4 * threads, int64_t{kMaxPower2LeafLength}});
  if (limit < wave || n / limit > limit || ceil_power_of_two(std::max(split.row, split.col)) <= limit)
    return {};
  const auto sector = 64 / bytes;
  auto width = [&](int64_t length) -> int64_t {
    const auto padded = ceil_power_of_two(length);
    if (padded > limit || length % sector) return 0;
    // Each remaining digit must have a short butterfly.
    for (int64_t digit : {2, 3, 5, 7}) {
      while (length % digit == 0) length /= digit;
    }
    if (length != 1) return 0;
    const auto pack = std::min({sector, local / (2 * padded * bytes), 8 * threads / padded});
    return std::bit_floor(static_cast<uint64_t>(pack));
  };
  FourStepSplit best{};
  std::tuple<int64_t, int64_t, int64_t> cost{n, n, n};
  for (int64_t row = std::max(wave, ceil_div(n, limit)); row <= n / row; ++row) {
    if (n % row) continue;
    const auto col = n / row;
    const auto a = width(row);
    const auto b = width(col);
    // The producer also streams the phase recurrence. Keep at
    // least half a sector contiguous there, even when both axes
    // could otherwise just fit with a pair of neighboring lines.
    if (a < sector / 2 || b < 2) continue;
    const auto score = std::tuple{sector / a + sector / b, ceil_power_of_two(row) +
                                  ceil_power_of_two(col), col - row};
    if (score < cost) {
      best = {row, col, 0, 0};
      cost = score;
    }
  }
  return best;
}

enum class ResidentFourStepPolicy { Default, Balanced, ColumnStores, BatchedComplex, SparseStores, SparseRows };

FourStepSplit resident_fourstep_split(int64_t n, int64_t bytes, int64_t batch, const json &caps,
                                      int64_t min_pack = 1,
                                      ResidentFourStepPolicy policy = ResidentFourStepPolicy::Default) {
  if (!wide_register_only_exchange(caps) || n <= kMaxPower2LeafLength ||
      n > workspace_budget(kFusedFourStepWorkspaceBytes) / (2 * bytes)) return {};
  const auto limit = caps.value("max_dynamic_shared_memory", int64_t{0}) / (2 * bytes);
  const auto cores = std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}));
  const bool mixed = !is_pow2(n);
  const bool balance_edges = policy != ResidentFourStepPolicy::Default;
  const bool sparse_stores = policy == ResidentFourStepPolicy::SparseStores;
  const bool prioritize_column = policy == ResidentFourStepPolicy::ColumnStores || sparse_stores;
  // Compound codelets can reduce the padded row tile when a wide value
  // leaves too few lines per column CTA.
  const bool compact_codelets = bytes > int64_t{sizeof(uint64_t)} &&
      (policy == ResidentFourStepPolicy::ColumnStores || policy == ResidentFourStepPolicy::BatchedComplex);
  FourStepSplit best{};
  double lowest = std::numeric_limits<double>::infinity();
  for (int64_t d = std::max(int64_t{2}, ceil_div(n, std::max(int64_t{1}, limit)));
       d <= std::min(n / d, limit); ++d) {
    if (n % d != 0) continue;
    const auto q = n / d;
    // Mixed-radix packing pays off when multiple tiles per processor
    // can cover the exchange and its strided memory traffic.
    if (mixed && batch < ceil_div((balance_edges ? 1 : 8) * cores, d)) continue;
    const auto short_axis = resident_stockham_axis(d, q, batch, bytes, caps, true, compact_codelets);
    const auto long_axis = resident_stockham_axis(q, d, batch, bytes, caps, true, compact_codelets);
    if (std::min(short_axis.pack, long_axis.pack) < min_pack ||
        std::max(short_axis.pack, long_axis.pack) < 2) continue;
    if (policy == ResidentFourStepPolicy::SparseRows) {
      // Replacing a short segmented row must still cover every processor
      // on both passes. Each edge should fill a sector without spilling
      // the live input and output vectors of a butterfly.
      const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
      const auto covered = [&](const ResidentStockhamAxis &axis, int64_t lines) {
        const auto widest = *std::max_element(axis.factors.begin(), axis.factors.end());
        return axis.pack * bytes >= 64 && lines / axis.pack >= cores && 2 * widest * bytes <= registers;
      };
      if (!covered(short_axis, q) || !covered(long_axis, d)) continue;
    }
    const auto check = [&](int64_t row, int64_t col, const ResidentStockhamAxis &first,
                           const ResidentStockhamAxis &second) {
      // The row pass has both a strided load and strided store plus a
      // cross-axis phase. Charge large individual butterflies at this edge
      // instead of tying the most register-heavy codelets to strided I/O.
      const auto radix = *std::max_element(first.factors.begin(), first.factors.end());
      const auto misalignment = first.pack - std::gcd(col, first.pack);
      auto cost = first.cost + second.cost + 0.25 * std::abs(std::log2(double(col) / row)) +
                  0.3 * std::max(int64_t{0}, radix - 10) + 0.5 * double(misalignment) / first.pack;
      if (balance_edges && (batch > 1 || sparse_stores)) {
        // The column's final exchange writes adjacent frequencies using
        // the line pack. Give narrow stores and uneven sectors more weight.
        const auto sector = 64 / bytes;
        cost += (prioritize_column ? 4.0 : 1.0) * double(sector) / second.pack +
                double(sector - std::gcd(row, sector)) / sector;
        if (policy == ResidentFourStepPolicy::ColumnStores && bytes > int64_t{sizeof(uint64_t)}) {
          // Favor dense final banks when a packed real transform gives
          // the column's strided store extra weight.
          int64_t padded_col = 0;
          for (const auto radix : second.factors) {
            padded_col = std::max(padded_col, ceil_power_of_two(col / radix) * ceil_power_of_two(radix));
          }
          cost += 4.0 * (double(padded_col) / col - 1.0);
        }
      }
      if (cost < lowest) {
        lowest = cost;
        best = {row, col, 0, 0, false, 0, true, compact_codelets};
      }
    };
    check(d, q, short_axis, long_axis);
    check(q, d, long_axis, short_axis);
  }
  return best;
}

FourStepSplit register_mixed_pair(FourStepSplit resident, int64_t bytes, int64_t batch,
                                  const json &caps, bool inverse = false) {
  if (!resident.resident_stockham || !wide_register_only_exchange(caps) ||
      bytes <= int64_t{sizeof(uint64_t)} || batch <= 1 || !is_pow2(resident.col) ||
      is_pow2(resident.row) || resident.col <= 2 * resident.row) return {};
  // When a long binary column forces an indexed exchange, turn the
  // packed grid around. A register Stockham row can feed a short coprime
  // column with no inter-digit phase. Both live stripes must fit.
  const auto [a, b] = register_ct_split(resident.row);
  const auto stripe = 64 / bytes;
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
  const auto shared = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto cores = std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}));
  if (!a || std::gcd(a, b) != 1 || b * bytes > registers ||
      2 * resident.col * bytes * stripe > shared || resident.row % stripe ||
      batch < ceil_div(2 * stripe * cores, resident.row)) return {};
  // The inverse edge already starts from a full contiguous spectrum
  // after preprocessing. Retain that layout if the column cannot keep
  // a sector of adjacent lines in the two exchange waves. The forward
  // path also benefits from coalescing its strided source.
  const auto wave = caps.value("warp_size", int64_t{1});
  const auto bank = ceil_power_of_two(a) * ceil_power_of_two(b) * bytes;
  if (inverse && 4 * bank * stripe > 2 * wave * registers) return {};
  return {resident.col, resident.row, 0, 0};
}

V2CompiledKernel compile_resident_stockham(json spec, const ResidentStockhamAxis &axis,
                                          const std::string &arch, V2Mode mode) {
  if (!axis.pack) throw std::runtime_error("resident Stockham axis exceeds the launch budget");
  spec["resident_stockham_pack"] = axis.pack;
  spec["factors"] = axis.factors;
  spec["preflight_launch"] = true;
  return compile_v2_kernel(spec, arch, mode);
}

bool has_prime_pair_axis(int64_t length) {
  const auto [a, b] = register_ct_split(length);
  return a > 2 && b > 2 && a != b && is_prime_length(a) && is_prime_length(b);
}

std::shared_ptr<V2FusedFourStepNode> compile_fused_four_step(
    FourStepSplit split, const std::string &direction, const std::string &dtype,
    const std::string &device_arch, int64_t batch, FourStepIO io,
    bool packed = false, const AxisEndpoints *endpoints = nullptr, adaptor::Stream *init = nullptr,
    bool probe_fourstep_smem = false, bool preflight_vector = false, bool fused_packed_inverse = false,
    bool coalesced_plane = false, bool full_sector_pack = false, bool planar_scratch = false) {
  const auto [n1, n2, row_budget, col_budget, split_column, column_prepare, resident_stockham,
              compact_codelets, real_pairs] = split;
  if (trace_planning()) plan_event("fused.begin row=%ld col=%ld direction=%s dtype=%s batch=%ld packed=%d",
                                   long(n1), long(n2), direction.c_str(), dtype.c_str(), long(batch), int(packed));
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const bool preflight = preflight_vector || probe_fourstep_smem ||
                         (!caps.value("supports_tle_smem", false) &&
                          caps.value("warp_size", int64_t{32}) > 1);
  const bool single_outer_batch = !endpoints && batch == 1 && dtype == "complex128";
  const bool direct = io != FourStepIO::Complex && !packed && !real_pairs;
  const bool inverse = io == FourStepIO::RealInverse;
  const bool structured = preflight_vector && !packed && !direct && !endpoints &&
      dtype == "complex64" && caps.value("warp_size", int64_t{32}) == 1 &&
      !caps.value("supports_packed_u64_io", true) && is_pow2(n1) && is_pow2(n2) &&
      n1 * n2 <= caps.value("max_dynamic_shared_memory", int64_t{0}) / int64_t{sizeof(float)};
  const auto row_count = n2 / 2 + 1;
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto tile_fits = [&](int64_t length, int64_t budget_waves = 1) {
    const auto [a, b] = register_ct_split(length);
    const auto bytes = caps.value("register_file_bytes_per_thread", int64_t{128});
    const auto wave = caps.value("warp_size", int64_t{32});
    return a && b * elem_bytes <= 2 * bytes &&
           ceil_power_of_two(a) * ceil_power_of_two(b) * 2 * elem_bytes <= budget_waves * wave * bytes;
  };
  // Pair mirror residues within a wave and recover the real spectrum
  // at the column stores. Reserve room for two resident column tiles.
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto local_bytes = caps.value("max_dynamic_shared_memory", int64_t{0});
  // Mirrored lane pairs require explicit short Stockham digits on
  // the column. A row using coprime residues is independent.
  const auto recovery_radix = std::min<int64_t>(
      8, caps.value("register_file_bytes_per_thread", int64_t{128}) / (2 * elem_bytes));
  const char *option = std::getenv("FLAGFFT_V2_OPT_REAL_RECOVERY");
  const std::string_view recovery = option ? option : "auto";
  if (recovery != "auto" && recovery != "separate" && recovery != "fused") {
    throw PlanRejected("FLAGFFT_V2_OPT_REAL_RECOVERY must be auto, fused or separate");
  }
  const bool local_recovery = packed && !endpoints && !split_column && !column_prepare &&
      !resident_stockham && !preflight && dtype == "complex64" && autotune_mode_v2() == "off" &&
      (recovery == "fused" ? supports_local_exchange(caps) : prefers_local_axis(caps));
  if (recovery == "separate") fused_packed_inverse = false;
  if (recovery == "fused" && local_recovery && inverse) fused_packed_inverse = true;
  const auto register_waves = caps.value("supports_wave_gather", false) ? 1 : 2;
  // A paired strip produces both mirror columns. Larger codelets
  // need a populated grid to amortize the extra work at the stores.
  const auto strip = std::min<int64_t>(64 / elem_bytes,
      local_bytes / (2 * elem_bytes * ceil_power_of_two(n2)));
  const bool dense_strips = strip > 1 && batch >= ceil_div(2 * cores * strip, n1);
  const auto column_limit = (recovery == "fused" || (wave > 32 && dense_strips))
                              ? 2 * recovery_radix : recovery_radix;
  // On a single grid, keep the two mirrored banks within one wave's
  // register budget. Otherwise a separate recovery pass lets the column
  // FFT exchange ordinary digits instead of reflecting every store.
  const bool split_recovery = recovery == "auto" && batch == 1 && short_static_exchange(caps) &&
      ceil_power_of_two(n2) > wave * caps.value("register_file_bytes_per_thread", int64_t{0}) / (2 * elem_bytes);
  bool fused_packed_forward = recovery != "separate" && local_recovery && io == FourStepIO::RealForward &&
      !split_recovery && (recovery == "fused" || !prefer_wide_binary_axes(caps, n1, n2)) &&
      (recovery == "fused" || (n1 >= 2 * wave && n2 >= 2 * wave) ||
       (batch > 1 && is_pow2(n1) && is_pow2(n2) && std::min(n1, n2) >= wave)) &&
      ceil_power_of_two(n2) <= register_waves * wave * caps.value("register_file_bytes_per_thread", int64_t{128}) / elem_bytes &&
      ceil_power_of_two(n2) <= local_bytes / (4 * elem_bytes) &&
      recovery_radix >= 4 && cooperative_axis_cost(n2, n2, column_limit).stages < kMaxPower2LeafLength;
  if (packed && recovery == "fused" && !(fused_packed_forward || fused_packed_inverse))
    throw PlanRejected("packed recovery fusion is unavailable for this split");
  const bool packed_lines = packed && !split_column && !probe_fourstep_smem &&
      !is_pow2(n1) && !is_pow2(n2) && elem_bytes > int64_t{sizeof(uint64_t)} && wide_register_only_exchange(caps) &&
      batch >= ceil_div(8 * cores, std::min(n1, n2)) && tile_fits(n1) && tile_fits(n2);
  const auto half_wave_registers = caps.value("warp_size", int64_t{32}) *
      caps.value("register_file_bytes_per_thread", int64_t{128}) / 2;
  const bool coalesced_staged_row = split_column && !packed && !endpoints && !direct && !probe_fourstep_smem &&
      elem_bytes > int64_t{sizeof(uint64_t)} && wide_register_only_exchange(caps) &&
      batch >= ceil_div(8 * cores, n2) && tile_fits(n1);
  const bool wide_mixed_lines = !packed && !direct && !probe_fourstep_smem &&
      elem_bytes == int64_t{sizeof(uint64_t)} && wide_register_only_exchange(caps) &&
      caps.value("supports_packed_u64_io", false) &&
      ((!endpoints && !is_pow2(n1) && !is_pow2(n2) &&
        std::min(n1, n2) * elem_bytes > half_wave_registers / 2) ||
       (endpoints && coalesced_plane && endpoints->input.lines % 2 == 0 &&
        endpoints->input.lines <= caps.value("warp_size", int64_t{1}) &&
        has_prime_pair_axis(n1) && has_prime_pair_axis(n2))) &&
      batch >= ceil_div((split_column ? 8 : 2) * cores, std::min(n1, n2)) &&
      tile_fits(n1, 2) && (split_column || tile_fits(n2, 2));
  const bool fold_hermitian_rows = direct && inverse &&
      batch >= ceil_div(4 * caps.value("multiprocessor_count", int64_t{1}), row_count);
  const bool compact_fourstep = !endpoints && !packed && !column_prepare && !split_column &&
      !probe_fourstep_smem && wide_register_only_exchange(caps) &&
      (batch >= ceil_div(16 * cores, std::min(n1, n2)) ||
       (single_outer_batch && std::min(n1, n2) >= 2 * cores)) &&
      has_prime_pair_axis(n1) && has_prime_pair_axis(n2);
  auto compile_axis = [&](int64_t length, int64_t inner, const char *layout, int64_t budget, bool aligned = false) {
    json spec {{"kind", "leaf_c2c"}, {"length", length},
                              {"direction", direction}, {"dtype", dtype},
                              {"factors", factorize_v2(length)}, {"n1", n1}, {"n2", n2},
                              {"io_layout", layout}, {"batch_hint", batch * inner},
                              {"single_outer_batch", single_outer_batch},
                              {"packed_fourstep_axis", packed}, {"aligned_complex_edge", aligned},
                              {"fold_hermitian_rows", fold_hermitian_rows},
                              {"cooperative_register_budget", budget}};
    if (real_pairs) {
      spec["paired_real_fourstep"] = true;
      spec["batch_hint"] = (batch / 2) * inner;
      spec["preflight_launch"] = true;
    }
    const auto mode = endpoints ? V2Mode::Slice4 : V2Mode::Slice2;
    if (resident_stockham) {
      // Short binary axes can fill wider memory tiles without taking
      // multiple register banks per physical lane.
      const bool short_binary = packed && batch > 1 && is_pow2(n1) && is_pow2(n2) &&
          std::max(n1, n2) <= 2 * caps.value("warp_size", int64_t{32});
      const auto axis = resident_stockham_axis(length, inner, batch, elem_bytes, caps, true,
                                               compact_codelets, short_binary);
      return compile_resident_stockham(std::move(spec), axis, device_arch, mode);
    }
    if (preflight) spec["preflight_launch"] = true;
    if (fused_packed_forward && std::string_view(layout) == "fourstep_col") {
      spec["fused_packed_forward_col"] = true;
    }
    if (fused_packed_inverse && std::string_view(layout) == "fourstep_row") {
      spec["fused_packed_inverse_row"] = true;
      spec["preflight_launch"] = true;
    }
    if (structured) {
      spec["vector_structured_axis"] = true;
      spec["vector_expanded_roots"] = true;
      if (planar_scratch && batch > 1) spec["vector_planar_scratch"] = true;
      if (full_sector_pack) spec["vector_fourstep_full_sectors"] = true;
    }
    if (packed && !inverse && std::string_view(layout) == "fourstep_row" &&
        is_pow2(n1) && is_pow2(n2) && direction == "forward" &&
        caps.value("warp_size", int64_t{32}) == 1 && !caps.value("supports_packed_u64_io", true))
      spec["vector_row_scratch"] = true;
    if (endpoints) {
      if (length == n1 && std::string_view(layout).ends_with("_row")) {
        spec["input_axis"] = axis_spec(endpoints->input);
      } else {
        spec["output_axis"] = axis_spec(endpoints->output);
      }
    }
    if (column_prepare) {
      spec["segmented_fourstep_row"] = true;
      spec["coalesced_fourstep"] = true;
    } else if (compact_fourstep || packed_lines ||
               (wide_mixed_lines && (!split_column || std::string_view(layout) == "fourstep_row")) ||
               (coalesced_staged_row && std::string_view(layout) == "fourstep_row") ||
               ((!endpoints || coalesced_plane) && !probe_fourstep_smem && !packed &&
                batch >= ceil_div(8 * cores, std::min(n1, n2)) &&
                elem_bytes == 2 * int64_t{sizeof(double)} && wide_register_only_exchange(caps) &&
                has_prime_pair_axis(n1) && has_prime_pair_axis(n2))) {
      spec["coalesced_fourstep"] = true;
      if (compact_fourstep) spec["compact_fourstep"] = true;
      try {
        return compile_v2_kernel(spec, device_arch, mode);
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("coalesced FourStep axis unavailable: %s", error.what());
        spec.erase("coalesced_fourstep");
        spec.erase("compact_fourstep");
      }
    }
    return compile_v2_kernel(spec, device_arch, mode, {}, probe_fourstep_smem);
  };
  const char *row_layout = direct ? (inverse ? "fourstep_hermitian_row" : "fourstep_real_row") : "fourstep_row";
  const char *col_layout = direct ? (inverse ? "fourstep_c2r_col" : "fourstep_r2c_col") : "fourstep_col";
  const auto row_hint = fold_hermitian_rows ? row_count : n2;
  auto row = compile_axis(n1, row_hint, row_layout, row_budget);
  V2CompiledKernel col;
  V2FusedFourStepNode::SplitColumn column_stages;
  if (column_prepare) {
    const auto prepare = [&](int64_t radix, const char *layout) {
      auto stage = compile_v2_kernel(
          {{"kind", "leaf_c2c"}, {"length", radix}, {"direction", direction},
           {"dtype", dtype}, {"n1", n1}, {"n2", n2}, {"io_layout", layout},
           {"batch_hint", batch * (n1 * n2 / radix)}, {"coalesced_fourstep", true},
           {"preflight_launch", true}}, device_arch, V2Mode::Slice2);
      column_stages.emplace_back(radix, std::move(stage));
    };
    prepare(column_prepare, "fourstep_col_prepare");
    prepare(n2 / column_prepare, "fourstep_col_finish");
  } else if (split_column) {
    auto radices = factorize_v2(n2);
    std::sort(radices.begin(), radices.end());
    int64_t span = 1;
    for (const auto radix : radices) {
      auto stage = compile_v2_kernel(
          {{"kind", "stockham_stage"}, {"length", n1 * n2}, {"direction", direction},
           {"dtype", dtype}, {"n1", n1}, {"n2", n2}, {"stage_radix", radix},
           {"stage_span", span}, {"preflight_launch", true}}, device_arch, V2Mode::Slice2);
      column_stages.emplace_back(radix, std::move(stage));
      span *= radix;
    }
  } else {
    try {
      col = compile_axis(n2, n1, col_layout, col_budget);
    } catch (const std::exception &error) {
      if (!fused_packed_forward || recovery == "fused") throw;
      if (trace_planning()) plan_event("packed column recovery unavailable: %s", error.what());
      fused_packed_forward = false;
      col = compile_axis(n2, n1, col_layout, col_budget);
    }
  }
  std::optional<V2CompiledKernel> aligned_edge;
  if (direct && dtype == "complex128") {
    aligned_edge = inverse ? compile_axis(n1, row_hint, row_layout, row_budget, true)
                           : compile_axis(n2, n1, col_layout, col_budget, true);
  }
  std::optional<adaptor::Stream> owned_init;
  if (!init && (row.requires_root_table || col.requires_root_table || row.requires_fourstep_twiddles || packed || column_prepare) &&
      adaptor::supports_ordered_memory()) {
    owned_init.emplace();
    init = &*owned_init;
  }
  ConstantTable row_roots, col_roots, row_twiddles;
  if (row.stage_abi.inverse_table) {
    row_roots = build_recovery_roots(n1, n2, init, true);
  } else if (row.requires_root_table) {
    row_roots = build_leaf_roots(row, n1, direction, dtype, init);
  }
  if (col.requires_root_table) col_roots = build_leaf_roots(col, n2, direction, dtype, init);
  if (split_column || column_prepare) col_roots = build_root_table(n2, direction, dtype, 0, init);
  if (row.requires_fourstep_twiddles) {
    const auto group = row.fourstep_twiddle_group_size;
    const auto stride = row.fourstep_twiddle_stride;
    const auto crt_step = row.fourstep_twiddle_crt_step;
    row_twiddles = dtype == "complex128"
                       ? build_fourstep_twiddles<double>(n1, n2, group, stride, crt_step, direction, init)
                       : build_fourstep_twiddles<float>(n1, n2, group, stride, crt_step, direction, init);
  }
  std::optional<V2FusedFourStepNode::PackedBoundary> boundary;
  ConstantTable recovery_roots;
  if (fused_packed_forward) {
    recovery_roots = build_recovery_roots(n1, n2, init);
  } else if (packed && !fused_packed_inverse) {
    const int64_t half = n1 * n2;
    json spec = {{"kind", inverse ? "packed_c2r_preprocess" : "packed_r2c_postprocess"},
                 {"length", 2 * half}, {"direction", direction}, {"dtype", dtype}, {"batch_hint", batch},
                 {"vector_real_boundary", inverse}};
    auto kernel = compile_v2_kernel(spec, device_arch, V2Mode::Slice2);
    std::optional<V2CompiledKernel> forward_windows;
    if (!inverse && is_pow2(half) && dtype == "complex64" &&
        caps.value("warp_size", int64_t{32}) == 1 && !caps.value("supports_packed_u64_io", true)) {
      try {
        spec["vector_real_boundary"] = true;
        spec["preflight_launch"] = true;
        auto fast = compile_v2_kernel(spec, device_arch, V2Mode::Slice2);
        if (fast.vector_io) forward_windows.emplace(std::move(fast));
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("packed forward windows unavailable: %s", error.what());
      }
    }
    ConstantTable roots;
    if (kernel.requires_root_table || forward_windows)
      roots = build_root_table(2 * half, direction, dtype, half, init);
    boundary.emplace(V2FusedFourStepNode::PackedBoundary{
        std::move(kernel), std::move(roots), std::move(forward_windows)});
  }
  row.stage_abi.check_buffers(row_roots.size(), row_twiddles.size());
  if (!split_column && !column_prepare) {
    col.stage_abi.check_buffers(col_roots.size(), recovery_roots.size());
  } else if (column_prepare) {
    for (const auto &[radix, stage] : column_stages)
      stage.stage_abi.check_buffers(stage.requires_root_table ? col_roots.size() : 0, 0);
  }
  // Keep a power-of-two pitch for the batched binary forward spectrum.
  // The final Hermitian output adds one bin to that pitch.
  const bool padded_forward = packed && !inverse && batch > 1 && is_pow2(n1) && is_pow2(n2);
  const bool reuse_boundary_output = packed && resident_stockham && !padded_forward;
  return std::make_shared<V2FusedFourStepNode>(
      n1, n2, batch, complex_bytes_for(dtype), std::move(row), std::move(col),
      std::move(row_roots), std::move(col_roots), std::move(row_twiddles), io, std::move(boundary),
      std::move(aligned_edge), fold_hermitian_rows, endpoints != nullptr, std::move(column_stages),
      column_prepare != 0, reuse_boundary_output, fused_packed_inverse, std::move(recovery_roots), real_pairs);
}

// Each program holds a strip of adjacent transforms. The full matrix
// resides in global memory.
FourStepSplit vector_resident_fourstep_split(int64_t length, const std::string &dtype,
                                             const json &caps) {
  if (!is_pow2(length) || length <= kMaxPower2LeafLength || dtype != "complex64" ||
      caps.value("warp_size", int64_t{32}) != 1 || caps.value("supports_packed_u64_io", true)) return {};
  // The segmented axes have much wider memory transfers once the
  // balanced split needs narrow strided strips.
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  if (length > local / int64_t{sizeof(float)}) return {};
  const auto digits = std::bit_width(static_cast<uint64_t>(length)) - 1;
  const auto rows = int64_t{1} << ((digits + 1) / 2);
  return {rows, length / rows, 0, 0};
}

bool can_probe_native_smem(const json &caps) {
  const auto wave = caps.value("warp_size", int64_t{1});
  // Standalone compilation can run before the generated configuration is
  // inspected. Admit only the native JIT on devices without wave exchange.
  return wave >= 16 && wave <= 32 &&
         !caps.value("supports_tle_smem", false) &&
         !caps.value("supports_wave_gather", false) &&
         caps.value("standalone_compile_backend", std::string{}).empty() &&
         caps.value("max_dynamic_shared_memory", int64_t{0}) >=
             2 * wave * caps.value("register_file_bytes_per_thread", int64_t{128});
}

FourStepSplit fused_fourstep_split(int64_t n, int64_t elem_bytes, int64_t batch,
                                  bool probe_fourstep_smem = false) {
  if (factorize_v2(n).empty()) return {};
  auto caps = json::parse(adaptor::device_capabilities_json());
  if (probe_fourstep_smem) {
    if (!can_probe_native_smem(caps)) return {};
    caps["supports_tle_smem"] = true;
  }
  auto [row, col] = choose_balanced_four_step_split(n, true, elem_bytes, 32, false, &caps);
  const auto wave = caps.value("warp_size", int64_t{32});
  // For two sparse double-precision projections, a four-line group
  // transfers one 64-byte stripe. A square split may put both grids
  // just beyond a full issue round and make the row phase tile larger.
  if (batch == 1 && elem_bytes == 16 && row && !is_pow2(n) &&
      supports_sector_stockham(caps) &&
      caps.value("max_dynamic_shared_memory", int64_t{0}) >= 8 * wave * wave * elem_bytes) {
    const auto lines = 64 / elem_bytes;
    const auto group = lines * std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}));
    const auto width = wave * wave;
    const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
    const auto threads = std::min(caps.value("max_threads_per_block", int64_t{0}), 16 * wave);
    if (row >= width / 4 && col <= width && row > group && col <= 2 * group) {
      // When both axes are already wave aligned, bound the number of
      // extra lines introduced by exchanging a full grid for a partial one.
      const auto line_limit = row % wave == 0 && col % wave == 0 ? row + col + wave : n;
      std::tuple<int64_t, int64_t, int64_t, int64_t> best{5, width, wave, n};
      for (auto r = ceil_div(n, std::min(width, 2 * group)); r <= n / r; ++r) {
        if (n % r || r % lines) continue;
        const auto c = n / r;
        if (c > 2 * r || r + c > line_limit || c % (lines / 2) || is_pow2(r) || is_pow2(c)) continue;
        if (!has_single_cta_leaf(r) || !has_single_cta_leaf(c)) continue;
        const auto a = cooperative_axis_cost(r, r, wave);
        const auto b = cooperative_axis_cost(c, c, wave);
        if (a.stages != 2 || b.stages != 2 || a.nested_prime_work || b.nested_prime_work ||
            std::max(a.peak_stage_elements, b.peak_stage_elements) * 3 * elem_bytes > threads * registers)
          continue;
        const auto cost = std::tuple{ceil_div(r, group) + ceil_div(c, group), ceil_power_of_two(r),
                                     std::max(a.largest_radix, b.largest_radix), c - r};
        if (cost < best) {
          best = cost;
          row = r;
          col = c;
        }
      }
    }
  }
  // In a dense grid the next power-of-two exchange tile determines how
  // many neighboring rows can share one block. If both stages have a
  // native two-butterfly implementation, try freeing one such tile.
  if (wave > 32 && elem_bytes == 8 && row >= wave && batch > 1 && !is_pow2(n) &&
      caps.value("supports_fast_trig", false) && caps.value("supports_wave_gather", false) &&
      caps.value("supports_tle_smem", false) && caps.value("supports_packed_u64_io", false) &&
      row >= ceil_div(8 * caps.value("multiprocessor_count", int64_t{1}), batch)) {
    const auto padded = ceil_power_of_two(row);
    const auto ceiling = ceil_power_of_two(col);
    const auto budget = std::min(caps.value("max_dynamic_shared_memory", int64_t{0}),
        caps.value("max_threads_per_block", int64_t{0}) *
        caps.value("register_file_bytes_per_thread", int64_t{0}) / 2);
    if (padded >= 2 * wave && ceiling * elem_bytes <= budget) {
      std::pair<bool, int64_t> best{true, std::numeric_limits<int64_t>::max()};
      for (int64_t d = padded / 2; d >= wave; --d) {
        if (n % d != 0) continue;
        const auto q = n / d;
        if (q > ceiling || q > 2 * d + wave) break;
        if (q > kMaxPower2LeafLength || !has_single_cta_leaf(d) || !has_single_cta_leaf(q)) continue;
        const auto r = cooperative_axis_cost(d, d, 32);
        const auto c = cooperative_axis_cost(q, q, 32);
        if (r.stages != 2 || c.stages != 2 || r.nested_prime_work || c.nested_prime_work) continue;
        if (std::max(r.peak_stage_elements, c.peak_stage_elements) * elem_bytes > budget) continue;
        // Equal terminal radices only require one permutation shape.
        // Otherwise compare all the lanes issued by the two projections,
        // including partial output sectors of the non-unit-stride store.
        const auto sector = 32 / elem_bytes;
        const auto waste = n * (sector - std::gcd(d, sector)) / sector;
        const auto cost = std::pair{c.smallest_radix != c.largest_radix,
                                    q * r.elements + d * c.elements + waste};
        if (cost < best) {
          row = d;
          col = q;
          best = cost;
        }
      }
    }
  }
  if (row && wave > 1 && elem_bytes == 8 && caps.value("supports_packed_u64_io", false) &&
      !caps.value("supports_tle_smem", false) && !is_pow2(n)) {
    // Register CT expands each local axis into scalar codelet calls. Size
    // and rank that tile with the emitted factorization rather than with
    // the cooperative exchange factorization.
    const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
    const auto threads = std::min(caps.value("max_threads_per_block", int64_t{1024}), 16 * wave);
    const auto units = std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}));
    const auto sector = 32 / elem_bytes;
    const auto codelet_budget = register_ct_codelet_budget(caps);
    const auto axis_time = [&](int64_t axis, int64_t lines, bool column) {
      const auto [a, b] = register_ct_split(axis);
      if (a == 0 || b * elem_bytes > codelet_budget) return std::numeric_limits<double>::infinity();
      const auto tile = ceil_power_of_two(a) * ceil_power_of_two(b);
      const auto af = factorize_v2(a);
      const auto bf = factorize_v2(b);
      const auto live = (std::max(af.size(), bf.size()) > 1 ? 4 : 3) * tile * elem_bytes;
      if (live > threads * registers) return std::numeric_limits<double>::infinity();
      const auto warps = ceil_power_of_two(ceil_div(live, wave * registers));
      // Butterfly work, padding, and exchanging across waves. Both passes
      // have one strided edge, but it is a store on the column pass.
      const double work = double(tile) *
          (af.size() + bf.size() + 0.5 * (warps - 1) + (std::gcd(a, b) != 1));
      const double edge = axis * (1.0 + (column ? 2.0 : 1.0) *
                                           (sector - std::gcd(lines, sector)) / sector);
      const auto ctas = double(lines) * batch;
      return (work + edge) * std::max(1.0, ctas / units);
    };
    auto best = axis_time(row, col, false) + axis_time(col, row, true);
    for (int64_t a = std::max(int64_t{2}, ceil_div(n, kMaxCt2dElements)); a <= n / a; ++a) {
      if (n % a) continue;
      const auto b = n / a;
      for (const auto &[r, c] : {std::pair{a, b}, std::pair{b, a}}) {
        const auto cost = axis_time(r, c, false) + axis_time(c, r, true);
        if (trace_planning()) plan_event("split.register row=%ld col=%ld cost=%.3f",
                                         long(r), long(c), cost);
        if (cost < best) {
          best = cost;
          row = r;
          col = c;
        }
      }
    }
  }
  const auto budget = sparse_fourstep_register_budget(col, elem_bytes, batch);
  if (budget != 0) {
    const auto limit = std::clamp(4 * budget / elem_bytes, int64_t{2}, int64_t{32});
    const auto [low_row, low_col] = choose_balanced_four_step_split(n, true, elem_bytes, limit, false, &caps);
    if (low_row != 0) return {low_row, low_col, budget, budget};
  }
  return {row, col, 0, 0};
}

FourStepSplit probe_fourstep_split(int64_t n, int64_t bytes, int64_t batch,
                                      FourStepSplit fallback, const json &caps) {
  if (!can_probe_native_smem(caps) || n <= kMaxPower2LeafLength ||
      n > workspace_budget() / bytes) return {};
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto units = caps.value("multiprocessor_count", int64_t{1});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
  const bool dense = batch >= ceil_div(units, wave);
  const bool register_pressure = fallback.row == 0 ||
      ceil_power_of_two(std::max(fallback.row, fallback.col)) * bytes > wave * registers;
  if (is_pow2(n) ? !dense : (!dense && !register_pressure)) return {};

  const auto shared = fused_fourstep_split(n, bytes, batch, true);
  if (!shared.row) return {};
  const auto fits = [&](int64_t length, int64_t budget) {
    const auto limit = budget ? std::clamp(4 * budget / bytes, int64_t{2}, int64_t{32}) : 32;
    const auto axis = cooperative_axis_cost(length, length, limit);
    constexpr int64_t max_probe_stages = 3;
    const auto threads = std::min(16 * wave, caps.value("max_threads_per_block", int64_t{1024}));
    // Large binary butterflies keep all radix values live through the
    // exchange. Keep the register path when even one axis would use a
    // heavy codelet per lane. Mixed axes can still benefit by removing
    // the global stages or the real-spectrum expansion.
    const bool binary_register_fit = !is_pow2(n) || axis.largest_radix * bytes <= 2 * registers;
    return binary_register_fit && axis.stages >= 2 && axis.stages <= max_probe_stages &&
           ceil_power_of_two(length) * bytes <= caps.at("max_dynamic_shared_memory").get<int64_t>() &&
           3 * axis.peak_stage_elements * bytes <= threads * registers;
  };
  return fits(shared.row, shared.row_register_budget) && fits(shared.col, shared.col_register_budget)
             ? shared : FourStepSplit{};
}

FourStepSplit wide_mixed_fourstep_split(int64_t n, int64_t elem_bytes, int64_t batch) {
  const auto device = json::parse(adaptor::device_capabilities_json());
  FourStepSplit split{};
  const auto units = device.value("multiprocessor_count", int64_t{1});
  const auto wave = device.value("warp_size", int64_t{32});
  const bool populated = batch >= ceil_div(wave * units, n);
  if (wide_register_only_exchange(device) && !is_pow2(n) &&
      (populated || batch >= units / 2) && n > kMaxPower2LeafLength &&
      n <= kFusedFourStepWorkspaceBytes / (3 * elem_bytes)) {
    // Fit a resident row and admit a short column sequence when a single
    // column CTA would exceed the live register or codelet budget.
    const auto regs = device.value("register_file_bytes_per_thread", int64_t{128});
    const auto threads = std::min(8 * wave, device.value("max_threads_per_block", int64_t{1024}));
    const auto tile_fits = [&](int64_t a, int64_t b) {
      return a && 4 * ceil_power_of_two(a) * ceil_power_of_two(b) * elem_bytes <= threads * regs;
    };
    auto best = std::tuple{true, std::size_t{5}, std::numeric_limits<int64_t>::max()};
    for (int64_t rows = 2; rows <= kMaxCt2dElements && rows < n; ++rows) {
      if (n % rows) continue;
      const auto cols = n / rows;
      const auto [a, b] = register_ct_split(rows);
      if (!tile_fits(a, b) || b * elem_bytes > 2 * regs) continue;
      const auto tile = ceil_power_of_two(a) * ceil_power_of_two(b);
      const auto radices = factorize_v2(cols);
      if (radices.size() < 2 || radices.size() > 4) continue;
      const auto [c, d] = register_ct_split(cols);
      const auto column_budget = populated && elem_bytes == 8 ? 2 * regs : register_ct_codelet_budget(device);
      const bool staged = !tile_fits(c, d) || d * elem_bytes > column_budget;
      // For a split column, a very short row leaves only a few adjacent
      // k1 frequencies per group and magnifies the cost of the rotation.
      const auto imbalance = n * std::max(int64_t{0}, cols - 4 * rows) / cols;
      const auto cost = std::tuple{staged, radices.size(), cols * tile + imbalance};
      if (cost < best) {
        best = cost;
        split = {rows, cols, 0, 0, staged};
      }
    }
  }
  return split;
}

FourStepSplit segmented_fourstep_split(int64_t n, int64_t bytes, int64_t batch, const json &caps) {
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto units = caps.value("multiprocessor_count", int64_t{1});
  if (!wide_register_only_exchange(caps) || !caps.value("is_simt", true) ||
      n <= kMaxPower2LeafLength || is_pow2(n) || factorize_v2(n).empty() ||
      n > workspace_budget(kFusedFourStepWorkspaceBytes) / (2 * bytes) ||
      batch < ceil_div(8 * wave * units, n)) return {};

  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto row_capacity = wave * registers / (2 * bytes);
  const auto live_tile = [](int64_t a, int64_t b) {
    return a && b ? ceil_power_of_two(a) * ceil_power_of_two(b) : 0;
  };
  FourStepSplit best{};
  double best_cost = std::numeric_limits<double>::infinity();
  for (int64_t row = 2; row <= kMaxCt2dElements && row < n; ++row) {
    if (n % row) continue;
    const auto col = n / row;
    const auto [a, b] = register_ct_split(row);
    const auto row_tile = live_tile(a, b);
    if (!row_tile || row_tile > row_capacity || b * bytes > 2 * registers ||
        col < row / 2 || col > 8 * row) continue;
    // The first column pass runs one supported codelet across adjacent k1
    // frequencies. Keep its largest bank short enough for sector-wide IO.
    for (int64_t prepare = 2; prepare * bytes <= 2 * registers && prepare < col; ++prepare) {
      if (col % prepare || prepare >= wave / 2 || factorize_v2(prepare).size() != 1) continue;
      const auto finish = col / prepare;
      const auto [c, d] = register_ct_split(finish);
      const auto finish_tile = live_tile(c, d);
      if (!finish_tile || finish_tile > row_capacity || d * bytes > 2 * registers ||
          4 * prepare * bytes > wave * registers / 8) continue;
      // Padded arithmetic per useful element, with extra weight on the
      // strided row edge and nested/phase-bearing local codelets.
      const auto row_work = factorize_v2(a).size() + factorize_v2(b).size();
      const auto finish_work = factorize_v2(c).size() + factorize_v2(d).size();
      const auto cost = double(row_tile) / row * (row_work + (std::gcd(a, b) != 1)) +
          double(finish_tile) / finish * (finish_work + (std::gcd(c, d) != 1)) +
          double(prepare * bytes) / registers + double(col) / (4 * row);
      if (cost < best_cost) {
        best_cost = cost;
        best = {row, col, 0, 0, false, prepare};
      }
    }
  }
  return best;
}

FourStepSplit packed_fourstep_split(int64_t n, int64_t elem_bytes, int64_t batch) {
  auto split = fused_fourstep_split(n, elem_bytes, batch);
  if (split.row == 0) split = wide_mixed_fourstep_split(n, elem_bytes, batch);
  if (split.row == 0) return split;
  const auto device = json::parse(adaptor::device_capabilities_json());
  const auto compute_units = device.value("multiprocessor_count", int64_t{1});
  const bool sparse = batch == 1;
  const bool binary = is_pow2(n);
  if (sparse && binary && 2 * split.row < compute_units) {
    // A very short row leaves too few independent column CTAs after the transpose.
    const int64_t balanced = int64_t{1} << ((std::bit_width(static_cast<uint64_t>(n)) - 1) / 2);
    split.row = balanced;
    split.col = n / balanced;
  }

  const auto wave_width = device.value("warp_size", int64_t{32});
  const auto register_bytes = device.value("register_file_bytes_per_thread", int64_t{128});
  // Move an odd factor to the producer if it turns the padded column
  // into a full binary tile without growing either live footprint.
  if (sparse && !binary && elem_bytes == sizeof(uint64_t) && short_static_exchange(device) &&
      autotune_mode_v2() == "off" && !split.split_column && !split.column_prepare &&
      !split.resident_stockham && !is_pow2(split.col)) {
    const auto cols = ceil_power_of_two(split.col);
    const auto rows = n / cols;
    const auto capacity = std::min(wave_width * register_bytes / elem_bytes,
        device.value("max_dynamic_shared_memory", int64_t{0}) / (4 * elem_bytes));
    if (n % cols == 0 && rows >= 2 * wave_width && rows % (64 / elem_bytes) == 0 &&
        std::max(cols, ceil_power_of_two(rows)) <= capacity && !factorize_v2(rows).empty())
      return {rows, cols, 0, 0};
  }
  if (elem_bytes != 16 || split.row_register_budget != 0 ||
      register_bytes <= 0 || !sparse) return split;

  const auto row = cooperative_axis_cost(split.row, split.row, 32);
  const auto col = cooperative_axis_cost(split.col, split.col, 32);
  if (wave_width < 64) {
    // With few CTAs on both axes, reduce uneven final waves and favor
    // balanced padded work even when an axis needs a radix phase.
    if (!binary && split.col < 5 * compute_units && row.stages == col.stages &&
        2 * std::min(row.largest_radix, col.largest_radix) * elem_bytes > register_bytes) {
      const auto [balanced_row, balanced_col] =
          choose_balanced_four_step_split(n, true, elem_bytes, 32, true, &device);
      if (balanced_row != 0) return {balanced_row, balanced_col, 0, 0};
    }
    return split;
  }
  const int64_t limit = std::clamp(2 * register_bytes / elem_bytes, int64_t{2}, int64_t{32});
  const bool low_row = cooperative_axis_cost(split.row, split.row, limit).stages < kMaxPower2LeafLength;
  const bool low_col = cooperative_axis_cost(split.col, split.col, limit).stages < kMaxPower2LeafLength;
  const int64_t widest = std::max(row.largest_radix, col.largest_radix);
  if (widest * elem_bytes > 3 * register_bytes &&
      low_row && low_col) {
    // Smaller codelets keep the live FP64 values within each wide wave's
    // register budget. The independent axes can retain the same split.
    split.row_register_budget = register_bytes / 2;
    split.col_register_budget = register_bytes / 2;
  } else if (row.stages == 2 && row.common_factor == 1 &&
             row.largest_radix * elem_bytes <= 3 * register_bytes) {
    // Allow the row to reuse its table anchors without changing the column.
    split.row_register_budget = 3 * register_bytes / 4;
  }
  if (low_col && col.largest_radix * elem_bytes > 3 * register_bytes) {
    split.col_register_budget = register_bytes / 2;
  }
  return split;
}

std::shared_ptr<CompiledRawNode> compile_packed_real(int64_t n, bool inverse,
    const std::string &dtype, const std::string &device_arch, int64_t batch);

std::shared_ptr<CompiledRawNode> compile_v2_1d_real(int64_t length, bool inverse,
    const std::string &dtype, const std::string &device_arch, int64_t batch_hint, V2Mode mode,
    bool staged_fourstep = false);

bool wide_cta_leaf(int64_t length, int64_t elem_bytes, int64_t batch, const json &caps,
                   FourStepIO io = FourStepIO::Complex) {
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto warps = std::bit_floor(static_cast<uint64_t>(
      std::clamp(caps.value("max_threads_per_block", int64_t{1024}) / wave, int64_t{1}, int64_t{16})));
  const auto threads = static_cast<int64_t>(warps) * wave;
  const auto registers = threads * caps.value("register_file_bytes_per_thread", int64_t{128});
  if (wave < 16 || !caps.value("supports_wave_gather", false) || !is_pow2(length) ||
      length <= kMaxPower2LeafLength ||
      batch < ceil_div(caps.value("multiprocessor_count", int64_t{64}), 2)) return false;
  // Packed forward materializes a full register bank before gathering its
  // Hermitian peers. Recombination consumes the bank, peers and phase table
  // together. Inverse loads pairs by digit and stores the last stage directly.
  const auto tiles = io == FourStepIO::RealForward ? 3 : 2;
  const bool fits = length <= registers / (tiles * elem_bytes);
  if (trace_planning()) plan_event("wide length=%ld tiles=%d capacity=%ld elements=%ld fits=%d",
                                   long(length), tiles, long(registers), long(registers / (tiles * elem_bytes)),
                                   int(fits));
  return fits;
}

// A packed permutation reuses one LDS bank between complex stages.
// A real row also needs its reflection. Both need two live register banks.
bool prefer_sparse_table_leaf(int64_t length, int64_t bytes, int64_t batch, const json &caps, FourStepIO io) {
  const bool real = io != FourStepIO::Complex;
  if (bytes != sizeof(uint64_t) || !prefers_local_axis(caps) || !is_pow2(length) ||
      (real && length > kMaxPower2LeafLength) || batch >= caps.value("multiprocessor_count", int64_t{1})) return false;
  const auto wave = caps.value("warp_size", int64_t{1});
  const auto waves = std::bit_floor(static_cast<uint64_t>(
      std::clamp(caps.value("max_threads_per_block", int64_t{1}) / wave, int64_t{1}, int64_t{16})));
  const auto threads = wave * static_cast<int64_t>(waves);
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{0});
  const auto radix = std::min<int64_t>(8, registers / (2 * bytes));
  return radix >= 4 && length <= radix * threads &&
      length <= local / ((real ? 2 : 1) * bytes) && length <= threads * registers / (2 * bytes);
}

bool prefer_wide_wave_leaf(int64_t length, int64_t elem_bytes, int64_t batch, const json &caps,
                           FourStepIO io) {
  const auto tiles = io == FourStepIO::Complex ? 1 : 2;
  return caps.value("warp_size", int64_t{32}) >= 64 &&
      caps.value("supports_tle_smem", false) && caps.value("supports_packed_u64_io", false) &&
      caps.value("supports_fast_trig", false) && elem_bytes == 8 &&
      batch >= 4 * caps.value("multiprocessor_count", int64_t{64}) &&
      length <= caps.value("max_dynamic_shared_memory", int64_t{0}) / (tiles * elem_bytes) &&
      wide_cta_leaf(length, elem_bytes, batch, caps, io);
}

std::shared_ptr<V2FourStepNode<V2StockhamNode>> try_staged_four_step(
    int64_t length, const std::string &direction, const std::string &dtype,
    const std::string &device_arch, int64_t batch, V2Mode mode, bool real_boundary);

std::shared_ptr<CompiledRawNode> compile_fused_four_step(
    FourStepSplit split, const std::string &direction, const std::string &dtype,
    const std::string &device_arch, int64_t batch) {
  const auto length = split.row * split.col;
  const auto bytes = complex_bytes_for(dtype);
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto units = std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}));
  const bool register_pressure =
      ceil_power_of_two(std::max(split.row, split.col)) * bytes > wave * registers;
  if (wave > 1 && !is_pow2(length) && !caps.value("supports_tle_smem", false) &&
      batch >= ceil_div(units, wave) && length <= workspace_budget() / (2 * bytes) &&
      register_pressure) {
    // A dense grid of full register CT tiles serializes the strided edge.
    // Global stages give consecutive lanes to the transpose and bound the
    // local butterfly footprint independently of the axis length.
    if (auto staged = try_staged_four_step(length, direction, dtype, device_arch, batch,
                                          V2Mode::Slice2, false)) return staged;
  }
  // Leave half of the register capacity for codelet temporaries and layout
  // exchange before spending a whole CTA on a single transform. A wide
  // leaf that only fits its two banks can lose to two smaller resident axes.
  const auto max_threads = std::min(16 * wave, caps.value("max_threads_per_block", int64_t{1024}));
  if ((length > kMaxPower2LeafLength &&
       prefer_sparse_table_leaf(length, bytes, batch, caps, FourStepIO::Complex)) ||
      prefer_wide_wave_leaf(length, bytes, batch, caps, FourStepIO::Complex) ||
      (length <= max_threads * registers / (4 * bytes) && wide_cta_leaf(length, bytes, batch, caps))) {
    try {
      auto kernel = compile_v2_kernel(
          {{"kind", "leaf_c2c"}, {"length", length}, {"direction", direction},
           {"dtype", dtype}, {"batch_hint", batch}, {"preflight_launch", true}},
          device_arch, V2Mode::Slice2);
      auto roots = build_standalone_leaf_roots(kernel, length, direction, dtype);
      return std::make_shared<V2LeafNode>(length, dtype, std::move(kernel), std::move(roots));
    } catch (const std::runtime_error &error) {
      std::fprintf(stderr, "[flagfft-v2] wide FourStep candidate unavailable: %s\n", error.what());
    }
  }
  // The phase-producing axis also carries twiddle temporaries. If both
  // axes fit a wave of registers, put the shorter butterfly chain here.
  const bool compact_phase = prefers_local_axis(caps) && bytes == sizeof(uint64_t)
      && !register_pressure && std::min(split.row, split.col) >= 8 * wave;
  if (caps.value("supports_tle_smem", false) && wave >= 64 && batch == 1 &&
      is_pow2(length) && split.col / wave >= 8 &&
      (compact_phase ? split.row > split.col : split.row < split.col)) {
    // More adjacent output columns per tile and fewer contiguous reads per
    // output frequency in the final pass.
    std::swap(split.row, split.col);
    std::swap(split.row_register_budget, split.col_register_budget);
  }
  return compile_fused_four_step(split, direction, dtype, device_arch, batch, FourStepIO::Complex);
}

std::shared_ptr<CompiledRawNode> try_packed_vector_dif(
    const FlagFFTPlanDesc &desc, bool inverse, const std::string &dtype);

std::shared_ptr<CompiledRawNode> compile_large_real_fourstep(
    const FlagFFTPlanDesc &desc, bool inverse, const std::string &dtype, bool allow_packed_dif = true) {
  if (!is_slice2_large_real_eligible(desc)) return {};
  const int64_t n = desc.n[0];
  const auto elem_bytes = complex_bytes_for(dtype);
  if (n > workspace_budget(kFusedFourStepWorkspaceBytes) / elem_bytes) return {};
  const int64_t real_dist = inverse ? desc.odist : desc.idist;
  if (allow_packed_dif) {
    if (auto node = try_packed_vector_dif(desc, inverse, dtype)) return node;
  }

  const auto io = inverse ? FourStepIO::RealInverse : FourStepIO::RealForward;
  const std::string direction = inverse ? "inverse" : "forward";
  const auto device = json::parse(adaptor::device_capabilities_json());
  // One small tile per execution lane group approximates the work that
  // can complete for less than another kernel dispatch.
  const int64_t launch_latency_elements =
      8 * device.value("warp_size", int64_t{32}) *
      device.value("multiprocessor_count", int64_t{1});
  const bool launch_bound = desc.batch <= launch_latency_elements / n;
  // A complete packed row can stay in one block when two banks fit in
  // shared memory and the register file, with enough blocks to fill the device.
  const int64_t threads = std::min(16 * device.value("warp_size", int64_t{1}),
                                   device.value("max_threads_per_block", int64_t{1}));
  const bool resident_real = has_large_exchange_tiles(device) && device.value("supports_wave_gather", false) &&
      elem_bytes == sizeof(uint64_t) && is_pow2(n) && n / 2 > kMaxPower2LeafLength &&
      desc.batch >= ceil_div(device.value("multiprocessor_count", int64_t{1}), 2) &&
      n <= std::min(device.value("max_dynamic_shared_memory", int64_t{0}),
                    threads * device.value("register_file_bytes_per_thread", int64_t{0})) / elem_bytes;
  if (resident_real && real_dist % 2 == 0 && device.value("supports_fast_trig", false) &&
      autotune_mode_v2() == "off") {
    // A quarter-wave column fits the butterfly and the conjugate pair
    // in registers. Keep the other dimension in shared memory.
    const auto columns = device.value("warp_size", int64_t{1}) / 4;
    const auto rows = (n / 2) / columns;
    try {
      auto kernel = compile_v2_kernel(
          {{"kind", "leaf_c2c"}, {"length", n / 2}, {"direction", direction}, {"dtype", dtype},
           {"n1", rows}, {"n2", columns}, {"resident_real_fourstep", true},
           {"real_boundary", inverse ? "packed_c2r" : "packed_r2c"},
           {"batch_hint", desc.batch}, {"preflight_launch", true}}, desc.device_arch, V2Mode::Slice2);
      ConstantTable roots;
      if (kernel.requires_root_table) roots = build_standalone_leaf_roots(kernel, n, direction, dtype);
      return std::make_shared<V2ResidentRealFourStep>(rows, columns, desc.batch, inverse,
                                                      std::move(kernel), std::move(roots));
    } catch (const std::runtime_error &error) {
      if (trace_planning()) plan_event("resident real FourStep unavailable: %s", error.what());
    }
  }
  if (n % 2 == 0 && real_dist % 2 == 0 &&
      (prefer_sparse_table_leaf(n / 2, elem_bytes, desc.batch, device, io) ||
       prefer_wide_wave_leaf(n / 2, elem_bytes, desc.batch, device, io))) {
    try {
      return compile_packed_real(n, inverse, dtype, desc.device_arch, desc.batch);
    } catch (const std::runtime_error &error) {
      if (trace_planning()) plan_event("wide cooperative real leaf unavailable: %s", error.what());
    }
  }
  const auto compile = [&](FourStepSplit split, bool packed = false,
                           bool probe = false, bool fused_inverse = false) -> std::shared_ptr<CompiledRawNode> {
    if (split.row == 0) return {};
    try {
      return compile_fused_four_step(split, direction, dtype, desc.device_arch, desc.batch, io,
                                    packed, nullptr, nullptr, probe, false, fused_inverse);
    } catch (const std::runtime_error &error) {
      std::fprintf(stderr, "[flagfft-v2] fused real axis unavailable: %s\n", error.what());
      return {};
    }
  };
  const auto split = fused_fourstep_split(n, elem_bytes, desc.batch);
  // Odd real lengths cannot use an even/odd half-length factorization. Pair
  // adjacent transforms if the half grid can still feed every compute unit.
  // Short axes that already fit four independent lines in a wave's
  // register budget save little by carrying both reflected spectra.
  const auto line_budget = device.value("warp_size", int64_t{32}) *
      device.value("register_file_bytes_per_thread", int64_t{128}) / (4 * elem_bytes);
  if (desc.rank == 1 && n % 2 && desc.batch % 2 == 0 && dtype == "complex64" &&
      split.row && split.col && !split.split_column && !split.column_prepare && !split.resident_stockham &&
      autotune_mode_v2() == "off" &&
      ((prefers_local_axis(device) &&
        (!short_static_exchange(device) || std::min(split.row, split.col) > line_budget) &&
        desc.batch / 2 >= ceil_div(8 * device.value("multiprocessor_count", int64_t{1}),
                                   std::min(split.row, split.col))) ||
       (!inverse && device.value("supports_wave_gather", false) &&
        short_wave_real_pairs(device, split, desc.batch / 2)))) {
    try {
      auto paired = split;
      paired.real_pairs = true;
      return compile_fused_four_step(paired, direction, dtype, desc.device_arch, desc.batch, io);
    } catch (const std::runtime_error &error) {
      if (trace_planning()) plan_event("paired real FourStep unavailable: %s", error.what());
    }
  }
  if (!inverse && is_pow2(n) && desc.batch == 1 && elem_bytes == sizeof(uint64_t) &&
      device.value("warp_size", int64_t{1}) > 32 && device.value("supports_tle_smem", false) &&
      device.value("supports_fast_trig", false) && device.value("supports_wave_gather", false)) {
    const auto row = int64_t{1} << ((std::bit_width(static_cast<uint64_t>(n)) - 1) / 2);
    const auto col = n / row;
    const auto wave = device.value("warp_size", int64_t{1});
    // Small wave-local axes can fuse the full real boundary into the two passes.
    if (row >= wave && col <= 2 * wave) {
      if (auto node = compile({row, col, 0, 0})) return node;
    }
  }
  if (inverse && desc.batch == 1 && is_pow2(n) && elem_bytes == sizeof(uint64_t) &&
      device.value("warp_size", int64_t{1}) > 32 && device.value("supports_tle_smem", false) &&
      device.value("supports_fast_trig", false) && device.value("supports_wave_gather", false) &&
      device.value("supports_packed_u64_io", false)) {
    const auto row = int64_t{1} << ((std::bit_width(static_cast<uint64_t>(n)) - 1) / 2);
    const auto col = n / row;
    const auto wave = device.value("warp_size", int64_t{1});
    if (row >= wave && col <= 2 * wave) {
      if (auto node = compile({row, col, 0, 0})) return node;
    }
  }
  if (launch_bound) {
    if (auto node = compile(split)) return node;
  }
  if (n % 2 == 0 && real_dist % 2 == 0) {
    const auto packed = packed_fourstep_split(n / 2, elem_bytes, desc.batch);
    const auto table_wave = device.value("warp_size", int64_t{1});
    if (is_pow2(n) && desc.batch > 1 && prefers_local_axis(device) && elem_bytes == sizeof(uint64_t) &&
        autotune_mode_v2() == "off" && packed.row && !packed.split_column &&
        std::min(packed.row, packed.col) < 2 * table_wave && n / 2 >= table_wave * table_wave) {
      // The batch supplies enough groups to balance the two axes.
      // Give the recovery edge a full wave of independent residues.
      const auto rows = int64_t{1} << ((std::bit_width(static_cast<uint64_t>(n / 2)) - 1) / 2);
      const auto cols = n / (2 * rows);
      if (rows >= table_wave && cols <= device.value("max_dynamic_shared_memory", int64_t{0}) / (4 * elem_bytes)
          && desc.batch >= ceil_div(device.value("multiprocessor_count", int64_t{1}), rows)) {
        if (auto node = compile({rows, cols, 0, 0}, true, false, inverse)) return node;
      }
    }
    if (inverse && prefers_local_axis(device) && elem_bytes == sizeof(uint64_t) &&
        !prefer_wide_binary_axes(device, packed.row, packed.col) &&
        packed.row && !packed.split_column && autotune_mode_v2() == "off" &&
        std::min(packed.row, packed.col) >= 2 * device.value("warp_size", int64_t{1}) &&
        ceil_power_of_two(packed.row) <= device.value("max_dynamic_shared_memory", int64_t{0}) / (4 * elem_bytes)) {
      if (auto node = compile(packed, true, false, true)) return node;
    }
    if (is_pow2(n) && desc.batch > 1 && has_large_exchange_tiles(device) &&
        packed.row && packed.row <= device.value("warp_size", int64_t{1}) && packed.col >= 4 * packed.row) {
      if (auto node = compile({packed.row * 2, packed.col / 2, 0, 0}, true)) return node;
    }
    if (inverse && is_pow2(n) && packed.row > 0 && desc.batch > 1 &&
        packed.row >= device.value("warp_size", int64_t{1}) &&
        packed.col >= device.value("warp_size", int64_t{1}) &&
        elem_bytes == sizeof(uint64_t) && device.value("warp_size", int64_t{1}) > 32 &&
        device.value("supports_tle_smem", false) && device.value("supports_fast_trig", false) &&
        device.value("supports_wave_gather", false) && device.value("supports_packed_u64_io", false)) {
      if (auto node = compile(packed, true, false, true)) return node;
    }
    if (wide_register_only_exchange(device)) {
      // A coprime pair in a resident column already avoids both an
      // interstage phase and a global exchange.
      const bool resident_prime_pair = packed.row && !packed.split_column && has_prime_pair_axis(packed.col);
      const auto registers = device.value("register_file_bytes_per_thread", int64_t{128});
      const auto largest_codelet = std::max(register_ct_split(packed.row).second,
                                            register_ct_split(packed.col).second);
      const bool compact_single_precision = elem_bytes == int64_t{sizeof(uint64_t)} &&
          packed.row && !packed.split_column && largest_codelet &&
          largest_codelet * elem_bytes <= registers;
      const bool coprime_axes = std::gcd(packed.row, packed.col) == 1;
      if (is_pow2(n / 2)) {
        const auto wave = device.value("warp_size", int64_t{32});
        const bool large_single = desc.batch == 1 && n / 2 >= 2 * launch_latency_elements;
        const bool dense_binary = desc.batch > 1 && elem_bytes > int64_t{sizeof(uint64_t)} &&
            std::min(packed.row, packed.col) >= 4 * wave;
        const bool dense_short = !launch_bound && desc.batch > 1 && elem_bytes > int64_t{sizeof(uint64_t)} &&
            n / 2 <= device.value("max_dynamic_shared_memory", int64_t{0}) / (elem_bytes / 2);
        if (large_single || dense_binary || dense_short) {
          auto resident = resident_fourstep_split(n / 2, elem_bytes, desc.batch, device, 2);
          if (dense_short && resident.row < resident.col) std::swap(resident.row, resident.col);
          if (auto node = compile(resident, true)) return node;
        }
      } else {
        const bool wide_mixed_row = resident_prime_pair && elem_bytes > int64_t{sizeof(uint64_t)} &&
            !has_prime_pair_axis(packed.row);
        const bool shared_radices = compact_single_precision && !coprime_axes;
        if (desc.batch > 1 && (wide_mixed_row || shared_radices) && wide_register_only_exchange(device)) {
          // Keep the coprime FP64 column short. When the FP32 axes share
          // factors, put the compact axis on the phase-bearing row.
          const auto row_length = shared_radices ? packed.col : packed.row;
          const auto col_length = shared_radices ? packed.row : packed.col;
          const auto row = resident_stockham_axis(row_length, col_length, desc.batch, elem_bytes, device, true);
          const auto col = resident_stockham_axis(col_length, row_length, desc.batch, elem_bytes, device, true);
          if (std::min(row.pack, col.pack) >= 2) {
            if (auto node = compile({row_length, col_length, 0, 0, false, 0, true}, true)) return node;
          }
        }
        if (!launch_bound && desc.batch == 1 && !(compact_single_precision && coprime_axes)) {
          const auto resident = resident_fourstep_split(
              n / 2, elem_bytes, desc.batch, device, 1, ResidentFourStepPolicy::Balanced);
          if (auto node = compile(resident, true)) return node;
        }
        if (!resident_prime_pair && !compact_single_precision) {
          const auto resident = resident_fourstep_split(n / 2, elem_bytes, desc.batch, device);
          if (auto node = compile(register_mixed_pair(resident, elem_bytes, desc.batch, device, desc.real_output),
                                  true))
            return node;
          if (resident.row && resident_stockham_axis(resident.col, resident.row, desc.batch,
                                                   elem_bytes, device, true).pack < 64 / elem_bytes) {
            const auto balanced = resident_fourstep_split(
                n / 2, elem_bytes, desc.batch, device, 1, ResidentFourStepPolicy::ColumnStores);
            if (auto node = compile(balanced, true)) return node;
          }
          if (auto node = compile(resident, true)) return node;
        } else if (compact_single_precision && desc.batch > 1 && coprime_axes &&
                   largest_codelet * elem_bytes > registers / 2) {
          const auto resident = resident_fourstep_split(
              n / 2, elem_bytes, desc.batch, device, 1, ResidentFourStepPolicy::Balanced);
          if (auto node = compile(resident, true)) return node;
        }
      }
    }
    const auto shared = probe_fourstep_split(n / 2, elem_bytes, desc.batch, packed, device);
    if (auto node = compile(shared, true, true)) return node;
    if (auto node = compile(packed, true)) return node;
  }
  const auto shared = probe_fourstep_split(n, elem_bytes, desc.batch, split, device);
  if (auto node = compile(shared, false, true)) return node;
  if (!launch_bound) {
    if (auto node = compile(split)) return node;
  }
  // A packed leaf is a fallback, not a two-axis decomposition.
  if (n % 2 == 0 && wide_cta_leaf(n / 2, elem_bytes, desc.batch, device, io)) {
    try {
      return compile_packed_real(n, inverse, dtype, desc.device_arch, desc.batch);
    } catch (const std::runtime_error &error) {
      std::fprintf(stderr, "[flagfft-v2] wide real leaf unavailable: %s\n", error.what());
    }
  }
  return factorize_v2(n).empty() ? nullptr :
      compile_v2_1d_real(n, inverse, dtype, desc.device_arch, desc.batch, V2Mode::Slice2, true);
}

bool valid_1d_embed(const std::vector<int64_t> &embed, int64_t distance, int64_t extent) {
  return embed.size() == 1 && embed[0] >= extent && embed[0] <= distance;
}

bool supports_small_packed_real(int64_t length, const std::string &dtype, bool inverse, int64_t batch) {
  constexpr int64_t vector_block_bytes = 32;
  // Mirror vector_ct_row_limit for the one-row case. If even one
  // padded tile cannot fit, let the caller split off the real edges.
  if (dtype == "complex64" && length <= kMaxPower2LeafLength) {
    const auto caps = json::parse(adaptor::device_capabilities_json());
    if (caps.value("warp_size", int64_t{32}) == 1 && !caps.value("supports_packed_u64_io", true)) {
      const auto elements = caps.value("max_dynamic_shared_memory", int64_t{0}) / complex_bytes_for(dtype);
      if (is_pow2(length)) {
        if (length / 2 > elements / 20) return false;
      } else {
        const auto [a, b] = register_ct_split(length / 2);
        if (a && ceil_power_of_two(a) * ceil_power_of_two(b) > elements / 28) return false;
      }
    }
  }
  // A packed radix-4 stage can load one quarter of the half-length tile.
  if (length / 8 * complex_bytes_for(dtype) >= vector_block_bytes) return true;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  if (caps.value("warp_size", int64_t{32}) > 1) return true;
  // Sparse tiles cannot fill a transfer sector per radix wing. Forward
  // recombination also needs a reflected vector and a separate endpoint
  // write, so use the full-length FFT with explicit real boundary passes.
  if (!inverse && batch <= std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}) / 2)) {
    return false;
  }
  // The vector leaf loads a complete paired row, including short transforms
  // whose individual radix wings would be smaller than a transfer sector.
  return dtype == "complex64" && !caps.value("supports_packed_u64_io", true) &&
         is_pow2(length) && length / 2 * complex_bytes_for(dtype) >= vector_block_bytes;
}

bool use_full_real_forward(int64_t length, const std::string &dtype, bool contiguous = false) {
  if (length % 2 != 0 || !has_single_cta_leaf(length)) return false;
  const auto device = json::parse(adaptor::device_capabilities_json());
  if (contiguous && length >= 4 && device.value("warp_size", int64_t{32}) == 1 &&
      dtype == "complex64" && is_pow2(length) &&
      !device.value("supports_packed_u64_io", true) &&
      length / 2 <= device.value("max_dynamic_shared_memory", int64_t{0}) / (12 * complex_bytes_for(dtype))) {
    // A multi-row packed write can share a transfer sector between
    // Nyquist and the next row. Prefer a single masked write while a
    // full tile fits with room for a second group of butterflies.
    const auto elements = device.value("max_dynamic_shared_memory", int64_t{0}) / complex_bytes_for(dtype);
    return length > elements / 64 && length <= elements / 32;
  }
  // A full real-input FFT avoids the partner-bin gather of packed R2C.
  if (!device.value("supports_wave_gather", true) && !device.value("supports_tle_smem", true)) {
    const auto wave = device.value("warp_size", int64_t{32});
    const auto wave_bytes = wave * device.value("register_file_bytes_per_thread", int64_t{128});
    const auto half_tile = (length / 2) * complex_bytes_for(dtype);
    // For a register-heavy binary FFT, halving the butterfly work pays for
    // the partner exchange. Keep the direct path for short and mixed axes.
    // A one-wave FP64 conjugate exchange can lower to a shuffle on
    // devices that only provide register-layout permutations.
    const bool narrow_double_exchange = dtype == "complex128" && 2 * half_tile <= wave_bytes;
    return !(wave > 32 && is_pow2(length) && length >= 16 * wave &&
             2 * half_tile >= wave_bytes && !narrow_double_exchange);
  }
  if (dtype != "complex128" || is_pow2(length) || length / 2 <= 16) return false;
  const auto full = cooperative_axis_cost(length, length, 32);
  const auto half = cooperative_axis_cost(length / 2, length / 2, 32);
  if (full.stages != 2 || full.stages > half.stages || full.common_factor != 1) {
    return false;
  }
  const auto wave_width = device.value("warp_size", int64_t{32});
  // A compact, coprime tile can consume the real input directly. This
  // avoids exchanging and recombining partners of the packed half FFT.
  return wave_width >= 64 && full.lanes <= wave_width / 4;
}

V2CompiledKernel compile_ct_leaf(const json &spec, const std::string &arch, V2Mode mode) {
  const auto caps = json::parse(adaptor::device_capabilities_json());
  auto compact = compact_mixed_axis(spec.at("length").get<int64_t>(),
      complex_bytes_for(spec.at("dtype").get<std::string>()), caps, 1, MixedAxisAccess::Standalone);
  if (compact.pack) {
    if (spec.value("real_boundary", std::string{}) == "packed_c2r") {
      std::reverse(compact.factors.begin(), compact.factors.end());
    }
    return compile_resident_stockham(spec, compact, arch, mode);
  }
  auto axis = resident_stockham_axis(spec.at("length").get<int64_t>(), 1,
      spec.at("batch_hint").get<int64_t>(), complex_bytes_for(spec.at("dtype").get<std::string>()), caps, false);
  if (axis.pack) {
    if (spec.value("real_boundary", std::string{}) == "packed_c2r") {
      // Split the Hermitian reconstruction among more lanes before the
      // register-only codelets consume the remaining radix digits.
      std::reverse(axis.factors.begin(), axis.factors.end());
    }
    try {
      return compile_resident_stockham(spec, axis, arch, mode);
    } catch (const std::runtime_error &error) {
      if (trace_planning()) plan_event("resident CT unavailable: %s", error.what());
    }
  }
  return compile_v2_kernel(spec, arch, mode);
}

void select_expanded_ct_roots(json &spec, int64_t length, const std::string &dtype,
                              const json &caps) {
  if (dtype != "complex64" || !is_pow2(length)) return;
  if (caps.value("warp_size", int64_t{32}) == 1 && !caps.value("supports_packed_u64_io", true) &&
      length * complex_bytes_for(dtype) >= caps.value("max_dynamic_shared_memory", int64_t{0}) / 24) {
    spec["vector_structured_axis"] = true;
    spec["vector_expanded_roots"] = true;
  }
}

std::shared_ptr<CompiledRawNode> compile_packed_real(
    int64_t n, bool inverse, const std::string &dtype, const std::string &device_arch,
    int64_t batch) {
  if (n < 2 || n % 2 != 0) {
    throw std::invalid_argument("Packed real FFT requires a positive even length");
  }
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto compute_units = caps.value("multiprocessor_count", int64_t{64});
  const bool wide_wave = wave > 32 && dtype == "complex64" &&
      caps.value("supports_wave_gather", false) && caps.value("supports_fast_trig", false) &&
      caps.value("supports_packed_u64_io", false);
  const bool subwave_real = n >= wave / 4 && n < wave && is_pow2(n) &&
      batch >= caps.value("multiprocessor_count", int64_t{64});
  const bool mixed_real = n >= 2 * wave && n <= 4 * wave && n / 2 % 2 == 1 && has_single_cta_leaf(n) &&
      n * (2 * complex_bytes_for(dtype)) <= wave * registers &&
      caps.value("supports_tle_smem", false);
  const bool short_inverse = wide_wave && inverse && n == wave / 4 &&
      (batch == 1 || subwave_real);
  const bool direct = (wide_wave && mixed_real) ||
      short_inverse ||
      (!inverse && (use_full_real_forward(n, dtype, true) || (wide_wave && subwave_real)));
  const int64_t length = direct ? n : n / 2;
  const std::string direction = inverse ? "inverse" : "forward";
  const char *boundary = inverse ? (direct ? "c2r_direct" : "packed_c2r")
                                 : (direct ? "packed_r2c_direct" : "packed_r2c");
  json spec = {{"kind", "leaf_c2c"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
               {"factors", factorize_v2(length)}, {"batch_hint", batch},
               {"real_boundary", boundary}, {"preflight_launch", length > kMaxPower2LeafLength}};
  auto compiled = [&] {
    if (!direct && dtype == "complex64" && is_pow2(length)) {
      auto expanded = spec;
      // The packed axis is half-length, but its real edge also keeps the
      // mirrored bins and rotation live. Budget it as a full transform.
      select_expanded_ct_roots(expanded, n, dtype, caps);
      if (expanded.value("vector_expanded_roots", false)) {
        expanded["preflight_launch"] = true;
        try {
          return compile_v2_kernel(expanded, device_arch, V2Mode::Slice2);
        } catch (const std::runtime_error &error) {
          if (trace_planning()) plan_event("expanded packed real leaf unavailable: %s", error.what());
        }
      }
    }
    return compile_ct_leaf(spec, device_arch, V2Mode::Slice2);
  }();
  ConstantTable roots;
  if (compiled.requires_root_table) roots = build_standalone_leaf_roots(compiled, n, direction, dtype);
  std::optional<V2CompiledKernel> disjoint;
  const bool sparse_binary = is_pow2(n) && n >= 2 * wave && n <= wave * wave / 2 &&
      batch <= compute_units / 2;
  // Pack the Hermitian pairs before partitioning a register-heavy inverse.
  // Keep the uniform full-wave tails within half the device's compute units.
  const bool packed_inverse_bands = sparse_binary && batch == 1 && inverse && !direct &&
      4 * length * complex_bytes_for(dtype) >= wave * registers &&
      length / wave <= std::min(wave / 4, compute_units / 2);
  // A longer direct tail gives each wave a larger piece of the result
  // without replicating Hermitian loads into another wave of blocks.
  const auto compact_bands = wave / 8;
  const bool compact_inverse_bands = sparse_binary && batch == 1 && inverse && compact_bands >= 2 &&
      2 * compact_bands <= compute_units && n / wave == 4 * compact_bands;
  const bool sparse_inverse = sparse_binary &&
      (packed_inverse_bands || compact_inverse_bands || n <= wave * (wave / 4));
  const bool mixed_bands = mixed_real && (!inverse || batch < compute_units);
  // A single forward transform can use otherwise idle compute units for
  // independent frequency bands. Load phases when native trig is unavailable.
  const bool table_bands = !inverse && batch == 1 && wave > 32 &&
      caps.value("supports_wave_gather", false) && caps.value("supports_tle_smem", false) &&
      !caps.value("supports_fast_trig", false) && (mixed_bands || (sparse_binary && n >= 8 * wave));
  if (table_bands || (wide_wave && (mixed_bands || (inverse ? sparse_inverse : sparse_binary)))) {
    try {
      const auto band_length = packed_inverse_bands ? length : n;
      const auto band_boundary = packed_inverse_bands ? "packed_c2r" :
          inverse ? "c2r_direct" : "packed_r2c_direct";
      auto bands = compile_v2_kernel(
          {{"kind", "leaf_c2c"}, {"length", band_length}, {"direction", direction}, {"dtype", dtype},
           {"batch_hint", batch}, {"real_boundary", band_boundary},
           {"single_band_row", packed_inverse_bands || compact_inverse_bands},
           {"disjoint_real_bands", true}, {"preflight_launch", true}}, device_arch, V2Mode::Slice2);
      if (bands.blocks_per_transform <= max_grid_blocks()) {
        if (bands.requires_root_table && !compiled.requires_root_table) {
          roots = build_standalone_leaf_roots(bands, n, direction, dtype);
        }
        disjoint = std::move(bands);
      }
    } catch (const std::exception &error) {
      if (trace_planning()) plan_event("real band candidate unavailable: %s", error.what());
    }
  }
  return std::make_shared<V2PackedRealLeaf>(n, batch, real_bytes_for(dtype), inverse,
                                            std::move(compiled), std::move(roots), nullptr, false, std::move(disjoint));
}

std::shared_ptr<V2StockhamNode> compile_stockham_1d(int64_t length, const std::string &direction,
    const std::string &dtype, const std::string &device_arch, V2Mode mode, bool preflight = false) {
  if (trace_planning()) plan_event("staged length=%ld direction=%s dtype=%s",
                                   long(length), direction.c_str(), dtype.c_str());
  std::vector<V2StockhamNode::Stage> stages;
  int64_t span = 1;
  bool need_roots = false;
  for (int64_t r : factorize_v2(length)) {
    json spec = {
        {"kind", "stockham_stage"},
        {"length", length},
        {"direction", direction},
        {"dtype", dtype},
        {"stage_radix", r},
        {"stage_span", span},
    };
    if (preflight) spec["preflight_launch"] = true;
    auto compiled = compile_v2_kernel(spec, device_arch, mode);
    need_roots = need_roots || compiled.requires_root_table;
    stages.push_back({r, span, std::move(compiled)});
    span *= r;
  }
  ConstantTable roots;
  if (need_roots) {
    std::optional<adaptor::Stream> init;
    if (adaptor::supports_ordered_memory()) init.emplace();
    roots = build_root_table(length, direction, dtype, 0, init ? &*init : nullptr);
  }
  return std::make_shared<V2StockhamNode>(length, dtype, std::move(stages), std::move(roots));
}

std::shared_ptr<V2StockhamNode> try_vector_dif(
    int64_t length, const std::string &direction, const std::string &dtype,
    const std::string &device_arch, V2Mode mode, const AxisEndpoints *endpoints = nullptr,
    bool real_forward = false, int64_t plane_scratch_budget = 0, bool real_inverse = false,
    bool packed_real = false, int64_t batch_hint = 1, bool fused_hermitian = false,
    bool tune_large_1d = false) {
  const bool transpose_output = endpoints && endpoints->output.transposed;
  const bool transpose_input = endpoints && endpoints->input.transposed;
  constexpr int64_t sector_words = 8;
  if (real_inverse && (!endpoints || transpose_input || transpose_output || !plane_scratch_budget ||
      endpoints->input.row_pitch != length / 2 + 1 || endpoints->output.row_pitch != length ||
      endpoints->input.plane_pitch != endpoints->input.lines * endpoints->input.row_pitch ||
      endpoints->output.plane_pitch != endpoints->output.lines * length)) return {};
  if (transpose_input && (!transpose_output || direction != "inverse" ||
      endpoints->input.row_pitch != endpoints->input.lines)) return {};
  if (mode == V2Mode::Fallback || dtype != "complex64" || (is_pow2(length) && !packed_real) ||
      (endpoints && (endpoints->input.inner_lines ||
                     endpoints->output.inner_lines))) return {};
  if (transpose_output) {
    const auto &in = endpoints->input;
    const auto &out = endpoints->output;
    if (!plane_scratch_budget || real_forward || in.lines != out.lines || (!transpose_input && in.row_pitch != length) ||
        out.row_pitch < out.lines ||
        (out.row_pitch != out.lines && out.row_pitch % (sector_words / 2)) ||
        in.plane_pitch != PlaneSide::checked_product(length, in.lines) ||
        out.plane_pitch != PlaneSide::checked_product(length, out.row_pitch)) return {};
  }
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto bytes = complex_bytes_for(dtype);
  if (caps.value("warp_size", int64_t{32}) != 1 || caps.value("supports_packed_u64_io", true) ||
      length <= local / ((packed_real ? 12 : 1) * bytes) ||
      length > workspace_budget() / (2 * bytes)) return {};
  auto factors = factorize_v2(length);
  if (factors.size() < 2) return {};
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  const bool dense = (endpoints ? endpoints->input.lines : batch_hint) >= ceil_div(cores, 2);
  const bool wide_sparse = tune_large_1d && !dense && !endpoints && !real_forward && !packed_real &&
      length / (8 * sector_words) >= cores;
  const bool padded = transpose_output || real_inverse;
  const bool flat_output = real_inverse ||
                           (transpose_output && endpoints->output.row_pitch % (sector_words / 2) != 0);
  // Larger radices keep each early contiguous sample wing busy while
  // growing enough frequency prefixes for the subsequent transpose.
  std::sort(factors.begin(), factors.end(), std::greater<>());
  const int64_t prefix_tile = std::bit_floor(static_cast<uint64_t>(
      std::max(int64_t{1}, local / (8 * bytes * factors.front()))));
  if (dense && !padded && factors.size() >= 4) {
    // Keep the planar frequency stride aligned through the remaining passes.
    const auto aligned = std::find_if(factors.begin() + 1, factors.end(),
                                     [&](auto radix) { return radix % sector_words == 0; });
    if (aligned != factors.end()) std::rotate(factors.begin() + 1, aligned, aligned + 1);
  }
  // The transposed endpoint needs the compact pass to write the natural
  // plane layout. Pad that path's scratch rows to whole transfer sectors.
  const auto align = [](int64_t words) { return ceil_div(words, sector_words) * sector_words; };
  int64_t exchange_prefix = 1;
  int64_t scratch_length = length;
  auto exchange_radix = factors.begin();
  for (const auto radix : factors) {
    const auto remaining = length / (exchange_prefix * radix);
    if (exchange_prefix >= prefix_tile || remaining == 1 ||
        (dense && exchange_prefix >= prefix_tile / 2 && exchange_prefix % sector_words == 0)) break;
    exchange_prefix *= radix;
    ++exchange_radix;
    if (padded) scratch_length = std::max(scratch_length, exchange_prefix * align(remaining));
  }
  if (dense && !padded && exchange_prefix % sector_words == 0 && factors.end() - exchange_radix >= 3) {
    // Keep the exchange butterfly small enough for wider contiguous DMA
    // tiles. Larger codelets can use the established prefix layout.
    const auto cheapest = std::min_element(exchange_radix, factors.end());
    if (*exchange_radix > 2 * *cheapest) std::rotate(exchange_radix, cheapest, cheapest + 1);
  }
  const int64_t prefix_pitch = padded ? align(exchange_prefix) : exchange_prefix;
  scratch_length = std::max(scratch_length, length / exchange_prefix * prefix_pitch);
  int64_t padded_output_pitch = 0;
  if (transpose_output && flat_output) {
    const auto rows = endpoints->output.lines;
    const auto pitch = ceil_div(rows, sector_words / 2) * (sector_words / 2);
    const auto padded_length = length + ceil_div(length * (pitch - rows), rows);
    const auto required = std::max(scratch_length, padded_length);
    if (rows <= plane_scratch_budget / (2 * required * bytes + 32)) {
      scratch_length = required;
      padded_output_pitch = pitch;
    }
  }
  if (scratch_length > workspace_budget() / (2 * bytes)) return {};
  if (padded && endpoints &&
      endpoints->input.lines > plane_scratch_budget / (2 * scratch_length * bytes + 32)) return {};
  try {
    std::vector<V2StockhamNode::Stage> stages;
    std::vector<float> roots;
    roots.reserve(2 * length);
    int64_t prefix = 1;
    bool switched = false;
    const auto compile = [&](int64_t radix, const char *layout, bool padded_rows = false, bool wide = false,
                             int64_t tile_hint = 0) {
      json spec = {{"kind", "stockham_stage"}, {"length", length}, {"direction", direction},
                   {"dtype", dtype}, {"stage_radix", radix}, {"stage_span", prefix},
                   {"vector_dif_layout", layout}, {"preflight_launch", true}};
      if (dense && (std::string_view(layout) == "sample" || std::string_view(layout) == "prefix"))
        spec["vector_dif_resident"] = true;
      if (wide) spec["vector_dif_wide"] = true;
      if (tile_hint) spec["vector_dif_tile_hint"] = tile_hint;
      if (padded) spec["vector_dif_padded_prefix"] = exchange_prefix;
      if (radix > 0) {
        const bool first = prefix == 1;
        const bool last = prefix * radix == length;
        if (endpoints && first && !real_inverse && (!transpose_output || transpose_input)) spec["input_axis"] = axis_spec(endpoints->input);
        if (first && fused_hermitian) spec["vector_dif_hermitian_input"] = true;
        if (endpoints && !padded && last) spec["output_axis"] = axis_spec(endpoints->output);
        if (real_forward && (first || last)) spec["stockham_real"] = true;
      }
      if (std::string_view(layout) == "compact") {
        if (real_inverse) spec["vector_dif_inverse_real"] = true;
        if (transpose_output) {
          auto output = endpoints->output;
          if (padded_rows) {
            output.row_pitch = padded_output_pitch;
            output.plane_pitch = PlaneSide::checked_product(length, padded_output_pitch);
          }
          spec["output_axis"] = axis_spec(output);
        }
        if (flat_output && !padded_rows) {
          spec["vector_dif_flat_output"] = true;
          // This launch consumes the workspace planes of a single chunk.
          // Reserve space for the rounded tail of its final output block.
          if (workspace_budget() < std::numeric_limits<int32_t>::max() - local)
            spec["vector_dif_i32_compact"] = true;
        }
      }
      if (std::string_view(layout) == "trim") {
        spec["n1"] = endpoints->output.lines;
        spec["n2"] = padded_output_pitch;
        if (workspace_budget() < std::numeric_limits<int32_t>::max() - local)
          spec["vector_dif_i32_compact"] = true;
      }
      return compile_v2_kernel(spec, device_arch, mode);
    };
    const double sign = direction == "inverse" ? 1.0 : -1.0;
    const auto append_roots = [&](int64_t radix, int64_t remaining) {
      const double phase = sign * 2.0 * kPi / (radix * remaining);
      for (int64_t d = 1; d < radix; ++d) {
        for (bool imag : {false, true}) {
          for (int64_t j = 0; j < remaining; ++j) {
            const double angle = phase * d * j;
            roots.push_back(static_cast<float>(imag ? std::sin(angle) : std::cos(angle)));
          }
        }
      }
    };
    for (const auto radix : factors) {
      std::optional<V2CompiledKernel> exchange;
      if (!switched && prefix == exchange_prefix) {
        if (dense && !padded && prefix % sector_words == 0 && prefix * radix < length) {
          constexpr int64_t rows = 4 * sector_words;
          constexpr int64_t columns = 2 * sector_words;
          if (tune_large_1d && prefix >= rows && local >= 6 * rows * columns * radix * bytes) {
            try {
              exchange.emplace(compile(radix, "exchange", false, true));
            } catch (const std::bad_alloc &) {
              throw;
            } catch (const std::exception &error) {
              if (trace_planning()) plan_event("wide fused vector DIF exchange unavailable: %s", error.what());
            }
          }
          try {
            if (!exchange) exchange.emplace(compile(radix, "exchange"));
          } catch (const std::exception &error) {
            if (trace_planning()) plan_event("fused vector DIF exchange unavailable: %s", error.what());
          }
        }
        if (!exchange) {
          auto transpose = compile(0, "transpose");
          const auto gx = ceil_div(prefix_pitch, transpose.tile_size);
          const auto gy = ceil_div(length / prefix, transpose.tile_size);
          stages.push_back({0, prefix, std::move(transpose), gx, gy});
        }
        switched = true;
      }
      const auto remaining = length / (prefix * radix);
      if (tune_large_1d && switched && !exchange && !padded && !endpoints && !real_forward &&
          prefix % sector_words == 0 && radix <= 8 && remaining >= 2 && remaining <= 8 &&
          remaining == factors.back()) {
        try {
          auto tail = compile(radix, "tail");
          const auto grids = ceil_div(prefix, tail.block_size);
          if (grids <= max_grid_blocks() && grids * batch_hint >= cores) {
            stages.push_back({radix * remaining, prefix, std::move(tail), grids});
            append_roots(radix, remaining);
            break;
          }
        } catch (const std::runtime_error &error) {
          if (trace_planning()) plan_event("resident DIF tail unavailable: %s", error.what());
        }
      }
      const auto layout = switched ? "prefix" : "sample";
      std::optional<V2CompiledKernel> wider;
      const auto contiguous = switched ? prefix : remaining;
      const auto narrow = static_cast<int64_t>(std::bit_floor(
          static_cast<uint64_t>(std::max(int64_t{1}, local / (8 * bytes * radix)))));
      // A short remaining digit broadcasts one root per wing. Use the
      // wider DMA tile only when several full tiles amortize its tail.
      const auto short_tail_tile = static_cast<int64_t>(std::bit_floor(
          static_cast<uint64_t>(std::max(int64_t{1}, local / (3 * bytes * radix)))));
      const bool short_tail = switched && remaining > 1 && remaining <= radix && radix >= 13 &&
          prefix % sector_words == 0 && prefix / 4 >= short_tail_tile;
      const auto wide = short_tail ? short_tail_tile : static_cast<int64_t>(std::bit_floor(
          static_cast<uint64_t>(std::max(int64_t{1}, local / (5 * bytes * radix)))));
      const bool prefer_wide = !exchange && (dense || wide_sparse) && !padded && !endpoints && !real_forward &&
          (!packed_real || length > local / bytes) &&
          radix * bytes >= 3 * sector_words * int64_t{sizeof(float)} &&
          wide > narrow && (contiguous >= wide || (wide_sparse && switched && contiguous > wide / 2)) &&
          ceil_div(contiguous, wide) < ceil_div(contiguous, narrow) &&
          (!wide_sparse || (switched ? remaining : prefix) * ceil_div(contiguous, wide) >= cores);
      // Charge three resident complex tiles and, on sample-major passes,
      // two additional vectors for phase and edge temporaries.
      if (!exchange && dense && !padded && !endpoints && !real_forward && length > local / bytes) {
        // The first interleaved pass of a power-of-two Rader convolution
        // needs no live planar input tile after unpacking its wings.
        const bool radix2_rader = !switched && prefix == 1 && radix >= 17 && is_pow2(radix - 1);
        const auto live_vectors = radix2_rader ? 2 * radix + 10 : 3 * radix + (switched ? 0 : 2);
        const auto bound = std::min({int64_t{1024}, local / (live_vectors * bytes),
                                     ceil_power_of_two(contiguous)});
        const auto tile = static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(bound)));
        const bool aligned = contiguous % (switched ? sector_words : sector_words / 2) == 0;
        const bool single_prefix_tile = switched && tile >= contiguous;
        const auto incumbent = prefer_wide ? wide : narrow;
        if ((aligned || single_prefix_tile) && tile > incumbent &&
            ceil_div(contiguous, tile) < ceil_div(contiguous, incumbent)) {
          try {
            wider = compile(radix, layout, false, false, tile);
          } catch (const std::exception &error) {
            if (trace_planning()) plan_event("larger resident DIF tile unavailable: %s", error.what());
          }
        }
      }
      if (!wider && prefer_wide) {
        try {
          wider = compile(radix, layout, false, true);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("wide vector DIF stage unavailable: %s", error.what());
        }
      }
      auto stage = exchange ? std::move(*exchange) : wider ? std::move(*wider) : compile(radix, layout);
      const auto gx = exchange
          ? ceil_div(prefix_pitch, stage.tile_size) * ceil_div(remaining, stage.block_size)
          : switched ? remaining * ceil_div(prefix / exchange_prefix * prefix_pitch, stage.block_size)
                     : prefix * ceil_div(padded ? align(remaining) : remaining, stage.block_size);
      stages.push_back({radix, prefix, std::move(stage), gx});
      if (remaining > 1) append_roots(radix, remaining);
      prefix *= radix;
    }
    if (padded) {
      std::optional<V2CompiledKernel> rotated, trim;
      if (padded_output_pitch) {
        try {
          rotated.emplace(compile(0, "compact", true));
          trim.emplace(compile(0, "trim"));
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("padded vector DIF output unavailable: %s", error.what());
        }
      }
      auto compact = trim ? std::move(*rotated) : compile(0, "compact");
      if (!trim && flat_output) {
        stages.push_back({0, prefix, std::move(compact), 1, 0, true, 0, real_inverse ? 1 : 2});
      } else {
        const auto tile = compact.tile_size;
        const auto gx = ceil_div(endpoints->output.lines, compact.block_size);
        const auto gy = (length / exchange_prefix) * ceil_div(exchange_prefix, tile);
        stages.push_back({0, prefix, std::move(compact), gx, gy, true, endpoints->output.lines});
      }
      if (trim) stages.push_back({0, prefix, std::move(*trim), 1, 0, true, 0, 2});
    }
    if (std::any_of(stages.begin(), stages.end(), [&](const auto &stage) {
          return stage.blocks(length, 1) > max_grid_blocks() || stage.transpose_grid_y > kV2MaxGridYZ;
        })) return {};
    std::optional<adaptor::Stream> init;
    if (adaptor::supports_ordered_memory()) init.emplace();
    auto table = upload_table(roots, init ? &*init : nullptr);
    auto node = std::make_shared<V2StockhamNode>(length, dtype, std::move(stages), std::move(table), scratch_length);
    if (padded && endpoints &&
        std::min(node->outer_limit(1), kV2MaxGridYZ) < endpoints->input.lines) return {};
    return node;
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("vector DIF unavailable: %s", error.what());
    return {};
  }
}

class V2PackedVectorDIF final : public CompiledRawNode {
 public:
  V2PackedVectorDIF(int64_t half, int64_t chunk, bool inverse, V2CompiledKernel edge,
                    ConstantTable roots, std::shared_ptr<CompiledRawNode> fft,
                    std::function<std::shared_ptr<CompiledRawNode>()> fallback,
                    bool allow_fixed_submission, int64_t submission_budget, int64_t edge_blocks)
      : half_(half), chunk_(chunk), inverse_(inverse), edge_(std::move(edge)), roots_(std::move(roots)),
        edge_blocks_(edge_blocks), fft_(std::move(fft)), make_fallback_(std::move(fallback)),
        workspace_(true, !roots_.owns_uncached_buffer()) {
    // Bind the inverse boundary and both resident axes as one submission.
    // Only a complete dense batch with fixed scratch addresses can replay.
    if (inverse_ && chunk_ > 1 && edge_.kernel->compiled && !edge_.kernel->device_workspace_per_program()) {
      if (const auto *axes = dynamic_cast<const V2FusedFourStepNode *>(fft_.get())) {
        const auto per_line = half_ * 2 * int64_t{sizeof(float)} + axes->scratch_per_line();
        if (per_line <= submission_budget / chunk_) {
          inverse_axes_ = axes;
          fixed_bytes_ = per_line * chunk_;
          submission_ = std::make_unique<FourStepSubmission>();
          inverse_replay_ = std::make_unique<PlanGraphReplay<adaptor::StreamHandle>>();
        }
      }
    }
    if (!allow_fixed_submission || !edge_.kernel->compiled || edge_.kernel->device_workspace_per_program()) return;
    const auto packed_bytes = half_ * 2 * int64_t{sizeof(float)};
    if (const auto *dif = dynamic_cast<const V2StockhamNode *>(fft_.get())) {
      const auto bytes = dif->fixed_scratch_bytes();
      if (bytes && bytes <= submission_budget - packed_bytes) {
        fixed_bytes_ = packed_bytes + bytes;
        fixed_axes_ = dif;
        submission_ = std::make_unique<FourStepSubmission>();
      }
    }
  }

  ~V2PackedVectorDIF() override {
    submission_.reset();
    workspace_.retire([this](auto stream) { roots_.release_ordered(stream); });
  }

  flagfftResult execute(adaptor::DevicePtr input, adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    const auto in_dist = inverse_ ? half_ + 1 : 2 * half_;
    const auto out_dist = inverse_ ? 2 * half_ : half_ + 1;
    const auto in_bytes = in_dist * (inverse_ ? sizeof(float) * 2 : sizeof(float));
    const auto out_bytes = out_dist * (inverse_ ? sizeof(float) : sizeof(float) * 2);
    const auto bytes = static_cast<std::size_t>(std::min(chunk_, ctx.batch) * half_ * 8);
    flagfftResult result = FLAGFFT_SUCCESS;
    try {
      if (input == output || (ctx.input_distance > 0 && ctx.input_distance != in_dist) ||
          (ctx.output_distance > 0 && ctx.output_distance != out_dist) || output % 8) {
        std::call_once(fallback_once_, [&] { fallback_ = make_fallback_(); });
        return fallback_ ? fallback_->execute(input, output, ctx) : FLAGFFT_NOT_SUPPORTED;
      }
      const auto launch_edge = [&](auto stream, auto src, auto dst, auto count) {
        edge_.kernel->launch(stream, {JitKernelArg::device(src), JitKernelArg::device(dst),
            JitKernelArg::device(roots_.get()), JitKernelArg::i32(static_cast<int32_t>(count)),
            JitKernelArg::i64(inverse_ ? in_dist : half_),
            JitKernelArg::i64(inverse_ ? half_ : out_dist)}, edge_blocks_,
            ceil_div(count, edge_.kernel->batch_per_block), 1);
      };
      if (inverse_axes_ && ctx.batch == chunk_ &&
          submission_->submit(input, output, ctx.stream, fixed_bytes_, [&](auto packed) {
            const auto run = [&] {
              launch_edge(ctx.stream, input, packed, chunk_);
              inverse_axes_->launch_axes(ctx.stream, packed, packed + bytes, output, half_, half_, chunk_);
            };
            if (!inverse_replay_->try_replay(ctx.stream, ctx.stream, nullptr, run)) run();
          })) return FLAGFFT_SUCCESS;
      if (fixed_axes_ && ctx.batch == 1 &&
          submission_->submit(input, output, ctx.stream, fixed_bytes_, [&](auto packed) {
            fixed_axes_->launch_fixed_axes(ctx.stream, input, packed, packed + bytes);
            launch_edge(ctx.stream, packed, output, 1);
          })) return FLAGFFT_SUCCESS;
      workspace_.submit(ctx.stream, {bytes}, [&](const auto &buffers) {
        result = execute_chunks(input, output, ctx, chunk_, in_bytes, out_bytes, [&](auto src, auto dst, const auto &sub) {
          const auto packed = buffers[0];
          const RawExecutionContext child{sub.request, sub.stream, sub.batch, half_, half_};
          if (inverse_) {
            launch_edge(sub.stream, src, packed, sub.batch);
            return fft_->execute(packed, dst, child);
          }
          const auto status = fft_->execute(src, packed, child);
          if (status == FLAGFFT_SUCCESS) launch_edge(sub.stream, packed, dst, sub.batch);
          return status;
        });
      });
    } catch (const std::exception &error) {
      std::fprintf(stderr, "[flagfft-v2] Packed vector DIF execute failed: %s\n", error.what());
      return FLAGFFT_EXEC_FAILED;
    }
    return result;
  }

  std::string describe() const override {
    return "V2PackedVectorDIF(half=" + std::to_string(half_) + ", batch_chunk=" +
           std::to_string(chunk_) + ", boundary=[" + edge_.describe() + "], fft=" + fft_->describe() +
           (inverse_axes_ ? ", fixed_batch=1)" : submission_ ? ", fixed_direct=1)" : ")");
  }

 private:
  int64_t half_;
  int64_t chunk_;
  bool inverse_;
  V2CompiledKernel edge_;
  ConstantTable roots_;
  int64_t edge_blocks_;
  std::shared_ptr<CompiledRawNode> fft_;
  std::function<std::shared_ptr<CompiledRawNode>()> make_fallback_;
  mutable std::once_flag fallback_once_;
  mutable std::shared_ptr<CompiledRawNode> fallback_;
  NodeWorkspace<1> workspace_;
  const V2FusedFourStepNode *inverse_axes_ = nullptr;
  std::unique_ptr<PlanGraphReplay<adaptor::StreamHandle>> inverse_replay_;
  const V2StockhamNode *fixed_axes_ = nullptr;
  int64_t fixed_bytes_ = 0;
  std::unique_ptr<FourStepSubmission> submission_;
};

std::vector<int64_t> mixed_dif_axes(int64_t length, bool packed_batch) {
  std::vector<int64_t> best;
  int64_t best_cost = std::numeric_limits<int64_t>::max();
  const auto largest_prime = [](int64_t n) {
    int64_t largest = 1;
    for (int64_t d = 2; d <= n / d; ++d) {
      while (n % d == 0) {
        largest = d;
        n /= d;
      }
    }
    return std::max(largest, n);
  };
  const auto largest = largest_prime(length);
  for (int64_t head = 64; head <= 256; ++head) {
    const auto padded = ceil_power_of_two(head);
    const auto remaining = length / head;
    if (length % head || head % largest || is_pow2(head) ||
        head * 20 < 17 * padded || remaining < 4 * 64) continue;
    const auto consider = [&](std::vector<int64_t> axes, int64_t cost) {
      // Penalize padding in every traversal of the intermediate planes.
      cost += static_cast<int64_t>(axes.size()) * (padded - head) * 32;
      if (cost < best_cost) {
        best_cost = cost;
        best = std::move(axes);
      }
    };
    const auto residual_prime = largest_prime(remaining);
    if (residual_prime <= 7) {
      // A nearly full small terminal matrix replaces its factor codelets.
      // Retain native vector codelets before it and avoid padding each digit.
      for (int64_t terminal = 28; terminal <= 32; ++terminal) {
        if (remaining % terminal) continue;
        const auto rest = remaining / terminal;
        if (rest >= 5 && rest <= 10)
          consider({head, rest, terminal}, padded + 64 + 4 * rest);
        for (int64_t a = 5; a <= 10; ++a) {
          const auto b = rest / a;
          if (rest % a == 0 && b >= 5 && b <= 10)
            consider({head, a, b, terminal}, padded + 128 + 4 * (a + b));
        }
      }
    }
    for (int64_t middle = 17; middle <= 128; ++middle) {
      if (remaining % middle || middle % residual_prime) continue;
      const auto tail = remaining / middle;
      if (tail < 2 || (tail > 10 && tail <= 16) || tail > 128) continue;
      // A vector terminal avoids the expanded phase banks of a shifted
      // matrix. For a matrix terminal, penalize banks by the middle radix.
      // A dense packed batch can finish several rows in one compact
      // binary butterfly. Budget one extra matrix tile for the middle
      // digit when this saves an ungrouped vector finish.
      const auto irregular_tail_cost = packed_batch && head * 100 >= padded * 99 ? 128 : 32;
      const auto cost = 2 * padded + (tail <= 16
          ? ceil_power_of_two(middle) + 4 * tail + (is_pow2(tail) ? 0 : irregular_tail_cost)
          : 256 + 4 * ceil_power_of_two(middle) + 2 * ceil_power_of_two(tail) + 4 * middle);
      consider({head, middle, tail}, cost);
    }
  }
  return best;
}

// A single row has no batch dimension to distribute across cores. Keep
// the first half spectrum in one tile and use full complex matrices for
// both remaining digits. The terminal reads one basis per middle band.
std::vector<int64_t> single_dif_axes(int64_t length, int64_t vector_cores) {
  if (is_pow2(length)) {
    const auto bits = std::bit_width(static_cast<uint64_t>(length)) - 1;
    const int64_t first = int64_t{1} << ((bits + 2) / 3);
    const int64_t middle = int64_t{1} << ((bits + 1) / 3);
    const auto last = length / (first * middle);
    if (first >= 64 && first <= 128 && middle <= 64 && last >= 32)
      return {first, middle, last};
    return {};
  }
  const auto cores = std::max<int64_t>(1, vector_cores / 2);
  const auto idle = [cores](int64_t count) { return ceil_div(count, cores) * cores - count; };
  std::optional<std::tuple<int64_t, int64_t, int64_t>> best;
  std::vector<int64_t> result;
  for (int64_t first = 65; first < 256; ++first) {
    if (length % first || is_pow2(first)) continue;
    const auto stride = ceil_power_of_two(first);
    if (first * 20 < 17 * stride) continue;
    const auto samples = length / first;
    for (int64_t middle = 17; middle <= 64; ++middle) {
      if (samples % middle) continue;
      const auto last = samples / middle;
      if (last <= 16 || last > 64) continue;
      const auto mid_width = std::min(stride, 8192 / ceil_power_of_two(middle));
      // A full reflected half can be interleaved while gathering the
      // result. Its wider terminal tiles put more weight on the last wave.
      const bool mirror = first + 1 == stride;
      const auto last_width = mirror ? stride / 2 :
          last > 32 && stride == 128 ? stride / 4 : 4096 / ceil_power_of_two(last);
      const auto waste = idle(last * (stride / mid_width)) +
          (mirror ? 2 : 1) * idle(middle * (stride / last_width));
      // Count terminal coefficient storage in full matrix tiles. Prefer
      // the denser head at equal reduction width before balancing waves.
      const auto tile = ceil_power_of_two(last);
      const auto cost = std::tuple{stride, stride - first, waste + middle * tile * tile / (64 * 64)};
      if (!best || cost < *best) {
        result = {first, middle, last};
        best = cost;
      }
    }
  }
  return result;
}

// Put real and imaginary rows next to each other. The middle DFT then
// writes both output planes directly from a single matrix accumulator.
// Only use this when all three products fit in one frequency tile each.
std::vector<int64_t> stacked_dif_axes(int64_t length, bool packed, int64_t width = 128) {
  std::vector<int64_t> best;
  double best_cost = std::numeric_limits<double>::infinity();
  const auto padded_work = [](int64_t digit) {
    const auto span = ceil_power_of_two(digit);
    return static_cast<double>(span * span) / digit;
  };
  // Half-length transforms can fill a stack with a smaller middle
  // matrix. Keep both matrix axes above the vector-codelet range.
  const auto min_middle = std::max<int64_t>(16, packed ? width / 8 : width / 4);
  for (int64_t a = ceil_div(17 * width, int64_t{20}); a < width; ++a) {
    if (length % a) continue;
    for (int64_t b = min_middle + 1; b < width; ++b) {
      if (length / a % b) continue;
      const auto c = length / a / b;
      if (c <= 16 || c > 64 || b == 64) continue;
      // Two half-sized projections halve the terminal arithmetic. Account
      // for that saving when balancing the shorter packed interior.
      const bool split = packed && c > 32 && c % 2 == 0;
      const auto cost = (width + padded_work(b) + (split ? 1 : 2) * padded_work(c)) * width / a;
      if (cost < best_cost) {
        best_cost = cost;
        best = {a, b, c};
      }
    }
  }
  return best;
}

// Use smaller, almost full producer tiles when a pair of local buffers
// cannot hold the whole row. Keep both downstream axes in the matrix range.
std::vector<int64_t> short_stacked_axes(int64_t length, bool packed, int64_t capacity) {
  if (length <= capacity / (packed ? 2 : 1) || length > 2 * capacity) return {};
  for (int64_t width : {64, 32}) {
    if (auto axes = stacked_dif_axes(length, packed, width); !axes.empty()) return axes;
  }
  return {};
}

// The upper and lower frequency halves have the same even-index
// projection and opposite odd-index projections. Include the preceding
// digit in each projection so the kernel only has to add or subtract.
void append_split_terminal_roots(std::vector<float> &roots, int64_t radix, int64_t previous, int sign) {
  const auto width = ceil_power_of_two(radix);
  const auto half = radix / 2;
  const auto offset = roots.size();
  roots.resize(offset + previous * 2 * width * width);
  for (int64_t band = 0; band < previous; ++band) {
    for (int64_t part = 0; part < 2; ++part) {
      for (int64_t k = 0; k < half; ++k) {
        auto *re = roots.data() + offset + ((2 * band + part) * width + k) * width;
        auto *im = re + width / 2 * width;
        for (int64_t j = 0; j < half; ++j) {
          const auto w = prime_phase(2 * (k * previous + band) * (2 * j + part), previous * radix, sign);
          re[j] = im[width / 2 + j] = static_cast<float>(w.real());
          re[width / 2 + j] = static_cast<float>(-w.imag());
          im[j] = static_cast<float>(w.imag());
        }
      }
    }
  }
}

std::shared_ptr<V2StockhamNode> try_mixed_dif_chain(
    int64_t length, const std::string &direction, const std::string &dtype,
    const std::string &arch, int64_t batch, const json &caps, bool packed = false, bool real_edges = false) {
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  const bool single_complex = batch == 1 && !packed && local >= 192 * 1024;
  const bool binary = is_pow2(length);
  if (dtype != "complex64" || caps.value("warp_size", 32) != 1 ||
      !caps.value("supports_matrix_unit", false) || caps.value("supports_packed_u64_io", true) ||
      (binary && !single_complex) || factorize_v2(length).size() < 4) return {};
  const auto capacity = local / complex_bytes_for(dtype);
  auto compact_axes = batch > 1 && !binary && local >= 192 * 1024
      ? short_stacked_axes(length, packed, capacity) : std::vector<int64_t>{};
  const bool compact_row = !compact_axes.empty();
  if (length <= 2 * capacity && !compact_row) return {};
  auto axes = compact_row ? std::move(compact_axes) :
              binary ? std::vector<int64_t>{} : mixed_dif_axes(length, packed && batch > 1);
  // A packed single row may have too few 64-column producer tiles.
  // Try the narrower single-row projection before falling back to vector stages.
  const bool sparse_packed = packed && batch == 1 && local >= 192 * 1024 &&
      (axes.empty() || ceil_div(axes.front() / 2 + 1, 64) * ceil_div(length / axes.front(), 64) <
                           ceil_div(cores, 4));
  // The packed real boundary hands the inner transform the same dense
  // complex rows. Include its extra buffer when fitting the batch below.
  bool batch_stacked = compact_row;
  if (!compact_row && batch > 1 && !binary && local >= 3 * 128 * 128 * static_cast<int64_t>(sizeof(float)) &&
      (axes.empty() || axes.size() > 3 || axes.front() > 128 || (packed && axes.back() <= 16) ||
       (!packed && axes.back() > 64 && axes.back() % 2 == 0))) {
    if (auto compact = stacked_dif_axes(length, packed); !compact.empty()) {
      axes = std::move(compact);
      batch_stacked = true;
    }
  }
  // A single transform can save a launch and a plane traversal by
  // replacing two short vector digits with one matrix. Share one factor
  // of two with the terminal so both products fit a single row tile.
  if (batch == 1 && !packed && axes.size() == 4 && axes.front() <= 128) {
    const auto product = axes[1] * axes[2];
    if (product % 2 == 0 && product / 2 > 16 && product / 2 <= 64 && 2 * axes.back() <= 64)
      axes = {axes.front(), product / 2, 2 * axes.back()};
  }
  auto single = (single_complex || sparse_packed) ? single_dif_axes(length, cores) : std::vector<int64_t>{};
  const bool single_stacked = !single.empty();
  if (single_stacked) axes = std::move(single);
  const bool stacked = single_stacked || batch_stacked;
  if (axes.empty()) return {};
  const auto first = axes.front();
  const bool vector_middle = axes[1] <= 16;
  const auto stride = ceil_power_of_two(first);
  const auto pitch = length / first * stride;
  // A short middle transform can project multiple adjacent sample columns
  // in one product. The two inputs share one reduction. The output places
  // the real and imaginary rows of each band next to one another so the
  // last product can read each band as a single block.
  int64_t sample_group = 0;
  if (batch_stacked && axes.size() == 3 && stride <= 64 && axes[1] > 16 && axes[1] <= 32 &&
      axes.back() > 16 && axes.back() <= 32) {
    const auto limit = std::min(axes.back(), local / (2 * axes[1] * (3 * int64_t{sizeof(float)}) * stride));
    for (auto group = limit; group > 1; --group) {
      if (axes.back() % group == 0) {
        sample_group = group;
        break;
      }
    }
  }
  // A real head represents the positive spectrum by half as many
  // complex rows. Its two endpoints are in the first sample column.
  if (real_edges && (!compact_row || !sample_group || first % 2)) return {};
  const auto standard_budget = workspace_budget(kFusedFourStepWorkspaceBytes);
  // With a single half-frequency tile, all samples for one middle
  // butterfly can be read before updating the same independent bands.
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto edge_bytes = packed ? length * elem_bytes : 0;
  const bool can_update_middle = !stacked && axes.size() == 3 && axes[1] > 16 && axes[1] / 2 + 1 <= 64;
  const auto bytes_per_batch = [&](bool in_place) {
    return (in_place ? pitch : 2 * pitch) * elem_bytes + edge_bytes;
  };
  // Compact matrix chains can reuse the padded bands across two alternating
  // planes. Fit the execution chunk to the workspace before binding them.
  const bool compact_middle = batch_stacked || (can_update_middle && batch > 1 &&
                                          axes[1] <= 32 && first + 1 == stride);
  bool in_place_middle = !compact_middle && can_update_middle &&
                         batch > standard_budget / bytes_per_batch(false);
  // An auto-scheduled matmul can spill per logical program. Allow this
  // one-plane schedule to use a bounded share of the volume pool for those
  // temporaries, while leaving room for ordered tables and other plans.
  const auto workspace_limit = [&](bool in_place) {
    return in_place || compact_middle ? 3 * kVolumeWorkspaceBytes / 4 : kFusedFourStepWorkspaceBytes;
  };
  // V2StockhamNode chunks both the row planes and the compiled scratch.
  // Only a single row needs to fit for a legal batched plan.
  if (bytes_per_batch(in_place_middle) > workspace_budget(workspace_limit(in_place_middle))) return {};

  const auto sign = direction == "inverse" ? 1 : -1;
  int64_t prefix = 1;
  std::vector<V2StockhamNode::Stage> stages;
  std::vector<float> roots;
  try {
    for (std::size_t index = 0; index < axes.size(); ++index) {
      const auto radix = axes[index];
      const auto remaining = length / (prefix * radix);
      const bool head = index == 0;
      if (head && binary) {
        // A register FFT already emits both rotated planes in sample order.
        auto axis = compile_v2_kernel(
            {{"kind", "stockham_stage"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
             {"stage_radix", radix}, {"stage_span", prefix}, {"vector_dif_layout", "power_axis"},
             {"vector_dif_plane_pitch", pitch}, {"preflight_launch", true}}, arch, V2Mode::Slice2);
        constexpr int64_t sector_words = 32 / sizeof(float);
        if (axis.block_size < sector_words || remaining % axis.block_size) return {};
        const auto grid = remaining / axis.block_size;
        if (grid > max_grid_blocks()) return {};
        roots.resize(2 * length);
        for (int64_t q = 0; q < remaining; ++q) {
          for (int64_t k = 0; k < radix; ++k) {
            const auto w = prime_phase(2 * k * q, length, sign);
            roots[q * radix + k] = static_cast<float>(w.real());
            roots[length + q * radix + k] = static_cast<float>(w.imag());
          }
        }
        append_expanded_axis_roots(roots, radix, axis.block_size, sign * 2.0 * kPi);
        stages.push_back({radix, prefix, std::move(axis), grid, 0, false, 0, 0, 0});
        prefix *= radix;
        continue;
      }
      const bool tail = remaining == 1;
      const bool vector = radix <= 16;
      const auto previous = index >= 2 || (index == 1 && vector_middle) ? axes[index - 1] : 0;
      const auto physical_prefix = prefix / first * stride;
      const auto half = radix / 2 + 1;
      const auto reduction = ceil_power_of_two(radix);
      const auto row_hint = single_stacked ? (head ? stride / 2 : reduction)
          : vector ? 1 : std::max<int64_t>(16, std::min<int64_t>(64, ceil_power_of_two(tail ? radix : half)));
      const bool compact_finish = tail && vector && is_pow2(radix) && first * 100 >= stride * 99;
      const auto pack = head || batch == 1 ? 1 : vector ? (!tail || compact_finish ? 4 : 1) : 8;
      std::optional<V2CompiledKernel> axis, aligned;
      for (const auto &[rows, wide] : {std::pair{row_hint, true}, {row_hint, false}, {row_hint / 2, false}}) {
        if (stacked && !wide) break;
        if (rows < 16 && !vector) continue;
        if (in_place_middle && index == 1 && rows < half) continue;
        if (vector && !wide) break;
        try {
          json spec{{"kind", "stockham_stage"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
               {"n1", first}, {"n2", ((head && vector_middle) || (!head && in_place_middle)) ? axes[1] : 0},
               {"stage_span", prefix}, {"stage_radix", radix},
               {"vector_dif_layout", "mixed_chain"}, {"vector_dif_plane_pitch", pitch},
               {"vector_dif_tile_hint", rows}, {"vector_dif_wide", wide},
               {"vector_dif_previous_radix", previous}, {"vector_dif_batch_group", pack},
               {"batch_hint", batch}, {"preflight_launch", true}};
          if (single_stacked) {
            spec["single_complex_fourstep"] = true;
            if (index == 1) spec["vector_dif_aligned_io"] = true;
          }
          // A sample-major tile amortizes the matrix basis over rows.
          // Grouping a double-buffered producer also reduces its scratch
          // per batch, keeping more rows in the same submission.
          if (head && batch > 1 && ((compact_middle && !packed) ||
              (vector_middle && wide && 2 * rows == stride && rows >= half)))
            spec["vector_dif_batch_group"] = 8;
          if (batch_stacked) {
            spec["vector_dif_stacked"] = true;
            if (sample_group) spec["vector_dif_sample_group"] = sample_group;
            if (real_edges && (head || tail)) spec["vector_real_boundary"] = true;
            // The smaller matrix digits can reuse their coefficient tile
            // for longer without reducing the grid below two waves.
            const auto tiles = head ? ceil_div(remaining, 64) : tail ? axes[1] :
                remaining / std::max<int64_t>(1, sample_group);
            int64_t group = !head && radix <= 64 ? 16 : 8;
            // The first projection carries the input transpose as well
            // as the phase. Expose more independent work on small grids
            // and avoid a half-empty last group on the following products.
            if (!sample_group && tiles < 2 * cores) {
              if (head) group = std::min<int64_t>(group, 4);
              if (group < batch && batch % group && 2 * (batch % group) <= group) group /= 2;
            }
            while (group > 1 && tiles * ceil_div(batch, group) < 2 * cores) group /= 2;
            spec["vector_dif_batch_group"] = group;
          } else if (compact_middle && index == 1) {
            spec["vector_dif_out_of_place_half"] = true;
            spec["vector_dif_aligned_io"] = true;
          }
          axis.emplace(compile_v2_kernel(spec, arch, V2Mode::Slice2));
          if (head && wide && length % 2 == 0 && compact_middle && !stacked) {
            spec["vector_dif_aligned_io"] = true;
            try {
              aligned.emplace(compile_v2_kernel(spec, arch, V2Mode::Slice2));
            } catch (const std::bad_alloc &) {
              throw;
            } catch (const std::exception &error) {
              if (trace_planning()) plan_event("aligned mixed DIF producer unavailable: %s", error.what());
            }
          }
          break;
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("mixed DIF tile unavailable: %s", error.what());
        }
      }
      if (!axis) return {};
      const auto rows = axis->tile_size;
      const auto lanes = axis->block_size;
      const auto tiles = ceil_div(tail ? radix : half, rows);
      auto grid = vector ? (tail ? ceil_div(prefix / first, rows)
                                      : remaining * (physical_prefix / lanes))
          : head ? tiles * ceil_div(remaining, lanes)
                 : tiles * (tail ? prefix / first : remaining) * (stride / lanes);
      if (sample_group && index == 1) grid /= sample_group;
      // The single-row producer reuses its basis over a strided sequence
      // of sample tiles. Launch one program per matrix unit at most.
      if (single_stacked && head) grid = std::min(grid, std::max<int64_t>(1, cores / 2));
      if (grid > max_grid_blocks() || (batch == 1 && grid < ceil_div(cores, 4))) return {};
      auto workspace = static_cast<int64_t>(axis->kernel->device_workspace_per_program());
      if (aligned) workspace = std::max(workspace, static_cast<int64_t>(aligned->kernel->device_workspace_per_program()));
      const auto workspace_fits = [&](bool in_place) {
        constexpr int64_t alignment = 512;
        const auto available = workspace_budget(workspace_limit(in_place)) - bytes_per_batch(in_place);
        return available >= 0 &&
            (!workspace || (available >= alignment && workspace <= (available - alignment) / grid));
      };
      // The producer uses the same output bands in either schedule. Its
      // compiled spill size can now decide whether to reuse the plane.
      if (head && can_update_middle && !compact_middle && !in_place_middle && !workspace_fits(false))
        in_place_middle = true;
      if (!workspace_fits(in_place_middle)) {
        if (trace_planning())
          plan_event("mixed DIF radix=%lld exceeds one-row workspace (%lld programs, %lld bytes each)",
                     static_cast<long long>(radix), static_cast<long long>(grid),
                     static_cast<long long>(workspace));
        return {};
      }
      const auto offset = roots.size();
      if (batch_stacked && head && stride <= 64) {
        const auto matrix_words = 4 * stride * stride;
        roots.resize(offset + matrix_words + 2 * pitch);
        for (int64_t k = 0; k < radix; ++k) {
          for (int64_t d = 0; d < radix; ++d) {
            auto *re = roots.data() + offset + d * 2 * stride + k;
            auto *im = re + 2 * stride * stride;
            const auto w = prime_phase(2 * k * d, radix, sign);
            re[0] = im[stride] = static_cast<float>(w.real());
            re[stride] = static_cast<float>(w.imag());
            im[0] = static_cast<float>(-w.imag());
          }
          for (int64_t j = 0; j < remaining; ++j) {
            const auto w = prime_phase(2 * k * j, length, sign);
            const auto at = offset + matrix_words + j * stride + k;
            roots[at] = static_cast<float>(w.real());
            roots[at + pitch] = static_cast<float>(w.imag());
          }
        }
      } else if (sample_group && !head) {
        // Interleave the rows for the next product. At the terminal, the
        // matrix includes each band's phase and emits two planar halves.
        const auto banks = tail ? previous : 1;
        const auto height = tail ? rows : radix;
        const auto width = 2 * radix;
        roots.resize(offset + banks * 2 * height * width);
        for (int64_t band = 0; band < banks; ++band) {
          auto *matrix = roots.data() + offset + band * 2 * height * width;
          for (int64_t k = 0; k < radix; ++k) {
            auto *re = matrix + (tail ? k : 2 * k) * width;
            auto *im = re + (tail ? height : 1) * width;
            for (int64_t d = 0; d < radix; ++d) {
              const auto w = prime_phase(2 * (k * banks + band) * d, banks * radix, sign);
              re[d] = im[radix + d] = static_cast<float>(w.real());
              re[radix + d] = static_cast<float>(-w.imag());
              im[d] = static_cast<float>(w.imag());
            }
          }
        }
      } else if (batch_stacked && index == 1) {
        // Two contiguous row planes, each with a real and an imaginary
        // coefficient block. Fold the sign into the second input block.
        roots.resize(offset + 4 * reduction * reduction);
        for (int64_t k = 0; k < radix; ++k) {
          auto *re = roots.data() + offset + k * 2 * reduction;
          auto *im = re + radix * 2 * reduction;
          for (int64_t d = 0; d < radix; ++d) {
            const auto w = prime_phase(2 * k * d, radix, sign);
            re[d] = im[reduction + d] = static_cast<float>(w.real());
            re[reduction + d] = static_cast<float>(-w.imag());
            im[d] = static_cast<float>(w.imag());
          }
        }
      } else if (batch_stacked && tail && radix > 32 && radix % 2 == 0) {
        append_split_terminal_roots(roots, radix, previous, sign);
      } else if (vector) {
        roots.resize(offset + (previous ? 2 * pitch : 1));
        if (previous && prefix == first) {
          for (int64_t j = 0; j < radix * remaining; ++j) {
            for (int64_t k = 0; k < first; ++k) {
              const auto w = prime_phase(2 * k * j, length, sign);
              roots[offset + j * stride + k] = static_cast<float>(w.real());
              roots[offset + pitch + j * stride + k] = static_cast<float>(w.imag());
            }
          }
        } else if (previous) {
          for (int64_t k = 0; k < prefix / first; ++k) {
            const auto previous_digit = k / (prefix / (first * previous));
            for (int64_t j = 0; j < radix * remaining; ++j) {
              const auto w = prime_phase(2 * previous_digit * j, previous * radix * remaining, sign);
              const auto base = offset + j * physical_prefix + k * stride;
              std::fill_n(roots.begin() + base, first, static_cast<float>(w.real()));
              std::fill_n(roots.begin() + base + pitch, first, static_cast<float>(w.imag()));
            }
          }
        }
      } else if (single_stacked && !head) {
        // The head writes two planes. The middle dot packs a real
        // and imaginary band together per sample, so the last dot
        // alternates real and imaginary columns in its reduction.
        const auto words = 4 * reduction * reduction;
        const auto banks = tail ? previous : 1;
        roots.resize(offset + banks * words);
        for (int64_t band = 0; band < banks; ++band) {
          for (int64_t k = 0; k < radix; ++k) {
            auto *basis = roots.data() + offset + band * words + k * 2 * reduction;
            for (int64_t d = 0; d < radix; ++d) {
              const auto w = prime_phase(2 * (k * banks + band) * d, banks * radix, sign);
              const auto col = tail ? 2 * d : d;
              const auto shift = tail ? 1 : radix;
              const auto imag = (tail ? reduction : radix) * 2 * reduction;
              basis[col] = basis[imag + col + shift] = static_cast<float>(w.real());
              basis[col + shift] = static_cast<float>(-w.imag());
              basis[imag + col] = static_cast<float>(w.imag());
            }
          }
        }
      } else {
        const auto matrix_words = tiles * (tail ? 4 * previous : 2) * rows * reduction;
        roots.resize(offset + matrix_words + (head && !vector_middle ? 2 * pitch : 0));
        const auto frequencies = tail ? radix : tiles == 1 ? std::min(rows, radix) : half;
        for (int64_t band = 0; band < (tail ? previous : 1); ++band) {
          for (int64_t k = 0; k < frequencies; ++k) {
            const auto tile = k / rows;
            auto *basis = roots.data() + offset +
                (band * tiles + tile) * (tail ? 4 : 2) * rows * reduction +
                (k % rows) * (tail ? 2 : 1) * reduction;
            for (int64_t d = 0; d < radix; ++d) {
              if (tail) {
                const auto w = prime_phase(2 * (k * previous + band) * d, previous * radix, sign);
                basis[d] = static_cast<float>(w.real());
                basis[d + reduction] = static_cast<float>(-w.imag());
                basis[d + 2 * rows * reduction] = static_cast<float>(w.imag());
                basis[d + (2 * rows + 1) * reduction] = static_cast<float>(w.real());
              } else {
                const auto w = prime_phase(2 * k * d, radix, sign);
                basis[d] = static_cast<float>(w.real());
                basis[d + rows * reduction] = static_cast<float>(w.imag());
              }
            }
          }
        }
        if (head && !vector_middle) {
          for (int64_t j = 0; j < remaining; ++j) {
            for (int64_t k = 0; k < radix; ++k) {
              const auto w = prime_phase(2 * k * j, length, sign);
              // Leave the reflected band in projection order. Its DC
              // column is padding and never contributes to the output.
              const auto col = single_stacked && radix + 1 == stride && k >= rows
                  ? rows + (radix - k) : k;
              const auto at = offset + matrix_words + j * stride + col;
              roots[at] = static_cast<float>(w.real());
              roots[at + pitch] = static_cast<float>(w.imag());
            }
          }
        }
      }
      stages.push_back({radix, prefix, std::move(*axis), grid, 0, false, 0, 0,
                        offset * sizeof(float), tail && !real_edges, in_place_middle && index == 1, std::move(aligned)});
      roots.resize(ceil_div(roots.size(), std::size_t{8}) * 8);
      prefix *= radix;
    }
    adaptor::Stream init;
    auto table = upload_table(roots, &init);
    return std::make_shared<V2StockhamNode>(length, dtype, std::move(stages), std::move(table), pitch, true, true, workspace_limit(in_place_middle));
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("mixed DIF chain unavailable: %s", error.what());
    return {};
  }
}

std::shared_ptr<V2StockhamNode> try_matrix_dif_chain(
    int64_t length, const std::string &direction, const std::string &dtype,
    const std::string &arch, int64_t batch, const json &caps, bool packed = false) {
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  constexpr int64_t sector = 32 / sizeof(float);
  const auto resident_limit = (batch == 1 ? 16 * local : packed ? local / 3 : local / 2) /
                              complex_bytes_for(dtype);
  if (dtype != "complex64" || caps.value("warp_size", 32) != 1 ||
      !caps.value("supports_matrix_unit", false) || caps.value("supports_packed_u64_io", true) ||
      length <= resident_limit ||
      is_pow2(length) || length % (sector / 2) || factorize_v2(length).size() < 4) return {};

  int64_t first = 0, middle = 0;
  int64_t cost = std::numeric_limits<int64_t>::max();
  for (auto a = 2 * sector; a <= 256; a += sector / 2) {
    if (length % a) continue;
    for (int64_t b = 2; b <= 128; ++b) {
      const auto c = length / a / b;
      if (length / a % b || c < 2 || c > 128) continue;
      const auto align = [](int64_t n, int64_t width) { return ceil_div(n, width) * width; };
      const auto head = ceil_power_of_two(a) * align(a, 32) * align(length / a, 64);
      const auto body = ceil_power_of_two(b) * align(b, 32) * align(a, 64) * c;
      const auto tail = ceil_power_of_two(c) * align(c, 32) * align(a, 64) * b;
      if (head + body + tail < cost) {
        cost = head + body + tail;
        first = a;
        middle = b;
      }
    }
  }
  if (!first) return {};
  const auto last = length / (first * middle);
  // A producer tile can write a full vector strip even when the last
  // frequency tile has fewer live values. Keep that strip within its row.
  const auto first_pitch = batch > 1 ? ceil_power_of_two(first) : ceil_div(first, sector) * sector;
  const auto pitch = length / first * first_pitch;
  const auto budget = workspace_budget(kFusedFourStepWorkspaceBytes);
  const auto scratch_bytes = 2 * pitch * complex_bytes_for(dtype);
  if (scratch_bytes > budget) return {};

  const auto sign = direction == "inverse" ? 1 : -1;
  int64_t prefix = 1;
  const auto pack = std::bit_floor(static_cast<uint64_t>(std::clamp<int64_t>(batch / 4, 1, 16)));
  std::vector<V2StockhamNode::Stage> stages;
  std::vector<float> roots;
  try {
    for (const auto radix : {first, middle, last}) {
      const auto remaining = length / (prefix * radix);
      const bool head = prefix == 1;
      const bool tail = remaining == 1;
      std::optional<V2CompiledKernel> axis;
      for (const auto &[tile, wide] : {std::pair{64, true}, {64, false}, {32, false}, {16, false}}) {
        if (tile == 64 && (!head || batch == 1 || radix <= 32)) continue;
        if (wide && radix <= tile) continue;
        try {
          axis.emplace(compile_v2_kernel(
              {{"kind", "stockham_stage"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
               {"n1", first}, {"n2", middle}, {"stage_span", prefix}, {"stage_radix", radix},
               {"vector_dif_layout", "matrix_chain"}, {"vector_dif_plane_pitch", pitch},
               {"vector_dif_tile_hint", tile}, {"batch_hint", batch},
               {"vector_dif_wide", wide},
               {"vector_dif_batch_group", pack},
               {"preflight_launch", true}}, arch, V2Mode::Slice2));
          break;
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("padded matrix DIF tile unavailable: %s", error.what());
        }
      }
      if (!axis) return {};
      const auto rows = axis->tile_size;
      const auto tiles = ceil_div(radix, rows);
      const auto groups = head ? 1 : tail ? middle : remaining;
      const auto grid = groups * tiles * ceil_div(head ? remaining : first, axis->block_size);
      if (grid > max_grid_blocks() || grid * batch < cores) return {};
      if (batch > 1) {
        constexpr int64_t workspace_alignment = 512;
        const auto bytes_per_block = static_cast<int64_t>(axis->kernel->device_workspace_per_program());
        if (bytes_per_block && bytes_per_block > (budget - scratch_bytes - workspace_alignment) / grid)
          return {};
      }
      const auto reduction = ceil_power_of_two(radix);
      const auto offset = roots.size();
      const auto matrix_words = (tail ? middle : 1) * tiles * 4 * rows * reduction;
      const auto phase_pitch = head && batch > 1 ? ceil_div(remaining, sector) * sector : remaining;
      const auto phase_words = phase_pitch * radix;
      roots.resize(offset + matrix_words + (head ? 2 * phase_words : 0));
      for (int64_t band = 0; band < (tail ? middle : 1); ++band) {
        for (int64_t k = 0; k < radix; ++k) {
          auto *basis = roots.data() + offset +
              ((band * tiles + k / rows) * 2 * rows + k % rows) * 2 * reduction;
          for (int64_t d = 0; d < radix; ++d) {
            const auto w = tail ? prime_phase(2 * (k * middle + band) * d, middle * radix, sign)
                                : prime_phase(2 * k * d, radix, sign);
            basis[d] = static_cast<float>(w.real());
            basis[d + reduction] = static_cast<float>(-w.imag());
            basis[d + 2 * rows * reduction] = static_cast<float>(w.imag());
            basis[d + (2 * rows + 1) * reduction] = static_cast<float>(w.real());
          }
        }
      }
      if (head) {
        auto *phase = roots.data() + offset + matrix_words;
        for (int64_t k = 0; k < radix; ++k) {
          for (int64_t j = 0; j < remaining; ++j) {
            const auto w = prime_phase(2 * k * j, length, sign);
            phase[k * phase_pitch + j] = static_cast<float>(w.real());
            phase[k * phase_pitch + j + phase_words] = static_cast<float>(w.imag());
          }
        }
      }
      stages.push_back({radix, prefix, std::move(*axis), grid, 0, false, 0, 0,
                        offset * sizeof(float), tail});
      roots.resize(ceil_div(roots.size(), static_cast<std::size_t>(sector)) * sector);
      prefix *= radix;
    }
    adaptor::Stream init;
    auto table = upload_table(roots, &init);
    return std::make_shared<V2StockhamNode>(length, dtype, std::move(stages), std::move(table), pitch, true, true);
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("padded matrix DIF unavailable: %s", error.what());
    return {};
  }
}

std::shared_ptr<V2StockhamNode> try_vector_matrix_axes(
    int64_t length, const std::string &direction, const std::string &dtype,
    const std::string &device_arch, int64_t batch, const json &caps, bool dense_complex) {
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  const auto bytes = complex_bytes_for(dtype);
  constexpr int64_t sector_words = 32 / sizeof(float);
  constexpr int64_t max_matrix = 128;
  const auto tile = local / (6 * bytes);
  const bool binary = is_pow2(length);
  if (!caps.value("supports_matrix_unit", false) || tile < 2 * sector_words * sector_words ||
      (binary && length <= (batch == 1 ? 4 : 1) * local / bytes) ||
      length <= local / (3 * bytes)) return {};

  // One producer can transform at most tile / sector_words rows while
  // retaining a full transfer sector. An even suffix can use two half
  // projections without a separate middle digit or a phase bank per band.
  int64_t first, middle;
  const auto max_digit = tile / sector_words;
  // A mixed terminal digit can span two binary producers if its
  // two half matrices contain a whole number of transfer sectors.
  const bool split_mixed = !binary && length > max_matrix * max_digit;
  const bool short_chain = length <= max_matrix * max_digit && !split_mixed;
  if (short_chain) {
    first = 2 * sector_words;
    while (length / first > max_matrix) first *= 2;
    if (first > max_digit || length % (first * sector_words)) return {};
    // A one-sector binary producer is bandwidth limited. Move a radix-4
    // digit into a wide middle pass and fold its phase into the last dot.
    middle = binary && first > max_digit / 2 ? 4 : 1;
    first /= middle;
  } else if (split_mixed) {
    const auto bits = std::bit_width(static_cast<uint64_t>(ceil_div(length, max_matrix) - 1));
    first = int64_t{1} << (bits / 2);
    middle = int64_t{1} << ((bits + 1) / 2);
    if (first < 2 * sector_words || middle > max_digit ||
        length % (first * middle * 2 * sector_words)) return {};
  } else {
    const auto bits = std::bit_width(static_cast<uint64_t>(length)) - 1;
    const auto prefix_bits = std::max(bits - (std::bit_width(uint64_t{max_matrix}) - 1), 2 * bits / 3);
    first = int64_t{1} << (prefix_bits / 2);
    middle = int64_t{1} << ((prefix_bits + 1) / 2);
  }
  // Keep the middle producer short while spreading an aligned
  // first digit over one or two complete suffix column blocks.
  // Each transfer must retain at least two sectors of the middle digit.
  // A single long row can already occupy every core with full tiles.
  // Move a binary digit into the first pass in that case as well so
  // that the retained bands can feed a shorter middle reduction.
  const bool full_row = dense_complex && length / tile >= cores;
  if (split_mixed && (batch > 1 || full_row)) {
    while (first < max_matrix && middle > 2 * sector_words) {
      first *= 2;
      middle /= 2;
    }
  } else if (split_mixed && first < 8 * sector_words && middle == first &&
             length / (first * middle) % (4 * sector_words)) {
    first *= 2;
    middle /= 2;
  }
  // A narrow binary bridge can keep its existing band order. Widen
  // this pass if the first digit is larger than a complete column block.
  const bool bridge = binary && short_chain && middle > 1 && batch > 1 && dense_complex;
  if (bridge && first > 8 * sector_words) {
    first /= 2;
    middle *= 2;
  }
  const auto last = length / (first * middle);
  if (last < 32 || last > max_matrix || middle > max_digit) return {};
  const bool direct = middle == 1;
  // The first transpose pads each middle-digit band. Both subsequent
  // passes keep this gap even when the middle digit is twice as wide.
  const auto padding = (batch > 1 || (dense_complex && middle > first)) &&
      (first == middle || middle == 2 * first) && last == 2 * first && first >= 8 * sector_words &&
      local >= 3 * last * last * static_cast<int64_t>(sizeof(float)) ? first : 0;
  const auto pitch = length + first * sector_words + last * padding;
  // Retain the ordering of the first digit to let the suffix read
  // adjacent rows of an even matrix without the wide prefix stride.
  const bool keep_bands = split_mixed || bridge;
  if (pitch > workspace_budget() / (2 * bytes)) return {};

  const auto sign = direction == "inverse" ? 1 : -1;
  const auto group = [&](int64_t tiles, int64_t maximum = 8) {
    return std::clamp(batch / ceil_div(2 * cores, std::max(int64_t{1}, tiles)), int64_t{1}, maximum);
  };
  std::vector<V2StockhamNode::Stage> stages;
  std::vector<float> roots;
  int64_t prefix = 1;
  try {
    for (const auto radix : {first, middle}) {
      if (radix == 1) break;
      const auto offset = roots.size();
      const bool head = prefix == 1;
      const auto group_limit = split_mixed ? std::clamp(tile / (first * sector_words), int64_t{1}, int64_t{8})
                                           : int64_t{16};
      const auto pack = head && !bridge ? group(ceil_div(length, tile), group_limit) : 1;
      json axis_spec =
          {{"kind", "stockham_stage"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
           {"stage_radix", radix}, {"stage_span", prefix}, {"vector_dif_layout", "power_axis"},
           {"vector_dif_plane_pitch", pitch}, {"vector_dif_batch_group", pack},
           {"vector_dif_row_padding", padding}, {"preflight_launch", true}};
      if (keep_bands && !head) axis_spec["vector_dif_keep_bands"] = true;
      auto axis = compile_v2_kernel(axis_spec, device_arch, V2Mode::Slice2);
      const auto grid = length / (radix * axis.block_size);
      if (grid > max_grid_blocks() || axis.block_size < sector_words || length % (radix * axis.block_size)) return {};
      if (head) {
        const auto order = length / prefix;
        roots.resize(offset + 2 * order);
        for (int64_t q = 0; q < order / radix; ++q) {
          for (int64_t k = 0; k < radix; ++k) {
            const auto w = prime_phase(2 * k * q, order, sign);
            roots[offset + q * radix + k] = static_cast<float>(w.real());
            roots[offset + order + q * radix + k] = static_cast<float>(w.imag());
          }
        }
      }
      append_expanded_axis_roots(roots, radix, axis.block_size, sign * 2.0 * kPi);
      stages.push_back({radix, prefix, std::move(axis), grid, 0, false, 0, 0,
                        offset * sizeof(float)});
      roots.resize(ceil_div(roots.size(), static_cast<std::size_t>(sector_words)) * sector_words);
      prefix *= radix;
    }
    std::optional<V2CompiledKernel> terminal;
    // A two-axis suffix tiles independent columns. Budget
    // one wave of matrix units across the column blocks.
    const auto pack = direct ? group(first / 32) : short_chain ? 1 :
        group(middle, split_mixed ? 4 : 8);
    for (auto tile = ceil_power_of_two(last); tile >= 32; tile /= 2) {
      if ((short_chain || split_mixed) && tile < last) break;
      try {
        json suffix_spec =
            {{"kind", "stockham_stage"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
             {"stage_radix", last}, {"stage_span", prefix}, {"vector_dif_layout", "matrix_suffix"},
             {"vector_dif_plane_pitch", pitch}, {"vector_dif_batch_group", pack},
             {"vector_dif_row_padding", padding}, {"vector_dif_wide", (short_chain && !direct) || split_mixed},
             {"vector_dif_previous_radix", middle}, {"vector_dif_tile_hint", tile},
             {"preflight_launch", true}};
        if (keep_bands) suffix_spec["vector_dif_keep_bands"] = true;
        terminal.emplace(compile_v2_kernel(suffix_spec, device_arch, V2Mode::Slice2));
        break;
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("matrix DIF tile %ld unavailable: %s", long(tile), error.what());
      }
    }
    if (!terminal) return {};
    const auto rows = terminal->tile_size;
    const auto tiles = ceil_div(last, rows);
    const auto grid = prefix / terminal->block_size * tiles;
    if (grid > max_grid_blocks()) return {};
    const auto offset = roots.size();
    if (short_chain || split_mixed || (padding && rows == last)) {
      append_split_terminal_roots(roots, last, middle, sign);
    } else {
      roots.resize(offset + middle * tiles * 4 * rows * last);
      for (int64_t digit = 0; digit < middle; ++digit) {
        for (int64_t k = 0; k < last; ++k) {
          auto *basis = roots.data() + offset + ((digit * tiles + k / rows) * 2 * rows + k % rows) * 2 * last;
          for (int64_t j = 0; j < last; ++j) {
            const auto w = prime_phase(2 * (k * middle + digit) * j, middle * last, sign);
            basis[j] = static_cast<float>(w.real());
            basis[last + j] = static_cast<float>(-w.imag());
            basis[2 * rows * last + j] = static_cast<float>(w.imag());
            basis[(2 * rows + 1) * last + j] = static_cast<float>(w.real());
          }
        }
      }
    }
    stages.push_back({last, prefix, std::move(*terminal), grid, 0, false, 0, 0, offset * sizeof(float)});
    std::optional<adaptor::Stream> init;
    if (adaptor::supports_ordered_memory()) init.emplace();
    auto table = upload_table(roots, init ? &*init : nullptr);
    return std::make_shared<V2StockhamNode>(length, dtype, std::move(stages), std::move(table), pitch, true);
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("padded power vector DIF unavailable: %s", error.what());
    return {};
  }
}

std::shared_ptr<V2StockhamNode> try_vector_power_axes(
    int64_t length, const std::string &direction, const std::string &dtype,
    const std::string &device_arch, int max_axis_bits = 5) {
  // Distribute the binary digits across local FFTs rather than leaving a
  // short final pass. A radix-4 butterfly pair plus one binary stage fits
  // each axis and leaves the other dimension available for adjacent lanes.
  const auto sign = direction == "inverse" ? 1 : -1;
  const int bits = std::bit_width(static_cast<uint64_t>(length)) - 1;
  const int passes = (bits + max_axis_bits - 1) / max_axis_bits;
  if (passes < 2 || bits / passes < 2) return {};
  std::vector<V2StockhamNode::Stage> stages;
  std::vector<float> roots;
  int64_t prefix = 1, previous_prefix = 1;
  try {
    for (int pass = 0; pass < passes; ++pass) {
      const int64_t radix = int64_t{1} << (bits / passes + (pass < bits % passes));
      auto axis = compile_v2_kernel(
          {{"kind", "stockham_stage"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
           {"stage_radix", radix}, {"stage_span", prefix}, {"vector_dif_layout", "power_axis"},
           {"preflight_launch", true}}, device_arch, V2Mode::Slice2);
      const auto grid = length / (radix * axis.block_size);
      if (grid > max_grid_blocks() || axis.block_size * sizeof(float) < 32) return {};
      constexpr std::size_t sector_words = 32 / sizeof(float);
      roots.resize(ceil_div(roots.size(), sector_words) * sector_words);
      const auto offset = roots.size();
      if (prefix > 1) {
        roots.resize(offset + 2 * length);
        for (int64_t q = 0; q < length / prefix; ++q) {
          for (int64_t digit = 0; digit < prefix / previous_prefix; ++digit) {
            const auto root = prime_phase(2 * q * digit, length / previous_prefix, sign);
            for (int64_t j = digit * previous_prefix; j < (digit + 1) * previous_prefix; ++j) {
              const auto index = offset + q * prefix + j;
              roots[index] = static_cast<float>(root.real());
              roots[index + length] = static_cast<float>(root.imag());
            }
          }
        }
      }
      for (auto span = radix; span >= 8; span /= 4) {
        for (int64_t digit = 1; digit < 4; ++digit) {
          for (bool imag : {false, true}) {
            for (int64_t q = 0; q < span / 4; ++q) {
              const auto root = prime_phase(2 * q * digit, span, sign);
              roots.push_back(static_cast<float>(imag ? root.imag() : root.real()));
            }
          }
        }
      }
      stages.push_back({radix, prefix, std::move(axis), grid, 0, false, 0, 0,
                        offset * sizeof(float)});
      previous_prefix = prefix;
      prefix *= radix;
    }
    std::optional<adaptor::Stream> init;
    if (adaptor::supports_ordered_memory()) init.emplace();
    auto table = upload_table(roots, init ? &*init : nullptr);
    return std::make_shared<V2StockhamNode>(length, dtype, std::move(stages), std::move(table));
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("power vector DIF unavailable: %s", error.what());
    return {};
  }
}

std::shared_ptr<CompiledRawNode> try_packed_vector_dif(
    const FlagFFTPlanDesc &desc, bool inverse, const std::string &dtype) {
  const auto n = desc.n[0];
  const auto half = n / 2;
  const auto elem_bytes = complex_bytes_for(dtype);
  constexpr int64_t sector_bytes = 32;
  if (n % 2 != 0 || half % (sector_bytes / elem_bytes) != 0 ||
      desc.idist != (inverse ? half + 1 : n) || desc.odist != (inverse ? n : half + 1)) return {};
  const std::string direction = inverse ? "inverse" : "forward";
  const auto caps = json::parse(adaptor::device_capabilities_json());
  if (dtype != "complex64" || caps.value("warp_size", int64_t{32}) != 1 ||
      caps.value("supports_packed_u64_io", true)) return {};
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  if (desc.batch > 1 && !is_pow2(n) && n > local / elem_bytes && n <= 2 * (local / elem_bytes)) {
    if (auto chain = try_mixed_dif_chain(n, direction, dtype, desc.device_arch, desc.batch, caps, false, true)) {
      chain->set_real_edges(inverse ? FourStepIO::RealInverse : FourStepIO::RealForward,
          [desc, inverse, dtype] { return compile_large_real_fourstep(desc, inverse, dtype, false); });
      return chain;
    }
  }
  const bool resident_axes = is_pow2(half) && half > local / (12 * elem_bytes) &&
                             half <= local / (2 * elem_bytes);
  std::shared_ptr<CompiledRawNode> fft;
  int64_t fft_limit = 0;
  int64_t scratch = 0;
  if (resident_axes) {
    const auto bits = std::bit_width(static_cast<uint64_t>(half)) - 1;
    const auto rows = int64_t{1} << ((bits + 1) / 2);
    try {
      auto axes = compile_fused_four_step({rows, half / rows, 0, 0}, direction, dtype, desc.device_arch,
                                          desc.batch, FourStepIO::Complex, false, nullptr, nullptr, false, true,
                                          false, false, desc.batch == 1, desc.batch > 1);
      scratch = axes->scratch_per_line();
      fft_limit = axes->line_limit();
      fft = std::move(axes);
    } catch (const std::runtime_error &error) {
      if (trace_planning()) plan_event("structured packed FFT unavailable: %s", error.what());
    }
  }
  if (inverse && is_pow2(half) && !fft && half <= local / (2 * elem_bytes)) return {};
  if (!fft) {
    auto dif = try_vector_matrix_axes(half, direction, dtype, desc.device_arch, desc.batch, caps, false);
    if (!dif && !is_pow2(half))
      dif = try_mixed_dif_chain(half, direction, dtype, desc.device_arch, desc.batch, caps, true);
    if (!dif && !is_pow2(half) && desc.batch > 1)
      dif = try_matrix_dif_chain(half, direction, dtype, desc.device_arch, desc.batch, caps, true);
    if (!dif && is_pow2(half) && half > local / (2 * elem_bytes))
      dif = try_vector_power_axes(half, direction, dtype, desc.device_arch);
    // Packed spectra on long mixed axes feed the same contiguous rows as
    // complex batches. Use their occupancy when choosing resident stages.
    const auto axis_batch = !is_pow2(half) && half > local / elem_bytes ? desc.batch : int64_t{1};
    if (!dif) dif = try_vector_dif(half, direction, dtype, desc.device_arch, V2Mode::Slice2,
                                   nullptr, false, 0, false, true, axis_batch, false, true);
    if (!dif) return {};
    scratch = dif->scratch_plane_count() * dif->scratch_length() * elem_bytes;
    fft_limit = dif->outer_limit(1);
    fft = std::move(dif);
  }
  try {
    auto edge = compile_v2_kernel(
        {{"kind", inverse ? "packed_c2r_preprocess" : "packed_r2c_postprocess"}, {"length", n},
         {"direction", direction}, {"dtype", dtype}, {"batch_hint", desc.batch},
         {"packed_vector_dif_boundary", true}, {"vector_real_boundary", true}, {"preflight_launch", true}},
        desc.device_arch, V2Mode::Slice2);
    if (!edge.vector_io) return {};
    // The batched inverse reconstructs both partners in one program,
    // even when workspace limits reduce the last chunk to a single row.
    const auto edge_extent = inverse && desc.batch == 1 ? half : half / 2;
    const auto edge_blocks = ceil_div(edge_extent, edge.block_size);
    const auto bytes = half * elem_bytes + scratch;
    const auto chunk = std::min({desc.batch, fft_limit, workspace_budget(kFusedFourStepWorkspaceBytes) / bytes,
                                 max_grid_blocks() / edge_blocks, kV2MaxGridYZ});
    if (chunk < 1) return {};
    auto fallback = [desc, inverse, dtype] { return compile_large_real_fourstep(desc, inverse, dtype, false); };
    auto roots = [&] {
      // Match V2PackedVectorDIF's ordered retirement even on a cache miss.
      std::optional<adaptor::Stream> init;
      if (adaptor::supports_ordered_memory()) init.emplace();
      auto *stream = init ? &*init : nullptr;
      if (!edge.vector_expanded_roots) return build_root_table(n, direction, dtype, half, stream);
      // Store signed cross terms and diagonal terms in separate vectors.
      // Round up the last window so both phase loads are contiguous.
      const auto extent = edge_blocks * edge.block_size;
      std::vector<float> phase(4 * extent);
      for (int64_t k = 0; k < extent; ++k) {
        const double theta = 2.0 * kPi * k / n;
        phase[2 * k] = static_cast<float>((inverse ? -1.0 : 1.0) * std::cos(theta));
        phase[2 * k + 1] = -phase[2 * k];
        phase[2 * extent + 2 * k] = phase[2 * extent + 2 * k + 1] = static_cast<float>(-std::sin(theta));
      }
      return upload_table(phase, stream);
    }();
    const bool allow_fixed_submission = !inverse && is_pow2(half) && desc.batch == 1 &&
                                        half > local / (2 * elem_bytes);
    return std::make_shared<V2PackedVectorDIF>(half, chunk, inverse, std::move(edge), std::move(roots),
                                              std::move(fft), std::move(fallback), allow_fixed_submission,
                                              std::min(64 * local, workspace_budget(kFusedFourStepWorkspaceBytes)),
                                              edge_blocks);
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("packed vector DIF unavailable: %s", error.what());
    return {};
  }
}

template <typename Axis>
std::shared_ptr<V2FourStepNode<Axis>> assemble_four_step(
    int64_t length, int64_t n1, int64_t n2, const std::string &direction,
    const std::string &dtype, const std::string &device_arch, int64_t batch_hint, V2Mode mode,
    std::shared_ptr<Axis> row_fft, std::shared_ptr<Axis> col_fft, bool real_boundary = false) {
  json tw_spec = {
      {"kind", "four_step_twiddle_transpose"},
      {"length", length},
      {"direction", direction},
      {"dtype", dtype},
      {"n1", n2},
      {"n2", n1},
      {"apply_twiddle", true},
      {"batch_hint", batch_hint},
  };
  json tr_spec = {
      {"kind", "transpose2d"},
      {"length", length},
      {"direction", direction},
      {"dtype", dtype},
      {"n1", n1},
      {"n2", n2},
      {"apply_twiddle", false},
      {"batch_hint", batch_hint},
  };
  if constexpr (std::is_same_v<Axis, V2StockhamNode>) {
    tw_spec["preflight_launch"] = true;
    tr_spec["preflight_launch"] = true;
  }
  auto tw_t = compile_v2_kernel(tw_spec, device_arch, mode);
  auto tr = compile_v2_kernel(tr_spec, device_arch, mode);
  return std::make_shared<V2FourStepNode<Axis>>(n1, n2, dtype, std::move(row_fft), std::move(col_fft),
                                               std::move(tw_t), std::move(tr), real_boundary);
}

// Split only a top-level transform that could not use fused axes. A recursive
// leaf choice here would bypass the resource checks that rejected the split.
std::shared_ptr<V2FourStepNode<V2StockhamNode>> try_staged_four_step(
    int64_t length, const std::string &direction, const std::string &dtype,
    const std::string &device_arch, int64_t batch, V2Mode mode, bool real_boundary) {
  if (length <= kMaxPower2LeafLength) return {};
  const auto [rows, cols] = choose_balanced_four_step_split(length);
  if (!rows || !cols) return {};
  // A single complete transform must fit before committing to either axis.
  if (length > workspace_budget() / ((real_boundary ? 3 : 2) * complex_bytes_for(dtype))) {
    throw std::runtime_error("staged FourStep exceeds workspace budget");
  }
  try {
    auto row = compile_stockham_1d(rows, direction, dtype, device_arch, mode, true);
    auto col = compile_stockham_1d(cols, direction, dtype, device_arch, mode, true);
    return assemble_four_step(length, rows, cols, direction, dtype, device_arch, batch, mode,
                              std::move(row), std::move(col), real_boundary);
  } catch (const std::runtime_error &error) {
    std::fprintf(stderr, "[flagfft-v2] staged FourStep unavailable: %s\n", error.what());
    return {};
  }
}

std::optional<std::pair<V2CompiledKernel, ConstantTable>> compile_matrix_dft(
    int64_t n, const std::string &direction,
    const std::string &dtype, const std::string &arch, int64_t batch, FourStepIO io,
    adaptor::Stream *init = nullptr, bool wide_rows = false,
    const AxisPitch *transposed_input = nullptr, bool binary_real_plane = false,
    const AxisEndpoints *mapped = nullptr, bool dense_line = false) {
  // The contiguous kernel strips the reduction into at most eight 256-word
  // tiles. Mapped axes retain their original permutation and scratch limits.
  if (dtype != "complex64" || n > (dense_line ? 1024 : 512)) return {};
  if (!dense_line && ((is_pow2(n) && !binary_real_plane) ||
      (io == FourStepIO::Complex && batch < 16 && !is_prime_length(n)))) return {};
  const auto caps = json::parse(adaptor::device_capabilities_json());
  if (caps.value("warp_size", int64_t{32}) != 1 || !caps.value("supports_matrix_unit", false) ||
      caps.value("supports_packed_u64_io", true)) return {};
  const bool forward_real = io == FourStepIO::RealForward;
  const bool inverse_real = io == FourStepIO::RealInverse;
  const auto half = n / 2 + 1;
  const auto inputs = inverse_real ? half : n;
  const auto outputs = forward_real ? half : n;
  const auto in_words = forward_real ? 1 : 2;
  const auto out_words = inverse_real ? 1 : 2;
  const auto columns = ceil_power_of_two(outputs * out_words);
  const auto reduction = ceil_power_of_two(inputs * in_words);
  const char *boundary = inverse_real ? "packed_c2r" : forward_real ? "packed_r2c_direct" : "none";
  try {
    json spec{{"kind", "direct_dft"}, {"length", n}, {"direction", direction}, {"dtype", dtype},
              {"real_boundary", boundary}, {"batch_hint", batch}, {"matrix_dft", true},
              {"preflight_launch", true}};
    if (dense_line) spec["matrix_dft_line"] = true;
    if (transposed_input) spec["input_axis"] = axis_spec(*transposed_input);
    if (mapped) {
      spec["input_axis"] = axis_spec(mapped->input);
      spec["output_axis"] = axis_spec(mapped->output);
    }
    auto kernel = [&] {
      if (wide_rows) {
        try {
          auto tiled = spec;
          tiled["matrix_dft_wide_rows"] = true;
          return compile_v2_kernel(tiled, arch, V2Mode::Slice2);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("wide short matrix tile unavailable: %s", error.what());
        }
      }
      return compile_v2_kernel(spec, arch, V2Mode::Slice2);
    }();
    std::vector<float> table(static_cast<std::size_t>(reduction * columns), 0.0f);
    const auto sign = direction == "inverse" ? 1 : -1;
    for (int64_t j = 0; j < inputs; ++j) {
      for (int64_t k = 0; k < outputs; ++k) {
        const auto root = prime_phase(2 * ((j * k) % n), n, sign);
        auto *entry = table.data() + j * in_words * columns + k * out_words;
        if (inverse_real) {
          const bool endpoint = j == 0 || 2 * j == n;
          const double scale = endpoint ? 1.0 : 2.0;
          entry[0] = static_cast<float>(scale * root.real());
          entry[columns] = endpoint ? 0.0f : static_cast<float>(-scale * root.imag());
        } else {
          entry[0] = static_cast<float>(root.real());
          entry[1] = static_cast<float>(root.imag());
          if (!forward_real) {
            entry[columns] = -entry[1];
            entry[columns + 1] = entry[0];
          }
        }
      }
    }
    return std::pair{std::move(kernel), upload_table(table, init)};
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("matrix DFT unavailable: %s", error.what());
    return {};
  }
}

std::shared_ptr<CompiledRawNode> try_matrix_dft(int64_t n, const std::string &direction,
    const std::string &dtype, const std::string &arch, int64_t batch, FourStepIO io,
    const std::shared_ptr<CompiledRawNode> &fallback) {
  if (n < kMaxThreadLocalMixedLength) return {};
  auto plan = compile_matrix_dft(n, direction, dtype, arch, batch, io);
  if (!plan) return {};
  auto &[kernel, roots] = *plan;
  if (io == FourStepIO::Complex) {
    return std::make_shared<V2LeafNode>(n, dtype, std::move(kernel), std::move(roots), std::nullopt, fallback);
  }
  return std::make_shared<V2PackedRealLeaf>(n, batch, sizeof(float), io == FourStepIO::RealInverse,
                                            std::move(kernel), std::move(roots), fallback, true);
}

int64_t vector_frequency_tile(int64_t length, const std::string &dtype, int64_t batch) {
  if (dtype != "complex64" || batch != 1 || is_pow2(length) || length < kMaxThreadLocalMixedLength ||
      factorize_v2(length).size() < 2) return 0;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto bytes = complex_bytes_for(dtype);
  const auto tile = 2 * 32 / bytes;
  const auto width = ceil_power_of_two(length);
  return caps.value("warp_size", int64_t{32}) == 1 && !caps.value("supports_packed_u64_io", true) &&
      width * tile * 8 * bytes <= caps.value("max_dynamic_shared_memory", int64_t{0}) ? tile : 0;
}

std::shared_ptr<CompiledRawNode> try_real_frequency_dft(
    const FlagFFTPlanDesc &desc, bool inverse, const std::string &dtype,
    const std::shared_ptr<CompiledRawNode> &fallback) {
  const auto n = desc.n[0];
  if (desc.batch != 1 || dtype != "complex64" || n < 2) return {};
  const auto caps = json::parse(adaptor::device_capabilities_json());
  if (caps.value("warp_size", int64_t{32}) != 1 || caps.value("supports_packed_u64_io", true)) return {};
  const auto inputs = inverse ? n / 2 + 1 : n;
  const auto outputs = inverse ? n : n / 2 + 1;
  const auto width = ceil_power_of_two(inputs);
  constexpr int64_t sector = 32;
  const int64_t lanes = sector / (inverse ? sizeof(float) : 2 * sizeof(float));
  const auto tile = inputs <= 2 * sector / int64_t{sizeof(float)}
      ? std::max(lanes, ceil_power_of_two(outputs)) : lanes;
  if (width > caps.value("max_dynamic_shared_memory", int64_t{0}) /
                  (8 * complex_bytes_for(dtype) * tile)) return {};
  // Small real transforms amortize the launch in a single direct boundary.
  // Large powers of two already have a packed FFT with subquadratic work.
  if (has_single_cta_leaf(n / 2) && supports_small_packed_real(n, dtype, inverse, desc.batch) &&
      (is_pow2(n) || n < kMaxThreadLocalMixedLength)) return {};
  try {
    auto kernel = compile_v2_kernel(
        {{"kind", "direct_dft"}, {"length", n}, {"direction", inverse ? "inverse" : "forward"},
         {"dtype", dtype}, {"real_boundary", inverse ? "packed_c2r" : "packed_r2c_direct"},
         {"frequency_tile", tile}, {"preflight_launch", true}}, desc.device_arch, V2Mode::Slice2);
    std::vector<float> table(static_cast<std::size_t>(2 * outputs * width));
    const auto sign = inverse ? 1 : -1;
    for (int64_t k = 0; k < outputs; ++k) {
      for (int64_t j = 0; j < inputs; ++j) {
        const auto root = prime_phase(2 * ((j * k) % n), n, sign);
        const bool endpoint = inverse ? (j == 0 || 2 * j == n) : (k == 0 || 2 * k == n);
        const auto weight = inverse && !endpoint ? 2.0 : 1.0;
        table[k * width + j] = static_cast<float>(weight * root.real());
        table[outputs * width + k * width + j] = endpoint ? 0.0f : static_cast<float>(weight * root.imag());
      }
    }
    return std::make_shared<V2PackedRealLeaf>(n, desc.batch, sizeof(float), inverse, std::move(kernel),
                                              upload_table(table, nullptr), fallback);
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("real frequency DFT unavailable: %s", error.what());
    return {};
  }
}

std::shared_ptr<CompiledRawNode> compile_v2_1d_complex(int64_t length,
                                                       const std::string &direction,
                                                       const std::string &dtype,
                                                       const std::string &device_arch,
                                                       int64_t batch_hint,
                                                       V2Mode mode, bool standalone_ct = false) {
  if (length == 1) {
    return std::make_shared<V2IdentityNode>(complex_bytes_for(dtype));
  }
  const auto factors = factorize_v2(length);

  // 1. Single-CTA leaf within Slice 1's structural bounds.
  if (mode != V2Mode::Fallback && (has_single_cta_leaf(length) ||
      (standalone_ct && compact_mixed_axis(length, complex_bytes_for(dtype),
          json::parse(adaptor::device_capabilities_json())).pack))) {
    json spec = {
        {"kind", "leaf_c2c"},
        {"length", length},
        {"direction", direction},
        {"dtype", dtype},
        {"factors", factors},
        {"batch_hint", batch_hint},
    };
    if (dtype == "complex64" && is_pow2(length)) {
      select_expanded_ct_roots(spec, length, dtype, json::parse(adaptor::device_capabilities_json()));
    }
    auto compiled = standalone_ct ? compile_ct_leaf(spec, device_arch, mode)
                                  : compile_v2_kernel(spec, device_arch, mode);
    ConstantTable roots;
    if (compiled.requires_root_table) {
      roots = build_standalone_leaf_roots(compiled, length, direction, dtype);
    }
    std::optional<V2CompiledKernel> disjoint;
    if (batch_hint == 1 && dtype == "complex64" && is_pow2(length)) {
      const auto caps = json::parse(adaptor::device_capabilities_json());
      const auto wave = caps.value("warp_size", int64_t{32});
      const auto units = std::max(int64_t{1}, caps.value("multiprocessor_count", int64_t{1}));
      const auto bands = std::min(wave / 4, units);
      if (wave >= 64 && bands > 1 && length >= wave * bands && length <= 2 * wave * bands
          && caps.value("supports_wave_gather", false) && caps.value("supports_fast_trig", false)
          && caps.value("supports_packed_u64_io", false)) {
        spec["disjoint_complex_bands"] = true;
        spec["single_band_row"] = true;
        spec["preflight_launch"] = true;
        try {
          auto kernel = compile_v2_kernel(spec, device_arch, mode);
          if (kernel.blocks_per_transform <= max_grid_blocks()) disjoint = std::move(kernel);
        } catch (const std::runtime_error &error) {
          if (trace_planning()) plan_event("complex band candidate unavailable: %s", error.what());
        }
      }
    }
    auto leaf = std::make_shared<V2LeafNode>(length, dtype, std::move(compiled), std::move(roots),
                                            std::nullopt, nullptr, std::move(disjoint));
    if (auto matrix = try_matrix_dft(length, direction, dtype, device_arch, batch_hint,
                                     FourStepIO::Complex, leaf)) return matrix;
    if (const auto tile = vector_frequency_tile(length, dtype, batch_hint)) {
      const auto width = ceil_power_of_two(length);
      try {
        auto frequency = compile_v2_kernel(
            {{"kind", "direct_dft"}, {"length", length}, {"direction", direction}, {"dtype", dtype},
             {"frequency_tile", tile}, {"preflight_launch", true}}, device_arch, mode);
        std::vector<float> table(static_cast<std::size_t>(2 * length * width));
        const auto sign = direction == "inverse" ? 1 : -1;
        for (int64_t k = 0; k < length; ++k) {
          for (int64_t j = 0; j < length; ++j) {
            const auto root = prime_phase(2 * ((j * k) % length), length, sign);
            table[k * width + j] = static_cast<float>(root.real());
            table[length * width + k * width + j] = static_cast<float>(root.imag());
          }
        }
        return std::make_shared<V2LeafNode>(length, dtype, std::move(frequency), upload_table(table, nullptr),
                                            std::nullopt, std::move(leaf));
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("frequency DFT unavailable: %s", error.what());
      }
    }
    return leaf;
  }

  if (auto dif = try_vector_dif(length, direction, dtype, device_arch, mode,
                                nullptr, false, 0, false, false, batch_hint)) return dif;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto split = fused_fourstep_split(length, complex_bytes_for(dtype), batch_hint);
  if (mode != V2Mode::Fallback && wide_cta_leaf(length, complex_bytes_for(dtype), batch_hint, caps)) {
    try {
      auto compiled = compile_v2_kernel(
          {{"kind", "leaf_c2c"}, {"length", length}, {"direction", direction},
           {"dtype", dtype}, {"batch_hint", batch_hint}, {"preflight_launch", true}}, device_arch, mode);
      auto roots = build_standalone_leaf_roots(compiled, length, direction, dtype);
      return std::make_shared<V2LeafNode>(length, dtype, std::move(compiled), std::move(roots));
    } catch (const std::runtime_error &error) {
      std::fprintf(stderr, "[flagfft-v2] wide complex leaf unavailable: %s\n", error.what());
      if (split.row != 0) return compile_fused_four_step(split, direction, dtype, device_arch, batch_hint);
    }
  }

  // Global stages keep live state independent of the FFT extent.
  if (!factors.empty() && (length <= kMaxPower2LeafLength || split.row == 0)) {
    return compile_stockham_1d(length, direction, dtype, device_arch, mode);
  }

  // 3. Large factorized lengths (> 4096): balanced FourStep decomposition
  if (!factors.empty()) {
    const auto [n1, n2] = choose_balanced_four_step_split(length);
    if (n1 > 1 && n2 > 1) {
      auto row_fft = compile_v2_1d_complex(n1, direction, dtype, device_arch, batch_hint * n2, mode);
      auto col_fft = compile_v2_1d_complex(n2, direction, dtype, device_arch, batch_hint * n1, mode);
      return assemble_four_step(length, n1, n2, direction, dtype, device_arch, batch_hint, mode,
                                std::move(row_fft), std::move(col_fft));
    }
  }

  // 4. Small unfactorizable / prime lengths (<= 128): DirectDFT
  if (length <= kDirectDftMaxN) {
    json spec = {
        {"kind", "direct_dft"},
        {"length", length},
        {"direction", direction},
        {"dtype", dtype},
        {"batch_hint", batch_hint},
    };
    auto compiled = compile_v2_kernel(spec, device_arch, mode);
    return std::make_shared<V2LeafNode>(length, dtype, std::move(compiled), ConstantTable {});
  }

  // 5. Large primes / arbitrary lengths (> 128): Universal Bluestein convolution
  const int64_t conv_length = ceil_power_of_two(2 * length - 1);
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto compile_convolution_fft = [&](const char *dir) -> std::shared_ptr<CompiledRawNode> {
    if (mode != V2Mode::Fallback && caps.value("warp_size", int64_t{32}) == 1) {
      const auto local_bytes = caps.value("max_dynamic_shared_memory", int64_t{0});
      if (dtype == "complex64" && !caps.value("supports_packed_u64_io", true) &&
          conv_length <= std::min(kMaxPower2LeafLength, local_bytes / (12 * elem_bytes))) {
        try {
          return compile_v2_1d_complex(conv_length, dir, dtype, device_arch, batch_hint, mode);
        } catch (const std::runtime_error &error) {
          std::fprintf(stderr, "[flagfft-v2] resident convolution axis rejected: %s\n", error.what());
        }
      }
      const auto split = fused_fourstep_split(conv_length, elem_bytes, batch_hint);
      if (split.row != 0) return compile_fused_four_step(split, dir, dtype, device_arch, batch_hint);
    }
    return compile_v2_1d_complex(conv_length, dir, dtype, device_arch, batch_hint, mode);
  };
  auto child_fwd = compile_convolution_fft("forward");
  auto child_inv = compile_convolution_fft("inverse");
  const bool table_chirp = mode != V2Mode::Fallback && dtype == "complex64" &&
      caps.value("warp_size", int64_t{32}) == 1 && !caps.value("supports_packed_u64_io", true) &&
      conv_length <= caps.value("max_dynamic_shared_memory", int64_t{0}) / (12 * elem_bytes);
  const auto edge = [&](const char *kind) {
    json spec = {{"kind", kind}, {"length", length}, {"conv_length", conv_length},
                 {"direction", direction}, {"dtype", dtype}, {"batch_hint", batch_hint}};
    if (table_chirp) {
      try {
        auto tabulated = spec;
        tabulated["bluestein_chirp_table"] = true;
        tabulated["preflight_launch"] = true;
        return compile_v2_kernel(tabulated, device_arch, mode);
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("contiguous chirp table unavailable: %s", error.what());
      }
    }
    return compile_v2_kernel(spec, device_arch, mode);
  };
  auto prep = edge("bluestein_prepare");
  auto pw = compile_v2_kernel(
      {{"kind", "bluestein_pointwise"},
       {"length", conv_length},
       {"conv_length", conv_length},
       {"direction", direction},
       {"dtype", dtype},
       {"batch_hint", batch_hint}},
      device_arch, mode);
  auto fin = edge("bluestein_finish");
  return std::make_shared<V2BluesteinNode<CompiledRawNode>>(length, conv_length, direction, dtype,
                                           std::move(child_fwd), std::move(child_inv),
                                           std::move(prep), std::move(pw), std::move(fin));
}

std::shared_ptr<CompiledRawNode> compile_v2_1d_real(int64_t length,
                                                    bool inverse,
                                                    const std::string &dtype,
                                                    const std::string &device_arch,
                                                    int64_t batch_hint,
                                                    V2Mode mode, bool staged_fourstep) {
  const std::string dir = inverse ? "inverse" : "forward";
  const auto boundary = [&](const char *kind) {
    json spec = {{"kind", kind}, {"length", length}, {"direction", dir},
                 {"dtype", dtype}, {"batch_hint", batch_hint}};
    if (staged_fourstep) {
      spec["preflight_launch"] = true;
      spec["vector_real_boundary"] = true;
    }
    return compile_v2_kernel(spec, device_arch, mode);
  };
  auto pre = boundary(inverse ? "c2r_hermitian_expand" : "real_to_complex");
  std::shared_ptr<CompiledRawNode> complex_fft;
  int64_t limit = kV2MaxGridYZ;
  if (staged_fourstep) {
    if (auto dif = try_vector_dif(length, dir, dtype, device_arch, mode,
                                  nullptr, false, 0, false, false, batch_hint);
        dif && length + 2 * dif->scratch_length() <= workspace_budget() / complex_bytes_for(dtype)) {
      limit = workspace_budget() / ((length + 2 * dif->scratch_length()) * complex_bytes_for(dtype));
      complex_fft = std::move(dif);
    } else if (auto staged = try_staged_four_step(length, dir, dtype, device_arch, batch_hint, mode, true)) {
      limit = staged->chunk_limit();
      complex_fft = std::move(staged);
    } else {
      complex_fft = compile_stockham_1d(length, dir, dtype, device_arch, mode, true);
    }
  } else {
    complex_fft = compile_v2_1d_complex(length, dir, dtype, device_arch, batch_hint, mode);
  }
  auto post = boundary(inverse ? "complex_to_real" : "r2c_half_pack");
  return std::make_shared<V2Real1DNode>(length, inverse, dtype, std::move(pre),
                                        std::move(complex_fft), std::move(post), limit);
}

// Only a top-level prime with no legal dedicated configuration may use
// these contiguous passes. Pitched multidimensional axes have a different ABI.
std::shared_ptr<CompiledRawNode> compile_staged_prime(
    const FlagFFTPlanDesc &desc, FourStepIO io, const std::string &direction,
    const std::string &dtype, V2Mode mode) {
  const auto n = desc.n[0];
  const auto m = ceil_power_of_two(2 * n - 1);
  const bool real = io != FourStepIO::Complex;
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto split = [&] {
    if (caps.value("warp_size", int64_t{32}) != 1 ||
        caps.value("supports_packed_u64_io", true) || dtype != "complex64") {
      return FourStepSplit{};
    }
    return fused_fourstep_split(m, complex_bytes_for(dtype), desc.batch);
  }();
  const auto resident_chirp = caps.value("max_dynamic_shared_memory", int64_t{0}) / elem_bytes;
  // A bounded chirp table removes the phase calculation even for one row.
  // Compact real endpoints can also eliminate the separate boundary passes.
  const auto half = n / 2 + 1;
  const bool compact_aligned = half % (32 / elem_bytes) == 0;
  const bool stream_layout = !real || (compact_aligned &&
      (io == FourStepIO::RealForward ? desc.odist == half : desc.idist == half && desc.odist == n));
  const bool stream_chirp = split.row != 0 && stream_layout &&
      n <= workspace_budget() / (16 * elem_bytes);
  const bool table_chirp = split.row != 0 && (n <= resident_chirp || stream_chirp);
  bool fused_real = real && table_chirp && (io == FourStepIO::RealForward || desc.odist == n);
  const auto edge = [&](const char *kind, int64_t length, int64_t convolution,
                        bool fuse = false, bool table = false) {
    json spec = {{"kind", kind}, {"length", length}, {"direction", direction}, {"dtype", dtype},
                 {"batch_hint", desc.batch}, {"preflight_launch", true}};
    if (convolution) spec["conv_length"] = convolution;
    if (fuse) spec["prime_io"] = io == FourStepIO::RealForward ? "real_forward" : "real_inverse";
    if (table) spec["bluestein_chirp_table"] = true;
    if (fuse && table && io == FourStepIO::RealInverse && std::string_view(kind) == "bluestein_finish" &&
        (desc.batch == 1 || desc.batch >= caps.value("multiprocessor_count", int64_t{1})) &&
        desc.batch <= (std::numeric_limits<int32_t>::max() - n) / n) {
      spec["bluestein_flat_finish_i32"] = true;
    }
    return compile_v2_kernel(spec, desc.device_arch, mode);
  };
  V2CompiledKernel prepare, finish;
  if (fused_real) {
    try {
      prepare = edge("bluestein_prepare", n, m, true, true);
      finish = edge("bluestein_finish", n, m, true, true);
    } catch (const std::exception &error) {
      if (trace_planning()) plan_event("fused real chirp edges unavailable: %s", error.what());
      fused_real = false;
    }
  }
  if (!fused_real) {
    try {
      prepare = edge("bluestein_prepare", n, m, false, table_chirp);
      finish = edge("bluestein_finish", n, m, false, table_chirp);
    } catch (const std::runtime_error &) {
      if (!table_chirp) throw;
      prepare = edge("bluestein_prepare", n, m);
      finish = edge("bluestein_finish", n, m);
    }
  }
  const auto bytes = (2 * m + (real && !fused_real ? n : 0)) * elem_bytes;
  auto budget = workspace_budget();
  auto limit = std::min(desc.batch, budget / bytes);
  if (limit < 1) throw std::runtime_error("staged Bluestein exceeds workspace budget");

  auto product = edge("bluestein_pointwise", m, m);
  std::shared_ptr<CompiledRawNode> convolution;
  const bool resident = split.row != 0 && m <= caps.value("max_dynamic_shared_memory", int64_t{0}) /
                                                           (12 * elem_bytes);
  if (resident) {
    try {
      auto forward = compile_v2_1d_complex(m, "forward", dtype, desc.device_arch, desc.batch, mode);
      auto inverse = compile_v2_1d_complex(m, "inverse", dtype, desc.device_arch, desc.batch, mode);
      convolution = std::make_shared<V2BluesteinNode<CompiledRawNode>>(
          n, m, direction, dtype, std::move(forward), std::move(inverse),
          prepare, product, finish, limit, fused_real ? io : FourStepIO::Complex);
    } catch (const std::runtime_error &error) {
      if (trace_planning()) plan_event("resident convolution unavailable: %s", error.what());
    }
  }
  if (!convolution && split.row != 0) {
    // Two UB-resident Fourier axes replace the global Stockham stages.
    // Both directions reuse the same pair of convolution workspace planes.
    try {
      const auto build = [&](FourStepSplit shape, const char *sign) {
        return compile_fused_four_step(shape, sign, dtype, desc.device_arch, desc.batch,
                                       FourStepIO::Complex, false, nullptr, nullptr, false, true);
      };
      auto forward = build(split, "forward");
      std::shared_ptr<V2FusedFourStepNode> inverse;
      std::optional<BluesteinMiddle> middle;
      // Keep a full transfer sector of neighboring transforms live.
      constexpr int64_t sector_bytes = 32;
      const auto paired_axis_capacity = resident_chirp / (12 * (sector_bytes / elem_bytes));
      // Only structured row kernels transpose [row, col] to [col, row].
      // The fused middle reads the latter even when both extents coincide.
      // For an untransposed edge keep the explicit frequency-order product.
      if (is_pow2(split.row) && is_pow2(split.col) && autotune_mode_v2() != "online" &&
          split.col <= paired_axis_capacity &&
          m <= caps.value("max_dynamic_shared_memory", int64_t{0}) / int64_t{sizeof(float)}) {
        try {
          const auto rows = split.col;
          const auto cols = split.row;
          auto kernel = compile_v2_kernel(
              {{"kind", "leaf_c2c"}, {"length", rows}, {"direction", "inverse"},
               {"dtype", dtype}, {"n1", rows}, {"n2", cols}, {"batch_hint", desc.batch * cols},
               {"io_layout", "fourstep_row"}, {"vector_structured_axis", true},
               {"vector_expanded_roots", true}, {"bluestein_middle", true}, {"preflight_launch", true}},
              desc.device_arch, V2Mode::Slice2);
          inverse = build({rows, cols, split.col_register_budget, split.row_register_budget}, "inverse");
          adaptor::Stream init;
          auto forward_roots = build_leaf_roots(kernel, rows, "forward", dtype, &init);
          auto inverse_roots = build_leaf_roots(kernel, rows, "inverse", dtype, &init);
          auto twiddles = build_fourstep_twiddles<float>(rows, cols, kernel.fourstep_twiddle_group_size,
              kernel.fourstep_twiddle_stride, kernel.fourstep_twiddle_crt_step, "inverse", &init);
          const auto blocks = ceil_div(cols, kernel.kernel->batch_per_block);
          middle.emplace(BluesteinMiddle{std::move(kernel), std::move(forward_roots),
              std::move(inverse_roots), std::move(twiddles), blocks});
        } catch (const std::exception &error) {
          inverse.reset();
          if (trace_planning()) plan_event("fused convolution middle unavailable: %s", error.what());
        }
      }
      if (!inverse) inverse = build(split, "inverse");
      const auto fused_budget = workspace_budget(kFusedFourStepWorkspaceBytes);
      auto child = std::make_shared<V2BluesteinNode<V2FusedFourStepNode>>(
          n, m, direction, dtype, std::move(forward), std::move(inverse),
          prepare, product, finish, std::min(desc.batch, fused_budget / bytes),
          fused_real ? io : FourStepIO::Complex, std::move(middle));
      limit = child->chunk_limit();
      budget = fused_budget;
      convolution = std::move(child);
    } catch (const std::runtime_error &error) {
      if (trace_planning()) plan_event("vector convolution unavailable: %s", error.what());
    }
  }
  if (!convolution) {
    auto forward = compile_stockham_1d(m, "forward", dtype, desc.device_arch, mode, true);
    auto inverse = compile_stockham_1d(m, "inverse", dtype, desc.device_arch, mode, true);
    auto child = std::make_shared<V2BluesteinNode<V2StockhamNode>>(
        n, m, direction, dtype, std::move(forward), std::move(inverse),
        std::move(prepare), std::move(product), std::move(finish), limit, fused_real ? io : FourStepIO::Complex);
    limit = child->chunk_limit();
    convolution = std::move(child);
  }
  const auto trace_chunk = [&](int64_t chunk) {
    if (trace_planning())
      plan_event("bluestein.chunk n=%ld m=%ld batch=%ld chunk=%ld live_bytes_per_batch=%ld budget=%ld grid_blocks=%ld",
                 long(n), long(m), long(desc.batch), long(chunk), long(bytes), long(budget),
                 long(max_grid_blocks()));
  };
  if (!real || fused_real) {
    trace_chunk(limit);
    return convolution;
  }
  const bool reverse = io == FourStepIO::RealInverse;
  auto pre = edge(reverse ? "c2r_hermitian_expand" : "real_to_complex", n, 0);
  auto post = edge(reverse ? "complex_to_real" : "r2c_half_pack", n, 0);
  const auto blocks = std::max(ceil_div(n, pre.block_size), ceil_div(reverse ? n : n / 2 + 1, post.block_size));
  limit = std::min(limit, max_grid_blocks() / blocks);
  if (limit < 1) throw std::runtime_error("real Bluestein exceeds grid capacity");
  trace_chunk(limit);
  return std::make_shared<V2Real1DNode>(n, reverse, dtype, std::move(pre), std::move(convolution),
                                        std::move(post), limit);
}

AxisPitch plane_axis(const PlaneSide &side, int64_t lines, bool transposed) {
  return {lines, side.row_pitch, side.batch_pitch, transposed};
}

PlaneLayout plane_layout(const FlagFFTPlanDesc &desc, const std::string &dtype) {
  const auto rows = desc.n[0];
  const auto length = desc.n[1];
  const auto side = [&](const std::vector<int64_t> &embed, int64_t distance,
                        int64_t width, bool real) -> PlaneSide {
    if (embed.size() != 2 || embed[0] < rows || embed[1] < width) {
      throw std::invalid_argument("2D embed does not cover the logical extent");
    }
    const auto plane_pitch = PlaneSide::checked_product(embed[0], embed[1]);
    if (distance < plane_pitch) throw std::invalid_argument("2D batch pitch overlaps planes");
    PlaneSide layout {embed[1], plane_pitch, distance,
                      real ? real_bytes_for(dtype) : complex_bytes_for(dtype)};
    layout.span_bytes(desc.batch);
    return layout;
  };
  return {side(desc.inembed, desc.idist, desc.real_output ? length / 2 + 1 : length, desc.real_input),
          side(desc.onembed, desc.odist, desc.real_input ? length / 2 + 1 : length, desc.real_output)};
}

using Slice4Replay = PlanGraphReplay<std::tuple<const void *, adaptor::DevicePtr, adaptor::DevicePtr>>;

enum class Slice4Submission { Direct, EventGraph, CounterGraph };

Slice4Submission table_axis_submission(int64_t blocks, int64_t units, bool waiter, bool stream_id,
                                       int64_t workspace_bytes = 0, int64_t local_bytes = 0) {
  // Only a completion-signalling last pass can retire a graph slot without
  // paying for an event on every call. A fused single pass submits directly.
  // Completion is signalled per block. Beyond a few blocks per compute
  // unit the last pass can spend more on signalling than on submission.
  // For compact three-pass volumes there is one more launch to save.
  // Limit the extra notifications to grids using little scratch per CU.
  const bool compact = units > 0 && workspace_bytes > 0 &&
      ceil_div(workspace_bytes, units) <= local_bytes / 4;
  return blocks > 0 && units > 0 && ceil_div(blocks, units) <= (compact ? 8 : 4) && waiter && stream_id
      ? Slice4Submission::CounterGraph : Slice4Submission::Direct;
}

void launch_completion(const V2CompiledKernel &kernel, adaptor::StreamHandle stream,
                       adaptor::DevicePtr counter, int64_t blocks, std::int64_t generation) {
  kernel.kernel->launch(stream, {JitKernelArg::device(counter),
      JitKernelArg::i32(static_cast<int32_t>(blocks)), JitKernelArg::i64(generation)}, 1, 1, 1);
}

struct Slice4Storage {
  static constexpr int64_t kSlots = 2;

  struct GraphSlot {
    std::optional<std::uint64_t> stream;
    std::mutex mutex;
    DeviceAllocation buffer;
    Slice4Replay replay;
    int64_t blocks = 0;
    int64_t generation = 0;
  };

  explicit Slice4Storage(std::size_t slots = kSlots)
      : retirement(adaptor::retirement_stream()), workspace(slots), max_slots(slots) {}
  ~Slice4Storage() {
    try {
      workspace.retire(retirement);
      for (std::size_t i = 0; i < max_slots; ++i) {
        auto &slot = graphs[i];
        if (slot.generation != 0) {
          launch_completion(waiter, retirement, slot.buffer.get() + bytes, slot.blocks, slot.generation);
        }
        slot.buffer.release_ordered(retirement);
      }
      for (auto &release : tables) release(retirement);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "[flagfft-v2] multi-D retirement failed: %s\n", error.what());
    }
  }

  GraphSlot *graph_slot(std::uint64_t stream) {
    std::lock_guard lock(graph_mutex);
    for (std::size_t i = 0; i < max_slots; ++i) {
      auto &slot = graphs[i];
      if (!slot.stream) slot.stream = stream;
      if (*slot.stream == stream) return &slot;
    }
    return nullptr;
  }

  template <typename Launch>
  bool submit_scratch(adaptor::StreamHandle stream, std::optional<std::uint64_t> id, Launch &&launch) const {
    return submission != Slice4Submission::EventGraph && tables.empty() &&
           submit_direct_scratch(stream, id, native_ordered,
                                 std::array{static_cast<std::size_t>(bytes)},
                                 [&](const auto &buffers) { launch(buffers[0]); });
  }

  adaptor::StreamHandle retirement;
  StreamWorkspace<1, true, Slice4Replay> workspace{kSlots};
  std::size_t max_slots = kSlots;
  std::vector<std::function<void(adaptor::StreamHandle)>> tables;
  std::mutex graph_mutex;
  std::array<GraphSlot, kSlots> graphs;
  Slice4Submission submission = Slice4Submission::Direct;
  bool native_ordered = use_native_ordered_scratch();
  V2CompiledKernel waiter;
  int64_t bytes = 0;
  int64_t counter_blocks = 0;
};

struct Slice4Axis {
  using Launch = std::function<void(adaptor::StreamHandle, adaptor::DevicePtr, adaptor::DevicePtr,
                                    adaptor::DevicePtr, int64_t, adaptor::DevicePtr)>;
  Launch launch;
  int64_t line_limit;
  int64_t scratch_per_line;
  int64_t launches;
  std::string description;
  int64_t completion_blocks = 0;
  std::string source_digest {};
  int64_t tile_lines = 0;
  bool disjoint_workspace_free = false;
};

bool supports_vector_matrix_fourstep(const std::string &dtype, const json &caps) {
  return dtype == "complex64" && caps.value("warp_size", int64_t{32}) == 1 &&
      !caps.value("supports_packed_u64_io", true) && caps.value("supports_matrix_unit", false);
}

// A resident axis has one natural-order odd codelet and one binary part.
// Pad the odd digit, including all lanes of the final partial row group.
int64_t vector_axis_capacity(int64_t n, int64_t local, int64_t bytes, bool complex = true) {
  if (complex && n > kPrimeDirectLimit && n <= 1 + local / (24 * bytes) && is_prime_length(n))
    return local / (12 * bytes) / ceil_power_of_two(2 * n - 2);
  const auto power = n & -n;
  if (power < 8 || n > local / (12 * bytes)) return 0;
  const auto odd = n / power;
  if (odd != 1 && factorize_v2(odd).size() != 1) return 0;
  return local / (12 * bytes) / ceil_power_of_two(n);
}

// The two endpoints of the symmetric chirp at +(n-1) and -(n-1)
// coincide. A cyclic convolution of length 2*n-2 therefore suffices.
std::vector<float> vector_chirp_table(int64_t n, int64_t m, int64_t pack, int64_t a, int sign) {
  const auto b = m / a, points = m * pack;
  std::vector<std::complex<double>> spectrum(m);
  std::vector<float> table(4 * points);
  for (int64_t j = 0; j < n; ++j) {
    auto chirp = prime_phase(j * j % (2 * n), n, sign);
    spectrum[j] = spectrum[(m - j) % m] = std::conj(chirp);
    for (int64_t lane = j * pack; lane < (j + 1) * pack; ++lane) {
      table[lane] = static_cast<float>(chirp.real());
      table[points + lane] = static_cast<float>(chirp.imag());
    }
  }
  prime_host_fft(spectrum);
  for (int64_t j = 0; j < points; ++j) {
    // After the first local transpose the layout is [b, pack, a].
    const auto z = spectrum[j / (pack * a) * a + j % a] / static_cast<double>(m);
    table[2 * points + j] = static_cast<float>(z.real());
    table[3 * points + j] = static_cast<float>(z.imag());
  }
  append_expanded_axis_roots(table, a, points / a, -2 * kPi);
  for (bool imaginary : {false, true}) {
    for (int64_t i = 0; i < points; ++i) {
      const auto j = i / pack;
      const auto phase = -2 * kPi * static_cast<double>((j / b) * (j % b)) / static_cast<double>(m);
      table.push_back(static_cast<float>(imaginary ? std::sin(phase) : std::cos(phase)));
    }
  }
  append_expanded_axis_roots(table, b, points / b, -2 * kPi);
  return table;
}

Slice4Axis compile_vector_axis_fft(int64_t length, const AxisEndpoints &ends, FourStepIO io,
                                   const std::string &direction, const std::string &dtype,
                                   const std::string &arch, Slice4Storage &storage, adaptor::Stream &init,
                                   bool packed = false, int64_t workers = 0, bool planar = false) {
  const bool inverse = io == FourStepIO::RealInverse;
  const auto fft_length = packed ? length / 2 : length;
  const auto boundary = packed ? (inverse ? "packed_c2r" : "packed_r2c") :
      inverse ? "c2r_direct" : io == FourStepIO::RealForward ? "packed_r2c_direct" : "none";
  const auto lines = ends.input.inner_lines ? ends.input.inner_lines : ends.input.lines;
  const auto groups = ends.input.lines / lines;
  const auto conv = length % 2 ? ceil_power_of_two(2 * length - 2) : 0;
  auto leaf = compile_v2_kernel(
      {{"kind", "leaf_c2c"}, {"length", fft_length}, {"direction", direction}, {"dtype", dtype},
       {"input_axis", axis_spec(ends.input)}, {"output_axis", axis_spec(ends.output)},
       {"real_boundary", boundary}, {"vector_axis_fft", true}, {"conv_length", conv},
       {"vector_persistent_axis", workers > 0}, {"vector_axis_planar", planar}, {"preflight_launch", true}},
      arch, V2Mode::Slice4);
  const auto pack = leaf.kernel->batch_per_block;
  if (lines > std::numeric_limits<int32_t>::max() || ceil_div(lines, pack) > max_grid_blocks()) {
    throw std::invalid_argument("resident axis exceeds the launch grid");
  }
  auto table = conv
      ? vector_chirp_table(length, conv, pack, leaf.tile_size, direction == "inverse" ? 1 : -1)
      : vector_axis_table(fft_length, pack, leaf.tile_size, (direction == "inverse" ? 2 : -2) * kPi,
                          ends.input.transposed, ends.output.transposed, inverse && !packed, packed,
                          append_expanded_axis_roots, io == FourStepIO::Complex && groups == 1);
  if (groups > 1 && ends.output.group_pitch != lines) {
    // Twiddle by W_(length * groups) ^ (frequency * remaining sample).
    const auto step = (direction == "inverse" ? 2 : -2) * kPi / (groups * length);
    for (int64_t sample = 0; sample < groups; ++sample) {
      for (bool imag : {false, true}) {
        for (int64_t k = 0; k < length; ++k) {
          const auto angle = step * static_cast<double>(sample * k);
          table.insert(table.end(), pack, static_cast<float>(imag ? std::sin(angle) : std::cos(angle)));
        }
      }
    }
  }
  auto roots = std::make_shared<ConstantTable>(upload_table(table, &init));
  if (roots->owns_uncached_buffer())
    storage.tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
  auto name = "VectorAxis(n=" + std::to_string(length) + ", " + leaf.describe() + ")";
  auto digest = leaf.launch_fingerprint().dump();
  return {[leaf = std::move(leaf), roots, lines, groups, workers](
              auto stream, auto src, auto, auto dst, auto count, auto) {
            if (workers > 0) {
              const std::array args{JitKernelArg::device(src), JitKernelArg::device(dst),
                  JitKernelArg::device(roots->get()), JitKernelArg::i32(static_cast<int32_t>(lines)),
                  JitKernelArg::i64(0), JitKernelArg::i64(0)};
              leaf.for_buffers(src, dst).launch_args(stream, args, workers, count / lines * groups, 1);
              return;
            }
            launch_leaf(leaf, *roots, stream, src, dst, lines, 0, 0, count / lines * groups);
          }, lines * (kV2MaxGridYZ / groups), 0, 1, std::move(name), 0, std::move(digest)};
}

enum class MatrixAxisTiling { Default, Line, ColumnBands };

std::optional<Slice4Axis> compile_matrix_fourstep_axis(
    int64_t length, const AxisEndpoints &ends, FourStepIO io, const std::string &direction,
    const std::string &dtype, const std::string &arch, int64_t lines, int64_t budget,
    const json &caps, Slice4Storage &storage, adaptor::Stream &init, bool short_axis = false,
    bool allow_plane_accumulator = false, bool plane_edges = false, bool standalone = false,
    bool mixed_ct = false, MatrixAxisTiling tiling = MatrixAxisTiling::Default) {
  const bool allow_line_tile = tiling == MatrixAxisTiling::Line;
  const bool column_bands = tiling == MatrixAxisTiling::ColumnBands;
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  // A standalone row can fill the grid through its matrix tiles.
  if (!supports_vector_matrix_fourstep(dtype, caps) ||
      (!mixed_ct && length <= local / complex_bytes_for(dtype)) || (is_pow2(length) && !allow_line_tile) ||
      (!mixed_ct && lines < ceil_div(cores, 2) && !(standalone && lines == 1)) ||
      ends.input.inner_lines || ends.output.inner_lines ||
      ends.input.lines != ends.output.lines) return {};
  const bool real_in = io == FourStepIO::RealForward;
  const bool real_out = io == FourStepIO::RealInverse;
  const auto input_width = real_out ? length / 2 + 1 : length;
  const auto output_width = real_in ? length / 2 + 1 : length;
  const auto dense = [](const AxisPitch &axis, int64_t width) {
    return axis.row_pitch >= (axis.transposed ? axis.lines : width) &&
        axis.plane_pitch == axis.row_pitch * (axis.transposed ? width : axis.lines);
  };
  if (!dense(ends.input, input_width) || !dense(ends.output, output_width)) return {};

  // Bound the padded dot reductions and the compiler's matrix workspace.
  // Consecutive columns with odd factors can obtain both reflected
  // bands from each projection. Count only the projected half of each
  // dot when the grouped mix and finish can both use that layout.
  const auto paired_columns = [&](int64_t first, int64_t second) {
    return column_bands && lines >= ceil_div(cores, 2) && first % 2 && second % 2 &&
        std::min(first, second) > 128 && local >= 3 * 128 * 128 * static_cast<int64_t>(sizeof(float));
  };
  constexpr int64_t max_matrix_axis = 256;
  int64_t a = 0, b = 0, score = std::numeric_limits<int64_t>::max();
  for (int64_t first = std::max<int64_t>(16, ceil_div(length, max_matrix_axis)); first <= length / first; ++first) {
    if (length % first) continue;
    const auto second = length / first;
    const auto pa = ceil_power_of_two(first), pb = ceil_power_of_two(second);
    const auto padded = (real_in ? 1 : 2) * pa * pa * second + (real_out ? 1 : 2) * pb * pb * first;
    const auto cost = paired_columns(first, second) ? padded / 2 : padded;
    if (cost < score) {
      a = first;
      b = second;
      score = cost;
    }
  }
  bool line_tile = false;
  if (mixed_ct && allow_line_tile && standalone && ends.input.lines == 1 &&
      !ends.input.transposed && !ends.output.transposed) {
    // A line can remain local through each matrix product. Minimize
    // padded work, then prefer vector-aligned output and input strides.
    int64_t best = std::numeric_limits<int64_t>::max();
    for (int64_t first = 16; first <= 64; ++first) {
      if (length % first || (real_out && first % 2)) continue;
      const auto second = length / first;
      if (second < 16 || second > 64) continue;
      const auto pa = ceil_power_of_two(first), pb = ceil_power_of_two(second);
      if (12 * pa * pb * int64_t(sizeof(float)) > local) continue;
      const auto cost = pa * pb * ((real_in || real_out ? 1 : 2) * pa + (real_out ? 1 : 2) * pb);
      const auto unaligned = (first * (real_out ? 1 : 2) % 8 != 0 ? 2 : 0) +
                             (second * (real_in ? 1 : 2) % 8 != 0 ? 1 : 0);
      // For interleaved complex rows the second product has two
      // inputs. Padding that reduction costs more than padding columns.
      const auto reduction = ceil_div(second, 16) * 16;
      const auto score = (real_in || real_out ? cost : pa * reduction * (pa + 2 * reduction)) * 4 +
                         unaligned;
      if (score < best) {
        best = score;
        a = first;
        b = second;
        line_tile = true;
      }
    }
  }
  if (a == 0 || (allow_line_tile && !line_tile)) return {};
  const auto pa = ceil_power_of_two(a), pb = ceil_power_of_two(b);
  // With two odd factors, nonzero second-axis rows form conjugate
  // pairs after the first transform and its twiddle. Only one is needed
  // by the real-valued inverse.
  const bool half_rows = real_out && a % 2 && b % 2;
  const bool tiled_mix = !line_tile && (std::min(a, b) >= 128 || half_rows || real_in || short_axis ||
                         ends.input.transposed || ends.output.transposed);
  const auto mix_rows = half_rows ? b / 2 + 1 : b;
  const auto padded_mix_rows = ceil_power_of_two(mix_rows);
  const auto out_words = real_out ? 1 : 2;
  const auto pack_stride = (real_in ? 1 : 2) * pa;
  constexpr int64_t scalar_bytes = sizeof(float);
  constexpr int64_t sector_bytes = 32;
  constexpr int64_t sector_words = sector_bytes / scalar_bytes;
  constexpr int64_t complex_sector = sector_words / 2;
  const bool single_complex = standalone && lines == 1 && io == FourStepIO::Complex &&
                              local >= 192 * 1024 && std::min(a, b) >= 128 && a % 2;
  const bool wide_inverse_pack = standalone && half_rows && lines >= cores;
  const bool plane_accumulator = tiled_mix && std::min(a, b) >= 128 &&
      ((allow_plane_accumulator && ends.output.transposed) || wide_inverse_pack);
  auto pack_group = ends.input.transposed ? complex_sector : 1;
  if (ends.input.transposed &&
      (io != FourStepIO::Complex || ends.input.lines % pack_group || ends.input.row_pitch % pack_group))
    return {};
  // A two-dimensional masked matrix store can touch the tail of its
  // last frequency tile. With an odd Hermitian pitch that tail belongs
  // to the next transform. Give every mixed CT row its own padded tile
  // and compact with a flat, sector-aligned writer after the matrix pass.
  const bool compact_real = mixed_ct && real_in && !line_tile;
  const int64_t finish_columns = 64;
  const auto compact_stride = compact_real
      ? ceil_div(output_width * out_words, a * finish_columns) * a * finish_columns
      : ceil_div(output_width * out_words, sector_words) * sector_words;
  const AxisPitch compact_axis{1, compact_stride / out_words, compact_stride / out_words, false};
  const auto first_plane = line_tile && !compact_real ? 0 : std::max(pack_stride * mix_rows, compact_stride);
  const bool fused_line = line_tile && 12 * pa * pb * scalar_bytes <= local;
  const auto second_plane = 2 * padded_mix_rows * (line_tile ? out_words * pa : a);
  const auto plane_bytes = (first_plane + second_plane) * scalar_bytes;
  constexpr int64_t workspace_alignment = 512;
  if (budget / plane_bytes < ends.input.lines) return {};

  const auto persistent_grid = plane_edges && std::min(a, b) >= 4 * sector_words &&
      lines >= 2 * cores && ends.input.lines > complex_sector ? cores : int64_t{0};
  const bool persistent_rotate = persistent_grid && ends.output.row_pitch % complex_sector == 0;
  try {
    // A compact odd-width plane can feed both frequency bands from one
    // matrix product without materializing padded input rows.
    const bool compact_plane = io == FourStepIO::Complex && ends.output.transposed &&
        ends.input.lines % complex_sector && !ends.input.transposed && ends.input.row_pitch == length;
    const char *boundary = real_in ? "packed_r2c_direct" : real_out ? "packed_c2r" : "none";
    int64_t matrix_group = 1;
    const auto compile = [&](const char *stage, bool wide_pack = false, bool wide_mix = false,
                             int64_t group = 0, bool direct_mix = false) {
      json spec{{"kind", "direct_dft"}, {"length", length}, {"n1", a}, {"n2", b},
                {"direction", direction}, {"dtype", dtype}, {"real_boundary", boundary},
                {"matrix_fourstep_stage", stage}, {"preflight_launch", true}};
      if (std::string_view(stage) == "pack") spec["input_axis"] = axis_spec(ends.input);
      if (wide_inverse_pack && std::string_view(stage) == "pack")
        spec["matrix_fourstep_split_hermitian_input"] = true;
      if (std::string_view(stage) == "write" || std::string_view(stage) == "rotate" ||
          std::string_view(stage) == "short_axis" ||
          std::string_view(stage) == "line" ||
          (std::string_view(stage) == "finish" && !ends.output.transposed && !short_axis)) {
        spec["output_axis"] = axis_spec(ends.output);
      }
      if (compact_real && std::string_view(stage) == "finish")
        spec["output_axis"] = axis_spec(compact_axis);
      if (compact_real && std::string_view(stage) == "write")
        spec["input_axis"] = axis_spec(compact_axis);
      if (single_complex && (direct_mix || std::string_view(stage) == "finish")) {
        spec["single_complex_fourstep"] = true;
        if (!direct_mix) spec["matrix_fourstep_plane_accumulator"] = true;
      }
      if (direct_mix) {
        spec["matrix_fourstep_direct_half_mix"] = true;
        if (standalone && lines > 1 && real_in) spec["batch_hint"] = lines;
      }
      if (matrix_group > 1 && (direct_mix || std::string_view(stage) == "finish" ||
                               std::string_view(stage) == "line"))
        spec["matrix_fourstep_batch_group"] = matrix_group;
      if (wide_pack) spec["matrix_fourstep_wide_pack"] = true;
      if (group) spec["matrix_fourstep_pack_group"] = group;
      if (wide_mix) spec["matrix_fourstep_wide_mix"] = true;
      if (tiled_mix && (std::string_view(stage) == "mix" || std::string_view(stage) == "finish")) {
        spec["matrix_fourstep_tiled_mix"] = true;
        if (plane_accumulator || (compact_plane && std::string_view(stage) == "finish"))
          spec["matrix_fourstep_plane_accumulator"] = true;
      }
      if (half_rows) spec["matrix_fourstep_half_rows"] = true;
      if (line_tile)
        spec["matrix_fourstep_line_tile"] = true;
      if ((persistent_grid && (std::string_view(stage) == "pack" || std::string_view(stage) == "write")) ||
          (persistent_rotate && std::string_view(stage) == "rotate")) {
        spec["matrix_fourstep_persistent_edge"] = true;
      }
      return compile_v2_kernel(spec, arch, V2Mode::Slice4);
    };
    const double sign = direction == "inverse" ? 1.0 : -1.0;
    const auto basis = [&](int64_t n, int64_t inputs, int64_t padded_input, int64_t padded_output,
                           bool input_real, bool output_real) {
      const auto in = input_real ? 1 : 2;
      const auto out = output_real ? 1 : 2;
      const auto stride = out * padded_output;
      std::vector<float> table(static_cast<std::size_t>(in * padded_input * stride), 0.0f);
      for (int64_t j = 0; j < inputs; ++j) {
        for (int64_t k = 0; k < n; ++k) {
          const double phase = sign * 2.0 * kPi * (j * k % n) / n;
          const double weight = inputs < n && (j != 0 || line_tile) ? 2.0 : 1.0;
          const auto wr = static_cast<float>(weight * std::cos(phase));
          const auto wi = static_cast<float>(weight * std::sin(phase));
          auto *entry = table.data() + j * stride + k * out;
          entry[0] = wr;
          if (!output_real) entry[1] = wi;
          if (!input_real) {
            entry[padded_input * stride] = -wi;
            if (!output_real) entry[padded_input * stride + 1] = wr;
          }
        }
      }
      return table;
    };
    const auto line_projection = [&] {
      auto first = real_out ? basis(a, a / 2, pa / 2, pa, false, false)
                            : basis(a, a, pa, pa, real_in, false);
      // Both columns of a complex output are two real transforms.
      // The second basis maps each (re, im) pair to (im, -re), so the
      // phase and the final real product act on both channels at once.
      const auto base = first;
      if (real_out) {
        for (std::size_t i = 0; i < base.size() / 2; ++i) {
          first[i] = base[2 * i];
          first[base.size() / 2 + i] = base[2 * i + 1];
        }
      } else {
        first.resize(2 * base.size());
        for (std::size_t i = 0; i < base.size(); i += 2) {
          first[base.size() + i] = base[i + 1];
          first[base.size() + i + 1] = -base[i];
        }
      }
      return first;
    };
    if (fused_line) {
      // Pair adjacent full complex rows only when the matrix work is
      // large enough to hide the loop and still leaves a quarter of the
      // local store for overlapping transfers. Retain a complete grid.
      const auto live_bytes = 12 * length * scalar_bytes;
      if (!real_in && !real_out && lines >= 2 * cores &&
          live_bytes > 3 * local / 8 && live_bytes <= 3 * local / 4)
        matrix_group = 2;
      auto kernel = compile("line");
      const auto scratch = static_cast<int64_t>(kernel.kernel->device_workspace_per_program());
      const auto bytes = scratch + workspace_alignment;
      const auto limit = std::min({kV2MaxGridYZ, budget / bytes, max_grid_blocks()});
      if (limit < 1) return {};
      std::vector<float> matrix;
      if (!real_in && !real_out) {
        const auto pb = ceil_div(b, 16) * 16;
        // In the first product each column of the original (interleaved)
        // row has its own dot. Emit cosine and sine as two contiguous slabs.
        const auto phase = 2 * pa * pa;
        const auto finish = phase + 2 * pa * pb;
        matrix.resize(finish + 4 * pb * pb);
        const auto sign = direction == "inverse" ? 1 : -1;
        for (int64_t k = 0; k < a; ++k) {
          for (int64_t u = 0; u < a; ++u) {
            const auto w = prime_phase(2 * u * k, a, sign);
            matrix[u * 2 * pa + k] = static_cast<float>(w.real());
            matrix[u * 2 * pa + k + pa] = static_cast<float>(w.imag());
          }
          for (int64_t v = 0; v < b; ++v) {
            const auto w = prime_phase(2 * v * k, length, sign);
            matrix[phase + v * pa + k] = static_cast<float>(w.real());
            matrix[phase + (v + pb) * pa + k] = static_cast<float>(w.imag());
          }
        }
        for (int64_t s = 0; s < b; ++s) {
          for (int64_t v = 0; v < b; ++v) {
            const auto w = prime_phase(2 * s * v, b, sign);
            const auto pos = finish + s * pb + v;
            matrix[pos] = matrix[pos + 3 * pb * pb] = static_cast<float>(w.real());
            matrix[pos + pb * pb] = static_cast<float>(w.imag());
            matrix[pos + 2 * pb * pb] = static_cast<float>(-w.imag());
          }
        }
      } else {
        matrix = line_projection();
        const auto offset = matrix.size();
        const auto phase_words = pb * out_words * pa;
        matrix.resize(offset + 2 * phase_words);
        for (int64_t v = 0; v < b; ++v) {
          for (int64_t k = 0; k < a; ++k) {
            const auto w = prime_phase(2 * v * k, length, direction == "inverse" ? 1 : -1);
            const auto index = offset + (v * pa + k) * out_words;
            std::fill_n(matrix.data() + index, out_words, static_cast<float>(w.real()));
            std::fill_n(matrix.data() + index + phase_words, out_words, static_cast<float>(w.imag()));
          }
        }
        const auto second = basis(b, b, pb, pb, false, true);
        matrix.insert(matrix.end(), second.begin(), second.end());
      }
      auto table = std::make_shared<ConstantTable>(upload_table(matrix, &init));
      if (table->owns_uncached_buffer())
        storage.tables.emplace_back([table](auto stream) { table->release_ordered(stream); });
      const auto name = "V2MatrixFourStep(" + std::to_string(a) + "x" + std::to_string(b) +
                        ", fused_line=[" + kernel.describe() + "])";
      const auto digest = json::array({kernel.launch_fingerprint()}).dump();
      return Slice4Axis{
          [kernel = std::move(kernel), table, scratch, matrix_group](auto stream, auto src, auto tmp, auto dst, auto count, auto) {
            const auto workspace = scratch ? (tmp + workspace_alignment - 1) &
                ~adaptor::DevicePtr{workspace_alignment - 1} : adaptor::DevicePtr{0};
            const std::array args{JitKernelArg::device(src), JitKernelArg::device(dst), JitKernelArg::device(table->get()),
                JitKernelArg::i32(static_cast<int32_t>(count)), JitKernelArg::i64(0), JitKernelArg::i64(0)};
            kernel.kernel->launch_args_with_workspace(stream, args, 1, 1, ceil_div(count, matrix_group), workspace);
          }, limit, bytes, 1, name, 0, digest, 0, scratch == 0};
    }
    const auto compile_pack = [&] {
      if (ends.input.transposed && ends.input.lines >= 4 * complex_sector) {
        for (auto group = 4 * complex_sector; group > complex_sector; group /= 2) {
          if (ends.input.lines < 2 * group || ends.input.lines % group || ends.input.row_pitch % group ||
              local < 4 * 16 * 16 * group * complex_bytes_for(dtype)) continue;
          try {
            auto grouped = compile("pack", false, false, group);
            pack_group = group;
            return grouped;
          } catch (const std::exception &error) {
            if (trace_planning()) plan_event("grouped matrix input pack unavailable: %s", error.what());
          }
        }
      }
      // The wider input pack helps when the output rotation already owns a
      // full row. Preserve the measured pack for larger rotated rows.
      const bool single_row_tile = ends.output.transposed && ends.output.row_pitch == ends.output.lines &&
          ends.output.lines <= 32;
      const bool dense_standalone_real_input = real_in && ends.input.lines == 1 && ends.output.lines == 1 &&
          ends.input.row_pitch == input_width && ends.output.row_pitch == output_width;
      const bool dense_complex_batch = standalone && io == FourStepIO::Complex && lines >= cores;
      if (!ends.input.transposed &&
          (short_axis || single_row_tile || dense_standalone_real_input || dense_complex_batch ||
           wide_inverse_pack) && (!real_out || wide_inverse_pack) && pa >= 128 && b >= 128 &&
          local / (4 * complex_bytes_for(dtype)) >= 64 * 64) {
        try {
          return compile("pack", true);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("wide matrix input pack unavailable: %s", error.what());
        }
      }
      return compile("pack");
    };
    const bool try_direct_half_mix = !short_axis && tiled_mix && !real_out && !plane_accumulator &&
        !ends.input.transposed && a % 2 && pa >= 128 &&
        ((standalone && !ends.output.transposed && (lines >= cores || single_complex || paired_columns(a, b))) ||
         compact_plane);
    std::optional<V2CompiledKernel> pack;
    if (!try_direct_half_mix && !line_tile) pack.emplace(compile_pack());
    bool direct_half_mix = false;
    std::optional<V2CompiledKernel> grouped_finish;
    auto mix = [&] {
      // Both odd axes have disjoint positive and reflected bands. Reuse
      // the tile across independent rows, including a partial final group.
      if (try_direct_half_mix && standalone && lines > 1 && io == FourStepIO::Complex && b % 2 &&
          std::min(a, b) > 128 && local >= 3 * 128 * 128 * scalar_bytes) {
        try {
          // Reuse both projection tables longer when the batch can fill two waves.
          matrix_group = lines >= 2 * cores ? 2 * sector_words : sector_words;
          auto direct = compile("mix", false, false, 0, true);
          grouped_finish.emplace(compile("finish"));
          direct_half_mix = true;
          return direct;
        } catch (const std::bad_alloc &) {
          throw;
        } catch (const std::exception &error) {
          matrix_group = 1;
          if (trace_planning()) plan_event("grouped matrix bands unavailable: %s", error.what());
        }
      }
      if (try_direct_half_mix) {
        try {
          auto direct = compile("mix", false, false, 0, true);
          direct_half_mix = true;
          return direct;
        } catch (const std::bad_alloc &) {
          throw;
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("direct matrix half-spectrum mix unavailable: %s", error.what());
        }
      }
      if (half_rows && local >= 3 * 128 * 128 * scalar_bytes &&
          mix_rows > 64 && mix_rows <= 128) {
        try {
          return compile("mix", false, true);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("wide Hermitian matrix tile unavailable: %s", error.what());
        }
      }
      return compile("mix");
    }();
    if (!direct_half_mix && !pack && !line_tile) pack.emplace(compile_pack());
    auto finish = grouped_finish ? std::move(*grouped_finish) : compile("finish");
    std::optional<V2CompiledKernel> write, rotate, short_fft;
    std::shared_ptr<ConstantTable> short_roots;
    const bool short_matrix = short_axis && ends.output.transposed;
    if (short_matrix) {
      const auto short_length = ends.output.lines;
      const auto scratch_pitch = compact_stride / 2;
      const AxisPitch transposed{output_width, scratch_pitch, scratch_pitch * short_length, true};
      auto plan = compile_matrix_dft(short_length, direction, dtype, arch, output_width,
                                     FourStepIO::Complex, &init, true, &transposed);
      if (!plan) return {};
      short_fft.emplace(std::move(plan->first));
      short_roots = std::make_shared<ConstantTable>(std::move(plan->second));
    } else if (short_axis) {
      short_fft = compile("short_axis");
      std::vector<float> roots;
      const double sign = direction == "inverse" ? 1.0 : -1.0;
      append_expanded_axis_roots(roots, ends.output.lines, short_fft->tile_size, sign * 2.0 * kPi);
      short_roots = std::make_shared<ConstantTable>(upload_table(roots, &init));
    }
    if (compact_real) {
      write = compile("write");
    } else if (ends.output.transposed && !short_matrix) {
      write = compile("write");
      if (ends.output.row_pitch % (sector_bytes / (2 * scalar_bytes)) == 0 ||
          (ends.output.row_pitch % 2 && ends.output.lines == ends.output.row_pitch &&
           ends.output.lines <= 32)) {
        try {
          rotate = compile("rotate");
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("matrix FourStep output rotation unavailable: %s", error.what());
        }
      }
    }

    const std::array pack_grid{pack ? ceil_div(pa, pack->block_size) : 0,
                               pack ? ceil_div(mix_rows, pack->tile_size) : 0};
    const auto mix_frequencies = direct_half_mix ? a / 2 + 1 : a;
    // The grouped finish bounds its reduction by the true row count.
    // Skip tiles that would write only zeros beyond this interval.
    const auto produced_rows = matrix_group > 1 ? mix_rows : padded_mix_rows;
    const std::array mix_grid{ceil_div(2 * mix_frequencies, mix.tile_size),
                              ceil_div(produced_rows, mix.block_size)};
    if (compact_real && finish.tile_size != finish_columns) return {};
    const auto last_frequency = ceil_div(output_width, a);
    const std::array finish_grid{ceil_div(out_words * last_frequency, finish.tile_size),
                                 ceil_div(a, finish.block_size)};
    int64_t short_grid = 1;
    if (short_fft) {
      short_grid = short_matrix
          ? ceil_div(output_width, short_fft->kernel->batch_per_block) *
                ceil_div(ceil_power_of_two(2 * ends.output.lines), short_fft->tile_size)
          : ceil_div(output_width, short_fft->tile_size);
    }
    const auto output_plane_words = ends.output.plane_pitch * out_words;
    const auto write_grid = write
        ? ceil_div(output_plane_words + sector_bytes / scalar_bytes - 1, write->block_size) : 1;
    const std::array rotate_grid{
        rotate ? ceil_div(ends.output.lines, rotate->block_size) : 1,
        rotate ? ceil_div(output_width + sector_bytes / (2 * scalar_bytes) - 1, rotate->tile_size) : 1};
    const auto device_bytes = [](const V2CompiledKernel &compiled, int64_t blocks) {
      return PlaneSide::checked_product(static_cast<int64_t>(compiled.kernel->device_workspace_per_program()), blocks);
    };
    const auto device_per_line = std::max({
        pack ? ceil_div(device_bytes(*pack, pack_grid[0] * pack_grid[1]), pack_group) : 0,
        device_bytes(mix, mix_grid[0] * mix_grid[1]),
        device_bytes(finish, finish_grid[0] * finish_grid[1]),
        write ? ceil_div(device_bytes(*write, write_grid), ends.output.lines) : 0,
        rotate ? ceil_div(device_bytes(*rotate, rotate_grid[0] * rotate_grid[1]), ends.output.lines) : 0,
        short_fft ? ceil_div(device_bytes(*short_fft, short_grid), ends.output.lines) : 0});
    const auto bytes = plane_bytes + device_per_line + sector_bytes +
        (device_per_line ? workspace_alignment : 0);
    const auto line_limit = std::min({kV2MaxGridYZ, budget / bytes,
        max_grid_blocks() / std::max({ceil_div(pack_grid[0] * pack_grid[1], pack_group),
                                     mix_grid[0] * mix_grid[1], finish_grid[0] * finish_grid[1]}),
        (max_grid_blocks() / std::max({write_grid, rotate_grid[0] * rotate_grid[1], short_grid})) * ends.output.lines});
    if (line_limit < ends.input.lines) return {};

    auto first = line_tile ? line_projection() : basis(a, a, pa, pa, real_in, false);
    const auto phase_start = first.size();
    const auto phase_pitch = line_tile ? out_words * pa : direct_half_mix ? pa :
        plane_accumulator ? ceil_div(a, sector_words) * sector_words : a;
    const auto phase_words = phase_pitch * (line_tile ? pb : mix_rows);
    first.resize(phase_start + (direct_half_mix ? 4 : 2) * phase_words);
    const auto phase_stride = tiled_mix || line_tile ? 1 : 2;
    const auto imag_offset = tiled_mix || line_tile ? phase_words : 1;
    for (int64_t j = 0; j < mix_rows; ++j) {
      for (int64_t k = 0; k < a; ++k) {
        const auto phase = sign * 2.0 * kPi * (j * k) / length;
        const auto index = phase_start + (j * phase_pitch + k * (line_tile ? out_words : 1)) * phase_stride;
        first[index] = static_cast<float>(std::cos(phase));
        first[index + imag_offset] = static_cast<float>(std::sin(phase));
        if (line_tile && !real_out) {
          first[index + 1] = first[index];
          first[index + imag_offset + 1] = first[index + imag_offset];
        }
      }
    }
    if (direct_half_mix) {
      const auto columns = mix.tile_size / 2;
      const auto padded_frequencies = ceil_div(mix_frequencies, columns) * columns;
      // The reflected phase plane uses the same aligned load as the positive half.
      for (int64_t j = 0; j < mix_rows; ++j) {
        for (int64_t k = 0; k < padded_frequencies; ++k) {
          const auto reflected = a - k / columns * columns - columns + 1 + k % columns;
          const auto phase = sign * 2.0 * kPi * (j * reflected) / length;
          const auto index = phase_start + 2 * phase_words + j * pa + k;
          first[index] = static_cast<float>(std::cos(phase));
          first[index + phase_words] = static_cast<float>(std::sin(phase));
        }
      }
    }
    auto mix_roots = std::make_shared<ConstantTable>(upload_table(first, &init));
    // The grouped finish applies the same real basis to both input planes.
    auto finish_roots = std::make_shared<ConstantTable>(
        upload_table(basis(b, mix_rows, padded_mix_rows, pb, matrix_group > 1, real_out || line_tile), &init));
    for (const auto &table : {mix_roots, finish_roots, short_roots}) {
      if (table && table->owns_uncached_buffer()) {
        storage.tables.emplace_back([table](auto stream) { table->release_ordered(stream); });
      }
    }
    const auto name = "V2MatrixFourStep(" + std::to_string(a) + "x" + std::to_string(b) +
        (half_rows ? ", hermitian_half_rows=1" : "") +
        (pack ? ", pack=[" + pack->describe() + "]" : ", direct_input=1") +
        ", mix=[" + mix.describe() + "], finish=[" + finish.describe() +
        "]" + (write ? ", write=[" + write->describe() + "]" : "") +
        (rotate ? ", rotate=[" + rotate->describe() + "]" : "") +
        (short_fft ? ", short=[" + short_fft->describe() + "]" : "") + ")";
    auto fingerprints = json::array();
    if (pack) fingerprints.push_back(pack->launch_fingerprint());
    fingerprints.push_back(mix.launch_fingerprint());
    fingerprints.push_back(finish.launch_fingerprint());
    if (write) fingerprints.push_back(write->launch_fingerprint());
    if (rotate) fingerprints.push_back(rotate->launch_fingerprint());
    if (short_fft) fingerprints.push_back(short_fft->launch_fingerprint());
    return Slice4Axis{
        [pack = std::move(pack), mix = std::move(mix), finish = std::move(finish), write = std::move(write),
         rotate = std::move(rotate), short_fft = std::move(short_fft), mix_roots, finish_roots,
         short_roots, short_grid, pack_grid, pack_group, mix_grid, finish_grid, matrix_group,
         rotate_grid, first_plane, compact_stride, out_words, plane_bytes, device_per_line,
         persistent_grid, persistent_rotate, output = ends.output](auto stream, auto src, auto tmp,
                                                                    auto dst, auto count, auto) {
          const auto packed = (tmp + sector_bytes - 1) & ~adaptor::DevicePtr{sector_bytes - 1};
          const auto rotated = packed + count * first_plane * scalar_bytes;
          const auto workspace = device_per_line
              ? (packed + count * plane_bytes + workspace_alignment - 1) &
                  ~adaptor::DevicePtr{workspace_alignment - 1}
              : adaptor::DevicePtr{0};
          const auto nb = JitKernelArg::i32(static_cast<int32_t>(count));
          const auto zero = JitKernelArg::i64(0);
          const auto run = [&](const auto &kernel, const auto &grid, auto in, auto out,
                               const ConstantTable *roots = nullptr, int64_t group = 1) {
            std::vector<JitKernelArg> args{JitKernelArg::device(in), JitKernelArg::device(out)};
            if (roots) args.push_back(JitKernelArg::device(roots->get()));
            args.insert(args.end(), {nb, zero, zero});
            const auto batches = matrix_group > 1 ? ceil_div(count, group) : count / group;
            kernel.kernel->launch_args_with_workspace(stream, args, grid[0], grid[1], batches, workspace);
          };
          if (pack && persistent_grid) {
            const std::array args{JitKernelArg::device(src), JitKernelArg::device(packed), nb, zero, zero};
            pack->kernel->launch_args_with_workspace(stream, args, persistent_grid, 1, 1, workspace);
          } else if (pack) {
            run(*pack, pack_grid, src, packed, nullptr, pack_group);
          }
          run(mix, mix_grid, pack ? packed : src, rotated, mix_roots.get(), matrix_group);
          run(finish, finish_grid, rotated, write || short_fft ? packed : dst, finish_roots.get(), matrix_group);
          const auto planes = count / output.lines;
          if (short_fft) {
            const std::array args{JitKernelArg::device(packed), JitKernelArg::device(dst),
                                  JitKernelArg::device(short_roots->get()), nb, zero, zero};
            short_fft->kernel->launch_args_with_workspace(stream, args, short_grid, planes, 1, workspace);
          }
          if (!write) return;
          const auto rotate_launch = [&](auto in, auto out, auto plane_count) {
            const std::array args{JitKernelArg::device(in), JitKernelArg::device(out), nb, zero, zero};
            rotate->kernel->launch_args_with_workspace(stream, args,
                persistent_rotate ? persistent_grid : rotate_grid[0],
                persistent_rotate ? 1 : rotate_grid[1], persistent_rotate ? 1 : plane_count, workspace);
          };
          if (rotate) {
            if (output.row_pitch % (sector_bytes / (2 * scalar_bytes)) == 0 && dst % sector_bytes == 0) {
              rotate_launch(packed, dst, planes);
              return;
            }
            if (output.row_pitch % 2 && dst % (2 * scalar_bytes) == 0) {
              for (int64_t plane = 0; plane < planes; ++plane) {
                rotate_launch(packed + plane * output.lines * compact_stride * scalar_bytes,
                              dst + plane * output.plane_pitch * out_words * scalar_bytes, 1);
              }
              return;
            }
          }
          const auto samples = planes * output.plane_pitch;
          const auto lead = (dst % sector_bytes) / scalar_bytes;
          const std::array args{JitKernelArg::device(packed), JitKernelArg::device(dst), nb, zero, zero};
          write->kernel->launch_args_with_workspace(stream, args,
              persistent_grid ? persistent_grid : ceil_div(samples * out_words + lead, write->block_size),
              1, 1, workspace);
        }, line_limit, bytes, 2 + int(!direct_half_mix && !line_tile) +
            int(ends.output.transposed || short_axis || compact_real),
        name, 0, fingerprints.dump()};
  } catch (const std::exception &error) {
    if (trace_planning()) plan_event("matrix FourStep unavailable: %s", error.what());
    return {};
  }
}

class V2MatrixFourStepNode final : public CompiledRawNode {
 public:
  void enable_fixed_submission(int64_t batch, bool capture = true) {
    if (batch > 0 && batch <= axis_.line_limit / lines_per_batch_) {
      bound_batch_ = batch;
      submission_ = std::make_unique<SingleComplexSubmission>(capture);
    }
  }

  V2MatrixFourStepNode(int64_t input_pitch, int64_t output_pitch, Slice4Axis axis,
                       std::shared_ptr<Slice4Storage> storage, int64_t lines_per_batch = 1,
                       std::shared_ptr<CompiledRawNode> aliased = {})
      : input_pitch_(input_pitch), output_pitch_(output_pitch), lines_per_batch_(lines_per_batch),
        axis_(std::move(axis)), storage_(std::move(storage)), aliased_(std::move(aliased)) {}

  flagfftResult execute(adaptor::DevicePtr input, adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      if (input == output && aliased_) return aliased_->execute(input, output, ctx);
      const auto chunk = axis_.line_limit / lines_per_batch_;
      // With a persistent basis, one direct kernel only touches caller memory.
      // No scratch lease or per-call completion is needed. Aliases, split
      // inputs and plan-owned tables still require the ordered path below.
      if (input != output && axis_.disjoint_workspace_free && storage_->tables.empty() &&
          ctx.batch <= chunk && axis_.launches == 1) {
        axis_.launch(ctx.stream, input, 0, output, ctx.batch * lines_per_batch_, 0);
        return FLAGFFT_SUCCESS;
      }
      const auto bytes = static_cast<std::size_t>(
          std::min(ctx.batch, chunk) * lines_per_batch_ * axis_.scratch_per_line);
      if (submission_ && ctx.batch == bound_batch_ &&
          submission_->submit(input, output, ctx.stream, bytes, [&](auto tmp) {
            axis_.launch(ctx.stream, input, tmp, output, ctx.batch * lines_per_batch_, 0);
          })) return FLAGFFT_SUCCESS;
      const auto lease = storage_->workspace.acquire(ctx.stream, {bytes}, workspace_stream_id(ctx.stream));
      flagfftResult status;
      try {
        if (input == output && output_pitch_ > input_pitch_) {
          // The wider output footprint must not overwrite input in a later chunk.
          for (auto end = ctx.batch; end > 0;) {
            const auto count = std::min(end, chunk);
            end -= count;
            axis_.launch(ctx.stream, input + end * input_pitch_, lease.buffers[0].get(),
                         output + end * output_pitch_, count * lines_per_batch_, 0);
          }
          status = FLAGFFT_SUCCESS;
        } else {
          status = execute_chunks(input, output, ctx, chunk, input_pitch_, output_pitch_,
              [&](auto src, auto dst, const auto &sub) {
                axis_.launch(sub.stream, src, lease.buffers[0].get(), dst, sub.batch * lines_per_batch_, 0);
                return FLAGFFT_SUCCESS;
              });
        }
      } catch (...) {
        lease.completion.record(ctx.stream);
        throw;
      }
      lease.completion.record(ctx.stream);
      return status;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "[flagfft-v2] matrix FourStep execute failed: %s\n", error.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  std::string describe() const override { return axis_.description; }

 private:
  int64_t input_pitch_, output_pitch_, lines_per_batch_;
  Slice4Axis axis_;
  std::shared_ptr<Slice4Storage> storage_;
  std::shared_ptr<CompiledRawNode> aliased_;
  int64_t bound_batch_ = 0;
  std::unique_ptr<SingleComplexSubmission> submission_;
};

std::shared_ptr<CompiledRawNode> try_dense_matrix_fourstep(
    const FlagFFTPlanDesc &desc, FourStepIO io, const std::string &direction,
    const std::string &dtype, const json &caps, bool mixed_ct = false) {
  const auto length = desc.n[0];
  const bool real_inverse = io == FourStepIO::RealInverse;
  const bool real_forward = io == FourStepIO::RealForward;
  const auto input_width = real_inverse ? length / 2 + 1 : length;
  const auto output_width = real_forward ? length / 2 + 1 : length;
  if (desc.idist != input_width || desc.odist != output_width || !supports_vector_matrix_fourstep(dtype, caps) ||
      !adaptor::supports_ordered_memory()) return {};
  if (!mixed_ct && !real_forward && desc.batch > 1) {
    const auto capacity = caps.value("max_dynamic_shared_memory", int64_t{0}) / complex_bytes_for(dtype);
    if (real_inverse && length % 8 == 0 && !short_stacked_axes(length / 2, true, capacity).empty()) {
      if (auto node = try_packed_vector_dif(desc, true, dtype)) return node;
    }
    if (!real_inverse && !short_stacked_axes(length, false, capacity).empty()) {
      if (auto node = try_mixed_dif_chain(length, direction, dtype, desc.device_arch, desc.batch, caps))
        return node;
    }
  }
  const AxisPitch input{1, input_width, input_width, false};
  const AxisPitch output{1, output_width, output_width, false};
  const auto budget = workspace_budget(kFusedFourStepWorkspaceBytes) / Slice4Storage::kSlots;
  auto storage = std::make_shared<Slice4Storage>();
  adaptor::Stream init;
  auto axis = compile_matrix_fourstep_axis(length, {input, output}, io, direction, dtype,
      desc.device_arch, desc.batch, budget, caps, *storage, init, false, false, false, true, mixed_ct,
      mixed_ct ? MatrixAxisTiling::Line : MatrixAxisTiling::Default);
  if (!axis && mixed_ct && !factorize_v2(length).empty())
    axis = compile_matrix_fourstep_axis(length, {input, output}, io, direction, dtype,
        desc.device_arch, desc.batch, budget, caps, *storage, init, false, false, false, true, mixed_ct);
  if (!axis) return {};
  const auto elem_bytes = complex_bytes_for(dtype);
  const bool capture = axis->launches > 1;
  auto result = std::make_shared<V2MatrixFourStepNode>(input_width * (real_forward ? elem_bytes / 2 : elem_bytes),
      output_width * (real_inverse ? elem_bytes / 2 : elem_bytes), std::move(*axis), std::move(storage));
  if (mixed_ct || (io == FourStepIO::Complex && desc.batch == 1))
    result->enable_fixed_submission(desc.batch, capture);
  return result;
}

// The projection partitions output frequencies across blocks. Stage the
// source only on alias, and bind the matrix compiler's per-program scratch
// to the same ordered lease so no cleanup callback is needed.
std::shared_ptr<CompiledRawNode> try_dense_projection(
    const FlagFFTPlanDesc &desc, FourStepIO io, const std::string &direction, const std::string &dtype) {
  const auto n = desc.n[0];
  adaptor::Stream init;
  auto plan = compile_matrix_dft(n, direction, dtype, desc.device_arch, desc.batch, io, &init,
                                 false, nullptr, false, nullptr, true);
  if (!plan) return {};
  auto &[kernel, table] = *plan;
  auto storage = std::make_shared<Slice4Storage>();
  auto roots = std::make_shared<ConstantTable>(std::move(table));
  if (roots->owns_uncached_buffer())
    storage->tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
  const auto input = desc.idist * (io == FourStepIO::RealForward ? 4 : 8);
  const auto output = desc.odist * (io == FourStepIO::RealInverse ? 4 : 8);
  constexpr int64_t alignment = 512;
  const auto bytes = PlaneSide::checked_product(kernel.blocks_per_transform,
      static_cast<int64_t>(kernel.kernel->device_workspace_per_program()));
  const auto pack = kernel.kernel->batch_per_block;
  const auto scratch = input + alignment + bytes;
  const auto limit = std::min(workspace_budget() / scratch,
      max_grid_blocks() / kernel.blocks_per_transform * pack);
  if (limit < 1) return {};
  auto name = "V2MatrixDFT(n=" + std::to_string(n) + ", " + kernel.describe() + ")";
  Slice4Axis axis{
      [kernel = std::move(kernel), roots, input, bytes, in_dist = desc.idist, out_dist = desc.odist](
          auto stream, auto src, auto tmp, auto dst, auto count, auto) {
        if (src == dst) {
          adaptor::copy_device_to_device(tmp, src, input * count, stream);
          src = tmp;
          tmp += input * count;
        }
        const auto workspace = bytes ? (tmp + alignment - 1) & ~adaptor::DevicePtr{alignment - 1} : 0;
        launch_leaf(kernel, *roots, stream, src, dst, count, in_dist, out_dist, 1, 0, std::nullopt, workspace);
      }, limit, scratch, 1, std::move(name), 0, {}, 0, bytes == 0};
  auto result = std::make_shared<V2MatrixFourStepNode>(input, output, std::move(axis), std::move(storage));
  // A single projection reuses its allocation without a graph launch.
  result->enable_fixed_submission(desc.batch, false);
  return result;
}

// Dense plane and volume passes can rebase independent lines. Keep the
// full intermediate live and reuse only the per-tile scratch.
void tile_plane_axis(Slice4Axis &axis, const AxisEndpoints &ends, int64_t input_bytes,
                     int64_t output_bytes, int64_t scratch_budget) {
  const auto lines = ends.input.lines;
  auto tile = axis.line_limit;
  if (axis.scratch_per_line > 0) tile = std::min(tile, scratch_budget / axis.scratch_per_line);
  if (tile >= lines) return;
  if (tile < 1) throw std::invalid_argument("axis cannot fit one line in the workspace or grid");
  if (ends.output.lines != lines || ends.input.inner_lines || ends.output.inner_lines ||
      axis.completion_blocks) {
    throw std::invalid_argument("axis requires whole-plane submission");
  }
  const auto step = [](const AxisPitch &side, int64_t bytes) {
    return PlaneSide::checked_product(side.transposed ? 1 : side.row_pitch, bytes);
  };
  const auto in_step = step(ends.input, input_bytes);
  const auto out_step = step(ends.output, output_bytes);
  axis.tile_lines = tile;
  axis.launches = PlaneSide::checked_product(axis.launches, ceil_div(lines, tile));
  axis.description += ", tile_lines=" + std::to_string(tile);
  axis.source_digest += ":tile=" + std::to_string(tile);
  axis.launch = [submit = std::move(axis.launch), tile, in_step, out_step](
                    auto stream, auto src, auto scratch, auto dst, auto count, auto) {
    // Each tile starts at local line zero. The two endpoints can have
    // different pitches and scalar widths, notably at a real boundary.
    for (int64_t start = 0; start < count; start += tile) {
      submit(stream, src + start * in_step, scratch, dst + start * out_step,
             std::min(tile, count - start), 0);
    }
  };
}

Slice4Axis compile_staged_axis(int64_t length, const AxisEndpoints *endpoints, FourStepIO io,
                               const std::string &direction, const std::string &dtype,
                               const std::string &device_arch, Slice4Storage &storage, adaptor::Stream &init) {
  if (trace_planning()) plan_event("staged length=%ld direction=%s dtype=%s",
                                   long(length), direction.c_str(), dtype.c_str());
  std::vector<V2StockhamNode::Stage> stages;
  auto line_limit = int64_t{std::numeric_limits<int32_t>::max()};
  auto digest = json::array();
  int64_t span = 1;
  bool needs_roots = false;
  for (const auto radix : factorize_v2(length)) {
    const bool last = span * radix == length;
    json spec = {{"kind", "stockham_stage"}, {"length", length}, {"dtype", dtype},
                 {"direction", direction}, {"stage_span", span}, {"stage_radix", radix}};
    if (endpoints && span == 1) spec["input_axis"] = axis_spec(endpoints->input);
    if (endpoints && last) spec["output_axis"] = axis_spec(endpoints->output);
    if (!endpoints) spec["preflight_launch"] = true;
    if ((span == 1 || last) && io != FourStepIO::Complex) spec["stockham_real"] = true;
    auto compiled = compile_v2_kernel(spec, device_arch, V2Mode::Slice4);
    const auto blocks = ceil_div(length / radix, compiled.block_size);
    line_limit = std::min(line_limit, max_grid_blocks() / blocks);
    needs_roots |= compiled.requires_root_table;
    digest.push_back(compiled.launch_fingerprint());
    stages.push_back({radix, span, std::move(compiled)});
    span *= radix;
  }
  auto roots = std::make_shared<ConstantTable>();
  if (needs_roots) {
    *roots = build_root_table(length, direction, dtype, 0, &init);
    if (roots->owns_uncached_buffer())
      storage.tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
  }
  const auto bytes = length * complex_bytes_for(dtype);
  const auto count = static_cast<int64_t>(stages.size());
  // Internal convolution transforms can overwrite their own input on even
  // stages. External pitched inputs must remain read-only.
  const auto scratch = endpoints ? std::min(int64_t{2}, count - 1) * bytes : bytes;
  return {[stages = std::move(stages), roots, length, bytes, dense = !endpoints](
              auto stream, auto src, auto tmp, auto dst, auto lines, auto) {
            const auto initial = src;
            for (std::size_t i = 0; i < stages.size(); ++i) {
              const auto &stage = stages[i];
              const auto out = i + 1 == stages.size() ? dst :
                  dense ? (i % 2 ? initial : tmp) : tmp + (i % 2) * lines * bytes;
              std::vector<JitKernelArg> args{JitKernelArg::device(src), JitKernelArg::device(out)};
              if (stage.compiled.requires_root_table) args.push_back(JitKernelArg::device(roots->get()));
              args.push_back(JitKernelArg::i32(static_cast<int32_t>(lines)));
              args.push_back(JitKernelArg::i64(length));
              args.push_back(JitKernelArg::i64(length));
              stage.compiled.kernel->launch(stream, args,
                  ceil_div(lines * (length / stage.radix), stage.compiled.block_size), 1, 1);
              src = out;
            }
          }, line_limit, scratch, count, "Stockham(n=" + std::to_string(length) + ")", 0, digest.dump()};
}

// Only the chirp edges see the pitched layout. All interior passes alternate
// over two temporary complex planes supplied by the enclosing plan.
Slice4Axis compile_prime_axis_fallback(int64_t n, const AxisEndpoints &ends,
    const std::string &direction, const std::string &dtype, const std::string &arch,
    Slice4Storage &storage, adaptor::Stream &init, int64_t cyclic_finish_outer = 0) {
  const auto m = ceil_power_of_two(2 * n - 1);
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto resident = dtype == "complex64" && caps.value("warp_size", int64_t{32}) == 1 &&
      !caps.value("supports_packed_u64_io", true) && has_single_cta_leaf(m) &&
      m <= local / (12 * complex_bytes_for(dtype));
  const auto edge = [&](const char *kind, const char *side, const AxisPitch *pitch, bool table = false,
                        bool wide_rows = false, bool flat_finish = false) {
    json spec = {{"kind", kind}, {"length", pitch ? n : m}, {"conv_length", m},
                 {"direction", direction}, {"dtype", dtype}, {"preflight_launch", true}};
    if (pitch) spec[side] = axis_spec(*pitch);
    // The convolution tiles share the same set of resident FFT lines.
    if (resident && (!pitch || wide_rows)) spec["batch_hint"] = ends.input.lines;
    if (table) spec["bluestein_chirp_table"] = true;
    if (flat_finish) {
      spec["bluestein_flat_complex_finish"] = true;
      if (cyclic_finish_outer) spec["bluestein_cyclic_finish_outer"] = cyclic_finish_outer;
    }
    return compile_v2_kernel(spec, arch, V2Mode::Slice4);
  };
  const auto boundary = [&](const char *kind, const char *side, const AxisPitch &pitch) {
    if (resident) {
      const bool tiled_finish = std::string_view(kind) == "bluestein_finish" && pitch.transposed &&
          !pitch.inner_lines && pitch.row_pitch == pitch.lines && pitch.lines % 4 == 0 &&
          pitch.plane_pitch == pitch.lines * n;
      if ((!pitch.transposed || tiled_finish) && ends.input.lines > 1) {
        try {
          return edge(kind, side, &pitch, true, true);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("wide row chirp unavailable: %s", error.what());
        }
      }
      try {
        return edge(kind, side, &pitch, true);
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("tabulated row chirp unavailable: %s", error.what());
      }
    }
    return edge(kind, side, &pitch);
  };
  auto prepare = boundary("bluestein_prepare", "input_axis", ends.input);
  bool flat_finish = resident && n % (32 / complex_bytes_for(dtype)) != 0 &&
      ends.output.lines > 1 && !ends.output.transposed && !ends.output.inner_lines &&
      ends.output.row_pitch == n && ends.output.plane_pitch == ends.output.lines * n;
  auto finish = [&] {
    if (cyclic_finish_outer) {
      if (!resident) throw std::invalid_argument("cyclic chirp finish requires a resident convolution");
      flat_finish = true;
      return edge("bluestein_finish", "output_axis", &ends.output, true, true, true);
    }
    if (flat_finish) {
      try {
        return edge("bluestein_finish", "output_axis", &ends.output, true, true, true);
      } catch (const std::exception &error) {
        flat_finish = false;
        if (trace_planning()) plan_event("flat row chirp unavailable: %s", error.what());
      }
    }
    return boundary("bluestein_finish", "output_axis", ends.output);
  }();
  auto product = edge("bluestein_pointwise", nullptr, nullptr);
  auto chirp = std::make_shared<ConstantTable>();
  if (prepare.requires_root_table || finish.requires_root_table) {
    *chirp = build_bluestein_chirp(n, direction, &init);
    if (chirp->owns_uncached_buffer()) {
      storage.tables.emplace_back([chirp](auto stream) { chirp->release_ordered(stream); });
    }
  }
  const auto fft = [&](const char *dir) -> Slice4Axis {
    if (resident) {
      try {
        const bool structured = m * complex_bytes_for(dtype) > local / 24;
        auto leaf = compile_v2_kernel(
            {{"kind", "leaf_c2c"}, {"length", m}, {"direction", dir}, {"dtype", dtype},
             {"batch_hint", ends.input.lines}, {"preflight_launch", true},
             {"vector_structured_axis", structured}, {"vector_expanded_roots", structured}}, arch, V2Mode::Slice4);
        auto roots = std::make_shared<ConstantTable>(build_leaf_roots(leaf, m, dir, dtype, &init));
        if (roots->owns_uncached_buffer())
          storage.tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
        auto digest = leaf.launch_fingerprint().dump();
        auto name = "Leaf(n=" + std::to_string(m) + ", " + leaf.describe() + ")";
        const auto limit = max_grid_blocks() * leaf.kernel->batch_per_block;
        return {[leaf = std::move(leaf), roots, m](auto stream, auto src, auto, auto dst, auto count, auto) {
                  launch_leaf(leaf, *roots, stream, src, dst, count, m, m);
                }, limit, 0, 1, std::move(name), 0, std::move(digest)};
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("resident axis convolution unavailable: %s", error.what());
      }
    }
    return compile_staged_axis(m, nullptr, FourStepIO::Complex, dir, dtype, arch, storage, init);
  };
  auto forward = fft("forward");
  auto inverse = fft("inverse");
  const auto blocks = std::max({ceil_div(m, prepare.block_size), ceil_div(m, product.block_size),
                                ceil_div(n + int64_t{flat_finish} * 4, finish.block_size)});
  const auto index_limit = cyclic_finish_outer ? std::numeric_limits<int32_t>::max() / (2 * n) - 1
                                               : kV2MaxGridYZ;
  const auto limit = std::min({kV2MaxGridYZ, max_grid_blocks() / blocks,
                              forward.line_limit, inverse.line_limit, index_limit});
  if (limit < 1) throw std::invalid_argument("axis convolution exceeds the grid limit");
  const auto bytes = PlaneSide::checked_product(m, complex_bytes_for(dtype));
  auto spectrum = std::make_shared<ConstantTable>(bluestein_spectrum(n, m, direction, dtype, &init));
  if (spectrum->owns_uncached_buffer()) {
    storage.tables.emplace_back([spectrum](auto stream) { spectrum->release_ordered(stream); });
  }
  const auto count = 3 + forward.launches + inverse.launches;
  const auto desc = "Bluestein(n=" + std::to_string(n) + ", conv=" + std::to_string(m) +
                    ", planes=2, prepare=[" + prepare.describe() + "], forward=" + forward.description +
                    ", product=[" + product.describe() + "], inverse=" + inverse.description +
                    ", finish=[" + finish.describe() + "])";
  auto digest = json::array({prepare.launch_fingerprint(), forward.source_digest,
      product.launch_fingerprint(), inverse.source_digest, finish.launch_fingerprint()}).dump();
  return {[n, m, bytes, spectrum, chirp, flat_finish,
           prepare = std::move(prepare), product = std::move(product),
           finish = std::move(finish), forward = std::move(forward), inverse = std::move(inverse)](
              auto stream, auto src, auto data, auto dst, auto lines, auto) {
            auto spare = data + PlaneSide::checked_product(lines, bytes);
            const auto nb = JitKernelArg::i32(static_cast<int32_t>(lines));
            const auto transform = [&](const Slice4Axis &axis) {
              const bool odd = axis.launches % 2 != 0;
              axis.launch(stream, data, spare, odd ? spare : data, lines, 0);
              if (odd) std::swap(data, spare);
            };
            const auto edge_args = [&](const V2CompiledKernel &edge, auto in, auto out,
                                       int64_t in_dist, int64_t out_dist) {
              std::vector<JitKernelArg> args{JitKernelArg::device(in), JitKernelArg::device(out)};
              if (edge.requires_root_table) args.push_back(JitKernelArg::device(chirp->get()));
              args.push_back(nb);
              args.push_back(JitKernelArg::i64(in_dist));
              args.push_back(JitKernelArg::i64(out_dist));
              return args;
            };
            prepare.kernel->launch(stream, edge_args(prepare, src, data, n, m),
                                    ceil_div(m, prepare.block_size), lines, 1);
            transform(forward);
            product.kernel->launch(stream, {JitKernelArg::device(data), JitKernelArg::device(spectrum->get()),
                JitKernelArg::device(data), nb}, ceil_div(m, product.block_size), lines, 1);
            transform(inverse);
            const auto finish_blocks = flat_finish
                ? ceil_div(2 * lines * n + (dst % 32) / sizeof(float), 2 * finish.block_size)
                : ceil_div(n, finish.block_size);
            finish.kernel->launch(stream, edge_args(finish, data, dst, m, n),
                                   finish_blocks, flat_finish ? 1 : ceil_div(lines, finish.kernel->batch_per_block), 1);
          }, limit, PlaneSide::checked_product(2, bytes), count, desc, 0, std::move(digest)};
}

// A pitched real leaf can lower to scalar DIF even for a dense input
// (the other endpoint may be transposed). Budget the lowered recurrence,
// not just its input and output. Aligned direct stores have required up
// to 68 complex tiles including indices and masks. Leave room for
// alignment. Packed edges use a half-length FFT and reflected bins.
constexpr bool fits_pitched_real_leaf(int64_t leaf_length, int64_t local_bytes,
                                      int64_t elem_bytes, bool direct) {
  const auto tiles = direct ? 72 : 24;
  return leaf_length <= local_bytes / elem_bytes / tiles;
}

// Packed binary rows need a full sector of Nyquist bins on the
// rotating side. An odd digit already has room for that extra bin.
bool vector_axis_real_pair(int64_t length, bool inverse, const AxisPitch &spectrum,
                           int64_t local, int64_t bytes) {
  const auto half = length / 2;
  if (length % 2 || !fits_pitched_real_leaf(half, local, bytes, false) ||
      (inverse && half > local / (48 * bytes))) return false;
  const auto capacity = vector_axis_capacity(half, local, bytes, false);
  const auto sector = 32 / bytes;
  return capacity && (!is_pow2(half) ||
      (spectrum.transposed && capacity >= sector && spectrum.lines % sector == 0 &&
       spectrum.row_pitch % sector == 0));
}

Slice4Axis compile_slice4_axis(int64_t length, const AxisEndpoints &endpoints, FourStepIO io,
                              const std::string &direction, const std::string &dtype,
                              const FlagFFTPlanDesc &desc, Slice4Storage &storage,
                              adaptor::Stream &init, bool signal, bool full_real_forward = false,
                              int64_t batch_lines_override = 0, bool cyclic_store = false,
                              bool expanded_column_roots = false,
                              bool volume_rotation = false, bool dense_volume_axis = false,
                              bool volume_strips = false, bool subwave_columns = false) {
  const auto lines = batch_lines_override > 0
      ? batch_lines_override
      : PlaneSide::checked_product(endpoints.input.lines, desc.batch);
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto dir = io == FourStepIO::RealInverse;
  if (length == 1 && io != FourStepIO::Complex) {
    const auto kind = dir ? "complex_to_real" : "real_to_complex";
    auto kernel = compile_v2_kernel(
        {{"kind", kind}, {"length", length}, {"direction", direction}, {"dtype", dtype},
         {"batch_hint", lines}, {"input_axis", axis_spec(endpoints.input)},
         {"output_axis", axis_spec(endpoints.output)}},
        desc.device_arch, V2Mode::Slice4);
    const auto limit = std::min<int64_t>(std::numeric_limits<int32_t>::max(),
                                         max_grid_blocks() * kernel.block_size);
    const auto name = kernel.describe();
    auto digest = kernel.launch_fingerprint().dump();
    return {[kernel = std::move(kernel)](auto stream, auto src, auto, auto dst, auto count, auto) {
              std::vector<JitKernelArg> args {JitKernelArg::device(src), JitKernelArg::device(dst),
                                            JitKernelArg::i32(static_cast<int32_t>(count)),
                                            JitKernelArg::i64(0), JitKernelArg::i64(0)};
              kernel.kernel->launch(stream, args, ceil_div(count, kernel.block_size), 1, 1);
            }, limit, 0, 1, name, 0, std::move(digest)};
  }
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto wave = caps.value("warp_size", int64_t{32});
  const auto cores = caps.value("multiprocessor_count", int64_t{64});
  const auto register_bytes = caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto aligned_lines = std::gcd(
      endpoints.input.inner_lines ? endpoints.input.inner_lines : endpoints.input.lines,
      endpoints.output.inner_lines ? endpoints.output.inner_lines : endpoints.output.lines);
  // For densely packed volume rows a full real-input butterfly avoids the
  // Hermitian partner exchange while keeping the rotated stores coalesced.
  const bool dense_real_wave = io == FourStepIO::RealForward && !signal &&
      desc.rank == 3 && wave > 32 && dtype == "complex64" && is_pow2(length) &&
      length >= wave * 2 && length <= wave * register_bytes / (4 * elem_bytes) &&
      lines >= wave * cores && aligned_lines % (64 / elem_bytes) == 0 &&
      !endpoints.input.transposed && endpoints.output.transposed &&
      caps.value("supports_wave_gather", false) && caps.value("supports_fast_trig", false) &&
      caps.value("supports_tle_smem", false) && caps.value("supports_packed_u64_io", false);
  const char *boundary = "none";
  int64_t leaf_length = length;
  const bool wide_plane = desc.rank == 2 && wide_plane_exchange(caps);
  const bool explicit_plane = desc.rank == 2 && supports_sector_stockham(caps);
  const bool columns = endpoints.input.transposed && endpoints.output.transposed;
  // Each lane resolves its own plane and row from the logical line,
  // including the masked tail of an odd Hermitian spectrum.
  constexpr int64_t sector_bytes = kColumnSectorBytes;
  // A lane group covers consecutive columns. Amortize non-binary
  // masks over a second sector when the line grid is dense enough.
  const bool indexed_plane = desc.rank == 2 && wide_register_only_exchange(caps);
  // A forward transform exposes the unpadded half spectrum on
  // its store edge. Keep the producer pitch for full-bank gathers.
  const bool complex_plane = !desc.real_input && !desc.real_output;
  // A packed binary edge has a natural real pitch. Give the odd
  // spectrum terminal a masked sector on both global accesses.
  const bool sector_pair = desc.rank == 2 && !complex_plane && is_pow2(desc.n[1]) &&
      columns && lines >= 2 * cores;
  const bool indexed_leaf = indexed_plane && (!desc.real_input || sector_pair);
  const auto alignment = columns && (explicit_plane || indexed_leaf || wide_plane)
      ? (explicit_plane ? 2 : 1) * sector_bytes / elem_bytes : aligned_lines;
  // A contiguous row with bank gathers needs only a paired vector
  // at its producer edge. Its Hermitian tail is already masked.
  auto access = MixedAxisAccess::Aligned;
  if (!columns && (indexed_plane || explicit_plane || wide_plane)) access = MixedAxisAccess::PairedRow;
  if (indexed_leaf && columns && (complex_plane || sector_pair) && lines >= 2 * cores) {
    access = MixedAxisAccess::GatherColumns;
  }
  const auto axis_length = io == FourStepIO::Complex ? length : length / 2;
  const bool pitched = endpoints.input.transposed || endpoints.output.transposed;
  auto compact = desc.rank == 2 && (io == FourStepIO::Complex || length % 2 == 0)
      ? compact_mixed_axis(axis_length, elem_bytes, caps, pitched ? alignment : 1, access)
      : ResidentStockhamAxis{};
  if (sector_pair && indexed_plane && desc.real_output && compact.pack &&
      compact.factors.front() <= register_bytes / (2 * elem_bytes)) {
    // The inverse edge must fetch the user's odd row pitch. Keep
    // a single gather if the widest digit already fits with its bank.
    compact = compact_mixed_axis(axis_length, elem_bytes, caps, alignment);
  }
  if (wide_plane && compact.pack) {
    if (compact.factors.size() >= 4 && register_bytes / (2 * elem_bytes) >= 16) {
      auto fused = compact_mixed_axis(axis_length, elem_bytes, caps, pitched ? alignment : 1, access,
                                     register_bytes / (2 * elem_bytes));
      if (fused.pack && fused.factors.size() < compact.factors.size()) compact = std::move(fused);
    }
    // Pack one sector of columns, keeping space for two double-buffered
    // tiles. A natural row already has contiguous access in both directions.
    const auto tile = ceil_power_of_two(axis_length) * elem_bytes;
    const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
    while (compact.pack > 1 && (!columns || compact.pack * tile > local / 4)) compact.pack /= 2;
  }
  if (compact.pack && explicit_plane && (columns || io == FourStepIO::Complex ||
      (!endpoints.input.transposed && !endpoints.output.transposed))) {
    const auto tile_bytes = ceil_power_of_two(axis_length) * elem_bytes;
    if (columns && elem_bytes > static_cast<int64_t>(sizeof(uint64_t)) && compact.factors.size() >= 4) {
      // Wide twiddle chains consume multiple live tiles. Limit codelet
      // width when a padded digit overflows the per-thread budget.
      const auto budget = register_bytes / (2 * elem_bytes);
      if (compact.factors.front() > budget) {
        auto smaller = compact_mixed_axis(axis_length, elem_bytes, caps, alignment, access, budget);
        if (smaller.pack && smaller.factors.size() <= compact.factors.size()) compact = std::move(smaller);
      }
    }
    // With interleaved columns a full sector is worth a second tile
    // even if a single block occupies more than a quarter of the SM.
    const auto shared_bytes = caps.value("max_dynamic_shared_memory", int64_t{0});
    const auto live_digit = 2 * compact.factors.front() * elem_bytes;
    const auto resident_lines = shared_bytes / ((columns ? 2 : 4) * tile_bytes);
    // A packed inverse needs both intermediates until the spectrum
    // has been paired. If the widest codelet exceeds the live budget,
    // preserve the original pitch unless two blocks can overlap.
    const bool paired_load = desc.real_output && columns && live_digit > register_bytes;
    if (paired_load && (lines / compact.pack < 2 * cores ||
        tile_bytes * compact.pack > shared_bytes / 4)) {
      compact = compact_mixed_axis(axis_length, elem_bytes, caps, aligned_lines);
    }
    while (compact.pack > 1 && (compact.pack > resident_lines ||
           (elem_bytes * compact.pack > sector_bytes &&
            (live_digit > register_bytes || lines < 2 * compact.pack * cores ||
             compact.pack * tile_bytes > shared_bytes / 4)))) {
      compact.pack /= 2;
    }
  }
  if (io != FourStepIO::Complex && length % 2 == 0 && (compact.pack || has_single_cta_leaf(length / 2))) {
    const bool direct = !compact.pack && !dir && !dense_volume_axis &&
        (full_real_forward || dense_real_wave || use_full_real_forward(length, dtype));
    leaf_length = direct ? length : length / 2;
    boundary = dir ? "packed_c2r" : direct ? "packed_r2c_direct" : "packed_r2c";
  }
  const auto local_bytes = caps.value("max_dynamic_shared_memory", int64_t{49152});
  const auto in_width = dir ? length / 2 + 1 : length;
  const auto out_width = io == FourStepIO::RealForward ? length / 2 + 1 : length;
  const auto dense = [](const AxisPitch &axis, int64_t width) {
    return !axis.transposed && !axis.inner_lines && axis.row_pitch >= width &&
           axis.plane_pitch == axis.lines * axis.row_pitch;
  };
  const auto vector_cores = caps.value("multiprocessor_count", int64_t{1});
  const bool binary_real_matrix = desc.rank == 2 && io != FourStepIO::Complex && is_pow2(length) &&
      is_pow2(desc.n[0]) && length <= local_bytes / (64 * elem_bytes) &&
      desc.n[0] <= local_bytes / (32 * elem_bytes) &&
      desc.n[0] > local_bytes / (6 * elem_bytes) / length &&
      lines >= 2 * vector_cores;
  const bool mixed_matrix = !is_pow2(length) && length >= 8 && length <= 512 &&
      !endpoints.input.inner_lines && !endpoints.output.inner_lines &&
      !endpoints.input.valid_inner_lines && !endpoints.output.valid_inner_lines &&
      (lines >= vector_cores || (io == FourStepIO::RealInverse && endpoints.input.transposed)) &&
      endpoints.input.lines == endpoints.output.lines;
  const bool mapped = mixed_matrix && (endpoints.input.transposed || endpoints.output.transposed ||
      !dense(endpoints.input, in_width) || !dense(endpoints.output, out_width));
  if (!signal && wave == 1 && (mixed_matrix ||
      (binary_real_matrix && dense(endpoints.input, in_width) && dense(endpoints.output, out_width)))) {
    if (auto plan = compile_matrix_dft(length, direction, dtype, desc.device_arch, lines, io, &init,
                                       true, nullptr, binary_real_matrix, mapped ? &endpoints : nullptr)) {
      auto &[kernel, table] = *plan;
      auto roots = std::make_shared<ConstantTable>(std::move(table));
      if (roots->owns_uncached_buffer()) {
        storage.tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
      }
      const auto limit = std::min<int64_t>(std::numeric_limits<int32_t>::max(),
          (max_grid_blocks() / kernel.blocks_per_transform) * kernel.kernel->batch_per_block);
      // The plan's ordered scratch is shared between sequential axes. Bound
      // the last partial block and align the matrix workspace within it.
      const auto pack = kernel.kernel->batch_per_block;
      const auto bytes = PlaneSide::checked_product(kernel.blocks_per_transform,
          static_cast<int64_t>(kernel.kernel->device_workspace_per_program()));
      constexpr int64_t alignment = 512;
      const auto rows = endpoints.input.lines;
      const auto plane = PlaneSide::checked_product(ceil_div(rows, pack), bytes);
      const auto scratch = bytes ? ceil_div(plane + alignment - 1, rows) : 0;
      auto name = "MatrixLeaf(n=" + std::to_string(length) + ", " + kernel.describe() + ")";
      auto digest = kernel.launch_fingerprint().dump();
      // A transposed matrix tile cannot span the end of a plane.
      // Keep its tail masked and use the second grid dimension for planes.
      const auto line_limit = mapped ? std::min(limit, std::min(rows, limit) * kV2MaxGridYZ) : limit;
      return {[kernel = std::move(kernel), roots, rows, scratch, mapped,
               in_pitch = endpoints.input.row_pitch, out_pitch = endpoints.output.row_pitch](
                  auto stream, auto src, auto tmp, auto dst, auto count, auto) {
                // An axis split below one plane may not own a full workspace.
                const auto buffer = scratch && count % rows == 0
                    ? (tmp + alignment - 1) & ~adaptor::DevicePtr{alignment - 1} : 0;
                if (mapped && count > rows && count % rows)
                  throw std::invalid_argument("matrix projection spans a partial plane");
                const auto planes = mapped && count > rows ? count / rows : 1;
                launch_leaf(kernel, *roots, stream, src, dst, count / planes, in_pitch, out_pitch,
                            planes, 0, std::nullopt, buffer);
              }, line_limit, scratch, 1, std::move(name), 0, std::move(digest)};
    }
  }
  if (!signal && wave == 1 && !is_pow2(length) && length > local_bytes / (96 * elem_bytes) &&
      length <= kMaxPower2LeafLength && !factorize_v2(length).empty()) {
    if (auto axis = compile_matrix_fourstep_axis(length, endpoints, io, direction, dtype, desc.device_arch,
          lines, workspace_budget() / Slice4Storage::kSlots, caps, storage, init,
          false, false, false, false, true)) return std::move(*axis);
  }
  const auto vector_limit = local_bytes / (16 * elem_bytes);
  // Apply this before JIT for both the requested and the alias plan.
  // Oversized rows continue to the pitched FourStep / staged paths below.
  const bool real_plane = desc.rank == 2 && io != FourStepIO::Complex;
  const bool budgeted = wave > 1 ||
      ((is_pow2(leaf_length) ? leaf_length <= vector_limit : leaf_length <= vector_limit / 4) &&
       (!real_plane || fits_pitched_real_leaf(leaf_length, local_bytes, elem_bytes,
                                              leaf_length == length)));
  if (budgeted && (compact.pack || (io == FourStepIO::Complex && (length == 1 || has_single_cta_leaf(length))) ||
      std::string_view(boundary) != "none")) {
    json spec{{"kind", "leaf_c2c"}, {"length", leaf_length}, {"direction", direction}, {"dtype", dtype},
         {"factors", factorize_v2(leaf_length)}, {"batch_hint", lines}, {"real_boundary", boundary},
         {"input_axis", axis_spec(endpoints.input)}, {"output_axis", axis_spec(endpoints.output)},
         {"completion_signal", signal}, {"volume_rotation", volume_rotation}};
    if (desc.rank == 2 && io != FourStepIO::Complex) spec["real_plane_edge"] = true;
    if (wide_plane && io == FourStepIO::Complex && leaf_length > wave &&
        leaf_length <= 4 * wave && !is_pow2(leaf_length)) {
      spec["compact_plane_axis"] = true;
    }
    if (wide_plane && !pitched && io == FourStepIO::Complex && leaf_length % wave == 0) {
      spec["natural_plane_row"] = true;
    }
    if (wide_plane && columns && io == FourStepIO::Complex && length >= 4 * wave &&
        length <= local_bytes / (4 * sector_bytes)) {
      spec["mixed_plane_columns"] = true;
    }
    if ((explicit_plane || indexed_plane) && io == FourStepIO::Complex &&
        endpoints.output.transposed && is_pow2(length)) {
      const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
      const bool binary_tile = is_pow2(desc.n[1]) && endpoints.input.lines >= 2 * cores &&
          length >= 4 * wave && (explicit_plane ? length <= 16 * wave : length <= local / (2 * sector_bytes));
      // A wide row produced by a narrow register DIF scatters individual
      // words. Pair the output digits when the consumer is a resident leaf.
      const bool packed_row = indexed_plane && !endpoints.input.transposed &&
          length * elem_bytes >= wave * register_bytes / 2 && lines >= cores &&
          compact_mixed_axis(desc.n[0], elem_bytes, caps).pack;
      const bool complex_tile = complex_plane &&
          (packed_row || (columns && (binary_tile || compact_mixed_axis(desc.n[1], elem_bytes, caps).pack)));
      const bool packed_spectrum = !complex_plane && (explicit_plane || indexed_leaf) && columns && length >= 4 * wave &&
          (!explicit_plane || desc.real_input || endpoints.input.lines >= 2 * cores) &&
          length <= local / (2 * sector_bytes) && desc.n[1] % 2 == 0 &&
          (compact_mixed_axis(desc.n[1] / 2, elem_bytes, caps).pack ||
           (explicit_plane && desc.rank == 2 && is_pow2(desc.n[1]) && length <= local / (4 * sector_bytes) &&
            desc.n[1] >= 8 * wave && desc.n[1] / 2 <= wave * register_bytes / elem_bytes));
      if (complex_tile || packed_spectrum) spec["mixed_plane_columns"] = true;
    }
    if (volume_strips) spec["volume_strips"] = true;
    if (subwave_columns) spec["subwave_columns"] = true;
    if (dense_volume_axis) {
      spec["dense_volume_axis"] = true;
      spec["preflight_launch"] = true;
    }
    if (cyclic_store) {
      spec["vector_structured_axis"] = true;
      if (io == FourStepIO::Complex || desc.rank == 3) spec["vector_expanded_roots"] = true;
      spec["preflight_launch"] = true;
    }
    auto kernel = [&] {
      if (compact.pack) {
        if (dir) std::reverse(compact.factors.begin(), compact.factors.end());
        // A single strided gather has no neighboring column to
        // coalesce. Once the grid can populate a full block of waves
        // per core, keep the lane order and avoid the digit shuffle.
        const auto bank_threads = std::min(int64_t{512}, caps.value("max_threads_per_block", int64_t{0}));
        const bool dense_single = columns && compact.pack == 1 && lines / cores >= bank_threads / wave;
        if ((columns && (explicit_plane || wide_plane)) || (endpoints.output.transposed && indexed_leaf && !dense_single)) {
          spec["mixed_plane_columns"] = true;
        }
        return compile_resident_stockham(spec, compact, desc.device_arch, V2Mode::Slice4);
      }
      if (expanded_column_roots) {
        auto expanded = spec;
        expanded["vector_structured_axis"] = true;
        expanded["vector_expanded_roots"] = true;
        expanded["preflight_launch"] = true;
        try {
          return compile_v2_kernel(expanded, desc.device_arch, V2Mode::Slice4);
        } catch (const std::runtime_error &error) {
          if (trace_planning()) plan_event("expanded column leaf unavailable: %s", error.what());
        }
      }
      return compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
    }();
    if (cyclic_store && (io == FourStepIO::Complex || desc.rank == 3
        ? !kernel.vector_expanded_roots : !kernel.vector_io)) {
      throw std::invalid_argument("cyclic vector store is unavailable for this layout");
    }
    auto roots = std::make_shared<ConstantTable>();
    if (kernel.requires_root_table) {
      *roots = build_leaf_roots(kernel, length, direction, dtype, &init);
      if (roots->owns_uncached_buffer()) {
        storage.tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
      }
    }
    const auto limit = std::min<int64_t>(std::numeric_limits<int32_t>::max(),
                                         max_grid_blocks() * kernel.kernel->batch_per_block);
    const auto name = "Leaf(n=" + std::to_string(length) + ", " + kernel.describe() + ")";
    // The terminal leaf barriers before releasing one completion per block,
    // including when several waves share a 2D block.
    const bool block_completion = desc.n.size() == 2 || kernel.kernel->num_warps == 1;
    const auto blocks = signal && block_completion && kernel.outer_pack == 1 &&
        kernel.blocks_per_transform == 1 && lines <= limit
        ? ceil_div(lines, kernel.kernel->batch_per_block) : 0;
    auto source_digest = kernel.source_digest + ":" + std::to_string(kernel.kernel->num_warps) +
                         ":" + std::to_string(kernel.kernel->num_stages);
    return {[kernel = std::move(kernel), roots, signal](auto stream, auto src, auto, auto dst,
                                                       auto count, auto completion) {
              launch_leaf(kernel, *roots, stream, src, dst, count, 0, 0, 1, 0,
                          signal ? std::optional{completion} : std::nullopt);
            }, limit, 0, 1, name, blocks, std::move(source_digest)};
  }
  if (io != FourStepIO::RealInverse && !signal) {
    if (auto node = try_vector_dif(length, direction, dtype, desc.device_arch, V2Mode::Slice4,
                                   &endpoints, io == FourStepIO::RealForward)) {
      return {[node](auto stream, auto src, auto scratch, auto dst, auto count, auto) {
                node->launch_mapped(stream, src, scratch, dst, count);
              }, std::min(kV2MaxGridYZ, node->outer_limit(1)), 2 * length * elem_bytes,
              node->launches(), node->describe(), 0, node->source_digest()};
    }
  }
  const auto split = fused_fourstep_split(length, elem_bytes, lines);
  if (split.row != 0) {
    std::shared_ptr<V2FusedFourStepNode> node;
    try {
      node = compile_fused_four_step(split, direction, dtype, desc.device_arch, lines, io,
                                     false, &endpoints, &init, false, false, false, desc.n.size() == 2);
    } catch (const std::runtime_error &error) {
      std::fprintf(stderr, "[flagfft-v2] fused pitched axis unavailable: %s\n", error.what());
      return compile_staged_axis(length, &endpoints, io, direction, dtype, desc.device_arch, storage, init);
    }
    if (node->owns_uncached_tables()) {
      storage.tables.emplace_back([node](auto stream) { node->release_tables(stream); });
    }
    const auto name = std::string(io == FourStepIO::Complex ? "FourStep" : "RealFourStep") +
                      "(n=" + std::to_string(length) + ", " + node->axis_description() + ")";
    return {[node](auto stream, auto src, auto scratch, auto dst, auto count, auto) {
              node->launch_axes(stream, src, scratch, dst, 0, 0, count);
            }, node->line_limit(), node->scratch_per_line(), 2, name, 0, node->axis_source_digest()};
  }
  if (!factorize_v2(length).empty()) {
    return compile_staged_axis(length, &endpoints, io, direction, dtype, desc.device_arch, storage, init);
  }
  FlagFFTPlanDesc axis = desc;
  axis.n = {length};
  axis.batch = lines;
  std::shared_ptr<V2PrimeNode> node;
  try {
    node = compile_prime(axis, io, direction, dtype, 0, &endpoints);
  } catch (const PrimeCapacityError &) {
    if (io != FourStepIO::Complex || !adaptor::supports_ordered_memory()) throw;
    return compile_prime_axis_fallback(length, endpoints, direction, dtype, desc.device_arch, storage, init);
  }
  if (node->owns_uncached_tables()) {
    storage.tables.emplace_back([node](auto stream) { node->release_tables(stream); });
  }
  return {[node](auto stream, auto src, auto scratch, auto dst, auto count, auto) {
            node->launch_lines(stream, src, scratch, dst, count, 0, 0);
          }, node->line_limit(), node->scratch_per_line(), node->launches(), node->axis_description(),
          0, node->axis_source_digest()};
}

struct Slice4Passes {
  using Pass = std::pair<int64_t, Slice4Axis>;
  PlaneLayout layout;
  std::array<Pass, 2> passes;
  int64_t intermediate_bytes;
  int64_t bytes_per_batch;
  int64_t chunk;

  bool stage_in_output = false;

  Slice4Passes(PlaneLayout layout, Pass first, Pass second, int64_t intermediate, int64_t batch,
               int64_t budget)
      : layout(layout), passes{std::move(first), std::move(second)}, intermediate_bytes(intermediate),
        bytes_per_batch(intermediate), chunk(std::min(batch, kV2MaxGridYZ)) {
    int64_t scratch = 0;
    for (const auto &[lines, axis] : passes) {
      const auto resident = axis.tile_lines ? axis.tile_lines : lines;
      scratch = std::max(scratch, PlaneSide::checked_product(resident, axis.scratch_per_line));
      // Rebasing a partial tile must never cross a plane or its batch gap.
      chunk = std::min(chunk, axis.tile_lines ? int64_t{1} : axis.line_limit / lines);
    }
    if (scratch > budget - intermediate) {
      throw std::invalid_argument("2D plane and axis scratch exceed the per-stream budget");
    }
    bytes_per_batch += scratch;
    chunk = std::min(chunk, budget / bytes_per_batch);
    if (chunk < 1) throw std::invalid_argument("2D plane exceeds the workspace or grid budget");
  }
};

void launch_slice4(const Slice4Passes &plan, int64_t batch, adaptor::StreamHandle stream,
                   adaptor::DevicePtr input, adaptor::DevicePtr intermediate,
                   adaptor::DevicePtr output, adaptor::DevicePtr completion = 0) {
  const auto scratch = intermediate + plan.intermediate_bytes * plan.chunk;
  const auto in_pitch = plan.layout.input.batch_bytes();
  const auto out_pitch = plan.layout.output.batch_bytes();
  const auto &[first_lines, first] = plan.passes[0];
  const auto &[second_lines, second] = plan.passes[1];
  for (int64_t offset = 0; offset < batch; offset += plan.chunk) {
    const auto count = std::min(batch - offset, plan.chunk);
    const auto dst = output + offset * out_pitch;
    const auto temp = plan.stage_in_output && input != output ? dst : intermediate;
    first.launch(stream, input + offset * in_pitch, scratch, temp, first_lines * count, 0);
    second.launch(stream, temp, scratch, dst, second_lines * count, completion);
  }
}

class Slice4TwoDimNode final : public CompiledRawNode {
 public:
  Slice4TwoDimNode(Slice4Passes passes, std::optional<Slice4Passes> inplace, int64_t batch,
                   std::shared_ptr<Slice4Storage> storage, bool fused_planes = false,
                   bool replay_output = false)
      : storage_(std::move(storage)), passes_(std::move(passes)), inplace_(std::move(inplace)),
        batch_(batch), fused_planes_(fused_planes) {
    // Both kernels can bind directly to the user's stream and buffers.
    // No completion counter or private scratch survives a replay.
    if (replay_output && passes_.stage_in_output && passes_.chunk == batch_ &&
        passes_.passes[0].second.launches == 1 && storage_->tables.empty()) {
      output_replay_ = std::make_unique<LeafGraphReplay>();
    }
    for (const auto *plan : {&passes_, inplace_ ? &*inplace_ : &passes_}) {
      storage_->bytes = std::max(storage_->bytes, plan->bytes_per_batch * plan->chunk);
    }
  }

  flagfftResult execute(adaptor::DevicePtr input, adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      // A captured binding already passed the layout and alias checks.
      // A new address or stream must still take the ordinary path.
      if (output_replay_ && ctx.stream && output_replay_->launch(ctx.stream, input, output)) {
        return FLAGFFT_SUCCESS;
      }
      const auto &plan = input == output && inplace_ ? *inplace_ : passes_;
      if (!plan.layout.accepts(input, output, batch_)) return FLAGFFT_NOT_SUPPORTED;
      const auto launch = [&](adaptor::DevicePtr intermediate) {
        launch_slice4(plan, batch_, ctx.stream, input, intermediate, output);
      };
      // The final CTA owns every bin it overwrites. With no auxiliary
      // scratch or plan-owned tables there is no workspace to retire.
      if (plan.stage_in_output && input != output && plan.bytes_per_batch == plan.intermediate_bytes &&
          storage_->tables.empty() && storage_->submission == Slice4Submission::Direct) {
        if (output_replay_ && ctx.stream &&
            output_replay_->submit(ctx.stream, input, output, [&] { launch(output); })) {
          return FLAGFFT_SUCCESS;
        }
        launch(output);
        return FLAGFFT_SUCCESS;
      }
      const auto replayable = ctx.stream && input != output && batch_ == plan.chunk;
      const Slice4Replay::Key key{this, input, output};
      const auto blocks = plan.passes[1].second.completion_blocks;
      const auto stream_id = workspace_stream_id(ctx.stream);
      if (replayable && stream_id && blocks != 0 && storage_->submission == Slice4Submission::CounterGraph) {
        if (auto *slot = storage_->graph_slot(*stream_id)) {
          std::lock_guard lock(slot->mutex);
          const auto graph_buffer = slot->buffer.get();
          const auto capture = [&] {
            launch_slice4(plan, batch_, ctx.stream, input, graph_buffer, output, graph_buffer + storage_->bytes);
          };
          if (slot->generation < std::numeric_limits<int64_t>::max() &&
              slot->replay.try_replay(key, ctx.stream, nullptr, capture)) {
            slot->blocks = blocks;
            ++slot->generation;
            return FLAGFFT_SUCCESS;
          }
        }
      }
      if (storage_->submit_scratch(ctx.stream, stream_id, launch)) return FLAGFFT_SUCCESS;
      auto lease = storage_->workspace.acquire(ctx.stream, {static_cast<std::size_t>(storage_->bytes)},
                                               stream_id);
      const auto intermediate = lease.buffers[0].get();
      const auto launch_direct = [&] { launch(intermediate); };
      try {
        if (replayable && storage_->submission == Slice4Submission::EventGraph &&
            lease.state.try_replay(key, ctx.stream, &lease.completion, launch_direct)) {
          return FLAGFFT_SUCCESS;
        }
        launch_direct();
      } catch (...) {
        lease.completion.record(ctx.stream);
        throw;
      }
      lease.completion.record(ctx.stream);
      return FLAGFFT_SUCCESS;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] 2D execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  const Slice4Passes &passes() const { return passes_; }

  std::string describe() const override {
    std::ostringstream out;
    const auto &[first_lines, first] = passes_.passes[0];
    const auto &[second_lines, second] = passes_.passes[1];
    const auto launches = first.launches + second.launches;
    out << (fused_planes_ ? "V2FusedPlanes(first=" : "V2TwoDim(first=")
        << first.description << ", first_lines=" << first_lines
        << ", second=" << second.description << ", second_lines=" << second_lines
        << ", batch_chunk=" << passes_.chunk << ", workspace_bytes=" << storage_->bytes
        << ", workspace_slots=" << storage_->max_slots
        << ", launches_per_chunk=" << launches << ", launches=" << launches * ceil_div(batch_, passes_.chunk)
        << ", input_row_pitch=" << passes_.layout.input.row_pitch
        << ", output_row_pitch=" << passes_.layout.output.row_pitch
        << ", input_batch_pitch=" << passes_.layout.input.batch_pitch
        << ", output_batch_pitch=" << passes_.layout.output.batch_pitch
        << ", replay_available=" << (output_replay_ || storage_->submission != Slice4Submission::Direct)
        << ", graph_workspace_bytes="
        << (storage_->submission == Slice4Submission::CounterGraph
            ? storage_->max_slots * (storage_->bytes + storage_->counter_blocks * sizeof(uint64_t)) : 0);
    if (passes_.stage_in_output) out << ", stage_in_output=1";
    if (inplace_) {
      out << ", inplace_input_row_pitch=" << inplace_->layout.input.row_pitch
          << ", inplace_output_row_pitch=" << inplace_->layout.output.row_pitch;
    }
    out << ")";
    return out.str();
  }

 private:
  std::shared_ptr<Slice4Storage> storage_;
  Slice4Passes passes_;
  std::optional<Slice4Passes> inplace_;
  int64_t batch_;
  bool fused_planes_;
  std::unique_ptr<LeafGraphReplay> output_replay_;
};

Slice4Submission select_slice4_submission(const Slice4Passes &plan, int64_t batch,
                                          int64_t budget, adaptor::Stream &init,
                                          const V2CompiledKernel &waiter, bool event_free,
                                          const json &device, bool deterministic) {
  const auto &[first_lines, first] = plan.passes[0];
  const auto &[second_lines, second] = plan.passes[1];
  const auto &in = plan.layout.input;
  const auto &out = plan.layout.output;
  const auto input_bytes = plan.layout.input.span_bytes(batch);
  const auto output_bytes = plan.layout.output.span_bytes(batch);
  const auto workspace_bytes = plan.bytes_per_batch * plan.chunk;
  const auto blocks = second.completion_blocks;
  const auto counter_bytes = blocks * static_cast<int64_t>(sizeof(uint64_t));
  if (batch != plan.chunk || workspace_bytes > budget || input_bytes > budget - workspace_bytes ||
      output_bytes > budget - workspace_bytes - input_bytes ||
      counter_bytes > budget - workspace_bytes - input_bytes - output_bytes) {
    return Slice4Submission::Direct;
  }

  if (deterministic) {
    return table_axis_submission(blocks, device.value("multiprocessor_count", int64_t{0}),
                                 static_cast<bool>(waiter.kernel), adaptor::has_native_stream_id());
  }

  Slice4Submission selection = Slice4Submission::Direct;
  DeviceAllocation input, output, intermediate, counter;
  try {
    const bool can_probe_counter = blocks != 0 && waiter.kernel && adaptor::supports_graph_replay();
    const auto key = json::array({1, device, first.source_digest, second.source_digest,
        first_lines, second_lines, in.row_pitch, in.batch_pitch, out.row_pitch, out.batch_pitch,
        input_bytes, output_bytes, workspace_bytes, plan.intermediate_bytes, batch, event_free,
        can_probe_counter ? blocks : 0}).dump();
    const auto root = default_cache_dir();
    const auto cache = root / "v2_autotune" / ("slice4_submission_" + fnv_hash_hex(key) + ".json");
    FileLock lock(root / ".locks" / (cache.stem().string() + ".lock"));
    constexpr std::array names{"direct", "event_graph", "counter_graph"};
    constexpr std::array modes{Slice4Submission::Direct, Slice4Submission::EventGraph,
                               Slice4Submission::CounterGraph};
    if (std::ifstream file(cache); file) {
      const auto saved = json::parse(file, nullptr, false);
      if (saved.is_object() && saved.contains("key") && saved["key"] == key &&
          saved.contains("submission")) {
        for (std::size_t i = 0; i < modes.size(); ++i) {
          if (saved["submission"] == names[i] &&
              (modes[i] != Slice4Submission::CounterGraph || can_probe_counter)) return modes[i];
        }
      }
    }

    input.allocate_ordered(input_bytes, init.get());
    input.zero_ordered(init.get());
    output.allocate_ordered(output_bytes, init.get());
    intermediate.allocate_ordered(workspace_bytes, init.get());
    const auto launch_pair = [&](adaptor::DevicePtr completion = 0) {
      launch_slice4(plan, batch, init.get(), input.get(), intermediate.get(), output.get(), completion);
    };
    if (can_probe_counter) {
      counter.allocate_ordered(counter_bytes, init.get());
      launch_completion(waiter, init.get(), counter.get(), blocks, 0);
    }
    adaptor::CompletionEvent completion;
    std::array<std::optional<adaptor::CudaGraph>, modes.size()> graphs;
    const auto capture = [&](adaptor::CudaGraph &graph, Slice4Submission mode) {
      graph.begin_capture(init.get());
      try {
        launch_pair(mode == Slice4Submission::CounterGraph ? counter.get() : 0);
      } catch (...) {
        try {
          graph.end_capture(init.get());
        } catch (const std::exception &) {
        }
        throw;
      }
      if (mode == Slice4Submission::EventGraph) {
        graph.end_capture(init.get(), completion);
      } else {
        graph.end_capture(init.get());
        (void)adaptor::CudaGraph::stream_id(init.get());
      }
    };
    const auto submit = [&](std::size_t i) {
      switch (modes[i]) {
        case Slice4Submission::Direct:
          launch_pair();
          if (!event_free) completion.record(init.get());
          break;
        case Slice4Submission::EventGraph:
          graphs[i]->launch(init.get(), completion);
          break;
        case Slice4Submission::CounterGraph:
          graphs[i]->launch(init.get());
          break;
      }
    };
    constexpr std::size_t direct = 0;
    std::array<bool, modes.size()> available{true};
    submit(direct);
    init.sync();
    for (std::size_t i = 1; i < modes.size(); ++i) {
      if (modes[i] == Slice4Submission::CounterGraph && !can_probe_counter) continue;
      try {
        capture(graphs[i].emplace(), modes[i]);
        submit(i);
        init.sync();
        available[i] = true;
      } catch (const std::exception &) {
        // Either graph capability can be unavailable independently.
      }
    }
    for (int warmup = 0; warmup < 10; ++warmup) {
      for (std::size_t i = 0; i < modes.size(); ++i) {
        if (available[i]) submit(i);
      }
    }
    init.sync();

    constexpr std::size_t sample_count = 31;
    constexpr std::size_t median = sample_count / 2;
    constexpr std::size_t lower_quartile = sample_count / 4;
    std::array<std::array<float, sample_count>, modes.size()> times{};
    adaptor::EventTimer timer;
    for (std::size_t sample = 0; sample < sample_count; ++sample) {
      // Rotate and reverse the order to balance frequency and host wake-up effects.
      const auto offset = (sample / 2) % modes.size();
      for (std::size_t slot = 0; slot < modes.size(); ++slot) {
        const auto i = (offset + (sample % 2 == 0 ? slot : modes.size() - 1 - slot)) % modes.size();
        if (!available[i]) continue;
        timer.start(init.get());
        submit(i);
        timer.stop(init.get());
        times[i][sample] = timer.elapsed_ms();
      }
    }

    auto measurements = json::object();
    for (std::size_t i = 0; i < modes.size(); ++i) {
      available[i] = available[i] && std::all_of(times[i].begin(), times[i].end(),
          [](float ms) { return std::isfinite(ms) && ms > 0; });
      if (!available[i]) continue;
      std::sort(times[i].begin(), times[i].end());
      measurements[names[i]] = {{"median_ms", times[i][median]},
                               {"lower_quartile_ms", times[i][lower_quartile]}};
    }
    if (available[direct] && (available[1] || available[2])) {
      auto best = direct;
      const auto &baseline = times[direct];
      for (std::size_t i = 1; i < modes.size(); ++i) {
        if (available[i] && times[i][median] < 0.95f * baseline[median] &&
            times[i][lower_quartile] < 0.95f * baseline[lower_quartile] &&
            times[i][median] <= times[best][median]) {
          best = i;
        }
      }
      std::filesystem::create_directories(cache.parent_path());
      const auto temp = cache.string() + ".tmp";
      {
        std::ofstream file(temp);
        file << json{{"key", key}, {"submission", names[best]},
                     {"measurements", measurements}} << '\n';
        file.close();
        if (!file) throw std::runtime_error("unable to save 2D submission timings");
      }
      std::filesystem::rename(temp, cache);
      selection = modes[best];
    }
  } catch (const std::exception &) {
    // Keep direct submission available if probing or caching fails.
  }
  for (auto *buffer : {&input, &output, &intermediate, &counter}) buffer->release_ordered(init.get());
  return selection;
}

// The two paths use the same input/output pitches. Time the tiled path
// with the actual in-place leaf IO on the axes that reuse the volume buffer.
bool prefer_measured_rotation(const std::string &key, const Slice4Axis &fused,
                              const Slice4Axis &contiguous, const CyclicTranspose &rotation,
                              int64_t lines, int64_t batch, int64_t input_bytes,
                              int64_t output_bytes, int64_t intermediate_bytes,
                              bool reverse, bool inplace, adaptor::Stream &stream,
                              bool cache_miss_tiled = false) {
  const auto mode = autotune_mode_v2();
  const auto cache = default_cache_dir() / "v2_autotune" / ("axis_" + fnv_hash_hex(key) + ".json");
  FileLock lock(default_cache_dir() / ".locks" / (cache.stem().string() + ".lock"));
  if (std::ifstream file(cache); file) {
    const auto saved = json::parse(file, nullptr, false);
    if (saved.is_object() && saved.contains("key") && saved["key"] == key &&
        saved.contains("tiled") && saved["tiled"].is_boolean()) {
      return saved["tiled"].get<bool>();
    }
  }
  if (mode != "online") return cache_miss_tiled;
  if (batch < 1) return cache_miss_tiled;

  TuneMemory buffers(stream);
  auto &input = buffers.allocate(input_bytes);
  auto &output = buffers.allocate(output_bytes);
  auto &middle = buffers.allocate(intermediate_bytes);
  // Preserve finite values in the repeated in-place passes.
  const std::vector<char> zero(static_cast<std::size_t>(std::max(input_bytes, intermediate_bytes)), 0);
  input.copy_from_host(zero.data(), input_bytes);
  middle.copy_from_host(zero.data(), intermediate_bytes);
  const auto launch_fused = [&] {
    fused.launch(stream.get(), input.get(), 0, output.get(), lines * batch, 0);
  };
  const auto launch_tiled = [&] {
    if (reverse) {
      rotation.launch(stream.get(), input.get(), middle.get(), batch);
      contiguous.launch(stream.get(), middle.get(), 0, inplace ? middle.get() : output.get(), lines * batch, 0);
    } else {
      contiguous.launch(stream.get(), inplace ? middle.get() : input.get(), 0, middle.get(), lines * batch, 0);
      rotation.launch(stream.get(), middle.get(), output.get(), batch);
    }
  };
  launch_fused();
  launch_tiled();
  stream.sync();
  std::array<double, 3> fused_samples {}, tiled_samples {};
  adaptor::EventTimer timer;
  const auto time = [&](const auto &launch) {
    constexpr int repeats = 5;
    timer.start(stream.get());
    for (int repeat = 0; repeat < repeats; ++repeat) launch();
    timer.stop(stream.get());
    stream.sync();
    return timer.elapsed_ms() / repeats;
  };
  for (std::size_t i = 0; i < fused_samples.size(); ++i) {
    if (i % 2 == 0) {
      fused_samples[i] = time(launch_fused);
      tiled_samples[i] = time(launch_tiled);
    } else {
      tiled_samples[i] = time(launch_tiled);
      fused_samples[i] = time(launch_fused);
    }
  }
  std::sort(fused_samples.begin(), fused_samples.end());
  std::sort(tiled_samples.begin(), tiled_samples.end());
  const auto fused_ms = fused_samples[1], tiled_ms = tiled_samples[1];
  if (!std::isfinite(fused_ms) || !std::isfinite(tiled_ms) || fused_ms <= 0 || tiled_ms <= 0)
    return cache_miss_tiled;
  const bool tiled = cache_miss_tiled ? !(fused_ms < 0.97 * tiled_ms) : tiled_ms < 0.97 * fused_ms;
  std::filesystem::create_directories(cache.parent_path());
  const auto temp = cache.string() + ".tmp";
  {
    std::ofstream file(temp);
    file << json{{"key", key}, {"fused_ms", fused_ms}, {"tiled_ms", tiled_ms}, {"tiled", tiled}} << '\n';
    file.close();
    if (!file) throw std::runtime_error("unable to save cyclic axis timings");
  }
  std::filesystem::rename(temp, cache);
  return tiled;
}

// Dense multidimensional passes reuse the vector leaf's linear row ABI.
Slice4Axis compile_slice4_vector_axis(int64_t length, FourStepIO io, int64_t lines,
                                     const std::string &direction, const std::string &dtype,
                                     const std::string &arch, int64_t local_bytes, Slice4Storage &storage,
                                     adaptor::Stream &init, bool linear_rows = false,
                                     bool direct_real_forward = false,
                                     bool persistent_plane = false, int64_t real_pitch = 0) {
  const auto leaf_length = io == FourStepIO::Complex || direct_real_forward ? length : length / 2;
  const auto boundary = io == FourStepIO::RealForward
      ? (direct_real_forward ? "packed_r2c_direct" : "packed_r2c") :
                        io == FourStepIO::RealInverse ? "packed_c2r" : "none";
  const auto in_width = io == FourStepIO::RealInverse ? length / 2 + 1 : (real_pitch ? real_pitch : length);
  const auto out_width = io == FourStepIO::RealForward ? length / 2 + 1 : (real_pitch ? real_pitch : length);
  auto spec = json{{"kind", "leaf_c2c"}, {"length", leaf_length}, {"direction", direction},
      {"dtype", dtype}, {"factors", factorize_v2(leaf_length)}, {"batch_hint", lines},
      {"real_boundary", boundary}};
  // Short rows can use a smaller table-based vector tile with a static pitch.
  // Use the linear ABI for wide rows and for short dense rows without enough
  // work to select the pitched vector leaf.
  if (!linear_rows && is_pow2(leaf_length) && leaf_length <= local_bytes / (32 * complex_bytes_for(dtype))) {
    spec["input_axis"] = axis_spec({lines, in_width, PlaneSide::checked_product(lines, in_width), false});
    spec["output_axis"] = axis_spec({lines, out_width, PlaneSide::checked_product(lines, out_width), false});
  }
  if (io != FourStepIO::Complex && leaf_length <= local_bytes / (32 * complex_bytes_for(dtype)))
    spec["vector_real_boundary"] = true;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  int64_t axis_workers = 0;
  auto leaf = [&] {
    if (!spec.contains("input_axis")) {
      auto expanded = spec;
      select_expanded_ct_roots(expanded, leaf_length, dtype, caps);
      if (expanded.value("vector_expanded_roots", false)) {
        expanded["preflight_launch"] = true;
        if (persistent_plane && io == FourStepIO::Complex &&
            length * complex_bytes_for(dtype) >= local_bytes / 16 && lines >= 8 * cores) {
          auto persistent = expanded;
          persistent["vector_persistent_axis"] = true;
          try {
            auto kernel = compile_v2_kernel(persistent, arch, V2Mode::Slice4);
            if (kernel.vector_ct2d && kernel.vector_expanded_roots && kernel.kernel->batch_per_block == 1) {
              axis_workers = cores;
              return kernel;
            }
          } catch (const std::runtime_error &error) {
            if (trace_planning()) plan_event("persistent vector plane axis unavailable: %s", error.what());
          }
        }
        try {
          return compile_v2_kernel(expanded, arch, V2Mode::Slice4);
        } catch (const std::runtime_error &error) {
          if (trace_planning()) plan_event("expanded vector axis unavailable: %s", error.what());
        }
      }
    }
    return compile_v2_kernel(spec, arch, V2Mode::Slice4);
  }();
  auto roots = std::make_shared<ConstantTable>();
  if (leaf.requires_root_table) {
    *roots = build_leaf_roots(leaf, length, direction, dtype, &init);
    if (roots->owns_uncached_buffer()) {
      storage.tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
    }
  }
  const auto limit = std::min<int64_t>(std::numeric_limits<int32_t>::max(),
                                       max_grid_blocks() * leaf.kernel->batch_per_block);
  auto name = "Leaf(n=" + std::to_string(length) + ", " + leaf.describe() + ")";
  auto digest = leaf.launch_fingerprint().dump();
  return {[leaf = std::move(leaf), roots, in_width, out_width, axis_workers](
              auto stream, auto src, auto, auto dst, auto count, auto) {
            if (axis_workers) {
              const std::array args{JitKernelArg::device(src), JitKernelArg::device(dst),
                  JitKernelArg::device(roots->get()), JitKernelArg::i32(static_cast<int32_t>(count)),
                  JitKernelArg::i64(in_width), JitKernelArg::i64(out_width)};
              leaf.kernel->launch_args(stream, args, std::min(axis_workers, count), 1, 1);
              return;
            }
            launch_leaf(leaf, *roots, stream, src, dst, count, in_width, out_width);
          }, limit, 0, 1, std::move(name), 0, std::move(digest)};
}

bool prefer_split_vector_plane(const FlagFFTPlanDesc &desc, const std::string &dtype, const json &caps) {
  if (desc.rank != 2 || desc.real_input || desc.real_output || dtype != "complex64" ||
      caps.value("warp_size", int64_t{32}) != 1 || caps.value("supports_packed_u64_io", true)) return false;
  const auto n0 = desc.n[0], n1 = desc.n[1];
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto bytes = complex_bytes_for(dtype);
  if (!is_pow2(n0) || !is_pow2(n1) || std::min(n0, n1) * bytes < 32 ||
      std::max(n0, n1) > local / (16 * bytes)) return false;
  // Once the plane must be split, frequency residues repeatedly read it.
  // Two rotated axes have one read and one write each and use full sectors.
  const auto points = PlaneSide::checked_product(n0, n1);
  return points > local / (12 * bytes) &&
      desc.batch >= ceil_div(caps.value("multiprocessor_count", int64_t{1}), std::min(n0, n1));
}

V2CompiledPlan compile_slice4_2d(const FlagFFTPlanDesc &desc, const std::string &dtype,
                                 int64_t budget) {
  if (!adaptor::supports_ordered_memory()) {
    throw std::invalid_argument("2D execution requires stream-ordered memory");
  }
  const auto layout = plane_layout(desc, dtype);
  const auto n0 = desc.n[0], n1 = desc.n[1];
  const bool real = desc.real_input || desc.real_output;
  const auto width = real ? n1 / 2 + 1 : n1;
  const auto plane = PlaneSide::checked_product(n0, width);
  const auto intermediate = PlaneSide::checked_product(plane, complex_bytes_for(dtype));
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto wave = caps.value("warp_size", int64_t{1});
  // Two dense transposes share one temporary plane. Use the full plan
  // budget when reserving half for another slot would split a batch.
  const bool dense_complex = !real && std::min(n0, n1) >= 16 * wave;
  // Grouped wide-wave columns recover the batch from the logical line,
  // including a strip that straddles two compact spectra. Budget the
  // padded row, not the user pitch, when deciding whether to share a slot.
  const bool grouped_inverse = desc.real_output && dtype == "complex64" && wave > 32 &&
      prefers_local_volume(caps) && is_pow2(n0) && is_pow2(n1) &&
      has_single_cta_leaf(n0) && has_single_cta_leaf(n1);
  constexpr int64_t transfer_bytes = 32;
  const auto sector_bins = transfer_bytes / complex_bytes_for(dtype);
  const auto padded_width = ceil_div(width, sector_bins) * sector_bins;
  const bool grouped_slot = grouped_inverse && padded_width <= budget / complex_bytes_for(dtype) / n0 &&
      needs_single_volume_slot(desc.batch, padded_width * n0 * complex_bytes_for(dtype), budget);
  const bool single_slot = grouped_slot || ((desc.real_output || dense_complex) && wide_register_only_exchange(caps) &&
      is_pow2(n0) && is_pow2(n1) && n0 >= 16 * wave && n1 > wave &&
      intermediate <= budget / 2 && needs_single_volume_slot(desc.batch, 2 * intermediate, budget));
  const std::size_t slots = single_slot ? 1 : Slice4Storage::kSlots;
  const auto slot_budget = budget / static_cast<int64_t>(slots);
  if (intermediate > slot_budget) {
    throw std::invalid_argument("2D intermediate plane exceeds the per-stream budget");
  }
  const char *replay_setting = std::getenv("FLAGFFT_V2_OPT_GRAPH_REPLAY");
  if (replay_setting && std::string_view(replay_setting) != "0" && std::string_view(replay_setting) != "1") {
    throw std::invalid_argument("FLAGFFT_V2_OPT_GRAPH_REPLAY must be 0 or 1");
  }
  adaptor::Stream init;
  const auto dispatch_bound = 64 * wave *
                              caps.value("multiprocessor_count", int64_t{1});
  const char *force_graph = std::getenv("FLAGFFT_V2_FORCE_GRAPH");
  const bool forced = force_graph && std::string_view(force_graph) == "1";
  // A small dense plane fits one or two samples per wave lane on
  // each axis. Each column consumes its whole input before writing.
  // Disjoint views can replay both kernels with the output as
  // intermediate storage, without counters or a private plane.
  const auto *layout_setting = std::getenv("FLAGFFT_V2_OPT_PLANE_LAYOUT");
  const bool dense_strip = !desc.real_output && dtype == "complex64" && wave > 32 &&
      prefers_local_volume(caps) && caps.value("supports_wave_gather", false) &&
      static_axis_submission(caps, forced, replay_setting) && desc.batch <= dispatch_bound / plane &&
      (!layout_setting || std::string_view(layout_setting) == "auto") &&
      is_pow2(n0) && is_pow2(n1) && std::min(n0, n1) >= wave && std::max(n0, n1) <= 2 * wave &&
      layout.input.row_pitch == n1 && layout.output.row_pitch == width &&
      layout.input.batch_pitch == n0 * n1 && layout.output.batch_pitch == plane;
  const bool probe_graph = !dense_strip && adaptor::supports_graph_replay() &&
      adaptor::CudaGraph::can_probe_ordered_replay() &&
      (forced || (replay_setting ? std::string_view(replay_setting) == "1" : desc.batch <= dispatch_bound / plane));
  const bool signal = probe_graph && caps.value("multiprocessor_count", 1) > 1;
  auto storage = std::make_shared<Slice4Storage>(slots);
  std::array<bool, 2> short_first_matrix{};
  const auto build_passes = [&](const PlaneLayout &sides, bool inverse) {
    const std::string direction = inverse ? "inverse" : "forward";
    const bool outer_first = desc.real_output;
    const auto wave = caps.value("warp_size", int64_t{1});
    const auto cores = caps.value("multiprocessor_count", int64_t{1});
    const auto local_bytes = caps.value("max_dynamic_shared_memory", int64_t{0});
    const auto elem_bytes = complex_bytes_for(dtype);
    const auto real_width = outer_first ? sides.output.row_pitch : sides.input.row_pitch;
    const auto register_bytes = caps.value("register_file_bytes_per_thread", int64_t{0});
    const auto fits_wave = [&](int64_t n) {
      return n >= 8 * wave && n <= 32 * wave && is_pow2(n) && n <= wave * register_bytes / elem_bytes;
    };
    const bool wave_axes = !signal && wave > 32 && dtype == "complex64" &&
        caps.value("supports_wave_gather", false) && caps.value("supports_tle_smem", false) &&
        caps.value("supports_fast_trig", false) && caps.value("supports_packed_u64_io", false);
    const auto padding = std::max<int64_t>(1, 128 / elem_bytes);
    const bool padded_rotation = wave_axes && !outer_first && fits_wave(n0) && fits_wave(n1) &&
        n0 % padding == 0 && (real || n1 % padding == 0) &&
        n0 >= padding * cores && (real || n1 >= padding * cores) &&
        PlaneSide::checked_product(n0 + padding, width) <= slot_budget / elem_bytes;
    const auto rotation_pitch = padded_rotation ? n0 + padding : n0;
    const auto &spectrum = outer_first ? sides.input : sides.output;
    // A pair of real rows shares an odd-length complex transform. Fuse
    // spectrum separation with the short in-register column FFT so that
    // no unpack workspace or additional pass is needed.
    const bool short_columns = wave <= 32 && supports_local_exchange(caps) &&
        n0 <= wave && wave <= register_bytes / elem_bytes;
    if (real && !signal && !forced && ((wave > 32 && prefers_local_volume(caps)) || short_columns) &&
        dtype == "complex64" && is_pow2(n0) && n0 >= 2 && n0 <= register_bytes / int64_t{sizeof(float)} &&
        n1 % 2 && n1 > kMaxPower2LeafLength && !factorize_v2(n1).empty() &&
        autotune_mode_v2() == "off" && (real_width == n1 || real_width == 2 * width) &&
        spectrum.row_pitch == width && spectrum.batch_pitch == plane) {
      const auto pairs = n0 / 2;
      const auto elements = PlaneSide::checked_product(pairs, n1);
      const auto bytes = PlaneSide::checked_product(elements, elem_bytes);
      const auto &samples = inverse ? sides.output : sides.input;
      const auto split = fused_fourstep_split(n1, elem_bytes, PlaneSide::checked_product(pairs, desc.batch));
      if (split.row && bytes <= slot_budget / 2 && samples.batch_pitch == n0 * real_width &&
          (!short_columns || short_wave_real_pairs(caps, split, pairs))) {
        const AxisPitch rows{pairs, 2 * real_width, n0 * real_width, false, 0, 0, 0, real_width};
        const AxisPitch scratch{pairs, n1, elements, false};
        const AxisPitch pencils{width, n1, elements, true, 0, 0, 0, n1};
        const auto bins = plane_axis(spectrum, width, true);
        const auto row_edges = inverse ? AxisEndpoints{scratch, rows} : AxisEndpoints{rows, scratch};
        const auto col_edges = inverse ? AxisEndpoints{bins, pencils} : AxisEndpoints{pencils, bins};
        try {
          auto inner = compile_slice4_axis(n1, row_edges, FourStepIO::Complex, direction, dtype, desc,
                                           *storage, init, false);
          auto outer = compile_slice4_axis(n0, col_edges, FourStepIO::Complex, direction, dtype, desc,
                                           *storage, init, false);
          if (inner.launches == 2 && outer.launches == 1) {
            if (inverse) return Slice4Passes(sides, {width, outer}, {pairs, inner}, bytes, desc.batch, slot_budget);
            return Slice4Passes(sides, {pairs, inner}, {width, outer}, bytes, desc.batch, slot_budget);
          }
        } catch (const std::bad_alloc &) {
          throw;
        } catch (const std::exception &e) {
          if (trace_planning()) plan_event("paired plane unavailable: %s", e.what());
        }
      }
    }
    constexpr int64_t transfer_tile = 32;
    const auto plane_rotation = [&](int64_t rows, int64_t cols, int64_t out_pitch, bool split,
                                     const PlaneSide *edge = nullptr) {
      json spec{{"kind", "transpose3d"}, {"length", plane}, {"n0", 1},
          {"n1", rows}, {"n2", cols}, {"dtype", dtype}, {"perm", "201"},
          {"tiled_transpose", true}, {"batch_hint", desc.batch}};
      if (split) spec["vector_split_rotation"] = true;
      // Only the spectrum side can have gaps. Keep the other side
      // compact so the resident FFT can consume a contiguous tile.
      const bool pitched = edge && (edge->row_pitch != width || edge->batch_pitch != plane);
      const auto in_pitch = pitched && outer_first ? edge->batch_pitch : plane;
      if (pitched) {
        spec[outer_first ? "input_axis" : "output_axis"] = axis_spec(plane_axis(*edge, n0, false));
        if (!outer_first) out_pitch = edge->batch_pitch;
      }
      const bool reuse_table = rows >= transfer_tile && cols * elem_bytes >= transfer_tile &&
          (rows % (transfer_tile / elem_bytes) == 0 || rows >= 4 * transfer_tile) &&
          ceil_div(rows, transfer_tile) * ceil_div(cols, transfer_tile) >= 8 * cores;
      if (pitched || (reuse_table && wave == 1 && dtype == "complex64" &&
          !caps.value("supports_packed_u64_io", true) &&
          local_bytes >= 4 * transfer_tile * transfer_tile * elem_bytes)) {
        auto persistent = spec;
        persistent["vector_table_rotation"] = true;
        persistent["preflight_launch"] = true;
        try {
          auto kernel = compile_v2_kernel(persistent, desc.device_arch, V2Mode::Slice4);
          const auto tile = kernel.tile_size;
          std::vector<int32_t> words(2 * tile * tile);
          for (int64_t row = 0; row < tile; ++row) {
            for (int64_t word = 0; word < 2 * tile; ++word) {
              words[row * 2 * tile + word] = (word / 2) * 2 * tile + 2 * row + word % 2;
            }
          }
          auto index = std::make_shared<ConstantTable>(upload_table(words, &init));
          if (index->owns_uncached_buffer()) {
            storage->tables.emplace_back([index](auto stream) { index->release_ordered(stream); });
          }
          const auto blocks = std::min(cores, ceil_div(rows, tile) * ceil_div(cols, tile));
          return CyclicTranspose{std::move(kernel), blocks, in_pitch, out_pitch, 1, std::move(index)};
        } catch (const std::bad_alloc &) {
          throw;
        } catch (const std::exception &error) {
          if (pitched) throw;  // the remaining rotations require compact rows
          if (trace_planning()) plan_event("table 2D rotation unavailable: %s", error.what());
        }
      }
      auto kernel = [&] {
        const bool tall_compact = real && rows > local_bytes / elem_bytes &&
            cols < transfer_tile && cols * elem_bytes >= transfer_tile;
        if ((std::min(rows, cols) >= 4 * 64 || tall_compact) &&
            local_bytes >= 8 * 64 * 32 * elem_bytes) {
          auto wide = spec;
          wide["vector_split_rotation"] = true;
          wide["vector_wide_rotation"] = true;
          wide["preflight_launch"] = true;
          try {
            return compile_v2_kernel(wide, desc.device_arch, V2Mode::Slice4);
          } catch (const std::bad_alloc &) {
            throw;
          } catch (const std::exception &error) {
            if (trace_planning()) plan_event("wide 2D rotation unavailable: %s", error.what());
          }
        }
        return compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
      }();
      const auto blocks = ceil_div(rows, kernel.block_size) * ceil_div(cols, kernel.tile_size);
      return CyclicTranspose{std::move(kernel), blocks, plane, out_pitch};
    };
    // Rotate inside the butterflies when a neighbouring group supplies
    // a full sector. Otherwise rotate larger tiles separately, so even
    // a one-line FFT reads and writes contiguous words.
    const bool vector_device = !signal && supports_vector_matrix_fourstep(dtype, caps);
    const auto group0 = vector_device ? vector_axis_capacity(n0, local_bytes, elem_bytes) : 0;
    const auto group1 = vector_device ? vector_axis_capacity(n1, local_bytes, elem_bytes, !real) : 0;
    const auto transfer_bins = 32 / elem_bytes;
    const bool binary_plane = is_pow2(n0) && is_pow2(n1);
    const auto &row_side = outer_first ? sides.output : sides.input;
    const bool half_rows = real && group1 &&
        vector_axis_real_pair(n1, outer_first, {n0, n0, plane, true}, local_bytes, elem_bytes);
    const auto row_group = half_rows ? vector_axis_capacity(n1 / 2, local_bytes, elem_bytes, false) : group1;
    if (group0 && group0 < transfer_bins && row_group && row_group < transfer_bins &&
        (n0 & -n0) >= 64 && width >= 8 * transfer_bins && intermediate <= slot_budget / 2 &&
        spectrum.row_pitch == width && spectrum.batch_pitch == plane) {
      // When a whole column cannot carry a sector, split it into two
      // FFTs over consecutive column groups. Keep row-major order on
      // both boundaries, so no global rotations are necessary.
      try {
        int64_t a = 8;
        while (4 * a * a <= ceil_power_of_two(n0) && n0 % (16 * a) == 0) a *= 2;
        const auto b = n0 / a;
        const bool planar = !real && width % (2 * transfer_bins) == 0;
        const auto stage = [&](int64_t n, int64_t groups, bool rotate) {
          const AxisPitch src{groups * width, groups * width, plane, true, width, width};
          const AxisPitch dst{groups * width, width, plane, true, width, n * width};
          // Consecutive bands of one sample group reuse the crossing phase.
          const auto lanes = vector_axis_capacity(n, local_bytes, elem_bytes, false);
          // Fill all units with an integral number of waves when each
          // worker still has at least two tiles over which to reuse roots.
          const auto full_wave = cores / std::gcd(cores, groups);
          const auto planes = std::min<int64_t>(desc.batch, slot_budget / (2 * intermediate));
          const bool sparse = groups * planes < 2 * cores;
          const auto parallel = sparse && width >= 2 * full_wave * lanes ? full_wave : ceil_div(cores, groups);
          const auto workers = width >= 2 * parallel * lanes ? parallel : 0;
          return compile_vector_axis_fft(n, {src, rotate ? dst : src}, FourStepIO::Complex, direction,
                                         dtype, desc.device_arch, *storage, init, false, workers, planar);
        };
        auto first = stage(a, b, true);
        auto second = stage(b, a, false);
        auto name = first.description + " + " + second.description;
        auto digest = json::array({first.source_digest, second.source_digest}).dump();
        const auto limit = std::min(first.line_limit, second.line_limit);
        Slice4Axis columns{
            [first = std::move(first), second = std::move(second)](
                auto stream, auto src, auto tmp, auto dst, auto count, auto) {
              first.launch(stream, src, 0, tmp, count, 0);
              second.launch(stream, tmp, 0, dst, count, 0);
            }, limit, n0 * elem_bytes, 2, std::move(name), 0, std::move(digest)};
        const auto io = !real ? FourStepIO::Complex :
            outer_first ? FourStepIO::RealInverse : FourStepIO::RealForward;
        const AxisPitch dense{n0, width, plane, false};
        const auto src = plane_axis(row_side, n0, false);
        auto rows = compile_vector_axis_fft(n1, outer_first ? AxisEndpoints{dense, src} : AxisEndpoints{src, dense},
                                            io, direction, dtype, desc.device_arch, *storage, init, half_rows,
                                            n0 >= 2 * cores * row_group ? cores : 0, planar);
        Slice4Passes::Pass row{n0, std::move(rows)}, col{width, std::move(columns)};
        return outer_first
            ? Slice4Passes(sides, std::move(col), std::move(row), intermediate, desc.batch, slot_budget)
            : Slice4Passes(sides, std::move(row), std::move(col), intermediate, desc.batch, slot_budget);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("split vector columns unavailable: %s", error.what());
      }
    }
    // The existing split binary plane already rotates both components
    // in full sectors. Keep it when both axis packs are that wide.
    const bool resident_plane = group0 && group1 && desc.batch > local_bytes / 2 / intermediate &&
        (!binary_plane || (std::min(group0, group1) < 2 * transfer_bins && std::max(group0, group1) > 1));
    // A group of complete binary columns can keep the row-major
    // intermediate. Separate the components if each fills a sector,
    // otherwise keep the pairs interleaved for both column transfers.
    if (resident_plane && !real && is_pow2(n0) && group0 >= transfer_bins && width >= transfer_bins) {
      try {
        const bool planar = group0 >= 2 * transfer_bins && width % (2 * transfer_bins) == 0;
        const AxisPitch dense{n0, width, plane, false};
        const AxisPitch columns{width, width, plane, true};
        auto row = compile_vector_axis_fft(n1, {plane_axis(sides.input, n0, false), dense},
            FourStepIO::Complex, direction, dtype, desc.device_arch, *storage, init, false,
            n0 >= 2 * cores * group1 ? cores : 0, planar);
        auto col = compile_vector_axis_fft(n0, {columns, plane_axis(sides.output, width, true)},
            FourStepIO::Complex, direction, dtype, desc.device_arch, *storage, init, false,
            width >= 2 * cores * group0 ? cores : 0, planar);
        return Slice4Passes(sides, {n0, std::move(row)}, {width, std::move(col)}, intermediate,
                            desc.batch, slot_budget);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("resident vector columns unavailable: %s", error.what());
      }
    }
    if (resident_plane && intermediate <= slot_budget / 2) {
      try {
        const auto axis = [&](int64_t n, FourStepIO io, int64_t group,
                              const AxisPitch &rows, const AxisPitch &columns, const PlaneSide *external) {
          const auto lines = rows.lines;
          const auto row_width = io == FourStepIO::Complex ? n : width;
          const bool packed = io != FourStepIO::Complex && half_rows;
          const auto lanes = packed ? row_group : group;
          const bool separate = lanes < transfer_bins || lines < transfer_bins;
          const AxisPitch compact{lines, row_width, plane, false};
          const auto &edge = separate ? compact : columns;
          const AxisEndpoints ends = outer_first ? AxisEndpoints{edge, rows} : AxisEndpoints{rows, edge};
          const auto workers = lines >= 2 * cores * lanes ? cores : 0;
          auto fft = compile_vector_axis_fft(n, ends, io, direction, dtype, desc.device_arch, *storage, init,
                                              packed, workers);
          if (!separate) return fft;
          auto rotation = outer_first ? plane_rotation(row_width, lines, plane, false, external)
                                      : plane_rotation(lines, row_width, plane, false, external);
          const auto limit = std::min(fft.line_limit, lines *
              std::min(rotation.batch_limit(), max_grid_blocks() / rotation.blocks));
          auto name = fft.description + " + Transpose2D(" + rotation.compiled.describe() + ")";
          auto digest = json::array({fft.source_digest, rotation.compiled.launch_fingerprint()}).dump();
          return Slice4Axis{
              [fft = std::move(fft), rotation = std::move(rotation), lines, outer_first](
                  auto stream, auto src, auto tmp, auto dst, auto count, auto) {
                if (outer_first) {
                  rotation.launch(stream, src, tmp, count / lines);
                  fft.launch(stream, tmp, 0, dst, count, 0);
                } else {
                  fft.launch(stream, src, 0, tmp, count, 0);
                  rotation.launch(stream, tmp, dst, count / lines);
                }
              }, limit, intermediate / lines, 2, std::move(name), 0, std::move(digest)};
        };
        const auto io = !real ? FourStepIO::Complex :
            outer_first ? FourStepIO::RealInverse : FourStepIO::RealForward;
        auto inner = axis(n1, io, group1, plane_axis(row_side, n0, false), {n0, n0, plane, true}, nullptr);
        auto outer = axis(n0, FourStepIO::Complex, group0, {width, n0, plane, false},
                          plane_axis(spectrum, width, true), &spectrum);
        Slice4Passes::Pass row{n0, std::move(inner)}, col{width, std::move(outer)};
        return outer_first
            ? Slice4Passes(sides, std::move(col), std::move(row), intermediate, desc.batch, slot_budget)
            : Slice4Passes(sides, std::move(row), std::move(col), intermediate, desc.batch, slot_budget);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("resident vector plane unavailable: %s", error.what());
      }
    }
    if (!signal && prefer_split_vector_plane(desc, dtype, caps) &&
        sides.input.row_pitch == n1 && sides.output.row_pitch == n1 &&
        sides.input.batch_pitch == plane && sides.output.batch_pitch == plane) {
      try {
        const AxisPitch rotated{n0, n0, plane, true};
        const AxisPitch rotated_rows{n1, n0, plane, false};
        const auto rotate = [&](int64_t length, const AxisEndpoints &ends) {
          return compile_slice4_axis(length, ends, FourStepIO::Complex, direction, dtype,
                                     desc, *storage, init, false, false, 0, true);
        };
        auto rows = rotate(n1, {plane_axis(sides.input, n0, false), rotated});
        auto cols = rotate(n0, {rotated_rows, plane_axis(sides.output, n1, true)});
        return Slice4Passes(sides, {n0, std::move(rows)}, {n1, std::move(cols)},
                            intermediate, desc.batch, slot_budget);
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("rotated binary plane unavailable: %s", error.what());
      }
    }
    const auto long_dif = [&](int64_t length, const AxisEndpoints &ends,
                              bool real_inverse = false, int64_t plane_bytes = 0) -> std::optional<Slice4Axis> {
      const auto available = slot_budget - (plane_bytes ? plane_bytes : intermediate);
      if (auto matrix = compile_matrix_fourstep_axis(length, ends,
            real_inverse ? FourStepIO::RealInverse : FourStepIO::Complex,
            direction, dtype, desc.device_arch, ends.input.lines * desc.batch,
            available, caps, *storage, init, false, false, desc.real_input)) return matrix;
      if (real_inverse) {
        if (auto fused = try_vector_dif(length, direction, dtype, desc.device_arch, V2Mode::Slice4,
                                       &ends, false, available, true, false, 1, true)) {
          const auto limit = std::min(kV2MaxGridYZ, fused->outer_limit(1));
          const auto scratch_bytes = fused->scratch_length() * elem_bytes;
          const auto pitch = ends.input.row_pitch;
          return Slice4Axis{[fused, pitch](auto stream, auto src, auto tmp, auto dst, auto count, auto) {
                               fused->launch_mapped(stream, src, tmp, dst, count, pitch);
                             }, limit, 2 * scratch_bytes + 32, fused->launches(), fused->describe(),
                             0, fused->source_digest()};
        }
      }
      auto node = try_vector_dif(length, direction, dtype, desc.device_arch, V2Mode::Slice4,
                                 &ends, false, available, real_inverse);
      if (!node) return std::nullopt;
      const auto limit = std::min(kV2MaxGridYZ, node->outer_limit(1));
      const auto scratch_bytes = node->scratch_length() * elem_bytes;
      if (real_inverse) {
        // Expand into the second DIF plane. Stage one reads it and writes
        // the first plane, so subsequent stages can reuse both allocations.
        constexpr int64_t sector_bytes = 32;
        const auto scalars = sector_bytes / elem_bytes;
        const auto pitch = ceil_div(length, scalars) * scalars;
        if (pitch > node->scratch_length()) return std::nullopt;
        try {
          auto expand = compile_v2_kernel(
              {{"kind", "c2r_hermitian_expand"}, {"length", length}, {"direction", direction},
               {"dtype", dtype}, {"vector_hermitian_padded", true}, {"preflight_launch", true}},
              desc.device_arch, V2Mode::Slice4);
          const auto blocks = ceil_div(length, expand.block_size);
          const auto expanded_limit = std::min(limit, max_grid_blocks() / blocks);
          if (expanded_limit < ends.input.lines) return std::nullopt;
          auto digest = json::array({expand.launch_fingerprint(), node->source_digest()}).dump();
          auto name = "PaddedHermitian(" + expand.describe() + ") + " + node->describe();
          return Slice4Axis{[node, expand = std::move(expand), blocks, pitch, length, scratch_bytes](
                                auto stream, auto src, auto tmp, auto dst, auto count, auto) {
                              tmp = (tmp + 31) & ~adaptor::DevicePtr{31};
                              const auto packed = tmp + scratch_bytes * count;
                              expand.kernel->launch(stream, {JitKernelArg::device(src),
                                  JitKernelArg::device(packed), JitKernelArg::i32(static_cast<int32_t>(count)),
                                  JitKernelArg::i64(length / 2 + 1), JitKernelArg::i64(pitch)}, blocks, count, 1);
                              node->launch_mapped(stream, packed, tmp, dst, count, pitch);
                            }, expanded_limit, 2 * scratch_bytes + sector_bytes, node->launches() + 1,
                            std::move(name), 0, std::move(digest)};
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("padded Hermitian expansion unavailable: %s", error.what());
          return std::nullopt;
        }
      }
      return Slice4Axis{[node](auto stream, auto src, auto tmp, auto dst, auto count, auto) {
                           node->launch_mapped(stream, src, tmp, dst, count);
                         }, limit, 2 * scratch_bytes + 32, node->launches(),
                         node->describe(), 0, node->source_digest()};
    };
    // A compact Hermitian row can be odd-sized. Group neighboring bins in
    // each column FFT and write whole sectors into padded matrix input rows.
    if (outer_first && !signal && supports_vector_matrix_fourstep(dtype, caps) &&
        padded_width > width && is_pow2(n0) && n0 >= 2 && n0 <= local_bytes / (12 * transfer_bytes) &&
        spectrum.row_pitch == width && spectrum.batch_pitch == plane &&
        real_width == n1 && sides.output.batch_pitch == n0 * n1 &&
        n1 > local_bytes / elem_bytes) {
      try {
        const auto padded_plane = PlaneSide::checked_product(n0, padded_width);
        const auto padded_bytes = PlaneSide::checked_product(padded_plane, elem_bytes);
        const AxisPitch padded_columns{width, padded_width, padded_plane, true};
        const AxisPitch padded_rows{n0, padded_width, padded_plane, false};
        const AxisEndpoints row_ends{padded_rows, plane_axis(sides.output, n0, false)};
        if (auto rows = compile_matrix_fourstep_axis(n1, row_ends, FourStepIO::RealInverse, direction, dtype,
                              desc.device_arch, n0 * desc.batch, slot_budget - padded_bytes, caps, *storage, init)) {
          auto columns = compile_v2_kernel(
              {{"kind", "leaf_c2c"}, {"length", n0}, {"direction", direction}, {"dtype", dtype},
               {"batch_hint", width * desc.batch}, {"input_axis", axis_spec(plane_axis(spectrum, width, true))},
               {"output_axis", axis_spec(padded_columns)}, {"vector_structured_axis", true},
               {"preflight_launch", true}}, desc.device_arch, V2Mode::Slice4);
          const auto blocks = ceil_div(padded_width, columns.tile_size);
          if (columns.vector_io && columns.tile_size >= sector_bins && blocks <= max_grid_blocks()) {
            auto roots = std::make_shared<ConstantTable>(build_leaf_roots(columns, n0, direction, dtype, &init));
            if (roots->owns_uncached_buffer()) {
              storage->tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
            }
            auto name = columns.describe();
            auto digest = columns.launch_fingerprint().dump();
            Slice4Axis axis{
                [columns = std::move(columns), roots, blocks, width](auto stream, auto src, auto, auto dst,
                                                                     auto count, auto) {
                  columns.kernel->launch(stream, {JitKernelArg::device(src), JitKernelArg::device(dst),
                      JitKernelArg::device(roots->get()), JitKernelArg::i32(static_cast<int32_t>(count)),
                      JitKernelArg::i64(0), JitKernelArg::i64(0)}, blocks, count / width, 1);
                }, width * (max_grid_blocks() / blocks), 0, 1, std::move(name), 0, std::move(digest)};
            return Slice4Passes(sides, {width, std::move(axis)}, {n0, std::move(*rows)},
                                padded_bytes, desc.batch, slot_budget);
          }
        }
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("padded Hermitian columns unavailable: %s", error.what());
      }
    }
    const bool short_matrix = supports_vector_matrix_fourstep(dtype, caps) && is_pow2(n1) &&
        n1 <= local_bytes / (64 * elem_bytes) && n0 <= local_bytes / (32 * elem_bytes) &&
        n0 > local_bytes / (6 * elem_bytes) / n1 && n0 * desc.batch >= 2 * cores;
    const bool short_real_rows = n1 % 2 == 0 && is_pow2(n1 / 2) && n1 / 2 > 1 &&
        n1 / 2 <= local_bytes / (32 * elem_bytes) &&
        desc.batch > dispatch_bound / PlaneSide::checked_product(n0, n1);
    // Padded in-place plans are built even for disjoint executions. They
    // must use the same bounded vector FFT as dense rows, with the actual
    // scalar pitch passed to the linear ABI.
    const bool padded_rows = real && real_width == 2 * width && short_real_rows && !short_matrix &&
        n1 > local_bytes / (64 * elem_bytes);
    const bool vector_mixed_rows = !is_pow2(n1) && n1 <= kMaxPower2LeafLength &&
        n1 > local_bytes / (96 * elem_bytes) && !factorize_v2(n1).empty();
    // Rotate both edges of a resident prime column so chirp multiplication
    // and compact output use consecutive words even with an odd spectrum.
    const bool prime_columns = real && n0 > kPrimeDirectLimit && n0 <= local_bytes / (24 * elem_bytes) &&
        factorize_v2(n0).empty() && short_real_rows;
    const bool dense_vector_plane = (real || vector_mixed_rows) && wave == 1 && dtype == "complex64" &&
        !caps.value("supports_packed_u64_io", true) && !signal &&
        (is_pow2(n0) || prime_columns) && n0 > 1 && n0 <= local_bytes / (12 * elem_bytes) &&
        (real_width == n1 || padded_rows || (vector_mixed_rows && real_width == 2 * width)) &&
        spectrum.row_pitch == width && spectrum.batch_pitch == plane &&
        (outer_first ? sides.output.batch_pitch : sides.input.batch_pitch) == n0 * real_width &&
        intermediate <= slot_budget / 2 &&
        (desc.batch >= ceil_div(8 * cores, width) || short_real_rows);
    if (dense_vector_plane) {
      try {
        auto to_columns = plane_rotation(n0, width, plane, false);
        // For a full wave of eight-row tiles, rotate back once so the
        // terminal C2R leaf can use contiguous loads and its wider row pack.
        if (outer_first && short_real_rows && !short_matrix && !prime_columns && desc.batch < ceil_div(8 * cores, std::max(width, n0)) &&
            n0 % sector_bins == 0 && sides.output.row_pitch == n1) {
          try {
            const AxisPitch columns_pitch{n0, n0, plane, true};
            const auto rows_pitch = plane_axis(sides.output, n0, false);
            auto inner = compile_slice4_axis(n1, {columns_pitch, rows_pitch}, FourStepIO::RealInverse,
                direction, dtype, desc, *storage, init, false, false, 0, true);
            auto columns = compile_slice4_vector_axis(n0, FourStepIO::Complex,
                PlaneSide::checked_product(width, desc.batch), direction, dtype,
                desc.device_arch, local_bytes, *storage, init, true, false, true);
            const auto limit = std::min(columns.line_limit, width *
                std::min(to_columns.batch_limit(), max_grid_blocks() / to_columns.blocks));
            auto digest = json::array({to_columns.compiled.launch_fingerprint(), columns.source_digest}).dump();
            auto name = "Transpose2D(" + to_columns.compiled.describe() + ") + " + columns.description;
            Slice4Axis outer{
                [columns = std::move(columns), transpose = to_columns, width](
                    auto stream, auto src, auto, auto dst, auto count, auto) {
                  transpose.launch(stream, src, dst, count / width);
                  columns.launch(stream, dst, 0, dst, count, 0);
                }, limit, 0, 2, std::move(name), 0, std::move(digest)};
            return Slice4Passes(sides, {width, std::move(outer)}, {n0, std::move(inner)},
                                intermediate, desc.batch, slot_budget);
          } catch (const std::exception &error) {
            if (trace_planning()) plan_event("transposed real row unavailable: %s", error.what());
          }
        }
        auto to_rows = plane_rotation(width, n0, plane, false);
        const AxisPitch rotated{width, n0, plane, false};
        auto columns = prime_columns
            ? compile_prime_axis_fallback(n0, {rotated, rotated}, direction, dtype, desc.device_arch,
                                          *storage, init)
            : compile_slice4_vector_axis(n0, FourStepIO::Complex,
                  PlaneSide::checked_product(width, desc.batch), direction, dtype,
                  desc.device_arch, local_bytes, *storage, init, short_real_rows, false, true);
        const auto column_scratch = columns.scratch_per_line + intermediate / width;
        const auto column_launches = columns.launches + 2;
        const auto grid_batch = std::min({to_columns.batch_limit(), to_rows.batch_limit(),
            max_grid_blocks() / std::max(to_columns.blocks, to_rows.blocks),
            columns.line_limit / width});
        if (grid_batch < 1) throw std::invalid_argument("vector 2D columns exceed grid capacity");
        const auto digest = json::array({columns.source_digest, to_columns.compiled.launch_fingerprint(),
                                        to_rows.compiled.launch_fingerprint()}).dump();
        auto name = columns.description + " + two tiled transposes";
        if (to_columns.index || to_rows.index ||
            to_columns.compiled.block_size != to_columns.compiled.tile_size ||
            to_rows.compiled.block_size != to_rows.compiled.tile_size) {
          name += " [" + to_columns.compiled.describe() + "] [" + to_rows.compiled.describe() + "]";
        }
        Slice4Axis outer{
            [columns = std::move(columns), to_columns = std::move(to_columns), to_rows = std::move(to_rows),
             width, row_bytes = intermediate / width](auto stream, auto src, auto scratch, auto dst, auto count, auto) {
              to_columns.launch(stream, src, scratch, count / width);
              columns.launch(stream, scratch, scratch + count * row_bytes, scratch, count, 0);
              to_rows.launch(stream, scratch, dst, count / width);
            }, width * grid_batch, column_scratch, column_launches, std::move(name), 0, digest};
        const auto &real_side = outer_first ? sides.output : sides.input;
        const auto endpoints = outer_first
            ? AxisEndpoints{plane_axis(spectrum, n0, false), plane_axis(real_side, n0, false)}
            : AxisEndpoints{plane_axis(real_side, n0, false), plane_axis(spectrum, n0, false)};
        const auto io = !real ? FourStepIO::Complex :
                        outer_first ? FourStepIO::RealInverse : FourStepIO::RealForward;
        auto dif = outer_first ? long_dif(n1, endpoints, true) :
            compile_matrix_fourstep_axis(n1, endpoints, io, direction, dtype, desc.device_arch,
                n0 * desc.batch, slot_budget - intermediate, caps, *storage, init);
        // An odd pitch puts a standalone Nyquist store in the same
        // transfer sector as the next row. Use one masked contiguous
        // write when the full transform still fits in a vector block.
        const bool direct_forward = !outer_first && short_real_rows && !short_matrix &&
            n1 > local_bytes / (64 * elem_bytes) && n1 <= local_bytes / (24 * elem_bytes);
        // Mirror vector_ct_row_limit for the linear ABI. A packed row
        // needs eight more live tiles than a complex row.
        const auto row_limit = local_bytes / ((real ? 20 : 12) * elem_bytes);
        auto inner = dif ? std::move(*dif) :
            !short_matrix && n1 % 2 == 0 && is_pow2(n1 / 2) && n1 / 2 <= row_limit
            ? compile_slice4_vector_axis(n1, io, PlaneSide::checked_product(n0, desc.batch),
                                        direction, dtype, desc.device_arch, local_bytes, *storage, init,
                                        short_real_rows, direct_forward, false, padded_rows ? real_width : 0)
            : compile_slice4_axis(n1, endpoints, io, direction, dtype, desc, *storage, init, false);
        tile_plane_axis(inner, endpoints, io == FourStepIO::RealForward ? elem_bytes / 2 : elem_bytes,
                        io == FourStepIO::RealInverse ? elem_bytes / 2 : elem_bytes, slot_budget - intermediate);
        Slice4Passes::Pass row {n0, std::move(inner)};
        Slice4Passes::Pass col {width, std::move(outer)};
        return outer_first
            ? Slice4Passes(sides, std::move(col), std::move(row), intermediate, desc.batch, slot_budget)
            : Slice4Passes(sides, std::move(row), std::move(col), intermediate, desc.batch, slot_budget);
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("vector real plane unavailable: %s", error.what());
      } catch (const std::invalid_argument &error) {
        if (trace_planning()) plan_event("vector real plane unavailable: %s", error.what());
      }
    }

    constexpr int64_t sector = 64;
    const auto column_bytes = std::gcd(width, sector / elem_bytes) * elem_bytes;
    const auto wave_registers = wave * caps.value("register_file_bytes_per_thread", int64_t{128});
    const bool packed_spectrum_columns = (desc.real_input || (outer_first && elem_bytes == sizeof(uint64_t))) &&
        wide_register_only_exchange(caps) && is_pow2(n0) && is_pow2(n1) && n0 > wave && n1 > wave && has_single_cta_leaf(n0) &&
        PlaneSide::checked_product(width, desc.batch) >= 8 * cores &&
        n0 <= std::min(int64_t{8}, caps.value("max_threads_per_block", int64_t{1024}) / wave) *
                  wave_registers / (2 * 32);
    // Compact odd spectra expose only a fraction of a sector to a strided leaf
    // on each edge. Tiled rotations pay for an extra plane with coalesced IO.
    const bool short_real_edge = real && n1 <= wave;
    // An indexed mixed row can saturate a wave before it covers a
    // sector of adjacent stores. Rotate the compact spectrum in tiles.
    const bool mixed_spectrum = desc.real_input && wide_register_only_exchange(caps) &&
        is_pow2(n0) && has_single_cta_leaf(n0) && n1 % 2 == 0 &&
        compact_mixed_axis(n1 / 2, elem_bytes, caps).pack && column_bytes <= sector / 4;
    const bool rotate_dense_spectrum = desc.real_input && (packed_spectrum_columns || mixed_spectrum) && !signal &&
        n0 * elem_bytes >= wave_registers && spectrum.row_pitch == width &&
        spectrum.batch_pitch == plane && intermediate <= slot_budget / 2 &&
        local_bytes >= 2 * 16 * 16 * elem_bytes;
    const bool tiled_register_real = (outer_first || short_real_edge) && !packed_spectrum_columns && !signal &&
        wide_register_only_exchange(caps) && n0 >= 16 * wave &&
        (has_single_cta_leaf(n0) || (short_real_edge &&
            fused_fourstep_split(n0, elem_bytes, PlaneSide::checked_product(width, desc.batch)).row != 0)) &&
        spectrum.row_pitch == width && spectrum.batch_pitch == plane &&
        intermediate <= slot_budget / 2 && plane > dispatch_bound &&
        column_bytes <= sector / 4 && local_bytes >= 2 * 16 * 16 * elem_bytes;
    const bool fuse_short_rotation = tiled_register_real && short_real_edge && outer_first &&
        elem_bytes > int64_t{sizeof(uint64_t)};
    if ((tiled_register_real || rotate_dense_spectrum) && !fuse_short_rotation) {
      try {
        const auto make_rotation = [&](int64_t rows, int64_t cols) {
          auto spec = json{{"kind", "transpose2d"}, {"length", plane},
              {"n1", rows}, {"n2", cols}, {"dtype", dtype},
              {"tiled_transpose", true}, {"batch_hint", desc.batch}};
          auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
          const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
          return CyclicTranspose{std::move(kernel), blocks, plane, plane};
        };
        std::optional<CyclicTranspose> to_columns;
        if (outer_first || rotate_dense_spectrum) {
          to_columns.emplace(make_rotation(n0, width));
        }
        // Short inverse real leaves can read consecutive columns directly.
        // Keep the spectrum transposed in the temporary plane.
        const bool keep_columns = tiled_register_real && outer_first && short_real_edge;
        std::optional<CyclicTranspose> to_rows;
        if (!keep_columns) to_rows.emplace(make_rotation(width, n0));
        const AxisPitch compact_columns{width, n0, plane, false};
        auto columns = compile_slice4_axis(n0, {compact_columns, compact_columns}, FourStepIO::Complex,
                                           direction, dtype, desc, *storage, init, false);
        auto grid_batch = columns.line_limit / width;
        if (to_rows) {
          grid_batch = std::min({grid_batch, to_rows->batch_limit(), max_grid_blocks() / to_rows->blocks});
        }
        if (to_columns) {
          grid_batch = std::min({grid_batch, to_columns->batch_limit(), max_grid_blocks() / to_columns->blocks});
        }
        if (grid_batch < 1) throw std::invalid_argument("tiled 2D columns exceed grid capacity");
        const bool rotates_input = to_columns.has_value();
        const auto digest = json::array({columns.source_digest,
            rotates_input ? to_columns->compiled.launch_fingerprint() : json{},
            to_rows ? to_rows->compiled.launch_fingerprint() : json{}}).dump();
        auto name = columns.description + (rotates_input && to_rows ? " + two tiled transposes" : " + tiled transpose");
        const auto launches = columns.launches + to_rows.has_value() + rotates_input;
        const auto column_bytes_per_line = intermediate / width;
        const auto scratch_per_line = column_bytes_per_line + columns.scratch_per_line;
        Slice4Axis outer{
            [columns = std::move(columns), to_columns = std::move(to_columns), to_rows = std::move(to_rows),
             width, column_bytes_per_line](auto stream, auto src, auto scratch, auto dst, auto count, auto) {
              if (to_columns) {
                to_columns->launch(stream, src, scratch, count / width);
                src = scratch;
              }
              const auto column_scratch = columns.scratch_per_line ? scratch + column_bytes_per_line * count : 0;
              columns.launch(stream, src, column_scratch, to_rows ? scratch : dst, count, 0);
              if (to_rows) to_rows->launch(stream, scratch, dst, count / width);
            }, width * grid_batch, scratch_per_line, launches, std::move(name), 0, digest};
        const auto &real_side = outer_first ? sides.output : sides.input;
        const auto real_axis = plane_axis(real_side, n0, false);
        const auto spectrum_axis = rotates_input && !keep_columns ? plane_axis(spectrum, n0, false)
                                                                 : AxisPitch{n0, n0, plane, true};
        const auto endpoints = outer_first ? AxisEndpoints{spectrum_axis, real_axis}
                                           : AxisEndpoints{real_axis, spectrum_axis};
        const auto io = outer_first ? FourStepIO::RealInverse : FourStepIO::RealForward;
        auto inner = compile_slice4_axis(n1, endpoints, io, direction, dtype, desc, *storage, init, false);
        tile_plane_axis(inner, endpoints, outer_first ? elem_bytes : elem_bytes / 2,
                        outer_first ? elem_bytes / 2 : elem_bytes, slot_budget - intermediate);
        Slice4Passes::Pass row {n0, std::move(inner)};
        Slice4Passes::Pass col {width, std::move(outer)};
        return outer_first
            ? Slice4Passes(sides, std::move(col), std::move(row), intermediate, desc.batch, slot_budget)
            : Slice4Passes(sides, std::move(row), std::move(col), intermediate, desc.batch, slot_budget);
      } catch (const std::runtime_error &error) {
        if (trace_planning()) plan_event("tiled real plane unavailable: %s", error.what());
      } catch (const std::invalid_argument &error) {
        if (trace_planning()) plan_event("tiled real plane unavailable: %s", error.what());
      }
    }

    const bool compact_real_forward = desc.real_input && wave >= 2 * std::numeric_limits<uint32_t>::digits &&
        is_pow2(n1) && n1 <= 2 * wave && n0 <= 2 * wave;
    const bool packed_short_row = compact_real_forward && n1 <= wave &&
        (dtype == "complex128" || desc.batch > cores / n0);
    // Two adjacent real samples share a complex lane if the reflected
    // spectrum fits beside the transformed row in one wave of registers.
    const bool packed_wave_row = wide_plane_exchange(caps) && elem_bytes == sizeof(uint64_t) &&
        n1 <= wave * register_bytes / elem_bytes && n0 >= 2 * cores;
    const bool full_real_forward = (compact_real_forward && !packed_short_row) ||
        (padded_rotation && desc.real_input && !packed_wave_row);
    const bool transpose_inverse = outer_first && dtype == "complex64" &&
        wave >= 2 * std::numeric_limits<uint32_t>::digits && n0 <= 2 * wave && n1 <= 2 * wave &&
        desc.batch > 2 * cores / n0;
    // Keep the compact spectrum in row order for the coalesced row stores.
    const bool row_major_spectrum = (compact_real_forward && n1 <= wave) || packed_spectrum_columns;
    const auto short_axis = std::min(n0, n1);
    const bool transposed_dense_complex = short_axis > wave &&
        is_pow2(n0) && is_pow2(n1) && desc.batch >= ceil_div(4 * cores, short_axis);
    const bool row_major_complex = !real && !caps.value("supports_wave_gather", false) &&
        wave >= 2 * std::numeric_limits<uint32_t>::digits && n0 <= 2 * wave && n1 <= 2 * wave &&
        !transposed_dense_complex;
    // The long row pass can compact directly into contiguous short columns.
    // This layout also gives the terminal FFT a packed vector load.
    const bool dense_vector_planes = !signal && wave == 1 && dtype == "complex64" &&
        !caps.value("supports_packed_u64_io", true) && intermediate <= slot_budget / 4;
    const bool dense_vector_complex = !real && dense_vector_planes &&
        sides.input.row_pitch == n1 && sides.input.batch_pitch == plane &&
        sides.output.row_pitch == n1 && sides.output.batch_pitch == plane;
    const bool vector_mixed_plane = dense_vector_complex &&
        is_pow2(n0) && n0 > 1 && n0 <= local_bytes / (12 * elem_bytes) &&
        n1 > local_bytes / elem_bytes && !factorize_v2(n1).empty();
    // Count the packed terminal row for real transforms. A resident
    // row with natural stores can feed coalesced columns directly.
    const bool explicit_plane = !signal && supports_sector_stockham(caps);
    const bool binary_row = is_pow2(n1);
    const bool sector_producer = real && binary_row && width >= 2 * cores;
    const bool indexed = !signal && (!desc.real_input || sector_producer) &&
        wide_register_only_exchange(caps);
    // Test the producer with the same row-vector predicate as the leaf.
    // A paired producer can issue natural stores into a sector tile.
    const bool wide_tile = !signal && wide_plane_exchange(caps);
    const auto row_access = (explicit_plane || indexed || wide_tile) ? MixedAxisAccess::PairedRow : MixedAxisAccess::Aligned;
    const bool mixed_rows = !real && compact_mixed_axis(n1, elem_bytes, caps, 1, row_access).pack;
    const auto edge_tile = real && n1 % 2 == 0
        ? compact_mixed_axis(n1 / 2, elem_bytes, caps) : ResidentStockhamAxis{};
    const bool mixed_edge = edge_tile.pack != 0;
    const bool natural_row = binary_row || mixed_rows;
    constexpr int64_t sector_bytes = kColumnSectorBytes;
    const auto sector_pack = sector_bytes / elem_bytes;
    // The shape search accounts for both lane and digit padding when
    // gather is the only available exchange. Cover a full sector even
    // when the final CTA masks part of an odd Hermitian spectrum.
    const auto column_access = indexed && (!real || sector_producer) && width >= 2 * cores
        ? MixedAxisAccess::GatherColumns : MixedAxisAccess::Aligned;
    const auto column_tile = width >= cores && (explicit_plane || indexed || wide_tile) && (real || natural_row)
        ? compact_mixed_axis(n0, elem_bytes, caps, sector_pack, column_access) : ResidentStockhamAxis{};
    const bool full_sector = column_tile.pack == sector_pack;
    const bool packed_columns = explicit_plane && full_sector &&
        (!real || (ceil_power_of_two(n0) <= local_bytes / (2 * sector_bytes) &&
                   (desc.batch >= ceil_div(2 * cores * sector_pack, width) ||
                    is_pow2(column_tile.factors.front()) || is_pow2(column_tile.factors.back()))));
    // Two non-binary edge digits require both padded permutations.
    // Keep the producer's pitch unless a binary edge or a full
    // register pair leaves room for that second mask.
    const bool uniform_edge = full_sector &&
        (is_pow2(column_tile.factors.front()) || is_pow2(column_tile.factors.back()));
    const auto register_digit = caps.value("register_file_bytes_per_thread", int64_t{128}) / (2 * elem_bytes);
    const bool indexed_columns = indexed && full_sector && (real || width >= 2 * cores) &&
        (uniform_edge || column_tile.factors.front() <= register_digit);

    // For radix-two leaves the gather pitch is exact. Require two
    // neighboring transforms and two live banks for the strided edges.
    const bool dense_binary = explicit_plane && binary_row &&
        (std::min(n0, n1) > 16 * wave ||
         (!real && width >= 2 * cores && desc.batch >= ceil_div(4 * cores, width)));
    const bool paired_binary = indexed && !real && binary_row && width >= 2 * cores &&
        n0 <= local_bytes / (2 * sector_bytes);
    const bool packed_producer = explicit_plane && width >= 2 * cores &&
        (outer_first || (mixed_edge && (is_pow2(edge_tile.factors.front()) || is_pow2(edge_tile.factors.back()))));
    // A binary half row can exchange a paired Hermitian bank within
    // one live register budget. Store it naturally when adjacent strips
    // of the terminal axis fit together in cooperative memory.
    const bool paired_spectrum = explicit_plane && real && binary_row && n1 >= 8 * wave &&
        n1 / 2 <= wave * register_bytes / elem_bytes && width >= 2 * cores &&
        n0 <= local_bytes / (4 * sector_bytes) && desc.batch >= ceil_div(2 * cores, n0);
    const bool sector_spectrum = (packed_producer || indexed) && mixed_edge &&
        width >= cores && desc.batch >= ceil_div(sector_pack * cores, width) && n0 <= local_bytes / (2 * sector_bytes);
    const bool mixed_columns = (explicit_plane || indexed) && mixed_rows;
    // A direct column strip removes the strided store on the producer.
    // Cover the odd spectrum tail with a masked partial sector.
    const bool wide_columns = wide_tile && width >= 2 * cores && (natural_row || mixed_edge) &&
        (full_sector || (is_pow2(n0) && n0 >= 4 * wave && n0 <= local_bytes / (4 * sector_bytes)));
    // A second register bank permits a larger row when the corresponding
    // grouped column still fits at least half a sector in local memory.
    const bool dual_bank = is_pow2(n0) && is_pow2(n1) && n0 <= n1 &&
        n0 <= 2 * local_bytes / sector_bytes && n1 <= 2 * wave_registers / elem_bytes &&
        n1 <= local_bytes / (4 * elem_bytes) && n0 >= cores && width >= cores;
    // A padded mixed row can finish its odd digit in a second register
    // bank. Keep the column pitch natural for the packed row producer.
    const bool paired_row = !binary_row && short_static_exchange(caps) &&
        ceil_power_of_two(n1) <= 2 * wave_registers / elem_bytes &&
        ceil_power_of_two(n1) <= local_bytes / (2 * elem_bytes);
    // A padded spectrum can use both banks when a single short odd
    // butterfly finishes the column after its binary prefix.
    const bool local_spectrum = desc.real_input && paired_row && mixed_edge && !is_pow2(n0) &&
        ceil_power_of_two(n0) <= 2 * wave_registers / elem_bytes &&
        n0 / (n0 & -n0) <= std::min<int64_t>(8, register_digit);
    const bool aligned_column = (!real && natural_row) || local_spectrum;
    const bool table_plane = (!real || local_spectrum || (binary_row && n1 >= 8 * wave)) &&
        elem_bytes == sizeof(uint64_t) && prefers_local_axis(caps) &&
        (is_pow2(n0) || (aligned_column && n0 % wave == 0 &&
         compact_mixed_axis(n0, elem_bytes, caps, 1, MixedAxisAccess::Aligned).pack)) &&
        n0 >= 4 * wave && n1 >= 4 * wave && n1 % wave == 0 && has_single_cta_leaf(n1) &&
        (dual_bank || (n0 <= local_bytes / sector_bytes && (paired_row || n1 <= wave_registers / elem_bytes)));
    const auto *layout_option = std::getenv("FLAGFFT_V2_OPT_PLANE_LAYOUT");
    const std::string_view order = layout_option ? layout_option : "auto";
    if (order != "auto" && order != "columns" && order != "transpose") {
      throw PlanRejected("FLAGFFT_V2_OPT_PLANE_LAYOUT must be auto, columns or transpose");
    }
    const bool table_columns = table_plane && order != "transpose";
    const bool direct_columns = dense_strip || table_columns || packed_columns || indexed_columns || wide_columns ||
        (is_pow2(n0) && n0 >= 4 * wave && (paired_binary || paired_spectrum || sector_spectrum ||
         (!padded_rotation && n0 <= local_bytes / 64 && (mixed_columns || dense_binary))));
    const bool transposed = !direct_columns && (transpose_inverse || fuse_short_rotation ||
        (!row_major_spectrum && !row_major_complex && !outer_first &&
         (n1 == 1 || has_single_cta_leaf(n1) || mixed_rows ||
          (real && n1 % 2 == 0 && has_single_cta_leaf(n1 / 2)))));
    // Odd half-spectrum widths split most sector stores. Align the
    // inverse scratch rows without changing the external FFT distances.
    // A natural shared row consumes the padded spectrum in strips.
    // At a gather-only inverse, keep the previous alignment unless the
    // digit spills beyond a register pair and admits a full sector.
    const bool expanded_edge = indexed && sector_producer && indexed_columns &&
        column_tile.factors.front() > register_digit;
    const bool aligned_inverse = direct_columns && outer_first &&
        (elem_bytes == sizeof(uint64_t) || explicit_plane || expanded_edge) &&
        padded_width <= slot_budget / elem_bytes / n0;
    // Consecutive strips collide at the same sector offset for a
    // wave-aligned pitch. Skew the private plane only when both digits
    // fit in a wave of registers and the producer grid stays populated.
    const auto wave_storage = wave * caps.value("register_file_bytes_per_thread", int64_t{0});
    const auto shifted = width + sector_bins;
    // An odd terminal digit uses a masked strip. Leave room for the
    // displacement in its live wave instead of displacing a full row.
    const auto live_pitch = is_pow2(n0) ? width : shifted;
    const bool paired_pitch = indexed && direct_columns && !real && elem_bytes == sizeof(double) * 2 &&
        width % (wave * sector_bins) == 0 && n0 <= wave_storage / transfer_bytes &&
        live_pitch <= wave_storage / elem_bytes && desc.batch >= ceil_div(8 * cores, n0) &&
        shifted <= slot_budget / elem_bytes / n0;
    // Shared binary strips consume twice as many slots per line as
    // indexed strips. Advance by a whole strip so every vectorized
    // producer still sees a naturally aligned, private row.
    const auto wide_pitch = width + 2 * sector_bins;
    const bool skew_table = table_columns && is_pow2(width) && width >= wave * sector_bins;
    const bool shared_skew = (wide_columns || skew_table) && !real && width % (wave * sector_bins) == 0 &&
        wide_pitch <= slot_budget / elem_bytes / n0;
    const auto plain_pitch = paired_pitch ? shifted : (shared_skew ? wide_pitch : width);
    const bool aligned_forward = desc.real_input && (table_columns || (indexed && sector_producer && indexed_columns)) &&
        padded_width <= slot_budget / elem_bytes / n0;
    // A resident column CTA owns both the input and output of all
    // its transforms. Keep the scratch path for aliased user buffers.
    const bool share_plane = dense_strip || (dual_bank && table_columns && !outer_first && !transposed && !signal &&
        n1 > wave_registers / elem_bytes && (desc.real_input || n0 <= wave_registers / elem_bytes) &&
        !desc.real_output && static_axis_submission(caps, forced, replay_setting) && order == "auto" &&
        sides.output.row_pitch == width && sides.output.batch_pitch == n0 * width &&
        is_pow2(n0) && is_pow2(n1) && has_single_cta_leaf(n0));
    const auto intermediate_pitch = share_plane ? width : transposed ? rotation_pitch :
        ((aligned_inverse || aligned_forward) ? padded_width : plain_pitch);
    const auto intermediate_elements = PlaneSide::checked_product(intermediate_pitch, transposed ? width : n0);
    const auto live_intermediate = PlaneSide::checked_product(intermediate_elements, elem_bytes);
    AxisPitch inner_temp {n0, intermediate_pitch, intermediate_elements, transposed};
    AxisPitch outer_temp {width, intermediate_pitch, intermediate_elements, !transposed};
    const auto &in = sides.input;
    const auto &out = sides.output;
    const auto compile_axis = [&](int64_t length, const AxisEndpoints &ends, FourStepIO io,
                                  bool signal_axis, bool full_real = false) {
      return compile_slice4_axis(length, ends, io, direction, dtype, desc, *storage, init,
                                 signal_axis, full_real);
    };
    const auto plane_fft = [&](int64_t length, const AxisEndpoints &ends, FourStepIO io,
                               bool signal_axis, bool full_real = false) {
      const auto vector_smem = caps.value("max_dynamic_shared_memory", int64_t{0});
      const auto lines = ends.output.lines;
      const auto elem_bytes = complex_bytes_for(dtype);
      if (io == FourStepIO::Complex && !signal_axis && ends.output.transposed) {
        if (auto node = long_dif(length, ends)) return std::move(*node);
      }
      if (!real && wave == 1 && !caps.value("supports_packed_u64_io", true) &&
          dtype == "complex64" && length > 1 && is_pow2(length) &&
          length <= vector_smem / (12 * elem_bytes) && intermediate <= slot_budget / 2 &&
          vector_smem >= 2 * 32 * 32 * elem_bytes && desc.batch > dispatch_bound / plane &&
          !ends.input.transposed && ends.input.row_pitch == length &&
          ends.input.plane_pitch == plane && ends.output.transposed &&
          ends.output.row_pitch == lines && ends.output.plane_pitch >= plane) {
        try {
          const bool split = length >= 4 * 32 && lines >= 4 * 32 && lines % 32 == 0;
          auto rotation = plane_rotation(lines, length, ends.output.plane_pitch, split);
          auto leaf = compile_slice4_vector_axis(length, FourStepIO::Complex,
              PlaneSide::checked_product(lines, desc.batch), direction, dtype,
              desc.device_arch, vector_smem, *storage, init, false, false, true);
          const auto grid_batch = max_grid_blocks() / rotation.blocks;
          if (grid_batch && leaf.line_limit >= lines) {
            const auto limit = std::min(leaf.line_limit, PlaneSide::checked_product(lines, grid_batch));
            auto name = leaf.description + " + Transpose2D(" + rotation.compiled.describe() + ")";
            auto digest = json::array({leaf.source_digest, rotation.compiled.launch_fingerprint()}).dump();
            return Slice4Axis{[leaf = std::move(leaf), rotation = std::move(rotation), lines](
                                  auto stream, auto input, auto scratch, auto output, auto count, auto) {
                                leaf.launch(stream, input, 0, scratch, count, 0);
                                rotation.launch(stream, scratch, output, count / lines);
                              }, limit, intermediate / lines, 2, std::move(name), 0, std::move(digest)};
          }
        } catch (const std::exception &e) {
          std::fprintf(stderr, "[flagfft-v2] compact vector plane axis unavailable: %s\n", e.what());
        }
      }
      const bool wide_register_exchange = wide_register_only_exchange(caps);
      const bool tiled_real_forward = wide_register_exchange && io == FourStepIO::RealForward;
      const auto output_width = tiled_real_forward ? length / 2 + 1 : length;
      if (padded_rotation) return compile_axis(length, ends, io, signal_axis, full_real);
      const auto &strided = ends.output;
      const auto smem = caps.value("max_dynamic_shared_memory", int64_t{0});
      const auto tune_mode = autotune_mode_v2();
      if (tune_mode == "off" && wide_register_exchange && io == FourStepIO::Complex &&
          !signal_axis && !ends.input.transposed && ends.input.row_pitch == length &&
          strided.transposed && strided.row_pitch == lines && strided.plane_pitch == plane &&
          lines <= wave && length > kMaxCt2dElements && plane > dispatch_bound &&
          intermediate <= slot_budget / 3 && smem >= 2 * 16 * 16 * elem_bytes) {
        const auto split = fused_fourstep_split(length, elem_bytes, lines * desc.batch);
        if (split.row) {
          // Inner packs fill sectors inside the FFT. Keep those packs
          // contiguous, then rotate into the user's short rows by tiles.
          try {
            const AxisPitch compact{lines, length, plane, false};
            auto plain = compile_axis(length, {ends.input, compact}, io, false);
            auto spec = json{{"kind", "transpose2d"}, {"length", plane}, {"n1", lines},
                {"n2", length}, {"dtype", dtype}, {"tiled_transpose", true}, {"batch_hint", desc.batch}};
            auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
            const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
            CyclicTranspose transpose{std::move(kernel), blocks, plane, plane};
            const auto grid_batch = std::min(transpose.batch_limit(), max_grid_blocks() / blocks);
            const auto limit = std::min(plain.line_limit, lines * grid_batch);
            if (plain.launches == 2 && limit >= lines) {
              const auto plane_bytes_per_line = intermediate / lines;
              const auto scratch_bytes = plane_bytes_per_line + plain.scratch_per_line;
              auto name = plain.description + " + Transpose2D(" + transpose.compiled.describe() + ")";
              auto digest = json::array({plain.source_digest, transpose.compiled.launch_fingerprint()}).dump();
              return Slice4Axis{
                  [plain = std::move(plain), transpose = std::move(transpose), lines, plane_bytes_per_line](
                      auto stream, auto input, auto scratch, auto output, auto count, auto) {
                    plain.launch(stream, input, scratch + count * plane_bytes_per_line, scratch, count, 0);
                    transpose.launch(stream, scratch, output, count / lines);
                  }, limit, scratch_bytes, 3, std::move(name), 0, std::move(digest)};
            }
          } catch (const std::exception &error) {
            if (trace_planning()) plan_event("tiled FourStep axis unavailable: %s", error.what());
          }
        }
      }
      auto fused = compile_axis(length, ends, io, signal_axis, full_real);
      if ((real && !tiled_real_forward) || !caps.value("is_simt", true) || wave < 16 || !strided.transposed ||
          strided.row_pitch != lines || ends.input.transposed || length < 16 * wave ||
          strided.row_pitch < (8 * 1024) / elem_bytes || !has_single_cta_leaf(length) ||
          intermediate > slot_budget / 2 || smem < 2 * 16 * 16 * elem_bytes) {
        return fused;
      }
      // Estimate the number of adjoining stores that fit while leaving room
      // for two cooperative CTAs. A separate tiled store has one full extra
      // read and write, and leaves the FFT with contiguous endpoints.
      constexpr int64_t sector_bytes = 64;
      const auto tile_bytes = PlaneSide::checked_product(length, elem_bytes);
      const auto resident_pack = smem / 2 / tile_bytes;
      const auto aligned_pack = std::gcd(lines, sector_bytes / elem_bytes);
      const auto packed_bytes = std::bit_floor(static_cast<uint64_t>(
          std::min(resident_pack, aligned_pack))) * elem_bytes;
      const auto split_bytes = 4 * static_cast<long double>(intermediate);
      const auto fused_bytes = static_cast<long double>(intermediate) *
          (2 + sector_bytes / std::max<long double>(packed_bytes, elem_bytes));
      const bool cooperative = caps.value("supports_tle_smem", false) &&
          caps.value("supports_wave_gather", false) && caps.value("supports_fast_trig", false);
      const bool narrow_store = !caps.value("supports_tle_smem", false) &&
          packed_bytes <= sector_bytes / 4;
      const bool analytic_split = is_pow2(length) && (cooperative || narrow_store) &&
          (packed_bytes > 0 || wide_register_exchange) &&
          fused_bytes >= split_bytes && plane > dispatch_bound;
      if (tune_mode == "off" && !analytic_split) {
        if (trace_planning()) {
          plan_event("plane_rotation selected=fused fused_bytes=%.0Lf tiled_bytes=%.0Lf", fused_bytes, split_bytes);
        }
        return fused;
      }
      const auto spec = json{{"kind", "transpose2d"}, {"length", plane}, {"n1", lines},
                             {"n2", output_width}, {"dtype", dtype}, {"tiled_transpose", true},
                             {"batch_hint", desc.batch}};
      try {
        auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
        const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
        const AxisPitch compact{lines, output_width, plane, false};
        auto plain = compile_axis(length, {ends.input, compact}, io, false, full_real);
        CyclicTranspose transpose{std::move(kernel), blocks, plane, strided.plane_pitch};
        const auto grid_batch = max_grid_blocks() / blocks;
        const auto batch = std::min({desc.batch, kV2MaxGridYZ, slot_budget / (2 * intermediate),
                                     grid_batch, fused.line_limit / lines, plain.line_limit / lines});
        if (batch < 1) return fused;
        const auto fused_batch = std::min({desc.batch, kV2MaxGridYZ, slot_budget / intermediate,
                                           fused.line_limit / lines});
        const auto fused_chunks = ceil_div(desc.batch, std::max<int64_t>(1, fused_batch));
        const auto tiled_chunks = ceil_div(desc.batch, batch);
        const bool no_extra_chunks = fused_batch > 0 && tiled_chunks <= fused_chunks;
        // At dense sizes, savings from coalesced stores can pay for the
        // extra launches caused by a smaller two-buffer workspace chunk.
        const auto saved_bytes = (fused_bytes - split_bytes) * desc.batch;
        const auto launch_cost = static_cast<long double>(dispatch_bound) * elem_bytes *
            (2 * tiled_chunks - fused_chunks);
        const bool pay_for_chunks = wide_register_exchange && fused_batch > 0 &&
            tiled_chunks > fused_chunks && saved_bytes > launch_cost;
        const auto measured_tiled = [&] {
          const auto extent = [&](const AxisPitch &axis, int64_t n, int64_t components) {
            return TuneEndpoint(n, components, n, axis_spec(axis)).capacity(lines * batch) * (elem_bytes / 2);
          };
          const auto key = json{2, spec, axis_spec(ends.input), axis_spec(ends.output), direction,
              build_device_json(desc.device_arch), fused.source_digest, plain.source_digest,
              transpose.compiled.source_digest, transpose.compiled.kernel->num_warps,
              transpose.compiled.kernel->num_stages, batch}.dump();
          return prefer_measured_rotation(key, fused, plain, transpose, lines, batch,
              extent(ends.input, length, tiled_real_forward ? 1 : 2),
              extent(strided, output_width, 2), intermediate * batch, false, false, init);
        };
        const bool use_tiled = tune_mode == "off" ? no_extra_chunks || pay_for_chunks : measured_tiled();
        if (trace_planning()) {
          plan_event("plane_rotation selected=%s fused_bytes=%.0Lf tiled_bytes=%.0Lf "
                     "fused_batch=%lld tiled_batch=%lld tiled_extra_launches=1",
                     use_tiled ? "tiled" : "fused", fused_bytes, split_bytes,
                     static_cast<long long>(fused_batch), static_cast<long long>(batch));
        }
        if (use_tiled) {
          const auto limit = std::min(plain.line_limit, lines * grid_batch);
          const auto name = plain.description + " + Transpose2D(" + transpose.compiled.describe() + ")";
          auto source_digest = json::array({plain.source_digest, transpose.compiled.launch_fingerprint()}).dump();
          return Slice4Axis{
              [plain = std::move(plain), transpose = std::move(transpose), lines](
                  auto stream, auto input, auto scratch, auto output, auto count, auto) {
                plain.launch(stream, input, 0, scratch, count, 0);
                transpose.launch(stream, scratch, output, count / lines);
              }, limit, intermediate / lines, 2, name, 0, std::move(source_digest)};
        }
      } catch (const std::exception &e) {
        std::fprintf(stderr, "[flagfft-v2] tiled 2D axis alternative unavailable: %s\n", e.what());
      }
      return fused;
    };
    if (vector_mixed_plane) {
      const AxisPitch columns {width, n0, plane, false};
      const AxisPitch rotated {n0, n0, plane, true};
      const AxisEndpoints row_ends {plane_axis(in, n0, false), rotated};
      if (auto rows = long_dif(n1, row_ends)) {
        try {
          auto cols = plane_fft(n0, {columns, plane_axis(out, width, true)}, FourStepIO::Complex, false);
          return Slice4Passes(sides, {n0, std::move(*rows)}, {width, std::move(cols)},
                             intermediate, desc.batch, slot_budget);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("mixed vector plane unavailable: %s", error.what());
        }
      }
    }
    const bool dense_spectrum = real && dense_vector_planes &&
        spectrum.row_pitch == width && spectrum.batch_pitch == plane;
    const bool tall_columns = dense_vector_planes && n0 > local_bytes / elem_bytes &&
        !factorize_v2(n0).empty() && has_single_cta_leaf(n1) && n1 <= local_bytes / (48 * elem_bytes);
    const bool vector_tall_plane = (dense_vector_complex || dense_spectrum) && tall_columns;
    // A complete group of short rows can rotate directly into the
    // compact batched ABI of the matrix product. This removes its pack
    // pass and exposes contiguous conjugate bands even for odd pitches.
    if (tall_columns && group1 >= transfer_bins && n0 % 2 &&
        width * desc.batch >= ceil_div(cores, 2) && width >= transfer_bins) {
      try {
        const AxisPitch line{1, n0, n0, false};
        if (auto matrix = compile_matrix_fourstep_axis(n0, {line, line}, FourStepIO::Complex,
                direction, dtype, desc.device_arch, width * desc.batch, slot_budget - intermediate,
                caps, *storage, init, /*short_axis=*/false, /*allow_plane_accumulator=*/false,
                /*plane_edges=*/false, /*standalone=*/true, /*mixed_ct=*/false, MatrixAxisTiling::ColumnBands)) {
          auto rotation = outer_first ? plane_rotation(n0, width, plane, false, &spectrum)
                                      : plane_rotation(width, n0, plane, false, &spectrum);
          const auto limit = std::min(matrix->line_limit, width *
              std::min(rotation.batch_limit(), max_grid_blocks() / rotation.blocks));
          const auto scratch = matrix->scratch_per_line;
          const auto launches = matrix->launches + 1;
          auto name = matrix->description + " + Transpose2D(" + rotation.compiled.describe() + ")";
          auto digest = json::array({matrix->source_digest, rotation.compiled.launch_fingerprint()}).dump();
          Slice4Axis col{
              [matrix = std::move(*matrix), rotation = std::move(rotation), width, outer_first](
                  auto stream, auto src, auto tmp, auto dst, auto count, auto) {
                // The compact plane is always internal. The matrix mix
                // consumes it before the finish stage writes it back.
                if (outer_first) {
                  rotation.launch(stream, src, dst, count / width);
                  matrix.launch(stream, dst, tmp, dst, count, 0);
                } else {
                  matrix.launch(stream, src, tmp, src, count, 0);
                  rotation.launch(stream, src, dst, count / width);
                }
              }, limit, scratch, launches, std::move(name), 0, std::move(digest)};
          const auto edge = plane_axis(row_side, n0, false);
          const AxisPitch columns{n0, n0, plane, true};
          const auto io = !real ? FourStepIO::Complex :
              outer_first ? FourStepIO::RealInverse : FourStepIO::RealForward;
          const auto ends = outer_first ? AxisEndpoints{columns, edge} : AxisEndpoints{edge, columns};
          auto row = compile_vector_axis_fft(n1, ends, io, direction, dtype, desc.device_arch,
                                             *storage, init, half_rows, n0 >= 2 * cores * row_group ? cores : 0);
          auto passes = outer_first
              ? Slice4Passes(sides, {width, std::move(col)}, {n0, std::move(row)}, intermediate, desc.batch, slot_budget)
              : Slice4Passes(sides, {n0, std::move(row)}, {width, std::move(col)}, intermediate, desc.batch, slot_budget);
          short_first_matrix[inverse] = true;
          return passes;
        }
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("batched matrix columns unavailable: %s", error.what());
      }
    }
    if (!real && vector_tall_plane && !is_pow2(n1) && n1 % sector_bins == 0 &&
        supports_vector_matrix_fourstep(dtype, caps)) {
      try {
        const auto column_ends = AxisEndpoints{plane_axis(in, width, true), plane_axis(out, width, true)};
        if (auto columns = compile_matrix_fourstep_axis(n0, column_ends, FourStepIO::Complex,
                direction, dtype, desc.device_arch, width * desc.batch,
                slot_budget - intermediate, caps, *storage, init, false, desc.batch == 1)) {
          const auto row_ends = AxisEndpoints{plane_axis(in, n0, false), plane_axis(out, n0, false)};
          auto rows = compile_axis(n1, row_ends, FourStepIO::Complex, false);
          auto passes = Slice4Passes(sides, {n0, std::move(rows)}, {width, std::move(*columns)},
                                     intermediate, desc.batch, slot_budget);
          short_first_matrix[inverse] = true;
          return passes;
        }
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("short-first matrix plane unavailable: %s", error.what());
      }
    }
    if (vector_tall_plane) {
      const AxisPitch columns {width, n0, plane, false};
      constexpr int64_t sector_bytes = 32;
      const auto sector = sector_bytes / elem_bytes;
      const auto natural_pitch = outer_first ? ceil_div(width, sector) * sector : width;
      const auto natural_plane = PlaneSide::checked_product(n0, natural_pitch);
      const auto natural_bytes = PlaneSide::checked_product(natural_plane, elem_bytes);
      const AxisPitch natural {width, natural_pitch, natural_plane, true};
      if (auto dif = compile_matrix_fourstep_axis(n0, {{width, width, plane, true}, natural},
              FourStepIO::Complex, direction, dtype, desc.device_arch, width * desc.batch,
              slot_budget - natural_bytes, caps, *storage, init, false, false, desc.real_input)) {
        try {
          const AxisPitch packed_rows{n0, natural_pitch, natural_plane, false};
          const auto io = outer_first ? FourStepIO::RealInverse :
              real ? FourStepIO::RealForward : FourStepIO::Complex;
          const auto row_ends = outer_first
              ? AxisEndpoints{packed_rows, plane_axis(out, n0, false)}
              : AxisEndpoints{plane_axis(in, n0, false), packed_rows};
          auto rows = real || !is_pow2(n1) ? compile_axis(n1, row_ends, io, false) :
              compile_slice4_vector_axis(n1, io, PlaneSide::checked_product(n0, desc.batch),
                                          direction, dtype, desc.device_arch, local_bytes, *storage, init);
          tile_plane_axis(rows, row_ends, outer_first ? elem_bytes : in.element_bytes,
                          outer_first ? out.element_bytes : elem_bytes, slot_budget - natural_bytes);
          Slice4Passes::Pass col{width, std::move(*dif)};
          Slice4Passes::Pass row{n0, std::move(rows)};
          return desc.real_input
              ? Slice4Passes(sides, std::move(row), std::move(col), natural_bytes, desc.batch, slot_budget)
              : Slice4Passes(sides, std::move(col), std::move(row), natural_bytes, desc.batch, slot_budget);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("rotated matrix input plane unavailable: %s", error.what());
        }
      }
      if (auto dif = long_dif(n0, {columns, natural}, false, natural_bytes)) {
        try {
          auto transpose = plane_rotation(n0, width, plane, false);
          const auto blocks = transpose.blocks;
          const AxisPitch packed_rows{n0, natural_pitch, natural_plane, false};
          const auto io = outer_first ? FourStepIO::RealInverse :
              real ? FourStepIO::RealForward : FourStepIO::Complex;
          const auto row_ends = outer_first
              ? AxisEndpoints{packed_rows, plane_axis(out, n0, false)}
              : AxisEndpoints{plane_axis(in, n0, false), packed_rows};
          auto rows = real || !is_pow2(n1) ? compile_axis(n1, row_ends, io, false) :
              compile_slice4_vector_axis(n1, io, PlaneSide::checked_product(n0, desc.batch),
                                          direction, dtype, desc.device_arch, local_bytes, *storage, init);
          tile_plane_axis(rows, row_ends, outer_first ? elem_bytes : in.element_bytes,
                          outer_first ? out.element_bytes : elem_bytes, slot_budget - natural_bytes);
          const auto limit = std::min(dif->line_limit, width * (max_grid_blocks() / blocks));
          auto name = "Transpose2D(" + transpose.compiled.describe() + ") + " + dif->description;
          auto digest = json::array({transpose.compiled.launch_fingerprint(), dif->source_digest}).dump();
          const auto launches = dif->launches + 1;
          const auto scratch = dif->scratch_per_line;
          Slice4Axis first{
              [transpose = std::move(transpose), dif = std::move(*dif), width](
                  auto stream, auto src, auto tmp, auto dst, auto count, auto) {
                transpose.launch(stream, src, dst, count / width);
                dif.launch(stream, dst, tmp, dst, count, 0);
              }, limit, scratch, launches, std::move(name), 0, std::move(digest)};
          Slice4Passes::Pass col{width, std::move(first)};
          Slice4Passes::Pass row{n0, std::move(rows)};
          return desc.real_input
              ? Slice4Passes(sides, std::move(row), std::move(col), intermediate, desc.batch, slot_budget)
              : Slice4Passes(sides, std::move(col), std::move(row), natural_bytes, desc.batch, slot_budget);
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("tall vector plane unavailable: %s", error.what());
        }
      }
    }
    const auto inner_ends = outer_first ? AxisEndpoints{inner_temp, plane_axis(out, n0, false)}
                                       : AxisEndpoints{plane_axis(in, n0, false), inner_temp};
    auto inner = desc.real_output
        ? compile_axis(n1, inner_ends, FourStepIO::RealInverse, signal && outer_first)
        : plane_fft(n1, inner_ends, desc.real_input ? FourStepIO::RealForward : FourStepIO::Complex,
                    false, full_real_forward);
    const auto outer_ends = outer_first ? AxisEndpoints{plane_axis(in, width, true), outer_temp}
                                       : AxisEndpoints{outer_temp, plane_axis(out, width, true)};
    auto outer = plane_fft(n0, outer_ends, FourStepIO::Complex, signal && !outer_first);
    const auto bytes = complex_bytes_for(dtype);
    tile_plane_axis(inner, inner_ends, outer_first ? bytes : in.element_bytes,
                    outer_first ? out.element_bytes : bytes, slot_budget - live_intermediate);
    tile_plane_axis(outer, outer_ends, bytes, bytes, slot_budget - live_intermediate);
    // When a plane supplies two sector tiles per core, consume the
    // aligned spectrum immediately and reuse the same scratch for the
    // next plane. Smaller grids still batch across planes.
    if (aligned_inverse && !(grouped_inverse && table_columns) &&
        elem_bytes == sizeof(uint64_t) && !wide_columns && !paired_spectrum &&
        width >= 2 * sector_bins * cores && outer.launches == 1 && inner.launches == 1) {
      outer.line_limit = std::min(outer.line_limit, width);
    }
    Slice4Passes::Pass row {n0, std::move(inner)};
    Slice4Passes::Pass col {width, std::move(outer)};
    if (outer_first) {
      return Slice4Passes(sides, std::move(col), std::move(row), live_intermediate, desc.batch, slot_budget);
    }
    Slice4Passes passes(sides, std::move(row), std::move(col), live_intermediate, desc.batch, slot_budget);
    passes.stage_in_output = share_plane && passes.passes[1].second.launches == 1 &&
        passes.bytes_per_batch == passes.intermediate_bytes;
    return passes;
  };
  const auto build = [&](bool inverse) {
    std::optional<Slice4Passes> inplace;
    if (real && !layout.aliases_safely()) {
      auto padded = layout;
      auto &real_side = inverse ? padded.output : padded.input;
      const auto &complex_side = inverse ? padded.input : padded.output;
      const auto padded_width = 2 * width;
      const auto pitch = PlaneSide::checked_product(n0, padded_width);
      if (real_side.row_pitch == n1 &&
          (real_side.batch_pitch == n0 * n1 || real_side.batch_pitch == pitch) &&
          complex_side.row_pitch == width && complex_side.batch_pitch == plane) {
        PlaneSide::checked_product(PlaneSide::checked_product(pitch, real_side.element_bytes), desc.batch);
        real_side = {padded_width, pitch, pitch, real_side.element_bytes};
        inplace.emplace(build_passes(padded, inverse));
      }
    }
    const bool replay_output = dense_strip && adaptor::CudaGraph::can_probe_ordered_replay();
    return std::make_shared<Slice4TwoDimNode>(build_passes(layout, inverse), std::move(inplace),
                                              desc.batch, storage, false, replay_output);
  };
  V2CompiledPlan result;
  auto forward = desc.real_output ? nullptr : build(false);
  auto inverse = desc.real_input ? nullptr : build(true);
  if (probe_graph) {
    for (const auto &node : {forward, inverse}) {
      if (node) storage->counter_blocks =
          std::max(storage->counter_blocks, node->passes().passes[1].second.completion_blocks);
    }
    const auto counter_bytes = storage->counter_blocks * static_cast<int64_t>(sizeof(uint64_t));
    if (storage->counter_blocks && storage->bytes <= slot_budget / 2 &&
        counter_bytes <= slot_budget - 2 * storage->bytes) {
      storage->waiter = compile_v2_kernel({{"kind", "completion_wait"}, {"length", 1}},
                                           desc.device_arch, V2Mode::Slice4);
    }
    const auto &plan = (forward ? forward : inverse)->passes();
    storage->submission = select_slice4_submission(plan, desc.batch, slot_budget, init, storage->waiter,
        storage->tables.empty() && adaptor::has_native_stream_id() &&
        storage->bytes <= static_cast<int64_t>(kMaxScratchBlockBytes), caps,
        static_axis_submission(caps, forced, replay_setting));
    if (replay_setting && storage->submission == Slice4Submission::Direct) {
      storage->submission = Slice4Submission::EventGraph;
    }
  }
  result.forward = std::move(forward);
  result.inverse = std::move(inverse);
  // The short matrix can consume the compact long-axis output directly.
  // Each store owns complete sectors in a dense short row.
  constexpr int64_t sector_bytes = 32;
  const auto complex_bytes = complex_bytes_for(dtype);
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  if (!probe_graph && !desc.real_input && !desc.real_output &&
      supports_vector_matrix_fourstep(dtype, caps) && n0 > local / complex_bytes &&
      n1 >= 16 && n1 <= local / (384 * complex_bytes) && !is_pow2(n1) &&
      n1 % (sector_bytes / complex_bytes) == 0 &&
      layout.input.row_pitch == n1 && layout.output.row_pitch == n1 &&
      layout.input.batch_pitch == plane && layout.output.batch_pitch == plane) {
    const AxisEndpoints axes{plane_axis(layout.input, n1, true), plane_axis(layout.output, n1, true)};
    for (auto *node : {&result.forward, &result.inverse}) {
      const bool inverse = node == &result.inverse;
      if (!*node || short_first_matrix[inverse]) continue;
      const char *dir = inverse ? "inverse" : "forward";
      auto table_storage = std::make_shared<Slice4Storage>();
      auto pass = compile_matrix_fourstep_axis(n0, axes, FourStepIO::Complex, dir, dtype, desc.device_arch,
          n1 * desc.batch, slot_budget, caps, *table_storage, init, true);
      if (pass) {
        *node = std::make_shared<V2MatrixFourStepNode>(
            layout.input.batch_bytes(), layout.output.batch_bytes(), std::move(*pass),
            std::move(table_storage), n1);
      }
    }
  }
  if (!probe_graph && !desc.real_output && is_pow2(n0) && n0 >= 4 &&
      n0 <= caps.value("max_dynamic_shared_memory", int64_t{0}) /
            (12 * complex_bytes_for(dtype) * 8) &&
      layout.input.row_pitch == n1 && layout.input.batch_pitch == n0 * n1 &&
      layout.output.row_pitch == width && layout.output.batch_pitch == plane) {
    const AxisEndpoints axes{plane_axis(layout.input, n0, false), plane_axis(layout.output, n0, false)};
    const auto io = desc.real_input ? FourStepIO::RealForward : FourStepIO::Complex;
    for (auto *node : {&result.forward, &result.inverse}) {
      if (!*node) continue;
      const char *dir = node == &result.forward ? "forward" : "inverse";
      auto table_storage = std::make_shared<Slice4Storage>();
      auto pass = compile_matrix_fourstep_axis(n1, axes, io, dir, dtype, desc.device_arch,
          n0 * desc.batch, slot_budget, caps, *table_storage, init, true);
      if (pass) {
        *node = std::make_shared<V2MatrixFourStepNode>(
            layout.input.batch_bytes(), layout.output.batch_bytes(), std::move(*pass),
            std::move(table_storage), n0, desc.real_input ? std::move(*node) : nullptr);
      }
    }
  }
  if (storage->submission == Slice4Submission::CounterGraph) {
    try {
      for (auto &slot : storage->graphs) {
        slot.buffer.allocate_ordered(storage->bytes + storage->counter_blocks * sizeof(uint64_t), init.get());
        launch_completion(storage->waiter, init.get(), slot.buffer.get() + storage->bytes,
                          storage->counter_blocks, 0);
      }
    } catch (...) {
      init.sync();
      throw;
    }
    init.sync();
  }
  result.summary = "V2Router(mode=slice4)";
  return result;
}

VolumeLayout volume_layout(const FlagFFTPlanDesc &desc, const std::string &dtype) {
  const auto n0 = desc.n[0], n1 = desc.n[1], n2 = desc.n[2];
  const auto side = [&](const std::vector<int64_t> &embed, int64_t distance,
                        int64_t width, bool real) -> VolumeSide {
    if (embed.size() != 3 || embed[0] < n0 || embed[1] < n1 || embed[2] < width) {
      throw std::invalid_argument("3D embed does not cover the logical extent");
    }
    const auto slice_pitch = PlaneSide::checked_product(embed[1], embed[2]);
    const auto volume_pitch = PlaneSide::checked_product(embed[0], slice_pitch);
    if (distance < volume_pitch) throw std::invalid_argument("3D batch pitch overlaps volumes");
    VolumeSide layout {embed[2], slice_pitch, volume_pitch, distance,
                       real ? real_bytes_for(dtype) : complex_bytes_for(dtype)};
    layout.span_bytes(desc.batch);
    return layout;
  };
  return {side(desc.inembed, desc.idist, desc.real_output ? n2 / 2 + 1 : n2, desc.real_input),
          side(desc.onembed, desc.odist, desc.real_input ? n2 / 2 + 1 : n2, desc.real_output)};
}

struct Slice4ThreeDimPasses {
  using Pass = std::pair<int64_t, Slice4Axis>;
  VolumeLayout layout;
  std::array<Pass, 3> passes;
  Slice4ThreeDimMode mode;
  int64_t num_buffers;
  int64_t volume_bytes;
  int64_t bytes_per_batch;
  int64_t chunk;
  std::array<std::optional<CyclicTranspose>, 3> transposes;

  Slice4ThreeDimPasses(VolumeLayout layout, Pass first, Pass second, Pass third,
                       Slice4ThreeDimMode mode, int64_t num_buffers, int64_t volume_bytes,
                       int64_t batch, int64_t budget, int64_t max_chunk,
                       std::array<std::optional<CyclicTranspose>, 3> transposes = {})
      : layout(layout), passes{std::move(first), std::move(second), std::move(third)},
        mode(mode), num_buffers(num_buffers), volume_bytes(volume_bytes),
        bytes_per_batch(PlaneSide::checked_product(num_buffers, volume_bytes)),
        chunk(std::min({batch, kV2MaxGridYZ, max_chunk})), transposes(std::move(transposes)) {
    int64_t scratch = 0;
    for (const auto &[lines, axis] : passes) {
      // A rebased tile must end before the next volume, including its padding.
      const auto resident = axis.tile_lines ? axis.tile_lines : lines;
      scratch = std::max(scratch, PlaneSide::checked_product(resident, axis.scratch_per_line));
      chunk = std::min(chunk, axis.tile_lines ? int64_t{1} : axis.line_limit / lines);
    }
    for (const auto &rotation : this->transposes) {
      if (rotation) chunk = std::min({chunk, rotation->batch_limit(), max_grid_blocks() / rotation->blocks});
    }
    if (bytes_per_batch > budget || scratch > budget - bytes_per_batch) {
      throw std::invalid_argument("3D volume and axis scratch exceed the per-stream budget");
    }
    bytes_per_batch += scratch;
    chunk = std::min(chunk, budget / bytes_per_batch);
    if (chunk < 1) throw std::invalid_argument("3D volume exceeds the workspace or grid budget");
    chunk = balanced_volume_chunk(batch, chunk);
  }

  bool uses_output_as_intermediate() const {
    return mode == Slice4ThreeDimMode::CyclicViaOutput ||
           ((mode == Slice4ThreeDimMode::PlaneLocalHybrid || mode == Slice4ThreeDimMode::PlaneLocalCyclic) &&
            num_buffers == 1);
  }
};

void launch_slice4_3d(const Slice4ThreeDimPasses &plan, int64_t batch, adaptor::StreamHandle stream,
                      adaptor::DevicePtr input, adaptor::DevicePtr intermediate,
                      adaptor::DevicePtr output, adaptor::DevicePtr completion = 0) {
  const auto buf_span = plan.volume_bytes * plan.chunk;
  const auto buf_a = intermediate;
  const auto buf_b = plan.num_buffers > 1 ? intermediate + buf_span : 0;
  const auto scratch = intermediate + plan.num_buffers * buf_span;
  const auto in_pitch = plan.layout.input.batch_bytes();
  const auto out_pitch = plan.layout.output.batch_bytes();
  const auto &[p0_lines, p0] = plan.passes[0];
  const auto &[p1_lines, p1] = plan.passes[1];
  const auto &[p2_lines, p2] = plan.passes[2];
  const auto &[t0, t1, t2] = plan.transposes;
  for (int64_t offset = 0; offset < batch; offset += plan.chunk) {
    const auto count = std::min(batch - offset, plan.chunk);
    const auto src = input + offset * in_pitch;
    const auto dst = output + offset * out_pitch;
    switch (plan.mode) {
      case Slice4ThreeDimMode::CyclicViaOutput:
        p0.launch(stream, src, scratch, t0 ? buf_a : dst, p0_lines * count, 0);
        if (t0) t0->launch(stream, buf_a, dst, count);
        p1.launch(stream, dst, scratch, t1 ? dst : buf_a, p1_lines * count, 0);
        if (t1) t1->launch(stream, dst, buf_a, count);
        p2.launch(stream, buf_a, scratch, t2 ? buf_a : dst, p2_lines * count, completion);
        if (t2) t2->launch(stream, buf_a, dst, count);
        break;
      case Slice4ThreeDimMode::InverseCyclicStore:
        t0->launch(stream, src, buf_a, count);
        p0.launch(stream, buf_a, scratch, buf_a, p0_lines * count, 0);
        t1->launch(stream, buf_a, buf_b, count);
        // The cyclic write changes the address of every live row.
        p1.launch(stream, buf_b, scratch, buf_a, p1_lines * count, 0);
        p2.launch(stream, buf_a, scratch, dst, p2_lines * count, completion);
        break;
      case Slice4ThreeDimMode::CyclicTwoBuffers:
      case Slice4ThreeDimMode::PlaneLocalHybridInverse:
      case Slice4ThreeDimMode::PlaneLocalCyclicInverse:
      case Slice4ThreeDimMode::PlaneLocalCyclicOuterFirst:
      case Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst:
        if (t0) t0->launch(stream, src, buf_a, count);
        p0.launch(stream, t0 ? buf_a : src, scratch, buf_a, p0_lines * count, 0);
        if (t1) t1->launch(stream, buf_a, buf_b, count);
        p1.launch(stream, t1 ? buf_b : buf_a, scratch, buf_b, p1_lines * count, 0);
        if (t2) t2->launch(stream, buf_b, buf_a, count);
        p2.launch(stream, t2 ? buf_a : buf_b, scratch, dst, p2_lines * count, completion);
        break;
      case Slice4ThreeDimMode::PlaneLocalCyclic:
      case Slice4ThreeDimMode::PlaneLocalHybrid: {
        const auto first = plan.num_buffers == 1 ? dst : buf_a;
        const auto second = plan.num_buffers == 1 ? buf_a : buf_b;
        p0.launch(stream, src, scratch, first, p0_lines * count, 0);
        p1.launch(stream, first, scratch, t1 ? first : second, p1_lines * count, 0);
        if (t1) t1->launch(stream, first, second, count);
        p2.launch(stream, second, scratch, t2 ? second : dst, p2_lines * count, completion);
        if (t2) t2->launch(stream, second, dst, count);
        break;
      }
      case Slice4ThreeDimMode::PlaneThenInPlace:
        p0.launch(stream, src, scratch, buf_a, p0_lines * count, 0);
        p1.launch(stream, buf_a, scratch, dst, p1_lines * count, 0);
        p2.launch(stream, dst, scratch, dst, p2_lines * count, completion);
        break;
      case Slice4ThreeDimMode::StridedMidInPlace:
        p0.launch(stream, src, scratch, buf_a, p0_lines * count, 0);
        p1.launch(stream, buf_a, scratch, buf_a, p1_lines * count, 0);
        p2.launch(stream, buf_a, scratch, dst, p2_lines * count, completion);
        break;
    }
  }
}

std::pair<std::size_t, json> measure_plane_local(
    const VolumeLayout &layout, int64_t batch, bool inplace,
    const std::array<std::optional<Slice4ThreeDimPasses>, 4> &plans, std::size_t baseline,
    adaptor::Stream &stream) {
  const auto first = std::find_if(plans.begin(), plans.end(), [](const auto &plan) { return plan.has_value(); });
  if (first == plans.end()) throw std::invalid_argument("no plane-local decomposition available");
  auto winner = plans[baseline] ? baseline : static_cast<std::size_t>(first - plans.begin());
  auto timings = json::array();
  timings[plans.size() - 1] = nullptr;
  try {
    const auto input_bytes = layout.input.span_bytes(batch);
    const auto output_bytes = layout.output.span_bytes(batch);
    int64_t workspace = 0;
    for (const auto &plan : plans) {
      if (plan) workspace = std::max(workspace, plan->bytes_per_batch * plan->chunk);
    }
    TuneMemory memory(stream);
    auto &input = memory.allocate(inplace ? std::max(input_bytes, output_bytes) : input_bytes);
    const auto output = inplace ? input.get() : memory.allocate(output_bytes).get();
    const auto scratch = memory.allocate(workspace).get();
    input.zero_ordered(stream.get());
    const auto launch = [&](const Slice4ThreeDimPasses &plan) {
      launch_slice4_3d(plan, batch, stream.get(), input.get(), scratch, output);
    };
    for (const auto &plan : plans) {
      if (plan) launch(*plan);
    }
    stream.sync();
    std::array<std::array<double, 5>, 4> samples{};
    adaptor::EventTimer timer;
    for (std::size_t sample = 0; sample < samples.front().size(); ++sample) {
      for (std::size_t offset = 0; offset < plans.size(); ++offset) {
        const auto i = (sample + offset) % plans.size();
        if (!plans[i]) continue;
        timer.start(stream.get());
        launch(*plans[i]);
        timer.stop(stream.get());
        samples[i][sample] = timer.elapsed_ms();
      }
    }
    for (std::size_t i = 0; i < plans.size(); ++i) {
      if (!plans[i]) continue;
      auto &values = samples[i];
      std::sort(values.begin(), values.end());
      const auto ms = values[values.size() / 2];
      if (!std::isfinite(ms) || ms <= 0) continue;
      timings[i] = ms;
    }
    for (std::size_t i = 0; i < plans.size(); ++i) {
      if (!timings[i].is_number()) continue;
      if (timings[winner].is_null() ||
          timings[i].get<double>() < 0.97 * timings[winner].get<double>()) winner = i;
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[flagfft-v2] volume timings unavailable: %s\n", e.what());
  }
  return {winner, timings};
}

class Slice4ThreeDimNode final : public CompiledRawNode {
 public:
  Slice4ThreeDimNode(Slice4ThreeDimPasses passes, std::optional<Slice4ThreeDimPasses> inplace,
                     int64_t batch, std::shared_ptr<Slice4Storage> storage)
      : storage_(std::move(storage)), passes_(std::move(passes)), inplace_(std::move(inplace)),
        batch_(batch) {
    for (const auto *plan : {&passes_, inplace_ ? &*inplace_ : &passes_}) {
      storage_->bytes = std::max(storage_->bytes, plan->bytes_per_batch * plan->chunk);
    }
  }

  flagfftResult execute(adaptor::DevicePtr input, adaptor::DevicePtr output,
                        const RawExecutionContext &ctx) const override {
    try {
      const bool aliased = input == output;
      if (aliased && passes_.uses_output_as_intermediate() && !inplace_) {
        return FLAGFFT_NOT_SUPPORTED;
      }
      const auto &plan = aliased && inplace_ ? *inplace_ : passes_;
      if (!plan.layout.accepts(input, output, batch_)) return FLAGFFT_NOT_SUPPORTED;
      const auto launch = [&](adaptor::DevicePtr intermediate) {
        launch_slice4_3d(plan, batch_, ctx.stream, input, intermediate, output);
      };
      const auto replayable = ctx.stream && !aliased && batch_ == plan.chunk;
      const Slice4Replay::Key key{this, input, output};
      const auto blocks = plan.passes[2].second.completion_blocks;
      const auto stream_id = workspace_stream_id(ctx.stream);
      if (replayable && stream_id && blocks != 0 && storage_->submission == Slice4Submission::CounterGraph) {
        if (auto *slot = storage_->graph_slot(*stream_id)) {
          std::lock_guard lock(slot->mutex);
          const auto graph_buffer = slot->buffer.get();
          const auto capture = [&] {
            launch_slice4_3d(plan, batch_, ctx.stream, input, graph_buffer, output,
                             graph_buffer + storage_->bytes);
          };
          if (slot->generation < std::numeric_limits<int64_t>::max() &&
              slot->replay.try_replay(key, ctx.stream, nullptr, capture)) {
            slot->blocks = blocks;
            ++slot->generation;
            return FLAGFFT_SUCCESS;
          }
        }
      }
      if (storage_->submit_scratch(ctx.stream, stream_id, launch)) return FLAGFFT_SUCCESS;
      auto lease = storage_->workspace.acquire(ctx.stream, {static_cast<std::size_t>(storage_->bytes)},
                                               stream_id);
      const auto intermediate = lease.buffers[0].get();
      const auto launch_direct = [&] { launch(intermediate); };
      try {
        if (replayable && storage_->submission == Slice4Submission::EventGraph &&
            lease.state.try_replay(key, ctx.stream, &lease.completion, launch_direct)) {
          return FLAGFFT_SUCCESS;
        }
        launch_direct();
      } catch (...) {
        lease.completion.record(ctx.stream);
        throw;
      }
      lease.completion.record(ctx.stream);
      return FLAGFFT_SUCCESS;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] 3D execute failed: %s\n", e.what());
      return FLAGFFT_EXEC_FAILED;
    }
  }

  const Slice4ThreeDimPasses &passes() const { return passes_; }

  std::string describe() const override {
    std::ostringstream out;
    const auto &[p0_lines, p0] = passes_.passes[0];
    const auto &[p1_lines, p1] = passes_.passes[1];
    const auto &[p2_lines, p2] = passes_.passes[2];
    const auto rotations = std::count_if(passes_.transposes.begin(), passes_.transposes.end(),
                                         [](const auto &rotation) { return rotation.has_value(); });
    const auto launches = p0.launches + p1.launches + p2.launches + rotations;
    out << "V2ThreeDim(first=" << p0.description << ", first_lines=" << p0_lines
        << ", second=" << p1.description << ", second_lines=" << p1_lines
        << ", third=" << p2.description << ", third_lines=" << p2_lines
        << ", batch_chunk=" << passes_.chunk << ", workspace_bytes=" << storage_->bytes
        << ", workspace_slots=" << storage_->max_slots
        << ", workspace_buffers=" << passes_.num_buffers
        << ", tiled_transposes=" << rotations
        << ", launches_per_chunk=" << launches << ", launches=" << launches * ceil_div(batch_, passes_.chunk)
        << ", input_row_pitch=" << passes_.layout.input.row_pitch
        << ", output_row_pitch=" << passes_.layout.output.row_pitch
        << ", input_batch_pitch=" << passes_.layout.input.batch_pitch
        << ", output_batch_pitch=" << passes_.layout.output.batch_pitch
        << ", replay_available=" << (storage_->submission != Slice4Submission::Direct)
        << ", graph_workspace_bytes="
        << (storage_->submission == Slice4Submission::CounterGraph
            ? static_cast<int64_t>(storage_->max_slots) *
                  (storage_->bytes + storage_->counter_blocks * static_cast<int64_t>(sizeof(uint64_t)))
            : 0);
    if (passes_.mode == Slice4ThreeDimMode::InverseCyclicStore) {
      out << ", decomposition=InverseCyclicStore";
    } else if (passes_.mode == Slice4ThreeDimMode::PlaneLocalHybrid ||
               passes_.mode == Slice4ThreeDimMode::PlaneLocalHybridInverse) {
      out << ", decomposition=PlaneLocalHybrid";
    } else if (passes_.mode == Slice4ThreeDimMode::PlaneLocalCyclic ||
               passes_.mode == Slice4ThreeDimMode::PlaneLocalCyclicInverse) {
      out << ", decomposition=PlaneLocalCyclic";
    } else if (passes_.mode == Slice4ThreeDimMode::PlaneLocalCyclicOuterFirst) {
      out << ", decomposition=PlaneLocalCyclicOuterFirst";
    } else if (passes_.mode == Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst) {
      out << ", decomposition=PlaneLocalCyclicCompactOuterFirst";
    }
    for (const auto &rotation : passes_.transposes) {
      if (rotation) out << ", transpose=[" << rotation->compiled.describe() << "]";
    }
    if (inplace_) {
      out << ", inplace_input_row_pitch=" << inplace_->layout.input.row_pitch
          << ", inplace_output_row_pitch=" << inplace_->layout.output.row_pitch;
    }
    out << ")";
    return out.str();
  }

 private:
  std::shared_ptr<Slice4Storage> storage_;
  Slice4ThreeDimPasses passes_;
  std::optional<Slice4ThreeDimPasses> inplace_;
  int64_t batch_;
};

Slice4Submission select_slice4_3d_submission(const Slice4ThreeDimPasses &plan, int64_t batch,
                                             int64_t budget, adaptor::Stream &init,
                                             const V2CompiledKernel &waiter, bool event_free,
                                             const json &device, bool deterministic) {
  const auto input_bytes = plan.layout.input.span_bytes(batch);
  const auto output_bytes = plan.layout.output.span_bytes(batch);
  const auto workspace_bytes = plan.bytes_per_batch * plan.chunk;
  const auto blocks = plan.passes[2].second.completion_blocks;
  const auto counter_bytes = blocks * static_cast<int64_t>(sizeof(uint64_t));
  if (batch != plan.chunk || workspace_bytes > budget || input_bytes > budget - workspace_bytes ||
      output_bytes > budget - workspace_bytes - input_bytes ||
      counter_bytes > budget - workspace_bytes - input_bytes - output_bytes) {
    return Slice4Submission::Direct;
  }

  if (deterministic) {
    return table_axis_submission(blocks, device.value("multiprocessor_count", int64_t{0}),
                                 static_cast<bool>(waiter.kernel), adaptor::has_native_stream_id(),
                                 workspace_bytes, device.value("max_dynamic_shared_memory", int64_t{0}));
  }

  Slice4Submission selection = Slice4Submission::Direct;
  DeviceAllocation input, output, intermediate, counter;
  try {
    input.allocate_ordered(input_bytes, init.get());
    input.zero_ordered(init.get());
    output.allocate_ordered(output_bytes, init.get());
    intermediate.allocate_ordered(workspace_bytes, init.get());
    const auto launch_triple = [&](adaptor::DevicePtr completion = 0) {
      launch_slice4_3d(plan, batch, init.get(), input.get(), intermediate.get(), output.get(), completion);
    };
    if (blocks != 0 && waiter.kernel) {
      counter.allocate_ordered(counter_bytes, init.get());
      launch_completion(waiter, init.get(), counter.get(), blocks, 0);
    }
    adaptor::CompletionEvent completion;
    const auto direct = [&] {
      launch_triple();
      if (!event_free) completion.record(init.get());
    };
    const auto median = [&](const auto &submit) {
      submit();
      init.sync();
      adaptor::EventTimer timer;
      std::array<float, 9> times;
      constexpr int repeats = 32;
      for (auto &sample : times) {
        timer.start(init.get());
        for (int repeat = 0; repeat < repeats; ++repeat) submit();
        timer.stop(init.get());
        sample = timer.elapsed_ms() / repeats;
      }
      std::sort(times.begin(), times.end());
      return times[times.size() / 2];
    };
    const auto graph_time = [&](Slice4Submission mode) {
      adaptor::CudaGraph graph;
      graph.begin_capture(init.get());
      try {
        launch_triple(mode == Slice4Submission::CounterGraph ? counter.get() : 0);
      } catch (...) {
        try {
          graph.end_capture(init.get());
        } catch (const std::exception &) {
        }
        throw;
      }
      if (mode == Slice4Submission::EventGraph) {
        graph.end_capture(init.get(), completion);
        return median([&] { graph.launch(init.get(), completion); });
      }
      graph.end_capture(init.get());
      (void)adaptor::CudaGraph::stream_id(init.get());
      return median([&] { graph.launch(init.get()); });
    };
    auto threshold = 0.95f * median(direct);
    for (auto mode : {Slice4Submission::EventGraph, Slice4Submission::CounterGraph}) {
      if (mode == Slice4Submission::CounterGraph && (!adaptor::supports_graph_replay() || counter.size() == 0)) continue;
      try {
        const auto measured = graph_time(mode);
        if (measured < threshold) {
          threshold = measured;
          selection = mode;
        }
      } catch (const std::exception &) {
      }
    }
  } catch (const std::exception &) {
    selection = Slice4Submission::Direct;
  }
  init.sync();
  for (auto *buffer : {&input, &output, &intermediate, &counter}) buffer->release_ordered(init.get());
  return selection;
}

V2CompiledPlan compile_slice4_3d(const FlagFFTPlanDesc &desc, const std::string &dtype,
                                 int64_t budget) {
  if (!adaptor::supports_ordered_memory()) {
    throw std::invalid_argument("3D execution requires stream-ordered memory");
  }
  const auto layout = volume_layout(desc, dtype);
  const auto n0 = desc.n[0], n1 = desc.n[1], n2 = desc.n[2];
  const bool real = desc.real_input || desc.real_output;
  const auto w2 = real ? n2 / 2 + 1 : n2;
  const auto plane_12 = PlaneSide::checked_product(n1, w2);
  const auto plane_01 = PlaneSide::checked_product(n0, n1);
  const auto plane_20 = PlaneSide::checked_product(w2, n0);
  const auto vol = PlaneSide::checked_product(n0, plane_12);
  const auto vol_bytes = PlaneSide::checked_product(vol, complex_bytes_for(dtype));
  if (vol_bytes > budget) {
    throw std::invalid_argument("3D intermediate volume exceeds the per-stream budget");
  }
  const char *replay_setting = std::getenv("FLAGFFT_V2_OPT_GRAPH_REPLAY");
  if (replay_setting && std::string_view(replay_setting) != "0" && std::string_view(replay_setting) != "1") {
    throw std::invalid_argument("FLAGFFT_V2_OPT_GRAPH_REPLAY must be 0 or 1");
  }
  const auto two_vol = vol_bytes <= budget / 2 ? 2 * vol_bytes : std::numeric_limits<int64_t>::max();
  const bool compact_out = !desc.real_output && layout.output.row_pitch == w2 &&
                           layout.output.slice_pitch == plane_12;
  const auto bytes_per_volume = !compact_out && two_vol <= budget ? two_vol : vol_bytes;
  const auto need_single_slot = needs_single_volume_slot(desc.batch, bytes_per_volume, budget);
  const std::size_t slots = need_single_slot ? 1 : Slice4Storage::kSlots;
  // The software pool rounds a continuous allocation up to a power of two.
  // Leave half the backing budget available for other retained blocks.
  const auto slot_budget = std::min(budget / static_cast<int64_t>(slots),
      adaptor::has_native_ordered_memory_pool() ? budget :
          static_cast<int64_t>(adaptor::kSoftwareOrderedPoolBudget / 2));

  adaptor::Stream init;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const auto dispatch_bound = 64 * caps.value("warp_size", int64_t{1}) *
                              caps.value("multiprocessor_count", int64_t{1});
  const char *force_graph = std::getenv("FLAGFFT_V2_FORCE_GRAPH");
  const bool forced = force_graph && std::string_view(force_graph) == "1";
  const bool probe_graph = adaptor::supports_graph_replay() && adaptor::CudaGraph::can_probe_ordered_replay() &&
      (forced || (replay_setting ? std::string_view(replay_setting) == "1" : desc.batch <= dispatch_bound / vol));
  const bool signal = probe_graph && caps.value("multiprocessor_count", 1) > 1;
  auto storage = std::make_shared<Slice4Storage>(slots);

  const auto wave = caps.value("warp_size", int64_t{1});
  const auto smem = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto threads = caps.value("max_threads_per_block", int64_t{1024});
  const auto registers = threads * caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto mode = autotune_mode_v2();

  // A compact spectrum can still be much larger than the aggregate on-chip
  // tile storage, with each outer FFT lane on a separate group of pages.
  const auto volume_units = caps.value("multiprocessor_count", int64_t{0});
  const bool tiled_inverse_volume = desc.real_output && mode == "off" &&
      wide_register_only_exchange(caps) && smem >= 2 * 16 * 16 * elem_bytes &&
      plane_12 >= (64 * 1024) / elem_bytes &&
      volume_units > 0 && vol_bytes / smem > volume_units &&
      has_single_cta_leaf(n0) && has_single_cta_leaf(n1) && n2 % 2 == 0 &&
      has_single_cta_leaf(n2 / 2) && two_vol <= slot_budget;

  const bool vector_axes = wave == 1 && !caps.value("supports_packed_u64_io", true) &&
      dtype == "complex64" && desc.batch > dispatch_bound / vol &&
      smem >= 2 * 32 * 32 * elem_bytes;

  const auto volume_group = [&](int64_t length, const AxisEndpoints &ends, FourStepIO io) {
    return vector_axes && !ends.input.inner_lines && !ends.output.inner_lines
        ? vector_axis_capacity(length, smem, elem_bytes, io == FourStepIO::Complex) : int64_t{0};
  };
  // The cyclic passes always use different buffers on the two sides of
  // a rotation, even when the user's input aliases the final output.
  const auto resident_volume_axis = [&](int64_t length, const AxisEndpoints &ends, FourStepIO io,
                                        const std::string &direction, int64_t group,
                                        bool two_buffer_forward) -> std::optional<Slice4Axis> {
    if (!group) return {};
    const auto &strided = ends.input.transposed ? ends.input : ends.output;
    const bool pitched_real = (io == FourStepIO::RealInverse && ends.output.row_pitch != length) ||
                              (io == FourStepIO::RealForward && ends.input.row_pitch != length);
    const auto sector = 32 / elem_bytes;
    const bool packed = (!is_pow2(length) || pitched_real) && io != FourStepIO::Complex &&
        vector_axis_real_pair(length, io == FourStepIO::RealInverse, strided, smem, elem_bytes);
    const auto lanes = packed ? vector_axis_capacity(length / 2, smem, elem_bytes, false) : group;
    const auto units = std::max<int64_t>(1, volume_units);
    const auto workers = ends.input.lines >= 2 * units * lanes ? units : 0;
    // Wider aligned binary groups already have a compact rotation.
    // Reuse workers at the two-sector boundary on saturated complex grids.
    const bool two_sectors = workers && io == FourStepIO::Complex && group == 2 * sector;
    if (lanes < sector || (!two_buffer_forward && !pitched_real && is_pow2(length) && !two_sectors &&
        strided.lines % (2 * sector) == 0 && group >= 2 * sector)) return {};
    try {
      return compile_vector_axis_fft(length, ends, io, direction, dtype, desc.device_arch, *storage, init,
                                     packed, workers);
    } catch (const std::bad_alloc &) {
      throw;
    } catch (const std::exception &error) {
      if (trace_planning()) plan_event("resident vector volume axis unavailable: %s", error.what());
      return {};
    }
  };

  const auto compile_cyclic_axis = [&](
      int64_t length, const AxisEndpoints &fused, const AxisPitch &contiguous,
      FourStepIO io, const std::string &direction, bool signal_leaf, bool reverse,
      bool compact, bool inplace, int64_t buffers, std::array<int64_t, 3> dims,
      std::optional<CyclicTranspose> &selected, bool plane_local = false,
      bool earlier_rotation = false) -> Slice4Axis {
    const auto &strided = reverse ? fused.input : fused.output;
    const auto max_chunk = std::min(kV2MaxGridYZ, slot_budget / (buffers * vol_bytes));
    const auto chunk = balanced_volume_chunk(desc.batch, std::max<int64_t>(1, max_chunk));
    const auto tune_lines = PlaneSide::checked_product(strided.lines, std::max<int64_t>(1, chunk));
    const auto compile = [&](const AxisEndpoints &endpoints, bool signal_axis, bool rotated = false) {
      return compile_slice4_axis(length, endpoints, io, direction, dtype, desc, *storage, init,
                                 signal_axis, false, tune_lines, false, false, rotated);
    };
    const auto compile_fused = [&] {
      auto axis = compile(fused, signal_leaf);
      if (!plane_local && axis.line_limit < fused.input.lines) {
        const auto volumes = PlaneSide::checked_product(buffers, vol_bytes);
        if (volumes > slot_budget) throw std::invalid_argument("3D volumes exceed slot budget");
        tile_plane_axis(axis, fused, io == FourStepIO::RealForward ? elem_bytes / 2 : elem_bytes,
                        io == FourStepIO::RealInverse ? elem_bytes / 2 : elem_bytes,
                        slot_budget - volumes);
      }
      return axis;
    };
    const auto axis_length = io == FourStepIO::Complex ? length : length / 2;
    const bool tiled_inverse_axis = tiled_inverse_volume && reverse && !plane_local;
    const AxisEndpoints plain_endpoints = reverse ? AxisEndpoints{contiguous, fused.output}
                                                   : AxisEndpoints{fused.input, contiguous};
    const auto dense = [](const AxisPitch &endpoint, int64_t width) {
      return !endpoint.transposed && !endpoint.inner_lines && endpoint.row_pitch == width &&
          endpoint.plane_pitch / width == endpoint.lines && endpoint.plane_pitch % width == 0;
    };
    const auto input_width = io == FourStepIO::RealInverse ? length / 2 + 1 : length;
    const auto output_width = io == FourStepIO::RealForward ? length / 2 + 1 : length;
    const bool vector_leaf = is_pow2(axis_length) && axis_length > 1 &&
        (io == FourStepIO::Complex || length % 2 == 0) && length <= smem / (12 * elem_bytes);
    // A mixed codelet and a binary FFT can share a cyclic tile. Partial
    // line groups are masked inside each volume, including odd spectra.
    const auto vector_group = compact && !signal_leaf && !plane_local ? volume_group(length, fused, io) : 0;
    if (auto axis = resident_volume_axis(length, fused, io, direction, vector_group, false))
      return std::move(*axis);
    // Long transforms cannot carry a sector through the FFT. Rotate a
    // compact plane once and run the resident axis in natural row order.
    const bool rotate_mixed = vector_group && !is_pow2(length) &&
        dense(plain_endpoints.input, input_width) && dense(plain_endpoints.output, output_width);
    if (!rotate_mixed && vector_axes && !signal_leaf && !is_pow2(length) && length >= 8 && length <= 512 &&
        !fused.input.inner_lines && !fused.output.inner_lines && tune_lines >= volume_units)
      return compile_fused();
    const bool resident_chirp = reverse && io == FourStepIO::Complex && !vector_leaf &&
        length > 1 && length <= (smem / (12 * elem_bytes) + 1) / 2 &&
        ceil_power_of_two(2 * length - 1) <= smem / (12 * elem_bytes) &&
        factorize_v2(length).empty();
    const bool vector_rotation = vector_axes && !plane_local && (vector_leaf || resident_chirp) &&
        dense(plain_endpoints.input, input_width) && dense(plain_endpoints.output, output_width) &&
        tune_lines >= 8 * caps.value("multiprocessor_count", int64_t{1});
    // A complete sector of adjacent transforms can stay together through
    // the butterflies. Reverse rotation reads columns and writes dense rows.
    const auto &linear = reverse ? fused.output : fused.input;
    if (compact && vector_rotation && !signal_leaf && (!reverse || real) &&
        !linear.inner_lines && strided.transposed && !strided.inner_lines &&
        strided.row_pitch == linear.lines) {
      constexpr int64_t sector_bytes = 32;
      const auto sector = 2 * sector_bytes / elem_bytes;
      if (linear.lines % sector == 0 && strided.plane_pitch % sector == 0 &&
          length <= smem / (12 * elem_bytes * sector)) {
        try {
          auto axis = compile_slice4_axis(length, fused, io, direction, dtype, desc,
                                          *storage, init, false, io == FourStepIO::RealForward, tune_lines, true);
          if (axis.line_limit >= strided.lines) return axis;
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("cyclic vector axis unavailable: %s", error.what());
        }
      }
    }
    if (compact && (vector_rotation || rotate_mixed)) {
      const auto spec = json{{"kind", "transpose3d"}, {"length", vol}, {"n0", dims[0]},
          {"n1", dims[1]}, {"n2", dims[2]}, {"dtype", dtype}, {"perm", reverse ? "120" : "201"},
          {"tiled_transpose", true}, {"batch_hint", chunk}};
      try {
        auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
        const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
        const auto short_axis_limit = smem / (32 * elem_bytes);
        const bool direct_forward = io == FourStepIO::RealForward &&
            length <= short_axis_limit && std::max(n0, n1) > short_axis_limit;
        auto leaf = rotate_mixed
            ? compile_vector_axis_fft(length, plain_endpoints, io, direction, dtype, desc.device_arch, *storage, init)
            : resident_chirp ? compile(plain_endpoints, false) :
            compile_slice4_vector_axis(length, io, tune_lines, direction, dtype,
                                       desc.device_arch, smem, *storage, init, direct_forward, direct_forward);
        if (blocks <= max_grid_blocks() && leaf.line_limit >= strided.lines) {
          selected.emplace(CyclicTranspose{std::move(kernel), blocks,
              reverse || inplace ? fused.input.plane_pitch : vol,
              reverse ? vol : fused.output.plane_pitch});
          return leaf;
        }
      } catch (const std::exception &e) {
        std::fprintf(stderr, "[flagfft-v2] compact vector volume axis unavailable: %s\n", e.what());
      }
    }
    const bool short_terminal_real = desc.real_input && !reverse && !plane_local &&
        io == FourStepIO::Complex && compact && is_pow2(length) && length <= wave / 4 &&
        strided.row_pitch == strided.lines && !strided.inner_lines &&
        !has_single_cta_leaf(n1) && caps.value("supports_wave_gather", false) &&
        caps.value("supports_tle_smem", false) && caps.value("supports_fast_trig", false);
    const bool short_outer = !plane_local && supports_sector_stockham(caps) &&
        io == FourStepIO::Complex && compact && length <= wave / 2 &&
        is_pow2(length) && factorize_v2(n1).empty() && n1 > kPrimeDirectLimit &&
        strided.row_pitch == strided.lines && !strided.inner_lines;
    if (mode == "off" && (short_terminal_real || short_outer)) return compile_fused();

    if (!compact || wave < 16 || smem < 2 * 16 * 16 * elem_bytes ||
        !strided.transposed || (!plane_local && !tiled_inverse_axis &&
                                strided.row_pitch < (64 * 1024) / elem_bytes) ||
        !has_single_cta_leaf(axis_length) || (io != FourStepIO::Complex && length % 2 != 0)) {
      return compile_fused();
    }

    auto aligned_pack = std::gcd(int64_t{32}, std::gcd(
        std::gcd(strided.lines, strided.row_pitch),
        std::gcd(strided.plane_pitch, std::gcd(strided.inner_lines, strided.group_pitch))));
    if (plane_local) {
      aligned_pack = std::gcd(aligned_pack, std::gcd(fused.input.inner_lines, fused.output.inner_lines));
    }
    const auto legal_pack = std::min(aligned_pack, registers / (2 * axis_length * elem_bytes));
    // A grouped input already indexes the output rows in plane order.
    // Let a full strip of neighboring transforms write the final volume
    // directly if the exchange tile leaves room for a second resident CTA.
    if (mode == "off" && plane_local && !reverse && !real && wide_register_only_exchange(caps) &&
        io == FourStepIO::Complex && is_pow2(axis_length) && axis_length >= wave &&
        axis_length <= smem / (2 * 128) && legal_pack * elem_bytes >= 128 &&
        strided.lines >= wave * wave && fused.input.inner_lines && !fused.input.transposed) {
      return compile_fused();
    }
    // A well-packed terminal store can absorb the final permutation and
    // save a full-volume pass when the preceding axis already rotates.
    if (mode == "off" && !tiled_inverse_axis &&
        !analytic_cyclic_uses_tiled_transpose(plane_local && !earlier_rotation, legal_pack * elem_bytes)) {
      return compile_fused();
    }

    auto spec = json{{"kind", "transpose3d"}, {"length", vol}, {"n0", dims[0]},
                           {"n1", dims[1]}, {"n2", dims[2]}, {"dtype", dtype},
                           {"perm", plane_local ? "210" : reverse ? "120" : "201"}, {"tiled_transpose", true},
                           {"batch_hint", std::max<int64_t>(1, chunk)}};
    if (tiled_inverse_axis) spec["volume_rotation"] = true;
    std::optional<Slice4Axis> fused_axis;
    const bool tiled_first = tiled_inverse_axis || (mode == "off" && plane_local &&
        elem_bytes > static_cast<int64_t>(sizeof(uint64_t)) && wide_register_only_exchange(caps));
    if (!tiled_first) fused_axis.emplace(compile_fused());
    try {
      auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
      const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
      CyclicTranspose rotation{std::move(kernel), blocks,
                              reverse || inplace ? fused.input.plane_pitch : vol,
                              reverse ? vol : fused.output.plane_pitch, transpose_slices_per_batch(spec)};
      const AxisEndpoints endpoints = plane_local ? AxisEndpoints{contiguous, contiguous}
          : reverse ? AxisEndpoints{contiguous, fused.output} : AxisEndpoints{fused.input, contiguous};
      auto plain_axis = compile(endpoints, signal_leaf && reverse, tiled_inverse_axis);
      const auto lines = strided.lines;
      const auto in_len = io == FourStepIO::RealInverse ? length / 2 + 1 : length;
      const auto out_len = io == FourStepIO::RealForward ? length / 2 + 1 : length;
      const TuneEndpoint input{in_len, io == FourStepIO::RealForward ? 1 : 2,
                               in_len, axis_spec(fused.input)};
      const TuneEndpoint output{out_len, io == FourStepIO::RealInverse ? 1 : 2,
                                out_len, axis_spec(fused.output)};
      const auto batch = std::min({chunk, rotation.batch_limit(), max_grid_blocks() / blocks,
          fused_axis ? fused_axis->line_limit / lines : chunk, plain_axis.line_limit / lines});
      if (batch == 0) return fused_axis ? std::move(*fused_axis) : compile_fused();
      if (mode == "off") {
        selected = std::move(rotation);
        return plain_axis;
      }
      const auto input_bytes = input.capacity(lines * batch) * (elem_bytes / 2);
      const auto output_bytes = output.capacity(lines * batch) * (elem_bytes / 2);
      const auto key = json{2, spec, axis_spec(fused.input), axis_spec(fused.output), direction,
          build_device_json(desc.device_arch), fused_axis->source_digest,
          plain_axis.source_digest, rotation.compiled.source_digest,
          rotation.compiled.kernel->num_warps, rotation.compiled.kernel->num_stages, batch, inplace}.dump();
      if (prefer_measured_rotation(key, *fused_axis, plain_axis, rotation, lines, batch,
                                   input_bytes, output_bytes, reverse || !inplace ? vol_bytes * batch : input_bytes,
                                   reverse, inplace, init, plane_local)) {
        selected = std::move(rotation);
        return plain_axis;
      }
    } catch (const std::bad_alloc &) {
      throw;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[flagfft-v2] cyclic axis alternative unavailable: %s\n", e.what());
    }
    return fused_axis ? std::move(*fused_axis) : compile_fused();
  };

  const bool plane_local = wave >= 16 && smem >= 2 * 16 * 16 * elem_bytes &&
      vol_bytes >= 8 * 1024 * 1024 &&
      (std::max({plane_01, plane_20, plane_12}) > smem / elem_bytes ||
       std::min({plane_01, plane_20, plane_12}) > 4 * std::max({n0, n1, w2})) &&
      has_single_cta_leaf(n0) && has_single_cta_leaf(n1) &&
      (real ? n2 % 2 == 0 && has_single_cta_leaf(n2 / 2) : has_single_cta_leaf(n2));

  constexpr int64_t sector_bytes = 64;
  const auto align = std::gcd(n0, sector_bytes / elem_bytes);
  const auto resident_lines = registers / 8 / n1 / elem_bytes;
  const auto group_bytes = std::min(align, resident_lines) * elem_bytes;
  const bool long_grouped_columns = !real && elem_bytes == sizeof(uint64_t) && wave > 32 &&
      caps.value("supports_wave_gather", false) && !caps.value("supports_fast_trig", false) &&
      smem > 0 && n1 >= smem / (4 * elem_bytes);
  const bool split_grouped_middle =
      (!caps.value("supports_tle_smem", false) || long_grouped_columns) && is_pow2(n1) &&
      group_bytes > 0 && group_bytes <= sector_bytes / 2;

  // Keep two CTAs resident when one sector of lines fits in half the
  // available shared memory. A narrow real spectrum can be rotated by
  // the middle FFT so the next store covers complete sectors.
  const bool sector_axes = mode == "off" && !signal && supports_sector_stockham(caps) &&
      is_pow2(n0) && is_pow2(n1) && is_pow2(n2) &&
      std::max({n0, n1, n2}) <= smem / (2 * 32);
  const bool rotate_bins = sector_axes && real && elem_bytes == sizeof(uint64_t) && n1 > 16 * wave;
  // Use a native compilation and launch preflight when the general
  // capability table does not advertise explicit shared-memory exchange.
  // Large compact volumes amortize the tiled exchange over full sectors.
  const bool probe_volume_axes = mode == "off" && !signal && wave == 32 && can_probe_native_smem(caps) &&
      caps.value("supports_smem_swizzle", false) && caps.value("supports_packed_u64_io", false) &&
      (elem_bytes == int64_t{sizeof(uint64_t)} || caps.value("supports_fp64", false)) &&
      std::min({n0, n1, n2}) >= 4 * wave && is_pow2(n0) && is_pow2(n1) && is_pow2(n2) &&
      std::max({n0, n1, n2}) <= smem / (2 * sector_bytes) &&
      vol_bytes / smem >= 4 * volume_units;

  // A strip of adjacent bins can share the indexed loads and stores of
  // a short smooth convolution. Keep both ends in frequency-bin order.
  // No indexed shuffle is needed when short strips fit entirely in LDS.
  const bool static_columns = prefers_local_volume(caps) && !caps.value("supports_wave_gather", false) &&
      std::max({n0, n1, n2}) <= 4 * wave && smem >= 2 * sector_bytes * std::max(n0, n1);
  const bool sector_grid = mode == "off" && wave >= 32 && volume_units > 0 &&
      caps.value("supports_tle_smem", false) && (caps.value("supports_wave_gather", false) || static_columns) &&
      std::min(n0, w2) >= sector_bytes / elem_bytes &&
      std::max(n0, n2) <= smem / (2 * sector_bytes) && plane_20 >= 4 * volume_units;
  const bool column_grid = sector_grid && is_pow2(n0) && is_pow2(n2);
  // A binary prime convolution can keep its coalesced scatter
  // across mixed-radix endpoints if a complete sector divides
  // both edge transforms and each fits in one block.
  const bool aligned_prime_grid = sector_grid && is_pow2(n1 - 1) &&
      std::gcd(n0, n2) % (sector_bytes / elem_bytes) == 0 &&
      has_single_cta_leaf(n0) && (!real || n2 % 2 == 0) &&
      has_single_cta_leaf(real ? n2 / 2 : n2);
  // Keep indexed columns in place when Rader halves the convolution
  // and adjacent lines can share both register permutations.
  const bool tiled_prime = mode == "off" && !signal && wave >= 16 && volume_units > 0 &&
      !caps.value("supports_tle_smem", false) && caps.value("supports_packed_u64_io", false) &&
      smem > 0 && n1 > kPrimeDirectLimit && n1 <= kMaxPower2LeafLength / 2 &&
      is_pow2(n1 - 1) && is_prime_length(n1) && plane_20 >= 4 * volume_units &&
      std::min(n0, w2) >= sector_bytes / elem_bytes && has_single_cta_leaf(n0) &&
      (!real || n2 % 2 == 0) && has_single_cta_leaf(real ? n2 / 2 : n2) &&
      n1 - 1 <= smem / (4 * elem_bytes);
  const bool prime_columns = tiled_prime || ((column_grid || aligned_prime_grid) && n1 > kPrimeDirectLimit &&
      n1 <= kMaxPower2LeafLength / 2 && is_prime_length(n1) &&
      !factorize_v2(n1 - 1).empty() && ceil_power_of_two(n1 - 1) <= smem / (2 * sector_bytes));
  // Reserve two sector tiles and distribute the butterflies across
  // waves when the middle pass would otherwise serialize long columns.
  const bool local_columns = column_grid && !signal && wave > 32 && elem_bytes == sizeof(uint64_t) &&
      caps.value("supports_smem_swizzle", false) && caps.value("supports_packed_u64_io", false) &&
      is_pow2(n1) && n1 >= wave && n1 <= smem / (2 * sector_bytes) &&
      vol_bytes / smem >= volume_units && plane_12 >= wave * wave &&
      (!desc.real_input || n1 > 2 * wave) &&
      ((!caps.value("supports_fast_trig", false) && vol_bytes / smem <= 8 * volume_units) ||
       (desc.real_output && n1 > 4 * wave && n1 <= smem / (4 * sector_bytes)));

  // A register-only exchange needs contiguous lanes across neighboring
  // spectra. The same layout avoids padding both dimensions of a mixed
  // codelet when its odd digit can be separated from the binary exchange.
  const bool mixed_axes = !is_pow2(n0) || !is_pow2(n1) || !is_pow2(n2);
  // Reserve room for four wave-wide register strips. For tall pencils
  // the local exchanges instead recycle a strip when rotating the long
  // columns would cost a full additional pass over global memory.
  const auto longest = std::max({n0, n1, n2});
  const bool register_strip = longest * elem_bytes * wave <= registers / 4 &&
      std::min(plane_01, plane_20) >= wave * wave;
  const bool tall_pencil = n1 == longest && n1 >= 4 * std::max(n0, n2) &&
      n1 * elem_bytes >= registers / wave;
  // Avoid turning the unaligned Hermitian edge through a full-volume
  // rotation when even two long lines consume the entire exchange tile.
  const bool wide_spectrum = real && tall_pencil && n1 * elem_bytes >= smem / 2;
  // Keep the adjacent lines within the register budget of one wave.
  // Compact real spectra break the full-sector pitch at both ends.
  const bool banked_columns = !real && !mixed_axes && caps.value("supports_tle_smem", false) &&
      caps.value("supports_smem_swizzle", false) && std::min({n0, n1, n2}) >= wave &&
      longest * sector_bytes <= wave * (registers / threads);
  // A binary outer axis can divide a wave into equal subgroups.
  // Keep the inverse CT pair resident when at most two such groups
  // cover the compact spectrum. A ragged subgroup needs padding and
  // benefits from the strip exchange through the middle butterflies.
  const bool resident_inverse = desc.real_output && !is_pow2(n2 / 2) &&
      caps.value("supports_tle_smem", false) && caps.value("supports_wave_gather", false) &&
      wave % n0 == 0 && n0 <= wave / 2 && w2 <= 2 * n0 && plane_20 <= smem / (4 * elem_bytes);
  // A binary outer pencil no wider than a wave can consume the
  // grouped result without a cross-wave exchange. Otherwise rotating
  // the tall middle axis into rows is cheaper than shrinking every
  // column strip below a sector, even for mixed-radix endpoints.
  const bool wave_outer = n0 <= wave && is_pow2(n0);
  const bool rotate_columns = long_grouped_columns && split_grouped_middle && !wave_outer;
  // A short mixed column can stage two sectors through its local
  // exchange banks. Without wave gathers this avoids the register
  // padding of the odd digit. A compact inverse also needs paired
  // live bins, so it consumes twice the register capacity per line.
  const auto resident_bytes = (real ? 1 : 2) * registers;
  const bool full_grid = volume_units > 0 && resident_bytes > 0 &&
      desc.batch > volume_units * resident_bytes / vol_bytes;
  const bool shared_mixed = mixed_axes && caps.value("supports_tle_smem", false) &&
      !caps.value("supports_wave_gather", false) && n1 <= smem / (8 * sector_bytes) &&
      ((desc.real_output && (register_strip || full_grid)) || (!real && register_strip && full_grid));
  // A packed real spectrum has a partial sector at the end of each row.
  // A short binary pencil can keep its neighbors in one wave instead of
  // exchanging them through a CTA. Keep the replay completion on the
  // terminal axis and reserve a shared tile per active volume chunk.
  const bool short_columns = real && !mixed_axes && !forced && wave > 32 && smem > 0 && volume_units > 0 &&
      caps.value("supports_wave_gather", false) && caps.value("supports_tle_smem", false) &&
      !caps.value("supports_fast_trig", false) && longest <= wave * (registers / threads) / sector_bytes &&
      desc.batch <= (volume_units * smem) / vol_bytes;
  // Compact inverse pencils also occur in volumes larger than aggregate
  // LDS. Tile independently of the full volume size when both complex
  // axes can leave a second sector resident and the real row fits a wave.
  const bool compact_inverse = desc.real_output && !forced && !signal &&
      elem_bytes == sizeof(uint64_t) && prefers_local_volume(caps) &&
      n2 % 2 == 0 && is_pow2(n2 / 2) && n2 / 2 <= wave &&
      std::max(n0, n1) <= smem / (2 * sector_bytes) && w2 % (sector_bytes / elem_bytes) != 0;
  // Small binary volumes can also cover a full wave of columns. A
  // completion counter on the last axis does not change their ownership.
  const bool small_grid = !mixed_axes && !forced && prefers_local_volume(caps) &&
      elem_bytes == sizeof(uint64_t) && longest <= wave &&
      std::min(n0, n1) >= wave / 2 && n2 >= wave / 2;
  // A compact strip needs space for its own column groups, independent
  // of the number of slices traversed by the complete transform.
  // Displace each successive slice by two sectors per lane.
  // This breaks up repeated power-of-two strides for outer pencils.
  const auto slice_shift = 2 * wave * sector_bytes / elem_bytes;
  const auto compact_side = [&](const VolumeSide &side) {
    return side.row_pitch == w2 && side.slice_pitch == plane_12 && side.batch_pitch == vol;
  };
  const bool deep_slices = !real && wave > 32 && smem > 0 && plane_12 > smem / elem_bytes &&
      n0 > wave && std::min(n1, n2) >= wave && compact_side(layout.input) && compact_side(layout.output) &&
      can_shift_slices(n0, plane_12, w2, slice_shift);
  const bool cyclic_strips = !real && !forced && !signal && prefers_local_volume(caps) &&
      wide_plane_exchange(caps) && elem_bytes == sizeof(uint64_t) && smem > 0 &&
      plane_12 >= smem / (2 * elem_bytes) && std::min({n0, n1, n2}) >= wave &&
      compact_side(layout.input) && compact_side(layout.output) &&
      can_shift_slices(n0, plane_12, w2, slice_shift);
  const bool streamed_spectrum = (real || (wave > 32 && tall_pencil) || deep_slices) &&
      column_grid && !forced && !signal && !mixed_axes &&
      prefers_local_volume(caps) && elem_bytes == sizeof(uint64_t) &&
      smem > 0 && volume_units > 0 && vol_bytes / smem > 8 * volume_units && n2 / 2 <= 4 * wave &&
      std::max(n0, n1) <= smem / (4 * elem_bytes);
  const bool static_strips = static_columns && short_static_exchange(caps) && !forced &&
      elem_bytes == sizeof(uint64_t) && longest <= smem / (2 * sector_bytes);
  // Independent batches can populate the grid with half the footprint
  // per volume, even after the real rows discard the redundant half.
  const bool batched_strips = static_strips && desc.real_input && desc.batch > 1;
  const bool prefer_strips = !wide_register_only_exchange(caps) ||
      prefer_register_volume_strips(n0, n1, wave, wave * (registers / threads), smem,
                                    sector_bytes, desc.real_output && !mixed_axes);
  const bool strip_grid = prefer_strips && !resident_inverse && (!rotate_columns || streamed_spectrum) &&
      (!shared_mixed || static_strips) &&
      mode == "off" && (!signal || short_columns || small_grid || static_strips) && wave >= 16 && volume_units > 0 &&
      caps.value("supports_packed_u64_io", false) && smem > 0 &&
      std::min(n0, w2) >= sector_bytes / elem_bytes && std::min(plane_01, plane_20) >= 4 * volume_units &&
      (vol_bytes / smem >= wave / 8 || ((small_grid || batched_strips) && vol_bytes / smem >= wave / 16)) &&
      (static_strips || (!caps.value("supports_wave_gather", false) &&
        (mixed_axes || (!caps.value("supports_tle_smem", false) && (register_strip || tall_pencil)))) ||
       ((caps.value("supports_wave_gather", false) || static_columns) && (mixed_axes || wide_spectrum || banked_columns ||
           short_columns || compact_inverse || small_grid || streamed_spectrum))) &&
      has_single_cta_leaf(n0) && has_single_cta_leaf(n1) &&
      (!real || n2 % 2 == 0) && has_single_cta_leaf(real ? n2 / 2 : n2);

  const auto build_plane_local = [&](const VolumeLayout &sides, const std::string &direction,
                                     bool for_inplace, int64_t buffers, Slice4ThreeDimMode decomposition,
                                     bool probe_axes = false, int64_t scratch_width = 0,
                                     bool columns = false) {
    const auto &in = sides.input;
    const auto &out = sides.output;
    const bool stagger = columns && strip_grid && ((streamed_spectrum && deep_slices) || cyclic_strips) && !scratch_width &&
        compact_side(in) && compact_side(out);
    if (stagger) buffers = 1;
    const auto scratch_volume_bytes = scratch_width
        ? PlaneSide::checked_product(PlaneSide::checked_product(plane_01, scratch_width), elem_bytes)
        : vol_bytes;
    const auto chunk = balanced_volume_chunk(desc.batch,
        std::min(kV2MaxGridYZ, slot_budget / buffers / scratch_volume_bytes));
    const AxisPitch outer_contiguous{plane_12, n0, vol, false};
    const AxisPitch outer_grouped{plane_12, plane_01, vol, false, w2, n0};
    const AxisPitch middle_transposed{plane_20, n0, vol, true, n0, plane_01};
    const auto compile = [&](int64_t length, int64_t lines, AxisEndpoints ends, FourStepIO io, bool signal_leaf) {
      const bool long_columns = ends.input.transposed && ends.output.transposed && length > wave;
      const bool packed_inverse = io == FourStepIO::RealInverse && !caps.value("supports_fast_trig", false);
      const bool dense_strip = !strip_grid && columns && local_columns && (long_columns || packed_inverse);
      // A direct real row consumes one extra bank but never gathers peers.
      // On short waves a full binary row can still fit a register bank,
      // leaving space for its Stockham permutation and compact stores.
      const bool register_row = static_strips && is_pow2(length) &&
          length * elem_bytes <= wave * (registers / threads) / 2;
      const bool mixed_row = !is_pow2(length) &&
          ((!caps.value("supports_tle_smem", false) && length <= smem / (4 * wave * elem_bytes)) ||
           (caps.value("supports_wave_gather", false) &&
            length * elem_bytes <= registers / threads * wave / 4));
      const bool direct_row = columns && strip_grid && io == FourStepIO::RealForward &&
          (register_row || mixed_row) && has_single_cta_leaf(length);
      return compile_slice4_axis(length, ends, io, direction, dtype, desc, *storage, init,
                                 signal_leaf, direct_row, PlaneSide::checked_product(lines, chunk),
                                 false, false, false, probe_axes || dense_strip,
                                 columns && strip_grid, columns && short_columns);
    };
    if (decomposition == Slice4ThreeDimMode::PlaneLocalCyclic ||
        decomposition == Slice4ThreeDimMode::PlaneLocalCyclicInverse ||
        decomposition == Slice4ThreeDimMode::PlaneLocalCyclicOuterFirst ||
        decomposition == Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst) {
      auto order = PlaneLocalOrder::Forward;
      if (decomposition == Slice4ThreeDimMode::PlaneLocalCyclicInverse) order = PlaneLocalOrder::MiddleFirst;
      if (decomposition == Slice4ThreeDimMode::PlaneLocalCyclicOuterFirst) order = PlaneLocalOrder::OuterFirst;
      if (decomposition == Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst) {
        order = PlaneLocalOrder::CompactOuterFirst;
      }
      if ((sector_axes || probe_axes || columns) && (buffers != 1 || out.batch_pitch == vol)) {
        if (order == PlaneLocalOrder::Forward) {
          order = rotate_bins ? PlaneLocalOrder::RotateBins : PlaneLocalOrder::RowsFirst;
        } else if (order == PlaneLocalOrder::CompactOuterFirst) {
          order = PlaneLocalOrder::SlicesFirst;
        }
      }
      const auto axes = stagger ? staggered_volume_axes(n0, n1, n2, slice_shift)
                                : plane_local_cyclic_axes(sides, n0, n1, n2, w2, order, buffers == 1, scratch_width);
      if (stagger) decomposition = Slice4ThreeDimMode::StridedMidInPlace;
      const auto inner_io = desc.real_input ? FourStepIO::RealForward : FourStepIO::Complex;
      return Slice4ThreeDimPasses(sides,
          {axes[0].lines, compile(axes[0].length, axes[0].lines, axes[0].endpoints,
              desc.real_output ? FourStepIO::Complex : inner_io, false)},
          {axes[1].lines, compile(axes[1].length, axes[1].lines, axes[1].endpoints,
              FourStepIO::Complex, false)},
          {axes[2].lines, compile(axes[2].length, axes[2].lines, axes[2].endpoints,
              desc.real_output ? FourStepIO::RealInverse : FourStepIO::Complex, signal && !for_inplace)},
          decomposition, buffers, scratch_volume_bytes, desc.batch, slot_budget, chunk);
    }
    std::array<std::optional<CyclicTranspose>, 3> transposes;
    if (desc.real_output) {
      // (n0,n1,w2) -> (w2,n1,n0) -> (n0,w2,n1) -> (n0,n1,n2).
      const bool natural_outer = in.row_pitch == w2 && in.slice_pitch == plane_12 &&
          plane_12 % (sector_bytes / elem_bytes) == 0 && n0 <= registers / (2 * sector_bytes);
      auto p1 = compile(n1, plane_20, {middle_transposed, {plane_20, plane_12, vol, false, n0, n1}},
                        FourStepIO::Complex, false);
      if (split_grouped_middle && p1.launches == 1 && p1.line_limit / plane_20 >= chunk) {
        // Rotate the outer FFT output to the same row order the inverse
        // real axis will read. The middle FFT then updates contiguous rows.
        const auto spec = json{{"kind", "transpose3d"}, {"length", vol},
            {"n0", natural_outer ? n1 : w2}, {"n1", natural_outer ? w2 : n1},
            {"n2", n0}, {"dtype", dtype}, {"perm", natural_outer ? "210" : "201"},
            {"tiled_transpose", true}, {"batch_hint", chunk}};
        try {
          auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
          const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
          const AxisPitch rows{plane_20, n1, vol, false};
          auto plain = compile(n1, plane_20, {rows, rows}, FourStepIO::Complex, false);
          const auto slices = transpose_slices_per_batch(spec);
          if (plain.launches == 1 && plain.line_limit / plane_20 >= chunk &&
              blocks <= max_grid_blocks() / chunk && slices <= kV2MaxGridYZ / chunk) {
            transposes[1].emplace(CyclicTranspose{std::move(kernel), blocks, vol, vol, slices});
            p1 = std::move(plain);
          }
        } catch (const std::exception &e) {
          std::fprintf(stderr, "[flagfft-v2] compact inverse axis alternative unavailable: %s\n", e.what());
        }
      }
      auto p0 = transposes[1] && natural_outer
          ? compile(n0, plane_12, {volume_outer_axis(in, n1, w2), outer_contiguous},
                    FourStepIO::Complex, false)
          : compile_cyclic_axis(n0, {volume_outer_axis(in, n1, w2), outer_grouped},
                outer_contiguous, FourStepIO::Complex, direction, false, true,
                in.row_pitch == w2 && in.slice_pitch == plane_12, true, buffers, {n0, n1, w2},
                transposes[0], true);
      auto p2 = compile(n2, plane_01, {{plane_01, n1, vol, true, n1, plane_12}, volume_inner_axis(out, n0, n1)},
                        FourStepIO::RealInverse, signal && !for_inplace);
      return Slice4ThreeDimPasses(sides, {plane_12, std::move(p0)}, {plane_20, std::move(p1)},
                                  {plane_01, std::move(p2)}, Slice4ThreeDimMode::PlaneLocalHybridInverse,
                                  buffers, vol_bytes, desc.batch, slot_budget, chunk, std::move(transposes));
    }

    // (n0,n1,n2) -> (n0,w2,n1) -> (w2,n1,n0) -> (n0,n1,w2).
    const auto first_pitch = buffers == 1 ? out.batch_pitch : vol;
    auto p0 = compile(n2, plane_01, {volume_inner_axis(in, n0, n1),
                          {plane_01, n1, first_pitch, true, n1, plane_12}},
                      desc.real_input ? FourStepIO::RealForward : FourStepIO::Complex, false);
    const AxisPitch middle_input{plane_20, plane_12, first_pitch, false, n0, n1};
    const auto grouped_middle = [&] {
      return compile(n1, plane_20, {middle_input, middle_transposed}, FourStepIO::Complex, false);
    };
    std::optional<Slice4Axis> p1;
    const bool tiled_first = mode == "off" && split_grouped_middle &&
        elem_bytes > static_cast<int64_t>(sizeof(uint64_t)) && wide_register_only_exchange(caps);
    if (!tiled_first) p1.emplace(grouped_middle());
    // A long grouped axis can exhaust its registers before its stores fill
    // a sector. Transform the compact rows in place and rotate the volume
    // into the second buffer if the saved transactions pay for that pass.
    bool natural_outer_lines = false;
    if (split_grouped_middle && (!p1 || (p1->launches == 1 && p1->line_limit / plane_20 >= chunk))) {
      // Put the contiguous outer-axis rows in their final plane order.
      // This removes the grouped index permutation from the terminal FFT.
      const bool natural_lines = mode == "off" && out.row_pitch == w2 && out.slice_pitch == plane_12 &&
          plane_12 % (sector_bytes / elem_bytes) == 0;
      const auto spec = json{{"kind", "transpose3d"}, {"length", vol}, {"n0", n0},
          {"n1", w2}, {"n2", n1}, {"dtype", dtype}, {"perm", natural_lines ? "210" : "120"},
          {"tiled_transpose", true}, {"batch_hint", chunk}};
      try {
        auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
        const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
        const AxisPitch rows{plane_20, n1, first_pitch, false};
        auto plain = compile(n1, plane_20, {rows, rows}, FourStepIO::Complex, false);
        const auto slices = transpose_slices_per_batch(spec);
        if (plain.launches == 1 && plain.line_limit / plane_20 >= chunk &&
            blocks <= max_grid_blocks() / chunk && slices <= kV2MaxGridYZ / chunk) {
          transposes[1].emplace(CyclicTranspose{std::move(kernel), blocks, first_pitch, vol, slices});
          p1 = std::move(plain);
          natural_outer_lines = natural_lines;
        }
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &e) {
        std::fprintf(stderr, "[flagfft-v2] grouped axis alternative unavailable: %s\n", e.what());
      }
    }
    if (!p1) p1.emplace(grouped_middle());
    auto p2 = natural_outer_lines
        ? compile(n0, plane_12, {outer_contiguous, volume_outer_axis(out, n1, w2)},
                  FourStepIO::Complex, signal && !for_inplace)
        : compile_cyclic_axis(n0, {outer_grouped, volume_outer_axis(out, n1, w2)},
        outer_contiguous, FourStepIO::Complex, direction, signal && !for_inplace, false,
        out.row_pitch == w2 && out.slice_pitch == plane_12, true, buffers, {w2, n1, n0},
        transposes[2], true, transposes[1].has_value());
    return Slice4ThreeDimPasses(sides, {plane_01, std::move(p0)}, {plane_20, std::move(*p1)},
                                {plane_12, std::move(p2)}, Slice4ThreeDimMode::PlaneLocalHybrid,
                                buffers, vol_bytes, desc.batch, slot_budget, chunk, std::move(transposes));
  };

  const auto select_plane_local = [&](const VolumeLayout &sides, const std::string &direction,
                                      bool for_inplace, int64_t buffers) {
    const auto compact_spectrum = [&](const VolumeSide &side) {
      return side.row_pitch == w2 && side.slice_pitch == plane_12;
    };
    if (probe_volume_axes && (desc.real_input || compact_spectrum(sides.input)) &&
        (desc.real_output || compact_spectrum(sides.output)) &&
        (buffers != 1 || sides.output.batch_pitch == vol)) {
      const auto decomposition = analytic_plane_local_mode(desc.real_input, desc.real_output, true);
      try {
        const auto sector = sector_bytes / elem_bytes;
        const auto padded_width = ceil_div(w2, sector) * sector;
        if (real && padded_width > w2 && plane_01 <= slot_budget / 2 / elem_bytes / padded_width) {
          return build_plane_local(sides, direction, for_inplace, 2, decomposition, true, padded_width);
        }
        return build_plane_local(sides, direction, for_inplace, buffers, decomposition, true);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("dense volume kernel unavailable: %s", error.what());
      }
    }
    const auto hybrid = desc.real_output ? Slice4ThreeDimMode::PlaneLocalHybridInverse
                                         : Slice4ThreeDimMode::PlaneLocalHybrid;
    // Three coalesced axis passes save a full-volume materialization.
    const auto sector_pack = std::max<int64_t>(1, 64 / elem_bytes);
    const auto wave_registers = wave * caps.value("register_file_bytes_per_thread", int64_t{128});
    // The terminal store needs neighboring lines to fill a sector. If
    // that tile consumes more than a wave's registers, let the compact
    // terminal FFT and the tiled rotation own those costs separately.
    const bool terminal_fits = n0 <= wave_registers / (sector_pack * elem_bytes);
    const bool terminal_can_rotate = sides.output.row_pitch == w2 && sides.output.slice_pitch == plane_12;
    const bool coalesced_complex = (sector_axes && std::gcd(n0, w2) % sector_pack == 0) ||
        (wave >= 64 && caps.value("supports_wave_gather", false) &&
         std::gcd(n0, w2) % sector_pack == 0 && n1 <= registers / (2 * sector_pack * elem_bytes) &&
         (terminal_fits || !terminal_can_rotate));
    const auto analytic_default = rotate_bins && desc.real_output
        ? Slice4ThreeDimMode::PlaneLocalCyclicInverse
        : analytic_plane_local_mode(desc.real_input, desc.real_output, coalesced_complex);
    const auto build = [&](Slice4ThreeDimMode decomposition) {
      return build_plane_local(sides, direction, for_inplace, buffers, decomposition);
    };
    if (mode == "off") {
      return build_analytic_plane_local(
          real && split_grouped_middle && (desc.real_output || terminal_can_rotate),
          hybrid, analytic_default, build, [](const char *message) {
            if (trace_planning()) plan_event("compact real volume candidate unavailable: %s", message);
          });
    }
    const auto side_key = [](const VolumeSide &side) {
      return json::array({side.row_pitch, side.slice_pitch, side.volume_pitch, side.batch_pitch});
    };
    const auto layout_version = real && split_grouped_middle ? 6 : 5;
    const auto key = json::array({layout_version, build_device_json(desc.device_arch), desc.n, desc.type,
        direction, desc.batch, slot_budget, for_inplace, buffers, signal, side_key(sides.input),
        side_key(sides.output), env_overrides_fingerprint(),
        std::getenv("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES")
            ? std::getenv("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES") : "8"}).dump();
    const auto cache = default_cache_dir() / "v2_autotune" / ("volume_" + fnv_hash_hex(key) + ".json");
    FileLock lock(default_cache_dir() / ".locks" / (cache.stem().string() + ".lock"));
    const std::array candidates{hybrid, desc.real_output ? Slice4ThreeDimMode::PlaneLocalCyclicInverse
                                                       : Slice4ThreeDimMode::PlaneLocalCyclic,
                                Slice4ThreeDimMode::PlaneLocalCyclicOuterFirst,
                                Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst};
    const auto count = desc.real_output ? candidates.size() : 2;
    if (std::ifstream file(cache); file) {
      const auto saved = json::parse(file, nullptr, false);
      if (saved.is_object() && saved.contains("key") && saved["key"] == key && saved.contains("winner") &&
          saved["winner"].is_number_unsigned()) {
        const auto index = saved["winner"].get<std::size_t>();
        if (index < count) return build(candidates[index]);
      }
    }
    if (mode != "online") return build(analytic_default);

    std::array<std::optional<Slice4ThreeDimPasses>, candidates.size()> plans;
    for (std::size_t i = 0; i < count; ++i) {
      try {
        plans[i].emplace(build(candidates[i]));
      } catch (const std::exception &e) {
        std::fprintf(stderr, "[flagfft-v2] volume candidate %zu unavailable: %s\n", i, e.what());
      }
    }
    const auto baseline = static_cast<std::size_t>(
        std::find(candidates.begin(), candidates.end(), analytic_default) - candidates.begin());
    auto [winner, timings] = measure_plane_local(sides, desc.batch, for_inplace, plans, baseline, init);
    if (timings[winner].is_null()) return std::move(*plans[winner]);
    std::filesystem::create_directories(cache.parent_path());
    const auto temp = cache.string() + ".tmp";
    {
      std::ofstream file(temp);
      file << json{{"key", key}, {"winner", winner}, {"timings_ms", timings}} << '\n';
      file.close();
      if (!file) throw std::runtime_error("unable to save volume timings");
    }
    std::filesystem::rename(temp, cache);
    return std::move(*plans[winner]);
  };

  const auto build_passes = [&](const VolumeLayout &sides, bool inverse, bool for_inplace) {
    const std::string direction = inverse ? "inverse" : "forward";
    const auto &in = sides.input;
    const auto &out = sides.output;
    const bool out_is_compact = out.row_pitch == w2 && out.slice_pitch == plane_12;
    const bool resident_prime_middle = !has_single_cta_leaf(n1) && factorize_v2(n1).empty() &&
        n1 > kPrimeDirectLimit && n1 <= kMaxPower2LeafLength / 2;
    // A full chirp pair fits in one block. Pass the plane pitch through
    // both ends of the middle transform and avoid a separate permutation.
    const bool chirp_columns = mode == "off" && !forced && !signal && column_grid && resident_prime_middle &&
        prefers_local_volume(caps) && elem_bytes == sizeof(uint64_t) &&
        ceil_power_of_two(2 * n1 - 1) <= smem / (2 * elem_bytes) &&
        has_single_cta_leaf(n0) && has_single_cta_leaf(real ? n2 / 2 : n2);
    if ((prime_columns || local_columns || strip_grid || chirp_columns) && two_vol <= slot_budget) {
      const auto buffers = !desc.real_output && !for_inplace && out_is_compact && out.batch_pitch == vol ? 1 : 2;
      const auto order = desc.real_output ? Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst
                                          : Slice4ThreeDimMode::PlaneLocalCyclic;
      try {
        return build_plane_local(sides, direction, for_inplace, buffers, order, false, 0, true);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &e) {
        if (trace_planning()) plan_event("volume columns unavailable: %s", e.what());
      }
    }
    const bool packed_real = real && elem_bytes == sizeof(uint64_t) &&
        caps.value("supports_packed_u64_io", false);
    // Wider values use the original Bluestein codelets. Bound the working
    // set and fold the rotations only for a lightly populated forward grid.
    const bool wide_forward = desc.real_input && elem_bytes == 2 * sizeof(uint64_t) &&
        caps.value("supports_fp64", false) && volume_units > 0 &&
        desc.batch <= 8 * volume_units / plane_20 && resident_prime_middle &&
        ceil_power_of_two(2 * n1 - 1) <= registers / (3 * elem_bytes);
    if (mode == "off" && (packed_real || wide_forward) &&
        wide_register_only_exchange(caps) && resident_prime_middle &&
        is_pow2(n0) && n0 <= wave / 2 && is_pow2(n2) && n2 <= 2 * wave &&
        has_single_cta_leaf(n2 / 2) && two_vol <= slot_budget) {
      // The prime pass already writes a different buffer. Let the two
      // short axes fold the boundary rotations into their pitched IO.
      const auto buffers = !desc.real_output && !for_inplace && out_is_compact ? 1 : 2;
      const auto layout = desc.real_output ? Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst
                                            : Slice4ThreeDimMode::PlaneLocalCyclic;
      try {
        return build_plane_local(sides, direction, for_inplace, buffers, layout);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &e) {
        if (trace_planning()) plan_event("pitched prime volume unavailable: %s", e.what());
      }
    }
    const bool compact_tiled_inverse = tiled_inverse_volume && in.row_pitch == w2 && in.slice_pitch == plane_12;
    if (plane_local && (!compact_tiled_inverse || split_grouped_middle)) {
      const auto buffers = !desc.real_output && !for_inplace && out_is_compact ? 1 : 2;
      if (vol_bytes <= slot_budget / buffers) {
        try {
          return select_plane_local(sides, direction, for_inplace, buffers);
        } catch (const std::invalid_argument &e) {
          std::fprintf(stderr, "[flagfft-v2] plane-local decomposition unavailable: %s\n", e.what());
        }
      }
    }
    // Prefer the reverse cycle when both endpoint tiles can carry an
    // aligned sector through their transforms, even with an odd spectrum.
    const bool reverse_tiles = std::max(n0, n2) <= smem / (12 * sector_bytes) &&
        n0 >= sector_bytes / elem_bytes && n2 >= 2 * sector_bytes / elem_bytes &&
        plane_01 % (sector_bytes / elem_bytes) == 0 &&
        std::min(plane_01, plane_12) >= 8 * volume_units;
    // Inverse complex axes commute. Rotate the middle axis into rows first,
    // then let the outer FFT write the compact rows consumed by C2R.
    if (desc.real_output && vector_axes && !signal && !for_inplace &&
        in.row_pitch == w2 && in.slice_pitch == plane_12 && in.batch_pitch == vol &&
        out.row_pitch == n2 && out.slice_pitch % n2 == 0 && out.slice_pitch / n2 == n1 &&
        out.batch_pitch / n0 == out.slice_pitch && out.batch_pitch % n0 == 0 &&
        n2 % 2 == 0 && is_pow2(n2 / 2) && is_pow2(n0) && is_pow2(n1) &&
        n0 > 1 && n1 > 1 && n2 / 2 > 1 &&
        std::max(n1, n2 / 2) <= smem / (12 * elem_bytes) &&
        n0 <= smem / (12 * sector_bytes) &&
        !reverse_tiles &&
        plane_12 % (sector_bytes / elem_bytes) == 0 && two_vol <= slot_budget) {
      try {
        const auto chunk = balanced_volume_chunk(desc.batch, slot_budget / two_vol);
        const auto make_rotation = [&](int64_t a, int64_t b, int64_t c) {
          const auto spec = json{{"kind", "transpose3d"}, {"length", vol},
              {"n0", a}, {"n1", b}, {"n2", c}, {"perm", "201"}, {"dtype", dtype},
              {"tiled_transpose", true}, {"batch_hint", chunk}};
          auto kernel = compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
          const auto blocks = cyclic_transpose_blocks(spec, kernel.tile_size);
          return CyclicTranspose{std::move(kernel), blocks, vol, vol};
        };
        const auto middle_lines = PlaneSide::checked_product(plane_20, chunk);
        const auto outer_lines = PlaneSide::checked_product(plane_12, chunk);
        const auto inner_lines = PlaneSide::checked_product(plane_01, chunk);
        const AxisPitch rows{plane_12, n0, vol, false};
        const AxisPitch rotated{plane_12, plane_12, vol, true};
        std::array<std::optional<CyclicTranspose>, 3> transposes;
        transposes[0] = make_rotation(n0, n1, w2);
        transposes[1] = make_rotation(w2, n0, n1);
        auto middle = compile_slice4_vector_axis(n1, FourStepIO::Complex, middle_lines, direction,
                                                 dtype, desc.device_arch, smem, *storage, init);
        auto outer = compile_slice4_axis(n0, {rows, rotated}, FourStepIO::Complex, direction, dtype,
                                         desc, *storage, init, false, false, outer_lines, true);
        const bool linear_inner = n1 > smem / (32 * elem_bytes);
        auto inner = compile_slice4_vector_axis(n2, FourStepIO::RealInverse, inner_lines, direction,
                                                dtype, desc.device_arch, smem, *storage, init, linear_inner);
        return Slice4ThreeDimPasses(sides, {plane_20, std::move(middle)}, {plane_12, std::move(outer)},
                                    {plane_01, std::move(inner)}, Slice4ThreeDimMode::InverseCyclicStore,
                                    2, vol_bytes, desc.batch, slot_budget, chunk, std::move(transposes));
      } catch (const std::exception &error) {
        if (trace_planning()) plan_event("inverse cyclic vector store unavailable: %s", error.what());
      }
    }
    if (desc.real_output) {
      if (two_vol <= slot_budget) {
        // Reverse cyclic rotation: (n0,n1,w2) -> (n1,w2,n0) -> (w2,n0,n1) -> (n0,n1,n2) real.
        AxisPitch buf_a_w {plane_12, n0, vol, false};
        AxisPitch buf_a_r {plane_20, plane_20, vol, true};
        AxisPitch buf_b_w {plane_20, n1, vol, false};
        AxisPitch buf_b_r {plane_01, plane_01, vol, true};
        const auto in_outer = volume_outer_axis(in, n1, w2);
        const AxisPitch compact_spectrum {plane_01, w2, vol, false};
        std::array<std::optional<CyclicTranspose>, 3> transposes;
        auto p0 = compile_cyclic_axis(
            n0, {in_outer, buf_a_w}, buf_a_w, FourStepIO::Complex, direction, false, true,
            in.row_pitch == w2 && in.slice_pitch == plane_12, true, 2, {n0, n1, w2}, transposes[0]);
        auto p1 = compile_cyclic_axis(
            n1, {buf_a_r, buf_b_w}, buf_b_w, FourStepIO::Complex, direction, false, true,
            true, true, 2, {n1, w2, n0}, transposes[1]);
        auto p2 = compile_cyclic_axis(
            n2, {buf_b_r, volume_inner_axis(out, n0, n1)}, compact_spectrum,
            FourStepIO::RealInverse, direction, signal && !for_inplace, true,
            true, false, 2, {w2, n0, n1}, transposes[2]);
        if (vector_axes && !signal && !for_inplace && transposes[1] && transposes[2] &&
            n0 > 1 && n1 > 1 && factorize_v2(n1).empty() &&
            out.row_pitch == n2 && out.slice_pitch == n1 * n2 && out.batch_pitch == n0 * out.slice_pitch) {
          try {
            // Bluestein consumes rows ordered by (k2, k0). Write (k0, k1, k2)
            // directly from its final chirp, eliminating the full-volume rotation.
            auto fused = compile_prime_axis_fallback(n1, {buf_b_w, buf_b_w}, direction, dtype,
                                                     desc.device_arch, *storage, init, n0);
            if (fused.line_limit >= plane_20) {
              p1 = std::move(fused);
              transposes[2].reset();
            }
          } catch (const std::exception &error) {
            if (trace_planning()) plan_event("cyclic chirp finish unavailable: %s", error.what());
          }
        }
        return Slice4ThreeDimPasses(sides, {plane_12, std::move(p0)}, {plane_20, std::move(p1)},
                                    {plane_01, std::move(p2)}, Slice4ThreeDimMode::CyclicTwoBuffers,
                                    2, vol_bytes, desc.batch, slot_budget, desc.batch, std::move(transposes));
      }
      if (!(n1 == 1 || has_single_cta_leaf(n1))) {
        throw std::invalid_argument("3D real inverse exceeds the per-stream workspace budget");
      }
      // 1-buffer fallback when 2 volumes exceed budget: strided d0 -> in-place Leaf d1 -> contiguous d2.
      AxisPitch buf_d0 {plane_12, plane_12, vol, true};
      AxisPitch buf_d1 {w2, w2, plane_12, true};
      AxisPitch buf_d2 {plane_01, w2, vol, false};
      const auto d1_total_lines = PlaneSide::checked_product(plane_20, desc.batch);
      auto p0 = compile_slice4_axis(
          n0, AxisEndpoints{volume_outer_axis(in, n1, w2), buf_d0},
          FourStepIO::Complex, direction, dtype, desc, *storage, init, false);
      auto p1 = compile_slice4_axis(
          n1, AxisEndpoints{buf_d1, buf_d1},
          FourStepIO::Complex, direction, dtype, desc, *storage, init, false, false, d1_total_lines);
      auto p2 = compile_slice4_axis(
          n2, AxisEndpoints{buf_d2, volume_inner_axis(out, n0, n1)},
          FourStepIO::RealInverse, direction, dtype, desc, *storage, init, signal && !for_inplace);
      return Slice4ThreeDimPasses(sides, {plane_12, std::move(p0)}, {plane_20, std::move(p1)},
                                  {plane_01, std::move(p2)}, Slice4ThreeDimMode::StridedMidInPlace,
                                  1, vol_bytes, desc.batch, slot_budget, desc.batch);
    }

    const FourStepIO inner_io = desc.real_input ? FourStepIO::RealForward : FourStepIO::Complex;
    if (!for_inplace && out_is_compact) {
      // Forward cyclic rotation using output as Pass 0 destination: only 1 scratch volume needed.
      AxisPitch out_rot_w {plane_01, plane_01, out.batch_pitch, true};
      AxisPitch out_rot_r {plane_20, n1, out.batch_pitch, false};
      AxisPitch buf_a_w {plane_20, plane_20, vol, true};
      AxisPitch buf_a_r {plane_12, n0, vol, false};
      AxisPitch out_nat_w {plane_12, plane_12, out.batch_pitch, true};
      const AxisPitch compact_spectrum {plane_01, w2, vol, false};
      std::array<std::optional<CyclicTranspose>, 3> transposes;
      auto p0 = compile_cyclic_axis(
          n2, {volume_inner_axis(in, n0, n1), out_rot_w}, compact_spectrum, inner_io, direction,
          false, false, true, false, 1, {n0, n1, w2}, transposes[0]);
      auto p1 = compile_cyclic_axis(
          n1, {out_rot_r, buf_a_w}, out_rot_r, FourStepIO::Complex, direction,
          false, false, true, true, 1, {w2, n0, n1}, transposes[1]);
      auto p2 = compile_cyclic_axis(
          n0, {buf_a_r, out_nat_w}, buf_a_r, FourStepIO::Complex, direction,
          signal, false, true, true, 1, {n1, w2, n0}, transposes[2]);
      return Slice4ThreeDimPasses(sides, {plane_01, std::move(p0)}, {plane_20, std::move(p1)},
                                  {plane_12, std::move(p2)}, Slice4ThreeDimMode::CyclicViaOutput,
                                  1, vol_bytes, desc.batch, slot_budget, desc.batch, std::move(transposes));
    }
    if (two_vol <= slot_budget) {
      AxisPitch buf_a_w {plane_01, plane_01, vol, true};
      AxisPitch buf_a_r {plane_20, n1, vol, false};
      AxisPitch buf_b_w {plane_20, plane_20, vol, true};
      AxisPitch buf_b_r {plane_12, n0, vol, false};
      // This schedule has no independent transpose slots. Prefer a
      // complete fused group before considering the general pitched leaf.
      const auto forward_axis = [&](int64_t length, const AxisEndpoints &ends, FourStepIO io, bool notify) {
        const auto group = notify ? 0 : volume_group(length, ends, io);
        if (auto axis = resident_volume_axis(length, ends, io, direction, group, true)) return std::move(*axis);
        return compile_slice4_axis(length, ends, io, direction, dtype, desc, *storage, init, notify);
      };
      auto p0 = forward_axis(n2, {volume_inner_axis(in, n0, n1), buf_a_w}, inner_io, false);
      auto p1 = forward_axis(n1, {buf_a_r, buf_b_w}, FourStepIO::Complex, false);
      auto p2 = forward_axis(n0, {buf_b_r, volume_outer_axis(out, n1, w2)}, FourStepIO::Complex,
                             signal && !for_inplace);
      return Slice4ThreeDimPasses(sides, {plane_01, std::move(p0)}, {plane_20, std::move(p1)},
                                  {plane_12, std::move(p2)}, Slice4ThreeDimMode::CyclicTwoBuffers,
                                  2, vol_bytes, desc.batch, slot_budget, desc.batch);
    }
    if (!(n0 == 1 || has_single_cta_leaf(n0))) {
      throw std::invalid_argument("3D transform exceeds the per-stream workspace budget");
    }
    // 1-buffer in-place / padded-output fallback: plane-local (n0,n1,n2)->(n0,w2,n1)->(n0,n1,w2), then in-place d0.
    AxisPitch buf_a_w {n1, n1, plane_12, true};
    AxisPitch buf_a_r {plane_20, n1, vol, false};
    AxisPitch out_d1_w {w2, out.row_pitch, out.slice_pitch, true};
    AxisPitch out_d0 = volume_outer_axis(out, n1, w2);
    const auto d0_total_lines = PlaneSide::checked_product(plane_01, desc.batch);
    auto p0 = compile_slice4_axis(
        n2, AxisEndpoints{volume_inner_axis(in, n0, n1), buf_a_w},
        inner_io, direction, dtype, desc, *storage, init, false, false, d0_total_lines);
    auto p1 = compile_slice4_axis(
        n1, AxisEndpoints{buf_a_r, out_d1_w},
        FourStepIO::Complex, direction, dtype, desc, *storage, init, false);
    auto p2 = compile_slice4_axis(
        n0, AxisEndpoints{out_d0, out_d0},
        FourStepIO::Complex, direction, dtype, desc, *storage, init, signal && !for_inplace);
    const int64_t max_chunk =
        out.batch_pitch == PlaneSide::checked_product(n0, out.slice_pitch) ? desc.batch : 1;
    return Slice4ThreeDimPasses(sides, {plane_01, std::move(p0)}, {plane_20, std::move(p1)},
                                {plane_12, std::move(p2)}, Slice4ThreeDimMode::PlaneThenInPlace,
                                1, vol_bytes, desc.batch, slot_budget, max_chunk);
  };

  const auto build = [&](bool inverse) {
    auto primary = build_passes(layout, inverse, false);
    std::optional<Slice4ThreeDimPasses> inplace;
    if (real && !layout.aliases_safely()) {
      auto padded = layout;
      auto &real_side = inverse ? padded.output : padded.input;
      const auto &complex_side = inverse ? padded.input : padded.output;
      const auto padded_w2 = 2 * w2;
      const auto padded_slice = PlaneSide::checked_product(n1, padded_w2);
      const auto padded_vol = PlaneSide::checked_product(n0, padded_slice);
      if (real_side.row_pitch == n2 && real_side.slice_pitch == PlaneSide::checked_product(n1, n2) &&
          (real_side.batch_pitch == PlaneSide::checked_product(n0, real_side.slice_pitch) ||
           real_side.batch_pitch == padded_vol) &&
          complex_side.row_pitch == w2 && complex_side.slice_pitch == plane_12 &&
          complex_side.batch_pitch == vol) {
        PlaneSide::checked_product(PlaneSide::checked_product(padded_vol, real_side.element_bytes),
                                   desc.batch);
        real_side = {padded_w2, padded_slice, padded_vol, padded_vol, real_side.element_bytes};
        try {
          inplace.emplace(build_passes(padded, inverse, true));
        } catch (const std::invalid_argument &) {
        }
      }
    } else if (primary.uses_output_as_intermediate() && layout.aliases_safely()) {
      try {
        inplace.emplace(build_passes(layout, inverse, true));
      } catch (const std::invalid_argument &) {
      }
    }
    return std::make_shared<Slice4ThreeDimNode>(std::move(primary), std::move(inplace),
                                                desc.batch, storage);
  };

  V2CompiledPlan result;
  auto forward = desc.real_output ? nullptr : build(false);
  auto inverse = desc.real_input ? nullptr : build(true);
  if (probe_graph) {
    for (const auto &node : {forward, inverse}) {
      if (node) storage->counter_blocks =
          std::max(storage->counter_blocks, node->passes().passes[2].second.completion_blocks);
    }
    const auto counter_bytes = storage->counter_blocks * static_cast<int64_t>(sizeof(uint64_t));
    if (storage->counter_blocks && storage->bytes <= slot_budget / 2 &&
        counter_bytes <= slot_budget - 2 * storage->bytes) {
      storage->waiter = compile_v2_kernel({{"kind", "completion_wait"}, {"length", 1}},
                                          desc.device_arch, V2Mode::Slice4);
    }
    const auto &plan = (forward ? forward : inverse)->passes();
    storage->submission = select_slice4_3d_submission(plan, desc.batch, slot_budget, init, storage->waiter,
        storage->tables.empty() && adaptor::has_native_stream_id() &&
        storage->bytes <= static_cast<int64_t>(kMaxScratchBlockBytes), caps,
        static_axis_submission(caps, forced, replay_setting));
    if (replay_setting && storage->submission == Slice4Submission::Direct) {
      storage->submission = Slice4Submission::EventGraph;
    }
  }
  result.forward = std::move(forward);
  result.inverse = std::move(inverse);
  if (storage->submission == Slice4Submission::CounterGraph) {
    try {
      for (std::size_t i = 0; i < storage->max_slots; ++i) {
        auto &slot = storage->graphs[i];
        slot.buffer.allocate_ordered(storage->bytes + storage->counter_blocks * sizeof(uint64_t), init.get());
        launch_completion(storage->waiter, init.get(), slot.buffer.get() + storage->bytes,
                          storage->counter_blocks, 0);
      }
    } catch (...) {
      init.sync();
      throw;
    }
    init.sync();
  }
  result.summary = "V2Router(mode=slice4)";
  return result;
}

}  // namespace

V2Mode current_v2_mode() {
  const char *raw = std::getenv("FLAGFFT_V2_MODE");
  if (raw == nullptr || std::strlen(raw) == 0) {
    return V2Mode::Slice4;
  }
  const std::string value(raw);
  if (value == "off" || value == "0") return V2Mode::Off;
  if (value == "auto") return V2Mode::Auto;
  if (value == "slice1") return V2Mode::Slice1;
  if (value == "slice2") return V2Mode::Slice2;
  if (value == "slice3") return V2Mode::Slice3;
  if (value == "slice4") return V2Mode::Slice4;
  if (value == "fallback") return V2Mode::Fallback;
  throw std::runtime_error("FLAGFFT_V2_MODE must be off, auto, slice1, slice2, slice3, slice4, or fallback");
}

std::string v2_mode_name(V2Mode mode) {
  switch (mode) {
    case V2Mode::Off:
      return "off";
    case V2Mode::Auto:
      return "auto";
    case V2Mode::Slice1:
      return "slice1";
    case V2Mode::Slice2:
      return "slice2";
    case V2Mode::Slice3:
      return "slice3";
    case V2Mode::Slice4:
      return "slice4";
    case V2Mode::Fallback:
      return "fallback";
  }
  return "unknown";
}

bool is_slice1_eligible(const FlagFFTPlanDesc &desc) {
  if (desc.rank != 1 || desc.n.size() != 1) return false;
  if (desc.type != FLAGFFT_C2C && desc.type != FLAGFFT_Z2Z) return false;
  if (desc.istride != 1 || desc.ostride != 1) return false;
  return has_single_cta_leaf(desc.n[0]);
}

bool is_slice2_large_real_eligible(const FlagFFTPlanDesc &desc) {
  if (desc.rank != 1 || desc.n.size() != 1 || desc.n[0] <= kMaxPower2LeafLength ||
      desc.batch <= 0 || desc.istride != 1 || desc.ostride != 1 ||
      desc.real_input == desc.real_output) return false;
  const int64_t n = desc.n[0];
  const int64_t half = n / 2 + 1;
  return valid_1d_embed(desc.inembed, desc.idist, desc.real_input ? n : half) &&
         valid_1d_embed(desc.onembed, desc.odist, desc.real_output ? n : half);
}

bool is_slice3_prime_eligible(const FlagFFTPlanDesc &desc) {
  if (desc.rank != 1 || desc.n.size() != 1 || desc.n[0] < 2 ||
      desc.batch <= 0 || desc.istride != 1 || desc.ostride != 1) return false;
  const auto n = desc.n[0];
  const auto half = n / 2 + 1;
  if (!valid_1d_embed(desc.inembed, desc.idist, desc.real_output ? half : n) ||
      !valid_1d_embed(desc.onembed, desc.odist, desc.real_input ? half : n)) return false;
  if (factorize_v2(n).empty()) return true;
  return n <= kPrimeDirectLimit && is_prime_length(n);
}

// The interleaved DirectDFT basis also handles short binary CT leaves.
// Limit the quadratic projection to tiles with room for two padded rows
// under the same live-vector budget as the generator.
bool use_vector_ct_projection(const FlagFFTPlanDesc &desc, const std::string &dtype) {
  if (desc.rank != 1 || desc.n.size() != 1 || dtype != "complex64" || desc.batch <= 0 ||
      autotune_mode_v2() != "off") return false;
  const auto n = desc.n[0];
  if (n < 2 || n > kPrimeDirectLimit || !is_pow2(n) ||
      !valid_1d_embed(desc.inembed, desc.idist, desc.real_output ? n / 2 + 1 : n) ||
      !valid_1d_embed(desc.onembed, desc.odist, desc.real_input ? n / 2 + 1 : n)) return false;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  return caps.value("warp_size", 32) == 1 && !caps.value("supports_packed_u64_io", true) &&
         2 * n * n * 12 * complex_bytes_for(dtype) <= caps.value("max_dynamic_shared_memory", int64_t{0});
}

std::optional<V2CompiledPlan> compile_fused_planes(const FlagFFTPlanDesc &desc, const std::string &dtype,
                                                   const PlaneLayout &layout, bool interleaved = false) {
  if (desc.rank != 3 || !adaptor::supports_ordered_memory()) return std::nullopt;
  const auto length = layout.input.plane_pitch;
  const auto n0 = desc.n[interleaved ? 1 : 0], n1 = desc.n[interleaved ? 0 : 1], n2 = desc.n[2];
  const auto plane = n1 * n2;
  const auto bytes = PlaneSide::checked_product(length, complex_bytes_for(dtype));
  const auto budget = workspace_budget(kFusedFourStepWorkspaceBytes) / Slice4Storage::kSlots;
  if (layout.input.batch_pitch != length || bytes > budget || (!interleaved && !has_single_cta_leaf(n0))) {
    return std::nullopt;
  }
  auto storage = std::make_shared<Slice4Storage>();
  adaptor::Stream init;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  const bool sliced = caps.value("warp_size", int64_t{32}) == 1 &&
      !caps.value("supports_packed_u64_io", true) && dtype == "complex64";
  // Once the volume exceeds aggregate tile storage, reserve space for
  // an exchange tile alongside the plane to limit register pressure.
  const auto smem = caps.value("max_dynamic_shared_memory", int64_t{0});
  if (caps.value("warp_size", 1) > 32 && smem > 0 &&
      bytes / smem > caps.value("multiprocessor_count", int64_t{1}) &&
      plane > smem / (2 * complex_bytes_for(dtype))) return std::nullopt;
  // The contiguous radix-4 wings fill entire FP32 transfer sectors.
  const bool wide_square = n1 == n2 && n2 / 4 * sizeof(float) >= 32;
  const auto node = [&](const char *direction) {
    auto kernel = compile_v2_kernel(
        {{"kind", "fused_tensor"}, {"length", plane}, {"dtype", dtype}, {"direction", direction},
         {"n1", n1}, {"n2", n2}, {"batch_hint", PlaneSide::checked_product(desc.batch, n0)},
         {"tensor_volume_plane", !sliced}, {"tensor_plane_columns", interleaved ? n0 : 0}, {"vector_structured_axis", sliced}},
        desc.device_arch, V2Mode::Slice4);
    auto roots = std::make_shared<ConstantTable>();
    *roots = build_leaf_roots(kernel, plane, direction, dtype, &init);
    if (roots->owns_uncached_buffer()) {
      storage->tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
    }
    const auto max_lines = std::min<int64_t>(max_grid_blocks(), std::numeric_limits<int32_t>::max());
    const auto name = "FusedPlane(" + kernel.describe() + ")";
    Slice4Axis inner{
        [kernel = std::move(kernel), roots, plane](auto stream, auto input, auto, auto output, auto count, auto) {
          launch_leaf(kernel, *roots, stream, input, output, count, plane, plane);
        },
        max_lines, 0, 1, name};
    const AxisPitch columns{n2, n2, n2 * n0, true};
    const AxisEndpoints endpoints = interleaved ? AxisEndpoints{columns, columns}
        : AxisEndpoints{{plane, plane, length, true}, {plane, plane, desc.odist, true}};
    auto outer = compile_slice4_axis(n0, endpoints, FourStepIO::Complex, direction, dtype,
                                     desc, *storage, init, false, false,
                                     interleaved ? PlaneSide::checked_product(plane, desc.batch) : 0, false,
                                     sliced && wide_square && is_pow2(n0), false, false, interleaved);
    Slice4Passes passes(layout, {n0, std::move(inner)}, {plane, std::move(outer)}, bytes, desc.batch, budget);
    passes.stage_in_output = !interleaved && prefers_local_volume(caps) && dtype == "complex64" &&
        layout.output.batch_pitch == length && is_pow2(n0) && n0 <= caps.value("warp_size", 1) &&
        passes.passes[1].second.launches == 1 && passes.passes[1].second.scratch_per_line == 0;
    return std::make_shared<Slice4TwoDimNode>(std::move(passes), std::nullopt, desc.batch, storage, true);
  };
  V2CompiledPlan result;
  result.forward = node("forward");
  result.inverse = node("inverse");
  result.summary = "V2Router(mode=slice4)";
  return result;
}

std::optional<V2CompiledPlan> compile_fused_real_planes(const FlagFFTPlanDesc &desc,
    const std::string &dtype, const json &caps) {
  const auto [n0, n1, n2] = std::array{desc.n[0], desc.n[1], desc.n[2]};
  const auto wave = caps.value("warp_size", int64_t{1});
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  const auto reg = caps.value("register_file_bytes_per_thread", int64_t{0});
  const auto bytes = complex_bytes_for(dtype);
  if (wave <= 32 || !caps.value("supports_wave_gather", false) ||
      !caps.value("supports_fast_trig", false) || !caps.value("supports_tle_smem", false) ||
      n1 > wave || n2 > wave || n1 < wave / 4 || n2 < wave / 4 ||
      n0 < ceil_div(cores, desc.batch) || n0 > wave || 3 * n1 * n2 * bytes > 4 * wave * reg ||
      !adaptor::supports_ordered_memory()) return std::nullopt;
  const auto plane = n1 * n2;
  const auto w2 = n2 / 2 + 1;
  const auto spectrum = n1 * w2;
  const auto input_extent = PlaneSide::checked_product(n0, plane);
  const auto output_extent = PlaneSide::checked_product(n0, spectrum);
  const auto padded_extent = PlaneSide::checked_product(2, output_extent);
  if (desc.idist != input_extent || desc.odist != output_extent) return std::nullopt;
  const auto workspace = PlaneSide::checked_product(output_extent, bytes);
  const auto budget = workspace_budget(kFusedFourStepWorkspaceBytes) / Slice4Storage::kSlots;
  if (workspace > budget) return std::nullopt;

  auto storage = std::make_shared<Slice4Storage>();
  adaptor::Stream init;
  const AxisPitch columns{spectrum, spectrum, output_extent, true};
  auto outer = compile_slice4_axis(n0, {columns, columns}, FourStepIO::Complex,
                                  "forward", dtype, desc, *storage, init, false);
  const auto build = [&](bool padded) {
    auto kernel = compile_v2_kernel(
        {{"kind", "fused_tensor"}, {"length", plane}, {"dtype", dtype}, {"direction", "forward"},
         {"n1", n1}, {"n2", n2}, {"batch_hint", PlaneSide::checked_product(desc.batch, n0)},
         {"tensor_real_forward", true}, {"tensor_padded_real", padded}, {"preflight_launch", true}},
        desc.device_arch, V2Mode::Slice4);
    auto roots = std::make_shared<ConstantTable>(build_leaf_roots(kernel, plane, "forward", dtype, &init));
    if (roots->owns_uncached_buffer()) {
      storage->tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
    }
    const auto limit = std::min<int64_t>(std::numeric_limits<int32_t>::max(), max_grid_blocks());
    if (kernel.blocks_per_transform != 1) {
      throw std::runtime_error("real-plane fusion requires one CTA per plane");
    }
    const auto name = "FusedRealPlane(" + kernel.describe() + ")";
    const auto digest = kernel.launch_fingerprint().dump();
    const auto distance = padded ? 2 * spectrum : plane;
    const auto batch_pitch = padded ? padded_extent : desc.idist;
    const PlaneLayout layout{
        {padded ? 2 * w2 : n2, n0 * distance, batch_pitch, bytes / 2},
        {w2, output_extent, desc.odist, bytes}};
    Slice4Axis inner{
        [kernel = std::move(kernel), roots, distance, spectrum](
            auto stream, auto input, auto, auto output, auto count, auto) {
          launch_leaf(kernel, *roots, stream, input, output, count, distance, spectrum);
        }, limit, 0, 1, name, 0, digest};
    return Slice4Passes(layout, {n0, std::move(inner)}, {spectrum, outer},
                        workspace, desc.batch, budget);
  };
  auto forward = build(false);
  auto inplace = build(true);
  init.sync();
  return V2CompiledPlan{std::make_shared<Slice4TwoDimNode>(
      std::move(forward), std::move(inplace), desc.batch, storage, true), nullptr, "V2Router(mode=slice4)"};
}

V2CompiledPlan compile_hermitian_tensor_planes(const FlagFFTPlanDesc &desc, const std::string &dtype) {
  const auto shape = volume_layout(desc, dtype);
  const auto n2 = desc.n[2];
  const auto columns = n2 / 2 + 1;
  const auto plane = PlaneSide::checked_product(desc.n[0], desc.n[1]);
  const auto cells = PlaneSide::checked_product(plane, columns);
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto bytes = PlaneSide::checked_product(cells, elem_bytes);
  const auto budget = workspace_budget(kVolumeWorkspaceBytes) / Slice4Storage::kSlots;
  auto storage = std::make_shared<Slice4Storage>();
  adaptor::Stream init;
  auto kernel = compile_v2_kernel(
      {{"kind", "fused_tensor"}, {"length", plane}, {"dtype", dtype}, {"direction", "inverse"},
       {"n1", desc.n[0]}, {"n2", desc.n[1]}, {"tensor_plane_columns", columns},
       {"batch_hint", PlaneSide::checked_product(desc.batch, columns)}},
      desc.device_arch, V2Mode::Slice4);
  auto roots = std::make_shared<ConstantTable>();
  *roots = build_leaf_roots(kernel, plane, "inverse", dtype, &init);
  if (roots->owns_uncached_buffer()) {
    storage->tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
  }
  const auto make_passes = [&](const VolumeSide &output) {
    const auto name = "FusedHermitianPlane(" + kernel.describe() + ")";
    Slice4Axis first{
        [kernel, roots, dist = shape.input.batch_pitch, cells](auto stream, auto input, auto,
                                                              auto output, auto count, auto) {
          launch_leaf(kernel, *roots, stream, input, output, count, dist, cells);
        }, std::min<int64_t>(max_grid_blocks(), std::numeric_limits<int32_t>::max()), 0, 1, name};
    const AxisEndpoints endpoints{{plane, columns, cells, false},
                                  volume_inner_axis(output, desc.n[0], desc.n[1])};
    auto last = compile_slice4_axis(n2, endpoints, FourStepIO::RealInverse, "inverse", dtype,
                                    desc, *storage, init, false);
    const PlaneLayout layout{
        {shape.input.row_pitch, shape.input.volume_pitch, shape.input.batch_pitch, elem_bytes},
        {output.row_pitch, output.volume_pitch, output.batch_pitch, elem_bytes / 2}};
    return Slice4Passes(layout, {columns, std::move(first)}, {plane, std::move(last)},
                        bytes, desc.batch, budget);
  };
  std::optional<Slice4Passes> inplace;
  const auto padded = PlaneSide::checked_product(2, cells);
  if (shape.input.batch_pitch == cells &&
      (shape.output.batch_pitch == shape.output.volume_pitch || shape.output.batch_pitch == padded)) {
    inplace.emplace(make_passes({2 * columns, 2 * columns * desc.n[1], padded, padded, elem_bytes / 2}));
  }
  auto node = std::make_shared<Slice4TwoDimNode>(make_passes(shape.output), std::move(inplace),
                                                desc.batch, storage, true);
  init.sync();
  V2CompiledPlan result;
  result.inverse = std::move(node);
  result.summary = "V2Router(mode=slice4)";
  return result;
}

std::optional<V2CompiledPlan> compile_compact_real_planes(const FlagFFTPlanDesc &desc,
                                                          const std::string &dtype, const json &caps) {
  const auto wave = caps.value("warp_size", int64_t{32});
  const bool vector = wave == 1 && !caps.value("supports_packed_u64_io", true);
  if (desc.rank != 3 || dtype != "complex64") return std::nullopt;
  // The inverse writes the two real planes separately. Keep a full
  // wave of contiguous interior bins on each side of the chirp.
  const bool inverse_planes = wave <= 32 && desc.real_output && supports_local_exchange(caps) &&
      !is_pow2(desc.n[1]) && desc.n[2] / 2 >= wave;
  const bool local_pair = (wave > 32 && prefers_local_volume(caps)) || inverse_planes;
  if (!(vector || local_pair) || !adaptor::supports_ordered_memory()) return std::nullopt;
  // Leave the chirp on its natural axis. One CTA can instead combine
  // the outer and real axes, with the middle index selecting a plane.
  const bool across = local_pair && !is_pow2(desc.n[1]) && desc.n[1] > kPrimeDirectLimit &&
      desc.n[1] <= kMaxPower2LeafLength / 2 && factorize_v2(desc.n[1]).empty();
  if (!across && !std::all_of(desc.n.begin(), desc.n.end(), is_pow2)) return std::nullopt;
  const auto n0 = desc.n[across ? 1 : 0], n1 = desc.n[across ? 0 : 1], n2 = desc.n[2];
  if (across && (!is_pow2(n1) || !is_pow2(n2))) return std::nullopt;
  if (n0 < 2 || n1 < 2 || n2 < 2) return std::nullopt;
  const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto plane = PlaneSide::checked_product(n1, n2);
  if (vector && (plane > local / (12 * elem_bytes) || n0 > local / (32 * elem_bytes))) return std::nullopt;
  // Pair independent slices only while a complex plane fits the register
  // budget of a wave. Smaller leading dimensions can fuse the whole volume.
  if (local_pair) {
    const auto regs = caps.value("register_file_bytes_per_thread", int64_t{128});
    const auto threads = caps.value("max_threads_per_block", int64_t{1024});
    const bool one_pass = across ? ceil_power_of_two(2 * n0 - 1) <= local / (2 * elem_bytes)
                                 : has_single_cta_leaf(n0);
    if (n0 <= wave / 4 || !one_pass || std::min(n1, n2) < 4 * 4 ||
        std::max(n1, n2) > 8 * 8 || regs < 16 * elem_bytes ||
        plane > std::min(local, wave * regs) / elem_bytes || plane / 4 > threads) return std::nullopt;
  }
  const auto spectrum = PlaneSide::checked_product(n1, n2 / 2 + 1);
  const auto dense = volume_layout(desc, dtype);
  if (dense.input.batch_pitch != dense.input.volume_pitch ||
      dense.output.batch_pitch != dense.output.volume_pitch ||
      dense.input.slice_pitch != desc.n[1] * (desc.real_output ? n2 / 2 + 1 : n2) ||
      dense.output.slice_pitch != desc.n[1] * (desc.real_output ? n2 : n2 / 2 + 1)) return std::nullopt;
  const auto side = [](const VolumeSide &volume) {
    return PlaneSide{volume.row_pitch, volume.volume_pitch, volume.batch_pitch, volume.element_bytes};
  };
  const PlaneLayout layout{side(dense.input), side(dense.output)};
  const auto inverse = desc.real_output;
  const char *direction = inverse ? "inverse" : "forward";
  const auto bytes = PlaneSide::checked_product(PlaneSide::checked_product(n0, spectrum), elem_bytes);
  const auto budget = workspace_budget(kVolumeWorkspaceBytes) / Slice4Storage::kSlots;
  if (local_pair && (bytes > budget || dense.input.row_pitch != (inverse ? n2 / 2 + 1 : n2) ||
                     dense.output.row_pitch != (inverse ? n2 : n2 / 2 + 1))) return std::nullopt;
  auto storage = std::make_shared<Slice4Storage>();
  adaptor::Stream init;
  auto kernel = compile_v2_kernel(
      {{"kind", "fused_tensor"}, {"length", plane}, {"dtype", dtype}, {"direction", direction},
       {"n0", 1}, {"n1", n1}, {"n2", n2}, {"batch_hint", PlaneSide::checked_product(desc.batch, n0)},
       {"tensor_real_forward", !inverse}, {"tensor_real_inverse", inverse},
       {"tensor_plane_columns", across ? n0 : 0}, {"tight_real_plane", local_pair},
       {"vector_structured_axis", vector}, {"preflight_launch", true}},
      desc.device_arch, V2Mode::Slice4);
  auto roots = std::make_shared<ConstantTable>(build_leaf_roots(kernel, plane, direction, dtype, &init));
  if (roots->owns_uncached_buffer()) {
    storage->tables.emplace_back([roots](auto stream) { roots->release_ordered(stream); });
  }
  const auto max_lines = std::min<int64_t>(max_grid_blocks(), std::numeric_limits<int32_t>::max());
  const auto bins = across ? n2 / 2 + 1 : spectrum;
  const AxisPitch columns{bins, bins, PlaneSide::checked_product(n0, bins), true};
  auto outer = compile_slice4_axis(n0, {columns, columns}, FourStepIO::Complex, direction, dtype,
                                   desc, *storage, init, false, false,
                                   across ? PlaneSide::checked_product(spectrum, desc.batch) : 0, false,
                                   vector && n1 == n2 && n2 / 4 * sizeof(float) >= 32 && spectrum % 4 == 0,
                                   false, false, across);
  if (across && (outer.launches != 1 || kernel.kernel->batch_per_block != 2)) return std::nullopt;
  const auto make_passes = [&](PlaneLayout sides, int64_t distance) {
    Slice4Axis inner{
        [kernel, roots, inverse, distance, spectrum](auto stream, auto input, auto, auto output, auto count, auto) {
          launch_leaf(kernel, *roots, stream, input, output, count,
                      inverse ? spectrum : distance, inverse ? distance : spectrum);
        }, max_lines, 0, 1, "FusedPlane(" + kernel.describe() + ")"};
    if (inverse) return Slice4Passes(sides, {spectrum, outer}, {n0, std::move(inner)}, bytes, desc.batch, budget);
    Slice4Passes passes(sides, {n0, std::move(inner)}, {spectrum, outer}, bytes, desc.batch, budget);
    passes.stage_in_output = local_pair && !across && outer.launches == 1 && !outer.scratch_per_line;
    return passes;
  };
  std::optional<Slice4Passes> inplace;
  if (local_pair) {
    auto padded = layout;
    const auto count = PlaneSide::checked_product(2, PlaneSide::checked_product(n0, spectrum));
    (inverse ? padded.output : padded.input) = PlaneSide{2 * (n2 / 2 + 1), count, count, elem_bytes / 2};
    inplace.emplace(make_passes(padded, 2 * spectrum));
  }
  auto node = std::make_shared<Slice4TwoDimNode>(
      make_passes(layout, plane), std::move(inplace), desc.batch, storage, true);
  // Vector plans already drain the initialization stream on destruction.
  // Keep the extra completion check local to the paired exchange.
  if (local_pair) init.sync();
  V2CompiledPlan result;
  if (inverse) result.inverse = std::move(node);
  else result.forward = std::move(node);
  result.summary = "V2Router(mode=slice4)";
  return result;
}

std::optional<V2CompiledPlan> compile_fused_tensor(const FlagFFTPlanDesc &desc, const std::string &dtype,
                                                  bool planes_only, bool forced) {
  if (desc.rank == 2 && !planes_only && !forced) {
    const auto caps = json::parse(adaptor::device_capabilities_json());
    const auto n0 = desc.n[0], n1 = desc.n[1];
    const auto elem_bytes = complex_bytes_for(dtype);
    const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
    const auto cores = caps.value("multiprocessor_count", int64_t{1});
    const auto replay = std::getenv("FLAGFFT_V2_OPT_GRAPH_REPLAY");
    const auto wave = caps.value("warp_size", int64_t{32});
    const bool vector = wave == 1 && !caps.value("supports_packed_u64_io", true) &&
        n0 <= local / (6 * elem_bytes) / n1;
    // A dense real matrix needs only half as many complex slots. Leave
    // one bank free for permutations and the final Hermitian exchange.
    const auto cols = n1 / 2;
    const auto register_budget = caps.value("register_file_bytes_per_thread", int64_t{0});
    const bool folded = (desc.real_input || desc.real_output) && prefers_local_volume(caps) &&
        desc.batch < cores / 4 && std::min(n0, cols) >= 4 * 4 && std::max(n0, cols) <= 8 * 8 &&
        (wave > 32 || (register_budget >= 16 * elem_bytes &&
         (desc.real_output || n0 * cols <= 4 * wave * register_budget / elem_bytes))) &&
        n0 <= local / (2 * elem_bytes) / cols &&
        n0 * cols / std::min({int64_t{8}, n0 / 4, cols / 4}) <=
            std::min(16 * wave, caps.value("max_threads_per_block", int64_t{1024}));
    if (dtype == "complex64" && (vector || folded) && (!replay || std::string_view(replay) != "1") &&
        is_pow2(n0) && is_pow2(n1) && n0 >= 2 && n1 >= 2 && desc.batch < cores) {
      const auto layout = plane_layout(desc, dtype);
      const auto plane = n0 * n1;
      const auto spectrum = n0 * (n1 / 2 + 1);
      if (!desc.real_input && !desc.real_output &&
          layout.input.row_pitch == n1 && layout.output.row_pitch == n1 &&
          layout.input.batch_pitch == plane && layout.output.batch_pitch == plane) {
        const auto node = [&](const char *direction) {
          auto kernel = compile_v2_kernel(
              {{"kind", "fused_tensor"}, {"length", plane}, {"dtype", dtype}, {"direction", direction},
               {"n0", 1}, {"n1", n0}, {"n2", n1}, {"batch_hint", desc.batch},
               {"vector_structured_axis", true}, {"preflight_launch", true}}, desc.device_arch, V2Mode::Slice4);
          auto roots = build_standalone_leaf_roots(kernel, plane, direction, dtype);
          return std::make_shared<V2LeafNode>(plane, dtype, std::move(kernel), std::move(roots), layout);
        };
        auto forward = node("forward");
        // Square tiles share the same axis geometry in both directions.
        // Keep both axes resident instead of materializing the transpose.
        if (desc.batch == 1 || n0 == n1) {
          return V2CompiledPlan{std::move(forward), node("inverse"), "V2Router(mode=slice4)"};
        }
        auto plan = compile_slice4_2d(desc, dtype, workspace_budget(kFusedFourStepWorkspaceBytes));
        plan.forward = std::move(forward);
        return plan;
      }
      const bool inverse = desc.real_output;
      if ((desc.real_input || desc.real_output) &&
          layout.input.row_pitch == (inverse ? n1 / 2 + 1 : n1) &&
          layout.output.row_pitch == (inverse ? n1 : n1 / 2 + 1) &&
          layout.input.batch_pitch == (inverse ? spectrum : plane) &&
          layout.output.batch_pitch == (inverse ? plane : spectrum)) {
        const char *dir = inverse ? "inverse" : "forward";
        auto kernel = compile_v2_kernel(
            {{"kind", "fused_tensor"}, {"length", plane}, {"dtype", dtype}, {"direction", dir},
             {"n0", 1}, {"n1", n0}, {"n2", n1}, {"batch_hint", desc.batch},
             {"tensor_real_forward", !inverse}, {"tensor_real_inverse", inverse}, {"tight_real_plane", true},
             {"vector_structured_axis", vector}, {"preflight_launch", true}}, desc.device_arch, V2Mode::Slice4);
        auto roots = build_standalone_leaf_roots(kernel, plane, dir, dtype);
        auto plan = compile_slice4_2d(desc, dtype, workspace_budget(kFusedFourStepWorkspaceBytes));
        auto &node = inverse ? plan.inverse : plan.forward;
        node = std::make_shared<V2LeafNode>(plane, dtype, std::move(kernel), std::move(roots),
                                           layout, std::move(node));
        return plan;
      }
    }
  }
  if (desc.rank == 3 && (desc.real_input || desc.real_output) && !planes_only && !forced) {
    const auto *replay = std::getenv("FLAGFFT_V2_OPT_GRAPH_REPLAY");
    if (!replay || std::string_view(replay) != "1") {
      const auto caps = json::parse(adaptor::device_capabilities_json());
      if (auto fused = compile_compact_real_planes(desc, dtype, caps)) return fused;
    }
  }
  if (desc.rank == 3 && !desc.real_input && !desc.real_output && !planes_only && !forced &&
      dtype == "complex64" && desc.inembed == desc.n && desc.onembed == desc.n) {
    const auto caps = json::parse(adaptor::device_capabilities_json());
    const auto wave = caps.value("warp_size", int64_t{32});
    const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
    const auto bytes = complex_bytes_for(dtype);
    const auto regs = caps.value("register_file_bytes_per_thread", int64_t{128});
    const bool interleaved = !is_pow2(desc.n[1]) && desc.n[1] > kPrimeDirectLimit &&
        desc.n[1] <= kMaxPower2LeafLength / 2 && factorize_v2(desc.n[1]).empty();
    const auto rows = desc.n[0], cols = desc.n[2], outer = desc.n[1];
    // Fuse the strided plane only if it removes an entire axis launch.
    // Bound the middle-axis convolution and the live tile independently.
    if (interleaved && wave > 32 && prefers_local_volume(caps) && outer > wave / 4 &&
        ceil_power_of_two(2 * outer - 1) <= local / (2 * bytes) &&
        is_pow2(rows) && is_pow2(cols) && std::min(rows, cols) >= 4 * 4 && std::max(rows, cols) <= 8 * 8 &&
        rows * cols <= std::min(wave * regs, local / 2) / bytes) {
      const auto size = PlaneSide::checked_product(rows * cols, outer);
      if (desc.idist == size && desc.odist == size) {
        const PlaneSide side{cols, size, size, bytes};
        if (auto plan = compile_fused_planes(desc, dtype, {side, side}, interleaved)) return plan;
      }
    }
  }
  auto input_embed = desc.n;
  auto output_embed = desc.n;
  if (desc.real_input) output_embed.back() = desc.n.back() / 2 + 1;
  if (desc.real_output) input_embed.back() = desc.n.back() / 2 + 1;
  const bool real = desc.real_input || desc.real_output;
  const auto *replay = std::getenv("FLAGFFT_V2_OPT_GRAPH_REPLAY");
  if ((real && (desc.rank != 3 || planes_only || desc.n.back() < 2 ||
       (replay && std::string_view(replay) == "1") || forced)) ||
      desc.inembed != input_embed || desc.onembed != output_embed ||
      !std::all_of(desc.n.begin(), desc.n.end(), is_pow2)) return std::nullopt;
  const auto caps = json::parse(adaptor::device_capabilities_json());
  if (!forced && prefer_split_vector_plane(desc, dtype, caps)) return std::nullopt;
  const auto warp = caps.value("warp_size", int64_t{32});
  const bool simt = warp >= 16;
  if (desc.real_output && !wide_register_only_exchange(caps) &&
      !(dtype == "complex64" && prefers_local_volume(caps) && warp > 32)) return std::nullopt;
  if (!simt && (warp != 1 || caps.value("supports_packed_u64_io", true) ||
                dtype != "complex64" || planes_only || real)) {
    return std::nullopt;
  }
  // Match the generator's reserve for live FFT, permutation and I/O tiles.
  const auto bytes = caps.value("max_dynamic_shared_memory", int64_t{0});
  const auto elem_bytes = complex_bytes_for(dtype);
  const auto reg_bytes_per_thread = caps.value("register_file_bytes_per_thread", int64_t{128});
  const auto registers = reg_bytes_per_thread *
                         std::min(16 * warp, caps.value("max_threads_per_block", int64_t{1024}));
  const auto budget = simt ? registers / (2 * elem_bytes) : bytes / (6 * elem_bytes);
  const auto plane_axis = desc.rank - 2;
  const auto first = std::find_if(desc.n.begin(), desc.n.end(), [](auto axis) { return axis > 1; });
  const auto leading = first == desc.n.end() ? int64_t{1} : *first;
  const int bounded_axes = simt ? plane_axis :
      std::min(desc.rank, static_cast<int>(first - desc.n.begin()) + 1);
  int64_t length = 1;
  for (int i = bounded_axes; i < desc.rank; ++i) {
    if (desc.n[i] > budget / length) return std::nullopt;
    length *= desc.n[i];
  }
  const auto plane = length;
  if (simt && desc.rank == 2 && warp >= 2 * std::numeric_limits<uint32_t>::digits &&
      !caps.value("supports_wave_gather", false)) {
    const auto cores = caps.value("multiprocessor_count", int64_t{1});
    const auto axis_lines = desc.n[0] + desc.n[1];
    // Two row grids can occupy the device when the one-CTA planes cannot.
    if (desc.batch < cores / 4 && desc.batch >= ceil_div(cores, axis_lines)) {
      return std::nullopt;
    }
  }
  // Two live planes reserve space for register permutations lowered to
  // local storage. Only trade grid width for a launch on a sparse batch.
  const auto *tensor_option = std::getenv("FLAGFFT_V2_OPT_FUSED_TENSOR");
  const bool sparse_local_plane = tensor_option && std::string_view(tensor_option) == "local" &&
      desc.rank == 2 && elem_bytes == sizeof(uint64_t) &&
      prefers_local_axis(caps) && plane <= bytes / (2 * elem_bytes) &&
      desc.batch < caps.value("multiprocessor_count", int64_t{1}) / 4;
  if (simt && desc.rank == 2 && !sparse_local_plane &&
      !allows_simt_plane_fusion(plane, elem_bytes, warp, reg_bytes_per_thread,
                                caps.value("supports_wave_gather", false),
                                caps.value("supports_tle_smem", false))) {
    return std::nullopt;
  }
  if (simt && desc.rank == 3 && !real && !forced && !planes_only &&
      warp > 32 && caps.value("supports_wave_gather", false) &&
      caps.value("supports_tle_smem", false) && !caps.value("supports_fast_trig", false) &&
      prefer_independent_volume_axes(plane * elem_bytes, desc.n[0], desc.batch, bytes,
                                  caps.value("multiprocessor_count", int64_t{1}))) {
    return std::nullopt;
  }
  if (simt && desc.rank == 3) length = PlaneSide::checked_product(length, desc.n[0]);
  if (!simt) {
    const auto partitions = std::min<int64_t>(32, leading);
    if (desc.batch > max_grid_blocks() / partitions ||
        length > (budget / 2) / (leading / partitions)) return std::nullopt;
    length = PlaneSide::checked_product(length, leading);
  }
  if (desc.real_input && dtype == "complex64" && length > budget && autotune_mode_v2() == "off") {
    if (auto planes = compile_fused_real_planes(desc, dtype, caps)) return planes;
  }
  if (desc.real_output && dtype == "complex128") {
    const auto cores = caps.value("multiprocessor_count", int64_t{1});
    const auto exterior = PlaneSide::checked_product(desc.n[0], desc.n[1]);
    const auto columns = desc.n[2] / 2 + 1;
    const bool plane_fits = exterior <= warp * reg_bytes_per_thread / elem_bytes;
    const bool populated = desc.batch >= ceil_div(std::max(int64_t{1}, cores / 4), columns);
    if (autotune_mode_v2() == "off" && length <= budget && plane_fits && populated) {
      return compile_hermitian_tensor_planes(desc, dtype);
    }
    return std::nullopt;
  }
  if (real && length > budget) return std::nullopt;
  const auto in_length = length / desc.n.back() * input_embed.back();
  const auto out_length = length / desc.n.back() * output_embed.back();
  if (desc.idist < in_length || desc.odist < out_length) {
    throw std::invalid_argument("tensor batch pitch overlaps transforms");
  }
  const PlaneLayout layout {{in_length, in_length, desc.idist, desc.real_input ? elem_bytes / 2 : elem_bytes},
                            {out_length, out_length, desc.odist, desc.real_output ? elem_bytes / 2 : elem_bytes}};
  layout.input.span_bytes(desc.batch);
  layout.output.span_bytes(desc.batch);
  const auto dispatch_bound = 64 * warp * caps.value("multiprocessor_count", int64_t{1});
  const bool probe_replay = !desc.real_output && !static_axis_submission(caps, forced, replay) &&
      (!replay || std::string_view(replay) == "1") &&
      (forced || desc.batch <= dispatch_bound / length) && adaptor::supports_graph_replay() &&
      adaptor::CudaGraph::can_probe_ordered_replay();
  if (forced && !probe_replay) return std::nullopt;
  if (simt) {
    const auto outer = length / plane;
    // A wide leading-axis DFT would reread a large volume in each CTA.
    if (planes_only || outer > max_grid_blocks() ||
        prefer_split_simt_volume(length, outer, budget, warp)) {
      if (forced || desc.real_output) return std::nullopt;
      return compile_fused_planes(desc, dtype, layout);
    }
  }
  const auto cores = caps.value("multiprocessor_count", int64_t{1});
  // Small volumes that fit in the local budget need a full plane grid to
  // amortize the extra launch and global exchange of the split path.
  if (!simt && desc.rank == 3 && !desc.real_input && plane * 12 * elem_bytes <= bytes &&
      (length > budget || desc.batch >= ceil_div(cores, leading)) &&
      desc.batch <= 64 * cores / leading) {
    if (auto planes = compile_fused_planes(desc, dtype, layout)) return planes;
  }
  const auto compile = [&](const char *direction) {
    auto spec = json{{"kind", "fused_tensor"}, {"length", length}, {"dtype", dtype}, {"direction", direction},
        {"n0", desc.rank == 3 ? desc.n[0] : 0}, {"n1", desc.n[desc.rank - 2]},
        {"n2", desc.n[desc.rank - 1]}, {"batch_hint", desc.batch},
        {"tensor_real_forward", desc.real_input}};
    if (desc.real_output) spec["tensor_real_inverse"] = true;
    return compile_v2_kernel(spec, desc.device_arch, V2Mode::Slice4);
  };
  const auto make_node = [&](V2CompiledKernel kernel, const char *direction, std::shared_ptr<CompiledRawNode> placed) {
    auto roots = build_standalone_leaf_roots(kernel, length, direction, dtype);
    auto node = std::make_shared<V2LeafNode>(length, dtype, std::move(kernel), std::move(roots),
                                            layout, std::move(placed));
    if (probe_replay && !node->select_tensor_replay(desc.batch, workspace_budget(), forced, caps) && forced) {
      return std::shared_ptr<V2LeafNode>{};
    }
    return node;
  };
  if (desc.real_output) {
    auto inverse = compile("inverse");
    auto placement = compile_slice4_3d(desc, dtype, workspace_budget(kVolumeWorkspaceBytes));
    placement.inverse = make_node(std::move(inverse), "inverse", std::move(placement.inverse));
    return placement;
  }
  auto forward = compile("forward");
  if (desc.real_input) {
    auto placement = compile_slice4_3d(desc, dtype, workspace_budget(kVolumeWorkspaceBytes));
    placement.forward = make_node(std::move(forward), "forward", std::move(placement.forward));
    return placement;
  }
  auto inverse = compile("inverse");
  V2CompiledPlan aliased;
  if (forward.blocks_per_transform > 1 || inverse.blocks_per_transform > 1) {
    if (forced) return std::nullopt;
    aliased = desc.rank == 2
        ? compile_slice4_2d(desc, dtype, workspace_budget(kFusedFourStepWorkspaceBytes))
        : compile_slice4_3d(desc, dtype, workspace_budget(kVolumeWorkspaceBytes));
  }
  V2CompiledPlan result;
  result.forward = make_node(std::move(forward), "forward", std::move(aliased.forward));
  result.inverse = make_node(std::move(inverse), "inverse", std::move(aliased.inverse));
  if (!result.forward || !result.inverse) return std::nullopt;
  result.summary = "V2Router(mode=slice4)";
  return result;
}

static std::optional<V2CompiledPlan> compile_v2_plan(const FlagFFTPlanDesc &desc, V2Mode mode) {
  if (mode == V2Mode::Off) {
    return std::nullopt;
  }
  autotune_mode_v2();
  if (const char *force = std::getenv("FLAGFFT_V2_FORCE_GRAPH")) {
    const std::string_view setting(force);
    if (setting != "0" && setting != "1") {
      throw PlanRejected("FLAGFFT_V2_FORCE_GRAPH must be 0 or 1");
    }
    if (setting == "1" && !adaptor::supports_graph_replay()) {
      throw PlanRejected("FLAGFFT_V2_FORCE_GRAPH requires adaptor graph replay support");
    }
  }
  if (desc.istride != 1 || desc.ostride != 1) {
    return std::nullopt;
  }
  if (mode == V2Mode::Auto || mode == V2Mode::Slice1) {
    if (!is_slice1_eligible(desc)) {
      return std::nullopt;
    }
  }

  const std::string dtype =
      desc.precision == FlagFFTPrecision::Float64 ? "complex128" : "complex64";
  const bool real_fwd = desc.type == FLAGFFT_R2C || desc.type == FLAGFFT_D2Z;
  const bool real_inv = desc.type == FLAGFFT_C2R || desc.type == FLAGFFT_Z2D;

  V2CompiledPlan out;
  out.summary = "V2Router(mode=" + v2_mode_name(mode) + ")";
  if (mode == V2Mode::Slice4) {
    const char *force_graph = std::getenv("FLAGFFT_V2_FORCE_GRAPH");
    const bool forced = force_graph && std::string_view(force_graph) == "1";
    if (desc.rank == 2 || desc.rank == 3) {
      const char *tensor = std::getenv("FLAGFFT_V2_OPT_FUSED_TENSOR");
      const std::string_view tensor_setting = tensor ? tensor : "1";
      if (tensor_setting != "0" && tensor_setting != "1" && tensor_setting != "plane" && tensor_setting != "local") {
        throw PlanRejected("FLAGFFT_V2_OPT_FUSED_TENSOR must be 0, 1, plane or local");
      }
      const char *replay = std::getenv("FLAGFFT_V2_OPT_GRAPH_REPLAY");
      if (replay && std::string_view(replay) != "0" && std::string_view(replay) != "1") {
        throw PlanRejected("FLAGFFT_V2_OPT_GRAPH_REPLAY must be 0 or 1");
      }
      if (tensor_setting != "0") {
        try {
          if (auto fused = compile_fused_tensor(desc, dtype, tensor_setting == "plane", forced)) return fused;
        } catch (const std::runtime_error &error) {
          std::fprintf(stderr, "[flagfft-v2] fused tensor preparation failed: %s\n", error.what());
        }
      }
    }
    const auto budget = workspace_budget(kFusedFourStepWorkspaceBytes);
    if (desc.rank == 2) return compile_slice4_2d(desc, dtype, budget);
    if (desc.rank == 3) return compile_slice4_3d(desc, dtype, workspace_budget(kVolumeWorkspaceBytes));
    if (desc.rank != 1) return std::nullopt;
    auto inherited = compile_v2_plan(desc, V2Mode::Slice3);
    if (inherited) inherited->summary = out.summary;
    return inherited;
  }
  if (mode == V2Mode::Slice3) {
    const int64_t budget = workspace_budget(kFusedFourStepWorkspaceBytes);
    const auto n = desc.n[0];
    const bool packed_grid = n >= kPrimeDirectLimit / 4 && desc.batch >= kPrimeDirectLimit / 4;
    if (desc.rank == 1 && dtype == "complex64" && (n > kPrimeDirectLimit / 2 || packed_grid) &&
        n <= kMaxPower2LeafLength) {
      const auto caps = json::parse(adaptor::device_capabilities_json());
      if (supports_vector_matrix_fourstep(dtype, caps) && adaptor::supports_ordered_memory()) {
        const auto io = real_fwd ? FourStepIO::RealForward :
                        real_inv ? FourStepIO::RealInverse : FourStepIO::Complex;
        // Keep short composite transforms resident. A wider real projection
        // avoids the packed re-combination pass. For binary lengths it only
        // pays off when there are enough rows to distribute over the grid.
        const auto resident = caps.value("max_dynamic_shared_memory", int64_t{0}) /
                              (96 * complex_bytes_for(dtype));
        const bool binary_batch = is_pow2(n) && desc.batch > 1 && n > resident && n <= 2 * resident;
        const bool projection = is_prime_length(n) || binary_batch ||
                                (!is_pow2(n) && n > resident && (real_fwd || real_inv)) ||
                                (n <= kPrimeDirectLimit || (!is_pow2(n) && n > resident && desc.batch > 1));
        const auto build = [&](const char *direction) -> std::shared_ptr<CompiledRawNode> {
          if (projection && n <= kMaxPower2LeafLength / 4 &&
              desc.idist == (real_inv ? n / 2 + 1 : n) &&
              desc.odist == (real_fwd ? n / 2 + 1 : n)) {
            if (auto plan = try_dense_projection(desc, io, direction, dtype)) return plan;
          }
          // A matrix product spans a complete digit. A composite can fit
          // even when its prime divisors have no matching register codelet.
          if (!is_pow2(n) && n > resident && !is_prime_length(n))
            return try_dense_matrix_fourstep(desc, io, direction, dtype, caps, true);
          return {};
        };
        if (!real_inv) out.forward = build("forward");
        if (!real_fwd) out.inverse = build("inverse");
        if ((real_inv || out.forward) && (real_fwd || out.inverse)) return out;
        out.forward.reset();
        out.inverse.reset();
      }
    }
    if (is_slice3_prime_eligible(desc) || use_vector_ct_projection(desc, dtype)) {
      const auto length = desc.n[0];
      if (!real_fwd && !real_inv && length > kPrimeDirectLimit &&
          2 * length - 1 <= kMaxPower2LeafLength &&
          json::parse(adaptor::device_capabilities_json()).value("warp_size", int64_t{32}) == 1) {
        // Keep the chirp and spectrum edges contiguous on vector blocks.
        out.forward = compile_v2_1d_complex(length, "forward", dtype, desc.device_arch, desc.batch, mode);
        out.inverse = compile_v2_1d_complex(length, "inverse", dtype, desc.device_arch, desc.batch, mode);
        return out;
      }
      const FourStepIO io = real_fwd ? FourStepIO::RealForward :
                            real_inv ? FourStepIO::RealInverse : FourStepIO::Complex;
      const auto build = [&](const char *direction) -> std::shared_ptr<CompiledRawNode> {
        try {
          return compile_prime(desc, io, direction, dtype, budget);
        } catch (const PrimeCapacityError &) {
          if (!adaptor::supports_ordered_memory()) throw;
          return compile_staged_prime(desc, io, direction, dtype, mode);
        }
      };
      if (!real_inv) out.forward = build("forward");
      if (!real_fwd) out.inverse = build("inverse");
      return out;
    }
    auto inherited = compile_v2_plan(desc, V2Mode::Slice2);
    if (inherited) inherited->summary = out.summary;
    return inherited;
  }
  if (mode == V2Mode::Slice2 && !is_slice1_eligible(desc)) {
    if (desc.rank != 1) return std::nullopt;
    const int64_t n = desc.n[0];
    if (real_fwd || real_inv) {
      auto &node = real_inv ? out.inverse : out.forward;
      const auto caps = json::parse(adaptor::device_capabilities_json());
      const auto capacity = caps.value("max_dynamic_shared_memory", int64_t{0}) / complex_bytes_for(dtype);
      const bool compact_forward = real_fwd && desc.batch == 1 && !is_pow2(n) &&
          n > capacity && n <= 2 * capacity && !factorize_v2(n).empty();
      if (real_inv || n % 2 != 0 || compact_forward) {
        node = try_dense_matrix_fourstep(desc, real_inv ? FourStepIO::RealInverse : FourStepIO::RealForward,
                                         real_inv ? "inverse" : "forward", dtype, caps);
        if (node) return out;
      }
      if (n > kMaxPower2LeafLength) {
        node = compile_large_real_fourstep(desc, real_inv, dtype);
        if (!node) return std::nullopt;
      } else {
        const auto half = n / 2 + 1;
        if (!valid_1d_embed(desc.inembed, desc.idist, real_fwd ? n : half) ||
            !valid_1d_embed(desc.onembed, desc.odist, real_inv ? n : half)) return std::nullopt;
        const auto caps = json::parse(adaptor::device_capabilities_json());
        const auto bytes = complex_bytes_for(dtype);
        const bool even = n > 1 && n % 2 == 0;
        const bool packed = even && (has_single_cta_leaf(n / 2) ||
            compact_mixed_axis(n / 2, bytes, caps).pack);
        if (packed && supports_small_packed_real(n, dtype, real_inv, desc.batch)) {
          node = compile_packed_real(n, real_inv, dtype, desc.device_arch, desc.batch);
        } else {
          // A smooth row may exceed the resident digit bank even though
          // both sub-axes fit. Fuse the real boundary into the two passes
          // before resorting to a separate global pass per radix.
          if (even && !packed && caps.value("warp_size", int64_t{1}) > 1 &&
              !factorize_v2(n).empty() && n <= workspace_budget(kFusedFourStepWorkspaceBytes) / bytes) {
            const auto split = fused_fourstep_split(n, bytes, desc.batch);
            if (split.row && !split.split_column) {
              try {
                node = compile_fused_four_step(split, real_inv ? "inverse" : "forward", dtype,
                    desc.device_arch, desc.batch, real_inv ? FourStepIO::RealInverse : FourStepIO::RealForward);
              } catch (const std::runtime_error &error) {
                if (trace_planning()) plan_event("mixed real FourStep unavailable: %s", error.what());
              }
            }
          }
          if (!node) node = compile_v2_1d_real(n, real_inv, dtype, desc.device_arch, desc.batch, mode);
        }
        if (auto fused = try_real_frequency_dft(desc, real_inv, dtype, node)) node = std::move(fused);
        auto matrix = try_matrix_dft(n, real_inv ? "inverse" : "forward", dtype, desc.device_arch,
                                     desc.batch, real_inv ? FourStepIO::RealInverse : FourStepIO::RealForward, node);
        if (matrix) node = std::move(matrix);
      }
    } else {
      const auto elem_bytes = complex_bytes_for(dtype);
      auto split = fused_fourstep_split(n, elem_bytes, desc.batch);
      if (n > workspace_budget(kFusedFourStepWorkspaceBytes) / elem_bytes) return std::nullopt;
      const auto caps = json::parse(adaptor::device_capabilities_json());
      // Preserve parallel work across both short sub-axes when a single
      // indexed CTA per transform would leave most compute units idle.
      const bool sparse_grid = wide_register_only_exchange(caps) && split.row && !split.split_column &&
          desc.batch < ceil_div(caps.value("multiprocessor_count", int64_t{1}), 2);
      if (!sparse_grid && compact_mixed_axis(n, elem_bytes, caps).pack) {
        out.forward = compile_v2_1d_complex(n, "forward", dtype, desc.device_arch, desc.batch, mode, true);
        out.inverse = compile_v2_1d_complex(n, "inverse", dtype, desc.device_arch, desc.batch, mode, true);
        return out;
      }
      const bool packed_mixed = elem_bytes == sizeof(uint64_t) && caps.value("supports_packed_u64_io", false) &&
          wide_register_only_exchange(caps);
      // Keep one-word packed traffic on the existing wide FP32 path.
      auto segmented = split.row == 0 && !packed_mixed
          ? segmented_fourstep_split(n, elem_bytes, desc.batch, caps) : FourStepSplit{};
      const auto try_mixed = [&](FourStepSplit candidate, const char *layout) {
        try {
          out.forward = compile_fused_four_step(candidate, "forward", dtype, desc.device_arch,
                                               desc.batch, FourStepIO::Complex);
          out.inverse = compile_fused_four_step(candidate, "inverse", dtype, desc.device_arch,
                                               desc.batch, FourStepIO::Complex);
          return true;
        } catch (const std::runtime_error &error) {
          out.forward.reset();
          if (trace_planning()) plan_event("%s FourStep unavailable: %s", layout, error.what());
          return false;
        }
      };
      if (autotune_mode_v2() == "off") {
        const auto tiled = table_fourstep_split(n, elem_bytes, split, caps);
        if (tiled.row && try_mixed(tiled, "local exchange columns")) return out;
      }
      if (split.row == 0 && packed_mixed) split = wide_mixed_fourstep_split(n, elem_bytes, desc.batch);
      const auto wave = caps.value("warp_size", int64_t{32});
      const auto registers = caps.value("register_file_bytes_per_thread", int64_t{128});
      const bool sparse_binary = is_pow2(n) && desc.batch == 1 && elem_bytes > int64_t{sizeof(uint64_t)} &&
          std::min(split.row, split.col) * elem_bytes >= wave * registers / 2;
      // A single-word mixed register axis already coalesces the edges
      // when its column fits in one CTA. Seek the resident exchange when
      // that schedule would otherwise materialize global stages.
      const bool mixed_candidate = !is_pow2(n) && (!packed_mixed || split.split_column);
      const auto units = caps.value("multiprocessor_count", int64_t{1});
      if (packed_mixed && !is_pow2(n) && desc.batch == 1 && n >= 16 * wave * units) {
        const auto resident = resident_fourstep_split(n, elem_bytes, desc.batch, caps, 2,
                                                      ResidentFourStepPolicy::SparseStores);
        // Prefer half-sector or wider stores when the row can stay small
        // enough to supply many independent tiles on a single transform.
        if (resident.row && resident.row <= 16 * wave &&
            try_mixed(resident, "sparse sector stores")) return out;
      }
      if (mixed_candidate || sparse_binary) {
        // Keep double-precision mixed complex tiles only when both
        // strided edges can group a 64-byte sector of adjacent values.
        const auto sector_pack = mixed_candidate && elem_bytes > int64_t{sizeof(uint64_t)}
            ? 64 / elem_bytes : 1;
        const auto resident = resident_fourstep_split(n, elem_bytes, desc.batch, caps, sector_pack);
        if (resident.row && try_mixed(resident, "resident Stockham")) return out;
      }
      const auto widest = std::max(register_ct_split(split.row).second, register_ct_split(split.col).second);
      const bool large_packed_codelet = packed_mixed && widest * elem_bytes > registers;
      // A short segmented row already supplies enough independent work in
      // a sparse grid. A denser two-pass tile can remove that parallelism.
      const bool short_segmented_row = desc.batch == 1 && segmented.row &&
          segmented.row <= 4 * wave;
      if (!is_pow2(n) && (mixed_candidate || large_packed_codelet)) {
        auto policy = desc.batch > 1 && elem_bytes > int64_t{sizeof(uint64_t)}
            ? ResidentFourStepPolicy::BatchedComplex : ResidentFourStepPolicy::Balanced;
        if (short_segmented_row) policy = ResidentFourStepPolicy::SparseRows;
        const auto resident = resident_fourstep_split(n, elem_bytes, desc.batch, caps, 1, policy);
        if (resident.row && try_mixed(resident, "coalesced resident Stockham")) return out;
      }

      if (split.row == 0 && elem_bytes > int64_t{sizeof(uint64_t)} &&
          wide_register_only_exchange(caps) &&
          desc.batch >= ceil_div(caps.value("multiprocessor_count", int64_t{1}), 2)) {
        const auto mixed = wide_mixed_fourstep_split(n, elem_bytes, desc.batch);
        const auto [a, b] = register_ct_split(mixed.row);
        const auto wave_register_bytes = caps.value("warp_size", int64_t{32}) *
            caps.value("register_file_bytes_per_thread", int64_t{128});
        // Reserve space for the row's live codelet values and its strided edge.
        const bool row_fits = a && ceil_power_of_two(a) * ceil_power_of_two(b) <=
                                  wave_register_bytes / (2 * elem_bytes);
        // When a resident row already fits, exchange only the column
        // schedule. A different row factor also changes the strided work.
        if (row_fits && mixed.split_column) {
          if (segmented.row == mixed.row) {
            if (try_mixed(segmented, "segmented")) return out;
            segmented = {};
          }
          if (try_mixed(mixed, "resident row")) return out;
        }
      }
      if (segmented.row && try_mixed(segmented, "segmented")) return out;
      if (auto forward = try_dense_matrix_fourstep(desc, FourStepIO::Complex, "forward", dtype, caps)) {
        if (auto inverse = try_dense_matrix_fourstep(desc, FourStepIO::Complex, "inverse", dtype, caps)) {
          out.forward = std::move(forward);
          out.inverse = std::move(inverse);
          return out;
        }
      }
      if (const auto resident = vector_resident_fourstep_split(n, dtype, caps); resident.row &&
          desc.idist == n && desc.odist == n) {
        try {
          auto forward = compile_fused_four_step(resident, "forward", dtype, desc.device_arch,
              desc.batch, FourStepIO::Complex, false, nullptr, nullptr, false, true, false, false, desc.batch == 1);
          auto inverse = compile_fused_four_step(resident, "inverse", dtype, desc.device_arch,
              desc.batch, FourStepIO::Complex, false, nullptr, nullptr, false, true, false, false, desc.batch == 1);
          if (desc.batch == 1) {
            forward->enable_single_submission();
            inverse->enable_single_submission();
          }
          out.forward = std::move(forward);
          out.inverse = std::move(inverse);
          return out;
        } catch (const std::bad_alloc &) {
          throw;
        } catch (const std::exception &error) {
          if (trace_planning()) plan_event("resident binary FourStep unavailable: %s", error.what());
        }
      }
      // A dense row can combine one or two binary vector axes with
      // an even matrix suffix, including nonbinary transform lengths.
      const auto local = caps.value("max_dynamic_shared_memory", int64_t{0});
      const bool vector_axes = dtype == "complex64" && caps.value("warp_size", 32) == 1 &&
          !caps.value("supports_packed_u64_io", true) && n > local / (2 * elem_bytes);
      if (vector_axes && desc.idist == n && desc.odist == n) {
        if (is_pow2(n) && desc.batch == 1 && n > 4 * local / elem_bytes) {
          if (auto forward = try_mixed_dif_chain(n, "forward", dtype, desc.device_arch, desc.batch, caps)) {
            if (auto inverse = try_mixed_dif_chain(n, "inverse", dtype, desc.device_arch, desc.batch, caps)) {
              forward->enable_single_submission();
              inverse->enable_single_submission();
              out.forward = std::move(forward);
              out.inverse = std::move(inverse);
              return out;
            }
          }
        }
        if (auto forward = try_vector_matrix_axes(n, "forward", dtype, desc.device_arch,
                                                 desc.batch, caps, true)) {
          if (auto inverse = try_vector_matrix_axes(n, "inverse", dtype, desc.device_arch,
                                                   desc.batch, caps, true)) {
            if (desc.batch == 1) {
              forward->enable_single_submission();
              inverse->enable_single_submission();
            }
            out.forward = std::move(forward);
            out.inverse = std::move(inverse);
            return out;
          }
        }
      }
      if (vector_axes && is_pow2(n)) {
        // Once the transform spans several local tiles, widen the radix
        // while reserving a complete vector transfer tile for each digit.
        constexpr int64_t axis_lanes = 32;
        const auto resident_radix = std::max(int64_t{1}, local / (6 * elem_bytes * axis_lanes));
        const auto dense = desc.batch >= ceil_div(caps.value("multiprocessor_count", int64_t{1}), 2);
        const auto axis_bits = dense && n > 4 * local / elem_bytes
            ? std::clamp(int(std::bit_width(static_cast<uint64_t>(resident_radix))) - 1, 5, 7) : 5;
        auto forward = axis_bits > 5
            ? try_vector_power_axes(n, "forward", dtype, desc.device_arch, axis_bits) : nullptr;
        if (!forward) forward = try_vector_power_axes(n, "forward", dtype, desc.device_arch);
        if (forward) {
          if (auto inverse = try_vector_power_axes(n, "inverse", dtype, desc.device_arch)) {
            out.forward = std::move(forward);
            out.inverse = std::move(inverse);
            return out;
          }
        }
      }
      if (desc.idist == n && desc.odist == n) {
        if (auto forward = try_mixed_dif_chain(n, "forward", dtype, desc.device_arch, desc.batch, caps)) {
          if (auto inverse = try_mixed_dif_chain(n, "inverse", dtype, desc.device_arch, desc.batch, caps)) {
            if (desc.batch == 1) {
              forward->enable_single_submission();
              inverse->enable_single_submission();
            }
            out.forward = std::move(forward);
            out.inverse = std::move(inverse);
            return out;
          }
        }
        if (auto forward = try_matrix_dif_chain(n, "forward", dtype, desc.device_arch, desc.batch, caps)) {
          if (auto inverse = try_matrix_dif_chain(n, "inverse", dtype, desc.device_arch, desc.batch, caps)) {
            out.forward = std::move(forward);
            out.inverse = std::move(inverse);
            return out;
          }
        }
      }
      if (auto forward = try_vector_dif(n, "forward", dtype, desc.device_arch, mode,
                                        nullptr, false, 0, false, false, desc.batch, false, true)) {
        if (auto inverse = try_vector_dif(n, "inverse", dtype, desc.device_arch, mode,
                                          nullptr, false, 0, false, false, desc.batch, false, true)) {
          out.forward = std::move(forward);
          out.inverse = std::move(inverse);
          return out;
        }
      }
      const auto shared = probe_fourstep_split(n, elem_bytes, desc.batch, split, caps);
      if (shared.row) {
        try {
          out.forward = compile_fused_four_step(shared, "forward", dtype, desc.device_arch,
                                               desc.batch, FourStepIO::Complex, false, nullptr, nullptr, true);
          out.inverse = compile_fused_four_step(shared, "inverse", dtype, desc.device_arch,
                                               desc.batch, FourStepIO::Complex, false, nullptr, nullptr, true);
          return out;
        } catch (const std::runtime_error &error) {
          out.forward.reset();
          if (trace_planning()) plan_event("fourstep.smem_probe_rejected %s", error.what());
        }
      }
      if (split.row != 0) {
        try {
          out.forward = compile_fused_four_step(split, "forward", dtype, desc.device_arch, desc.batch);
          out.inverse = compile_fused_four_step(split, "inverse", dtype, desc.device_arch, desc.batch);
          return out;
        } catch (const std::runtime_error &error) {
          out.forward.reset();
          std::fprintf(stderr, "[flagfft-v2] fused complex axis unavailable: %s\n", error.what());
        }
      } else if (factorize_v2(n).empty()) {
        return std::nullopt;
      }
      // A plan is shared by both directions. If either axis cannot be
      // compiled, discard the partial pair before trying the next algorithm.
      if (n > kMaxPower2LeafLength) {
        out.forward = try_staged_four_step(n, "forward", dtype, desc.device_arch, desc.batch, mode, false);
        if (out.forward) {
          out.inverse = try_staged_four_step(n, "inverse", dtype, desc.device_arch, desc.batch, mode, false);
          if (out.inverse) return out;
          out.forward.reset();
        }
      }
      const bool preflight = n > kMaxPower2LeafLength;
      out.forward = compile_stockham_1d(n, "forward", dtype, desc.device_arch, mode, preflight);
      out.inverse = compile_stockham_1d(n, "inverse", dtype, desc.device_arch, mode, preflight);
    }
    return out;
  }
  if (desc.rank == 1) {
    const int64_t n = desc.n[0];
    if (real_fwd) {
      out.forward = compile_v2_1d_real(n, false, dtype, desc.device_arch, desc.batch, mode);
    } else if (real_inv) {
      out.inverse = compile_v2_1d_real(n, true, dtype, desc.device_arch, desc.batch, mode);
    } else {
      out.forward = compile_v2_1d_complex(n, "forward", dtype, desc.device_arch, desc.batch, mode, true);
      out.inverse = compile_v2_1d_complex(n, "inverse", dtype, desc.device_arch, desc.batch, mode, true);
    }
    return out;
  }

  if (desc.rank == 2) {
    const int64_t n0 = desc.n[0];
    const int64_t n1 = desc.n[1];
    const int64_t n1_spec = (real_fwd || real_inv) ? (n1 / 2 + 1) : n1;
    auto build_2d = [&](const std::string &dir) -> std::shared_ptr<CompiledRawNode> {
      auto row = (real_fwd || real_inv)
                     ? compile_v2_1d_real(n1, real_inv, dtype, desc.device_arch, desc.batch * n0,
                                          mode)
                     : compile_v2_1d_complex(n1, dir, dtype, desc.device_arch, desc.batch * n0,
                                             mode);
      auto col = compile_v2_1d_complex(n0, dir, dtype, desc.device_arch, desc.batch * n1_spec, mode);
      auto t_rc = compile_v2_kernel({{"kind", "transpose2d"},
                                     {"length", n0 * n1_spec},
                                     {"direction", dir},
                                     {"dtype", dtype},
                                     {"n1", n0},
                                     {"n2", n1_spec},
                                     {"batch_hint", desc.batch}},
                                    desc.device_arch, mode);
      auto t_cr = compile_v2_kernel({{"kind", "transpose2d"},
                                     {"length", n0 * n1_spec},
                                     {"direction", dir},
                                     {"dtype", dtype},
                                     {"n1", n1_spec},
                                     {"n2", n0},
                                     {"batch_hint", desc.batch}},
                                    desc.device_arch, mode);
      return std::make_shared<V2TwoDimNode>(n0, n1, real_fwd, real_inv, dtype, std::move(row),
                                            std::move(col), std::move(t_rc), std::move(t_cr));
    };
    if (real_fwd) {
      out.forward = build_2d("forward");
    } else if (real_inv) {
      out.inverse = build_2d("inverse");
    } else {
      out.forward = build_2d("forward");
      out.inverse = build_2d("inverse");
    }
    return out;
  }

  if (desc.rank == 3) {
    const int64_t n0 = desc.n[0];
    const int64_t n1 = desc.n[1];
    const int64_t n2 = desc.n[2];
    const int64_t n2_spec = (real_fwd || real_inv) ? (n2 / 2 + 1) : n2;
    auto build_3d = [&](const std::string &dir) -> std::shared_ptr<CompiledRawNode> {
      auto p2 = (real_fwd || real_inv)
                    ? compile_v2_1d_real(n2, real_inv, dtype, desc.device_arch,
                                         desc.batch * n0 * n1, mode)
                    : compile_v2_1d_complex(n2, dir, dtype, desc.device_arch,
                                            desc.batch * n0 * n1, mode);
      auto p1 = compile_v2_1d_complex(n1, dir, dtype, desc.device_arch,
                                      desc.batch * n0 * n2_spec, mode);
      auto p0 = compile_v2_1d_complex(n0, dir, dtype, desc.device_arch,
                                      desc.batch * n1 * n2_spec, mode);
      auto rot_a = compile_v2_kernel({{"kind", "transpose3d"},
                                      {"length", n0 * n1 * n2_spec},
                                      {"direction", dir},
                                      {"dtype", dtype},
                                      {"n0", n0},
                                      {"n1", n1},
                                      {"n2", n2_spec},
                                      {"perm", "201"},
                                      {"batch_hint", desc.batch}},
                                     desc.device_arch, mode);
      auto rot_b = compile_v2_kernel({{"kind", "transpose3d"},
                                      {"length", n0 * n1 * n2_spec},
                                      {"direction", dir},
                                      {"dtype", dtype},
                                      {"n0", n2_spec},
                                      {"n1", n0},
                                      {"n2", n1},
                                      {"perm", "201"},
                                      {"batch_hint", desc.batch}},
                                     desc.device_arch, mode);
      auto rot_c = compile_v2_kernel({{"kind", "transpose3d"},
                                      {"length", n0 * n1 * n2_spec},
                                      {"direction", dir},
                                      {"dtype", dtype},
                                      {"n0", n1},
                                      {"n1", n2_spec},
                                      {"n2", n0},
                                      {"perm", "201"},
                                      {"batch_hint", desc.batch}},
                                     desc.device_arch, mode);
      return std::make_shared<V2ThreeDimNode>(n0, n1, n2, real_fwd, real_inv, dtype, std::move(p2),
                                              std::move(p1), std::move(p0), std::move(rot_a),
                                              std::move(rot_b), std::move(rot_c));
    };
    if (real_fwd) {
      out.forward = build_3d("forward");
    } else if (real_inv) {
      out.inverse = build_3d("inverse");
    } else {
      out.forward = build_3d("forward");
      out.inverse = build_3d("inverse");
    }
    return out;
  }

  return std::nullopt;
}

void prepare_leaf(PreparedLeaf &out, const CompiledRawNode *node, const FlagFFTPlanDesc &desc) {
  if (const auto *leaf = dynamic_cast<const V2LeafNode *>(node)) {
    leaf->prepare(out, desc);
  } else if (const auto *packed = dynamic_cast<const V2PackedRealLeaf *>(node)) {
    packed->prepare(out, desc);
  } else if (const auto *four = dynamic_cast<const V2FusedFourStepNode *>(node)) {
    four->prepare(out, desc);
  } else if (const auto *prime = dynamic_cast<const V2PrimeNode *>(node)) {
    prime->prepare(out, desc);
  }
  if (!out.function && !out.sequence) return;
  // For validated rank-one plans embed <= distance, and distance and
  // batch fit the public int ABI. Saturate only the final byte product.
  const auto span = [&](int64_t extent, int64_t distance, bool real) {
    const uint64_t bytes = (desc.precision == FlagFFTPrecision::Float32 ? 4u : 8u) * (real ? 1u : 2u);
    const uint64_t elements = static_cast<uint64_t>(desc.batch - 1) * distance + extent;
    constexpr auto max = std::numeric_limits<std::uintptr_t>::max();
    return elements > max / bytes ? max : elements * bytes;
  };
  out.input_span = span(desc.inembed[0], desc.idist, desc.real_input);
  out.output_span = span(desc.onembed[0], desc.odist, desc.real_output);
}

std::optional<V2CompiledPlan> try_compile_v2_plan(const FlagFFTPlanDesc &desc, V2Mode mode) {
  if (mode != V2Mode::Off && desc.precision == FlagFFTPrecision::Float64 &&
      !json::parse(adaptor::device_capabilities_json()).value("supports_fp64", true)) {
    throw PlanRejected("device capability does not support FP64 V2 transforms");
  }
  const bool trace = trace_planning();
  if (trace) plan_event("plan.begin rank=%d batch=%ld", int(desc.rank), long(desc.batch));
  auto result = compile_v2_plan(desc, mode);
  if (trace) plan_event("plan.end available=%d", int(result.has_value()));
  return result;
}

void clear_v2_kernel_cache() {
  auto &cache = v2_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  cache.kernels.clear();
}

}  // namespace flagfft::v2
