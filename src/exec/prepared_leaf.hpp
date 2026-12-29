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

#include <array>
#include <atomic>
#include <cstdint>
#include <thread>

#include "flagfft/codegen.hpp"

namespace flagfft {

// A fixed list of launch packets. Bindings point into this object, which
// stays at a stable address. The plan mutex serializes all updates to the
// endpoints and protects the complete multi-launch submission.
struct PreparedSequence {
  PreparedSequence() = default;
  PreparedSequence(const PreparedSequence &) = delete;
  PreparedSequence &operator=(const PreparedSequence &) = delete;

  enum Buffer { Input, Output, Scratch, Side };
  struct Packet {
    void *function = nullptr;
    unsigned x = 0, y = 0, z = 0, block = 0, shared = 0;
    std::array<JitKernelArg, 9> constants{};
    std::array<void *, 11> args{};
  };
  std::array<Packet, 4> packets{};
  std::array<adaptor::DevicePtr, 4> buffers{};
  adaptor::DevicePtr zero = 0;
  unsigned count = 0;
  bool valid = true;

  // Record the same ABI used by the ordinary emitter. Only the first
  // two arguments relocate. A rejected packet invalidates the whole list.
  void append(const JitKernel &kernel, Buffer from, Buffer to, std::span<const JitKernelArg> args,
              int64_t x, int64_t y, int64_t z);
  bool run(adaptor::StreamHandle stream, flagfftResult &result) noexcept;
  bool (*submit)(PreparedSequence &, adaptor::StreamHandle, flagfftResult &) = nullptr;
};

// The module and cached table are retained by the compiled node. Constants
// live at stable plan addresses. Only the two buffer slots are call-local.
struct PreparedLeaf {
  PreparedLeaf() = default;
  PreparedLeaf(const PreparedLeaf &) = delete;
  PreparedLeaf &operator=(const PreparedLeaf &) = delete;

  void *function = nullptr;
  unsigned grid = 0, block = 0, shared = 0;
  std::uintptr_t input_span = 0, output_span = 0;
  adaptor::DevicePtr roots = 0, scratch = 0, profile = 0;
  int32_t count = 0;
  int64_t in_dist = 0, out_dist = 0;
  std::array<void *, 8> parameters{};
  const JitKernel *raw_kernel = nullptr;
  unsigned raw_count = 0;
  std::shared_ptr<PreparedSequence> sequence;

  bool bind(const JitKernel &kernel, unsigned groups, adaptor::DevicePtr table,
            bool use_table, int32_t batch, int64_t input_distance, int64_t output_distance,
            bool raw_args = false);
  bool submit(adaptor::StreamHandle stream, adaptor::DevicePtr input,
              adaptor::DevicePtr output, flagfftResult &result) const noexcept;
};

// Readers share immutable launch data, never a mutable argument array.
// Stream replacement and retirement are serialized by the plan mutex.
// Its owner closes admission (low bit) and drains outstanding submissions.
class LeafSubmissions {
 public:
  bool enter() noexcept {
    unsigned n = state_.load(std::memory_order_relaxed);
    return !(n & 1u) && state_.compare_exchange_strong(n, n + 2, std::memory_order_acquire);
  }
  void leave() noexcept {
    state_.fetch_sub(2, std::memory_order_release);
  }
  void close() noexcept {
    unsigned n = state_.fetch_or(1, std::memory_order_acquire) | 1u;
    while (n != 1) {
      // No notification after the last decrement: retirement may already
      // have destroyed the counter. Only the rare writer needs to wait.
      std::this_thread::yield();
      n = state_.load(std::memory_order_acquire);
    }
  }
  void open() noexcept { state_.store(0, std::memory_order_release); }

 private:
  std::atomic<unsigned> state_{0};
};

}  // namespace flagfft
