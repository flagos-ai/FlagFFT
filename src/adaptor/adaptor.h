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

#include <compare>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "flagfft.h"

namespace flagfft::adaptor {

using DevicePtr = std::uintptr_t;
using StreamHandle = flagfftStream_t;

struct ContextKey {
  std::uintptr_t handle;
  std::uint64_t generation = 0;
  auto operator<=>(const ContextKey &) const = default;
};

ContextKey current_context_key();
// Bind a previously observed context on the teardown thread.
bool bind_context(ContextKey context) noexcept;
using ContextDrainHook = flagfftResult (*)(ContextKey);
void register_context_drain_hook(ContextDrainHook hook) noexcept;
flagfftResult drain_current_context() noexcept;
// Returns false when the backend cannot establish a safe teardown thread.
bool run_context_exit_cleanup(void (*cleanup)(void *) noexcept, void *state) noexcept;

bool has_native_stream_id() noexcept;
bool try_stream_id(StreamHandle stream, std::uint64_t &id) noexcept;
// Captured kernels may be replayed on a different stream.
bool can_reuse_stream_scratch(StreamHandle stream) noexcept;

class Memory {
 public:
  Memory() = default;
  explicit Memory(std::size_t bytes);
  ~Memory();

  Memory(const Memory &) = delete;
  Memory &operator=(const Memory &) = delete;
  Memory(Memory &&other) noexcept;
  Memory &operator=(Memory &&other) noexcept;

  void allocate(std::size_t bytes);
  void reset();
  // The context already reclaimed this synchronous allocation.
  void forget_context_allocation() noexcept {
    ptr_ = 0;
    bytes_ = 0;
  }
  void allocate_ordered(std::size_t bytes, StreamHandle stream);
  void release_ordered(StreamHandle stream);
  void zero_ordered(StreamHandle stream);
  DevicePtr get() const noexcept;
  void *data() const noexcept;
  std::size_t size() const noexcept;

  void copy_from_host(const void *source, std::size_t bytes);
  void copy_to_host(void *destination, std::size_t bytes) const;
  void copy_from_device(const Memory &source, std::size_t bytes);

  static Memory from_floats(const std::vector<float> &values);
  static Memory from_doubles(const std::vector<double> &values);

 private:
  DevicePtr ptr_ = 0;
  std::size_t bytes_ = 0;
  void *ordered_block_ = nullptr;
};

class Stream {
 public:
  Stream();
  ~Stream();

  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;

  StreamHandle get() const noexcept;
  void sync();

 private:
  StreamHandle stream_ = nullptr;
};

// The optional stream-ordered memory interface keeps allocation and
// retirement out of unrelated streams.
bool supports_ordered_memory();
// Distinguishes driver-ordered allocation from a software pool using events.
bool has_native_ordered_memory_pool() noexcept;
inline constexpr std::size_t kSoftwareOrderedPoolBudget = std::size_t{1} << 30;

// Graph replay is qualified independently of stream-ordered allocation.
bool supports_graph_replay();

StreamHandle retirement_stream();

class CompletionEvent {
 public:
  CompletionEvent();
  ~CompletionEvent();

  CompletionEvent(const CompletionEvent &) = delete;
  CompletionEvent &operator=(const CompletionEvent &) = delete;

  void record(StreamHandle stream);
  void wait_on(StreamHandle stream) const;

 private:
  friend class CudaGraph;
  void *event_ = nullptr;
  bool recorded_ = false;
};

class EventTimer {
 public:
  EventTimer();
  ~EventTimer();

  EventTimer(const EventTimer &) = delete;
  EventTimer &operator=(const EventTimer &) = delete;

  void start(StreamHandle stream);
  void stop(StreamHandle stream);
  float elapsed_ms();

 private:
  void *start_ = nullptr;
  void *stop_ = nullptr;
};

class CudaGraph {
 public:
  CudaGraph() = default;
  ~CudaGraph();

  CudaGraph(const CudaGraph &) = delete;
  CudaGraph &operator=(const CudaGraph &) = delete;

  // Ordered replay requires nonblocking destruction while a graph is in flight.
  // Individual capture and launch capabilities are still probed during planning.
  static bool can_probe_ordered_replay() noexcept;

  // Capture subsequent kernel launches on `stream` into a graph and
  // instantiate it.  No host-side work or allocation may happen between
  // begin_capture and end_capture.
  void begin_capture(StreamHandle stream);
  void end_capture(StreamHandle stream);
  // Append a record node that follows the captured work. The event must
  // outlive this executable and may be used by other streams after launch.
  void end_capture(StreamHandle stream, CompletionEvent &completion);
  static std::uint64_t stream_id(StreamHandle stream);
#if defined(FLAGFFT_BACKEND_NPU)
  static bool fixed_capture_available(StreamHandle stream);
#else
  static bool fixed_capture_available(StreamHandle) { return false; }
#endif

  void launch(StreamHandle stream);
  // Use the same completion event that was attached during end_capture.
  void launch(StreamHandle stream, CompletionEvent &completion);
  bool valid() const noexcept;

 private:
  void finish_capture(StreamHandle stream, CompletionEvent *completion);
  void *graph_ = nullptr;
  void *exec_ = nullptr;
};

void copy_device_to_device(DevicePtr destination, DevicePtr source, std::size_t bytes, StreamHandle stream);

flagfftResult ensure_device(int &device_index, std::string &device_arch);
int device_count();
std::string device_architecture(int device_index);
int64_t max_dynamic_smem_bytes(int device_index);
// Largest number of blocks one kernel launch may cover. Chunked launch paths
// split work above this limit; backends without a hard cap report a sentinel.
int64_t max_launch_blocks();
void synchronize();
std::string backend_name();
std::string triton_target(const std::string &device_arch);
// JSON containing queried device limits; unavailable optional fields are null.
std::string device_capabilities_json();

}  // namespace flagfft::adaptor
