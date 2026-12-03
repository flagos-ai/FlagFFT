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

#include "adaptor/adaptor.h"

#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace flagfft::adaptor {

// Executable destruction waits for in-flight graphs on CoreX 4.4.
bool supports_graph_replay() { return false; }
namespace {

  void check(CUresult result, const std::string &context) {
    if (result == CUDA_SUCCESS) {
      return;
    }
    const char *name = nullptr;
    const char *message = nullptr;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &message);
    std::ostringstream out;
    out << context << " failed";
    if (name != nullptr) {
      out << " (" << name << ")";
    }
    if (message != nullptr) {
      out << ": " << message;
    }
    throw std::runtime_error(out.str());
  }

  CUdeviceptr as_device_ptr(DevicePtr ptr) {
    return static_cast<CUdeviceptr>(ptr);
  }

  CUstream as_stream(StreamHandle stream) {
    return reinterpret_cast<CUstream>(stream);
  }

  CUevent as_event(void *event) {
    return reinterpret_cast<CUevent>(event);
  }

  CUgraph as_graph(void *graph) {
    return reinterpret_cast<CUgraph>(graph);
  }

  CUgraphExec as_graph_exec(void *exec) {
    return reinterpret_cast<CUgraphExec>(exec);
  }

  CUdevice ensure_current_context() {
    check(cuInit(0), "cuInit");
    CUcontext context = nullptr;
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    CUdevice device = 0;
    if (context == nullptr) {
      check(cuDeviceGet(&device, 0), "cuDeviceGet");
      check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
      check(cuCtxSetCurrent(context), "cuCtxSetCurrent");
    } else {
      check(cuCtxGetDevice(&device), "cuCtxGetDevice");
    }
    return device;
  }

  // CoreX can block in cuEventDestroy while a recorded event is in flight.
  // Keep a bounded set per context, and reuse a slot only after its GPU
  // record has completed. The event remains valid for queued stream waits.
  struct CompletionSlot {
    CUevent event = nullptr;
    std::atomic<bool> in_use{true};
  };

  CompletionSlot *acquire_completion_slot() {
    constexpr std::size_t kMaxCompletionEvents = 4096;
    ensure_current_context();
    CUcontext context = nullptr;
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent(completion)");
    static std::mutex mutex;
    static std::unordered_map<CUcontext, std::deque<CompletionSlot>> pools;
    std::lock_guard lock(mutex);
    auto &slots = pools[context];
    for (auto &slot : slots) {
      if (slot.in_use.load(std::memory_order_acquire)) continue;
      const auto status = cuEventQuery(slot.event);
      if (status == CUDA_ERROR_NOT_READY) continue;
      // A destroyed context may have released the old native event already.
      if (status == CUDA_ERROR_INVALID_HANDLE) {
        check(cuEventCreate(&slot.event, CU_EVENT_DISABLE_TIMING), "cuEventCreate(completion)");
      } else {
        check(status, "cuEventQuery(completion)");
      }
      slot.in_use.store(true, std::memory_order_relaxed);
      return &slot;
    }
    if (slots.size() == kMaxCompletionEvents) throw std::bad_alloc();
    auto &slot = slots.emplace_back();
    try {
      check(cuEventCreate(&slot.event, CU_EVENT_DISABLE_TIMING), "cuEventCreate(completion)");
    } catch (...) {
      slots.pop_back();
      throw;
    }
    return &slot;
  }

  CUevent completion_event(void *slot) {
    return static_cast<CompletionSlot *>(slot)->event;
  }

}  // namespace

ContextKey current_context_key() {
  ensure_current_context();
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  return {reinterpret_cast<std::uintptr_t>(context)};
}

bool bind_context(ContextKey context) noexcept {
  const auto handle = reinterpret_cast<CUcontext>(context.handle);
  return cuCtxSetCurrent(handle) == CUDA_SUCCESS;
}

bool has_native_stream_id() noexcept { return false; }

bool try_stream_id(StreamHandle, std::uint64_t &) noexcept { return false; }

bool can_reuse_stream_scratch(StreamHandle) noexcept { return false; }

bool has_native_ordered_memory_pool() noexcept { return true; }

bool supports_ordered_memory() {
  const auto device = ensure_current_context();
  // CoreX exposes and implements these APIs even though CUDA_VERSION is 10020.
  int supported = 0;
  return cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, device) ==
             CUDA_SUCCESS && supported != 0;
}

void Memory::allocate_ordered(std::size_t bytes, StreamHandle stream) {
  if (ptr_ != 0) throw std::logic_error("ordered allocation requires an empty buffer");
  if (bytes == 0) return;
  CUdeviceptr ptr = 0;
  check(cuMemAllocAsync(&ptr, bytes, as_stream(stream)), "cuMemAllocAsync");
  ptr_ = static_cast<DevicePtr>(ptr);
  bytes_ = bytes;
}

void Memory::release_ordered(StreamHandle stream) {
  if (ptr_ == 0) return;
  check(cuMemFreeAsync(as_device_ptr(ptr_), as_stream(stream)), "cuMemFreeAsync");
  ptr_ = 0;
  bytes_ = 0;
}

void Memory::zero_ordered(StreamHandle stream) {
  if (ptr_ != 0) check(cuMemsetD8Async(as_device_ptr(ptr_), 0, bytes_, as_stream(stream)), "cuMemsetD8Async");
}

StreamHandle retirement_stream() {
  ensure_current_context();
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent(retirement)");
  static std::mutex mutex;
  static std::unordered_map<CUcontext, CUstream> streams;
  std::lock_guard lock(mutex);
  auto &stream = streams[context];
  CUcontext owner = nullptr;
  // CoreX has no context generation ID. Validate a cached stream before
  // reusing it after a caller destroys and recreates a context.
  if (stream == nullptr || cuStreamGetCtx(stream, &owner) != CUDA_SUCCESS || owner != context) {
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate(retirement)");
  }
  return reinterpret_cast<StreamHandle>(stream);
}

CompletionEvent::CompletionEvent() : event_(acquire_completion_slot()) {}

CompletionEvent::~CompletionEvent() {
  static_cast<CompletionSlot *>(event_)->in_use.store(false, std::memory_order_release);
}

void CompletionEvent::record(StreamHandle stream) {
  check(cuEventRecord(completion_event(event_), as_stream(stream)), "cuEventRecord(completion)");
  recorded_ = true;
}

void CompletionEvent::wait_on(StreamHandle stream) const {
  if (recorded_) {
    check(cuStreamWaitEvent(as_stream(stream), completion_event(event_), 0), "cuStreamWaitEvent(completion)");
  }
}

Memory::Memory(std::size_t bytes) {
  allocate(bytes);
}

Memory::~Memory() {
  reset();
}

Memory::Memory(Memory &&other) noexcept : ptr_(other.ptr_), bytes_(other.bytes_) {
  other.ptr_ = 0;
  other.bytes_ = 0;
}

Memory &Memory::operator=(Memory &&other) noexcept {
  if (this != &other) {
    reset();
    ptr_ = other.ptr_;
    bytes_ = other.bytes_;
    other.ptr_ = 0;
    other.bytes_ = 0;
  }
  return *this;
}

void Memory::allocate(std::size_t bytes) {
  reset();
  if (bytes == 0) {
    return;
  }
  ensure_current_context();
  CUdeviceptr ptr = 0;
  check(cuMemAlloc(&ptr, bytes), "cuMemAlloc");
  ptr_ = static_cast<DevicePtr>(ptr);
  bytes_ = bytes;
}

void Memory::reset() {
  if (ptr_ != 0) {
    cuMemFree(as_device_ptr(ptr_));
    ptr_ = 0;
    bytes_ = 0;
  }
}

DevicePtr Memory::get() const noexcept {
  return ptr_;
}

void *Memory::data() const noexcept {
  return reinterpret_cast<void *>(ptr_);
}

std::size_t Memory::size() const noexcept {
  return bytes_;
}

void Memory::copy_from_host(const void *source, std::size_t bytes) {
  if (bytes > bytes_) {
    throw std::runtime_error("host-to-device copy exceeds allocation");
  }
  if (bytes > 0) {
    check(cuMemcpyHtoD(as_device_ptr(ptr_), source, bytes), "cuMemcpyHtoD");
  }
}

void Memory::copy_to_host(void *destination, std::size_t bytes) const {
  if (bytes > bytes_) {
    throw std::runtime_error("device-to-host copy exceeds allocation");
  }
  if (bytes > 0) {
    check(cuMemcpyDtoH(destination, as_device_ptr(ptr_), bytes), "cuMemcpyDtoH");
  }
}

void Memory::copy_from_device(const Memory &source, std::size_t bytes) {
  if (bytes > bytes_ || bytes > source.bytes_) {
    throw std::runtime_error("device-to-device copy exceeds allocation");
  }
  if (bytes > 0) {
    check(cuMemcpyDtoD(as_device_ptr(ptr_), as_device_ptr(source.ptr_), bytes), "cuMemcpyDtoD");
  }
}

Memory Memory::from_floats(const std::vector<float> &values) {
  Memory allocation(values.size() * sizeof(float));
  allocation.copy_from_host(values.data(), allocation.bytes_);
  return allocation;
}

Memory Memory::from_doubles(const std::vector<double> &values) {
  Memory allocation(values.size() * sizeof(double));
  allocation.copy_from_host(values.data(), allocation.bytes_);
  return allocation;
}

void copy_device_to_device(DevicePtr destination, DevicePtr source, std::size_t bytes, StreamHandle stream) {
  if (bytes == 0) {
    return;
  }
  ensure_current_context();
  check(cuMemcpyDtoDAsync(as_device_ptr(destination), as_device_ptr(source), bytes, as_stream(stream)),
        "cuMemcpyDtoDAsync");
}

Stream::Stream() {
  ensure_current_context();
  CUstream stream = nullptr;
  check(cuStreamCreate(&stream, CU_STREAM_DEFAULT), "cuStreamCreate");
  stream_ = reinterpret_cast<StreamHandle>(stream);
}

Stream::~Stream() {
  if (stream_ != nullptr) {
    cuStreamDestroy(as_stream(stream_));
  }
}

StreamHandle Stream::get() const noexcept {
  return stream_;
}

void Stream::sync() {
  check(cuStreamSynchronize(as_stream(stream_)), "cuStreamSynchronize");
}

CudaGraph::~CudaGraph() {
  if (exec_ != nullptr) {
    cuGraphExecDestroy(as_graph_exec(exec_));
  }
  if (graph_ != nullptr) {
    cuGraphDestroy(as_graph(graph_));
  }
}

bool CudaGraph::can_probe_ordered_replay() noexcept {
  // On CoreX 4.4, cuGraphExecDestroy waits for in-flight graphs. The
  // presence of graph and event APIs does not qualify this lifecycle.
  return false;
}

void CudaGraph::begin_capture(StreamHandle stream) {
  ensure_current_context();
  check(cuStreamBeginCapture(as_stream(stream), CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture");
}

void CudaGraph::end_capture(StreamHandle stream) {
  ensure_current_context();
  CUgraph graph = nullptr;
  check(cuStreamEndCapture(as_stream(stream), &graph), "cuStreamEndCapture");
  graph_ = reinterpret_cast<void *>(graph);
  CUgraphExec exec = nullptr;
#if CUDA_VERSION >= 11000
  check(cuGraphInstantiate(&exec, graph, 0), "cuGraphInstantiate");
#else
  check(cuGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cuGraphInstantiate");
#endif
  if (exec_ != nullptr) cuGraphExecDestroy(as_graph_exec(exec_));
  exec_ = reinterpret_cast<void *>(exec);
  check(cuGraphDestroy(graph), "cuGraphDestroy");
  graph_ = nullptr;
}

void CudaGraph::end_capture(StreamHandle stream, CompletionEvent &) {
  // End the caller's capture without instantiating a graph executable.
  ensure_current_context();
  CUgraph graph = nullptr;
  check(cuStreamEndCapture(as_stream(stream), &graph), "cuStreamEndCapture");
  if (graph != nullptr) check(cuGraphDestroy(graph), "cuGraphDestroy");
  throw std::logic_error("ordered graph replay is unavailable");
}

std::uint64_t CudaGraph::stream_id(StreamHandle) {
  // CoreX 4.4 has no lifetime-stable stream ID. The ordered workspace
  // must take the event dependency even when a recycled handle compares equal.
  throw std::logic_error("native stream identity is unavailable");
}

void CudaGraph::launch(StreamHandle stream) {
  ensure_current_context();
  if (exec_ == nullptr) {
    throw std::runtime_error("CudaGraph::launch called before end_capture");
  }
  check(cuGraphLaunch(as_graph_exec(exec_), as_stream(stream)), "cuGraphLaunch");
}

void CudaGraph::launch(StreamHandle, CompletionEvent &) {
  throw std::logic_error("ordered graph replay is unavailable");
}

bool CudaGraph::valid() const noexcept {
  return exec_ != nullptr;
}

EventTimer::EventTimer() {
  ensure_current_context();
  CUevent start = nullptr;
  CUevent stop = nullptr;
  check(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate(start)");
  try {
    check(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate(stop)");
  } catch (...) {
    cuEventDestroy(start);
    throw;
  }
  start_ = reinterpret_cast<void *>(start);
  stop_ = reinterpret_cast<void *>(stop);
}

EventTimer::~EventTimer() {
  if (start_ != nullptr) {
    cuEventDestroy(as_event(start_));
  }
  if (stop_ != nullptr) {
    cuEventDestroy(as_event(stop_));
  }
}

void EventTimer::start(StreamHandle stream) {
  check(cuEventRecord(as_event(start_), as_stream(stream)), "cuEventRecord(start)");
}

void EventTimer::stop(StreamHandle stream) {
  check(cuEventRecord(as_event(stop_), as_stream(stream)), "cuEventRecord(stop)");
}

float EventTimer::elapsed_ms() {
  check(cuEventSynchronize(as_event(stop_)), "cuEventSynchronize(stop)");
  float milliseconds = 0.0F;
  check(cuEventElapsedTime(&milliseconds, as_event(start_), as_event(stop_)), "cuEventElapsedTime");
  return milliseconds;
}

flagfftResult ensure_device(int &device_index, std::string &device_arch) {
  try {
    CUdevice device = ensure_current_context();
    device_index = static_cast<int>(device);
    device_arch = device_architecture(device_index);
    return FLAGFFT_SUCCESS;
  } catch (const std::exception &) {
    return FLAGFFT_INVALID_DEVICE;
  }
}

int device_count() {
  check(cuInit(0), "cuInit");
  int count = 0;
  check(cuDeviceGetCount(&count), "cuDeviceGetCount");
  return count;
}

std::string device_architecture(int device_index) {
  check(cuInit(0), "cuInit");
  CUdevice device = 0;
  check(cuDeviceGet(&device, device_index), "cuDeviceGet");
  int major = 0;
  int minor = 0;
  check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
        "cuDeviceGetAttribute(major)");
  check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
        "cuDeviceGetAttribute(minor)");
  // Iluvatar capability, e.g. (7, 1) -> "71" (BI-V150 / ivcore11)
  return std::to_string(major) + std::to_string(minor);
}

int64_t max_dynamic_smem_bytes(int device_index) {
  constexpr int64_t fallback = 48 * 1024;
  try {
    check(cuInit(0), "cuInit");
    CUdevice device = 0;
    check(cuDeviceGet(&device, device_index), "cuDeviceGet");
    int value = 0;
    if (cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device) ==
            CUDA_SUCCESS &&
        value > 0) {
      return value;
    }
    check(cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device),
          "cuDeviceGetAttribute(shared)");
    return value > 0 ? value : fallback;
  } catch (const std::exception &) {
    return fallback;
  }
}

int64_t max_launch_blocks() {
  // CUDA-compatible gridDim.x limit; the runtime never reaches it in practice.
  return 2147483647;
}

std::string device_capabilities_json() {
  int index = 0;
  std::string arch;
  if (ensure_device(index, arch) != FLAGFFT_SUCCESS) throw std::runtime_error("cannot query current device");
  CUdevice device = 0;
  check(cuDeviceGet(&device, index), "device capabilities");
  auto attribute = [&](CUdevice_attribute key) -> nlohmann::json {
    int value = 0;
    if (cuDeviceGetAttribute(&value, key, device) != CUDA_SUCCESS) return nullptr;
    return value;
  };
  char name[256] = {};
  check(cuDeviceGetName(name, sizeof(name), device), "device name");
  nlohmann::json result = {
      {           "schema_version",                                                                1},
      {                   "source",                                                   "driver_query"},
      {                  "backend",                                                   backend_name()},
      {             "device_index",                                                            index},
      {              "device_name",                                                             name},
      {              "device_arch",                                                             arch},
      {                "warp_size",                         attribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE)},
      {    "max_threads_per_block",             attribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)},
      {  "shared_memory_per_block",       attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)},
      {"max_dynamic_shared_memory", attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)},
      // CoreX Triton also fails FP64 arithmetic with integer loads.
      {             "supports_fp64",                                                            false},
      {     "multiprocessor_count",              attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)},
      {      "supports_wave_gather",                                                             true},
      {         "supports_tle_smem",                                                             true}
  };
  return result.dump();
}

void synchronize() {
  ensure_current_context();
  check(cuCtxSynchronize(), "cuCtxSynchronize");
}

std::string backend_name() {
  return "ix";
}

std::string triton_target(const std::string &device_arch) {
  // FlagTree's Iluvatar backend exposes the CoreX target with a 64-thread warp.
  return "corex:" + device_arch + ":64";
}

}  // namespace flagfft::adaptor
