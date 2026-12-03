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
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace flagfft::adaptor {

bool supports_graph_replay() { return true; }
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

  void ensure_cuda_context() {
    // Driver initialization is process-wide; a current context is per-thread.
    // call_once retries if initialization throws, while every call still
    // honors an explicitly selected context or initializes a fresh thread.
    static std::once_flag initialized;
    std::call_once(initialized, [] { check(cuInit(0), "cuInit"); });
    CUcontext context = nullptr;
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    if (context == nullptr) {
      CUdevice device = 0;
      check(cuDeviceGet(&device, 0), "cuDeviceGet");
      check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
      check(cuCtxSetCurrent(context), "cuCtxSetCurrent");
    }
  }

  CUdevice ensure_current_context() {
    ensure_cuda_context();
    CUdevice device = 0;
    check(cuCtxGetDevice(&device), "cuCtxGetDevice");
    return device;
  }

}  // namespace

ContextKey current_context_key() {
  ensure_cuda_context();
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  unsigned long long id = 0;
  check(cuCtxGetId(context, &id), "cuCtxGetId");
  return {reinterpret_cast<std::uintptr_t>(context), id};
}

bool bind_context(ContextKey context) noexcept {
  const auto handle = reinterpret_cast<CUcontext>(context.handle);
  unsigned long long id = 0;
  if (cuCtxGetId(handle, &id) != CUDA_SUCCESS || id != context.generation) return false;
  return cuCtxSetCurrent(handle) == CUDA_SUCCESS;
}

bool has_native_stream_id() noexcept { return true; }

bool try_stream_id(StreamHandle stream, std::uint64_t &id) noexcept {
  unsigned long long native = 0;
  if (cuStreamGetId(as_stream(stream), &native) != CUDA_SUCCESS) return false;
  id = native;
  return true;
}

bool can_reuse_stream_scratch(StreamHandle stream) noexcept {
  CUstreamCaptureStatus status;
  return cuStreamIsCapturing(as_stream(stream), &status) == CUDA_SUCCESS &&
         status == CU_STREAM_CAPTURE_STATUS_NONE;
}

bool has_native_ordered_memory_pool() noexcept { return true; }

bool supports_ordered_memory() {
  ensure_cuda_context();
  CUdevice device = 0;
  int supported = 0;
  return cuCtxGetDevice(&device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, device) ==
             CUDA_SUCCESS && supported != 0;
}

void Memory::allocate_ordered(std::size_t bytes, StreamHandle stream) {
  if (ptr_ != 0) throw std::logic_error("ordered allocation requires an empty buffer");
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
  check(cuMemsetD8Async(as_device_ptr(ptr_), 0, bytes_, as_stream(stream)), "cuMemsetD8Async");
}

StreamHandle retirement_stream() {
  ensure_cuda_context();
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent(retirement)");
  unsigned long long context_id = 0;
  check(cuCtxGetId(context, &context_id), "cuCtxGetId(retirement)");

  // Keep one queue per context so destroying a plan need only enqueue frees.
  static std::mutex mutex;
  static std::unordered_map<unsigned long long, CUstream> streams;
  std::lock_guard<std::mutex> lock(mutex);
  if (const auto it = streams.find(context_id); it != streams.end()) {
    return reinterpret_cast<StreamHandle>(it->second);
  }
  CUstream stream = nullptr;
  check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate(retirement)");
  streams.emplace(context_id, stream);
  return reinterpret_cast<StreamHandle>(stream);
}

CompletionEvent::CompletionEvent() {
  CUevent event = nullptr;
  check(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING), "cuEventCreate(completion)");
  event_ = reinterpret_cast<void *>(event);
}

CompletionEvent::~CompletionEvent() {
  if (event_) cuEventDestroy(as_event(event_));
}

void CompletionEvent::record(StreamHandle stream) {
  check(cuEventRecord(as_event(event_), as_stream(stream)), "cuEventRecord(completion)");
  recorded_ = true;
}

void CompletionEvent::wait_on(StreamHandle stream) const {
  if (recorded_) {
    check(cuStreamWaitEvent(as_stream(stream), as_event(event_), 0), "cuStreamWaitEvent(completion)");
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
  ensure_cuda_context();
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
  ensure_cuda_context();
  check(cuMemcpyDtoDAsync(as_device_ptr(destination), as_device_ptr(source), bytes, as_stream(stream)),
        "cuMemcpyDtoDAsync");
}

Stream::Stream() {
  ensure_cuda_context();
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

bool CudaGraph::can_probe_ordered_replay() noexcept { return true; }

void CudaGraph::begin_capture(StreamHandle stream) {
  ensure_cuda_context();
  check(cuStreamBeginCapture(as_stream(stream), CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture");
}

void CudaGraph::end_capture(StreamHandle stream) {
  finish_capture(stream, nullptr);
}

void CudaGraph::end_capture(StreamHandle stream, CompletionEvent &completion) {
  finish_capture(stream, &completion);
}

std::uint64_t CudaGraph::stream_id(StreamHandle stream) {
  unsigned long long id = 0;
  check(cuStreamGetId(as_stream(stream), &id), "cuStreamGetId");
  return id;
}

void CudaGraph::finish_capture(StreamHandle stream, CompletionEvent *completion) {
  ensure_cuda_context();
  CUgraph graph = nullptr;
  check(cuStreamEndCapture(as_stream(stream), &graph), "cuStreamEndCapture");
  graph_ = reinterpret_cast<void *>(graph);
  if (completion) {
    std::size_t count = 0;
    check(cuGraphGetNodes(graph, nullptr, &count), "cuGraphGetNodes");
    std::vector<CUgraphNode> dependencies(count);
    check(cuGraphGetNodes(graph, dependencies.data(), &count), "cuGraphGetNodes");
    CUgraphNode marker = nullptr;
    check(cuGraphAddEventRecordNode(&marker, graph, dependencies.data(), count,
                                    as_event(completion->event_)), "cuGraphAddEventRecordNode");
  }
  CUgraphExec exec = nullptr;
  check(cuGraphInstantiate(&exec, graph, 0), "cuGraphInstantiate");
  exec_ = reinterpret_cast<void *>(exec);
  check(cuGraphDestroy(graph), "cuGraphDestroy");
  graph_ = nullptr;
}

void CudaGraph::launch(StreamHandle stream) {
  ensure_cuda_context();
  if (exec_ == nullptr) {
    throw std::runtime_error("CudaGraph::launch called before end_capture");
  }
  check(cuGraphLaunch(as_graph_exec(exec_), as_stream(stream)), "cuGraphLaunch");
}

void CudaGraph::launch(StreamHandle stream, CompletionEvent &completion) {
  launch(stream);
  completion.recorded_ = true;
}

bool CudaGraph::valid() const noexcept {
  return exec_ != nullptr;
}

EventTimer::EventTimer() {
  ensure_cuda_context();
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
  return "sm_" + std::to_string(major) + std::to_string(minor);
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
      {     "multiprocessor_count",              attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)},
      {      "supports_wave_gather",                                                             true},
      {         "supports_tle_smem",                                                             true}
  };
  return result.dump();
}

void synchronize() {
  ensure_cuda_context();
  check(cuCtxSynchronize(), "cuCtxSynchronize");
}

std::string backend_name() {
  return "cuda";
}

std::string triton_target(const std::string &device_arch) {
  const std::string prefix = "sm_";
  const std::string arch = device_arch.starts_with(prefix) ? device_arch.substr(prefix.size()) : device_arch;
  return backend_name() + ":" + arch + ":32";
}

}  // namespace flagfft::adaptor
