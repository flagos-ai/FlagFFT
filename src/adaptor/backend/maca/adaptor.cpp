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

#include <mcr/mc_runtime.h>

#include <algorithm>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace flagfft::adaptor {

bool supports_graph_replay() { return true; }
namespace {

// C550 reports a 128 KiB opt-in value in mcDeviceProp_t, but the MACA
// runtime rejects module launches that request more than 64 KiB of user
// shared memory. Keep planning and code generation below the launchable
// limit rather than the optimistic property value.
constexpr int64_t kMacaMaxDynamicSharedMemoryBytes = 64 * 1024;

  void check(mcError_t result, const std::string &context) {
    if (result == mcSuccess) {
      return;
    }
    const char *name = nullptr;
    const char *message = nullptr;
    name = mcGetErrorName(result);
    message = mcGetErrorString(result);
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

  void *as_device_ptr(DevicePtr ptr) {
    return reinterpret_cast<void *>(ptr);
  }

  mcStream_t as_stream(StreamHandle stream) {
    return reinterpret_cast<mcStream_t>(stream);
  }

  mcEvent_t as_event(void *event) {
    return reinterpret_cast<mcEvent_t>(event);
  }

  mcGraph_t as_graph(void *graph) {
    return reinterpret_cast<mcGraph_t>(graph);
  }

  mcGraphExec_t as_graph_exec(void *exec) {
    return reinterpret_cast<mcGraphExec_t>(exec);
  }

  int ensure_current_context() {
    int device = 0;
    check(mcGetDevice(&device), "mcGetDevice");
    mcCtx_t context = nullptr;
    check(mcCtxGetCurrent(&context), "mcCtxGetCurrent");
    if (context == nullptr) {
      check(mcDevicePrimaryCtxRetain(&context, device), "mcDevicePrimaryCtxRetain");
      check(mcCtxSetCurrent(context), "mcCtxSetCurrent");
    }
    return device;
  }

}  // namespace

ContextKey current_context_key() {
  ensure_current_context();
  mcCtx_t context = nullptr;
  check(mcCtxGetCurrent(&context), "mcCtxGetCurrent");
  unsigned long long id = 0;
  check(mcCtxGetId(context, &id), "mcCtxGetId");
  return {reinterpret_cast<std::uintptr_t>(context), id};
}

bool bind_context(ContextKey context) noexcept {
  const auto handle = reinterpret_cast<mcCtx_t>(context.handle);
  unsigned long long id = 0;
  if (mcCtxGetId(handle, &id) != mcSuccess || id != context.generation) return false;
  return mcCtxSetCurrent(handle) == mcSuccess;
}

bool has_native_stream_id() noexcept { return true; }

bool try_stream_id(StreamHandle stream, std::uint64_t &id) noexcept {
  unsigned long long native = 0;
  if (mcStreamGetId(as_stream(stream), &native) != mcSuccess) return false;
  id = native;
  return true;
}

bool can_reuse_stream_scratch(StreamHandle stream) noexcept {
  mcStreamCaptureStatus status;
  return mcStreamIsCapturing(as_stream(stream), &status) == mcSuccess &&
         status == mcStreamCaptureStatusNone;
}

bool has_native_ordered_memory_pool() noexcept { return true; }

bool supports_ordered_memory() {
  const auto device = ensure_current_context();
  int supported = 0;
  return mcDeviceGetAttribute(&supported, mcDeviceAttributeMemoryPoolsSupported, device) ==
             mcSuccess && supported != 0;
}

void Memory::allocate_ordered(std::size_t bytes, StreamHandle stream) {
  if (ptr_ != 0) throw std::logic_error("ordered allocation requires an empty buffer");
  if (bytes == 0) return;
  void *ptr = nullptr;
  check(mcMallocAsync(&ptr, bytes, as_stream(stream)), "mcMallocAsync");
  ptr_ = reinterpret_cast<DevicePtr>(ptr);
  bytes_ = bytes;
}

void Memory::release_ordered(StreamHandle stream) {
  if (ptr_ == 0) return;
  check(mcFreeAsync(as_device_ptr(ptr_), as_stream(stream)), "mcFreeAsync");
  ptr_ = 0;
  bytes_ = 0;
}

void Memory::zero_ordered(StreamHandle stream) {
  if (ptr_ != 0) check(mcMemsetAsync(as_device_ptr(ptr_), 0, bytes_, as_stream(stream)), "mcMemsetAsync");
}

StreamHandle retirement_stream() {
  ensure_current_context();
  mcCtx_t context = nullptr;
  check(mcCtxGetCurrent(&context), "mcCtxGetCurrent(retirement)");
  unsigned long long id = 0;
  check(mcCtxGetId(context, &id), "mcCtxGetId(retirement)");
  static std::mutex mutex;
  static std::unordered_map<unsigned long long, mcStream_t> streams;
  std::lock_guard lock(mutex);
  auto [it, inserted] = streams.try_emplace(id, nullptr);
  if (inserted || it->second == nullptr) {
    check(mcStreamCreateWithFlags(&it->second, mcStreamNonBlocking), "mcStreamCreateWithFlags(retirement)");
  }
  return reinterpret_cast<StreamHandle>(it->second);
}

CompletionEvent::CompletionEvent() {
  ensure_current_context();
  mcEvent_t event = nullptr;
  check(mcEventCreateWithFlags(&event, mcEventDisableTiming), "mcEventCreateWithFlags(completion)");
  event_ = reinterpret_cast<void *>(event);
}

CompletionEvent::~CompletionEvent() {
  if (event_) mcEventDestroy(as_event(event_));
}

void CompletionEvent::record(StreamHandle stream) {
  check(mcEventRecord(as_event(event_), as_stream(stream)), "mcEventRecord(completion)");
  recorded_ = true;
}

void CompletionEvent::wait_on(StreamHandle stream) const {
  if (recorded_) {
    check(mcStreamWaitEvent(as_stream(stream), as_event(event_), 0), "mcStreamWaitEvent(completion)");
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
  void *ptr = nullptr;
  check(mcMalloc(&ptr, bytes), "mcMalloc");
  ptr_ = reinterpret_cast<DevicePtr>(ptr);
  bytes_ = bytes;
}

void Memory::reset() {
  if (ptr_ != 0) {
    mcFree(as_device_ptr(ptr_));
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
    check(mcMemcpy(as_device_ptr(ptr_), source, bytes, mcMemcpyHostToDevice), "mcMemcpy(HtoD)");
  }
}

void Memory::copy_to_host(void *destination, std::size_t bytes) const {
  if (bytes > bytes_) {
    throw std::runtime_error("device-to-host copy exceeds allocation");
  }
  if (bytes > 0) {
    check(mcMemcpy(destination, as_device_ptr(ptr_), bytes, mcMemcpyDeviceToHost), "mcMemcpy(DtoH)");
  }
}

void Memory::copy_from_device(const Memory &source, std::size_t bytes) {
  if (bytes > bytes_ || bytes > source.bytes_) {
    throw std::runtime_error("device-to-device copy exceeds allocation");
  }
  if (bytes > 0) {
    check(mcMemcpy(as_device_ptr(ptr_), as_device_ptr(source.ptr_), bytes, mcMemcpyDeviceToDevice),
          "mcMemcpy(DtoD)");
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
  check(mcMemcpyAsync(as_device_ptr(destination),
                      as_device_ptr(source),
                      bytes,
                      mcMemcpyDeviceToDevice,
                      as_stream(stream)),
        "mcMemcpyAsync(DtoD)");
}

Stream::Stream() {
  ensure_current_context();
  mcStream_t stream = nullptr;
  check(mcStreamCreate(&stream), "mcStreamCreate");
  stream_ = reinterpret_cast<StreamHandle>(stream);
}

Stream::~Stream() {
  if (stream_ != nullptr) {
    mcStreamDestroy(as_stream(stream_));
  }
}

StreamHandle Stream::get() const noexcept {
  return stream_;
}

void Stream::sync() {
  check(mcStreamSynchronize(as_stream(stream_)), "mcStreamSynchronize");
}

CudaGraph::~CudaGraph() {
  if (exec_ != nullptr) {
    mcGraphExecDestroy(as_graph_exec(exec_));
  }
  if (graph_ != nullptr) {
    mcGraphDestroy(as_graph(graph_));
  }
}

bool CudaGraph::can_probe_ordered_replay() noexcept { return true; }

void CudaGraph::begin_capture(StreamHandle stream) {
  ensure_current_context();
  check(mcStreamBeginCapture(as_stream(stream), mcStreamCaptureModeRelaxed), "mcStreamBeginCapture");
}

void CudaGraph::end_capture(StreamHandle stream) {
  finish_capture(stream, nullptr);
}

void CudaGraph::end_capture(StreamHandle stream, CompletionEvent &completion) {
  finish_capture(stream, &completion);
}

std::uint64_t CudaGraph::stream_id(StreamHandle stream) {
  unsigned long long id = 0;
  check(mcStreamGetId(as_stream(stream), &id), "mcStreamGetId");
  return id;
}

void CudaGraph::finish_capture(StreamHandle stream, CompletionEvent *completion) {
  ensure_current_context();
  mcGraph_t graph = nullptr;
  check(mcStreamEndCapture(as_stream(stream), &graph), "mcStreamEndCapture");
  graph_ = reinterpret_cast<void *>(graph);
  if (completion) {
    std::size_t count = 0;
    check(mcGraphGetNodes(graph, nullptr, &count), "mcGraphGetNodes");
    std::vector<mcGraphNode_t> dependencies(count);
    check(mcGraphGetNodes(graph, dependencies.data(), &count), "mcGraphGetNodes");
    mcGraphNode_t marker = nullptr;
    check(mcGraphAddEventRecordNode(&marker, graph, dependencies.data(), count,
                                    as_event(completion->event_)), "mcGraphAddEventRecordNode");
  }
  mcGraphExec_t exec = nullptr;
  check(mcGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "mcGraphInstantiate");
  if (exec_ != nullptr) mcGraphExecDestroy(as_graph_exec(exec_));
  exec_ = reinterpret_cast<void *>(exec);
  check(mcGraphDestroy(graph), "mcGraphDestroy");
  graph_ = nullptr;
}

void CudaGraph::launch(StreamHandle stream) {
  ensure_current_context();
  if (exec_ == nullptr) {
    throw std::runtime_error("CudaGraph::launch called before end_capture");
  }
  check(mcGraphLaunch(as_graph_exec(exec_), as_stream(stream)), "mcGraphLaunch");
}

void CudaGraph::launch(StreamHandle stream, CompletionEvent &completion) {
  launch(stream);
  completion.recorded_ = true;
}

bool CudaGraph::valid() const noexcept {
  return exec_ != nullptr;
}

EventTimer::EventTimer() {
  ensure_current_context();
  mcEvent_t start = nullptr;
  mcEvent_t stop = nullptr;
  check(mcEventCreate(&start), "mcEventCreate(start)");
  try {
    check(mcEventCreate(&stop), "mcEventCreate(stop)");
  } catch (...) {
    mcEventDestroy(start);
    throw;
  }
  start_ = reinterpret_cast<void *>(start);
  stop_ = reinterpret_cast<void *>(stop);
}

EventTimer::~EventTimer() {
  if (start_ != nullptr) {
    mcEventDestroy(as_event(start_));
  }
  if (stop_ != nullptr) {
    mcEventDestroy(as_event(stop_));
  }
}

void EventTimer::start(StreamHandle stream) {
  check(mcEventRecord(as_event(start_), as_stream(stream)), "mcEventRecord(start)");
}

void EventTimer::stop(StreamHandle stream) {
  check(mcEventRecord(as_event(stop_), as_stream(stream)), "mcEventRecord(stop)");
}

float EventTimer::elapsed_ms() {
  check(mcEventSynchronize(as_event(stop_)), "mcEventSynchronize(stop)");
  float milliseconds = 0.0F;
  check(mcEventElapsedTime(&milliseconds, as_event(start_), as_event(stop_)), "mcEventElapsedTime");
  return milliseconds;
}

flagfftResult ensure_device(int &device_index, std::string &device_arch) {
  try {
    int device = ensure_current_context();
    device_index = static_cast<int>(device);
    device_arch = device_architecture(device_index);
    return FLAGFFT_SUCCESS;
  } catch (const std::exception &) {
    return FLAGFFT_INVALID_DEVICE;
  }
}

int device_count() {
  int count = 0;
  check(mcGetDeviceCount(&count), "mcGetDeviceCount");
  return count;
}

std::string device_architecture(int device_index) {
  mcDeviceProp_t properties {};
  check(mcGetDeviceProperties(&properties, device_index), "mcGetDeviceProperties");
  return std::to_string(properties.major) + std::to_string(properties.minor);
}

int64_t max_dynamic_smem_bytes(int device_index) {
  mcDeviceProp_t properties {};
  check(mcGetDeviceProperties(&properties, device_index), "mcGetDeviceProperties");
  const int64_t reported = static_cast<int64_t>(
      std::max(properties.sharedMemPerBlock, properties.sharedMemPerBlockOptin));
  return std::min(reported, kMacaMaxDynamicSharedMemoryBytes);
}

int64_t max_launch_blocks() {
  // CUDA-compatible gridDim.x limit; the runtime never reaches it in practice.
  return 2147483647;
}

std::string device_capabilities_json() {
  int index = 0;
  std::string arch;
  if (ensure_device(index, arch) != FLAGFFT_SUCCESS) throw std::runtime_error("cannot query current device");
  mcDeviceProp_t props{};
  check(mcGetDeviceProperties(&props, index), "device capabilities");
  // The MACA compiler target pins the warp size (64) and the runtime accepts
  // at most 1024 threads per block; the shared-memory limit is clamped to the
  // amount that mcModuleLaunchKernel actually accepts.
  nlohmann::json result = {
      {           "schema_version",                                                   1},
      {                   "source",                                   "backend_default"},
      {                  "backend",                                      backend_name()},
      {             "device_index",                                               index},
      {              "device_name",                                         "MetaX GPU"},
      {              "device_arch",                                                arch},
      {                "warp_size",                                                  64},
      {    "max_threads_per_block",                                                1024},
      {  "shared_memory_per_block", static_cast<int64_t>(max_dynamic_smem_bytes(index))},
      {"max_dynamic_shared_memory", static_cast<int64_t>(max_dynamic_smem_bytes(index))},
      {     "multiprocessor_count",                       props.multiProcessorCount},
      {      "supports_wave_gather",                                             false},
      {         "supports_tle_smem",                                             false}
  };
  return result.dump();
}

void synchronize() {
  ensure_current_context();
  check(mcDeviceSynchronize(), "mcDeviceSynchronize");
}

std::string backend_name() {
  return "maca";
}

std::string triton_target(const std::string &device_arch) {
  // Native C550 capability is 10.2; MetaX Torch/Triton expose the CUDA
  // compatibility target 8.0. Keep the cache key aligned with the compiler.
  (void)device_arch;
  return backend_name() + ":80:64";
}

}  // namespace flagfft::adaptor
