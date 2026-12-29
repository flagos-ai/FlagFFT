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

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace flagfft::adaptor {

bool supports_graph_replay() { return true; }
namespace {

void check(hipError_t result, const std::string &context) {
  if (result == hipSuccess) {
    return;
  }
  std::ostringstream out;
  out << context << " failed";
  const char *name = hipGetErrorName(result);
  const char *message = hipGetErrorString(result);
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

hipStream_t as_stream(StreamHandle stream) {
  return reinterpret_cast<hipStream_t>(stream);
}

hipEvent_t as_event(void *event) {
  return reinterpret_cast<hipEvent_t>(event);
}

hipGraph_t as_graph(void *graph) {
  return reinterpret_cast<hipGraph_t>(graph);
}

hipGraphExec_t as_graph_exec(void *exec) {
  return reinterpret_cast<hipGraphExec_t>(exec);
}

int ensure_current_device() {
  int device = 0;
  check(hipGetDevice(&device), "hipGetDevice");
  return device;
}

hipDeviceProp_t device_properties(int device_index) {
  hipDeviceProp_t properties {};
  check(hipGetDeviceProperties(&properties, device_index), "hipGetDeviceProperties");
  return properties;
}

std::string architecture_from_properties(const hipDeviceProp_t &properties) {
  std::string arch(properties.gcnArchName);
  const std::size_t suffix = arch.find(':');
  if (suffix != std::string::npos) {
    arch.resize(suffix);
  }
  return arch;
}

}  // namespace

ContextKey current_context_key() {
  return {static_cast<std::uintptr_t>(ensure_current_device())};
}

bool bind_context(ContextKey context) noexcept {
  return hipSetDevice(static_cast<int>(context.handle)) == hipSuccess;
}

bool has_native_stream_id() noexcept { return true; }

bool try_stream_id(StreamHandle stream, std::uint64_t &id) noexcept {
  unsigned long long native = 0;
  if (hipStreamGetId(as_stream(stream), &native) != hipSuccess) return false;
  id = native;
  return true;
}

bool can_reuse_stream_scratch(StreamHandle stream) noexcept {
  hipStreamCaptureStatus status;
  return hipStreamIsCapturing(as_stream(stream), &status) == hipSuccess &&
         status == hipStreamCaptureStatusNone;
}

bool has_native_ordered_memory_pool() noexcept { return true; }

bool supports_ordered_memory() {
  ensure_current_device();
  int device = 0;
  int supported = 0;
  return hipGetDevice(&device) == hipSuccess &&
         hipDeviceGetAttribute(&supported, hipDeviceAttributeMemoryPoolsSupported, device) ==
             hipSuccess && supported != 0;
}

void Memory::allocate_ordered(std::size_t bytes, StreamHandle stream) {
  if (ptr_ != 0) throw std::logic_error("ordered allocation requires an empty buffer");
  void *ptr = nullptr;
  check(hipMallocAsync(&ptr, bytes, as_stream(stream)), "hipMallocAsync");
  ptr_ = reinterpret_cast<DevicePtr>(ptr);
  bytes_ = bytes;
}

void Memory::release_ordered(StreamHandle stream) {
  if (ptr_ == 0) return;
  check(hipFreeAsync(as_device_ptr(ptr_), as_stream(stream)), "hipFreeAsync");
  ptr_ = 0;
  bytes_ = 0;
}

void Memory::zero_ordered(StreamHandle stream) {
  check(hipMemsetAsync(as_device_ptr(ptr_), 0, bytes_, as_stream(stream)), "hipMemsetAsync");
}

StreamHandle retirement_stream() {
  ensure_current_device();
  int device = 0;
  check(hipGetDevice(&device), "hipGetDevice(retirement)");

  // The device queue outlives any plan using it. Stream destruction may wait
  // for submitted frees, so it is deliberately outside plan destruction.
  static std::mutex mutex;
  static std::unordered_map<int, hipStream_t> streams;
  std::lock_guard<std::mutex> lock(mutex);
  if (const auto it = streams.find(device); it != streams.end()) {
    return reinterpret_cast<StreamHandle>(it->second);
  }
  hipStream_t stream = nullptr;
  check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreate(retirement)");
  streams.emplace(device, stream);
  return reinterpret_cast<StreamHandle>(stream);
}

CompletionEvent::CompletionEvent() {
  hipEvent_t event = nullptr;
  check(hipEventCreateWithFlags(&event, hipEventDisableTiming | hipEventReleaseToDevice),
        "hipEventCreate(completion)");
  event_ = reinterpret_cast<void *>(event);
}

CompletionEvent::~CompletionEvent() {
  if (event_) (void)hipEventDestroy(as_event(event_));
}

void CompletionEvent::record(StreamHandle stream) {
  check(hipEventRecord(as_event(event_), as_stream(stream)), "hipEventRecord(completion)");
  recorded_ = true;
}

void CompletionEvent::wait_on(StreamHandle stream) const {
  if (recorded_) {
    check(hipStreamWaitEvent(as_stream(stream), as_event(event_), 0), "hipStreamWaitEvent(completion)");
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
  ensure_current_device();
  void *ptr = nullptr;
  check(hipMalloc(&ptr, bytes), "hipMalloc");
  ptr_ = reinterpret_cast<DevicePtr>(ptr);
  bytes_ = bytes;
}

void Memory::reset() {
  if (ptr_ != 0) {
    (void)hipFree(as_device_ptr(ptr_));
    ptr_ = 0;
    bytes_ = 0;
  }
}

DevicePtr Memory::get() const noexcept {
  return ptr_;
}

void *Memory::data() const noexcept {
  return as_device_ptr(ptr_);
}

std::size_t Memory::size() const noexcept {
  return bytes_;
}

void Memory::copy_from_host(const void *source, std::size_t bytes) {
  if (bytes > bytes_) {
    throw std::runtime_error("host-to-device copy exceeds allocation");
  }
  if (bytes > 0) {
    check(hipMemcpy(data(), source, bytes, hipMemcpyHostToDevice), "hipMemcpy(HtoD)");
  }
}

void Memory::copy_to_host(void *destination, std::size_t bytes) const {
  if (bytes > bytes_) {
    throw std::runtime_error("device-to-host copy exceeds allocation");
  }
  if (bytes > 0) {
    check(hipMemcpy(destination, data(), bytes, hipMemcpyDeviceToHost), "hipMemcpy(DtoH)");
  }
}

void Memory::copy_from_device(const Memory &source, std::size_t bytes) {
  if (bytes > bytes_ || bytes > source.bytes_) {
    throw std::runtime_error("device-to-device copy exceeds allocation");
  }
  if (bytes > 0) {
    check(hipMemcpy(data(), source.data(), bytes, hipMemcpyDeviceToDevice), "hipMemcpy(DtoD)");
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

void copy_device_to_device(DevicePtr destination,
                           DevicePtr source,
                           std::size_t bytes,
                           StreamHandle stream) {
  if (bytes == 0) {
    return;
  }
  ensure_current_device();
  check(hipMemcpyAsync(as_device_ptr(destination),
                       as_device_ptr(source),
                       bytes,
                       hipMemcpyDeviceToDevice,
                       as_stream(stream)),
        "hipMemcpyAsync(DtoD)");
}

Stream::Stream() {
  ensure_current_device();
  hipStream_t stream = nullptr;
  check(hipStreamCreate(&stream), "hipStreamCreate");
  stream_ = reinterpret_cast<StreamHandle>(stream);
}

Stream::~Stream() {
  if (stream_ != nullptr) {
    (void)hipStreamDestroy(as_stream(stream_));
  }
}

StreamHandle Stream::get() const noexcept {
  return stream_;
}

void Stream::sync() {
  check(hipStreamSynchronize(as_stream(stream_)), "hipStreamSynchronize");
}

CudaGraph::~CudaGraph() {
  if (exec_ != nullptr) {
    (void)hipGraphExecDestroy(as_graph_exec(exec_));
  }
  if (graph_ != nullptr) {
    (void)hipGraphDestroy(as_graph(graph_));
  }
}

bool CudaGraph::can_probe_ordered_replay() noexcept { return true; }

void CudaGraph::begin_capture(StreamHandle stream) {
  ensure_current_device();
  check(hipStreamBeginCapture(as_stream(stream), hipStreamCaptureModeRelaxed),
        "hipStreamBeginCapture");
}

void CudaGraph::end_capture(StreamHandle stream) {
  finish_capture(stream, nullptr);
}

void CudaGraph::end_capture(StreamHandle stream, CompletionEvent &completion) {
  finish_capture(stream, &completion);
}

std::uint64_t CudaGraph::stream_id(StreamHandle stream) {
  unsigned long long id = 0;
  check(hipStreamGetId(as_stream(stream), &id), "hipStreamGetId");
  return id;
}

void CudaGraph::finish_capture(StreamHandle stream, CompletionEvent *completion) {
  ensure_current_device();
  hipGraph_t graph = nullptr;
  check(hipStreamEndCapture(as_stream(stream), &graph), "hipStreamEndCapture");
  graph_ = reinterpret_cast<void *>(graph);
  if (completion) {
    std::size_t count = 0;
    check(hipGraphGetNodes(graph, nullptr, &count), "hipGraphGetNodes");
    std::vector<hipGraphNode_t> dependencies(count);
    check(hipGraphGetNodes(graph, dependencies.data(), &count), "hipGraphGetNodes");
    hipGraphNode_t marker = nullptr;
    check(hipGraphAddEventRecordNode(&marker, graph, dependencies.data(), count,
                                    as_event(completion->event_)), "hipGraphAddEventRecordNode");
  }
  hipGraphExec_t exec = nullptr;
  check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "hipGraphInstantiate");
  exec_ = reinterpret_cast<void *>(exec);
  check(hipGraphDestroy(graph), "hipGraphDestroy");
  graph_ = nullptr;
}

void CudaGraph::launch(StreamHandle stream) {
  ensure_current_device();
  if (exec_ == nullptr) {
    throw std::runtime_error("CudaGraph::launch called before end_capture");
  }
  check(hipGraphLaunch(as_graph_exec(exec_), as_stream(stream)), "hipGraphLaunch");
}

void CudaGraph::launch(StreamHandle stream, CompletionEvent &completion) {
  launch(stream);
  completion.recorded_ = true;
}

bool CudaGraph::valid() const noexcept {
  return exec_ != nullptr;
}

EventTimer::EventTimer() {
  ensure_current_device();
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  check(hipEventCreate(&start), "hipEventCreate(start)");
  try {
    check(hipEventCreate(&stop), "hipEventCreate(stop)");
  } catch (...) {
    (void)hipEventDestroy(start);
    throw;
  }
  start_ = reinterpret_cast<void *>(start);
  stop_ = reinterpret_cast<void *>(stop);
}

EventTimer::~EventTimer() {
  if (start_ != nullptr) {
    (void)hipEventDestroy(as_event(start_));
  }
  if (stop_ != nullptr) {
    (void)hipEventDestroy(as_event(stop_));
  }
}

void EventTimer::start(StreamHandle stream) {
  check(hipEventRecord(as_event(start_), as_stream(stream)), "hipEventRecord(start)");
}

void EventTimer::stop(StreamHandle stream) {
  check(hipEventRecord(as_event(stop_), as_stream(stream)), "hipEventRecord(stop)");
}

float EventTimer::elapsed_ms() {
  check(hipEventSynchronize(as_event(stop_)), "hipEventSynchronize(stop)");
  float milliseconds = 0.0F;
  check(hipEventElapsedTime(&milliseconds, as_event(start_), as_event(stop_)),
        "hipEventElapsedTime");
  return milliseconds;
}

flagfftResult ensure_device(int &device_index, std::string &device_arch) {
  try {
    device_index = ensure_current_device();
    device_arch = device_architecture(device_index);
    return FLAGFFT_SUCCESS;
  } catch (const std::exception &) {
    return FLAGFFT_INVALID_DEVICE;
  }
}

int device_count() {
  int count = 0;
  check(hipGetDeviceCount(&count), "hipGetDeviceCount");
  return count;
}

std::string device_architecture(int device_index) {
  return architecture_from_properties(device_properties(device_index));
}

int64_t max_dynamic_smem_bytes(int device_index) {
  constexpr int64_t fallback = 48 * 1024;
  try {
    const hipDeviceProp_t properties = device_properties(device_index);
    const int64_t reported = static_cast<int64_t>(properties.sharedMemPerBlock);
    return reported > 0 ? reported : fallback;
  } catch (const std::exception &) {
    return fallback;
  }
}

int64_t max_launch_blocks() {
  return 2147483647;
}

void synchronize() {
  ensure_current_device();
  check(hipDeviceSynchronize(), "hipDeviceSynchronize");
}

std::string backend_name() {
  return "hcu";
}

std::string triton_target(const std::string &device_arch) {
  std::string arch = device_arch;
  const std::size_t suffix = arch.find(':');
  if (suffix != std::string::npos) {
    arch.resize(suffix);
  }
  return backend_name() + ":" + arch + ":64";
}

std::string device_capabilities_json() {
  int index = 0;
  std::string arch;
  if (ensure_device(index, arch) != FLAGFFT_SUCCESS) {
    throw std::runtime_error("cannot query current device");
  }
  const hipDeviceProp_t properties = device_properties(index);
  const auto shared_memory = properties.sharedMemPerBlock > 0
      ? static_cast<int64_t>(properties.sharedMemPerBlock) : 65536;
  nlohmann::json result = {
      {"schema_version", 1},
      {"source", "driver_query"},
      {"backend", backend_name()},
      {"device_index", index},
      {"device_name", properties.name},
      {"device_arch", arch},
      {"warp_size", properties.warpSize > 0 ? properties.warpSize : 64},
      {"max_threads_per_block", properties.maxThreadsPerBlock > 0 ? properties.maxThreadsPerBlock : 1024},
      {"shared_memory_per_block", shared_memory},
      {"max_dynamic_shared_memory", shared_memory},
      {"multiprocessor_count", properties.multiProcessorCount > 0 ? properties.multiProcessorCount : 60},
      {"supports_wave_gather", true},
      {"supports_tle_smem", true},
      {"register_file_bytes_per_thread", 128},
      {"supports_fp64", true},
      {"supports_packed_u64_io", true},
      {"supports_fast_trig", false},
      {"supports_smem_swizzle", true},
      {"supports_grouped_volume_exchange", true},
      {"prefer_static_axis_submission", true},
      {"supports_matrix_unit", false},
      {"preferred_num_stages", 1},
  };
  return result.dump();
}

}  // namespace flagfft::adaptor
