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

#include <acl/acl.h>
#include <acl/acl_rt.h>

#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace flagfft::adaptor {

// The graph API does not provide an event-record node.
bool supports_graph_replay() { return false; }
namespace {

  void check(aclError result, const std::string &context) {
    if (result == ACL_SUCCESS) {
      return;
    }
    std::ostringstream out;
    out << context << " failed (aclError " << static_cast<int>(result) << ")";
    const char *message = aclGetRecentErrMsg();
    if (message != nullptr && *message != '\0') {
      out << ": " << message;
    }
    throw std::runtime_error(out.str());
  }

  aclrtStream as_stream(StreamHandle stream) {
    return reinterpret_cast<aclrtStream>(stream);
  }

  aclrtEvent as_event(void *event) {
    return reinterpret_cast<aclrtEvent>(event);
  }

  void ensure_acl() {
    static std::once_flag init_once;
    static aclError init_result = ACL_SUCCESS;
    std::call_once(init_once, [] { init_result = aclInit(nullptr); });
    if (init_result != ACL_SUCCESS && init_result != ACL_ERROR_REPEAT_INITIALIZE) {
      check(init_result, "aclInit");
    }
  }

  int ensure_current_device() {
    ensure_acl();
    int32_t device = -1;
    aclError result = aclrtGetDevice(&device);
    if (result != ACL_SUCCESS || device < 0) {
      check(aclrtSetDevice(0), "aclrtSetDevice(0)");
      check(aclrtGetDevice(&device), "aclrtGetDevice");
    }
    return static_cast<int>(device);
  }

  aclrtStream current_stream(StreamHandle stream) {
    if (stream != nullptr) return as_stream(stream);
    aclrtStream fallback = nullptr;
    check(aclrtCtxGetCurrentDefaultStream(&fallback), "aclrtCtxGetCurrentDefaultStream");
    return fallback;
  }

  class OrderedPool {
   public:
    struct Block {
      OrderedPool &pool;
      void *ptr = nullptr;
      aclrtEvent event = nullptr;
      bool retired = false;
    };

    explicit OrderedPool(aclrtContext context) : context_(context) {}

    aclrtStream retirement_stream() {
      std::lock_guard lock(mutex_);
      if (retirement_ == nullptr) check(aclrtCreateStream(&retirement_), "aclrtCreateStream(retirement)");
      return retirement_;
    }

    Block &allocate(std::size_t bytes, aclrtStream stream) {
      if (bytes > kBudget) throw std::bad_alloc();
      const auto size = std::bit_ceil(bytes);
      std::unique_lock lock(mutex_);
      // Prefer the smallest compatible retired block. The device wait is
      // required even if the previous owner retired it on a different stream.
      auto fit = blocks_.lower_bound(size);
      while (fit != blocks_.end() && !fit->second.retired) ++fit;
      if (fit != blocks_.end() &&
          (fit->first <= size * 2 || reserved_ + size > kBudget || blocks_.size() >= kMaxBlocks)) {
        auto &block = fit->second;
        check(aclrtStreamWaitEvent(stream, block.event), "aclrtStreamWaitEvent(ordered reuse)");
        block.retired = false;
        return block;
      }

      if (reserved_ + size > kReclaimThreshold || blocks_.size() >= 3 * kMaxBlocks / 4) {
        request_reclamation();
      }
      if (reserved_ + size > kBudget || blocks_.size() >= kMaxBlocks) throw std::bad_alloc();

      auto entry = blocks_.emplace(size, Block{*this});
      auto &block = entry->second;
      reserved_ += size;
      lock.unlock();

      try {
        // Extended events retain the recording generation for queued waits.
        check(aclrtCreateEventExWithFlag(&block.event, ACL_EVENT_SYNC), "aclrtCreateEventExWithFlag(ordered)");
        check(aclrtMalloc(&block.ptr, size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(ordered)");
      } catch (...) {
        if (block.event) (void)aclrtDestroyEvent(block.event);
        lock.lock();
        reserved_ -= size;
        blocks_.erase(entry);
        throw;
      }
      return block;
    }

    void release(Block &block, aclrtStream stream) {
      check(aclrtRecordEvent(block.event, stream), "aclrtRecordEvent(ordered retirement)");
      std::lock_guard lock(mutex_);
      block.retired = true;
      if (reclaim_) wake_.notify_one();
    }

   private:
    static constexpr std::size_t kBudget = 1024 * 1024 * 1024;
    static constexpr std::size_t kReclaimThreshold = 3 * kBudget / 4;
    static constexpr std::size_t kMaxBlocks = 4096;

    void request_reclamation() {
      if (!worker_.joinable()) {
        worker_ = std::jthread([this](std::stop_token stop) { reclaim_completed(stop); });
      }
      reclaim_ = true;
      wake_.notify_one();
    }

    void reclaim_completed(std::stop_token stop) {
      if (aclrtSetCurrentContext(context_) != ACL_SUCCESS) return;
      std::unique_lock lock(mutex_);
      while (wake_.wait(lock, stop, [this] { return reclaim_; }) && !stop.stop_requested()) {
        bool waiting = false;
        for (auto it = blocks_.begin(); it != blocks_.end() && !stop.stop_requested();) {
          const auto &block = it->second;
          if (!block.retired) {
            ++it;
            continue;
          }
          aclrtEventRecordedStatus status;
          if (aclrtQueryEventStatus(block.event, &status) != ACL_SUCCESS ||
              status != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
            waiting = true;
            ++it;
            continue;
          }

          // Keep the bytes charged until the worker finishes freeing them.
          // Execution and retirement threads never call aclrtFree here.
          auto entry = blocks_.extract(it);
          lock.unlock();
          const auto result = aclrtFree(entry.mapped().ptr);
          if (result == ACL_SUCCESS) (void)aclrtDestroyEvent(entry.mapped().event);
          lock.lock();
          if (result == ACL_SUCCESS) {
            reserved_ -= entry.key();
          } else {
            // Quarantine a failed free while retaining its budget charge.
            entry.mapped().retired = false;
            blocks_.insert(std::move(entry));
          }
          it = blocks_.begin();
        }
        if (waiting) {
          wake_.wait_for(lock, std::chrono::milliseconds(10));
        } else {
          reclaim_ = false;
        }
      }
    }

    aclrtContext context_;
    std::mutex mutex_;
    std::condition_variable_any wake_;
    std::multimap<std::size_t, Block> blocks_;
    std::size_t reserved_ = 0;
    aclrtStream retirement_ = nullptr;
    bool reclaim_ = false;
    std::jthread worker_;
  };

  OrderedPool &current_pool() {
    ensure_current_device();
    aclrtContext context = nullptr;
    check(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext(ordered memory)");
    static std::mutex mutex;
    static std::unordered_map<aclrtContext, std::unique_ptr<OrderedPool>> pools;
    std::lock_guard lock(mutex);
    auto &pool = pools[context];
    if (!pool) pool = std::make_unique<OrderedPool>(context);
    return *pool;
  }

}  // namespace

bool supports_ordered_memory() { return true; }

void Memory::allocate_ordered(std::size_t bytes, StreamHandle stream) {
  if (ptr_ != 0) throw std::logic_error("ordered allocation requires an empty buffer");
  if (bytes == 0) return;
  auto &pool = current_pool();
  auto &block = pool.allocate(bytes, current_stream(stream));
  ordered_block_ = &block;
  ptr_ = reinterpret_cast<DevicePtr>(block.ptr);
  bytes_ = bytes;
}

void Memory::release_ordered(StreamHandle stream) {
  if (ptr_ == 0) return;
  if (!ordered_block_) throw std::logic_error("ordered release requires an ordered allocation");
  auto &block = *static_cast<OrderedPool::Block *>(ordered_block_);
  block.pool.release(block, current_stream(stream));
  ordered_block_ = nullptr;
  ptr_ = 0;
  bytes_ = 0;
}

void Memory::zero_ordered(StreamHandle stream) {
  if (bytes_ == 0) return;
  check(aclrtMemsetAsync(data(), bytes_, 0, bytes_, current_stream(stream)), "aclrtMemsetAsync");
}

StreamHandle retirement_stream() {
  return reinterpret_cast<StreamHandle>(current_pool().retirement_stream());
}

CompletionEvent::CompletionEvent() {
  ensure_current_device();
  aclrtEvent event = nullptr;
  check(aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC), "aclrtCreateEventExWithFlag(completion)");
  event_ = event;
}

CompletionEvent::~CompletionEvent() {
  if (event_) (void)aclrtDestroyEvent(as_event(event_));
}

void CompletionEvent::record(StreamHandle stream) {
  check(aclrtRecordEvent(as_event(event_), current_stream(stream)), "aclrtRecordEvent(completion)");
  recorded_ = true;
}

void CompletionEvent::wait_on(StreamHandle stream) const {
  if (recorded_) {
    check(aclrtStreamWaitEvent(current_stream(stream), as_event(event_)), "aclrtStreamWaitEvent(completion)");
  }
}

Memory::Memory(std::size_t bytes) {
  allocate(bytes);
}

Memory::~Memory() {
  reset();
}

Memory::Memory(Memory &&other) noexcept
    : ptr_(other.ptr_), bytes_(other.bytes_), ordered_block_(std::exchange(other.ordered_block_, nullptr)) {
  other.ptr_ = 0;
  other.bytes_ = 0;
}

Memory &Memory::operator=(Memory &&other) noexcept {
  if (this != &other) {
    reset();
    ptr_ = other.ptr_;
    bytes_ = other.bytes_;
    ordered_block_ = std::exchange(other.ordered_block_, nullptr);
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
  check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
  ptr_ = reinterpret_cast<DevicePtr>(ptr);
  bytes_ = bytes;
}

void Memory::reset() {
  // An ordered block without a retirement marker stays charged to the pool.
  // A failed submission must never fall back to a synchronous free here.
  if (ptr_ != 0 && !ordered_block_) (void)aclrtFree(data());
  ordered_block_ = nullptr;
  ptr_ = 0;
  bytes_ = 0;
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
    check(aclrtMemcpy(data(), bytes_, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(H2D)");
  }
}

void Memory::copy_to_host(void *destination, std::size_t bytes) const {
  if (bytes > bytes_) {
    throw std::runtime_error("device-to-host copy exceeds allocation");
  }
  if (bytes > 0) {
    check(aclrtMemcpy(destination, bytes, data(), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy(D2H)");
  }
}

void Memory::copy_from_device(const Memory &source, std::size_t bytes) {
  if (bytes > bytes_ || bytes > source.bytes_) {
    throw std::runtime_error("device-to-device copy exceeds allocation");
  }
  if (bytes > 0) {
    check(aclrtMemcpy(data(), bytes_, source.data(), bytes, ACL_MEMCPY_DEVICE_TO_DEVICE), "aclrtMemcpy(D2D)");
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
  ensure_current_device();
  aclrtStream copy_stream = as_stream(stream);
  if (stream == nullptr) {
    // A synchronous memcpy is not ordered after kernels queued on the
    // implicit runtime stream. Enqueue the copy on that same stream instead.
    check(aclrtCtxGetCurrentDefaultStream(&copy_stream), "aclrtCtxGetCurrentDefaultStream");
  }
  check(aclrtMemcpyAsync(reinterpret_cast<void *>(destination),
                         bytes,
                         reinterpret_cast<const void *>(source),
                         bytes,
                         ACL_MEMCPY_DEVICE_TO_DEVICE,
                         copy_stream),
        "aclrtMemcpyAsync(D2D)");
}

Stream::Stream() {
  ensure_current_device();
  aclrtStream stream = nullptr;
  check(aclrtCreateStream(&stream), "aclrtCreateStream");
  stream_ = reinterpret_cast<StreamHandle>(stream);
}

Stream::~Stream() {
  if (stream_ != nullptr) {
    aclrtSynchronizeStream(as_stream(stream_));
    aclrtDestroyStream(as_stream(stream_));
  }
}

StreamHandle Stream::get() const noexcept {
  return stream_;
}

void Stream::sync() {
  check(aclrtSynchronizeStream(as_stream(stream_)), "aclrtSynchronizeStream");
}

CudaGraph::~CudaGraph() {
  if (graph_ != nullptr) {
    aclmdlRI discarded = nullptr;
    if (aclmdlRICaptureEnd(as_stream(graph_), &discarded) == ACL_SUCCESS && discarded != nullptr) {
      aclmdlRIDestroy(discarded);
    }
  }
  if (exec_ != nullptr) aclmdlRIDestroy(reinterpret_cast<aclmdlRI>(exec_));
}

bool CudaGraph::can_probe_ordered_replay() noexcept { return false; }

std::uint64_t CudaGraph::stream_id(StreamHandle stream) {
  int32_t id = 0;
  check(aclrtStreamGetId(current_stream(stream), &id), "aclrtStreamGetId");
  return static_cast<std::uint64_t>(id);
}

void CudaGraph::end_capture(StreamHandle, CompletionEvent &) {
  throw std::runtime_error("graph completion nodes are unavailable");
}

void CudaGraph::launch(StreamHandle, CompletionEvent &) {
  throw std::runtime_error("ordered graph replay is unavailable");
}

void CudaGraph::begin_capture(StreamHandle stream) {
  ensure_current_device();
  aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  aclmdlRI active = nullptr;
  check(aclmdlRICaptureGetInfo(as_stream(stream), &status, &active), "aclmdlRICaptureGetInfo");
  if (status != ACL_MODEL_RI_CAPTURE_STATUS_NONE) {
    throw std::runtime_error("NPU stream is already being captured");
  }
  check(aclmdlRICaptureBegin(as_stream(stream), ACL_MODEL_RI_CAPTURE_MODE_RELAXED),
        "aclmdlRICaptureBegin");
  graph_ = stream;
}

void CudaGraph::end_capture(StreamHandle stream) {
  ensure_current_device();
  aclmdlRI model = nullptr;
  check(aclmdlRICaptureEnd(as_stream(stream), &model), "aclmdlRICaptureEnd");
  graph_ = nullptr;
  exec_ = reinterpret_cast<void *>(model);
}

void CudaGraph::launch(StreamHandle stream) {
  ensure_current_device();
  if (exec_ == nullptr) throw std::runtime_error("NPU graph replay requires a captured model");
  check(aclmdlRIExecuteAsync(reinterpret_cast<aclmdlRI>(exec_), as_stream(stream)),
        "aclmdlRIExecuteAsync");
}

bool CudaGraph::valid() const noexcept {
  return exec_ != nullptr;
}

EventTimer::EventTimer() {
  ensure_current_device();
  aclrtEvent start = nullptr;
  aclrtEvent stop = nullptr;
  check(aclrtCreateEvent(&start), "aclrtCreateEvent(start)");
  try {
    check(aclrtCreateEvent(&stop), "aclrtCreateEvent(stop)");
  } catch (...) {
    aclrtDestroyEvent(start);
    throw;
  }
  start_ = reinterpret_cast<void *>(start);
  stop_ = reinterpret_cast<void *>(stop);
}

EventTimer::~EventTimer() {
  if (start_ != nullptr) {
    aclrtDestroyEvent(as_event(start_));
  }
  if (stop_ != nullptr) {
    aclrtDestroyEvent(as_event(stop_));
  }
}

void EventTimer::start(StreamHandle stream) {
  check(aclrtRecordEvent(as_event(start_), as_stream(stream)), "aclrtRecordEvent(start)");
}

void EventTimer::stop(StreamHandle stream) {
  check(aclrtRecordEvent(as_event(stop_), as_stream(stream)), "aclrtRecordEvent(stop)");
}

float EventTimer::elapsed_ms() {
  check(aclrtSynchronizeEvent(as_event(stop_)), "aclrtSynchronizeEvent(stop)");
  float milliseconds = 0.0F;
  check(aclrtEventElapsedTime(&milliseconds, as_event(start_), as_event(stop_)), "aclrtEventElapsedTime");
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
  ensure_acl();
  uint32_t count = 0;
  check(aclrtGetDeviceCount(&count), "aclrtGetDeviceCount");
  return static_cast<int>(count);
}

std::string device_architecture(int device_index) {
  ensure_acl();
  check(aclrtSetDevice(device_index), "aclrtSetDevice");
  const char *soc_name = aclrtGetSocName();
  if (soc_name != nullptr && *soc_name != '\0') {
    return std::string(soc_name);
  }
  const char *override_arch = std::getenv("FLAGFFT_NPU_ARCH");
  if (override_arch != nullptr && *override_arch != '\0') {
    return std::string(override_arch);
  }
  // The current baai-ascend host is an Ascend 910B4 system.  Keep a usable
  // cache/target key if an older ACL runtime does not expose aclrtGetSocName.
  return "Ascend910B4";
}

int64_t max_dynamic_smem_bytes(int) {
  // The initial route is direct DFT and does not use shared memory.  This
  // conservative 192 KiB value also keeps the generic planner from selecting
  // an oversized TLE leaf before the NPU planner gate is expanded.
  return 192 * 1024;
}

int64_t max_launch_blocks() {
  // ACL's rtKernelLaunch accepts blockDim in [1, 65535]; exec nodes split
  // larger grids into chunked launches.
  return 65535;
}

std::string device_capabilities_json() {
  int index = 0;
  std::string arch;
  if (ensure_device(index, arch) != FLAGFFT_SUCCESS) throw std::runtime_error("cannot query current device");
  // libtriton_jit's NPU backend uses WARP_SIZE = 1, so a kernel's num_warps is
  // the literal block dimension. The ACL block dimension is far above the
  // 1..8 warps the planner emits; the shared-memory figures reuse the value
  // the planner already gates NPU leaf selection on.
  constexpr int64_t kMaxThreadsPerBlock = 65535;
  int64_t vector_cores = 1;
  if (aclrtGetDeviceInfo(index, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_cores) != ACL_SUCCESS ||
      vector_cores < 1) {
    vector_cores = 1;
  }
  nlohmann::json result = {
      {           "schema_version",                             1},
      {                   "source",             "backend_default"},
      {                  "backend",                backend_name()},
      {             "device_index",                         index},
      {              "device_name",                  "Ascend NPU"},
      {              "device_arch",                          arch},
      {                "warp_size",                             1},
      {    "max_threads_per_block",           kMaxThreadsPerBlock},
      {       "supports_wave_gather",                         false},
      {          "supports_tle_smem",                         false},
      {  "shared_memory_per_block", max_dynamic_smem_bytes(index)},
      {"max_dynamic_shared_memory", max_dynamic_smem_bytes(index)},
      {     "multiprocessor_count",                  vector_cores}
  };
  return result.dump();
}

void synchronize() {
  ensure_current_device();
  check(aclrtSynchronizeDevice(), "aclrtSynchronizeDevice");
}

std::string backend_name() {
  return "npu";
}

std::string triton_target(const std::string &device_arch) {
  return backend_name() + ":" + device_arch + ":1";
}

}  // namespace flagfft::adaptor
