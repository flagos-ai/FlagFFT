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
#include "flagfft_npu.h"

#include <acl/acl.h>
#include <acl/acl_rt.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <iterator>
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

  constexpr std::size_t kBudget = kSoftwareOrderedPoolBudget;
  constexpr std::size_t kReclaimThreshold = 3 * kBudget / 4;
  constexpr std::size_t kPressureAlignment = 2 * 1024 * 1024;
  constexpr std::size_t kMaxBlocks = 4096;
  constexpr unsigned kMaxAttempts = 3;
  using Clock = std::chrono::steady_clock;

  void pool_error(aclrtContext context, const char *operation, aclError error,
                  std::size_t bytes = 0) noexcept {
    std::fprintf(stderr, "[flagfft] NPU ordered pool context=%p %s aclError=%d bytes=%zu\n",
                 context, operation, static_cast<int>(error), bytes);
  }

  class OrderedBudget {
   public:
    bool reserve(std::size_t bytes) noexcept {
      auto reserved = reserved_.load();
      do {
        if (bytes > kBudget - reserved) return false;
      } while (!reserved_.compare_exchange_weak(reserved, reserved + bytes));

      const auto total = reserved + bytes;
      auto peak = peak_.load();
      while (total > peak && !peak_.compare_exchange_weak(peak, total)) {}
      if (total > peak && logging()) {
        std::fprintf(stderr, "[flagfft] NPU ordered pool global_reserved=%zu peak=%zu limit=%zu\n",
                     total, total, kBudget);
      }
      return true;
    }

    void log_block(aclrtContext context, const char *action, const void *ptr,
                   std::size_t requested, std::size_t bucket) const noexcept {
      if (logging()) {
        std::fprintf(stderr,
                     "[flagfft] NPU ordered pool %s context=%p ptr=%p requested=%zu bucket=%zu "
                     "global_reserved=%zu peak=%zu limit=%zu\n",
                     action, context, ptr, requested, bucket, reserved_.load(), peak_.load(), kBudget);
      }
    }

    void release(std::size_t bytes) noexcept { reserved_.fetch_sub(bytes); }

    void log_drain(aclrtContext context) const noexcept {
      if (logging()) {
        std::fprintf(stderr, "[flagfft] NPU ordered pool drained context=%p global_reserved=%zu peak=%zu\n",
                     context, reserved_.load(), peak_.load());
      }
    }

   private:
    static bool logging() noexcept {
      const char *value = std::getenv("FLAGFFT_NPU_ORDERED_POOL_LOG");
      return value && value[0] == '1' && value[1] == '\0';
    }

    std::atomic<std::size_t> reserved_{0};
    std::atomic<std::size_t> peak_{0};
  };

  class OrderedPool {
   public:
    enum class State { active, retired, ready, reclaim_only, quarantined };

    struct Block {
      OrderedPool &pool;
      std::size_t bytes;
      void *ptr = nullptr;
      aclrtEvent event = nullptr;
      State state = State::active;
      unsigned failures = 0;
      Clock::time_point retry_at{};
    };

    OrderedPool(aclrtContext context, OrderedBudget &budget) : context_(context), budget_(budget) {}

    aclrtStream retirement_stream() {
      std::lock_guard lock(mutex_);
      if (closing_) throw std::logic_error("NPU ordered pool is closing");
      if (retirement_ == nullptr) check(aclrtCreateStream(&retirement_), "aclrtCreateStream(retirement)");
      return retirement_;
    }

    Block &allocate(std::size_t bytes, aclrtStream stream) {
      if (bytes > kBudget) throw std::bad_alloc();
      auto size = std::bit_ceil(bytes);
      const auto compact = std::min(size, (bytes + kPressureAlignment - 1) /
                                         kPressureAlignment * kPressureAlignment);
      std::unique_lock lock(mutex_);
      if (closing_) throw std::logic_error("NPU ordered pool is closing");

      // Keep reuse within the rounded size class. Lending a larger bucket can
      // make the rest of a multi-buffer request exceed the budget even when
      // the requested size classes would fit together.
      if (auto *block = reuse(size, bytes, stream)) return *block;
      if (compact != size) {
        if (auto *block = reuse(compact, bytes, stream)) return *block;
      }
      if (blocks_.size() + freeing_ >= kMaxBlocks || !budget_.reserve(size)) {
        // Avoid losing the remainder of the budget to rounding when several
        // simultaneously live allocations already occupy large buckets.
        size = compact;
        if (!reserve_after_reclaim(size, lock)) {
          budget_.log_block(context_, "denied", nullptr, bytes, size);
          throw std::bad_alloc();
        }
      }

      decltype(blocks_)::iterator entry;
      try {
        entry = blocks_.emplace(size, Block{*this, size});
      } catch (...) {
        budget_.release(size);
        throw;
      }
      reserved_ += size;
      auto &block = entry->second;
      lock.unlock();

      // Extended events retain the recording generation for queued waits.
      auto result = aclrtCreateEventExWithFlag(&block.event, ACL_EVENT_SYNC);
      const char *operation = "aclrtCreateEventExWithFlag(ordered)";
      if (result == ACL_SUCCESS) {
        operation = "aclrtMalloc(ordered)";
        result = aclrtMalloc(&block.ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      }
      if (result != ACL_SUCCESS) {
        lock.lock();
        account_free(block);
        const auto cleanup = block.event ? aclrtDestroyEvent(block.event) : ACL_SUCCESS;
        if (cleanup == ACL_SUCCESS) block.event = nullptr;
        if (block.ptr || block.event) {
          block.state = State::quarantined;
          pool_error(context_, "failed allocation quarantined", result, size);
        } else {
          blocks_.erase(entry);
        }
        check(result, operation);
      }
      budget_.log_block(context_, "allocate", block.ptr, bytes, size);
      return block;
    }

    aclError release(Block &block, aclrtStream stream) {
      const auto recorded = aclrtRecordEvent(block.event, stream);
      auto result = recorded;
      if (recorded != ACL_SUCCESS) {
        pool_error(context_, "record failed, synchronizing retirement stream", recorded, block.bytes);
        aclrtContext context = nullptr;
        if (aclrtGetCurrentContext(&context) == ACL_SUCCESS && context == context_) {
          result = aclrtSynchronizeStream(stream);
        }
      }

      std::lock_guard lock(mutex_);
      if (result != ACL_SUCCESS) {
        block.state = State::quarantined;
        pool_error(context_, "retirement quarantined until context drain", result, block.bytes);
      } else {
        block.state = recorded == ACL_SUCCESS ? State::retired : State::ready;
        budget_.log_block(context_, "retire", block.ptr, 0, block.bytes);
      }
      if (reclaim_ || reserved_ >= kReclaimThreshold || blocks_.size() >= 3 * kMaxBlocks / 4) {
        start_reclamation_locked();
      }
      return result;
    }

    void abandon(Block &block) noexcept {
      std::lock_guard lock(mutex_);
      block.state = State::quarantined;
      pool_error(context_, "missing retirement marker, quarantined until context drain", ACL_SUCCESS, block.bytes);
    }

    void request_reclamation() noexcept {
      std::lock_guard lock(mutex_);
      start_reclamation_locked();
    }

    flagfftResult drain() noexcept {
      std::lock_guard drain_lock(drain_mutex_);
      {
        std::lock_guard lock(mutex_);
        for (const auto &[size, block] : blocks_) {
          if (block.state == State::active) {
            pool_error(context_, "drain blocked by live allocation", ACL_SUCCESS, size);
            return FLAGFFT_INVALID_VALUE;
          }
        }
        closing_ = true;
      }
      stop_worker();
      if (blocks_.empty() && !retirement_) return FLAGFFT_SUCCESS;

      auto result = aclrtSynchronizeDevice();
      if (result != ACL_SUCCESS) {
        pool_error(context_, "context drain synchronization failed", result);
        return FLAGFFT_SETUP_FAILED;
      }
      // No active owners remain and the worker has stopped. Closing the pool
      // blocks new allocations and retirement-stream lookups during cleanup.
      for (auto it = blocks_.begin(); it != blocks_.end();) {
        const auto status = free_block(it->second);
        account_free(it->second);
        if (status == ACL_SUCCESS) {
          it = blocks_.erase(it);
        } else {
          result = status;
          pool_error(context_, "context drain block cleanup failed", status, it->first);
          ++it;
        }
      }
      if (retirement_) {
        const auto status = aclrtDestroyStream(retirement_);
        if (status == ACL_SUCCESS) {
          retirement_ = nullptr;
        } else {
          result = status;
          pool_error(context_, "context drain stream destruction failed", status);
        }
      }
      return result == ACL_SUCCESS ? FLAGFFT_SUCCESS : FLAGFFT_SETUP_FAILED;
    }

    void stop_worker() noexcept {
      if (worker_.joinable()) {
        worker_.request_stop();
        worker_.join();
      }
    }

   private:
    Block *reuse(std::size_t size, std::size_t bytes, aclrtStream stream) {
      const auto [first, last] = blocks_.equal_range(size);
      for (auto fit = first; fit != last; ++fit) {
        auto &block = fit->second;
        if (block.state == State::retired) {
          check(aclrtStreamWaitEvent(stream, block.event), "aclrtStreamWaitEvent(ordered reuse)");
        } else if (block.state != State::ready || !block.ptr) {
          continue;
        }
        block.state = State::active;
        block.failures = 0;
        block.retry_at = {};
        budget_.log_block(context_, "reuse", block.ptr, bytes, size);
        return &block;
      }
      return nullptr;
    }

    void uncharge(std::size_t bytes) noexcept {
      reserved_ -= bytes;
      budget_.release(bytes);
    }

    aclError free_block(Block &block) noexcept {
      if (block.ptr) {
        const auto result = aclrtFree(block.ptr);
        if (result != ACL_SUCCESS) return result;
        block.ptr = nullptr;
        // The caller may free outside the pool lock. Account for the bytes
        // after reacquiring it.
      }
      if (!block.event) return ACL_SUCCESS;
      const auto result = aclrtDestroyEvent(block.event);
      if (result == ACL_SUCCESS) block.event = nullptr;
      return result;
    }

    void account_free(Block &block) noexcept {
      if (!block.ptr && block.bytes) {
        uncharge(block.bytes);
        block.bytes = 0;
      }
    }

    bool reserve_after_reclaim(std::size_t size, std::unique_lock<std::mutex> &lock) {
      const auto reserve = [&] {
        return blocks_.size() + freeing_ < kMaxBlocks && budget_.reserve(size);
      };
      if (reserve()) return true;
      // The worker frees outside the mutex and uncharges on return. Let it
      // publish that credit before deciding which buckets are still needed.
      if (freeing_) {
        freed_.wait(lock, [this] { return !freeing_; });
        if (closing_) throw std::logic_error("NPU ordered pool is closing");
        if (reserve()) return true;
      }
      // Prefer completed retirements. Only wait on a device event under
      // pressure, and only for a block that a plan has already released.
      return reclaim_and_reserve(reserve, false) || reclaim_and_reserve(reserve, true);
    }

    template <typename Reserve>
    bool reclaim_and_reserve(Reserve reserve, bool wait) {
      for (auto next = blocks_.end(); next != blocks_.begin();) {
        auto entry = std::prev(next);
        auto &block = entry->second;
        bool completed = block.state == State::ready;
        if (block.state == State::retired) {
          if (wait) {
            const auto status = aclrtSynchronizeEvent(block.event);
            completed = status == ACL_SUCCESS;
            if (!completed) pool_error(context_, "pressure retirement wait failed", status, block.bytes);
          } else {
            aclrtEventRecordedStatus status;
            completed = aclrtQueryEventStatus(block.event, &status) == ACL_SUCCESS &&
                        status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
          }
        }
        if (!completed) {
          next = entry;
          continue;
        }

        const auto bytes = block.bytes;
        const auto result = free_block(block);
        account_free(block);
        if (bytes != block.bytes) budget_.log_block(context_, "evict", nullptr, 0, bytes);
        if (result == ACL_SUCCESS) {
          blocks_.erase(entry);
        } else {
          next = entry;
          block.state = State::reclaim_only;
          retry(block, result, "pressure cleanup failed");
          start_reclamation_locked();
        }
        if (reserve()) return true;
      }
      return false;
    }

    void start_reclamation_locked() noexcept {
      if (closing_ || blocks_.empty()) return;
      if (!running_) {
        if (bind_failures_ >= kMaxAttempts || Clock::now() < bind_retry_at_) return;
        if (worker_.joinable()) worker_.join();
        try {
          worker_ = std::jthread([this](std::stop_token stop) { reclaim_completed(stop); });
          running_ = true;
        } catch (const std::exception &e) {
          std::fprintf(stderr, "[flagfft] NPU ordered pool worker startup: %s\n", e.what());
          bind_retry_at_ = Clock::now() + std::chrono::milliseconds(100);
          return;
        }
      }
      reclaim_ = true;
      wake_.notify_one();
    }

    void retry(Block &block, aclError result, const char *operation) noexcept {
      ++block.failures;
      if (block.failures >= kMaxAttempts) {
        block.state = State::quarantined;
        pool_error(context_, "reclamation retries exhausted, quarantined until context drain", result, block.bytes);
      } else {
        block.retry_at = Clock::now() + std::chrono::milliseconds(10 << block.failures);
        pool_error(context_, operation, result, block.bytes);
      }
    }

    void reclaim_completed(std::stop_token stop) {
      const auto bound = aclrtSetCurrentContext(context_);
      std::unique_lock lock(mutex_);
      if (bound != ACL_SUCCESS) {
        ++bind_failures_;
        bind_retry_at_ = Clock::now() + std::chrono::milliseconds(50 << bind_failures_);
        pool_error(context_, "worker context binding failed", bound);
        running_ = false;
        return;
      }
      bind_failures_ = 0;
      while (wake_.wait(lock, stop, [this] { return reclaim_; }) && !stop.stop_requested()) {
        bool waiting = false;
        for (auto it = blocks_.begin(); it != blocks_.end() && !stop.stop_requested();) {
          auto &block = it->second;
          if (block.state == State::active || block.state == State::quarantined) {
            ++it;
            continue;
          }
          if (Clock::now() < block.retry_at) {
            waiting = true;
            ++it;
            continue;
          }
          if (block.state == State::retired) {
            aclrtEventRecordedStatus status;
            const auto result = aclrtQueryEventStatus(block.event, &status);
            if (result != ACL_SUCCESS) {
              retry(block, result, "event query failed");
              waiting |= block.state != State::quarantined;
              ++it;
              continue;
            }
            if (status != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
              waiting = true;
              ++it;
              continue;
            }
            block.state = State::ready;
            block.failures = 0;
          }

          auto entry = blocks_.extract(it);
          freeing_ = 1;
          lock.unlock();
          const auto result = free_block(entry.mapped());
          lock.lock();
          const auto bytes = entry.mapped().bytes;
          account_free(entry.mapped());
          if (bytes != entry.mapped().bytes) budget_.log_block(context_, "reclaim", nullptr, 0, bytes);
          freeing_ = 0;
          freed_.notify_all();
          if (result != ACL_SUCCESS) {
            // A failed free has ambiguous pointer state. Never hand it out.
            entry.mapped().state = State::reclaim_only;
            retry(entry.mapped(), result, "block cleanup failed");
            waiting |= entry.mapped().state != State::quarantined;
            blocks_.insert(std::move(entry));
          }
          it = blocks_.begin();
        }
        if (waiting) {
          wake_.wait_for(lock, stop, std::chrono::milliseconds(10), [] { return false; });
        } else {
          reclaim_ = false;
        }
      }
    }

    aclrtContext context_;
    OrderedBudget &budget_;
    std::mutex mutex_;
    std::mutex drain_mutex_;
    std::condition_variable_any wake_;
    std::condition_variable freed_;
    std::multimap<std::size_t, Block> blocks_;
    std::size_t reserved_ = 0;
    std::size_t freeing_ = 0;
    aclrtStream retirement_ = nullptr;
    bool closing_ = false;
    bool reclaim_ = false;
    bool running_ = false;
    unsigned bind_failures_ = 0;
    Clock::time_point bind_retry_at_{};
    std::jthread worker_;
  };

  class OrderedPools {
   public:
    ~OrderedPools() {
      if (pools_.empty()) return;
      aclrtContext previous = nullptr;
      (void)aclrtGetCurrentContext(&previous);
      for (const auto &[context, pool] : pools_) {
        const auto result = aclrtSetCurrentContext(context);
        if (result == ACL_SUCCESS) {
          if (pool->drain() == FLAGFFT_SUCCESS) budget_.log_drain(context);
        } else {
          pool_error(context, "exit context binding failed", result);
        }
        pool->stop_worker();
      }
      if (previous) (void)aclrtSetCurrentContext(previous);
    }

    std::shared_ptr<OrderedPool> get(aclrtContext context) {
      std::lock_guard lock(mutex_);
      auto it = pools_.find(context);
      if (it != pools_.end()) return it->second;
      auto pool = std::make_shared<OrderedPool>(context, budget_);
      pools_.emplace(context, pool);
      return pool;
    }

    void request_reclamation() noexcept {
      std::lock_guard lock(mutex_);
      for (const auto &[context, pool] : pools_) pool->request_reclamation();
    }

    flagfftResult drain(aclrtContext context) noexcept {
      std::shared_ptr<OrderedPool> pool;
      {
        std::lock_guard lock(mutex_);
        auto it = pools_.find(context);
        if (it == pools_.end()) return FLAGFFT_SUCCESS;
        pool = it->second;
      }
      const auto result = pool->drain();
      if (result == FLAGFFT_SUCCESS) {
        std::lock_guard lock(mutex_);
        auto it = pools_.find(context);
        if (it != pools_.end() && it->second == pool) {
          pools_.erase(it);
          budget_.log_drain(context);
        }
      }
      return result;
    }

   private:
    OrderedBudget budget_;
    std::mutex mutex_;
    std::unordered_map<aclrtContext, std::shared_ptr<OrderedPool>> pools_;
  };

  OrderedPools &ordered_pools() {
    static OrderedPools pools;
    return pools;
  }

  std::shared_ptr<OrderedPool> current_pool() {
    ensure_current_device();
    aclrtContext context = nullptr;
    check(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext(ordered memory)");
    return ordered_pools().get(context);
  }

}  // namespace

ContextKey current_context_key() {
  ensure_current_device();
  aclrtContext context = nullptr;
  check(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext(constants)");
  if (!context) throw std::runtime_error("expected a current context");
  return {reinterpret_cast<std::uintptr_t>(context)};
}

bool bind_context(ContextKey context) noexcept {
  return aclrtSetCurrentContext(reinterpret_cast<aclrtContext>(context.handle)) == ACL_SUCCESS;
}

// The SDK provides a stream number, with no lifetime-unique identity guarantee.
bool has_native_stream_id() noexcept { return false; }

bool try_stream_id(StreamHandle, std::uint64_t &) noexcept { return false; }

bool can_reuse_stream_scratch(StreamHandle) noexcept { return false; }

bool has_native_ordered_memory_pool() noexcept { return false; }

bool supports_ordered_memory() { return true; }

void Memory::allocate_ordered(std::size_t bytes, StreamHandle stream) {
  if (ptr_ != 0) throw std::logic_error("ordered allocation requires an empty buffer");
  if (bytes == 0) return;
  auto pool = current_pool();
  try {
    auto &block = pool->allocate(bytes, current_stream(stream));
    ordered_block_ = &block;
    ptr_ = reinterpret_cast<DevicePtr>(block.ptr);
    bytes_ = bytes;
  } catch (const std::bad_alloc &) {
    ordered_pools().request_reclamation();
    throw;
  }
}

void Memory::release_ordered(StreamHandle stream) {
  if (ptr_ == 0) return;
  if (!ordered_block_) throw std::logic_error("ordered release requires an ordered allocation");
  auto &block = *static_cast<OrderedPool::Block *>(ordered_block_);
  aclError result;
  try {
    result = block.pool.release(block, current_stream(stream));
  } catch (...) {
    reset();
    throw;
  }
  ordered_block_ = nullptr;
  ptr_ = 0;
  bytes_ = 0;
  check(result, "aclrtSynchronizeStream(ordered retirement fallback)");
}

void Memory::zero_ordered(StreamHandle stream) {
  if (bytes_ == 0) return;
  check(aclrtMemsetAsync(data(), bytes_, 0, bytes_, current_stream(stream)), "aclrtMemsetAsync");
}

StreamHandle retirement_stream() {
  return reinterpret_cast<StreamHandle>(current_pool()->retirement_stream());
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
  if (ordered_block_) {
    auto &block = *static_cast<OrderedPool::Block *>(ordered_block_);
    block.pool.abandon(block);
  } else if (ptr_ != 0) {
    (void)aclrtFree(data());
  }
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

bool CudaGraph::fixed_capture_available(StreamHandle stream) {
  if (!stream) return false;
  aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  aclmdlRI active = nullptr;
  return aclmdlRICaptureGetInfo(as_stream(stream), &status, &active) == ACL_SUCCESS &&
         status == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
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
      {"schema_version", 1},
      {"source", "backend_default"},
      {"backend", backend_name()},
      {"device_index", index},
      {"device_name", "Ascend NPU"},
      {"device_arch", arch},
      {"warp_size", 1},
      {"max_threads_per_block", kMaxThreadsPerBlock},
      {"supports_wave_gather", false},
      {"supports_packed_u64_io", false},
      {"supports_tle_smem", false},
      {"shared_memory_per_block", max_dynamic_smem_bytes(index)},
      {"max_dynamic_shared_memory", max_dynamic_smem_bytes(index)},
      {"multiprocessor_count", vector_cores},
      {"register_file_bytes_per_thread", 256},
      {"supports_fp64", false},
      {"supports_fast_trig", false},
      {"supports_smem_swizzle", false},
      {"supports_matrix_unit", true},
      {"preferred_num_stages", 1},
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

extern "C" flagfftResult flagfftNpuDrainOrderedMemory() {
  aclrtContext context = nullptr;
  if (aclrtGetCurrentContext(&context) != ACL_SUCCESS || context == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  const auto constants = flagfft::adaptor::drain_current_context();
  if (constants != FLAGFFT_SUCCESS) return constants;
  return flagfft::adaptor::ordered_pools().drain(context);
}
