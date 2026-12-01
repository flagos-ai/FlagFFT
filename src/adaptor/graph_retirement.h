// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <condition_variable>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace flagfft::adaptor {

class GraphRetirement {
 public:
  class Job {
   public:
    explicit Job(std::function<void()> release)
        : queue_(instance()), release_(std::move(release)) {
      std::lock_guard lock(queue_.mutex_);
      ++queue_.active_;
    }

    ~Job() {
      {
        std::lock_guard lock(queue_.mutex_);
        --queue_.active_;
      }
      queue_.ready_.notify_one();
    }

    // Called with the runtime's final user-object reference. The callback
    // hands off all device work to a host thread with the original context.
    static void enqueue(void *data) {
      auto *job = static_cast<Job *>(data);
      auto &queue = job->queue_;
      {
        std::lock_guard lock(queue.mutex_);
        job->next_ = queue.head_;
        queue.head_ = job;
      }
      queue.ready_.notify_one();
    }

   private:
    friend class GraphRetirement;
    GraphRetirement &queue_;
    std::function<void()> release_;
    Job *next_ = nullptr;
  };

 private:
  static GraphRetirement &instance() {
    static GraphRetirement queue;
    return queue;
  }

  GraphRetirement() : worker_([this] { run(); }) {}

  ~GraphRetirement() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    worker_.join();
  }

  void run() {
    std::unique_lock lock(mutex_);
    for (;;) {
      ready_.wait(lock, [this] { return head_ || (stopping_ && active_ == 0); });
      if (!head_) return;
      std::unique_ptr<Job> job(head_);
      head_ = job->next_;
      lock.unlock();
      try {
        job->release_();
      } catch (const std::exception &error) {
        std::fprintf(stderr, "[flagfft] graph resource retirement failed: %s\n", error.what());
      }
      job.reset();
      lock.lock();
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  Job *head_ = nullptr;
  std::size_t active_ = 0;
  bool stopping_ = false;
  std::thread worker_;
};

}  // namespace flagfft::adaptor
