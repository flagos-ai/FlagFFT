// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "adaptor/adaptor.h"

#include <memory>
#include <mutex>
#include <vector>

namespace flagfft::v2 {

class ConstantTable {
 public:
  ConstantTable() = default;
  ConstantTable(ConstantTable &&) noexcept = default;
  ConstantTable &operator=(ConstantTable &&) noexcept = default;

  adaptor::DevicePtr get() const noexcept { return cached_ ? cached_->get() : owned_.get(); }
  std::size_t size() const noexcept { return cached_ ? cached_->size() : owned_.size(); }
  bool owns_uncached_buffer() const noexcept { return owned_.get() != 0; }

  // Only the uncached allocation needs the caller's completion dependency.
  void release_ordered(adaptor::StreamHandle stream) { owned_.release_ordered(stream); }

 private:
  friend ConstantTable upload_constant_table(const void *, std::size_t, adaptor::Stream *);
  std::shared_ptr<const adaptor::Memory> cached_;
  adaptor::Memory owned_;
};

ConstantTable upload_constant_table(const void *data, std::size_t bytes, adaptor::Stream *init);

// One stream owns the slot for the entire enqueue sequence. The cache keeps
// the backing memory alive after this lease and the originating plan end.
struct ScratchSlot {
  std::mutex mutex;
  std::vector<adaptor::Memory> buffers;
};

struct ScratchLease {
  std::shared_ptr<ScratchSlot> slot;
  std::unique_lock<std::mutex> lock;
  adaptor::DevicePtr data() const noexcept { return slot->buffers.back().get(); }
  explicit operator bool() const noexcept { return static_cast<bool>(slot); }
};

inline constexpr std::size_t kMaxScratchBlockBytes = 64 * 1024 * 1024;
ScratchLease acquire_scratch(std::uint64_t stream_id, std::size_t bytes);

}  // namespace flagfft::v2
