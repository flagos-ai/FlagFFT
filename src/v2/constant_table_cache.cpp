// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "v2/constant_table_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace flagfft::v2 {
namespace {

using Digest = std::array<std::uint32_t, 8>;

// SHA-256 compression and padding from FIPS 180-4.
Digest sha256(const void *data, std::size_t bytes) {
  static constexpr std::uint32_t constants[] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  };
  Digest hash{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const auto compress = [&](const unsigned char *block) {
    std::array<std::uint32_t, 64> words;
    for (std::size_t i = 0; i < 16; ++i) {
      words[i] = (std::uint32_t{block[4 * i]} << 24) | (std::uint32_t{block[4 * i + 1]} << 16) |
                 (std::uint32_t{block[4 * i + 2]} << 8) | block[4 * i + 3];
    }
    for (std::size_t i = 16; i < words.size(); ++i) {
      const auto x = words[i - 15], y = words[i - 2];
      const auto s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
      const auto s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
      words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }
    auto [a, b, c, d, e, f, g, h] = hash;
    for (std::size_t i = 0; i < words.size(); ++i) {
      const auto sigma1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
      const auto choose = (e & f) ^ (~e & g);
      const auto t1 = h + sigma1 + choose + constants[i] + words[i];
      const auto sigma0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
      const auto majority = (a & b) ^ (a & c) ^ (b & c);
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + sigma0 + majority;
    }
    const Digest state{a, b, c, d, e, f, g, h};
    for (std::size_t i = 0; i < hash.size(); ++i) hash[i] += state[i];
  };

  constexpr std::size_t block_bytes = 64;
  const auto *input = static_cast<const unsigned char *>(data);
  const auto tail = bytes - bytes % block_bytes;
  for (std::size_t offset = 0; offset < tail; offset += block_bytes) compress(input + offset);
  const auto remaining = bytes - tail;
  std::array<unsigned char, 2 * block_bytes> final{};
  std::memcpy(final.data(), input + tail, remaining);
  final[remaining] = 0x80;
  const auto padded = remaining < 56 ? block_bytes : 2 * block_bytes;
  const auto bits = static_cast<std::uint64_t>(bytes) * 8;
  for (std::size_t i = 0; i < 8; ++i) {
    final[padded - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
  }
  compress(final.data());
  if (padded > block_bytes) compress(final.data() + block_bytes);
  return hash;
}

std::size_t limit_bytes(const char *name, std::size_t fallback) {
  const char *value = std::getenv(name);
  if (!value) return fallback;
  const char *end = value + std::strlen(value);
  std::size_t bytes = 0;
  const auto result = std::from_chars(value, end, bytes);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw std::invalid_argument(std::string(name) + " must be a nonnegative byte count");
  }
  return bytes;
}

class ConstantTableCache {
 public:
  static ConstantTableCache &instance() {
    static ConstantTableCache cache;
    return cache;
  }

  std::shared_ptr<const adaptor::Memory> get(const void *data, std::size_t bytes) {
    const auto cap = limit_bytes("FLAGFFT_V2_CONSTANT_CACHE_BYTES", 64 * 1024 * 1024);
    const auto max_entry = limit_bytes("FLAGFFT_V2_CONSTANT_MAX_ENTRY_BYTES", 4 * 1024 * 1024);
    if (bytes > std::min(cap, max_entry)) return {};

    const auto context = adaptor::current_context_key();
    const auto key = std::pair{bytes, sha256(data, bytes)};
    std::lock_guard lock(mutex_);
    auto &tables = contexts_[context];
    if (auto it = tables.entries.find(key); it != tables.entries.end()) return it->second;
    if (tables.bytes > cap - bytes) return {};

    // Synchronous copies publish ready-to-use data to any stream. These bounded
    // allocations are separate from the stream-ordered memory pool.
    auto table = std::make_shared<adaptor::Memory>(bytes);
    table->copy_from_host(data, bytes);
    tables.entries.emplace(key, table);
    tables.bytes += bytes;
    return table;
  }

  ScratchLease scratch(std::uint64_t stream_id, std::size_t bytes) {
    const auto cap = limit_bytes("FLAGFFT_V2_SCRATCH_ARENA_BYTES", 256 * 1024 * 1024);
    if (bytes == 0 || bytes > std::min(cap, kMaxScratchBlockBytes)) return {};
    const auto context = adaptor::current_context_key();
    std::shared_ptr<ScratchSlot> slot;
    {
      std::lock_guard lock(mutex_);
      auto &storage = contexts_[context];
      const auto found = storage.scratch.find(stream_id);
      if (found != storage.scratch.end()) {
        slot = found->second;
      } else {
        if (scratch_bytes_ > cap - bytes) return {};
        slot = std::make_shared<ScratchSlot>();
        storage.scratch.emplace(stream_id, slot);
      }
    }

    std::unique_lock lock(slot->mutex);
    if (slot->buffers.empty() || slot->buffers.back().size() < bytes) {
      // An enqueue using the previous pointer might still be in flight.
      // Retain it until context drain and include it in the same byte cap.
      {
        std::lock_guard budget_lock(mutex_);
        auto &storage = contexts_.at(context);
        if (scratch_bytes_ > cap - bytes) {
          if (slot->buffers.empty() && slot.use_count() == 2) storage.scratch.erase(stream_id);
          return {};
        }
        scratch_bytes_ += bytes;
        storage.scratch_bytes += bytes;
      }
      try {
        slot->buffers.emplace_back(bytes);
      } catch (const std::exception &) {
        std::lock_guard budget_lock(mutex_);
        auto &storage = contexts_.at(context);
        scratch_bytes_ -= bytes;
        storage.scratch_bytes -= bytes;
        if (slot->buffers.empty() && slot.use_count() == 2) storage.scratch.erase(stream_id);
        return {};
      }
    }
    return {std::move(slot), std::move(lock)};
  }

 private:
  struct Tables {
    std::size_t bytes = 0;
    std::map<std::pair<std::size_t, Digest>, std::shared_ptr<adaptor::Memory>> entries;
    std::size_t scratch_bytes = 0;
    std::map<std::uint64_t, std::shared_ptr<ScratchSlot>> scratch;

    void forget() noexcept {
      for (const auto &[key, table] : entries) table->forget_context_allocation();
      for (const auto &[id, slot] : scratch) {
        for (auto &buffer : slot->buffers) buffer.forget_context_allocation();
      }
    }
  };

  ConstantTableCache() {
    adaptor::register_context_drain_hook([](adaptor::ContextKey context) {
      return instance().drain(context);
    });
  }

  ~ConstantTableCache() {
    adaptor::register_context_drain_hook(nullptr);
    if (contexts_.empty()) return;
    if (adaptor::run_context_exit_cleanup([](void *state) noexcept {
          static_cast<ConstantTableCache *>(state)->drain_at_exit();
        }, this)) return;

    for (auto &[context, tables] : contexts_) tables.forget();
  }

  void drain_at_exit() noexcept {
    for (auto &[context, tables] : contexts_) {
      if (tables.entries.empty() && tables.scratch_bytes == 0) continue;
      if (adaptor::bind_context(context)) {
        try {
          adaptor::synchronize();
          for (const auto &[key, table] : tables.entries) table->reset();
          tables.scratch.clear();
          continue;
        } catch (const std::exception &error) {
          std::fprintf(stderr, "[flagfft-v2] Constant cache exit drain failed: %s\n", error.what());
        }
      }
      // A destroyed context has reclaimed the allocation already. If the
      // runtime cannot synchronize at exit, let it finish reclamation.
      tables.forget();
    }
  }

  flagfftResult drain(adaptor::ContextKey context) {
    std::lock_guard lock(mutex_);
    const auto it = contexts_.find(context);
    if (it == contexts_.end()) return FLAGFFT_SUCCESS;
    for (const auto &[key, table] : it->second.entries) {
      if (table.use_count() != 1) return FLAGFFT_INVALID_VALUE;
    }
    for (const auto &[id, slot] : it->second.scratch) {
      if (slot.use_count() != 1) return FLAGFFT_INVALID_VALUE;
    }
    if (!it->second.entries.empty() || it->second.scratch_bytes != 0) adaptor::synchronize();
    scratch_bytes_ -= it->second.scratch_bytes;
    contexts_.erase(it);
    return FLAGFFT_SUCCESS;
  }

  std::mutex mutex_;
  std::size_t scratch_bytes_ = 0;
  std::map<adaptor::ContextKey, Tables> contexts_;
};

}  // namespace

ScratchLease acquire_scratch(std::uint64_t stream_id, std::size_t bytes) {
  return ConstantTableCache::instance().scratch(stream_id, bytes);
}

ConstantTable upload_constant_table(const void *data, std::size_t bytes, adaptor::Stream *init) {
  ConstantTable table;
  if (bytes == 0) return table;
  table.cached_ = ConstantTableCache::instance().get(data, bytes);
  if (!table.cached_) {
    if (init) {
      table.owned_.allocate_ordered(bytes, init->get());
      init->sync();
    } else {
      table.owned_.allocate(bytes);
    }
    table.owned_.copy_from_host(data, bytes);
  }
  return table;
}

}  // namespace flagfft::v2
