// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "src/v2/constant_table_cache.cpp"

#include <cassert>
#include <cstring>
#include <thread>
#include <utility>

using namespace flagfft;
using namespace flagfft::v2;

namespace flagfft::adaptor {
namespace {
thread_local ContextKey current{1};
std::size_t allocations = 0;
std::size_t synchronizations = 0;
std::size_t ordered_releases = 0;
}

ContextKey current_context_key() { return current; }
bool bind_context(ContextKey key) noexcept {
  current = key;
  return true;
}
void synchronize() { ++synchronizations; }

Memory::Memory(std::size_t bytes) { allocate(bytes); }
Memory::~Memory() { reset(); }
Memory::Memory(Memory &&other) noexcept { *this = std::move(other); }
Memory &Memory::operator=(Memory &&other) noexcept {
  reset();
  ptr_ = std::exchange(other.ptr_, 0);
  bytes_ = std::exchange(other.bytes_, 0);
  ordered_block_ = std::exchange(other.ordered_block_, nullptr);
  return *this;
}
DevicePtr Memory::get() const noexcept { return ptr_; }
std::size_t Memory::size() const noexcept { return bytes_; }
void Memory::allocate(std::size_t bytes) {
  ++allocations;
  ptr_ = reinterpret_cast<DevicePtr>(new char[bytes]);
  bytes_ = bytes;
}
void Memory::allocate_ordered(std::size_t bytes, StreamHandle stream) {
  allocate(bytes);
  ordered_block_ = stream;
}
void Memory::release_ordered(StreamHandle stream) {
  if (!ptr_) return;
  assert(stream && ordered_block_);
  ++ordered_releases;
  reset();
}
void Memory::reset() {
  if (!ptr_) return;
  --allocations;
  delete[] reinterpret_cast<char *>(ptr_);
  ptr_ = 0;
  bytes_ = 0;
  ordered_block_ = nullptr;
}
void Memory::copy_from_host(const void *source, std::size_t bytes) {
  std::memcpy(reinterpret_cast<void *>(ptr_), source, bytes);
}

Stream::Stream() : stream_(this) {}
Stream::~Stream() = default;
StreamHandle Stream::get() const noexcept { return stream_; }
void Stream::sync() { ++synchronizations; }
}  // namespace flagfft::adaptor

int main() {
  using namespace flagfft::adaptor;
  assert(sha256("abc", 3) == (Digest{0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223,
                                    0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad}));
  constexpr char two_blocks[] = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  assert(sha256(two_blocks, sizeof(two_blocks) - 1) ==
         (Digest{0x248d6a61, 0xd20638b8, 0xe5c02693, 0x0c3e6039,
                 0xa33ce459, 0x64ff2167, 0xf6ecedd4, 0x19db06c1}));
  assert(flagfftDrainConstantTables() == FLAGFFT_SUCCESS);
  std::atexit([] { assert(allocations == 0 && synchronizations == 7); });

  setenv("FLAGFFT_V2_CONSTANT_CACHE_BYTES", "5", 1);
  setenv("FLAGFFT_V2_CONSTANT_MAX_ENTRY_BYTES", "4", 1);
  Stream init;
  {
    std::array<ConstantTable, 8> same;
    {
      std::array<std::jthread, same.size()> tasks;
      for (std::size_t i = 0; i < tasks.size(); ++i) {
        tasks[i] = std::jthread([&, i] { same[i] = upload_constant_table("abcd", 4, &init); });
      }
    }
    assert(allocations == 1 && synchronizations == 0);
    for (const auto &table : same) assert(table.get() == same.front().get());
    assert(flagfftDrainConstantTables() == FLAGFFT_INVALID_VALUE);
    auto full = upload_constant_table("xy", 2, &init);
    auto oversized = upload_constant_table("abcde", 5, &init);
    assert(full.owns_uncached_buffer() && oversized.owns_uncached_buffer());
    full.release_ordered(init.get());
    oversized.release_ordered(init.get());
    same.front().release_ordered(init.get());
    assert(ordered_releases == 2 && synchronizations == 2);
    current = {1, 1};
    auto separate = upload_constant_table("abcd", 4, &init);
    assert(separate.get() != same.front().get());
    assert(allocations == 2);
  }
  assert(allocations == 2 && synchronizations == 2);
  assert(flagfftDrainConstantTables() == FLAGFFT_SUCCESS);
  assert(allocations == 1 && synchronizations == 3);
  current = {1};
  assert(flagfftDrainConstantTables() == FLAGFFT_SUCCESS);
  assert(allocations == 0 && synchronizations == 4);

  setenv("FLAGFFT_V2_SCRATCH_ARENA_BYTES", "1024", 1);
  DevicePtr original = 0;
  {
    auto lease = acquire_scratch(7, 256);
    assert(lease && flagfftDrainConstantTables() == FLAGFFT_INVALID_VALUE);
    original = lease.data();
  }
  assert(acquire_scratch(7, 128).data() == original && allocations == 1);
  assert(acquire_scratch(7, 512).data() != original && allocations == 2);
  assert(acquire_scratch(8, 256).data() != original && allocations == 3);
  assert(!acquire_scratch(9, 256) && allocations == 3);
  current = {1, 1};
  assert(!acquire_scratch(7, 256));
  current = {1};
  assert(flagfftDrainConstantTables() == FLAGFFT_SUCCESS && allocations == 0);
  current = {1, 1};
  assert(acquire_scratch(7, 256) && allocations == 1);
  current = {1};
  auto a = upload_constant_table("abcd", 4, &init);
  auto b = upload_constant_table("z", 1, &init);
  assert(a.get() && b.get() && b.get() != a.get());
}
