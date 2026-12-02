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

#include <stdexcept>

namespace flagfft::adaptor {
namespace {

[[noreturn]] void unavailable() {
  throw std::logic_error("stream-ordered device memory is unavailable");
}

}  // namespace

bool supports_ordered_memory() { return false; }
void Memory::allocate_ordered(std::size_t, StreamHandle) { unavailable(); }
void Memory::release_ordered(StreamHandle) { unavailable(); }
void Memory::zero_ordered(StreamHandle) { unavailable(); }
StreamHandle retirement_stream() { unavailable(); }
CompletionEvent::CompletionEvent() { unavailable(); }
CompletionEvent::~CompletionEvent() = default;
void CompletionEvent::record(StreamHandle) { unavailable(); }
void CompletionEvent::wait_on(StreamHandle) const { unavailable(); }

bool CudaGraph::can_probe_ordered_replay() noexcept { return false; }
void CudaGraph::end_capture(StreamHandle, CompletionEvent &) { unavailable(); }
void CudaGraph::launch(StreamHandle, CompletionEvent &) { unavailable(); }
std::uint64_t CudaGraph::stream_id(StreamHandle) { unavailable(); }

}  // namespace flagfft::adaptor
