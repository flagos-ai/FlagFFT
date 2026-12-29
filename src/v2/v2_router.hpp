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

#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "exec/plan_desc.hpp"
#include "flagfft/codegen.hpp"
#include "flagfft/exec.hpp"

namespace flagfft { struct PreparedLeaf; }

namespace flagfft::v2 {

void prepare_leaf(PreparedLeaf &out, const CompiledRawNode *node, const FlagFFTPlanDesc &desc);

enum class V2Mode {
  Off,       // Retired execution path; rejected by the public API
  Auto,      // Use the qualified Slice 1 route
  Slice1,    // Explicit 1D C2C/Z2Z single-CTA leaf route
  Slice2,    // Slice 1 plus fused 1D FourStep and real boundary transforms
  Slice3,    // Slice 2 plus fused 1D Prime transforms
  Slice4,    // Slice 3 plus 2D complex and real transforms
  Fallback,  // Route ALL supported 1D/2D/3D plans through V2 universal fallback
};

V2Mode current_v2_mode();
std::string v2_mode_name(V2Mode mode);

// True if `desc` belongs to Slice 1 (1D C2C/Z2Z single-CTA Leaf FFT).
bool is_slice1_eligible(const FlagFFTPlanDesc &desc);

// Validate pitches for large 1D real transforms, including custom distances.
bool is_slice2_large_real_eligible(const FlagFFTPlanDesc &desc);
bool is_slice3_prime_eligible(const FlagFFTPlanDesc &desc);

// Explicit runtime controls and failed numerical qualification must surface
// through the public plan API even when legacy routing is generally allowed.
class PlanRejected : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct V2CompiledPlan {
  std::shared_ptr<CompiledRawNode> forward;
  std::shared_ptr<CompiledRawNode> inverse;
  std::string summary;
};

// Attempt to compile `desc` through the V2 unified generator.
// Returns std::nullopt when the request should fall back to the frozen dev path.
std::optional<V2CompiledPlan> try_compile_v2_plan(const FlagFFTPlanDesc &desc, V2Mode mode);

void clear_v2_kernel_cache();

}  // namespace flagfft::v2
