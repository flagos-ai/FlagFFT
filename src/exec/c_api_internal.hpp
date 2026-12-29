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
#include <mutex>

#include "exec/plan_desc.hpp"
#include "exec/prepared_leaf.hpp"
#include "flagfft/exec.hpp"

struct flagfftPlan_t {
  void *impl = nullptr;
};

namespace flagfft {

struct FlagFFTPlanState {
  bool initialized = false;
  bool destroyed = false;
  adaptor::StreamHandle stream = nullptr;
  flagfftResult last_error = FLAGFFT_SUCCESS;
};

struct FlagFFTExecutable {
  FFTRequest forward_request;
  FFTRequest inverse_request;
  std::string v2_description;
  std::shared_ptr<CompiledRawNode> forward;
  std::shared_ptr<CompiledRawNode> inverse;
};

struct FlagFFTPlan {
  FlagFFTPlanDesc desc;
  FlagFFTPlanState state;
  LeafSubmissions submissions;
  PreparedLeaf forward_leaf;
  PreparedLeaf inverse_leaf;
  FlagFFTExecutable executable;
  mutable std::string description_cache;
  std::mutex mutex;
};

flagfftResult type_metadata(flagfftType type,
                            FlagFFTPrecision &precision,
                            FlagFFTTransformKind &kind,
                            bool &real_input,
                            bool &real_output);
std::vector<int64_t> copy_dims(const int *values, int rank);
FFTRequest request_from_desc(const FlagFFTPlanDesc &desc, std::string direction);
flagfftResult build_plan(flagfftHandle *out, FlagFFTPlanDesc desc);
FlagFFTPlan *checked_plan(flagfftHandle handle);

}  // namespace flagfft
