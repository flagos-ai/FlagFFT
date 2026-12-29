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

#include "c_api_internal.hpp"

#include <limits>
#include <sstream>


namespace {

flagfftResult execute(flagfft::FlagFFTPlan& plan, const void* input, void* output, bool inverse,
                      std::size_t input_element_bytes, std::size_t output_element_bytes) {
  const auto& desc = plan.desc;
  const auto src = reinterpret_cast<flagfft::adaptor::DevicePtr>(input);
  const auto dst = reinterpret_cast<flagfft::adaptor::DevicePtr>(output);
  const auto &leaf = inverse ? plan.inverse_leaf : plan.forward_leaf;
  if (leaf.function && src != dst && ((src | dst) & 31u) == 0 && plan.submissions.enter()) {
    const bool overlaps = src < dst ? dst - src < leaf.input_span : src - dst < leaf.output_span;
    flagfftResult result = FLAGFFT_INVALID_VALUE;
    const bool done = overlaps || leaf.submit(plan.state.stream, src, dst, result);
    plan.submissions.leave();
    if (done) return result;
  }
  if (auto *sequence = leaf.sequence.get(); sequence && src != dst && ((src | dst) & 31u) == 0) {
    if (src < dst ? dst - src < leaf.input_span : src - dst < leaf.output_span) return FLAGFFT_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(plan.mutex);
    if (plan.state.stream) {
      sequence->buffers[flagfft::PreparedSequence::Input] = src;
      sequence->buffers[flagfft::PreparedSequence::Output] = dst;
      flagfftResult result = FLAGFFT_EXEC_FAILED;
      if (sequence->submit(*sequence, plan.state.stream, result)) return result;
    }
  }
  const auto span = [&](const std::vector<int64_t>& embed, int64_t distance, std::size_t element_bytes) {
    // Distances and batch originate in the public int ABI. Promote before
    // multiplying, and saturate spans outside the addressable range.
    uint64_t elements = 1;
    for (const auto extent : embed) elements *= static_cast<uint64_t>(extent);
    elements += static_cast<uint64_t>(desc.batch - 1) * distance;
    const auto max = std::numeric_limits<std::uintptr_t>::max();
    return elements > max / element_bytes ? max : elements * element_bytes;
  };
  if (src != dst) {
    const bool overlaps = src < dst ? dst - src < span(desc.inembed, desc.idist, input_element_bytes)
                                   : src - dst < span(desc.onembed, desc.odist, output_element_bytes);
    if (overlaps) return FLAGFFT_INVALID_VALUE;
  } else if (desc.batch > 1 && static_cast<uint64_t>(desc.idist) * input_element_bytes !=
                               static_cast<uint64_t>(desc.odist) * output_element_bytes) {
    return FLAGFFT_INVALID_VALUE;
  }

  std::lock_guard<std::mutex> lock(plan.mutex);
  const auto& request = inverse ? plan.executable.inverse_request : plan.executable.forward_request;
  const auto& compiled = inverse ? plan.executable.inverse : plan.executable.forward;
  const flagfft::RawExecutionContext context {request, plan.state.stream, desc.batch, desc.idist, desc.odist};
  return compiled->execute(src, dst, context);
}

}  // namespace

extern "C" flagfftResult flagfftExecC2C(flagfftHandle handle,
                                        flagfftComplex *idata,
                                        flagfftComplex *odata,
                                        int direction) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed || !plan->state.initialized) {
    return FLAGFFT_INVALID_PLAN;
  }
  if (idata == nullptr || odata == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  if (plan->desc.type != FLAGFFT_C2C) {
    return FLAGFFT_INVALID_TYPE;
  }
  if (direction != FLAGFFT_FORWARD && direction != FLAGFFT_INVERSE) {
    return FLAGFFT_INVALID_VALUE;
  }

  return execute(*plan, idata, odata, direction == FLAGFFT_INVERSE, sizeof(*idata), sizeof(*odata));
}

extern "C" flagfftResult flagfftExecZ2Z(flagfftHandle handle,
                                        flagfftDoubleComplex *idata,
                                        flagfftDoubleComplex *odata,
                                        int direction) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed || !plan->state.initialized) {
    return FLAGFFT_INVALID_PLAN;
  }
  if (idata == nullptr || odata == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  if (plan->desc.type != FLAGFFT_Z2Z) {
    return FLAGFFT_INVALID_TYPE;
  }
  if (direction != FLAGFFT_FORWARD && direction != FLAGFFT_INVERSE) {
    return FLAGFFT_INVALID_VALUE;
  }

  return execute(*plan, idata, odata, direction == FLAGFFT_INVERSE, sizeof(*idata), sizeof(*odata));
}

extern "C" flagfftResult flagfftExecR2C(flagfftHandle handle, flagfftReal *idata, flagfftComplex *odata) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed || !plan->state.initialized) {
    return FLAGFFT_INVALID_PLAN;
  }
  if (idata == nullptr || odata == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  if (plan->desc.type != FLAGFFT_R2C) {
    return FLAGFFT_INVALID_TYPE;
  }

  return execute(*plan, idata, odata, false, sizeof(*idata), sizeof(*odata));
}

extern "C" flagfftResult flagfftExecD2Z(flagfftHandle handle,
                                        flagfftDoubleReal *idata,
                                        flagfftDoubleComplex *odata) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed || !plan->state.initialized) {
    return FLAGFFT_INVALID_PLAN;
  }
  if (idata == nullptr || odata == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  if (plan->desc.type != FLAGFFT_D2Z) {
    return FLAGFFT_INVALID_TYPE;
  }

  return execute(*plan, idata, odata, false, sizeof(*idata), sizeof(*odata));
}

extern "C" flagfftResult flagfftExecC2R(flagfftHandle handle, flagfftComplex *idata, flagfftReal *odata) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed || !plan->state.initialized) {
    return FLAGFFT_INVALID_PLAN;
  }
  if (idata == nullptr || odata == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  if (plan->desc.type != FLAGFFT_C2R) {
    return FLAGFFT_INVALID_TYPE;
  }

  return execute(*plan, idata, odata, true, sizeof(*idata), sizeof(*odata));
}

extern "C" flagfftResult flagfftExecZ2D(flagfftHandle handle,
                                        flagfftDoubleComplex *idata,
                                        flagfftDoubleReal *odata) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed || !plan->state.initialized) {
    return FLAGFFT_INVALID_PLAN;
  }
  if (idata == nullptr || odata == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  if (plan->desc.type != FLAGFFT_Z2D) {
    return FLAGFFT_INVALID_TYPE;
  }

  return execute(*plan, idata, odata, true, sizeof(*idata), sizeof(*odata));
}

extern "C" flagfftResult flagfftSetStream(flagfftHandle handle, flagfftStream_t stream) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed) {
    return FLAGFFT_INVALID_PLAN;
  }
  std::lock_guard<std::mutex> lock(plan->mutex);
  plan->submissions.close();
  plan->state.stream = stream;
  plan->submissions.open();
  return FLAGFFT_SUCCESS;
}

extern "C" flagfftResult flagfftDestroy(flagfftHandle handle) {
  if (handle == nullptr) {
    return FLAGFFT_INVALID_PLAN;
  }
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan != nullptr) {
    {
      std::lock_guard<std::mutex> lock(plan->mutex);
      plan->submissions.close();
      plan->state.destroyed = true;
    }
    delete plan;
    handle->impl = nullptr;
  }
  delete handle;
  return FLAGFFT_SUCCESS;
}

extern "C" const char *flagfftGetPlanDescription(flagfftHandle handle) {
  flagfft::FlagFFTPlan *plan = flagfft::checked_plan(handle);
  if (plan == nullptr || plan->state.destroyed || !plan->state.initialized) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(plan->mutex);
  if (!plan->description_cache.empty()) {
    return plan->description_cache.c_str();
  }

  std::ostringstream oss;
  oss << "=== FlagFFT Plan ===\n";
  oss << "rank=" << plan->desc.rank << " n=[" << plan->desc.n[0];
  for (std::size_t i = 1; i < plan->desc.n.size(); ++i) {
    oss << "," << plan->desc.n[i];
  }
  oss << "] batch=" << plan->desc.batch << " type=" << static_cast<int>(plan->desc.type) << "\n";


  oss << "\n-- Plan tree --\n" << plan->executable.v2_description << "\n";
  oss << "\n-- Forward execution --\n";
  if (plan->executable.forward) {
    oss << plan->executable.forward->describe() << "\n";
  } else {
    oss << "(not compiled)\n";
  }

  if (plan->executable.inverse) {
    oss << "\n-- Inverse execution --\n";
    oss << plan->executable.inverse->describe() << "\n";
  }

  plan->description_cache = oss.str();
  return plan->description_cache.c_str();
}
