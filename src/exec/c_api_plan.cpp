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

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <string_view>

#include "c_api_internal.hpp"
#include "v2/v2_router.hpp"

namespace flagfft {
namespace {

bool has_addressable_layout(const FlagFFTPlanDesc &desc, v2::V2Mode mode) {
  const auto side_fits = [&](const std::vector<int64_t> &embed, int64_t distance, bool compact) {
    int64_t elements = 1;
    for (int dim = 0; dim < desc.rank; ++dim) {
      const auto extent = compact && dim == desc.rank - 1 ? desc.n[dim] / 2 + 1 : desc.n[dim];
      if (embed[dim] < extent || embed[dim] > distance / elements) return false;
      if (mode == v2::V2Mode::Fallback && desc.rank > 1 && embed[dim] != extent) return false;
      elements *= embed[dim];
    }
    return desc.rank == 1 || mode != v2::V2Mode::Fallback || elements == distance;
  };
  return desc.istride == 1 && desc.ostride == 1 &&
         side_fits(desc.inembed, desc.idist, desc.real_output) &&
         side_fits(desc.onembed, desc.odist, desc.real_input);
}

}  // namespace

flagfftResult build_plan(flagfftHandle *out, FlagFFTPlanDesc desc) {
  try {
    const auto mode = v2::current_v2_mode();
    if (mode == v2::V2Mode::Off || desc.rank > 3 || !has_addressable_layout(desc, mode)) {
      return FLAGFFT_NOT_SUPPORTED;
    }

    if (adaptor::backend_name() == "npu") {
      const char *backend = std::getenv("FLAGFFT_NPU_EXECUTION_BACKEND");
      if (backend && std::string_view(backend) == "sip") return FLAGFFT_NOT_SUPPORTED;
    }

    const auto device_result = adaptor::ensure_device(desc.device_index, desc.device_arch);
    if (device_result != FLAGFFT_SUCCESS) return device_result;

    auto compiled = [&]() -> std::optional<v2::V2CompiledPlan> {
      try {
        return v2::try_compile_v2_plan(desc, mode);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &error) {
        std::fprintf(stderr, "[flagfft-v2] plan compilation failed: %s\n", error.what());
        return std::nullopt;
      }
    }();
    if (!compiled) return FLAGFFT_NOT_SUPPORTED;

    auto plan = std::make_unique<FlagFFTPlan>();
    plan->desc = std::move(desc);
    plan->executable.forward_request = request_from_desc(plan->desc, "forward");
    plan->executable.inverse_request = request_from_desc(plan->desc, "inverse");
    plan->executable.forward = std::move(compiled->forward);
    plan->executable.inverse = std::move(compiled->inverse);
    plan->executable.v2_description = std::move(compiled->summary);
    if (plan->desc.rank == 1) {
      v2::prepare_leaf(plan->forward_leaf, plan->executable.forward.get(), plan->desc);
      v2::prepare_leaf(plan->inverse_leaf, plan->executable.inverse.get(), plan->desc);
    }
    plan->state.initialized = true;

    auto handle = std::make_unique<flagfftPlan_t>();
    handle->impl = plan.release();
    *out = handle.release();
    return FLAGFFT_SUCCESS;
  } catch (const std::bad_alloc &) {
    return FLAGFFT_ALLOC_FAILED;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "[flagfft] plan setup failed: %s\n", error.what());
    return FLAGFFT_SETUP_FAILED;
  }
}

}  // namespace flagfft

extern "C" flagfftResult flagfftPlan1d(flagfftHandle *plan, int nx, flagfftType type, int batch) {
  int n[1] = {nx};
  const bool real_forward = type == FLAGFFT_R2C || type == FLAGFFT_D2Z;
  const bool real_inverse = type == FLAGFFT_C2R || type == FLAGFFT_Z2D;
  const int half = nx / 2 + 1;
  const int idist = real_inverse ? half : nx;
  const int odist = real_forward ? half : nx;
  return flagfftPlanMany(plan, 1, n, nullptr, 1, idist, nullptr, 1, odist, type, batch);
}

extern "C" flagfftResult flagfftPlan2d(flagfftHandle *plan, int nx, int ny, flagfftType type) {
  int n[2] = {nx, ny};
  const bool real_forward = type == FLAGFFT_R2C || type == FLAGFFT_D2Z;
  const bool real_inverse = type == FLAGFFT_C2R || type == FLAGFFT_Z2D;
  const int half_ny = ny / 2 + 1;
  if (nx > 0 && ny > 0 &&
      static_cast<int64_t>(nx) * ny > std::numeric_limits<int>::max()) {
    if (plan == nullptr) return FLAGFFT_INVALID_VALUE;
    *plan = nullptr;
    return FLAGFFT_NOT_SUPPORTED;
  }
  const int idist = nx > 0 && ny > 0 ? nx * (real_inverse ? half_ny : ny) : 0;
  const int odist = nx > 0 && ny > 0 ? nx * (real_forward ? half_ny : ny) : 0;
  return flagfftPlanMany(plan, 2, n, nullptr, 1, idist, nullptr, 1, odist, type, 1);
}

extern "C" flagfftResult flagfftPlan3d(flagfftHandle *plan, int nx, int ny, int nz, flagfftType type) {
  int n[3] = {nx, ny, nz};
  const bool positive = nx > 0 && ny > 0 && nz > 0;
  const int64_t plane = positive ? static_cast<int64_t>(nx) * ny : 0;
  // Check before multiplying by nz. The product of three ints need not fit
  // even in int64_t, and both public batch distances are ints.
  if (positive && plane > std::numeric_limits<int>::max() / nz) {
    if (plan == nullptr) return FLAGFFT_INVALID_VALUE;
    *plan = nullptr;
    return FLAGFFT_NOT_SUPPORTED;
  }
  const bool real_forward = type == FLAGFFT_R2C || type == FLAGFFT_D2Z;
  const bool real_inverse = type == FLAGFFT_C2R || type == FLAGFFT_Z2D;
  const int half_nz = nz / 2 + 1;
  const int idist = positive ? static_cast<int>(plane * (real_inverse ? half_nz : nz)) : 0;
  const int odist = positive ? static_cast<int>(plane * (real_forward ? half_nz : nz)) : 0;
  return flagfftPlanMany(plan, 3, n, nullptr, 1, idist, nullptr, 1, odist, type, 1);
}

extern "C" flagfftResult flagfftPlanMany(flagfftHandle *plan,
                                         int rank,
                                         int *n,
                                         int *inembed,
                                         int istride,
                                         int idist,
                                         int *onembed,
                                         int ostride,
                                         int odist,
                                         flagfftType type,
                                         int batch) {
  // Basic argument errors precede mode selection. Missing arguments and
  // nonpositive rank/batch are INVALID_VALUE; nonpositive extents are
  // INVALID_SIZE. Strict V2 routing uses NOT_SUPPORTED for valid descriptors
  // it cannot handle.
  if (plan == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  *plan = nullptr;
  if (rank <= 0 || n == nullptr || batch <= 0) {
    return FLAGFFT_INVALID_VALUE;
  }
  for (int i = 0; i < rank; ++i) {
    if (n[i] <= 0) {
      return FLAGFFT_INVALID_SIZE;
    }
  }

  try {
    flagfft::FlagFFTPlanDesc desc;
    desc.rank = rank;
    desc.n = flagfft::copy_dims(n, rank);
    desc.istride = istride;
    desc.idist = idist;
    desc.ostride = ostride;
    desc.odist = odist;
    desc.batch = batch;
    desc.type = type;

    flagfftResult type_result =
        flagfft::type_metadata(type, desc.precision, desc.kind, desc.real_input, desc.real_output);
    if (type_result != FLAGFFT_SUCCESS) {
      return type_result;
    }

    if (rank == 1 && (desc.real_input || desc.real_output)) {
      const int half = n[0] / 2 + 1;
      if (idist < (desc.real_input ? n[0] : half) ||
          odist < (desc.real_output ? n[0] : half)) {
        return FLAGFFT_INVALID_VALUE;
      }
    }

    if (inembed != nullptr) {
      desc.inembed = flagfft::copy_dims(inembed, rank);
    } else if ((type == FLAGFFT_C2R || type == FLAGFFT_Z2D) && rank == 1) {
      desc.inembed = {desc.n[0] / 2 + 1};
    } else if ((type == FLAGFFT_C2R || type == FLAGFFT_Z2D) && rank == 2) {
      // 2D C2R/Z2D: input embed is (n0, n1/2+1)
      desc.inembed = {desc.n[0], desc.n[1] / 2 + 1};
    } else if ((type == FLAGFFT_C2R || type == FLAGFFT_Z2D) && rank == 3) {
      // 3D C2R/Z2D: input embed is (n0, n1, n2/2+1)
      desc.inembed = {desc.n[0], desc.n[1], desc.n[2] / 2 + 1};
    } else {
      desc.inembed = desc.n;
    }
    if (onembed != nullptr) {
      desc.onembed = flagfft::copy_dims(onembed, rank);
    } else if ((type == FLAGFFT_R2C || type == FLAGFFT_D2Z) && rank == 1) {
      desc.onembed = {desc.n[0] / 2 + 1};
    } else if ((type == FLAGFFT_R2C || type == FLAGFFT_D2Z) && rank == 2) {
      // 2D R2C/D2Z: output embed is (n0, n1/2+1)
      desc.onembed = {desc.n[0], desc.n[1] / 2 + 1};
    } else if ((type == FLAGFFT_R2C || type == FLAGFFT_D2Z) && rank == 3) {
      // 3D R2C/D2Z: output embed is (n0, n1, n2/2+1)
      desc.onembed = {desc.n[0], desc.n[1], desc.n[2] / 2 + 1};
    } else {
      desc.onembed = desc.n;
    }

    return flagfft::build_plan(plan, std::move(desc));
  } catch (const std::bad_alloc &) {
    return FLAGFFT_ALLOC_FAILED;
  }
}
