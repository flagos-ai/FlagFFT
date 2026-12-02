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

#include "adaptor/adaptor.h"
#include "c_api_internal.hpp"
#include "flagfft/tune_json.hpp"
#include "flagfft/maca_tail_policy.hpp"
#include "plan/rader_utils.hpp"
#include "v2/v2_router.hpp"


namespace flagfft {
namespace {

  PlanNodePtr raw_compatible_bluestein_plan(int64_t length, PlanBuilder &builder, const FFTRequest &request) {
    int64_t conv_length = ceil_power_of_two(2 * length - 1);
    PlanNodePtr child = builder.build(conv_length, request);
    PlanNodePtr candidate = std::make_shared<BluesteinPlanNode>(length, conv_length, std::move(child));
    return raw_supported_node(candidate) ? candidate : nullptr;
  }

  PlanNodePtr raw_compatible_rader_plan(int64_t length, PlanBuilder &builder, const FFTRequest &request) {
    if (!is_prime_length(length) || length <= kDirectDftMaxN) {
      return nullptr;
    }
    int64_t root = find_primitive_root(length);
    std::vector<int64_t> idx = build_rader_index_table(length, root);
    PlanNodePtr child = builder.build(length - 1, request);
    PlanNodePtr candidate = std::make_shared<RaderPlanNode>(length, root, std::move(idx), std::move(child));
    return raw_supported_node(candidate) ? candidate : nullptr;
  }

  PlanNodePtr lookup_or_build_root(PlanBuilder &builder, const FFTRequest &request) {
    if (request.device_type == "npu" || !maca_tail_automatic_plan(request).empty()) {
      return builder.build(request.requested_n, request);
    }
    auto tuned = lookup_tuned_plan_json(request);
    if (tuned.has_value()) {
      try {
        PlanNodePtr root = plan_node_from_json(builder, tuned->at("root"));
        if (raw_supported_node(root)) {
          return root;
        }
      } catch (const std::exception &) {
      }
    }
    return builder.build(request.requested_n, request);
  }


}  // namespace

flagfftResult build_plan(flagfftHandle *out, FlagFFTPlanDesc desc) {
  if (out == nullptr) {
    return FLAGFFT_INVALID_VALUE;
  }
  *out = nullptr;

  if (adaptor::backend_name() == "npu") {
    const char *backend = std::getenv("FLAGFFT_NPU_EXECUTION_BACKEND");
    if (backend != nullptr && std::string(backend) == "sip") {
      return FLAGFFT_NOT_SUPPORTED;  // SiP is available only to the test oracle.
    }
  }

  try {
    // Invalid mode names map to SETUP_FAILED. Off (including unset, empty,
    // and "0") takes precedence over REQUIRE and uses legacy routing.
    const auto v2_mode = v2::current_v2_mode();
    const char *require = std::getenv("FLAGFFT_V2_REQUIRE");
    const bool require_v2 = require != nullptr && std::string_view(require) == "1";
    const bool slice4 = v2_mode == v2::V2Mode::Slice4;
    if (slice4 && require_v2 && desc.rank > 3) return FLAGFFT_NOT_SUPPORTED;
    const bool is_2d = is_supported_2d_desc(desc);
    const bool is_3d = is_supported_3d_desc(desc);
    const bool legacy_supported = is_supported_minimal_desc(desc) || is_2d || is_3d;
    if (!legacy_supported &&
        !(v2_mode == v2::V2Mode::Slice2 && v2::is_slice2_large_real_eligible(desc)) &&
        !(v2_mode == v2::V2Mode::Slice3 && (v2::is_slice2_large_real_eligible(desc) ||
                                            v2::is_slice3_prime_eligible(desc))) &&
        !(slice4 && (desc.rank == 2 || desc.rank == 3 || v2::is_slice2_large_real_eligible(desc) ||
                                      v2::is_slice3_prime_eligible(desc)))) {
      return FLAGFFT_NOT_SUPPORTED;
    }

    flagfftResult device_result = adaptor::ensure_device(desc.device_index, desc.device_arch);
    if (device_result != FLAGFFT_SUCCESS) {
      return device_result;
    }
    if (adaptor::backend_name() == "npu" &&
        (desc.type == FLAGFFT_Z2Z || desc.type == FLAGFFT_D2Z || desc.type == FLAGFFT_Z2D)) {
      // Ascend's SIMD compiler does not support native FP64 vector arithmetic.
      return FLAGFFT_NOT_SUPPORTED;
    }

    const BackendPerformanceScope performance_policy(adaptor::backend_name(), desc.device_arch, "complex64");
    auto plan = std::make_unique<FlagFFTPlan>();
    plan->desc = std::move(desc);
    if (v2_mode != v2::V2Mode::Off) {
      std::optional<v2::V2CompiledPlan> v2_plan;
      try {
        v2_plan = v2::try_compile_v2_plan(plan->desc, v2_mode);
      } catch (const v2::PlanRejected &e) {
        std::fprintf(stderr, "[flagfft-v2] plan rejected: %s\n", e.what());
        return FLAGFFT_NOT_SUPPORTED;
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &e) {
        std::fprintf(stderr, "[flagfft-v2] plan compilation failed: %s\n", e.what());
        if (require_v2) return FLAGFFT_NOT_SUPPORTED;
      }
      if (v2_plan) {
        plan->executable.forward_request = request_from_desc(plan->desc, "forward");
        plan->executable.inverse_request = request_from_desc(plan->desc, "inverse");
        plan->executable.forward_problem_key = ProblemKey::from_request(plan->executable.forward_request);
        plan->executable.inverse_problem_key = ProblemKey::from_request(plan->executable.inverse_request);
        plan->executable.forward = std::move(v2_plan->forward);
        plan->executable.inverse = std::move(v2_plan->inverse);
        plan->executable.v2_description = std::move(v2_plan->summary);
        plan->state.initialized = true;
        auto *handle = new flagfftPlan_t();
        handle->impl = plan.release();
        *out = handle;
        return FLAGFFT_SUCCESS;
      }
      if (require_v2) return FLAGFFT_NOT_SUPPORTED;
    }

    if (!legacy_supported) return FLAGFFT_NOT_SUPPORTED;
    PlanBuilder builder;

    if (is_2d) {
      const int64_t n0 = plan->desc.n[0];
      const int64_t n1 = plan->desc.n[1];
      const int64_t batch = plan->desc.batch;
      const int64_t half_n1 = n1 / 2 + 1;
      const bool real_forward = plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_D2Z;
      const bool real_inverse = plan->desc.type == FLAGFFT_C2R || plan->desc.type == FLAGFFT_Z2D;
      const flagfftType c2c_type =
          (plan->desc.type == FLAGFFT_Z2D || plan->desc.type == FLAGFFT_D2Z || plan->desc.type == FLAGFFT_Z2Z)
              ? FLAGFFT_Z2Z
              : FLAGFFT_C2C;

      // For R2C/D2Z:
      //   Row: R2C along n1 (batch*n0), col: C2C along n0 (batch*half_n1)
      // For C2R/Z2D:
      //   Col: C2C along n0 (batch*half_n1), row: C2C along n1 (batch*n0)
      // Both use "forward" for R2C, "inverse" for C2R

      auto make_axis_request = [&](const FlagFFTPlanDesc &axis_desc,
                                   const std::string &direction) {
        FFTRequest request = request_from_desc(axis_desc, direction, plan->desc.rank);
        // Preserve the parent real-transform kind for child axes whose
        // descriptors are C2C. The marker guides plan selection; the axis
        // descriptor still determines the transform type and data layout.
        if (real_inverse) {
          request.real_transform_kind = "c2r";
        } else if (real_forward) {
          request.real_transform_kind = "r2c";
        }
        return request;
      };

      // Build row descriptor
      FlagFFTPlanDesc row_desc = plan->desc;
      row_desc.rank = 1;
      row_desc.n = {n1};
      row_desc.istride = 1;
      row_desc.ostride = 1;
      if (real_forward) {
        // R2C/D2Z row: real input -> half-packed complex output
        row_desc.type = plan->desc.type;
        row_desc.inembed = {n1};
        row_desc.onembed = {half_n1};
        row_desc.idist = n1;
        row_desc.odist = half_n1;
        row_desc.batch = batch * n0;
      } else if (real_inverse) {
        // C2R/Z2D row: C2C IFFT along n1 on full complex data
        row_desc.type = c2c_type;
        row_desc.inembed = {n1};
        row_desc.onembed = {n1};
        row_desc.idist = n1;
        row_desc.odist = n1;
        row_desc.batch = batch * n0;
      } else {
        row_desc.type = c2c_type;
        row_desc.inembed = {n1};
        row_desc.onembed = {n1};
        row_desc.idist = n1;
        row_desc.odist = n1;
        row_desc.batch = batch * n0;
      }

      FFTRequest row_forward_request = make_axis_request(row_desc, "forward");
      PlanNodePtr row_plan = lookup_or_build_root(builder, row_forward_request);
      if (!raw_supported_node(row_plan)) {
        row_plan = lookup_or_build_root(builder, make_axis_request(row_desc, "inverse"));
      }
      if (!raw_supported_node(row_plan)) {
        row_plan = raw_compatible_rader_plan(n1, builder, row_forward_request);
      }
      if (!raw_supported_node(row_plan)) {
        row_plan = raw_compatible_bluestein_plan(n1, builder, row_forward_request);
      }
      if (!raw_supported_node(row_plan)) {
        return FLAGFFT_NOT_SUPPORTED;
      }

      // Build column descriptor (always C2C/Z2Z)
      FlagFFTPlanDesc col_desc = plan->desc;
      col_desc.rank = 1;
      col_desc.type = c2c_type;
      col_desc.n = {n0};
      col_desc.inembed = {n0};
      col_desc.onembed = {n0};
      col_desc.istride = 1;
      col_desc.ostride = 1;
      col_desc.idist = n0;
      col_desc.odist = n0;
      col_desc.batch = batch * half_n1;

      // For C2R/Z2D, column FFT should be inverse (IFFT)
      // For R2C/D2Z or C2C/Z2Z, column FFT should be forward
      const std::string col_direction = real_inverse ? "inverse" : "forward";
      FFTRequest col_request = make_axis_request(col_desc, col_direction);
      PlanNodePtr col_plan = lookup_or_build_root(builder, col_request);
      if (!raw_supported_node(col_plan)) {
        col_plan = lookup_or_build_root(
            builder,
            make_axis_request(col_desc, col_direction == "forward" ? "inverse" : "forward"));
      }
      if (!raw_supported_node(col_plan)) {
        col_plan = raw_compatible_rader_plan(n0, builder, col_request);
      }
      if (!raw_supported_node(col_plan)) {
        col_plan = raw_compatible_bluestein_plan(n0, builder, col_request);
      }
      if (!raw_supported_node(col_plan)) {
        return FLAGFFT_NOT_SUPPORTED;
      }

      plan->executable.root =
          std::make_shared<TwoDimPlanNode>(n0, n1, TwoDimStrategy::RTRT, row_plan, col_plan);

      plan->executable.forward_request = request_from_desc(plan->desc, "forward");
      plan->executable.inverse_request = request_from_desc(plan->desc, "inverse");
    } else if (is_3d) {
      const int64_t n0 = plan->desc.n[0];
      const int64_t n1 = plan->desc.n[1];
      const int64_t n2 = plan->desc.n[2];
      const int64_t batch = plan->desc.batch;
      const int64_t half_n2 = n2 / 2 + 1;
      const bool real_forward = plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_D2Z;
      const bool real_inverse = plan->desc.type == FLAGFFT_C2R || plan->desc.type == FLAGFFT_Z2D;
      const flagfftType c2c_type =
          (plan->desc.type == FLAGFFT_Z2D || plan->desc.type == FLAGFFT_D2Z || plan->desc.type == FLAGFFT_Z2Z)
              ? FLAGFFT_Z2Z
              : FLAGFFT_C2C;
      const std::string origin_real_transform_kind =
          request_from_desc(plan->desc, "forward", plan->desc.rank).real_transform_kind;
      const bool maca_c2c32_single_cube = adaptor::backend_name() == "maca" &&
                                          plan->desc.device_arch == "102" && plan->desc.type == FLAGFFT_Z2Z &&
                                          plan->desc.precision == FlagFFTPrecision::Float64 && batch == 1 &&
                                          n0 == 32 && n1 == 32 && n2 == 32;

      // RTRT decomposition: FFT along the innermost axis n2, then the middle
      // axis n1, then the outermost axis n0, with a 3D axis permutation
      // between each pass.  For R2C/D2Z the innermost axis runs
      // expand + C2C + half-pack at execution time, so its sub-plan is a
      // plain C2C plan; C2R/Z2D mirrors that on the way back.
      auto build_axis_plan =
          [&](int64_t length, int64_t axis_batch, const std::string &direction) -> PlanNodePtr {
        FlagFFTPlanDesc axis_desc = plan->desc;
        axis_desc.rank = 1;
        axis_desc.type = c2c_type;
        axis_desc.n = {length};
        axis_desc.inembed = {length};
        axis_desc.onembed = {length};
        axis_desc.istride = 1;
        axis_desc.ostride = 1;
        axis_desc.idist = length;
        axis_desc.odist = length;
        axis_desc.batch = axis_batch;
        auto make_axis_request = [&](const std::string &axis_direction) {
          FFTRequest request = request_from_desc(axis_desc, axis_direction, plan->desc.rank);
          request.origin_real_transform_kind = origin_real_transform_kind;
          request.maca_3d_c2c32_single_cube = maca_c2c32_single_cube;
          return request;
        };
        FFTRequest axis_request = make_axis_request(direction);
        PlanNodePtr axis_plan = lookup_or_build_root(builder, axis_request);
        if (!raw_supported_node(axis_plan)) {
          axis_plan = lookup_or_build_root(builder,
                                           make_axis_request(direction == "forward" ? "inverse" : "forward"));
        }
        if (!raw_supported_node(axis_plan)) {
          axis_plan = raw_compatible_rader_plan(length, builder, axis_request);
        }
        if (!raw_supported_node(axis_plan)) {
          axis_plan = raw_compatible_bluestein_plan(length, builder, axis_request);
        }
        if (!raw_supported_node(axis_plan)) {
          return nullptr;
        }
        return axis_plan;
      };

      const int64_t n2_batch = batch * n0 * n1;
      const int64_t n1_batch = batch * n0 * (real_forward || real_inverse ? half_n2 : n2);
      const int64_t n0_batch = batch * n1 * (real_forward || real_inverse ? half_n2 : n2);
      const std::string axis_direction = real_inverse ? "inverse" : "forward";

      PlanNodePtr n2_plan = build_axis_plan(n2, n2_batch, axis_direction);
      PlanNodePtr n1_plan = build_axis_plan(n1, n1_batch, axis_direction);
      PlanNodePtr n0_plan = build_axis_plan(n0, n0_batch, axis_direction);
      if (n2_plan == nullptr || n1_plan == nullptr || n0_plan == nullptr) {
        return FLAGFFT_NOT_SUPPORTED;
      }

      plan->executable.root =
          std::make_shared<ThreeDimPlanNode>(n0, n1, n2, ThreeDimStrategy::RTRT, n2_plan, n1_plan, n0_plan);
      plan->executable.forward_request = request_from_desc(plan->desc, "forward");
      plan->executable.inverse_request = request_from_desc(plan->desc, "inverse");
      plan->executable.forward_request.maca_3d_c2c32_single_cube = maca_c2c32_single_cube;
      plan->executable.inverse_request.maca_3d_c2c32_single_cube = maca_c2c32_single_cube;
    } else {
      // 1D FFT: original path
      plan->executable.forward_request = request_from_desc(plan->desc, "forward");
      plan->executable.inverse_request = request_from_desc(plan->desc, "inverse");

      plan->executable.root = lookup_or_build_root(builder, plan->executable.forward_request);
      if (!raw_supported_node(plan->executable.root)) {
        plan->executable.root = lookup_or_build_root(builder, plan->executable.inverse_request);
      }
      if (!raw_supported_node(plan->executable.root)) {
        if (PlanNodePtr fallback = raw_compatible_rader_plan(plan->executable.forward_request.requested_n,
                                                             builder,
                                                             plan->executable.forward_request)) {
          plan->executable.root = std::move(fallback);
        }
      }
      if (!raw_supported_node(plan->executable.root)) {
        if (PlanNodePtr fallback = raw_compatible_bluestein_plan(plan->executable.forward_request.requested_n,
                                                                 builder,
                                                                 plan->executable.forward_request)) {
          plan->executable.root = std::move(fallback);
        }
      }
      if (!raw_supported_node(plan->executable.root)) {
        return FLAGFFT_NOT_SUPPORTED;
      }
    }

    plan->executable.forward_problem_key = ProblemKey::from_request(plan->executable.forward_request);
    plan->executable.inverse_problem_key = ProblemKey::from_request(plan->executable.inverse_request);
    plan->executable.plan_key = PlanKey::from_node(plan->executable.root);

    TritonCompiler compiler;
    if (is_2d) {
      auto two_dim = std::dynamic_pointer_cast<TwoDimPlanNode>(plan->executable.root);
      if (plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_D2Z) {
        plan->executable.forward =
            compiler.compile_raw_2d_r2c_node(two_dim, plan->executable.forward_request, plan->desc.batch);
      } else if (plan->desc.type == FLAGFFT_C2R || plan->desc.type == FLAGFFT_Z2D) {
        plan->executable.inverse =
            compiler.compile_raw_2d_c2r_node(two_dim, plan->executable.inverse_request, plan->desc.batch);
      } else {
        plan->executable.forward =
            compiler.compile_raw_2d_node(two_dim, plan->executable.forward_request, plan->desc.batch);
        plan->executable.inverse =
            compiler.compile_raw_2d_node(two_dim, plan->executable.inverse_request, plan->desc.batch);
      }
    } else if (is_3d) {
      auto three_dim = std::dynamic_pointer_cast<ThreeDimPlanNode>(plan->executable.root);
      if (plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_D2Z) {
        plan->executable.forward =
            compiler.compile_raw_3d_r2c_node(three_dim, plan->executable.forward_request, plan->desc.batch);
      } else if (plan->desc.type == FLAGFFT_C2R || plan->desc.type == FLAGFFT_Z2D) {
        plan->executable.inverse =
            compiler.compile_raw_3d_c2r_node(three_dim, plan->executable.inverse_request, plan->desc.batch);
      } else {
        plan->executable.forward =
            compiler.compile_raw_3d_node(three_dim, plan->executable.forward_request, plan->desc.batch);
        plan->executable.inverse =
            compiler.compile_raw_3d_node(three_dim, plan->executable.inverse_request, plan->desc.batch);
      }
      const char *graph_override = performance_env("FLAGFFT_HCU_3D_GRAPH");
      const char *large_graph_override = performance_env("FLAGFFT_HCU_3D_GRAPH_LARGE");
      const int64_t graph_max_elements = large_graph_override != nullptr &&
                                          std::string(large_graph_override) == "1"
                                              ? 4 * 1024 * 1024
                                              : 64 * 64 * 64;
      const bool real_transform = plan->desc.type == FLAGFFT_R2C ||
                                  plan->desc.type == FLAGFFT_D2Z ||
                                  plan->desc.type == FLAGFFT_C2R ||
                                  plan->desc.type == FLAGFFT_Z2D;
      const bool hcu_prime_real_graph =
          plan->executable.forward_request.device_type == "hcu" && real_transform &&
          plan->desc.batch == 1 && three_dim->n0 == 16 && three_dim->n1 == 997 &&
          three_dim->n2 == 64;
      const int64_t total_elements =
          plan->desc.batch * three_dim->n0 * three_dim->n1 * three_dim->n2;
      const bool graph_allowed = plan->executable.forward_request.device_type == "hcu" &&
                                 (total_elements <= graph_max_elements || hcu_prime_real_graph) &&
                                 std::getenv("FLAGFFT_PROFILE_KERNELS") == nullptr &&
                                 (graph_override == nullptr || std::string(graph_override) != "0");
      if (graph_allowed) {
        if (plan->executable.forward) {
          plan->executable.forward = std::make_shared<CompiledRawGraphNode>(plan->executable.forward);
        }
        if (plan->executable.inverse) {
          plan->executable.inverse = std::make_shared<CompiledRawGraphNode>(plan->executable.inverse);
        }
      }
    } else {
      // 1D FFT: original compilation
      if (plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_D2Z) {
        plan->executable.forward = compiler.compile_raw_r2c_node(plan->executable.root,
                                                                 plan->executable.forward_request,
                                                                 plan->desc.batch);
      } else if (plan->desc.type == FLAGFFT_C2R || plan->desc.type == FLAGFFT_Z2D) {
        plan->executable.inverse = compiler.compile_raw_c2r_node(plan->executable.root,
                                                                 plan->executable.inverse_request,
                                                                 plan->desc.batch);
      } else {
        plan->executable.forward = compiler.compile_raw_node(plan->executable.root,
                                                             plan->executable.forward_request,
                                                             plan->desc.batch);
        plan->executable.inverse = compiler.compile_raw_node(plan->executable.root,
                                                             plan->executable.inverse_request,
                                                             plan->desc.batch);
      }
    }
    const auto &multid_request = plan->executable.forward_request;
    const bool real_multid = plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_D2Z ||
                            plan->desc.type == FLAGFFT_C2R || plan->desc.type == FLAGFFT_Z2D;
    const char *cuda_graph = std::getenv("FLAGFFT_CUDA_MULTID_GRAPH");
    const char *cuda_1d_graph = std::getenv("FLAGFFT_CUDA_1D_GRAPH");
    const bool graph_requested =
        ((is_3d || (is_2d && real_multid)) &&
         (cuda_graph == nullptr || std::string(cuda_graph) == "1")) ||
        (is_2d && !real_multid && cuda_graph != nullptr && std::string(cuda_graph) == "1") ||
        (!is_2d && !is_3d && cuda_1d_graph != nullptr && std::string(cuda_1d_graph) == "1");
    if (multid_request.device_type == "cuda" && multid_request.device_arch == "sm_80" &&
        graph_requested && std::getenv("FLAGFFT_PROFILE_KERNELS") == nullptr) {
      if (plan->executable.forward) {
        plan->executable.forward = std::make_shared<CompiledRawGraphNode>(plan->executable.forward);
      }
      if (plan->executable.inverse) {
        plan->executable.inverse = std::make_shared<CompiledRawGraphNode>(plan->executable.inverse);
      }
    }
    const char *npu_graph = performance_env("FLAGFFT_NPU_GRAPH");
    if (plan->executable.forward_request.device_type == "npu" && npu_graph != nullptr &&
        (std::string(npu_graph) == "1" || std::string(npu_graph) == "auto") &&
        std::getenv("FLAGFFT_PROFILE_KERNELS") == nullptr) {
      const bool force = std::string(npu_graph) == "1";
      const auto wrap = [force](std::shared_ptr<CompiledRawNode> &node) {
        if (node && (force || !node->is_single_kernel())) {
          node = std::make_shared<CompiledRawGraphNode>(node);
        }
      };
      wrap(plan->executable.forward);
      wrap(plan->executable.inverse);
    }
    const auto &request = plan->executable.forward_request;
    const auto kind = plan->executable.root->kind;
    const bool multi_launch_1d = !is_2d && !is_3d &&
        (kind == PlanNodeKind::FourStep || kind == PlanNodeKind::Bluestein || kind == PlanNodeKind::Rader);
    const bool real_2d = is_2d && (plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_C2R);
    const bool real_1d = !is_2d && !is_3d &&
        (plan->desc.type == FLAGFFT_R2C || plan->desc.type == FLAGFFT_C2R);
    // Qualified with compact real rows at three input scales and a separate
    // mixed-radix/batch-tail case. Large and degenerate axes keep direct
    // execution unless graph replay is explicitly requested.
    const bool small_real_2d = real_2d &&
        plan->desc.n[0] >= 16 && plan->desc.n[0] <= 256 &&
        plan->desc.n[1] >= 16 && plan->desc.n[1] <= 256;
    if (request.device_type == "ix" && request.device_arch == "71" &&
        request.input_dtype == "complex64" && request.output_dtype == "complex64" &&
        (multi_launch_1d || real_1d || real_2d || is_3d)) {
      const char *setting = std::getenv("FLAGFFT_IX_PLAN_GRAPH");
      if (setting && std::string(setting) != "0" && std::string(setting) != "1") {
        throw std::runtime_error("FLAGFFT_IX_PLAN_GRAPH must be 0 or 1");
      }
      const bool enable_graph = setting ? std::string(setting) == "1" : small_real_2d;
      if (enable_graph &&
          std::getenv("FLAGFFT_PROFILE_KERNELS") == nullptr) {
        if (plan->executable.forward) {
          plan->executable.forward = std::make_shared<CompiledRawGraphNode>(plan->executable.forward);
        }
        if (plan->executable.inverse) {
          plan->executable.inverse = std::make_shared<CompiledRawGraphNode>(plan->executable.inverse);
        }
      }
    }
    if (request.device_type == "hcu") {
      const char *setting = performance_env("FLAGFFT_HCU_PLAN_GRAPH");
      const std::string graph_mode = setting ? setting : "0";
      if (graph_mode != "0" && graph_mode != "1" && graph_mode != "real_2d")
        throw std::runtime_error("FLAGFFT_HCU_PLAN_GRAPH must be 0, 1 or real_2d");
      if ((graph_mode == "1" || (graph_mode == "real_2d" && is_2d && real_multid)) &&
          std::getenv("FLAGFFT_PROFILE_KERNELS") == nullptr) {
        const auto wrap = [](std::shared_ptr<CompiledRawNode> &node) {
          if (node && !std::dynamic_pointer_cast<CompiledRawGraphNode>(node))
            node = std::make_shared<CompiledRawGraphNode>(node);
        };
        wrap(plan->executable.forward);
        wrap(plan->executable.inverse);
      }
    }
    plan->state.initialized = true;

    std::unique_ptr<flagfftPlan_t> handle(new flagfftPlan_t());
    handle->impl = plan.release();
    *out = handle.release();
    return FLAGFFT_SUCCESS;
  } catch (const std::bad_alloc &) {
    return FLAGFFT_ALLOC_FAILED;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[flagfft] plan setup failed: %s\n", e.what());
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
