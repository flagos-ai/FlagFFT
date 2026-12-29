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

#include "flagfft_test.h"

using namespace flagfft_test;

class Z2ZInvBSBatch_Test : public ::testing::TestWithParam<Test1DParam> {
 protected:
  void SetUp() override {
    if (!device_supports_fp64()) GTEST_SKIP() << "device lacks FP64";
    auto p = GetParam();
    N = p.N;
    batch = p.batch;
    total = N * batch;

    plan = nullptr;
    Plan1d(&plan, N, FLAGFFT_Z2Z, batch);

    h_in = random_double_complex(total, accuracy_seed(FLAGFFT_Z2Z, N, batch));

    auto bytes = total * sizeof(flagfftDoubleComplex);
    in_memory.allocate(bytes);
    out_memory.allocate(bytes);
    ref_memory.allocate(bytes);
    d_in = static_cast<flagfftDoubleComplex*>(in_memory.data());
    d_out = static_cast<flagfftDoubleComplex*>(out_memory.data());
    d_ref = static_cast<flagfftDoubleComplex*>(ref_memory.data());
    ASSERT_NE(d_in, nullptr);
    ASSERT_NE(d_out, nullptr);
    ASSERT_NE(d_ref, nullptr);

    in_memory.copy_from_host(h_in.data(), bytes);
  }

  void TearDown() override {
    if (plan) flagfftDestroy(plan);
  }

  int N = 0;
  int batch = 0;
  int total = 0;
  flagfftHandle plan = nullptr;
  std::vector<flagfftDoubleComplex> h_in;
  flagfft::adaptor::Memory in_memory;
  flagfft::adaptor::Memory out_memory;
  flagfft::adaptor::Memory ref_memory;
  flagfftDoubleComplex* d_in = nullptr;
  flagfftDoubleComplex* d_out = nullptr;
  flagfftDoubleComplex* d_ref = nullptr;
};

TEST_P(Z2ZInvBSBatch_Test, InverseVsReference) {
  if (should_skip_direction(FLAGFFT_INVERSE)) {
    GTEST_SKIP() << "direction=inverse skipped by --direction flag";
  }
  RefPlanHandle ref;
  ref_plan_1d(ref, N, FLAGFFT_Z2Z, batch);
  std::vector<flagfftDoubleComplex> h_out(total);
  std::vector<flagfftDoubleComplex> h_ref(total);
  for (double scale : filter_scales()) {
    auto input = h_in;
    scale_input(input, scale);
    in_memory.copy_from_host(input.data(), total * sizeof(flagfftDoubleComplex));
    ExecZ2Z(plan, d_in, d_out, FLAGFFT_INVERSE);
    ref_exec_z2z(ref, d_in, d_ref, FLAGFFT_INVERSE);
    out_memory.copy_to_host(h_out.data(), total * sizeof(flagfftDoubleComplex));
    ref_memory.copy_to_host(h_ref.data(), total * sizeof(flagfftDoubleComplex));
    expect_reference_accuracy(error_stats(h_out.data(), h_ref.data(), N, batch),
                              FLAGFFT_Z2Z,
                              N,
                              batch,
                              input_scale_name(scale));
  }
}

TEST_P(Z2ZInvBSBatch_Test, Roundtrip) {
  auto* d_mid = d_ref;
  ExecZ2Z(plan, d_in, d_mid, FLAGFFT_FORWARD);
  ExecZ2Z(plan, d_mid, d_out, FLAGFFT_INVERSE);

  std::vector<flagfftDoubleComplex> h_out(total);
  std::vector<flagfftDoubleComplex> h_expected(total);
  out_memory.copy_to_host(h_out.data(), total * sizeof(flagfftDoubleComplex));

  for (int i = 0; i < total; ++i) {
    h_expected[i].x = h_in[i].x * N;
    h_expected[i].y = h_in[i].y * N;
  }
  expect_roundtrip_accuracy(error_stats(h_out.data(), h_expected.data(), N, batch),
                            FLAGFFT_Z2Z,
                            FLAGFFT_Z2Z,
                            N,
                            batch);
}

INSTANTIATE_TEST_SUITE_P(All,
                         Z2ZInvBSBatch_Test,
                         ::testing::ValuesIn(override_params(Generate1DParamsBSExtendedSmallBatch())),
                         [](const auto& info) {
                           return std::to_string(info.param.N) + "x" + std::to_string(info.param.batch);
                         });
