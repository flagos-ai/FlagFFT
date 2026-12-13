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
#include "flagfft_test.h"
#include <array>

#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>

namespace {

void ExpectPlanContains(flagfftHandle plan, const std::string& expected) {
  const char* raw_desc = flagfftGetPlanDescription(plan);
  ASSERT_NE(raw_desc, nullptr);
  std::string desc(raw_desc);
  EXPECT_NE(desc.find(expected), std::string::npos);
}

}  // namespace

// =========================================================================
// 1D plan tests
// =========================================================================

TEST(Plan1D, CreateDestroyAllTypes) {
  flagfftType types[] = {FLAGFFT_C2C, FLAGFFT_Z2Z, FLAGFFT_R2C, FLAGFFT_D2Z, FLAGFFT_C2R, FLAGFFT_Z2D};
  for (auto type : types) {
    flagfftHandle plan = nullptr;
    if (flagfft_test::is_double_precision(type) && !flagfft_test::device_supports_fp64()) {
      plan = reinterpret_cast<flagfftHandle>(1);
      EXPECT_EQ(flagfftPlan1d(&plan, 256, type, 1), FLAGFFT_NOT_SUPPORTED);
      EXPECT_EQ(plan, nullptr);
      continue;
    }
    ASSERT_EQ(flagfftPlan1d(&plan, 256, type, 1), FLAGFFT_SUCCESS);
    EXPECT_NE(plan, nullptr);
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
  }
}

TEST(Plan1D, WithBatch) {
  flagfftHandle plan = nullptr;
  EXPECT_EQ(flagfftPlan1d(&plan, 128, FLAGFFT_C2C, 4), FLAGFFT_SUCCESS);
  EXPECT_NE(plan, nullptr);
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan1D, BatchedFourStepKeepsBothAxes) {
  for (auto type : {FLAGFFT_C2C, FLAGFFT_R2C, FLAGFFT_C2R}) {
    SCOPED_TRACE(type);
    flagfftHandle plan = nullptr;
    ASSERT_EQ(flagfftPlan1d(&plan, 16384, type, 64), FLAGFFT_SUCCESS);
    const char* raw = flagfftGetPlanDescription(plan);
    const std::string desc = raw ? raw : "";
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
    const auto forward = desc.find("-- Forward execution --");
    const auto inverse = desc.find("-- Inverse execution --");
    if (type != FLAGFFT_R2C) {
      ASSERT_NE(inverse, std::string::npos);
    }
    ASSERT_LT(forward, inverse);
    const auto check_axes = [](const std::string& section) {
      EXPECT_NE(section.find("FourStep(n="), std::string::npos);
      EXPECT_NE(section.find("io_layout=fourstep_row"), std::string::npos);
      EXPECT_NE(section.find("io_layout=fourstep_col"), std::string::npos);
    };
    if (type != FLAGFFT_C2R) check_axes(desc.substr(forward, inverse - forward));
    if (type != FLAGFFT_R2C) check_axes(desc.substr(inverse));
  }
}

TEST(Plan1D, MixedFourStepKeepsBothDirections) {
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlan1d(&plan, 46189, FLAGFFT_C2C, 1), FLAGFFT_SUCCESS);
  const char* raw = flagfftGetPlanDescription(plan);
  const std::string desc = raw ? raw : "";
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
  const auto inverse = desc.find("-- Inverse execution --");
  ASSERT_NE(inverse, std::string::npos);
  for (const auto& section : {desc.substr(0, inverse), desc.substr(inverse)}) {
    EXPECT_NE(section.find("FourStep(n="), std::string::npos);
    if (section.find("V2FourStep(n=") != std::string::npos) {
      EXPECT_NE(section.find("row=V2Stockham("), std::string::npos);
      EXPECT_NE(section.find("col=V2Stockham("), std::string::npos);
      EXPECT_NE(section.find("twiddle=["), std::string::npos);
      EXPECT_NE(section.find("transpose=["), std::string::npos);
    }
  }
}

TEST(Plan1D, ShortComplexStaysSingleLeaf) {
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlan1d(&plan, 2048, FLAGFFT_C2C, 64), FLAGFFT_SUCCESS);
  ExpectPlanContains(plan, "V2Leaf(");
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan1D, InvalidParameters) {
  flagfftHandle plan = nullptr;
  // Zero size
  flagfftResult r = flagfftPlan1d(&plan, 0, FLAGFFT_C2C, 1);
  EXPECT_EQ(r, FLAGFFT_INVALID_SIZE);
  EXPECT_EQ(plan, nullptr);

  // Null plan pointer
  r = flagfftPlan1d(nullptr, 256, FLAGFFT_C2C, 1);
  EXPECT_EQ(r, FLAGFFT_INVALID_VALUE);
}

TEST(Plan1D, GetDescription) {
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlan1d(&plan, 256, FLAGFFT_C2C, 1), FLAGFFT_SUCCESS);
  const char* desc = flagfftGetPlanDescription(plan);
  EXPECT_NE(desc, nullptr);
  EXPECT_NE(std::strstr(desc, "V2Router("), nullptr);
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan1D, PrimeLengthUsesV2) {
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlan1d(&plan, 67, FLAGFFT_C2C, 1), FLAGFFT_SUCCESS);
  const char* desc = flagfftGetPlanDescription(plan);
  ASSERT_NE(desc, nullptr);
  ExpectPlanContains(plan, "V2Router(");
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan1D, PrimeLengthSupportsReal) {
  flagfftHandle plan = nullptr;
  EXPECT_EQ(flagfftPlan1d(&plan, 67, FLAGFFT_R2C, 1), FLAGFFT_SUCCESS);
  EXPECT_NE(plan, nullptr);
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan1D, PrimeConvolutionPreservesDirections) {
  for (auto type : {FLAGFFT_C2C, FLAGFFT_R2C, FLAGFFT_C2R}) {
    flagfftHandle plan = nullptr;
    ASSERT_EQ(flagfftPlan1d(&plan, 2053, type, 3), FLAGFFT_SUCCESS);
    const auto* raw = flagfftGetPlanDescription(plan);
    const std::string desc = raw ? raw : "";
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
    EXPECT_NE(desc.find("V2Router("), std::string::npos);
    const auto check = [&](const char* header) {
      const auto pos = desc.find(header);
      ASSERT_NE(pos, std::string::npos);
      const auto section = desc.substr(pos, desc.find("\n-- ", pos + 1) - pos);
      if (section.find("V2Bluestein(") != std::string::npos) {
        EXPECT_NE(section.find("conv=8192"), std::string::npos);
        EXPECT_NE(section.find("planes=2"), std::string::npos);
        EXPECT_NE(section.find("forward=V2Stockham("), std::string::npos);
        EXPECT_NE(section.find("inverse=V2Stockham("), std::string::npos);
        EXPECT_NE(section.find("v2_bluestein_pointwise"), std::string::npos);
      } else {
        EXPECT_NE(section.find("V2BluesteinFourStep("), std::string::npos);
      }
    };
    if (type != FLAGFFT_C2R) check("-- Forward execution --");
    if (type != FLAGFFT_R2C) check("-- Inverse execution --");
  }
}

// =========================================================================
// 2D plan tests
// =========================================================================

TEST(Plan2D, CreateDestroyAllTypes) {
  flagfftType types[] = {FLAGFFT_C2C, FLAGFFT_Z2Z};
  for (auto type : types) {
    flagfftHandle plan = nullptr;
    if (flagfft_test::is_double_precision(type) && !flagfft_test::device_supports_fp64()) {
      plan = reinterpret_cast<flagfftHandle>(1);
      EXPECT_EQ(flagfftPlan2d(&plan, 64, 32, type), FLAGFFT_NOT_SUPPORTED);
      EXPECT_EQ(plan, nullptr);
      continue;
    }
    ASSERT_EQ(flagfftPlan2d(&plan, 64, 32, type), FLAGFFT_SUCCESS);
    EXPECT_NE(plan, nullptr);
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
  }
}

TEST(Plan2D, BatchedPlanManyComplex) {
  int n[2] = {64, 32};
  const int dist = n[0] * n[1];
  flagfftHandle plan = nullptr;
  EXPECT_EQ(flagfftPlanMany(&plan, 2, n, nullptr, 1, dist, nullptr, 1, dist, FLAGFFT_C2C, 4),
            FLAGFFT_SUCCESS);
  EXPECT_NE(plan, nullptr);
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan2D, RealTypesSupported) {
  // R2C/D2Z forward and C2R/Z2D inverse are now supported
  flagfftType forward_types[] = {FLAGFFT_R2C, FLAGFFT_D2Z};
  for (auto type : forward_types) {
    flagfftHandle plan = nullptr;
    if (flagfft_test::is_double_precision(type) && !flagfft_test::device_supports_fp64()) {
      plan = reinterpret_cast<flagfftHandle>(1);
      EXPECT_EQ(flagfftPlan2d(&plan, 64, 32, type), FLAGFFT_NOT_SUPPORTED);
      EXPECT_EQ(plan, nullptr);
      continue;
    }
    ASSERT_EQ(flagfftPlan2d(&plan, 64, 32, type), FLAGFFT_SUCCESS);
    EXPECT_NE(plan, nullptr);
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
  }
  flagfftType inverse_types[] = {FLAGFFT_C2R, FLAGFFT_Z2D};
  for (auto type : inverse_types) {
    flagfftHandle plan = nullptr;
    if (flagfft_test::is_double_precision(type) && !flagfft_test::device_supports_fp64()) {
      plan = reinterpret_cast<flagfftHandle>(1);
      EXPECT_EQ(flagfftPlan2d(&plan, 64, 32, type), FLAGFFT_NOT_SUPPORTED);
      EXPECT_EQ(plan, nullptr);
      continue;
    }
    ASSERT_EQ(flagfftPlan2d(&plan, 64, 32, type), FLAGFFT_SUCCESS);
    EXPECT_NE(plan, nullptr);
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
  }
}

TEST(Plan2D, CustomStrideNotSupportedYet) {
  int n[2] = {64, 32};
  flagfftHandle plan = nullptr;
  EXPECT_EQ(flagfftPlanMany(&plan, 2, n, nullptr, 2, n[0] * n[1], nullptr, 1, n[0] * n[1], FLAGFFT_C2C, 1),
            FLAGFFT_NOT_SUPPORTED);
  EXPECT_EQ(plan, nullptr);
}

TEST(Plan2D, PaddedDistancesPreserved) {
  // A mixed-radix plane exposes the configured pitches in its pass description.
  int n[2] = {64, 30};
  constexpr int logical = 64 * 30;
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlanMany(&plan, 2, n, nullptr, 1, logical + 16, nullptr, 1,
                            logical + 32, FLAGFFT_C2C, 2), FLAGFFT_SUCCESS);
  ExpectPlanContains(plan, "input_batch_pitch=1936");
  ExpectPlanContains(plan, "output_batch_pitch=1952");
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan2D, InvalidParameters) {
  flagfftHandle plan = nullptr;
  EXPECT_EQ(flagfftPlan2d(&plan, 0, 32, FLAGFFT_C2C), FLAGFFT_INVALID_SIZE);
  EXPECT_EQ(plan, nullptr);
  EXPECT_EQ(flagfftPlan2d(nullptr, 64, 32, FLAGFFT_C2C), FLAGFFT_INVALID_VALUE);
}

TEST(Plan2D, GetDescription) {
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlan2d(&plan, 64, 32, FLAGFFT_C2C), FLAGFFT_SUCCESS);
  const char* desc = flagfftGetPlanDescription(plan);
  EXPECT_NE(desc, nullptr);
  EXPECT_NE(std::strstr(desc, "V2Router("), nullptr);
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan2D, PrimeAxisUsesV2) {
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlan2d(&plan, 67, 32, FLAGFFT_C2C), FLAGFFT_SUCCESS);
  const char* desc = flagfftGetPlanDescription(plan);
  ASSERT_NE(desc, nullptr);
  ExpectPlanContains(plan, "V2Router(");
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

// =========================================================================
// 3D plan tests
// =========================================================================

TEST(Plan3D, CreateDestroyAllTypes) {
  flagfftType types[] = {FLAGFFT_C2C, FLAGFFT_Z2Z, FLAGFFT_R2C, FLAGFFT_D2Z, FLAGFFT_C2R, FLAGFFT_Z2D};
  for (auto type : types) {
    flagfftHandle plan = nullptr;
    if (flagfft_test::is_double_precision(type) && !flagfft_test::device_supports_fp64()) {
      plan = reinterpret_cast<flagfftHandle>(1);
      EXPECT_EQ(flagfftPlan3d(&plan, 32, 16, 8, type), FLAGFFT_NOT_SUPPORTED);
      EXPECT_EQ(plan, nullptr);
      continue;
    }
    ASSERT_EQ(flagfftPlan3d(&plan, 32, 16, 8, type), FLAGFFT_SUCCESS);
    ASSERT_NE(plan, nullptr);
    const char* desc = flagfftGetPlanDescription(plan);
    ASSERT_NE(desc, nullptr);
    EXPECT_NE(std::strstr(desc, "V2Router("), nullptr);

    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
  }
}

TEST(Plan3D, PrimeAxisUsesV2) {
  flagfftHandle plan = nullptr;
  ASSERT_EQ(flagfftPlan3d(&plan, 32, 67, 8, FLAGFFT_C2C), FLAGFFT_SUCCESS);
  const char* desc = flagfftGetPlanDescription(plan);
  ASSERT_NE(desc, nullptr);
  ExpectPlanContains(plan, "V2Router(");
  EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
}

TEST(Plan3D, DenseVolumesSpanLaunchBoundaries) {
  // Include a one-line tail and a middle pass requiring multiple CTAs per line.
  for (const auto& shape : {std::array<int, 3>{256, 256, 256}, {128, 2048, 64}}) {
    for (auto type : {FLAGFFT_C2C, FLAGFFT_R2C, FLAGFFT_C2R}) {
      auto n = shape;
      const int full = n[0] * n[1] * n[2];
      const int half = n[0] * n[1] * (n[2] / 2 + 1);
      flagfftHandle plan = nullptr;
      ASSERT_EQ(flagfftPlanMany(&plan, 3, n.data(), nullptr, 1, type == FLAGFFT_C2R ? half : full,
                                nullptr, 1, type == FLAGFFT_R2C ? half : full, type, 4), FLAGFFT_SUCCESS);
      const char* raw = flagfftGetPlanDescription(plan);
      const std::string desc = raw ? raw : "";
      EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
      EXPECT_NE(desc.find("V2Router("), std::string::npos);
      if (desc.find("tile_lines=") != std::string::npos) {
        EXPECT_NE(desc.find("batch_chunk=1,"), std::string::npos);
      }
    }
  }
}

TEST(Plan3D, PitchedPrimeAxis) {
  for (auto type : {FLAGFFT_C2C, FLAGFFT_R2C, FLAGFFT_C2R}) {
    int n[] = {16, 997, 64};
    const int full = n[0] * n[1] * n[2];
    const int half = n[0] * n[1] * (n[2] / 2 + 1);
    flagfftHandle plan = nullptr;
    ASSERT_EQ(flagfftPlanMany(&plan, 3, n, nullptr, 1, type == FLAGFFT_C2R ? half : full,
                              nullptr, 1, type == FLAGFFT_R2C ? half : full, type, 4), FLAGFFT_SUCCESS);
    const auto* raw = flagfftGetPlanDescription(plan);
    const std::string desc = raw ? raw : "";
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
    EXPECT_NE(desc.find("V2Router("), std::string::npos);
    if (desc.find("second=Bluestein(") != std::string::npos) {
      EXPECT_NE(desc.find("planes=2"), std::string::npos);
      EXPECT_NE(desc.find("forward=Stockham("), std::string::npos);
      EXPECT_NE(desc.find("inverse=Stockham("), std::string::npos);
      EXPECT_NE(desc.find(type == FLAGFFT_C2C ? "second_lines=1024" : "second_lines=528"),
                std::string::npos);
    }
  }
}

TEST(Plan3D, InvalidParameters) {
  flagfftHandle plan = nullptr;
  EXPECT_EQ(flagfftPlan3d(&plan, 0, 16, 8, FLAGFFT_C2C), FLAGFFT_INVALID_SIZE);
  EXPECT_EQ(plan, nullptr);
  EXPECT_EQ(flagfftPlan3d(nullptr, 32, 16, 8, FLAGFFT_C2C), FLAGFFT_INVALID_VALUE);
}
