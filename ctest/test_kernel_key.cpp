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

#include "flagfft/core.hpp"
#include "flagfft_test.h"

#include <cstdlib>
#include <optional>
#include <string>
#include <unordered_map>

// The in-process kernel cache is keyed by KernelKey::repr().  A key entering
// the cache must describe every dimension that reaches the generator;
// otherwise two different kernels share one entry.  The regression that
// motivated these checks was a tiled-transpose pair whose forward and inverse
// dimensions collided because repr() omitted the stored n0/n1 fields.

TEST(KernelKeyRepr, TiledTransposeDistinguishesDimensions) {
  const auto forward = flagfft::KernelKey::tiled_transpose("corex:71:64", "complex64", 46189, 48);
  const auto inverse = flagfft::KernelKey::tiled_transpose("corex:71:64", "complex64", 48, 46189);
  EXPECT_NE(forward.repr(), inverse.repr());
}

TEST(KernelKeyRepr, HcuPackedRowGroupingSeparatesCompiledEntries) {
  auto single =
      flagfft::KernelKey::leaf("hcu:gfx936:64", "inverse", "complex128", 512, {8, 8, 8}, 64, 2, {}, 512);
  single.kind = flagfft::KernelKind::LeafPackedC2R;
  single.hcu_packed_max_pack = 1;
  auto grouped = single;
  grouped.hcu_packed_max_pack = 4;
  std::unordered_map<flagfft::KernelKey, int, flagfft::KernelKeyHash> cache;
  cache[single] = 11;
  cache[grouped] = 29;
  EXPECT_EQ(cache.size(), 2);
  EXPECT_EQ(cache[single], 11);
  EXPECT_EQ(cache[grouped], 29);
  EXPECT_NE(single.repr(), grouped.repr());
}

TEST(KernelKeyRepr, SameKindDifferentFieldsDiffer) {
  EXPECT_NE(flagfft::KernelKey::leaf("t", "forward", "complex64", 64, {4, 4, 4}, 16, 1, {}, 64).repr(),
            flagfft::KernelKey::leaf("t", "inverse", "complex64", 64, {4, 4, 4}, 16, 1, {}, 64).repr());
  EXPECT_NE(
      flagfft::KernelKey::four_step_col("t", "forward", "complex64", 209, 221, 46189, {19, 11}, 1, 2, {}, 256)
          .repr(),
      flagfft::KernelKey::four_step_col("t", "forward", "complex64", 209, 221, 46189, {17, 13}, 1, 2, {}, 256)
          .repr());
  EXPECT_NE(flagfft::KernelKey::transpose3d("t", "complex64", 128, 2048, 64, "021").repr(),
            flagfft::KernelKey::transpose3d("t", "complex64", 128, 2048, 64, "210").repr());
  EXPECT_NE(flagfft::KernelKey::reshape_pack("t", "complex64", 64, 128).repr(),
            flagfft::KernelKey::reshape_pack("t", "complex64", 128, 64).repr());
}

TEST(KernelKeyRepr, DistinctKindsWithSameValuesDiffer) {
  const auto reshape = flagfft::KernelKey::reshape_pack("t", "complex64", 64, 128).repr();
  const auto transpose = flagfft::KernelKey::tiled_transpose("t", "complex64", 64, 128).repr();
  EXPECT_NE(reshape, transpose);
}

TEST(KernelKeyRepr, FusedRealPlaneSizesAndKindsDiffer) {
  const auto complex = flagfft::KernelKey::fused_16_plane("maca:80:64", "forward", "complex128");
  const auto complex32 = flagfft::KernelKey::fused_32_plane("maca:80:64", "forward", "complex128");
  const auto real16 = flagfft::KernelKey::fused_16_real_plane("maca:80:64", "forward", "complex128");
  const auto real32 = flagfft::KernelKey::fused_32_real_plane("maca:80:64", "forward", "complex128");
  EXPECT_NE(complex.repr(), complex32.repr());
  EXPECT_NE(complex32.repr(), real32.repr());
  EXPECT_NE(complex.repr(), real16.repr());
  EXPECT_NE(real16.repr(), real32.repr());
}

TEST(KernelKeyRepr, RealDirectDftSeparatesBoundaryModesAndPrecision) {
  for (const auto *dtype : {"complex64", "complex128"}) {
    auto complex = flagfft::KernelKey::direct_dft("maca:80:64", "forward", dtype, 23);
    auto r2c = complex;
    r2c.kind = flagfft::KernelKind::DirectDftR2C;
    auto c2r = complex;
    c2r.kind = flagfft::KernelKind::DirectDftC2R;
    EXPECT_NE(complex.repr(), r2c.repr());
    EXPECT_NE(complex.repr(), c2r.repr());
    EXPECT_NE(r2c.repr(), c2r.repr());
    EXPECT_NE(r2c.repr().find("direct_dft_r2c"), std::string::npos);
    EXPECT_NE(c2r.repr().find("direct_dft_c2r"), std::string::npos);
    auto other_dtype = r2c;
    other_dtype.dtype = std::string(dtype) == "complex64" ? "complex128" : "complex64";
    EXPECT_NE(r2c.repr(), other_dtype.repr());
  }
}

namespace {

// Plans feed one StockhamStage key per radix through compile_kernel(); every
// stage of a plan shares target/dtype/length; repeated radices still have
// different spans, so the cache key has to separate both properties.
flagfft::KernelKey stockham_stage(const std::string &target,
                                  const std::string &direction,
                                  int64_t length,
                                  int64_t radix,
                                  int64_t span = 1,
                                  int64_t block = 128) {
  auto key = flagfft::KernelKey::direct_dft(target, direction, "complex64", length);
  key.kind = flagfft::KernelKind::StockhamStage;
  key.factors = {radix, span, block};
  return key;
}

}  // namespace

TEST(KernelKeyRepr, StockhamStageDistinguishesStages) {
  const std::string target = "npu:Ascend910B4-1:1";
  EXPECT_NE(stockham_stage(target, "forward", 16384, 8).repr(),
            stockham_stage(target, "forward", 16384, 4).repr());
  EXPECT_NE(stockham_stage(target, "forward", 16384, 8).repr(),
            stockham_stage(target, "forward", 32768, 8).repr());
  EXPECT_NE(stockham_stage(target, "forward", 16384, 8).repr(),
            stockham_stage(target, "inverse", 16384, 8).repr());
  EXPECT_NE(stockham_stage(target, "forward", 16384, 8, 1).repr(),
            stockham_stage(target, "forward", 16384, 8, 8).repr());
  EXPECT_NE(stockham_stage(target, "forward", 16384, 8, 8).repr(),
            stockham_stage(target, "forward", 16384, 8, 64).repr());
  EXPECT_NE(stockham_stage(target, "forward", 1024, 8, 8, 16).repr(),
            stockham_stage(target, "forward", 1024, 8, 8, 128).repr());
}

TEST(KernelKeyRepr, CudaPermutationConstantsSeparateCacheEntries) {
  auto dynamic = flagfft::KernelKey::direct_dft("cuda:80:32", "forward", "complex128", 256);
  dynamic.kind = flagfft::KernelKind::LeafPermutedStore;
  auto specialized = dynamic;
  specialized.cuda_permute_span = 256;
  specialized.cuda_permute_batch = 65536;
  EXPECT_FALSE(dynamic == specialized);
  EXPECT_NE(dynamic.repr(), specialized.repr());
  auto changed = specialized;
  changed.cuda_permute_span = 65536;
  EXPECT_FALSE(changed == specialized);
  EXPECT_NE(changed.repr(), specialized.repr());
  changed = specialized;
  changed.cuda_permute_batch *= 4;
  EXPECT_FALSE(changed == specialized);
  EXPECT_NE(changed.repr(), specialized.repr());
}

TEST(CudaWideLeafPlan, BoundedByHardwareAndPrecision) {
  if (flagfft::adaptor::backend_name() != "cuda") GTEST_SKIP();
  const char *previous = std::getenv("FLAGFFT_CUDA_WIDE_LEAF");
  struct Restore {
    std::optional<std::string> old;
    ~Restore() {
      if (old)
        setenv("FLAGFFT_CUDA_WIDE_LEAF", old->c_str(), 1);
      else
        unsetenv("FLAGFFT_CUDA_WIDE_LEAF");
    }
  } restore {previous ? std::optional<std::string>(previous) : std::nullopt};
  setenv("FLAGFFT_CUDA_WIDE_LEAF", "1", 1);
  for (int64_t n : {4096, 8192}) {
    flagfft::FFTRequest request;
    request.device_type = "cuda";
    request.device_arch = "sm_80";
    request.device_index = 0;
    request.raw_dim = request.normalized_dim = 1;
    request.origin_rank = 1;
    request.batch = 64;
    request.fft_length = request.requested_n = n;
    request.input_shape = {64, n};
    request.input_strides = {n, 1};
    request.input_dtype = request.output_dtype = "complex64";
    request.direction = "forward";
    request.input_layout = "contiguous";
    flagfft::PlanBuilder builder;
    auto leaf = std::dynamic_pointer_cast<flagfft::LeafPlanNode>(builder.build(n, request));
    if (n == 8192 && flagfft::adaptor::max_dynamic_smem_bytes(0) < 128 * 1024) {
      EXPECT_EQ(leaf, nullptr);
      continue;
    }
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->lanes, 256);
    EXPECT_EQ(leaf->num_warps, 8);
    request.input_dtype = request.output_dtype = "complex128";
    flagfft::PlanBuilder double_builder;
    auto double_leaf = std::dynamic_pointer_cast<flagfft::LeafPlanNode>(double_builder.build(n, request));
    EXPECT_TRUE(!double_leaf || double_leaf->lanes != 256);
  }
}

TEST(CudaMeasuredFourStep, MiddleBatchRangeHasNoPolicyGap) {
  for (const std::string dtype : {"complex64", "complex128"}) {
    for (int64_t batch : {9, 32, 64}) {
      flagfft::FFTRequest request;
      request.device_type = "unit-test";
      request.device_arch = "sm_80";
      request.raw_dim = request.normalized_dim = request.origin_rank = 1;
      request.batch = batch;
      request.fft_length = request.requested_n = 8192;
      request.input_dtype = request.output_dtype = dtype;
      request.direction = "forward";
      flagfft::PlanBuilder builder;
      auto split = std::dynamic_pointer_cast<flagfft::FourStepPlanNode>(builder.build(8192, request));
      ASSERT_NE(split, nullptr);
      EXPECT_EQ(split->n1, 128);
      EXPECT_EQ(split->n2, 64);
    }
  }
}

TEST(KernelKeyRepr, StaticPermutationSpanSeparatesCompiledLayouts) {
  auto first = flagfft::KernelKey::leaf_permuted_store("ix:71:64",
                                                       "forward",
                                                       "complex64",
                                                       256,
                                                       {16, 16},
                                                       16,
                                                       2,
                                                       {},
                                                       256,
                                                       "outer");
  const auto dynamic = first;
  first.permutation_span = 256;
  auto last = first;
  last.permutation_span = 65536;
  EXPECT_FALSE(first == dynamic);
  EXPECT_FALSE(first == last);
  EXPECT_NE(first.repr(), dynamic.repr());
  EXPECT_NE(first.repr(), last.repr());
  EXPECT_EQ(dynamic.repr().find(";permutation_span="), std::string::npos);
}

TEST(KernelKeyRepr, WarpFFTLaunchAndLegacyLeavesCannotCollide) {
  auto leaf = flagfft::KernelKey::leaf("ix:71:64", "forward", "complex64", 256, {16, 16}, 16, 2, {}, 256);
  auto four = leaf;
  four.ix_warp_fft_pack = 4;
  auto sixteen = leaf;
  sixteen.ix_warp_fft_pack = 16;
  EXPECT_FALSE(leaf == four);
  EXPECT_FALSE(four == sixteen);
  EXPECT_NE(leaf.repr(), four.repr());
  EXPECT_NE(four.repr(), sixteen.repr());
  EXPECT_EQ(leaf.repr().find(";ix_warp_fft_pack="), std::string::npos);
}
