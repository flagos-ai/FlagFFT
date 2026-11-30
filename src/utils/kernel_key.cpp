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

namespace flagfft {

KernelKey KernelKey::fused_16_plane(std::string target, std::string direction, std::string dtype) {
  KernelKey key;
  key.kind = KernelKind::Fused16Plane;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = 16;
  return key;
}

KernelKey KernelKey::fused_32_real_plane(std::string target, std::string direction, std::string dtype) {
  KernelKey key;
  key.kind = KernelKind::Fused32RealPlane;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = 32;
  return key;
}

KernelKey KernelKey::fused_rect_plane(std::string target,
                                      std::string direction,
                                      std::string dtype,
                                      int64_t plane_n0,
                                      int64_t plane_n1,
                                      int64_t middle_size) {
  KernelKey key;
  key.kind = KernelKind::FusedRectPlane;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.fused_plane_n0 = plane_n0;
  key.fused_plane_n1 = plane_n1;
  key.fused_plane_middle = middle_size;
  return key;
}

KernelKey KernelKey::fused_16_cube(std::string target, std::string direction, std::string dtype) {
  KernelKey key;
  key.kind = KernelKind::Fused16Cube;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = 16;
  return key;
}

KernelKey KernelKey::fused_16_real_cube(std::string target, std::string direction, std::string dtype) {
  KernelKey key;
  key.kind = KernelKind::Fused16RealCube;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = 16;
  return key;
}

KernelKey KernelKey::fused_32_column(std::string target,
                                     std::string direction,
                                     std::string dtype,
                                     int64_t columns) {
  KernelKey key;
  key.kind = KernelKind::Fused32Column;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = columns;
  return key;
}

KernelKey KernelKey::fused_2d(
    std::string target, std::string direction, std::string dtype, int64_t length, bool transpose_output) {
  KernelKey key;
  key.kind = KernelKind::Fused2D;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = length;
  key.perm_form = transpose_output ? "transpose" : "rowmajor";
  return key;
}

KernelKey KernelKey::fused_32_plane(std::string target, std::string direction, std::string dtype) {
  KernelKey key;
  key.kind = KernelKind::Fused32Plane;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = 32;
  return key;
}

KernelKey KernelKey::fused_16_real_plane(std::string target, std::string direction, std::string dtype) {
  KernelKey key;
  key.kind = KernelKind::Fused16RealPlane;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = 16;
  return key;
}

KernelKey KernelKey::leaf(std::string target,
                          std::string direction,
                          std::string dtype,
                          int64_t length,
                          std::vector<int64_t> factors,
                          int64_t lanes,
                          int64_t num_warps,
                          std::vector<int64_t> generic_radices,
                          int64_t smem_size) {
  KernelKey key;
  key.kind = KernelKind::Leaf;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = length;
  key.factors = std::move(factors);
  key.lanes = lanes;
  key.num_warps = num_warps;
  key.generic_radices = std::move(generic_radices);
  key.smem_size = smem_size;
  return key;
}

KernelKey KernelKey::leaf_strided(std::string target,
                                  std::string direction,
                                  std::string dtype,
                                  int64_t length,
                                  std::vector<int64_t> factors,
                                  int64_t lanes,
                                  int64_t num_warps,
                                  std::vector<int64_t> generic_radices,
                                  int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::LeafStrided;
  return key;
}

KernelKey KernelKey::leaf_permuted_store(std::string target,
                                         std::string direction,
                                         std::string dtype,
                                         int64_t length,
                                         std::vector<int64_t> factors,
                                         int64_t lanes,
                                         int64_t num_warps,
                                         std::vector<int64_t> generic_radices,
                                         int64_t smem_size,
                                         std::string perm_form) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::LeafPermutedStore;
  // The three fused 3D passes share length/factors/lanes and differ only in
  // which part of the row index the output address scales, so without this the
  // key collides and every pass runs the first compiled form.
  key.perm_form = std::move(perm_form);
  return key;
}

KernelKey KernelKey::leaf_r2c(std::string target,
                              std::string direction,
                              std::string dtype,
                              int64_t length,
                              std::vector<int64_t> factors,
                              int64_t lanes,
                              int64_t num_warps,
                              std::vector<int64_t> generic_radices,
                              int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::LeafR2C;
  return key;
}

KernelKey KernelKey::leaf_r2c_permuted_store(std::string target,
                                             std::string direction,
                                             std::string dtype,
                                             int64_t length,
                                             std::vector<int64_t> factors,
                                             int64_t lanes,
                                             int64_t num_warps,
                                             std::vector<int64_t> generic_radices,
                                             int64_t smem_size,
                                             std::string perm_form) {
  KernelKey key = KernelKey::leaf_r2c(std::move(target),
                                      std::move(direction),
                                      std::move(dtype),
                                      length,
                                      std::move(factors),
                                      lanes,
                                      num_warps,
                                      std::move(generic_radices),
                                      smem_size);
  key.kind = KernelKind::LeafR2CPermutedStore;
  key.perm_form = std::move(perm_form);
  return key;
}

KernelKey KernelKey::leaf_c2r(std::string target,
                              std::string direction,
                              std::string dtype,
                              int64_t length,
                              std::vector<int64_t> factors,
                              int64_t lanes,
                              int64_t num_warps,
                              std::vector<int64_t> generic_radices,
                              int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::LeafC2R;
  return key;
}

KernelKey KernelKey::leaf_bluestein(std::string target,
                                    std::string direction,
                                    std::string dtype,
                                    int64_t prime_n,
                                    int64_t length,
                                    std::vector<int64_t> factors,
                                    int64_t lanes,
                                    int64_t num_warps,
                                    std::vector<int64_t> generic_radices,
                                    int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::LeafBluestein;
  key.bluestein_n = prime_n;
  key.bluestein_m = length;
  return key;
}

KernelKey KernelKey::leaf_rader_full(std::string target,
                                     std::string direction,
                                     std::string dtype,
                                     int64_t prime_n,
                                     int64_t length,
                                     std::vector<int64_t> factors,
                                     int64_t lanes,
                                     int64_t num_warps,
                                     std::vector<int64_t> generic_radices,
                                     int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::LeafRaderFull;
  key.rader_n = prime_n;
  key.rader_m = length;
  return key;
}

KernelKey KernelKey::leaf_rader_prepare(std::string target,
                                        std::string direction,
                                        std::string dtype,
                                        int64_t prime_n,
                                        int64_t length,
                                        std::vector<int64_t> factors,
                                        int64_t lanes,
                                        int64_t num_warps,
                                        std::vector<int64_t> generic_radices,
                                        int64_t smem_size) {
  KernelKey key = KernelKey::leaf_rader_full(std::move(target),
                                             std::move(direction),
                                             std::move(dtype),
                                             prime_n,
                                             length,
                                             std::move(factors),
                                             lanes,
                                             num_warps,
                                             std::move(generic_radices),
                                             smem_size);
  key.kind = KernelKind::LeafRaderPrepare;
  return key;
}

KernelKey KernelKey::leaf_rader_finish(std::string target,
                                       std::string direction,
                                       std::string dtype,
                                       int64_t prime_n,
                                       int64_t length,
                                       std::vector<int64_t> factors,
                                       int64_t lanes,
                                       int64_t num_warps,
                                       std::vector<int64_t> generic_radices,
                                       int64_t smem_size) {
  KernelKey key = KernelKey::leaf_rader_full(std::move(target),
                                             std::move(direction),
                                             std::move(dtype),
                                             prime_n,
                                             length,
                                             std::move(factors),
                                             lanes,
                                             num_warps,
                                             std::move(generic_radices),
                                             smem_size);
  key.kind = KernelKind::LeafRaderFinish;
  return key;
}

KernelKey KernelKey::leaf_bluestein_prepare(std::string target,
                                            std::string direction,
                                            std::string dtype,
                                            int64_t prime_n,
                                            int64_t length,
                                            std::vector<int64_t> factors,
                                            int64_t lanes,
                                            int64_t num_warps,
                                            std::vector<int64_t> generic_radices,
                                            int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::LeafBluesteinPrepare;
  key.bluestein_n = prime_n;
  key.bluestein_m = length;
  return key;
}

KernelKey KernelKey::leaf_bluestein_finish(std::string target,
                                           std::string direction,
                                           std::string dtype,
                                           int64_t prime_n,
                                           int64_t length,
                                           std::vector<int64_t> factors,
                                           int64_t lanes,
                                           int64_t num_warps,
                                           std::vector<int64_t> generic_radices,
                                           int64_t smem_size) {
  KernelKey key = KernelKey::leaf_bluestein_prepare(std::move(target),
                                                    std::move(direction),
                                                    std::move(dtype),
                                                    prime_n,
                                                    length,
                                                    std::move(factors),
                                                    lanes,
                                                    num_warps,
                                                    std::move(generic_radices),
                                                    smem_size);
  key.kind = KernelKind::LeafBluesteinFinish;
  return key;
}

KernelKey KernelKey::direct_dft(std::string target,
                                std::string direction,
                                std::string dtype,
                                int64_t length) {
  KernelKey key;
  key.kind = KernelKind::DirectDft;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.dtype = std::move(dtype);
  key.length = length;
  return key;
}

KernelKey KernelKey::direct_dft_strided(std::string target,
                                        std::string direction,
                                        std::string dtype,
                                        int64_t length) {
  KernelKey key = KernelKey::direct_dft(std::move(target), std::move(direction), std::move(dtype), length);
  key.kind = KernelKind::DirectDftStrided;
  return key;
}

KernelKey KernelKey::four_step_row(std::string target,
                                   std::string direction,
                                   std::string dtype,
                                   int64_t n1,
                                   int64_t n2,
                                   int64_t length,
                                   std::vector<int64_t> factors,
                                   int64_t lanes,
                                   int64_t num_warps,
                                   std::vector<int64_t> generic_radices,
                                   int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::FourStepRow;
  key.four_step_n1 = n1;
  key.four_step_n2 = n2;
  return key;
}

KernelKey KernelKey::four_step_row_strided(std::string target,
                                           std::string direction,
                                           std::string dtype,
                                           int64_t n1,
                                           int64_t n2,
                                           int64_t length,
                                           std::vector<int64_t> factors,
                                           int64_t lanes,
                                           int64_t num_warps,
                                           std::vector<int64_t> generic_radices,
                                           int64_t smem_size) {
  KernelKey key = KernelKey::four_step_row(std::move(target),
                                           std::move(direction),
                                           std::move(dtype),
                                           n1,
                                           n2,
                                           length,
                                           std::move(factors),
                                           lanes,
                                           num_warps,
                                           std::move(generic_radices),
                                           smem_size);
  key.kind = KernelKind::FourStepRowStrided;
  return key;
}

KernelKey KernelKey::four_step_real_row(std::string target,
                                        std::string direction,
                                        std::string dtype,
                                        int64_t n1,
                                        int64_t n2,
                                        int64_t length,
                                        std::vector<int64_t> factors,
                                        int64_t lanes,
                                        int64_t num_warps,
                                        std::vector<int64_t> generic_radices,
                                        int64_t smem_size) {
  KernelKey key = KernelKey::four_step_row(std::move(target),
                                           std::move(direction),
                                           std::move(dtype),
                                           n1,
                                           n2,
                                           length,
                                           std::move(factors),
                                           lanes,
                                           num_warps,
                                           std::move(generic_radices),
                                           smem_size);
  key.kind = KernelKind::FourStepRealRow;
  return key;
}

KernelKey KernelKey::four_step_hermitian_row(std::string target,
                                             std::string direction,
                                             std::string dtype,
                                             int64_t n1,
                                             int64_t n2,
                                             int64_t length,
                                             std::vector<int64_t> factors,
                                             int64_t lanes,
                                             int64_t num_warps,
                                             std::vector<int64_t> generic_radices,
                                             int64_t smem_size) {
  KernelKey key = KernelKey::four_step_row(std::move(target),
                                           std::move(direction),
                                           std::move(dtype),
                                           n1,
                                           n2,
                                           length,
                                           std::move(factors),
                                           lanes,
                                           num_warps,
                                           std::move(generic_radices),
                                           smem_size);
  key.kind = KernelKind::FourStepHermitianRow;
  return key;
}

KernelKey KernelKey::four_step_col(std::string target,
                                   std::string direction,
                                   std::string dtype,
                                   int64_t n1,
                                   int64_t n2,
                                   int64_t length,
                                   std::vector<int64_t> factors,
                                   int64_t lanes,
                                   int64_t num_warps,
                                   std::vector<int64_t> generic_radices,
                                   int64_t smem_size) {
  KernelKey key = KernelKey::leaf(std::move(target),
                                  std::move(direction),
                                  std::move(dtype),
                                  length,
                                  std::move(factors),
                                  lanes,
                                  num_warps,
                                  std::move(generic_radices),
                                  smem_size);
  key.kind = KernelKind::FourStepCol;
  key.four_step_n1 = n1;
  key.four_step_n2 = n2;
  return key;
}

KernelKey KernelKey::four_step_col_strided(std::string target,
                                           std::string direction,
                                           std::string dtype,
                                           int64_t n1,
                                           int64_t n2,
                                           int64_t length,
                                           std::vector<int64_t> factors,
                                           int64_t lanes,
                                           int64_t num_warps,
                                           std::vector<int64_t> generic_radices,
                                           int64_t smem_size) {
  KernelKey key = KernelKey::four_step_col(std::move(target),
                                           std::move(direction),
                                           std::move(dtype),
                                           n1,
                                           n2,
                                           length,
                                           std::move(factors),
                                           lanes,
                                           num_warps,
                                           std::move(generic_radices),
                                           smem_size);
  key.kind = KernelKind::FourStepColStrided;
  return key;
}

KernelKey KernelKey::four_step_r2c_col(std::string target,
                                       std::string direction,
                                       std::string dtype,
                                       int64_t n1,
                                       int64_t n2,
                                       int64_t length,
                                       std::vector<int64_t> factors,
                                       int64_t lanes,
                                       int64_t num_warps,
                                       std::vector<int64_t> generic_radices,
                                       int64_t smem_size) {
  KernelKey key = KernelKey::four_step_col(std::move(target),
                                           std::move(direction),
                                           std::move(dtype),
                                           n1,
                                           n2,
                                           length,
                                           std::move(factors),
                                           lanes,
                                           num_warps,
                                           std::move(generic_radices),
                                           smem_size);
  key.kind = KernelKind::FourStepR2CCol;
  return key;
}

KernelKey KernelKey::four_step_c2r_col(std::string target,
                                       std::string direction,
                                       std::string dtype,
                                       int64_t n1,
                                       int64_t n2,
                                       int64_t length,
                                       std::vector<int64_t> factors,
                                       int64_t lanes,
                                       int64_t num_warps,
                                       std::vector<int64_t> generic_radices,
                                       int64_t smem_size) {
  KernelKey key = KernelKey::four_step_col(std::move(target),
                                           std::move(direction),
                                           std::move(dtype),
                                           n1,
                                           n2,
                                           length,
                                           std::move(factors),
                                           lanes,
                                           num_warps,
                                           std::move(generic_radices),
                                           smem_size);
  key.kind = KernelKind::FourStepC2RCol;
  return key;
}

KernelKey KernelKey::bluestein_prepare(std::string target, std::string dtype, int64_t n, int64_t m) {
  KernelKey key;
  key.kind = KernelKind::BluesteinPrepare;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.bluestein_n = n;
  key.bluestein_m = m;
  return key;
}

KernelKey KernelKey::bluestein_pointwise(std::string target, std::string dtype, int64_t n, int64_t m) {
  KernelKey key;
  key.kind = KernelKind::BluesteinPointwise;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.bluestein_n = n;
  key.bluestein_m = m;
  return key;
}

KernelKey KernelKey::bluestein_finalize(std::string target, std::string dtype, int64_t n, int64_t m) {
  KernelKey key;
  key.kind = KernelKind::BluesteinFinalize;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.bluestein_n = n;
  key.bluestein_m = m;
  return key;
}

KernelKey KernelKey::rader_prepare(std::string target, std::string dtype, int64_t n, int64_t m) {
  KernelKey key;
  key.kind = KernelKind::RaderPrepare;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.rader_n = n;
  key.rader_m = m;
  return key;
}

KernelKey KernelKey::rader_pointwise(std::string target, std::string dtype, int64_t n, int64_t m) {
  KernelKey key;
  key.kind = KernelKind::RaderPointwise;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.rader_n = n;
  key.rader_m = m;
  return key;
}

KernelKey KernelKey::rader_finalize(std::string target, std::string dtype, int64_t n, int64_t m) {
  KernelKey key;
  key.kind = KernelKind::RaderFinalize;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.rader_n = n;
  key.rader_m = m;
  return key;
}

KernelKey KernelKey::reshape_pack(std::string target, std::string dtype, int64_t n1, int64_t n2) {
  KernelKey key;
  key.kind = KernelKind::ReshapePack;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.reshape_n1 = n1;
  key.reshape_n2 = n2;
  return key;
}

KernelKey KernelKey::twiddle_reshape_pack(std::string target, std::string dtype, int64_t n1, int64_t n2) {
  KernelKey key;
  key.kind = KernelKind::TwiddleReshapePack;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.reshape_n1 = n1;
  key.reshape_n2 = n2;
  return key;
}

KernelKey KernelKey::npu_grouped_fft64(
    std::string target, std::string direction, int64_t group, int64_t stride, int64_t mode, int64_t length) {
  KernelKey key;
  key.kind = KernelKind::NpuGroupedFFT64;
  key.target = std::move(target);
  key.direction = std::move(direction);
  key.length = length;
  // This family reuses the existing packing/layout key fields. All three
  // participate in equality, repr and hashing, including the real I/O mode.
  key.lanes = group;
  key.reshape_n1 = stride;
  key.reshape_n2 = mode;
  return key;
}

KernelKey KernelKey::tiled_transpose(std::string target, std::string dtype, int64_t n0, int64_t n1) {
  KernelKey key;
  key.kind = KernelKind::TiledTranspose;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.reshape_n1 = n0;
  key.reshape_n2 = n1;
  return key;
}

KernelKey KernelKey::transpose3d(
    std::string target, std::string dtype, int64_t n0, int64_t n1, int64_t n2, std::string order) {
  KernelKey key;
  key.kind = KernelKind::Transpose3D;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.transpose3d_n0 = n0;
  key.transpose3d_n1 = n1;
  key.transpose3d_n2 = n2;
  key.transpose3d_order = std::move(order);
  return key;
}

KernelKey KernelKey::real_to_complex(std::string target, std::string dtype, int64_t length) {
  KernelKey key;
  key.kind = KernelKind::RealToComplex;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.length = length;
  return key;
}

KernelKey KernelKey::r2c_half_pack(std::string target, std::string dtype, int64_t length) {
  KernelKey key;
  key.kind = KernelKind::R2CHalfPack;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.length = length;
  return key;
}

KernelKey KernelKey::r2c_packed_postprocess(std::string target, std::string dtype, int64_t length) {
  KernelKey key = KernelKey::r2c_half_pack(std::move(target), std::move(dtype), length);
  key.kind = KernelKind::R2CPackedPostprocess;
  return key;
}

KernelKey KernelKey::c2r_packed_preprocess(std::string target, std::string dtype, int64_t length) {
  KernelKey key = KernelKey::r2c_half_pack(std::move(target), std::move(dtype), length);
  key.kind = KernelKind::C2RPackedPreprocess;
  return key;
}

KernelKey KernelKey::compact_to_hermitian_full(std::string target, std::string dtype, int64_t length) {
  KernelKey key;
  key.kind = KernelKind::CompactToHermitianFull;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.length = length;
  return key;
}

KernelKey KernelKey::complex_to_real(std::string target, std::string dtype, int64_t length) {
  KernelKey key;
  key.kind = KernelKind::ComplexToReal;
  key.target = std::move(target);
  key.dtype = std::move(dtype);
  key.length = length;
  return key;
}

bool KernelKey::operator==(const KernelKey &other) const {
  return kind == other.kind && target == other.target && direction == other.direction &&
         dtype == other.dtype && length == other.length && factors == other.factors && lanes == other.lanes &&
         num_warps == other.num_warps && generic_radices == other.generic_radices &&
         smem_size == other.smem_size && four_step_n1 == other.four_step_n1 &&
         four_step_n2 == other.four_step_n2 && bluestein_n == other.bluestein_n &&
         bluestein_m == other.bluestein_m && rader_n == other.rader_n && rader_m == other.rader_m &&
         reshape_n1 == other.reshape_n1 && reshape_n2 == other.reshape_n2 &&
         transpose3d_n0 == other.transpose3d_n0 && transpose3d_n1 == other.transpose3d_n1 &&
         transpose3d_n2 == other.transpose3d_n2 && transpose3d_order == other.transpose3d_order &&
         fused_plane_n0 == other.fused_plane_n0 && fused_plane_n1 == other.fused_plane_n1 &&
         fused_plane_middle == other.fused_plane_middle && perm_form == other.perm_form &&
         permutation_span == other.permutation_span && permutation_batch == other.permutation_batch &&
         ix_warp_fft_pack == other.ix_warp_fft_pack && npu_portable_leaf == other.npu_portable_leaf &&
         npu_batch_pack == other.npu_batch_pack && hcu_full_smem == other.hcu_full_smem &&
         hcu_3d_middle_batch_pack == other.hcu_3d_middle_batch_pack &&
         hcu_packed_max_pack == other.hcu_packed_max_pack && cuda_permute_span == other.cuda_permute_span &&
         cuda_permute_batch == other.cuda_permute_batch;
}

std::string KernelKey::repr() const {
  std::ostringstream out;
  // KernelKey::repr doubles as the compiled-kernel cache key, so it has to
  // name every field that distinguishes two keys. Emitting only the fields a
  // kind happens to use made stage kernels collide: every Stockham stage of a
  // plan shares target/dtype and differs in radix, so all stages used the
  // first compiled radix.
  out << "kind=" << kernel_kind_name(kind) << ";target=" << target << ";dtype=" << dtype
      << ";direction=" << direction << ";length=" << length << ";factors=[" << join_ints(factors) << "]"
      << ";lanes=" << lanes << ";num_warps=" << num_warps << ";generic_radices=["
      << join_ints(generic_radices) << "];smem_size=" << smem_size << ";four_step_n1=" << four_step_n1
      << ";four_step_n2=" << four_step_n2 << ";bluestein_n=" << bluestein_n << ";bluestein_m=" << bluestein_m
      << ";rader_n=" << rader_n << ";rader_m=" << rader_m << ";reshape_n1=" << reshape_n1
      << ";reshape_n2=" << reshape_n2 << ";transpose3d_n0=" << transpose3d_n0
      << ";transpose3d_n1=" << transpose3d_n1 << ";transpose3d_n2=" << transpose3d_n2
      << ";fused_plane_n0=" << fused_plane_n0 << ";fused_plane_n1=" << fused_plane_n1
      << ";fused_plane_middle=" << fused_plane_middle << ";order=" << transpose3d_order
      << ";perm_form=" << perm_form << ";npu_portable_leaf=" << npu_portable_leaf
      << ";npu_batch_pack=" << npu_batch_pack << ";hcu_full_smem=" << hcu_full_smem
      << ";hcu_3d_middle_batch_pack=" << hcu_3d_middle_batch_pack
      << ";hcu_packed_max_pack=" << hcu_packed_max_pack << ";cuda_permute_span=" << cuda_permute_span
      << ";cuda_permute_batch=" << cuda_permute_batch;
  if (permutation_span > 0) out << ";permutation_span=" << permutation_span;
  if (permutation_batch > 0) out << ";permutation_batch=" << permutation_batch;
  if (ix_warp_fft_pack > 0) out << ";ix_warp_fft_pack=" << ix_warp_fft_pack;
  return out.str();
}

std::size_t KernelKeyHash::operator()(const KernelKey &key) const {
  std::size_t seed = 0;
  hash_value(seed, static_cast<int64_t>(key.kind));
  hash_value(seed, key.target);
  hash_value(seed, key.direction);
  hash_value(seed, key.dtype);
  hash_value(seed, key.length);
  hash_vector(seed, key.factors);
  hash_value(seed, key.lanes);
  hash_value(seed, key.num_warps);
  hash_vector(seed, key.generic_radices);
  hash_value(seed, key.smem_size);
  hash_value(seed, key.four_step_n1);
  hash_value(seed, key.four_step_n2);
  hash_value(seed, key.bluestein_n);
  hash_value(seed, key.bluestein_m);
  hash_value(seed, key.rader_n);
  hash_value(seed, key.rader_m);
  hash_value(seed, key.reshape_n1);
  hash_value(seed, key.reshape_n2);
  hash_value(seed, key.transpose3d_n0);
  hash_value(seed, key.transpose3d_n1);
  hash_value(seed, key.transpose3d_n2);
  hash_value(seed, key.fused_plane_n0);
  hash_value(seed, key.fused_plane_n1);
  hash_value(seed, key.fused_plane_middle);
  hash_value(seed, key.transpose3d_order);
  hash_value(seed, key.perm_form);
  hash_value(seed, key.permutation_span);
  hash_value(seed, key.permutation_batch);
  hash_value(seed, key.ix_warp_fft_pack);
  hash_value(seed, key.npu_portable_leaf);
  hash_value(seed, key.npu_batch_pack);
  hash_value(seed, key.hcu_full_smem);
  hash_value(seed, key.hcu_3d_middle_batch_pack);
  hash_value(seed, key.hcu_packed_max_pack);
  hash_value(seed, key.cuda_permute_span);
  hash_value(seed, key.cuda_permute_batch);
  return seed;
}

}  // namespace flagfft
