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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace flagfft {

struct FFTRequest {
  int64_t fft_length = 0;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> input_strides;
  std::optional<int64_t> n;
  int64_t requested_n = 0;
  int64_t raw_dim = -1;
  int64_t normalized_dim = -1;
  std::string norm = "backward";
  std::string input_dtype;
  std::string output_dtype;
  std::string device_type;
  int64_t device_index = -1;
  std::string device_arch;
  std::string input_layout;
  bool requires_contiguous_copy = false;
  std::string direction = "forward";
  int64_t batch = 0;
};

}  // namespace flagfft
