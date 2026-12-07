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

#include "flagfft/request.hpp"

namespace flagfft {

struct ProblemKey {
  int64_t fft_length = 0;
  std::vector<int64_t> input_shape;
  std::optional<int64_t> n;
  int64_t requested_n = 0;
  int64_t normalized_dim = -1;
  std::string norm;
  std::string input_dtype;
  std::string output_dtype;
  std::string device_type;
  int64_t device_index = -1;
  std::string device_arch;
  std::vector<int64_t> input_strides;
  std::string input_layout;
  bool requires_contiguous_copy = false;
  std::string direction;

  static ProblemKey from_request(const FFTRequest &request);
  bool operator==(const ProblemKey &other) const;
  std::string repr() const;
};

struct ProblemKeyHash {
  std::size_t operator()(const ProblemKey &key) const;
};

}  // namespace flagfft
