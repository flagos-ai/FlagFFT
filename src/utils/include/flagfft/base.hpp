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

#include <flagfft.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flagfft {

inline constexpr double kPi = 3.14159265358979323846264338327950288;

bool env_flag_enabled(const char *value);

// A per-launch timer records events and synchronizes the stream, which
// requires ordinary launches and cannot be part of a graph capture.
inline bool kernel_profiling_enabled() {
  static const bool profile = env_flag_enabled(std::getenv("FLAGFFT_PROFILE_KERNELS"));
  return profile;
}
bool contains(const std::vector<int64_t> &values, int64_t value);
int64_t product(const std::vector<int64_t> &values);
std::string join_ints(const std::vector<int64_t> &values);
int64_t ceil_power_of_two(int64_t value);
int64_t ceil_div(int64_t numerator, int64_t denominator);
int64_t lane_block_for(int64_t lanes);
std::string shell_quote(const std::string &value);
std::filesystem::path executable_directory();
std::filesystem::path default_cache_dir();
void hash_combine(std::size_t &seed, std::size_t value);

template <typename T>
void hash_value(std::size_t &seed, const T &value) {
  hash_combine(seed, std::hash<T> {}(value));
}

template <typename T>
void hash_vector(std::size_t &seed, const std::vector<T> &values) {
  hash_value(seed, values.size());
  for (const T &value : values) {
    hash_value(seed, value);
  }
}

}  // namespace flagfft
