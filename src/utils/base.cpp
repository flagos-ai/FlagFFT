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

#include "flagfft/base.hpp"

#if defined(__linux__)
#include <unistd.h>
#endif

namespace flagfft {

int64_t ceil_div(int64_t numerator, int64_t denominator) {
  return (numerator + denominator - 1) / denominator;
}

bool contains(const std::vector<int64_t> &values, int64_t value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

int64_t product(const std::vector<int64_t> &values) {
  int64_t result = 1;
  for (int64_t value : values) {
    result *= value;
  }
  return result;
}

std::string join_ints(const std::vector<int64_t> &values) {
  std::ostringstream out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out << ",";
    }
    out << values[i];
  }
  return out.str();
}

int64_t ceil_power_of_two(int64_t value) {
  if (value <= 1) {
    return 1;
  }
  int64_t result = 1;
  while (result < value) {
    result <<= 1;
  }
  return result;
}

int64_t lane_block_for(int64_t lanes) {
  return lanes <= 1 ? 1 : ceil_power_of_two(lanes);
}

std::string shell_quote(const std::string &value) {
  std::string out = "'";
  for (char ch : value) {
    if (ch == '\'') {
      out += "'\\''";
    } else {
      out += ch;
    }
  }
  out += "'";
  return out;
}

void hash_combine(std::size_t &seed, std::size_t value) {
  seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

std::filesystem::path executable_directory() {
#if defined(__linux__)
  std::array<char, 4096> buffer {};
  ssize_t length = readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
  if (length > 0) {
    return std::filesystem::path(std::string(buffer.data(), static_cast<std::size_t>(length))).parent_path();
  }
#endif
  return std::filesystem::current_path();
}

std::filesystem::path default_cache_dir() {
  const char *override_path = std::getenv("FLAGFFT_V2_CACHE_DIR");
  if (override_path && *override_path) return override_path;
  const auto adjacent = executable_directory() / ".flagfft";
  std::error_code error;
  const auto parent = std::filesystem::exists(adjacent, error) ? adjacent : adjacent.parent_path();
  if (access(parent.c_str(), W_OK) == 0) return adjacent;
  if (const char *xdg_cache = std::getenv("XDG_CACHE_HOME"); xdg_cache && *xdg_cache) {
    return std::filesystem::path(xdg_cache) / "flagfft";
  }
  if (const char *user_home = std::getenv("HOME"); user_home && *user_home) {
    return std::filesystem::path(user_home) / ".cache" / "flagfft";
  }
  return adjacent;
}

bool env_flag_enabled(const char *value) {
  if (value == nullptr) {
    return false;
  }
  std::string normalized(value);
  std::transform(normalized.begin(), normalized.end(), normalized.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return !(normalized.empty() || normalized == "0" || normalized == "false" || normalized == "off" ||
           normalized == "no");
}

}  // namespace flagfft
