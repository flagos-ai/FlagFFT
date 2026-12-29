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

#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace {

class AutotuneMode {
 public:
  explicit AutotuneMode(const char* mode) {
    if (const char* old = std::getenv("FLAGFFT_V2_AUTOTUNE")) previous_ = old;
    setenv("FLAGFFT_V2_AUTOTUNE", mode, 1);
  }
  ~AutotuneMode() {
    if (previous_) setenv("FLAGFFT_V2_AUTOTUNE", previous_->c_str(), 1);
    else unsetenv("FLAGFFT_V2_AUTOTUNE");
  }

 private:
  std::optional<std::string> previous_;
};

TEST(MacaPrimeTune, OnlineWinnerIsReusedByCache) {
  constexpr int length = 257;
  std::string selected;
  for (const auto* mode : {"online", "cache"}) {
    AutotuneMode setting(mode);
    flagfftHandle plan = nullptr;
    ASSERT_EQ(flagfftPlan1d(&plan, length, FLAGFFT_C2C, 7), FLAGFFT_SUCCESS);
    const char* description = flagfftGetPlanDescription(plan);
    EXPECT_NE(description, nullptr);
    std::string current = description ? description : "";
    EXPECT_NE(current.find("V2Router("), std::string::npos);
    if (std::string_view(mode) == "cache") {
      EXPECT_NE(current.find("autotune=cache_hit"), std::string::npos);
    }
    for (const auto suffix : {",autotune=online", ",autotune=cache_hit"}) {
      for (auto offset = current.find(suffix); offset != std::string::npos; offset = current.find(suffix)) {
        current.erase(offset, std::char_traits<char>::length(suffix));
      }
    }
    if (selected.empty()) selected = current;
    else EXPECT_EQ(current, selected);
    EXPECT_EQ(flagfftDestroy(plan), FLAGFFT_SUCCESS);
  }
}

}  // namespace
