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

#include "cli_tools/tune/tune.hpp"

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <system_error>

#include "cli_tools/bench/runner.hpp"
#include "flagfft/base.hpp"

namespace flagfft::cli::tune {
namespace {

class EnvironmentSetting {
 public:
  EnvironmentSetting(const char* name, const std::string& value) : name_(name) {
    if (const char* previous = std::getenv(name)) previous_ = previous;
    if (setenv(name, value.c_str(), 1) != 0) {
      throw std::system_error(errno, std::generic_category(), name);
    }
  }

  ~EnvironmentSetting() {
    if (previous_) setenv(name_, previous_->c_str(), 1);
    else unsetenv(name_);
  }

  EnvironmentSetting(const EnvironmentSetting&) = delete;
  EnvironmentSetting& operator=(const EnvironmentSetting&) = delete;

 private:
  const char* name_;
  std::optional<std::string> previous_;
};

class TuneCache {
 public:
  explicit TuneCache(const TuneOptions& options) : temporary_(!options.save) {
    if (temporary_) {
      auto pattern = (std::filesystem::temp_directory_path() / "flagfft-tune-XXXXXX").string();
      if (!mkdtemp(pattern.data())) {
        throw std::system_error(errno, std::generic_category(), "create a tuning cache");
      }
      path = pattern;
    } else {
      path = options.db_path.empty() ? default_cache_dir()
                                     : std::filesystem::path(options.db_path + ".v2");
    }
  }

  ~TuneCache() {
    if (temporary_) {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  }

  TuneCache(const TuneCache&) = delete;
  TuneCache& operator=(const TuneCache&) = delete;
  std::filesystem::path path;

 private:
  bool temporary_;
};

json timing_json(const bench::TimingStats& timing) {
  return {{"median_ms", timing.median_ms}, {"p90_ms", timing.p90_ms}};
}

}  // namespace

nlohmann::json run_decomposition_tune(const TuneOptions& options) {
  if (options.batch <= 0 || options.length <= 0) {
    throw AssertionFailure("tune length and batch must be positive");
  }
  if (options.max_candidates <= 0 || options.max_candidates > 32 ||
      options.finalists <= 0 || options.finalists > options.max_candidates) {
    throw AssertionFailure("--max-candidates must be in [1, 32] and --finalists must be in [1, max-candidates]");
  }
  if (options.screen_warmup < 0 || options.final_warmup < 0 ||
      options.screen_iters <= 0 || options.final_iters <= 0) {
    throw AssertionFailure("tune warmups must be non-negative and iterations must be positive");
  }
  if (options.api != "c2c" && options.api != "z2z") {
    throw AssertionFailure("tune --api must be c2c or z2z");
  }

  const TuneCache cache(options);
  const EnvironmentSetting cache_path("FLAGFFT_V2_CACHE_DIR", cache.path.string());
  const EnvironmentSetting route("FLAGFFT_V2_MODE", "slice4");
  const EnvironmentSetting candidates("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES",
                                      std::to_string(options.max_candidates));
  CaseSpec spec;
  spec.api = parse_fft_api(options.api);
  spec.shape = {options.length};
  spec.batch = options.batch;
  const auto measure = [&](const char* mode, int warmup, int iters) {
    const EnvironmentSetting autotune("FLAGFFT_V2_AUTOTUNE", mode);
    json result = json::object();
    for (const int direction : {FLAGFFT_FORWARD, FLAGFFT_INVERSE}) {
      spec.direction = direction;
      auto measured = bench::run_benchmark(spec, warmup, iters, true, true);
      result[direction_name(direction)] = {
          {"plan", measured.plan_description},
          {"timing", timing_json(measured.flagfft)},
          {"reference", timing_json(measured.reference)},
          {"relative_l2", measured.relative_l2},
      };
    }
    return result;
  };

  auto screened = measure("online", options.screen_warmup, options.screen_iters);
  auto winner = measure("cache", options.final_warmup, options.final_iters);
  return {
      {"status", "passed"}, {"command", "tune"}, {"mode", "v2-autotune"},
      {"shape", {options.length}}, {"api", options.api}, {"batch", options.batch},
      {"online", std::move(screened)}, {"winner", std::move(winner)},
      {"db_path", options.save ? cache.path.string() : ""},
  };
}

}  // namespace flagfft::cli::tune
