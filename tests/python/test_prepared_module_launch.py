"""Exercise the prepared HIP path with a CPU-only driver and launcher double."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER = r"""
#pragma once
#include <cassert>
using hipStream_t = void *;
constexpr int hipSuccess = 0;
inline int native_calls = 0, prepared_calls = 0, generic_calls = 0;
inline bool hook = false, fail = false;
inline const char *hipGetErrorString(int) { return "driver error"; }
inline int hipModuleLaunchKernel(void *fn, unsigned x, unsigned y, unsigned z,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                 hipStream_t stream, void **args, void **extra) {
  assert(fn == reinterpret_cast<void *>(47) && stream == reinterpret_cast<void *>(71));
  assert(x == 7 && y == 3 && z == 2 && bx == 5 * 64 && by == 1 && bz == 1);
  assert(shared == 1234 && extra == nullptr);
  assert(*static_cast<uintptr_t *>(args[0]) == 99 && *static_cast<int *>(args[1]) == -5);
  assert(*static_cast<int64_t *>(args[2]) == (int64_t{1} << 36));
  assert(!*static_cast<uintptr_t *>(args[3]) && !*static_cast<uintptr_t *>(args[4]));
  ++native_calls;
  return fail ? 1 : 0;
}
namespace triton_jit {
using DefaultStreamType = hipStream_t;
namespace detail {
inline bool get_launch_hooks_snapshot() { return hook; }
}
struct CompileOptions { int num_warps, num_stages; };
struct DefaultBackend {
  static constexpr unsigned WARP_SIZE = 64;
  static int get_device_index() { return 0; }
  struct DirectLaunch {
    void *function = reinterpret_cast<void *>(47);
    struct { unsigned shared_memory = 1234; } options;
    void launch(hipStream_t s, unsigned x, unsigned y, unsigned z, unsigned warps, void **args) const {
      ++prepared_calls;
      if (hipModuleLaunchKernel(function, x, y, z, warps * WARP_SIZE, 1, 1,
                                options.shared_memory, s, args, nullptr))
        throw std::runtime_error("driver error");
    }
  };
};
struct TritonJITFunction {
  static TritonJITFunction &get_instance(const std::string &, const std::string &) {
    static TritonJITFunction instance;
    return instance;
  }
  void compile(const std::string &, unsigned, unsigned, int) {}
  auto prepare_direct_launch(const std::string &, const CompileOptions &) {
    return std::make_shared<DefaultBackend::DirectLaunch>();
  }
  void launch_with_raw_args(hipStream_t, unsigned, unsigned, unsigned, unsigned, unsigned,
                            const std::string &, void **, std::size_t n) {
    assert(n == 5);
    ++generic_calls;
  }
};
}
"""

MAIN = r"""
#include "flagfft/base.hpp"
#include "flagfft/codegen.hpp"
#include "triton_jit/triton_jit_function.h"
namespace flagfft {
bool env_flag_enabled(const char *) { return false; }
adaptor::EventTimer::EventTimer() = default;
adaptor::EventTimer::~EventTimer() = default;
void adaptor::EventTimer::start(StreamHandle) {}
void adaptor::EventTimer::stop(StreamHandle) {}
float adaptor::EventTimer::elapsed_ms() { return 0; }
}
int main() {
  using namespace flagfft;
  JitKernel kernel;
  kernel.num_warps = 5;
  kernel.warp_size = 64;
  auto stream = reinterpret_cast<void *>(71);
  std::array args{JitKernelArg::device(99), JitKernelArg::i32(-5), JitKernelArg::i64(int64_t{1} << 36)};
  kernel.launch_args(stream, args, 7, 3, 2);
  assert(native_calls == 1 && prepared_calls == (GOOGLE_STRIP_LOG ? 0 : 1));
  hook = true;
  kernel.launch_args(stream, args, 7, 3, 2);
  hook = false;
  kernel.launch_args(nullptr, args, 7, 3, 2);
  assert(native_calls == 1 && generic_calls == 2);
  fail = true;
  try {
    kernel.launch_args(stream, args, 7, 3, 2);
    return 1;
  } catch (const std::runtime_error &error) {
    assert(std::string(error.what()).find("driver error") != std::string::npos);
  }
  kernel.direct_launch.reset();
  kernel.launch_args(stream, args, 7, 3, 2);
  assert(generic_calls == 3 && native_calls == 2);
}
"""


@pytest.mark.parametrize("strip_info", (0, 1))
def test_prepared_module_dispatch_keeps_debug_and_fallbacks(tmp_path, monkeypatch, strip_info):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires a C++20 host compiler")
    monkeypatch.delenv("FLAGFFT_HCU_PREPARED_LAUNCH", raising=False)
    header = tmp_path / "triton_jit/triton_jit_function.h"
    header.parent.mkdir()
    header.write_text(DRIVER)
    source = tmp_path / "main.cpp"
    source.write_text(MAIN)
    binary = tmp_path / "host"
    subprocess.run([
        compiler, "-std=c++20", "-DBACKEND_HCU", f"-DGOOGLE_STRIP_LOG={strip_info}",
        "-I", str(tmp_path), *("-I" + str(ROOT / inc) for inc in ("src", "src/utils/include", "include")),
        str(ROOT / "src/codegen/jit_kernel.cpp"), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([binary], check=True)
