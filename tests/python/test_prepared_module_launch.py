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


def test_raw_leaf_binds_arguments_but_relocates_endpoints(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires a C++20 host compiler")
    header = tmp_path / "triton_jit/triton_jit_function.h"
    header.parent.mkdir()
    header.write_text(DRIVER.replace("void **, std::size_t n", "void **args, std::size_t n").replace(
        "assert(n == 5);", r"""
    assert(n == 7 || n == 8);
    assert(*static_cast<uintptr_t *>(args[1]) == *static_cast<uintptr_t *>(args[0]) + 4096);
    if (n == 8) assert(*static_cast<uintptr_t *>(args[2]) == 55);
    assert(*static_cast<int32_t *>(args[n-5]) == 2);
    assert(*static_cast<int64_t *>(args[n-4]) == 128 && *static_cast<int64_t *>(args[n-3]) == 256);
    assert(!*static_cast<uintptr_t *>(args[n-2]) && !*static_cast<uintptr_t *>(args[n-1]));
    if (detail::get_launch_hooks_snapshot()) ++native_calls;
    if (fail) throw std::runtime_error("test launch failed");"""))
    source = tmp_path / "main.cpp"
    source.write_text(MAIN.split("int main()")[0] + r"""
#include "exec/prepared_leaf.hpp"
int main() {
  using namespace flagfft;
  JitKernel kernel;
  kernel.warp_size = 64;
  kernel.compile();
  for (bool roots : {false, true}) {
    PreparedLeaf leaf;
    assert(!leaf.bind(kernel, 1, 55, roots, 2, 128, 256));
    assert(leaf.bind(kernel, 1, 55, roots, 2, 128, 256, true));
    flagfftResult result{};
    auto stream = reinterpret_cast<void *>(71);
    assert(!leaf.submit(nullptr, 128, 4224, result));
    hook = true;
    assert(leaf.submit(stream, 128, 4224, result) && result == FLAGFFT_SUCCESS);
    hook = false;
    assert(leaf.submit(stream, 128, 4224, result) && result == FLAGFFT_SUCCESS);
    assert(leaf.submit(stream, 256, 4352, result) && result == FLAGFFT_SUCCESS);
    fail = true;
    assert(leaf.submit(stream, 128, 4224, result) && result == FLAGFFT_EXEC_FAILED);
    fail = false;
  }
  assert(generic_calls == 6 && native_calls == 2);
}
""")
    binary = tmp_path / "host"
    subprocess.run([
        compiler, "-std=c++20", "-I", str(tmp_path),
        *("-I" + str(ROOT / inc) for inc in ("src", "src/utils/include", "include")),
        str(ROOT / "src/codegen/jit_kernel.cpp"), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([binary], check=True, timeout=15)


# Keep both the native launch and the ordinary C API fallback observable.
LEAF_DRIVER = r"""
  if (y == 2) {
    assert(fn == reinterpret_cast<void *>(47) && stream == reinterpret_cast<void *>(71));
    assert(x == static_cast<unsigned>(native_calls + 1) && z == 1 && bx == 320 && by == 1 && bz == 1);
    assert(shared == 1234 && !extra);
    const uintptr_t chain[] = {origin, 8192, 8192, 12288, origin + 4096};
    assert(*static_cast<uintptr_t *>(args[0]) == chain[x - 1]);
    assert(*static_cast<uintptr_t *>(args[1]) == chain[x]);
    assert(*static_cast<uintptr_t *>(args[2]) == 99);
    assert(*static_cast<int32_t *>(args[3]) == -5);
    assert(*static_cast<int64_t *>(args[4]) == (int64_t{1} << 36));
    assert(!*static_cast<uintptr_t *>(args[5]) && !*static_cast<uintptr_t *>(args[6]));
    ++native_calls;
    return fail && x == 2 ? 1 : 0;
  }
  if (y == 1) {
    assert(fn == reinterpret_cast<void *>(47));
    assert((x == 7 || x == 9) && z == 1 && bx == 320 && by == 1 && bz == 1);
    assert(shared == 1234 && extra == nullptr && stream == reinterpret_cast<void *>(71));
    const auto in = *static_cast<uintptr_t *>(args[0]);
    assert(*static_cast<uintptr_t *>(args[1]) == in + 4096);
    auto k = 2;
    if (x == 9) assert(*static_cast<uintptr_t *>(args[k++]) == 55);
    assert(*static_cast<int32_t *>(args[k++]) == 2);
    assert(*static_cast<int64_t *>(args[k++]) == 128 && *static_cast<int64_t *>(args[k++]) == 128);
    assert(!*static_cast<uintptr_t *>(args[k++]) && !*static_cast<uintptr_t *>(args[k++]));
    if (in == 8192) {
      waiting.store(true);
      while (!resume.load()) std::this_thread::yield();
    }
    assert(*static_cast<uintptr_t *>(args[0]) == in);
    ++leaf_calls;
    return fail ? 1 : 0;
  }
"""

LEAF_MAIN = r"""
#include "exec/c_api_internal.hpp"
namespace flagfft {
FlagFFTPlan *checked_plan(flagfftHandle h) {
  return h ? static_cast<FlagFFTPlan *>(h->impl) : nullptr;
}
struct Normal : CompiledRawNode {
  std::string describe() const override { return "normal"; }
  flagfftResult execute(adaptor::DevicePtr, adaptor::DevicePtr, const RawExecutionContext &) const override {
    return FLAGFFT_NOT_SUPPORTED;
  }
};
}
int main() {
  using namespace flagfft;
  JitKernel kernel;
  kernel.num_warps = 5;
  kernel.warp_size = 64;
  FlagFFTPlan plan;
  auto &desc = plan.desc;
  desc.batch = 2;
  desc.inembed = {128};
  desc.onembed = {128};
  desc.idist = desc.odist = 128;
  plan.executable.inverse = plan.executable.forward = std::make_shared<Normal>();
  plan.state.initialized = true;
  flagfftPlan_t h{&plan};
  auto stream = reinterpret_cast<flagfftStream_t>(71);
  auto call = [&](uintptr_t src, uintptr_t delta, int direction = FLAGFFT_FORWARD) {
    return flagfftExecC2C(&h, reinterpret_cast<flagfftComplex *>(src),
                          reinterpret_cast<flagfftComplex *>(src + delta), direction);
  };
  auto &a = plan.forward_leaf;
  auto &b = plan.inverse_leaf;
  assert(!a.bind(kernel, 7, 0, false, 2, 128, 128));
  kernel.compile();
  assert(!b.bind(kernel, 9, 0, true, 2, 128, 128));
  assert(a.bind(kernel, 7, 0, false, 2, 128, 128));
  assert(b.bind(kernel, 9, 55, true, 2, 128, 128));
  a.input_span = b.input_span = a.output_span = b.output_span = 2048;
  assert(call(128, 4096) == FLAGFFT_NOT_SUPPORTED);
  assert(flagfftSetStream(&h, stream) == FLAGFFT_SUCCESS);
  assert(call(128, 4096) == FLAGFFT_SUCCESS);
  assert(call(256, 4096, FLAGFFT_INVERSE) == FLAGFFT_SUCCESS);
  assert(call(128, 0) == FLAGFFT_NOT_SUPPORTED);
  assert(call(136, 4096) == FLAGFFT_NOT_SUPPORTED);
  assert(call(128, 128) == FLAGFFT_INVALID_VALUE);
  assert(call(256, uintptr_t(-128)) == FLAGFFT_INVALID_VALUE);
  assert(call(0, 4096) == FLAGFFT_INVALID_VALUE);
  assert(call(128, 4096, 5) == FLAGFFT_INVALID_VALUE);
  hook = true;
  assert(call(128, 4096) == FLAGFFT_NOT_SUPPORTED);
  hook = false;
  fail = true;
  assert(call(128, 4096) == FLAGFFT_EXEC_FAILED);
  fail = false;
  assert(leaf_calls == 3);
  std::thread first([&] { assert(call(8192, 4096) == FLAGFFT_SUCCESS); });
  while (!waiting.load()) std::this_thread::yield();
  assert(call(16384, 4096) == FLAGFFT_SUCCESS);
  std::atomic<bool> switched{false};
  std::thread change([&] {
    assert(flagfftSetStream(&h, nullptr) == FLAGFFT_SUCCESS);
    switched.store(true);
  });
  while (plan.submissions.enter()) {
    plan.submissions.leave();
    std::this_thread::yield();
  }
  assert(!switched.load());
  resume.store(true);
  first.join();
  change.join();
  assert(switched.load() && leaf_calls == 5);
  assert(call(128, 4096) == FLAGFFT_NOT_SUPPORTED);

  using P = PreparedSequence;
  a.function = nullptr;
  a.sequence = std::make_shared<P>();
  auto &seq = *a.sequence;
  seq.submit = [](P &list, adaptor::StreamHandle s, flagfftResult &rc) {
    list.buffers[P::Scratch] = 8192;
    list.buffers[P::Side] = 12288;
    return list.run(s, rc);
  };
  const P::Buffer slots[] = {P::Input, P::Scratch, P::Scratch, P::Side, P::Output};
  for (unsigned j = 0; j < 4; ++j) {
    std::array args{JitKernelArg::device(0), JitKernelArg::device(0),
                    JitKernelArg::device(99), JitKernelArg::i32(-5), JitKernelArg::i64(int64_t{1} << 36)};
    seq.append(kernel, slots[j], slots[j + 1], args, j + 1, 2, 1);
    args[2] = JitKernelArg::device(1);
  }
  assert(seq.valid && seq.count == 4);
  assert(call(128, 4096) == FLAGFFT_NOT_SUPPORTED);
  assert(flagfftSetStream(&h, stream) == FLAGFFT_SUCCESS);
  for (origin = 128; origin < 512; origin += 128) {
    native_calls = 0;
    assert(call(origin, 4096) == FLAGFFT_SUCCESS && native_calls == 4);
  }
  native_calls = 0;
  assert(call(origin, 0) == FLAGFFT_NOT_SUPPORTED);
  assert(call(origin + 8, 4096) == FLAGFFT_NOT_SUPPORTED);
  assert(call(origin, 128) == FLAGFFT_INVALID_VALUE);
  hook = true;
  assert(call(origin, 4096) == FLAGFFT_NOT_SUPPORTED && !native_calls);
  hook = false;
  fail = true;
  assert(call(origin, 4096) == FLAGFFT_EXEC_FAILED && native_calls == 2);
  fail = false;
  std::array ends{JitKernelArg::device(0), JitKernelArg::device(0)};
  seq.append(kernel, P::Input, P::Output, ends, 5, 2, 1);
  assert(!seq.valid && call(origin, 4096) == FLAGFFT_NOT_SUPPORTED && native_calls == 2);
}
"""


def test_static_leaf_uses_local_slots_and_drains_before_stream_replacement(tmp_path, monkeypatch):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires a C++20 host compiler")
    monkeypatch.delenv("FLAGFFT_HCU_PREPARED_LAUNCH", raising=False)
    header = tmp_path / "triton_jit/triton_jit_function.h"
    header.parent.mkdir()
    driver = DRIVER.replace("#include <cassert>", """#include <cassert>
#include <atomic>
#include <thread>
inline uintptr_t origin = 0;
inline std::atomic<int> leaf_calls{0};
inline std::atomic<bool> waiting{false}, resume{false};""")
    header.write_text(driver.replace("void **extra) {", "void **extra) {" + LEAF_DRIVER))
    source = tmp_path / "main.cpp"
    source.write_text(MAIN.split("int main()")[0] + LEAF_MAIN)
    binary = tmp_path / "host"
    subprocess.run([
        compiler, "-std=c++20", "-pthread", "-DBACKEND_HCU", "-DGOOGLE_STRIP_LOG=1",
        "-I", str(tmp_path), *("-I" + str(ROOT / inc) for inc in ("src", "src/utils/include", "include")),
        str(ROOT / "src/codegen/jit_kernel.cpp"), str(ROOT / "src/exec/c_api_exec.cpp"),
        str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([binary], check=True, timeout=15)
