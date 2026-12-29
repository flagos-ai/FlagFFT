"""Run the production JitKernel and optional NPU collector against a CPU driver double."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from jit_witness_receipt import classify, read_json, read_trace

ROOT = Path(__file__).resolve().parents[2]

DRIVER_HEADER = """
#pragma once
#include <cstdint>
typedef int rtError_t;
constexpr int RT_ERROR_NONE = 0;
struct rtDevBinary_t { const void *data; uint32_t length; };
extern "C" rtError_t rtDevBinaryRegister(const rtDevBinary_t *, void **);
extern "C" rtError_t rtFunctionRegister(void *, const void *, const char *, const void *, uint32_t);
extern "C" rtError_t rtKernelLaunch(const void *, uint32_t, void *, uint32_t, void *, void *);
"""

DRIVER = """
#include "runtime/runtime/rt.h"
#include <cstring>

extern "C" rtError_t rtDevBinaryRegister(const rtDevBinary_t *binary, void **module) {
  if (binary->length != 4 || std::memcmp(binary->data, "code", 4)) return 1;
  *module = reinterpret_cast<void *>(71);
  return 0;
}
extern "C" rtError_t rtFunctionRegister(void *module, const void *fn, const char *,
                                        const void *entry, uint32_t) {
  return module != reinterpret_cast<void *>(71) || fn != reinterpret_cast<void *>(81) ||
         std::strcmp(static_cast<const char *>(entry), "leaf");
}
extern "C" rtError_t rtKernelLaunch(const void *fn, uint32_t blocks, void *args, uint32_t bytes,
                                    void *, void *stream) {
  return fn != reinterpret_cast<void *>(81) || blocks != 12 || bytes != 4 ||
         *static_cast<int *>(args) != -42 || stream != reinterpret_cast<void *>(99);
}
"""

JIT_HEADER = """
#pragma once
#include <stdexcept>
#include <string>
#include <unordered_map>
#include "runtime/runtime/rt.h"

extern void (*on_compile)(const char *);
namespace triton_jit {
using DefaultStreamType = void *;
struct CompileOptions {
  int num_warps = 1, num_stages = 1;
  std::unordered_map<std::string, std::string> extra;
};
struct DefaultBackend {
  static constexpr int WARP_SIZE = 1;
  static int get_device_index() { return 0; }
  struct DirectLaunch {
    void *kernel = reinterpret_cast<void *>(81);
    void launch(void *stream, unsigned x, unsigned y, unsigned z, void **args) {
      if (rtKernelLaunch(kernel, x*y*z, args[0], sizeof(int), nullptr, stream))
        throw std::runtime_error("driver launch arguments");
    }
  };
};
struct TritonJITFunction {
  std::string path;
  static TritonJITFunction &get_instance(const std::string &path, const std::string &) {
    static TritonJITFunction instance{path};
    return instance;
  }
  void compile(const std::string &, const CompileOptions &, int) {
    if (on_compile) on_compile(path.c_str());
  }
  std::shared_ptr<DefaultBackend::DirectLaunch>
  prepare_direct_launch(const std::string &, const CompileOptions &) {
    auto launch = std::make_shared<DefaultBackend::DirectLaunch>();
    rtDevBinary_t binary{"code", 4};
    void *module = nullptr;
    if (rtDevBinaryRegister(&binary, &module) ||
        rtFunctionRegister(module, launch->kernel, "stub", "leaf", 0))
      throw std::runtime_error("driver load");
    return launch;
  }
};
}
"""

FIXTURE = """
#include "flagfft/base.hpp"
#include "flagfft/codegen.hpp"

void (*on_compile)(const char *) = nullptr;
static int starts = 0, stops = 0, samples = 0;
namespace flagfft {
bool env_flag_enabled(const char *value) { return value && std::strcmp(value, "1") == 0; }
adaptor::EventTimer::EventTimer() = default;
adaptor::EventTimer::~EventTimer() = default;
void adaptor::EventTimer::start(StreamHandle) { ++starts; }
void adaptor::EventTimer::stop(StreamHandle) { ++stops; }
float adaptor::EventTimer::elapsed_ms() { ++samples; return 1.0f; }
}
static flagfft::JitKernel kernel;
extern "C" void plan(const char *source, void (*observer)(const char *)) {
  on_compile = observer;
  kernel.kernel_name = "leaf";
  kernel.module_path = source;
  kernel.signature = "i32";
  kernel.warp_size = 1;
  kernel.compile();
}
extern "C" void execute() {
  const auto arg = flagfft::JitKernelArg::i32(-42);
  kernel.launch_args(reinterpret_cast<void *>(99), std::span(&arg, 1), 2, 3, 2);
}
extern "C" bool check_timer() { return starts == 100 && stops == 100 && samples == 100; }
"""

WORKER = """
import ctypes as c
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

from jit_witness_receipt import observe_compiler, oracle_receipt, strict_json

root, library = map(Path, sys.argv[1:])
lib = c.CDLL(str(library), c.RTLD_GLOBAL)
source = root / 'leaf.py'
source.write_text('source')
objects = root / 'objects'
options = {'structured_join_lowering': 'auto', 'enable_auto_blockify': 'false'}

def compile_kernel(*args):
    (root / 'leaf.json').write_text('{"shared":0}')
    (root / 'leaf.npubin').write_bytes(b'code')
    return str(root)

compiler = SimpleNamespace(compile_a_kernel=compile_kernel)
callback = c.CFUNCTYPE(None, c.c_char_p)
observe = callback(lambda p: compiler.compile_a_kernel(os.fsdecode(p), 'leaf', 'i32', 1, 1, 0, options))
lib.plan.argtypes = [c.c_char_p, callback]
lib.check_timer.restype = c.c_bool
if os.environ.get('FLAGFFT_JIT_WITNESS') and hasattr(lib, 'flagfft_jit_witness_call'):
    with observe_compiler(lib, compiler, 'Ascend', objects):
        lib.plan(os.fsencode(source), observe)
else:
    lib.plan(os.fsencode(source), observe)
events = []
for index in range(100):
    start = time.monotonic_ns()
    lib.execute()
    events.append(dict(window_ns=[start, time.monotonic_ns()], stream=99, us=10.0))
assert lib.check_timer()
stats = dict(finite=True, passed=True, rel_l2=0.0, rel_linf=0.0)
print(strict_json(dict(invocation='native', pid=os.getpid(), events=events,
                       phase='complete', termination='exit_ok', arm='legacy', batch=1,
                       oracle=oracle_receipt(dict(full=stats, batches=[stats])))))
"""


@pytest.fixture(scope="module")
def native_build(tmp_path_factory):
    json_package = pytest.importorskip("nlohmann_json")
    compiler = shutil.which("g++")
    if not compiler or not Path("/usr/include/openssl/sha.h").is_file():
        pytest.skip("the CPU witness test requires g++ and OpenSSL headers")
    root = tmp_path_factory.mktemp("native-witness")

    def write(name, source):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        return path

    write("runtime/runtime/rt.h", DRIVER_HEADER)
    write("triton_jit/triton_jit_function.h", JIT_HEADER)
    driver = write("driver.cpp", DRIVER)
    fixture = write("fixture.cpp", FIXTURE)
    common = [compiler, "-std=c++20", "-shared", "-fPIC", "-I", str(root),
              "-I", json_package.get_include()]
    subprocess.run([*common, str(driver), "-o", str(root / "libmockdriver.so")], check=True)
    subprocess.run([*common, str(ROOT / "tests/python/witness_npu_driver.cpp"), "-ldl", "-lcrypto",
                    "-o", str(root / "witness.so")], check=True)
    for mode in ("default", "diagnostic"):
        flags = ["-DFLAGFFT_ENABLE_JIT_WITNESS"] if mode == "diagnostic" else []
        subprocess.run(
            [*common, "-DBACKEND_NPU", *flags,
             *("-I" + str(ROOT / inc) for inc in ("src", "src/utils/include", "include")),
             str(ROOT / "src/codegen/jit_kernel.cpp"), str(fixture),
             "-L" + str(root), "-lmockdriver", "-Wl,-rpath," + str(root),
             "-o", str(root / (mode + ".so"))], check=True,
        )
    return root


@pytest.mark.parametrize("mode,enable", [("default", True), ("diagnostic", False), ("diagnostic", True)])
def test_native_witness_preserves_dispatch_and_profile(native_build, tmp_path, mode, enable):
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent),
           "LD_PRELOAD": str(native_build / "witness.so"), "FLAGFFT_PROFILE_KERNELS": "1"}
    env["FLAGFFT_JIT_WITNESS"] = "native" if enable else ""
    run = subprocess.run([sys.executable, "-c", WORKER, str(tmp_path),
                          str(native_build / (mode + ".so"))],
                         env=env, capture_output=True, text=True, check=True)
    assert run.stderr.count("[kernel-profile],leaf,2,3,2,1.000000") == 100
    rows = read_trace(run.stderr)
    if mode == "diagnostic" and enable:
        result = classify(rows, read_json(run.stdout), tmp_path / "objects")
        assert result["classification"] == "eligible_diagnostic", result
        assert len(result["joins"]) == 100
        assert {join["function"] for join in result["joins"]} == {81}
    else:
        assert not rows
