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

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <type_traits>
#include "flagfft/base.hpp"
#include "flagfft/codegen.hpp"

#include "triton_jit/triton_jit_function.h"

#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
#include <cerrno>
#include <ctime>
#include <nlohmann/json.hpp>
#include <unistd.h>
#endif

namespace flagfft {
#if defined(CUDA_VERSION)
namespace {
struct ContextLocalLaunch {
  CUcontext context;
  CUfunction function;
  unsigned int shared_memory;
};

template <typename Backend>
inline constexpr bool uses_cuda_driver_types =
    std::is_same_v<typename Backend::StreamType, CUstream> &&
    std::is_same_v<typename Backend::KernelHandle, CUfunction>;

template <typename Backend>
std::shared_ptr<void> prepare_context_local(const JitKernel &kernel) {
  if constexpr (uses_cuda_driver_types<Backend>) {
    CUcontext context = nullptr;
    if (!kernel.binary_dir.empty() && cuCtxGetCurrent(&context) == CUDA_SUCCESS && context) {
      return std::make_shared<ContextLocalLaunch>(ContextLocalLaunch{
          context, Backend::load_kernel(kernel.binary_dir, kernel.kernel_name),
          Backend::get_shared_memory(kernel.binary_dir, kernel.kernel_name)});
    }
  }
  return {};
}

template <typename Backend>
bool launch_context_local(const JitKernel &kernel, adaptor::StreamHandle stream,
                          unsigned int x, unsigned int y, unsigned int z, void **args) {
  if constexpr (uses_cuda_driver_types<Backend>) {
    const auto *launch = static_cast<const ContextLocalLaunch *>(kernel.context_local_launch.get());
    CUcontext context = nullptr;
    // A function handle belongs to its loading context. Leave launches
    // with hooks or a different binding to the ordinary JIT dispatcher.
    if (launch && stream && !triton_jit::detail::get_launch_hooks_snapshot() &&
        cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == launch->context) {
      const auto status = cuLaunchKernel(launch->function, x, y, z, kernel.num_warps * kernel.warp_size,
                                        1, 1, launch->shared_memory, reinterpret_cast<CUstream>(stream),
                                        args, nullptr);
      if (status != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "context-local kernel launch failed");
      }
      return true;
    }
  }
  return false;
}
}
#endif

void JitKernel::prepare_context_local_launch() {
#if defined(CUDA_VERSION)
  context_local_launch = prepare_context_local<triton_jit::DefaultBackend>(*this);
#endif
}

#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
namespace jit_witness {
using json = nlohmann::json;

namespace {
const char *const invocation = std::getenv("FLAGFFT_JIT_WITNESS");
std::atomic<uint64_t> next_call{1};
thread_local uint64_t current_call = 0;
}

uint64_t new_call() noexcept {
  return invocation && *invocation ? next_call.fetch_add(1, std::memory_order_relaxed) : 0;
}

void emit(uint64_t call, const char *event, json data) noexcept {
  const int saved_errno = errno;
  try {
    timespec now{};
    if (call && clock_gettime(CLOCK_MONOTONIC, &now) == 0) {
      const auto line = json{
          {"schema", 1}, {"invocation", invocation}, {"pid", getpid()}, {"call", call},
          {"event", event}, {"ns", uint64_t(now.tv_sec) * 1000000000 + uint64_t(now.tv_nsec)},
          {"data", std::move(data)}}.dump(-1, ' ', false, json::error_handler_t::replace);
      std::fprintf(stderr, "[flagfft-jit-witness] %s\n", line.c_str());
    }
  } catch (...) {
    // A missing record fails receipt validation without failing execution.
  }
  errno = saved_errno;
}

namespace {
struct Call {
  const uint64_t id = new_call();
  const uint64_t previous = current_call;

  Call() { current_call = id; }
  ~Call() { current_call = previous; }

  template <class Fields>
  void record(const char *event, Fields fields) const noexcept {
    if (!id) return;
    const int saved_errno = errno;
    try {
      emit(id, event, fields());
    } catch (...) {
    }
    errno = saved_errno;
  }
};

json launch_arguments(std::span<const JitKernelArg> args) {
  auto values = json::array();
  for (const auto &arg : args) {
    switch (arg.kind) {
      case JitArgKind::DevicePtr: values.push_back({"ptr", arg.device_ptr}); break;
      case JitArgKind::Int32: values.push_back({"i32", arg.int32_value}); break;
      case JitArgKind::Int64: values.push_back({"i64", arg.int64_value}); break;
    }
  }
  return values;
}
}
}  // namespace jit_witness

// Optional collector ABI. A recorder called by the compiler or driver can
// attach an observation to the innermost active call on the same thread.
extern "C" uint64_t flagfft_jit_witness_call() noexcept {
  return jit_witness::current_call;
}

extern "C" void flagfft_jit_witness_record(const char *event, const char *fields) noexcept {
  const int saved_errno = errno;
  try {
    if (jit_witness::current_call)
      jit_witness::emit(jit_witness::current_call, event, jit_witness::json::parse(fields));
  } catch (...) {
  }
  errno = saved_errno;
}
#endif

#if defined(BACKEND_NPU)
namespace {
triton_jit::CompileOptions npu_compile_options(const JitKernel &kernel) {
  triton_jit::CompileOptions options;
  options.num_warps = static_cast<int>(kernel.num_warps);
  options.num_stages = static_cast<int>(kernel.num_stages);
  options.extra["structured_join_lowering"] = kernel.npu_join_lowering;
  options.extra["enable_auto_blockify"] = kernel.npu_auto_blockify ? "true" : "false";
  if (kernel.npu_single_buffer)
    options.extra["multibuffer"] = "false";
  return options;
}
}
#endif

JitKernelArg JitKernelArg::device(adaptor::DevicePtr value) {
  JitKernelArg arg;
  arg.kind = JitArgKind::DevicePtr;
  arg.device_ptr = value;
  return arg;
}

JitKernelArg JitKernelArg::i32(int32_t value) {
  JitKernelArg arg;
  arg.kind = JitArgKind::Int32;
  arg.int32_value = value;
  return arg;
}

JitKernelArg JitKernelArg::i64(int64_t value) {
  JitKernelArg arg;
  arg.kind = JitArgKind::Int64;
  arg.int64_value = value;
  return arg;
}

JitKernel::~JitKernel() {
#if defined(BACKEND_MACA)
  delete static_cast<triton_jit::TritonKernelImpl<triton_jit::DefaultBackend> *>(jit_function);
#endif
}

std::string JitKernel::execution_description() const {
  std::ostringstream out;
  out << kernel_name << "{warp_size=" << warp_size << ",num_warps=" << num_warps
      << ",block_threads=" << warp_size * num_warps << ",batch_per_block=" << batch_per_block
      << ",inner_pack=" << inner_pack << ",profile=" << profile_id << "}";
  return out.str();
}

void JitKernel::compile() {
  if (compiled.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(mutex);
  if (compiled.load(std::memory_order_relaxed)) return;
  if (warp_size != triton_jit::DefaultBackend::WARP_SIZE)
    throw std::runtime_error("codegen warp size disagrees with launch backend");
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  const jit_witness::Call witness;
  std::uintptr_t prepared_function = 0;
  witness.record("compile.begin", [&] {
    return jit_witness::json{{"kernel", reinterpret_cast<std::uintptr_t>(this)},
                             {"entry", kernel_name}, {"source_path", module_path},
                             {"binary_dir", binary_dir}, {"signature", signature},
                             {"warps", num_warps}, {"stages", num_stages}};
  });
#endif
#if defined(BACKEND_MACA)
  if (binary_dir.empty()) {
    throw std::runtime_error("MACA JIT binary directory is missing");
  }
  // Compilation happens in the codegen process. Embedding this SDK's Torch
  // in a native executable corrupts its FlashAttn teardown. Native loading
  // and dispatch continue to use libtriton_jit's MACA backend and hooks.
  triton_jit::DefaultBackend::ensure_context();
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  prepared_function = reinterpret_cast<std::uintptr_t>(
      triton_jit::DefaultBackend::load_kernel(binary_dir, kernel_name));
#else
  triton_jit::DefaultBackend::load_kernel(binary_dir, kernel_name);
#endif
  jit_function = new triton_jit::TritonKernelImpl<triton_jit::DefaultBackend>(binary_dir, kernel_name);
#else
  jit_function = &triton_jit::TritonJITFunction::get_instance(module_path, kernel_name);
  auto *function = static_cast<triton_jit::TritonJITFunction *>(jit_function);
#if defined(BACKEND_NPU)
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  const auto options = npu_compile_options(*this);
  const auto device = triton_jit::DefaultBackend::get_device_index();
  witness.record("compile.options", [&] {
    return jit_witness::json{{"device", device}, {"extra", options.extra},
                             {"jit", reinterpret_cast<std::uintptr_t>(jit_function)}};
  });
  function->compile(signature, options, device);
#else
  function->compile(signature,npu_compile_options(*this),
                    triton_jit::DefaultBackend::get_device_index());
#endif
  direct_launch = function->prepare_direct_launch(signature, npu_compile_options(*this));
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  prepared_function = reinterpret_cast<std::uintptr_t>(
      static_cast<triton_jit::DefaultBackend::DirectLaunch *>(direct_launch.get())->kernel);
#endif
#else
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  const auto device = triton_jit::DefaultBackend::get_device_index();
  witness.record("compile.options", [&] {
    return jit_witness::json{{"device", device}, {"extra", jit_witness::json::object()},
                             {"jit", reinterpret_cast<std::uintptr_t>(jit_function)}};
  });
  function->compile(signature,
                    static_cast<unsigned int>(num_warps),
                    static_cast<unsigned int>(num_stages),
                    device);
#else
  function->compile(signature,
                    static_cast<unsigned int>(num_warps),
                    static_cast<unsigned int>(num_stages),
                    triton_jit::DefaultBackend::get_device_index());
#endif
#if defined(BACKEND_HCU)
  triton_jit::CompileOptions options;
  options.num_warps = static_cast<int>(num_warps);
  options.num_stages = static_cast<int>(num_stages);
  direct_launch = function->prepare_direct_launch(signature, options);
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  prepared_function = reinterpret_cast<std::uintptr_t>(
      static_cast<triton_jit::DefaultBackend::DirectLaunch *>(direct_launch.get())->function);
#endif
#endif
#endif
#endif
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  witness.record("compile.end", [&] {
    return jit_witness::json{{"prepared_function", prepared_function}};
  });
#endif
  compiled.store(true, std::memory_order_release);
}

void JitKernel::launch(adaptor::StreamHandle stream,
                       const std::vector<JitKernelArg> &kernel_args,
                       int64_t grid_x,
                       int64_t grid_y,
                       int64_t grid_z) {
  launch_args(stream, kernel_args, grid_x, grid_y, grid_z);
}

std::size_t JitKernel::device_workspace_per_program() const {
#if defined(BACKEND_NPU) && __has_include("triton_jit/backends/npu_arg_buffer.h")
  if (direct_launch) {
    return static_cast<const triton_jit::DefaultBackend::DirectLaunch *>(direct_launch.get())->workspace_size;
  }
#endif
  return 0;
}

void JitKernel::launch_args(adaptor::StreamHandle stream, std::span<const JitKernelArg> kernel_args,
                            int64_t grid_x, int64_t grid_y, int64_t grid_z) {
  launch_args_with_workspace(stream, kernel_args, grid_x, grid_y, grid_z, 0);
}

void JitKernel::launch_args_with_workspace(adaptor::StreamHandle stream,
                                           std::span<const JitKernelArg> kernel_args,
                                           int64_t grid_x, int64_t grid_y, int64_t grid_z,
                                           adaptor::DevicePtr workspace) {
#if !defined(BACKEND_NPU) || !__has_include("triton_jit/backends/npu_arg_buffer.h")
  if (workspace) throw std::invalid_argument("prepared launcher cannot bind device workspace");
#endif
  compile();
#if !defined(BACKEND_NPU)
  adaptor::DevicePtr global_scratch = 0;
  adaptor::DevicePtr profile_scratch = 0;
#endif
  // Most FFT launch signatures fit on the stack. Retain an unbounded
  // fallback for larger generated codelet tables.
  constexpr size_t inline_capacity = 32;
#if defined(BACKEND_NPU)
  const size_t num_args = kernel_args.size();
#else
  const size_t num_args = kernel_args.size() + 2;
#endif
  std::array<void *, inline_capacity> inline_args;
  std::vector<void *> overflow_args;
  if (num_args > inline_capacity) overflow_args.resize(num_args);
  void **args = num_args > inline_capacity ? overflow_args.data() : inline_args.data();
  size_t index = 0;
  for (const JitKernelArg &arg : kernel_args) {
    switch (arg.kind) {
      case JitArgKind::DevicePtr:
        args[index++] = const_cast<adaptor::DevicePtr *>(&arg.device_ptr);
        break;
      case JitArgKind::Int32:
        args[index++] = const_cast<int32_t *>(&arg.int32_value);
        break;
      case JitArgKind::Int64:
        args[index++] = const_cast<int64_t *>(&arg.int64_value);
        break;
    }
  }
#if !defined(BACKEND_NPU)
  args[index++] = &global_scratch;
  args[index++] = &profile_scratch;
#endif
#if !defined(BACKEND_MACA) && !defined(BACKEND_NPU)
  auto *function = static_cast<triton_jit::TritonJITFunction *>(jit_function);
#endif
  // Diagnostic timings synchronise each launch and must not be used as
  // end-to-end benchmark results. Disabled unless explicitly requested.
  static const bool profile = env_flag_enabled(std::getenv("FLAGFFT_PROFILE_KERNELS"));
  std::optional<adaptor::EventTimer> timer;
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  const jit_witness::Call witness;
  std::uintptr_t dispatched_function = 0;
  witness.record("launch.begin", [&] {
    return jit_witness::json{
        {"kernel", reinterpret_cast<std::uintptr_t>(this)}, {"entry", kernel_name},
        {"stream", reinterpret_cast<std::uintptr_t>(stream)},
        {"grid", {static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
                  static_cast<unsigned int>(grid_z)}},
        {"signature", signature}, {"warps", num_warps},
        {"args", jit_witness::launch_arguments(kernel_args)},
        {"scratch_args", num_args - kernel_args.size()}};
  });
#endif
  if (profile) {
    timer.emplace();
    timer->start(stream);
  }
#if defined(BACKEND_NPU)
  auto *direct = static_cast<triton_jit::DefaultBackend::DirectLaunch *>(direct_launch.get());
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  dispatched_function = reinterpret_cast<std::uintptr_t>(direct->kernel);
#endif
#if __has_include("triton_jit/backends/npu_arg_buffer.h")
  if (workspace && direct->workspace_size) {
    void *control = nullptr;
    uint32_t control_size = 0;
    if (rtGetC2cCtrlAddr(reinterpret_cast<uint64_t *>(&control), &control_size) != RT_ERROR_NONE) {
      throw std::runtime_error("failed to resolve the prepared launch control address");
    }
    triton_jit::NpuArgBuffer buffer(direct->layout.size() * sizeof(void *));
    buffer.set_system_args(control, nullptr, reinterpret_cast<void *>(workspace));
    buffer.push_args_from_layout(args, direct->layout);
    buffer.set_grid(static_cast<int32_t>(grid_x), static_cast<int32_t>(grid_y), static_cast<int32_t>(grid_z));
    auto blocks = static_cast<uint32_t>(grid_x * grid_y * grid_z);
    if (direct->enable_auto_blockify) {
      uint32_t cores = 0;
      if (rtGetAiCoreCount(&cores) != RT_ERROR_NONE || cores == 0) {
        throw std::runtime_error("failed to determine the prepared launch core count");
      }
      blocks = std::min(blocks, cores * (direct->vector_kernel ? 2u : 1u));
    }
    const auto result = rtKernelLaunch(direct->kernel, blocks, buffer.data(),
                                      static_cast<uint32_t>(buffer.size()), nullptr, stream);
    if (result != RT_ERROR_NONE) {
      throw std::runtime_error("prepared launch with workspace failed: " + std::to_string(result));
    }
  } else
#endif
  {
    direct->launch(reinterpret_cast<triton_jit::DefaultStreamType>(stream),
                   static_cast<unsigned int>(grid_x),
                   static_cast<unsigned int>(grid_y),
                   static_cast<unsigned int>(grid_z),
                   args);
  }
#elif defined(BACKEND_MACA)
  auto *kernel = static_cast<triton_jit::TritonKernelImpl<triton_jit::DefaultBackend> *>(jit_function);
  kernel->launch_with_signature(static_cast<unsigned int>(grid_x),
                                static_cast<unsigned int>(grid_y),
                                static_cast<unsigned int>(grid_z),
                                num_warps,
                                reinterpret_cast<triton_jit::DefaultStreamType>(stream),
                                args,
                                signature,
                                num_args);
#elif defined(BACKEND_HCU)
  const char *prepared_setting = std::getenv("FLAGFFT_HCU_PREPARED_LAUNCH");
  const bool prepared_enabled = prepared_setting == nullptr || std::strcmp(prepared_setting, "1") == 0;
  // Explicit streams and the compiled module identify the launch device.
  // Preserve the generic launcher when hooks are installed or the caller
  // uses a default stream, whose device can change independently.
  if (prepared_enabled && direct_launch != nullptr && stream != nullptr &&
      !triton_jit::detail::get_launch_hooks_snapshot()) {
    const auto &prepared = *static_cast<triton_jit::DefaultBackend::DirectLaunch *>(direct_launch.get());
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
    dispatched_function = reinterpret_cast<std::uintptr_t>(prepared.function);
#endif
    prepared.launch(reinterpret_cast<triton_jit::DefaultStreamType>(stream),
        static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
        static_cast<unsigned int>(grid_z), static_cast<unsigned int>(num_warps), args);
  } else {
    function->launch_with_raw_args(reinterpret_cast<triton_jit::DefaultStreamType>(stream),
        static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
        static_cast<unsigned int>(grid_z), static_cast<unsigned int>(num_warps),
        static_cast<unsigned int>(num_stages), signature, args, num_args);
  }
#else
#if defined(CUDA_VERSION) && !defined(FLAGFFT_ENABLE_JIT_WITNESS)
  if (!launch_context_local<triton_jit::DefaultBackend>(*this, stream,
          static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
          static_cast<unsigned int>(grid_z), args))
#endif
    function->launch_with_raw_args(reinterpret_cast<triton_jit::DefaultStreamType>(stream),
                                 static_cast<unsigned int>(grid_x),
                                 static_cast<unsigned int>(grid_y),
                                 static_cast<unsigned int>(grid_z),
                                 static_cast<unsigned int>(num_warps),
                                 static_cast<unsigned int>(num_stages),
                                 signature,
                                 args,
                                 num_args);
#endif
  if (timer) {
    timer->stop(stream);
    std::fprintf(stderr,
                 "[kernel-profile],%s,%lld,%lld,%lld,%.6f\n",
                 kernel_name.c_str(),
                 static_cast<long long>(grid_x),
                 static_cast<long long>(grid_y),
                 static_cast<long long>(grid_z),
                 timer->elapsed_ms());
  }
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  witness.record("launch.end", [&] {
    return jit_witness::json{{"direct_function", dispatched_function}};
  });
#endif
}

}  // namespace flagfft
