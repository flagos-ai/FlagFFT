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
#include "flagfft/base.hpp"
#include "flagfft/codegen.hpp"
#include "exec/prepared_leaf.hpp"

#include "triton_jit/triton_jit_function.h"

#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
#include <cerrno>
#include <ctime>
#include <nlohmann/json.hpp>
#include <unistd.h>
#endif

namespace flagfft {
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

void PreparedSequence::append(const JitKernel &kernel, Buffer from, Buffer to,
                              std::span<const JitKernelArg> args, int64_t x, int64_t y, int64_t z) {
  if (!valid) return;
  valid = false;
#if defined(BACKEND_HCU) && !defined(FLAGFFT_ENABLE_JIT_WITNESS) && defined(GOOGLE_STRIP_LOG) && GOOGLE_STRIP_LOG > 0
  if (!kernel.compiled.load(std::memory_order_acquire) || !kernel.direct_launch || kernel_profiling_enabled() ||
      count == packets.size() || args.size() < 2 || args.size() > packets.front().constants.size() ||
      args[0].kind != JitArgKind::DevicePtr || args[1].kind != JitArgKind::DevicePtr ||
      x < 1 || x > UINT32_MAX || y < 1 || y > UINT32_MAX || z < 1 || z > UINT32_MAX) return;
  auto &packet = packets[count++];
  const auto &prepared = *static_cast<triton_jit::DefaultBackend::DirectLaunch *>(kernel.direct_launch.get());
  packet.function = prepared.function;
  packet.x = static_cast<unsigned>(x);
  packet.y = static_cast<unsigned>(y);
  packet.z = static_cast<unsigned>(z);
  packet.block = static_cast<unsigned>(kernel.num_warps) * triton_jit::DefaultBackend::WARP_SIZE;
  packet.shared = prepared.options.shared_memory;
  packet.args[0] = &buffers[from];
  packet.args[1] = &buffers[to];
  for (size_t i = 2; i < args.size(); ++i) {
    auto &value = packet.constants[i];
    value = args[i];
    switch (value.kind) {
      case JitArgKind::DevicePtr: packet.args[i] = &value.device_ptr; break;
      case JitArgKind::Int32: packet.args[i] = &value.int32_value; break;
      case JitArgKind::Int64: packet.args[i] = &value.int64_value; break;
    }
  }
  packet.args[args.size()] = &zero;
  packet.args[args.size() + 1] = &zero;
  valid = true;
#endif
}

bool PreparedSequence::run(adaptor::StreamHandle stream, flagfftResult &result) noexcept {
#if defined(BACKEND_HCU) && !defined(FLAGFFT_ENABLE_JIT_WITNESS) && defined(GOOGLE_STRIP_LOG) && GOOGLE_STRIP_LOG > 0
  if (!valid || !count || !stream || triton_jit::detail::get_launch_hooks_snapshot()) return false;
  using Function = decltype(triton_jit::DefaultBackend::DirectLaunch::function);
  for (unsigned i = 0; i < count; ++i) {
    auto &packet = packets[i];
    const auto status = hipModuleLaunchKernel(static_cast<Function>(packet.function), packet.x, packet.y,
        packet.z, packet.block, 1, 1, packet.shared, reinterpret_cast<triton_jit::DefaultStreamType>(stream),
        packet.args.data(), nullptr);
    if (status != hipSuccess) {
      // The prefix may already be enqueued. Never retry it in the slow path.
      std::fprintf(stderr, "[flagfft] static launch %u failed: %s\n", i, hipGetErrorString(status));
      result = FLAGFFT_EXEC_FAILED;
      return true;
    }
  }
  result = FLAGFFT_SUCCESS;
  return true;
#else
  return false;
#endif
}

bool PreparedLeaf::bind(const JitKernel &kernel, unsigned groups, adaptor::DevicePtr table,
                        bool use_table, int32_t batch, int64_t input_distance, int64_t output_distance,
                        bool raw_args) {
  if (!kernel.compiled.load(std::memory_order_acquire) || kernel_profiling_enabled() ||
      (use_table && !table)) return false;
#if defined(BACKEND_HCU) && !defined(FLAGFFT_ENABLE_JIT_WITNESS) && defined(GOOGLE_STRIP_LOG) && GOOGLE_STRIP_LOG > 0
  if (!kernel.direct_launch) return false;
  const auto &prepared = *static_cast<triton_jit::DefaultBackend::DirectLaunch *>(kernel.direct_launch.get());
  function = prepared.function;
  block = static_cast<unsigned>(kernel.num_warps) * triton_jit::DefaultBackend::WARP_SIZE;
  shared = prepared.options.shared_memory;
#elif !defined(FLAGFFT_ENABLE_JIT_WITNESS)
  // The JIT owns the module and performs device lookup at each call.
  // Bind only the argument vector when this ABI is available.
  if (!raw_args || !kernel.jit_function) return false;
  raw_kernel = &kernel;
  function = kernel.jit_function;
#else
  return false;
#endif
  grid = groups;
  count = batch;
  roots = table;
  in_dist = input_distance;
  out_dist = output_distance;
  unsigned i = 2;
  if (use_table) parameters[i++] = &roots;
  parameters[i++] = &count;
  parameters[i++] = &in_dist;
  parameters[i++] = &out_dist;
  parameters[i++] = &scratch;
  parameters[i++] = &profile;
  raw_count = i;
  return true;
}

// The raw JIT entry point still handles device selection and launch
// hooks. Direct-only drivers have no raw argument ABI.
template <typename Function>
static bool submit_raw_leaf(Function *fn, const PreparedLeaf &leaf, adaptor::StreamHandle stream, void **args) {
  if constexpr (requires { &Function::launch_with_raw_args; }) {
    const auto &kernel = *leaf.raw_kernel;
    fn->launch_with_raw_args(reinterpret_cast<triton_jit::DefaultStreamType>(stream), leaf.grid, 1, 1,
                             static_cast<unsigned>(kernel.num_warps), static_cast<unsigned>(kernel.num_stages),
                             kernel.signature, args, leaf.raw_count);
    return true;
  }
  return false;
}

bool PreparedLeaf::submit(adaptor::StreamHandle stream, adaptor::DevicePtr input,
                          adaptor::DevicePtr output, flagfftResult &result) const noexcept {
  if (!stream) return false;
  auto args = parameters;
  args[0] = &input;
  args[1] = &output;
#if defined(BACKEND_HCU) && !defined(FLAGFFT_ENABLE_JIT_WITNESS) && defined(GOOGLE_STRIP_LOG) && GOOGLE_STRIP_LOG > 0
  if (triton_jit::detail::get_launch_hooks_snapshot()) return false;
  using Function = decltype(triton_jit::DefaultBackend::DirectLaunch::function);
  const auto status = hipModuleLaunchKernel(static_cast<Function>(function), grid, 1, 1, block, 1, 1, shared,
                                            reinterpret_cast<triton_jit::DefaultStreamType>(stream), args.data(), nullptr);
  result = status == hipSuccess ? FLAGFFT_SUCCESS : FLAGFFT_EXEC_FAILED;
  if (status != hipSuccess) std::fprintf(stderr, "[flagfft] leaf launch failed: %s\n", hipGetErrorString(status));
  return true;
#elif !defined(FLAGFFT_ENABLE_JIT_WITNESS)
  if (!raw_kernel) return false;
  try {
    auto *fn = static_cast<triton_jit::TritonJITFunction *>(function);
    if (!submit_raw_leaf(fn, *this, stream, args.data())) return false;
    result = FLAGFFT_SUCCESS;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[flagfft] prebound leaf launch failed: %s\n", e.what());
    result = FLAGFFT_EXEC_FAILED;
  }
  return true;
#else
  return false;
#endif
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
  // Bind the dispatch preference to the prepared kernel. Stream and
  // tracing hooks remain dynamic and are checked on every invocation.
  const char *setting = std::getenv("FLAGFFT_HCU_PREPARED_LAUNCH");
  if (!setting || std::strcmp(setting, "1") == 0) {
    direct_launch = function->prepare_direct_launch(signature, options);
  }
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
  if (direct_launch) {
    prepared_function = reinterpret_cast<std::uintptr_t>(
        static_cast<triton_jit::DefaultBackend::DirectLaunch *>(direct_launch.get())->function);
  }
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
  const bool profile = kernel_profiling_enabled();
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
  // Workspace-free launches can use the same packed arguments as launches
  // with caller-owned storage. Only delegate allocation when it is needed.
  if (!direct->workspace_size || workspace) {
    void *control = nullptr;
    uint32_t control_size = 0;
    if (rtGetC2cCtrlAddr(reinterpret_cast<uint64_t *>(&control), &control_size) != RT_ERROR_NONE) {
      throw std::runtime_error("failed to resolve the prepared launch control address");
    }
    triton_jit::NpuArgBuffer buffer(direct->layout.size() * sizeof(void *));
    buffer.set_system_args(control, nullptr, direct->workspace_size ? reinterpret_cast<void *>(workspace) : nullptr);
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
  // Explicit streams and the compiled module identify the launch device.
  // Preserve the generic launcher when hooks are installed or the caller
  // uses a default stream, whose device can change independently.
  if (direct_launch != nullptr && stream != nullptr &&
      !triton_jit::detail::get_launch_hooks_snapshot()) {
    const auto &prepared = *static_cast<triton_jit::DefaultBackend::DirectLaunch *>(direct_launch.get());
#if defined(FLAGFFT_ENABLE_JIT_WITNESS)
    dispatched_function = reinterpret_cast<std::uintptr_t>(prepared.function);
#endif
#if defined(GOOGLE_STRIP_LOG) && GOOGLE_STRIP_LOG > 0
    // A stripped LOG(INFO) in the bundled launcher still constructs an
    // ostream. Use the same prepared module, launch dimensions and dynamic
    // shared memory without materializing that stream on each submission.
    const auto status = hipModuleLaunchKernel(
        prepared.function, static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
        static_cast<unsigned int>(grid_z), static_cast<unsigned int>(num_warps) * triton_jit::DefaultBackend::WARP_SIZE,
        1, 1, prepared.options.shared_memory, reinterpret_cast<triton_jit::DefaultStreamType>(stream), args, nullptr);
    if (status != hipSuccess) {
      throw std::runtime_error(std::string("HCU kernel launch failed: ") + hipGetErrorString(status));
    }
#else
    prepared.launch(reinterpret_cast<triton_jit::DefaultStreamType>(stream),
        static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
        static_cast<unsigned int>(grid_z), static_cast<unsigned int>(num_warps), args);
#endif
  } else {
    function->launch_with_raw_args(reinterpret_cast<triton_jit::DefaultStreamType>(stream),
        static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y),
        static_cast<unsigned int>(grid_z), static_cast<unsigned int>(num_warps),
        static_cast<unsigned int>(num_stages), signature, args, num_args);
  }
#else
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
