// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "v2/v2_router.cpp"

#include <cassert>
#include <iostream>

namespace {
using nlohmann::json;
constexpr int64_t outer_length = 128;
constexpr int64_t middle_length = 2048;
constexpr int64_t inner_length = 64;

std::string_view failure;
bool inverse = false;
bool middle_rotation_ready = false;
int injected = 0;
int compiles_after_fault = 0;
int explicit_syncs = 0;
int table_allocations = 0;

bool is_natural_outer_leaf(const json &spec) {
  if (spec.at("kind") != "leaf_c2c" || spec.at("length") != outer_length) {
    return false;
  }
  const auto &rows = spec.at(spec.at("direction") == "inverse" ? "output_axis" : "input_axis");
  return !rows.at("transposed").get<bool>() && !rows.contains("inner_lines") &&
         rows.at("row_pitch") == outer_length;
}

void inject_fault(const json &spec, bool preflight) {
  if (injected || failure == "none" || preflight != (failure == "preflight") ||
      !middle_rotation_ready || !is_natural_outer_leaf(spec)) {
    return;
  }
  ++injected;
  if (failure == "metadata") return;  // The planner reads the missing field after compilation.
  if (failure == "allocation") throw std::bad_alloc{};
  if (failure == "layout") throw std::invalid_argument("injected hybrid layout error");
  throw std::runtime_error("injected hybrid JIT error");
}

void emit_metadata(const json &spec) {
  // The executable also acts as the codegen CLI. Store each request as the
  // stub module path so the JIT hooks can identify the exact hybrid leaf.
  const json config = {{"algorithm", "direct"}, {"exchange", "none"},
      {"io_mode", "scalar"}, {"twiddle_mode", "compute"}, {"batch_pack", 1},
      {"block_size", 64}, {"tile_size", 16}, {"wave_radix", 1},
      {"reorder_output_in_wave", false}, {"use_pfa", false}, {"io_layout", "contiguous"},
      {"real_boundary", "none"}, {"inner_pack", 1}};
  json metadata{{"kernel_name", "stub"}, {"module_path", spec.dump()}, {"signature", ""},
      {"num_warps", 1}, {"num_stages", 1}, {"warp_size", 64}, {"batch_per_block", 1},
      {"profile_id", "host"}, {"config", config}, {"block_size", 64}, {"tile_size", 16},
      {"pfa_active", false}, {"requires_root_table", false}, {"arg_names", json::array()},
      {"fourstep_twiddle_group_size", 0}, {"fourstep_twiddle_stride", 0},
      {"fourstep_twiddle_crt_step", 0}, {"source_digest", "stub"}};
  if (std::getenv("FLAGFFT_TEST_VOLUME_MISSING_ARG_NAMES") && is_natural_outer_leaf(spec)) {
    // Send one incomplete response. The analytic retry may request the same leaf.
    const auto receipt = flagfft::default_cache_dir() / "missing-arg-names";
    if (!std::filesystem::exists(receipt)) {
      std::ofstream file(receipt);
      file << spec << '\n';
      file.close();
      if (!file) std::abort();
      metadata.erase("arg_names");
    }
  }
  std::cout << metadata << '\n';
}

[[noreturn]] void unexpected_device_operation() { std::abort(); }
}  // namespace

namespace flagfft {
JitKernel::~JitKernel() = default;
void JitKernel::compile() {
  if (injected) {
    ++compiles_after_fault;
    if (failure == "analytic") throw std::runtime_error("injected analytic JIT error");
  }
  inject_fault(json::parse(module_path), false);
}
void JitKernel::launch(adaptor::StreamHandle, const std::vector<JitKernelArg> &, int64_t x,
                       int64_t y, int64_t z) {
  assert(x == 1 && y == 1 && z == 1);
  const auto spec = json::parse(module_path);
  if (spec.at("kind") == "transpose3d" && spec.at("perm") == "210") middle_rotation_ready = true;
  inject_fault(spec, true);
}
void JitKernel::launch_args(adaptor::StreamHandle, std::span<const JitKernelArg>, int64_t, int64_t, int64_t) {
  unexpected_device_operation();
}
std::size_t JitKernel::device_workspace_per_program() const { return 0; }
void JitKernel::launch_args_with_workspace(adaptor::StreamHandle stream, std::span<const JitKernelArg> args,
                                           int64_t x, int64_t y, int64_t z, adaptor::DevicePtr workspace) {
  assert(workspace == 0);
  launch(stream, {args.begin(), args.end()}, x, y, z);
}
JitKernelArg JitKernelArg::device(adaptor::DevicePtr value) { return {JitArgKind::DevicePtr, value}; }
JitKernelArg JitKernelArg::i32(int32_t value) { return {JitArgKind::Int32, 0, value}; }
JitKernelArg JitKernelArg::i64(int64_t value) { return {JitArgKind::Int64, 0, 0, value}; }
}  // namespace flagfft

namespace flagfft::adaptor {
std::string device_capabilities_json() {
  if (failure == "vector") {
    return R"({"warp_size":1,"max_dynamic_shared_memory":196608,"supports_packed_u64_io":false})";
  }
  return R"({"warp_size":64,"max_dynamic_shared_memory":65536,"max_threads_per_block":1024,
             "register_file_bytes_per_thread":128,"supports_tle_smem":false})";
}
std::string triton_target(const std::string &) { return "host"; }
int64_t max_launch_blocks() { return std::numeric_limits<int32_t>::max(); }
ContextKey current_context_key() { return {1}; }
bool bind_context(ContextKey) noexcept { return true; }
void register_context_drain_hook(ContextDrainHook) noexcept {}
bool run_context_exit_cleanup(void (*)(void *) noexcept, void *) noexcept { return false; }
bool supports_ordered_memory() { return true; }
bool has_native_ordered_memory_pool() noexcept { return false; }
bool supports_graph_replay() { return false; }
bool has_native_stream_id() noexcept { return false; }
bool try_stream_id(StreamHandle, std::uint64_t &) noexcept { return false; }
bool can_reuse_stream_scratch(StreamHandle) noexcept { return false; }
void synchronize() {}
StreamHandle retirement_stream() { return nullptr; }

Stream::Stream() = default;
Stream::~Stream() = default;
StreamHandle Stream::get() const noexcept { return stream_; }
void Stream::sync() { ++explicit_syncs; }

// These definitions satisfy the linker for execution and online tuning
// paths kept by the compiled router. The test performs only plan-time JIT.
Memory::~Memory() = default;
Memory::Memory(std::size_t bytes) {
  if (failure != "vector") unexpected_device_operation();
  ++table_allocations;
  bytes_ = bytes;
}
Memory::Memory(Memory &&) noexcept = default;
Memory &Memory::operator=(Memory &&) noexcept = default;
void Memory::allocate(std::size_t) { unexpected_device_operation(); }
void Memory::reset() { assert(!ptr_); }
void Memory::allocate_ordered(std::size_t, StreamHandle) { unexpected_device_operation(); }
void Memory::release_ordered(StreamHandle) { assert(!ptr_); }
void Memory::zero_ordered(StreamHandle) { unexpected_device_operation(); }
DevicePtr Memory::get() const noexcept { return ptr_; }
std::size_t Memory::size() const noexcept { return bytes_; }
void Memory::copy_from_host(const void *, std::size_t) {
  if (failure != "vector") unexpected_device_operation();
}
void Memory::copy_to_host(void *, std::size_t) const { unexpected_device_operation(); }
void copy_device_to_device(DevicePtr, DevicePtr, std::size_t, StreamHandle) { unexpected_device_operation(); }

CompletionEvent::CompletionEvent() = default;
CompletionEvent::~CompletionEvent() = default;
void CompletionEvent::record(StreamHandle) { unexpected_device_operation(); }
void CompletionEvent::wait_on(StreamHandle) const { unexpected_device_operation(); }
EventTimer::EventTimer() { unexpected_device_operation(); }
EventTimer::~EventTimer() = default;
void EventTimer::start(StreamHandle) { unexpected_device_operation(); }
void EventTimer::stop(StreamHandle) { unexpected_device_operation(); }
float EventTimer::elapsed_ms() { unexpected_device_operation(); }
CudaGraph::~CudaGraph() = default;
bool CudaGraph::can_probe_ordered_replay() noexcept { return false; }
void CudaGraph::begin_capture(StreamHandle) { unexpected_device_operation(); }
void CudaGraph::end_capture(StreamHandle) { unexpected_device_operation(); }
void CudaGraph::end_capture(StreamHandle, CompletionEvent &) { unexpected_device_operation(); }
std::uint64_t CudaGraph::stream_id(StreamHandle) { unexpected_device_operation(); }
void CudaGraph::launch(StreamHandle) { unexpected_device_operation(); }
void CudaGraph::launch(StreamHandle, CompletionEvent &) { unexpected_device_operation(); }
}  // namespace flagfft::adaptor

int main(int argc, char **argv) {
  if (argc > 3 && std::string_view(argv[1]) == "-m") {
    for (int arg = 3; arg + 1 < argc; ++arg) {
      if (std::string_view(argv[arg]) == "--spec-json") {
        emit_metadata(json::parse(argv[arg + 1]));
        return 0;
      }
    }
    return 2;
  }
  assert(argc == 3);
  inverse = std::string_view(argv[1]) == "c2r";
  failure = argv[2];
  flagfft::FlagFFTPlanDesc desc;
  desc.rank = 3;
  desc.n = {outer_length, middle_length, inner_length};
  // A pitched real side leaves one placement to compile. The compact
  // complex side still enables the natural outer-axis layout.
  const std::vector<int64_t> real{outer_length, middle_length, inner_length + 1};
  const std::vector<int64_t> complex{outer_length, middle_length, inner_length / 2 + 1};
  desc.inembed = inverse ? complex : real;
  desc.onembed = inverse ? real : complex;
  desc.idist = outer_length * middle_length * desc.inembed.back();
  desc.odist = outer_length * middle_length * desc.onembed.back();
  desc.batch = 4;
  desc.real_input = !inverse;
  desc.real_output = inverse;
  desc.type = inverse ? FLAGFFT_C2R : FLAGFFT_R2C;
  desc.kind = inverse ? flagfft::FlagFFTTransformKind::C2R : flagfft::FlagFFTTransformKind::R2C;
  if (failure == "vector") {
    desc.n = {32, 32, 32};
    desc.inembed = {32, 32, 17};
    desc.onembed = desc.n;
    desc.idist = 32 * 32 * 17;
    desc.odist = 32 * 32 * 32;
    const auto caps = json::parse(flagfft::adaptor::device_capabilities_json());
    const auto plan = flagfft::v2::compile_compact_real_planes(desc, "complex64", caps);
    assert(plan && plan->inverse);
    std::cout << plan->inverse->describe() << '\n' << explicit_syncs << ' ' << table_allocations << '\n';
    return 0;
  }
  try {
    const auto plan = flagfft::v2::compile_slice4_3d(desc, "complex64", flagfft::v2::kVolumeWorkspaceBytes);
    std::cout << (inverse ? plan.inverse : plan.forward)->describe() << '\n';
  } catch (const std::bad_alloc &) {
    std::cout << "bad_alloc\n";
  } catch (const std::exception &error) {
    std::cout << error.what() << '\n';
  }
  std::cout << injected << ' ' << compiles_after_fault << '\n';
}
