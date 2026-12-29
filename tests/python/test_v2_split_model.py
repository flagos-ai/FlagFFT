"""Host regression controls for the FourStep planner and its emitted column kernel."""

from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
from flagfft_codegen.v2.config import cooperative_radices
import test_v2_unified_generator as simulator


def test_split_boundaries(tmp_path):
    """Link the real planner with synthetic capabilities, without a device or SDK."""
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("planner test requires a C++20 compiler")
    includes = []
    try:
        import nlohmann_json
    except ImportError:
        if subprocess.run([compiler, "-std=c++20", "-E", "-x", "c++", "-"],
                          input=b"#include <nlohmann/json.hpp>", capture_output=True).returncode:
            pytest.skip("planner test requires nlohmann/json.hpp")
    else:
        includes.append("-I" + str(nlohmann_json.get_include()))

    probe = tmp_path / "model.cpp"
    probe.write_text(r"""
#include "v2/v2_router.cpp"
#include <cassert>

static std::string profile;
static bool replay_enabled = true;
namespace flagfft::adaptor {
std::string device_capabilities_json() { return profile; }
bool supports_graph_replay() { return replay_enabled; }
}

int main() {
  using namespace flagfft::v2;
  {
    json table{{"warp_size",64},{"max_threads_per_block",1024},{"supports_tle_smem",true},
               {"max_dynamic_shared_memory",65536},{"register_file_bytes_per_thread",128},
               {"supports_wave_gather",true},{"supports_smem_swizzle",true},{"supports_packed_u64_io",true}};
    setenv("FLAGFFT_V2_AUTOTUNE", "off", 1);
    assert(!static_axis_submission(table, false, nullptr));
    table["prefer_static_axis_submission"] = true;
    assert(static_axis_submission(table, false, nullptr));
    replay_enabled = false;
    assert(!static_axis_submission(table, false, nullptr));
    replay_enabled = true;
    assert(!static_axis_submission(table, true, nullptr));
    assert(!static_axis_submission(table, false, "0"));
    assert(!static_axis_submission(table, false, "1"));
    auto narrow_wave = table;
    narrow_wave["warp_size"] = 32;
    assert(static_axis_submission(narrow_wave, false, nullptr));
    assert(!prefers_local_axis(narrow_wave));
    narrow_wave["supports_wave_gather"] = false;
    assert(prefers_local_axis(narrow_wave));
    assert(!prefers_local_volume(narrow_wave));
    narrow_wave["supports_grouped_volume_exchange"] = true;
    assert(prefers_local_volume(narrow_wave));
    narrow_wave["supports_tle_smem"] = false;
    assert(!supports_local_exchange(narrow_wave));
    assert(static_axis_submission(narrow_wave, false, nullptr));
    for (auto mode : {"cache", "online"}) {
      setenv("FLAGFFT_V2_AUTOTUNE", mode, 1);
      assert(!static_axis_submission(table, false, nullptr));
    }
    unsetenv("FLAGFFT_V2_AUTOTUNE");
    for (int64_t units : {17, 53, 96}) {
      assert(table_axis_submission(4 * units, units, true, true) == Slice4Submission::CounterGraph);
      assert(table_axis_submission(4 * units + 1, units, true, true) == Slice4Submission::Direct);
      assert(table_axis_submission(0, units, true, true) == Slice4Submission::Direct);
      for (int64_t local : {32768, 65536, 98304}) {
        const auto compact = units * (local / 4);
        assert(table_axis_submission(8 * units, units, true, true, compact, local) ==
               Slice4Submission::CounterGraph);
        assert(table_axis_submission(8 * units, units, true, true, compact + 1, local) ==
               Slice4Submission::Direct);
        assert(table_axis_submission(8 * units + 1, units, true, true, compact, local) ==
               Slice4Submission::Direct);
      }
      assert(table_axis_submission(1, units, false, true) == Slice4Submission::Direct);
      assert(table_axis_submission(1, units, true, false) == Slice4Submission::Direct);
    }
    assert(table_axis_submission(1, 0, true, true) == Slice4Submission::Direct);
    for (const auto short_axis : {320, 384, 448, 512}) {
      const int64_t size = short_axis * 4096;
      const FourStepSplit prior{4096, short_axis, 0, 0};
      const auto tile = table_fourstep_split(size, 8, prior, table);
      assert(tile.row * tile.col == size && tile.row <= 1024 && tile.col <= 2048);
      assert(!table_fourstep_split(size, 8, tile, table).row);
      assert(!table_fourstep_split(size, 16, prior, table).row);
      auto narrow = table;
      narrow["max_dynamic_shared_memory"] = 32768;
      assert(!table_fourstep_split(size, 8, prior, narrow).row);
      narrow = table;
      narrow["supports_smem_swizzle"] = false;
      assert(table_fourstep_split(size, 8, prior, narrow).row == tile.row);
      narrow["supports_tle_smem"] = false;
      assert(!table_fourstep_split(size, 8, prior, narrow).row);
    }
    for (const auto short_axis : {640, 768, 896}) {
      const FourStepSplit prior{short_axis, 4096, 0, 0};
      assert(!table_fourstep_split(short_axis * 4096, 8, prior, table).row);
    }
  }
  json caps{{"warp_size",32},{"max_threads_per_block",1024},{"supports_tle_smem",true},
            {"max_dynamic_shared_memory",49152},{"register_file_bytes_per_thread",128}};
  auto table = caps;
  table.update(json{{"warp_size",64},{"multiprocessor_count",80},{"supports_wave_gather",true},
                    {"supports_packed_u64_io",true},{"supports_smem_swizzle",true},
                    {"max_dynamic_shared_memory",65536}});
  const auto half = table["max_dynamic_shared_memory"].get<int64_t>() / (2 * sizeof(uint64_t));
  assert(prefer_sparse_table_leaf(half, 8, 1, table, FourStepIO::RealForward));
  assert(prefer_sparse_table_leaf(half, 8, 4, table, FourStepIO::RealForward));
  assert(!prefer_sparse_table_leaf(half, 8, 80, table, FourStepIO::RealForward));
  assert(!prefer_sparse_table_leaf(half - 1, 8, 1, table, FourStepIO::RealForward));
  assert(!prefer_sparse_table_leaf(half, 16, 1, table, FourStepIO::RealForward));
  for (const auto& limit : {json{{"max_dynamic_shared_memory",65535}}, json{{"max_threads_per_block",256}},
                            json{{"register_file_bytes_per_thread",32}}, json{{"supports_packed_u64_io",false}}}) {
    auto smaller = table;
    smaller.update(limit);
    assert(!prefer_sparse_table_leaf(half, 8, 1, smaller, FourStepIO::RealForward));
  }
  table["supports_fast_trig"] = true;
  assert(prefer_sparse_table_leaf(half, 8, 1, table, FourStepIO::RealForward));
  assert(prefer_sparse_table_leaf(2 * half, 8, 1, table, FourStepIO::Complex));
  assert(!prefer_sparse_table_leaf(2 * half, 8, 1, table, FourStepIO::RealInverse));
  assert(!prefer_sparse_table_leaf(4 * half, 8, 1, table, FourStepIO::Complex));
  {
    auto compact = table;
    compact.update(json{{"max_dynamic_shared_memory",131072},{"register_file_bytes_per_thread",256},
                        {"max_threads_per_block",4096}});
    assert(prefer_wide_binary_axes(compact, 512, 1024));
    assert(!prefer_wide_binary_axes(compact, 256, 1024));
    assert(!prefer_wide_binary_axes(compact, 768, 1024));
    compact["warp_size"] = 32;
    assert(!prefer_wide_binary_axes(compact, 512, 1024));
  }
  profile = caps.dump();
  const auto cost = cooperative_axis_cost(850, 850, 32);
  assert(cost.stages == 3 && cost.lanes == 256 && cost.largest_radix == 17);
  assert(cost.peak_stage_elements == 1280);
  for (int bytes : {8,16}) for (int batch : {1,64}) {
    for (int rows : {780,800}) {
      const auto split = fused_fourstep_split(rows * 850, bytes, batch);
      assert(split.row == rows && split.col == 850);
    }
  }
  caps["max_dynamic_shared_memory"] = 262144;
  caps["multiprocessor_count"] = 64;
  caps["supports_fp64"] = true;
  caps["supports_packed_u64_io"] = true;
  caps["supports_smem_swizzle"] = true;
  profile = caps.dump();
  const auto roomy = fused_fourstep_split(663000, 16, 64);
  assert(roomy.row == 780 && roomy.col == 850);
  // Either resource alone can invalidate the shared tile. The register
  // fallback cannot expand the long subaxis on these profiles.
  for (int reg : {119,120}) for (int smem : {16383,16384}) {
    caps["register_file_bytes_per_thread"] = reg;
    caps["max_dynamic_shared_memory"] = smem;
    profile = caps.dump();
    assert((fused_fourstep_split(663000, 16, 1).row != 0) == (reg == 120 && smem == 16384));
  }
  caps["supports_tle_smem"] = false;
  caps["register_file_bytes_per_thread"] = 256;
  caps["warp_size"] = 64;
  profile = caps.dump();
  assert(fused_fourstep_split(663000, 16, 64).row == 0);
  {
    auto device = caps;
    device["max_dynamic_shared_memory"] = 65536;
    device["multiprocessor_count"] = 104;
    const auto packed_row = resident_stockham_axis(480, 450, 1, 16, device, true);
    const auto full_grid = resident_stockham_axis(480, 450, 8, 16, device, true);
    assert(packed_row.pack == 4 && full_grid.pack == 4);
    assert(packed_row.factors.front() < full_grid.factors.front());
    const auto sparse = [&](int64_t n) {
      return resident_fourstep_split(n, 16, 1, device, 1, ResidentFourStepPolicy::SparseRows);
    };
    for (int n : {625 * 625, 625 * 648, 648 * 648}) {
      const auto pair = sparse(n);
      assert(pair.resident_stockham && pair.row * pair.col == n);
      assert(std::min(pair.row, pair.col) >= 4 * 104);
    }
    assert(!sparse(420 * 442).row);  // large prime butterflies
    device["multiprocessor_count"] = 180;
    assert(!sparse(625 * 648).row);  // a partial wave of blocks
    device["multiprocessor_count"] = 104;
    const FourStepSplit resident{80, 512, 0, 0, false, 0, true};
    const auto turned = register_mixed_pair(resident, 16, 28, device);
    assert(turned.row == resident.col && turned.col == resident.row && !turned.resident_stockham);
    assert(register_mixed_pair(resident, 16, 28, device, true).row == resident.col);
    const FourStepSplit wide{15 * 16, 512, 0, 0, false, 0, true};
    assert(register_mixed_pair(wide, 16, 26, device).row == wide.col);
    assert(!register_mixed_pair(wide, 16, 26, device, true).row);
    assert(!register_mixed_pair(resident, 16, 1, device).row);
    assert(!register_mixed_pair(resident, 8, 28, device).row);
    device["max_dynamic_shared_memory"] = 65535;
    assert(!register_mixed_pair(resident, 16, 28, device).row);
  }
  // A tile can fit the CTA while its scalar codelet expansion exceeds
  // a wide register-only wave's budget. A smaller decomposition remains
  // available when the individual axis codelets fit.
  assert(fused_fourstep_split(185640, 16, 64).row == 0);
  assert(fused_fourstep_split(185640, 8, 64).row == 0);
  const auto guarded = fused_fourstep_split(185640 / 2, 8, 64);
  assert(guarded.row * guarded.col == 185640 / 2);
  assert(register_ct_split(guarded.row).second * 8 <= register_ct_codelet_budget(caps));
  assert(register_ct_split(guarded.col).second * 8 <= register_ct_codelet_budget(caps));
  assert(fused_fourstep_split(663000, 8, 64).row == 0);
  assert(fused_fourstep_split(331500, 16, 64, true).row == 0);

  caps["warp_size"] = 32;
  caps["register_file_bytes_per_thread"] = 128;
  caps["max_dynamic_shared_memory"] = 65536;
  profile = caps.dump();
  assert(fused_fourstep_split(331500, 16, 64).row == 0);
  const auto probe = fused_fourstep_split(331500, 16, 64, true);
  assert(probe.row > 0 && probe.row * probe.col == 331500);
  assert(probe_fourstep_split(16384, 16, 1, {128, 128, 0, 0}, caps).row == 0);
  assert(probe_fourstep_split(16384, 16, 64, {128, 128, 0, 0}, caps).row > 0);
  assert(probe_fourstep_split(524288, 8, 64, {512, 1024, 0, 0}, caps).row > 0);
  assert(probe_fourstep_split(524288, 16, 64, {512, 1024, 0, 0}, caps).row == 0);
  const auto odd = probe_fourstep_split(46189, 16, 64, {}, caps);
  assert(odd.row * odd.col == 46189);

  // A backend with an external compiler must decline the probe even when
  // its remaining capabilities match a supported native-JIT profile.
  caps["standalone_compile_backend"] = "standalone";
  profile = caps.dump();
  assert(probe_fourstep_split(46189, 16, 64, {}, caps).row == 0);
  caps.erase("standalone_compile_backend");
  caps["supports_wave_gather"] = true;
  profile = caps.dump();
  assert(probe_fourstep_split(46189, 16, 64, {}, caps).row == 0);
  caps.erase("supports_wave_gather");
  caps["max_dynamic_shared_memory"] = 4096;
  profile = caps.dump();
  assert(fused_fourstep_split(331500, 16, 64, true).row == 0);
  caps["register_file_bytes_per_thread"] = 256;

  {
    auto coop = caps;
    coop["warp_size"] = 32;
    coop["max_dynamic_shared_memory"] = 131072;
    coop["multiprocessor_count"] = 108;
    coop["supports_tle_smem"] = true;
    coop["supports_fast_trig"] = true;
    coop["supports_wave_gather"] = true;
    coop["supports_smem_swizzle"] = true;
    coop["supports_fp64"] = true;
    coop["supports_packed_u64_io"] = true;
    profile = coop.dump();
    for (int d : {448, 480, 544, 576, 608, 640, 672, 768}) {
      const auto orig = choose_balanced_four_step_split(d*d, true, 16, 32, false, &coop);
      if (orig.first % 32 || orig.second % 32) continue;
      const auto one = fused_fourstep_split(d*d, 16, 1);
      assert(one.row * one.col == d*d && one.row + one.col <= orig.first + orig.second + 32);
    }
    for (int n : {216000, 405000, 432000}) {
      const auto orig = choose_balanced_four_step_split(n, true, 16, 32, false, &coop);
      const auto one = fused_fourstep_split(n, 16, 1);
      const auto many = fused_fourstep_split(n, 16, 32);
      assert(one.row * one.col == n && one.row % 4 == 0 && one.col % 2 == 0);
      assert(one.row <= 512 && one.col <= 864 && one.col <= 2 * one.row);
      assert(many.row == orig.first && many.col == orig.second);
    }
  }
  {
    auto wide = caps;
    wide["warp_size"] = 64;
    wide["max_dynamic_shared_memory"] = 131072;
    wide["register_file_bytes_per_thread"] = 256;
    wide["max_threads_per_block"] = 1024;
    wide["multiprocessor_count"] = 16;
    wide["supports_tle_smem"] = true;
    wide["supports_wave_gather"] = true;
    wide["supports_fast_trig"] = true;
    wide["supports_packed_u64_io"] = true;
    profile = wide.dump();
    for (int n : {405000, 432000}) {
      const auto orig = choose_balanced_four_step_split(n, true, 8, 32, false, &wide);
      const auto actual = fused_fourstep_split(n, 8, 25);
      assert(actual.row * actual.col == n);
      assert(flagfft::ceil_power_of_two(actual.row) < flagfft::ceil_power_of_two(orig.first));
      assert(flagfft::ceil_power_of_two(actual.col) <= flagfft::ceil_power_of_two(orig.second));
      const auto col = cooperative_axis_cost(actual.col, actual.col, 32);
      assert(col.stages == 2);
      assert(col.smallest_radix == col.largest_radix);
      const auto isolated = fused_fourstep_split(n, 8, 1);
      assert(isolated.row == orig.first && isolated.col == orig.second);
    }
    // Do not widen the other edge beyond its original tile.
    const auto coupled = fused_fourstep_split(384 * 512, 8, 36);
    assert(coupled.row == 384 && coupled.col == 512);
  }

  caps["warp_size"] = 1;
  caps["max_dynamic_shared_memory"] = 196608;
  profile = caps.dump();
  for (int n : {5005,46189,185640,340200,663000}) {
    assert(fused_fourstep_split(n, 8, 64).row == 0);
    const auto [rows, cols] = choose_balanced_four_step_split(n);
    assert(rows > 1 && cols > 1 && rows * cols == n);
    assert(!factorize_v2(rows).empty() && !factorize_v2(cols).empty());
  }
  assert(choose_balanced_four_step_split(8191).first == 0);

  caps["warp_size"] = 32;
  caps["multiprocessor_count"] = 108;
  caps["supports_wave_gather"] = true;
  caps["supports_tle_smem"] = true;
  profile = caps.dump();
  auto split = packed_fourstep_split(170100, 16, 1);
  assert(split.row == 405 && split.col == 420);
  // Admission at the exact grid and register thresholds of a packed leaf.
  assert(!wide_cta_leaf(8192, 8, 53, caps));
  assert(wide_cta_leaf(8192, 8, 54, caps));
  assert(!wide_cta_leaf(8192, 16, 64, caps));
  caps["register_file_bytes_per_thread"] = 255;
  assert(!wide_cta_leaf(8192, 8, 64, caps));

  {
    assert(register_ct_split(90).first == 6 && register_ct_split(90).second == 15);
  }
  for (int wave : {32,64}) {
    caps["warp_size"] = wave;
    const auto length = wave * 256;
    const auto forward = FourStepIO::RealForward;
    const auto inverse = FourStepIO::RealInverse;
    caps["register_file_bytes_per_thread"] = 256;
    assert(!wide_cta_leaf(length, 8, 64, caps, forward));
    assert(wide_cta_leaf(length, 8, 64, caps, inverse));
    assert(wide_cta_leaf(length, 8, 64, caps));
    assert(!wide_cta_leaf(length * 2, 8, 64, caps, inverse));
    caps["register_file_bytes_per_thread"] = 383;
    assert(!wide_cta_leaf(length, 8, 64, caps, forward));
    caps["register_file_bytes_per_thread"] = 384;
    assert(wide_cta_leaf(length, 8, 54, caps, forward));
    assert(!wide_cta_leaf(length, 8, 53, caps, forward));
    assert(!wide_cta_leaf(length * 2, 8, 64, caps, forward));
    assert(wide_cta_leaf(length / 2, 8, 64, caps, forward) == (length / 2 > kMaxPower2LeafLength));
  }
}
""")
    program = tmp_path / "model"
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffunction-sections",
                    "-fdata-sections", "-Wl,--gc-sections", "-Iinclude", "-Isrc", "-Isrc/utils/include",
                    *includes, str(probe), "src/utils/base.cpp", "-o", str(program)], cwd=root, check=True)
    plain = subprocess.run([program], env=dict(os.environ, FLAGFFT_V2_TRACE_PLAN="0"),
                           check=True, capture_output=True)
    trace = subprocess.run([program], env=dict(os.environ, FLAGFFT_V2_TRACE_PLAN="1"),
                           check=True, capture_output=True)
    assert not plain.stdout and not plain.stderr and not trace.stdout
    assert b"live=61440/65536" in trace.stderr and b"reject=codelet" in trace.stderr


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("layout,length,rows,expected", [
    ("fourstep_row", 504, 675, (18, 28)),
    ("fourstep_col", 675, 504, (25, 27)),
])
def test_dense_cooperative_fourstep_orders_edge_codelets(direction, layout, length, rows, expected):
    caps = HardwareCapabilities(supports_tle_smem=True, multiprocessor_count=108,
                                max_shared_memory_bytes=65536)
    n1, n2 = (length, rows) if layout == "fourstep_row" else (rows, length)
    spec = TransformSpec("leaf_c2c", length, direction, n1=n1, n2=n2,
                         io_layout=layout, batch_hint=64 * rows)
    dense = generate_kernel(spec, select_config(caps, spec), caps)
    assert "_f" + "x".join(str(radix) for radix in expected) + "_" in dense.kernel_name
    assert dense.batch_per_block == dense.num_warps == 8
    fast_trig = select_config(replace(caps, supports_fast_trig=True), spec)
    assert fast_trig.inner_pack < dense.batch_per_block
    small_shared = select_config(replace(caps, max_shared_memory_bytes=16384), spec)
    assert small_shared.inner_pack < dense.batch_per_block
    sparse = replace(spec, batch_hint=rows)
    assert select_config(caps, sparse).reverse_fourstep_axis == "none"


@pytest.mark.parametrize("layout", ["fourstep_hermitian_row", "fourstep_c2r_col"])
def test_sparse_double_real_fourstep_shortens_codelets(layout):
    caps = HardwareCapabilities(supports_tle_smem=True, supports_wave_gather=False)
    spec = TransformSpec("leaf_c2c", 128, "inverse", "complex128", n1=128, n2=128,
                         io_layout=layout, batch_hint=128, single_outer_batch=True)
    cfg = select_config(caps, spec)
    assert cfg.stage_radices == (8, 4, 4)
    assert cfg.block_size == 128 and cfg.num_warps == 4
    assert "_f8x4x4_" in generate_kernel(spec, cfg, caps).kernel_name
    dense = replace(spec, batch_hint=128 * 64, single_outer_batch=False)
    assert select_config(caps, dense).stage_radices == ()


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("length", [850, 765])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_mixed_cooperative_column(length, direction, dtype):
    # A short, odd number of input rows exercises the last partial column pack.
    rows = 3
    n = rows * length
    caps = HardwareCapabilities(warp_size=32, register_file_bytes_per_thread=128,
                                supports_wave_gather=False, supports_tle_smem=True,
                                max_shared_memory_bytes=65536, multiprocessor_count=64)
    spec = TransformSpec("leaf_c2c", length, direction, dtype, n1=rows, n2=length,
                         io_layout="fourstep_col", batch_hint=rows * 64)
    cfg = select_config(caps, spec, mode="slice2")
    assert cfg.algorithm == "coop_smem" and cfg.inner_pack > 1
    radices = cooperative_radices(length, 32, fused=True)
    assert len(radices) == 3
    kernel = generate_kernel(spec, cfg, caps)
    rng = np.random.default_rng(71)
    data = rng.normal(size=(rows, length)) + 1j * rng.normal(size=(rows, length))
    expected = np.fft.fft(data) if direction == "forward" else np.fft.ifft(data) * length
    source = data.ravel().view(np.float64).tolist()
    before = source.copy()
    dest = [199.0] * (2 * n + 6)
    simulator.TestV2Slice2Numerical._launch(kernel, spec, source, dest, (math.ceil(rows / kernel.batch_per_block), 1, 1),
                       rows, n, n)
    assert source == before and dest[-6:] == [199.0] * 6
    actual = np.asarray(dest[:-6]).view(np.complex128).reshape(length, rows)
    tolerance = 2e-6 if dtype == "complex64" else 2e-12
    assert np.linalg.norm(actual - expected.T) <= tolerance * np.linalg.norm(expected)


@pytest.mark.parametrize("layout", ["fourstep_row", "fourstep_col"])
def test_register_tile_packs_fourstep_lines(layout):
    caps = HardwareCapabilities(
        warp_size=32, max_threads_per_block=1024, multiprocessor_count=64,
        register_file_bytes_per_thread=128, supports_tle_smem=False,
        supports_wave_gather=False, supports_packed_u64_io=True,
    )
    length, other = 210, 129
    n1, n2 = (length, other) if layout == "fourstep_row" else (other, length)
    spec = TransformSpec("leaf_c2c", length, n1=n1, n2=n2, io_layout=layout, batch_hint=other)
    cfg = select_config(caps, spec, mode="slice2")
    assert cfg.algorithm == "ct2d_register"
    assert cfg.inner_pack == 2 and cfg.num_warps == 4
    # Compare the last partial tile with a transform on the corresponding
    # physical line. The neighboring lines are part of the output guard.
    kernel = generate_kernel(spec, replace(cfg, fourstep_twiddle="compute"), caps)
    rng = np.random.default_rng(24)
    data = rng.normal(size=(n1, n2)) + 1j * rng.normal(size=(n1, n2))
    if layout == "fourstep_row":
        expected = np.fft.fft(data, axis=0) * np.exp(
            -2j * np.pi * np.arange(n1)[:, None] * np.arange(n2)[None, :] / data.size
        )
    else:
        expected = np.fft.fft(data, axis=1).T
    source = data.ravel().view(np.float64).tolist()
    dest = [199.0] * (2 * data.size + 6)
    simulator.TestV2Slice2Numerical._launch(
        kernel, spec, source, dest, (math.ceil(other / cfg.inner_pack), 1, 1),
        other, data.size, data.size,
    )
    assert source == data.ravel().view(np.float64).tolist()
    assert dest[-6:] == [199.0] * 6
    actual = np.asarray(dest[:-6]).view(np.complex128).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-5)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("dims", [((3, 5), (7,)), ((3, 3, 3), (2, 5))])
def test_staged_fourstep_planes(direction, dims):
    """Alternate exactly two planes, testing odd/even stage counts and edge tiles."""
    caps = HardwareCapabilities(warp_size=32, supports_wave_gather=False,
                                supports_packed_u64_io=False, supports_tle_smem=False)
    a, b = map(math.prod, dims)
    n, batch = a * b, 3
    rng = np.random.default_rng(337)
    data = rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))
    original = data.ravel().view(np.float64).tolist()
    guard = [99.0] * 6
    planes = [[math.nan] * len(original) + guard for _ in range(2)]
    dst = [math.nan] * len(original) + guard

    def launch(kind, length, src, out, count, **options):
        spec = TransformSpec(kind, length, direction=direction, preflight_launch=True, **options)
        kernel = generate_kernel(spec, select_config(caps, spec), caps)
        assert all(":16" not in arg for arg in kernel.signature.split(",")[:2])
        simulator._run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1),
                                        *([None] * (len(kernel.arg_names) - 3)), 0, 0, 0)
        if kind == "stockham_stage":
            grid = (math.ceil(count * (length // spec.stage_radix) / kernel.config.block_size), 1, 1)
        else:
            tile = kernel.config.tile_size
            grid = (math.ceil(spec.n1 / tile), math.ceil(spec.n2 / tile), count)
        simulator.TestV2Slice2Numerical._launch(kernel, spec, src, out, grid, count, length, length)
        assert out[-6:] == guard

    launch("transpose2d", n, original, planes[0], batch, n1=a, n2=b)
    for axis, factors in enumerate(dims):
        length = math.prod(factors)
        span = 1
        for radix in factors:
            launch("stockham_stage", length, *planes, batch * (n // length),
                   stage_radix=radix, stage_span=span)
            planes.reverse()
            span *= radix
        if axis == 0:
            launch("four_step_twiddle_transpose", n, *planes, batch, n1=b, n2=a, apply_twiddle=True)
            planes.reverse()
    launch("transpose2d", n, planes[0], dst, batch, n1=a, n2=b)
    assert original == data.ravel().view(np.float64).tolist()
    actual = np.array(dst[:-6]).view(np.complex128).reshape(batch, n)
    expected = np.fft.fft(data) if direction == "forward" else np.fft.ifft(data) * n
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("layout", ["fourstep_row", "fourstep_col"])
@pytest.mark.parametrize("axes", [(64, 128), (512, 512), (512, 1024)])
def test_binary_exchange_tiles_respect_shared_and_register_limits(dtype, layout, axes):
    caps = HardwareCapabilities(warp_size=32, supports_tle_smem=True, supports_fast_trig=True,
                                register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024)
    n1, n2 = axes
    length, other = axes if layout == "fourstep_row" else axes[::-1]
    spec = TransformSpec("leaf_c2c", length, dtype=dtype, n1=n1, n2=n2,
                         io_layout=layout, batch_hint=64 * other, packed_fourstep_axis=n1 == n2)
    cfg = select_config(caps, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, caps)
    assert math.prod(cfg.stage_radices) == length
    assert kernel.batch_per_block == cfg.inner_pack
    assert other % cfg.inner_pack == 0
    assert length * cfg.inner_pack * spec.complex_bytes <= caps.max_shared_memory_bytes
    assert cfg.num_warps in caps.legal_num_warps()
    assert cfg.io_mode == ("interleaved_pair" if dtype == "complex128" else "packed_u64")
    if dtype == "complex128":
        scalar = select_config(caps, spec, mode="slice4", prefer_paired_io=False)
        assert scalar == replace(cfg, io_mode="scalar")
    small = replace(caps, max_shared_memory_bytes=48 * 1024)
    assert select_config(small, spec, mode="slice4").io_mode != "interleaved_pair"


@pytest.mark.parametrize("layout", ["fourstep_row", "fourstep_col"])
@pytest.mark.parametrize("packed", [False, True])
def test_static_outer_axis_preflight_uses_no_buffers(layout, packed):
    caps = HardwareCapabilities(warp_size=32, supports_tle_smem=True, supports_fast_trig=True,
                                register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024)
    n1, n2 = 512, 512 if packed else 1024
    row = layout == "fourstep_row"
    spec = TransformSpec("leaf_c2c", n1 if row else n2, dtype="complex128", n1=n1, n2=n2,
                         io_layout=layout, batch_hint=n2 if row else n1,
                         packed_fourstep_axis=packed, single_outer_batch=True)
    cfg = select_config(caps, spec, mode="slice2")
    for variant in (cfg, replace(cfg, io_mode="scalar")):
        kernel = generate_kernel(spec, variant, caps)
        args = [simulator._SimPointer([], "f64") for name in kernel.arg_names if name.endswith("_ptr")]
        simulator._run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1), *args, 0, 0, 0)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_resident_real_exchange_padded_rows(direction):
    caps = HardwareCapabilities(warp_size=32, supports_tle_smem=True, supports_fast_trig=True,
                                max_shared_memory_bytes=160 * 1024, register_file_bytes_per_thread=256)
    half = 8 * caps.warp_size**2
    inverse = direction == "inverse"
    spec = TransformSpec("leaf_c2c", half, direction=direction, batch_hint=caps.multiprocessor_count,
                         n1=half // 8, n2=8, resident_real_fourstep=True,
                         real_boundary="packed_c2r" if inverse else "packed_r2c")
    cfg = select_config(caps, spec, mode="slice2")
    assert cfg.algorithm == "coop_smem" and cfg.smem_buffers == 2
    assert math.prod(cfg.stage_radices[:-1]) == spec.n1 and cfg.stage_radices[-1] == spec.n2
    with pytest.raises(ValueError, match="resident real FourStep"):
        select_config(caps, replace(spec, n1=spec.n1 // 2, n2=spec.n2 * 2), mode="slice2")
    kernel = generate_kernel(spec, cfg, caps)
    data = np.random.default_rng(473).normal(size=(1, 2 * half))
    spectrum = np.fft.rfft(data)
    src = spectrum.view(np.float64).ravel().tolist() if inverse else data.ravel().tolist()
    expected = data * (2 * half) if inverse else spectrum.view(np.float64)
    dst = [999.0] * (expected.size + 6)
    pitches = (half + 3, 2 * half + 6) if inverse else (2 * half + 6, half + 3)
    simulator.TestV2Slice2Numerical._launch(kernel, spec, src, dst, (2, 1, 1), 1, *pitches)
    np.testing.assert_allclose(dst[:-6], expected.ravel(), rtol=2e-5, atol=0.03 if inverse else 0.0003)
    np.testing.assert_array_equal(dst[-6:], 999.0)


@pytest.mark.parametrize("factors,expected,boundary", [
    ((10, 10, 6), (8, 5, 15), "none"),
    ((10, 8, 8, 4), (8, 4, 8, 10), "none"),
    ((12, 8, 6, 5), (5, 6, 8, 12), "none"),
    ((12, 12, 10), (6, 5, 6, 8), "packed_r2c"),
    ((10, 12, 12), (6, 5, 6, 8), "packed_c2r"),
])
def test_full_indexed_line_banks(factors, expected, boundary):
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, supports_tle_smem=False,
                                supports_packed_u64_io=True, multiprocessor_count=96,
                                max_shared_memory_bytes=65536, register_file_bytes_per_thread=256)
    n = math.prod(factors)
    inverse = boundary == "packed_c2r"
    spec = TransformSpec("leaf_c2c", n, "inverse" if inverse else "forward", factors=factors,
                         resident_stockham_pack=1, batch_hint=caps.multiprocessor_count,
                         real_boundary=boundary, preflight_launch=True)
    cfg = select_config(caps, spec)
    assert cfg.stage_radices == expected and cfg.exchange == "indexed_smem"
    kernel = generate_kernel(spec, cfg, caps)
    x = np.random.default_rng(614).normal(size=2 * n)
    if boundary == "none":
        source, result, pitch = x, np.fft.fft(x.view(np.complex128)).view(np.float64), n + 2
    elif inverse:
        source, result, pitch = np.fft.rfft(x).view(np.float64), x * (2 * n), n + 2
    else:
        source, result, pitch = x, np.fft.rfft(x).view(np.float64), 2 * n + 4
    data = source.tolist() + [979.] * (2 * n + 4 - source.size)
    target = 2 * n + 4 if inverse else n + 2
    simulator.TestV2Slice2Numerical._launch(kernel, spec, data, data, (1, 1, 1), 1, pitch, target)
    np.testing.assert_allclose(data[:result.size], result, rtol=3e-5, atol=.02 if inverse else .0005)
    np.testing.assert_array_equal(data[-2:], 979.)


def test_full_real_input_retains_narrow_exchange():
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, supports_tle_smem=False,
                                supports_packed_u64_io=True, multiprocessor_count=96,
                                max_shared_memory_bytes=65536, register_file_bytes_per_thread=256)
    factors = (10, 10, 6)
    spec = TransformSpec("leaf_c2c", math.prod(factors), "forward", factors=factors,
                         resident_stockham_pack=1, batch_hint=72,
                         real_boundary="packed_r2c_direct", preflight_launch=True)
    cfg = select_config(caps, spec)
    assert cfg.exchange == "indexed_smem" and cfg.num_warps == 2
