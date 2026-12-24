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
namespace flagfft::adaptor {
std::string device_capabilities_json() { return profile; }
}

int main() {
  using namespace flagfft::v2;
  json caps{{"warp_size",32},{"max_threads_per_block",1024},{"supports_tle_smem",true},
            {"max_dynamic_shared_memory",49152},{"register_file_bytes_per_thread",128}};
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
