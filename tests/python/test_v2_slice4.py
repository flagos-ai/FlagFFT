"""Exercise composed 2D axis kernels and byte-level placement rules on the host."""

from dataclasses import replace
import itertools
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

import test_v2_unified_generator as v2_tests
from test_v2_unified_generator import (
    _build_roots_flat,
    _naive_dft_1d,
    _random_complex_batch,
    _run_simulated_kernel,
    _SimPointer,
)

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
from flagfft_codegen.v2.config import AxisLayout


def launch(spec, data, out, count, caps=None, overrides=None):
    caps = caps or HardwareCapabilities(supports_tle_smem=True)
    cfg = select_config(caps, spec, mode="slice4", overrides=overrides)
    artifact = generate_kernel(spec, cfg, caps)
    args = [_SimPointer(data, "f64"), _SimPointer(out, "f64")]
    if artifact.requires_root_table:
        length = spec.length * (2 if spec.real_boundary in ("packed_r2c", "packed_c2r") else 1)
        args.append(_SimPointer(_build_roots_flat(length, spec.direction), "f64"))
    blocks = math.ceil(count / artifact.batch_per_block)
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (blocks, 1, 1), *args, count, 0, 0)
    return cfg


@pytest.mark.parametrize("batch", [3, 5])
@pytest.mark.parametrize("kind", ["complex", "real"])
def test_leaf_axes_transpose_and_preserve_padded_rows(batch, kind):
    n0, n1 = 7, 8
    real = kind == "real"
    width = n1 // 2 + 1 if real else n1
    row_pitch = 2 * width if real else n1
    plane = n0 * width
    rows = _random_complex_batch(batch * n0, n1)
    if real:
        rows = [[complex(z.real) for z in row] for row in rows]
        aliased = [value for row in rows for value in [*(z.real for z in row), 431.0, 431.0]]
    else:
        aliased = [scalar for row in rows for z in row for scalar in (z.real, z.imag)]
    scratch = [0.0] * (2 * batch * plane)
    inner_freq = [_naive_dft_1d(row, "forward") for row in rows]
    expected = [
        _naive_dft_1d([inner_freq[b * n0 + j][k] for j in range(n0)], "forward")
        for b, k in itertools.product(range(batch), range(width))
    ]
    common = dict(kind="leaf_c2c", dtype="complex128")
    launch(TransformSpec(**common, length=n1 // 2 if real else n1,
                         real_boundary="packed_r2c" if real else "none",
                         input_axis=AxisLayout(n0, row_pitch, n0 * row_pitch),
                         output_axis=AxisLayout(n0, n0, plane, True)),
           aliased, scratch, batch * n0)
    launch(TransformSpec(**common, length=n0, input_axis=AxisLayout(width, n0, plane),
                         output_axis=AxisLayout(width, width, plane, True)),
           scratch, aliased, batch * width)
    for b, j, k in itertools.product(range(batch), range(n0), range(width)):
        offset = 2 * (b * plane + j * width + k)
        assert complex(*aliased[offset:offset + 2]) == pytest.approx(expected[b * width + k][j])

    # Inverse traverses the compact spectrum's outer axis before reconstructing
    # the real axis. Only the logical samples overwrite the padded destination.
    if real:
        launch(TransformSpec(**common, length=n0, direction="inverse",
                             input_axis=AxisLayout(width, width, plane, True),
                             output_axis=AxisLayout(width, width, plane, True)),
               aliased, scratch, batch * width)
        padding = [aliased[row * row_pitch + n1:(row + 1) * row_pitch] for row in range(batch * n0)]
        launch(TransformSpec(**common, length=n1 // 2, direction="inverse", real_boundary="packed_c2r",
                             input_axis=AxisLayout(n0, width, plane),
                             output_axis=AxisLayout(n0, row_pitch, n0 * row_pitch)),
               scratch, aliased, batch * n0)
        for row, expected_row in enumerate(rows):
            start = row * row_pitch
            assert aliased[start:start + n1] == pytest.approx([z.real * n0 * n1 for z in expected_row])
            assert aliased[start + n1:start + row_pitch] == padding[row]


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_independent_plane_transposes_keep_batch_gaps(alias, direction):
    height, width, batch = 8, 32, 3
    plane, gap = height * width, 5
    rng = np.random.default_rng(73)
    signal = rng.normal(size=(batch, height, width)) + 1j * rng.normal(size=(batch, height, width))
    row_pitch = width if alias else width + 3
    input_pitch = height * row_pitch + gap
    entries = np.full((batch, input_pitch), 431 + 21j)
    entries[:, :-gap].reshape(batch, height, row_pitch)[..., :width] = signal
    src = entries.view(np.float64).ravel().tolist()
    dst = src if alias else [431., 21.] * (batch * (plane + gap))
    scratch = [0.] * (2 * plane * batch)
    interleaved = scratch.copy()
    caps = HardwareCapabilities(supports_tle_smem=True)

    for rows, cols, input_row, in_pitch, out_pitch, left, right in [
        (height, width, row_pitch, input_pitch, plane, src, interleaved),
        (width, height, height, plane, plane + gap, interleaved, dst),
    ]:
        spec = TransformSpec("leaf_c2c", cols, direction=direction, dtype="complex128", batch_hint=batch * rows,
                             input_axis=AxisLayout(rows, input_row, in_pitch),
                             output_axis=AxisLayout(rows, cols, plane))
        launch(spec, left, scratch, batch * rows, caps)
        transpose = TransformSpec("transpose2d", plane, n1=rows, n2=cols, dtype=spec.dtype,
                                  tiled_transpose=True)
        cfg = select_config(caps, transpose)
        kernel = generate_kernel(transpose, cfg, caps)
        blocks = math.ceil(rows / cfg.tile_size) * math.ceil(cols / cfg.tile_size)
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (blocks, batch, 1),
                              _SimPointer(scratch, "f64"), _SimPointer(right, "f64"),
                              batch, plane, out_pitch)

    actual = np.asarray(dst).view(np.complex128).reshape(batch, plane + gap)
    expected = np.fft.fft2(signal) if direction == "forward" else np.fft.ifft2(signal) * plane
    np.testing.assert_allclose(actual[:, :plane].reshape(signal.shape), expected, atol=1e-11)
    assert np.all(actual[:, plane:] == 431 + 21j)
    if not alias:
        np.testing.assert_array_equal(np.asarray(src).view(np.complex128).reshape(entries.shape), entries)


@pytest.mark.parametrize("length,radix", [(32, 2), (128, 4)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_wave_dif_packs_pitched_columns_across_plane_boundaries(direction, length, radix):
    width, pitch, batches = 3, 5, 2
    plane_pitch = length * pitch + 1
    axis = AxisLayout(width, pitch, plane_pitch, transposed=True)
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True)
    spec = TransformSpec("leaf_c2c", length, direction, "complex128",
                         input_axis=axis, output_axis=axis, batch_hint=width * batches)
    columns = _random_complex_batch(width * batches, length)
    src = [431.0] * (2 * batches * plane_pitch)
    dst = src.copy()
    expected = dst.copy()
    for (batch, column), values in zip(itertools.product(range(batches), range(width)), columns):
        for row, (value, frequency) in enumerate(zip(values, _naive_dft_1d(values, direction))):
            index = 2 * (batch * plane_pitch + row * pitch + column)
            src[index:index + 2] = value.real, value.imag
            expected[index:index + 2] = frequency.real, frequency.imag
    launch(spec, src, dst, width * batches, caps, dict(
        algorithm="wave_dif", exchange="wave_gather", wave_radix=radix, batch_pack=64 * radix // length,
        num_warps=1, twiddle_mode="table", reorder_output_in_wave=True,
    ))
    assert dst == pytest.approx(expected)


def test_short_fp64_real_rows_pack_half_length_register_ffts():
    n, rows = 64, 5
    width = n // 2 + 1
    # Odd pitches and a partial final tile exercise scalar packing and masks.
    row_pitch = n + 1
    signal = [[complex(z.real) for z in row] for row in _random_complex_batch(rows, n)]
    source = [x for row in signal for x in [*(z.real for z in row), 173.0]]
    actual = [173.0] * (2 * rows * width)
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True, supports_fast_trig=False)
    spec = TransformSpec(
        "leaf_c2c", n // 2, dtype="complex128", batch_hint=rows, real_boundary="packed_r2c",
        input_axis=AxisLayout(rows, row_pitch, rows * row_pitch),
        output_axis=AxisLayout(rows, width, rows * width),
    )
    cfg = launch(spec, source, actual, rows, caps)
    assert (cfg.algorithm, cfg.batch_pack, cfg.num_warps) == ("dit_register", 4, 1)
    expected = [z for row in signal for z in _naive_dft_1d(row, "forward")[:width]]
    assert [complex(r, i) for r, i in zip(actual[::2], actual[1::2])] == pytest.approx(expected, abs=2e-11)


@pytest.mark.parametrize("warp_size", [32, 64])
def test_pitched_forward_real_uses_pfa_and_preserves_odd_pitches(warp_size):
    n, lines, batches = 40, 5, 3
    pitch = n + 3
    width = n // 2 + 1
    output_pitch = lines + 2
    plane_pitch = width * output_pitch + 3
    rows = [[complex(z.real) for z in row] for row in _random_complex_batch(batches * lines, n)]
    source = [value for row in rows for value in [*(z.real for z in row), *[173.0] * (pitch - n)]]
    output = [173.0] * (2 * plane_pitch * batches)
    expected = output.copy()
    for b, j in itertools.product(range(batches), range(lines)):
        spectrum = _naive_dft_1d(rows[b * lines + j], "forward")[:width]
        for k, value in enumerate(spectrum):
            offset = 2 * (b * plane_pitch + k * output_pitch + j)
            expected[offset:offset + 2] = [value.real, value.imag]

    caps = HardwareCapabilities(warp_size=warp_size, supports_tle_smem=True)
    spec = TransformSpec(
        "leaf_c2c", n // 2, dtype="complex128", batch_hint=batches * lines,
        real_boundary="packed_r2c", input_axis=AxisLayout(lines, pitch, lines * pitch),
        output_axis=AxisLayout(lines, output_pitch, plane_pitch, True),
    )
    cfg = launch(spec, source, output, batches * lines, caps)
    assert cfg.algorithm == "ct2d_register" and cfg.pfa_active(spec)
    assert output == pytest.approx(expected, abs=2e-11)


def test_pitched_full_real_register_leaf_broadcasts_imaginary_values():
    n, rows = 64, 5
    width = n // 2 + 1
    signal = [[complex(z.real) for z in row] for row in _random_complex_batch(rows, n)]
    source = [z.real for row in signal for z in row]
    actual = [173.0] * (2 * rows * width)
    caps = HardwareCapabilities(warp_size=n, supports_tle_smem=True, supports_fast_trig=False)
    spec = TransformSpec(
        "leaf_c2c", n, dtype="complex128", batch_hint=rows, real_boundary="packed_r2c_direct",
        input_axis=AxisLayout(rows, n, rows * n), output_axis=AxisLayout(rows, rows, rows * width, True),
    )
    cfg = launch(spec, source, actual, rows, caps)
    assert cfg.algorithm == "dif_register"
    expected = [_naive_dft_1d(row, "forward")[:width] for row in signal]
    for frequency, row in itertools.product(range(width), range(rows)):
        offset = 2 * (frequency * rows + row)
        assert complex(*actual[offset:offset + 2]) == pytest.approx(expected[row][frequency], abs=2e-11)


def test_fourstep_row_fuses_the_padded_packed_inverse_boundary():
    rows, columns, batch = 32, 16, 2
    half = rows * columns
    caps = HardwareCapabilities(warp_size=64, supports_fast_trig=True, supports_tle_smem=True)
    real = np.random.default_rng(121).normal(size=(batch, 2 * half)).astype(np.float32)
    spectrum = np.fft.rfft(real).astype(np.complex64)
    source = np.pad(spectrum, ((0, 0), (0, 3)), constant_values=123)
    scratch = [float("nan")] * (2 * half * batch)
    padded_output = [777.0] * (2 * (half + 2) * batch)
    for layout, length, count, inp, dst, idist, odist in (
        ("fourstep_row", rows, columns, source.view(np.float32).ravel().tolist(),
         scratch, half + 4, half),
        ("fourstep_col", columns, rows, scratch, padded_output, half, half + 2),
    ):
        spec = TransformSpec("leaf_c2c", length, "inverse", n1=rows, n2=columns,
                             io_layout=layout, batch_hint=count * batch, packed_fourstep_axis=True,
                             fused_packed_inverse_row=layout == "fourstep_row")
        cfg = select_config(caps, spec, mode="slice2")
        kernel = generate_kernel(spec, cfg, caps)
        v2_tests.TestV2Slice2Numerical._launch(kernel, spec, inp, dst,
            (math.ceil(count / kernel.batch_per_block), batch, 1), count, idist, odist)
    actual = np.asarray(padded_output).reshape(batch, -1)
    np.testing.assert_allclose(actual[:, :2 * half], real * (2 * half), atol=2e-3, rtol=2e-5)
    np.testing.assert_array_equal(actual[:, 2 * half:], 777.0)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("long_real_axis", [False, True])
def test_fourstep_axis_compact_real_boundary_and_strided_complex_edge(inverse, long_real_axis):
    # Put independent transforms in columns. The complex outer-axis case
    # must carry both components, while the real last-axis case changes units.
    a, b = 5, 7
    n, lines, batches = a * b, 9, 2
    half = n // 2 + 1
    direction = "inverse" if inverse else "forward"
    rng = _random_complex_batch(lines * batches, n)
    layouts = ("fourstep_row", "fourstep_col")
    src_width = dst_width = n
    values = rng
    if long_real_axis:
        real = [[complex(z.real) for z in row] for row in rng]
        values = [_naive_dft_1d(row, "forward")[:half] for row in real] if inverse else real
        if inverse:
            src_width = half
            layouts = ("fourstep_hermitian_row", "fourstep_c2r_col")
        else:
            dst_width = half
            layouts = ("fourstep_real_row", "fourstep_r2c_col")
    expected = [row[:dst_width] for row in (
        [[z * n for z in row] for row in real] if long_real_axis and inverse else
        [_naive_dft_1d(row, direction) for row in values]
    )]
    scalar_input = long_real_axis and not inverse
    scalar_output = long_real_axis and inverse

    def columns(data, width, scalar):
        return [item for offset in range(batches) for k in range(width)
                for row in data[offset * lines:(offset + 1) * lines]
                for item in ((row[k].real,) if scalar else (row[k].real, row[k].imag))]

    src = columns(values, src_width, scalar_input)
    scratch = [0.0] * (2 * n * lines * batches)
    dst = [0.0] * (dst_width * lines * batches * (1 if scalar_output else 2))
    caps = HardwareCapabilities(supports_tle_smem=True)
    for i, (layout, length, count, inp, out) in enumerate(zip(
        layouts, (a, b), (b, a), (src, scratch), (scratch, dst)
    )):
        spec = TransformSpec(
            "leaf_c2c", length, direction, "complex128", n1=a, n2=b,
            io_layout=layout, batch_hint=batches * lines * count,
            input_axis=AxisLayout(lines, lines, src_width * lines, True) if i == 0 else None,
            output_axis=AxisLayout(lines, lines, dst_width * lines, True) if i == 1 else None,
        )
        cfg = select_config(caps, spec, mode="slice4", overrides={
            "algorithm": "coop_smem", "exchange": "tle_smem", "inner_pack": 4,
        })
        art = generate_kernel(spec, cfg, caps)
        assert art.outer_pack == 4
        bound = lines * batches if art.outer_pack > 1 else count
        gx = count if art.outer_pack > 1 else math.ceil(count / art.batch_per_block)
        gy = math.ceil(lines * batches / art.outer_pack)
        v2_tests.TestV2Slice2Numerical._launch(
            art, spec, inp, out, (gx, gy, 1), bound, n, n,
        )
    assert dst == pytest.approx(columns(expected, dst_width, scalar_output), abs=1e-10)


@pytest.mark.parametrize("shape", [(46189, 48), (32, 46189)])
def test_mirrored_real_planes_place_the_fourstep_boundary_on_the_real_axis(shape):
    rows, columns = shape
    half = columns // 2 + 1
    a, b = 209, 221
    caps = HardwareCapabilities(supports_tle_smem=True)
    real_axis = columns > rows
    row_spec = TransformSpec(
        "leaf_c2c", a, dtype="complex128", n1=a, n2=b,
        io_layout="fourstep_real_row" if real_axis else "fourstep_row",
        input_axis=AxisLayout(rows, columns, rows * columns) if real_axis else
                   AxisLayout(half, rows, rows * half),
    )
    col_spec = TransformSpec(
        "leaf_c2c", b, dtype="complex128", n1=a, n2=b,
        io_layout="fourstep_r2c_col" if real_axis else "fourstep_col",
        output_axis=AxisLayout(rows, half, rows * half) if real_axis else
                    AxisLayout(half, half, rows * half, True),
    )
    for spec in (row_spec, col_spec):
        art = generate_kernel(spec, select_config(caps, spec, mode="slice4"), caps)
        body = art.source.split(f"def {art.kernel_name}(", 1)[1]
        if real_axis and spec is col_spec:
            assert f"<= {half - 1}" in body
        else:
            assert f"<= {half - 1}" not in body
        assert "tl.program_id(1).to(tl.int64)" in body


def test_grouped_fourstep_loads_uniform_phase_anchors_without_a_lane_mask():
    caps = HardwareCapabilities(supports_tle_smem=True)
    rows, cols = 209, 221
    spec = TransformSpec("leaf_c2c", rows, "inverse", "complex128", n1=rows, n2=cols,
                         io_layout="fourstep_row", batch_hint=cols * 25,
                         input_axis=AxisLayout(25, 25, 25 * rows * cols, True))
    cfg = select_config(caps, spec, mode="slice4", overrides={
        "inner_pack": 4, "fourstep_twiddle": "table", "reuse_fourstep_table": True,
    })
    art = generate_kernel(spec, cfg, caps)
    assert art.outer_pack == 4
    phases = [line for line in art.source.splitlines() if "_step_r = tl.load(twiddle_ptr" in line]
    assert phases and all("mask=" not in line for line in phases)


def test_pitched_fourstep_fp64_phase_uses_double():
    caps = HardwareCapabilities(supports_tle_smem=True)
    spec = TransformSpec("leaf_c2c", 15, dtype="complex128", n1=15, n2=17,
                         io_layout="fourstep_row", input_axis=AxisLayout(3, 3, 15 * 17 * 3, True))
    cfg = select_config(caps, spec, mode="slice4", overrides={"fourstep_twiddle": "compute"})
    v2_tests.TestV2ArchitectureGates()._check_phase_products(generate_kernel(spec, cfg, caps))


def test_simt_rank_two_fusion_register_budget_and_exchange_capabilities(tmp_path):
    source = tmp_path / "plane_fusion.cpp"
    source.write_text("""
#include "v2/plane_layout.hpp"
using flagfft::v2::allows_simt_plane_fusion;
using flagfft::v2::prefer_independent_volume_axes;
using flagfft::v2::prefer_register_volume_strips;
// Two resident tiles, with a second sector for paired inverse columns.
static_assert(prefer_register_volume_strips(64, 512, 64, 16384, 65536, 64, false));
static_assert(!prefer_register_volume_strips(64, 512, 64, 16384, 65536, 64, true));
static_assert(prefer_register_volume_strips(64, 512, 64, 16384, 131072, 64, true));
static_assert(!prefer_register_volume_strips(128, 2048, 64, 16384, 65536, 64, false));
static_assert(!prefer_register_volume_strips(64, 1024, 64, 16384, 65536, 64, false));
// A short middle sector can be double-buffered by a single wave.
static_assert(!prefer_register_volume_strips(96, 128, 64, 16384, 65536, 64, false));
static_assert(prefer_register_volume_strips(64, 128, 64, 16384, 65536, 64, false));
static_assert(prefer_register_volume_strips(96, 128, 64, 8192, 65536, 64, false));
static_assert(prefer_independent_volume_axes(32768, 40, 1, 65536, 80));
static_assert(prefer_independent_volume_axes(65536, 40, 1, 65536, 80));
static_assert(!prefer_independent_volume_axes(32768, 40, 3, 65536, 80));
static_assert(!prefer_independent_volume_axes(65536, 41, 1, 65536, 80));
static_assert(!prefer_independent_volume_axes(16384, 8, 1, 65536, 80));
using flagfft::v2::prefer_split_simt_volume;
static_assert(prefer_split_simt_volume(32768, 32, 16384, 32));
static_assert(prefer_split_simt_volume(32768, 32, 16384, 64));
static_assert(!prefer_split_simt_volume(4096, 16, 2048, 64));

static_assert(allows_simt_plane_fusion(4096, 8, 32, 128, false, false));
static_assert(!allows_simt_plane_fusion(4096, 8, 32, 128, true, false));
static_assert(!allows_simt_plane_fusion(4096, 8, 32, 128, false, true));
static_assert(!allows_simt_plane_fusion(2048, 8, 32, 128, true, true));
static_assert(allows_simt_plane_fusion(512, 8, 32, 128, true, true));
static_assert(!allows_simt_plane_fusion(4096, 8, 64, 256, true, true));
static_assert(allows_simt_plane_fusion(2048, 8, 64, 256, true, true));
static_assert(allows_simt_plane_fusion(1024, 8, 32, 256, true, true));
static_assert(!allows_simt_plane_fusion(1024, 16, 32, 256, true, true));
""")
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler is not None
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I", str(root / "src"), str(source)], check=True)


def test_large_3d_analytic_defaults(tmp_path):
    source = tmp_path / "analytic_defaults.cpp"
    source.write_text("""
#include "v2/plane_layout.hpp"
using namespace flagfft::v2;

// C2C and Z2Z use the hybrid decomposition. Packed complex axes at or
// above 64 bytes still take the single tiled transpose on that route.
static_assert(analytic_plane_local_mode(false, false) == Slice4ThreeDimMode::PlaneLocalHybrid);
static_assert(analytic_plane_local_mode(false, false, true) == Slice4ThreeDimMode::PlaneLocalCyclic);
static_assert(analytic_cyclic_uses_tiled_transpose(true, 64));
static_assert(analytic_cyclic_uses_tiled_transpose(true, 128));
static_assert(!analytic_cyclic_uses_tiled_transpose(false, 64));
static_assert(analytic_cyclic_uses_tiled_transpose(false, 32));

// R2C/D2Z and C2R/Z2D use the three cyclic passes without a transpose.
static_assert(analytic_plane_local_mode(true, false) == Slice4ThreeDimMode::PlaneLocalCyclic);
static_assert(analytic_plane_local_mode(false, true) ==
              Slice4ThreeDimMode::PlaneLocalCyclicCompactOuterFirst);
""")
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I", str(root / "src"), str(source)], check=True)


def test_compact_real_volume_optional_leaf_build_falls_back(tmp_path):
    json_package = pytest.importorskip("nlohmann_json")
    source = tmp_path / "compact_volume_fallback.cpp"
    binary = tmp_path / "compact_volume_fallback"
    source.write_text("""
#include "v2/plane_layout.hpp"
#include <cassert>
#include <new>
#include <nlohmann/json.hpp>
#include <string_view>

using namespace flagfft::v2;

struct Passes {
  Slice4ThreeDimMode mode;
  std::array<bool, 3> transposes;
};

enum class Failure { None, Compile, Preflight, MissingMetadata, Allocation };

void check_optional_outer_leaf(bool inverse, Failure failure) {
  const auto hybrid = inverse ? Slice4ThreeDimMode::PlaneLocalHybridInverse
                              : Slice4ThreeDimMode::PlaneLocalHybrid;
  const auto analytic = analytic_plane_local_mode(!inverse, inverse);
  const char *leaf = inverse ? "C2R natural_outer p0" : "R2C natural_outer_lines p2";
  int hybrid_attempts = 0, analytic_attempts = 0;
  std::string_view unavailable;
  const auto build = [&](Slice4ThreeDimMode mode) -> Passes {
    if (mode == hybrid) {
      ++hybrid_attempts;
      // The optional transpose was selected before compiling the outer leaf.
      if (failure == Failure::Compile) throw std::runtime_error(leaf);
      if (failure == Failure::Preflight) throw std::invalid_argument(leaf);
      if (failure == Failure::MissingMetadata) (void)nlohmann::json::object().at(leaf);
      if (failure == Failure::Allocation) throw std::bad_alloc();
      return {mode, {false, true, false}};
    }
    assert(mode == analytic);
    ++analytic_attempts;
    return {mode, {}};
  };
  try {
    const auto plan = build_analytic_plane_local(true, hybrid, analytic, build,
        [&](const char *message) { assert(std::string_view(message).find(leaf) != std::string_view::npos);
                                  unavailable = leaf; });
    assert(failure != Failure::Allocation);
    if (failure == Failure::None) {
      assert(plan.mode == hybrid && analytic_attempts == 0 && unavailable.empty());
    } else {
      assert(plan.mode == analytic && analytic_attempts == 1 && unavailable == leaf);
    }
  } catch (const std::bad_alloc &) {
    assert(failure == Failure::Allocation && analytic_attempts == 0 && unavailable.empty());
  }
  assert(hybrid_attempts == 1);
}

int main() {
  for (bool inverse : {false, true})
    for (auto failure : {Failure::None, Failure::Compile, Failure::Preflight,
                         Failure::MissingMetadata, Failure::Allocation})
      check_optional_outer_leaf(inverse, failure);
}
""")
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(root / "src"),
                    "-I", json_package.get_include(), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_plane_layout_checks_byte_ranges_and_overflow(tmp_path):
    source = tmp_path / "placement.cpp"
    binary = tmp_path / "placement"
    source.write_text("""
#include "v2/plane_layout.hpp"
#include <cassert>

int main() {
  using namespace flagfft::v2;
  // A 7-sample real row and its 4 complex bins both take 32 bytes.
  const PlaneLayout padded {{8, 56, 64, 4}, {4, 28, 32, 8}};
  assert(padded.accepts(4096, 4096, 3));
  assert(padded.accepts(4096, 4096 + 736, 3));
  assert(!padded.accepts(4096, 4096 + 735, 3));
  assert(!padded.accepts(4096 + 16, 4096, 3));
  const PlaneLayout unpadded {{7, 49, 49, 4}, {4, 28, 28, 8}};
  assert(!unpadded.accepts(4096, 4096, 1));
  assert(!padded.accepts(std::numeric_limits<std::uintptr_t>::max() - 8, 4096, 3));
  try {
    const PlaneSide large {16, 256, 2147483647, 16};
    large.span_bytes(2147483647);
    return 1;
  } catch (const std::invalid_argument &) {
  }
}
""")
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler is not None
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(root / "src"),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("real", [False, True])
def test_cooperative_leaf_exchanges_adjacent_lines_at_the_store(real):
    n, lines, batches = 128, 5, 3
    length = 2 * n if real else n
    out_width = n + 1 if real else n
    rows = _random_complex_batch(lines * batches, length)
    if real:
        rows = [[complex(z.real) for z in row] for row in rows]
    src = [component for row in rows for z in row
           for component in ((z.real,) if real else (z.real, z.imag))]
    dst = [0.0] * (2 * lines * batches * out_width)
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=1, supports_tle_smem=True)
    spec = TransformSpec("leaf_c2c", n, dtype="complex128", batch_hint=lines * batches,
                         input_axis=AxisLayout(lines, length, lines * length),
                         output_axis=AxisLayout(lines, lines, lines * out_width, True),
                         real_boundary="packed_r2c" if real else "none")
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.algorithm == "coop_smem" and cfg.batch_pack > 1
    art = generate_kernel(spec, cfg, caps)
    args = [_SimPointer(src, "f64"), _SimPointer(dst, "f64")]
    assert art.requires_root_table
    args.append(_SimPointer(_build_roots_flat(length, "forward"), "f64"))
    count = lines * batches
    _run_simulated_kernel(art.source, art.kernel_name, (math.ceil(count / art.batch_per_block), 1, 1),
                          *args, count, 0, 0)
    for b, j in itertools.product(range(batches), range(lines)):
        expected = _naive_dft_1d(rows[b * lines + j], "forward")[:out_width]
        actual = [complex(*dst[2 * (b * lines * out_width + k * lines + j):
                               2 * (b * lines * out_width + k * lines + j + 1)])
                  for k in range(out_width)]
        assert actual == pytest.approx(expected, abs=2e-11)


def test_pitched_leaf_keeps_two_ctas_resident_when_tiles_fill_shared_memory():
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                                multiprocessor_count=80)
    n = 2048
    for batch in (1, 4):
        spec = TransformSpec("leaf_c2c", n, batch_hint=n * batch,
                             input_axis=AxisLayout(n, n, n * n),
                             output_axis=AxisLayout(n, n, n * n, True))
        cfg = select_config(caps, spec, mode="slice4")
        assert cfg.algorithm == "coop_smem" and cfg.batch_pack == 2
        assert cfg.num_warps >= 4


def test_volume_layout_enforces_64bit_bounds_and_alias_checks(tmp_path):
    source = tmp_path / "volume_layout_test.cpp"
    binary = tmp_path / "volume_layout_test"
    source.write_text("""
#include <cassert>
#include "v2/plane_layout.hpp"

int main() {
  using flagfft::v2::VolumeLayout;
  using flagfft::v2::VolumeSide;
  const VolumeLayout compact {
      VolumeSide{64, 997 * 64, 16 * 997 * 64, 16 * 997 * 64, 4},
      VolumeSide{33, 997 * 33, 16 * 997 * 33, 16 * 997 * 33, 8},
  };
  assert(!compact.aliases_safely());
  assert(!compact.accepts(0x100000, 0x100000, 2));
  assert(compact.accepts(0x100000, 0x100000 + compact.input.span_bytes(2), 2));

  const VolumeLayout padded_inplace {
      VolumeSide{66, 997 * 66, 16 * 997 * 66, 16 * 997 * 66, 4},
      VolumeSide{33, 997 * 33, 16 * 997 * 33, 16 * 997 * 33, 8},
  };
  assert(padded_inplace.aliases_safely());
  assert(padded_inplace.accepts(0x100000, 0x100000, 2));

  try {
    const VolumeSide huge {256, 256 * 256, 256 * 256 * 256, 2147483647, 16};
    huge.span_bytes(2147483647);
    return 1;
  } catch (const std::invalid_argument &) {
  }
  return 0;
}
""")
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler is not None
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(root / "src"),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_axis_layout_3d_group_pitch_handles_arbitrary_embeds():
    n0, n1, n2, batches = 2, 3, 4, 2
    e1, e2 = 5, 6
    slice_pitch = e1 * e2
    batch_pitch = n0 * slice_pitch + 7
    in_ax = AxisLayout(n0 * n1, e2, batch_pitch, False, inner_lines=n1, group_pitch=slice_pitch)
    out_ax = AxisLayout(n0 * n1, n0 * n1, n0 * n1 * n2, True)
    caps = HardwareCapabilities(warp_size=32, multiprocessor_count=8, supports_tle_smem=True)
    spec = TransformSpec("leaf_c2c", n2, dtype="complex128", batch_hint=n0 * n1 * batches,
                         input_axis=in_ax, output_axis=out_ax)
    cfg = select_config(caps, spec, mode="slice4")
    art = generate_kernel(spec, cfg, caps)

    src = [0.0] * (2 * (batches * batch_pitch))
    logical = []
    for b in range(batches):
        for i0 in range(n0):
            for i1 in range(n1):
                row = [complex(1.0 + b * 10 + i0 * 3 + i1 + 0.1 * k, -0.2 * k + 0.3 * i1)
                       for k in range(n2)]
                logical.append(row)
                base = b * batch_pitch + i0 * slice_pitch + i1 * e2
                for k, z in enumerate(row):
                    src[2 * (base + k)] = z.real
                    src[2 * (base + k) + 1] = z.imag
    dst = [0.0] * (2 * batches * n0 * n1 * n2)
    args = [_SimPointer(src, "f64"), _SimPointer(dst, "f64")]
    if art.requires_root_table:
        args.append(_SimPointer(_build_roots_flat(n2, "forward"), "f64"))
    count = batches * n0 * n1
    _run_simulated_kernel(art.source, art.kernel_name, (math.ceil(count / art.batch_per_block), 1, 1),
                          *args, count, 0, 0)
    for b in range(batches):
        for i0 in range(n0):
            for i1 in range(n1):
                expected = _naive_dft_1d(logical[(b * n0 + i0) * n1 + i1], "forward")
                line = i0 * n1 + i1
                actual = [complex(*dst[2 * (b * n0 * n1 * n2 + k * n0 * n1 + line):
                                       2 * (b * n0 * n1 * n2 + k * n0 * n1 + line + 1)])
                          for k in range(n2)]
                assert actual == pytest.approx(expected, abs=1e-11)


def test_3d_cyclic_rotation_r2c_and_c2r_simulated_roundtrip():
    n0, n1, n2, batches = 2, 4, 4, 2
    w2 = n2 // 2 + 1
    vol = n0 * n1 * w2
    caps = HardwareCapabilities(warp_size=32, multiprocessor_count=8, supports_tle_smem=True)

    # Build 3D real input
    real_in = []
    for idx in range(batches * n0 * n1 * n2):
        real_in.append(math.sin((idx + 1) * 0.31) + 0.5 * math.cos((idx + 3) * 0.17))

    def run_axis(length, in_ax, out_ax, src_buf, dst_buf, count, direction, real_boundary="none"):
        leaf_len = length // 2 if real_boundary in ("packed_r2c", "packed_c2r") else length
        spec = TransformSpec("leaf_c2c", leaf_len, direction=direction, dtype="complex128",
                             batch_hint=count, real_boundary=real_boundary,
                             input_axis=in_ax, output_axis=out_ax)
        cfg = select_config(caps, spec, mode="slice4")
        art = generate_kernel(spec, cfg, caps)
        args = [_SimPointer(src_buf, "f64"), _SimPointer(dst_buf, "f64")]
        if art.requires_root_table:
            args.append(_SimPointer(_build_roots_flat(length, direction), "f64"))
        _run_simulated_kernel(art.source, art.kernel_name, (math.ceil(count / art.batch_per_block), 1, 1),
                              *args, count, 0, 0)

    # Forward R2C CyclicViaOutput: in -> out(w2,n0,n1) -> bufA(n1,w2,n0) -> out(n0,n1,w2)
    out_spec = [0.0] * (2 * batches * vol)
    buf_a = [0.0] * (2 * batches * vol)
    run_axis(n2, AxisLayout(n0 * n1, n2, n0 * n1 * n2, False),
             AxisLayout(n0 * n1, n0 * n1, vol, True),
             real_in, out_spec, batches * n0 * n1, "forward", "packed_r2c")
    run_axis(n1, AxisLayout(w2 * n0, n1, vol, False),
             AxisLayout(w2 * n0, w2 * n0, vol, True),
             out_spec, buf_a, batches * w2 * n0, "forward")
    run_axis(n0, AxisLayout(n1 * w2, n0, vol, False),
             AxisLayout(n1 * w2, n1 * w2, vol, True),
             buf_a, out_spec, batches * n1 * w2, "forward")

    # Inverse C2R CyclicTwoBuffers: out_spec -> bufA(n1,w2,n0) -> bufB(w2,n0,n1) -> real_out(n0,n1,n2)
    buf_b = [0.0] * (2 * batches * vol)
    real_out = [0.0] * (batches * n0 * n1 * n2)
    run_axis(n0, AxisLayout(n1 * w2, n1 * w2, vol, True),
             AxisLayout(n1 * w2, n0, vol, False),
             out_spec, buf_a, batches * n1 * w2, "inverse")
    run_axis(n1, AxisLayout(w2 * n0, w2 * n0, vol, True),
             AxisLayout(w2 * n0, n1, vol, False),
             buf_a, buf_b, batches * w2 * n0, "inverse")
    run_axis(n2, AxisLayout(n0 * n1, n0 * n1, vol, True),
             AxisLayout(n0 * n1, n2, n0 * n1 * n2, False),
             buf_b, real_out, batches * n0 * n1, "inverse", "packed_c2r")

    scale = n0 * n1 * n2
    recovered = [v / scale for v in real_out]
    assert recovered == pytest.approx(real_in, abs=1e-11)


def test_prime_leaf_sizes_warps_for_populated_3d_grids_without_changing_1d():
    a100 = HardwareCapabilities(
        warp_size=32, multiprocessor_count=108,
        register_file_bytes_per_thread=256, max_shared_memory_bytes=98304,
        supports_tle_smem=True,
    )
    bw1000 = HardwareCapabilities(
        warp_size=64, multiprocessor_count=60,
        register_file_bytes_per_thread=128, max_shared_memory_bytes=65536,
        supports_tle_smem=True,
    )
    spec_3d_fp32 = TransformSpec("prime_leaf", 997, conv_length=2048, dtype="complex64", batch_hint=16 * 64)
    spec_3d_fp64 = TransformSpec("prime_leaf", 997, conv_length=2048, dtype="complex128", batch_hint=16 * 64)
    spec_1d_fp32 = TransformSpec("prime_leaf", 997, conv_length=2048, dtype="complex64", batch_hint=64)
    assert select_config(a100, spec_3d_fp32, mode="slice4").num_warps == 2
    assert select_config(a100, spec_3d_fp64, mode="slice4").num_warps == 4
    # Low-batch 1D grids stay on the latency-oriented warp count.
    assert select_config(a100, spec_1d_fp32, mode="slice4").num_warps == 8
    # 64-lane devices keep dif_register when the FP32 tile fits, and size coop_smem FP64 to 4 warps.
    assert select_config(bw1000, spec_3d_fp32, mode="slice4").algorithm == "dif_register"
    bw_fp64 = select_config(bw1000, spec_3d_fp64, mode="slice4")
    assert bw_fp64.algorithm == "coop_smem" and bw_fp64.num_warps == 4


@pytest.mark.parametrize(("order", "mode", "io"), [
    ((16, 8, 16), "table", "packed_u64"),
    ((16, 16, 8), "recurrence", "scalar"),
    ((16, 8), "table", "scalar"),
    ((8, 4, 4), "recurrence", "packed_u64"),
])
def test_stockham_register_permutation_on_padded_planes(order, mode, io):
    length, count, pack = math.prod(order), 3, 2
    caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256,
                                supports_packed_u64_io=True)
    plane = length * 5 + 1
    spec = TransformSpec("leaf_c2c", length, batch_hint=count,
                         input_axis=AxisLayout(count, length + 1, count * (length + 1)),
                         output_axis=AxisLayout(count, 5, plane, transposed=True))
    cfg = select_config(caps, spec, overrides={
        "algorithm": "stockham_reg", "exchange": "register_permute", "stage_radices": order,
        "twiddle_mode": mode, "io_mode": io, "batch_pack": pack, "num_warps": 8,
        "swizzle_smem": False, "wave_radix": 0, "reorder_output_in_wave": False,
    })
    kernel = generate_kernel(spec, cfg, caps)
    assert "tl.join" in kernel.source and "tl.split" in kernel.source
    assert "local_ptr" not in kernel.source
    signal = np.random.default_rng(8).normal(size=(count, length + 1, 2)).astype(np.float32)
    source = _SimPointer(signal.ravel().tolist())
    dest = _SimPointer([353.0] * (2 * plane))
    args = [source, dest]
    if kernel.requires_root_table:
        args.append(_SimPointer(_build_roots_flat(length, "forward")))
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, 1, 1), *args, count, 0, 0)
    got = np.asarray(dest.buf).reshape(-1, 2)[:-1].reshape(length, 5, 2)
    expected = np.fft.fft(signal[:, :length, 0] + 1j * signal[:, :length, 1]).T
    np.testing.assert_allclose(got[:, :count, 0] + 1j * got[:, :count, 1],
                               expected, rtol=6e-6, atol=8e-5)
    assert np.all(got[:, count:] == 353.0)
    assert dest.buf[-2:] == [353.0, 353.0]


@pytest.mark.parametrize("odd", [3, 5, 7])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("gather", [False, True])
def test_volume_butterflies_across_padded_banks_and_inner_spectra(odd, direction, gather):
    n, width = odd * 32, 11
    caps = HardwareCapabilities(warp_size=32, supports_tle_smem=False, supports_wave_gather=gather,
                                supports_packed_u64_io=True, register_file_bytes_per_thread=128)
    axis = AxisLayout(width, width, width * n, True)
    spec = TransformSpec("leaf_c2c", n, direction=direction, input_axis=axis, output_axis=axis,
                         batch_hint=width, volume_strips=True)
    cfg = select_config(caps, spec, mode="slice4")
    if gather:
        assert cfg.algorithm == "wave_dif" and cfg.wave_radix == odd
    else:
        assert cfg.algorithm == "stockham_reg" and cfg.stage_radices[-1] == odd
    assert cfg.leaf_pack > 1 and width % cfg.leaf_pack
    kernel = generate_kernel(spec, cfg, caps)
    signal = np.random.default_rng(7).normal(size=(n, width, 2)).astype(np.float32)
    source = _SimPointer(signal.ravel().tolist())
    dest = _SimPointer([353.0] * (signal.size + 2))
    roots = _SimPointer(_build_roots_flat(n, direction))
    grid = (math.ceil(width / cfg.leaf_pack), 1, 1)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, grid, source, dest, roots, width, 0, 0)
    result = np.asarray(dest.buf[:-2]).reshape(signal.shape)
    x = signal[..., 0] + 1j * signal[..., 1]
    expected = np.fft.fft(x, axis=0) if direction == "forward" else n * np.fft.ifft(x, axis=0)
    np.testing.assert_allclose(result[..., 0] + 1j * result[..., 1], expected, rtol=6e-6, atol=8e-5)
    assert dest.buf[-2:] == [353.0, 353.0]


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_volume_sector_exchange_uses_dtype_budget_for_odd_pitch(dtype):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, supports_smem_swizzle=True,
                                supports_grouped_volume_exchange=True,
                                supports_packed_u64_io=True, supports_wave_gather=True,
                                max_shared_memory_bytes=64 * 1024)
    n, bins = 2 * caps.warp_size, caps.warp_size + 1
    axis = AxisLayout(bins, bins, bins * n, True)
    spec = TransformSpec("leaf_c2c", n, batch_hint=n * bins, input_axis=axis, output_axis=axis,
                         dtype=dtype, volume_strips=True)
    cfg = select_config(caps, spec, mode="slice4")
    source = generate_kernel(spec, cfg, caps).source
    if dtype == "complex64":
        assert cfg.exchange == "register_permute" and cfg.packed_register_exchange
        assert cfg.batch_pack * n * spec.complex_bytes == caps.max_shared_memory_bytes // 2
        assert cfg.batch_pack == caps.warp_size // 2 and cfg.num_warps == 8
        assert "row < nbatch" in source
    else:
        assert cfg.exchange == "tle_smem" and cfg.smem_buffers == 1
        assert cfg.batch_pack * spec.complex_bytes == 64
        assert cfg.batch_pack * n * spec.complex_bytes <= caps.max_shared_memory_bytes // 4
    assert "tl.join" in source
    aligned = AxisLayout(n, n, n * n, True)
    wide = select_config(caps, replace(spec, input_axis=aligned, output_axis=aligned), mode="slice4")
    if dtype == "complex64":
        assert wide.exchange == "tle_smem" and wide.num_warps == 4
        assert wide.batch_pack * n * spec.complex_bytes == caps.max_shared_memory_bytes // 4
    else:
        assert wide.exchange == "register_permute" and wide.batch_pack * spec.complex_bytes == 64


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_compact_volume_columns_use_one_wave_across_pitched_batches(direction):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, supports_wave_gather=True,
                                supports_smem_swizzle=True, register_file_bytes_per_thread=128)
    n, bins, groups = caps.warp_size, 5, 3
    layout = AxisLayout(bins, bins, bins * n, True)
    spec = TransformSpec("leaf_c2c", n, direction, "complex128", input_axis=layout, output_axis=layout,
                         batch_hint=groups * bins, volume_strips=True, subwave_columns=True)
    x = np.random.default_rng(11).normal(size=(groups, n, bins, 2)).view(np.complex128)[..., 0]
    output = [-197.0] * (2 * x.size + 2)
    cfg = launch(spec, x.ravel().view(np.float64).tolist(), output, bins * groups, caps)
    assert cfg.algorithm == "wave_dif" and cfg.num_warps == 1
    assert cfg.batch_pack * n // cfg.wave_radix == caps.warp_size
    expected = np.fft.fft(x, axis=1) if direction == "forward" else np.fft.ifft(x, axis=1) * n
    np.testing.assert_allclose(np.asarray(output[:-2]).view(np.complex128), expected.ravel(), atol=2e-12)
    assert output[-2:] == [-197.0, -197.0]


@pytest.mark.parametrize("wave,gather,n", [(32, False, 48), (32, True, 48), (64, True, 64)])
@pytest.mark.parametrize("inverse", [False, True])
def test_volume_strips_cross_odd_compact_groups_and_partial_batches(wave, gather, n, inverse):
    bins, groups, batches = 5, 3, 3
    count = bins * groups * batches
    grouped = AxisLayout(bins * groups, bins, n * bins * groups, True, bins, n * bins)
    compact = AxisLayout(bins * groups, bins * groups, n * bins * groups, True)
    src, dst = (compact, grouped) if inverse else (grouped, compact)
    caps = HardwareCapabilities(warp_size=wave, supports_tle_smem=wave > 32, supports_wave_gather=gather,
                                supports_smem_swizzle=True, register_file_bytes_per_thread=128)
    spec = TransformSpec("leaf_c2c", n, dtype="complex128", direction="inverse" if inverse else "forward",
                         input_axis=src, output_axis=dst, batch_hint=count, volume_strips=True)
    data = np.random.default_rng(27).normal(size=(batches, groups, n, bins, 2))
    signal = data[..., 0] + 1j * data[..., 1]
    signal_in = signal.swapaxes(1, 2) if inverse else signal
    dest = [353.0] * (2 * n * count + 2)
    cfg = launch(spec, signal_in.copy().ravel().view(np.float64).tolist(), dest, count, caps)
    assert cfg.batch_pack > 1 and bins % cfg.batch_pack and count % cfg.batch_pack
    target = n * np.fft.ifft(signal, axis=2) if inverse else np.fft.fft(signal, axis=2).swapaxes(1, 2)
    np.testing.assert_allclose(np.asarray(dest[:-2]).view(np.complex128), target.ravel(), atol=1e-12)
    assert dest[-2:] == [353.0, 353.0]


@pytest.mark.parametrize("forward", [False, True])
@pytest.mark.parametrize("binary", [32, 64])
def test_volume_mixed_axis_pitched_real_endpoints(forward, binary):
    length, count = 3 * binary, 7
    width, pitch = length // 2 + 1, length + 4
    spectrum = AxisLayout(count, width, count * width)
    samples = AxisLayout(count, pitch, count * pitch)
    caps = HardwareCapabilities(warp_size=32, supports_wave_gather=False, supports_tle_smem=False,
                                register_file_bytes_per_thread=128)
    spec = TransformSpec("leaf_c2c", length if forward else length // 2,
                         direction="forward" if forward else "inverse", dtype="complex128",
                         input_axis=samples if forward else spectrum, output_axis=spectrum if forward else samples,
                         real_boundary="packed_r2c_direct" if forward else "packed_c2r",
                         batch_hint=count, volume_strips=True)
    x = np.random.default_rng(41).normal(size=(count, length))
    bins = np.fft.rfft(x)
    data = np.pad(x, ((0, 0), (0, pitch - length))).ravel() if forward else bins.ravel().view(np.float64)
    result = [-482.0] * (2 * count * width + 2 if forward else count * pitch)
    cfg = launch(spec, data.tolist(), result, count, caps)
    if forward or spec.length > 2 * caps.warp_size:
        assert cfg.algorithm == "stockham_reg"
    else:
        assert cfg.algorithm == "ct2d_register"
    if forward:
        np.testing.assert_allclose(np.asarray(result[:-2]).view(np.complex128), bins.ravel(), atol=1e-12)
        assert result[-2:] == [-482.0, -482.0]
    else:
        got = np.asarray(result).reshape(count, pitch)
        np.testing.assert_allclose(got[:, :length], x * length, atol=2e-12)
        assert np.all(got[:, length:] == -482.0)


@pytest.mark.parametrize("n,boundary", [(32, "packed_r2c"), (64, "packed_r2c"), (96, "packed_r2c_direct")])
def test_volume_folded_output_writes_dc_and_nyquist_once(n, boundary):
    count = 5
    width = n if boundary == "packed_r2c_direct" else 2 * n
    bins = width // 2 + 1
    src = AxisLayout(count, width, width * count)
    dst = AxisLayout(count, bins, bins * count)
    spec = TransformSpec("leaf_c2c", n, dtype="complex128", input_axis=src, output_axis=dst,
                         batch_hint=count, volume_strips=True, real_boundary=boundary)
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True)
    x = np.random.default_rng(49).normal(size=(count, width))
    out = [-362.0] * (count * 2 * bins + 2)
    cfg = launch(spec, x.ravel().tolist(), out, count, caps)
    assert cfg.algorithm == "wave_dif"
    np.testing.assert_allclose(np.asarray(out[:-2]).view(np.complex128).reshape(count, bins),
                               np.fft.rfft(x), atol=2e-12)
    assert out[-2:] == [-362.0, -362.0]


@pytest.mark.parametrize("lanes", [16, 32, 64])
def test_packed_volume_inverse_subwave(lanes):
    n, count = 2 * lanes, 9
    axis = AxisLayout(count, n + 1, count * (n + 1))
    pitch = 2 * n + 2
    spec = TransformSpec("leaf_c2c", n, direction="inverse", dtype="complex128", batch_hint=count,
                         real_boundary="packed_c2r", input_axis=axis, output_axis=AxisLayout(count, pitch, count * pitch),
                         volume_strips=True)
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True)
    x = np.random.default_rng(43).normal(size=(count, n * 2))
    data = np.fft.rfft(x).ravel().view(np.float64).tolist()
    result = [-413.0] * (count * pitch)
    cfg = launch(spec, data, result, count, caps)
    assert cfg.algorithm == "wave_dif"
    got = np.asarray(result).reshape(count, pitch)
    np.testing.assert_allclose(got[:, :2 * n], x * (2 * n), atol=2e-12)
    assert np.all(got[:, 2 * n:] == -413.0)


@pytest.mark.parametrize("slabs", [2, 4])
def test_flat_tensor_wave_gather_matches_fft(slabs):
    from flagfft_codegen.v2 import enumerate_configs

    shape = (16, 4, 8)
    outer, *inner = shape
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True)
    spec = TransformSpec("fused_tensor", math.prod(shape), n0=outer, n1=inner[0], n2=inner[1])
    cfg = next(cfg for cfg in enumerate_configs(caps, spec)
               if cfg.exchange == "wave_gather" and cfg.tile_size == slabs)
    kernel = generate_kernel(spec, cfg, caps)
    assert cfg.num_warps == 4 and kernel.blocks_per_transform == outer
    assert "tl.gather(real, partner, 0)" in kernel.source
    assert f"tl.static_range(0, 16, {slabs})" in kernel.source
    signal = np.random.default_rng(9).normal(size=(*shape, 2))
    src = _SimPointer(signal.ravel().tolist())
    dst = _SimPointer([float("nan")] * (2 * spec.length))
    phase = np.exp(-2j * np.pi * np.outer(np.arange(outer), np.arange(outer)) / outer)
    table = phase.ravel().view(np.float64).tolist() + _build_roots_flat(max(inner), "forward")
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (outer, 1, 1), src, dst,
                          _SimPointer(table), 1, spec.length, spec.length)
    expected = np.fft.fftn(signal[..., 0] + 1j * signal[..., 1])
    np.testing.assert_allclose(np.asarray(dst.buf).view(np.complex128).reshape(shape),
                               expected, rtol=2e-6, atol=3e-6)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_folded_outer_with_register_permutations(direction):
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, multiprocessor_count=96,
                                register_file_bytes_per_thread=256)
    shape = (8, 4, 4)
    spec = TransformSpec("fused_tensor", math.prod(shape), n0=shape[0], n1=shape[1], n2=shape[2],
                         dtype="complex128", batch_hint=2, direction=direction)
    cfg = select_config(caps, spec, mode="slice4")
    assert (cfg.exchange, cfg.io_mode, cfg.tile_size) == ("register_permute", "interleaved_pair", 1)
    kernel = generate_kernel(spec, cfg, caps)
    assert kernel.blocks_per_transform == shape[0]
    assert "tl.gather" not in kernel.source
    rng = np.random.default_rng(91)
    x = rng.normal(size=(2, *shape)) + 1j * rng.normal(size=(2, *shape))
    src = _SimPointer(x.ravel().view(np.float64).tolist(), "f64")
    dst = _SimPointer([np.nan] * (2 * x.size), "f64")
    sign = 1 if direction == "inverse" else -1
    r = np.arange(shape[0])
    phases = np.exp(sign * 2j * np.pi * np.outer(r, r) / shape[0])
    roots = phases.ravel().view(np.float64).tolist() + _build_roots_flat(max(shape[1:]), direction)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (2 * shape[0], 1, 1), src, dst,
                          _SimPointer(roots, "f64"), 2, spec.length, spec.length)
    expected = np.fft.fftn(x, axes=(1, 2, 3)) if direction == "forward" else (
        np.fft.ifftn(x, axes=(1, 2, 3), norm="forward")
    )
    np.testing.assert_allclose(np.asarray(dst.buf).view(np.complex128).reshape(x.shape),
                               expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("io", ["scalar", "interleaved_pair"])
def test_grouped_hermitian_load_preserves_padded_rows(io):
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, multiprocessor_count=96,
                                register_file_bytes_per_thread=256)
    groups, inner = 2, 16
    length = caps.warp_size // 2
    width, pitch = length + 1, 2 * length + 2
    rows = groups * inner
    spec = TransformSpec("leaf_c2c", length, dtype="complex128", direction="inverse",
                         real_boundary="packed_c2r", batch_hint=8 * caps.multiprocessor_count,
                         input_axis=AxisLayout(rows, inner, rows * width, True, inner, inner * width),
                         output_axis=AxisLayout(rows, pitch, rows * pitch))
    signal = np.random.default_rng(17).normal(size=(groups, inner, 2 * length))
    spectrum = np.fft.rfft(signal).transpose(0, 2, 1).copy()
    out = [-11.0] * (rows * pitch)
    cfg = launch(spec, spectrum.ravel().view(np.float64).tolist(), out, rows, caps, {"io_mode": io})
    assert cfg.leaf_pack == inner and cfg.exchange == "register_permute"
    assert cfg.num_warps == 2 and cfg.stage_radices == (4, 8)
    data = np.asarray(out).reshape(groups, inner, pitch)
    np.testing.assert_allclose(data[..., :2 * length], signal * (2 * length), atol=1e-12)
    assert np.all(data[..., 2 * length:] == -11.0)


def test_register_volume_store_uses_aligned_strips():
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, multiprocessor_count=96,
                                register_file_bytes_per_thread=256, max_shared_memory_bytes=65536)
    lines, length = caps.warp_size ** 2, 2 * caps.warp_size
    spec = TransformSpec("leaf_c2c", length, dtype="complex128", batch_hint=lines,
                         input_axis=AxisLayout(lines, length, lines * length),
                         output_axis=AxisLayout(lines, lines, lines * length, True))
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.algorithm == "stockham_reg" and cfg.batch_pack * spec.complex_bytes == 128
    assert cfg.batch_pack * length * spec.complex_bytes <= caps.max_shared_memory_bytes // 2
    assert cfg.exchange == "register_permute"
    assert not select_config(caps, replace(spec, batch_hint=1), mode="slice4").stage_radices


@pytest.mark.parametrize("partitions", [2, 4, 8, 16])
@pytest.mark.parametrize("direction,real_forward", [
    ("forward", False), ("inverse", False), ("forward", True),
])
@pytest.mark.parametrize("dtype,io_mode", [
    ("complex64", "scalar"), ("complex64", "packed_u64"),
    ("complex128", "scalar"), ("complex128", "interleaved_pair"),
])
def test_flat_tensor_folded_outer_matches_numpy(partitions, direction, real_forward, dtype, io_mode):
    from flagfft_codegen.v2 import enumerate_configs

    shape = (partitions, 4, 8)
    output_shape = (*shape[:-1], shape[-1] // 2 + 1) if real_forward else shape
    count = 2
    in_dist = math.prod(shape) + 2
    out_dist = math.prod(output_shape) + 2
    complex_dtype = np.dtype(dtype)
    real_dtype = np.empty(0, dtype=complex_dtype).real.dtype
    scalar = "f32" if dtype == "complex64" else "f64"
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True, supports_packed_u64_io=True)
    spec = TransformSpec("fused_tensor", math.prod(shape), n0=shape[0], n1=shape[1], n2=shape[2],
                         dtype=dtype, direction=direction, tensor_real_forward=real_forward)
    cfg = next(cfg for cfg in enumerate_configs(caps, spec)
               if cfg.exchange == "wave_gather" and cfg.tile_size == 1 and cfg.io_mode == io_mode)
    kernel = generate_kernel(spec, cfg, caps)
    assert kernel.blocks_per_transform == partitions
    assert kernel.source.count("row * in_dist") == 1

    rng = np.random.default_rng(43)
    signal = rng.normal(size=(count, *shape))
    if not real_forward:
        signal = signal + 1j * rng.normal(size=signal.shape)
    input_dtype = real_dtype if real_forward else complex_dtype
    src = np.full((count, in_dist), np.nan, dtype=input_dtype)
    src[:, :spec.length] = signal.reshape(count, -1)
    sentinel = -103.0
    dst = _SimPointer([sentinel] * (2 * count * out_dist), scalar)

    sign = 1 if direction == "inverse" else -1
    residues = np.arange(partitions)
    phases = np.exp(sign * 2j * np.pi * np.outer(residues, residues) / partitions)
    # Poison every slab entry whose twiddle the fold derives directly.
    phases[:, 0] = np.nan
    phases[:, partitions // 2:] = np.nan
    if partitions % 4 == 0:
        phases[:, partitions // 4] = np.nan
    roots = phases.ravel().view(np.float64).tolist() + _build_roots_flat(max(shape[1:]), direction)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (count * partitions, 1, 1),
                          _SimPointer(src.ravel().view(real_dtype).tolist(), scalar), dst,
                          _SimPointer(roots, scalar), count, in_dist, out_dist)
    actual = np.asarray(dst.buf, dtype=real_dtype).view(complex_dtype).reshape(count, out_dist)
    logical = src[:, :spec.length].reshape(count, *shape)
    if real_forward:
        expected = np.fft.rfftn(logical, axes=(1, 2, 3))
    elif direction == "inverse":
        expected = np.fft.ifftn(logical, axes=(1, 2, 3), norm="forward")
    else:
        expected = np.fft.fftn(logical, axes=(1, 2, 3))
    rtol, atol = (3e-6, 2e-5) if dtype == "complex64" else (1e-13, 1e-12)
    np.testing.assert_allclose(actual[:, :math.prod(output_shape)].reshape(count, *output_shape),
                               expected, rtol=rtol, atol=atol)
    assert np.all(actual[:, math.prod(output_shape):] == complex(sentinel, sentinel))


@pytest.mark.parametrize("pack", [4, 8])
@pytest.mark.parametrize("dtype,io_mode", [("complex128", "scalar"), ("complex64", "packed_u64")])
def test_wave_dif_coalesces_transposed_complex_store(pack, dtype, io_mode):
    n = 128
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True, supports_packed_u64_io=True)
    src_axis = AxisLayout(n, n, n * n)
    dst_axis = AxisLayout(n, n, n * n, transposed=True)
    spec = TransformSpec("leaf_c2c", n, dtype=dtype, batch_hint=pack,
                         input_axis=src_axis, output_axis=dst_axis)
    cfg = select_config(caps, spec, overrides={
        "algorithm": "wave_dif", "exchange": "wave_gather", "batch_pack": pack,
        "num_warps": pack, "wave_radix": 2, "reorder_output_in_wave": True,
        "twiddle_mode": "table", "io_mode": io_mode,
    })
    kernel = generate_kernel(spec, cfg, caps)
    if io_mode == "packed_u64":
        assert kernel.source.count("tl.trans(z)") == 1
        assert "tl.trans(tl.reshape(" not in kernel.source
    else:
        assert kernel.source.count("tl.trans(tl.reshape(") == 2
    complex_type, real_type, scalar_type, atol = (
        (np.complex64, np.float32, "f32", 4e-6) if dtype == "complex64"
        else (np.complex128, np.float64, "f64", 1e-12)
    )
    rows = np.asarray(_random_complex_batch(pack, n), dtype=complex_type)
    src = _SimPointer(rows.ravel().view(real_type).tolist(), scalar_type)
    dst = _SimPointer([0.0] * (2 * n * n), scalar_type)
    roots = _SimPointer(_build_roots_flat(n, "forward"), scalar_type)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1), src, dst, roots, pack, 0, 0)
    out = np.asarray(dst.buf, dtype=real_type).view(complex_type).reshape(n, n)
    np.testing.assert_allclose(out[:, :pack], np.fft.fft(rows).T, atol=atol)
    assert np.all(out[:, pack:] == 0)


@pytest.mark.parametrize("shape", [(17, 3, 21), (5, 1, 17)])
@pytest.mark.parametrize("traversal", ["destination", "diagonal", "source"])
@pytest.mark.parametrize("dtype,io", [("complex64", "packed_u64"), ("complex128", "interleaved_pair"),
                                      ("complex128", "scalar")])
def test_tiled_middle_slice_transpose(shape, traversal, dtype, io):
    a, b, c = shape
    vol = math.prod(shape)
    caps = HardwareCapabilities(supports_packed_u64_io=True)
    spec = TransformSpec("transpose3d", vol, n0=a, n1=b, n2=c, dtype=dtype,
                         perm="210", tiled_transpose=True)
    cfg = select_config(caps, spec, overrides={"tile_size": 16, "transpose_order": traversal, "io_mode": io})
    kernel = generate_kernel(spec, cfg, caps)
    scalar = "f32" if dtype == "complex64" else "f64"
    src = _SimPointer(list(map(float, range(4 * (vol + 2)))), scalar)
    dst = _SimPointer([-5.0] * (4 * (vol + 3)), scalar)
    _run_simulated_kernel(kernel.source, kernel.kernel_name,
                          (math.ceil(a / 16) * math.ceil(c / 16), 2 * b, 1),
                          src, dst, 2, vol + 2, vol + 3)
    data = np.asarray(src.buf).reshape(2, vol + 2, 2)
    actual = np.asarray(dst.buf).reshape(2, vol + 3, 2)
    np.testing.assert_array_equal(actual[:, :vol].reshape(2, c, b, a, 2),
                                  data[:, :vol].reshape(2, a, b, c, 2).transpose(0, 3, 2, 1, 4))
    assert np.all(actual[:, vol:] == -5)


def test_dense_vector_plane_pack_requires_compact_endpoints():
    caps = HardwareCapabilities(warp_size=1, max_shared_memory_bytes=192 * 1024,
                                supports_packed_u64_io=False, supports_fp64=False)
    lines, length = 4096, 64
    axis = AxisLayout(lines, length, lines * length)
    packed = TransformSpec("leaf_c2c", length, batch_hint=lines, input_axis=axis, output_axis=axis)
    cfg = select_config(caps, packed, mode="slice4")
    assert cfg.algorithm == "vector_radix4"
    assert 1 < cfg.leaf_pack <= 16
    padded = replace(packed, output_axis=replace(axis, plane_pitch=axis.plane_pitch + 32))
    assert select_config(caps, padded, mode="slice4").algorithm == "dif_register"


@pytest.mark.parametrize("shape", [(1, 37, 64), (17, 3, 35), (9, 16, 33)])
@pytest.mark.parametrize("perm", ["120", "201"])
def test_vector_cyclic_transpose_keeps_complete_complex_pairs(shape, perm):
    n0, n1, n2 = shape
    vol = math.prod(shape)
    caps = HardwareCapabilities(warp_size=1, max_shared_memory_bytes=192 * 1024,
                                supports_packed_u64_io=False, supports_fp64=False)
    spec = TransformSpec("transpose3d", vol, n0=n0, n1=n1, n2=n2, perm=perm, tiled_transpose=True)
    cfg = select_config(caps, spec)
    kernel = generate_kernel(spec, cfg, caps)
    rows, cols = (n0, n1 * n2) if perm == "120" else (n0 * n1, n2)
    batches = 2
    src = _SimPointer(list(map(float, range(2 * batches * (vol + 3)))), "f32")
    dst = _SimPointer([-7.0] * (2 * batches * (vol + 5)), "f32")
    tiles = math.ceil(rows / cfg.tile_size) * math.ceil(cols / cfg.tile_size)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (tiles, batches, 1),
                          src, dst, batches, vol + 3, vol + 5)
    values = np.asarray(src.buf).reshape(batches, vol + 3, 2)[:, :vol].reshape(batches, *shape, 2)
    expected = values.transpose(0, *(int(axis) + 1 for axis in perm), 4)
    actual = np.asarray(dst.buf).reshape(batches, vol + 5, 2)
    np.testing.assert_array_equal(actual[:, :vol], expected.reshape(batches, vol, 2))
    assert np.all(actual[:, vol:] == -7.0)


@pytest.mark.parametrize("n2", [6, 8])
@pytest.mark.parametrize("dtype", ["complex128", "complex64"])
@pytest.mark.parametrize("kind,middle_rotation", [
    ("complex", None), ("complex", "120"), ("complex", "210"),
    ("real_forward", None), ("real_forward", "120"), ("real_forward", "210"),
    ("real_inverse", None), ("real_inverse", "201"), ("real_inverse", "210"),
])
@pytest.mark.parametrize("alias", [False, True])
def test_plane_local_3d_matches_numpy(n2, dtype, kind, middle_rotation, alias):
    n0, n1, count = 4, 4, 2
    w2 = n2 if kind == "complex" else n2 // 2 + 1
    p01, p20, p12 = n0 * n1, w2 * n0, n1 * w2
    vol = n0 * p12
    complex_dtype = np.dtype(dtype)
    real_dtype = np.empty(0, dtype=complex_dtype).real.dtype
    scalar = "f32" if dtype == "complex64" else "f64"
    caps = HardwareCapabilities(supports_packed_u64_io=True, supports_tle_smem=True)
    rng = np.random.default_rng(73)
    signal = rng.normal(size=(count, n0, n1, n2)).astype(real_dtype)
    real_pitch = 2 * w2 if alias else n2
    real_axis = AxisLayout(p01, real_pitch, p01 * real_pitch)
    signal_data = np.pad(signal, ((0, 0), (0, 0), (0, 0), (0, real_pitch - n2))) if kind != "complex" else signal
    natural = AxisLayout(p12, p12, vol, True)
    outer = AxisLayout(p12, p01, vol, False, w2, n0)
    mid_transposed = AxisLayout(p20, n0, vol, True, n0, p01)
    buf_a = _SimPointer([0.0] * (2 * vol * count), scalar)

    def do_fft(n, input_axis, output_axis, src, dst, boundary="none"):
        direction = "inverse" if kind == "real_inverse" else "forward"
        rows = input_axis.lines * count
        spec = TransformSpec("leaf_c2c", n, direction=direction, dtype=dtype, real_boundary=boundary,
                             batch_hint=rows, input_axis=input_axis, output_axis=output_axis)
        cfg = select_config(caps, spec)
        k = generate_kernel(spec, cfg, caps)
        args = [src, dst]
        if k.requires_root_table:
            args.append(_SimPointer(_build_roots_flat(n * (2 if boundary != "none" else 1), direction), scalar))
        _run_simulated_kernel(k.source, k.kernel_name, (math.ceil(rows / k.batch_per_block), 1, 1),
                              *args, rows, 0, 0)

    if kind == "real_inverse":
        spectrum = np.fft.rfftn(signal, axes=(-3, -2, -1)).astype(complex_dtype)
        src = _SimPointer(spectrum.ravel().view(real_dtype).tolist(), scalar)
        dst = src if alias else _SimPointer([-3.0] * (count * p01 * real_pitch), scalar)
        buf_b = _SimPointer([0.0] * (2 * vol * count), scalar)
        if middle_rotation == "210":
            outer = AxisLayout(p12, n0, vol)
        do_fft(n0, natural, outer, src, buf_a)
        if middle_rotation:
            slices = w2 if middle_rotation == "210" else 1
            rows = n1 if middle_rotation == "210" else p12
            spec = TransformSpec("transpose3d", vol, n0=n1 if middle_rotation == "210" else w2,
                                 n1=w2 if middle_rotation == "210" else n1, n2=n0,
                                 dtype=dtype, perm=middle_rotation, tiled_transpose=True)
            cfg = select_config(caps, spec)
            kernel = generate_kernel(spec, cfg, caps)
            blocks = math.ceil(rows / cfg.tile_size) * math.ceil(n0 / cfg.tile_size)
            _run_simulated_kernel(kernel.source, kernel.kernel_name, (blocks, count * slices, 1),
                                  buf_a, buf_b, count, vol, vol)
            rows = AxisLayout(p20, n1, vol)
            do_fft(n1, rows, rows, buf_b, buf_b)
        else:
            do_fft(n1, mid_transposed, AxisLayout(p20, p12, vol, False, n0, n1), buf_a, buf_b)
        do_fft(n2 // 2, AxisLayout(p01, n1, vol, True, n1, p12), real_axis,
               buf_b, dst, "packed_c2r")
        actual = np.asarray(dst.buf).reshape(count, n0, n1, real_pitch)[..., :n2]
        expected = signal * (n0 * n1 * n2)
    else:
        is_real = kind == "real_forward"
        if not is_real:
            signal = (signal + 1j * rng.normal(size=signal.shape)).astype(complex_dtype)
            signal_data = signal.view(real_dtype)
        src = _SimPointer(signal_data.ravel().tolist(), scalar)
        dst = src if alias else _SimPointer([0.0] * (2 * vol * count), scalar)
        first = _SimPointer([0.0] * (2 * vol * count), scalar) if alias else dst
        inner = real_axis if is_real else AxisLayout(p01, n2, vol)
        do_fft(n2 // 2 if is_real else n2, inner, AxisLayout(p01, n1, vol, True, n1, p12),
               src, first, "packed_r2c" if is_real else "none")
        if middle_rotation:
            dense_rows = AxisLayout(p20, n1, vol)
            do_fft(n1, dense_rows, dense_rows, first, first)
            spec = TransformSpec("transpose3d", vol, n0=n0, n1=w2, n2=n1,
                                 dtype=dtype, perm=middle_rotation, tiled_transpose=True)
            cfg = select_config(caps, spec)
            kernel = generate_kernel(spec, cfg, caps)
            slices = w2 if middle_rotation == "210" else 1
            cols = n1 if middle_rotation == "210" else p12
            blocks = math.ceil(n0 / cfg.tile_size) * math.ceil(cols / cfg.tile_size)
            _run_simulated_kernel(kernel.source, kernel.kernel_name, (blocks, count * slices, 1),
                                  first, buf_a, count, vol, vol)
        else:
            do_fft(n1, AxisLayout(p20, p12, vol, False, n0, n1), mid_transposed, first, buf_a)
        if middle_rotation == "210":
            outer = AxisLayout(p12, n0, vol)
        do_fft(n0, outer, natural, buf_a, dst)
        actual = np.asarray(dst.buf, dtype=real_dtype).view(complex_dtype).reshape(count, n0, n1, w2)
        oracle = np.fft.rfftn if is_real else np.fft.fftn
        expected = oracle(signal, axes=(-3, -2, -1))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)


def test_grouped_leaf_rejects_crossing_pack_boundaries():
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True)
    spec = TransformSpec("leaf_c2c", 128, batch_hint=256,
                         input_axis=AxisLayout(66, 128, 8448, False, 33, 4224),
                         output_axis=AxisLayout(66, 66, 8448, True))
    assert select_config(caps, spec).leaf_pack == 1
    with pytest.raises(ValueError, match="axis group"):
        select_config(caps, spec, overrides={"batch_pack": 2})


def test_grouped_leaf_reorders_complete_batches_and_keeps_partial_rows():
    n, group, groups, count = 16, 4, 8, 41
    lines = group * groups
    vol = n * lines
    spec = TransformSpec("leaf_c2c", n, dtype="complex128", batch_hint=count,
                         input_axis=AxisLayout(lines, n * groups, vol, False, group, n),
                         output_axis=AxisLayout(lines, group, vol, True, group, n * group))
    values = np.asarray(_random_complex_batch(count, n))
    line, point = np.arange(count)[:, None], np.arange(n)
    base = line // lines * vol
    outer = line % lines // group
    inner = line % group
    src = np.full(2 * vol, 17 + 17j)
    dst = np.full_like(src, 29 + 29j)
    expected = dst.copy()
    src[base + inner * n * groups + outer * n + point] = values
    expected[base + outer * n * group + point * group + inner] = np.fft.fft(values, axis=1)
    source = src.view(np.float64).tolist()
    result = dst.view(np.float64).tolist()
    launch(spec, source, result, count, overrides={"algorithm": "dit_register", "exchange": "register_permute",
                                                 "batch_pack": 4, "twiddle_mode": "table"})
    np.testing.assert_allclose(np.asarray(result).view(np.complex128), expected, atol=1e-12)


@pytest.fixture(scope="module")
def cyclic_axes_program(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cyclic_axes")
    source, program = directory / "axes.cpp", directory / "axes"
    source.write_text("""
#include <cstdlib>
#include <iostream>
#include "v2/plane_layout.hpp"

using namespace flagfft::v2;
static_assert(can_shift_slices(4, 128, 16, 32));
static_assert(!can_shift_slices(3, 128, 16, 32));
static_assert(!can_shift_slices(4, 128, 16, 40));
static_assert(!can_shift_slices(4, 128, 16, 0));
static_assert(balanced_volume_chunk(4, 3) == 2);
static_assert(balanced_volume_chunk(7, 3) == 3);
static_assert(balanced_volume_chunk(4, 8) == 4);
static_assert(needs_single_volume_slot(4, 12, 50));
static_assert(needs_single_volume_slot(4, 13, 50));
static_assert(!needs_single_volume_slot(4, 5, 50));
static_assert(needs_single_volume_slot(1, 27, 50));

int main(int argc, char **args) {
  const int64_t n0 = 4, n1 = 8, n2 = std::atoi(args[1]), w2 = n2 / 2 + 1;
  const auto order = static_cast<PlaneLocalOrder>(std::atoi(args[2]));
  const bool rev = order == PlaneLocalOrder::MiddleFirst || order == PlaneLocalOrder::OuterFirst ||
      order == PlaneLocalOrder::CompactOuterFirst || order == PlaneLocalOrder::SlicesFirst;
  const bool alias = std::atoi(args[3]);
  const int64_t real_bytes = std::atoi(args[4]);
  const int64_t r = alias ? 2 * w2 : n2;
  const int64_t gap = std::atoi(args[5]);
  const VolumeSide real{r, n1 * r, n0 * n1 * r, n0 * n1 * r + gap, real_bytes};
  const VolumeSide complex{w2, n1 * w2, n0 * n1 * w2, n0 * n1 * w2 + gap, 2 * real_bytes};
  const VolumeLayout layout = rev ? VolumeLayout{complex, real} : VolumeLayout{real, complex};
  const auto axes = argc > 6 ? staggered_volume_axes(n0, n1, n2, std::atoi(args[6]))
                             : plane_local_cyclic_axes(layout, n0, n1, n2, w2, order, !rev && !alias);
  for (const auto &axis : axes) {
    std::cout << axis.length << ' ' << axis.lines;
    for (const auto &edge : {axis.endpoints.input, axis.endpoints.output}) {
      std::cout << ' ' << edge.lines << ' ' << edge.row_pitch << ' ' << edge.plane_pitch
                << ' ' << edge.transposed << ' ' << edge.inner_lines << ' ' << edge.group_pitch;
      if (argc > 6) std::cout << ' ' << edge.slice_shift;
    }
    std::cout << '\\n';
  }
}
""")
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(root / "src"),
                    str(source), "-o", str(program)], check=True)
    return program


@pytest.mark.parametrize("reverse,alias,batch,n2,dtype,offset,gap", [
    (0, False, 1, 64, "complex64", 0, 3),
    (0, True, 2, 64, "complex128", 1, 0),
    (0, False, 2, 256, "complex128", 0, 3),
    (1, False, 2, 64, "complex128", 1, 3),
    (1, False, 2, 64, "complex128", 0, 0),
    (1, True, 2, 64, "complex64", 0, 0),
    (2, False, 1, 64, "complex64", 0, 3),
    (2, True, 2, 256, "complex128", 1, 0),
    (3, False, 1, 64, "complex64", 0, 3),
    (3, True, 2, 256, "complex128", 1, 0),
    (4, False, 2, 64, "complex64", 0, 0),
    (4, True, 2, 64, "complex128", 1, 0),
    (5, False, 2, 64, "complex128", 0, 3),
    (5, True, 2, 64, "complex64", 1, 0),
    (6, False, 2, 64, "complex64", 0, 0),
    (6, True, 2, 64, "complex64", 1, 0),
])
def test_plane_local_cyclic_3d(cyclic_axes_program, reverse, alias, batch, n2, dtype, offset, gap):
    scalar_dtype = np.float64 if dtype == "complex128" else np.float32
    scalar_name = "f64" if dtype == "complex128" else "f32"
    itemsize = np.dtype(scalar_dtype).itemsize
    axes = subprocess.check_output([cyclic_axes_program, str(n2), str(reverse), str(int(alias)),
                                    str(itemsize), str(gap)], text=True)
    reverse = reverse in (1, 2, 3, 5)
    dims = (4, 8, n2)
    width = n2 // 2 + 1
    real = np.random.default_rng(24).normal(size=(batch, *dims)).astype(scalar_dtype)
    spectrum = np.fft.rfftn(real, axes=(1, 2, 3))
    spectrum = spectrum.astype(np.complex128 if dtype == "complex128" else np.complex64)
    expected = real * math.prod(dims) if reverse else spectrum.view(scalar_dtype)
    caps = HardwareCapabilities(warp_size=32, supports_packed_u64_io=True, supports_fp64=True)
    marker = 781.0
    volume = 4 * 8 * width
    real_row = 2 * width if alias else n2
    real_pitch = 32 * real_row + gap
    complex_pitch = 2 * (volume + gap)
    src_pitch, dst_pitch = (complex_pitch, real_pitch) if reverse else (real_pitch, complex_pitch)
    src = np.full((batch, max(real_pitch, complex_pitch) if alias else src_pitch), marker, dtype=scalar_dtype)
    if reverse:
        src[:, :2 * volume] = spectrum.view(scalar_dtype).reshape(batch, -1)
    else:
        src[:, :32 * real_row].reshape(batch, 32, real_row)[:, :, :n2] = real.reshape(batch, 32, n2)
    signal = _SimPointer([marker] * offset + src.ravel().tolist(), scalar_name)
    result = signal if alias else _SimPointer([marker] * (offset + batch * dst_pitch), scalar_name)
    scratch = [_SimPointer([marker] * (2 * volume * batch), scalar_name) for _ in range(2)]
    intermediate = result if not alias and not reverse else scratch[0]
    middle = scratch[0] if intermediate is result else scratch[1]

    for index, (row, inp, out) in enumerate(zip(axes.splitlines(), (signal, intermediate, middle),
                                                (intermediate, middle, result), strict=True)):
        length, lines, *args = map(int, row.split())
        src_axis, dst_axis = AxisLayout(*args[:6]), AxisLayout(*args[6:])
        boundary = "none"
        if not reverse and index == 0:
            boundary, length = "packed_r2c", length // 2
        if reverse and index == 2:
            boundary, length = "packed_c2r", length // 2
        count = batch * lines
        direction = "inverse" if reverse else "forward"
        spec = TransformSpec("leaf_c2c", length, dtype=dtype, direction=direction, batch_hint=count,
                             input_axis=src_axis, output_axis=dst_axis, real_boundary=boundary)
        overrides = {"io_mode": "scalar"} if offset else None
        cfg = select_config(caps, spec, mode="slice4", overrides=overrides)
        artifact = generate_kernel(spec, cfg, caps)
        params = [inp + offset if offset and (inp is signal or inp is result) else inp,
                  out + offset if offset and out is result else out]
        if artifact.requires_root_table:
            root_length = length if boundary == "none" else length * 2
            params.append(_SimPointer(_build_roots_flat(root_length, direction), scalar_name))
        _run_simulated_kernel(artifact.source, artifact.kernel_name, (math.ceil(count / artifact.batch_per_block), 1, 1),
                              *params, count, 0, 0)

    assert result.buf[:offset] == [marker] * offset
    rows = np.asarray(result.buf[offset:], dtype=scalar_dtype).reshape(batch, dst_pitch)
    assert np.all(rows[:, (32 * real_row if reverse else 2 * volume):] == marker)
    actual = rows[:, :32 * real_row].reshape(batch, 32, real_row)[:, :, :n2] if reverse else rows[:, :2 * volume]
    np.testing.assert_allclose(actual.reshape(expected.shape), expected,
                               rtol=4e-6 if itemsize == 4 else 2e-12, atol=3e-4 if itemsize == 4 else 2e-10)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_sector_columns_use_paired_banks_and_guard_scalar_preflight(dtype):
    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True)
    n, lines = 32 * caps.warp_size, 32 * caps.warp_size + 1
    axis = AxisLayout(lines, lines, n * lines, True)
    spec = TransformSpec("leaf_c2c", n, dtype=dtype, batch_hint=lines, input_axis=axis, output_axis=axis)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.batch_pack * spec.complex_bytes == 32
    assert math.prod(cfg.stage_radices) == n
    assert cfg.algorithm == ("stockham_reg" if dtype == "complex64" else "coop_smem")
    assert cfg.io_mode == ("packed_u64" if dtype == "complex64" else "interleaved_pair")
    for choice in (cfg, replace(cfg, io_mode="scalar")):
        artifact = generate_kernel(spec, choice, caps)
        assert "if nbatch == 0:" in artifact.source
        assert "_store_base" not in artifact.source
        if cfg.algorithm == "coop_smem":
            assert "_offset = dst[:, None]" in artifact.source


@pytest.mark.parametrize("dtype, io_mode", [("complex64", "packed_u64"), ("complex128", "interleaved_pair")])
def test_dense_volume_columns_use_preflight_shared_exchange(dtype, io_mode):
    caps = HardwareCapabilities(supports_wave_gather=False, supports_tle_smem=True)
    n = 8 * caps.warp_size
    axis = AxisLayout(n, n, n * n, True)
    spec = TransformSpec("leaf_c2c", n, dtype=dtype, batch_hint=n * n,
                         input_axis=axis, output_axis=axis,
                         dense_volume_axis=True, preflight_launch=True)

    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.exchange == ("register_permute" if dtype == "complex128" else "tle_smem")
    assert cfg.batch_pack * spec.complex_bytes == 64
    assert cfg.io_mode == io_mode
    assert math.prod(cfg.stage_radices) == n
    assert "if nbatch == 0:" in generate_kernel(spec, cfg, caps).source
    if dtype == "complex128":
        scalar = select_config(caps, spec, mode="slice4", overrides={"io_mode": "scalar"})
        assert scalar == replace(cfg, io_mode="scalar")
        assert generate_kernel(spec, scalar, caps).signature.split(",")[:2] == ["*fp64", "*fp64"]
    with pytest.raises(ValueError, match="shared-memory leaf"):
        select_config(replace(caps, supports_tle_smem=False), spec, mode="slice4")


@pytest.mark.parametrize("writing_compact", [False, True])
@pytest.mark.parametrize("groups", [3, 4])
def test_dense_volume_padded_axis_preserves_compact_bins(writing_compact, groups):
    n, width, pitch = 32, 5, 8
    if writing_compact:
        source = AxisLayout(groups * width, groups * pitch, n * groups * pitch, True, width, pitch)
        output = AxisLayout(groups * width, groups * width, n * groups * width, True)
    else:
        source = AxisLayout(groups * pitch, groups * width, n * groups * width, True, pitch, width, width)
        output = AxisLayout(groups * pitch, groups * pitch, n * groups * pitch, True)
    data = np.asarray(_random_complex_batch(n, source.row_pitch))
    expected_input = data if writing_compact else np.pad(
        data.reshape(n, groups, width), ((0, 0), (0, 0), (0, pitch - width)),
    ).reshape(n, groups * pitch)
    expected = np.fft.fft(expected_input, axis=0)
    if writing_compact:
        expected = expected.reshape(n, groups, pitch)[:, :, :width].reshape(n, groups * width)
    marker = 787.0
    result = [marker] * (2 * output.plane_pitch + 2)
    caps = HardwareCapabilities(supports_wave_gather=False, supports_tle_smem=True)
    spec = TransformSpec("leaf_c2c", n, dtype="complex128", batch_hint=source.lines,
                         input_axis=source, output_axis=output,
                         dense_volume_axis=True, preflight_launch=True)
    cfg = launch(spec, data.ravel().view(np.float64).tolist(), result, source.lines, caps)
    assert cfg.leaf_pack == 4
    np.testing.assert_allclose(np.asarray(result[:-2]).view(np.complex128).reshape(expected.shape),
                               expected, rtol=1e-12, atol=1e-12)
    assert result[-2:] == [marker, marker]


def test_sector_real_boundary_requires_register_and_exchange_capabilities():
    from flagfft_codegen.v2.config import supports_sector_stockham

    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True)
    spec = TransformSpec("leaf_c2c", 32 * caps.warp_size, dtype="complex128", real_boundary="packed_r2c")
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.io_mode == "interleaved_pair"
    assert cfg.real_boundary == "packed_r2c"
    assert cfg.stage_radices[-1] == 2
    paired = generate_kernel(spec, cfg, caps)
    scalar = generate_kernel(spec, replace(cfg, io_mode="scalar"), caps)
    assert paired.signature.split(",")[:2] == ["*fp64:16"] * 2
    assert scalar.signature.split(",")[:2] == ["*fp64"] * 2
    assert paired.requires_root_table and scalar.requires_root_table
    for fields in (dict(warp_size=64), dict(register_file_bytes_per_thread=128),
                   dict(supports_smem_swizzle=False), dict(supports_wave_gather=False),
                   dict(supports_fp64=False), dict(supports_packed_u64_io=False),
                   dict(supports_fast_trig=False), dict(supports_tle_smem=False)):
        assert not supports_sector_stockham(replace(caps, **fields))


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_sector_odd_real_keeps_wide_radix_off_hermitian_edge(direction):
    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True)
    n = 3 * 3 * 7
    forward = direction == "forward"
    spec = TransformSpec("leaf_c2c", n, dtype="complex128", direction=direction,
                         real_boundary="packed_r2c" if forward else "packed_c2r")
    real = np.random.default_rng(42).normal(size=2 * n)
    spectrum = np.fft.rfft(real).view(np.float64)
    data, expected = (real, spectrum) if forward else (spectrum, real * len(real))
    out = [0.0] * len(expected)
    cfg = launch(spec, data.tolist(), out, 1, caps)
    assert cfg.stage_radices[-1 if forward else 0] < max(cfg.stage_radices)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-11)


def test_pitched_prime_scalar_sibling_has_no_alignment_constraint():
    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True)
    n, lines = 509, 768
    spec = TransformSpec("prime_leaf", n, dtype="complex128", conv_length=1024, batch_hint=lines,
                         input_axis=AxisLayout(lines, n, n * lines),
                         output_axis=AxisLayout(lines, lines, n * lines, True))
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.io_mode == "interleaved_pair"
    paired = generate_kernel(spec, cfg, caps)
    scalar = generate_kernel(spec, replace(cfg, io_mode="scalar"), caps)
    assert paired.signature.split(",")[:2] == ["*fp64:16"] * 2
    assert ":16" not in scalar.signature


def test_dense_inverse_register_tiles_fit_default_search():
    from flagfft_codegen.v2 import enumerate_configs

    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=80, supports_packed_u64_io=True,
                                supports_wave_gather=True, supports_tle_smem=True)
    lines, n = 512, 32
    spec = TransformSpec("leaf_c2c", n, "inverse", batch_hint=lines, real_boundary="packed_c2r",
                         input_axis=AxisLayout(lines, n + 1, lines * (n + 1), False),
                         output_axis=AxisLayout(lines, 2 * n, lines * 2 * n, False))
    candidates = enumerate_configs(caps, spec, mode="slice4")
    assert len(candidates) == 8
    assert {(8, 1), (16, 2)} <= {
        (candidate.leaf_pack, candidate.num_warps)
        for candidate in candidates if candidate.algorithm == "ct2d_register"
    }


@pytest.mark.parametrize("warp_size", [32, 64])
def test_wide_pitched_fp64_leaf_uses_paired_io_by_default(warp_size):
    from flagfft_codegen.v2 import enumerate_configs

    caps = HardwareCapabilities(warp_size=warp_size, supports_tle_smem=True)
    n, lines = 256, 4096
    spec = TransformSpec("leaf_c2c", n, dtype="complex128", batch_hint=lines,
                         input_axis=AxisLayout(lines, lines, lines * n, True),
                         output_axis=AxisLayout(lines, n, lines * n))
    paired = select_config(caps, spec, mode="slice4")
    scalar = select_config(caps, spec, mode="slice4", overrides={"io_mode": "scalar"})
    assert paired.io_mode == "interleaved_pair"
    assert generate_kernel(spec, paired, caps).signature.split(",")[:2] == ["*fp64:16"] * 2
    assert generate_kernel(spec, scalar, caps).signature.split(",")[:2] == ["*fp64"] * 2
    candidates = enumerate_configs(caps, spec, mode="slice4")
    assert candidates[0] == paired
    assert scalar in enumerate_configs(caps, spec, mode="slice4", max_candidates=32)


@pytest.mark.parametrize("real", [False, True])
def test_pair_io_tensor_volume(real):
    from flagfft_codegen.v2 import enumerate_configs

    shape = (8, 4, 8)
    n0, n1, n2 = shape
    length = math.prod(shape)
    width = n2 // 2 + 1
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True, supports_fp64=True)
    spec = TransformSpec("fused_tensor", length, n0=n0, n1=n1, n2=n2, dtype="complex128",
                         tensor_real_forward=real)
    candidates = enumerate_configs(caps, spec)
    cfg = next(cfg for cfg in candidates if cfg.exchange == "wave_gather" and cfg.io_mode == "interleaved_pair")
    art = generate_kernel(spec, cfg, caps)
    assert "*fp64:16" in art.signature
    assert "tl.join" in art.source
    if not real:
        assert "tl.split" in art.source
    data = np.random.default_rng(30).normal(size=shape)
    if real:
        output = np.fft.rfftn(data)
    else:
        data = data + 1j * np.random.default_rng(31).normal(size=shape)
        output = np.fft.fftn(data)
    phase = np.exp(-2j * np.pi * np.outer(np.arange(n0), np.arange(n0)) / n0)
    table = phase.ravel().view(np.float64).tolist() + _build_roots_flat(max(n1, n2), "forward")
    size = n0 * n1 * width if real else length
    dst = _SimPointer([71.0] * (2 * size + 2), "f64")
    _run_simulated_kernel(art.source, art.kernel_name, (n0, 1, 1),
                          _SimPointer(data.ravel().view(np.float64).tolist(), "f64"), dst,
                          _SimPointer(table, "f64"), 1, length, size)
    np.testing.assert_allclose(np.asarray(dst.buf[:-2]).view(np.complex128).reshape(output.shape), output,
                               rtol=2e-12, atol=2e-12)
    assert dst.buf[-2:] == [71.0, 71.0]


@pytest.mark.parametrize("shape,factors", [(105, (7, 5, 3)), (210, (7, 5, 3, 2))])
@pytest.mark.parametrize("boundary", ["complex", "real_forward", "real_inverse"])
def test_staged_stockham_pitched_edges_match_numpy(shape, factors, boundary):
    caps = HardwareCapabilities(warp_size=1, max_threads_per_block=1)
    count, pitch = 3, 5
    inverse = boundary == "real_inverse"
    direction = "inverse" if inverse else "forward"
    real = boundary != "complex"
    in_width = shape // 2 + 1 if inverse else shape
    out_width = shape // 2 + 1 if boundary == "real_forward" else shape
    rng = np.random.default_rng(51)
    src = rng.normal(size=(count, in_width))
    if boundary != "real_forward":
        src = src + 1j * rng.normal(size=src.shape)
    if inverse:
        expected = np.fft.irfft(src, n=shape, axis=1) * shape
    elif real:
        expected = np.fft.rfft(src, axis=1)
    else:
        expected = np.fft.fft(src, axis=1)
    src_stride = 1 if boundary == "real_forward" else 2
    dst_stride = 1 if inverse else 2
    input_data = np.full((in_width, pitch, src_stride), 213.0)
    input_data[:, :count, 0] = src.real.T
    if src_stride == 2:
        input_data[:, :count, 1] = src.imag.T
    inp = _SimPointer(input_data.ravel().tolist(), "f64")
    original = inp.buf.copy()
    roots = _SimPointer(_build_roots_flat(shape, direction), "f64")
    span = 1
    for radix in factors:
        first, last = span == 1, span * radix == shape
        spec = TransformSpec(
            "stockham_stage", shape, dtype="complex128", direction=direction,
            stage_radix=radix, stage_span=span, stockham_real=real and (first or last),
            input_axis=AxisLayout(count, pitch, pitch * in_width, True) if first else None,
            output_axis=AxisLayout(count, pitch, pitch * out_width, True) if last else None,
        )
        cfg = select_config(caps, spec, mode="slice4")
        kernel = generate_kernel(spec, cfg, caps)
        dest = _SimPointer([191.0] * (out_width * pitch * dst_stride if last else 2 * shape * count), "f64")
        args = [inp, dest, roots] if kernel.requires_root_table else [inp, dest]
        _run_simulated_kernel(kernel.source, kernel.kernel_name,
                              (math.ceil(count * (shape // radix) / cfg.block_size), 1, 1),
                              *args, count, shape, shape)
        if first:
            assert inp.buf == original
        inp = dest
        span *= radix
    data = np.asarray(inp.buf).reshape(out_width, pitch, dst_stride)
    assert np.all(data[:, count:, :] == 191.0)
    got = data[:, :count, 0]
    if dst_stride == 2:
        got = got + 1j * data[:, :count, 1]
    np.testing.assert_allclose(got.T, expected, rtol=1e-11, atol=1e-11)


def test_dense_grouped_axis_uses_coalesced_register_tiles():
    caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256,
                                supports_tle_smem=True, supports_fast_trig=True)
    outer, middle, inner = 128, 2048, 64
    grouped = TransformSpec(
        "leaf_c2c", middle, batch_hint=4 * outer * inner,
        input_axis=AxisLayout(outer * inner, middle * inner, outer * middle * inner, False, inner, middle),
        output_axis=AxisLayout(outer * inner, inner, outer * middle * inner, True, inner, middle * inner),
    )
    cfg = select_config(caps, grouped, mode="slice4")
    assert cfg.algorithm == "dit_register"
    assert cfg.batch_pack == 4
    assert 2 * cfg.batch_pack * middle * grouped.complex_bytes <= (
        cfg.num_warps * caps.warp_size * caps.register_file_bytes_per_thread
    )


@pytest.mark.parametrize("a,b,pack", [(3, 2, 1), (5, 8, 1), (6, 16, 2), (8, 32, 4), (7, 64, 1)])
@pytest.mark.parametrize("transposed", [False, True])
def test_dif_half_plane_store_domain(monkeypatch, a, b, pack, transposed):
    """Check every generated store address before applying masks, including both edges."""
    lines, batches = 3, 2
    n = a * b
    width = n // 2 + 1
    pitch = (lines if transposed else width) + 1
    plane = pitch * (width if transposed else lines) + 3
    axis = AxisLayout(lines, pitch, plane, transposed)
    spec = TransformSpec("leaf_c2c", b, "forward", "complex128", n1=a, n2=b,
                         io_layout="fourstep_r2c_col", output_axis=axis)
    caps = HardwareCapabilities(supports_fp64=True)
    cfg = select_config(caps, spec, mode="slice4", overrides={
        "algorithm": "dif_register", "exchange": "register_permute",
        "io_mode": "scalar", "inner_pack": pack, "twiddle_mode": "recurrence",
    })
    artifact = generate_kernel(spec, cfg, caps)
    # Keep integer division a simulated Triton scalar for pitched batch indexing.
    scalar = v2_tests._SimScalar
    monkeypatch.setattr(scalar, "__floordiv__", lambda x, y: scalar(int(x) // int(y)))
    fake = v2_tests._make_fake_triton
    addresses = []

    def trace(pid):
        modules = fake(pid)
        tl = modules["triton.language"]
        store = tl.store

        def record(ptr, value, mask=None):
            addresses.extend(ptr.offsets.data)
            store(ptr, value, mask)

        tl.store = record
        return modules

    monkeypatch.setattr(v2_tests, "_make_fake_triton", trace)
    rng = np.random.default_rng(153)
    data = rng.normal(size=(lines * batches, a, b, 2))
    spectrum = np.fft.fft(data[..., 0] + 1j * data[..., 1], axis=-1)
    expected = np.full(2 * plane * batches, -871.0)
    domain = []
    for outer in range(lines * batches):
        batch, line = divmod(outer, lines)
        for k in range(width):
            pos = batch * plane + (k * pitch + line if transposed else line * pitch + k)
            q, row = divmod(k, a)
            z = spectrum[outer, row, q]
            expected[2 * pos:2 * pos + 2] = z.real, 0.0 if k in (0, width - 1) else z.imag
            domain.extend((2 * pos, 2 * pos + 1))
    dst = [-871.0] * len(expected)
    args = (_SimPointer(data.ravel().tolist(), "f64"), _SimPointer(dst, "f64"))
    grid = (a // pack, lines * batches, 1)
    _run_simulated_kernel(artifact.source, artifact.kernel_name, grid, *args, 0, n, 0)
    assert not addresses
    _run_simulated_kernel(artifact.source, artifact.kernel_name, grid, *args, a, n, 0)
    assert sorted(addresses) == sorted(domain)
    np.testing.assert_allclose(dst, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("padded", (False, True))
def test_fused_real_plane_respects_row_pitch(padded):
    rows, cols, batch = 8, 16, 3
    width = cols // 2 + 1
    pitch = 2 * width if padded else cols
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=True)
    spec = TransformSpec("fused_tensor", rows * cols, dtype="complex128", n1=rows, n2=cols,
                         tensor_real_forward=True, tensor_padded_real=padded)
    cfg = select_config(caps, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, caps)
    assert kernel.blocks_per_transform == 1
    signal = np.random.default_rng(126).normal(size=(batch, rows, cols))
    source = np.pad(signal, ((0, 0), (0, 0), (0, pitch - cols)), constant_values=353.0)
    src = _SimPointer(source.ravel().tolist(), "f64")
    dst = _SimPointer([float("nan")] * (2 * batch * rows * width), "f64")
    roots = _SimPointer(_build_roots_flat(cols, "forward"), "f64")
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (batch, 1, 1), src, dst, roots,
                          batch, rows * pitch, rows * width)
    actual = np.asarray(dst.buf).view(np.complex128).reshape(batch, rows, width)
    np.testing.assert_allclose(actual, np.fft.rfft2(signal, axes=(-2, -1)), atol=2e-11)


@pytest.mark.parametrize("dtype,boundary,factors,warps", [
    ("complex64", "packed_r2c", (8, 5, 4, 8), 8),
    ("complex64", "packed_c2r", (8, 4, 5, 8), 8),
    ("complex128", "none", (5, 8, 6, 8), 8),
    ("complex64", "none", (8, 8, 6, 4), 16),
])
def test_sector_resident_rows_limit_live_exchange(dtype, boundary, factors, warps):
    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True)
    spec = TransformSpec("leaf_c2c", math.prod(factors), dtype=dtype, real_boundary=boundary,
                         direction="inverse" if boundary == "packed_c2r" else "forward",
                         resident_stockham_pack=1, factors=factors, batch_hint=73)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.num_warps == warps
    assert cfg.stage_radices == factors
    assert cfg.smem_buffers == 1
    assert generate_kernel(spec, cfg, caps).batch_per_block == 1


def test_dense_wide_complex_banks_and_isolated_phase_budget():
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=48, supports_tle_smem=True,
                                register_file_bytes_per_thread=128, supports_wave_gather=True,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=65536)
    for factors in ((6, 6, 8, 5), (8, 8, 6, 5)):
        spec = TransformSpec("leaf_c2c", math.prod(factors), dtype="complex128", factors=factors,
                             batch_hint=75, resident_stockham_pack=1)
        cfg = select_config(caps, spec, mode="slice4")
        assert (cfg.algorithm, cfg.num_warps) == ("coop_smem", 4)
        assert cfg.stage_radices == factors
        assert generate_kernel(spec, cfg, caps).batch_per_block == 1
    single = TransformSpec("leaf_c2c", 1024, batch_hint=1)
    isolated = select_config(caps, single, mode="slice4")
    assert (isolated.algorithm, isolated.twiddle_mode) == ("stockham_reg", "table_recurrence")
    assert isolated.stage_radices == (4,) * 5
    assert select_config(caps, replace(single, batch_hint=96), mode="slice4").twiddle_mode == "recurrence"
    wave = replace(caps, supports_fast_trig=True, register_file_bytes_per_thread=256)
    tile = TransformSpec("leaf_c2c", 8 * wave.warp_size, batch_hint=wave.multiprocessor_count)
    cfg = select_config(wave, tile, mode="slice4")
    assert (cfg.algorithm, cfg.twiddle_mode) == ("stockham_reg", "fast_trig")
    assert generate_kernel(tile, cfg, wave).batch_per_block == 1


@pytest.mark.parametrize("length,other,batch,dtype", [
    (512, 1024, 1, "complex128"),
    (540, 800, 28, "complex128"),
    (1024, 1024, 15, "complex64"),
])
def test_cooperative_stage_order_uses_final_radices(length, other, batch, dtype):
    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True)
    row = TransformSpec("leaf_c2c", length, n1=length, n2=other, io_layout="fourstep_row",
                        batch_hint=batch * other, single_outer_batch=(batch == 1), dtype=dtype)
    cfg = select_config(caps, row, mode="slice4")
    assert cfg.reverse_fourstep_axis == "row"
    assert generate_kernel(row, cfg, caps).source
    if length == other:
        col = replace(row, io_layout="fourstep_col")
        cfg = select_config(caps, col, mode="slice4")
        assert cfg.reverse_fourstep_axis == "column"
        assert generate_kernel(col, cfg, caps).source


def test_dense_register_phases_share_a_seed_across_lines():
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=96, supports_tle_smem=False,
                                register_file_bytes_per_thread=256, supports_wave_gather=False,
                                supports_fast_trig=False, max_shared_memory_bytes=65536)
    row = TransformSpec("leaf_c2c", 512, n1=512, n2=1024, io_layout="fourstep_row",
                        batch_hint=1024 * 48, dtype="complex128")
    cfg = select_config(caps, row, mode="slice4")
    assert cfg.algorithm == "stockham_reg"
    assert cfg.fourstep_twiddle == "recurrence"
    assert generate_kernel(row, cfg, caps).source
    sparse = replace(row, batch_hint=1024, single_outer_batch=True)
    assert select_config(caps, sparse, mode="slice4").fourstep_twiddle == "table"


@pytest.mark.parametrize("length", [300, 360, 450])
@pytest.mark.parametrize("direction,edge", [("forward", "packed_r2c"), ("inverse", "packed_c2r")])
def test_sector_real_reflection_reserves_partner_vector(direction, edge, length):
    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True)
    spec = TransformSpec("leaf_c2c", length, real_boundary=edge, direction=direction)
    cfg = select_config(caps, spec, mode="slice4")
    if length == 450:
        # This factorization would need four full waves for a stage.
        assert not cfg.stage_radices
        return
    assert len(cfg.stage_radices) == 3
    assert max(cfg.stage_radices) * spec.complex_bytes * 2 <= caps.register_file_bytes_per_thread
    assert math.prod(cfg.stage_radices) == length
    assert generate_kernel(spec, cfg, caps).batch_per_block == 1

@pytest.mark.parametrize("factors", [(8, 8, 5, 8), (8, 9, 8, 4), (8, 8, 8, 6), (8, 8, 5, 12)])
def test_dense_binary_exterior_butterflies(factors):
    caps = HardwareCapabilities(register_file_bytes_per_thread=256, max_shared_memory_bytes=160 * 1024,
                                supports_fast_trig=True, supports_tle_smem=True, multiprocessor_count=72)
    n = math.prod(factors)
    spec = TransformSpec("leaf_c2c", n, resident_stockham_pack=1, factors=factors, batch_hint=73)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.stage_radices == (16, n // 256, 16)
    assert cfg.twiddle_mode == "fast_trig"
    assert cfg.num_warps * caps.warp_size == cfg.block_size == 256
    assert generate_kernel(spec, cfg, caps).batch_per_block == 1
    assert select_config(caps, replace(spec, batch_hint=1)).stage_radices == factors
    assert select_config(caps, replace(spec, cooperative_register_budget=128)).stage_radices == factors
    assert select_config(caps, replace(spec, real_boundary="packed_r2c")).stage_radices == factors


@pytest.mark.parametrize("layout", ["fourstep_row", "fourstep_col"])
def test_dense_binary_fourstep_threads_cover_the_live_butterflies(layout):
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=12, supports_tle_smem=True,
                                register_file_bytes_per_thread=256, supports_wave_gather=True,
                                supports_fast_trig=True, supports_packed_u64_io=True,
                                max_shared_memory_bytes=131072)
    spec = TransformSpec("leaf_c2c", 256, n1=256, n2=256, io_layout=layout,
                         batch_hint=256 * 40)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.algorithm == "stockham_reg"
    assert cfg.num_warps * caps.warp_size == cfg.block_size
    assert cfg.inner_pack == 16
    assert generate_kernel(spec, cfg, caps).source
    single = replace(spec, batch_hint=256)
    narrow = select_config(caps, single, mode="slice4")
    assert narrow.num_warps < cfg.num_warps


def test_wide_shared_exchange_limits_phase_traffic():
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=60, supports_tle_smem=True,
                                register_file_bytes_per_thread=128, supports_wave_gather=True,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=65536)
    large = TransformSpec("leaf_c2c", 1024, n1=1024, n2=512, io_layout="fourstep_row", batch_hint=512)
    cfg = select_config(caps, large, mode="slice4")
    assert cfg.fourstep_twiddle == "recurrence"
    assert not cfg.reuse_fourstep_table
    assert generate_kernel(large, cfg, caps).fourstep_twiddle_group_size
    small = replace(large, n2=128, batch_hint=128)
    assert select_config(caps, small, mode="slice4").fourstep_twiddle == "table"
    row = TransformSpec("leaf_c2c", 256, n1=256, n2=320, io_layout="fourstep_row",
                        dtype="complex128", batch_hint=320 * 28)
    col = replace(row, io_layout="fourstep_col", length=320, batch_hint=256 * 28)
    assert select_config(caps, row, mode="slice4").fourstep_twiddle == "recurrence"
    assert select_config(caps, col, mode="slice4").reverse_fourstep_axis == "column"


@pytest.mark.parametrize("axis,other", [(320, 256), (450, 450), (480, 450), (540, 800), (600, 675), (675, 600)])
@pytest.mark.parametrize("layout", ["fourstep_row", "fourstep_col"])
def test_mixed_stage_width_does_not_allocate_a_thread_for_each_padded_lane(axis, other, layout):
    caps = HardwareCapabilities(warp_size=32, multiprocessor_count=64, supports_tle_smem=True,
                                register_file_bytes_per_thread=128, supports_wave_gather=False,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=98304)
    n1, n2 = (axis, other) if layout == "fourstep_row" else (other, axis)
    spec = TransformSpec("leaf_c2c", axis, n1=n1, n2=n2, dtype="complex128",
                         io_layout=layout, batch_hint=other * 24)
    cfg = select_config(caps, spec, mode="slice4")
    assert len(cfg.stage_radices) == 3 and math.prod(cfg.stage_radices) == axis
    assert cfg.block_size <= 2 * cfg.num_warps * caps.warp_size
    assert cfg.inner_pack * axis * spec.complex_bytes <= caps.max_shared_memory_bytes
    assert not cfg.use_pfa and cfg.smem_buffers == 1
    assert generate_kernel(spec, cfg, caps).source


def test_sparse_indexed_exchange_bounds_total_gather_traffic():
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=104, supports_tle_smem=False,
                                register_file_bytes_per_thread=256, supports_wave_gather=False,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=65536)
    spec = TransformSpec("leaf_c2c", 12 * 9 * 8, "forward", factors=(12, 9, 8),
                         real_boundary="packed_r2c", dtype="complex128", batch_hint=1, resident_stockham_pack=1)
    assert select_config(caps, spec, mode="slice3").stage_radices == spec.factors
    assert select_config(caps, replace(spec, batch_hint=96), mode="slice3").stage_radices == (6, 6, 6, 4)


@pytest.mark.parametrize("length,initial,expected,boundary,waves", [
    (1440, (12, 12, 10), (8, 6, 6, 5), "none", 4),
    (720, (5, 12, 12), (6, 6, 5, 4), "packed_c2r", 2),
    (960, (12, 10, 8), (8, 6, 5, 4), "packed_r2c", 2),
])
def test_indexed_exchange_limits_live_butterflies(length, initial, expected, boundary, waves):
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=104, supports_tle_smem=False,
                                register_file_bytes_per_thread=256, supports_wave_gather=False,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=65536)
    direction = "inverse" if boundary == "packed_c2r" else "forward"
    spec = TransformSpec("leaf_c2c", length, direction, factors=initial, real_boundary=boundary,
                         dtype="complex128", batch_hint=96, resident_stockham_pack=1)
    cfg = select_config(caps, spec, mode="slice3")
    assert cfg.stage_radices == expected and cfg.num_warps == waves
    assert generate_kernel(spec, cfg, caps).source
    sparse = select_config(caps, replace(spec, batch_hint=1), mode="slice3")
    assert sparse.stage_radices == (initial if boundary == "none" else expected)
    if boundary != "none":
        assert sparse.num_warps == waves
        assert sparse.smem_buffers == cfg.smem_buffers


@pytest.mark.parametrize("other", [160, 200, 224])
def test_large_mixed_half_spectrum_uses_both_lane_banks(other):
    caps = HardwareCapabilities(warp_size=32, multiprocessor_count=64, supports_tle_smem=True,
                                register_file_bytes_per_thread=128, supports_wave_gather=False,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=98304)
    col = TransformSpec("leaf_c2c", 256, n1=other, n2=256, dtype="complex128", packed_fourstep_axis=True,
                        io_layout="fourstep_col", batch_hint=other * 14)
    cfg = select_config(caps, col, mode="slice4")
    assert cfg.stage_radices == (8, 4, 8)
    assert cfg.inner_pack <= 4 and cfg.num_warps <= 4
    assert not cfg.swizzle_smem and not cfg.reuse_fourstep_table
    assert generate_kernel(col, cfg, caps).kernel_name
    pure = replace(col, n1=256, batch_hint=256 * 14)
    assert select_config(caps, pure, mode="slice4").stage_radices != cfg.stage_radices


def test_imbalanced_packed_real_stages_keep_wide_lane_bank_interior():
    caps = HardwareCapabilities(warp_size=32, multiprocessor_count=64, supports_tle_smem=True,
                                register_file_bytes_per_thread=128, supports_wave_gather=False,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=98304)
    for layout in ("fourstep_row", "fourstep_col"):
        spec = TransformSpec("leaf_c2c", 450, n1=450, n2=450, io_layout=layout,
                             dtype="complex128", packed_fourstep_axis=True, batch_hint=450 * 15)
        cfg = select_config(caps, spec, mode="slice4")
        assert cfg.stage_radices == (10, 5, 9)
        assert generate_kernel(spec, cfg, caps).kernel_name
        plain = replace(spec, packed_fourstep_axis=False)
        assert select_config(caps, plain, mode="slice4").stage_radices == (10, 9, 5)


@pytest.mark.parametrize("outer,inner", [(200, 240), (192, 288), (375, 400)])
def test_dense_half_spectrum_mixed_rows_use_bounded_butterflies(outer, inner):
    caps = HardwareCapabilities(warp_size=32, multiprocessor_count=64, supports_tle_smem=True,
                                register_file_bytes_per_thread=128, supports_wave_gather=False,
                                supports_fast_trig=False, supports_packed_u64_io=True,
                                max_shared_memory_bytes=98304)
    for layout, m in (("fourstep_row", outer), ("fourstep_col", inner)):
        spec = TransformSpec("leaf_c2c", m, n1=outer, n2=inner, io_layout=layout,
                             dtype="complex128", packed_fourstep_axis=True, batch_hint=outer * inner // m * 15)
        cfg = select_config(caps, spec, mode="slice4")
        if m % 2:
            assert len(cfg.stage_radices) == 4
            assert max(cfg.stage_radices) <= 8
            assert cfg.block_size == cfg.num_warps * caps.warp_size
        else:
            assert len(cfg.stage_radices) == 3
        assert math.prod(cfg.stage_radices) == m
        assert cfg.block_size <= 2 * caps.warp_size * cfg.num_warps
        assert generate_kernel(spec, cfg, caps).kernel_name


def test_asymmetric_binary_and_balanced_mixed_exchange():
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=60, supports_tle_smem=True,
                                register_file_bytes_per_thread=256, supports_wave_gather=True,
                                supports_fast_trig=True, supports_packed_u64_io=True,
                                max_shared_memory_bytes=131072)
    binary = TransformSpec("leaf_c2c", 256, n1=256, n2=512, io_layout="fourstep_row",
                           batch_hint=512 * 48)
    cfg = select_config(caps, binary, mode="slice4")
    assert cfg.algorithm == "stockham_reg"
    assert cfg.num_warps * caps.warp_size < cfg.block_size
    for left, right in ((336, 432), (560, 640), (420, 525)):
        row = replace(binary, length=left, n1=left, n2=right, batch_hint=right * 48)
        col = replace(row, length=right, io_layout="fourstep_col", batch_hint=left * 48)
        rc = select_config(caps, row, mode="slice4")
        cc = select_config(caps, col, mode="slice4")
        assert rc.fourstep_twiddle == "recurrence"
        assert not rc.reuse_fourstep_table
        assert rc.reverse_fourstep_axis == cc.reverse_fourstep_axis == "none"
        assert generate_kernel(row, rc, caps).fourstep_twiddle_group_size
        assert generate_kernel(col, cc, caps).source
    narrow = replace(binary, length=324, n1=324, n2=320, batch_hint=320 * 48)
    assert select_config(caps, narrow, mode="slice4").fourstep_twiddle == "fast_trig"


@pytest.mark.parametrize("factors, dtype, boundary, digits", [
    ((10, 10, 6), "complex64", "none", (6, 5, 5, 4)),
    ((10, 10, 6), "complex64", "packed_r2c_direct", (6, 5, 5, 4)),
    ((12, 12, 10), "complex64", "packed_r2c", (8, 6, 5, 6)),
    ((10, 12, 12), "complex64", "packed_c2r", (8, 6, 6, 5)),
    ((4, 5, 6, 6), "complex128", "packed_c2r", (6, 6, 5, 4)),
])
def test_indexed_resident_butterfly_pairs(factors, dtype, boundary, digits):
    caps = HardwareCapabilities(warp_size=32, multiprocessor_count=60, supports_tle_smem=False,
                                supports_wave_gather=False, register_file_bytes_per_thread=128,
                                max_shared_memory_bytes=65536)
    spec = TransformSpec("leaf_c2c", math.prod(factors), dtype=dtype, real_boundary=boundary,
                         direction="inverse" if boundary == "packed_c2r" else "forward",
                         resident_stockham_pack=1, factors=factors, batch_hint=83)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.exchange == "indexed_smem" and cfg.stage_radices == digits
    assert cfg.block_size == 2 * caps.warp_size * cfg.num_warps
    assert generate_kernel(spec, cfg, caps).batch_per_block == 1
    assert select_config(caps, replace(spec, batch_hint=1), mode="slice4").stage_radices == factors


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("gap", [32, 64])
def test_staggered_slices_reuse_one_volume(cyclic_axes_program, direction, gap):
    batch, nz, ny, nx = 3, 4, 8, 16
    stride = ny * nx
    raw = subprocess.check_output([cyclic_axes_program, str(nx), "0", "0", "8", "0", str(gap)], text=True)
    rng = np.random.default_rng(405)
    src = rng.normal(size=(batch, nz, ny, nx, 2)).view(np.complex128)[..., 0]
    original = src.ravel().view(np.float64).tolist()
    workspace = [431.] * (2 * batch * nz * stride)
    result = [991.] * len(original)
    for row, a, b in zip(raw.splitlines(), (original, workspace, workspace), (workspace, workspace, result),
                         strict=True):
        n, lines, *args = map(int, row.split())
        spec = TransformSpec("leaf_c2c", n, direction=direction, dtype="complex128",
                             volume_strips=True, input_axis=AxisLayout(*args[:6], slice_shift=args[6]),
                             output_axis=AxisLayout(*args[7:13], slice_shift=args[13]))
        launch(spec, a, b, batch * lines)
    expected = (np.fft.fftn(src, axes=(1, 2, 3)) if direction == "forward" else
                nz * ny * nx * np.fft.ifftn(src, axes=(1, 2, 3)))
    np.testing.assert_allclose(np.array(result).view(np.complex128).reshape(src.shape), expected, atol=1e-11)


def test_slice_shift_preserves_kernel_identity_and_row_boundaries():
    axis = AxisLayout(128, 128, 512, True, slice_shift=32)
    plain = AxisLayout(128, 128, 512, True)
    assert axis.entry_key(include_valid_lines=True) != plain.entry_key(include_valid_lines=True)
    with pytest.raises(ValueError, match="cycle"):
        AxisLayout(128, 128, 384, True, slice_shift=32)
    with pytest.raises(ValueError, match="shifted rows"):
        AxisLayout(8, 16, 128, False, slice_shift=24)
