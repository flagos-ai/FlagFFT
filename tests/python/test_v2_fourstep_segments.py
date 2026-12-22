# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Execute generated FourStep kernels with CPU buffers and NumPy references."""

import math

import numpy as np
import pytest

from flagfft_codegen.v2.capabilities import HardwareCapabilities
from flagfft_codegen.v2.config import AxisLayout, FOURSTEP_COLUMN_SEGMENTS, TransformSpec, select_config
from flagfft_codegen.v2.generator import generate_kernel
from test_v2_unified_generator import _SimPointer, _run_simulated_kernel


CAPS = HardwareCapabilities(
    warp_size=64, register_file_bytes_per_thread=256, multiprocessor_count=8,
    supports_wave_gather=False,
)
GUARD = 719


def _launch(spec, src, dst, count, batch, in_dist, out_dist):
    cfg = select_config(CAPS, spec)
    artifact = generate_kernel(spec, cfg, CAPS)
    scalar, elem = (np.float64, "f64") if spec.dtype == "complex128" else (np.float32, "f32")
    args = [_SimPointer(src, elem), _SimPointer(dst, elem)]
    sign = -1 if spec.direction == "forward" else 1
    if artifact.requires_root_table:
        n = spec.n2 if spec.io_layout in FOURSTEP_COLUMN_SEGMENTS else spec.length
        phase = sign * math.tau * np.arange(n) / n
        args.append(_SimPointer(np.stack((np.cos(phase), np.sin(phase)), axis=-1).astype(scalar).ravel(), elem))
    if "twiddle_ptr" in artifact.arg_names:
        n1, n2 = spec.n1, spec.n2
        phase = sign * math.tau * np.arange(n1)[:, None] * np.arange(n2) / (n1 * n2)
        args.append(_SimPointer(np.stack((np.cos(phase), np.sin(phase)), axis=-1).astype(scalar).ravel(), elem))
    grid = (math.ceil(count / artifact.batch_per_block), batch, 1)
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (1, 1, 1), *args, 0, in_dist, out_dist)
    _run_simulated_kernel(artifact.source, artifact.kernel_name, grid, *args, count, in_dist, out_dist)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_segmented_column_with_padded_batches_and_alias(direction, dtype):
    n1, p, q = 15, 7, 50
    n2 = p * q
    n = n1 * n2
    distance = n + 3
    scalar = np.float64 if dtype == "complex128" else np.float32
    complex_type = np.complex128 if dtype == "complex128" else np.complex64
    rng = np.random.default_rng(41)
    batch = 2
    src = np.full((batch, distance), GUARD, dtype=complex_type)
    src[:, :n] = rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))
    values = src.copy()
    scratch = np.full(batch * 2 * n + 2, GUARD, dtype=scalar)
    intermediate = scratch.copy()
    for length, layout, count, inp, out, in_dist, out_dist in (
        (n1, "fourstep_row", n2, src.view(scalar).ravel(), scratch, distance, n),
        (p, "fourstep_col_prepare", n1 * q, scratch, intermediate, n, n),
        (q, "fourstep_col_finish", n1 * p, intermediate, src.view(scalar).ravel(), n, distance),
    ):
        spec = TransformSpec(
            "leaf_c2c", length, direction, dtype, n1=n1, n2=n2, io_layout=layout,
            coalesced_fourstep=True, segmented_fourstep_row=layout == "fourstep_row",
            batch_hint=batch * count, preflight_launch=True,
        )
        _launch(spec, inp, out, count, batch, in_dist, out_dist)
    reference = np.fft.fft(values[:, :n]) if direction == "forward" else np.fft.ifft(values[:, :n]) * n
    rtol, atol = (3e-13, 2e-11) if dtype == "complex128" else (2e-5, 8e-5)
    np.testing.assert_allclose(src[:, :n], reference, rtol=rtol, atol=atol)
    assert np.all(src[:, n:] == GUARD)
    assert np.all(scratch[-2:] == GUARD) and np.all(intermediate[-2:] == GUARD)


@pytest.mark.parametrize("forward", [True, False])
def test_coalesced_real_fourstep_edges(forward):
    n1, n2 = 33, 35
    n = n1 * n2
    half = n // 2 + 1
    direction = "forward" if forward else "inverse"
    rng = np.random.default_rng(39)
    batch = 2
    values = rng.normal(size=(batch, n))
    spectrum = np.fft.rfft(values)
    # Use one in-place buffer with the logical real and complex distances.
    data = np.full((batch, 2 * (half + 3)), GUARD, dtype=np.float64)
    if forward:
        data[:, :n] = values
    else:
        data.view(np.complex128)[:, :half] = spectrum
    out = data.ravel()
    in_dist, out_dist = (data.shape[1], half + 3) if forward else (half + 3, data.shape[1])
    folded = not forward
    row_count = n2 // 2 + 1 if folded else n2
    scratch_size = n1 * row_count
    scratch = np.full(batch * 2 * scratch_size + 2, GUARD, dtype=np.float64)
    row = "fourstep_real_row" if forward else "fourstep_hermitian_row"
    col = "fourstep_r2c_col" if forward else "fourstep_c2r_col"
    for length, layout, count, inp, dst, ip, op in (
        (n1, row, row_count, out, scratch, in_dist, scratch_size),
        (n2, col, n1, scratch, out, scratch_size, out_dist),
    ):
        spec = TransformSpec(
            "leaf_c2c", length, direction, "complex128", n1=n1, n2=n2, io_layout=layout,
            coalesced_fourstep=True, fold_hermitian_rows=folded, preflight_launch=True,
            aligned_complex_edge=forward and layout == col, batch_hint=batch * count,
        )
        _launch(spec, inp, dst, count, batch, ip, op)
    if forward:
        np.testing.assert_allclose(data.view(np.complex128)[:, :half], spectrum, rtol=3e-13, atol=2e-12)
    else:
        np.testing.assert_allclose(data[:, :n], n * values, rtol=3e-13, atol=2e-10)
    assert np.all(data[:, 2 * half:] == GUARD)
    assert np.all(scratch[-2:] == GUARD)


@pytest.mark.parametrize("batch_hint, pack", [(256, 4), (1024, 8)])
def test_coalesced_fp64_fourstep_pitched_axis(batch_hint, pack):
    n1, n2 = 11 * 19, 13 * 17
    n = n1 * n2
    lines, pitch = 2, 3
    values = np.random.default_rng(82).normal(size=(lines, n)).astype(np.complex128)
    src = np.full((n, pitch), GUARD, dtype=np.complex128)
    src[:, :lines] = values.T
    dst = np.full((lines, n + 2), GUARD, dtype=np.complex128)
    scratch = np.full((lines, n), GUARD, dtype=np.complex128)
    common = dict(n1=n1, n2=n2, coalesced_fourstep=True, batch_hint=batch_hint, preflight_launch=True)
    row = TransformSpec("leaf_c2c", n1, "inverse", "complex128", io_layout="fourstep_row",
                        input_axis=AxisLayout(lines, pitch, n * pitch, True), **common)
    col = TransformSpec("leaf_c2c", n2, "inverse", "complex128", io_layout="fourstep_col",
                        output_axis=AxisLayout(lines, n + 2, lines * (n + 2)), **common)
    assert select_config(CAPS, row).inner_pack == pack
    _launch(row, src.ravel().view(np.float64), scratch.ravel().view(np.float64), n2, lines, 0, n)
    _launch(col, scratch.ravel().view(np.float64), dst.ravel().view(np.float64), n1, lines, n, 0)
    np.testing.assert_allclose(dst[:, :n], np.fft.ifft(values) * n, rtol=3e-13, atol=2e-10)
    assert np.all(dst[:, n:] == GUARD)
