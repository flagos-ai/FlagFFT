"""Host numerics for the real boundary and direct DFT routes."""
import math

import numpy as np
import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
from flagfft_codegen.v2.config import AxisLayout
from test_v2_unified_generator import _run_simulated_kernel, _SimPointer


def launch(spec, caps, pointer_args, count, in_dist=0, out_dist=0, *, axis=False):
    cfg = select_config(caps, spec, mode="slice4")
    artifact = generate_kernel(spec, cfg, caps)
    extent = spec.length // 2 + 1 if spec.kind == "r2c_half_pack" else spec.length
    grid = (math.ceil(count / cfg.block_size), 1, 1) if axis else (
        math.ceil(extent / cfg.block_size), count, 1)
    _run_simulated_kernel(artifact.source, artifact.kernel_name, grid,
                          *pointer_args, count, in_dist, out_dist)


@pytest.mark.parametrize("length", [1, 16, 81, 243, 361])
@pytest.mark.parametrize("in_place", [False, True])
def test_full_real_boundaries_preserve_padded_distances(length, in_place):
    caps = (HardwareCapabilities(warp_size=1, supports_fp64=False, supports_packed_u64_io=False)
            if length == 16 else HardwareCapabilities())
    dtype = "complex64" if length == 16 else "complex128"
    half = length // 2 + 1
    batch = 3
    out_dist = half + 3
    in_dist = 2 * out_dist if in_place else length + 3
    signal = np.random.default_rng(12).normal(size=(batch, length))
    expected = np.fft.rfft(signal)
    source = np.full((batch, in_dist), 173.)
    source[:, :length] = signal
    src = _SimPointer(source.ravel().tolist(), "f64")
    work = _SimPointer([0.] * (2 * batch * length), "f64")
    dst = src if in_place else _SimPointer([173.] * (2 * batch * out_dist), "f64")
    launch(TransformSpec("real_to_complex", length, dtype=dtype), caps, (src, work),
           batch, in_dist, length)
    np.testing.assert_allclose(np.asarray(work.buf).view(np.complex128).reshape(batch, length), signal)
    work.buf[:] = np.fft.fft(signal).ravel().view(np.float64).tolist()
    launch(TransformSpec("r2c_half_pack", length, dtype=dtype), caps, (work, dst),
           batch, length, out_dist)
    compact = np.asarray(dst.buf).view(np.complex128).reshape(batch, out_dist)
    np.testing.assert_allclose(compact[:, :half], expected, atol=1e-10)
    assert (compact[:, half:] == 173 + 173j).all()
    launch(TransformSpec("c2r_hermitian_expand", length, "inverse", dtype), caps, (dst, work),
           batch, out_dist, length)
    spectrum = np.asarray(work.buf).view(np.complex128).reshape(batch, length)
    np.testing.assert_allclose(spectrum, np.fft.fft(signal), atol=1e-10)
    work.buf[:] = (np.fft.ifft(spectrum) * length).ravel().view(np.float64).tolist()
    launch(TransformSpec("complex_to_real", length, "inverse", dtype), caps, (work, src),
           batch, length, in_dist)
    actual = np.asarray(src.buf).reshape(batch, in_dist)
    np.testing.assert_allclose(actual[:, :length], signal * length, atol=1e-10)
    np.testing.assert_array_equal(actual[:, length:], (compact.view(np.float64) if in_place else source)[:, length:])


def test_singleton_real_axis_casts_use_both_physical_pitches():
    caps = HardwareCapabilities()
    sides = (AxisLayout(3, 4, 17), AxisLayout(3, 3, 11, transposed=True))
    values = np.arange(6).reshape(2, 3) + 1.
    real = np.full((2, 17), 173.)
    real[:, :12:4] = values
    src = _SimPointer(real.ravel().tolist(), "f64")
    spectrum = _SimPointer([173.] * 44, "f64")
    common = dict(length=1, dtype="complex128", batch_hint=6)
    launch(TransformSpec("real_to_complex", input_axis=sides[0], output_axis=sides[1], **common),
           caps, (src, spectrum), 6, axis=True)
    expected = np.full((2, 11), 173 + 173j)
    expected[:, :3] = values
    np.testing.assert_array_equal(np.asarray(spectrum.buf).view(np.complex128).reshape(2, 11), expected)
    dst = _SimPointer([173.] * 34, "f64")
    launch(TransformSpec("complex_to_real", direction="inverse", input_axis=sides[1],
                         output_axis=sides[0], **common), caps, (spectrum, dst), 6, axis=True)
    np.testing.assert_array_equal(np.asarray(dst.buf).reshape(2, 17), real)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("io", ["complex", "real_forward", "real_inverse"])
def test_wide_simt_direct_dft_without_wave_gather(dtype, io):
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, supports_packed_u64_io=False)
    n, width = 23, 32
    direction = "inverse" if io == "real_inverse" else "forward"
    signal = np.random.default_rng(18).normal(size=n)
    if io == "real_forward":
        src, expected = signal, np.fft.rfft(signal)
    elif io == "real_inverse":
        src, expected = np.fft.rfft(signal).view(np.float64), n * signal
    else:
        data = signal + 1j * signal[::-1]
        src, expected = data.view(np.float64), np.fft.fft(data)
    spec = TransformSpec("prime_direct", n, direction, dtype, prime_io=io)
    cfg = select_config(caps, spec, mode="slice3")
    artifact = generate_kernel(spec, cfg, caps)
    assert cfg.algorithm == "dense_direct"
    assert "tl.gather" not in artifact.source
    roots = np.zeros((2, width, width))
    phase = (np.arange(n)[:, None] * np.arange(n)) % n
    coeff = np.exp((1 if direction == "inverse" else -1) * 2j * np.pi * phase / n)
    roots[0, :n, :n], roots[1, :n, :n] = coeff.real, coeff.imag
    size = expected.size * (2 if np.iscomplexobj(expected) else 1)
    out = _SimPointer([173.] * size, "f64")
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (1, 1, 1),
                          _SimPointer(src.tolist(), "f64"), out,
                          _SimPointer(roots.ravel().tolist(), "f64"), 1, src.size, size, 1)
    actual = np.asarray(out.buf)
    if np.iscomplexobj(expected):
        actual = actual.view(np.complex128)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
