"""Host numerics for the real boundary and direct DFT routes."""
from dataclasses import replace
import math

import numpy as np
import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
from flagfft_codegen.v2.config import AxisLayout
from test_v2_unified_generator import _run_simulated_kernel, _SimPointer


def test_direct_real_leaf_uses_one_wave_only_when_its_register_tile_fits():
    caps = HardwareCapabilities(
        warp_size=64, supports_wave_gather=False, register_file_bytes_per_thread=256,
    )
    spec = TransformSpec("leaf_c2c", 16 * caps.warp_size, batch_hint=64,
                         real_boundary="packed_r2c_direct")
    cfg = select_config(caps, spec)
    assert (cfg.algorithm, cfg.batch_pack, cfg.num_warps) == ("dif_register", 1, 1)
    assert select_config(caps, replace(spec, dtype="complex128")).num_warps == 2
    assert select_config(caps, replace(spec, real_boundary="packed_r2c")).num_warps == 2
    assert select_config(replace(caps, register_file_bytes_per_thread=128), spec).num_warps == 2


def test_direct_real_leaf_uses_register_stockham_with_bounded_live_state():
    caps = HardwareCapabilities(warp_size=32, supports_wave_gather=False)
    spec = TransformSpec("leaf_c2c", 32 * caps.warp_size, batch_hint=64,
                         real_boundary="packed_r2c_direct")
    cfg = select_config(caps, spec)
    assert (cfg.algorithm, cfg.batch_pack, cfg.num_warps) == ("stockham_reg", 1, 4)
    assert tuple(sorted(cfg.stage_radices)) == cfg.stage_radices
    assert math.prod(cfg.stage_radices) == spec.length
    assert select_config(caps, replace(spec, length=2 * spec.length)).algorithm == "dif_register"
    assert select_config(caps, replace(spec, real_boundary="packed_r2c")).algorithm == "dif_register"
    assert select_config(replace(caps, max_threads_per_block=64), spec).algorithm == "dif_register"


def test_sparse_real_register_exchange_preserves_populated_cooperative_tiles():
    caps = HardwareCapabilities(
        warp_size=32, supports_wave_gather=False, supports_tle_smem=True,
    )
    spec = TransformSpec("leaf_c2c", 16 * caps.warp_size, dtype="complex128",
                         real_boundary="packed_r2c")
    cfg = select_config(caps, spec)
    assert (cfg.algorithm, cfg.twiddle_mode, cfg.num_warps) == (
        "dif_register", "table_recurrence", 4,
    )
    assert select_config(caps, replace(spec, batch_hint=64)).algorithm == "coop_smem"
    assert select_config(caps, replace(spec, length=2 * spec.length)).algorithm == "coop_smem"


def test_populated_real_leaf_pairs_bins_within_one_wave():
    caps = HardwareCapabilities(
        warp_size=64, supports_wave_gather=True, supports_tle_smem=True,
        register_file_bytes_per_thread=256, multiprocessor_count=16,
    )
    spec = TransformSpec("leaf_c2c", 16 * caps.warp_size, batch_hint=64,
                         real_boundary="packed_r2c")
    cfg = select_config(caps, spec)
    assert (cfg.algorithm, cfg.real_pair_exchange, cfg.batch_pack, cfg.num_warps) == (
        "coop_smem", "wave", 1, 2,
    )
    assert select_config(caps, replace(spec, batch_hint=1)).real_pair_exchange == "smem"
    assert select_config(caps, replace(spec, batch_hint=128)).batch_pack == 1
    assert select_config(replace(caps, register_file_bytes_per_thread=128),
                         spec).real_pair_exchange == "smem"
    assert select_config(replace(caps, max_shared_memory_bytes=4096),
                         spec).real_pair_exchange == "smem"
    inverse = replace(spec, direction="inverse", real_boundary="packed_c2r", batch_hint=1)
    cfg = select_config(caps, inverse)
    assert (cfg.algorithm, cfg.real_pair_exchange, cfg.batch_pack, cfg.num_warps) == (
        "coop_smem", "smem", 1, 1,
    )
    assert select_config(caps, replace(inverse, batch_hint=64)).batch_pack == 1
    assert select_config(caps, replace(inverse, length=spec.length // 2)).algorithm == "dif_register"


@pytest.mark.parametrize("in_place", [False, True])
def test_direct_real_register_stockham_preserves_batch_edges(in_place):
    caps = HardwareCapabilities(warp_size=32, supports_wave_gather=False)
    n, batch = 32 * caps.warp_size, 3
    spec = TransformSpec("leaf_c2c", n, batch_hint=batch, real_boundary="packed_r2c_direct")
    cfg = select_config(caps, spec)
    assert cfg.algorithm == "stockham_reg"
    artifact = generate_kernel(spec, cfg, caps)
    signal = np.random.default_rng(182).normal(size=(batch, n)).astype(np.float32)
    half = n // 2 + 1
    out_dist = half + 3
    in_dist = out_dist * 2 if in_place else n + 5
    source = np.full((batch, in_dist), 173, dtype=np.float32)
    source[:, :n] = signal
    src = _SimPointer(source.ravel().tolist())
    dst = src if in_place else _SimPointer([173.] * (2 * batch * out_dist))
    angles = -2j * np.pi * np.arange(n) / n
    roots = _SimPointer(np.exp(angles).astype(np.complex64).view(np.float32).tolist())
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (batch, 1, 1),
                          src, dst, roots, batch, in_dist, out_dist)
    output = np.asarray(dst.buf, dtype=np.float32).view(np.complex64).reshape(batch, out_dist)
    np.testing.assert_allclose(output[:, :half], np.fft.rfft(signal), rtol=2e-5, atol=2e-5)
    assert (output[:, half:] == 173 + 173j).all()
    if not in_place:
        np.testing.assert_array_equal(np.asarray(src.buf).reshape(source.shape), source)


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
