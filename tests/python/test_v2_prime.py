"""Numerical and resource checks for the emitted single-CTA and FourStep kernels."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import math
import re

import numpy as np
import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
from flagfft_codegen.v2.config import (
    AxisLayout, OptimizationConfig, PRIME_AXES, PrimeCapacityError, plan_axis_candidates, prime_cooperative_radices,
)
from test_v2_unified_generator import _SimPointer, _run_simulated_kernel


def artifact(spec, caps=HardwareCapabilities(), **overrides):
    cfg = select_config(caps, spec, mode="slice3", overrides=overrides)
    return generate_kernel(spec, cfg, caps)


@pytest.mark.parametrize("kind", PRIME_AXES)
def test_fused_prime_shared_exchange_capacity(kind):
    spec = TransformSpec(kind, 524287, conv_length=1048576, n1=1024, n2=1024, batch_hint=64)
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True,
                                register_file_bytes_per_thread=256, max_shared_memory_bytes=65536)
    cfg = select_config(caps, spec, mode="slice3")
    assert cfg.algorithm == "coop_smem"
    if kind == "bluestein_pointwise_col":
        assert cfg.batch_pack == 1 and cfg.smem_buffers == 1
    else:
        assert cfg.batch_pack == 8 and cfg.smem_buffers == 1
        wider = replace(caps, multiprocessor_count=16, max_threads_per_block=4096,
                        max_shared_memory_bytes=2 * caps.max_shared_memory_bytes)
        aligned = select_config(wider, spec, mode="slice3")
        assert (aligned.batch_pack, aligned.num_warps) == (16, 16)
        scalar = select_config(replace(wider, supports_packed_u64_io=False), spec, mode="slice3")
        assert scalar.batch_pack == 8
    assert select_config(replace(caps, supports_tle_smem=False), spec, mode="slice3").algorithm == "dif_register"


def fp64(values):
    return _SimPointer(np.asarray(values, dtype=np.complex128).ravel().view(np.float64).tolist(), "f64")


def roots(length):
    return fp64(np.exp(-2j * np.pi * np.arange(length) / length))


@pytest.mark.parametrize("axis", [16, 128, 512])
def test_cooperative_column_reverses_stockham_stages(axis):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True)
    spec = TransformSpec("bluestein_pointwise_col", axis // 2, dtype="complex128",
                         conv_length=2 * axis, n1=2, n2=axis, batch_hint=2)
    kernel = artifact(spec, caps, algorithm="coop_smem", exchange="tle_smem",
                      smem_buffers=1, swizzle_smem=True)
    rng = np.random.default_rng(41)
    tiles = rng.normal(size=(2, 2, axis)) + 1j * rng.normal(size=(2, 2, axis))
    spectrum = rng.normal(size=(2, axis)) + 1j * rng.normal(size=(2, axis))
    phase = np.exp(2j * np.pi * np.outer(np.arange(2), np.arange(axis)) / (2 * axis))
    work = fp64(tiles)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, 2, 1),
                          work, work, roots(axis), fp64([]), fp64(spectrum), fp64(phase),
                          2, 2 * axis, 2 * axis)
    expected = np.fft.ifft(np.fft.fft(tiles) * spectrum) * axis * phase.conj()
    actual = np.asarray(work.buf).view(np.complex128).reshape(tiles.shape)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("native_wave", (False, True))
def test_packed_register_columns_stay_independent_in_place(native_wave):
    rows, axis, batch = 16, 128, 2
    caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256,
                                multiprocessor_count=16, supports_fast_trig=native_wave,
                                supports_tle_smem=native_wave)
    spec = TransformSpec("bluestein_pointwise_col", 1009, conv_length=rows * axis,
                         n1=rows, n2=axis, batch_hint=64)
    kernel = artifact(spec, caps)
    assert kernel.batch_per_block == (8 if native_wave else 4)
    rng = np.random.default_rng(41)
    tiles = (rng.normal(size=(batch, rows, axis)) +
             1j * rng.normal(size=(batch, rows, axis))).astype(np.complex64)
    spectrum = rng.normal(size=(rows, axis)) + 1j * rng.normal(size=(rows, axis))
    phase = np.exp(-2j * np.pi * np.outer(np.arange(rows), np.arange(axis)) / (rows * axis))

    def fp32(values):
        return _SimPointer(np.asarray(values, dtype=np.complex64).ravel().view(np.float32).tolist())

    work = fp32(tiles)
    root_table = fp32(np.exp(-2j * np.pi * np.arange(axis) / axis))
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (rows // kernel.batch_per_block, batch, 1),
                          work, work, root_table, fp32([]), fp32(spectrum), fp32(phase),
                          batch, rows * axis, rows * axis)
    actual = np.asarray(work.buf, dtype=np.float32).view(np.complex64).reshape(tiles.shape)
    expected = np.fft.ifft(np.fft.fft(tiles) * spectrum) * axis * phase.conj()
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-6)


@pytest.mark.parametrize("n", (30, 31))
@pytest.mark.parametrize("split", (False, True))
def test_bluestein_inverse_pair_accepts_an_unpaired_inplace_tail(n, split):
    rows, columns, batch = 8, 8, 3
    m = rows * columns
    half = n // 2 + 1
    rng = np.random.default_rng(41)
    samples = rng.normal(size=(batch, half)) + 1j * rng.normal(size=(batch, half))
    source = fp64(samples)
    original = np.asarray(source.buf).reshape(batch, 2 * half).copy()
    work = fp64(np.full(((batch + 1) // 2) * m, complex(np.nan, np.nan)))
    chirp = np.exp(1j * np.pi * np.arange(n)**2 / n)
    convolution = np.zeros(m, dtype=np.complex128)
    convolution[:n] = chirp.conj()
    convolution[-(n - 1):] = chirp[:0:-1].conj()
    spectrum = np.fft.fft(convolution) / m
    if split:
        for phase, src, dst in (("prepare", source, work), ("finish", work, source)):
            spec = TransformSpec("prime_leaf", n, dtype="complex128", conv_length=m, prime_phase=phase,
                                 direction="inverse", prime_io="real_inverse", prime_real_pair=True)
            kernel = artifact(spec)
            _run_simulated_kernel(kernel.source, kernel.kernel_name, ((batch + 1) // 2, 1, 1),
                                  src, dst, roots(m), fp64(chirp), fp64(spectrum), fp64([]),
                                  batch, half, 2 * half)
    else:
        spectrum = spectrum.reshape(columns, rows).T
        twiddle = np.exp(-2j * np.pi * np.outer(np.arange(rows), np.arange(columns)) / m)
        for kind, src, dst in zip(PRIME_AXES, (source, work, work), (work, work, source), strict=True):
            spec = TransformSpec(kind, n, dtype="complex128", conv_length=m, n1=rows, n2=columns,
                                 direction="inverse", prime_io="real_inverse", prime_real_pair=True)
            kernel = artifact(spec, batch_pack=1)
            _run_simulated_kernel(kernel.source, kernel.kernel_name, (rows, (batch + 1) // 2, 1),
                                  src, dst, roots(rows), fp64(chirp), fp64(spectrum), fp64(twiddle),
                                  batch, half, 2 * half)
    actual = np.asarray(source.buf).reshape(batch, 2 * half)
    np.testing.assert_allclose(actual[:, :n], n * np.fft.irfft(samples, n=n), atol=5e-13)
    np.testing.assert_array_equal(actual[:, n:], original[:, n:])


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_wide_register_bluestein_groups(dtype):
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, supports_packed_u64_io=True,
                                register_file_bytes_per_thread=256, multiprocessor_count=96)
    for kind in PRIME_AXES:
        spec = TransformSpec(kind, 6007, dtype=dtype, n1=128, n2=128, conv_length=16384, batch_hint=32)
        cfg = select_config(caps, spec, mode="slice3")
        column = kind == "bluestein_pointwise_col"
        assert cfg.batch_pack == (4 if column else 128 // spec.complex_bytes)
        assert cfg.prime_digit_order == (column or dtype == "complex64")
        assert cfg.exchange == "register_permute"
        assert cfg.io_mode == ("packed_u64" if dtype == "complex64" else "interleaved_pair")
        single = select_config(caps, replace(spec, batch_hint=1), mode="slice3")
        assert not single.prime_digit_order
        if dtype == "complex128":
            scalar = select_config(caps, spec, mode="slice3", prefer_paired_io=False)
            assert scalar == replace(cfg, io_mode="scalar")


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("inverse", [False, True])
def test_pitched_prime_register_budget(dtype, inverse):
    caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, multiprocessor_count=96,
                                register_file_bytes_per_thread=256, max_shared_memory_bytes=65536)
    n, groups, rows = 509, 32, 16
    count = groups * rows
    spec = TransformSpec("prime_leaf", n, dtype=dtype, conv_length=1024, batch_hint=count,
                         input_axis=AxisLayout(count, groups * n, count * n, inner_lines=rows, group_pitch=n),
                         output_axis=AxisLayout(count, count, count * n, True))
    if inverse:
        spec = replace(spec, direction="inverse", input_axis=spec.output_axis, output_axis=spec.input_axis)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.prime_digit_order and cfg.batch_pack * spec.complex_bytes == 16
    assert cfg.io_mode == ("interleaved_pair" if dtype == "complex128" else "packed_u64")
    assert cfg.num_warps * caps.warp_size * caps.register_file_bytes_per_thread == (
        2 * cfg.batch_pack * spec.conv_length * spec.complex_bytes
    )
    assert not select_config(caps, replace(spec, batch_hint=1), mode="slice4").prime_digit_order


@pytest.mark.parametrize(("n", "impl", "n1", "n2", "shared"), [
    (17, "prime_direct", 0, 1, False),
    (31, "prime_direct", 0, 1, False),
    (31, "prime_leaf", 64, 1, False),
    (31, "prime_leaf", 64, 1, True),
    (61, "fourstep", 8, 16, False),
    (61, "fourstep", 8, 16, True),
    (53, "fourstep", 16, 8, False),
    (53, "fourstep", 16, 8, True),
    (59, "indexed", 8, 16, False),
])
@pytest.mark.parametrize(("io", "direction"), [
    ("complex", "forward"), ("complex", "inverse"),
    ("real_forward", "forward"), ("real_inverse", "inverse"),
])
def test_emitted_prime_numerics(n, impl, n1, n2, shared, io, direction):
    caps = HardwareCapabilities(supports_tle_smem=shared)
    if impl == "indexed":
        caps = replace(caps, warp_size=64, supports_wave_gather=False)
    batch, pack = 3, 2
    m = n1 * n2
    half = n // 2 + 1
    pitch = 2 * half
    inverse = direction == "inverse"
    sign = 1 if inverse else -1
    rng = np.random.default_rng(179)
    real = rng.normal(size=(batch, n))
    imag = rng.normal(size=(batch, n))
    if io == "real_forward":
        # The real input and compact spectrum share every padded row.
        expected = np.fft.rfft(real)
        memory = _SimPointer(np.pad(real, ((0, 0), (0, 1))).ravel().tolist(), "f64")
        in_dist, out_dist = pitch, half
    elif io == "real_inverse":
        spectrum = real[:, :half] + 1j * imag[:, :half]
        expected = n * np.fft.irfft(spectrum, n=n)
        memory = fp64(spectrum)
        in_dist, out_dist = half, pitch
    else:
        signal = real + 1j * imag
        expected = n * np.fft.ifft(signal) if inverse else np.fft.fft(signal)
        memory = fp64(signal)
        in_dist = out_dist = n

    base = TransformSpec(kind=impl, length=n, conv_length=m, n1=n1, n2=n2, direction=direction,
                         dtype="complex128", prime_io=io, batch_hint=batch)
    counts = (batch, in_dist, out_dist)
    if impl == "prime_direct":
        kernel = artifact(base, caps, batch_pack=pack, num_warps=16)
        assert "tl.debug_barrier()" in kernel.source
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, 1, 1), memory, memory, *counts)
    else:
        t = np.arange(n, dtype=np.int64)
        chirp = np.exp(sign * 1j * np.pi * ((t * t) % (2 * n)) / n)
        conv = np.zeros(m, dtype=np.complex128)
        conv[:n] = chirp.conj()
        conv[-(n - 1):] = chirp[:0:-1].conj()
        spectrum = np.fft.fft(conv) / m
        if impl == "prime_leaf":
            kernel = artifact(base, caps, batch_pack=pack, num_warps=2)
            _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, 1, 1), memory, memory,
                                  roots(n1), fp64(chirp), fp64(spectrum), fp64([]), *counts)
        else:
            work = fp64(np.full(batch * m, complex(np.nan, np.nan)))
            spectrum = fp64(spectrum.reshape(n2, n1).T)
            twiddle = fp64(np.exp(-2j * np.pi * np.outer(np.arange(n1), np.arange(n2)) / m))
            for stage, axis, source, target in zip(
                PRIME_AXES, (n1, n2, n1), (memory, work, work), (work, work, memory)
            ):
                group = 1 if axis == n2 else pack
                options = {}
                if impl == "indexed":
                    group = pack
                    options = dict(algorithm="stockham_reg", exchange="register_permute",
                                   prime_digit_order=True, twiddle_mode="table_recurrence",
                                   stage_radices=(4, axis // 4), io_mode="interleaved_pair")
                kernel = artifact(replace(base, kind=stage), caps, batch_pack=group, **options)
                grid = ((n1 if axis == n2 else n2) // group, batch, 1)
                _run_simulated_kernel(kernel.source, kernel.kernel_name, grid, source, target,
                                      roots(axis), fp64(chirp), spectrum, twiddle, *counts)
    output = np.asarray(memory.buf)
    if io == "real_inverse":
        output = output.reshape(batch, pitch)[:, :n]
    else:
        output = output.view(np.complex128).reshape(expected.shape)
    np.testing.assert_allclose(output, expected, rtol=3e-14, atol=3e-14)


def test_prime_resource_and_layout_validation():
    spec = TransformSpec(kind="prime_leaf", length=1009, conv_length=2048, dtype="complex128")
    caps = HardwareCapabilities(register_file_bytes_per_thread=256)
    leaf = artifact(spec, caps)
    assert leaf.batch_per_block == 1
    assert "if nbatch == 0:\n        return" in leaf.source
    assert not re.search(r"tl\.(sin|cos)\(", leaf.source)
    with pytest.raises(PrimeCapacityError):
        artifact(spec, replace(caps, max_shared_memory_bytes=4096))
    with pytest.raises(PrimeCapacityError):
        artifact(spec, replace(caps, max_threads_per_block=128))
    with pytest.raises(ValueError, match="FP64"):
        artifact(spec, replace(caps, supports_fp64=False))
    with pytest.raises(ValueError, match="one complete column"):
        artifact(replace(spec, kind="bluestein_pointwise_col", n1=32, n2=64), batch_pack=2)
    with pytest.raises(ValueError, match="paired DIF/DIT"):
        artifact(spec, caps, reverse_fourstep_axis="row")


def test_fp64_phase_is_integer_reduced_before_conversion():
    router = (Path(__file__).resolve().parents[2] / "src/v2/v2_router.cpp").read_text()
    assert re.search(r"for \(int64_t t.*n;.*\n\s+chirp\[t\] = prime_phase\(\(t \* t\) % \(2 \* n\)", router)
    assert "static_cast<long double>(index)" in router
    # Index above the int32 square-overflow point and near the large prime tail.
    n, t = 524287, 524285
    assert (t * t) % (2 * n) == n + 4
    for sign, axis in product((-1, 1), (32, 64)):
        caps = HardwareCapabilities(warp_size=axis, register_file_bytes_per_thread=256)
        spec = TransformSpec(kind="prime_leaf", length=997, conv_length=2048,
                             dtype="complex128", direction="inverse" if sign > 0 else "forward")
        assert not re.search(r"tl\.(sin|cos)\(", artifact(spec, caps).source)


@pytest.mark.parametrize(("io", "direction"), [
    ("complex", "forward"), ("complex", "inverse"),
    ("real_forward", "forward"), ("real_inverse", "inverse"),
])
def test_rader_cooperative_compact_boundaries(io, direction):
    n, generator, batch = 31, 3, 3
    m, half = n - 1, n // 2 + 1
    order = np.array([pow(generator, k, n) for k in range(m)], dtype=np.int64)
    assert len(np.unique(order)) == m
    reversed_order = order[-np.arange(m)]
    permutation = fp64(reversed_order + 1j * order)
    sign = 1 if direction == "inverse" else -1
    spectrum = fp64(np.fft.fft(np.exp(sign * 2j * np.pi * order / n)) / m)
    rng = np.random.default_rng(138)
    real, imag = rng.normal(size=(2, batch, n))
    if io == "real_forward":
        memory = _SimPointer(np.pad(real, ((0, 0), (0, 1))).ravel().tolist(), "f64")
        expected = np.fft.rfft(real)
        in_dist, out_dist = 2 * half, half
    elif io == "real_inverse":
        signal = real[:, :half] + 1j * imag[:, :half]
        memory = fp64(signal)
        expected = n * np.fft.irfft(signal, n=n)
        in_dist, out_dist = half, 2 * half
    else:
        signal = real + 1j * imag
        memory = fp64(signal)
        expected = np.fft.fft(signal) if sign == -1 else n * np.fft.ifft(signal)
        in_dist = out_dist = n
    spec = TransformSpec(kind="prime_rader", length=n, conv_length=m, dtype="complex128",
                         prime_io=io, direction=direction)
    caps = HardwareCapabilities(supports_tle_smem=True)
    kernel = artifact(spec, caps)
    assert "tile_r_alt" in kernel.source
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (batch, 1, 1),
                          memory, memory, roots(m), permutation, spectrum, fp64([]),
                          batch, in_dist, out_dist)
    output = np.asarray(memory.buf)
    output = (output.reshape(batch, out_dist)[:, :n] if io == "real_inverse" else
              output.view(np.complex128).reshape(expected.shape))
    np.testing.assert_allclose(output, expected, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("boundary", ["complex", "real_forward", "real_inverse"])
def test_populated_smooth_rader_selects_mixed_codelets(boundary):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, supports_fast_trig=True,
                                max_shared_memory_bytes=65536, multiprocessor_count=16)
    spec = TransformSpec(kind="prime_rader", length=1009, conv_length=1008, batch_hint=64,
                         direction="inverse" if boundary == "real_inverse" else "forward", prime_io=boundary)
    kernel = artifact(spec, caps)
    assert kernel.config.algorithm == "coop_smem"
    radices = prime_cooperative_radices(caps, spec)
    assert math.prod(radices) == spec.conv_length
    assert len(radices) == 3 and any(radix % 2 for radix in radices)


@pytest.mark.parametrize(("n", "generator", "direction"), [(7681, 17, "forward"), (8009, 3, "inverse")])
def test_resident_rader_reverses_ragged_convolution(n, generator, direction):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                                multiprocessor_count=80, max_threads_per_block=1024)
    m = n - 1
    spec = TransformSpec("prime_rader", n, direction=direction, conv_length=m, batch_hint=48,
                         preflight_launch=True)
    packed, ordinary = plan_axis_candidates(caps, spec, mode="slice3")
    assert packed.packed_smem and ordinary == replace(packed, packed_smem=False)
    assert packed.smem_buffers == packed.batch_pack == 1 and packed.num_warps == 16
    for cfg in (packed, ordinary):
        assert OptimizationConfig(**cfg.to_dict()) == cfg
        assert artifact(spec, caps, packed_smem=cfg.packed_smem).config == cfg
    kernel = generate_kernel(spec, packed, caps)
    assert kernel.source.count("tle.gpu.alloc(") == 1
    digits = prime_cooperative_radices(caps, spec)
    assert kernel.source.count("tl.debug_barrier()") == 4 * len(digits) - 5

    def ptr(x):
        return _SimPointer(np.asarray(x, dtype=np.complex64).ravel().view(np.float32).tolist(), "f32")

    order = np.array([pow(generator, k, n) for k in range(m)])
    assert len(np.unique(order)) == m
    permutation = ptr(order[-np.arange(m)] + 1j * order)
    roots_m = ptr(np.exp(-2j * np.pi * np.arange(m) / m))
    sign = 1 if direction == "inverse" else -1
    spectrum = ptr(np.fft.fft(np.exp(sign * 2j * np.pi * order / n)) / m)
    samples = np.random.default_rng(21).normal(size=2 * n).astype(np.float32).view(np.complex64)
    expected = np.fft.fft(samples) if sign < 0 else np.fft.ifft(samples) * n
    source = ptr(np.append(samples, 5 - 6j))
    output = source if sign > 0 else ptr(np.append(np.full(n, np.nan), 5 - 6j))
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1),
                          source, output, roots_m, permutation, spectrum, ptr([]), 1, n + 1, n + 1)
    actual = np.asarray(output.buf, np.float32).view(np.complex64)
    assert actual[n] == 5 - 6j
    assert np.linalg.norm(actual[:n] - expected) < 2e-6 * np.linalg.norm(expected)


def test_resident_rader_plan_replay(tmp_path, monkeypatch):
    import json
    from flagfft_codegen.v2.cli import _plan_axis

    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                                multiprocessor_count=80, max_threads_per_block=1024)
    spec = TransformSpec("prime_rader", 8101, conv_length=8100, batch_hint=64, preflight_launch=True)
    log = tmp_path / "axes.jsonl"
    monkeypatch.setenv("FLAGFFT_V2_AXIS_LOG", str(log))
    monkeypatch.delenv("FLAGFFT_V2_OPT_AXIS_CONFIGS", raising=False)
    default = _plan_axis(spec, caps, "slice3", {}, "off")
    data = json.loads(log.read_text())
    assert default.packed_smem and data["selected"] == default.fingerprint
    other, = set(data["tiles"]) - {default.fingerprint}
    monkeypatch.setenv("FLAGFFT_V2_OPT_AXIS_CONFIGS", json.dumps({data["key"]: other}))
    replay = _plan_axis(spec, caps, "slice3", {}, "off")
    assert replay.fingerprint == other and not replay.packed_smem
    assert generate_kernel(spec, default, caps).source_digest != generate_kernel(spec, replay, caps).source_digest


@pytest.mark.parametrize("change", [
    {"warp_size": 32}, {"supports_packed_u64_io": False}, {"supports_tle_smem": False},
    {"max_shared_memory_bytes": 32768}, {"max_threads_per_block": 512},
    {"register_file_bytes_per_thread": 64},
])
def test_resident_rader_declines_unsupported_capacities(change):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                                multiprocessor_count=80, max_threads_per_block=1024)
    spec = TransformSpec("prime_rader", 8191, conv_length=8190, batch_hint=64, preflight_launch=True)
    with pytest.raises(PrimeCapacityError):
        artifact(spec, replace(caps, **change))


@pytest.mark.parametrize(("n", "batch", "io"), [
    (8191, 1, "complex"), (8101, 8, "complex"), (4481, 64, "complex"), (5003, 64, "complex"),
    (7681, 64, "real_forward"), (8191, 64, "real_inverse"),
])
def test_resident_rader_preserves_sparse_and_real_routes(n, batch, io):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                                multiprocessor_count=80, max_threads_per_block=1024)
    spec = TransformSpec("prime_rader", n, direction="inverse" if io == "real_inverse" else "forward",
                         conv_length=n - 1, batch_hint=batch, prime_io=io, preflight_launch=True)
    with pytest.raises(PrimeCapacityError):
        artifact(spec, caps)


def test_rader_admission_accounts_for_binary_register_tile():
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True)
    complex_leaf = TransformSpec(kind="prime_rader", length=1009, conv_length=1008)
    with pytest.raises(PrimeCapacityError, match="register FFT"):
        artifact(complex_leaf, caps)
    assert artifact(replace(complex_leaf, dtype="complex128"), caps).batch_per_block == 1


def test_direct_fp32_computed_phase_is_balanced():
    n = 23
    real = np.arange(n, dtype=np.float32) / n
    signal = (real + 1j * real[::-1]).astype(np.complex64)
    memory = _SimPointer(signal.view(np.float32).tolist())
    spec = TransformSpec(kind="prime_direct", length=n, dtype="complex64")
    caps = HardwareCapabilities(supports_packed_u64_io=False)
    kernel = artifact(spec, caps, twiddle_mode="compute")
    wide = artifact(spec, replace(caps, warp_size=64))
    assert (wide.config.twiddle_mode, wide.num_warps) == ("compute", 4)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1), memory, memory, 1, n, n)
    np.testing.assert_allclose(np.asarray(memory.buf, dtype=np.float32).view(np.complex64),
                               np.fft.fft(signal), atol=2e-6, rtol=2e-6)
    with pytest.raises(ValueError, match="phase representation"):
        artifact(replace(spec, dtype="complex128"), caps, twiddle_mode="compute")


def test_direct_fp64_reductions_use_more_waves_on_an_underfilled_grid():
    caps = HardwareCapabilities(
        warp_size=32, multiprocessor_count=16, register_file_bytes_per_thread=256,
    )
    spec = TransformSpec(kind="prime_direct", length=17, dtype="complex128")
    narrow = artifact(spec, caps)
    wide = artifact(spec, replace(caps, warp_size=64))
    filled = artifact(replace(spec, batch_hint=2 * caps.multiprocessor_count), caps)
    assert narrow.config.twiddle_mode == "table"
    assert narrow.num_warps == 4
    assert wide.num_warps == filled.num_warps == 1
    assert "tl.debug_barrier()" in narrow.source


@pytest.mark.parametrize(("boundary", "direction", "warps"), [
    ("complex", "forward", 2), ("real_forward", "forward", 4), ("real_inverse", "inverse", 4),
])
def test_populated_direct_prime_uses_one_dense_row_per_cta(boundary, direction, warps):
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16, register_file_bytes_per_thread=256)
    spec = TransformSpec("prime_direct", 23, direction, prime_io=boundary, batch_hint=64)
    cfg = select_config(caps, spec, mode="slice3")
    assert (cfg.algorithm, cfg.twiddle_mode, cfg.num_warps, cfg.batch_pack) == ("dense_direct", "table", warps, 1)
    sparse = select_config(caps, replace(spec, batch_hint=1), mode="slice3")
    assert sparse.algorithm == "direct"


@pytest.mark.parametrize("phase", ["prepare", "finish"])
def test_split_prime_projection_sizes_waves_for_one_direction(phase):
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, multiprocessor_count=16,
                                register_file_bytes_per_thread=256, max_threads_per_block=1024,
                                max_shared_memory_bytes=131072, supports_fast_trig=True)
    for n in (2131, 3301, 4091):
        spec = TransformSpec("prime_leaf", n, conv_length=8192, batch_hint=32, prime_phase=phase)
        cfg = select_config(caps, spec, mode="slice3")
        assert (cfg.algorithm, cfg.num_warps) == ("stockham_reg", 8)
        assert select_config(replace(caps, register_file_bytes_per_thread=128),
                             spec, mode="slice3").num_warps == 16
    single = TransformSpec("prime_leaf", 499, conv_length=1024, batch_hint=40)
    assert select_config(caps, single, mode="slice3").num_warps == 4


@pytest.mark.parametrize("length", [37, 43, 53, 61])
@pytest.mark.parametrize("io", ["complex", "real_forward", "real_inverse"])
def test_full_wave_direct_prime_sizes_dense_register_tile(length, io):
    caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16, register_file_bytes_per_thread=256)
    direction = "inverse" if io == "real_inverse" else "forward"
    spec = TransformSpec("prime_direct", length, direction, prime_io=io)
    for batch in (1, 29, 76):
        cfg = select_config(caps, replace(spec, batch_hint=batch), mode="slice3")
        assert (cfg.algorithm, cfg.twiddle_mode, cfg.num_warps, cfg.batch_pack) == ("dense_direct", "table", 4, 1)
    assert select_config(replace(caps, warp_size=32), spec, mode="slice3").algorithm == "direct"


@pytest.mark.parametrize("aliased", [False, True])
def test_dense_prime_direct_reduction_includes_inplace_barrier(aliased):
    n, batch = 23, 8
    caps = HardwareCapabilities(register_file_bytes_per_thread=256)
    spec = TransformSpec("prime_direct", n, dtype="complex128", batch_hint=batch)
    kernel = artifact(spec, caps, algorithm="dense_direct", exchange="register_permute",
                      twiddle_mode="table", num_warps=4)
    assert "if non_aliasing == 0:\n        tl.debug_barrier()" in kernel.source
    assert kernel.source.index("tl.debug_barrier()") < kernel.source.index("tl.store")
    signal = np.random.default_rng(17).normal(size=(batch, n)) * (1 + 0.25j)
    src = fp64(signal)
    dst = src if aliased else fp64(np.full((batch, n), complex(np.nan, np.nan)))
    width = 1 << (n - 1).bit_length()
    phase = np.zeros((width, width), dtype=np.complex128)
    phase[:n, :n] = np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n)
    coeffs = _SimPointer([*phase.real.ravel(), *phase.imag.ravel()], "f64")
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (batch, 1, 1), src, dst, coeffs,
                          batch, n, n, int(not aliased))
    np.testing.assert_allclose(np.asarray(dst.buf).view(np.complex128).reshape(batch, n),
                               np.fft.fft(signal), atol=1e-12)


def test_bluestein_stockham_register_uses_natural_frequency_order():
    n, m = 997, 2048
    caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256)
    spec = TransformSpec("prime_leaf", n, conv_length=m, dtype="complex128")
    kernel = artifact(spec, caps, algorithm="stockham_reg", exchange="register_permute",
                      stage_radices=(16, 8, 16), twiddle_mode="table", num_warps=8)
    t = np.arange(n)
    chirp = np.exp(-1j * np.pi * ((t * t) % (2 * n)) / n)
    conv = np.zeros(m, dtype=np.complex128)
    conv[:n] = chirp.conj()
    conv[-(n - 1):] = chirp[:0:-1].conj()
    signal = np.random.default_rng(19).normal(size=n) * (1 - 0.5j)
    memory = fp64(signal)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1), memory, memory,
                          roots(m), fp64(chirp), fp64(np.fft.fft(conv) / m), fp64([]), 1, n, n)
    np.testing.assert_allclose(np.asarray(memory.buf).view(np.complex128),
                               np.fft.fft(signal), atol=4e-12)


def test_plane_prime_columns_require_parallel_lines_and_two_live_tiles():
    caps = HardwareCapabilities(
        warp_size=64, supports_tle_smem=True, supports_wave_gather=True, supports_packed_u64_io=True,
        multiprocessor_count=4, register_file_bytes_per_thread=256, max_shared_memory_bytes=131072,
    )
    n, width, pad = 401, 67, 3
    pitch = width + pad
    spectrum = AxisLayout(width, pitch, n * pitch, transposed=True)
    natural = AxisLayout(width, n, width * n)
    spec = TransformSpec(
        "prime_leaf", n, dtype="complex64", conv_length=1024, input_axis=natural, output_axis=spectrum,
        batch_hint=width, plane_prime_columns=True,
    )
    for src, dst in ((natural, spectrum), (spectrum, natural), (spectrum, spectrum)):
        pitched = replace(spec, input_axis=src, output_axis=dst)
        cfg = select_config(caps, pitched, mode="slice4")
        assert cfg.prime_digit_order and cfg.batch_pack * spec.complex_bytes == 16
        live = 2 * cfg.batch_pack * spec.conv_length * spec.complex_bytes
        assert live <= caps.warp_size * cfg.num_warps * caps.register_file_bytes_per_thread
        assert not select_config(caps, replace(pitched, plane_prime_columns=False), mode="slice4").prime_digit_order
        assert not select_config(caps, replace(pitched, batch_hint=1), mode="slice4").prime_digit_order


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_pitched_bluestein_digit_order(direction):
    n, m, rows, pitch = 37, 128, 6, 8
    caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256,
                                supports_tle_smem=False, supports_wave_gather=False)
    axis = AxisLayout(rows, pitch, n * pitch, True)
    spec = TransformSpec("prime_leaf", n, direction=direction, conv_length=m, dtype="complex128",
                         batch_hint=4 * caps.multiprocessor_count, input_axis=axis, output_axis=axis)
    kernel = artifact(spec, caps, algorithm="stockham_reg", exchange="register_permute",
                      twiddle_mode="table_recurrence", prime_digit_order=True,
                      batch_pack=2, block_size=64, stage_radices=(8, 4, 4))
    sign = -1 if direction == "forward" else 1
    t = np.arange(n)
    chirp = np.exp(sign * 1j * np.pi * ((t * t) % (2 * n)) / n)
    conv = np.zeros(m, dtype=np.complex128)
    conv[:n] = chirp.conj()
    conv[-(n - 1):] = chirp[:0:-1].conj()
    values = np.random.default_rng(43).normal(size=(n, pitch)) * (1 - 0.5j)
    src = fp64(values)
    dst = fp64(np.zeros_like(values))
    active = rows - 1
    _run_simulated_kernel(kernel.source, kernel.kernel_name, ((active + 1) // 2, 1, 1), src, dst,
                          roots(m), fp64(chirp), fp64(np.fft.fft(conv) / m), fp64([]), active, n, n)
    actual = np.asarray(dst.buf).view(np.complex128).reshape(n, pitch)
    expected = np.fft.fft(values[:, :active], axis=0) if sign == -1 else n * np.fft.ifft(values[:, :active], axis=0)
    np.testing.assert_allclose(actual[:, :active], expected, atol=2e-12)
    np.testing.assert_array_equal(actual[:, active:], 0)


@pytest.mark.parametrize("n", [23, 29])
@pytest.mark.parametrize("inverse", [False, True])
def test_scalar_wave_fourstep_real_guards(n, inverse):
    """Exercise all three generated passes and non-unit row padding on a scalar wave."""
    caps = HardwareCapabilities(warp_size=1, max_shared_memory_bytes=196608,
                                register_file_bytes_per_thread=256, max_threads_per_block=65535,
                                multiprocessor_count=40, supports_fp64=False,
                                supports_wave_gather=False, supports_packed_u64_io=False)
    batch, m, axis = 3, 64, 8
    half = n // 2 + 1
    base = TransformSpec("fourstep", n, "inverse" if inverse else "forward", "complex64",
                         conv_length=m, n1=axis, n2=axis, batch_hint=batch,
                         prime_io="real_inverse" if inverse else "real_forward")
    rng = np.random.default_rng(835)
    signal = rng.normal(size=(batch, n)).astype(np.float32)
    if inverse:
        signal = np.fft.rfft(signal).astype(np.complex64)
        expected = n * np.fft.irfft(signal, n=n)
    else:
        expected = np.fft.rfft(signal)
    in_dist, out_dist = ((half + 2, n + 3) if inverse else (n + 3, half + 2))
    data = np.pad(signal, ((0, 0), (0, in_dist - signal.shape[1])), constant_values=123)
    data = data.astype(np.complex128 if inverse else np.float64).ravel().view(np.float64).tolist()
    source = _SimPointer(data.copy())
    stride = out_dist if inverse else 2 * out_dist
    output = _SimPointer([199.] * (batch * stride))
    work = _SimPointer([np.nan] * (2 * batch * m))

    def table(values):
        return _SimPointer(np.asarray(values, dtype=np.complex64).astype(np.complex128)
                           .ravel().view(np.float64).tolist())

    t = np.arange(n)
    chirp = np.exp((1j if inverse else -1j) * np.pi * ((t * t) % (2 * n)) / n)
    conv = np.zeros(m, dtype=np.complex128)
    conv[:n], conv[1-n:] = chirp.conj(), chirp[:0:-1].conj()
    spectrum = table((np.fft.fft(conv) / m).reshape(axis, axis).T)
    twiddle = table(np.exp(-2j * np.pi * np.outer(np.arange(axis), np.arange(axis)) / m))
    root = table(np.exp(-2j * np.pi * np.arange(axis) / axis))
    for stage, pack, src, dst in zip(PRIME_AXES, (2, 1, 2), (source, work, work), (work, work, output)):
        kernel = artifact(replace(base, kind=stage), caps)
        assert kernel.batch_per_block == pack
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (axis // pack, batch, 1),
                              src, dst, root, table(chirp), spectrum, twiddle, batch, in_dist, out_dist)
    assert source.buf == data
    rows = np.asarray(output.buf).reshape(batch, stride)
    assert np.all(rows[:, n if inverse else 2 * half:] == 199.)
    actual = rows[:, :n] if inverse else rows[:, :2 * half].view(np.complex128)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("n", [17, 22, 23, 24, 29, 32])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("pack", [1, 2])
def test_vector_real_direct_compact_rows(n, inverse, alias, pack):
    """Exercise odd and even ends with distinct row data and protected gaps."""
    caps = HardwareCapabilities(warp_size=1, register_file_bytes_per_thread=256,
                                supports_wave_gather=False, supports_packed_u64_io=False,
                                max_shared_memory_bytes=196608, supports_fp64=False)
    batch, half = 3, n // 2 + 1
    spec = TransformSpec("prime_direct", n, "inverse" if inverse else "forward",
                         prime_io="real_inverse" if inverse else "real_forward", batch_hint=batch)
    kernel = artifact(spec, replace(caps, multiprocessor_count=4 // pack))
    assert kernel.config.algorithm == "dense_direct" and kernel.requires_root_table
    assert kernel.batch_per_block == pack and kernel.source.count("tl.store(") == pack
    if pack == 2 and not inverse:
        from flagfft_codegen.v2.config import VECTOR_DIF_SECTOR_WORDS
        both_loaded = kernel.source.rindex("tl.load(in_ptr") < kernel.source.index("tl.store(out_ptr")
        assert both_loaded == bool(n % VECTOR_DIF_SECTOR_WORDS)
    assert "tl.gather(" not in kernel.source
    rng = np.random.default_rng(23)
    signal = rng.standard_normal((batch, n), dtype=np.float32)
    signal[1] = 0
    signal[1, -1] = 1
    if inverse:
        spectrum = np.fft.rfft(signal.astype(np.float64)).astype(np.complex64).astype(np.complex128)
        spectrum[:, 0] += 3j
        if n % 2 == 0:
            spectrum[:, -1] -= 7j
        data = spectrum.view(np.float64)
        expected = n * np.fft.irfft(spectrum, n=n)
    else:
        data = signal
        expected = np.fft.rfft(signal.astype(np.float64))
    real_pitch, complex_pitch = 2 * half + 6 if alias else n + 3, half + 3
    di, do = (complex_pitch, real_pitch) if inverse else (real_pitch, complex_pitch)
    src_stride = di * (2 if inverse else 1)
    dst_stride = do * (1 if inverse else 2)
    src = np.full((batch, src_stride), 173.0)
    src[:, :data.shape[1]] = data
    inp = _SimPointer(src.ravel().tolist())
    dst = inp if alias else _SimPointer([173.] * (batch * dst_stride))
    before = dst.buf.copy()
    basis = (np.fft.irfft(np.eye(2 * half).view(complex), n=n) * n if inverse
             else np.fft.rfft(np.eye(n)).view(float))
    padded = np.zeros(tuple(1 << (size - 1).bit_length() for size in basis.T.shape), np.float32)
    padded[:basis.shape[1], :basis.shape[0]] = basis.T
    coeff = _SimPointer(padded.ravel().tolist())
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (batch + 1, 1, 1),
                          inp, dst, coeff, batch, di, do, int(not alias))
    if not alias:
        assert inp.buf == src.ravel().tolist()
    out = np.asarray(dst.buf).reshape(batch, dst_stride)
    valid = n if inverse else 2 * half
    np.testing.assert_array_equal(out[:, valid:], np.asarray(before).reshape(out.shape)[:, valid:])
    result = out[:, :valid] if inverse else out[:, :valid].view(np.complex128)
    if not inverse:
        assert np.all(result[:, 0].imag == 0)
        if n % 2 == 0:
            assert np.all(result[:, -1].imag == 0)
    error = result - expected
    assert np.all(np.linalg.norm(error, axis=1) <= 1e-6 * np.linalg.norm(expected, axis=1))
    assert np.all(np.max(abs(error), axis=1) <= 1e-6 * np.max(abs(expected), axis=1))


def test_vector_real_direct_capacity_and_controls():
    from flagfft_codegen.v2 import validate_config

    n = 23
    spec = TransformSpec("prime_direct", n, prime_io="real_forward")
    minimum = 12 * 32 * 32 * spec.complex_bytes
    caps = HardwareCapabilities(warp_size=1, register_file_bytes_per_thread=256,
                                supports_packed_u64_io=False, supports_wave_gather=False,
                                max_shared_memory_bytes=minimum)
    cfg = select_config(caps, spec, mode="slice3")
    assert cfg.algorithm == "dense_direct"
    smaller = replace(caps, max_shared_memory_bytes=minimum - 1)
    for limited in (smaller, replace(caps, supports_packed_u64_io=True)):
        with pytest.raises(ValueError):
            validate_config(limited, spec, cfg)
    with pytest.raises(PrimeCapacityError):
        select_config(smaller, spec, mode="slice3")
    with pytest.raises(PrimeCapacityError):
        validate_config(caps, spec, replace(cfg, batch_pack=2))
    assert select_config(caps, replace(spec, prime_io="complex"), mode="slice3").algorithm == "dense_direct"
    assert select_config(HardwareCapabilities(), spec, mode="slice3").algorithm == "direct"


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("kind", ["bluestein_prepare", "bluestein_finish"])
def test_staged_chirp_accepts_odd_chunk_offsets(kind, direction):
    spec = TransformSpec(kind, 1031, conv_length=4096, direction=direction,
                         dtype="complex64", preflight_launch=True)
    kernel = artifact(spec)
    assert all(":16" not in arg for arg in kernel.signature.split(",")[:2])
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1), None, None, 0, 0, 0)


def test_staged_prepare_writes_complete_zero_padding_tiles():
    n, m = 37, 128
    spec = TransformSpec("bluestein_prepare", n, conv_length=m, dtype="complex128")
    kernel = artifact(spec, block_size=16)
    signal = np.arange(2 * n).reshape(2, n) * (1 + 2j)
    src = fp64(signal)
    dst = fp64(np.full((2, m), np.nan))
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (8, 2, 1), src, dst, 2, n, m)
    expected = np.zeros((2, m), dtype=np.complex128)
    expected[:, :n] = signal * np.exp(-1j * np.pi * (np.arange(n) ** 2 % (2 * n)) / n)
    np.testing.assert_allclose(np.asarray(dst.buf).view(np.complex128).reshape(2, m), expected,
                               rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("kind", ["bluestein_prepare", "bluestein_finish"])
def test_pitched_chirp_honors_volume_and_transposed_frequency(kind, direction):
    n, m, rows, groups = 37, 128, 5, 2
    pitch = rows + 2
    volume = n * pitch + 3
    layout = AxisLayout(rows, pitch, volume, True)
    prepare = kind == "bluestein_prepare"
    edge = {"input_axis": layout} if prepare else {"output_axis": layout}
    spec = TransformSpec(kind, n, direction=direction, conv_length=m, dtype="complex128", **edge)
    kernel = artifact(spec)
    assert kernel.config.io_mode != "vector_interleaved"
    dist = np.full(groups * volume, 123.0 + 45.0j)
    idx = (np.arange(groups)[:, None, None] * volume + np.arange(rows)[None, :, None]
           + np.arange(n)[None, None, :] * pitch).reshape(-1, n)
    dense = np.zeros((groups * rows, m), dtype=np.complex128)
    x = np.random.default_rng(312).standard_normal(idx.shape) * (1 + 2j)
    if prepare:
        dist[idx] = x
    else:
        dense[:, :n] = x
    src, dst = (fp64(dist), fp64(dense)) if prepare else (fp64(dense), fp64(dist))
    width = m if prepare else n
    block = kernel.config.block_size
    _run_simulated_kernel(kernel.source, kernel.kernel_name, ((width + block - 1) // block, groups * rows, 1),
                          src, dst, groups * rows, n if prepare else m, m if prepare else n)
    sign = 1 if direction == "inverse" else -1
    expected = x * np.exp(sign * 1j * np.pi * (np.arange(n) ** 2 % (2 * n)) / n)
    if prepare:
        dense[:, :n] = expected
    else:
        dist[idx] = expected / m
    np.testing.assert_allclose(np.asarray(dst.buf).view(np.complex128),
                               dense.ravel() if prepare else dist, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("n", (30, 31))
def test_bluestein_forward_pair_accepts_an_unpaired_inplace_tail(n):
    rows = columns = 8
    batch = 3
    pairs = (batch + 1) // 2
    m = rows * columns
    half = n // 2 + 1
    pitch = 2 * half + 2
    rng = np.random.default_rng(104)
    samples = rng.normal(size=(batch, n))
    padded = np.full((batch, pitch), 353.0)
    padded[:, :n] = samples
    source = _SimPointer(padded.ravel().tolist(), "f64")
    work = fp64(np.full((pairs, m), complex(np.nan, np.nan)))
    packed = fp64(np.full((pairs, n), complex(np.nan, np.nan)))
    chirp = np.exp(-1j * np.pi * np.arange(n)**2 / n)
    convolution = np.zeros(m, dtype=np.complex128)
    convolution[:n] = chirp.conj()
    convolution[-(n - 1):] = chirp[:0:-1].conj()
    spectrum = np.fft.fft(convolution).reshape(columns, rows).T / m
    twiddle = np.exp(-2j * np.pi * np.outer(np.arange(rows), np.arange(columns)) / m)
    for kind, src, dst in zip(PRIME_AXES, (source, work, work), (work, work, packed), strict=True):
        spec = TransformSpec(kind, n, dtype="complex128", conv_length=m, n1=rows, n2=columns,
                             prime_io="real_forward", prime_real_pair=True)
        kernel = artifact(spec, batch_pack=1)
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (rows, pairs, 1),
                              src, dst, roots(rows), fp64(chirp), fp64(spectrum), fp64(twiddle),
                              batch, pitch, n)
    spec = TransformSpec("prime_pair_unpack", n, dtype="complex128")
    kernel = artifact(spec)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, pairs, 1),
                          packed, source, batch, n, pitch // 2)
    actual = np.asarray(source.buf).reshape(batch, pitch)
    spectrum = actual[:, :2 * half].copy().view(np.complex128)
    np.testing.assert_allclose(spectrum, np.fft.rfft(samples), atol=5e-13)
    np.testing.assert_array_equal(actual[:, 2 * half:], padded[:, 2 * half:])


@pytest.mark.parametrize("direction", ("forward", "inverse"))
def test_split_bluestein_leaf_keeps_chirp_edges(direction):
    n, m, batch = 61, 128, 3
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True)
    rng = np.random.default_rng(341)
    samples = rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))
    src = fp64(samples)
    scratch = fp64(np.full((batch, m), complex(np.nan, np.nan)))
    dst = fp64(np.full((batch, n), complex(np.nan, np.nan)))
    sign = -1 if direction == "forward" else 1
    chirp = np.exp(1j * sign * np.pi * np.arange(n)**2 / n)
    conv = np.zeros(m, dtype=np.complex128)
    conv[:n] = chirp.conj()
    conv[-(n - 1):] = chirp[:0:-1].conj()
    spectrum = np.fft.fft(conv) / m
    args = roots(m), fp64(chirp), fp64(spectrum), fp64([])
    for phase, source, output in (("prepare", src, scratch), ("finish", scratch, dst)):
        spec = TransformSpec("prime_leaf", n, dtype="complex128", conv_length=m,
                             direction=direction, prime_phase=phase, batch_hint=batch)
        kernel = artifact(spec, caps)
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (batch, 1, 1),
                              source, output, *args, batch, n, n)
    expected = np.fft.fft(samples) if sign == -1 else n * np.fft.ifft(samples)
    actual = np.asarray(dst.buf).view(np.complex128).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=5e-13)


@pytest.mark.parametrize("dtype, scalar", [("complex64", "f32"), ("complex128", "f64")])
def test_pair_unpack_zero_batch_preflight(dtype, scalar):
    kernel = artifact(TransformSpec("prime_pair_unpack", 31, dtype=dtype))
    empty = _SimPointer([], scalar)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1), empty, empty, 0, 0, 0)


@pytest.mark.parametrize("axis", (128, 256, 1024))
def test_cooperative_paired_column_reuses_spectral_registers(axis):
    caps = HardwareCapabilities(warp_size=32, supports_tle_smem=True,
                                max_shared_memory_bytes=160 * 1024, register_file_bytes_per_thread=256)
    spec = TransformSpec("bluestein_pointwise_col", axis - 1, dtype="complex128",
                         conv_length=2 * axis, n1=2, n2=axis, batch_hint=5)
    kernel = artifact(spec, caps)
    assert kernel.config.io_mode == "interleaved_pair"
    assert kernel.signature.startswith("*fp64:16,*fp64:16,")
    rng = np.random.default_rng(83)
    shape = (3, 2, axis)
    data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    spectrum = rng.normal(size=shape[1:]) + 1j * rng.normal(size=shape[1:])
    phase = np.exp(-2j * np.pi * np.outer(np.arange(2), np.arange(axis)) / (2 * axis))
    expected = np.fft.ifft(np.fft.fft(data) * spectrum) * axis * phase.conj()
    for io in ("interleaved_pair", "scalar"):
        variant = artifact(spec, caps, io_mode=io)
        work = fp64(data)
        _run_simulated_kernel(variant.source, variant.kernel_name, (2, 3, 1),
                              work, work, roots(axis), fp64([]), fp64(spectrum), fp64(phase),
                              5, 2 * axis, 2 * axis)
        actual = np.asarray(work.buf).view(np.complex128).reshape(shape)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10)
    small = replace(caps, max_shared_memory_bytes=48 * 1024)
    assert artifact(spec, small).config.io_mode == "scalar"


def test_mixed_rader_alignment_siblings():
    caps = HardwareCapabilities(warp_size=32, supports_tle_smem=True,
                                max_shared_memory_bytes=160 * 1024, register_file_bytes_per_thread=256)
    spec = TransformSpec("prime_rader", 1009, dtype="complex128", conv_length=1008)
    paired = artifact(spec, caps)
    scalar = artifact(spec, caps, io_mode="scalar")
    assert paired.config == replace(scalar.config, io_mode="interleaved_pair")
    assert paired.signature.startswith("*fp64:16,*fp64:16,")
    assert ":16" not in scalar.signature
    factors = prime_cooperative_radices(caps, spec)
    assert math.prod(factors) == spec.conv_length and factors[-1] % 2 == 1


@pytest.mark.parametrize("kind", ["bluestein_prepare_row", "bluestein_finish_row"])
@pytest.mark.parametrize("batch", [2, 3])
def test_natural_convolution_rows(kind, batch):
    # One full group and one incomplete group exercise both rectangular
    # grid mappings. Neither the input nor the chirp is padded in memory.
    rows, cols = 512, 16
    m, n = rows * cols, rows * cols // 2 - 29
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True,
                                register_file_bytes_per_thread=128, max_shared_memory_bytes=65536)
    spec = TransformSpec(kind, n, conv_length=m, n1=rows, n2=cols, batch_hint=batch)
    kernel = artifact(spec, caps)
    assert kernel.config.packed_register_exchange and not kernel.config.prime_digit_order
    rng = np.random.default_rng(121)
    stride = n + 5
    data = rng.normal(size=(batch, stride)) + 1j * rng.normal(size=(batch, stride))
    chirp = np.exp(-1j * np.pi * (np.arange(n) ** 2 % (2 * n)) / n)
    angle = -2j * np.pi / m
    twiddle = np.exp(angle * np.outer(np.arange(rows), np.arange(cols)))
    fft = np.fft.fft(np.pad(data[:, :n] * chirp, ((0, 0), (0, m - n))).reshape(batch, rows, cols), axis=1)
    prepare = kind == "bluestein_prepare_row"
    if prepare:
        source, expected = data, (fft * twiddle).reshape(batch, m)
    else:
        source = fft
        expected = (np.fft.ifft(fft, axis=1) * rows).reshape(batch, m)[:, :n] * chirp

    def pointer(x):
        return _SimPointer(np.asarray(x, dtype=np.complex64).ravel().view(np.float32).tolist())

    output = pointer(np.full((batch, m if prepare else stride), 199. + 3j))
    grid = (cols // kernel.config.batch_pack, batch, 1)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, grid, pointer(source), output,
                          pointer(np.exp(angle * cols * np.arange(rows))), pointer(chirp),
                          pointer([]), pointer(twiddle), batch, stride, stride)
    actual = np.asarray(output.buf, dtype=np.float32).view(np.complex64).reshape(batch, -1)
    np.testing.assert_array_equal(actual[:, expected.shape[1]:], 199. + 3j)
    np.testing.assert_allclose(actual[:, :expected.shape[1]], expected, rtol=5e-5, atol=5e-4)


def test_natural_convolution_rows_respect_capacity_and_endpoints():
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, multiprocessor_count=80,
                                register_file_bytes_per_thread=128, max_shared_memory_bytes=65536)
    spec = TransformSpec("bluestein_prepare_row", 400009, conv_length=1 << 20, n1=1024, n2=1024,
                         batch_hint=64)
    row, previous = plan_axis_candidates(caps, spec, "slice4", max_candidates=2)
    assert row.batch_pack * spec.n1 * spec.complex_bytes == caps.max_shared_memory_bytes
    assert row.num_warps * caps.warp_size == caps.max_threads_per_block
    assert row.packed_register_exchange and not row.prime_digit_order
    assert previous == select_config(caps, spec, mode="fallback")
    assert previous.prime_digit_order
    for hardware in (replace(caps, warp_size=32), replace(caps, max_shared_memory_bytes=32768),
                     replace(caps, max_threads_per_block=512), replace(caps, supports_packed_u64_io=False)):
        assert "_row_stockham_" not in artifact(spec, hardware).kernel_name
    pitched = replace(spec, input_axis=AxisLayout(64, 64, 64 * spec.length, transposed=True))
    assert "_row_stockham_" not in artifact(pitched, caps).kernel_name
    with pytest.raises(ValueError):
        generate_kernel(pitched, row, caps)
    column = replace(spec, kind="bluestein_pointwise_col")
    assert select_config(caps, column, mode="slice4") == select_config(caps, column, mode="fallback")
