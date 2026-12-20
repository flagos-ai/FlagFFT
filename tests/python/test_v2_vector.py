"""Exercise portable vector FFT selection and generated code with independent oracles."""

import ast
import hashlib
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from v2_device_fixtures import device_fixture

from flagfft_codegen.v2 import (
    HardwareCapabilities,
    TransformSpec,
    capabilities_from_device,
    enumerate_configs,
    generate_kernel,
    select_config,
)
from flagfft_codegen.v2.config import AxisLayout, validate_config
import test_v2_unified_generator as simulator
from test_v2_unified_generator import _SimPointer, _SimTensor, _run_simulated_kernel


VECTOR = HardwareCapabilities(
    warp_size=1, max_shared_memory_bytes=192 * 1024, multiprocessor_count=40,
    supports_packed_u64_io=False, supports_fp64=False,
)


def _roots(artifact, direction, *, cross=False):
    sign = 1 if direction == "inverse" else -1
    prefix = artifact.vector_root_prefix
    values = []
    partitions = artifact.blocks_per_transform
    if partitions > 1:
        width = artifact.vector_root_axes[0]
        for residue in range(partitions):
            for slab in range(partitions):
                j = slab * width + np.arange(width)
                tile = np.exp(sign * 2j * np.pi * residue * j / (width * partitions))
                values.extend(tile.real)
                values.extend(tile.imag)
    if prefix:
        values.extend(np.exp(sign * 2j * np.pi * np.arange(prefix) / prefix).view(np.float64))
    for axis in artifact.vector_root_axes:
        span = axis
        while span >= 8:
            for power in range(1, 4):
                tile = np.exp(sign * 2j * np.pi * power * np.arange(span // 4) / span)
                values.extend(tile.real)
                values.extend(tile.imag)
            span //= 4
    if cross:
        a, b = artifact.vector_root_axes
        phase = np.arange(b)[:, None] * np.arange(a)[None, :]
        tile = np.exp(sign * 2j * np.pi * phase / (a * b)).ravel()
        values.extend(tile.real)
        values.extend(tile.imag)
    return _SimPointer(values)


@pytest.mark.parametrize("algorithm", ["vector_radix4", "vector_ct2d"])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_vector_natural_order_padded_batches(algorithm, direction):
    n, batch, distance = 128, 3, 135
    spec = TransformSpec("leaf_c2c", n, direction, batch_hint=64)
    cfg = select_config(VECTOR, spec, overrides={"algorithm": algorithm, "batch_pack": 2})
    artifact = generate_kernel(spec, cfg, VECTOR)
    rng = np.random.default_rng(254)
    signal = rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))
    src = np.full((batch, distance), 41 + 29j)
    src[:, :n] = signal
    dst = list(src.ravel().view(np.float64))
    ptr = _SimPointer(dst)
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, (math.ceil(batch / cfg.batch_pack), 1, 1),
        ptr, ptr, _roots(artifact, direction, cross=algorithm == "vector_ct2d"), batch, distance, distance,
    )
    actual = np.asarray(dst).view(np.complex128).reshape(batch, distance)
    expected = np.fft.fft(signal) if direction == "forward" else n * np.fft.ifft(signal)
    np.testing.assert_allclose(actual[:, :n], expected, atol=1e-12)
    np.testing.assert_array_equal(actual[:, n:], src[:, n:])


@pytest.mark.parametrize("radix", [13, 17, 19])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_resident_dif_butterfly_matches_natural_order(radix, direction):
    lanes = 5
    n = radix * lanes
    spec = TransformSpec("stockham_stage", n, direction, stage_radix=radix, stage_span=1,
                         vector_dif_layout="sample", vector_dif_resident=True)
    cfg = select_config(VECTOR, spec)
    artifact = generate_kernel(spec, cfg, VECTOR)
    rng = np.random.default_rng(377)
    signal = rng.normal(size=(radix, lanes)) + 1j * rng.normal(size=(radix, lanes))
    sign = -1 if direction == "forward" else 1
    phases = np.exp(sign * 2j * np.pi * np.arange(radix)[:, None] * np.arange(lanes) / n)
    roots = np.stack((phases[1:].real, phases[1:].imag), axis=1).ravel()
    dst = [0.0] * (2 * n) + [101.0] * 4
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (math.ceil(lanes / cfg.block_size), 1, 1),
                          _SimPointer(list(signal.ravel().view(np.float64))), _SimPointer(dst),
                          _SimPointer(list(roots)), 1, n, n)
    expected = np.fft.fft(signal, axis=0) if direction == "forward" else radix * np.fft.ifft(signal, axis=0)
    actual = (np.array(dst[:n]) + 1j * np.array(dst[n:2 * n])).reshape(radix, lanes)
    np.testing.assert_allclose(actual, expected * phases, atol=1e-12)
    assert dst[2 * n:] == [101.0] * 4


@pytest.mark.parametrize("alignment", [0, 1, 6])
def test_cyclic_chirp_finish_preserves_planes_and_output_guards(alignment):
    class Output(_SimPointer):
        def to(self, dtype):
            assert dtype == "u64"
            return _SimTensor([4 * alignment], (), dtype)

        def __add__(self, other):
            return super().__add__(other + self.offset)

    outer, width, n, m, batch = 4, 5, 17, 64, 2
    rows = outer * width
    spec = TransformSpec("bluestein_finish", n, "inverse", conv_length=m, batch_hint=rows,
                         bluestein_chirp_table=True, bluestein_flat_complex_finish=True,
                         bluestein_cyclic_finish_outer=outer, output_axis=AxisLayout(rows, n, rows * n))
    cfg = select_config(VECTOR, spec)
    artifact = generate_kernel(spec, cfg, VECTOR)
    rng = np.random.default_rng(281)
    convolved = rng.normal(size=(batch, width, outer, m)) + 1j * rng.normal(size=(batch, width, outer, m))
    chirp = np.exp(1j * np.pi * np.arange(n) ** 2 / n)
    size = 2 * batch * rows * n
    dst = [101.0] * (size + 8)
    _run_simulated_kernel(artifact.source, artifact.kernel_name,
                          (math.ceil((size + alignment) / (2 * cfg.block_size)), 1, 1),
                          _SimPointer(list(convolved.ravel().view(np.float64))), Output(dst, offset=4),
                          _SimPointer(list(chirp.view(np.float64))), batch * rows, m, n)
    actual = np.array(dst[4:-4]).view(np.complex128).reshape(batch, outer, n, width)
    expected = (convolved[..., :n] * chirp / m).transpose(0, 2, 3, 1)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert dst[:4] == dst[-4:] == [101.0] * 4


def test_rotated_real_leaf_writes_only_transposed_hermitian_bins(monkeypatch):
    def slices(offsets, sizes, steps):
        return tuple(slice(offset, offset + size * step, step)
                     for offset, size, step in zip(offsets, sizes, steps, strict=True))

    def extract(value, offsets, sizes, steps):
        part = np.array(value.data).reshape(value.shape)[slices(offsets, sizes, steps)]
        return _SimTensor(part.ravel().tolist(), part.shape, value.dtype)

    def insert(value, part, offsets, sizes, steps):
        result = np.array(value.data).reshape(value.shape)
        result[slices(offsets, sizes, steps)] = np.array(part.data).reshape(part.shape)
        return _SimTensor(result.ravel().tolist(), result.shape, value.dtype)

    make_triton = simulator._make_fake_triton

    def with_slices(pid):
        modules = make_triton(pid)
        modules["triton.experimental.tle.language"].dsa = SimpleNamespace(extract_slice=extract, insert_slice=insert)
        return modules

    monkeypatch.setattr(simulator, "_make_fake_triton", with_slices)
    n, rows, batch = 32, 12, 2
    width = n // 2 + 1
    spec = TransformSpec("leaf_c2c", n, batch_hint=rows * batch, real_boundary="packed_r2c_direct",
                         vector_structured_axis=True, input_axis=AxisLayout(rows, n, rows * n),
                         output_axis=AxisLayout(rows, rows, rows * width, True))
    cfg = select_config(VECTOR, spec)
    artifact = generate_kernel(spec, cfg, VECTOR)
    assert cfg.io_mode == "vector_interleaved" and cfg.leaf_pack > 1
    signal = np.random.default_rng(176).normal(size=(batch, rows, n))
    dst = [101.0] * (2 * batch * rows * width + 4)
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (batch * rows // cfg.leaf_pack, 1, 1),
                          _SimPointer(signal.ravel().tolist()), _SimPointer(dst), _roots(artifact, "forward"),
                          batch * rows, n, width)
    actual = np.array(dst[:-4]).view(np.complex128).reshape(batch, width, rows)
    np.testing.assert_allclose(actual, np.fft.rfft(signal).transpose(0, 2, 1), atol=1e-12)
    assert dst[-4:] == [101.0] * 4


@pytest.mark.parametrize("shape", [(8, 4), (4, 8, 2), (1, 8, 2)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_fused_tensor_transforms_distinct_axes_in_place(shape, direction):
    n = math.prod(shape)
    spec = TransformSpec("fused_tensor", n, direction,
                         n0=shape[0] if len(shape) == 3 else 0, n1=shape[-2], n2=shape[-1])
    cfg = select_config(VECTOR, spec, mode="slice4")
    artifact = generate_kernel(spec, cfg, VECTOR)
    rng = np.random.default_rng(724)
    signal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    dst = list(signal.ravel().view(np.float64)) + [101, 101]
    ptr = _SimPointer(dst)
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, (1, 1, 1),
        ptr, ptr, _roots(artifact, direction), 1, n + 1, n + 1,
    )
    actual = np.asarray(dst[:-2]).view(np.complex128).reshape(shape)
    expected = np.fft.fftn(signal) if direction == "forward" else n * np.fft.ifftn(signal)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert dst[-2:] == [101, 101]


def test_fused_tensor_frequency_partitions_cover_each_output_once():
    shape = (8, 4, 16)
    n = math.prod(shape)
    spec = TransformSpec("fused_tensor", n, n0=shape[0], n1=shape[1], n2=shape[2])
    caps = replace(VECTOR, multiprocessor_count=64)
    artifact = generate_kernel(spec, select_config(caps, spec), caps)
    assert artifact.blocks_per_transform > 1
    rng = np.random.default_rng(462)
    signal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    src = _SimPointer(list(signal.ravel().view(np.float64)))
    dst = [173.0] * (2 * (n + 1))
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, (artifact.blocks_per_transform, 1, 1),
        src, _SimPointer(dst), _roots(artifact, "forward"), 1, n, n + 1,
    )
    actual = np.asarray(dst[:-2]).view(np.complex128).reshape(shape)
    np.testing.assert_allclose(actual, np.fft.fftn(signal), atol=1e-12)
    assert dst[-2:] == [173, 173]


@pytest.mark.parametrize("shape", [(8, 16), (4, 8, 16)])
@pytest.mark.parametrize("shared,wave", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_simt_fused_tensor(shape, shared, wave, direction):
    caps = HardwareCapabilities(
        supports_tle_smem=shared, supports_smem_swizzle=shared, supports_wave_gather=wave,
    )
    rng = np.random.default_rng(7612)
    signal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    n = math.prod(shape)
    spec = TransformSpec("fused_tensor", n, direction,
                         n0=shape[0] if len(shape) == 3 else 0, n1=shape[-2], n2=shape[-1])
    expected = np.fft.fftn(signal) if direction == "forward" else n * np.fft.ifftn(signal)
    candidates = enumerate_configs(caps, spec)
    assert {cfg.exchange for cfg in candidates} == ({"register_permute", "wave_gather"} if wave else {"register_permute"})
    assert not any(cfg.swizzle_smem for cfg in candidates)
    assert candidates[0].tile_size == (4 if len(shape) == 3 else 1)
    if shared:
        with pytest.raises(ValueError, match="tle_smem exchange requires a coop_smem leaf"):
            validate_config(caps, spec, replace(candidates[0], exchange="tle_smem"))
    for cfg in candidates:
        artifact = generate_kernel(spec, cfg, caps)
        blocks = artifact.blocks_per_transform
        if len(shape) == 2:
            assert blocks == 1
        if cfg.io_mode == "packed_u64":
            src = list(signal.astype(np.complex64).ravel().view(np.float32)) + [173., 173.]
            dst = [173.] * (2 * (n + 1))
            _run_simulated_kernel(
                artifact.source, artifact.kernel_name, (blocks, 1, 1),
                _SimPointer(src), _SimPointer(dst), _roots(artifact, direction), 1, n, n,
            )
            actual = np.asarray(dst[:-2], dtype=np.float32).view(np.complex64).reshape(shape)
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)
            assert dst[-2:] == [173., 173.]
            continue
        dst = [173.] * (2 * (n + 2))
        src = [173., 173.] + list(signal.ravel().view(np.float64)) + [173., 173.]
        _run_simulated_kernel(
            artifact.source, artifact.kernel_name, (blocks, 1, 1),
            _SimPointer(src) + 2, _SimPointer(dst) + 2, _roots(artifact, direction), 1, n, n,
        )
        np.testing.assert_allclose(np.asarray(dst[2:-2]).view(np.complex128).reshape(shape), expected, atol=1e-12)
        assert dst[:2] == dst[-2:] == [173., 173.]
        if blocks == 1:
            ptr = _SimPointer(src) + 2
            _run_simulated_kernel(
                artifact.source, artifact.kernel_name, (1, 1, 1), ptr, ptr,
                _roots(artifact, direction), 1, n, n,
            )
            np.testing.assert_allclose(src, dst, atol=1e-12)


def test_vector_enumeration_and_resource_bounds():
    short = TransformSpec("leaf_c2c", 64, batch_hint=32)
    short_candidates = enumerate_configs(VECTOR, short, max_candidates=3)
    assert (short_candidates[0].algorithm, short_candidates[0].io_mode) == ("dif_register", "vector_interleaved")
    assert any(cfg.io_mode == "scalar" for cfg in short_candidates)

    spec = TransformSpec("leaf_c2c", 512, batch_hint=64)
    candidates = enumerate_configs(VECTOR, spec, mode="slice4")
    assert candidates[0].algorithm == "vector_ct2d"
    assert {cfg.algorithm for cfg in candidates} >= {"vector_ct2d", "vector_radix4"}
    cfg = candidates[0]
    assert cfg.io_mode == "vector_interleaved"
    assert cfg.batch_pack > 1
    assert select_config(replace(VECTOR, multiprocessor_count=128), spec).batch_pack < cfg.batch_pack
    for io_mode in (cfg.io_mode, "scalar"):
        with pytest.raises(ValueError, match="resource budget"):
            validate_config(VECTOR, spec, replace(cfg, io_mode=io_mode, batch_pack=2 * cfg.batch_pack))
    for caps in (replace(VECTOR, supports_packed_u64_io=True), HardwareCapabilities()):
        with pytest.raises(ValueError, match="FP32 vector FFT"):
            validate_config(caps, spec, cfg)

    tensor = TransformSpec("fused_tensor", 2048, n1=32, n2=64)
    assert enumerate_configs(VECTOR, tensor, mode="slice4")[0].algorithm == "fused_tensor"
    with pytest.raises(ValueError, match="budget"):
        select_config(replace(VECTOR, max_shared_memory_bytes=4 * 1024), tensor)


@pytest.mark.parametrize("supports_matrix_unit", [False, True])
def test_vector_generation_uses_standard_operations(supports_matrix_unit):
    caps = replace(VECTOR, supports_matrix_unit=supports_matrix_unit)
    for spec in (TransformSpec("leaf_c2c", 512, batch_hint=16),
                 TransformSpec("fused_tensor", 512, n0=4, n1=16, n2=8)):
        artifact = generate_kernel(spec, select_config(caps, spec), caps)
        tree = ast.parse(artifact.source)
        assert not any(isinstance(node, ast.Name) and node.id == "al" for node in ast.walk(tree))
        assert all(
            node.module == "triton.language"
            for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        )
        calls = {
            node.func.attr for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl"
        }
        assert {"load", "store", "arange", "reshape", "split", "join", "permute"} <= calls
        assert calls <= {
            "load", "store", "arange", "reshape", "split", "join", "permute",
            "program_id", "broadcast_to", "trans", "zeros",
        }


@pytest.mark.parametrize("profile,sha256", [
    ("cuda", "f143eb686ff7406fcd400f8858b63aba5a309b37756e6517ebc0955927ad77c7"),
    ("hcu", "f143eb686ff7406fcd400f8858b63aba5a309b37756e6517ebc0955927ad77c7"),
    ("generic", "5f1e7a7856280d4ad564937b3995aac14d2af2c397746b62f27e196e162ee839"),
])
def test_simt_source_unchanged(profile, sha256, monkeypatch):
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "off")
    spec = TransformSpec("leaf_c2c", 1024, batch_hint=64)
    device = {} if profile == "generic" else device_fixture(profile)
    caps = capabilities_from_device(device)
    artifact = generate_kernel(spec, select_config(caps, spec), caps)
    assert hashlib.sha256(artifact.source.encode()).hexdigest() == sha256


@pytest.mark.parametrize("length,packs", [(64, {1, 2, 4, 8}), (256, {1, 2, 4, 8}), (1024, {1, 2})])
def test_vector_batch_sweep_respects_local_capacity(length, packs):
    spec = TransformSpec("leaf_c2c", length, batch_hint=32)
    configs = enumerate_configs(VECTOR, spec, max_candidates=32)
    base = configs[0]
    assert {c.batch_pack for c in configs if c == replace(base, batch_pack=c.batch_pack)} == packs
    with pytest.raises(ValueError, match="resource budget"):
        validate_config(VECTOR, spec, replace(base, batch_pack=2 * (2048 // length)))


@pytest.mark.parametrize("layout", ["fourstep_row", "fourstep_col"])
def test_vector_inner_pack_sweep(layout):
    spec = TransformSpec("leaf_c2c", 128, n1=128, n2=128, io_layout=layout, batch_hint=128)
    configs = enumerate_configs(VECTOR, spec, max_candidates=32)
    assert {4, 8, 16} <= {c.inner_pack for c in configs}
    with pytest.raises(ValueError, match="resource budget"):
        validate_config(VECTOR, spec, replace(configs[0], inner_pack=32))


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("pack", [1, 2, 4, 8])
@pytest.mark.parametrize("padding", [0, 2])
def test_prefetched_direct_pairs(direction, pack, padding):
    n, width, batch = 23, 32, 5
    pitch = n + padding
    spec = TransformSpec("prime_direct", n, direction, batch_hint=8)
    configs = enumerate_configs(VECTOR, spec, max_candidates=32)
    cfg = next(c for c in configs if c.algorithm == "prefetched_direct" and c.batch_pack == pack)
    artifact = generate_kernel(spec, cfg, VECTOR)
    rng = np.random.default_rng(268)
    signal = rng.normal(size=(batch, pitch)) + 1j * rng.normal(size=(batch, pitch))
    actual = list(signal.ravel().view(np.float64))
    sign = -1 if direction == "forward" else 1
    phase = sign * 2j * np.pi * np.arange(width)[:, None] * np.arange(width)[None, :] / n
    roots = np.exp(phase)
    table = _SimPointer(np.concatenate((roots.real.ravel(), roots.imag.ravel())))
    args = _SimPointer(actual), _SimPointer(actual), table, batch, pitch, pitch, 0
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (math.ceil(batch / pack), 1, 1), *args)
    actual = np.asarray(actual).view(np.complex128).reshape(batch, pitch)
    fft = np.fft.fft if direction == "forward" else lambda x: n * np.fft.ifft(x)
    np.testing.assert_allclose(actual[:, :n], fft(signal[:, :n]), atol=1e-12)
    np.testing.assert_array_equal(actual[:, n:], signal[:, n:])


@pytest.mark.parametrize("boundary", ["packed_r2c", "packed_c2r"])
@pytest.mark.parametrize("pack", [1, 2, 4, 8])
def test_vector_half_real_in_place(boundary, pack):
    n, batch = 256, 3
    inverse = boundary == "packed_c2r"
    direction = "inverse" if inverse else "forward"
    spec = TransformSpec("leaf_c2c", n // 2, direction, real_boundary=boundary, batch_hint=8)
    cfg = next(c for c in enumerate_configs(VECTOR, spec, max_candidates=32)
               if c.algorithm == "vector_ct2d" and c.batch_pack == pack and c.twiddle_mode == "table")
    artifact = generate_kernel(spec, cfg, VECTOR)
    assert artifact.metadata("kernel.py")["vector_root_prefix"] == n
    signal = np.random.default_rng(591).normal(size=(batch, n))
    spectrum = np.fft.rfft(signal)
    # Include the real transform's padded complex slot and additional guard words.
    distance = n + 4
    expected = spectrum.view(np.float64) if not inverse else n * signal
    original = np.full((batch, distance), 173.0)
    source = spectrum.view(np.float64) if inverse else signal
    original[:, :source.shape[1]] = source
    data = list(original.ravel())
    ptr = _SimPointer(data)
    pitches = (distance // 2, distance) if inverse else (distance, distance // 2)
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, (math.ceil(batch / pack), 1, 1),
        ptr, ptr, _roots(artifact, direction, cross=True), batch, *pitches,
    )
    actual = np.asarray(data).reshape(batch, distance)
    np.testing.assert_allclose(actual[:, :expected.shape[1]], expected, atol=1e-12)
    np.testing.assert_array_equal(actual[:, expected.shape[1]:], original[:, expected.shape[1]:])


def test_resident_vector_ct2d_recurrence():
    n = 2048
    spec = TransformSpec("leaf_c2c", n)
    base = select_config(VECTOR, spec)
    assert base.algorithm == "vector_ct2d" and base.batch_pack == 1
    cfg = replace(base, twiddle_mode="table_recurrence")
    artifact = generate_kernel(spec, cfg, VECTOR)
    signal = np.random.default_rng(818).normal(size=2 * n)
    out = list(np.zeros(2 * n))
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (1, 1, 1),
                          _SimPointer(signal), _SimPointer(out), _roots(artifact, "forward", cross=True), 1, n, n)
    np.testing.assert_allclose(np.asarray(out).view(np.complex128),
                               np.fft.fft(signal.view(np.complex128)), atol=1e-12)
    with pytest.raises(ValueError, match="resource budget"):
        validate_config(replace(VECTOR, max_shared_memory_bytes=192 * 1024 - 1), spec, cfg)


@pytest.mark.parametrize("slabs", [1, 2, 4])
def test_vector_tensor_partition_reduction(slabs):
    shape = (8, 8, 8)
    n = math.prod(shape)
    spec = TransformSpec("fused_tensor", n, "inverse", n0=shape[0], n1=shape[1], n2=shape[2])
    configs = enumerate_configs(VECTOR, spec, max_candidates=32)
    assert {n // c.block_size for c in configs} == {1, 2, 4, 8}
    cfg = next(c for c in configs if c.tile_size == slabs and c.block_size == n // 4)
    artifact = generate_kernel(spec, cfg, VECTOR)
    signal = np.random.default_rng(831).normal(size=(n, 2)).ravel()
    out = [173.0] * (2 * n + 2)
    _run_simulated_kernel(artifact.source, artifact.kernel_name, (4, 1, 1),
                          _SimPointer(signal), _SimPointer(out), _roots(artifact, "inverse"), 1, n, n)
    np.testing.assert_allclose(np.asarray(out[:-2]).view(np.complex128).reshape(shape),
                               n * np.fft.ifftn(signal.view(np.complex128).reshape(shape)), atol=1e-12)
    assert out[-2:] == [173.0, 173.0]
    with pytest.raises(ValueError, match="resource budget"):
        validate_config(VECTOR, spec, replace(cfg, tile_size=8))


@pytest.mark.parametrize("pack", [4, 8, 16])
def test_fourstep_row_carries_contiguous_twiddles(pack):
    a, b = 64, 32
    spec = TransformSpec("leaf_c2c", a, n1=a, n2=b, io_layout="fourstep_row", batch_hint=b)
    cfg = select_config(VECTOR, spec, overrides={"algorithm": "vector_radix4", "inner_pack": pack})
    artifact = generate_kernel(spec, cfg, VECTOR)
    rng = np.random.default_rng(1204)
    signal = rng.normal(size=(a, b)) + 1j * rng.normal(size=(a, b))
    phase = np.exp(-2j * np.pi * np.arange(a)[:, None] * np.arange(b)[None, :] / (a * b))
    out = [173.] * (2 * a * b + 2)
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, (b // pack, 1, 1),
        _SimPointer(list(signal.ravel().view(np.float64))), _SimPointer(out),
        _roots(artifact, "forward"), _SimPointer(list(phase.ravel().view(np.float64))),
        b, a * b, a * b,
    )
    np.testing.assert_allclose(np.asarray(out[:-2]).view(np.complex128).reshape(a, b),
                               np.fft.fft(signal, axis=0) * phase, atol=1e-12)
    assert out[-2:] == [173., 173.]
