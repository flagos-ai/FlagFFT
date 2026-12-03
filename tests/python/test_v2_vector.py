"""Exercise portable vector FFT selection and generated code with independent oracles."""

import ast
import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest

from flagfft_codegen.v2 import (
    HardwareCapabilities,
    TransformSpec,
    capabilities_from_device,
    enumerate_configs,
    generate_kernel,
    select_config,
)
from flagfft_codegen.v2.config import validate_config
from test_v2_unified_generator import _SimPointer, _run_simulated_kernel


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
    with pytest.raises(ValueError, match="resource budget"):
        validate_config(VECTOR, spec, replace(cfg, batch_pack=2 * cfg.batch_pack))
    for caps in (replace(VECTOR, supports_packed_u64_io=True), HardwareCapabilities()):
        with pytest.raises(ValueError, match="FP32 vector FFT"):
            validate_config(caps, spec, cfg)

    tensor = TransformSpec("fused_tensor", 2048, n1=32, n2=64)
    assert enumerate_configs(VECTOR, tensor, mode="slice4")[0].algorithm == "fused_tensor"
    with pytest.raises(ValueError, match="budget"):
        select_config(replace(VECTOR, max_shared_memory_bytes=32 * 1024), tensor)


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
    caps = capabilities_from_device({"backend": profile})
    artifact = generate_kernel(spec, select_config(caps, spec), caps)
    assert hashlib.sha256(artifact.source.encode()).hexdigest() == sha256
