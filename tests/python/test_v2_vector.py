"""Exercise portable vector FFT selection and generated code with independent oracles."""

import ast
import hashlib
import math
from dataclasses import replace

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
                if artifact.vector_expanded_roots:
                    trailing = axis if artifact.config.algorithm == "fused_tensor" else artifact.batch_per_block
                    if artifact.config.algorithm == "vector_ct2d":
                        trailing = math.prod(artifact.vector_root_axes) // axis
                    tile = np.tile(np.repeat(tile, trailing), axis // span)
                values.extend(tile.real)
                values.extend(tile.imag)
            span //= 4
    if cross:
        a, b = artifact.vector_root_axes
        phase = np.arange(b)[:, None] * np.arange(a)[None, :]
        if artifact.vector_expanded_roots:
            phase = phase.T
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


@pytest.mark.parametrize("n, batch", [(1024, 9), (1112, 9), (512, 5)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_packed_fourstep_vector_pairs(n, batch, direction):
    # A partial batch group and a partial frequency tile are independent.
    caps = replace(VECTOR, multiprocessor_count=2, max_shared_memory_bytes=12 * 1024)
    inverse = direction == "inverse"
    half = n // 2
    spec = TransformSpec("packed_c2r_preprocess" if inverse else "packed_r2c_postprocess",
                         n, direction, batch_hint=batch, packed_vector_dif_boundary=True,
                         vector_real_boundary=True, preflight_launch=True)
    cfg = select_config(caps, spec)
    kernel = generate_kernel(spec, cfg, caps)
    assert kernel.batch_per_block == (8 if batch > 8 else 4)
    assert kernel.vector_expanded_roots
    assert ("mid = tl.load" in kernel.source) == (half % (2 * cfg.block_size) == 0)
    sparse = replace(spec, batch_hint=1)
    assert select_config(caps, sparse).batch_pack == 1
    rng = np.random.default_rng(1234)
    if inverse:
        # Nonzero imaginary endpoints must be ignored.
        src = rng.normal(size=(batch, half + 1)) + 1j * rng.normal(size=(batch, half + 1))
        expected = np.fft.irfft(src) * n
    else:
        signal = rng.normal(size=(batch, n))
        src = np.fft.fft(signal.view(np.complex128))
        expected = np.fft.rfft(signal)
    roots = np.exp((1 if inverse else -1) * 2j * np.pi * np.arange(half) / n)
    if kernel.vector_expanded_roots:
        extent = math.ceil((half // 2) / cfg.block_size) * cfg.block_size
        wr = np.repeat(roots.real[:extent], 2) * np.tile([-1, 1] if inverse else [1, -1], extent)
        wi = -np.repeat(np.sin(2 * np.pi * np.arange(extent) / n), 2)
        roots = np.concatenate([wr, wi])
    width = half if inverse else half + 1
    output = [math.nan] * (2 * batch * width)
    grid = (math.ceil((half // 2) / cfg.block_size), math.ceil(batch / kernel.batch_per_block), 1)
    _run_simulated_kernel(
        kernel.source, kernel.kernel_name, grid,
        _SimPointer(src.ravel().view(np.float64)), _SimPointer(output),
        _SimPointer(roots.view(np.float64)), batch, src.shape[1], width,
    )
    actual = np.asarray(output).view(np.complex128).reshape(batch, width)
    if inverse:
        actual = (np.fft.ifft(actual) * half).view(np.float64)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-11)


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


@pytest.mark.parametrize("partitions,slabs", [(1, 1), (4, 1), (4, 4)])
def test_fused_inverse_tensor_expands_hermitian_axes(partitions, slabs):
    shape = (4, 8, 8)
    n = math.prod(shape)
    caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256,
                                supports_tle_smem=False, supports_wave_gather=False)
    spec = TransformSpec("fused_tensor", n, "inverse", "complex128",
                         n0=shape[0], n1=shape[1], n2=shape[2], tensor_real_inverse=True)
    cfg = replace(select_config(caps, spec), block_size=n // partitions,
                  tile_size=slabs, num_warps=1)
    artifact = generate_kernel(spec, cfg, caps)
    rng = np.random.default_rng(417)
    signal = rng.normal(size=(2, *shape))
    spectrum = np.fft.rfftn(signal, axes=(-3, -2, -1)).reshape(2, -1)
    in_dist = spectrum.shape[1] + 1
    src = np.zeros((2, in_dist), dtype=np.complex128)
    src[:, :spectrum.shape[1]] = spectrum
    dst = [173.] * (2 * (n + 1))
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, (2 * partitions, 1, 1),
        _SimPointer(src.ravel().view(np.float64).tolist(), "f64"), _SimPointer(dst, "f64"),
        _roots(artifact, "inverse"), 2, in_dist, n + 1,
    )
    actual = np.asarray(dst).reshape(2, n + 1)
    np.testing.assert_allclose(actual[:, :n], n * signal.reshape(2, n), atol=2e-12)
    np.testing.assert_array_equal(actual[:, n], 173.)


def test_fused_inverse_planes_transform_only_exterior_axes():
    shape = (4, 8)
    columns, batch = 5, 2
    n = math.prod(shape)
    dist = n * columns + 1
    caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256,
                                supports_tle_smem=False, supports_wave_gather=False)
    spec = TransformSpec("fused_tensor", n, "inverse", "complex128",
                         n1=shape[0], n2=shape[1], tensor_plane_columns=columns)
    artifact = generate_kernel(spec, select_config(caps, spec), caps)
    rng = np.random.default_rng(417)
    signal = rng.normal(size=(batch, *shape, columns)) + 1j * rng.normal(size=(batch, *shape, columns))
    src = np.zeros((batch, dist), dtype=np.complex128)
    src[:, :-1] = signal.reshape(batch, -1)
    dst = [173.] * (2 * batch * dist)
    grid = (batch * columns, 1, 1)
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, grid,
        _SimPointer(src.ravel().view(np.float64).tolist(), "f64"), _SimPointer(dst, "f64"),
        _roots(artifact, "inverse"), batch * columns, dist, dist,
    )
    actual = np.asarray(dst).view(np.complex128).reshape(batch, dist)
    expected = n * np.fft.ifftn(signal, axes=(1, 2)).reshape(batch, -1)
    np.testing.assert_allclose(actual[:, :-1], expected, atol=2e-12)
    np.testing.assert_array_equal(actual[:, -1], 173. + 173.j)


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
@pytest.mark.parametrize("pack", [1, 2, 4, 8, None])
def test_vector_half_real_in_place(boundary, pack):
    n, batch = (1024 if pack is None else 256), 3
    inverse = boundary == "packed_c2r"
    direction = "inverse" if inverse else "forward"
    spec = TransformSpec("leaf_c2c", n // 2, direction, real_boundary=boundary, batch_hint=8)
    if pack is None:
        spec = replace(spec, vector_structured_axis=True, vector_expanded_roots=True, batch_hint=64)
        cfg = select_config(VECTOR, spec)
        pack = 1
        assert cfg.batch_pack == pack and cfg.algorithm == "vector_ct2d"
    else:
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


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("batch", [1, 7])
@pytest.mark.parametrize("n,width", [(29, 32), (37, 64), (61, 64)])
def test_dense_vector_prime_complex(direction, batch, n, width):
    pitch = width + 1
    spec = TransformSpec("prime_direct", n, direction, batch_hint=batch)
    caps = replace(VECTOR, multiprocessor_count=4)
    kernel = generate_kernel(spec, select_config(caps, spec, mode="slice3"), caps)
    assert kernel.config.algorithm == "dense_direct" and kernel.requires_root_table
    assert kernel.batch_per_block == (1 if batch == 1 or width > 32 else 2)
    assert "tl.gather(" not in kernel.source
    if width > 32:
        assert kernel.source.count("tl.load(in_ptr") == 1
        assert kernel.source.count("tl.sum(") > 1
    rng = np.random.default_rng(703)
    signal = rng.normal(size=(batch, pitch)) + 1j * rng.normal(size=(batch, pitch))
    sign = 1 if direction == "inverse" else -1
    j = np.arange(n)
    roots = np.zeros((width, width), dtype=np.complex128)
    roots[:n, :n] = np.exp(sign * 2j * np.pi * (np.outer(j, j) % n) / n)
    matrix = np.zeros((2 * width, 2 * width))
    matrix[::2, ::2] = matrix[1::2, 1::2] = roots.real
    matrix[::2, 1::2], matrix[1::2, ::2] = -roots.imag, roots.imag
    table = _SimPointer(matrix.ravel().tolist())
    ptr = _SimPointer(signal.view(float).ravel().tolist())
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (math.ceil(batch / kernel.batch_per_block) + 1, 1, 1),
                          ptr, ptr, table, batch, pitch, pitch, 0)
    actual = np.array(ptr.buf).view(complex).reshape(signal.shape)
    expected = np.fft.fft(signal[:, :n]) if sign < 0 else n * np.fft.ifft(signal[:, :n])
    np.testing.assert_allclose(actual[:, :n], expected, atol=1e-12)
    np.testing.assert_array_equal(actual[:, n:], signal[:, n:])


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("real", [False, True])
def test_vector_cyclic_volume_boundary(inverse, real):
    n, lines = 32, 24
    bins = n // 2 + 1 if real else n
    rows = AxisLayout(lines, n, lines * n)
    columns = AxisLayout(lines, lines, lines * bins, transposed=True)
    direction = "inverse" if inverse else "forward"
    boundary = ("packed_c2r" if inverse else "packed_r2c_direct") if real else "none"
    spec = TransformSpec("leaf_c2c", n // 2 if real and inverse else n, direction,
                         real_boundary=boundary, batch_hint=2 * lines,
                         vector_structured_axis=True, vector_expanded_roots=True,
                         input_axis=columns if inverse else rows, output_axis=rows if inverse else columns)
    kernel = generate_kernel(spec, select_config(VECTOR, spec, mode="slice4"), VECTOR)
    assert kernel.vector_expanded_roots and kernel.batch_per_block == 8
    rng = np.random.default_rng(783)
    signal = rng.normal(size=(2, lines, n))
    if not real:
        signal = signal + 1j * rng.normal(size=signal.shape)
    spectrum = (np.fft.rfft if real else np.fft.fft)(signal).transpose(0, 2, 1).copy()
    if real and inverse:
        spectrum[:, (0, -1), :] += 3j
    source, expected = (spectrum, n * signal) if inverse else (signal, spectrum)
    result = _SimPointer([math.nan] * expected.view(float).size)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (2 * lines // kernel.batch_per_block + 1, 1, 1),
                          _SimPointer(source.view(float).ravel().tolist()), result,
                          _roots(kernel, direction), 2 * lines, 0, 0)
    np.testing.assert_allclose(result.buf, expected.view(float).ravel(), atol=1e-11)


def test_vector_volume_axis_requires_complete_tiles():
    from flagfft_codegen.v2.config import vector_volume_axis

    rows = AxisLayout(24, 32, 24 * 32)
    cols = AxisLayout(24, 24, 24 * 17, transposed=True)
    spec = TransformSpec("leaf_c2c", 32, "forward", input_axis=rows, output_axis=cols,
                         real_boundary="packed_r2c_direct", vector_structured_axis=True, vector_expanded_roots=True)
    assert vector_volume_axis(spec)
    assert not vector_volume_axis(replace(spec, output_axis=replace(cols, row_pitch=32, plane_pitch=32 * 17)))
    assert not vector_volume_axis(replace(spec, input_axis=replace(rows, row_pitch=34, plane_pitch=24 * 34)))
    assert not vector_volume_axis(replace(spec, vector_expanded_roots=False))


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_short_real_matrix_tile_budget(direction):
    caps = replace(VECTOR, supports_matrix_unit=True)
    boundary = "packed_c2r" if direction == "inverse" else "packed_r2c_direct"
    spec = TransformSpec("direct_dft", 40, direction, matrix_dft=True, matrix_dft_wide_rows=True,
                         real_boundary=boundary)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.batch_pack == cfg.tile_size == 64
    assert select_config(caps, replace(spec, length=72), mode="slice4").batch_pack < cfg.batch_pack
    smaller = replace(caps, max_shared_memory_bytes=128 * 1024)
    assert select_config(smaller, spec, mode="slice4").batch_pack < cfg.batch_pack
    with pytest.raises(ValueError):
        select_config(VECTOR, spec, mode="slice4")


@pytest.mark.parametrize("cols", [21, 37])
def test_table_rotation_short_rows_and_tail(cols):
    rows, batches = 71, 2
    size = rows * cols
    spec = TransformSpec("transpose3d", size, "forward", n0=1, n1=rows, n2=cols, perm="201",
                         tiled_transpose=True, vector_table_rotation=True)
    kernel = generate_kernel(spec, select_config(VECTOR, spec, mode="slice4"), VECTOR)
    tile = kernel.config.tile_size
    indices = np.arange(tile * tile * 2, dtype=np.int32).reshape(tile, tile, 2).transpose(1, 0, 2)
    table = _SimPointer(indices.copy().view(np.float32).ravel().tolist())
    src = np.arange(2 * batches * size, dtype=float).reshape(batches, rows, cols, 2)
    pitch = size + 3
    out = _SimPointer([-1.] * (2 * batches * pitch))
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, batches, 1),
                          _SimPointer(src.ravel().tolist()), out, table, batches, size, pitch)
    got = np.asarray(out.buf).reshape(batches, pitch, 2)
    np.testing.assert_array_equal(got[:, :size], src.transpose(0, 2, 1, 3).reshape(batches, size, 2))
    np.testing.assert_array_equal(got[:, size:], -1.)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("batch", [1, 3])
def test_fused_vector_square_strips(direction, batch):
    side = 32
    spec = TransformSpec("fused_tensor", side**2, direction, n0=1, n1=side, n2=side,
                         vector_structured_axis=True, batch_hint=batch)
    kernel = generate_kernel(spec, select_config(VECTOR, spec, mode="slice4"), VECTOR)
    assert kernel.vector_expanded_roots and "tl.trans(real_slab)" in kernel.source
    rng = np.random.default_rng(340)
    shape = (batch, side, side)
    signal = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    ptr = _SimPointer(signal.ravel().view(float).tolist() + [151., 151.])
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (batch, 1, 1),
                          ptr, ptr, _roots(kernel, direction), batch, side**2, side**2)
    expected = np.fft.fft2(signal) if direction == "forward" else side**2 * np.fft.ifft2(signal)
    np.testing.assert_allclose(np.array(ptr.buf[:-2]).view(complex).reshape(shape), expected, atol=1e-11)
    assert ptr.buf[-2:] == [151., 151.]


def test_vector_plane_distributes_one_plane_before_packing_more_rows():
    n, lines = 64, 128
    spec = TransformSpec("leaf_c2c", n, "forward", batch_hint=lines,
                         vector_structured_axis=True, vector_expanded_roots=True,
                         input_axis=AxisLayout(lines, n, n * lines),
                         output_axis=AxisLayout(lines, lines, n * lines, transposed=True))
    single = select_config(VECTOR, spec, mode="slice4")
    multi = select_config(VECTOR, replace(spec, batch_hint=4 * lines), mode="slice4")
    assert single.batch_pack == 8 and single.batch_pack < multi.batch_pack


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_fourstep_padded_power_bands(direction):
    caps = replace(VECTOR, supports_matrix_unit=True)
    band = 64
    n = 2 * band ** 3
    head = TransformSpec(
        "stockham_stage", n, direction, stage_span=1, stage_radix=band,
        vector_dif_layout="power_axis", vector_dif_plane_pitch=n + band * (2 * band + 8),
        vector_dif_row_padding=band, vector_dif_batch_group=16,
    )
    middle = replace(head, stage_span=band, vector_dif_batch_group=1)
    suffix = replace(head, stage_span=band ** 2, stage_radix=2 * band,
                     vector_dif_layout="matrix_suffix", vector_dif_previous_radix=band,
                     vector_dif_tile_hint=2 * band, vector_dif_batch_group=8)

    def source(spec):
        kernel = generate_kernel(spec, select_config(caps, spec), caps)
        compile(kernel.source, "<padded digit>", "exec")
        return kernel.source

    assert f"dst += tile // 2 * {band}" in source(head)
    assert f"digit * {2 * band ** 2 + band}" in source(middle)
    kept = source(replace(middle, vector_dif_keep_bands=True))
    assert "batch * " in kept and "+ src" in kept and "group *" not in kept
    assert f"strides=({2 * band}, 1)" in source(replace(suffix, vector_dif_keep_bands=True))
    assert f"dst += group * {band}" in source(middle)
    assert source(middle).count("tl.store(") == 8
    assert source(middle).count("dsa.insert_slice(") == 16
    longer = replace(middle, length=2*n, stage_radix=2*band,
                     vector_dif_plane_pitch=2*n + band * (2*band + 8))
    assert source(longer).count("tl.store(") == 4
    split = source(suffix)
    assert split.count("tl.dot(") == 4
    assert f"strides=({2 * (band ** 2 + band)}, 1)" in split
    assert f"dst + {n}, tl.reshape(even - odd" in split
    # A smaller output tile uses the full basis with the same padded input.
    tiled = source(replace(suffix, vector_dif_tile_hint=band))
    assert f"index = k * {band ** 2 + band} + col" in tiled
    assert "even - odd" not in tiled
    assert "even - odd" not in source(replace(suffix, vector_dif_row_padding=0))
    for invalid in (replace(head, vector_dif_plane_pitch=n),
                    replace(middle, stage_span=band // 2),
                    replace(suffix, vector_dif_previous_radix=band // 2)):
        with pytest.raises(ValueError, match="padd|split matrix"):
            select_config(caps, invalid)


def _matrix_simulator(monkeypatch):
    import test_v2_unified_generator as sim

    original = sim._make_fake_triton

    def with_matrix(pid):
        modules = original(pid)
        tl = modules["triton.language"]

        load, store = tl.load, tl.store

        def block(base, shape, strides, offsets, block_shape, order):
            assert order == (1, 0)
            coords = np.indices(block_shape)
            row, col = (coords[i] + offsets[i] for i in range(2))
            index = row * strides[0] + col * strides[1]
            address = base + _SimTensor(index.ravel().tolist(), block_shape, "i64")
            address.bounds = (row < shape[0], col < shape[1])
            return address

        def checked(ptr, axes, mask):
            if not hasattr(ptr, "bounds"):
                assert not axes
                return mask
            assert mask is None
            live = np.ones(ptr.offsets.shape, dtype=bool)
            for axis, bounds in enumerate(ptr.bounds):
                if axis in axes:
                    live &= bounds
                else:
                    assert bounds.all()
            return _SimTensor(live.ravel().tolist(), live.shape, "i1")

        def read(ptr, mask=None, other=0., boundary_check=(), padding_option=None):
            assert padding_option in (None, "zero")
            return load(ptr, checked(ptr, boundary_check, mask), other)

        def write(ptr, val, mask=None, boundary_check=()):
            store(ptr, val, checked(ptr, boundary_check, mask))

        tl.load, tl.store = read, write

        def dot(lhs, rhs, input_precision, acc=None):
            assert input_precision == "ieee"
            result = np.asarray(lhs.data).reshape(lhs.shape) @ np.asarray(rhs.data).reshape(rhs.shape)
            if acc is not None:
                result += np.asarray(acc.data).reshape(acc.shape)
            return _SimTensor(result.ravel().tolist(), result.shape)

        tl.make_block_ptr, tl.dot = block, dot
        return modules

    monkeypatch.setattr(sim, "_make_fake_triton", with_matrix)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("a,b,c", [(32, 4, 32), (16, 8, 80), (32, 4, 96), (128, 4, 48), (64, 8, 32), (128, 16, 48)])
def test_retained_dif_digit_bands(monkeypatch, direction, a, b, c):
    """Transform an intermediate plane and read its untransposed bands."""
    _matrix_simulator(monkeypatch)
    caps = replace(VECTOR, supports_matrix_unit=True)
    n = a * b * c
    width = 1 << (c - 1).bit_length()
    rng = np.random.default_rng(307)
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    sign = -1 if direction == "forward" else 1
    transform = np.fft.fft if sign == -1 else lambda x, axis: np.fft.ifft(x, axis=axis, norm="forward")
    phase = np.exp(sign * 2j * np.pi * np.outer(np.arange(b * c), np.arange(a)) / n)
    first = transform(x.reshape(a, -1), axis=0).T * phase
    planes = _SimPointer(np.concatenate((first.real.ravel(), first.imag.ravel())).tolist())
    middle = TransformSpec(
        "stockham_stage", n, direction, stage_radix=b, stage_span=a,
        vector_dif_layout="power_axis", vector_dif_plane_pitch=n, vector_dif_keep_bands=True)
    stage = generate_kernel(middle, select_config(caps, middle), caps)
    roots = []
    span = b
    while span >= 8:
        for power in range(1, 4):
            row = np.exp(sign * 2j * np.pi * power * np.arange(span // 4) / span)
            tile = np.tile(np.repeat(row, stage.block_size), b // span)
            roots.extend(tile.real)
            roots.extend(tile.imag)
        span //= 4
    source, planes = planes, _SimPointer([math.nan] * (2 * n))
    _run_simulated_kernel(stage.source, stage.kernel_name, (n // (stage.block_size * b), 1, 1),
                          source, planes, _SimPointer(roots), 1, n, n)
    y = np.asarray(planes.buf[:n]) + 1j * np.asarray(planes.buf[n:])
    np.testing.assert_allclose(y.reshape(b, c, a), transform(first.reshape(b, c, a), axis=0), atol=1e-10)
    suffix = replace(middle, vector_dif_layout="matrix_suffix", stage_radix=c, stage_span=a * b,
                     vector_dif_tile_hint=width, vector_dif_previous_radix=b, vector_dif_wide=True)
    tail = generate_kernel(suffix, select_config(caps, suffix), caps)
    rows = np.arange(c // 2)[:, None]
    cols = np.arange(c // 2)[None, :]
    roots = []
    for band in range(b):
        for part in (0, 1):
            w = np.exp(sign * 2j * np.pi * (b * rows + band) * (2 * cols + part) / (b * c))
            w = np.pad(w, ((0, (width - c) // 2),) * 2)
            roots.append(np.block([[w.real, -w.imag], [w.imag, w.real]]))
    output = _SimPointer([math.nan] * (2 * n) + [101.])
    _run_simulated_kernel(tail.source, tail.kernel_name, (a * b // tail.block_size, 1, 1), planes,
                          output, _SimPointer(np.asarray(roots).ravel().tolist()), 1, n, n)
    np.testing.assert_allclose(np.asarray(output.buf[:-1]).view(complex), transform(x, axis=0), atol=1e-10)
    assert output.buf[-1] == 101.
    with pytest.raises(ValueError, match="retained digit"):
        replace(middle, stage_span=1)


def test_fourstep_batched_real_half_basis():
    caps = replace(VECTOR, supports_matrix_unit=True)
    a, b = 171, 223
    mix = TransformSpec(
        "direct_dft", a * b, "forward", n1=a, n2=b,
        matrix_fourstep_stage="mix", matrix_fourstep_tiled_mix=True,
        matrix_fourstep_direct_half_mix=True, real_boundary="packed_r2c_direct",
        batch_hint=caps.multiprocessor_count,
    )
    cfg = select_config(caps, mix)
    assert (cfg.block_size, cfg.tile_size) == (32, 256)
    kernel = generate_kernel(mix, cfg, caps)
    assert kernel.source.count("tl.dot(") == 1
    assert "reflected" in kernel.source
    for batch in (1, caps.multiprocessor_count - 1):
        assert select_config(caps, replace(mix, batch_hint=batch)).tile_size == 64
    assert select_config(replace(caps, max_shared_memory_bytes=128 * 1024), mix).tile_size == 64


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("group", [8, 16])
def test_fourstep_grouped_complex_bands(direction, group):
    caps = replace(VECTOR, supports_matrix_unit=True)
    a, b = 153, 211
    mix = TransformSpec(
        "direct_dft", a * b, direction, n1=a, n2=b,
        matrix_fourstep_stage="mix", matrix_fourstep_tiled_mix=True,
        matrix_fourstep_direct_half_mix=True, matrix_fourstep_batch_group=group,
    )
    finish = replace(mix, matrix_fourstep_stage="finish", matrix_fourstep_direct_half_mix=False,
                     output_axis=AxisLayout(1, a * b, a * b, False))
    for spec, samples in ((mix, 16), (finish, 32)):
        cfg = select_config(caps, spec)
        assert (cfg.block_size, cfg.tile_size) == (samples, 256)
        kernel = generate_kernel(spec, cfg, caps)
        compile(kernel.source, "<matrix bands>", "exec")
        assert kernel.batch_per_block == group
        assert f"range(tl.minimum({group}, nbatch - begin))" in kernel.source
        assert kernel.source.index("basis = tl.load") < kernel.source.index("for step in range")
        assert "reflected" in kernel.source
        if spec is finish:
            assert f"digit[None, :] < {b}" in kernel.source
    for invalid in (
        replace(mix, n1=a + 1, length=(a + 1) * b),
        replace(finish, output_axis=None),
        replace(mix, matrix_fourstep_batch_group=3),
        replace(mix, matrix_fourstep_direct_half_mix=False),
    ):
        with pytest.raises(ValueError, match="grouped matrix bands"):
            select_config(caps, invalid)
    with pytest.raises(ValueError, match="grouped matrix bands"):
        select_config(replace(caps, max_shared_memory_bytes=128 * 1024), finish)
    scalar = replace(finish, matrix_fourstep_batch_group=1)
    assert generate_kernel(scalar, select_config(caps, scalar), caps).batch_per_block == 1


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("direction,a,b,c,group", [
    ("forward", 30, 20, 25, 5), ("inverse", 56, 18, 21, 3),
])
def test_grouped_band_transform(monkeypatch, direction, a, b, c, group, real):
    """Both projections and the grouped intermediate must preserve digit order."""
    _matrix_simulator(monkeypatch)
    caps = replace(VECTOR, supports_matrix_unit=True)
    n = a * b * c
    stride = 1 << (a - 1).bit_length()
    pitch = stride * b * c
    sign = 1 if direction == "inverse" else -1
    rng = np.random.default_rng(17)
    signal = rng.normal(size=n) + 1j * rng.normal(size=n)
    if real:
        signal = signal.real.copy() if direction == "forward" else signal[:n // 2 + 1].copy()
    src = _SimPointer(signal.view(np.float64).tolist())
    for span, radix, rows in ((1, a, stride // 2), (a, b, 16), (a * b, c, 32)):
        spec = TransformSpec(
            "stockham_stage", n, direction, n1=a, stage_span=span, stage_radix=radix,
            vector_dif_layout="mixed_chain", vector_dif_plane_pitch=pitch,
            vector_dif_batch_group=1, batch_hint=3, vector_dif_stacked=True,
            vector_dif_sample_group=group, vector_dif_previous_radix=b if span == a * b else 0,
            vector_dif_tile_hint=rows, vector_dif_wide=True,
            vector_real_boundary=real and span != a)
        cfg = select_config(caps, spec)
        kernel = generate_kernel(spec, cfg, caps)
        assert f"def {kernel.kernel_name}(" in kernel.source
        d, k = np.arange(radix)[None, :], np.arange(radix)[:, None]
        w = np.exp(sign * 2j * np.pi * k * d / radix)
        if span == 1:
            basis = np.zeros((2 * stride, 2 * stride))
            basis[:a, :a] = basis[stride:stride+a, stride:stride+a] = w.real
            basis[:a, stride:stride+a] = w.imag
            basis[stride:stride+a, :a] = -w.imag
            phase = np.zeros((b * c, stride), dtype=complex)
            phase[:, :a] = np.exp(sign * 2j * np.pi * np.arange(b * c)[:, None] * d / n)
            table = np.concatenate((basis.ravel(), phase.real.ravel(), phase.imag.ravel()))
            grid = (b * c + cfg.block_size - 1) // cfg.block_size
        elif span == a:
            table = np.empty((2 * b, 2 * b))
            table[::2, :b] = table[1::2, b:] = w.real
            table[::2, b:] = -w.imag
            table[1::2, :b] = w.imag
            grid = c // group
        else:
            w = np.exp(sign * 2j * np.pi * (k * b + np.arange(b)[:, None, None]) * d / (b * c))
            table = np.zeros((b, 2 * rows, 2 * c))
            table[:, :c, :c] = table[:, rows:rows+c, c:] = w.real
            table[:, :c, c:] = -w.imag
            table[:, rows:rows+c, :c] = w.imag
            grid = b
        live = n + (2 if direction == "forward" else 0) if real else 2 * n
        dst = _SimPointer([math.nan] * (live if span == a * b else 2 * pitch) + [319.])
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (grid, 1, 1),
                              src, dst, _SimPointer(table.ravel().tolist()), 1, n, n)
        assert dst.buf[-1] == 319.
        src = dst
    if real:
        expected = np.fft.rfft(signal) if direction == "forward" else n * np.fft.irfft(signal, n=n)
    else:
        expected = np.fft.fft(signal) if direction == "forward" else n * np.fft.ifft(signal)
    np.testing.assert_allclose(src.buf[:-1], expected.view(np.float64), atol=1e-9)
    with pytest.raises(ValueError, match="column group"):
        select_config(caps, replace(spec, vector_dif_sample_group=c - 1))


@pytest.mark.parametrize("a,b,c", [(30, 20, 25), (60, 20, 25), (56, 30, 27), (125, 120, 60)])
def test_stacked_matrix_transfer_pitch(a, b, c):
    caps = replace(VECTOR, supports_matrix_unit=True)
    pitch = 1 << (a - 1).bit_length()
    for prefix, radix, rows in ((1, a, pitch // 2), (a, b, 1 << (b // 2).bit_length()),
                                (a * b, c, 1 << (c - 1).bit_length())):
        spec = TransformSpec(
            "stockham_stage", a * b * c, "inverse", n1=a, stage_span=prefix, stage_radix=radix,
            vector_dif_layout="mixed_chain", vector_dif_plane_pitch=b * c * pitch,
            vector_dif_batch_group=8, batch_hint=41, vector_dif_stacked=True,
            vector_dif_previous_radix=b if prefix == a * b else 0,
            vector_dif_tile_hint=rows, vector_dif_wide=True)
        cfg = select_config(caps, spec)
        assert cfg.block_size == (64 if prefix == 1 else pitch)
        kernel = generate_kernel(spec, cfg, caps)
        source = kernel.source
        assert f"def {kernel.kernel_name}(" in source
        if prefix == a:
            assert f"block_shape=({2 * b}, {pitch})" in source
        if prefix == 1 and pitch <= 64:
            assert "tl.gather" not in source and f"phase = roots_ptr + {4 * pitch * pitch}" in source
        compile(source, "<stacked>", "exec")


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("a,b,c,rows", [(117, 27, 28, 32), (117, 55, 30, 32), (119, 43, 27, 32), (123, 97, 42, 64), (123, 97, 43, 64)])
def test_fourstep_stacked_matrix_rows(direction, a, b, c, rows):
    caps = replace(VECTOR, supports_matrix_unit=True)
    n = a * b * c
    head = TransformSpec(
        "stockham_stage", n, direction, n1=a, stage_span=1, stage_radix=a,
        vector_dif_layout="mixed_chain", vector_dif_plane_pitch=b * c * 128,
        vector_dif_batch_group=8, batch_hint=48, vector_dif_stacked=True,
        vector_dif_tile_hint=64, vector_dif_wide=True,
    )
    middle = replace(head, stage_span=a, stage_radix=b, vector_dif_tile_hint=16 if b < 32 else rows,
                     vector_dif_batch_group=16 if b <= 64 else 8)
    tail = replace(head, stage_span=a * b, stage_radix=c, vector_dif_previous_radix=b,
                   vector_dif_tile_hint=rows, vector_dif_batch_group=16)
    for stage, width in ((head, 64), (middle, 128), (tail, 128)):
        cfg = select_config(caps, stage)
        kernel = generate_kernel(stage, cfg, caps)
        assert cfg.block_size == width
        assert kernel.batch_per_block == stage.vector_dif_batch_group
        assert "stacked" in kernel.kernel_name
        assert f"range(tl.minimum({stage.vector_dif_batch_group}, nbatch - begin))" in kernel.source
        if stage is head:
            assert f"block_shape=(128, {a})" in kernel.source
            assert f"block_shape=({a}, 128)" in kernel.source
            assert 'boundary_check=(1,), padding_option="zero"' in kernel.source
        if stage is middle:
            assert kernel.source.count("tl.dot(") == 2
            assert f"block_shape=({2 * b}, {b})" in kernel.source
            assert f"block_shape=({b}, 128)" in kernel.source
            assert f"block_shape=({2 * b}, 128)" in kernel.source
            assert "boundary_check" not in kernel.source
        compile(kernel.source, "<stacked>", "exec")
    for invalid in (replace(head, batch_hint=1), replace(middle, vector_dif_wide=False),
                    replace(middle, vector_dif_out_of_place_half=True),
                    replace(tail, vector_dif_previous_radix=b - 1)):
        with pytest.raises(ValueError, match="invalid stacked"):
            select_config(caps, invalid)
    with pytest.raises(ValueError, match="invalid stacked"):
        select_config(replace(caps, max_shared_memory_bytes=128 * 1024), tail)
    ordinary = replace(tail, vector_dif_stacked=False)
    stacked_source = generate_kernel(tail, select_config(caps, tail), caps).source
    ordinary_source = generate_kernel(ordinary, select_config(caps, ordinary), caps).source
    if c > 32 and c % 2 == 0:
        assert stacked_source.count("tl.dot(") == 4
        assert "tl.gather(f0, pick" in stacked_source
        assert "tl.gather(f1, pick" in stacked_source
        assert "tl.reshape(even + odd" in stacked_source
        assert f"dst + {n}, tl.reshape(even - odd" in stacked_source
    else:
        assert "tl.gather(plane, interleave" in stacked_source
    assert "tl.join(re, im)" in ordinary_source
    assert "interleave" not in ordinary_source


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_packed_batch_planar_fourstep_scratch(direction):
    rows, cols, batch = 32, 16, 3
    n = rows * cols
    rng = np.random.default_rng(501)
    signal = rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))
    sign = -1 if direction == "forward" else 1
    twiddle = np.exp(sign * 2j * np.pi * np.outer(np.arange(rows), np.arange(cols)) / n)
    src = _SimPointer(signal.view(float).ravel().tolist())
    for length, layout in ((rows, "fourstep_row"), (cols, "fourstep_col")):
        inner = n // length
        spec = TransformSpec("leaf_c2c", length, direction, n1=rows, n2=cols, io_layout=layout,
                             vector_structured_axis=True, vector_expanded_roots=True,
                             vector_planar_scratch=True, batch_hint=batch * inner)
        cfg = select_config(VECTOR, spec, mode="slice2")
        kernel = generate_kernel(spec, cfg, VECTOR)
        assert "_planar" in kernel.kernel_name
        dst = _SimPointer([math.nan] * (2 * batch * n) + [911.])
        extra = [_SimPointer(twiddle.view(float).ravel().tolist())] if layout == "fourstep_row" else []
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (inner // kernel.batch_per_block, batch, 1),
                              src, dst, _roots(kernel, direction), *extra, batch * inner, n, n)
        assert dst.buf[-1] == 911.
        src = dst
    expected = np.fft.fft(signal) if sign < 0 else n * np.fft.ifft(signal)
    np.testing.assert_allclose(np.array(src.buf[:-1]).view(complex).reshape(batch, n), expected, atol=1e-11)


@pytest.mark.parametrize("boundary", ["packed_r2c", "packed_c2r"])
def test_vector_ct_real_row_budget(boundary):
    from flagfft_codegen.v2.config import vector_ct_row_limit

    direction = "forward" if boundary == "packed_r2c" else "inverse"
    spec = TransformSpec("leaf_c2c", 256, direction, batch_hint=4096, real_boundary=boundary)
    cfg = select_config(VECTOR, spec, mode="slice4")
    assert cfg.batch_pack == 4
    with pytest.raises(ValueError, match="local-memory"):
        validate_config(VECTOR, spec, replace(cfg, batch_pack=8))
    mixed = replace(spec, length=720)
    assert vector_ct_row_limit(VECTOR, mixed, "ct2d_register") == 0
    with pytest.raises(ValueError, match="local-memory"):
        select_config(VECTOR, mixed, mode="slice4")


@pytest.mark.parametrize("pitched", [False, True])
def test_wide_inverse_row_avoids_sliced_radix4(pitched):
    n, lines = 1024, 384
    spec = TransformSpec("leaf_c2c", n, "inverse", batch_hint=lines, real_boundary="packed_c2r",
                         vector_real_boundary=True)
    if pitched:
        spec = replace(spec, input_axis=AxisLayout(lines, n + 1, lines * (n + 1)),
                       output_axis=AxisLayout(lines, 2 * n, lines * 2 * n))
    cfg = select_config(VECTOR, spec, mode="slice4")
    assert cfg.algorithm == "vector_ct2d" and cfg.batch_pack == 1
    with pytest.raises(ValueError, match="local-memory"):
        validate_config(VECTOR, spec, replace(cfg, algorithm="vector_radix4"))


def test_mapped_matrix_splits_transposed_reduction():
    caps = replace(VECTOR, supports_matrix_unit=True)
    n, lines = 199, 25
    columns = AxisLayout(lines, lines, lines * n, transposed=True)
    rows = AxisLayout(lines, n, lines * n)
    spec = TransformSpec("direct_dft", n, "inverse", matrix_dft=True, matrix_dft_wide_rows=True,
                         input_axis=columns, output_axis=rows)
    kernel = generate_kernel(spec, select_config(caps, spec, mode="slice4"), caps)
    assert kernel.source.count("tl.dot(") == 2
    assert "k = 128 + tl.arange(0, 128)" in kernel.source


@pytest.mark.parametrize("length", [18, 20, 24, 30])
@pytest.mark.parametrize("inverse", [False, True])
def test_vector_mapped_real_matrix(monkeypatch, length, inverse):
    """The real endpoint of a cyclic 3D pass crosses planes and a partial tile."""
    import test_v2_unified_generator as sim

    def dot(lhs, rhs, input_precision):
        assert input_precision == "ieee"
        product = np.asarray(lhs.data).reshape(lhs.shape) @ np.asarray(rhs.data).reshape(rhs.shape)
        return _SimTensor(product.ravel().tolist(), product.shape)

    original = sim._make_fake_triton

    def with_matrix(pid):
        modules = original(pid)
        modules["triton.language"].dot = dot
        return modules

    monkeypatch.setattr(sim, "_make_fake_triton", with_matrix)
    caps = replace(VECTOR, supports_matrix_unit=True)
    lines, bins = 15, length // 2 + 1
    real = AxisLayout(lines, length + 2, lines * (length + 2))
    spectrum = AxisLayout(lines, lines, lines * bins, transposed=True)
    spec = TransformSpec("direct_dft", length, "inverse" if inverse else "forward",
                         real_boundary="packed_c2r" if inverse else "packed_r2c_direct",
                         matrix_dft=True, matrix_dft_wide_rows=True, batch_hint=2 * lines,
                         input_axis=spectrum if inverse else real, output_axis=real if inverse else spectrum)
    kernel = generate_kernel(spec, select_config(caps, spec, mode="slice4"), caps)
    x = np.random.default_rng(41).normal(size=(2, lines, length))
    y = np.fft.rfft(x).transpose(0, 2, 1).copy().view(np.float64)
    padded = np.pad(x, ((0, 0), (0, 0), (0, 2)))
    src, expected = (y, padded * length) if inverse else (padded, y)
    eye = np.eye(2 * bins if inverse else length)
    basis = (length * np.fft.irfft(eye.view(np.complex128), n=length) if inverse else
             np.fft.rfft(eye).view(np.float64))
    table = np.zeros(tuple(1 << (n - 1).bit_length() for n in basis.shape))
    table[:basis.shape[0], :basis.shape[1]] = basis
    output = _SimPointer([0.] * expected.size)
    _run_simulated_kernel(kernel.source, kernel.kernel_name,
                          (math.ceil(lines / kernel.batch_per_block) * kernel.blocks_per_transform, 2, 1),
                          _SimPointer(src.ravel().tolist()), output, _SimPointer(table.ravel().tolist()),
                          lines, 0, 0)
    np.testing.assert_allclose(output.buf, expected.ravel(), atol=1e-10)


@pytest.mark.parametrize("a,b", [(16, 18), (24, 32), (24, 60), (40, 64)])
@pytest.mark.parametrize("lead", [0, 6])
def test_vector_ct_compact_half_spectrum(a, b, lead):
    """A masked dot tile may dirty scratch padding. Never copy it to the next row."""
    caps = replace(VECTOR, supports_matrix_unit=True)
    bins, lines = a * b // 2 + 1, 5
    pitch = math.ceil(bins / (32 * a)) * 32 * a
    spec = TransformSpec("direct_dft", a * b, "forward", n1=a, n2=b,
                         matrix_fourstep_stage="write", real_boundary="packed_r2c_direct",
                         input_axis=AxisLayout(1, pitch, pitch), output_axis=AxisLayout(1, bins, bins))
    cfg = select_config(caps, spec)
    kernel = generate_kernel(spec, cfg, caps)

    class Output(_SimPointer):
        def to(self, dtype):
            assert dtype == "u64"
            return _SimTensor([lead * 4], ())

    source = np.arange(lines * pitch * 2, dtype=float).reshape(lines, 2 * pitch)
    source[:, 2 * bins:] = np.nan
    dst = Output([math.nan] * (2 * bins * lines) + [745.])
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (math.ceil((lines * bins * 2 + lead) / cfg.block_size), 1, 1),
                          _SimPointer(source.ravel().tolist()), dst, lines, 0, 0)
    np.testing.assert_array_equal(dst.buf[:-1], source[:, :2 * bins].ravel())
    assert dst.buf[-1] == 745.


@pytest.mark.parametrize("length,boundary", [
    (43, "none"), (419, "none"), (677, "none"), (811, "packed_c2r"), (824, "packed_r2c_direct"),
])
def test_matrix_line_tiles_cover_only_live_columns(length, boundary):
    caps = replace(VECTOR, supports_matrix_unit=True)
    direction = "inverse" if boundary == "packed_c2r" else "forward"
    spec = TransformSpec("direct_dft", length, direction, matrix_dft=True, real_boundary=boundary)
    cfg = select_config(caps, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, caps)
    cols = {"none": 2 * length, "packed_c2r": length, "packed_r2c_direct": 2 * (length // 2 + 1)}
    live = (cols[boundary] + cfg.tile_size - 1) // cfg.tile_size
    assert kernel.blocks_per_transform == live
    assert f"block % {live}" in kernel.source
    assert f"block // {live}" in kernel.source
    assert 'input_precision="ieee"' in kernel.source
    assert kernel.source.count("tl.dot(") <= 8
    compact = replace(spec, matrix_dft_line=True)
    adjusted = select_config(caps, compact, mode="slice4")
    assert 16 <= adjusted.tile_size <= cfg.tile_size
    source = generate_kernel(compact, adjusted, caps).source
    assert source.count("acc=result") == source.count("tl.dot(") - 1
    assert 'residual' not in source


def test_matrix_line_does_not_extend_plane_budget():
    caps = replace(VECTOR, supports_matrix_unit=True)
    axis = AxisLayout(3, 600, 3 * 600)
    mapped = TransformSpec("direct_dft", 600, "forward", matrix_dft=True, input_axis=axis, output_axis=axis)
    for spec in (mapped, TransformSpec("direct_dft", 1025, "forward", matrix_dft=True)):
        with pytest.raises(ValueError, match="matrix DFT"):
            select_config(caps, spec, mode="slice4")


@pytest.mark.parametrize("direction,boundary", [
    ("forward", "packed_r2c_direct"), ("inverse", "packed_c2r"),
    ("forward", "none"), ("inverse", "none"),
])
@pytest.mark.parametrize("a,b", [(20, 30), (32, 16), (48, 60), (40, 64), (32, 45), (64, 45), (64, 40),
                                (46, 52), (62, 64)])
def test_dense_matrix_line_tile(monkeypatch, direction, boundary, a, b):
    """Compare both emitted products, with all padded lanes, to one whole FFT."""
    _matrix_simulator(monkeypatch)
    caps = replace(VECTOR, supports_matrix_unit=True)
    pa, pb = 1 << (a - 1).bit_length(), 1 << (b - 1).bit_length()
    real_in, real_out = boundary == "packed_r2c_direct", boundary == "packed_c2r"
    batch, n = 2, a * b
    rng = np.random.default_rng(34)
    real = rng.normal(size=(batch, n))
    if real_in:
        x, y = real, np.fft.rfft(real).view(np.float64)
    elif real_out:
        x, y = np.fft.rfft(real).copy().view(np.float64), real * n
        x[:, 1] = x[:, -1] = 123.0
    else:
        x = real + 1j * rng.normal(size=real.shape)
        y = np.fft.fft(x) if direction == "forward" else np.fft.ifft(x) * n
        x, y = x.view(np.float64), y.view(np.float64)

    sign = -1 if direction == "forward" else 1
    def basis(axis, inputs, width, pitch, input_real=False, output_real=False):
        eye = np.eye(inputs, axis, dtype=np.complex128)
        if not input_real:
            eye = np.concatenate((eye, 1j * eye))
        dft = np.fft.fft(eye) if direction == "forward" else np.fft.ifft(eye) * axis
        dft = dft.real if output_real else dft.view(np.float64)
        table = np.zeros(((1 if input_real else 2) * width, (1 if output_real else 2) * pitch))
        for offset, part in enumerate(np.split(dft, 1 if input_real else 2)):
            table[offset * width:offset * width + inputs, :dft.shape[1]] = part
        return table.ravel()

    first = (2 * basis(a, a // 2, pa // 2, pa) if real_out else basis(a, a, pa, pa, real_in))
    phase = np.zeros((pb, pa), dtype=np.complex128)
    phase[:b, :a] = np.exp(2j * np.pi * sign * np.arange(b)[:, None] * np.arange(a) / n)
    if real_out:
        first = first.reshape(-1, 2).T.copy().ravel()
    else:
        first = np.concatenate((first, np.stack((first[1::2], -first[::2]), 1).ravel()))
        phase = np.repeat(phase, 2, axis=1)
    first = np.concatenate([first, phase.real.ravel(), phase.imag.ravel()])
    second = basis(b, b, pb, pb, output_real=True)
    pitch = n // 2 + 1 if real_in else n
    width = pitch if real_out else 2 * pitch
    tmp = _SimPointer([math.nan] * (2 * batch * pa * pb * (1 if real_out else 2)))
    out = _SimPointer([math.nan] * (width * batch) + [314.])
    for stage, src, dst, roots in (("mix", _SimPointer(x.ravel().tolist()), tmp, first),
                                    ("finish", tmp, out, second)):
        spec = TransformSpec("direct_dft", n, direction, n1=a, n2=b, real_boundary=boundary,
                             matrix_fourstep_stage=stage, matrix_fourstep_line_tile=True,
                             output_axis=AxisLayout(1, pitch, pitch) if stage == "finish" else None)
        cfg = select_config(caps, spec, mode="slice4")
        kernel = generate_kernel(spec, cfg, caps)
        rows = (n // 2 + 1 + a - 1) // a if real_in else b
        columns = rows if real_out else rows * 2
        grid = ((1, pb // cfg.block_size, batch) if stage == "mix" else
                ((columns + cfg.tile_size - 1) // cfg.tile_size, 1, batch))
        _run_simulated_kernel(kernel.source, kernel.kernel_name, grid, src, dst,
                              _SimPointer(roots.tolist()), batch, 0, 0)
    result = np.asarray(out.buf[:-1]).reshape(batch, width)
    np.testing.assert_allclose(result[:, :y.shape[1]], y, atol=1e-10)
    assert out.buf[-1] == 314.

    if pa * pb <= 4096:
        spec = replace(spec, matrix_fourstep_stage="line")
        kernel = generate_kernel(spec, select_config(caps, spec, mode="slice4"), caps)
        out = _SimPointer([math.nan] * (width * batch) + [314.])
        if not (real_in or real_out):
            d = np.arange(a)
            w = np.exp(2j * sign * np.pi * d[:, None] * d / a)
            pb = (b + 15) // 16 * 16
            left = np.zeros((pa, 2 * pa))
            left[:a, :a], left[:a, pa:pa+a] = w.real, w.imag
            phase = phase[:pb, ::2]
            first = np.concatenate([left.ravel(), phase.real.ravel(), phase.imag.ravel()])
            d = np.arange(b)
            w = np.exp(2j * sign * np.pi * d[:, None] * d / b)
            right = np.zeros((4, pb, pb))
            right[:, :b, :b] = np.stack([w.real, w.imag, -w.imag, w.real])
            second = right.ravel()
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, batch), _SimPointer(x.ravel().tolist()), out,
                              _SimPointer(np.concatenate([first, second]).tolist()), batch, 0, 0)
        result = np.asarray(out.buf[:-1]).reshape(batch, width)
        np.testing.assert_allclose(result[:, :y.shape[1]], y, atol=1e-10)
        assert out.buf[-1] == 314.
        if not real_in and not real_out:
            grouped = replace(spec, matrix_fourstep_batch_group=2)
            kernel = generate_kernel(grouped, select_config(caps, grouped, mode="slice4"), caps)
            assert kernel.batch_per_block == 2
            for count in (1, batch):
                dst = _SimPointer([0.] * y.size)
                _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, (count + 1) // 2),
                                      _SimPointer(x.ravel().tolist()), dst,
                                      _SimPointer(np.concatenate([first, second]).tolist()), count, 0, 0)
                np.testing.assert_allclose(np.asarray(dst.buf).reshape(y.shape)[:count], y[:count],
                                           atol=1e-8, rtol=1e-8)
                assert not any(dst.buf[count * y.shape[1]:])


@pytest.mark.parametrize("length,batch,rows,columns", [
    (528, 40, 16, 64), (801, 40, 32, 64), (480, 64, 16, 32),
    (544, 65, 32, 128), (625, 72, 80, 64), (512, 64, 16, 64),
    (576, 65, 32, 128), (577, 65, 80, 64), (672, 64, 32, 128), (864, 72, 80, 96), (1008, 67, 80, 112),
])
def test_dense_projection_occupancy(length, batch, rows, columns):
    caps = replace(VECTOR, supports_matrix_unit=True, multiprocessor_count=40)
    spec = TransformSpec("direct_dft", length, "forward", matrix_dft=True,
                         matrix_dft_line=True, batch_hint=batch)
    cfg = select_config(caps, spec, mode="slice4")
    assert (cfg.batch_pack, cfg.tile_size) == (rows, columns)
    kernel = generate_kernel(spec, cfg, caps)
    assert kernel.blocks_per_transform == (2 * length + columns - 1) // columns
    assert 'input_precision="ieee"' in kernel.source

def test_dense_projection_tall_tile_checks_both_operands():
    caps = replace(VECTOR, supports_matrix_unit=True, multiprocessor_count=40)
    spec = TransformSpec("direct_dft", 704, "inverse", batch_hint=77,
                         matrix_dft=True, matrix_dft_line=True)
    assert select_config(caps, spec).batch_pack == 80
    narrow = replace(caps, max_shared_memory_bytes=176 * 1024)
    assert select_config(narrow, spec).batch_pack == 32
