"""Packed exchanges on short waves without indexed permutations."""
from dataclasses import replace

import numpy as np
import pytest

import test_v2_unified_generator as sim
from flagfft_codegen.v2 import enumerate_configs, generate_kernel, select_config
from flagfft_codegen.v2.config import AxisLayout, HardwareCapabilities, TransformSpec, short_static_exchange


CAPS = HardwareCapabilities(
    warp_size=32, supports_wave_gather=False, supports_tle_smem=True, supports_packed_u64_io=True,
    supports_grouped_volume_exchange=True, max_shared_memory_bytes=262144, multiprocessor_count=64,
)


def test_static_exchange_capabilities():
    assert short_static_exchange(CAPS)
    assert short_static_exchange(replace(CAPS, supports_fast_trig=True, supports_smem_swizzle=False))
    for changes in (dict(warp_size=64), dict(supports_wave_gather=True), dict(supports_tle_smem=False),
                    dict(supports_packed_u64_io=False)):
        assert not short_static_exchange(replace(CAPS, **changes))


@pytest.mark.parametrize("layout", ["fourstep_row", "fourstep_col"])
@pytest.mark.parametrize("length", [128, 256, 512])
def test_linear_fourstep_no_shuffle(layout, length):
    spec = TransformSpec("leaf_c2c", length, n1=length, n2=length, io_layout=layout, batch_hint=length,
                         packed_fourstep_axis=True)
    cfg = select_config(CAPS, spec, mode="slice2")
    assert cfg.linear_smem and cfg.inner_pack > 1 and max(cfg.stage_radices) <= 8
    assert "tl.gather" not in generate_kernel(spec, cfg, CAPS).source
    assert not select_config(replace(CAPS, supports_smem_swizzle=False), spec, mode="slice2").linear_smem


def test_long_binary_column_with_two_banks():
    n = 2 * CAPS.warp_size * CAPS.register_file_bytes_per_thread // 8
    spec = TransformSpec("leaf_c2c", n, n1=n // 2, n2=n, io_layout="fourstep_col", batch_hint=n // 2)
    cfg = select_config(CAPS, spec, mode="slice2")
    assert cfg.linear_smem and cfg.inner_pack > 1
    assert "tl.gather" not in generate_kernel(spec, cfg, CAPS).source
    assert not select_config(replace(CAPS, supports_wave_gather=True), spec, mode="slice2").linear_smem


def test_sparse_packed_column_uses_more_blocks():
    length = CAPS.warp_size * CAPS.register_file_bytes_per_thread // 8
    lines = 4 * CAPS.multiprocessor_count
    spec = TransformSpec("leaf_c2c", length, n1=lines, n2=length, io_layout="fourstep_col",
                         packed_fourstep_axis=True, batch_hint=lines)
    sparse = select_config(CAPS, spec, mode="slice2")
    dense = select_config(CAPS, replace(spec, batch_hint=2 * lines), mode="slice2")
    assert dense.inner_pack == 2 * sparse.inner_pack
    assert lines // sparse.inner_pack == CAPS.multiprocessor_count
    assert sparse.linear_smem and dense.linear_smem
    assert select_config(replace(CAPS, multiprocessor_count=lines // dense.inner_pack),
                         spec, mode="slice2").inner_pack == dense.inner_pack


@pytest.mark.parametrize(("length", "lines"), [(640, 640), (640, 321), (768, 768), (768, 385)])
def test_mixed_column_preserves_the_short_odd_digit(length, lines):
    axis = AxisLayout(lines, lines, length * lines, True)
    spec = TransformSpec("leaf_c2c", length, batch_hint=lines, input_axis=axis, output_axis=axis,
                         resident_stockham_pack=4)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.stage_radices[-1] == length // (length & -length)
    assert cfg.linear_smem and cfg.packed_smem and cfg.batch_pack > 1
    assert "tl.gather" not in generate_kernel(spec, cfg, CAPS).source


@pytest.mark.parametrize("half", [22, 24, 26, 32, 48, 64, 105, 128])
def test_local_mirrors_preserve_pitched_batches(half):
    rows = 7
    samples, bins = 2 * half, half + 1
    spec = TransformSpec("leaf_c2c", half, batch_hint=rows, real_boundary="packed_r2c",
                         input_axis=AxisLayout(rows, samples, rows * samples),
                         output_axis=AxisLayout(rows, bins, rows * bins))
    cfg = select_config(CAPS, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, CAPS)
    assert cfg.exchange == "tle_smem" and "tl.gather" not in kernel.source
    x = np.random.default_rng(632).normal(size=(rows, samples)).astype(np.float32)
    output = [0.] * (2 * rows * bins) + [37., 49.]
    grid = ((rows + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
    sim.TestV2Slice2Numerical._launch(kernel, spec, x.ravel().tolist(), output, grid, rows, samples, bins)
    assert output[-2:] == [37., 49.]
    y = np.array(output[:-2], np.float32).view(np.complex64).reshape(rows, bins)
    ref = np.fft.rfft(x.astype(np.float64))
    assert np.all(np.linalg.norm(y - ref, axis=1) < 3e-6 * np.linalg.norm(ref, axis=1))


@pytest.mark.parametrize("pitch", [65, 128])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_packed_volume_strips(pitch, direction):
    length = 4 * CAPS.warp_size
    axis = AxisLayout(pitch, pitch, length * pitch, True)
    spec = TransformSpec("leaf_c2c", length, input_axis=axis, output_axis=axis, batch_hint=64 * pitch,
                         direction=direction, volume_strips=True)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.batch_pack == CAPS.warp_size // 2
    assert cfg.packed_register_exchange == bool(pitch % 2)
    assert "tl.gather" not in generate_kernel(spec, cfg, CAPS).source


@pytest.mark.parametrize("n", [32, 64, 128])
def test_direct_volume_rows_limit_the_hermitian_store(n):
    rows, bins = 9, n // 2 + 1
    spec = TransformSpec("leaf_c2c", n, real_boundary="packed_r2c_direct", volume_strips=True,
                         batch_hint=rows * 1024, input_axis=AxisLayout(rows, n, rows * n),
                         output_axis=AxisLayout(rows, bins, rows * bins))
    cfg = select_config(CAPS, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, CAPS)
    assert cfg.algorithm == "stockham_reg" and "tl.gather" not in kernel.source
    x = np.random.default_rng(277).normal(size=(rows, n)).astype(np.float32)
    out = [0.] * (2 * rows * bins) + [47., 17.]
    grid = ((rows + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
    sim.TestV2Slice2Numerical._launch(kernel, spec, x.ravel().tolist(), out, grid, rows, n, bins)
    assert out[-2:] == [47., 17.]
    actual = np.asarray(out[:-2], dtype=np.float32).view(np.complex64).reshape(rows, bins)
    np.testing.assert_allclose(actual, np.fft.rfft(x.astype(np.float64)), rtol=2e-6, atol=3e-6)


def test_sparse_register_mirror_keeps_its_digit_schedule():
    half = 16 * CAPS.warp_size
    spec = TransformSpec("leaf_c2c", half, dtype="complex128", real_boundary="packed_r2c")
    cfg = select_config(CAPS, spec)
    assert cfg.algorithm == "dif_register" and cfg.num_warps == 4
    kernel = generate_kernel(spec, cfg, CAPS)
    assert "tl.gather" not in kernel.source
    x = np.random.default_rng(174).normal(size=2 * half)
    output = [0.] * (2 * half + 2)
    sim.TestV2Slice2Numerical._launch(kernel, spec, x.tolist(), output, (1, 1, 1), 1, 2 * half, half + 1)
    np.testing.assert_allclose(np.array(output).view(np.complex128), np.fft.rfft(x), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("half", [8, 22, 64, 128])
def test_real_candidate_exchange(half):
    spec = TransformSpec("leaf_c2c", half, real_boundary="packed_r2c")
    configs = enumerate_configs(CAPS, spec, mode="slice4", max_candidates=32)
    assert configs[0] == select_config(CAPS, spec, mode="slice4")
    for cfg in configs:
        assert "tl.gather" not in generate_kernel(spec, cfg, CAPS).source


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize(("h", "w", "batch", "pack"), [(16, 32, 2, 2), (16, 32, 1, 1), (32, 64, 2, 1)])
def test_compact_planes_share_only_whole_register_tiles(inverse, h, w, batch, pack):
    spec = TransformSpec("fused_tensor", h * w, n0=1, n1=h, n2=w, batch_hint=batch,
                         tensor_real_forward=not inverse, tensor_real_inverse=inverse,
                         direction="inverse" if inverse else "forward", tight_real_plane=True)
    cfg = select_config(CAPS, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, CAPS)
    assert cfg.batch_pack == pack and cfg.exchange == "tle_smem"
    assert "tl.gather" not in kernel.source
    rng = np.random.default_rng(28)
    x = rng.normal(size=(batch, h, w)).astype(np.float32)
    spectrum = np.fft.rfft2(x.astype(np.float64))
    bins = h * (w // 2 + 1)
    src = spectrum.ravel().view(np.float64) if inverse else x.ravel()
    out = [0.] * (batch * (h * w if inverse else 2 * bins)) + [27., 29.]
    stride = (bins, h * w) if inverse else (h * w, bins)
    sim.TestV2Slice2Numerical._launch(kernel, spec, src.tolist(), out, (batch // pack, 1, 1), batch, *stride)
    assert out[-2:] == [27., 29.]
    ref = (h * w * x.astype(np.float64)).ravel() if inverse else spectrum.ravel().view(np.float64)
    assert np.linalg.norm(out[:-2] - ref) < 2e-6 * np.linalg.norm(ref)


def test_folded_forward_plane_reserves_space_for_recovery():
    h, w = 2 * CAPS.warp_size, 4 * CAPS.warp_size
    spec = TransformSpec("fused_tensor", h * w, n0=1, n1=h, n2=w, tensor_real_forward=True,
                         tight_real_plane=True)
    with pytest.raises(ValueError, match="does not fit a SIMT fused tile"):
        select_config(CAPS, spec, mode="slice4")
    small = replace(spec, n1=h // 2, length=h * w // 2)
    inverse = replace(spec, direction="inverse", tensor_real_forward=False, tensor_real_inverse=True)
    for plane in (small, inverse):
        cfg = select_config(CAPS, plane, mode="slice4")
        assert cfg.exchange == "tle_smem" and cfg.batch_pack == 1
        assert "tl.gather" not in generate_kernel(plane, cfg, CAPS).source


def test_local_preflight_preserves_cooperative_digits_and_indexed_peers():
    from flagfft_codegen.v2.capabilities import capabilities_from_device

    probe = capabilities_from_device(dict(CAPS.to_dict(), probing_local_exchange=True))
    assert not short_static_exchange(probe)
    n = 4 * probe.warp_size
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=n, io_layout="fourstep_row",
                         preflight_launch=True, batch_hint=n * 8)
    row = select_config(probe, spec, mode="slice2")
    assert row.algorithm == "coop_smem" and len(row.stage_radices) == 2 and not row.linear_smem
    assert select_config(CAPS, spec, mode="slice2").linear_smem

    lines = (2 * n) ** 2
    spec = TransformSpec("leaf_c2c", n, factors=(16, 8), real_boundary="packed_r2c",
                         preflight_launch=True, batch_hint=lines, dense_volume_axis=True,
                         input_axis=AxisLayout(lines, 2 * n, 2 * n * lines),
                         output_axis=AxisLayout(lines, n + 8, (n + 8) * lines))
    cfg = select_config(probe, spec, mode="slice4")
    assert "tl.gather" in generate_kernel(spec, cfg, probe).source


def test_sparse_forward_mirror_uses_one_local_permutation():
    half = 2 * CAPS.warp_size
    rows = CAPS.multiprocessor_count
    spec = TransformSpec("leaf_c2c", half, real_boundary="packed_r2c", batch_hint=rows,
                         factors=(16, 4), real_plane_edge=True,
                         input_axis=AxisLayout(rows, 2 * half + 2, rows * (2 * half + 2)),
                         output_axis=AxisLayout(rows, rows, rows * (half + 1), True))
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.algorithm == "dif_register"
    kernel = generate_kernel(spec, cfg, CAPS)
    assert "_flip" not in kernel.source and "tl.gather" not in kernel.source
    assert kernel.source.count("tl.debug_barrier()") == 1
    x = np.random.default_rng(312).normal(size=(rows, 2 * half + 2)).astype(np.float32)
    result = [0.] * (rows * (2 * half + 2))
    sim.TestV2Slice2Numerical._launch(kernel, spec, x.ravel().tolist(), result, (rows, 1, 1),
                                      rows, 2 * half + 2, half + 1)
    actual = np.asarray(result, np.float32).view(np.complex64).reshape(half + 1, rows).T
    np.testing.assert_allclose(actual, np.fft.rfft(x[:, :-2].astype(np.float64)), atol=1e-5, rtol=3e-6)
    for limited in (replace(CAPS, multiprocessor_count=rows // 2),
                    replace(CAPS, max_shared_memory_bytes=half * spec.complex_bytes // 2)):
        assert "_flip" in generate_kernel(spec, cfg, limited).source
