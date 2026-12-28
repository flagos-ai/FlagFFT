"""Capability and resource boundaries for table-driven Stockham exchange."""
from dataclasses import replace

import numpy as np
import pytest

import test_v2_unified_generator as sim

from flagfft_codegen.v2.config import (
    AxisLayout, HardwareCapabilities, TransformSpec, _table_exchange_tiles, plan_axis_candidates, select_config,
    supports_table_exchange, validate_config,
)
from flagfft_codegen.v2.generator import generate_kernel


CAPS = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536)


def plane(n, lines, col, direction="forward"):
    axis = AxisLayout(lines, lines if col else n, lines * n, col)
    return TransformSpec("leaf_c2c", n, input_axis=axis, output_axis=axis,
                         batch_hint=lines, direction=direction)


@pytest.mark.parametrize("n", [256, 512, 1024])
@pytest.mark.parametrize("column", [True, False])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_short_butterflies(n, column, direction):
    spec = plane(n, 768, column, direction)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert replace(cfg, packed_smem=False, stripe_output=False) == next(_table_exchange_tiles(CAPS, spec))
    assert max(cfg.stage_radices) <= 8
    assert (cfg.batch_pack > 1) == column
    assert cfg.num_warps * CAPS.warp_size <= CAPS.max_threads_per_block
    assert cfg.batch_pack * n * spec.complex_bytes <= CAPS.max_shared_memory_bytes
    generate_kernel(spec, cfg, CAPS)
    for candidate in _table_exchange_tiles(CAPS, spec):
        validate_config(CAPS, spec, candidate)


def test_no_tile_for_rotation_or_missing_capability():
    spec = plane(512, 512, True)
    turn = replace(spec, output_axis=replace(spec.output_axis, transposed=False))
    assert not list(_table_exchange_tiles(CAPS, turn))
    for changes in (dict(warp_size=32), dict(supports_tle_smem=False), dict(supports_fast_trig=True),
                    dict(supports_packed_u64_io=False), dict(supports_smem_swizzle=False),
                    dict(supports_wave_gather=False)):
        caps = replace(CAPS, **changes)
        assert not supports_table_exchange(caps)
        assert not list(_table_exchange_tiles(caps, spec))
    assert not list(_table_exchange_tiles(replace(CAPS, max_shared_memory_bytes=2048), spec))


def test_wave_sized_mixed_row():
    spec = replace(plane(384, 256, False), resident_stockham_pack=1, factors=(8, 8, 6))
    assert select_config(CAPS, spec).num_warps == 1
    assert select_config(replace(CAPS, supports_fast_trig=True), spec).num_warps >= 2


@pytest.mark.parametrize("batch", [1, 8])
def test_sparse_complex_leaf(batch):
    spec = TransformSpec("leaf_c2c", 4096, batch_hint=batch)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.algorithm == "stockham_reg" and cfg.num_warps == 8
    assert cfg.stage_radices == (8,) * 4
    assert select_config(replace(CAPS, max_shared_memory_bytes=32768), spec).algorithm != "stockham_reg"
    with pytest.raises(ValueError, match="scalar fallback"):
        select_config(CAPS, spec, mode="fallback")


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("side", ["fourstep_row", "fourstep_col"])
def test_packed_fourstep_short_digits(direction, side):
    spec = TransformSpec("leaf_c2c", 512, direction=direction, io_layout=side, n1=512, n2=512,
                         batch_hint=512, packed_fourstep_axis=True)
    cfg = select_config(CAPS, spec, mode="slice2")
    assert cfg.stage_radices == (8, 8, 8)
    assert cfg.inner_pack == 8 and cfg.num_warps == 8
    assert cfg.inner_pack * spec.length * spec.complex_bytes <= CAPS.max_shared_memory_bytes // 2
    generate_kernel(spec, cfg, CAPS)
    plain = select_config(CAPS, replace(spec, packed_fourstep_axis=False), mode="slice2")
    assert plain == cfg
    if side == "fourstep_row":
        assert cfg.fourstep_twiddle == "recurrence"
        assert {"table", "recurrence"} <= {
            c.fourstep_twiddle for c in plan_axis_candidates(CAPS, spec, "slice2")
        }
    assert select_config(CAPS, replace(spec, batch_hint=1024), mode="slice2") != cfg


@pytest.mark.parametrize("column", [True, False])
def test_single_buffer_pair_access_and_stripes(column):
    spec = plane(1024, 512, column)
    base = next(_table_exchange_tiles(CAPS, spec))
    cfg = replace(base, packed_smem=True, stripe_output=column)
    validate_config(CAPS, spec, cfg)
    kernel = generate_kernel(spec, cfg, CAPS)
    assert "dtype=tl.uint64" in kernel.source and "_packed_local" in kernel.kernel_name
    assert ("for stripe in tl.static_range(2)" in kernel.source) == column
    assert cfg.fingerprint != base.fingerprint
    for change in [dict(smem_buffers=2), dict(io_mode="scalar")]:
        with pytest.raises(ValueError, match="binary plane"):
            validate_config(CAPS, spec, replace(cfg, **change))
    if not column:
        with pytest.raises(ValueError, match="output stripes"):
            validate_config(CAPS, spec, replace(cfg, stripe_output=True))


@pytest.mark.parametrize("half", [256, 512, 2048])
@pytest.mark.parametrize("inverse", [True, False])
def test_paired_edge_matches_numpy_inplace(half, inverse):
    n, batch = half * 2, 2
    spec = TransformSpec("leaf_c2c", half, direction="inverse" if inverse else "forward",
                         real_boundary="packed_c2r" if inverse else "packed_r2c", batch_hint=batch)
    cfg = select_config(CAPS, spec, mode="slice2")
    assert cfg.algorithm == "coop_smem" and cfg.stage_radices[0 if inverse else -1] == 2
    assert max(cfg.stage_radices) <= 8 and cfg.smem_buffers == cfg.batch_pack == 1
    artifact = generate_kernel(spec, cfg, CAPS)
    assert ("_paired_input" if inverse else "_paired_tail") in artifact.kernel_name
    x = np.random.default_rng(541).normal(size=(batch, n)).astype(np.float32)
    spectrum = np.fft.rfft(x.astype(np.float64)).astype(np.complex64).view(np.float32)
    buf = (spectrum if inverse else np.pad(x, ((0, 0), (0, 2)))).ravel().tolist() + [57., 73.]
    distances = (half + 1, n + 2) if inverse else (n + 2, half + 1)
    sim.TestV2Slice2Numerical._launch(artifact, spec, buf, buf, (batch, 1, 1), batch, *distances)
    assert buf[-2:] == [57., 73.]
    actual = np.asarray(buf[:-2]).reshape(batch, n + 2)
    expected = np.fft.irfft(spectrum.view(np.complex64).astype(np.complex128)) * n if inverse else spectrum
    error = np.linalg.norm(actual[:, :expected.shape[1]] - expected) / np.linalg.norm(expected)
    assert error < 3e-6


def test_real_sector_tail_and_volume_candidates():
    odd = plane(1024, 513, True)
    assert select_config(CAPS, odd).batch_pack == 8
    assert select_config(replace(CAPS, max_shared_memory_bytes=32768), odd).batch_pack == 4
    aligned = replace(plane(128, 128, True), volume_strips=True, batch_hint=128 ** 2)
    candidates = plan_axis_candidates(CAPS, aligned, "slice4")
    assert candidates[0].batch_pack == 32
    assert {16, 32, 64} <= {cfg.batch_pack for cfg in candidates}
    for cfg in candidates:
        assert cfg.batch_pack * aligned.length * aligned.complex_bytes <= CAPS.max_shared_memory_bytes
        validate_config(CAPS, aligned, cfg)
    assert all(c.batch_pack <= 8 for c in plan_axis_candidates(CAPS, replace(aligned, dense_volume_axis=False,
                               volume_strips=False), "slice4"))
