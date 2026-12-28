"""Capability and resource boundaries for table-driven Stockham exchange."""
from dataclasses import replace

import pytest

from flagfft_codegen.v2.config import (
    AxisLayout, HardwareCapabilities, TransformSpec, _table_exchange_tiles, select_config,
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
    assert plain != cfg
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
