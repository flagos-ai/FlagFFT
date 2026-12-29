"""Capability and resource boundaries for table-driven Stockham exchange."""
from dataclasses import replace

import numpy as np
import pytest

import test_v2_unified_generator as sim

from flagfft_codegen.v2.config import (
    AxisLayout, HardwareCapabilities, TransformSpec, _table_exchange_tiles, plan_axis_candidates, select_config,
    supports_local_exchange, validate_config,
)
from flagfft_codegen.v2.generator import generate_kernel


CAPS = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                            supports_grouped_volume_exchange=True)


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
    original = next(_table_exchange_tiles(CAPS, spec))
    if cfg.linear_smem:
        assert column and sorted(cfg.stage_radices) == sorted(original.stage_radices)
        assert cfg.batch_pack in (original.batch_pack, 2 * original.batch_pack)
    else:
        assert replace(cfg, packed_smem=False, stripe_output=False) == original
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
    for changes in (dict(supports_tle_smem=False), dict(supports_packed_u64_io=False)):
        caps = replace(CAPS, **changes)
        assert not supports_local_exchange(caps)
        assert not list(_table_exchange_tiles(caps, spec))
    for changes in (dict(supports_fast_trig=True), dict(supports_smem_swizzle=False),
                    dict(warp_size=32, supports_wave_gather=False)):
        caps = replace(CAPS, **changes)
        assert supports_local_exchange(caps)
        assert list(_table_exchange_tiles(caps, spec))
    assert not list(_table_exchange_tiles(replace(CAPS, warp_size=32), spec))
    assert not list(_table_exchange_tiles(replace(CAPS, max_shared_memory_bytes=2048), spec))


def test_wave_sized_mixed_row():
    spec = replace(plane(384, 256, False), resident_stockham_pack=1, factors=(8, 8, 6))
    cfg = select_config(CAPS, spec)
    assert cfg.packed_register_exchange and cfg.num_warps == 2
    assert cfg.stage_radices[-1] == 3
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
    assert select_config(CAPS, replace(spec, batch_hint=1024), mode="slice2") == cfg
    assert select_config(CAPS, replace(spec, batch_hint=513), mode="slice2") != cfg
    assert select_config(CAPS, replace(spec, batch_hint=1024, packed_fourstep_axis=False), mode="slice2") == cfg


@pytest.mark.parametrize("column", [True, False])
def test_single_buffer_pair_access_and_stripes(column):
    spec = plane(1024, 512, column)
    base = next(t for t in _table_exchange_tiles(CAPS, spec) if t.algorithm == "coop_smem")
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


@pytest.mark.parametrize("half", [256, 512, 1024, 2048, 4096])
@pytest.mark.parametrize(("inverse", "force_pair"), [(False, False), (True, False), (True, True)])
def test_paired_edge_matches_numpy_inplace(half, inverse, force_pair):
    n, batch = half * 2, 2
    spec = TransformSpec("leaf_c2c", half, direction="inverse" if inverse else "forward",
                         real_boundary="packed_c2r" if inverse else "packed_r2c", batch_hint=batch)
    tiles = plan_axis_candidates(CAPS, spec, mode="slice2")
    cfg = next(c for c in tiles if c.stage_radices[0] == 2 and c.algorithm == "coop_smem") if force_pair else tiles[0]
    assert cfg.smem_buffers == cfg.batch_pack == 1
    artifact = generate_kernel(spec, cfg, CAPS)
    if force_pair:
        assert "_paired_input" in artifact.kernel_name
    else:
        assert cfg.packed_register_exchange and max(cfg.stage_radices) <= 8
        if not inverse:
            assert "tl.gather(mirror" in artifact.source
            assert any(c.algorithm == "coop_smem" and c.stage_radices[-1] == 2 for c in tiles)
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
    assert (candidates[0].batch_pack, candidates[0].stage_radices) == (16, (4, 4, 8))
    outer = replace(plane(128, 128 ** 2, True), volume_strips=True)
    far = plan_axis_candidates(CAPS, outer, "slice4")
    assert (far[0].batch_pack, far[0].stage_radices) == (32, (8, 4, 4))
    row = replace(plane(128, 128, False), volume_strips=True, batch_hint=128 ** 2)
    variants = plan_axis_candidates(CAPS, row, "slice4")
    assert variants[0].packed_register_exchange and variants[0].batch_pack > 1
    assert {c.reorder_output_in_wave for c in variants if c.algorithm == "wave_dif"} == {False, True}
    assert {16, 32, 64} <= {cfg.batch_pack for cfg in candidates}
    for cfg in candidates:
        assert cfg.batch_pack * aligned.length * aligned.complex_bytes <= CAPS.max_shared_memory_bytes
        validate_config(CAPS, aligned, cfg)
    assert all(c.batch_pack <= 8 for c in plan_axis_candidates(CAPS, replace(aligned, dense_volume_axis=False,
                               volume_strips=False), "slice4"))


@pytest.mark.parametrize(("n", "batch"), [(64, 1), (256, 8), (512, 3), (1024, 8), (2048, 1)])
def test_sparse_rotation_search(n, batch):
    spec = TransformSpec("leaf_c2c", n, batch_hint=batch)
    caps = replace(CAPS, multiprocessor_count=64)
    configs = plan_axis_candidates(caps, spec, mode="slice4")
    assert configs[0].twiddle_mode in ("table", "table_recurrence")
    assert len(configs) > 1
    if configs[0].algorithm == "wave_dif":
        assert "compute" in {cfg.twiddle_mode for cfg in configs}
    for cfg in configs:
        generate_kernel(spec, cfg, caps)


@pytest.mark.parametrize(("n", "m", "direction", "real"), [
    (503, 1024, "forward", False), (983, 2048, "inverse", False), (2011, 4096, "forward", False),
    (661, 2048, "forward", True), (1301, 4096, "inverse", True),
])
@pytest.mark.parametrize("packed", [True, False])
def test_mirrored_prime_inplace(n, m, direction, real, packed):
    caps = replace(CAPS, multiprocessor_count=64)
    io = f"real_{direction}" if real else "complex"
    spec = TransformSpec("prime_leaf", n, conv_length=m, direction=direction, batch_hint=1, prime_io=io)
    tiles = plan_axis_candidates(caps, spec, mode="slice3")
    assert len(tiles) > 1
    assert all(max(t.stage_radices) <= 8 and t.smem_buffers == 1 for t in tiles)
    assert len({t.num_warps for t in tiles}) > 1
    for change in (dict(smem_buffers=2), dict(stage_radices=(8, 8)), dict(batch_pack=2)):
        with pytest.raises(ValueError):
            validate_config(caps, spec, replace(tiles[0], **change))
    validate_config(replace(caps, supports_fast_trig=True), spec, tiles[0])
    for bad in (replace(caps, supports_packed_u64_io=False), replace(caps, supports_tle_smem=False)):
        with pytest.raises(ValueError):
            validate_config(bad, spec, tiles[0])
    rng = np.random.default_rng(n)
    data = rng.normal(size=n) + 1j * rng.normal(size=n)
    inverse = direction == "inverse"
    sign = 1 if inverse else -1
    chirp = np.exp(sign * 1j * np.pi * (np.arange(n)**2 % (2 * n)) / n)
    padded = np.zeros(m, dtype=np.complex128)
    padded[:n], padded[1-n:] = chirp.conj(), chirp[:0:-1].conj()
    expected = n * np.fft.ifft(data) if inverse else np.fft.fft(data)

    def ptr(x):
        return sim._SimPointer(np.asarray(x, dtype=np.complex64).view(np.float32).tolist())

    assert tiles[0].packed_register_exchange
    cfg = replace(tiles[0], packed_register_exchange=packed)
    assert cfg in tiles
    kernel = generate_kernel(spec, cfg, caps)
    assert ("_packed_exchange" in kernel.kernel_name) == packed
    assert ("tle.gpu.alloc" in kernel.source) != packed
    memory = ptr(data)
    src_stride = dst_stride = n
    if real:
        half = n // 2 + 1
        if inverse:
            src_stride, dst_stride = half, 2 * half
            # The imaginary component at DC is deliberately nonzero.
            memory = ptr(data[:half])
            expected = n * np.fft.irfft(data[:half], n=n)
        else:
            src_stride, dst_stride = 2 * half, half
            memory = sim._SimPointer(np.pad(data.real.astype(np.float32), (0, 2 * half - n)).tolist())
            expected = np.fft.rfft(data.real)
    memory.buf.extend([57., 73.])
    sim._run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1), memory, memory,
                              ptr(np.exp(-2j * np.pi * np.arange(m) / m)), ptr(chirp),
                              ptr(np.fft.fft(padded) / m), ptr([]), 1, src_stride, dst_stride)
    assert memory.buf[-2:] == [57., 73.]
    output = np.asarray(memory.buf[:-2], dtype=np.float32)
    actual = output[:n] if real and inverse else output.view(np.complex64)
    assert np.linalg.norm(actual - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize(("n", "width", "volume"), [(192, 64, True), (768, 64, False), (320, 32, True)])
@pytest.mark.parametrize("inverse", [False, True])
def test_mixed_columns_with_padding(n, width, volume, inverse):
    axis = AxisLayout(width, width + 8, n * (width + 8), True)
    spec = TransformSpec("leaf_c2c", n, input_axis=axis, output_axis=axis, batch_hint=width,
                         direction="inverse" if inverse else "forward", volume_strips=volume,
                         resident_stockham_pack=0 if volume else 4)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.batch_pack > 1 and max(cfg.stage_radices) <= 8
    for candidate in plan_axis_candidates(CAPS, spec, mode="slice4"):
        validate_config(CAPS, spec, candidate)
        generate_kernel(spec, candidate, CAPS)
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, width)) + 1j * rng.normal(size=(n, width))
    buf = np.pad(x.astype(np.complex64), ((0, 0), (0, 8)), constant_values=57).view(np.float32).ravel().tolist()
    artifact = generate_kernel(spec, cfg, CAPS)
    grid = (width // cfg.batch_pack, 1, 1)
    sim.TestV2Slice2Numerical._launch(artifact, spec, buf, buf, grid, width, axis.row_pitch, axis.row_pitch)
    output = np.asarray(buf, dtype=np.float32).view(np.complex64).reshape(n, axis.row_pitch)
    assert np.all(output[:, width:] == 57)
    expected = n * np.fft.ifft(x, axis=0) if inverse else np.fft.fft(x, axis=0)
    assert np.linalg.norm(output[:, :width] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize(("n1", "n2", "batch"), [(256, 512, 1), (512, 1024, 1), (256, 256, 3),
                                                     (192, 384, 1), (160, 320, 2), (240, 400, 1),
                                                     (255, 364, 1), (183, 176, 1), (510, 650, 1)])
@pytest.mark.parametrize("gather", [True, False])
def test_fourstep_recovery_pairs(n1, n2, batch, gather):
    caps = CAPS if gather else replace(CAPS, warp_size=32, supports_wave_gather=False)
    spec = TransformSpec("leaf_c2c", n2, n1=n1, n2=n2, io_layout="fourstep_col", batch_hint=batch * n1,
                         packed_fourstep_axis=True, fused_packed_forward_col=True)
    candidates = plan_axis_candidates(caps, spec, "slice2")
    cfg = candidates[0]
    assert len({c.inner_pack for c in candidates}) >= 2
    for c in candidates:
        g = generate_kernel(spec, c, caps)
        assert "twiddle_ptr" in g.arg_names and "_packed_forward" in g.kernel_name
    for change in (dict(inner_pack=1), dict(reverse_fourstep_axis="output")):
        with pytest.raises(ValueError, match="paired FourStep"):
            validate_config(caps, spec, replace(cfg, **change))
    # A reduced number of strips exercises DC, Nyquist and the partial
    # tile in the simulator without running the whole device-sized grid.
    n1 = 2 * cfg.inner_pack - int(n2 & (n2 - 1) != 0)
    spec = replace(spec, n1=n1, batch_hint=batch * n1)
    g = generate_kernel(spec, cfg, caps)
    assert ("tl.gather(" in g.source) == gather
    assert ("tl.join(_hi, _lo)" in g.source) != gather
    half = n1 * n2
    signal = np.random.default_rng(76).normal(size=(batch, 2 * half)).astype(np.float32)
    row = np.fft.fft(signal.view(np.complex64).reshape(batch, n1, n2), axis=1)
    row *= np.exp((-2j * np.pi / half) * np.outer(np.arange(n1), np.arange(n2)))

    def ptr(x):
        return sim._SimPointer(np.ascontiguousarray(x, dtype=np.complex64).view(np.float32).ravel().tolist(), "f32")

    out = [np.nan] * (batch * (2 * half + 2)) + [33., -17.]
    sim._run_simulated_kernel(
        g.source, g.kernel_name, ((2 * (n1 // 2 + 1) + cfg.inner_pack - 1) // cfg.inner_pack, batch, 1), ptr(row), sim._SimPointer(out, "f32"),
        ptr(np.exp((-2j * np.pi / n2) * np.arange(n2))),
        ptr(np.exp(-1j * np.pi * np.r_[np.arange(n1) / half, np.arange(n2) / n2])),
        2 * (n1 // 2 + 1), half, half + 1,
    )
    assert out[-2:] == [33., -17.]
    actual = np.asarray(out[:-2], dtype=np.float32).view(np.complex64).reshape(batch, -1)
    expected = np.fft.rfft(signal.astype(np.float64))
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 3e-6
    assert np.all(actual[:, (0, -1)].imag == 0.)


@pytest.mark.parametrize(("n", "factors"), [(384, (4, 4, 4, 2, 3)), (768, (4, 4, 4, 4, 3)),
                                           (512, (8, 4, 4, 4))])
@pytest.mark.parametrize("inverse", [False, True])
def test_plane_row_order_and_tail(n, factors, inverse):
    spec = replace(plane(n, 512, False, "inverse" if inverse else "forward"),
                   resident_stockham_pack=int(bool(n & (n - 1))))
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.stage_radices == factors
    artifact = generate_kernel(spec, cfg, CAPS)
    raw = np.random.default_rng(1106).normal(size=n * 2).astype(np.float32)
    buf = raw.tolist() + [34., -91.]
    sim.TestV2Slice2Numerical._launch(artifact, spec, buf, buf, (1, 1, 1), 1, n, n)
    assert buf[-2:] == [34., -91.]
    x = raw.view(np.complex64).astype(np.complex128)
    expected = n * np.fft.ifft(x) if inverse else np.fft.fft(x)
    result = np.asarray(buf[:-2], dtype=np.float32).view(np.complex64)
    assert np.linalg.norm(result - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("n", [256, 512, 1024, 2048, 4096, 8192])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_sparse_packed_register_banks(n, direction):
    spec = TransformSpec("leaf_c2c", n, batch_hint=2, direction=direction)
    configs = plan_axis_candidates(CAPS, spec, mode="slice4")
    cfg = configs[0]
    assert cfg.packed_register_exchange and cfg.num_warps * CAPS.warp_size * max(cfg.stage_radices) == n
    assert any(not c.packed_register_exchange for c in configs)
    assert cfg.fingerprint != replace(cfg, packed_register_exchange=False).fingerprint
    with pytest.raises(ValueError, match="packed register exchange"):
        validate_config(CAPS, spec, replace(cfg, batch_pack=2))
    raw = np.random.default_rng(37).normal(size=(2, n * 2)).astype(np.float32)
    buf = raw.ravel().tolist() + [-97., 51.]
    g = generate_kernel(spec, cfg, CAPS)
    sim.TestV2Slice2Numerical._launch(g, spec, buf, buf, (3, 1, 1), 2, n, n)
    x = raw.view(np.complex64).astype(np.complex128)
    expected = np.fft.fft(x) if direction == "forward" else n * np.fft.ifft(x)
    result = np.asarray(buf[:-2], dtype=np.float32).view(np.complex64).reshape(2, -1)
    assert np.linalg.norm(result - expected) < 2e-6 * np.linalg.norm(expected)
    assert buf[-2:] == [-97., 51.]


@pytest.mark.parametrize("n", [256, 512, 1024])
def test_fourstep_producer_ends_with_full_lane_bank(n):
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=n, io_layout="fourstep_row", batch_hint=n,
                         packed_fourstep_axis=True)
    configs = plan_axis_candidates(CAPS, spec, mode="slice2")
    row = configs[0]
    assert row.stage_radices[-1] == max(row.stage_radices)
    assert row.num_warps * CAPS.warp_size * row.stage_radices[-1] == n * row.inner_pack
    assert any(c.stage_radices != row.stage_radices for c in configs)

@pytest.mark.parametrize(("n1", "pfa"), [
    (160, False), (192, False), (256, False), (320, False), (384, False), (187, True), (255, True), (510, True),
    (476, True),
])
def test_inverse_fourstep_recovery_phases(n1, pfa):
    batch = 2
    spec = TransformSpec("leaf_c2c", n1, n1=n1, n2=256, io_layout="fourstep_row",
                         direction="inverse", batch_hint=batch * 256,
                         packed_fourstep_axis=True, fused_packed_inverse_row=True)
    cfg = select_config(CAPS, spec, mode="slice2")
    assert cfg.algorithm == "coop_smem" and cfg.pfa_active(spec, CAPS) == pfa
    if not pfa:
        assert max(cfg.stage_radices) <= 8
    n2 = cfg.inner_pack + 1
    spec = replace(spec, n2=n2, batch_hint=batch * n2)
    use_crt = cfg.reverse_fourstep_axis == "row" and cfg.fourstep_twiddle == "recurrence"
    g = generate_kernel(spec, cfg if use_crt else replace(cfg, fourstep_twiddle="table"), CAPS)
    assert g.requires_root_table and g.arg_names[2:4] == ("roots_ptr", "twiddle_ptr")
    half = n1 * n2
    rng = np.random.default_rng(n1)
    data = rng.normal(size=(batch, half + 1)) + 1j * rng.normal(size=(batch, half + 1))
    packed = data[:, :-1]
    peer = data[:, :0:-1].conj()
    wave = np.exp(1j * np.pi * np.arange(half) / half)
    combined = (packed + peer) + 1j * wave * (packed - peer)
    combined[:, 0] = packed[:, 0].real + peer[:, 0].real + 1j * (packed[:, 0].real - peer[:, 0].real)
    phase = np.exp((2j * np.pi / half) * np.outer(np.arange(n1), np.arange(n2)))
    expected = n1 * np.fft.ifft(combined.reshape(batch, n1, n2), axis=1) * phase
    roots = np.exp(1j * np.pi * np.r_[2 * np.arange(n1) / n1, np.arange(n1) / n1, np.arange(n2) / half])

    def ptr(x):
        return sim._SimPointer(np.ascontiguousarray(x, dtype=np.complex64).view(np.float32).ravel().tolist(), "f32")

    if use_crt:
        group, stride = g.fourstep_twiddle_group_size, g.fourstep_twiddle_stride
        step = g.fourstep_twiddle_crt_step
        other = n1 + 1 - step
        anchors = [(d * step + k * other) % n1 for d in range(0, n1 // stride, group) for k in range(stride)]
        phase = np.exp((2j * np.pi / half) * np.outer([step, step - n1, *anchors], np.arange(n2)))
    out = [np.nan] * (batch * 2 * half) + [-37., 18.]
    sim._run_simulated_kernel(g.source, g.kernel_name, (2, batch, 1), ptr(data), sim._SimPointer(out, "f32"),
                              ptr(roots), ptr(phase), n2, half + 1, half)
    assert out[-2:] == [-37., 18.]
    result = np.asarray(out[:-2], dtype=np.float32).view(np.complex64)
    assert np.linalg.norm(result - expected.ravel()) < 3e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize(("n1", "n2", "paired"), [
    (255, 364, True), (510, 650, True), (255, 323, False), (187, 256, True), (221, 256, True),
])
def test_coprime_row_distinguishes_fft_and_recovery_roots(n1, n2, paired):
    row = TransformSpec("leaf_c2c", n1, n1=n1, n2=n2, io_layout="fourstep_row",
                        batch_hint=3 * n2, direction="inverse", packed_fourstep_axis=True)
    for recover in (False, True):
        spec = replace(row, fused_packed_inverse_row=recover, preflight_launch=recover)
        cfg = select_config(CAPS, spec, mode="slice2")
        assert cfg.pfa_active(spec, CAPS)
        artifact = generate_kernel(spec, cfg, CAPS)
        assert artifact.requires_root_table == recover
        assert ("roots_ptr" in artifact.source) == recover
        tables = ("roots_ptr", "twiddle_ptr") if recover else ("twiddle_ptr",)
        assert artifact.arg_names == ("in_ptr", "out_ptr", *tables, "nbatch", "in_dist", "out_dist")
        assert len(artifact.signature.split(",")) == len(artifact.arg_names)

    col = replace(row, length=n2, direction="forward", io_layout="fourstep_col",
                  batch_hint=3 * n1, fused_packed_forward_col=True)
    if not paired:
        # The larger prime digit cannot fit the one-bank register budget.
        with pytest.raises(ValueError, match="paired FourStep"):
            select_config(CAPS, col, mode="slice2")
        col = replace(col, fused_packed_forward_col=False)
    cfg = select_config(CAPS, col, mode="slice2")
    artifact = generate_kernel(col, cfg, CAPS)
    assert ("twiddle_ptr" in artifact.arg_names) == col.fused_packed_forward_col
    assert artifact.requires_root_table == ("roots_ptr" in artifact.arg_names)
    if col.fused_packed_forward_col:
        assert not cfg.pfa_active(col, CAPS)
        with pytest.raises(ValueError, match="paired FourStep"):
            validate_config(CAPS, col, replace(cfg, use_pfa=True))


@pytest.mark.parametrize(("n1", "n2"), [(96, 128), (80, 96), (120, 160)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_batched_fourstep_short_and_register_candidates(n1, n2, direction):
    batch = 2
    size = n1 * n2
    raw = np.random.default_rng(80).normal(size=(batch, size * 2)).astype(np.float32)
    x = raw.view(np.complex64).astype(np.complex128)
    expected = np.fft.fft(x) if direction == "forward" else size * np.fft.ifft(x)
    for register in (False, True):
        src = raw.ravel().tolist() + [87., 65.]
        for n, count, side in ((n1, n2, "fourstep_row"), (n2, n1, "fourstep_col")):
            spec = TransformSpec("leaf_c2c", n, direction=direction, n1=n1, n2=n2,
                                 io_layout=side, batch_hint=count * batch)
            choices = plan_axis_candidates(CAPS, spec, mode="slice2")
            assert choices[0].inner_pack > 1 and max(choices[0].stage_radices) <= 8
            cfg = choices[0]
            if register and n // (n & -n) in (1, 3, 5):
                cfg = next(c for c in choices if c.packed_register_exchange)
            kernel = generate_kernel(spec, cfg, CAPS)
            blocks = (count + cfg.inner_pack - 1) // cfg.inner_pack
            dst = [np.nan] * (2 * batch * size) + [87., 65.]
            sim.TestV2Slice2Numerical._launch(kernel, spec, src, dst, (blocks, batch, 1), count, size, size)
            assert dst[-2:] == [87., 65.]
            src = dst
        y = np.asarray(src[:-2], dtype=np.float32).view(np.complex64).reshape(batch, size)
        assert np.linalg.norm(y - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("multiplier", [10, 12, 14])
def test_partial_large_plane_needs_whole_plan_verification(multiplier):
    short = multiplier * CAPS.warp_size
    long = CAPS.max_shared_memory_bytes // (2 * 8)
    spec = TransformSpec("leaf_c2c", short, n1=short, n2=long, batch_hint=long, io_layout="fourstep_row")
    candidates = plan_axis_candidates(CAPS, spec, mode="slice2")
    assert candidates[0].algorithm == "coop_smem" and not candidates[0].stage_radices
    assert any(c.stage_radices and max(c.stage_radices) <= 8 for c in candidates[1:])


def test_sparse_plane_preserves_wave_local_axes():
    n = 2 * CAPS.warp_size
    for side in ("fourstep_row", "fourstep_col"):
        spec = TransformSpec("leaf_c2c", n, n1=n, n2=n, io_layout=side, batch_hint=n)
        assert select_config(CAPS, spec, mode="slice2").algorithm == "wave_dif"


@pytest.mark.parametrize("row", [True, False])
@pytest.mark.parametrize(("a", "b"), [(1024, 1024), (1024, 2048), (1536, 1024)])
def test_large_fourstep_local_budget(a, b, row):
    n, count = (a, b) if row else (b, a)
    spec = TransformSpec("leaf_c2c", n, n1=a, n2=b, batch_hint=count,
                         io_layout="fourstep_row" if row else "fourstep_col")
    cfg = select_config(CAPS, spec, mode="slice2")
    assert max(cfg.stage_radices) <= 8 and cfg.inner_pack >= 2
    rounded = 1 << (n - 1).bit_length()
    assert cfg.inner_pack * rounded * spec.complex_bytes <= CAPS.max_shared_memory_bytes // 2
    assert cfg.num_warps * CAPS.warp_size <= CAPS.max_threads_per_block
    generate_kernel(spec, cfg, CAPS)
    assert any(c.inner_pack > cfg.inner_pack for c in plan_axis_candidates(CAPS, spec, "slice2"))


@pytest.mark.parametrize("n", [384, 640, 768, 960, 1152, 1280, 1536, 1920, 2304, 3072])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_resident_mixed_register_row(n, direction):
    spec = TransformSpec("leaf_c2c", n, direction=direction, batch_hint=2, resident_stockham_pack=1)
    cfg = select_config(CAPS, spec, mode="slice4")
    tail = n // (n & -n)
    if tail == 3 and n // (2 * tail) > 2 * CAPS.warp_size:
        tail *= 2
    assert cfg.packed_register_exchange and cfg.stage_radices[-1] == tail
    assert all(not (r & (r - 1)) for r in cfg.stage_radices[:-1])
    assert cfg.batch_pack == 1 and cfg.num_warps * CAPS.warp_size <= CAPS.max_threads_per_block
    x = np.random.default_rng(n).standard_normal((2, n * 2)).astype(np.float32)
    data = x.ravel().tolist() + [92., -59.]
    kernel = generate_kernel(spec, cfg, CAPS)
    sim.TestV2Slice2Numerical._launch(kernel, spec, data, data, (3, 1, 1), 2, n, n)
    assert data[-2:] == [92., -59.]
    y = np.asarray(data[:-2], np.float32).view(np.complex64).reshape(2, n)
    values = x.view(np.complex64).astype(np.complex128)
    expected = np.fft.fft(values) if direction == "forward" else n * np.fft.ifft(values)
    assert np.linalg.norm(y - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("length", [256, 512])
def test_multiwave_inverse_column_keeps_tail(length):
    lines = CAPS.warp_size + 1
    axis = AxisLayout(lines, lines, length * lines, True)
    spec = TransformSpec("leaf_c2c", length, direction="inverse", input_axis=axis, output_axis=axis,
                         batch_hint=3 * lines, volume_strips=True)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert max(cfg.stage_radices) <= 8 and cfg.batch_pack * spec.complex_bytes >= 64
    assert cfg.batch_pack * length * spec.complex_bytes <= CAPS.max_shared_memory_bytes
    validate_config(CAPS, spec, cfg)


@pytest.mark.parametrize("length", [48, 64, 80, 96, 120, 128, 240])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_strips_cross_odd_half_spectrum_pitch(length, direction):
    planes, lines = 3, 33
    pitch = lines + 2
    axis = AxisLayout(lines, pitch, length * pitch, True)
    spec = TransformSpec("leaf_c2c", length, direction=direction, input_axis=axis, output_axis=axis,
                         batch_hint=planes * lines, volume_strips=True)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.batch_pack > 1 and lines % cfg.batch_pack
    rng = np.random.default_rng(911)
    x = rng.standard_normal((planes, length, lines)) + 1j * rng.standard_normal((planes, length, lines))
    data = np.pad(x, ((0, 0), (0, 0), (0, 2)), constant_values=43.).astype(np.complex64)
    memory = data.view(np.float32).ravel().tolist() + [41., 23.]
    kernel = generate_kernel(spec, cfg, CAPS)
    grid = ((spec.batch_hint + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
    sim.TestV2Slice2Numerical._launch(kernel, spec, memory, memory, grid, spec.batch_hint, pitch, pitch)
    result = np.asarray(memory[:-2], np.float32).view(np.complex64).reshape(data.shape)
    assert memory[-2:] == [41., 23.] and np.all(result[:, :, lines:] == 43.)
    expected = np.fft.fft(x, axis=1) if direction == "forward" else length * np.fft.ifft(x, axis=1)
    assert np.linalg.norm(result[:, :, :lines] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("n", [64, 128])
def test_multirow_register_tile_masks_last_rows(n, direction):
    spec = replace(plane(n, 8192, False, direction), volume_strips=True)
    candidates = plan_axis_candidates(CAPS, spec, mode="slice4")
    cfg = candidates[0]
    assert cfg.packed_register_exchange and cfg.leaf_pack > 1
    assert any(c.algorithm == "wave_dif" for c in candidates)
    limited = replace(spec, batch_hint=2)
    assert select_config(CAPS, limited, mode="slice4") != cfg
    rows = cfg.leaf_pack + 3
    raw = np.random.default_rng(n).standard_normal((rows, n * 2)).astype(np.float32)
    memory = raw.ravel().tolist() + [13., 42.]
    art = generate_kernel(spec, cfg, CAPS)
    sim.TestV2Slice2Numerical._launch(art, spec, memory, memory, (2, 1, 1), rows, n, n)
    assert memory[-2:] == [13., 42.]
    y = np.asarray(memory[:-2], np.float32).view(np.complex64).reshape(rows, n)
    x = raw.view(np.complex64).astype(np.complex128)
    expected = np.fft.fft(x) if direction == "forward" else n * np.fft.ifft(x)
    assert np.linalg.norm(y - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("half", [32, 64, 128, 256])
@pytest.mark.parametrize("pad", [0, 2])
def test_short_volume_inverse_packs_complete_rows_and_masks_tail(half, pad):
    caps = replace(CAPS, multiprocessor_count=1)
    count = 67
    n = 2 * half
    spec = TransformSpec(
        "leaf_c2c", half, direction="inverse", real_boundary="packed_c2r", volume_strips=True,
        batch_hint=count, input_axis=AxisLayout(count, half + 1, count * (half + 1), False),
        output_axis=AxisLayout(count, n + pad, count * (n + pad), False),
    )
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.algorithm == "stockham_reg"
    assert cfg.batch_pack * half == caps.warp_size * cfg.num_warps * 4
    rows = cfg.batch_pack + 1
    x = np.random.default_rng(93).normal(size=(rows, n))
    spectrum = np.fft.rfft(x).astype(np.complex64)
    inp = spectrum.view(np.float32).ravel().tolist() + [-111., 12.]
    out = inp if pad else [0.] * (rows * n) + [-111., 12.]
    kernel = generate_kernel(spec, cfg, caps)
    expect_peer = half <= caps.warp_size * 2
    assert ("_partner = slot" in kernel.source) == expect_peer
    fallback = generate_kernel(spec, cfg, replace(caps, supports_wave_gather=False))
    assert "_partner = slot" not in fallback.source
    sim.TestV2Slice2Numerical._launch(kernel, spec, inp, out, (2, 1, 1), rows, half + 1, n + pad)
    assert out[-2:] == [-111., 12.]
    actual = np.asarray(out[:-2]).reshape(rows, n + pad)[:, :n]
    assert np.linalg.norm(actual - n * x) < 3e-6 * n * np.linalg.norm(x)


@pytest.mark.parametrize("n,lines", [(320, 19), (384, 31), (512, 519), (768, 17), (1024, 513), (2048, 267), (2048, 512)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_lane_major_exchange_preserves_padding_and_tail(n, lines, direction):
    caps = CAPS
    pitch = lines + 3
    axis = AxisLayout(lines, pitch, n * pitch, True)
    mixed = not (n & (n - 1) == 0)
    spec = TransformSpec("leaf_c2c", n, direction=direction, input_axis=axis, output_axis=axis,
                         batch_hint=lines, resident_stockham_pack=1 if mixed else 0)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.linear_smem
    if n <= 16 * caps.warp_size:
        assert cfg.packed_smem and "tl.permute" in generate_kernel(spec, cfg, caps).source
        choices = plan_axis_candidates(caps, spec, "slice4")
        assert any(t.linear_smem and not t.packed_smem for t in choices)
    assert cfg.fingerprint != replace(cfg, linear_smem=False).fingerprint
    validate_config(replace(caps, supports_fast_trig=True), spec, cfg)
    other = replace(caps, supports_tle_smem=False)
    if cfg.packed_smem:
        with pytest.raises(ValueError, match="packed or striped"):
            validate_config(other, spec, cfg)
    with pytest.raises(ValueError, match="linear exchange"):
        validate_config(other, spec, replace(cfg, packed_smem=False))
    kernel = generate_kernel(spec, cfg, caps)
    active = min(lines, cfg.leaf_pack + 1)
    x = np.random.default_rng(n).normal(size=(n, pitch, 2)).astype(np.float32).view(np.complex64)[..., 0]
    x[:, active:] = 33
    data = x.copy().view(np.float32).ravel().tolist() + [19., 43.]
    sim.TestV2Slice2Numerical._launch(kernel, spec, data, data, (2, 1, 1), active, pitch, pitch)
    y = np.array(data[:-2], dtype=np.float32).view(np.complex64).reshape(n, pitch)
    assert data[-2:] == [19., 43.] and np.all(y[:, active:] == 33)
    expected = np.fft.fft(x, axis=0) if direction == "forward" else n * np.fft.ifft(x, axis=0)
    assert np.linalg.norm(y[:, :active] - expected[:, :active]) < 2e-6 * np.linalg.norm(expected[:, :active])


@pytest.mark.parametrize("units", [17, 53, 80])
def test_short_volume_inverse_distributes_large_grids(units):
    caps = replace(CAPS, multiprocessor_count=units)
    half = caps.warp_size
    budget = units * caps.max_shared_memory_bytes // (8 * (half + 1))
    for count, waves in [(budget, 4), (budget + 1, 1)]:
        spec = TransformSpec(
            "leaf_c2c", half, direction="inverse", real_boundary="packed_c2r", volume_strips=True,
            batch_hint=count, input_axis=AxisLayout(count, half + 1, count * (half + 1), False),
            output_axis=AxisLayout(count, 2 * half, count * 2 * half, False),
        )
        cfg = select_config(caps, spec, mode="slice4")
        assert cfg.num_warps == waves and cfg.batch_pack == 4 * waves
        validate_config(caps, spec, cfg)


@pytest.mark.parametrize("is_real", [False, True])
@pytest.mark.parametrize("wave", [32, 64])
def test_completion_after_subwave_strip(is_real, wave):
    caps = replace(CAPS, warp_size=wave)
    n = 32
    lines = 8192
    spec = TransformSpec(
        "leaf_c2c", n, direction="inverse", real_boundary="packed_c2r" if is_real else "none",
        batch_hint=lines, completion_signal=True, volume_strips=True,
        input_axis=AxisLayout(lines, n + 1, lines * (n + 1), False) if is_real else
                   AxisLayout(lines, lines, n * lines, True),
        output_axis=AxisLayout(lines, 2 * n, 2 * n * lines, False) if is_real else
                    AxisLayout(lines, lines, n * lines, True),
    )
    cfg = select_config(caps, spec, mode="slice4")
    if wave > 32:
        assert cfg.leaf_pack >= wave // 2
    assert "completion_ptr" in generate_kernel(spec, cfg, caps).arg_names

@pytest.mark.parametrize("lines", [512, 1024, 1025, 2048])
def test_dual_bank_columns_keep_short_binary_grids(lines):
    n = 2 * CAPS.warp_size * CAPS.register_file_bytes_per_thread // 8
    spec = plane(n, lines, True)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.linear_smem
    full = CAPS.max_shared_memory_bytes // (n * spec.complex_bytes)
    assert cfg.batch_pack == (full if lines >= n or lines % 2 else full // 2)
    validate_config(CAPS, spec, cfg)

@pytest.mark.parametrize("n,rows,cols", [(5003, 128, 128), (12289, 128, 256), (23003, 256, 256)])
@pytest.mark.parametrize("kind", ["bluestein_prepare_row", "bluestein_pointwise_col", "bluestein_finish_row"])
def test_populated_table_convolution_grid(n, rows, cols, kind):
    caps = replace(CAPS, multiprocessor_count=96)
    batch = (8 * caps.multiprocessor_count + min(rows, cols) - 1) // min(rows, cols)
    spec = TransformSpec(kind, n, conv_length=rows * cols, n1=rows, n2=cols, batch_hint=batch)
    base = select_config(caps, spec, mode="slice3")
    assert base.prime_digit_order and base.batch_pack > 1
    assert base.packed_register_exchange == (max(rows, cols) <= 2 * caps.warp_size)
    if base.packed_register_exchange:
        assert max(base.stage_radices) <= 4
        assert base.batch_pack * spec.prime_axis * spec.complex_bytes <= caps.max_shared_memory_bytes
    assert base.num_warps in caps.legal_num_warps()
    assert (rows if kind == "bluestein_pointwise_col" else cols) % base.batch_pack == 0
    tiles = plan_axis_candidates(caps, spec, "slice3", max_candidates=8)
    assert tiles[0] == base and 1 < len(tiles) <= 8
    if base.packed_register_exchange:
        assert replace(base, packed_register_exchange=False) in tiles
    assert len({tile.batch_pack for tile in tiles}) > 1
    for tile in tiles:
        validate_config(caps, spec, tile)
        generate_kernel(spec, tile, caps)
    for count in (1, batch - 1):
        assert not select_config(caps, replace(spec, batch_hint=count), mode="slice3").prime_digit_order
    assert not select_config(replace(caps, warp_size=32), spec, mode="slice3").prime_digit_order
    for other in (replace(caps, supports_fast_trig=True), replace(caps, supports_smem_swizzle=False)):
        assert select_config(other, spec, mode="slice3").prime_digit_order


@pytest.mark.parametrize("kind", ["bluestein_prepare_row", "bluestein_pointwise_col", "bluestein_finish_row"])
def test_long_table_convolution_axis_respects_register_banks(kind):
    caps = replace(CAPS, multiprocessor_count=72)
    axis = caps.warp_size * caps.register_file_bytes_per_thread // 8
    spec = TransformSpec(kind, axis * axis // 2 - 3, n1=axis, n2=axis, conv_length=axis * axis,
                         batch_hint=32, prime_io="real_inverse", direction="inverse", prime_real_pair=True)
    cfg = select_config(caps, spec, mode="slice3")
    column = kind == "bluestein_pointwise_col"
    assert cfg.prime_digit_order == column
    if not column:
        assert cfg.packed_register_exchange and cfg.stage_radices[-1] == max(cfg.stage_radices)
        assert cfg.batch_pack * axis * spec.complex_bytes <= caps.max_shared_memory_bytes
        rows = plan_axis_candidates(caps, spec, "slice3", max_candidates=2)
        assert rows[0] == cfg and rows[1].prime_digit_order
        generate_kernel(spec, rows[1], caps)
    assert 2 * cfg.batch_pack * axis * spec.complex_bytes <= (
        cfg.num_warps * caps.warp_size * caps.register_file_bytes_per_thread
    )
    generate_kernel(spec, cfg, caps)
    wider = replace(caps, register_file_bytes_per_thread=2 * 16 * spec.complex_bytes)
    assert not select_config(wider, spec, mode="slice3").prime_digit_order


@pytest.mark.parametrize("rows", [512, 1024])
def test_single_convolution_column_coverage_and_replay(rows):
    caps = replace(CAPS, multiprocessor_count=rows // 4)
    columns = caps.warp_size * caps.register_file_bytes_per_thread // 8
    size = rows * columns
    spec = TransformSpec("bluestein_pointwise_col", size // 2 - 3, n1=rows, n2=columns,
                         conv_length=size, batch_hint=1)
    if rows < columns:
        assert not select_config(caps, spec, mode="slice3").prime_digit_order
        return
    chosen, shared = plan_axis_candidates(caps, spec, "slice3", max_candidates=2)
    assert chosen.prime_digit_order and chosen.batch_pack == 1
    assert not shared.prime_digit_order and shared.algorithm == "coop_smem"
    for tile in (chosen, shared):
        validate_config(caps, spec, tile)
        generate_kernel(spec, tile, caps)
    assert select_config(caps, spec, mode="fallback") == shared
    for other in (replace(caps, multiprocessor_count=caps.multiprocessor_count + 1),
                  replace(caps, warp_size=32), replace(caps, supports_packed_u64_io=False),
                  replace(caps, register_file_bytes_per_thread=caps.register_file_bytes_per_thread // 2)):
        assert not select_config(other, spec, mode="slice3").prime_digit_order


@pytest.mark.parametrize(("length", "lines", "planes"), [(256, 20513, 1), (512, 97, 117), (2048, 41, 71)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_streamed_columns_fit_both_grid_and_lds(length, lines, planes, direction):
    caps = replace(CAPS, multiprocessor_count=64)
    axis = AxisLayout(lines, lines, lines * length, True)
    spec = TransformSpec("leaf_c2c", length, input_axis=axis, output_axis=axis,
                         batch_hint=lines * planes, volume_strips=True, direction=direction)
    base = select_config(caps, spec, mode="slice4")
    assert max(base.stage_radices) <= 8 and base.batch_pack > 1
    assert base.batch_pack * length * spec.complex_bytes <= caps.max_shared_memory_bytes
    assert base.num_warps * caps.warp_size <= caps.max_threads_per_block
    assert base.linear_smem == (length * spec.complex_bytes > caps.warp_size * caps.register_file_bytes_per_thread)
    validate_config(caps, spec, base)
    generate_kernel(spec, base, caps)
    assert base in plan_axis_candidates(caps, spec, mode="slice4", max_candidates=8)


@pytest.mark.parametrize(("n", "m", "direction"), [(601, 2048, "forward"), (1013, 2048, "inverse"),
                                                  (1217, 4096, "forward")])
def test_stacked_chirp_column_preserves_guard_bins(n, m, direction):
    caps = replace(CAPS, multiprocessor_count=80)
    lines, pitch = 21, 23
    axis = AxisLayout(lines, pitch, n * pitch, True)
    spec = TransformSpec("prime_leaf", n, conv_length=m, direction=direction,
                         input_axis=axis, output_axis=axis, batch_hint=lines * 16)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.packed_register_exchange and cfg.smem_buffers == 1
    assert not select_config(caps, replace(spec, batch_hint=lines), mode="slice4").packed_register_exchange
    assert select_config(replace(caps, supports_fast_trig=True), spec, mode="slice4").packed_register_exchange
    ker = generate_kernel(spec, cfg, caps)
    rng = np.random.default_rng(m + n)
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    inverse = direction == "inverse"
    h = np.exp((1 if inverse else -1) * 1j * np.pi * (np.arange(n)**2 % (2 * n)) / n)
    padded = np.zeros(m, dtype=np.complex128)
    padded[:n], padded[1-n:] = h.conj(), h[:0:-1].conj()
    buf = np.full((n, pitch), 43 + 9j, dtype=np.complex64)
    buf[:, 0] = x

    def ptr(a):
        return sim._SimPointer(np.asarray(a, np.complex64).view(np.float32).ravel().tolist())

    mem = ptr(buf)
    sim._run_simulated_kernel(ker.source, ker.kernel_name, (1, 1, 1), mem, mem,
                              ptr(np.exp(-2j * np.pi * np.arange(m) / m)), ptr(h),
                              ptr(np.fft.fft(padded) / m), ptr([]), 1, pitch, pitch)
    out = np.asarray(mem.buf, np.float32).view(np.complex64).reshape(buf.shape)
    expected = n * np.fft.ifft(x) if inverse else np.fft.fft(x)
    assert np.array_equal(out[:, 1:], buf[:, 1:])
    assert np.linalg.norm(out[:, 0] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("batch", [13, 32, 55])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_subwave_ct_groups_do_not_cross_transform_boundaries(batch, direction):
    n, wave = CAPS.warp_size // 4, CAPS.warp_size
    caps = replace(CAPS, multiprocessor_count=2 * wave)
    spec = TransformSpec("leaf_c2c", n, batch_hint=batch, direction=direction)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.algorithm == "wave_dif" and cfg.batch_pack * n == wave
    assert cfg.reorder_output_in_wave and cfg.num_warps == 1
    candidates = plan_axis_candidates(caps, spec, "slice4", max_candidates=4)
    assert candidates[0] == cfg and any(c.algorithm == "thread_local" for c in candidates)
    assert not select_config(caps, replace(spec, batch_hint=1), mode="slice4").reorder_output_in_wave
    short = replace(spec, length=n // 2)
    assert select_config(replace(caps, register_file_bytes_per_thread=64),
                         short, mode="slice4").algorithm != "wave_dif"
    rng = np.random.default_rng(batch)
    x = (rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))).astype(np.complex64)
    memory = x.view(np.float32).ravel().tolist() + [53., 17.]
    ker = generate_kernel(spec, cfg, caps)
    grid = ((batch + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
    sim.TestV2Slice2Numerical._launch(ker, spec, memory, memory, grid, batch, n, n)
    out = np.asarray(memory[:-2], np.float32).view(np.complex64).reshape(x.shape)
    expected = n * np.fft.ifft(x) if direction == "inverse" else np.fft.fft(x)
    assert memory[-2:] == [53., 17.]
    assert np.linalg.norm(out - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_interleaved_digit_sweep_matches_independent_chirps(direction):
    from flagfft_codegen.v2.config import OptimizationConfig, PRIME_AXES

    def ptr(a):
        return sim._SimPointer(np.asarray(a, np.complex64).view(np.float32).ravel().tolist())

    n, m, rows, cols, batch = 59, 128, 8, 16, 2
    rng = np.random.default_rng(n)
    x = rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))
    inverse = direction == "inverse"
    h = np.exp((1 if inverse else -1) * 1j * np.pi * (np.arange(n)**2 % (2 * n)) / n)
    t = np.zeros(m, complex)
    t[:n], t[1-n:] = h.conj(), h[:0:-1].conj()
    spectrum = np.ascontiguousarray(np.fft.fft(t).reshape(cols, rows).T / m)
    tw = np.exp(-2j * np.pi * np.outer(np.arange(rows), np.arange(cols)) / m)
    mem, work = ptr(x), ptr(np.zeros(batch * m))
    for kind, axis, src, dst in zip(PRIME_AXES, (rows, cols, rows), (mem, work, work), (work, work, mem)):
        spec = TransformSpec(kind, n, direction=direction, conv_length=m, n1=rows, n2=cols, batch_hint=batch)
        cfg = OptimizationConfig(algorithm="stockham_reg", exchange="register_permute",
                                 prime_digit_order=True, packed_register_exchange=True,
                                 twiddle_mode="table_recurrence", stage_radices=(4, axis // 4),
                                 io_mode="packed_u64", num_warps=1, batch_pack=2)
        kernel = generate_kernel(spec, cfg, CAPS)
        grid = (m // axis // cfg.batch_pack, batch, 1)
        sim._run_simulated_kernel(kernel.source, kernel.kernel_name, grid, src, dst,
                                  ptr(np.exp(-2j * np.pi * np.arange(axis) / axis)), ptr(h),
                                  ptr(spectrum), ptr(tw), batch, n, n)
    out = np.asarray(mem.buf, np.float32).view(np.complex64).reshape(x.shape)
    expected = n * np.fft.ifft(x) if inverse else np.fft.fft(x)
    assert np.linalg.norm(out - expected) < 2e-6 * np.linalg.norm(expected)

@pytest.mark.parametrize("length,other", [(432, 648), (405, 480), (504, 675)])
@pytest.mark.parametrize("batch", [1, 23])
@pytest.mark.parametrize("column", [False, True])
def test_long_mixed_chain_retains_short_digit_alternative(length, other, batch, column):
    n1, n2 = (other, length) if column else (length, other)
    spec = TransformSpec("leaf_c2c", length, n1=n1, n2=n2, batch_hint=batch * other,
                         io_layout="fourstep_col" if column else "fourstep_row")
    spec = replace(spec, packed_fourstep_axis=True)
    configs = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=6)
    fused = configs[0]
    if batch == 1:
        assert max(fused.stage_radices) <= 8
        return
    ordinary = select_config(CAPS, replace(spec, packed_fourstep_axis=False), mode="slice2")
    if column or length % 2:
        assert max(ordinary.stage_radices) <= 8
    else:
        terminal = ordinary.stage_radices[-1]
        assert len(ordinary.stage_radices) == 3 and terminal & (terminal - 1) == 0
    assert len(fused.stage_radices) == 3
    assert max(fused.stage_radices) * spec.complex_bytes <= CAPS.register_file_bytes_per_thread
    assert any(len(c.stage_radices) > len(fused.stage_radices) and max(c.stage_radices) <= 8
               for c in configs)
    for cfg in configs:
        validate_config(CAPS, spec, cfg)
    generate_kernel(spec, fused, CAPS)


@pytest.mark.parametrize("waves", [1, 2, 4])
def test_full_wave_real_fourstep_edges(waves):
    n1, n2 = CAPS.warp_size, waves * CAPS.warp_size
    row = TransformSpec("leaf_c2c", n1, n1=n1, n2=n2, direction="inverse", batch_hint=7 * n2,
                        io_layout="fourstep_row", packed_fourstep_axis=True,
                        fused_packed_inverse_row=True, preflight_launch=True)
    col = TransformSpec("leaf_c2c", n2, n1=n1, n2=n2, direction="forward", batch_hint=7 * n1,
                        io_layout="fourstep_col", packed_fourstep_axis=True, fused_packed_forward_col=True)
    for spec in (row, col):
        cfg = select_config(CAPS, spec, mode="slice2")
        artifact = generate_kernel(spec, cfg, CAPS)
        assert cfg.inner_pack >= 2 and CAPS.warp_size % cfg.inner_pack == 0
        assert "twiddle_ptr" in artifact.arg_names
        assert artifact.requires_root_table


def test_grouped_volume_needs_independent_qualification():
    caps = replace(CAPS, supports_fast_trig=True, register_file_bytes_per_thread=256,
                   max_shared_memory_bytes=131072, supports_grouped_volume_exchange=False)
    spec = replace(plane(128, 128, True), volume_strips=True, batch_hint=128 ** 2)
    eligible = replace(caps, supports_grouped_volume_exchange=True)
    tile = select_config(eligible, spec, mode="slice4")
    assert tile.leaf_pack > 1 and len(tile.stage_radices) > 2
    with pytest.raises(ValueError, match="conformance|packed or striped|linear exchange"):
        validate_config(caps, spec, tile)
    incumbent = select_config(caps, spec, mode="slice4")
    assert not (incumbent.algorithm == "coop_smem" and incumbent.leaf_pack > 1
                and len(incumbent.stage_radices) > 2)
    assert list(_table_exchange_tiles(caps, plane(512, 512, True)))


WIDE_BANKS = replace(CAPS, register_file_bytes_per_thread=256, max_shared_memory_bytes=131072,
                     max_threads_per_block=4096, multiprocessor_count=16, supports_fast_trig=True,
                     multistage_volume_group_bytes=128)


@pytest.mark.parametrize("inverse", [False, True])
def test_packed_real_budget_uses_launched_lanes(inverse):
    n = 4096
    spec = TransformSpec("leaf_c2c", n, direction="inverse" if inverse else "forward",
                         real_boundary="packed_c2r" if inverse else "packed_r2c", batch_hint=1)
    cfg = select_config(WIDE_BANKS, spec, mode="slice2")
    assert cfg.algorithm == "stockham_reg"
    live = (2 if inverse else 3) * n * spec.complex_bytes
    assert live <= cfg.num_warps * WIDE_BANKS.warp_size * WIDE_BANKS.register_file_bytes_per_thread
    dif = replace(cfg, algorithm="dif_register", stage_radices=(), num_warps=2,
                  packed_register_exchange=False, block_size=n)
    with pytest.raises(ValueError, match="launched register budget"):
        validate_config(WIDE_BANKS, spec, dif)
    validate_config(WIDE_BANKS, spec, replace(dif, num_warps=8))
    small = replace(WIDE_BANKS, max_shared_memory_bytes=4096)
    fallback = select_config(small, spec, mode="slice2")
    assert fallback.algorithm == "dif_register"
    assert fallback.num_warps * small.warp_size * small.register_file_bytes_per_thread >= live
    art = generate_kernel(spec, cfg, WIDE_BANKS)
    raw = np.random.default_rng(456).normal(size=2 * n).astype(np.float32)
    spectrum = np.fft.rfft(raw.astype(np.float64)).astype(np.complex64).view(np.float32)
    buf = (spectrum if inverse else np.pad(raw, (0, 2))).tolist() + [191.]
    distances = (n + 1, 2 * n + 2) if inverse else (2 * n + 2, n + 1)
    sim.TestV2Slice2Numerical._launch(art, spec, buf, buf, (1, 1, 1), 1, *distances)
    expected = raw * (2 * n) if inverse else spectrum
    assert buf[-1] == 191.
    assert np.linalg.norm(np.array(buf[:len(expected)]) - expected) < 3e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_odd_real_pair_covers_two_padded_digits(direction):
    a, b = 7 * 15, 9 * 11
    for layout, n in (("fourstep_row", a), ("fourstep_col", b)):
        spec = TransformSpec("leaf_c2c", n, direction=direction, io_layout=layout,
                             paired_real_fourstep=True, preflight_launch=True,
                             n1=a, n2=b, batch_hint=4 * (a * b // n))
        cfg = select_config(WIDE_BANKS, spec, mode="slice2")
        assert len(cfg.stage_radices) == 2 and not cfg.use_pfa
        assert cfg.num_warps * WIDE_BANKS.warp_size >= cfg.block_size
        generate_kernel(spec, cfg, WIDE_BANKS)


@pytest.mark.parametrize("length", [256, 512])
def test_reflected_plane_rows_cover_one_full_wave(length):
    lines = WIDE_BANKS.multiprocessor_count * 2
    spec = TransformSpec("leaf_c2c", length, real_plane_edge=True, real_boundary="packed_r2c",
                         batch_hint=lines, input_axis=AxisLayout(lines, 2 * length, 2 * length * lines),
                         output_axis=AxisLayout(lines, length + 1, (length + 1) * lines))
    cfg = select_config(WIDE_BANKS, spec, mode="slice4")
    assert cfg.num_warps == cfg.leaf_pack == 1
    assert cfg.block_size == WIDE_BANKS.warp_size
    assert select_config(WIDE_BANKS, replace(spec, batch_hint=lines - 1), mode="slice4").leaf_pack == 2
    generate_kernel(spec, cfg, WIDE_BANKS)


def test_binary_column_alignment_and_lane_coverage():
    for length, pitch in ((512, 1024), (512, 513), (1024, 512), (1024, 257)):
        spec = replace(plane(length, pitch, True), mixed_plane_columns=True)
        cfg = select_config(WIDE_BANKS, spec, mode="slice4")
        assert cfg.linear_smem == (pitch % 2 != 0)
        assert max(cfg.stage_radices) <= 8
        assert cfg.num_warps * WIDE_BANKS.warp_size * max(cfg.stage_radices) == length * cfg.leaf_pack
        generate_kernel(spec, cfg, WIDE_BANKS)


@pytest.mark.parametrize("length", [128, 192, 256])
def test_qualified_volume_group_rejects_both_adjacent_widths(length):
    spec = replace(plane(length, 128, True), volume_strips=True, batch_hint=128 ** 2)
    tile = select_config(WIDE_BANKS, spec, mode="slice4")
    assert tile.algorithm == "coop_smem" and len(tile.stage_radices) > 2
    assert tile.leaf_pack * spec.complex_bytes == WIDE_BANKS.multistage_volume_group_bytes
    for pack in (8, 32):
        other = replace(tile, batch_pack=pack, block_size=tile.block_size * pack // tile.batch_pack,
                        num_warps=tile.num_warps * pack // tile.batch_pack)
        with pytest.raises(ValueError, match="conformance"):
            validate_config(WIDE_BANKS, spec, other)
    assert WIDE_BANKS.fingerprint != replace(WIDE_BANKS, multistage_volume_group_bytes=0).fingerprint


@pytest.mark.parametrize("length", [896, 1024, 1536, 2048, 4096])
def test_implicit_volume_digits_recheck_group_width(length):
    pitch = WIDE_BANKS.warp_size + 1
    spec = replace(plane(length, pitch, True), volume_strips=True, batch_hint=pitch * 64)
    cfg = select_config(WIDE_BANKS, spec, mode="slice4")
    assert cfg.algorithm == "coop_smem" and not cfg.stage_radices
    assert cfg.leaf_pack == generate_kernel(spec, cfg, WIDE_BANKS).batch_per_block == 1
    grouped = replace(cfg, batch_pack=2, block_size=2 * cfg.block_size, num_warps=2 * cfg.num_warps)
    validate_config(replace(WIDE_BANKS, multistage_volume_group_bytes=0), spec, grouped)
    with pytest.raises(ValueError, match="conformance"):
        validate_config(WIDE_BANKS, spec, grouped)


@pytest.mark.parametrize("length,factors", [(384, (8, 8, 6)), (640, (10, 8, 8)), (768, (12, 8, 8))])
def test_mixed_row_and_column_exchanges_are_independent(length, factors):
    row = replace(plane(length, 512, False), resident_stockham_pack=1, factors=factors)
    col = replace(plane(length, 512, True), resident_stockham_pack=4, factors=factors)
    producer = select_config(WIDE_BANKS, row, mode="slice4")
    consumer = select_config(WIDE_BANKS, col, mode="slice4")
    assert producer.algorithm == "coop_smem" and not producer.linear_smem
    assert consumer.algorithm == "coop_smem" and consumer.linear_smem


def test_sparse_component_exchange_preserves_compact_lanes():
    spec = TransformSpec("leaf_c2c", 8192, batch_hint=1)
    cfg = select_config(WIDE_BANKS, spec)
    assert cfg.packed_register_exchange and cfg.io_mode == "packed_u64"
    art = generate_kernel(spec, cfg, WIDE_BANKS)
    assert "_component_exchange" in art.kernel_name and "_uniform_batch" in art.kernel_name
    paired = generate_kernel(spec, select_config(CAPS, spec), CAPS)
    assert "_packed_exchange" in paired.kernel_name
    assert art.source.count("_bank = tl.permute") == 2 * paired.source.count("_bank = tl.permute") > 0
    raw = np.random.default_rng(108).normal(size=2 * spec.length).astype(np.float32)
    result = [0.] * len(raw)
    sim.TestV2Slice2Numerical._launch(art, spec, raw.tolist(), result, (1, 1, 1), 1, spec.length, spec.length)
    expected = np.fft.fft(raw.view(np.complex64))
    actual = np.asarray(result, np.float32).view(np.complex64)
    assert np.linalg.norm(actual - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("n", [400, 480, 864])
def test_mixed_fourstep_preserves_matched_bank(n):
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=n + 3, io_layout="fourstep_row", batch_hint=n + 3)
    cfg = select_config(CAPS, spec, mode="slice2")
    assert max(cfg.stage_radices) <= 8
    assert n // cfg.stage_radices[-1] * cfg.inner_pack <= cfg.num_warps * CAPS.warp_size


@pytest.mark.parametrize("n", [432, 504, 648, 720, 800])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_mixed_fourstep_phase_lane_ownership(n, direction):
    # A different matrix width and a ragged last strip exercise the
    # mathematical rule independently of the runtime split heuristic.
    other = n + 3
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=other, io_layout="fourstep_row",
                         direction=direction, batch_hint=3 * other)
    phase, short = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=2)
    assert max(short.stage_radices) <= 8 and len(short.stage_radices) > len(phase.stage_radices)
    assert n // phase.stage_radices[-1] * phase.inner_pack <= phase.num_warps * CAPS.warp_size
    assert max(phase.stage_radices) * spec.complex_bytes <= CAPS.register_file_bytes_per_thread
    assert phase.num_warps <= short.num_warps
    for cfg in (phase, short):
        validate_config(CAPS, spec, cfg)
    _check_fourstep_producer(spec, phase)


def _check_fourstep_producer(spec, phase):
    # The cross-axis phase is part of the producer, including the
    # masked tail. Shrink only the number of columns for simulation.
    n, direction = spec.length, spec.direction
    width = phase.inner_pack + 1
    spec = replace(spec, n2=width, batch_hint=width)
    kernel = generate_kernel(spec, phase, CAPS)
    src = np.random.default_rng(51).normal(size=(n, 2 * width)).astype(np.float32)
    x = src.view(np.complex64).astype(np.complex128)
    inverse = direction == "inverse"
    y = n * np.fft.ifft(x, axis=0) if inverse else np.fft.fft(x, axis=0)
    sign = 1 if inverse else -1
    y *= np.exp((sign * 2j * np.pi / (n * width)) * np.outer(np.arange(n), np.arange(width)))
    dst = [np.nan] * src.size + [87., -26.]
    sim.TestV2Slice2Numerical._launch(kernel, spec, src.ravel().tolist(), dst, (2, 1, 1),
                                     width, n * width, n * width)
    assert dst[-2:] == [87., -26.]
    actual = np.asarray(dst[:-2], np.float32).view(np.complex64).reshape(y.shape)
    assert np.linalg.norm(actual - y) < 2e-6 * np.linalg.norm(y)


@pytest.mark.parametrize("n2", [176, 208, 364, 650])
def test_paired_column_respects_register_budget(n2):
    n1 = 15 * 17
    spec = TransformSpec("leaf_c2c", n2, n1=n1, n2=n2, io_layout="fourstep_col", batch_hint=n1 * 17,
                         packed_fourstep_axis=True, fused_packed_forward_col=True)
    col = select_config(CAPS, spec, mode="slice2")
    assert 8 < max(col.stage_radices) <= CAPS.register_file_bytes_per_thread // spec.complex_bytes
    assert not col.pfa_active(spec, CAPS)
    assert generate_kernel(spec, col, CAPS).arg_names[2:4] == ("roots_ptr", "twiddle_ptr")
    with pytest.raises(ValueError):
        select_config(CAPS, replace(spec, cooperative_register_budget=8 * spec.complex_bytes), mode="slice2")


@pytest.mark.parametrize(("n", "other"), [(594, 935), (660, 792), (780, 777), (884, 650)])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_large_mixed_bank_ownership(n, other, direction):
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=other, io_layout="fourstep_row",
                         direction=direction, batch_hint=other)
    cfg, native = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=2)
    assert cfg.num_warps > native.num_warps and not native.stage_radices
    assert len(cfg.stage_radices) == 3
    assert cfg.inner_pack * (n // cfg.stage_radices[-1]) <= CAPS.warp_size * cfg.num_warps
    assert cfg.block_size <= 2 * CAPS.warp_size * cfg.num_warps
    assert cfg.fourstep_twiddle == native.fourstep_twiddle
    assert select_config(CAPS, spec, mode="slice2", overrides=native.to_dict()) == native
    assert select_config(CAPS, spec, mode="slice2", overrides=cfg.to_dict()) == cfg
    assert generate_kernel(spec, cfg, CAPS).signature
    _check_fourstep_producer(spec, cfg)


@pytest.mark.parametrize(("n", "other"), [(850, 780), (935, 594)])
def test_mixed_irreducible_column_parallelism(n, other):
    spec = TransformSpec("leaf_c2c", n, n1=other, n2=n, io_layout="fourstep_col", batch_hint=other)
    sparse, original = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=2)
    dense = select_config(CAPS, replace(spec, batch_hint=64 * other), mode="slice2")
    assert sparse.num_warps > original.num_warps == dense.num_warps
    assert not dense.stage_radices and max(sparse.stage_radices) > CAPS.register_file_bytes_per_thread // 8
    for cfg in (sparse, original, dense):
        validate_config(CAPS, spec, cfg)


@pytest.mark.parametrize("n", [330, 390, 396, 462])
def test_compact_mixed_banks_keep_dense_incumbent(n):
    other = 507
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=other, io_layout="fourstep_row", batch_hint=other)
    sparse, original = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=2)
    dense, trial = plan_axis_candidates(CAPS, replace(spec, batch_hint=64 * other), "slice2", max_candidates=2)
    assert dense.num_warps == original.num_warps < sparse.num_warps == trial.num_warps
    assert not dense.stage_radices and sparse.stage_radices == trial.stage_radices
    assert 4 * dense.inner_pack * n * spec.complex_bytes <= CAPS.max_shared_memory_bytes


@pytest.mark.parametrize("length", [264, 312, 330, 364, 550, 650, 728])
@pytest.mark.parametrize("batch", [1, 64])
def test_packed_inverse_column_banks(length, batch):
    lines = 255
    spec = TransformSpec("leaf_c2c", length, n1=lines, n2=length, batch_hint=batch * lines,
                         direction="inverse", io_layout="fourstep_col", packed_fourstep_axis=True)
    tile, incumbent = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=2)
    assert len(tile.stage_radices) == 3 and not incumbent.stage_radices
    assert max(tile.stage_radices) * spec.complex_bytes <= CAPS.register_file_bytes_per_thread
    assert tile.inner_pack == incumbent.inner_pack and tile.num_warps > incumbent.num_warps
    for cfg in (tile, incumbent):
        kernel = generate_kernel(spec, cfg, CAPS)
        assert kernel.requires_root_table and "twiddle_ptr" not in kernel.arg_names
        assert select_config(CAPS, spec, mode="slice2", overrides=cfg.to_dict()) == cfg
    # The producer has already reconstructed the complex half-length FFT.
    # Exercise a ragged last column strip and a nonsquare output stride.
    if batch == 1:
        width = tile.inner_pack + 1
        spec = replace(spec, n1=width, batch_hint=width)
        kernel = generate_kernel(spec, tile, CAPS)
        x = np.random.default_rng(length).normal(size=(width, 2 * length)).astype(np.float32)
        y = np.fft.ifft(x.view(np.complex64).astype(np.complex128), axis=1).T * length
        dest = [np.nan] * x.size + [0.125, -7.]
        sim.TestV2Slice2Numerical._launch(kernel, spec, x.ravel().tolist(), dest, (2, 1, 1),
                                         width, width * length, width * length)
        assert dest[-2:] == [0.125, -7.]
        result = np.asarray(dest[:-2], np.float32).view(np.complex64).reshape(y.shape)
        assert np.linalg.norm(result - y) < 2e-6 * np.linalg.norm(y)


@pytest.mark.parametrize("length", [442, 476, 510])
def test_inverse_column_over_budget_keeps_composite(length):
    spec = TransformSpec("leaf_c2c", length, n1=255, n2=length, batch_hint=255 * 64,
                         direction="inverse", io_layout="fourstep_col", packed_fourstep_axis=True)
    assert not select_config(CAPS, spec, mode="slice2").stage_radices


@pytest.mark.parametrize(("n1", "n2", "gather", "wave"), [(35, 45, True, 64), (45, 55, False, 64),
                                                        (45, 55, False, 32), (81, 81, False, 32)])
@pytest.mark.parametrize("inverse", (False, True))
def test_paired_real_fourstep_odd_tail(n1, n2, gather, wave, inverse):
    caps = replace(CAPS, warp_size=wave, supports_wave_gather=gather, multiprocessor_count=4)
    _check_real_pair(n1, n2, caps, inverse)


def test_short_wave_real_pair_mirror():
    caps = replace(CAPS, warp_size=32, register_file_bytes_per_thread=256, multiprocessor_count=4,
                   supports_grouped_volume_exchange=False, supports_fp64=False)
    _check_real_pair(3 * 17, 3 * 19, caps, False)
    spec = TransformSpec("leaf_c2c", 221, n1=187, n2=221, io_layout="fourstep_col",
                         batch_hint=187 * 32, paired_real_fourstep=True)
    cfg = select_config(caps, spec, mode="slice2")
    with pytest.raises(ValueError, match="dense single-bank"):
        select_config(caps, replace(spec, length=143, n2=143), mode="slice2")
    for changes in (dict(supports_wave_gather=False), dict(register_file_bytes_per_thread=128),
                    dict(supports_packed_u64_io=False), dict(supports_tle_smem=False)):
        with pytest.raises(ValueError):
            validate_config(replace(caps, **changes), spec, cfg)
    with pytest.raises(ValueError):
        validate_config(caps, replace(spec, direction="inverse"), cfg)


def _check_real_pair(n1, n2, caps, inverse):
    n = n1 * n2
    batch, bins = 4, n // 2 + 1
    rng = np.random.default_rng(677)
    x = rng.normal(size=(batch, n)).astype(np.float32)
    spectrum = np.fft.rfft(x.astype(np.float64)).astype(np.complex64)
    # DC is real, but the highest positive bin in an odd-length transform is complex.
    assert np.all(np.abs(spectrum[:, -1].imag) > 0.)
    if inverse:
        spectrum[:, 0].imag = 97.
    source, ref = (spectrum.view(np.float32), n * x) if inverse else (x, spectrum.view(np.float32))
    src = np.pad(source, ((0, 0), (0, 2)), constant_values=-103.).ravel().tolist()
    for column in (False, True):
        length, other = (n2, n1) if column else (n1, n2)
        spec = TransformSpec("leaf_c2c", length, n1=n1, n2=n2, paired_real_fourstep=True,
                             io_layout="fourstep_col" if column else "fourstep_row",
                             direction="inverse" if inverse else "forward", preflight_launch=True,
                             batch_hint=other * batch // 2)
        cfg = select_config(caps, spec, mode="slice2")
        kernel = generate_kernel(spec, cfg, caps)
        assert "_real_pair" in kernel.kernel_name
        if not caps.supports_wave_gather:
            assert "tl.gather" not in kernel.source
        tile = cfg.inner_pack
        count = n1 + 1 if column and not inverse else other
        grid = ((count + tile - 1) // tile, batch // 2, 1)
        in_dist = n if column else bins + 1 if inverse else n + 2
        out_dist = (n + 2 if inverse else bins + 1) if column else n
        out = [-37.] * (batch * (ref.shape[1] + 2) if column else batch * n) + [72., 314.]
        sim.TestV2Slice2Numerical._launch(kernel, spec, src, out, grid, count, in_dist, out_dist)
        assert out[-2:] == [72., 314.]
        src = out[:-2]
    y = np.asarray(src, dtype=np.float32).reshape(batch, -1)
    assert np.all(y[:, -2:] == -37.)
    assert np.linalg.norm(y[:, :-2] - ref) / np.linalg.norm(ref) < 3e-6


def test_paired_real_fourstep_rejects_incompatible_tiles():
    spec = TransformSpec("leaf_c2c", 221, n1=187, n2=221, io_layout="fourstep_col",
                         batch_hint=187 * 32, paired_real_fourstep=True)
    cfg = select_config(CAPS, spec, mode="slice2")
    for changes in (dict(use_pfa=True), dict(inner_pack=1), dict(reverse_fourstep_axis="column")):
        with pytest.raises(ValueError):
            validate_config(CAPS, spec, replace(cfg, **changes))
    for changes in (dict(packed_fourstep_axis=True), dict(n1=188, batch_hint=188 * 32),
                    dict(input_axis=AxisLayout(187, 187, 187 * 221, True))):
        with pytest.raises(ValueError):
            validate_config(CAPS, replace(spec, **changes), cfg)
    for changes in (dict(warp_size=32), dict(supports_tle_smem=False), dict(supports_packed_u64_io=False)):
        with pytest.raises(ValueError):
            validate_config(replace(CAPS, **changes), spec, cfg)


@pytest.mark.parametrize(("large", "small", "lines"), [(30, 17, 650), (28, 17, 476), (21, 19, 401)])
def test_recovery_precedes_composite_digit(large, small, lines):
    n = large * small
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=lines, io_layout="fourstep_row",
                         batch_hint=lines, direction="inverse", packed_fourstep_axis=True,
                         fused_packed_inverse_row=True)
    cfg, old = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=2)
    assert cfg.pfa_active(spec, CAPS) and old.pfa_active(spec, CAPS)
    assert cfg.reverse_fourstep_axis == "row" and old.reverse_fourstep_axis == "none"
    assert cfg.fourstep_twiddle == "recurrence" and old.fourstep_twiddle == "table"
    assert generate_kernel(spec, cfg, CAPS).fourstep_twiddle_crt_step > 0
    assert cfg.num_warps == 2 * old.num_warps and cfg.inner_pack == 2 * old.inner_pack
    assert 2 * cfg.inner_pack * (1 << (n - 1).bit_length()) * spec.complex_bytes <= CAPS.max_shared_memory_bytes
    for tile in (cfg, old):
        kernel = generate_kernel(spec, tile, CAPS)
        assert kernel.requires_root_table and kernel.arg_names[2:4] == ("roots_ptr", "twiddle_ptr")
    tight = replace(CAPS, max_shared_memory_bytes=32768)
    assert select_config(tight, spec, mode="slice2").reverse_fourstep_axis == "none"
    direct = replace(spec, fused_packed_inverse_row=False)
    assert select_config(CAPS, direct, mode="slice2").reverse_fourstep_axis == "none"


@pytest.mark.parametrize(("n", "other", "batch"), [(390, 476, 1), (780, 850, 64)])
def test_mixed_phase_reuses_terminal_lanes(n, other, batch):
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=other, io_layout="fourstep_row",
                         batch_hint=batch * other)
    row, native, ordinary = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=3)
    assert not native.stage_radices
    assert row.fourstep_twiddle == "recurrence"
    assert ordinary == replace(row, fourstep_twiddle="table")
    kernel = generate_kernel(spec, row, CAPS)
    assert kernel.fourstep_twiddle_stride * row.stage_radices[-1] == n
    assert not kernel.fourstep_twiddle_crt_step


@pytest.mark.parametrize("lines", [96, 128, 192, 256])
@pytest.mark.parametrize("inverse_real", [False, True])
def test_dense_fourstep_row_banks(lines, inverse_real):
    n = CAPS.warp_size if inverse_real else 2 * CAPS.warp_size
    spec = TransformSpec("leaf_c2c", n, n1=n, n2=lines, io_layout="fourstep_row",
                         direction="inverse", packed_fourstep_axis=inverse_real,
                         fused_packed_inverse_row=inverse_real, batch_hint=lines * 64)
    tile, ordinary = plan_axis_candidates(CAPS, spec, "slice2", max_candidates=2)
    assert tile.stage_radices == ((4, 4, 4) if inverse_real else (4, 4, 8))
    assert ordinary.stage_radices == ((8, 8) if inverse_real else (4, 4, 4, 2))
    assert tile.inner_pack == ordinary.inner_pack * (2 if inverse_real else 1)
    for cfg in (tile, ordinary):
        validate_config(CAPS, spec, cfg)
        generate_kernel(spec, cfg, CAPS)
    assert tile.num_warps * CAPS.warp_size <= CAPS.max_threads_per_block
    assert 2 * tile.inner_pack * n * spec.complex_bytes <= CAPS.max_shared_memory_bytes
    sparse = select_config(CAPS, replace(spec, batch_hint=lines), mode="slice2")
    assert sparse.stage_radices != tile.stage_radices
    if inverse_real:
        limited = replace(CAPS, max_threads_per_block=2 * CAPS.warp_size)
        assert select_config(limited, spec, mode="slice2").inner_pack == ordinary.inner_pack


def test_grouped_inverse_planes_cross_compact_and_padded_rows():
    """A tile can own the last bin of one batch and the first of the next."""
    n, width, pitch, batches = 256, 257, 260, 3
    src = AxisLayout(width, width, n * width, True)
    dst = AxisLayout(width, pitch, n * pitch, True)
    spec = TransformSpec("leaf_c2c", n, direction="inverse", input_axis=src, output_axis=dst,
                         batch_hint=batches * width)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert width % cfg.batch_pack and spec.batch_hint % cfg.batch_pack
    rng = np.random.default_rng(907)
    x = rng.normal(size=(batches, n, width, 2)).astype(np.float32)
    inp = x.ravel().tolist()
    out = [71., -32.] * (batches * n * pitch + 1)
    kernel = generate_kernel(spec, cfg, CAPS)
    grid = ((spec.batch_hint + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
    sim.TestV2Slice2Numerical._launch(kernel, spec, inp, out, grid, spec.batch_hint, width, pitch)
    assert inp == x.ravel().tolist() and out[-2:] == [71., -32.]
    y = np.asarray(out[:-2], np.float32).view(np.complex64).reshape(batches, n, pitch)
    assert np.all(y[:, :, width:] == 71 - 32j)
    expected = n * np.fft.ifft(x.view(np.complex64)[..., 0].astype(np.complex128), axis=1)
    assert np.linalg.norm(y[:, :, :width] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("factors", [(11 * 19, 13 * 17), (13 * 11, 7 * 17)])
@pytest.mark.parametrize("row", [True, False])
def test_pitched_mixed_column_group(row, factors):
    a, b = factors
    width = 25
    axis = AxisLayout(width, width, a * b * width, True)
    spec = TransformSpec("leaf_c2c", a if row else b, n1=a, n2=b,
                         io_layout="fourstep_row" if row else "fourstep_col",
                         input_axis=axis if row else None, output_axis=None if row else axis,
                         batch_hint=width * (b if row else a))
    cfg = select_config(CAPS, spec, mode="slice4")
    art = generate_kernel(spec, cfg, CAPS)
    assert cfg.inner_pack == art.outer_pack == 128 // spec.complex_bytes
    assert cfg.num_warps * CAPS.warp_size <= CAPS.max_threads_per_block
    assert cfg.inner_pack * spec.length * spec.complex_bytes <= CAPS.max_shared_memory_bytes
    flat = replace(spec, input_axis=None, output_axis=None)
    plain = select_config(CAPS, flat, mode="slice4")
    assert generate_kernel(flat, plain, CAPS).outer_pack == 1
    assert plain.inner_pack < cfg.inner_pack
    short = replace(axis, lines=8, row_pitch=8, plane_pitch=8 * a * b)
    narrow = replace(spec, input_axis=short if row else None, output_axis=None if row else short)
    assert select_config(CAPS, narrow, mode="slice4").inner_pack < cfg.inner_pack


@pytest.mark.parametrize("a,b,expected", [(11 * 19, 13 * 17, "column"), (13 * 17, 11 * 19, "column"),
                                           (11 * 19, 11 * 13, "none")])
def test_pitched_column_assigns_wide_lanes_to_flat_reads(a, b, expected):
    lines = CAPS.warp_size
    axis = AxisLayout(lines, lines, lines * a * b, True)
    spec = TransformSpec("leaf_c2c", b, n1=a, n2=b, output_axis=axis,
                         io_layout="fourstep_col", batch_hint=lines * a)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.reverse_fourstep_axis == expected
    generate_kernel(spec, cfg, CAPS)
    override = select_config(CAPS, spec, mode="slice4", overrides={"reverse_fourstep_axis": "none"})
    assert override.reverse_fourstep_axis == "none"
    row = replace(spec, length=a, input_axis=axis, output_axis=None,
                  io_layout="fourstep_row", batch_hint=lines * b)
    assert select_config(CAPS, row, mode="slice4").reverse_fourstep_axis == "none"


@pytest.mark.parametrize("pad", [0, 2, 4])
def test_inverse_real_row_store_alignment(pad):
    caps = replace(CAPS, multiprocessor_count=64)
    n = 16 * caps.warp_size
    lines = 2 * n
    width = 2 * n + pad
    spec = TransformSpec(
        "leaf_c2c", n, direction="inverse", real_boundary="packed_c2r", batch_hint=lines,
        input_axis=AxisLayout(lines, n + 4, lines * (n + 4)),
        output_axis=AxisLayout(lines, width, lines * width),
    )
    cfg = select_config(caps, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, caps)
    assert ("tl.max_contiguous" in kernel.source) == (width % 4 == 0)
    rows = 3
    x = np.random.default_rng(311).normal(size=(rows, 2 * n))
    data = np.zeros((rows, n + 4), dtype=np.complex64)
    data[:, :n + 1] = np.fft.rfft(x)
    inp = data.view(np.float32).ravel().tolist()
    out = [421.] * (rows * width)
    sim.TestV2Slice2Numerical._launch(kernel, spec, inp, out, (rows, 1, 1), rows, n + 4, width)
    actual = np.asarray(out).reshape(rows, width)
    assert np.all(actual[:, 2 * n:] == 421.)
    assert np.linalg.norm(actual[:, :2 * n] - 2 * n * x) < 6e-6 * n * np.linalg.norm(x)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_mixed_plane_retains_grouping_for_two_register_banks(direction):
    # The register budget alone changes. Neither the transforms nor
    # the remaining capabilities depend on a device family.
    wide = replace(CAPS, register_file_bytes_per_thread=2 * 16 * 8)
    a, b = 11 * 19, 13 * 17
    width = 3 * CAPS.warp_size // 4
    pitch = AxisLayout(width, width, width * a * b, True)
    column = TransformSpec("leaf_c2c", b, direction=direction, n1=a, n2=b, output_axis=pitch,
                           io_layout="fourstep_col", batch_hint=width * a)
    row = replace(column, length=a, input_axis=pitch, output_axis=None,
                  io_layout="fourstep_row", batch_hint=width * b)
    short = TransformSpec("leaf_c2c", width, direction=direction, input_axis=AxisLayout(a * b, width, width * a * b),
                          output_axis=AxisLayout(a * b, a * b, width * a * b, True), batch_hint=a * b)
    for spec in (column, row, short):
        grouped = select_config(CAPS, spec, mode="slice4")
        native = select_config(wide, spec, mode="slice4")
        assert native.reverse_fourstep_axis == "none"
        if spec.io_layout == "contiguous":
            assert native.batch_pack < grouped.batch_pack
        else:
            assert native.inner_pack < grouped.inner_pack
        generate_kernel(spec, native, wide)


@pytest.mark.parametrize("width", [25, 32])
def test_mixed_column_grid_covers_all_rows_and_outer_strips(width):
    caps = replace(CAPS, multiprocessor_count=1)
    a, b = 3, 11 * 13
    axis = AxisLayout(width, width, a * b * width, True)
    spec = TransformSpec("leaf_c2c", b, n1=a, n2=b, output_axis=axis,
                         io_layout="fourstep_col", batch_hint=2 * a * width)
    cfg = select_config(caps, spec, mode="slice4")
    art = generate_kernel(spec, cfg, caps)
    assert art.outer_pack > 1
    assert ("tl.num_programs(1)" in art.source) == bool(width % art.outer_pack)
    rows = width + 1
    samples = np.random.default_rng(31).normal(size=(rows, a, b, 2)).astype(np.float32).view(np.complex64)[..., 0]
    x = sim._SimPointer(samples.ravel().view(np.float32).tolist())
    y = sim._SimPointer([-13.] * (4 * a * b * width))
    grid = (a, (rows + art.outer_pack - 1) // art.outer_pack, 1)
    roots = [sim._SimPointer(sim._build_roots_flat(b, "forward"))] if art.requires_root_table else []
    sim._run_simulated_kernel(art.source, art.kernel_name, grid, x, y, *roots, rows, a * b, a * b)
    result = np.array(y.buf, dtype=np.float32).view(np.complex64).reshape(2, b, a, width)
    result = result.transpose(0, 3, 2, 1).reshape(2 * width, a, b)
    expected = np.fft.fft(samples, axis=-1)
    assert np.all(result[rows:] == -13 - 13j)
    assert np.linalg.norm(result[:rows] - expected) < 2e-6 * np.linalg.norm(expected)
