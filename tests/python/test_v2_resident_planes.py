"""Exercise the Hermitian endpoints of paired independent planes."""
from dataclasses import replace

import numpy as np
import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
from test_v2_unified_generator import _SimPointer, _run_simulated_kernel
from test_v2_unified_generator import _build_roots_flat


CAPS = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                            supports_grouped_volume_exchange=True)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("h,w", [(16, 32), (32, 16), (32, 32), (16, 64)])
@pytest.mark.parametrize("paired", [False, True])
def test_compact_tensor_pair(direction, padded, h, w, paired):
    if not paired and w < 32:
        w *= 2
    inverse = direction == "inverse"
    count = 3
    pitch = w + 2 * padded
    bins = h * (w // 2 + 1)
    spec = TransformSpec("fused_tensor", h * w, n0=1, n1=h, n2=w, batch_hint=4 if paired else count,
                         direction=direction, tensor_real_forward=not inverse, tensor_real_inverse=inverse,
                         tight_real_plane=True)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.batch_pack == (2 if paired else 1) and cfg.exchange == "tle_smem"
    assert select_config(CAPS, replace(spec, batch_hint=3), mode="slice4").batch_pack == 1
    assert select_config(replace(CAPS, supports_tle_smem=False), spec, mode="slice4").batch_pack == 1
    art = generate_kernel(spec, cfg, CAPS)
    assert art.batch_per_block == cfg.batch_pack and art.blocks_per_transform == 1
    x = np.random.default_rng(812).normal(size=(count, h, pitch))
    x[:, :, w:] = -13
    x[0, :, :w] += 1
    x[1, :, 1:w:2] += 2
    y = np.fft.rfft2(x[:, :, :w])
    inp = y.ravel().view(np.float64) if inverse else x.ravel()
    src = _SimPointer(inp.tolist())
    out = _SimPointer([35.] * ((count * h * pitch if inverse else count * bins * 2) + 2))
    dist = (bins, h * pitch) if inverse else (h * pitch, bins)
    _run_simulated_kernel(art.source, art.kernel_name, (2 if paired else count, 1, 1), src, out, _SimPointer(_build_roots_flat(h * w, direction)), count, *dist)
    assert src.buf == inp.tolist() and out.buf[-2:] == [35., 35.]
    if inverse:
        samples = np.asarray(out.buf[:-2]).reshape(x.shape)
        assert np.all(samples[:, :, w:] == 35.)
        actual, reference = samples[:, :, :w], h * w * x[:, :, :w]
    else:
        actual, reference = np.asarray(out.buf[:-2]).view(np.complex128), y.ravel()
    for norm in (2, np.inf):
        error = np.linalg.norm((actual - reference).ravel(), ord=norm)
        assert error <= 1e-6 * np.linalg.norm(reference.ravel(), ord=norm)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("h,w", [(16, 32), (16, 64)])
def test_interleaved_tensor_pair(direction, padded, h, w):
    _check_interleaved_pair(CAPS, direction, padded, h, w)


@pytest.mark.parametrize("padded", [False, True])
def test_short_wave_inverse_plane_stores(padded):
    caps = replace(CAPS, warp_size=32, register_file_bytes_per_thread=256,
                   supports_grouped_volume_exchange=False, supports_wave_gather=False)
    _check_interleaved_pair(caps, "inverse", padded, 16, 64)
    spec = TransformSpec("fused_tensor", 1024, n0=1, n1=16, n2=64, batch_hint=9, tensor_plane_columns=3,
                         direction="inverse", tensor_real_inverse=True, tight_real_plane=True)
    for other in (replace(spec, direction="forward", tensor_real_forward=True, tensor_real_inverse=False),
                  replace(spec, length=512, n2=32)):
        with pytest.raises(ValueError):
            select_config(caps, other, mode="slice4")
    direct = select_config(caps, replace(spec, tensor_plane_columns=0), mode="slice4")
    assert direct.batch_pack == 1
    with pytest.raises(ValueError):
        select_config(replace(caps, register_file_bytes_per_thread=128), spec, mode="slice4")


def _check_interleaved_pair(caps, direction, padded, h, w):
    inverse = direction == "inverse"
    count = 9
    pitch = w + 2 * padded
    bins = h * (w // 2 + 1)
    spec = TransformSpec("fused_tensor", h * w, n0=1, n1=h, n2=w, batch_hint=count, tensor_plane_columns=3,
                         direction=direction, tensor_real_forward=not inverse, tensor_real_inverse=inverse,
                         tight_real_plane=True)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.batch_pack == 2
    with pytest.raises(ValueError, match="does not fit a SIMT fused tile"):
        select_config(replace(caps, supports_tle_smem=False), spec, mode="slice4")
    art = generate_kernel(spec, cfg, caps)
    assert art.batch_per_block == 2 and art.blocks_per_transform == 1
    x = np.random.default_rng(812).normal(size=(count, h, pitch))
    x[:, :, w:] = -13
    x[0, :, :w] += 1
    x[1, :, 1:w:2] += 2
    y = np.fft.rfft2(x[:, :, :w])
    def layout(a):
        return a.reshape(3, 3, h, -1).transpose(0, 2, 1, 3).ravel()
    inp = layout(y).view(np.float64) if inverse else layout(x)
    src = _SimPointer(inp.tolist())
    out = _SimPointer([35.] * ((count * h * pitch if inverse else count * bins * 2) + 2))
    dist = (bins, h * pitch) if inverse else (h * pitch, bins)
    _run_simulated_kernel(art.source, art.kernel_name, (5, 1, 1), src, out, _SimPointer(_build_roots_flat(h * w, direction)), count, *dist)
    assert src.buf == inp.tolist() and out.buf[-2:] == [35., 35.]
    if inverse:
        samples = np.asarray(out.buf[:-2]).reshape(3, h, 3, pitch).transpose(0, 2, 1, 3).reshape(x.shape)
        assert np.all(samples[:, :, w:] == 35.)
        actual, reference = samples[:, :, :w], h * w * x[:, :, :w]
    else:
        actual, reference = np.asarray(out.buf[:-2]).view(np.complex128), layout(y)
    for norm in (2, np.inf):
        error = np.linalg.norm((actual - reference).ravel(), ord=norm)
        assert error <= 1e-6 * np.linalg.norm(reference.ravel(), ord=norm)


@pytest.mark.parametrize("shape", [(16, 64), (32, 32), (32, 16)])
@pytest.mark.parametrize("columns", [2, 3])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_complex_plane_pair_addresses(shape, columns, direction):
    h, w = shape
    n = h * w
    count = columns
    spec = TransformSpec("fused_tensor", n, n1=h, n2=w, direction=direction, batch_hint=count,
                         tensor_volume_plane=True, tensor_plane_columns=columns)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.exchange == "tle_smem"
    art = generate_kernel(spec, cfg, CAPS)
    assert art.blocks_per_transform == art.batch_per_block == 1
    rng = np.random.default_rng(913)
    a = rng.normal(size=(h, count, w)) + 1j * rng.normal(size=(h, count, w))
    b = (np.fft.fftn(a, axes=(0, 2)) if direction == "forward" else n * np.fft.ifftn(a, axes=(0, 2)))

    class Offset(_SimPointer):
        def to(self, dtype):
            return super().to(dtype) + 8

    for pointer in (_SimPointer, Offset):
        src = pointer(a.ravel().view(float).tolist())
        dest = pointer([13.] * (2 * n * count + 2))
        _run_simulated_kernel(art.source, art.kernel_name, (count, 1, 1), src, dest,
                              _SimPointer(_build_roots_flat(n, direction)), count, n, n)
        assert src.buf == a.ravel().view(float).tolist()
        assert dest.buf[-2:] == [13., 13.]
        out = np.array(dest.buf[:-2]).view(complex)
        assert np.linalg.norm(out - b.ravel()) < 1e-6 * np.linalg.norm(b)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_register_bank_paired_loads(direction):
    from flagfft_codegen.v2.config import AxisLayout

    n, rows = 2048, 2
    pitch = n + 8
    axis = AxisLayout(n, pitch, n * pitch)
    spec = TransformSpec("leaf_c2c", n, direction=direction, batch_hint=n,
                         input_axis=axis, output_axis=axis)
    cfg = select_config(CAPS, spec, mode="slice4")
    art = generate_kernel(spec, cfg, CAPS)
    assert "tl.max_contiguous" in art.source
    rng = np.random.default_rng(4152)
    x = rng.normal(size=(rows, pitch)) + 1j * rng.normal(size=(rows, pitch))
    expected = np.fft.fft(x[:, :n]) if direction == "forward" else n * np.fft.ifft(x[:, :n])

    class Offset(_SimPointer):
        def to(self, dtype):
            return super().to(dtype) + 8

    for pointer in (_SimPointer, Offset):
        src = pointer(x.ravel().view(float).tolist())
        dest = pointer([31.] * (2 * rows * pitch))
        _run_simulated_kernel(art.source, art.kernel_name, (rows, 1, 1), src, dest,
                              _SimPointer(_build_roots_flat(n, direction)), rows, pitch, pitch)
        result = np.array(dest.buf).view(complex).reshape(rows, pitch)
        assert np.all(result[:, n:] == 31 + 31j)
        assert np.linalg.norm(result[:, :n] - expected) < 1e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("batches", [1, 4])
def test_irregular_column_reads_keep_wide_edges(batches):
    from flagfft_codegen.v2.config import AxisLayout, validate_config

    n = 32 * CAPS.warp_size
    bins = n // 2 + 1
    spectrum = AxisLayout(bins, bins, bins * n, True)
    scratch = AxisLayout(bins, bins + 3, (bins + 3) * n, True)
    spec = TransformSpec("leaf_c2c", n, input_axis=spectrum, output_axis=scratch,
                         direction="inverse", batch_hint=batches * bins)
    inv = select_config(CAPS, spec, mode="slice4")
    fwd = select_config(CAPS, replace(spec, input_axis=scratch, output_axis=spectrum,
                                      direction="forward"), mode="slice4")
    assert inv.linear_smem and inv.stage_radices[0] == inv.stage_radices[-1] == max(inv.stage_radices)
    assert inv.stage_radices[1] == min(inv.stage_radices)
    plain = replace(CAPS, supports_grouped_volume_exchange=False)
    old = select_config(plain, spec, mode="slice4")
    assert old.stage_radices[-1] < old.stage_radices[0]
    assert sorted(inv.stage_radices) == sorted(fwd.stage_radices)
    assert fwd.stage_radices[-1] == max(fwd.stage_radices)
    assert inv.leaf_pack * n * spec.complex_bytes == CAPS.max_shared_memory_bytes
    validate_config(CAPS, spec, inv)
    generate_kernel(spec, inv, CAPS)


@pytest.mark.parametrize("n,boundary", [(24, "packed_r2c"), (24, "packed_c2r"), (48, "none"), (40, "none")])
def test_mixed_plane_row_pack(n, boundary):
    from flagfft_codegen.v2.config import AxisLayout, validate_config

    lines = 5 * CAPS.warp_size ** 2 + 1
    inverse = boundary == "packed_c2r"
    width = n + (boundary != "none")
    pitch = 2 * n if boundary == "packed_r2c" else width
    src = AxisLayout(lines, pitch, lines * pitch)
    dst = AxisLayout(lines, 2 * n if inverse else lines, lines * (2 * n if inverse else width), not inverse)
    spec = TransformSpec("leaf_c2c", n, direction="inverse" if inverse else "forward", batch_hint=lines,
                         input_axis=src, output_axis=dst, real_boundary=boundary)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.batch_pack * spec.complex_bytes == 128
    assert cfg.num_warps == (1 if boundary == "packed_r2c" else 2)
    validate_config(CAPS, spec, cfg)
    generate_kernel(spec, cfg, CAPS)
    override = select_config(CAPS, spec, mode="slice4", overrides={"num_warps": 1})
    assert override.num_warps == 1 and override.batch_pack < cfg.batch_pack


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_subwave_plane_column_guard(direction):
    from flagfft_codegen.v2.config import AxisLayout

    n = CAPS.warp_size // 2
    lines = n * (n // 2 + 1)
    pitch = lines + 3
    axis = AxisLayout(lines, pitch, n * pitch, True)
    spec = TransformSpec("leaf_c2c", n, direction=direction, input_axis=axis, output_axis=axis, batch_hint=lines)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.algorithm == "wave_dif" and cfg.num_warps == 1
    assert cfg.leaf_pack * n == CAPS.warp_size * cfg.wave_radix
    k = generate_kernel(spec, cfg, CAPS)
    rng = np.random.default_rng(773)
    active = cfg.leaf_pack + 1
    data = rng.normal(size=(n, pitch, 2)).astype(np.float32).view(np.complex64)[..., 0]
    src = _SimPointer(data.ravel().view(np.float32).tolist())
    dest = _SimPointer([31.] * (n * pitch * 2))
    _run_simulated_kernel(k.source, k.kernel_name, (2, 1, 1), src, dest,
                          _SimPointer(_build_roots_flat(n, direction)), active, pitch, pitch)
    actual = np.array(dest.buf, dtype=np.float32).view(np.complex64).reshape(n, pitch)
    x = data[:, :active]
    expected = np.fft.fft(x, axis=0) if direction == "forward" else n * np.fft.ifft(x, axis=0)
    assert np.all(actual[:, active:] == 31 + 31j)
    assert np.linalg.norm(actual[:, :active] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("forward", [True, False])
def test_resident_plane_stage_storage(forward):
    n = CAPS.warp_size // 2
    spec = TransformSpec("fused_tensor", n * n, n0=1, n1=n, n2=n, batch_hint=2,
                         direction="forward" if forward else "inverse", tensor_real_forward=forward,
                         tensor_real_inverse=not forward, tight_real_plane=True)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.smem_buffers == 2 and cfg.batch_pack == 2
    art = generate_kernel(spec, cfg, CAPS)
    assert art.source.count("tl.debug_barrier()") == (4 if forward else 3)
    tight = replace(CAPS, max_shared_memory_bytes=n * n * spec.complex_bytes)
    assert select_config(tight, spec, mode="slice4").smem_buffers == 1
    strided = replace(spec, tensor_plane_columns=3, batch_hint=6)
    assert select_config(CAPS, strided, mode="slice4").smem_buffers == 1


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_aligned_column_pairs_and_masked_tail(direction):
    from flagfft_codegen.v2.config import AxisLayout

    caps = replace(CAPS, multiprocessor_count=64)
    n = caps.warp_size * 32
    pitch = caps.warp_size
    axis = AxisLayout(pitch, pitch, pitch * n, True)
    spec = TransformSpec("leaf_c2c", n, direction=direction, input_axis=axis, output_axis=axis,
                         batch_hint=pitch * 128, volume_strips=True)
    cfg = select_config(caps, spec, mode="slice4")
    art = generate_kernel(spec, cfg, caps)
    assert "tl.max_contiguous" in art.source
    odd = AxisLayout(pitch - 1, pitch - 1, (pitch - 1) * n, True)
    skinny = replace(spec, input_axis=odd, output_axis=odd)
    assert "tl.max_contiguous" not in generate_kernel(skinny, select_config(caps, skinny, mode="slice4"), caps).source
    active = cfg.leaf_pack + 1
    x = np.random.default_rng(2418).normal(size=(n, pitch, 2)).astype(np.float32).view(np.complex64)[..., 0]
    expected = (np.fft.fft(x[:, :active], axis=0) if direction == "forward"
                else n * np.fft.ifft(x[:, :active], axis=0))

    class Offset(_SimPointer):
        def to(self, dtype):
            return super().to(dtype) + 8

    for ptr in (_SimPointer, Offset):
        src = ptr(x.ravel().view(np.float32).tolist())
        dest = _SimPointer([31.] * (n * pitch * 2))
        _run_simulated_kernel(art.source, art.kernel_name, (2, 1, 1), src, dest,
                              _SimPointer(_build_roots_flat(n, direction)), active, pitch, pitch)
        actual = np.array(dest.buf, dtype=np.float32).view(np.complex64).reshape(n, pitch)
        assert np.all(actual[:, active:] == 31 + 31j)
        assert np.linalg.norm(actual[:, :active] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("waves,bins", [(32, 33), (32, 65), (4, 129)])
def test_compact_volume_column_tradeoff(direction, waves, bins):
    from flagfft_codegen.v2.config import AxisLayout, validate_config

    n = waves * CAPS.warp_size
    axis = AxisLayout(bins, bins, n * bins, True)
    spec = TransformSpec("leaf_c2c", n, direction=direction, volume_strips=True, batch_hint=n * bins,
                         input_axis=axis, output_axis=axis)
    cfg = select_config(CAPS, spec, mode="slice4")
    if waves == 4:
        assert not select_config(CAPS, replace(spec, batch_hint=bins), mode="slice4").linear_smem
        assert not select_config(CAPS, replace(spec, volume_strips=False), mode="slice4").linear_smem
    assert cfg.linear_smem and cfg.stage_radices[0] == cfg.stage_radices[-1] == max(cfg.stage_radices)
    assert cfg.stage_radices[1] == min(cfg.stage_radices)
    resident = 2 if waves == 4 else 1
    assert resident * cfg.leaf_pack * n * spec.complex_bytes == CAPS.max_shared_memory_bytes
    validate_config(CAPS, spec, cfg)
    art = generate_kernel(spec, cfg, CAPS)
    # Exercise the internal exchanges and a masked final block.
    active = cfg.leaf_pack + 1
    data = np.random.default_rng(bins).normal(size=(n, bins, 2)).astype(np.float32).view(np.complex64)[..., 0]
    buf = _SimPointer(data.ravel().view(np.float32).tolist())
    _run_simulated_kernel(art.source, art.kernel_name, (2, 1, 1), buf, buf,
                          _SimPointer(_build_roots_flat(n, direction)), active, bins, bins)
    actual = np.array(buf.buf, dtype=np.float32).view(np.complex64).reshape(n, bins)
    np.testing.assert_array_equal(actual[:, active:], data[:, active:])
    x = data[:, :active]
    expected = np.fft.fft(x, axis=0) if direction == "forward" else n * np.fft.ifft(x, axis=0)
    assert np.linalg.norm(actual[:, :active] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("half_spectrum", [True, False])
def test_plane_columns_can_replace_their_own_input(direction, half_spectrum):
    from flagfft_codegen.v2.config import AxisLayout

    n = CAPS.warp_size // 2
    width = n // 2 + 1 if half_spectrum else n
    lines = n * width
    axis = AxisLayout(lines, lines, n * lines, True)
    spec = TransformSpec("leaf_c2c", n, direction=direction, input_axis=axis, output_axis=axis,
                         batch_hint=2 * lines)
    cfg = select_config(CAPS, spec, mode="slice4")
    art = generate_kernel(spec, cfg, CAPS)
    # Cross a batch boundary and leave the tail of the last CTA untouched.
    count = lines + 1
    data = np.random.default_rng(913).normal(size=(2, n, lines, 2)).astype(np.float32).view(np.complex64)[..., 0]
    buf = _SimPointer(data.ravel().view(np.float32).tolist())
    grid = ((count + cfg.leaf_pack - 1) // cfg.leaf_pack, 1, 1)
    _run_simulated_kernel(art.source, art.kernel_name, grid, buf, buf,
                          _SimPointer(_build_roots_flat(n, direction)), count, lines, lines)
    actual = np.array(buf.buf, dtype=np.float32).view(np.complex64).reshape(data.shape)
    expected = np.fft.fft(data, axis=1) if direction == "forward" else n * np.fft.ifft(data, axis=1)
    expected[1, :, 1:] = data[1, :, 1:]
    np.testing.assert_array_equal(actual[1, :, 1:], data[1, :, 1:])
    assert np.linalg.norm(actual - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("scale", [1, 4])
def test_volume_row_pairs_cover_tail_and_offset_views(scale):
    from flagfft_codegen.v2.config import AxisLayout, paired_volume_rows

    caps = replace(CAPS, multiprocessor_count=64)
    n = scale * caps.warp_size // 2
    rows = caps.warp_size ** 2
    src = AxisLayout(rows, 2 * n, rows * 2 * n)
    dst = AxisLayout(rows, n + 1, rows * (n + 1))
    spec = TransformSpec("leaf_c2c", n, real_boundary="packed_r2c", batch_hint=rows,
                         input_axis=src, output_axis=dst, volume_strips=True)
    cfg = select_config(caps, spec, mode="slice4")
    assert paired_volume_rows(caps, spec, cfg)
    assert cfg.num_warps == (4 if n < caps.warp_size else 2)
    kernel = generate_kernel(spec, cfg, caps)
    assert "tl.max_contiguous" in kernel.source
    padded = replace(src, row_pitch=2 * n + 2, plane_pitch=rows * (2 * n + 2))
    assert not paired_volume_rows(caps, replace(spec, input_axis=padded), cfg)
    assert not paired_volume_rows(caps, replace(spec, volume_strips=False), cfg)
    assert not paired_volume_rows(replace(caps, warp_size=32), spec, cfg)
    count = cfg.leaf_pack + 1
    data = np.random.default_rng(612).normal(size=(count, 2 * n)).astype(np.float32)
    expected = np.fft.rfft(data.astype(np.float64), axis=-1)

    class Offset(_SimPointer):
        def to(self, dtype):
            return super().to(dtype) + 8

    assert ("tl.store(tl.max_contiguous" in kernel.source) == (n < caps.warp_size)
    for ptr in (_SimPointer, Offset):
        output = ptr([31.] * (2 * (n + 1) * (count + 1)))
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, 1, 1), ptr(data.ravel().tolist()), output,
                              _SimPointer(_build_roots_flat(2 * n, "forward")), count, 2 * n, n + 1)
        result = np.array(output.buf, dtype=np.float32).view(np.complex64).reshape(-1, n + 1)
        assert np.all(result[-1] == 31 + 31j)
        assert np.linalg.norm(result[:-1] - expected) < 2e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("n", [24, 40])
def test_inverse_mixed_plane_uses_contiguous_hermitian_strips(n):
    from flagfft_codegen.v2.config import AxisLayout

    lines = CAPS.warp_size ** 2 + 1
    src = AxisLayout(lines, n + 1, lines * (n + 1))
    dst = AxisLayout(lines, 2 * n, lines * 2 * n)
    spec = TransformSpec("leaf_c2c", n, direction="inverse", real_boundary="packed_c2r",
                         input_axis=src, output_axis=dst, batch_hint=lines)
    cfg = select_config(CAPS, spec, mode="slice4")
    assert cfg.algorithm == "ct2d_register" and not cfg.pfa_active(spec)
    assert cfg.uses_real_roots(spec)
    art = generate_kernel(spec, cfg, CAPS)
    active = cfg.leaf_pack + 1
    data = np.random.default_rng(n).normal(size=(active, 2 * n))
    spectrum = np.fft.rfft(data).astype(np.complex64)
    x = _SimPointer(spectrum.ravel().view(np.float32).tolist())
    y = _SimPointer([-57.] * ((active + 1) * 2 * n))
    _run_simulated_kernel(art.source, art.kernel_name, (2, 1, 1), x, y,
                          _SimPointer(_build_roots_flat(2 * n, "inverse")), active, n + 1, 2 * n)
    result = np.array(y.buf).reshape(-1, 2 * n)
    assert np.all(result[-1] == -57.)
    assert np.linalg.norm(result[:-1] / (2 * n) - data) < 2e-6 * np.linalg.norm(data)


@pytest.mark.parametrize("direction,compact", [("forward", True), ("forward", False), ("inverse", False)])
@pytest.mark.parametrize("scale", [1, 2])
def test_dense_wave_columns_overwrite_the_output_strip(direction, compact, scale):
    from flagfft_codegen.v2.config import AxisLayout

    n = scale * CAPS.warp_size
    width = n // 2 + 1 if compact else n
    axis = AxisLayout(width, width, n * width, True)
    spec = TransformSpec("leaf_c2c", n, direction=direction, input_axis=axis, output_axis=axis,
                         batch_hint=width)
    cfg = select_config(CAPS, spec, mode="slice4")
    art = generate_kernel(spec, cfg, CAPS)
    assert cfg.algorithm == "wave_dif" and not spec.completion_signal
    data = np.random.default_rng(73).normal(size=(n, width, 2)).astype(np.float32).view(np.complex64)[..., 0]
    buf = _SimPointer(data.ravel().view(np.float32).tolist())
    active = min(2 * cfg.leaf_pack, width)
    _run_simulated_kernel(art.source, art.kernel_name, (2, 1, 1), buf, buf,
                          _SimPointer(_build_roots_flat(n, direction)), active, width, width)
    actual = np.array(buf.buf, dtype=np.float32).view(np.complex64).reshape(n, width)
    x = data[:, :active]
    expected = n * np.fft.ifft(x, axis=0) if direction == "inverse" else np.fft.fft(x, axis=0)
    np.testing.assert_array_equal(actual[:, active:], data[:, active:])
    assert np.linalg.norm(actual[:, :active] - expected) < 2e-6 * np.linalg.norm(expected)


def test_sparse_compact_plane_keeps_two_resident_column_tiles():
    from flagfft_codegen.v2.config import AxisLayout, validate_config

    n = 32 * CAPS.warp_size
    width = n // 2 + 1
    caps = replace(CAPS, multiprocessor_count=2 * CAPS.warp_size)
    axis = AxisLayout(width, width, n * width, True)
    spec = TransformSpec("leaf_c2c", n, input_axis=axis, output_axis=axis, batch_hint=width)
    cfg = select_config(caps, spec, mode="slice4")
    validate_config(caps, spec, cfg)
    assert cfg.linear_smem and cfg.leaf_pack * n * spec.complex_bytes == caps.max_shared_memory_bytes // 2
    generate_kernel(spec, cfg, caps)
    busy = replace(spec, batch_hint=4 * width)
    full = select_config(caps, busy, mode="slice4")
    assert full.leaf_pack == 2 * cfg.leaf_pack and full.num_warps == 2 * cfg.num_warps
    assert not select_config(caps, replace(spec, volume_strips=True), mode="slice4").linear_smem
    padded = replace(axis, row_pitch=width + 1, plane_pitch=n * (width + 1))
    assert select_config(caps, replace(spec, input_axis=padded), mode="slice4").leaf_pack == full.leaf_pack


def test_interleaved_spectrum_tile_crosses_padded_plane_boundary():
    from flagfft_codegen.v2.config import AxisLayout, interleave_spectrum_columns

    n, bins = 32 * CAPS.warp_size, CAPS.warp_size // 8 + 1
    pitch = bins + 3
    src = AxisLayout(bins, bins, n * bins, True)
    dst = AxisLayout(bins, pitch, n * pitch + 2, True)
    rows = bins + 1
    spec = TransformSpec("leaf_c2c", n, direction="inverse", input_axis=src, output_axis=dst, batch_hint=rows)
    # Select the long-column schedule on a full grid, then exercise
    # the same schedule with just enough bins to straddle two planes.
    width = 4 * CAPS.warp_size + 1
    wide_in = AxisLayout(width, width, n * width, True)
    wide_out = AxisLayout(width, width + 3, n * (width + 3), True)
    full = replace(spec, input_axis=wide_in, output_axis=wide_out, batch_hint=width)
    cfg = select_config(CAPS, full, mode="slice4")
    assert cfg.linear_smem and interleave_spectrum_columns(CAPS, spec)
    art = generate_kernel(spec, cfg, CAPS)
    empty = _SimPointer([])
    _run_simulated_kernel(art.source, art.kernel_name, (1, 1, 1), empty, empty, empty, 0, bins, pitch)
    x = np.random.default_rng(41).normal(size=(2, n, bins, 2)).astype(np.float32).view(np.complex64)[..., 0]
    buf = _SimPointer(x.ravel().view(np.float32).tolist())
    out = _SimPointer([-73.] * (4 * dst.plane_pitch))
    grid = ((rows + cfg.leaf_pack - 1) // cfg.leaf_pack, 1, 1)
    _run_simulated_kernel(art.source, art.kernel_name, grid, buf, out,
                          _SimPointer(_build_roots_flat(n, "inverse")), rows, bins, pitch)
    actual = np.array(out.buf, dtype=np.float32).view(np.complex64).reshape(2, dst.plane_pitch)
    assert np.all(actual[:, n * pitch:] == -73 - 73j)
    y = actual[:, :n * pitch].reshape(2, n, pitch)
    for i, active in enumerate((bins, 1)):
        np.testing.assert_array_equal(y[i, :, active:], -73 - 73j)
        ref = n * np.fft.ifft(x[i, :, :active], axis=0)
        assert np.linalg.norm(y[i, :, :active] - ref) < 2e-6 * np.linalg.norm(ref)
