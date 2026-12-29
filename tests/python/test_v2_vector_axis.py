"""Check local digit permutations and physical IO of resident ND vector tiles."""

from dataclasses import replace
import math

import numpy as np
import pytest

from flagfft_codegen.v2 import TransformSpec, generate_kernel, select_config
from flagfft_codegen.v2.config import AxisLayout, validate_config
from test_v2_unified_generator import _SimPointer, _run_simulated_kernel
from test_v2_vector import VECTOR


def _tables(spec, cfg):
    n, padded, pack = spec.length, cfg.block_size, cfg.batch_pack
    power = n & -n
    odd = n // power
    digits = padded // power
    a, b = cfg.tile_size, power // cfg.tile_size
    samples = np.arange(n)
    if spec.real_boundary == "c2r_direct":
        samples = np.minimum(samples, n - samples)
    raw = np.arange(pack * padded).reshape(pack, padded)
    if spec.input_axis.transposed:
        raw = raw.reshape(padded, pack).T
    split_tail = odd != 1 and b > 1 and a >= 8
    line_tail = odd != 1 and b == 1 and pack >= 8
    bands = (odd - 1 <= 2 and spec.real_boundary == "none" and not spec.input_axis.inner_lines and (
        (line_tail and spec.output_axis.transposed) or
        (split_tail and pack == 1 and not spec.output_axis.transposed)))
    z = np.arange(digits)[:, None] * (1 if bands else power) + np.arange(power) * odd
    take = raw[:, samples[z % n]].transpose(1, 2, 0)
    order = (1, 2, 0) if split_tail else (1, 0, 2) if line_tail else (0, 1, 2)
    take = take.transpose(order)
    bank = np.arange(pack * padded).reshape(power, pack, digits)
    if split_tail:
        bank = bank.reshape(digits, b, pack, a).transpose(1, 3, 2, 0).reshape(power, pack, digits)
    elif line_tail:
        bank = bank.reshape(digits, power, pack).transpose(1, 2, 0)
    elif b > 1:
        bank = bank.reshape(b, pack, digits, a).transpose(0, 3, 1, 2).reshape(power, pack, digits)
    bins = np.arange(padded)
    put = bank[bins % power, :, bins % odd]
    if not spec.output_axis.transposed:
        put = put.T
    parts = [p.astype(np.int32).view(np.float32).ravel() for p in (take, put)]
    if spec.real_boundary == "c2r_direct":
        sign = np.sign(n // 2 - z % n) * (z % n != 0)
        signs = np.repeat(sign, pack).reshape(digits, power, pack)
        parts.append(signs.transpose(order).ravel())
    direction = -1 if spec.direction == "forward" else +1

    def phase(arg):
        w = np.exp(direction * 2j * np.pi * arg)
        parts.extend([w.real, w.imag])

    def stages(m):
        span = m
        while span >= 8:
            sample = np.arange(pack * padded // 4) // (pack * padded // m) % (span // 4)
            for digit in (1, 2, 3):
                phase(sample * digit / span)
            span //= 4

    if spec.real_boundary in ("packed_r2c", "packed_c2r"):
        if spec.direction == "inverse":
            peer = raw[:, (n - z % n) % padded].transpose(1, 2, 0)
            peer = peer.transpose(order)
            arg = np.repeat(z % n, pack).reshape(digits, power, pack).transpose(order).ravel()
        else:
            peer = bank[-bins % power, :, -bins % odd]
            arg = np.repeat(bins, pack).reshape(padded, pack)
            if not spec.output_axis.transposed:
                peer, arg = peer.T, arg.T
        parts.append(peer.astype(np.int32).view(np.float32).ravel())
        phase(arg.ravel() / (2 * n))
        if spec.direction == "inverse":
            parts.append((arg != 0).astype(np.float32))

    if bands:
        parts.pop()
        phase(np.repeat(np.outer(np.arange(digits), np.arange(power)) / n, pack))
    stages(a)
    if b > 1:
        phase(np.repeat(np.outer(np.arange(a), np.arange(b)) / power, digits * pack))
        stages(b)
    return np.concatenate(parts).tolist()


@pytest.mark.parametrize("n, edge, reverse, lines", [
    (256, "packed_r2c", False, 12), (512, "packed_c2r", True, 4),
    (480, "packed_r2c", False, 5), (384, "packed_c2r", True, 7),
    (480, "packed_c2r", True, 5),
    (768, "packed_r2c", False, 3), (240, "packed_c2r", False, 3),
    (112, "packed_c2r", True, 9), (176, "packed_r2c", False, 8), (96, "c2r_direct", True, 13),
    (144, "none", False, 9), (96, "none", False, 19),
    (120, "none", False, 9), (24, "none", True, 65), (48, "none", False, 13),
    (80, "none", True, 7), (128, "none", False, 33),
    (144, "packed_r2c_direct", False, 11), (240, "c2r_direct", True, 4),
    (384, "none", False, 5), (512, "c2r_direct", True, 3),
    (640, "packed_r2c_direct", False, 3), (768, "none", True, 3),
    (1536, "none", True, 2), (1536, "none", False, 1), (1024, "none", False, 2), (1536, "c2r_direct", False, 1),
])
def test_vector_axis_physical_io(n, edge, reverse, lines):
    inv = edge in ("c2r_direct", "packed_c2r")
    full = n * 2 if edge in ("packed_c2r", "packed_r2c") else n
    direction = "inverse" if reverse or inv else "forward"
    rng = np.random.default_rng(721)
    ni = full // 2 + 1 if inv else full
    data = rng.normal(size=(lines, ni))
    if edge in ("packed_r2c_direct", "packed_r2c"):
        expected = np.fft.rfft(data)
    else:
        data = data + 1j * rng.normal(size=data.shape)
        expected = (np.fft.irfft(data) * full if inv else
                    np.fft.ifft(data) * n if reverse else np.fft.fft(data))

    def layout(values, transposed):
        mat = values.T if transposed else values
        pad = 4 if transposed and full != n else 3
        raw = np.full((mat.shape[0], mat.shape[1] + pad),
                      -27-27j if np.iscomplexobj(mat) else -27., dtype=mat.dtype)
        raw[:, :mat.shape[1]] = mat
        return AxisLayout(lines, raw.shape[1], raw.size + 5, transposed), raw.ravel().view(np.float64)

    src, data = layout(data, reverse)
    dst, expected = layout(expected, not reverse and not inv)
    spec = TransformSpec("leaf_c2c", n, direction, input_axis=src, output_axis=dst,
                         real_boundary=edge, vector_axis_fft=True, vector_persistent_axis=lines > 32)
    cfg = select_config(VECTOR, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, VECTOR)
    assert kernel.signature.startswith("*fp32,*fp32,")
    if edge == "none" and not reverse and n in (96, 144):
        assert kernel.pfa_active == (n == 144)
    assert kernel.batch_per_block * cfg.block_size * 12 * spec.complex_bytes <= VECTOR.max_shared_memory_bytes
    out = [-27.] * (len(expected) + 8)
    groups = 2 if spec.vector_persistent_axis else math.ceil(lines / cfg.batch_pack)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (groups, 1, 1),
                          _SimPointer(data.tolist()), _SimPointer(out), _SimPointer(_tables(spec, cfg)), lines, 0, 0)
    np.testing.assert_allclose(out[:len(expected)], expected, atol=1e-10)
    assert out[-8:] == [-27.] * 8


def test_vector_axis_limits():
    rows = AxisLayout(17, 256, 17 * 256)
    spec = TransformSpec("leaf_c2c", 192, input_axis=rows, output_axis=rows, vector_axis_fft=True)
    cfg = select_config(VECTOR, spec, mode="slice4")
    with pytest.raises(ValueError, match="resource-bounded"):
        validate_config(VECTOR, spec, replace(cfg, batch_pack=2 * cfg.batch_pack))
    for bad in (replace(spec, length=201), replace(spec, length=4096),
                replace(spec, input_axis=None), replace(spec, dtype="complex128"),
                replace(spec, output_axis=replace(rows, row_pitch=191))):
        with pytest.raises(ValueError):
            select_config(VECTOR, bad, mode="slice4")
    with pytest.raises(ValueError):
        select_config(replace(VECTOR, warp_size=32), spec, mode="slice4")
    with pytest.raises(ValueError, match="planar"):
        select_config(VECTOR, replace(spec, vector_axis_planar=True), mode="slice4")


@pytest.mark.parametrize("n, lines, pitch", [
    (512, 7, 8), (512, 8, 9), (1024, 8, 8), (768, 8, 8),
])
def test_packed_inverse_limits(n, lines, pitch):
    spec = TransformSpec("leaf_c2c", n, "inverse", real_boundary="packed_c2r", vector_axis_fft=True,
                         input_axis=AxisLayout(lines, pitch, (n + 1) * pitch, True),
                         output_axis=AxisLayout(lines, 2 * n, lines * 2 * n))
    with pytest.raises(ValueError):
        select_config(VECTOR, spec, mode="slice4")


def _chirp_table(spec, cfg):
    n, m = spec.length, spec.conv_length
    reverse = spec.direction == "inverse"
    a, pack = cfg.tile_size, cfg.batch_pack
    b = m // a
    phase = np.exp((1 if reverse else -1) * 1j * np.pi * np.arange(n)**2 / n)
    padded = np.pad(phase, (0, m - n))
    chirp = np.repeat(padded, pack)
    # Only the convolution kernel has a reflected half.
    padded[-n+1:] = phase[:0:-1]
    spectrum = np.fft.fft(padded.conj()) / m
    spectrum = np.repeat(spectrum.reshape(b, 1, a), pack, axis=1).ravel()
    binary = replace(spec, length=m, conv_length=0, direction="forward")
    fft = _tables(binary, cfg)[2 * m * pack:]
    return np.concatenate([chirp.real, chirp.imag, spectrum.real, spectrum.imag, fft])


@pytest.mark.parametrize("n, lines, reverse", [(73, 3, True), (193, 5, False), (257, 4, True), (509, 1, False),
                                              (1009, 1, True)])
def test_local_convolution_axis(n, lines, reverse):
    m = 1 << (2 * n - 3).bit_length()
    rows = AxisLayout(lines, n, n * lines)
    cols = AxisLayout(lines, lines, n * lines, True)
    spec = TransformSpec("leaf_c2c", n, "inverse" if reverse else "forward",
                         input_axis=cols if reverse else rows, output_axis=rows if reverse else cols,
                         vector_axis_fft=True, conv_length=m)
    cfg = select_config(VECTOR, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, VECTOR)
    constants = _chirp_table(spec, cfg)
    pack = cfg.batch_pack
    rng = np.random.default_rng(902)
    x = rng.normal(size=(lines, n)) + 1j * rng.normal(size=(lines, n))
    data = (x.T if reverse else x).ravel().view(np.float64)
    out = [0.] * len(data)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (math.ceil(lines / pack), 1, 1),
                          _SimPointer(data.tolist()), _SimPointer(out), _SimPointer(constants.tolist()), lines, 0, 0)
    expected = n * np.fft.ifft(x) if reverse else np.fft.fft(x).T
    np.testing.assert_allclose(np.array(out).view(complex), expected.ravel(), atol=2e-9)


@pytest.mark.parametrize("a, b, width, inverse, planar", [
    (8, 24, 11, False, False), (8, 8, 8, True, False), (8, 24, 8, True, True),
    (8, 24, 40, False, True),
])
def test_split_columns(a, b, width, inverse, planar):
    rng = np.random.default_rng(781)
    shape = (2, a * b, width)
    x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    data = x.ravel().view(np.float64).tolist()
    if planar:
        f = AxisLayout(a * b, width, a * b * width)
        spec = TransformSpec("leaf_c2c", width, "inverse" if inverse else "forward", input_axis=f, output_axis=f,
                             vector_axis_fft=True, vector_axis_planar=True)
        cfg = select_config(VECTOR, spec, mode="slice4")
        kernel = generate_kernel(spec, cfg, VECTOR)
        out = [0.] * len(data)
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (math.ceil(a * b / cfg.batch_pack), 2, 1),
                              _SimPointer(data), _SimPointer(out), _SimPointer(_tables(spec, cfg)), a * b, 0, 0)
        x = width * np.fft.ifft(x) if inverse else np.fft.fft(x)
        data = out
    # Limit tile memory to exercise multiple packs per worker and plane.
    persistent = width > 32
    caps = replace(VECTOR, max_shared_memory_bytes=24 * 1024) if persistent else VECTOR
    for first, n, groups in ((True, a, b), (False, b, a)):
        rows = groups * width
        src = AxisLayout(rows, rows, a * b * width, True, width, width)
        dst = replace(src, row_pitch=width, group_pitch=n * width) if first else src
        spec = TransformSpec("leaf_c2c", n, "inverse" if inverse else "forward",
                             input_axis=src, output_axis=dst, vector_axis_fft=True, vector_axis_planar=planar,
                             vector_persistent_axis=persistent)
        cfg = select_config(caps, spec, mode="slice4")
        kernel = generate_kernel(spec, cfg, caps)
        pack = cfg.batch_pack
        table = _tables(spec, cfg)
        if first:
            arg = np.outer(np.arange(b), np.arange(a)) / (a * b)
            w = np.exp((1 if inverse else -1) * 2j * np.pi * arg)
            table.extend(np.repeat(np.stack([w.real, w.imag], axis=1), pack).tolist())
        out = [0.] * len(data)
        workers = 1 if persistent else math.ceil(width / pack)
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (workers, 2 * groups, 1),
                              _SimPointer(data), _SimPointer(out), _SimPointer(table), width, 0, 0)
        data = out
    expected = a * b * np.fft.ifft(x, axis=1) if inverse else np.fft.fft(x, axis=1)
    np.testing.assert_allclose(np.array(data).view(complex), expected.ravel(), atol=1e-9)


def test_persistent_planar_rows():
    rng = np.random.default_rng(1905)
    planes, rows, n = 2, 3, 1536
    x = rng.normal(size=(planes, rows, n)) + 1j * rng.normal(size=(planes, rows, n))
    axis = AxisLayout(rows, n, rows * n)
    spec = TransformSpec("leaf_c2c", n, "forward", input_axis=axis, output_axis=axis,
                         vector_axis_fft=True, vector_axis_planar=True, vector_persistent_axis=True)
    cfg = select_config(VECTOR, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, VECTOR)
    out = [0.] * (2 * x.size)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, planes, 1),
                          _SimPointer(x.ravel().view(np.float64).tolist()), _SimPointer(out),
                          _SimPointer(_tables(spec, cfg)), rows, 0, 0)
    expected = np.fft.fft(x)
    np.testing.assert_allclose(out, np.stack([expected.real, expected.imag], axis=1).ravel(), atol=1e-9)


@pytest.mark.parametrize("n, width, planar", [(32, 24, True), (256, 16, True), (512, 9, False)])
def test_row_major_columns(n, width, planar):
    rng = np.random.default_rng(427)
    x = rng.normal(size=(2, n, width)) + 1j * rng.normal(size=(2, n, width))
    src = AxisLayout(width, width, n * width, True)
    dst = AxisLayout(width, width + 3, n * (width + 3), True)
    spec = TransformSpec("leaf_c2c", n, "inverse", input_axis=src, output_axis=dst,
                         vector_axis_fft=True, vector_axis_planar=planar)
    cfg = select_config(VECTOR, spec, mode="slice4")
    kernel = generate_kernel(spec, cfg, VECTOR)
    data = np.stack([x.real, x.imag], axis=1).ravel() if planar else x.ravel().view(np.float64)
    out = [-9.] * (4 * dst.plane_pitch)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (math.ceil(width / cfg.batch_pack), 2, 1),
                          _SimPointer(data.tolist()), _SimPointer(out), _SimPointer(_tables(spec, cfg)), width, 0, 0)
    result = np.array(out).view(complex).reshape(2, n, width + 3)
    np.testing.assert_allclose(result[:, :, :width], n * np.fft.ifft(x, axis=1), atol=1e-10)
    np.testing.assert_array_equal(result[:, :, width:], -9-9j)


@pytest.mark.parametrize("rows,cols", [(67, 19), (38, 67)])
def test_pitched_table_rotation(rows, cols):
    src = AxisLayout(rows, cols + 3, rows * (cols + 3) + 5)
    dst = AxisLayout(cols, rows + 7, cols * (rows + 7) + 1)
    spec = TransformSpec("transpose3d", rows * cols, n0=1, n1=rows, n2=cols, perm="201",
                         tiled_transpose=True, vector_table_rotation=True, input_axis=src, output_axis=dst)
    kernel = generate_kernel(spec, select_config(VECTOR, spec, mode="slice4"), VECTOR)
    tile = kernel.config.tile_size
    index = np.arange(2 * tile**2, dtype=np.int32).reshape(tile, tile, 2).transpose(1, 0, 2)
    data = np.arange(4 * src.plane_pitch, dtype=float)
    out = [-3.] * (4 * dst.plane_pitch)
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, 2, 1),
                          _SimPointer(data.tolist()), _SimPointer(out),
                          _SimPointer(index.copy().view(np.float32).ravel().tolist()),
                          2, src.plane_pitch, dst.plane_pitch)
    expected = np.full((2, dst.plane_pitch, 2), -3.)
    for i, plane in enumerate(data.reshape(2, src.plane_pitch, 2)):
        source = plane[:rows * src.row_pitch].reshape(rows, src.row_pitch, 2)[:, :cols]
        target = expected[i, :cols * dst.row_pitch].reshape(cols, dst.row_pitch, 2)
        target[:, :rows] = source.transpose(1, 0, 2)
    np.testing.assert_array_equal(out, expected.ravel())
    with pytest.raises(ValueError, match="independent rows"):
        select_config(VECTOR, replace(spec, input_axis=replace(src, row_pitch=cols - 1)), mode="slice4")


@pytest.mark.parametrize("inverse", [False, True])
def test_cyclic_volume(inverse):
    """Use all three cyclic layouts, including line tails inside each volume."""
    rng = np.random.default_rng(3109)
    batch, depth, height, width = 2, 8, 73, 16
    bins = width // 2 + 1
    x = rng.normal(size=(batch, depth, height, width))
    freq = np.fft.rfftn(x, axes=(1, 2, 3))
    data = (freq if inverse else x).ravel().view(np.float64).tolist()
    axes = [(width // 2, depth * height, True), (height, bins * depth, False), (depth, height * bins, False)]
    for n, lines, real in reversed(axes) if inverse else axes:
        rows = AxisLayout(lines, width if real else n, lines * (width if real else n))
        cols = AxisLayout(lines, lines, lines * (bins if real else n), True)
        boundary = ("packed_c2r" if inverse else "packed_r2c") if real else "none"
        conv = 1 << (2 * n - 3).bit_length() if n % 2 else 0
        spec = TransformSpec("leaf_c2c", n, "inverse" if inverse else "forward",
                             input_axis=cols if inverse else rows, output_axis=rows if inverse else cols,
                             real_boundary=boundary, conv_length=conv, vector_persistent_axis=True,
                             vector_axis_fft=True)
        cfg = select_config(VECTOR, spec, mode="slice4")
        kernel = generate_kernel(spec, cfg, VECTOR)
        table = _chirp_table(spec, cfg).tolist() if conv else _tables(spec, cfg)
        out = [0.] * (x.size if real and inverse else 2 * freq.size)
        _run_simulated_kernel(kernel.source, kernel.kernel_name, (2, batch, 1),
                              _SimPointer(data), _SimPointer(out), _SimPointer(table), lines, 0, 0)
        data = out
    if inverse:
        np.testing.assert_allclose(np.reshape(data, x.shape), x * (depth * height * width), atol=2e-8)
    else:
        np.testing.assert_allclose(np.array(data).view(complex).reshape(freq.shape), freq, atol=1e-9)
