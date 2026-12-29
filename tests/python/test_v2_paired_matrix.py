"""Paired horizontal spectra are split and combined in the vertical FFT."""
from dataclasses import replace

import numpy as np
import pytest

from test_v2_table_exchange import AxisLayout, CAPS, TransformSpec, generate_kernel, select_config, sim


@pytest.fixture(params=[
    CAPS,
    replace(CAPS, warp_size=32, register_file_bytes_per_thread=256,
            supports_grouped_volume_exchange=False, supports_wave_gather=False),
])
def caps(request):
    return request.param


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("height,width,batches", [(8, 53, 1), (16, 151, 3), (32, 243, 2)])
def test_paired_matrix_columns(height, width, batches, direction, caps):
    inverse = direction == "inverse"
    bins = width // 2 + 1
    full = AxisLayout(bins, width, height // 2 * width, True, real_pair_stride=width)
    compact = AxisLayout(bins, bins, height * bins, True)
    src, dst = (compact, full) if inverse else (full, compact)
    spec = TransformSpec("leaf_c2c", height, input_axis=src, output_axis=dst,
                         batch_hint=batches * bins, direction=direction)
    cfg = select_config(caps, spec, mode="slice4")
    art = generate_kernel(spec, cfg, caps)
    rng = np.random.default_rng(167)
    x = rng.normal(size=(batches, height, width)).astype(np.float64)
    x[:, ::2] += 1
    x[:, 1::2] -= .3
    u = x[:, ::2] + 1j * x[:, 1::2]
    y = np.fft.rfft2(x)
    a = y if inverse else np.fft.fft(u, axis=-1)
    ref = height * np.fft.fft(u, axis=-1) if inverse else y
    inp = a.astype(np.complex64).ravel().view(np.float32).tolist()
    out = [37., -43.] * (ref.size + 3)
    grid = ((batches * bins + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
    sim.TestV2Slice2Numerical._launch(art, spec, inp, out, grid, batches * bins, 0, 0)
    assert inp == a.astype(np.complex64).ravel().view(np.float32).tolist()
    assert out[-6:] == [37., -43.] * 3
    val = np.array(out[:-6]).view(np.complex128).reshape(ref.shape)
    assert np.linalg.norm(val - ref) <= 2e-6 * np.linalg.norm(ref)
    with pytest.raises(ValueError):
        select_config(replace(caps, supports_tle_smem=False), spec, mode="slice4")
    if caps.warp_size == 32:
        with pytest.raises(ValueError):
            select_config(replace(caps, register_file_bytes_per_thread=128), spec, mode="slice4")


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_real_pair_row_pitches(direction, caps):
    inverse = direction == "inverse"
    n1, n2 = 11 * 13, 7 * 13
    n = n1 * n2
    pitch = n + 1
    pair = AxisLayout(1, 2 * pitch, 2 * pitch, real_pair_stride=pitch)
    dense = AxisLayout(1, n, n)
    x = np.random.default_rng(45).normal(size=(2, pitch)).astype(np.float32)
    z = x[0, :n].astype(np.float64) + 1j * x[1, :n]
    fourier = np.fft.fft(z)
    src = fourier.astype(np.complex64).view(np.float32).tolist() if inverse else x.ravel().tolist()
    for length, count, side in ((n1, n2, "fourstep_row"), (n2, n1, "fourstep_col")):
        row = side == "fourstep_row"
        spec = TransformSpec("leaf_c2c", length, direction=direction, n1=n1, n2=n2,
                             input_axis=(dense if inverse else pair) if row else None,
                             output_axis=None if row else (pair if inverse else dense),
                             io_layout=side, batch_hint=count)
        cfg = select_config(caps, spec, mode="slice4")
        kernel = generate_kernel(spec, cfg, caps)
        blocks = (count + kernel.batch_per_block - 1) // kernel.batch_per_block
        dst = [41.] * (2 * pitch)
        sim.TestV2Slice2Numerical._launch(kernel, spec, src, dst, (blocks, 1, 1), count, n, n)
        src = dst
    if inverse:
        real = np.array(dst).reshape(2, pitch)
        assert np.all(real[:, n] == 41.)
        actual, ref = real[0, :n] + 1j * real[1, :n], n * z
    else:
        assert dst[-2:] == [41., 41.]
        actual, ref = np.array(dst[:-2]).view(np.complex128), fourier
    assert np.linalg.norm(actual - ref) <= 2e-6 * np.linalg.norm(ref)
