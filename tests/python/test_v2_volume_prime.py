"""Pitched middle-axis Rader scheduling for compact 3D volumes."""

from dataclasses import replace

import numpy as np
import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
from flagfft_codegen.v2.config import AxisLayout, validate_config
from test_v2_prime import fp64, roots
from test_v2_unified_generator import _run_simulated_kernel


@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize(("n", "generator", "shared"), [(17, 3, True), (97, 5, True), (17, 3, False), (257, 3, False)])
def test_volume_rader_crosses_slice_and_masks_tail(direction, n, generator, shared):
    bins, slices = 7, 3
    m = n - 1
    axis = AxisLayout(bins, bins, n * bins, transposed=True)
    spec = TransformSpec("prime_rader", n, dtype="complex128", direction=direction,
                         input_axis=axis, output_axis=axis, conv_length=m,
                         batch_hint=bins * slices, volume_prime_axis=True)
    caps = HardwareCapabilities(supports_tle_smem=shared, multiprocessor_count=2,
                                supports_packed_u64_io=True, supports_wave_gather=False)
    cfg = select_config(caps, spec, mode="slice3")
    assert cfg.batch_pack == 4
    with pytest.raises(ValueError, match="Rader"):
        validate_config(caps, replace(spec, volume_prime_axis=False), cfg)
    with pytest.raises(ValueError, match="Rader"):
        validate_config(caps, replace(spec, batch_hint=1), cfg)
    kernel = generate_kernel(spec, cfg, caps)
    order = np.array([pow(generator, k, n) for k in range(m)])
    permutation = fp64(order[-np.arange(m)] + 1j * order)
    sign = 1 if direction == "inverse" else -1
    spectrum = fp64(np.fft.fft(np.exp(sign * 2j * np.pi * order / n)) / m)
    rng = np.random.default_rng(15)
    real, imag = rng.normal(size=(2, slices, n, bins))
    signal = real + 1j * imag
    output = fp64(np.zeros_like(signal))
    blocks = (spec.batch_hint + cfg.batch_pack - 1) // cfg.batch_pack
    _run_simulated_kernel(kernel.source, kernel.kernel_name, (blocks, 1, 1),
                          fp64(signal), output, roots(m), permutation, spectrum, fp64([]),
                          spec.batch_hint, 0, 0)
    expected = np.fft.fft(signal, axis=1) if sign == -1 else n * np.fft.ifft(signal, axis=1)
    actual = np.asarray(output.buf).view(np.complex128).reshape(signal.shape)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)


def test_dense_volume_radix_respects_wave_occupancy():
    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True,
                                supports_fast_trig=False, multiprocessor_count=24)
    n = 2 * caps.warp_size
    axis = AxisLayout(n, n, n * n, transposed=True)
    spec = TransformSpec("leaf_c2c", n, input_axis=axis, output_axis=axis,
                         dense_volume_axis=True, preflight_launch=True, batch_hint=n * n)
    cfg = select_config(caps, spec, mode="slice4")
    assert cfg.batch_pack * spec.complex_bytes == 64
    assert max(cfg.stage_radices) <= 4 * n // caps.warp_size
