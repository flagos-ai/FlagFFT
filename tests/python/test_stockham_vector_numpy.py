"""Execute the emitted vector stage using NumPy primitives against FFT.

This checks signs, mirrored outputs, batch boundaries and masked tails without
requiring a device.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


from dataclasses import replace

from flagfft_codegen.v2.capabilities import HardwareCapabilities
from flagfft_codegen.v2.config import TransformSpec, fallback_config
from flagfft_codegen.v2.generator import generate_kernel
from test_v2_unified_generator import _run_simulated_kernel, _SimPointer


@pytest.mark.parametrize("radix", [13, 17, 19])
@pytest.mark.parametrize("span", [1, 5, 35])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("block,batch", [(16, 1), (128, 3)])
def test_emitted_vector_stage_matches_numpy(radix, span, direction, block, batch):
    n = radix * 35  # Leave a masked tail for both tile sizes.
    caps = HardwareCapabilities(warp_size=1)
    spec = TransformSpec(kind="stockham_stage", length=n, stage_radix=radix,
                         stage_span=span, direction=direction)
    cfg = replace(fallback_config(caps, spec), block_size=block)
    artifact = generate_kernel(spec, cfg, caps)
    rng = np.random.default_rng(20260921)
    host = (rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))).astype(np.complex64)
    sign = 1 if direction == "inverse" else -1
    table = np.exp(sign * 2j * np.pi * np.arange(n) / n).astype(np.complex64)
    output = [float("nan")] * (batch * n * 2)
    _run_simulated_kernel(
        artifact.source, artifact.kernel_name, ((batch * (n // radix) + block - 1) // block, 1, 1),
        _SimPointer(host.reshape(-1).view(np.float32).tolist(), "f32"), _SimPointer(output, "f32"),
        batch, n, n,
    )
    output = np.asarray(output, dtype=np.float32).view(np.complex64)

    k = np.arange(n // radix)
    j = k % span
    samples = host.reshape(batch, radix, -1) * table[
        np.arange(radix)[:, None] * j * (n // (radix * span))]
    transformed = np.fft.fft(samples, axis=1) if direction == "forward" else np.fft.ifft(samples, axis=1) * radix
    expected = np.empty((batch, n), dtype=np.complex128)
    for digit in range(radix):
        expected[:, radix * k - (radix - 1) * j + digit * span] = transformed[:, digit]
    assert np.isfinite(output).all()
    assert np.linalg.norm(output.reshape(batch, n) - expected) / np.linalg.norm(expected) < 3e-7
