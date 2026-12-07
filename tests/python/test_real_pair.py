"""Execute portable real boundary sources on NumPy buffers with padded batch distances."""
from types import SimpleNamespace
import numpy as np
import pytest
from flagfft_codegen import (
    _build_compact_to_hermitian_full_kernel_source,
    _build_complex_to_real_kernel_source,
    _build_r2c_half_pack_kernel_source,
    _build_real_to_complex_kernel_source,
)



class Pointer:
    def __init__(self, data, offset=0):
        self.data, self.offset = data, offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)


def run_boundary(n, dtype, builder, extent, source, output, distance, batch):
    ids = [0, 0]

    def load(pointer, mask, other):
        offset = np.asarray(pointer.offset)
        mask = np.broadcast_to(mask, offset.shape)
        result = np.full(offset.shape, other, dtype=pointer.data.dtype)
        result[mask] = pointer.data[offset[mask]]
        return result

    def store(pointer, value, mask):
        offset = np.asarray(pointer.offset)
        mask = np.broadcast_to(mask, offset.shape)
        values = np.broadcast_to(value, offset.shape)
        pointer.data[offset[mask]] = values[mask]

    tl = SimpleNamespace(program_id=lambda axis: ids[axis], arange=np.arange,
                         where=np.where, minimum=np.minimum, maximum=np.maximum, load=load, store=store)
    name, generated, _, rows = builder(n, dtype)
    scope = {"triton": SimpleNamespace(jit=lambda fn: fn), "tl": tl}
    exec(generated, scope)
    cols = 256 // rows
    for row in range((batch + rows - 1) // rows):
        for block in range((extent + cols - 1) // cols):
            ids[:] = [block, row]
            scope[name](Pointer(source), Pointer(output), distance, batch)

@pytest.mark.parametrize('n', [23, 76, 997])
@pytest.mark.parametrize('batch', [3, 8])
@pytest.mark.parametrize('precision', [32, 64])
@pytest.mark.parametrize('inverse', [False, True])
def test_real_pair_generated_boundaries_match_numpy(n, batch, precision, inverse):
    real_dtype = np.float32 if precision == 32 else np.float64
    complex_dtype = np.complex64 if precision == 32 else np.complex128
    dtype = 'complex64' if precision == 32 else 'complex128'
    rng = np.random.default_rng(27)
    original = rng.standard_normal((batch, n)).astype(real_dtype)
    half = n // 2 + 1
    values = np.fft.rfft(original).astype(complex_dtype) if inverse else original
    input_distance = values.shape[1] + 3
    output_distance = (n if inverse else half) + 5
    input_values = np.zeros((batch, input_distance), dtype=complex_dtype if inverse else real_dtype)
    input_values[:, :values.shape[1]] = values
    dense = np.zeros((batch, n), dtype=complex_dtype)
    prepare = _build_compact_to_hermitian_full_kernel_source if inverse else _build_real_to_complex_kernel_source
    finish = _build_complex_to_real_kernel_source if inverse else _build_r2c_half_pack_kernel_source
    run_boundary(n, dtype, prepare, n, input_values.view(real_dtype).ravel(), dense.view(real_dtype).ravel(),
                 input_distance, batch)
    transformed = (np.fft.ifft(dense) * n if inverse else np.fft.fft(dense)).astype(complex_dtype)
    output = np.full((batch, output_distance), 123456, dtype=real_dtype if inverse else complex_dtype)
    extent = n if inverse else half
    run_boundary(n, dtype, finish, extent, transformed.view(real_dtype).ravel(),
                 output.view(real_dtype).ravel(), output_distance, batch)
    expected = np.fft.irfft(values, n=n) * n if inverse else np.fft.rfft(values)
    tolerance = 3e-6 if precision == 32 else 3e-13
    np.testing.assert_allclose(output[:, :extent], expected, rtol=tolerance, atol=tolerance * n)
    assert np.all(output[:, extent:] == 123456)
