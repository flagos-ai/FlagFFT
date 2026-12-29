"""Paired inverse boundary scheduling with odd batches and padded aliases."""
import ctypes
import os

import pytest
from test_power_real_runtime import test_flat_power_real_live as run_real_live, torch


@pytest.mark.parametrize('n',[185640,340200,524288,663000])
@pytest.mark.parametrize('in_place',[False,True])
def test_paired_boundary_live(n,in_place):
    run_real_live(n,17,True,in_place)


@pytest.mark.parametrize("in_place", [False, True])
def test_pitched_plane_paired_inverse(in_place):
    path = os.environ.get("FLAGFFT_LIBRARY")
    if not path:
        pytest.skip("Set FLAGFFT_LIBRARY to a built NPU library")
    torch.npu.set_device(0)
    rows, length, batch = 64, 64, 3
    half = length // 2 + 1
    output_pitch = 2 * half if in_place else length + 4
    sentinel = 173.25
    rng = torch.Generator().manual_seed(19)
    signal = torch.randn((batch, rows, length), generator=rng)
    spectrum = torch.view_as_real(torch.fft.rfft2(signal)).reshape(batch, rows, 2 * half)
    guarded = torch.full((batch * rows * output_pitch + 64,), sentinel, device="npu")
    output = guarded[32:-32].reshape(batch, rows, output_pitch)
    source = output if in_place else spectrum.npu()
    source.copy_(spectrum)
    torch.npu.synchronize()

    lib = ctypes.CDLL(path)
    ptr = ctypes.c_void_p
    intp = ctypes.POINTER(ctypes.c_int)
    lib.flagfftPlanMany.argtypes = [
        ctypes.POINTER(ptr), ctypes.c_int, intp, intp, ctypes.c_int, ctypes.c_int,
        intp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.flagfftSetStream.argtypes = [ptr, ptr]
    lib.flagfftExecC2R.argtypes = [ptr, ptr, ptr]
    lib.flagfftDestroy.argtypes = [ptr]
    pair = ctypes.c_int * 2
    handle = ptr()
    assert lib.flagfftPlanMany(
        ctypes.byref(handle), 2, pair(rows, length), pair(rows, half), 1, rows * half,
        pair(rows, output_pitch), 1, rows * output_pitch, 0x2c, batch,
    ) == 0
    try:
        stream = torch.npu.current_stream()
        assert lib.flagfftSetStream(handle, ptr(stream.npu_stream)) == 0
        assert lib.flagfftExecC2R(handle, ptr(source.data_ptr()), ptr(output.data_ptr())) == 0
        stream.synchronize()
        actual = output.cpu()
        expected = signal * (rows * length)
        error = torch.linalg.vector_norm((actual[..., :length] - expected).flatten(1), dim=1)
        norms = torch.linalg.vector_norm(expected.flatten(1), dim=1)
        assert (error / norms < 5e-7).all()
        pad = spectrum[..., length:] if in_place else torch.full_like(actual[..., length:], sentinel)
        torch.testing.assert_close(actual[..., length:], pad, atol=0, rtol=0)
        assert (guarded[:32].cpu() == sentinel).all()
        assert (guarded[-32:].cpu() == sentinel).all()
        if not in_place:
            torch.testing.assert_close(source.cpu(), spectrum, atol=0, rtol=0)
    finally:
        assert lib.flagfftDestroy(handle) == 0
