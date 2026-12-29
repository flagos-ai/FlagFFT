"""Public plan contract, exercised against FLAGFFT_V2_TEST_LIBRARY on device."""

import ctypes as ct
import math
import os

import pytest


APIS = {"c2c": 0x29, "z2z": 0x69, "r2c": 0x2A, "d2z": 0x6A, "c2r": 0x2C, "z2d": 0x6C}
C2C = APIS["c2c"]
INVALID_VALUE, SETUP_FAILED, INVALID_SIZE, NOT_SUPPORTED = 4, 7, 8, 14


@pytest.fixture(scope="module")
def lib():
    path = os.environ.get("FLAGFFT_V2_TEST_LIBRARY")
    if not path:
        pytest.skip("set FLAGFFT_V2_TEST_LIBRARY to the built shared library")
    library = ct.CDLL(path)
    handle = ct.POINTER(ct.c_void_p)
    ints = ct.POINTER(ct.c_int)
    for rank in (1, 2, 3):
        getattr(library, f"flagfftPlan{rank}d").argtypes = [handle] + [ct.c_int] * (
            rank + 1 + (rank == 1)
        )
    library.flagfftPlanMany.argtypes = [
        handle, ct.c_int, ints, ints, ct.c_int, ct.c_int,
        ints, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
    ]
    library.flagfftGetPlanDescription.argtypes = [ct.c_void_p]
    library.flagfftGetPlanDescription.restype = ct.c_char_p
    library.flagfftDestroy.argtypes = [ct.c_void_p]
    return library


def many_args(shape, api="c2c"):
    volume = math.prod(shape)
    compact = math.prod(shape[:-1]) * (shape[-1] // 2 + 1)
    idist = compact if api in ("c2r", "z2d") else volume
    odist = compact if api in ("r2c", "d2z") else volume
    dims = (ct.c_int * len(shape))(*shape)
    # For oversized requests, the public int distances cannot cover the descriptor.
    limit = (1 << (ct.sizeof(ct.c_int) * 8 - 1)) - 1
    return len(shape), dims, None, 1, min(idist, limit), None, 1, min(odist, limit), APIS[api], 1


def plan(function, args, expected):
    handle = ct.c_void_p(1)
    result = function(ct.byref(handle), *args)
    assert result == expected
    if expected:
        assert handle.value is None
    return handle


@pytest.mark.parametrize("mode", ["slice4", "off", "invalid-mode"])
def test_basic_validation_precedes_route_selection(lib, monkeypatch, mode):
    monkeypatch.setenv("FLAGFFT_V2_MODE", mode)
    monkeypatch.setenv("FLAGFFT_V2_REQUIRE", "1")
    plan(lib.flagfftPlan1d, (16, C2C, 0), INVALID_VALUE)
    plan(lib.flagfftPlan1d, (0, C2C, 1), INVALID_SIZE)
    plan(lib.flagfftPlan2d, (16, -1, C2C), INVALID_SIZE)
    limit = (1 << (ct.sizeof(ct.c_int) * 8 - 1)) - 1
    plan(lib.flagfftPlan2d, (limit, 0, C2C), INVALID_SIZE)
    plan(lib.flagfftPlan2d, (limit, 2, C2C), NOT_SUPPORTED)
    for shape in [(0, 16, 16), (16, -1, 16), (16, 16, 0)]:
        plan(lib.flagfftPlan3d, (*shape, C2C), INVALID_SIZE)
    args = many_args((16, 16))
    for invalid in [(0, *args[1:]), (args[0], None, *args[2:]), (*args[:-1], 0)]:
        plan(lib.flagfftPlanMany, invalid, INVALID_VALUE)
    plan(lib.flagfftPlanMany, many_args((16, -1)), INVALID_SIZE)
    for function, args in [
        (lib.flagfftPlan1d, (16, C2C, 1)),
        (lib.flagfftPlan2d, (limit, 2, C2C)),
        (lib.flagfftPlan3d, (2000, 2000, 2000, C2C)),
        (lib.flagfftPlanMany, many_args((16, 16))),
    ]:
        assert function(None, *args) == INVALID_VALUE


def test_invalid_mode_is_setup_failed_at_each_entry(lib, monkeypatch):
    monkeypatch.setenv("FLAGFFT_V2_MODE", "invalid-mode")
    monkeypatch.setenv("FLAGFFT_V2_REQUIRE", "1")
    plan(lib.flagfftPlan1d, (16, C2C, 1), SETUP_FAILED)
    plan(lib.flagfftPlan2d, (16, 16, C2C), SETUP_FAILED)
    plan(lib.flagfftPlan3d, (16, 16, 16, C2C), SETUP_FAILED)
    plan(lib.flagfftPlanMany, many_args((16, 16, 16)), SETUP_FAILED)


@pytest.mark.parametrize("require", [None, "1"])
@pytest.mark.parametrize("mode", [None, "", "slice4", "0", "off"])
def test_default_slice4_and_retired_off_modes(lib, monkeypatch, mode, require):
    if mode is None:
        monkeypatch.delenv("FLAGFFT_V2_MODE", raising=False)
    else:
        monkeypatch.setenv("FLAGFFT_V2_MODE", mode)
    if require is None:
        monkeypatch.delenv("FLAGFFT_V2_REQUIRE", raising=False)
    else:
        monkeypatch.setenv("FLAGFFT_V2_REQUIRE", require)
    for function, args in [
        (lib.flagfftPlan1d, (16, C2C, 1)),
        (lib.flagfftPlan2d, (16, 16, C2C)),
        (lib.flagfftPlan3d, (16, 16, 16, C2C)),
        (lib.flagfftPlanMany, many_args((16, 16, 16))),
    ]:
        if mode in {"0", "off"}:
            plan(function, args, NOT_SUPPORTED)
        else:
            handle = plan(function, args, 0)
            try:
                assert b"V2Router(mode=slice4)" in lib.flagfftGetPlanDescription(handle)
            finally:
                assert lib.flagfftDestroy(handle) == 0


def test_strict_rejects_valid_unsupported_rank_and_layout(lib, monkeypatch):
    monkeypatch.setenv("FLAGFFT_V2_MODE", "slice4")
    monkeypatch.delenv("FLAGFFT_V2_REQUIRE", raising=False)
    plan(lib.flagfftPlanMany, many_args((2, 2, 2, 2)), NOT_SUPPORTED)
    args = many_args((16, 16))
    plan(lib.flagfftPlanMany, (*args[:3], 2, 512, *args[5:]), NOT_SUPPORTED)
    plan(lib.flagfftPlanMany, many_args((46341, 46341)), NOT_SUPPORTED)


@pytest.mark.parametrize("mode", ["slice4", "fallback"])
@pytest.mark.parametrize("api", APIS)
def test_plan3d_matches_plan_many(lib, monkeypatch, mode, api):
    monkeypatch.setenv("FLAGFFT_V2_MODE", mode)
    monkeypatch.setenv("FLAGFFT_V2_REQUIRE", "1")
    dimensions = (16, 16, 16)
    simple = plan(lib.flagfftPlan3d, (*dimensions, APIS[api]), 0)
    try:
        many = plan(lib.flagfftPlanMany, many_args(dimensions, api), 0)
        try:
            simple_desc = lib.flagfftGetPlanDescription(simple)
            assert simple_desc == lib.flagfftGetPlanDescription(many)
            assert (b"V2Router(mode=slice4)" in simple_desc) == (mode == "slice4")
        finally:
            assert lib.flagfftDestroy(many) == 0
    finally:
        assert lib.flagfftDestroy(simple) == 0
    oversized = (2000, 2000, 2000)
    plan(lib.flagfftPlan3d, (*oversized, APIS[api]), NOT_SUPPORTED)
    plan(lib.flagfftPlanMany, many_args(oversized, api), NOT_SUPPORTED)
    # The full-volume side still overflows when the other side is compact.
    plan(lib.flagfftPlan2d, (46341, 46341, APIS[api]), NOT_SUPPORTED)


def test_plan3d_rejects_product_larger_than_int64(lib):
    limit = (1 << (ct.sizeof(ct.c_int) * 8 - 1)) - 1
    plan(lib.flagfftPlan3d, (limit, limit, limit, C2C), NOT_SUPPORTED)


@pytest.mark.parametrize("api", APIS)
def test_partial_overlap_rejected_for_all_exec_apis(lib, monkeypatch, api):
    monkeypatch.delenv("FLAGFFT_V2_MODE", raising=False)
    handle = plan(lib.flagfftPlan1d, (16, APIS[api], 1), 0)
    function = getattr(lib, "flagfftExec" + api.upper())
    direction = (-1,) if api in {"c2c", "z2z"} else ()
    buffer = (ct.c_double * 64)()
    pointer = ct.cast(buffer, ct.c_void_p)
    shifted = ct.c_void_p(pointer.value + ct.sizeof(ct.c_double))
    try:
        assert function(handle, pointer, shifted, *direction) == INVALID_VALUE
        assert function(handle, shifted, pointer, *direction) == INVALID_VALUE
    finally:
        assert lib.flagfftDestroy(handle) == 0
