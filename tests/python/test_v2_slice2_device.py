"""Run Slice 2 NumPy checks and the shared-plan stream regression on a device."""

from __future__ import annotations

import argparse
import ctypes as ct
import itertools
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch



COMPLEX_LENGTHS = (16384, 46189, 185640, 340200, 524288, 663000)
REAL_LENGTHS = (16, 210, 1024, 2048)
API_TYPES = {"c2c": 0x29, "z2z": 0x69, "r2c": 0x2A, "d2z": 0x6A, "c2r": 0x2C, "z2d": 0x6C}


def formal_cases():
    for n, batch, api, direction in itertools.product(
        COMPLEX_LENGTHS, (1, 64), ("c2c", "z2z"), ("forward", "inverse"),
    ):
        yield "fourstep", (n,), batch, api, direction
    for n, batch, api in itertools.product(REAL_LENGTHS, (1, 64), ("r2c", "d2z", "c2r", "z2d")):
        direction = "forward" if api in ("r2c", "d2z") else "inverse"
        yield "real", (n,), batch, api, direction


def inputs(shape, batch, api, direction, seed=23, signal="random"):
    rng = np.random.default_rng(seed)
    scalar = np.float64 if api in ("z2z", "d2z", "z2d") else np.float32
    complex_type = np.complex128 if scalar is np.float64 else np.complex64
    axes = tuple(range(1, len(shape) + 1))
    n = math.prod(shape)
    real = rng.standard_normal((batch, *shape)).astype(scalar)
    if api in ("r2c", "d2z"):
        return real, np.fft.rfftn(real.astype(np.float64), axes=axes)
    if api in ("c2r", "z2d"):
        spectrum = np.fft.rfftn(real.astype(np.float64), axes=axes).astype(complex_type)
        return spectrum, np.fft.irfftn(spectrum.astype(np.complex128), s=shape, axes=axes) * n

    values = (real + 1j * rng.standard_normal((batch, *shape))).astype(complex_type)
    if signal == "impulse":
        values.fill(0)
        values[:, 13] = (1 + 1j) * (np.arange(batch) + 1)
    elif signal == "tone":
        values[:] = np.exp(2j * np.pi * 17 * np.arange(n) / n)
    values64 = values.astype(np.complex128)
    oracle = (np.fft.fftn(values64, axes=axes) if direction == "forward" else
              np.fft.ifftn(values64, axes=axes) * n)
    return values, oracle


class Plan:
    def __init__(self, lib, shape, batch, api, direction, in_dist, out_dist):
        self.lib = lib
        self.handle = ct.c_void_p()
        self.run = getattr(lib, "flagfftExec" + api.upper())
        self.direction = ((-1 if direction == "forward" else 1),) if api in ("c2c", "z2z") else ()
        self.run.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * len(self.direction)
        dims = (ct.c_int * len(shape))(*shape)
        status = lib.flagfftPlanMany(ct.byref(self.handle), len(shape), dims, None, 1, in_dist,
                                     None, 1, out_dist, API_TYPES[api], batch)
        self.check(status, "plan")
        self.description = lib.flagfftGetPlanDescription(self.handle).decode()

    @staticmethod
    def check(result, action):
        if result != 0:
            raise RuntimeError(f"{action} failed with flagfftResult={result}")

    def enqueue(self, stream, source, target):
        self.check(self.lib.flagfftSetStream(self.handle, ct.c_void_p(stream.cuda_stream)), "set stream")
        self.check(self.run(self.handle, ct.c_void_p(source.data_ptr()),
                            ct.c_void_p(target.data_ptr()), *self.direction), "execute")

    def close(self):
        self.check(self.lib.flagfftDestroy(self.handle), "destroy")


def guarded_tensors(values, oracle, inplace):
    import torch

    batch = values.shape[0]
    input_type = torch.from_numpy(values).dtype
    output_type = torch.from_numpy(oracle).dtype
    if values.dtype in (np.float32, np.complex64):
        output_type = torch.complex64 if oracle.dtype.kind == "c" else torch.float32
    mixed = input_type.is_complex != output_type.is_complex
    if inplace and mixed:
        real_type = input_type if not input_type.is_complex else output_type
        n = math.prod(oracle.shape[1:] if input_type.is_complex else values.shape[1:])
        backing = torch.full((batch * (n + 2) + 8,), 173, dtype=real_type, device="cuda")
        body = backing[4:-4].view(batch, n + 2)
        real, complex_view = body, torch.view_as_complex(body.view(batch, -1, 2))
        source, target = (complex_view, real) if input_type.is_complex else (real, complex_view)
        guards = [backing[:4], backing[-4:]]
    else:
        guards = []

        def guarded(dtype, count):
            buf = torch.full((batch * count + 8,), 173, dtype=dtype, device="cuda")
            guards.extend((buf[:4], buf[-4:]))
            return buf[4:-4].view(batch, count)

        source = guarded(input_type, values[0].size)
        target = source if inplace else guarded(output_type, oracle[0].size)
    source[:, :values[0].size].copy_(torch.from_numpy(values.reshape(batch, -1)))
    pad = target[:, oracle[0].size:]
    snapshot = pad.clone()
    return source, target, guards, pad, snapshot


def check_output(buffers, values, oracle):
    import torch

    source, target, guards, pad, snapshot = buffers
    output = target[:, :oracle[0].size].cpu().numpy().reshape(oracle.shape)
    delta = output - oracle
    rel_l2 = float(np.linalg.norm(delta.ravel()) / np.linalg.norm(oracle.ravel()))
    rel_linf = float(np.max(np.abs(delta)) / np.max(np.abs(oracle)))
    limit = 2e-6 if values.dtype in (np.float32, np.complex64) else 2e-12
    sentinels = all(torch.all(buf == 173).item() for buf in guards) and torch.equal(pad, snapshot)
    return dict(rel_l2=rel_l2, rel_linf=rel_linf, limit=limit, sentinels=sentinels,
                passed=rel_l2 < limit and rel_linf < limit and sentinels)


def verify_plan(description, group, direction, batch, n, api):
    kind = {"fourstep": "V2FusedFourStep", "real": "V2PackedRealLeaf",
            "leaf": "V2Leaf"}.get(group, group)
    node = next(line for line in description.split(f"-- {direction.capitalize()} execution --", 1)[-1]
                .splitlines() if line.startswith(kind + "("))
    if group not in ("fourstep", "real"):
        return {"node": node}
    chunk, work, per_chunk, launches = map(int, re.search(
        r"batch_chunk=(\d+), workspace_bytes=(\d+), launches_per_chunk=(\d+), launches=(\d+)", node,
    ).groups())
    assert launches == math.ceil(batch / chunk) * per_chunk, node
    if group == "fourstep":
        assert per_chunk == 2 and "fourstep_row" in node and "fourstep_col" in node, node
        assert work == chunk * n * (16 if api == "z2z" else 8), node
    else:
        assert per_chunk == 1 and work == 0 and "real_boundary=packed_" in node, node
    return dict(node=node, chunk=chunk, workspace_bytes=work, launches=launches)


def verify(lib, case, inplace, *, cross=False, signal="random"):
    import torch

    group, shape, batch, api, direction = case
    fixtures = [inputs(shape, batch, api, direction, seed=seed, signal=signal)
                for seed in ((23, 71) if cross else (23,))]
    buffers = [guarded_tensors(*item, inplace) for item in fixtures]
    a, b = buffers[0][:2]
    plan = Plan(lib, shape, batch, api, direction, a.shape[1], b.shape[1])
    streams = [torch.cuda.Stream() for _ in fixtures]
    try:
        detail = verify_plan(plan.description, group, direction, batch, math.prod(shape), api)
        torch.cuda.synchronize()
        pending_a = None
        if cross:
            # Allocate both stream slots before exercising concurrent execution.
            warm = [guarded_tensors(*item, inplace) for item in fixtures]
            torch.cuda.synchronize()
            for stream, (src, dst, *_) in zip(streams, warm):
                plan.enqueue(stream, src, dst)
                stream.synchronize()
            # Delay A without blocking the host. A's completion must still be
            # pending after the host submits B's FFT on the same plan.
            delay = torch.zeros((2**21,), dtype=torch.float32, device="cuda")
            torch.cuda.synchronize()
            for stream in streams:
                stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(streams[0]):
                for _ in range(256):
                    delay.add_(1)
            done_a = torch.cuda.Event()
            for i, (stream, (src, dst, *_)) in enumerate(zip(streams, buffers)):
                plan.enqueue(stream, src, dst)
                if i == 0:
                    done_a.record(stream)
            pending_a = not done_a.query()
            if group == "fourstep":
                assert batch % detail["chunk"] and detail["launches"] > 2
        else:
            plan.enqueue(streams[0], a, b)
        for stream in streams[::-1]:
            stream.synchronize()
        checks = [check_output(buf, *fixture) for buf, fixture in zip(buffers, fixtures)]
        return dict(group=group, n="x".join(map(str, shape)), batch=batch, api=api,
                    direction=direction, signal=signal, inplace=inplace, **detail,
                    pending_a_after_b_submission=pending_a, streams=checks,
                    passed=all(c["passed"] for c in checks) and (not cross or pending_a))
    finally:
        plan.close()


def verify_strict_rejection(lib):
    def plan_status(n, api):
        handle = ct.c_void_p()
        result = lib.flagfftPlan1d(ct.byref(handle), n, API_TYPES[api], 1)
        if handle:
            lib.flagfftDestroy(handle)
        return result

    miss = plan_status(31, "r2c")
    os.environ["FLAGFFT_V2_OPT_NUM_WARPS"] = "3"
    try:
        failure = plan_status(16384, "c2c")
    finally:
        del os.environ["FLAGFFT_V2_OPT_NUM_WARPS"]
    print(json.dumps(dict(strict_miss=miss, strict_compile_failure=failure)), flush=True)
    return miss == failure == 14


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("phase", choices=("smoke", "formal", "cross", "regression"))
    args = parser.parse_args()
    lib = ct.CDLL(str(args.library.resolve()))
    lib.flagfftGetPlanDescription.argtypes = [ct.c_void_p]
    lib.flagfftGetPlanDescription.restype = ct.c_char_p
    os.environ["FLAGFFT_V2_MODE"] = "slice2"
    os.environ["FLAGFFT_V2_REQUIRE"] = "1"
    cross = args.phase == "cross"
    if cross:
        cases = [
            (("fourstep", (46189,), 5, "z2z", "forward"), "slice2", 2 * 46189 * 16),
            (("V2FourStep", (16384,), 5, "c2c", "inverse"), "fallback", 4 * 16384 * 8),
            (("V2Stockham", (210,), 5, "c2c", "forward"), "fallback", 4 * 210 * 8),
            (("V2Bluestein", (257,), 5, "c2c", "forward"), "fallback", 2 * 1024 * 8),
            (("V2Real1D", (210,), 5, "c2r", "inverse"), "fallback", 2 * 210 * 8),
            (("V2TwoDim", (16, 15), 5, "c2c", "inverse"), "fallback", 4 * 16 * 15 * 8),
            (("V2ThreeDim", (8, 7, 5), 5, "c2c", "forward"), "fallback", 4 * 8 * 7 * 5 * 8),
        ]
        work = [(case, mode, budget, "random", inplace) for case, mode, budget in cases
                for inplace in (False, True)]
    else:
        cases = list(formal_cases())
        if args.phase == "smoke":
            cases = [c for c in cases if (c[0] == "real" or c[1][0] in (16384, 46189)) and c[2] == 1]
            signals = ("impulse", "tone", "random")
        else:
            signals = ("random",)
        if args.phase == "formal":
            cases.extend([("fourstep", (47685,), 5, "z2z", "inverse"),
                          ("real", (30,), 63, "r2c", "forward"),
                          ("real", (64,), 5, "z2d", "inverse")])
        if args.phase == "regression":
            cases = [("leaf", (n,), b, api, d) for n, b, api, d in itertools.product(
                     REAL_LENGTHS, (1, 64), ("c2c", "z2z"), ("forward", "inverse"))]
        work = [(case, "slice2", None, signal, inplace) for case in cases
                for signal in (signals if case[0] == "fourstep" else ("random",))
                for inplace in (False, True)]

    ok = True
    for case, mode, budget, signal, inplace in work:
        os.environ["FLAGFFT_V2_MODE"] = mode
        if budget is not None:
            os.environ["FLAGFFT_V2_WORKSPACE_BYTES"] = str(budget)
        try:
            row = verify(lib, case, inplace, cross=cross, signal=signal)
        except Exception as error:
            group, shape, batch, api, direction = case
            row = dict(group=group, n="x".join(map(str, shape)), batch=batch, api=api,
                       direction=direction, inplace=inplace, signal=signal, error=repr(error),
                       passed=False)
        print(json.dumps(row), flush=True)
        ok &= row["passed"]
    if args.phase == "smoke":
        ok &= verify_strict_rejection(lib)
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
