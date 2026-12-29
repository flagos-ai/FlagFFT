# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Comprehensive host verification suite for the FlagFFT V2 unified Triton generator.

Includes:
  1. Static architecture gates (zero vendor branches across all V2 sources,
     strict Triton AST & dialect hygiene, power-of-two tl.arange enforcement).
  2. Pure-Python Triton-subset numerical simulator that executes the ACTUAL
     emitted @triton.jit kernel sources and verifies exact numerical agreement
     against naive DFT across Slice 1 (wave_dif, dif_register, dit_register,
     mixed-radix) and all universal fallback paths (Stockham, DirectDFT,
     FourStep, Bluestein, Real 1D, 2D, 3D).
  3. Cross-backend capability selection, CLI artifact emission, and legality
     negative tests (including an unseen synthetic future backend).
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from v2_device_fixtures import device_fixture

from flagfft_codegen.v2 import (  # noqa: E402
    HardwareCapabilities,
    OptimizationConfig,
    TransformSpec,
    capabilities_from_device,
    emit_v2_artifact,
    factorize_radices,
    fallback_config,
    generate_kernel,
    select_config,
    validate_config,
)
from flagfft_codegen.v2.config import AxisLayout  # noqa: E402

# ---------------------------------------------------------------------------
# Minimal Pure-Python Triton-Subset Numerical Simulator (no numpy/GPU needed)
# ---------------------------------------------------------------------------


def _prod(shape: tuple[int, ...]) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def _broadcast_shape(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(s1), len(s2))
    a = (1,) * (n - len(s1)) + s1
    b = (1,) * (n - len(s2)) + s2
    res = []
    for x, y in zip(a, b):
        if x == y:
            res.append(x)
        elif x == 1:
            res.append(y)
        elif y == 1:
            res.append(x)
        else:
            raise ValueError(f"cannot broadcast shapes {s1} and {s2}")
    return tuple(res)


def _unflatten(idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coords = [0] * len(shape)
    for i in range(len(shape) - 1, -1, -1):
        coords[i] = idx % shape[i]
        idx //= shape[i]
    return tuple(coords)


def _flatten(coords: tuple[int, ...], shape: tuple[int, ...]) -> int:
    idx = 0
    for c, s in zip(coords, shape):
        idx = idx * s + c
    return idx


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _u32_to_f32(x: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(x) & 0xFFFFFFFF))[0]


class _SimPointer:
    """Simulated flat device buffer with element-width cast support."""

    def __init__(self, buf: list[float], elem_type: str = "f32", offset: int = 0) -> None:
        self.buf = buf
        self.elem_type = elem_type  # "f32", "f64", "u64"
        self.offset = offset

    def to(self, dtype: str) -> int:
        assert dtype == "u64" and self.offset == 0
        return id(self.buf)

    def cast_u64(self) -> "_SimPointer":
        assert self.elem_type == "f32" and self.offset == 0
        return _SimPointer(self.buf, "u64", 0)

    def __add__(self, other: Any) -> "_SimPtrTensor":
        t = _to_tensor(other)
        return _SimPtrTensor(self, t)


class _SimPtrTensor:
    def __init__(self, base: _SimPointer, offsets: "_SimTensor") -> None:
        self.base = base
        self.offsets = offsets

    def to(self, dtype: str) -> int:
        assert dtype == "u64" and self.offsets.shape == ()
        return self.base.to(dtype) + self.offsets.data[0]

    def __add__(self, other: Any) -> "_SimPtrTensor":
        return _SimPtrTensor(self.base, self.offsets + other)


class _SimTensor:
    """N-dimensional tensor supporting the exact Triton ops emitted by V2."""

    def __init__(self, data: list[Any], shape: tuple[int, ...], dtype: str = "f32") -> None:
        assert len(data) == _prod(shape), f"data len {len(data)} != shape {shape}"
        self.data = data
        self.shape = shape
        self.dtype = dtype

    def to(self, dtype: str, bitcast: bool = False) -> "_SimTensor":
        if bitcast:
            assert dtype == "i32"
            return _SimTensor([struct.unpack("<i", struct.pack("<f", x))[0] for x in self.data], self.shape, dtype)
        if dtype in ("i64", "i32", "u32", "u64"):
            return _SimTensor([int(v) for v in self.data], self.shape, dtype)
        if dtype == "f32":
            return _SimTensor([float(v) for v in self.data], self.shape, "f32")
        if dtype == "f64":
            return _SimTensor([float(v) for v in self.data], self.shape, "f64")
        return _SimTensor(list(self.data), self.shape, dtype)

    def __getitem__(self, key: Any) -> "_SimTensor":
        if not isinstance(key, tuple):
            key = (key,)
        new_shape: list[int] = []
        src_i = 0
        for item in key:
            if item is None:
                new_shape.append(1)
            elif isinstance(item, slice) and item == slice(None):
                new_shape.append(self.shape[src_i])
                src_i += 1
            else:
                raise NotImplementedError(f"unsupported slice key: {key}")
        while src_i < len(self.shape):
            new_shape.append(self.shape[src_i])
            src_i += 1
        return _SimTensor(list(self.data), tuple(new_shape), self.dtype)

    def _binop(self, other: Any, fn: Any, out_dtype: str | None = None) -> "_SimTensor":
        o = _to_tensor(other)
        shape = _broadcast_shape(self.shape, o.shape)
        sa = (1,) * (len(shape) - len(self.shape)) + self.shape
        sb = (1,) * (len(shape) - len(o.shape)) + o.shape
        out = []
        for flat in range(_prod(shape)):
            coords = _unflatten(flat, shape)
            ca = tuple(0 if d == 1 else c for c, d in zip(coords, sa))
            cb = tuple(0 if d == 1 else c for c, d in zip(coords, sb))
            va = self.data[_flatten(ca, sa)]
            vb = o.data[_flatten(cb, sb)]
            out.append(fn(va, vb))
        dt = out_dtype or (
            "f64" if "f64" in (self.dtype, o.dtype) else ("f32" if "f32" in (self.dtype, o.dtype) else self.dtype)
        )
        return _SimTensor(out, shape, dt)

    def __add__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> "_SimTensor":
        return _to_tensor(other)._binop(self, lambda a, b: a + b)

    def __sub__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "_SimTensor":
        return _to_tensor(other)._binop(self, lambda a, b: a - b)

    def __mul__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> "_SimTensor":
        return _to_tensor(other)._binop(self, lambda a, b: a * b)

    def __floordiv__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: int(a) // int(b), "i64")

    def __mod__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: int(a) % int(b), "i64")

    def __neg__(self) -> "_SimTensor":
        return _SimTensor([-v for v in self.data], self.shape, self.dtype)

    def __and__(self, other: Any) -> "_SimTensor":
        return self._binop(
            other,
            lambda a, b: (bool(a) and bool(b)) if isinstance(a, bool) else (int(a) & int(b)),
            "bool" if self.dtype == "bool" else "i64",
        )

    def __rand__(self, other: Any) -> "_SimTensor":
        return _to_tensor(other).__and__(self)

    def __or__(self, other: Any) -> "_SimTensor":
        return self._binop(
            other,
            lambda a, b: (bool(a) or bool(b)) if isinstance(a, bool) else (int(a) | int(b)),
            "bool" if self.dtype == "bool" else "i64",
        )

    def __ror__(self, other: Any) -> "_SimTensor":
        return _to_tensor(other).__or__(self)

    def __xor__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: int(a) ^ int(b), "i64")

    def __rshift__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: int(a) >> int(b), "u64")

    def __lshift__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: int(a) << int(b), "u64")

    def __lt__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: a < b, "bool")

    def __le__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: a <= b, "bool")

    def __gt__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: a > b, "bool")

    def __ge__(self, other: Any) -> "_SimTensor":
        return self._binop(other, lambda a, b: a >= b, "bool")

    def __eq__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: a == b, "bool")

    def __ne__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: a != b, "bool")

    def __bool__(self) -> bool:
        assert len(self.data) == 1
        return bool(self.data[0])


def _to_tensor(v: Any) -> _SimTensor:
    if isinstance(v, _SimTensor):
        return v
    if isinstance(v, bool):
        return _SimTensor([v], (), "bool")
    if isinstance(v, int):
        return _SimTensor([v], (), "i64")
    return _SimTensor([float(v)], (), "f64")


class _SimScalar(int):
    def __floordiv__(self, divisor):
        # AxisLayout widens the volume index after the integer quotient.
        if isinstance(divisor, int):
            return _SimScalar(int(self) // divisor)
        return NotImplemented

    def to(self, dtype: str) -> "_SimScalar":
        return _SimScalar(int(self))


def _make_fake_triton(pid_ref: list[tuple[int, int, int]]) -> dict[str, Any]:
    triton_mod = types.ModuleType("triton")
    tl_mod = types.ModuleType("triton.language")
    extra_mod = types.ModuleType("triton.language.extra")
    ld_mod = types.ModuleType("triton.language.extra.libdevice")
    experimental = types.ModuleType("triton.experimental")
    tle_package = types.ModuleType("triton.experimental.tle")
    tle = types.ModuleType("triton.experimental.tle.language")

    triton_mod.jit = lambda fn: fn

    tl_mod.int64 = "i64"
    tl_mod.int32 = "i32"
    tl_mod.uint32 = "u32"
    tl_mod.uint64 = "u64"
    tl_mod.float32 = "f32"
    tl_mod.float64 = "f64"
    tl_mod.pointer_type = lambda dt: ("ptr", dt)

    tl_mod.static_range = range
    tl_mod.max_contiguous = lambda value, _: value
    tl_mod.multiple_of = lambda value, _: value
    tl_mod.program_id = lambda axis: _SimScalar(pid_ref[0][axis])
    tl_mod.arange = lambda start, end: _SimTensor(list(range(start, end)), (end - start,), "i64")
    def _full(shape, value, dtype):
        if dtype == "f32":
            value = _u32_to_f32(_f32_to_u32(value))
        return _SimTensor([value] * _prod(shape), tuple(shape), dtype)

    tl_mod.full = _full
    tl_mod.zeros = lambda shape, dtype="f32": _full(shape, 0.0, dtype)
    tl_mod.zeros_like = lambda value: _full(value.shape, 0.0, value.dtype)

    def _broadcast_to(x: Any, shape: tuple[int, ...]) -> _SimTensor:
        t = _to_tensor(x)
        sa = (1,) * (len(shape) - len(t.shape)) + t.shape
        out = []
        for flat in range(_prod(shape)):
            coords = _unflatten(flat, shape)
            ca = tuple(0 if d == 1 else c for c, d in zip(coords, sa))
            out.append(t.data[_flatten(ca, sa)])
        return _SimTensor(out, tuple(shape), t.dtype)

    def _reshape(x: Any, shape: tuple[int, ...]) -> _SimTensor:
        t = _to_tensor(x)
        return _SimTensor(list(t.data), tuple(shape), t.dtype)

    def _expand_dims(x: Any, axis: int) -> _SimTensor:
        t = _to_tensor(x)
        axis %= len(t.shape) + 1
        return _reshape(t, t.shape[:axis] + (1,) + t.shape[axis:])

    def _permute(x: Any, order: tuple[int, ...]) -> _SimTensor:
        t = _to_tensor(x)
        new_shape = tuple(t.shape[i] for i in order)
        out = [0] * len(t.data)
        for flat in range(len(t.data)):
            coords = _unflatten(flat, t.shape)
            nc = tuple(coords[i] for i in order)
            out[_flatten(nc, new_shape)] = t.data[flat]
        return _SimTensor(out, new_shape, t.dtype)

    def _trans(x: Any) -> _SimTensor:
        t = _to_tensor(x)
        assert len(t.shape) == 2
        return _permute(t, (1, 0))

    def _split(x: Any) -> tuple[_SimTensor, _SimTensor]:
        t = _to_tensor(x)
        assert t.shape[-1] == 2
        out_shape = t.shape[:-1]
        a, b = [], []
        for i in range(0, len(t.data), 2):
            a.append(t.data[i])
            b.append(t.data[i + 1])
        return _SimTensor(a, out_shape, t.dtype), _SimTensor(b, out_shape, t.dtype)

    def _join(a: Any, b: Any) -> _SimTensor:
        ta, tb = _to_tensor(a), _to_tensor(b)
        shape = _broadcast_shape(ta.shape, tb.shape)
        ta = _broadcast_to(ta, shape)
        tb = _broadcast_to(tb, shape)
        out = []
        for va, vb in zip(ta.data, tb.data):
            out.append(va)
            out.append(vb)
        return _SimTensor(out, shape + (2,), ta.dtype)

    def _gather(src: Any, index: Any, axis: int = 0) -> _SimTensor:
        ts, ti = _to_tensor(src), _to_tensor(index)
        assert len(ts.shape) == len(ti.shape)
        assert all(left == right for i, (left, right) in enumerate(zip(ts.shape, ti.shape)) if i != axis)
        out = []
        for flat in range(len(ti.data)):
            coords = list(_unflatten(flat, ti.shape))
            coords[axis] = int(ti.data[flat])
            out.append(ts.data[_flatten(tuple(coords), ts.shape)])
        return _SimTensor(out, ti.shape, ts.dtype)

    def _where(cond: Any, a: Any, b: Any) -> _SimTensor:
        tc, ta, tb = _to_tensor(cond), _to_tensor(a), _to_tensor(b)
        shape = _broadcast_shape(_broadcast_shape(tc.shape, ta.shape), tb.shape)
        tc, ta, tb = _broadcast_to(tc, shape), _broadcast_to(ta, shape), _broadcast_to(tb, shape)
        out = [va if bool(c) else vb for c, va, vb in zip(tc.data, ta.data, tb.data)]
        return _SimTensor(out, shape, ta.dtype)

    def _cast(val: Any, dtype: Any, bitcast: bool = False) -> Any:
        if isinstance(dtype, tuple) and dtype[0] == "ptr" and dtype[1] == "u64":
            assert isinstance(val, _SimPointer)
            return val.cast_u64()
        t = _to_tensor(val)
        if bitcast:
            if dtype == "u32":
                return _SimTensor([_f32_to_u32(v) for v in t.data], t.shape, "u32")
            if dtype == "f32":
                return _SimTensor([_u32_to_f32(v) for v in t.data], t.shape, "f32")
        if dtype == "u32":
            return _SimTensor([int(v) & 0xFFFFFFFF for v in t.data], t.shape, "u32")
        if dtype == "u64":
            return _SimTensor([int(v) & 0xFFFFFFFFFFFFFFFF for v in t.data], t.shape, "u64")
        return t.to(dtype)

    def _load(ptr_t: Any, mask: Any = None, other: Any = 0.0) -> _SimTensor:
        if isinstance(ptr_t, _SimPointer):
            ptr_t = _SimPtrTensor(ptr_t, _SimTensor([0], (), "i64"))
        base = ptr_t.base
        offs = ptr_t.offsets
        if mask is not None:
            tm = _to_tensor(mask)
            shape = _broadcast_shape(offs.shape, tm.shape)
            offs = _broadcast_to(offs, shape)
            tm = _broadcast_to(tm, shape)
            masks = [bool(x) for x in tm.data]
        else:
            shape = offs.shape
            masks = [True] * len(offs.data)
        out = []
        for o, m in zip(offs.data, masks):
            if not m:
                out.append(0 if base.elem_type == "u64" else float(other))
            elif base.elem_type == "u64":
                lo = _f32_to_u32(base.buf[int(o) * 2])
                hi = _f32_to_u32(base.buf[int(o) * 2 + 1])
                out.append(lo | (hi << 32))
            else:
                out.append(base.buf[int(o)])
        return _SimTensor(out, shape, base.elem_type)

    def _store(ptr_t: Any, val: Any, mask: Any = None) -> None:
        base = ptr_t.base
        offs = ptr_t.offsets
        tv = _to_tensor(val)
        shape = offs.shape
        assert _broadcast_shape(shape, tv.shape) == shape
        if mask is not None:
            tm = _to_tensor(mask)
            assert _broadcast_shape(shape, tm.shape) == shape
            tm = _broadcast_to(tm, shape)
            masks = [bool(x) for x in tm.data]
        else:
            masks = [True] * _prod(shape)
        tv = _broadcast_to(tv, shape)
        for o, v, m in zip(offs.data, tv.data, masks):
            if not m:
                continue
            if base.elem_type == "u64":
                u = int(v)
                base.buf[int(o) * 2] = _u32_to_f32(u & 0xFFFFFFFF)
                base.buf[int(o) * 2 + 1] = _u32_to_f32((u >> 32) & 0xFFFFFFFF)
            else:
                base.buf[int(o)] = float(v)

    def _cos(x: Any) -> _SimTensor:
        t = _to_tensor(x)
        return _SimTensor([math.cos(float(v)) for v in t.data], t.shape, t.dtype)

    def _sin(x: Any) -> _SimTensor:
        t = _to_tensor(x)
        return _SimTensor([math.sin(float(v)) for v in t.data], t.shape, t.dtype)

    def _sum(x: Any, axis: int) -> _SimTensor:
        t = _to_tensor(x)
        order = tuple(i for i in range(len(t.shape)) if i != axis) + (axis,)
        rows = _permute(t, order)
        width = rows.shape[-1]
        return _SimTensor(
            [sum(rows.data[i:i + width]) for i in range(0, len(rows.data), width)],
            rows.shape[:-1], t.dtype,
        )

    tl_mod.sum = _sum
    tl_mod.broadcast_to = _broadcast_to
    tl_mod.reshape = _reshape
    tl_mod.expand_dims = _expand_dims
    tl_mod.permute = _permute
    tl_mod.trans = _trans
    tl_mod.split = _split
    tl_mod.join = _join
    tl_mod.gather = _gather
    tl_mod.minimum = lambda a, b: (
        _to_tensor(a)._binop(b, min) if isinstance(a, _SimTensor) or isinstance(b, _SimTensor) else min(a, b)
    )
    tl_mod.where = _where
    tl_mod.cast = _cast
    tl_mod.load = _load
    tl_mod.store = _store
    tl_mod.cos = _cos
    tl_mod.sin = _sin

    ld_mod.fast_cosf = _cos
    ld_mod.fast_sinf = _sin
    extra_mod.libdevice = ld_mod
    tl_mod.extra = extra_mod
    triton_mod.language = tl_mod
    triton_mod.experimental = experimental
    experimental.tle = tle_package
    tle_package.language = tle
    scope = object()

    def alloc(shape, *, dtype, layout, scope, nv_mma_shared_layout):
        assert layout is None and scope is tle.gpu.smem and not nv_mma_shared_layout
        # Unwritten entries propagate NaNs if a stage reads an invalid index.
        # A u64 pointer indexes pairs in the simulator's FP32 storage.
        words = 2 if dtype == "u64" else 1
        return _SimPointer([math.nan] * (_prod(shape) * words), dtype)

    def local_ptr(buf, indices):
        index, = indices
        return buf + index

    def slice_indices(shape, offsets, sizes, strides):
        for point in itertools.product(*(range(s) for s in sizes)):
            position = tuple(o + i * d for o, i, d in zip(offsets, point, strides))
            assert len(position) == len(shape) and all(0 <= i < n for i, n in zip(position, shape))
            yield _flatten(position, shape)

    def extract_slice(src, offsets, sizes, strides):
        indices = slice_indices(src.shape, offsets, sizes, strides)
        return _SimTensor([src.data[i] for i in indices], tuple(sizes), src.dtype)

    def insert_slice(dst, src, offsets, sizes, strides):
        assert src.shape == tuple(sizes)
        result = list(dst.data)
        for index, value in zip(slice_indices(dst.shape, offsets, sizes, strides), src.data):
            result[index] = value
        return _SimTensor(result, dst.shape, dst.dtype)

    tle.dsa = types.SimpleNamespace(extract_slice=extract_slice, insert_slice=insert_slice)
    tle.gpu = types.SimpleNamespace(smem=scope, alloc=alloc, local_ptr=local_ptr)
    tl_mod.debug_barrier = lambda: None  # The simulator executes all lanes per instruction.
    return {
        module.__name__: module
        for module in (triton_mod, tl_mod, extra_mod, ld_mod, experimental, tle_package, tle)
    }


def _run_simulated_kernel(
    source: str,
    kernel_name: str,
    grid: tuple[int, int, int],
    *args: Any,
) -> None:
    """Compile and execute an emitted V2 @triton.jit module on the CPU simulator."""
    pid_ref = [(0, 0, 0)]
    saved = {}
    injected = _make_fake_triton(pid_ref)
    injected["triton.language"].num_programs = lambda axis: _SimScalar(grid[axis])
    for k, v in injected.items():
        saved[k] = sys.modules.get(k)
        sys.modules[k] = v
    try:
        ns: dict[str, Any] = {}
        exec(compile(source, f"<v2:{kernel_name}>", "exec"), ns)
        fn = ns[kernel_name]
        wrapped_args = [_SimScalar(a) if isinstance(a, int) else a for a in args]
        gx, gy, gz = grid
        for pz in range(gz):
            for py in range(gy):
                for px in range(gx):
                    pid_ref[0] = (px, py, pz)
                    fn(*wrapped_args)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _naive_dft_1d(vals: list[complex], direction: str) -> list[complex]:
    n = len(vals)
    sign = 1.0 if direction == "inverse" else -1.0
    angles = [sign * 2.0 * math.pi * j / n for j in range(n)]
    roots = [complex(math.cos(angle), math.sin(angle)) for angle in angles]
    out = []
    for k in range(n):
        acc = sum(x * roots[(j * k) % n] for j, x in enumerate(vals))
        out.append(acc)
    return out


def _random_complex_batch(batch: int, n: int, seed: int = 42) -> list[list[complex]]:
    rng = random.Random(seed)
    return [
        [complex(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)) for _ in range(n)]
        for _ in range(batch)
    ]


def _pack_complex_flat(rows: list[list[complex]], dist: int) -> list[float]:
    buf = [0.0] * (len(rows) * dist * 2)
    for b, row in enumerate(rows):
        for i, z in enumerate(row):
            buf[(b * dist + i) * 2] = z.real
            buf[(b * dist + i) * 2 + 1] = z.imag
    return buf


def _unpack_complex_flat(buf: list[float], batch: int, n: int, dist: int) -> list[list[complex]]:
    return [
        [complex(buf[(b * dist + i) * 2], buf[(b * dist + i) * 2 + 1]) for i in range(n)]
        for b in range(batch)
    ]


def _max_rel_error(actual: list[list[complex]], expected: list[list[complex]]) -> float:
    num = 0.0
    den = 0.0
    for row_a, row_e in zip(actual, expected):
        for a, e in zip(row_a, row_e):
            num = max(abs(a - e), num) if math.isfinite(abs(a)) else math.inf
            den = max(den, abs(e))
    return num / max(den, 1e-12)


def _build_roots_flat(n: int, direction: str) -> list[float]:
    sign = 1.0 if direction == "inverse" else -1.0
    buf = []
    for k in range(n):
        ang = sign * 2.0 * math.pi * k / n
        buf.append(math.cos(ang))
        buf.append(math.sin(ang))
    return buf


# ---------------------------------------------------------------------------
# Gate 1 & Gate 2: Architecture Hygiene & Triton Dialect Static Checks
# ---------------------------------------------------------------------------


class TestV2ArchitectureGates(unittest.TestCase):
    """Enforce Red Line #3 (zero vendor branches) and Triton dialect hygiene."""

    FORBIDDEN_VENDOR_LITERALS = {"cuda", "maca", "ix", "hcu", "musa", "npu", "ppu", "ascend", "metax", "hygon", "corex", "iluvatar"}

    def test_zero_vendor_branches_in_generator_and_config(self) -> None:
        v2_dir = REPO_ROOT / "python" / "flagfft_codegen" / "v2"
        cpp_dir = REPO_ROOT / "src" / "v2"
        vendors = "|".join(sorted(self.FORBIDDEN_VENDOR_LITERALS))
        for source_file in sorted((*v2_dir.glob("*.py"), *cpp_dir.glob("*.cpp"), *cpp_dir.glob("*.hpp"))):
            self.assertNotRegex(source_file.read_text(), rf"(?i)\b(?:{vendors})\b|\bal\s*\.",
                                str(source_file))
        for py_file in sorted(v2_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    lowered = node.value.lower()
                    self.assertNotIn(
                        lowered,
                        self.FORBIDDEN_VENDOR_LITERALS,
                        f"forbidden vendor literal {node.value!r} in {py_file.name}:{node.lineno}",
                    )
        for cpp_file in sorted((REPO_ROOT / "src" / "v2").glob("*")):
            if cpp_file.suffix in (".cpp", ".hpp"):
                self.assertNotRegex(
                    cpp_file.read_text(),
                    r"(?m)^\s*#\s*(?:if|elif)[^\n]*\b(?:FLAGFFT_)?BACKEND_[A-Z0-9_]+\b",
                )

    def _assert_triton_source_hygiene(self, source: str, cfg: OptimizationConfig) -> None:
        tree = ast.parse(source)
        self.assertNotIn("inline_asm", source)
        uses_tle = cfg.exchange == "tle_smem"
        self.assertEqual("import triton.experimental.tle.language as tle" in source, uses_tle)
        if not uses_tle:
            self.assertNotIn("tle.", source)
        if "fast_trig" not in (cfg.twiddle_mode, cfg.fourstep_twiddle):
            self.assertNotIn("libdevice", source)
            self.assertNotIn("ld.", source)
        else:
            self.assertIn("libdevice", source)
        # Every tl.arange(0, K) must have power-of-two K
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "arange"
                and len(node.args) == 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, int)
            ):
                k = node.args[1].value
                self.assertTrue(
                    k > 0 and (k & (k - 1)) == 0,
                    f"non-power-of-two tl.arange(0, {k}) emitted",
                )

    def test_all_seven_backends_and_future_backend_select_legal_configs(self) -> None:
        devices = [
            device_fixture("cuda", "80"),
            device_fixture("ix", "71"),
            device_fixture("hcu", "936"),
            device_fixture("maca", "102"),
            device_fixture("musa", "31"),
            device_fixture("ppu", "1"),
            device_fixture("npu", "910b"),
            # Brand-new unseen backend: inherits full wave_dif + packed_u64 with ZERO code changes!
            {
                "backend": "future_gpu_x",
                "device_arch": "100",
                "warp_size": 64,
                "max_threads_per_block": 2048,
                "max_dynamic_shared_memory": 131072,
                "multiprocessor_count": 128,
                "supports_wave_gather": True,
                "supports_packed_u64_io": True,
                "supports_fast_trig": False,
            },
        ]
        for dev in devices:
            caps = capabilities_from_device(dev)
            for length in (16, 64, 256, 1024, 2048, 24, 60):
                spec = TransformSpec(kind="leaf_c2c", length=length, direction="forward", dtype="complex64", batch_hint=64)
                cfg = select_config(caps, spec, mode="auto")
                art = generate_kernel(spec, cfg, caps)
                self._assert_triton_source_hygiene(art.source, cfg)
                # Verify unseen future_gpu_x automatically activates wave_dif on 256 and dif_register on 2048
                if dev["backend"] == "future_gpu_x" and length == 256:
                    self.assertEqual(cfg.algorithm, "wave_dif")
                    self.assertEqual(cfg.io_mode, "packed_u64")
                if dev["backend"] == "future_gpu_x" and length == 2048:
                    self.assertEqual(cfg.algorithm, "dif_register")
                    self.assertEqual(cfg.io_mode, "packed_u64")

    def test_dense_mixed_leaf_finishes_with_widest_digit_and_reserves_two_tiles(self) -> None:
        caps = capabilities_from_device({
            "warp_size": 64, "max_threads_per_block": 1024,
            "max_dynamic_shared_memory": 131072, "register_file_bytes_per_thread": 256,
            "multiprocessor_count": 16, "supports_fast_trig": True,
            "supports_tle_smem": True, "supports_packed_u64_io": True,
        })
        for boundary, direction in (("none", "forward"), ("c2r_direct", "inverse")):
            with self.subTest(boundary=boundary):
                spec = TransformSpec(kind="leaf_c2c", length=210, direction=direction,
                                     dtype="complex64", batch_hint=64, real_boundary=boundary)
                cfg = select_config(caps, spec)
                self.assertEqual((cfg.leaf_pack, cfg.num_warps), (16, 16))
                self.assertEqual(cfg.stage_radices, (5, 6, 7))
                limited = dataclasses.replace(caps, max_shared_memory_bytes=caps.max_shared_memory_bytes // 2)
                self.assertEqual(select_config(limited, spec).leaf_pack, 8)
                self._assert_triton_source_hygiene(generate_kernel(spec, cfg, caps).source, cfg)

    def test_fallback_ignores_tuning_overrides_and_unknown_fp64_is_opt_in(self) -> None:
        caps = capabilities_from_device({"backend": "future_gpu"})
        spec = TransformSpec(kind="leaf_c2c", length=32, dtype="complex128")
        with self.assertRaises(ValueError):
            select_config(caps, spec, mode="fallback")

        caps = capabilities_from_device({"backend": "future_gpu", "supports_fp64": True})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"FLAGFFT_V2_OPT_NUM_WARPS": "not-an-integer"}
        ):
            meta = emit_v2_artifact(
                spec=spec, caps=caps, out_dir=tmp, mode="fallback",
                overrides={"algorithm": "dif_register"},
            )
        self.assertEqual(meta["config"]["algorithm"], "direct")
        self.assertEqual(meta["config"]["io_mode"], "scalar")

    def test_compiler_config_is_part_of_artifact_directory_key(self) -> None:
        caps = HardwareCapabilities()
        spec = TransformSpec(kind="leaf_c2c", length=64)
        with tempfile.TemporaryDirectory() as tmp:
            first = emit_v2_artifact(
                spec=spec, caps=caps, out_dir=tmp, overrides={"num_stages": 1}
            )
            second = emit_v2_artifact(
                spec=spec, caps=caps, out_dir=tmp, overrides={"num_stages": 2}
            )
            self.assertEqual(first["source_digest"], second["source_digest"])
            self.assertNotEqual(Path(first["module_path"]).parent, Path(second["module_path"]).parent)
            stored = json.loads(Path(first["module_path"]).with_suffix(".json").read_text())
            self.assertEqual(stored["num_stages"], 1)

    def test_cli_uses_the_standalone_compilation_capability(self) -> None:
        from flagfft_codegen.v2 import cli

        with tempfile.TemporaryDirectory() as tmp:
            for device, explicit, expected in (
                ({"backend": "maca"}, "", None),
                ({"standalone_compile_backend": "COMPILER"}, "", "/bundled/compiler.py"),
                ({"standalone_compile_backend": "COMPILER"}, "/chosen/compiler.py", "/chosen/compiler.py"),
            ):
                with self.subTest(device=device, explicit=explicit), patch.object(
                    cli, "_bundled_compile_script", return_value="/bundled/compiler.py"
                ) as bundled, patch.object(cli, "emit_v2_artifact", return_value={}) as emit:
                    cli.main([
                        "--spec-json", json.dumps({"kind": "leaf_c2c", "length": 16}),
                        "--device-json", json.dumps(device),
                        "--out-dir", tmp,
                        "--compile-script", explicit,
                    ])
                    self.assertEqual(emit.call_args.kwargs["compile_script"], expected)
                    self.assertEqual(bundled.called, expected == "/bundled/compiler.py")

    def test_complex128_phase_cast_precedes_float_multiplication(self) -> None:
        caps = HardwareCapabilities()
        for direction in ("forward", "inverse"):
            leaf = TransformSpec(kind="leaf_c2c", length=128, dtype="complex128", direction=direction)
            for algorithm, exchange in (
                ("wave_dif", "wave_gather"),
                ("dif_register", "register_permute"),
                ("dit_register", "register_permute"),
            ):
                for mode in ("compute", "recurrence"):
                    cfg = OptimizationConfig(algorithm=algorithm, exchange=exchange, twiddle_mode=mode)
                    self._check_phase_products(generate_kernel(leaf, cfg, caps))

            for kind, extras in (
                ("stockham_stage", {"stage_radix": 4, "stage_span": 8}),
                ("direct_dft", {}),
                ("four_step_twiddle_transpose", {"n1": 8, "n2": 4, "apply_twiddle": True}),
                ("bluestein_prepare", {"conv_length": 64}),
                ("bluestein_finish", {"conv_length": 64}),
            ):
                spec = TransformSpec(kind=kind, length=32, dtype="complex128", direction=direction, **extras)
                artifact = generate_kernel(spec, fallback_config(caps, spec), caps)
                self._check_phase_products(artifact)

    def _check_phase_products(self, artifact) -> None:
        def is_float_literal(node: ast.AST) -> bool:
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                node = node.operand
            return isinstance(node, ast.Constant) and isinstance(node.value, float)

        kernel = ast.parse(artifact.source).body[-1]
        aliases = {
            node.targets[0].id: node.value
            for node in ast.walk(kernel)
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("angle", "_angle")
        }
        count = 0
        for call in ast.walk(kernel):
            if not isinstance(call, ast.Call) or ast.unparse(call.func) not in ("tl.cos", "tl.sin"):
                continue
            angle = call.args[0]
            if isinstance(angle, ast.Name):
                angle = aliases[angle.id]
            for node in ast.walk(angle):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                    a, b = node.left, node.right
                    index = b if is_float_literal(a) else a if is_float_literal(b) else None
                    if index is not None:
                        count += 1
                        self.assertIsInstance(index, ast.Call, ast.unparse(node))
                        self.assertIsInstance(index.func, ast.Attribute, ast.unparse(node))
                        self.assertEqual(index.func.attr, "to", ast.unparse(node))
                        self.assertEqual(ast.unparse(index.args[0]), "tl.float64", ast.unparse(node))
        self.assertGreater(count, 0, artifact.kernel_name)

    def test_auto_selection_bounds_and_batch_pack(self) -> None:
        for warp in (32, 64):
            caps = HardwareCapabilities(warp_size=warp, multiprocessor_count=100)
            wave = TransformSpec(kind="leaf_c2c", length=4 * warp, dtype="complex128")
            cfg = select_config(caps, wave)
            self.assertEqual((cfg.algorithm, cfg.twiddle_mode), ("wave_dif", "table"))
            art = generate_kernel(wave, cfg, caps)
            self.assertNotIn("tl.sin(", art.source)
            self.assertNotIn("tl.cos(", art.source)

            wide_wave = TransformSpec(kind="leaf_c2c", length=8 * warp)
            self.assertEqual(select_config(caps, wide_wave).algorithm, "dif_register")
            self.assertEqual(select_config(
                caps, wide_wave, overrides={"algorithm": "wave_dif", "exchange": "wave_gather"}
            ).algorithm, "wave_dif")
            self.assertGreater(select_config(
                caps, TransformSpec(kind="leaf_c2c", length=16, batch_hint=64)
            ).batch_pack, 1)
            self.assertEqual(select_config(
                caps, TransformSpec(kind="leaf_c2c", length=4096)
            ).algorithm, "dif_register")
            self.assertEqual(select_config(
                caps, TransformSpec(kind="leaf_c2c", length=720)
            ).algorithm, "ct2d_register")

    def test_ct2d_complex128_compute_phase_is_f64(self) -> None:
        caps = HardwareCapabilities()
        spec = TransformSpec(kind="leaf_c2c", length=210, dtype="complex128")
        cfg = select_config(caps, spec, overrides={"twiddle_mode": "compute", "use_pfa": False})
        self._check_phase_products(generate_kernel(spec, cfg, caps))

    def test_direct_wide_wave_dif_uses_the_register_budget(self) -> None:
        caps = HardwareCapabilities(
            warp_size=64, supports_wave_gather=False, register_file_bytes_per_thread=256,
        )
        spec = TransformSpec("leaf_c2c", 16 * caps.warp_size)
        selected = select_config(caps, spec)
        self.assertEqual((selected.algorithm, selected.batch_pack, selected.num_warps,
                          selected.twiddle_mode), ("dif_register", 1, 1, "table_recurrence"))
        neighbors = (
            (dataclasses.replace(spec, length=2 * spec.length), caps),
            (dataclasses.replace(spec, batch_hint=64), caps),
            (dataclasses.replace(spec, io_layout="fourstep_row", n1=spec.length, n2=64), caps),
            (spec, dataclasses.replace(caps, register_file_bytes_per_thread=128)),
        )
        for neighbor, device in neighbors:
            with self.subTest(spec=neighbor, caps=device):
                self.assertGreaterEqual(select_config(device, neighbor).num_warps, 2)

    def test_small_scalar_complex_leaf_can_coalesce_across_a_wide_wave(self) -> None:
        spec = TransformSpec("leaf_c2c", 16, dtype="complex128")
        caps = HardwareCapabilities(warp_size=64, register_file_bytes_per_thread=256)
        self.assertEqual(select_config(caps, spec).algorithm, "dif_register")
        self.assertEqual(select_config(dataclasses.replace(caps, warp_size=32), spec).algorithm,
                         "thread_local")
        self.assertEqual(select_config(caps, dataclasses.replace(spec, dtype="complex64")).algorithm,
                         "thread_local")

    def test_cooperative_exchange_respects_capability_and_budget(self) -> None:
        caps = HardwareCapabilities(supports_tle_smem=True)
        spec = TransformSpec(kind="leaf_c2c", length=210, dtype="complex128")
        cfg = select_config(caps, spec, overrides={"twiddle_mode": "compute"})
        self.assertEqual((cfg.algorithm, cfg.exchange), ("coop_smem", "tle_smem"))
        artifact = generate_kernel(spec, cfg, caps)
        self._assert_triton_source_hygiene(artifact.source, cfg)
        self._check_phase_products(artifact)
        self.assertNotIn("tl.gather(", artifact.source)
        self.assertNotIn("tl.join(", artifact.source)
        self.assertEqual(select_config(HardwareCapabilities(), spec).algorithm, "ct2d_register")
        small_smem = HardwareCapabilities(supports_tle_smem=True, max_shared_memory_bytes=1024)
        self.assertEqual(select_config(small_smem, spec).algorithm, "ct2d_register")
        with self.assertRaisesRegex(ValueError, "shared-memory budget"):
            generate_kernel(spec, cfg, small_smem)
        fallback = select_config(caps, spec, mode="fallback")
        self._assert_triton_source_hygiene(generate_kernel(spec, fallback, caps).source, fallback)

    def test_large_tile_cooperation_uses_register_budget_and_grid_size(self) -> None:
        tight = HardwareCapabilities(
            warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
            register_file_bytes_per_thread=112, multiprocessor_count=60,
        )
        roomy = HardwareCapabilities(supports_tle_smem=True, register_file_bytes_per_thread=256)
        small_grid = TransformSpec("leaf_c2c", 2048, dtype="complex128")
        full_grid = TransformSpec("leaf_c2c", 2048, dtype="complex128", batch_hint=64)
        self.assertEqual(select_config(tight, small_grid).algorithm, "coop_smem")
        self.assertEqual(select_config(tight, full_grid).algorithm, "dif_register")
        self.assertEqual(select_config(roomy, small_grid).algorithm, "dif_register")
        short = TransformSpec("leaf_c2c", 16, dtype="complex128")
        short_batched = TransformSpec("leaf_c2c", 16, dtype="complex128", batch_hint=64)
        self.assertEqual(select_config(roomy, short).algorithm, "thread_local")
        self.assertEqual(select_config(roomy, short_batched).algorithm, "dif_register")

    def test_legality_negative_cases_rejected(self) -> None:
        npu_caps = capabilities_from_device(device_fixture("npu", "910b"))
        with self.assertRaises(ValueError):
            select_config(npu_caps, TransformSpec(kind="leaf_c2c", length=64, dtype="complex128"))

        cuda_caps = capabilities_from_device(device_fixture("cuda", "80"))
        # packed_u64 illegal on complex128
        with self.assertRaises(ValueError):
            select_config(
                cuda_caps,
                TransformSpec(kind="leaf_c2c", length=64, dtype="complex128"),
                overrides={"io_mode": "packed_u64"},
            )
        # fast_trig illegal when supports_fast_trig=False
        with self.assertRaises(ValueError):
            select_config(
                HardwareCapabilities(supports_fast_trig=False),
                TransformSpec(kind="leaf_c2c", length=64, dtype="complex64"),
                overrides={"twiddle_mode": "fast_trig"},
            )
        with self.assertRaisesRegex(ValueError, "mixed-radix"):
            select_config(
                cuda_caps,
                TransformSpec(kind="leaf_c2c", length=15),
                overrides={"algorithm": "dit_register", "exchange": "register_permute", "twiddle_mode": "table"},
            )
        # wave_dif illegal when supports_wave_gather=False
        maca_caps = capabilities_from_device(device_fixture("maca", "102"))
        with self.assertRaises(ValueError):
            select_config(
                maca_caps,
                TransformSpec(kind="leaf_c2c", length=256, dtype="complex64"),
                overrides={"algorithm": "wave_dif", "exchange": "wave_gather"},
            )


# ---------------------------------------------------------------------------
# Gate 3: Numerical Verification of Slice 1 (All Orthogonal Switches!)
# ---------------------------------------------------------------------------


class TestV2Slice1Numerical(unittest.TestCase):
    """Numerically execute emitted Slice 1 Triton kernels and check against naive DFT."""

    def _verify_leaf(
        self,
        *,
        caps: HardwareCapabilities,
        spec: TransformSpec,
        cfg: OptimizationConfig,
        batch: int = 5,
        in_dist: int | None = None,
        out_dist: int | None = None,
        in_place: bool = False,
    ) -> None:
        art = generate_kernel(spec, cfg, caps)
        n = spec.length
        idist = in_dist or n
        odist = out_dist or n
        rows = _random_complex_batch(batch, n, seed=100 + n + (1 if spec.direction == "inverse" else 0))
        expected = [_naive_dft_1d(r, spec.direction) for r in rows]

        elem_type = "f64" if spec.dtype == "complex128" else "f32"
        in_buf = _pack_complex_flat(rows, idist)
        out_buf = in_buf if in_place else [0.0] * (batch * odist * 2)
        in_ptr = _SimPointer(in_buf, elem_type)
        out_ptr = in_ptr if in_place else _SimPointer(out_buf, elem_type)

        args: list[Any] = [in_ptr, out_ptr]
        if art.requires_root_table:
            args.append(_SimPointer(_build_roots_flat(n, spec.direction), elem_type))
        args.extend([batch, idist, odist])

        gx = (batch + art.batch_per_block - 1) // art.batch_per_block
        _run_simulated_kernel(art.source, art.kernel_name, (gx, 1, 1), *args)

        actual = _unpack_complex_flat(out_buf, batch, n, odist)
        err = _max_rel_error(actual, expected)
        tol = 1e-11 if spec.dtype == "complex128" else 2e-5
        self.assertLess(
            err,
            tol,
            f"failed {art.kernel_name} (in_place={in_place}, idist={idist}, odist={odist}): err={err}",
        )

    def test_thread_local_transforms_and_tail_pack(self) -> None:
        caps = HardwareCapabilities(warp_size=64)
        for n, dtype, direction, in_place in itertools.product(
            (1, 7, 14, 16), ("complex64", "complex128"), ("forward", "inverse"), (False, True),
        ):
            with self.subTest(n=n, dtype=dtype, direction=direction, in_place=in_place):
                spec = TransformSpec(kind="leaf_c2c", length=n, dtype=dtype, direction=direction)
                cfg = select_config(caps, spec, overrides={
                    "algorithm": "thread_local", "exchange": "thread_local",
                    "twiddle_mode": "compute", "batch_pack": 4, "block_size": 4,
                })
                self.assertEqual(cfg.algorithm, "thread_local")
                source = generate_kernel(spec, cfg, caps).source
                for op in ("gather", "permute", "reshape", "split", "join", "debug_barrier"):
                    self.assertNotIn(f"tl.{op}(", source)
                if n == 16:
                    self.assertIn("= _fwd_rad16_b1(", source)
                self._verify_leaf(
                    caps=caps, spec=spec, cfg=cfg, batch=5, in_place=in_place,
                    in_dist=n + 2, out_dist=n + (2 if in_place else 4),
                )

    def test_coop_smem_transforms_and_tail_pack(self) -> None:
        caps = HardwareCapabilities(supports_tle_smem=True, max_shared_memory_bytes=131072)
        for n, dtype, direction, in_place in itertools.product(
            (16, 64, 100, 210, 360, 1024, 2048), ("complex64", "complex128"),
            ("forward", "inverse"), (False, True),
        ):
            with self.subTest(n=n, dtype=dtype, direction=direction, in_place=in_place):
                spec = TransformSpec(kind="leaf_c2c", length=n, dtype=dtype, direction=direction)
                cfg = OptimizationConfig(
                    algorithm="coop_smem", exchange="tle_smem",
                    io_mode="packed_u64" if dtype == "complex64" and in_place else "scalar",
                    twiddle_mode="table_recurrence" if in_place else "compute", batch_pack=2,
                    smem_buffers=1 if in_place else 2,
                    swizzle_smem=in_place and n & (n - 1) == 0,
                )
                self._verify_leaf(
                    caps=caps, spec=spec, cfg=cfg, batch=3, in_place=in_place,
                    in_dist=n + 2, out_dist=n + (2 if in_place else 4),
                )

    def test_indexed_stockham_mixed_radices_and_tail_pack(self) -> None:
        caps = HardwareCapabilities(
            warp_size=64, supports_wave_gather=False, supports_tle_smem=False,
            max_shared_memory_bytes=65536,
        )
        for factors, direction, inplace in itertools.product(
            ((7, 5, 3, 2), (13, 7, 4)), ("forward", "inverse"), (False, True),
        ):
            with self.subTest(factors=factors, direction=direction, inplace=inplace):
                n = math.prod(factors)
                spec = TransformSpec("leaf_c2c", n, direction, "complex128",
                                     factors=factors, resident_stockham_pack=2,
                                     preflight_launch=True)
                cfg = select_config(caps, spec)
                self.assertEqual(cfg.exchange, "indexed_smem")
                self.assertIn("tl.gather(", generate_kernel(spec, cfg, caps).source)
                self._verify_leaf(caps=caps, spec=spec, cfg=cfg, batch=3, in_place=inplace,
                                  in_dist=n + 2, out_dist=n + (2 if inplace else 3))

    def test_sparse_mixed_leaf_uses_selected_phase_recurrence_order(self):
        caps = capabilities_from_device(device_fixture("ix"))
        for direction in ("forward", "inverse"):
            with self.subTest(direction=direction):
                spec = TransformSpec("leaf_c2c", 210, direction)
                cfg = select_config(caps, spec)
                self.assertEqual(cfg.stage_radices, (7, 5, 6))
                self.assertEqual(cfg.twiddle_mode, "table_recurrence")
                self._verify_leaf(caps=caps, spec=spec, cfg=cfg, batch=1, in_place=False,
                                  in_dist=210, out_dist=210)

    def test_ct2d_register_transforms_and_tail_pack(self) -> None:
        caps = HardwareCapabilities()
        for n in (60, 100, 120, 210, 360):
            for dtype in ("complex64", "complex128"):
                for direction in ("forward", "inverse"):
                    for use_pfa, in_place in ((True, True), (True, False), (False, True), (False, False)):
                        with self.subTest(n=n, dtype=dtype, direction=direction,
                                          use_pfa=use_pfa, in_place=in_place):
                            spec = TransformSpec(kind="leaf_c2c", length=n, dtype=dtype, direction=direction)
                            cfg = OptimizationConfig(
                                algorithm="ct2d_register", exchange="register_permute",
                                io_mode="packed_u64" if dtype == "complex64" else "scalar",
                                twiddle_mode="table" if in_place else "compute",
                                batch_pack=4 if in_place else 1,
                                use_pfa=use_pfa,
                            )
                            artifact = generate_kernel(spec, cfg, caps)
                            self.assertNotIn("tl.gather", artifact.source)
                            self.assertNotIn("tle.", artifact.source)
                            if use_pfa and n in (60, 210):
                                self.assertIn("_pfa_", artifact.kernel_name)
                                self.assertNotIn("tl.sin(", artifact.source)
                                self.assertNotIn("tl.cos(", artifact.source)
                                self.assertFalse(artifact.requires_root_table)
                            self._verify_leaf(
                                caps=caps, spec=spec, cfg=cfg, batch=5, in_place=in_place,
                                in_dist=n + 3, out_dist=n + (3 if in_place else 7),
                            )

    def test_wave_dif_warp32_and_warp64_all_switches(self) -> None:
        for warp_size in (32, 64):
            caps = HardwareCapabilities(
                warp_size=warp_size,
                max_threads_per_block=1024,
                supports_wave_gather=True,
                supports_packed_u64_io=True,
                supports_fast_trig=True,
                supports_fp64=True,
            )
            for mult in (1, 2, 4, 8):
                n = warp_size * mult
                for direction in ("forward", "inverse"):
                    combos = (
                        (("packed_u64", "recurrence", True, 2),)
                        if mult == 8
                        else (
                            ("scalar", "compute", False, 1),
                            ("packed_u64", "fast_trig", True, 2),
                            ("packed_u64", "recurrence", True, 4),
                            ("scalar", "table", True, 2),
                        )
                    )
                    for io_mode, tw_mode, reord, pack in combos:
                        spec = TransformSpec(kind="leaf_c2c", length=n, direction=direction, dtype="complex64")
                        cfg = OptimizationConfig(
                            algorithm="wave_dif",
                            exchange="wave_gather",
                            io_mode=io_mode,
                            twiddle_mode=tw_mode,
                            batch_pack=pack,
                            block_size=warp_size,
                            num_warps=pack,
                            reorder_output_in_wave=reord,
                            wave_radix=mult,
                        )
                        self._verify_leaf(caps=caps, spec=spec, cfg=cfg, batch=5, in_place=(pack == 2))

            # FP64 wave_dif with strided distances
            spec64 = TransformSpec(kind="leaf_c2c", length=warp_size * 2, direction="forward", dtype="complex128")
            cfg64 = OptimizationConfig(
                algorithm="wave_dif",
                exchange="wave_gather",
                io_mode="scalar",
                twiddle_mode="recurrence",
                batch_pack=2,
                block_size=warp_size,
                num_warps=2,
                reorder_output_in_wave=True,
                wave_radix=2,
            )
            self._verify_leaf(caps=caps, spec=spec64, cfg=cfg64, batch=3, in_dist=warp_size * 2 + 4, out_dist=warp_size * 2 + 8)

    def test_dif_register_arbitrary_power2_and_switches(self) -> None:
        caps = HardwareCapabilities(
            warp_size=64,
            supports_packed_u64_io=True,
            supports_fast_trig=True,
            supports_fp64=True,
        )
        for n in (2, 4, 8, 16, 32, 64, 128, 256):
            for direction in ("forward", "inverse"):
                spec = TransformSpec(kind="leaf_c2c", length=n, direction=direction, dtype="complex64")
                for io_mode, tw_mode, pack in (
                    ("scalar", "compute", 1),
                    ("packed_u64", "recurrence", 2),
                    ("packed_u64", "table", 1),
                ):
                    cfg = OptimizationConfig(
                        algorithm="dif_register",
                        exchange="register_permute",
                        io_mode=io_mode,
                        twiddle_mode=tw_mode,
                        batch_pack=pack,
                        block_size=n,
                        num_warps=4,
                    )
                    self._verify_leaf(caps=caps, spec=spec, cfg=cfg, batch=3, in_place=(pack == 1))

        # FP64 DIF 128 & 256 (same register-tiled radix-4/2 path as 1024/2048)
        for n, twiddle_mode in itertools.product((128, 256), ("recurrence", "table_recurrence")):
            spec64 = TransformSpec(kind="leaf_c2c", length=n, direction="inverse", dtype="complex128")
            cfg64 = OptimizationConfig(
                algorithm="dif_register",
                exchange="register_permute",
                io_mode="scalar",
                twiddle_mode=twiddle_mode,
                batch_pack=1,
                block_size=n,
                num_warps=4,
            )
            self._verify_leaf(caps=caps, spec=spec64, cfg=cfg64, batch=2, in_place=True)

    def test_dit_register_power2_and_mixed_radix(self) -> None:
        caps = HardwareCapabilities(warp_size=32, supports_packed_u64_io=True, supports_fp64=True)
        for n in (1, 2, 4, 8, 16, 32, 64, 128):
            for direction in ("forward", "inverse"):
                spec = TransformSpec(kind="leaf_c2c", length=n, direction=direction, dtype="complex64")
                cfg = OptimizationConfig(
                    algorithm="dit_register",
                    exchange="register_permute",
                    io_mode="packed_u64",
                    twiddle_mode="compute",
                    batch_pack=2,
                    block_size=max(1, n),
                    num_warps=4,
                )
                self._verify_leaf(caps=caps, spec=spec, cfg=cfg, batch=3, in_place=True)

        # Mixed-radix thread-local register leaf (arbitrary factorized N <= 64)
        for n in (3, 5, 6, 9, 10, 12, 15, 18, 20, 24, 30, 48):
            for direction in ("forward", "inverse"):
                spec = TransformSpec(
                    kind="leaf_c2c",
                    length=n,
                    direction=direction,
                    dtype="complex64" if n != 15 else "complex128",
                    factors=factorize_radices(n),
                )
                cfg = OptimizationConfig(
                    algorithm="dit_register",
                    exchange="register_permute",
                    io_mode="packed_u64" if spec.dtype == "complex64" else "scalar",
                    twiddle_mode="compute",
                    batch_pack=4,
                    block_size=4,
                    num_warps=2,
                )
                self._verify_leaf(caps=caps, spec=spec, cfg=cfg, batch=5, in_place=True)


# ---------------------------------------------------------------------------
# Gate 4: Numerical Verification of Universal Fallback Pipelines
# ---------------------------------------------------------------------------


class TestV2UniversalFallbackPipelines(unittest.TestCase):
    """End-to-end numerical checks for Stockham, DirectDFT, FourStep, Bluestein, Real, 2D, 3D."""

    def setUp(self) -> None:
        self.caps = HardwareCapabilities(warp_size=32, supports_fp64=True)

    def _run_stockham_1d(
        self,
        in_buf: list[float],
        out_buf: list[float],
        n: int,
        batch: int,
        direction: str,
        dtype: str = "complex64",
    ) -> None:
        factors = factorize_radices(n)
        elem = "f64" if dtype == "complex128" else "f32"
        scratch_a = [0.0] * (batch * n * 2)
        scratch_b = [0.0] * (batch * n * 2)
        cur_in = in_buf
        span = 1
        for idx, r in enumerate(factors):
            last = idx + 1 == len(factors)
            cur_out = out_buf if last else (scratch_a if idx % 2 == 0 else scratch_b)
            spec = TransformSpec(
                kind="stockham_stage",
                length=n,
                direction=direction,
                dtype=dtype,
                stage_radix=r,
                stage_span=span,
            )
            cfg = fallback_config(self.caps, spec)
            art = generate_kernel(spec, cfg, self.caps)
            total_bf = batch * (n // r)
            gx = (total_bf + art.block_size - 1) // art.block_size
            _run_simulated_kernel(
                art.source,
                art.kernel_name,
                (gx, 1, 1),
                _SimPointer(cur_in, elem),
                _SimPointer(cur_out, elem),
                batch,
                n,
                n,
            )
            cur_in = cur_out
            span *= r

    def test_stockham_multi_stage_mixed_radix(self) -> None:
        for n in (12, 30, 48, 72, 210):
            for direction in ("forward", "inverse"):
                rows = _random_complex_batch(3, n, seed=200 + n)
                expected = [_naive_dft_1d(r, direction) for r in rows]
                in_buf = _pack_complex_flat(rows, n)
                out_buf = [0.0] * len(in_buf)
                self._run_stockham_1d(in_buf, out_buf, n, 3, direction)
                actual = _unpack_complex_flat(out_buf, 3, n, n)
                self.assertLess(_max_rel_error(actual, expected), 2e-5)

    def test_split_fourstep_column_layout(self) -> None:
        caps = dataclasses.replace(self.caps, warp_size=64, supports_wave_gather=False,
                                   supports_tle_smem=False, supports_packed_u64_io=True)
        rows, batch = 7, 3
        for factors, dtype in (((3, 5), "complex64"), ((3, 5, 7), "complex128")):
            cols = math.prod(factors)
            n = rows * cols
            pitch = n + 1
            elem = "f32" if dtype == "complex64" else "f64"
            for direction in ("forward", "inverse"):
                with self.subTest(factors=factors, direction=direction):
                    data = _random_complex_batch(batch, n, seed=n)
                    expected = []
                    for plane in data:
                        columns = [_naive_dft_1d(plane[x * cols:(x + 1) * cols], direction)
                                   for x in range(rows)]
                        expected.append([columns[x][k] for k in range(cols) for x in range(rows)])
                    src = _pack_complex_flat(data, pitch)
                    initial = src[:]
                    sign = -1 if direction == "forward" else 1
                    roots = _SimPointer([
                        value for k in range(cols)
                        for value in (math.cos(sign * math.tau * k / cols), math.sin(sign * math.tau * k / cols))
                    ], elem)
                    span = 1
                    for radix in factors:
                        last = span * radix == cols
                        out_pitch = pitch if last else n
                        result = [-7.0] * (2 * out_pitch * batch)
                        spec = TransformSpec("stockham_stage", n, direction, dtype, n1=rows, n2=cols,
                                             stage_radix=radix, stage_span=span)
                        cfg = select_config(caps, spec)
                        art = generate_kernel(spec, cfg, caps)
                        blocks = batch * art.blocks_per_transform if span == 1 else math.ceil(
                            batch * (n // radix) / cfg.block_size
                        )
                        args = [_SimPointer(src, elem), _SimPointer(result, elem)]
                        if span > 1:
                            args.append(roots)
                        _run_simulated_kernel(art.source, art.kernel_name, (blocks, 1, 1),
                                              *args, batch, pitch if span == 1 else n, out_pitch)
                        if span == 1:
                            self.assertEqual(src, initial)
                        src = result
                        span *= radix
                    actual = _unpack_complex_flat(result, batch, n, pitch)
                    self.assertLess(_max_rel_error(actual, expected), 2e-5)
                    for row in range(batch):
                        end = 2 * (row + 1) * pitch
                        self.assertEqual(result[end - 2:end], [-7.0, -7.0])

    def test_direct_dft_primes(self) -> None:
        for n in (7, 13, 23):
            for dtype in ("complex64", "complex128"):
                for direction in ("forward", "inverse"):
                    rows = _random_complex_batch(3, n, seed=300 + n)
                    expected = [_naive_dft_1d(r, direction) for r in rows]
                    spec = TransformSpec(kind="direct_dft", length=n, direction=direction, dtype=dtype)
                    cfg = fallback_config(self.caps, spec)
                    art = generate_kernel(spec, cfg, self.caps)
                    elem = "f64" if dtype == "complex128" else "f32"
                    in_buf = _pack_complex_flat(rows, n)
                    out_buf = [0.0] * len(in_buf)
                    _run_simulated_kernel(
                        art.source,
                        art.kernel_name,
                        (3, 1, 1),
                        _SimPointer(in_buf, elem),
                        _SimPointer(out_buf, elem),
                        3,
                        n,
                        n,
                    )
                    actual = _unpack_complex_flat(out_buf, 3, n, n)
                    tol = 1e-11 if dtype == "complex128" else 2e-5
                    self.assertLess(_max_rel_error(actual, expected), tol)

    def test_four_step_pipeline_end_to_end(self) -> None:
        for n1, n2 in ((4, 6), (8, 8), (6, 10)):
            n = n1 * n2
            for direction in ("forward", "inverse"):
                batch = 2
                rows = _random_complex_batch(batch, n, seed=400 + n)
                expected = [_naive_dft_1d(r, direction) for r in rows]
                in_buf = _pack_complex_flat(rows, n)
                buf_a = [0.0] * len(in_buf)
                buf_b = [0.0] * len(in_buf)
                out_buf = [0.0] * len(in_buf)

                tr_spec = TransformSpec(kind="transpose2d", length=n, direction=direction, n1=n1, n2=n2)
                tr_art = generate_kernel(tr_spec, fallback_config(self.caps, tr_spec), self.caps)
                tw_spec = TransformSpec(
                    kind="four_step_twiddle_transpose",
                    length=n,
                    direction=direction,
                    n1=n2,
                    n2=n1,
                    apply_twiddle=True,
                )
                tw_art = generate_kernel(tw_spec, fallback_config(self.caps, tw_spec), self.caps)
                t = tr_art.tile_size

                # 1. Transpose (n1, n2) -> (n2, n1)
                _run_simulated_kernel(
                    tr_art.source, tr_art.kernel_name,
                    ((n1 + t - 1) // t, (n2 + t - 1) // t, batch),
                    _SimPointer(in_buf), _SimPointer(buf_a), batch, n, n,
                )
                # 2. FFT n1
                self._run_stockham_1d(buf_a, buf_a, n1, batch * n2, direction)
                # 3. Twiddle + Transpose (n2, n1) -> (n1, n2)
                _run_simulated_kernel(
                    tw_art.source, tw_art.kernel_name,
                    ((n2 + t - 1) // t, (n1 + t - 1) // t, batch),
                    _SimPointer(buf_a), _SimPointer(buf_b), batch, n, n,
                )
                # 4. FFT n2
                self._run_stockham_1d(buf_b, buf_b, n2, batch * n1, direction)
                # 5. Final Transpose (n1, n2) -> (n2, n1)
                _run_simulated_kernel(
                    tr_art.source, tr_art.kernel_name,
                    ((n1 + t - 1) // t, (n2 + t - 1) // t, batch),
                    _SimPointer(buf_b), _SimPointer(out_buf), batch, n, n,
                )
                actual = _unpack_complex_flat(out_buf, batch, n, n)
                self.assertLess(_max_rel_error(actual, expected), 2e-5)

    def test_bluestein_pipeline_end_to_end(self) -> None:
        for n in (17, 29, 37):
            m = 1 << (2 * n - 2).bit_length()
            for direction in ("forward", "inverse"):
                batch = 2
                rows = _random_complex_batch(batch, n, seed=500 + n)
                expected = [_naive_dft_1d(r, direction) for r in rows]
                in_buf = _pack_complex_flat(rows, n)
                work = [0.0] * (batch * m * 2)
                out_buf = [0.0] * (batch * n * 2)

                # Precompute b_fft
                neg_sign = -1.0 if direction == "inverse" else 1.0
                b_buf = [0.0] * (m * 2)
                b_buf[0] = 1.0
                for k in range(1, n):
                    ang = neg_sign * math.pi * ((k * k) % (2 * n)) / n
                    cr, ci = math.cos(ang), math.sin(ang)
                    b_buf[2 * k], b_buf[2 * k + 1] = cr, ci
                    b_buf[2 * (m - k)], b_buf[2 * (m - k) + 1] = cr, ci
                self._run_stockham_1d(b_buf, b_buf, m, 1, "forward")

                prep_spec = TransformSpec(kind="bluestein_prepare", length=n, conv_length=m, direction=direction)
                prep = generate_kernel(prep_spec, fallback_config(self.caps, prep_spec), self.caps)
                pw_spec = TransformSpec(kind="bluestein_pointwise", length=m, conv_length=m, direction=direction)
                pw = generate_kernel(pw_spec, fallback_config(self.caps, pw_spec), self.caps)
                fin_spec = TransformSpec(kind="bluestein_finish", length=n, conv_length=m, direction=direction)
                fin = generate_kernel(fin_spec, fallback_config(self.caps, fin_spec), self.caps)

                _run_simulated_kernel(
                    prep.source, prep.kernel_name, ((m + prep.block_size - 1) // prep.block_size, batch, 1),
                    _SimPointer(in_buf), _SimPointer(work), batch, n, m,
                )
                self._run_stockham_1d(work, work, m, batch, "forward")
                _run_simulated_kernel(
                    pw.source, pw.kernel_name, ((m + pw.block_size - 1) // pw.block_size, batch, 1),
                    _SimPointer(work), _SimPointer(b_buf), _SimPointer(work), batch,
                )
                self._run_stockham_1d(work, work, m, batch, "inverse")
                _run_simulated_kernel(
                    fin.source, fin.kernel_name, ((n + fin.block_size - 1) // fin.block_size, batch, 1),
                    _SimPointer(work), _SimPointer(out_buf), batch, m, n,
                )
                actual = _unpack_complex_flat(out_buf, batch, n, n)
                self.assertLess(_max_rel_error(actual, expected), 3e-5)

    def test_real_1d_r2c_and_c2r_roundtrip(self) -> None:
        for n in (15, 16, 24):
            batch = 3
            half = n // 2 + 1
            rng = random.Random(600 + n)
            real_rows = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(batch)]
            real_in = [v for row in real_rows for v in row]
            c_buf = [0.0] * (batch * n * 2)
            half_buf = [0.0] * (batch * half * 2)

            r2c_pre = generate_kernel(
                TransformSpec(kind="real_to_complex", length=n),
                fallback_config(self.caps, TransformSpec(kind="real_to_complex", length=n)),
                self.caps,
            )
            r2c_post = generate_kernel(
                TransformSpec(kind="r2c_half_pack", length=n),
                fallback_config(self.caps, TransformSpec(kind="r2c_half_pack", length=n)),
                self.caps,
            )
            _run_simulated_kernel(
                r2c_pre.source, r2c_pre.kernel_name, ((n + r2c_pre.block_size - 1) // r2c_pre.block_size, batch, 1),
                _SimPointer(real_in), _SimPointer(c_buf), batch, n, n,
            )
            self._run_stockham_1d(c_buf, c_buf, n, batch, "forward")
            _run_simulated_kernel(
                r2c_post.source, r2c_post.kernel_name, ((half + r2c_post.block_size - 1) // r2c_post.block_size, batch, 1),
                _SimPointer(c_buf), _SimPointer(half_buf), batch, n, half,
            )
            # Check R2C against naive DFT half spectrum
            expected_half = [_naive_dft_1d([complex(x, 0.0) for x in row], "forward")[:half] for row in real_rows]
            actual_half = _unpack_complex_flat(half_buf, batch, half, half)
            self.assertLess(_max_rel_error(actual_half, expected_half), 2e-5)

            # Now C2R roundtrip -> should equal N * real_in
            c2r_pre = generate_kernel(
                TransformSpec(kind="c2r_hermitian_expand", length=n, direction="inverse"),
                fallback_config(self.caps, TransformSpec(kind="c2r_hermitian_expand", length=n, direction="inverse")),
                self.caps,
            )
            c2r_post = generate_kernel(
                TransformSpec(kind="complex_to_real", length=n, direction="inverse"),
                fallback_config(self.caps, TransformSpec(kind="complex_to_real", length=n, direction="inverse")),
                self.caps,
            )
            real_out = [0.0] * (batch * n)
            _run_simulated_kernel(
                c2r_pre.source, c2r_pre.kernel_name, ((n + c2r_pre.block_size - 1) // c2r_pre.block_size, batch, 1),
                _SimPointer(half_buf), _SimPointer(c_buf), batch, half, n,
            )
            self._run_stockham_1d(c_buf, c_buf, n, batch, "inverse")
            _run_simulated_kernel(
                c2r_post.source, c2r_post.kernel_name, ((n + c2r_post.block_size - 1) // c2r_post.block_size, batch, 1),
                _SimPointer(c_buf), _SimPointer(real_out), batch, n, n,
            )
            max_err = max(abs(real_out[i] / n - real_in[i]) for i in range(len(real_in)))
            self.assertLess(max_err, 2e-5)

    def test_3d_cyclic_201_transpose_and_c2c_pipeline(self) -> None:
        n0, n1, n2 = 3, 4, 5
        total = n0 * n1 * n2
        batch = 2
        rng = random.Random(700)
        cubes = [
            [[[complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n2)] for _ in range(n1)] for _ in range(n0)]
            for _ in range(batch)
        ]
        # Reference 3D DFT
        ref_flat = []
        for b in range(batch):
            # axis 2
            a = [[_naive_dft_1d(cubes[b][i0][i1], "forward") for i1 in range(n1)] for i0 in range(n0)]
            # axis 1
            for i0 in range(n0):
                for i2 in range(n2):
                    col = _naive_dft_1d([a[i0][i1][i2] for i1 in range(n1)], "forward")
                    for i1 in range(n1):
                        a[i0][i1][i2] = col[i1]
            # axis 0
            for i1 in range(n1):
                for i2 in range(n2):
                    col = _naive_dft_1d([a[i0][i1][i2] for i0 in range(n0)], "forward")
                    for i0 in range(n0):
                        a[i0][i1][i2] = col[i0]
            ref_flat.append([a[i0][i1][i2] for i0 in range(n0) for i1 in range(n1) for i2 in range(n2)])

        in_buf = _pack_complex_flat(
            [[cubes[b][i0][i1][i2] for i0 in range(n0) for i1 in range(n1) for i2 in range(n2)] for b in range(batch)],
            total,
        )
        buf_a = [0.0] * len(in_buf)
        buf_b = [0.0] * len(in_buf)
        out_buf = [0.0] * len(in_buf)

        def rot(d0: int, d1: int, d2: int, src: list[float], dst: list[float]) -> None:
            sp = TransformSpec(kind="transpose3d", length=total, n0=d0, n1=d1, n2=d2, perm="201")
            art = generate_kernel(sp, fallback_config(self.caps, sp), self.caps)
            _run_simulated_kernel(
                art.source, art.kernel_name, ((total + art.block_size - 1) // art.block_size, batch, 1),
                _SimPointer(src), _SimPointer(dst), batch, total, total,
            )

        self._run_stockham_1d(in_buf, buf_a, n2, batch * n0 * n1, "forward")
        rot(n0, n1, n2, buf_a, buf_b)
        self._run_stockham_1d(buf_b, buf_b, n1, batch * n2 * n0, "forward")
        rot(n2, n0, n1, buf_b, buf_a)
        self._run_stockham_1d(buf_a, buf_a, n0, batch * n1 * n2, "forward")
        rot(n1, n2, n0, buf_a, out_buf)

        actual = _unpack_complex_flat(out_buf, batch, total, total)
        self.assertLess(_max_rel_error(actual, ref_flat), 2e-5)

    def test_cli_roundtrip_and_artifact_emission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_json = json.dumps({
                "kind": "leaf_c2c",
                "length": 256,
                "direction": "forward",
                "dtype": "complex64",
                "batch_hint": 64,
            })
            dev_json = json.dumps(device_fixture("ix", "71"))
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "flagfft_codegen.v2.cli",
                    "--spec-json",
                    spec_json,
                    "--device-json",
                    dev_json,
                    "--out-dir",
                    tmp,
                    "--mode",
                    "auto",
                ],
                cwd=str(REPO_ROOT / "python"),
                capture_output=True,
                text=True,
                check=True,
            )
            meta = json.loads(proc.stdout)
            self.assertTrue(Path(meta["module_path"]).exists())
            self.assertEqual(meta["config"]["algorithm"], "wave_dif")
            self.assertEqual(meta["config"]["io_mode"], "packed_u64")
            self.assertEqual(meta["config"]["twiddle_mode"], "fast_trig")
            self.assertEqual(meta["warp_size"], 64)


class TestV2Slice2Numerical(unittest.TestCase):
    def test_sparse_fourstep_wave_selection(self):
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True)
        options = dict(n1=128, n2=192, io_layout="fourstep_row", dtype="complex128")
        sparse = select_config(caps, TransformSpec("leaf_c2c", 128, batch_hint=192, **options))
        dense = select_config(caps, TransformSpec("leaf_c2c", 128, batch_hint=384, **options))
        self.assertEqual((sparse.algorithm, sparse.inner_pack, sparse.num_warps), ("wave_dif", 1, 1))
        self.assertEqual(dense.algorithm, "coop_smem")

    def test_wide_wave_tiles_respect_shared_and_register_capacity(self):
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True,
                                    max_shared_memory_bytes=65536)
        spec = TransformSpec("leaf_c2c", 1024, n1=512, n2=1024, io_layout="fourstep_col",
                             batch_hint=8192)
        dense = select_config(caps, spec)
        constrained = select_config(dataclasses.replace(caps, max_shared_memory_bytes=32768), spec)
        self.assertEqual((dense.inner_pack, dense.num_warps), (8, 4))
        self.assertLess(constrained.inner_pack, dense.inner_pack)
        row = TransformSpec("leaf_c2c", 512, dtype="complex128", n1=512, n2=1024,
                            io_layout="fourstep_row", batch_hint=1024, single_outer_batch=True)
        self.assertTrue(select_config(caps, row).reuse_fourstep_table)
        self.assertFalse(select_config(caps, dataclasses.replace(row, single_outer_batch=False)).reuse_fourstep_table)
        for length, warps in ((512, 1), (1024, 2)):
            real = TransformSpec("leaf_c2c", length, dtype="complex128",
                                 real_boundary="packed_r2c")
            cfg = select_config(caps, real)
            self.assertEqual((cfg.algorithm, cfg.twiddle_mode, cfg.num_warps),
                             ("dif_register", "table_recurrence", warps))

    @staticmethod
    def _launch(artifact, spec, src, dst, grid, count, in_dist, out_dist):
        args = [_SimPointer(src), _SimPointer(dst)]
        if artifact.requires_root_table:
            n = spec.length * (2 if artifact.config.uses_real_roots(spec) else 1)
            args.append(_SimPointer(_build_roots_flat(n, spec.direction)))
        if "twiddle_ptr" in artifact.arg_names:
            n1, n2 = spec.n1, spec.n2
            group = artifact.fourstep_twiddle_group_size
            stride = artifact.fourstep_twiddle_stride
            crt_step = artifact.fourstep_twiddle_crt_step
            if crt_step:
                crt_other = n1 + 1 - crt_step
                frequencies = itertools.chain(
                    (crt_step, crt_step - n1),
                    ((d * crt_step + k * crt_other) % n1
                     for d in range(0, n1 // stride, group) for k in range(stride)),
                )
            elif stride:
                frequencies = itertools.chain(
                    (stride,), (start + k for start in range(0, n1, stride * group) for k in range(stride)),
                )
            else:
                frequencies = (range(n1) if not group else
                               itertools.chain(range(group), range(0, n1, group)))
            sign = -1 if spec.direction == "forward" else 1
            phases = [sign * math.tau * k * row / (n1 * n2)
                      for k in frequencies for row in range(n2)]
            args.append(_SimPointer([v for angle in phases for v in (math.cos(angle), math.sin(angle))]))
        _run_simulated_kernel(artifact.source, artifact.kernel_name, grid,
                              *args, count, in_dist, out_dist)

    def test_packed_fourstep_pair_boundaries(self):
        # Exercise both a self-paired midpoint and a half length with no midpoint.
        for m in (4095, 4096):
            with self.subTest(half=m):
                caps = HardwareCapabilities()
                n = 2 * m
                packed = _random_complex_batch(1, m)[0]
                src = _pack_complex_flat([packed], m)
                spectrum, reconstructed = [0.0] * (2 * (m + 1)), [0.0] * (2 * m)
                for kind, direction, inp, out, in_dist, out_dist in (
                    ("packed_r2c_postprocess", "forward", src, spectrum, m, m + 1),
                    ("packed_c2r_preprocess", "inverse", spectrum, reconstructed, m + 1, m),
                ):
                    spec = TransformSpec(kind, n, direction, "complex128")
                    artifact = generate_kernel(spec, select_config(caps, spec), caps)
                    self.assertTrue(artifact.requires_root_table)
                    self.assertNotIn("tl.sin(", artifact.source)
                    self.assertNotIn("tl.cos(", artifact.source)
                    count = m // 2 + 1
                    blocks = math.ceil(count / artifact.batch_per_block)
                    self._launch(artifact, spec, inp, out, (blocks, 1, 1), count, in_dist, out_dist)
                self.assertEqual((spectrum[1], spectrum[-1]), (0.0, 0.0))
                for actual, expected in zip(reconstructed, src):
                    self.assertAlmostEqual(actual, 2 * expected, places=12)

    def test_direct_real_fourstep_edges(self):
        caps = HardwareCapabilities(supports_tle_smem=True)
        for n1, n2, fold in ((5, 7, False), (8, 9, True), (7, 8, True), (209, 221, False)):
            n = n1 * n2
            half = n // 2 + 1
            for direction, row_layout, col_layout in (
                ("forward", "fourstep_real_row", "fourstep_r2c_col"),
                ("inverse", "fourstep_hermitian_row", "fourstep_c2r_col"),
            ):
                with self.subTest(n=n, direction=direction):
                    inverse = direction == "inverse"
                    in_dist, out_dist = (half, n + 1) if inverse else (n + 1, half)
                    # An impulse away from DC tests both partners of the reflected spectrum.
                    spectrum = [complex(math.cos(-math.tau * k / n), math.sin(-math.tau * k / n))
                                for k in range(half)]
                    impulse = [0.0, 1.0] + [0.0] * (n - 2)
                    src = _pack_complex_flat([spectrum], half) if inverse else impulse + [73.0]
                    dst = [73.0] * (out_dist if inverse else 2 * out_dist)
                    fold_rows = fold and inverse
                    row_count = n2 // 2 + 1 if fold_rows else n2
                    scratch_size = n1 * row_count
                    scratch = [0.0] * (2 * scratch_size)
                    for length, count, layout, inp, out, pitch_in, pitch_out in (
                        (n1, row_count, row_layout, src, scratch, in_dist, scratch_size),
                        (n2, n1, col_layout, scratch, dst, scratch_size, out_dist),
                    ):
                        spec = TransformSpec(
                            "leaf_c2c", length, direction, "complex128",
                            n1=n1, n2=n2, io_layout=layout, batch_hint=count,
                            aligned_complex_edge=fold and layout in ("fourstep_hermitian_row", "fourstep_r2c_col"),
                            fold_hermitian_rows=fold_rows,
                        )
                        artifact = generate_kernel(spec, select_config(caps, spec), caps)
                        self.assertNotIn("tl.sin(", artifact.source)
                        self.assertNotIn("tl.cos(", artifact.source)
                        # The full formal matrix is exercised in the device suite.
                        if n < 4096:
                            blocks = math.ceil(count / artifact.batch_per_block)
                            self._launch(artifact, spec, inp, out, (blocks, 1, 1), count,
                                         pitch_in, pitch_out)
                    if n < 4096:
                        want = [x * n for x in impulse] + [73.0] if inverse else (
                            _pack_complex_flat([spectrum], half)
                        )
                        for actual, expected in zip(dst, want):
                            self.assertAlmostEqual(actual, expected, places=12)

    def test_fused_fourstep(self):
        batch = 3
        for (n1, n2, shared, phase), dtype, direction in itertools.product(
            ((16, 16, False, "table"), (15, 17, False, "table"),
             (24, 13, True, "recurrence"), (8, 35, True, "table"), (143, 2, True, "recurrence"),
             (96, 3, True, "table"), (143, 3, True, "recurrence"),
             (143, 4, True, "table"), (96, 4, True, "table")),
            ("complex64", "complex128"), ("forward", "inverse")
        ):
            with self.subTest(n1=n1, n2=n2, dtype=dtype, direction=direction):
                n = n1 * n2
                values = _random_complex_batch(batch, n)
                values[0] = [complex(k == 13) for k in range(n)]
                values[1] = [complex(math.cos(2 * math.pi * 7 * k / n),
                                     math.sin(2 * math.pi * 7 * k / n)) for k in range(n)]
                expected = [_naive_dft_1d(x, direction) for x in values]
                caps = HardwareCapabilities(supports_packed_u64_io=dtype == "complex64",
                                            supports_tle_smem=shared)
                axes = [
                    TransformSpec("leaf_c2c", length, direction, dtype,
                                  n1=n1, n2=n2, io_layout=layout, batch_hint=batch * count)
                    for length, count, layout in ((n1, n2, "fourstep_row"),
                                                  (n2, n1, "fourstep_col"))
                ]
                kernels = [
                    generate_kernel(spec, select_config(caps, spec, overrides={
                        "inner_pack": 4, "fourstep_twiddle": phase if spec.io_layout == "fourstep_row" else "compute",
                        "use_pfa": n2 != 2, "reuse_fourstep_table": n2 == 4,
                        "reverse_fourstep_axis": "both" if n2 == 4 else "none",
                    }), caps)
                    for spec in axes
                ]
                for kernel in kernels:
                    for line in kernel.source.splitlines():
                        if " = tle.gpu.alloc([" in line:
                            size = int(line.split("alloc([", 1)[1].split("]", 1)[0])
                            self.assertEqual(size & (size - 1), 0)
                if dtype == "complex128":
                    compute = select_config(caps, axes[0], overrides={"fourstep_twiddle": "compute"})
                    TestV2ArchitectureGates()._check_phase_products(generate_kernel(axes[0], compute, caps))
                for inplace in (False, True):
                    src = _pack_complex_flat(values, n)
                    dst = src if inplace else [0.0] * len(src)
                    scratch = [0.0] * (batch * 2 * n)
                    for axis, kernel, a, b, count in zip(
                        axes, kernels, (src, scratch), (scratch, dst), (n2, n1)
                    ):
                        blocks = (count + kernel.batch_per_block - 1) // kernel.batch_per_block
                        self._launch(kernel, axis, a, b, (blocks, batch, 1), count, n, n)
                    self.assertLess(_max_rel_error(_unpack_complex_flat(dst, batch, n, n), expected),
                                    2e-6 if dtype == "complex64" else 2e-12)

    def test_indexed_fourstep_preserves_natural_order_at_packed_edges(self):
        caps = HardwareCapabilities(warp_size=64, supports_wave_gather=False, supports_tle_smem=False)
        factors = ((5, 3), (7, 3, 2))
        n1, n2 = map(math.prod, factors)
        n = n1 * n2
        batch = 2
        for direction in ("forward", "inverse"):
            values = _random_complex_batch(batch, n)
            expected = [_naive_dft_1d(row, direction) for row in values]
            src = _pack_complex_flat(values, n)
            scratch = [0.0] * len(src)
            dst = [0.0] * len(src)
            for i, (length, count, layout, inp, out) in enumerate((
                (n1, n2, "fourstep_row", src, scratch),
                (n2, n1, "fourstep_col", scratch, dst),
            )):
                spec = TransformSpec("leaf_c2c", length, direction, "complex128",
                                     factors=factors[i], n1=n1, n2=n2, io_layout=layout,
                                     batch_hint=batch * count, resident_stockham_pack=4)
                cfg = select_config(caps, spec)
                kernel = generate_kernel(spec, cfg, caps)
                self.assertEqual(cfg.exchange, "indexed_smem")
                blocks = (count + cfg.inner_pack - 1) // cfg.inner_pack
                self._launch(kernel, spec, inp, out, (blocks, batch, 1), count, n, n)
            self.assertLess(_max_rel_error(_unpack_complex_flat(dst, batch, n, n), expected), 2e-12)

    def test_fourstep_uses_the_plan_register_budget(self):
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True)
        for length, inner, layout, radices, pack in (
            (378, 900, "fourstep_row", "9x7x6", 2),
            (900, 378, "fourstep_col", "10x10x9", 1),
        ):
            spec = TransformSpec("leaf_c2c", length, dtype="complex128", n1=378, n2=900,
                                 io_layout=layout, batch_hint=inner, single_outer_batch=True,
                                 cooperative_register_budget=64)
            cfg = select_config(caps, spec)
            kernel = generate_kernel(spec, cfg, caps)
            self.assertIn(f"_f{radices}_", kernel.kernel_name)
            self.assertEqual((kernel.batch_per_block, kernel.num_warps), (pack, 2))

    def test_coalesced_fourstep_reuses_anchors_within_register_budget(self):
        caps = HardwareCapabilities(supports_tle_smem=True, multiprocessor_count=108,
                                    max_shared_memory_bytes=160 * 1024, register_file_bytes_per_thread=256)
        for length, inner, use_anchors in ((512, 768, True), (128, 128, False), (780, 768, False)):
            spec = TransformSpec("leaf_c2c", length, dtype="complex128", n1=length, n2=inner,
                                 io_layout="fourstep_row", batch_hint=inner, single_outer_batch=True)
            cfg = select_config(caps, spec)
            self.assertEqual(cfg.fourstep_twiddle, "table")
            self.assertEqual(cfg.reuse_fourstep_table, use_anchors)
        for length, use_anchors in ((504, True), (512, False)):
            spec = TransformSpec("leaf_c2c", length, dtype="complex128", n1=length, n2=640,
                                 io_layout="fourstep_row", batch_hint=64 * 640)
            self.assertEqual(select_config(caps, spec).reuse_fourstep_table, use_anchors)

    def test_wide_wave_coop_checkpoints_large_fp64_butterflies(self):
        n1, n2 = 2, 675
        n = n1 * n2
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True)
        values = _random_complex_batch(1, n)
        for direction in ("forward", "inverse"):
            with self.subTest(direction=direction):
                src = _pack_complex_flat(values, n)
                scratch, dst = [0.0] * (2 * n), [0.0] * (2 * n)
                for length, count, layout, inp, out in (
                    (n1, n2, "fourstep_row", src, scratch),
                    (n2, n1, "fourstep_col", scratch, dst),
                ):
                    spec = TransformSpec("leaf_c2c", length, direction, "complex128",
                                         n1=n1, n2=n2, io_layout=layout)
                    kernel = generate_kernel(spec, select_config(caps, spec), caps)
                    if layout == "fourstep_col":
                        self.assertIn("wr9 = tl.load", kernel.source)
                    blocks = (count + kernel.batch_per_block - 1) // kernel.batch_per_block
                    self._launch(kernel, spec, inp, out, (blocks, 1, 1), count, n, n)
                want = [_naive_dft_1d(values[0], direction)]
                self.assertLess(_max_rel_error(_unpack_complex_flat(dst, 1, n, n), want), 2e-12)

    def test_single_outer_batch_uses_adjusted_base_pointers(self):
        n1, n2 = 19, 24
        n = n1 * n2
        caps = HardwareCapabilities(supports_tle_smem=True)
        values = _random_complex_batch(1, n)
        src = _pack_complex_flat(values, n)
        scratch, dst = [0.0] * (2 * n), [0.0] * (2 * n)
        for length, count, layout, inp, out in (
            (n1, n2, "fourstep_row", src, scratch),
            (n2, n1, "fourstep_col", scratch, dst),
        ):
            spec = TransformSpec("leaf_c2c", length, "forward", "complex128",
                                 n1=n1, n2=n2, io_layout=layout, single_outer_batch=True)
            kernel = generate_kernel(spec, select_config(caps, spec), caps)
            self.assertNotIn("tl.program_id(1)", kernel.source)
            blocks = (count + kernel.batch_per_block - 1) // kernel.batch_per_block
            self._launch(kernel, spec, inp, out, (blocks, 1, 1), count, n + 31, n + 53)
        want = [_naive_dft_1d(values[0], "forward")]
        self.assertLess(_max_rel_error(_unpack_complex_flat(dst, 1, n, n), want), 2e-12)

    def test_real_forward_direct_stores_only_hermitian_half(self):
        n, batch = 210, 2
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True)
        spec = TransformSpec("leaf_c2c", n, "forward", "complex128",
                             real_boundary="packed_r2c_direct", batch_hint=batch)
        values = _random_complex_batch(batch, n)
        values = [[complex(z.real) for z in row] for row in values]
        expected = [_naive_dft_1d(row, "forward")[:n // 2 + 1] for row in values]
        cfg = select_config(caps, spec, overrides={"batch_pack": 1})
        kernel = generate_kernel(spec, cfg, caps)
        data = [z.real for row in values for z in row + [0j, 0j]]
        self._launch(kernel, spec, data, data, (batch, 1, 1), batch, n + 2, n // 2 + 1)
        got = _unpack_complex_flat(data, batch, n // 2 + 1, n // 2 + 1)
        self.assertLess(_max_rel_error(got, expected), 2e-12)

    def test_sparse_packed_real_uses_one_wave_per_transform(self):
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, multiprocessor_count=80)
        spec = TransformSpec("leaf_c2c", 91, real_boundary="packed_r2c", batch_hint=53)
        cfg = select_config(caps, spec)
        self.assertEqual((cfg.algorithm, cfg.batch_pack, cfg.num_warps), ("coop_smem", 1, 1))
        dense = select_config(caps, dataclasses.replace(spec, batch_hint=640))
        self.assertGreater(dense.batch_pack, 1)

    def test_pitched_packed_real_uses_dif_without_wave_gather(self):
        caps = HardwareCapabilities(
            warp_size=64, register_file_bytes_per_thread=256, multiprocessor_count=32,
            supports_packed_u64_io=True, supports_tle_smem=False, supports_wave_gather=False,
        )
        length = 8 * caps.warp_size
        lines = 8 * caps.multiprocessor_count
        pitch = 2 * (length + 1)
        spec = TransformSpec(
            "leaf_c2c", length, real_boundary="packed_r2c", batch_hint=lines,
            input_axis=AxisLayout(lines, pitch, lines * pitch),
            output_axis=AxisLayout(lines, lines, lines * (length + 1), transposed=True),
        )
        cfg = select_config(caps, spec)
        self.assertEqual((cfg.algorithm, cfg.real_boundary), ("dif_register", "packed_r2c"))

    def test_native_trig_removes_single_precision_packed_real_tables(self):
        caps = HardwareCapabilities(supports_fast_trig=True, supports_tle_smem=True)
        for length, direction, boundary in (
            (105, "forward", "packed_r2c"), (512, "forward", "packed_r2c"),
            (512, "inverse", "packed_c2r"),
        ):
            spec = TransformSpec("leaf_c2c", length, direction, real_boundary=boundary)
            cfg = select_config(caps, spec)
            generated = generate_kernel(spec, cfg, caps)
            self.assertEqual(cfg.twiddle_mode, "fast_trig")
            self.assertNotIn("roots_ptr", generated.metadata("kernel.py")["arg_names"])

    def test_long_real_forward_reuses_cta_exchange(self):
        caps = HardwareCapabilities(supports_tle_smem=True, supports_smem_swizzle=True)
        n = 1024
        spec = TransformSpec("leaf_c2c", n // 2, "forward", "complex128",
                             real_boundary="packed_r2c")
        values = [complex(math.sin(0.017 * j) + 0.3 * math.cos(0.038 * j)) for j in range(n)]
        expected = _naive_dft_1d(values, "forward")[:n // 2 + 1]
        for exchange in ("smem", "wave"):
            with self.subTest(exchange=exchange):
                cfg = select_config(caps, spec, overrides={
                    "algorithm": "coop_smem", "exchange": "tle_smem", "smem_buffers": 1,
                    "twiddle_mode": "table_recurrence", "real_pair_exchange": exchange,
                })
                self.assertEqual((cfg.algorithm, cfg.smem_buffers), ("coop_smem", 1))
                kernel = generate_kernel(spec, cfg, caps)
                self.assertEqual("tl.gather(" in kernel.source, exchange == "wave")
                in_place = [z.real for z in values] + [0.0, 0.0]
                self._launch(kernel, spec, in_place, in_place, (1, 1, 1), 1, n + 2, n // 2 + 1)
                self.assertLess(_max_rel_error(
                    _unpack_complex_flat(in_place, 1, n // 2 + 1, n // 2 + 1), [expected]
                ), 2e-12)

    def test_grouped_wave_inverse_matches_packed_real_oracle(self):
        caps = HardwareCapabilities(
            warp_size=64, multiprocessor_count=1, register_file_bytes_per_thread=128,
            supports_fast_trig=True, supports_tle_smem=True,
        )
        for half in (512, 1024):
            with self.subTest(half=half):
                spec = TransformSpec("leaf_c2c", half, "inverse", "complex64",
                                     batch_hint=2, real_boundary="packed_c2r")
                cfg = select_config(caps, spec)
                kernel = generate_kernel(spec, cfg, caps)
                self.assertEqual(cfg.algorithm, "wave_dif")
                self.assertEqual(cfg.num_warps, half // 256)
                half_spectrum = _random_complex_batch(2, half + 1, seed=527)
                expected = []
                for row in half_spectrum:
                    row[0], row[-1] = row[0].real, row[-1].real
                    full = row + [z.conjugate() for z in row[1:-1][::-1]]
                    expected.append(_naive_dft_1d(full, "inverse"))
                dist = 2 * half + 2
                for inplace in (False, True):
                    source = _pack_complex_flat(half_spectrum, half + 1)
                    output = source if inplace else [0.0] * len(source)
                    tail = output[2 * half:dist]
                    self._launch(kernel, spec, source, output, (2, 1, 1), 2, half + 1, dist)
                    actual = [output[b * dist:b * dist + 2 * half] for b in range(2)]
                    self.assertLess(_max_rel_error(actual, expected), 4e-6)
                    self.assertEqual(output[2 * half:dist], tail)

    def test_compact_stockham_tail_preserves_frequency_order(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    register_file_bytes_per_thread=256, supports_fast_trig=True,
                                    supports_wave_gather=True, supports_tle_smem=True)
        n, sentinel = 2048, 43.0
        for direction, sign in (("forward", -1), ("inverse", 1)):
            with self.subTest(direction=direction):
                spec = TransformSpec("leaf_c2c", n, direction, batch_hint=64)
                cfg = select_config(caps, spec)
                kernel = generate_kernel(spec, cfg, caps)
                self.assertIn("_compact_tail", kernel.kernel_name)
                data = _pack_complex_flat([[0j, 1 + 2j] + [0j] * (n - 2)], n) + [sentinel] * 4
                output = [sentinel] * (2 * n + 6)
                self._launch(kernel, spec, data, output, (2, 1, 1), 1, n + 2, n + 3)
                expected = [[(1 + 2j) * complex(math.cos(angle), math.sin(angle))
                             for angle in (sign * math.tau * k / n for k in range(n))]]
                actual = _unpack_complex_flat(output, 1, n, n + 3)
                self.assertLess(_max_rel_error(actual, expected), 4e-6)
                self.assertEqual(output[-6:], [sentinel] * 6)

    def test_wide_cooperative_leaf_guards_the_whole_row(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    max_threads_per_block=4096, max_shared_memory_bytes=131072,
                                    register_file_bytes_per_thread=256, supports_tle_smem=True,
                                    supports_fast_trig=True, supports_wave_gather=True)
        n, sentinel = 16384, 31.0
        spec = TransformSpec("leaf_c2c", n, batch_hint=32)
        kernel = generate_kernel(spec, select_config(caps, spec), caps)
        self.assertIn("_uniform_batch", kernel.kernel_name)
        data = _pack_complex_flat([[0j, 1 + 2j] + [0j] * (n - 2)], n) + [sentinel] * 4
        output = [sentinel] * (2 * n + 6)
        self._launch(kernel, spec, data, output, (2, 1, 1), 1, n + 2, n + 3)
        expected = [[(1 + 2j) * complex(math.cos(angle), math.sin(angle))
                     for angle in (-math.tau * k / n for k in range(n))]]
        self.assertLess(_max_rel_error(_unpack_complex_flat(output, 1, n, n + 3), expected), 4e-6)
        self.assertEqual(output[-6:], [sentinel] * 6)

    def test_disjoint_real_output_bands_respect_padded_distances(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    supports_fast_trig=True, supports_wave_gather=True,
                                    supports_packed_u64_io=True, register_file_bytes_per_thread=256)
        batch, sentinel = 3, 172.25
        for n in (210, 1024, 2048):
            with self.subTest(n=n):
                spec = TransformSpec("leaf_c2c", n, batch_hint=batch,
                                     real_boundary="packed_r2c_direct", disjoint_real_bands=True)
                kernel = generate_kernel(spec, select_config(caps, spec), caps)
                if n % caps.warp_size == 0:
                    folded_blocks = (caps.warp_size // 8) // 2 + 1
                    self.assertEqual(kernel.blocks_per_transform, folded_blocks)
                rows = [[z.real for z in row] for row in _random_complex_batch(batch, n)]
                bins = n // 2 + 1
                expected = [_naive_dft_1d(row, "forward")[:bins] for row in rows]
                in_dist, out_dist = n + 3, bins + 2
                data = [v for row in rows for v in (*row, sentinel, sentinel, sentinel)]
                output = [sentinel] * (batch * out_dist * 2)
                self._launch(kernel, spec, data, output, (batch * kernel.blocks_per_transform, 1, 1),
                             batch, in_dist, out_dist)
                actual = _unpack_complex_flat(output, batch, bins, out_dist)
                self.assertLess(_max_rel_error(actual, expected), 4e-6)
                for row in range(batch):
                    self.assertEqual(output[2 * (row * out_dist + bins):2 * (row + 1) * out_dist],
                                     [sentinel] * 4)

    def test_table_real_bands_keep_both_endpoints_and_padded_output(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=64,
                                    supports_tle_smem=True, supports_wave_gather=True,
                                    supports_fast_trig=False, register_file_bytes_per_thread=128)
        sentinel = 172.25
        for n, dtype in ((210, "complex128"), (1024, "complex64"), (1024, "complex128")):
            with self.subTest(n=n, dtype=dtype):
                spec = TransformSpec("leaf_c2c", n, dtype=dtype,
                                     real_boundary="packed_r2c_direct", disjoint_real_bands=True)
                kernel = generate_kernel(spec, select_config(caps, spec), caps)
                self.assertTrue(kernel.requires_root_table)
                self.assertGreater(kernel.blocks_per_transform, 1)
                empty = _SimPointer([])
                _run_simulated_kernel(kernel.source, kernel.kernel_name, (1, 1, 1),
                                      empty, empty, empty, 0, 0, 0)
                row = [z.real for z in _random_complex_batch(1, n)[0]]
                bins = n // 2 + 1
                output = [sentinel] * (2 * bins + 4)
                self._launch(kernel, spec, row, output, (kernel.blocks_per_transform, 1, 1),
                             1, n, bins + 2)
                expected = [_naive_dft_1d(row, "forward")[:bins]]
                tolerance = 4e-6 if dtype == "complex64" else 4e-11
                self.assertLess(_max_rel_error(_unpack_complex_flat(output, 1, bins, bins + 2), expected), tolerance)
                self.assertEqual(output[1], 0.0)
                self.assertEqual(output[2 * bins - 1], 0.0)
                self.assertEqual(output[-4:], [sentinel] * 4)

    def test_sparse_double_stockham_at_register_capacity(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=64,
                                    supports_tle_smem=True, supports_wave_gather=True,
                                    supports_fast_trig=False, register_file_bytes_per_thread=128)
        n = 2048
        for direction, sign in (("forward", -1), ("inverse", 1)):
            with self.subTest(direction=direction):
                spec = TransformSpec("leaf_c2c", n, direction, dtype="complex128")
                cfg = select_config(caps, spec)
                self.assertEqual((cfg.algorithm, cfg.stage_radices, cfg.num_warps),
                                 ("stockham_reg", (8, 8, 8, 4), 4))
                kernel = generate_kernel(spec, cfg, caps)
                data = _pack_complex_flat([[0j, 1 + 2j] + [0j] * (n - 2)], n)
                output = [0.0] * (2 * n)
                self._launch(kernel, spec, data, output, (1, 1, 1), 1, n, n)
                expected = [[(1 + 2j) * complex(math.cos(angle), math.sin(angle))
                             for angle in (sign * math.tau * k / n for k in range(n))]]
                self.assertLess(_max_rel_error(_unpack_complex_flat(output, 1, n, n), expected), 4e-12)

    def test_disjoint_complex_bands_cover_full_padded_spectrum(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    supports_fast_trig=True, supports_wave_gather=True,
                                    register_file_bytes_per_thread=256)
        sentinel = 72.0
        for n, (direction, sign) in itertools.product((1024, 2048), (("forward", -1), ("inverse", 1))):
            with self.subTest(n=n, direction=direction):
                spec = TransformSpec("leaf_c2c", n, direction, disjoint_complex_bands=True, single_band_row=True)
                kernel = generate_kernel(spec, select_config(caps, spec), caps)
                expected_blocks = n // (2 * caps.warp_size) if direction == "forward" else caps.warp_size // 8
                self.assertEqual(kernel.blocks_per_transform, expected_blocks)
                src = _pack_complex_flat([[0j, 1 + 2j] + [0j] * (n - 2)], n) + [sentinel] * 4
                dst = [sentinel] * (2 * n + 6)
                self._launch(kernel, spec, src, dst, (kernel.blocks_per_transform, 1, 1), 1, n + 2, n + 3)
                actual = _unpack_complex_flat(dst, 1, n, n + 3)
                expected = [[(1 + 2j) * complex(math.cos(a), math.sin(a))
                             for a in (sign * math.tau * k / n for k in range(n))]]
                self.assertLess(_max_rel_error(actual, expected), 4e-6)
                self.assertEqual(src[-4:], [sentinel] * 4)
                self.assertEqual(dst[-6:], [sentinel] * 6)

    def test_grouped_complex_bands_recombine_decimated_waves(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    supports_tle_smem=True, supports_fast_trig=True,
                                    register_file_bytes_per_thread=256)
        for n, (direction, sign) in itertools.product((1024, 2048), (("forward", -1), ("inverse", 1))):
            with self.subTest(n=n, direction=direction):
                spec = TransformSpec("leaf_c2c", n, direction, disjoint_complex_bands=True, single_band_row=True)
                cfg = select_config(caps, spec)
                self.assertEqual(cfg.num_warps, 4)
                kernel = generate_kernel(spec, cfg, caps)
                self.assertEqual(kernel.blocks_per_transform * cfg.num_warps * caps.warp_size, n)
                values = [0j] * n
                points = [(0, 1j), (5, 1 - 2j), (n // 2 + 2, 0.5j), (n - 1, -1)]
                for index, value in points:
                    values[index] = value
                src = _pack_complex_flat([values], n)
                dst = [3.0] * (2 * n + 6)
                grid = (kernel.blocks_per_transform, 1, 1)
                self._launch(kernel, spec, src, dst, grid, 1, n, n + 3)
                expected = [[sum(v * complex(math.cos(a), math.sin(a)) for j, v in points
                                 for a in [sign * math.tau * (j * k % n) / n]) for k in range(n)]]
                self.assertLess(_max_rel_error(_unpack_complex_flat(dst, 1, n, n + 3), expected), 4e-6)
                self.assertEqual(dst[-6:], [3.0] * 6)
                limited = dataclasses.replace(caps, max_threads_per_block=caps.warp_size)
                self.assertEqual(select_config(limited, spec).num_warps, 1)

    def test_dense_direct_real_subwaves_keep_partial_tiles_masked(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16, supports_fast_trig=True)
        n, batch = caps.warp_size // 4, 63
        bins = n // 2 + 1
        spec = TransformSpec("leaf_c2c", n, "inverse", batch_hint=batch, real_boundary="c2r_direct")
        cfg = select_config(caps, spec)
        self.assertEqual((cfg.algorithm, cfg.batch_pack), ("wave_dif", 32))
        kernel = generate_kernel(spec, cfg, caps)
        rows = _random_complex_batch(batch, bins, seed=21)
        for row in rows:
            row[0], row[-1] = row[0].real, row[-1].real
        expected = [_naive_dft_1d(row + [z.conjugate() for z in row[-2:0:-1]], "inverse") for row in rows]
        data = _pack_complex_flat(rows, bins)
        self._launch(kernel, spec, data, data, (2, 1, 1), batch, bins, 2 * bins)
        actual = [data[b * 2 * bins:b * 2 * bins + n] for b in range(batch)]
        self.assertLess(_max_rel_error(actual, expected), 4e-6)

    def test_packed_inverse_bands_store_interleaved_real_samples(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    supports_fast_trig=True, supports_wave_gather=True,
                                    register_file_bytes_per_thread=256)
        half, sentinel = 512, 46.5
        spec = TransformSpec("leaf_c2c", half, "inverse", "complex64",
                             real_boundary="packed_c2r", disjoint_real_bands=True, single_band_row=True)
        cfg = select_config(caps, spec)
        kernel = generate_kernel(spec, cfg, caps)
        self.assertEqual(cfg.algorithm, "real_band")
        self.assertEqual(kernel.blocks_per_transform, half // caps.warp_size)
        spectrum = _random_complex_batch(1, half + 1, seed=851)[0]
        spectrum[0], spectrum[-1] = spectrum[0].real, spectrum[-1].real
        full = spectrum + [sample.conjugate() for sample in spectrum[1:-1][::-1]]
        expected = _naive_dft_1d(full, "inverse")
        src = _pack_complex_flat([spectrum], half + 1) + [sentinel] * 4
        dst = [sentinel] * (2 * half + 4)
        self._launch(kernel, spec, src, dst, (kernel.blocks_per_transform, 1, 1), 1, half + 3, 2 * half + 4)
        self.assertLess(_max_rel_error([dst[:2 * half]], [expected]), 4e-6)
        self.assertEqual(src[-4:], [sentinel] * 4)
        self.assertEqual(dst[-4:], [sentinel] * 4)

    def test_direct_inverse_bands_with_multi_value_wave_tails(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    supports_fast_trig=True, supports_wave_gather=True,
                                    register_file_bytes_per_thread=256)
        n, sentinel = 2048, 36.25
        spec = TransformSpec("leaf_c2c", n, "inverse", "complex64",
                             real_boundary="c2r_direct", disjoint_real_bands=True, single_band_row=True)
        kernel = generate_kernel(spec, select_config(caps, spec), caps)
        self.assertEqual(kernel.blocks_per_transform, n // (4 * caps.warp_size))
        spectrum = [0j] * (n // 2 + 1)
        tones = ((13, 1 + 2j), (n // 4 + 1, -2 + 0.5j))
        for frequency, value in tones:
            spectrum[frequency] = value
        spectrum[0], spectrum[-1] = 3.0, -2.0
        src = _pack_complex_flat([spectrum], len(spectrum))
        dst = [sentinel] * (n + 4)
        self._launch(kernel, spec, src, dst, (kernel.blocks_per_transform, 1, 1), 1, len(spectrum), n + 4)
        expected = [
            3 - 2 * (-1) ** sample + 2 * sum(
                value.real * math.cos(math.tau * sample * frequency / n)
                - value.imag * math.sin(math.tau * sample * frequency / n)
                for frequency, value in tones
            )
            for sample in range(n)
        ]
        self.assertLess(_max_rel_error([dst[:n]], [expected]), 4e-6)
        self.assertEqual(dst[-4:], [sentinel] * 4)

    def test_shared_radix_two_finish_preserves_self_paired_bins_and_padding(self):
        caps = HardwareCapabilities(warp_size=64, multiprocessor_count=16,
                                    register_file_bytes_per_thread=256, max_shared_memory_bytes=131072,
                                    supports_tle_smem=True, supports_fast_trig=True)
        batch, sentinel = 2, 73.0
        for half in (512, 1024):
            n = 2 * half
            spec = TransformSpec("leaf_c2c", half, batch_hint=64, real_boundary="packed_r2c")
            cfg = select_config(caps, spec)
            kernel = generate_kernel(spec, cfg, caps)
            self.assertEqual(cfg.stage_radices[-1], 2)
            self.assertIn("_paired_tail", kernel.kernel_name)
            in_dist, out_dist = n + 4, half + 2
            for inplace in (False, True):
                with self.subTest(half=half, inplace=inplace):
                    src = [0.0] * (batch * in_dist)
                    for row in range(batch):
                        src[row * in_dist + row + 1] = 1.0
                        src[row * in_dist + n: (row + 1) * in_dist] = [sentinel] * 4
                    dst = src if inplace else [sentinel] * (batch * 2 * out_dist)
                    self._launch(kernel, spec, src, dst, (batch, 1, 1), batch, in_dist, out_dist)
                    actual = _unpack_complex_flat(dst, batch, half + 1, out_dist)
                    expected = [[complex(math.cos(a), math.sin(a)) for a in
                                 (-math.tau * (row + 1) * k / n for k in range(half + 1))]
                                for row in range(batch)]
                    self.assertLess(_max_rel_error(actual, expected), 4e-6)
                    for row in range(batch):
                        self.assertEqual(actual[row][0].imag, 0.0)
                        self.assertEqual(actual[row][-1].imag, 0.0)
                        self.assertEqual(dst[2 * ((row + 1) * out_dist - 1):2 * (row + 1) * out_dist],
                                         [sentinel, sentinel])

    def test_transposed_mixed_real_reflected_bank_borrow(self):
        caps = HardwareCapabilities(warp_size=64, supports_fp64=False, supports_tle_smem=True,
                                    max_shared_memory_bytes=128 * 1024)
        factors = (8, 8, 6)
        half = math.prod(factors)
        lines, pack = 9, 8
        pitch = 2 * (half + 1)
        spec = TransformSpec(
            "leaf_c2c", half, real_boundary="packed_r2c", factors=factors,
            resident_stockham_pack=pack, batch_hint=lines,
            input_axis=AxisLayout(lines, pitch, lines * pitch),
            output_axis=AxisLayout(lines, lines, lines * (half + 1), transposed=True),
        )
        cfg = select_config(caps, spec)
        kernel = generate_kernel(spec, cfg, caps)
        self.assertIn("idx = lane % 512", kernel.source)
        for other in (dataclasses.replace(caps, supports_fp64=True), dataclasses.replace(caps, warp_size=32)):
            control = generate_kernel(spec, select_config(other, spec), other)
            self.assertIn("idx = lane // 8", control.source)

        # A different impulse per row exposes an incorrect peer on either
        # side of each bank boundary, including the partial final pack.
        src = [0.0] * (lines * pitch)
        dst = [math.nan] * len(src)
        for row in range(lines):
            src[row * pitch + row + 1] = 1.0
        self._launch(kernel, spec, src, dst, (2, 1, 1), lines, pitch, half + 1)
        for k in range(half + 1):
            for row in range(lines):
                offset = 2 * (k * lines + row)
                phase = -math.pi * k * (row + 1) / half
                expected = complex(math.cos(phase), math.sin(phase))
                self.assertLess(abs(complex(*dst[offset:offset + 2]) - expected), 2e-6)

    def test_equal_footprint_prefers_flat_codelets(self):
        from flagfft_codegen.v2.config import choose_ct2d_split, SUPPORTED_CODELET_RADICES
        for n in (90, 150, 180):
            a, b = choose_ct2d_split(n)
            self.assertEqual(a * b, n)
            self.assertIn(a, SUPPORTED_CODELET_RADICES)
            self.assertIn(b, SUPPORTED_CODELET_RADICES)

    def test_equal_footprint_odd_digits_save_inter_axis_phase(self):
        from flagfft_codegen.v2.config import choose_ct2d_split

        for n in (75, 135, 225):
            a, b = choose_ct2d_split(n)
            self.assertEqual(a * b, n)
            if n == 225:
                # A coprime pair would double the register footprint.
                self.assertEqual((a, b), (15, 15))
            else:
                self.assertEqual(math.gcd(a, b), 1)

    def test_ct2d_single_column_grid_prefers_two_native_digits(self):
        from dataclasses import replace
        for n in (75, 135):
            single = TransformSpec("leaf_c2c", n, n1=256, n2=n,
                                   io_layout="fourstep_col", batch_hint=256)
            self.assertGreater(math.gcd(*single.ct2d_split()), 1)
            self.assertEqual(math.gcd(*replace(single, batch_hint=1024).ct2d_split()), 1)

    def test_dense_scalar_exchange_stays_within_register_budget(self):
        from dataclasses import replace
        from flagfft_codegen.v2.config import _fourstep_register_tile_fits
        caps = HardwareCapabilities(warp_size=32, supports_wave_gather=False, supports_tle_smem=False,
                                    supports_fast_trig=False, register_file_bytes_per_thread=128,
                                    multiprocessor_count=64, max_shared_memory_bytes=48 * 1024)
        for rows, columns in ((30, 48), (20, 36), (28, 60)):
            spec = TransformSpec("leaf_c2c", rows, n1=rows, n2=columns, dtype="complex128",
                                 io_layout="fourstep_row", batch_hint=columns * 96)
            full = select_config(caps, spec, mode="slice4")
            single = select_config(caps, replace(spec, batch_hint=columns), mode="slice4")
            self.assertGreater(full.inner_pack, single.inner_pack)
            self.assertLessEqual(full.num_warps, 8)
            self.assertTrue(_fourstep_register_tile_fits(caps, spec, full))
            self.assertTrue(generate_kernel(spec, full, caps).source)

    def test_short_packed_real_widens_underfilled_wave(self):
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, supports_fast_trig=True,
                                    supports_wave_gather=True, supports_packed_u64_io=True,
                                    register_file_bytes_per_thread=256, multiprocessor_count=16,
                                    max_shared_memory_bytes=128 * 1024)
        for half in (60, 72, 90):
            n = 2 * half
            row = [v.real for v in _random_complex_batch(1, n)[0]]
            data = row + [0.0, 0.0, 71.0, -71.0]
            for direction, boundary in (("forward", "packed_r2c"), ("inverse", "packed_c2r")):
                spec = TransformSpec("leaf_c2c", half, direction, "complex64", batch_hint=40,
                                     real_boundary=boundary)
                cfg = select_config(caps, spec, mode="slice2")
                self.assertEqual(math.prod(cfg.stage_radices), half)
                self.assertLessEqual(max(cfg.stage_radices), 6)
                self.assertEqual(cfg.block_size, caps.warp_size // 2)
                art = generate_kernel(spec, cfg, caps)
                if direction == "forward":
                    self._launch(art, spec, data, data, (1, 1, 1), 1, n + 4, half + 2)
                    spectrum = _unpack_complex_flat(data, 1, half + 1, half + 2)
                    expected = _naive_dft_1d(row, direction)[:half + 1]
                    self.assertLess(_max_rel_error(spectrum, [expected]), 3e-5)
                else:
                    self._launch(art, spec, data, data, (1, 1, 1), 1, half + 2, n + 4)
                    self.assertLess(_max_rel_error([data[:n]], [[x * n for x in row]]), 3e-5)
                self.assertEqual(data[-2:], [71.0, -71.0])

    def test_short_table_real_codelets_inplace(self):
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, supports_wave_gather=True,
                                    supports_fp64=True, register_file_bytes_per_thread=128,
                                    multiprocessor_count=60, max_shared_memory_bytes=64 * 1024)
        half = 3 * 5 * 6
        n, pitch = 2 * half, 2 * half + 4
        for hint, count in ((1, 1), (40, 3)):
            rows = [[x.real for x in row] for row in _random_complex_batch(count, n)]
            data = [v for row in rows for v in row + [0., 0., 77., -77.]]
            for direction, boundary in (("forward", "packed_r2c"), ("inverse", "packed_c2r")):
                spec = TransformSpec("leaf_c2c", half, direction, "complex128", batch_hint=hint,
                                     real_boundary=boundary)
                cfg = select_config(caps, spec, mode="slice2")
                self.assertEqual(cfg.stage_radices, (3, 5, 6) if cfg.batch_pack == 1 else (6, 5, 3))
                self.assertLessEqual(cfg.block_size * cfg.batch_pack, caps.warp_size)
                art = generate_kernel(spec, cfg, caps)
                grid = (math.ceil(count / cfg.batch_pack), 1, 1)
                if direction == "forward":
                    self._launch(art, spec, data, data, grid, count, pitch, pitch // 2)
                    expected = [_naive_dft_1d(row, direction)[:half + 1] for row in rows]
                    actual = _unpack_complex_flat(data, count, half + 1, pitch // 2)
                else:
                    self._launch(art, spec, data, data, grid, count, pitch // 2, pitch)
                    expected = [[n * v for v in row] for row in rows]
                    actual = [data[i:i + n] for i in range(0, len(data), pitch)]
                self.assertLess(_max_rel_error(actual, expected), 1e-9)
                for i in range(0, len(data), pitch):
                    self.assertEqual(data[i + n + 2:i + pitch], [77., -77.])

    def test_sparse_resident_real_limits_live_reflected_values(self):
        caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, supports_fast_trig=True,
                                    supports_wave_gather=True, supports_packed_u64_io=True,
                                    register_file_bytes_per_thread=256, max_shared_memory_bytes=64 * 1024)
        factors = (10, 6, 5)
        m = math.prod(factors)
        n = 2 * m
        row = [z.real for z in _random_complex_batch(1, n)[0]]
        data = row + [0., 0., -11., 11.]
        for direction, boundary in (("forward", "packed_r2c"), ("inverse", "packed_c2r")):
            spec = TransformSpec("leaf_c2c", m, direction, "complex64", factors=factors, batch_hint=1,
                                 resident_stockham_pack=1, real_boundary=boundary)
            cfg = select_config(caps, spec)
            self.assertEqual(cfg.stage_radices, (5, 5, 4, 3) if direction == "forward" else factors)
            self.assertEqual(select_config(caps, dataclasses.replace(spec, batch_hint=8)).stage_radices, factors)
            art = generate_kernel(spec, cfg, caps)
            if direction == "forward":
                self._launch(art, spec, data, data, (1, 1, 1), 1, n + 4, m + 2)
                expected = _naive_dft_1d(row, direction)[:m + 1]
                self.assertLess(_max_rel_error(_unpack_complex_flat(data, 1, m + 1, m + 2), [expected]), 3e-5)
            else:
                self._launch(art, spec, data, data, (1, 1, 1), 1, m + 2, n + 4)
                self.assertLess(_max_rel_error([data[:n]], [[x * n for x in row]]), 3e-5)
            self.assertEqual(data[-2:], [-11., 11.])

    def test_padded_mixed_real_pair_ownership(self):
        for explicit, dtype, factors in ((True, "complex64", (8, 8, 5)), (True, "complex64", (10, 6, 6)),
                                         (False, "complex64", (12, 6, 5)), (False, "complex128", (8, 8, 5))):
            caps = HardwareCapabilities(warp_size=64, supports_fp64=not explicit, supports_tle_smem=explicit,
                                        max_shared_memory_bytes=128 * 1024)
            half = math.prod(factors)
            n, batch = 2 * half, 2
            spec = TransformSpec("leaf_c2c", half, dtype=dtype, real_boundary="packed_r2c", factors=factors,
                                 resident_stockham_pack=1, batch_hint=batch)
            art = generate_kernel(spec, select_config(caps, spec), caps)
            self.assertIn("_paired_output", art.kernel_name)
            self.assertIn(f"(idx < {half // 2 + 1})", art.source)
            rows = [[x.real for x in row] for row in _random_complex_batch(batch, n)]
            expected = [_naive_dft_1d(row, "forward")[:half + 1] for row in rows]
            pitch = n + 4
            data = [word for row in rows for word in row + [0.0, 0.0, -99.0, 99.0]]
            self._launch(art, spec, data, data, (batch, 1, 1), batch, pitch, pitch // 2)
            result = _unpack_complex_flat(data, batch, half + 1, pitch // 2)
            self.assertLess(_max_rel_error(result, expected), 3e-5)
            for end in range(pitch, len(data) + 1, pitch):
                self.assertEqual(data[end - 2:end], [-99.0, 99.0])

    def test_mixed_column_exchange_masks_padded_digits_and_plane_tails(self):
        # A non-binary codelet between two vectorized banks keeps the
        # lane mask independent of the Hermitian row and its plane gap.
        n, width, pitch, pack = 320, 3, 5, 2
        planes = 3
        count = planes * width
        stride = n * pitch + 1
        axis = AxisLayout(width, pitch, stride, transposed=True)
        for explicit, direction in itertools.product((True, False), ("forward", "inverse")):
            alias = direction == "inverse"
            caps = HardwareCapabilities(
                warp_size=32 if explicit else 64, supports_tle_smem=explicit, supports_wave_gather=False,
                max_shared_memory_bytes=65536, register_file_bytes_per_thread=256,
            )
            spec = TransformSpec(
                "leaf_c2c", n, direction, "complex128", factors=(8, 5, 8), batch_hint=count,
                resident_stockham_pack=pack, mixed_plane_columns=True, input_axis=axis, output_axis=axis,
            )
            kernel = generate_kernel(spec, select_config(caps, spec), caps)
            if explicit:
                self.assertIn("tl.reshape(tl.load(", kernel.source)
            else:
                self.assertIn("tl.gather(", kernel.source)
            src = [0.0] * (2 * planes * stride)
            dst = src if alias else [0.0] * len(src)
            for line in range(count):
                base = line // width * stride + line % width
                src[2 * (base + (line + 1) * pitch)] = 1.0
            self._launch(kernel, spec, src, dst, ((count + pack - 1) // pack, 1, 1), count, pitch, pitch)
            for row, k in itertools.product(range(planes), range(n)):
                base = row * stride + k * pitch
                for col in range(width):
                    phase = math.tau * k * (row * width + col + 1) / n
                    expected = complex(math.cos(phase), math.sin(phase))
                    if direction == "forward":
                        expected = expected.conjugate()
                    pos = 2 * (base + col)
                    self.assertLess(abs(complex(*dst[pos:pos + 2]) - expected), 1e-11)
                self.assertEqual(dst[2 * (base + width):2 * (base + pitch)], [0.0] * (2 * (pitch - width)))

    def test_cooperative_binary_spectrum_roundtrip_preserves_spectrum_padding(self):
        caps = HardwareCapabilities(
            warp_size=32, supports_fp64=True, supports_tle_smem=True, supports_wave_gather=True,
            supports_fast_trig=True, supports_smem_swizzle=True, supports_packed_u64_io=True,
            max_shared_memory_bytes=163840, register_file_bytes_per_thread=256,
        )
        half, rows, batch = 256, 5, 3
        pitch, bins = 2 * half + 2, half + 1
        time = AxisLayout(rows, pitch, rows * pitch)
        spectrum = AxisLayout(rows, bins + 1, (bins + 1) * rows)
        count = rows * batch
        src = [0.0] * (batch * time.plane_pitch)
        scratch = [0.0] * (batch * spectrum.plane_pitch * 2)
        dst = [0.0] * len(src)
        for row in range(count):
            src[pitch * row + row] = 1.0 - 0.25 * row
        for inverse in (False, True):
            axis, out = (spectrum, time) if inverse else (time, spectrum)
            spec = TransformSpec(
                "leaf_c2c", half, "inverse" if inverse else "forward", "complex128",
                factors=(2,) * (half.bit_length() - 1), batch_hint=count, real_plane_edge=True,
                real_boundary="packed_c2r" if inverse else "packed_r2c", input_axis=axis, output_axis=out,
            )
            plan = select_config(caps, spec, mode="slice4")
            kernel = generate_kernel(spec, plan, caps)
            grid = ((count + plan.batch_pack - 1) // plan.batch_pack, 1, 1)
            source, target = (scratch, dst) if inverse else (src, scratch)
            self._launch(kernel, spec, source, target, grid, count, axis.row_pitch, out.row_pitch)
        for i, x in enumerate(src):
            self.assertLess(abs(dst[i] - 2 * half * x), 5e-10)
        for row in range(count):
            pos = 2 * (row * spectrum.row_pitch + bins)
            self.assertEqual(scratch[pos:pos + 2], [0.0, 0.0])

    def test_reflected_natural_rows_mask_the_padded_upper_half(self):
        caps = HardwareCapabilities(
            warp_size=64, supports_fast_trig=True, supports_tle_smem=True, supports_wave_gather=True,
            supports_smem_swizzle=True, supports_packed_u64_io=True,
            max_shared_memory_bytes=131072, register_file_bytes_per_thread=256,
        )
        half, width, planes = 384, 3, 2
        time_pitch, freq_pitch = 2 * half + 2, half + 1
        source = AxisLayout(width, time_pitch, time_pitch * width)
        target = AxisLayout(width, freq_pitch, freq_pitch * width)
        spec = TransformSpec(
            "leaf_c2c", half, "forward", "complex64", factors=(8, 8, 6), batch_hint=width * planes,
            real_plane_edge=True, real_boundary="packed_r2c", resident_stockham_pack=4,
            input_axis=source, output_axis=target,
        )
        cfg = select_config(caps, spec)
        kernel = generate_kernel(spec, cfg, caps)
        self.assertIn("_paired_output", kernel.kernel_name)
        count = width * planes
        data = [0.0] * (time_pitch * count)
        for i in range(count):
            data[time_pitch * i + i + 3] = i + 1
        self._launch(kernel, spec, data, data, (2, 1, 1), count, time_pitch, freq_pitch)
        for i, j in itertools.product(range(count), range(half + 1)):
            phase = -math.pi * (i + 3) * j / half
            expect = (i + 1) * complex(math.cos(phase), math.sin(phase))
            idx = time_pitch * i + 2 * j
            self.assertLess(abs(complex(*data[idx:idx + 2]) - expect), 2e-5)

    def test_natural_plane_row_keeps_the_register_tile_inside_the_wave_budget(self):
        caps = HardwareCapabilities(
            warp_size=64, supports_tle_smem=True, supports_wave_gather=True,
            supports_fast_trig=True, supports_smem_swizzle=True, supports_packed_u64_io=True,
            max_shared_memory_bytes=131072, register_file_bytes_per_thread=256,
        )
        n, rows = 512, 5
        pitch = n + 2
        axis = AxisLayout(rows, pitch, rows * pitch)
        spec = TransformSpec(
            "leaf_c2c", n, "forward", "complex64", batch_hint=rows,
            natural_plane_row=True, input_axis=axis, output_axis=axis,
        )
        cfg = select_config(caps, spec, mode="slice4")
        self.assertEqual(cfg.algorithm, "stockham_reg")
        self.assertGreater(cfg.batch_pack, 1)
        kernel = generate_kernel(spec, cfg, caps)
        data = [0.0] * (2 * axis.plane_pitch)
        for j in range(rows):
            data[2 * (j * pitch + j + 1)] = 1
        grid = ((rows + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
        self._launch(kernel, spec, data, data, grid, rows, pitch, pitch)
        for j, k in itertools.product(range(rows), range(n)):
            phase = -math.tau * k * (j + 1) / n
            offset = 2 * (j * pitch + k)
            expected = complex(math.cos(phase), math.sin(phase))
            self.assertLess(abs(complex(*data[offset:offset + 2]) - expected), 1e-5)
        for j in range(rows):
            self.assertEqual(data[2 * (j * pitch + n):2 * (j + 1) * pitch], [0.0] * 4)

    def test_odd_codelets_share_a_wave_between_pitched_terminal_lines(self):
        caps = HardwareCapabilities(
            warp_size=64, supports_tle_smem=True, supports_wave_gather=True,
            supports_fast_trig=True, supports_smem_swizzle=True, supports_packed_u64_io=True,
            max_shared_memory_bytes=131072, register_file_bytes_per_thread=256,
        )
        rows = 7
        for n in (80, 96, 144, 240):
            src_axis = AxisLayout(rows, rows, rows * n, transposed=True)
            dst_axis = AxisLayout(rows, rows + 1, (rows + 1) * n, transposed=True)
            spec = TransformSpec(
                "leaf_c2c", n, "inverse", "complex64", batch_hint=rows,
                compact_plane_axis=True, input_axis=src_axis, output_axis=dst_axis,
            )
            cfg = select_config(caps, spec, mode="slice4")
            self.assertEqual(cfg.algorithm, "wave_dif")
            self.assertGreater(cfg.batch_pack, 1)
            kernel = generate_kernel(spec, cfg, caps)
            src = [0.0] * (2 * src_axis.plane_pitch)
            dst = [0.0] * (2 * dst_axis.plane_pitch)
            for j in range(rows):
                src[2 * (j + (j + 1) * rows)] = 1
            grid = ((rows + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
            self._launch(kernel, spec, src, dst, grid, rows, src_axis.row_pitch, dst_axis.row_pitch)
            for k, j in itertools.product(range(n), range(rows)):
                phase = math.tau * k * (j + 1) / n
                idx = 2 * (k * dst_axis.row_pitch + j)
                expected = complex(math.cos(phase), math.sin(phase))
                self.assertLess(abs(complex(*dst[idx:idx + 2]) - expected), 1.0e-5)

    def test_wide_plane_columns_keep_masks_across_a_plane_boundary(self):
        caps = HardwareCapabilities(
            warp_size=64, supports_tle_smem=True, supports_wave_gather=True,
            supports_fast_trig=True, supports_smem_swizzle=True, supports_packed_u64_io=True,
            max_shared_memory_bytes=131072, register_file_bytes_per_thread=256,
        )
        width, planes = 9, 3
        count = width * planes
        for n, digits, inverse in ((512, (), False), (384, (8, 8, 6), True), (896, (16, 8, 7), False)):
            src_axis = AxisLayout(width, width, n * width + 1, transposed=True)
            dst_axis = AxisLayout(width, width + 3, n * (width + 3), transposed=True)
            spec = TransformSpec(
                "leaf_c2c", n, "inverse" if inverse else "forward", "complex64",
                batch_hint=count, factors=digits or (8, 8, 8),
                resident_stockham_pack=4 if digits else 0,
                mixed_plane_columns=True, input_axis=src_axis, output_axis=dst_axis,
            )
            cfg = select_config(caps, spec)
            self.assertGreater(cfg.batch_pack, 1)
            self.assertGreater(cfg.num_warps, 1)
            self.assertNotEqual(count % cfg.batch_pack, 0)
            kernel = generate_kernel(spec, cfg, caps)
            src = [0.0] * (2 * planes * src_axis.plane_pitch)
            dst = [0.0] * (2 * planes * dst_axis.plane_pitch)
            for row, col in itertools.product(range(planes), range(width)):
                digit = row * width + col + 1
                i = row * src_axis.plane_pitch + col + digit * src_axis.row_pitch
                src[2 * i:2 * i + 2] = [1.0, -0.25]
            grid = ((count + cfg.batch_pack - 1) // cfg.batch_pack, 1, 1)
            self._launch(kernel, spec, src, dst, grid, count, src_axis.row_pitch, dst_axis.row_pitch)
            for row, k in itertools.product(range(planes), range(n)):
                base = row * dst_axis.plane_pitch + k * dst_axis.row_pitch
                for col in range(width):
                    phase = (1 if inverse else -1) * math.tau * k * (row * width + col + 1) / n
                    expected = complex(1, -0.25) * complex(math.cos(phase), math.sin(phase))
                    pos = 2 * (base + col)
                    self.assertLess(abs(complex(*dst[pos:pos + 2]) - expected), 1e-5)
                self.assertEqual(dst[2 * (base + width):2 * (base + dst_axis.row_pitch)], [0.0] * 6)

    def test_sector_columns_span_odd_rows_and_a_partial_last_tile(self):
        length, planes = 256, 3
        for explicit, width, dtype in ((True, 13, "complex64"), (False, 13, "complex64"), (True, 8, "complex128")):
            pitch = width + 2
            count = width * planes
            stride = length * pitch + 1
            column = AxisLayout(width, pitch, stride, transposed=True)
            caps = HardwareCapabilities(
                warp_size=32 if explicit else 64, supports_tle_smem=explicit, supports_wave_gather=explicit,
                supports_fast_trig=explicit, supports_smem_swizzle=explicit, supports_packed_u64_io=True,
                max_shared_memory_bytes=65536, register_file_bytes_per_thread=256,
            )
            spec = TransformSpec(
                "leaf_c2c", length, "forward", dtype, factors=(8, 8, 4), batch_hint=count,
                mixed_plane_columns=True, input_axis=column, output_axis=column,
            )
            cfg = select_config(caps, spec)
            pack = cfg.batch_pack
            self.assertGreater(pack, 1)
            if width % pack:
                self.assertGreater(count % pack, 0)
            if dtype == "complex128":
                self.assertLessEqual(2 * max(cfg.stage_radices) * spec.complex_bytes,
                                     caps.register_file_bytes_per_thread)
            kernel = generate_kernel(spec, cfg, caps)
            src = [0.0] * (2 * planes * stride)
            dst = [0.0] * len(src)
            for line in range(count):
                base = line // width * stride + line % width
                src[2 * (base + (line + 3) * pitch)] = 1.0
            grid = ((count + pack - 1) // pack, 1, 1)
            self._launch(kernel, spec, src, dst, grid, count, pitch, pitch)
            for line, k in itertools.product(range(count), range(length)):
                offset = 2 * (line // width * stride + line % width + pitch * k)
                phase = -math.tau * k * (line + 3) / length
                expected = complex(math.cos(phase), math.sin(phase))
                self.assertLess(abs(complex(*dst[offset:offset + 2]) - expected), 1e-5)

    def test_resident_mixed_real_exchanges(self):
        # Exercise a non-binary digit at either end, including padding in
        # both the producer lane bank and the reflected Hermitian gather.
        factors = (8, 6, 6)
        m = math.prod(factors)
        n = 2 * m
        row = [v.real for v in _random_complex_batch(1, n)[0]]
        expected = _naive_dft_1d(row, "forward")[:m + 1]
        for explicit in (True, False):
            caps = HardwareCapabilities(warp_size=32, supports_tle_smem=explicit, supports_wave_gather=False)
            data = row + [0.0, 0.0]
            for direction, boundary, order in (
                ("forward", "packed_r2c", factors), ("inverse", "packed_c2r", factors[::-1])
            ):
                spec = TransformSpec("leaf_c2c", m, direction, "complex128", factors=order,
                                     resident_stockham_pack=1, real_boundary=boundary)
                cfg = select_config(caps, spec)
                self.assertEqual(cfg.exchange, "tle_smem" if explicit else "indexed_smem")
                self.assertGreater(cfg.num_warps, 1)
                art = generate_kernel(spec, cfg, caps)
                self.assertNotIn("_peer_idx", art.source)
                if direction == "forward":
                    self._launch(art, spec, data, data, (1, 1, 1), 1, n + 2, m + 1)
                    result = _unpack_complex_flat(data, 1, m + 1, m + 1)
                    self.assertLess(_max_rel_error(result, [expected]), 2e-11)
                else:
                    self._launch(art, spec, data, data, (1, 1, 1), 1, m + 1, n + 2)
                    self.assertLess(_max_rel_error([data[:n]], [[x * n for x in row]]), 2e-11)

    def test_packed_real_independent_oracles_and_padded_inplace(self):
        batch = 3
        for n, dtype, shared in itertools.product(
            (16, 30, 64, 210), ("complex64", "complex128"), (False, True)
        ):
            with self.subTest(n=n, dtype=dtype, shared=shared):
                m = n // 2
                caps = HardwareCapabilities(supports_tle_smem=shared)
                specs = [
                    TransformSpec("leaf_c2c", m, direction, dtype, batch_hint=batch,
                                  real_boundary=f"packed_{boundary}")
                    for direction, boundary in (("forward", "r2c"), ("inverse", "c2r"))
                ]
                fwd, inv = [generate_kernel(s, select_config(caps, s), caps) for s in specs]
                atol = 2e-6 if dtype == "complex64" else 2e-12
                rows = [[z.real for z in row] for row in _random_complex_batch(batch, n)]
                expected = [_naive_dft_1d(row, "forward")[:m + 1] for row in rows]
                half = _random_complex_batch(batch, m + 1, seed=987)
                for row in half:
                    row[0], row[m] = row[0].real, row[m].real
                full = [row + [z.conjugate() for z in row[1:m][::-1]] for row in half]
                inverse = [_naive_dft_1d(row, "inverse") for row in full]
                sentinel = 345.25
                for inplace in (False, True):
                    dist = n + 2 if inplace else n
                    x = [v for row in rows for v in (row + [sentinel] * (dist - n))]
                    out = x if inplace else [0.0] * (batch * (n + 2))
                    x.extend([sentinel, sentinel])
                    if out is not x:
                        out.extend([sentinel, sentinel])
                    blocks = (batch + fwd.batch_per_block - 1) // fwd.batch_per_block
                    self._launch(fwd, specs[0], x, out, (blocks, 1, 1), batch, dist, m + 1)
                    self.assertLess(_max_rel_error(
                        _unpack_complex_flat(out, batch, m + 1, m + 1), expected), atol)
                    self.assertEqual(out[-2:], [sentinel, sentinel])
                    for spectrum, oracle in (
                        (_pack_complex_flat(half, m + 1), inverse),
                        (out[:batch * (n + 2)], [[n * x for x in r] for r in rows]),
                    ):
                        spectrum.extend([sentinel, sentinel])
                        real = spectrum if inplace else [0.0] * (batch * dist) + [sentinel] * 2
                        pad = [real[b * dist + n:(b + 1) * dist] for b in range(batch)]
                        blocks = (batch + inv.batch_per_block - 1) // inv.batch_per_block
                        self._launch(inv, specs[1], spectrum, real, (blocks, 1, 1), batch, m + 1, dist)
                        result = [real[b * dist:b * dist + n] for b in range(batch)]
                        self.assertLess(_max_rel_error(result, oracle), atol)
                        self.assertEqual(real[-2:], [sentinel, sentinel])
                        self.assertEqual([real[b * dist + n:(b + 1) * dist]
                                          for b in range(batch)], pad)


if __name__ == "__main__":
    unittest.main()
