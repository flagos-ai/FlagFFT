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

"""Thin Triton primitive abstraction layer for FlagFFT V2.

All Triton dialect details (standard ``tl.*``, optional ``libdevice`` fast trig,
packed ``uint64`` complex64 IO, wave gather, and portable radix codelet imports)
are isolated here. Upper-level FFT emitters emit exclusively through these
helpers and never check vendor or backend names.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Iterable

from .config import (
    COMPOSITE_CODELET_AXES,
    IoMode,
    OptimizationConfig,
    TransformSpec,
    TwiddleMode,
    is_power_of_two,
)

_CODELET_DIR = Path(__file__).resolve().parent.parent / "codelet"
_CODELET_CALL_RE = re.compile(r"_fwd_rad(\d+)_b1\(")
_PAIRED_RADICES = (11, 13, 17, 19)


def _expand_codelet_radices(radices: Iterable[int]) -> list[int]:
    """Return topological list of radices including any transitive codelet dependencies."""
    ordered: list[int] = []
    visiting: set[int] = set()
    visited: set[int] = set()

    def visit(radix: int) -> None:
        if radix <= 1 or radix in visited:
            return
        if radix in visiting:
            raise ValueError(f"cyclic codelet dependency at radix={radix}")
        visiting.add(radix)
        if radix in COMPOSITE_CODELET_AXES:
            for dep in COMPOSITE_CODELET_AXES[radix]:
                visit(dep)
        elif radix not in _PAIRED_RADICES:
            codelet_path = _CODELET_DIR / f"radix{radix}.py"
            if not codelet_path.exists():
                raise ValueError(f"missing portable radix codelet for radix={radix}")
            for match in _CODELET_CALL_RE.finditer(codelet_path.read_text()):
                dep = int(match.group(1))
                if dep != radix:
                    visit(dep)
        visiting.remove(radix)
        visited.add(radix)
        ordered.append(radix)

    for r in radices:
        visit(r)
    return ordered


def _codelet_header(radix: int, real: list[str], imag: list[str]) -> list[str]:
    return ["@triton.jit", f"def _fwd_rad{radix}_b1({', '.join(real + imag)}):"]


def _paired_codelet(radix: int) -> list[str]:
    real, imag = ([f"{c}{j}" for j in range(radix)] for c in "ri")
    lines = _codelet_header(radix, real, imag)
    half = radix // 2
    for c in "ri":
        for j in range(1, half + 1):
            lines.extend([
                f"    {c}p{j} = {c}{j} + {c}{radix - j}",
                f"    {c}m{j} = {c}{j} - {c}{radix - j}",
            ])
        lines.append(f"    y{c}0 = " + " + ".join([f"{c}0", *(f"{c}p{j}" for j in range(1, half + 1))]))

    for k in range(1, half + 1):
        cosine = [math.cos(math.tau * (k * j % radix) / radix) for j in range(1, half + 1)]
        sine = [math.sin(math.tau * (k * j % radix) / radix) for j in range(1, half + 1)]
        for c in "ri":
            even = " + ".join(f"({coeff!r}) * {c}p{j}" for j, coeff in enumerate(cosine, 1))
            odd = " + ".join(f"({coeff!r}) * {c}m{j}" for j, coeff in enumerate(sine, 1))
            lines.extend([f"    even_{c} = {c}0 + ({even})", f"    odd_{c} = {odd}"])
        lines.extend([
            f"    yr{k}, yr{radix - k} = even_r + odd_i, even_r - odd_i",
            f"    yi{k}, yi{radix - k} = even_i - odd_r, even_i + odd_r",
        ])
    lines.append("    return " + ", ".join(f"y{v}" for v in real + imag))
    return lines


def _composite_codelet(radix: int) -> list[str]:
    a, b = COMPOSITE_CODELET_AXES[radix]
    coprime = math.gcd(a, b) == 1
    real, imag = ([f"{c}{j}" for j in range(radix)] for c in "ri")
    lines = _codelet_header(radix, real, imag)

    def index(ja: int, jb: int) -> int:
        if coprime:
            return (b * ja + a * jb) % radix
        return ja + a * jb

    for ja in range(a):
        indices = [index(ja, jb) for jb in range(b)]
        lines.extend(emit_codelet_call(
            "    ", b, "forward", [real[j] for j in indices], [imag[j] for j in indices],
        ))
    for kb in range(b):
        indices = [index(ja, kb) for ja in range(a)]
        rr, ii = [real[j] for j in indices], [imag[j] for j in indices]
        for ja in range(1, a):
            phase = -math.tau * ja * kb / radix
            if kb and not coprime:
                lines.append(
                    f"    {rr[ja]}, {ii[ja]} = _cmul({rr[ja]}, {ii[ja]}, "
                    f"{math.cos(phase)!r}, {math.sin(phase)!r})"
                )
        lines.extend(emit_codelet_call("    ", a, "forward", rr, ii))
    if coprime:
        order = [index(k % a, k % b) for k in range(radix)]
    else:
        order = [index(ka, kb) for ka in range(a) for kb in range(b)]
    lines.append("    return " + ", ".join(v[j] for v in (real, imag) for j in order))
    return lines


def emit_module_header(cfg: OptimizationConfig, radices: Iterable[int] = ()) -> str:
    """Emit minimal, dialect-clean imports and required portable radix codelets."""
    lines = [
        "import triton",
        "import triton.language as tl",
    ]
    if "fast_trig" in (cfg.twiddle_mode, cfg.fourstep_twiddle):
        lines.append("from triton.language.extra import libdevice as ld")
    if cfg.exchange == "tle_smem":
        lines.append("import triton.experimental.tle.language as tle")
    lines.append("")

    utils_path = _CODELET_DIR / "utils.py"
    if utils_path.exists():
        # Strip duplicate import headers inside codelet/utils.py to keep the
        # emitted module clean and minimal.
        util_body = [
            line
            for line in utils_path.read_text().splitlines()
            if not line.startswith(("import triton", "#"))
        ]
        lines.extend(util_body)
        lines.append("")

    for radix in _expand_codelet_radices(radices):
        if radix in _PAIRED_RADICES:
            codelet_lines = _paired_codelet(radix)
        elif radix in COMPOSITE_CODELET_AXES:
            codelet_lines = _composite_codelet(radix)
        else:
            codelet_path = _CODELET_DIR / f"radix{radix}.py"
            codelet_lines = [line for line in codelet_path.read_text().splitlines()
                             if not line.startswith("#")]
        lines.extend(codelet_lines)
        lines.append("")

    return "\n".join(lines).strip() + "\n\n"


def emit_complex_load(
    indent: str,
    *,
    io_mode: IoMode,
    dtype: str,
    ptr_expr: str,
    idx_expr: str,
    mask_expr: str | None,
    r_var: str,
    i_var: str,
    pair_var: str = "_pair",
    packed_ptr_expr: str | None = None,
) -> list[str]:
    """Emit a complex element load (interleaved float32/float64 or packed uint64)."""
    if io_mode == "packed_u64":
        if dtype != "complex64":
            raise ValueError("packed_u64 complex load requires complex64")
        u64_ptr = packed_ptr_expr or f"tl.cast({ptr_expr}, tl.pointer_type(tl.uint64))"
        if mask_expr is None:
            load_stmt = f"{indent}{pair_var} = tl.load({u64_ptr} + ({idx_expr}))"
        else:
            load_stmt = (
                f"{indent}{pair_var} = tl.load({u64_ptr} + ({idx_expr}), "
                f"mask={mask_expr}, other=0)"
            )
        return [
            load_stmt,
            f"{indent}{r_var} = tl.cast(tl.cast({pair_var}, tl.uint32), tl.float32, bitcast=True)",
            f"{indent}{i_var} = tl.cast(tl.cast({pair_var} >> 32, tl.uint32), tl.float32, bitcast=True)",
        ]

    if io_mode == "interleaved_pair":
        addr = f"tl.expand_dims(({idx_expr}) * 2, -1) + tl.arange(0, 2)"
        mask = "" if mask_expr is None else f", mask=tl.expand_dims({mask_expr}, -1), other=0.0"
        return [f"{indent}{r_var}, {i_var} = tl.split(tl.load({ptr_expr} + {addr}{mask}))"]

    zero = "0.0"
    if mask_expr is None:
        return [
            f"{indent}{r_var} = tl.load({ptr_expr} + ({idx_expr}) * 2)",
            f"{indent}{i_var} = tl.load({ptr_expr} + ({idx_expr}) * 2 + 1)",
        ]
    return [
        f"{indent}{r_var} = tl.load({ptr_expr} + ({idx_expr}) * 2, mask={mask_expr}, other={zero})",
        f"{indent}{i_var} = tl.load({ptr_expr} + ({idx_expr}) * 2 + 1, mask={mask_expr}, other={zero})",
    ]


def emit_complex_store(
    indent: str,
    *,
    io_mode: IoMode,
    dtype: str,
    ptr_expr: str,
    idx_expr: str,
    mask_expr: str | None,
    r_expr: str,
    i_expr: str,
    tmp_prefix: str = "_st",
) -> list[str]:
    """Emit a complex element store (interleaved float32/float64 or packed uint64)."""
    if io_mode == "packed_u64":
        if dtype != "complex64":
            raise ValueError("packed_u64 complex store requires complex64")
        u64_ptr = f"tl.cast({ptr_expr}, tl.pointer_type(tl.uint64))"
        lo = f"{tmp_prefix}_lo"
        hi = f"{tmp_prefix}_hi"
        packed = f"{lo} | ({hi} << 32)"
        store_stmt = (
            f"{indent}tl.store({u64_ptr} + ({idx_expr}), {packed})"
            if mask_expr is None
            else f"{indent}tl.store({u64_ptr} + ({idx_expr}), {packed}, mask={mask_expr})"
        )
        return [
            f"{indent}{lo} = tl.cast(tl.cast({r_expr}, tl.uint32, bitcast=True), tl.uint64)",
            f"{indent}{hi} = tl.cast(tl.cast({i_expr}, tl.uint32, bitcast=True), tl.uint64)",
            store_stmt,
        ]

    if io_mode == "interleaved_pair":
        addr = f"tl.expand_dims(({idx_expr}) * 2, -1) + tl.arange(0, 2)"
        mask = "" if mask_expr is None else f", mask=tl.expand_dims({mask_expr}, -1)"
        return [f"{indent}tl.store({ptr_expr} + {addr}, tl.join({r_expr}, {i_expr}){mask})"]

    if mask_expr is None:
        return [
            f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2, {r_expr})",
            f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2 + 1, {i_expr})",
        ]
    return [
        f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2, {r_expr}, mask={mask_expr})",
        f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2 + 1, {i_expr}, mask={mask_expr})",
    ]


def join_register_bank(values: list[str]) -> str:
    """Join a power-of-two register bank in natural digit order."""
    if len(values) == 1:
        return values[0]
    return f"tl.join({join_register_bank(values[::2])}, {join_register_bank(values[1::2])})"


def emit_smem_bank_store(lines, buffer, values, index, lanes, mask):
    """Issue one shared store for the entire disjoint butterfly bank."""
    shape = (lanes, len(values))
    bank = f"tl.reshape({join_register_bank(values)}, {shape})"
    lines.append(f"    tl.store({smem_ptr(buffer, index)}, {bank}, mask={mask}[:, None])")


def emit_smem_alloc(name: str, size: int, dtype: str) -> str:
    if not is_power_of_two(size):
        raise ValueError(f"shared-memory allocation requires a power-of-two extent, got {size}")
    return (
        f"    {name} = tle.gpu.alloc([{size}], dtype={dtype}, layout=None, "
        "scope=tle.gpu.smem, nv_mma_shared_layout=False)"
    )


def smem_ptr(buffer: str, index: str) -> str:
    return f"tle.gpu.local_ptr({buffer}, ({index},))"


def emit_smem_barrier() -> str:
    return "    tl.debug_barrier()"



def phase_angle(index_expr: str, step: str, dtype: str) -> str:
    """Convert an integer phase index before the first floating-point product."""
    index = f"({index_expr}).to(tl.float64)" if dtype == "complex128" else f"({index_expr})"
    return f"{index} * {step}"


def emit_trig(
    indent: str,
    *,
    twiddle_mode: TwiddleMode,
    dtype: str,
    angle_expr: str,
    cos_var: str,
    sin_var: str,
) -> list[str]:
    """Emit cosine/sine evaluation through the selected math primitive."""
    if twiddle_mode == "fast_trig" and dtype == "complex64":
        return [
            f"{indent}{cos_var} = ld.fast_cosf({angle_expr})",
            f"{indent}{sin_var} = ld.fast_sinf({angle_expr})",
        ]
    # FP64 phase construction already converted the index before multiplication.
    angle = angle_expr if dtype == "complex128" else f"({angle_expr}).to(tl.float32)"
    return [
        f"{indent}{cos_var} = tl.cos({angle})",
        f"{indent}{sin_var} = tl.sin({angle})",
    ]


_RADIX16_BITREV_ORDER: tuple[int, ...] = (
    0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15
)


def emit_codelet_call(
    indent: str,
    radix: int,
    direction: str,
    r_vars: list[str],
    i_vars: list[str],
    *,
    out_r_vars: list[str] | None = None,
    out_i_vars: list[str] | None = None,
) -> list[str]:
    """Emit a natural-order call to a portable radix codelet.

    Portable codelets implement ``_fwd_rad{r}_b1``; inverse transforms reuse the
    same forward codelet via the exact identity ``IFFT(r + j*i) = swap(FFT(i + j*r))``.
    Note that ``codelet/radix16.py`` takes bit-reversed inputs and returns
    interleaved ``(r0, i0, ..., r15, i15)`` outputs, which this helper adapts
    transparently so all callers work purely in natural order.
    """
    if len(r_vars) != radix or len(i_vars) != radix:
        raise ValueError(f"expected {radix} real/imag vars, got {len(r_vars)}/{len(i_vars)}")
    dst_r = r_vars if out_r_vars is None else out_r_vars
    dst_i = i_vars if out_i_vars is None else out_i_vars
    if radix == 1:
        if dst_r is r_vars and dst_i is i_vars:
            return []
        return [f"{indent}{dst_r[0]}, {dst_i[0]} = {r_vars[0]}, {i_vars[0]}"]
    fn = f"_fwd_rad{radix}_b1"
    if radix == 16:
        ord_r = [r_vars[idx] for idx in _RADIX16_BITREV_ORDER]
        ord_i = [i_vars[idx] for idx in _RADIX16_BITREV_ORDER]
        if direction == "inverse":
            args = ", ".join(ord_i + ord_r)
            lhs = ", ".join(dst_i + dst_r)
        else:
            args = ", ".join(ord_r + ord_i)
            lhs = ", ".join(dst_r + dst_i)
        return [f"{indent}{lhs} = {fn}({args})"]
    if direction == "inverse":
        args = ", ".join(i_vars + r_vars)
        lhs = ", ".join(dst_i + dst_r)
    else:
        args = ", ".join(r_vars + i_vars)
        lhs = ", ".join(dst_r + dst_i)
    return [f"{indent}{lhs} = {fn}({args})"]


def pointer_signature(dtype: str) -> str:
    return "*fp64:16" if dtype == "complex128" else "*fp32:16"


def arg_signature(arg_name: str, spec: TransformSpec) -> str:
    if arg_name == "completion_ptr":
        return "*u64"
    if arg_name in ("nbatch", "non_aliasing"):
        return "i32"
    if arg_name in ("in_dist", "out_dist", "span", "n0", "n1", "n2", "expected"):
        return "i64"
    return pointer_signature(spec.dtype)
