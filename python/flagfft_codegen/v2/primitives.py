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

from pathlib import Path
import re
from typing import Iterable

from .config import IoMode, OptimizationConfig, TransformSpec, TwiddleMode

_CODELET_DIR = Path(__file__).resolve().parent.parent / "codelet"
_CODELET_CALL_RE = re.compile(r"_fwd_rad(\d+)_b1\(")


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
        codelet_path = _CODELET_DIR / f"radix{radix}.py"
        if not codelet_path.exists():
            raise ValueError(f"missing portable radix codelet for radix={radix}")
        text = codelet_path.read_text()
        for match in _CODELET_CALL_RE.finditer(text):
            dep = int(match.group(1))
            if dep != radix:
                visit(dep)
        visiting.remove(radix)
        visited.add(radix)
        ordered.append(radix)

    for r in radices:
        visit(r)
    return ordered


def emit_module_header(cfg: OptimizationConfig, radices: Iterable[int] = ()) -> str:
    """Emit minimal, dialect-clean imports and required portable radix codelets."""
    lines = [
        "import triton",
        "import triton.language as tl",
    ]
    if cfg.twiddle_mode == "fast_trig":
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
        codelet_path = _CODELET_DIR / f"radix{radix}.py"
        codelet_lines = [
            line
            for line in codelet_path.read_text().splitlines()
            if not line.startswith("#")
        ]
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
) -> list[str]:
    """Emit a complex element load (interleaved float32/float64 or packed uint64)."""
    if io_mode == "packed_u64":
        if dtype != "complex64":
            raise ValueError("packed_u64 complex load requires complex64")
        u64_ptr = f"tl.cast({ptr_expr}, tl.pointer_type(tl.uint64))"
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

    if mask_expr is None:
        return [
            f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2, {r_expr})",
            f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2 + 1, {i_expr})",
        ]
    return [
        f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2, {r_expr}, mask={mask_expr})",
        f"{indent}tl.store({ptr_expr} + ({idx_expr}) * 2 + 1, {i_expr}, mask={mask_expr})",
    ]


def emit_smem_alloc(name: str, size: int, dtype: str) -> str:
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
    """Emit a natural-order call to the portable radix codelet ``codelet/radix{r}.py``.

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
    if arg_name in ("nbatch",):
        return "i32"
    if arg_name in ("in_dist", "out_dist", "span", "n0", "n1", "n2"):
        return "i64"
    return pointer_signature(spec.dtype)
