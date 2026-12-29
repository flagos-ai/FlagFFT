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

"""Portable leaf source with the historical pointer and FourStep layouts."""

from __future__ import annotations

import math
from textwrap import dedent

from ._compat_common import LeafPlan, lane_block_for


def _emit_leaf(plan: LeafPlan, axis: str = "", n1: int = 1, n2: int = 1) -> tuple[str, str]:
    n = plan.length
    if n < 1 or n1 < 1 or n2 < 1:
        raise ValueError("FFT lengths must be positive")
    if plan.direction not in ("forward", "inverse") or plan.dtype not in ("complex64", "complex128"):
        raise ValueError("invalid FFT direction or precision")
    block = lane_block_for(n)
    factors = "_".join(map(str, plan.factors))
    prefix = "ifft" if plan.direction == "inverse" else "fft"
    label = f"_l{plan.lanes}_b{lane_block_for(plan.lanes)}"
    if axis:
        name = f"four_step_{axis}_{prefix}_kernel_{factors}_n{n1}_{n2}{label}"
    else:
        name = f"{prefix}_kernel_{factors}{label}"

    fp64 = plan.dtype == "complex128"
    # The portable compatibility ABI uses the original generic packing and
    # twiddle placement. Production code generation uses V2 configuration.
    fused_row = n1 * n2 >= 1 << 18 and (fp64 or max(n1, n2) <= 1024)
    parameters = ["in_ptr"]
    if (axis == "col" and not fused_row) or (axis == "row" and fused_row and fp64):
        parameters.append("twiddle_ptr")
    parameters.append("out_ptr")
    for stage in range(1, len(plan.factors)):
        parameters.extend((f"tw{stage}_r_ptr", f"tw{stage}_i_ptr"))
    for radix in plan.generic_radices:
        parameters.extend((f"dft{radix}_r_ptr", f"dft{radix}_i_ptr"))
    parameters.append("nbatch")

    lanes = lane_block_for(plan.lanes)
    if axis:
        base_pack = 4 if (axis == "row" and n1 <= 512 and not fp64) or (
            axis == "col" and n1 >= 128 and n2 <= 1024 and not fp64
        ) or (fused_row and not fp64) else 1
        if base_pack == 1 and len(plan.factors) > 1 and fp64:
            base_pack = max(1, min(4, 256 // lanes, 131072 // (32 * max(1, plan.smem_size))))
        pack = 1 << (base_pack.bit_length() - 1)
        batch = "tl.program_id(1)"
        valid = f"(batch < nbatch) & (inner < {n2 if axis == 'row' else n1})"
    else:
        base_pack = max(1, 32 // lanes)
        if n <= 128 and (n > 8 or len(plan.factors) != 1):
            base_pack = min(4, base_pack)
        if len(plan.factors) > 1:
            bytes_per_fft = (32 if fp64 else 16) * (plan.smem_size + 1)
            base_pack = max(1, min(base_pack, 49152 // bytes_per_fft))
        pack = 1 << (base_pack.bit_length() - 1)
        batch = "inner"
        valid = "batch < nbatch"

    if axis == "row":
        src, dst = f"base + t * {n2} + inner", f"base + inner * {n1} + k"
    elif axis == "col":
        src, dst = f"base + t * {n1} + inner", f"base + k * {n1} + inner"
    else:
        src, dst = "base + t", "base + k"

    step = (2 if plan.direction == "inverse" else -2) * math.pi / n
    scalar = "tl.float64" if fp64 else "tl.float32"
    trig = "ld" if fp64 else "tl"
    distance = n1 * n2 if axis else n
    load_twiddle = ""
    if axis == "col" and not fused_row:
        load_twiddle = f"""
            tw = (t * {n1} + inner) * 2
            wr = tl.load(twiddle_ptr + tw, valid, 0.0)
            wi = tl.load(twiddle_ptr + tw + 1, valid, 0.0)
            xr, xi = xr * wr - xi * wi, xr * wi + xi * wr"""
    store_twiddle = ""
    if axis == "row" and fused_row:
        if fp64:
            store_twiddle = f"""
        tw = (inner * {n1} + k) * 2
        wr = tl.load(twiddle_ptr + tw, mask, 0.0)
        wi = tl.load(twiddle_ptr + tw + 1, mask, 0.0)
        real, imag = real * wr - imag * wi, real * wi + imag * wr"""
        else:
            store_twiddle = f"""
        angle = (inner * k).to(tl.float32) * {step / n2!r}
        wr, wi = tl.cos(angle), tl.sin(angle)
        real, imag = real * wr - imag * wi, real * wi + imag * wr"""

    source = dedent(f"""\
    @triton.jit
    def {name}({", ".join(parameters)}):
        inner = (tl.program_id(0) * {pack} + tl.arange(0, {pack}))[:, None]
        batch = {batch}
        valid = {valid}
        base = batch.to(tl.int64) * {distance}
        k = tl.arange(0, {block})[None, :]
        real = tl.full(({pack}, {block}), 0, {scalar})
        imag = tl.full(({pack}, {block}), 0, {scalar})
        for t in range({n}):
            src = ({src}) * 2
            xr = tl.load(in_ptr + src, valid, 0.0)
            xi = tl.load(in_ptr + src + 1, valid, 0.0){load_twiddle}
            angle = ((t * k.to(tl.int64)) % {n}).to({scalar}) * {step!r}
            c, s = {trig}.cos(angle), {trig}.sin(angle)
            real += xr * c - xi * s
            imag += xr * s + xi * c
        mask = valid & (k < {n})
        dst = ({dst}) * 2{store_twiddle}
        tl.store(out_ptr + dst, real, mask)
        tl.store(out_ptr + dst + 1, imag, mask)
    """)
    if trig == "ld":
        source = "from triton.language.extra import libdevice as ld\n\n" + source
    return name, source


def _build_leaf_kernel_source(plan: LeafPlan) -> tuple[str, str]:
    return _emit_leaf(plan)


def _build_four_step_row_kernel_source(plan: LeafPlan, n1: int, n2: int) -> tuple[str, str]:
    if plan.length != n1:
        raise ValueError(f"four-step row kernel length must equal n1: length={plan.length}, n1={n1}")
    return _emit_leaf(plan, "row", n1, n2)


def _build_four_step_col_kernel_source(plan: LeafPlan, n1: int, n2: int) -> tuple[str, str]:
    if plan.length != n2:
        raise ValueError(f"four-step col kernel length must equal n2: length={plan.length}, n2={n2}")
    return _emit_leaf(plan, "col", n1, n2)
