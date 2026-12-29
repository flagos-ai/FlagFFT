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

"""Fused DirectDFT and Bluestein FFT kernels for the Slice 3 route."""

from dataclasses import replace
import math

from .config import (
    OptimizationConfig,
    TransformSpec,
    VECTOR_DIF_SECTOR_WORDS,
    has_large_exchange_tiles,
    natural_bluestein_row,
    next_power_of_two,
    prime_cooperative_radices,
    supports_sector_stockham,
    vector_local_elements,
)
from .primitives import (
    emit_codelet_call,
    emit_complex_load,
    emit_complex_store,
    emit_smem_alloc,
    emit_smem_barrier,
    emit_trig,
    smem_ptr,
)


def _frequency(factors, index):
    """Natural frequency of a register at the end of the forward DIF."""
    bits_left = sum(radix.bit_length() - 1 for radix in factors)
    shift = 0
    terms = []
    for radix in factors:
        bits = radix.bit_length() - 1
        bits_left -= bits
        terms.append(f"((({index} >> {bits_left}) & {radix - 1}) << {shift})")
        shift += bits
    return " | ".join(terms)


def _load(lines, spec, cfg, ptr, idx, mask, real, imag):
    lines.extend(
        emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr=ptr,
            idx_expr=idx, mask_expr=mask, r_var=real, i_var=imag, pair_var=f"_{real}_pair",
        )
    )


def _store(lines, spec, cfg, ptr, idx, mask, real, imag):
    lines.extend(
        emit_complex_store(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr=ptr,
            idx_expr=idx, mask_expr=mask, r_expr=real, i_expr=imag, tmp_prefix="_out",
        )
    )


def _axis_address(layout, index, distance):
    if layout:
        return f"{layout.base('batch')} + {layout.offset(index)}"
    return f"batch * {distance} + {index}"


def _load_input(lines, spec, cfg, index, mask):
    if spec.prime_io == "real_forward":
        if spec.prime_real_pair:
            lines.extend([
                f"    real = tl.load(in_ptr + 2 * batch * in_dist + {index}, {mask}, other=0)",
                f"    imag = tl.load(in_ptr + (2 * batch + 1) * in_dist + {index}, "
                f"({mask}) & (2 * batch + 1 < nbatch), other=0)",
            ])
        else:
            lines.extend([
                f"    real = tl.load(in_ptr + {_axis_address(spec.input_axis, index, 'in_dist')}, {mask}, other=0)",
                f"    imag = tl.full(real.shape, 0, {spec.real_dtype_str})",
            ])
    elif spec.prime_io == "real_inverse":
        n = spec.length
        lines.extend([
            f"    reflect = {index} > {n // 2}",
            f"    compact_k = tl.where(reflect, {n} - {index}, {index})",
        ])
        offset = "2 * batch * in_dist + compact_k" if spec.prime_real_pair else _axis_address(
            spec.input_axis, "compact_k", "in_dist")
        _load(lines, spec, cfg, "in_ptr", offset, mask, "real", "imag")
        endpoints = "compact_k == 0" if n % 2 else f"(compact_k == 0) | (compact_k == {n // 2})"
        lines.append(f"    imag = tl.where({endpoints}, 0.0, tl.where(reflect, -imag, imag))")
        if spec.prime_real_pair:
            _load(lines, spec, cfg, "in_ptr", "(2 * batch + 1) * in_dist + compact_k",
                  f"({mask}) & (2 * batch + 1 < nbatch)", "second_r", "second_i")
            lines.extend([
                f"    second_i = tl.where({endpoints}, 0.0, tl.where(reflect, -second_i, second_i))",
                "    real, imag = real - second_i, imag + second_r",
            ])
    else:
        _load(lines, spec, cfg, "in_ptr", _axis_address(spec.input_axis, index, "in_dist"), mask, "real", "imag")


def _store_output(lines, spec, cfg, index, valid):
    extent = spec.length // 2 + 1 if spec.prime_io == "real_forward" else spec.length
    mask = f"({valid}) & ({index} < {extent})"
    dest = _axis_address(spec.output_axis, index, "out_dist")
    if spec.prime_real_pair and spec.prime_io == "real_forward":
        _store(lines, spec, cfg, "out_ptr", dest, f"({valid}) & ({index} < {spec.length})", "real", "imag")
    elif spec.prime_real_pair:
        lines.extend([
            f"    tl.store(out_ptr + 2 * batch * out_dist + {index}, real, {mask})",
            f"    tl.store(out_ptr + (2 * batch + 1) * out_dist + {index}, imag, ({mask}) & (2 * batch + 1 < nbatch))",
        ])
    elif spec.prime_io == "real_inverse":
        lines.append(f"    tl.store(out_ptr + {dest}, real, {mask})")
    else:
        if spec.prime_io == "real_forward":
            endpoints = f"{index} == 0"
            if spec.length % 2 == 0:
                endpoints = f"({endpoints}) | ({index} == {spec.length // 2})"
            lines.append(f"    imag = tl.where({endpoints}, 0.0, imag)")
        _store(lines, spec, cfg, "out_ptr", dest, mask, "real", "imag")


def emit_prime_pair_unpack(spec, cfg):
    n = spec.length
    block = cfg.block_size
    name = f"v2_prime_pair_unpack_n{n}_b{block}_{spec.dtype_suffix}"
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    k = tl.program_id(0) * {block} + tl.arange(0, {block})",
        f"    valid = k < {n // 2 + 1}",
        "    src = batch * in_dist",
    ]
    _load(lines, spec, cfg, "in_ptr", "src + k", "valid", "r", "i")
    _load(lines, spec, cfg, "in_ptr", f"src + tl.where(k == 0, 0, {n} - k)", "valid", "pr", "pi")
    lines.extend([
        "    first_r = 0.5 * (r + pr)",
        "    first_i = 0.5 * (i - pi)",
        "    second_r = 0.5 * (i + pi)",
        "    second_i = 0.5 * (pr - r)",
    ])
    _store(lines, spec, cfg, "out_ptr", "2 * batch * out_dist + k", "valid", "first_r", "first_i")
    _store(lines, spec, cfg, "out_ptr", "(2 * batch + 1) * out_dist + k",
           "valid & (2 * batch + 1 < nbatch)", "second_r", "second_i")
    return name, "\n".join(lines) + "\n", params, ()


def _natural_register_order(lines, factors, axis):
    order = tuple(reversed(range(len(factors))))
    for value in ("real", "imag"):
        lines.append(
            f"    {value} = tl.reshape(tl.permute(tl.reshape({value}, {factors}), {order}), (1, {axis}))"
        )


def _inverse_stages(lines, spec, cfg, factors, split, join):
    """Apply the adjoint of the forward DIF directly in its digit order."""
    n, pack = spec.prime_axis, cfg.batch_pack
    groups = n
    for radix in reversed(factors):
        groups //= radix
        width = n // (radix * groups)
        rows = pack * groups
        tail = "2, 2" if radix == 4 else "2"
        for part, src in (("r", "real"), ("i", "imag")):
            lines.append(
                f"    _g = tl.reshape(tl.permute(tl.reshape({src}, ({rows}, {radix}, {width})),"
                f" (0, 2, 1)), ({rows}, {width}, {tail}))"
            )
            lines.extend(split("    ", "_g", [f"x{j}{part}" for j in range(radix)], radix))
        if width > 1:
            lines.append(f"    q = tl.arange(0, {width})[None, :]")
            for j in range(1, radix):
                _load(lines, spec, cfg, "roots_ptr", f"q * {groups * j}", None, "wr", "wi")
                lines.append(f"    x{j}r, x{j}i = _cmul(x{j}r, x{j}i, wr, -wi)")
        if radix == 4:
            lines.append("    " + ", ".join(f"y{j}{p}" for p in ("r", "i") for j in range(4))
                         + " = _prime_inverse4("
                         + ", ".join(f"x{j}{p}" for p in ("r", "i") for j in range(4)) + ")")
        else:
            lines.extend([
                "    y0r, y1r = x0r + x1r, x0r - x1r",
                "    y0i, y1i = x0i + x1i, x0i - x1i",
            ])
        for part, dst in (("r", "real"), ("i", "imag")):
            joined = join([f"y{j}{part}" for j in range(radix)], radix)
            lines.append(
                f"    {dst} = tl.reshape(tl.permute(tl.reshape({joined},"
                f" ({rows}, {width}, {radix})), (0, 2, 1)), ({pack}, {n}))"
            )


_INVERSE4 = """
@triton.jit
def _prime_inverse4(ar, br, cr, dr, ai, bi, ci, di):
    e0r, e0i = ar + cr, ai + ci
    e1r, e1i = ar - cr, ai - ci
    o0r, o0i = br + dr, bi + di
    o1r, o1i = br - dr, bi - di
    return (e0r + o0r, e1r - o1i, e0r - o0r, e1r + o1i,
            e0i + o0i, e1i + o1r, e0i - o0i, e1i - o1r)

"""


def _constant_tile(values: list[float], dtype: str) -> str:
    if len(values) == 1:
        return f"tl.full((), {values[0]!r}, {dtype})"
    left = _constant_tile(values[::2], dtype)
    right = _constant_tile(values[1::2], dtype)
    return f"tl.join({left}, {right})"


def _emit_paired_direct(spec, cfg, name):
    """Reduce symmetric input pairs using one exact DFT root per pair."""
    n, pack = spec.length, cfg.batch_pack
    half = n // 2 + 1
    width = 1 << (half - 1).bit_length()
    real_in = spec.prime_io == "real_forward"
    real_out = spec.prime_io == "real_inverse"
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        f"    batch = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]",
        f"    j = tl.arange(0, {width})[None, :]",
        "    valid = batch < nbatch",
        f"    input_mask = valid & (j < {half})",
        f"    paired = (j > 0) & (j < {n} - j)",
    ]
    if spec.input_axis:
        address = _axis_address(spec.input_axis, "j", "in_dist")
        peer = _axis_address(spec.input_axis, f"{n} - j", "in_dist")
    else:
        lines.append("    base = batch * in_dist")
        address, peer = "base + j", f"base + {n} - j"
    if real_in:
        lines.extend([
            f"    ar = tl.load(in_ptr + {address}, input_mask, other=0)",
            f"    br = tl.load(in_ptr + ({peer}), input_mask & paired, other=0)",
            "    cr, dr = ar + br, ar - br",
        ])
    else:
        _load(lines, spec, cfg, "in_ptr", address, "input_mask", "ar", "ai")
        if real_out:
            lines.extend([
                "    cr = tl.where(paired, 2.0 * ar, ar)",
                "    di = tl.where(paired, 2.0 * ai, 0.0)",
            ])
        else:
            _load(lines, spec, cfg, "in_ptr", peer, "input_mask & paired", "br", "bi")
            lines.extend(["    cr, dr = ar + br, ar - br", "    ci, di = ai + bi, ai - bi"])

    out_count = width
    lines.extend([
        f"    out = tl.arange(0, {out_count})[None, :]",
        f"    phase = (tl.trans(out) * j) % {n}",
        f"    reflect = phase > {n // 2}",
    ])
    sign = 1 if spec.direction == "inverse" else -1
    if cfg.twiddle_mode == "compute":
        lines.extend([
            f"    signed_phase = tl.where(reflect, phase - {n}, phase)",
            f"    angle = signed_phase.to(tl.float32) * {sign * math.tau / n!r}",
            "    wr = tl.cos(angle)[None, :, :]",
            "    wi = tl.sin(angle)[None, :, :]",
        ])
    else:
        lines.append(f"    phase = tl.where(reflect, {n} - phase, phase)")
        angles = [sign * math.tau * k / n for k in range(width)]
        for root, fn in (("root_r", math.cos), ("root_i", math.sin)):
            values = [fn(angle) for angle in angles]
            literal = _constant_tile(values, spec.real_dtype_str)
            lines.append(f"    {root} = tl.reshape({literal}, ({width},))")
        lines.extend([
            f"    wr = tl.gather(tl.broadcast_to(root_r[None, :], ({out_count}, {width})), phase, axis=1)",
            f"    wi = tl.gather(tl.broadcast_to(root_i[None, :], ({out_count}, {width})), phase, axis=1)",
            "    wr = wr[None, :, :]",
            "    wi = tl.where(reflect, -wi, wi)[None, :, :]",
        ])
    primary = f"valid & (out < {half})"
    if real_in:
        lines.extend([
            "    real = tl.sum(cr[:, None, :] * wr, 2)",
            "    imag = tl.sum(dr[:, None, :] * wi, 2)",
        ])
        if cfg.num_warps > 1:
            lines.append(emit_smem_barrier())
        _store_output(lines, spec, cfg, "out", primary)
    else:
        lines.extend([
            "    even_r = tl.sum(cr[:, None, :] * wr, 2)",
            "    odd_i = tl.sum(di[:, None, :] * wi, 2)",
        ])
        if not real_out:
            lines.extend([
                "    even_i = tl.sum(ci[:, None, :] * wr, 2)",
                "    odd_r = tl.sum(dr[:, None, :] * wi, 2)",
            ])
        if cfg.num_warps > 1:
            # Other waves may still read the same input when the edges alias.
            lines.append(emit_smem_barrier())
        lines.append("    real = even_r - odd_i")
        if not real_out:
            lines.append("    imag = even_i + odd_r")
        _store_output(lines, spec, cfg, "out", primary)
        lines.append(f"    mirror = {n} - out")
        lines.append("    real = even_r + odd_i")
        if not real_out:
            lines.append("    imag = even_i - odd_r")
        _store_output(lines, spec, cfg, "mirror", "valid & (out > 0) & (out < mirror)")
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_direct(spec, name):
    n, width = spec.length, spec.prime_axis
    sign = 1 if spec.direction == "inverse" else -1
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        "    row = tl.program_id(0).to(tl.int64)",
        "    if row >= nbatch:",
        "        return",
        f"    lane = tl.arange(0, {2 * width})",
        f"    raw = tl.load(in_ptr + row * in_dist * 2 + lane, lane < {2 * n}, other=0.0)",
        f"    xr, xi = tl.split(tl.reshape(raw, ({width}, 2)))",
        f"    k = tl.arange(0, {width})",
        f"    phase = (k[:, None] * k[None, :]) % {n}",
        f"    reflected = phase > {n // 2}",
        f"    phase = tl.where(reflected, {n} - phase, phase)",
    ]
    for component, fn in (("wr", math.cos), ("wi", math.sin)):
        exact = [fn(sign * math.tau * j / n) for j in range(width)]
        literal = _constant_tile(exact, spec.real_dtype_str)
        lines.extend([
            f"    roots = tl.reshape({literal}, ({width},))",
            f"    {component} = tl.gather(tl.broadcast_to(roots[None, :], ({width}, {width})), phase, axis=1)",
        ])
    lines.extend([
        "    wi = tl.where(reflected, -wi, wi)",
        "    real, imag = _cmul(xr[None, :], xi[None, :], wr, wi)",
    ])
    size = width
    while size > 1:
        size //= 2
        for component in ("real", "imag"):
            lines.extend([
                f"    lo, hi = tl.split(tl.reshape({component}, ({width}, {size}, 2)))",
                f"    {component} = lo + hi",
            ])
    lines.extend([
        f"    pairs = tl.reshape(tl.join(real, imag), ({2 * width},))",
        f"    tl.store(out_ptr + row * out_dist * 2 + lane, pairs, lane < {2 * n})",
    ])
    return name, "\n".join(lines) + "\n", params, ()


def _emit_prefetched_direct(spec, cfg, name):
    n, pack = spec.length, cfg.batch_pack
    width = 1 << (n - 1).bit_length()
    words = 2 * pack * width
    # The existing dense root table is planar and padded by frequency row.
    # Load the rows up to N//2. The remaining roots follow by conjugation.
    table = width * (1 << (n // 2).bit_length())
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist", "non_aliasing"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        f"    base = tl.program_id(0).to(tl.int64) * {pack}",
        f"    rows = tl.arange(0, {pack})",
        f"    lane = tl.arange(0, {words})",
        f"    live = lane < {2 * n * pack}",
        f"    if in_dist == {n}:",
        f"        data = tl.load(in_ptr + base * {2 * n} + lane, live & (lane < (nbatch - base) * {2 * n}), 0.)",
        "    else:",
        f"        row = base + lane // {2 * n}",
        f"        word = lane % {2 * n}",
        "        data = tl.load(in_ptr + row * in_dist * 2 + word, live & (row < nbatch), 0.)",
        f"    k = tl.arange(0, {width})",
        f"    coefficients = tl.arange(0, {table})",
        "    wr_all = tl.load(roots_ptr + coefficients)",
        f"    wi_all = tl.load(roots_ptr + {width * width} + coefficients)",
        f"    start = rows * {2 * n}",
        f"    ar = tl.broadcast_to(tl.gather(data, start, 0)[:, None], ({pack}, {width}))",
        f"    ai = tl.broadcast_to(tl.gather(data, start + 1, 0)[:, None], ({pack}, {width}))",
    ]
    for j in range(1, n // 2 + 1):
        lines.extend([
            f"    xr = tl.gather(data, start + {2 * j}, 0)",
            f"    xi = tl.gather(data, start + {2 * j + 1}, 0)",
            f"    yr = tl.gather(data, start + {2 * (n - j)}, 0)",
            f"    yi = tl.gather(data, start + {2 * (n - j) + 1}, 0)",
            f"    wr = tl.gather(wr_all, {j * width} + k, 0)[None, :]",
            f"    wi = tl.gather(wi_all, {j * width} + k, 0)[None, :]",
            "    ar = ar + (xr + yr)[:, None] * wr - (xi - yi)[:, None] * wi",
            "    ai = ai + (xi + yi)[:, None] * wr + (xr - yr)[:, None] * wi",
        ])
    lines.extend([
        f"    pairs = tl.reshape(tl.join(ar, ai), ({words},))",
        f"    lane = tl.arange(0, {words})",
        f"    if out_dist == {n}:",
        f"        source = (lane // {2 * n} % {pack}) * {2 * width} + lane % {2 * n}",
        "        data = tl.gather(pairs, source, 0)",
        f"        tl.store(out_ptr + base * {2 * n} + lane, data, live & (lane < (nbatch - base) * {2 * n}))",
        "    else:",
        f"        row_lane = tl.arange(0, {2 * width})[None, :]",
        "        row = base + rows[:, None]",
        f"        tl.store(out_ptr + row * out_dist * 2 + row_lane, tl.reshape(pairs, ({pack}, {2 * width})), "
        f"(row < nbatch) & (row_lane < {2 * n}))",
    ])
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_dense_direct(spec, pack, name, caps):
    """Reduce interleaved input words directly into interleaved output words."""
    n, half = spec.length, spec.length // 2 + 1
    real_in, real_out = spec.prime_io == "real_forward", spec.prime_io == "real_inverse"
    inputs = n if real_in else 2 * (half if real_out else n)
    outputs = n if real_out else 2 * (half if real_in else n)
    cols, rows = 1 << (inputs - 1).bit_length(), 1 << (outputs - 1).bit_length()
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist", "non_aliasing"]
    first = "tl.program_id(0).to(tl.int64)"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        f"    batch = {first}" if pack == 1 else f"    batch = {first} * {pack}",
        "    if batch >= nbatch:",
        "        return",
        f"    j = tl.arange(0, {cols})",
        f"    k = tl.arange(0, {rows})",
    ]
    # A wide complex basis exceeds the space left for the reduction
    # and its temporaries. Retain the input while producing row strips.
    capacity = 2 * vector_local_elements(caps, spec)
    if pack == 1 and rows * cols > capacity:
        tile = 1 << ((capacity // cols).bit_length() - 1)
        lines[-1] = f"    x = tl.load(in_ptr + batch * in_dist * {1 if real_in else 2} + j, j < {inputs}, 0.0)"
        for start in range(0, outputs, tile):
            lines.extend([
                f"    k = {start} + tl.arange(0, {tile})",
                f"    w = tl.load(roots_ptr + k[:, None] * {cols} + j[None, :])",
                "    y = tl.sum(w * x[None, :], axis=1)",
                f"    tl.store(out_ptr + batch * out_dist * {1 if real_out else 2} + k, y, k < {outputs})",
            ])
        return name, "\n".join(lines) + "\n", params, ()
    if real_in and pack == 2 and inputs % VECTOR_DIF_SECTOR_WORDS:
        # A compact real row may end inside a transfer sector. Issue both
        # reads before either store, including for padded in-place batches.
        lines.extend([
            f"    w = tl.load(roots_ptr + k[:, None] * {cols} + j[None, :])",
            f"    x = tl.load(in_ptr + batch * in_dist + j, j < {inputs}, 0.0)",
            f"    z = tl.load(in_ptr + (batch + 1) * in_dist + j, (batch + 1 < nbatch) & (j < {inputs}), 0.0)",
            "    y = tl.sum(w * x[None, :], axis=1)",
            "    t = tl.sum(w * z[None, :], axis=1)",
            f"    tl.store(out_ptr + batch * out_dist * 2 + k, y, k < {outputs})",
            f"    tl.store(out_ptr + (batch + 1) * out_dist * 2 + k, t, (batch + 1 < nbatch) & (k < {outputs}))",
        ])
        return name, "\n".join(lines) + "\n", params, ()
    lines.extend([
        f"    x = tl.load(in_ptr + batch * in_dist * {1 if real_in else 2} + j, j < {inputs}, 0.0)",
        f"    w = tl.load(roots_ptr + k[:, None] * {cols} + j[None, :])",
        "    y = tl.sum(w * x[None, :], axis=1)",
        f"    tl.store(out_ptr + batch * out_dist * {1 if real_out else 2} + k, y, k < {outputs})",
    ])
    if pack == 2:
        # The shared tile was loaded for the first row. A final odd row
        # needs no masked second reduction and may end exactly at the buffer.
        lines.extend([
            "    if batch + 1 < nbatch:",
            f"        x = tl.load(in_ptr + (batch + 1) * in_dist * {1 if real_in else 2} + j, j < {inputs}, 0.0)",
            "        y = tl.sum(w * x[None, :], axis=1)",
            f"        tl.store(out_ptr + (batch + 1) * out_dist * {1 if real_out else 2} + k, y, k < {outputs})",
        ])
    return name, "\n".join(lines) + "\n", params, ()


def _emit_dense_direct(spec, cfg, name):
    n = spec.length
    width = 1 << (n - 1).bit_length()
    extent = n // 2 + 1 if spec.prime_io == "real_forward" else n
    output_width = 1 << (extent - 1).bit_length()
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist", "non_aliasing"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    batch = tl.program_id(0).to(tl.int64)",
        "    if batch >= nbatch:",
        "        return",
        f"    j = tl.arange(0, {width})[:, None]",
        f"    k = tl.arange(0, {output_width})",
    ]
    _load_input(lines, spec, cfg, "j", f"j < {n}")
    lines.extend([
        f"    coefficient = j * {width} + k[None, :]",
        "    wr = tl.load(roots_ptr + coefficient)",
        f"    wi = tl.load(roots_ptr + coefficient + {width * width})",
        "    xr = tl.sum(real * wr - imag * wi, axis=0)",
        "    xi = tl.sum(real * wi + imag * wr, axis=0)",
    ])
    if cfg.num_warps > 1:
        lines.extend([
            "    if non_aliasing == 0:",
            "        tl.debug_barrier()",
        ])
    lines.append("    real, imag = xr, xi")
    _store_output(lines, spec, cfg, "k", "batch < nbatch")
    return name, "\n".join(lines) + "\n", params, ()


def _digit_order_stages(lines, spec, cfg, split, join, *, inverse):
    """Run DIF and its adjoint with the convolution spectrum in digit order."""
    axis, pack = spec.prime_axis, cfg.batch_pack
    factors = cfg.stage_radices
    # Neighboring FourStep rows are contiguous in memory. A packed bank
    # keeps that row index as the innermost digit throughout the sweep.
    packed = cfg.packed_register_exchange
    row = spec.kind in ("bluestein_prepare_row", "bluestein_finish_row") and pack > 1
    stripe = pack if row and packed else 1
    transpose = row and not packed
    shape = (axis, pack) if stripe > 1 else (pack, axis)

    def pack_pair(v, r, i):
        lines.append(f"    {v} = tl.cast(tl.cast({r}, tl.uint32, bitcast=True), tl.uint64)"
                     f" | (tl.cast(tl.cast({i}, tl.uint32, bitcast=True), tl.uint64) << 32)")

    def unpack_pair(v, r, i):
        lines.append(f"    {r} = tl.cast(tl.cast({v}, tl.uint32), tl.float32, bitcast=True)")
        lines.append(f"    {i} = tl.cast(tl.cast({v} >> 32, tl.uint32), tl.float32, bitcast=True)")

    if packed:
        pack_pair("vec", "real", "imag")
    if transpose:
        lines.append("    real, imag = tl.trans(real), tl.trans(imag)")
    groups = axis if inverse else 1
    for radix in reversed(factors) if inverse else factors:
        if inverse:
            groups //= radix
        width = axis // (groups * radix) * stripe
        rows = pack * groups // stripe
        bits = (2,) * (radix.bit_length() - 1)
        real = [f"r{j}" for j in range(radix)]
        imag = [f"i{j}" for j in range(radix)]
        values = [f"v{j}" for j in range(radix)]
        banks = (("vec", values),) if packed else (("real", real), ("imag", imag))
        for value, names in banks:
            lines.append(
                f"    _bank = tl.reshape(tl.permute(tl.reshape({value}, ({rows}, {radix}, {width})), "
                f"(0, 2, 1)), {(rows, width, *bits)})"
            )
            split(lines, "_bank", names)
        if packed:
            for v, r, i in zip(values, real, imag):
                unpack_pair(v, r, i)

        def phase():
            if width == stripe:
                return
            scale = f" // {stripe}" if stripe > 1 else ""
            lines.append(f"    q = tl.arange(0, {width})[None, :]{scale}")
            _load(lines, spec, cfg, "roots_ptr", f"q * {groups}", None, "wr1", "wi1")
            if inverse:
                lines.append("    wi1 = -wi1")
            for j in range(1, radix):
                if j > 1:
                    a, b = j // 2, (j + 1) // 2
                    lines.append(f"    wr{j}, wi{j} = _cmul(wr{a}, wi{a}, wr{b}, wi{b})")
                lines.append(f"    r{j}, i{j} = _cmul(r{j}, i{j}, wr{j}, wi{j})")

        if inverse:
            phase()
        lines.extend(emit_codelet_call("    ", radix, "inverse" if inverse else "forward", real, imag))
        if not inverse:
            phase()
        if packed:
            for v, r, i in zip(values, real, imag):
                pack_pair(v, r, i)
        for value, names in banks:
            lines.append(
                f"    {value} = tl.reshape(tl.permute(tl.reshape({join(names)}, ({rows}, {width}, {radix})), "
                f"(0, 2, 1)), {shape})"
            )
        if not inverse:
            groups *= radix
    if packed:
        unpack_pair("vec", "real", "imag")
    if transpose:
        lines.append("    real, imag = tl.trans(real), tl.trans(imag)")


def _emit_register_rader(spec, cfg, name, split, join):
    """Fuse the two Rader permutations into the ends of a packed binary DIF/DIT."""
    axis, pack = spec.prime_axis, cfg.batch_pack
    params = ["in_ptr", "out_ptr", "roots_ptr", "permutation_ptr", "b_ptr", "tw_ptr",
              "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        f"    j = tl.arange(0, {axis})[None, :]",
        f"    batch = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]",
    ]
    _load_input(lines, spec, cfg, "0", "batch < nbatch")
    lines += ["    dc_r, dc_i = real, imag",
              "    batch = tl.trans(batch)",
              f"    pos = tl.load(permutation_ptr + 2 * tl.arange(0, {axis})[:, None]).to(tl.int32)"]
    _load_input(lines, spec, cfg, "pos", "batch < nbatch")
    lines += ["    real, imag = tl.trans(real), tl.trans(imag)", "    batch = tl.trans(batch)"]
    if cfg.num_warps > 1:
        lines += ["    if in_ptr.to(tl.uint64) == out_ptr.to(tl.uint64):", "        tl.debug_barrier()"]
    _digit_order_stages(lines, spec, cfg, split, join, inverse=False)
    # The zero digit is fixed by every permutation. Its forward value
    # gives the sum of the nonzero inputs before convolution scaling.
    lines += [f"    j = tl.arange(0, {axis})[None, :]", "    fr, fi = real, imag",
              "    real, imag = real + dc_r, imag + dc_i"]
    _store_output(lines, spec, cfg, "j", "(batch < nbatch) & (j == 0)")
    _load(lines, spec, cfg, "b_ptr", _frequency(cfg.stage_radices, "j"), None, "br", "bi")
    lines.append("    real, imag = _cmul(fr, fi, br, bi)")
    _digit_order_stages(lines, spec, cfg, split, join, inverse=True)
    lines += [
        f"    pos = tl.load(permutation_ptr + 2 * tl.arange(0, {axis})[:, None] + 1).to(tl.int32)",
        "    real, imag = tl.trans(real + dc_r), tl.trans(imag + dc_i)",
        "    batch = tl.trans(batch)",
    ]
    _store_output(lines, spec, cfg, "pos", "batch < nbatch")
    return name, "\n".join(lines) + "\n", params, cfg.stage_radices


def _emit_stockham_prime(spec, cfg, caps, name, stockham_stages, split, join):
    n, axis, pack = spec.length, spec.prime_axis, cfg.batch_pack
    params = ["in_ptr", "out_ptr", "roots_ptr", "chirp_ptr", "b_ptr", "tw_ptr",
              "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        f"    batch = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]",
        f"    j = tl.arange(0, {axis})[None, :]",
    ]
    prepare = spec.prime_phase != "finish"
    finish = spec.prime_phase != "prepare"
    valid = "2 * batch < nbatch" if spec.prime_real_pair else "batch < nbatch"
    packed_input = cfg.prime_digit_order and pack > 1 and spec.input_axis.transposed
    packed_output = cfg.prime_digit_order and pack > 1 and spec.output_axis.transposed
    if prepare:
        if packed_input:
            lines.extend(["    batch = tl.trans(batch)", "    j = tl.trans(j)"])
        mask = f"({valid}) & (j < {n})"
        _load_input(lines, spec, cfg, "j", mask)
        _load(lines, spec, cfg, "chirp_ptr", "j", f"j < {n}", "hr", "hi")
        lines.append("    real, imag = _cmul(real, imag, hr, hi)")
        if packed_input:
            lines.extend(["    real, imag = tl.trans(real), tl.trans(imag)", "    batch = tl.trans(batch)"])
        if cfg.num_warps > 1 and finish:
            lines.extend(["    if in_ptr.to(tl.uint64) == out_ptr.to(tl.uint64):",
                          "        tl.debug_barrier()"])
    else:
        _load(lines, spec, cfg, "in_ptr", f"batch * {axis} + j", valid, "real", "imag")
    butterfly = replace(spec, length=axis, direction="forward", prime_io="complex",
                        input_axis=None, output_axis=None)
    if prepare:
        if cfg.prime_digit_order:
            _digit_order_stages(lines, spec, cfg, split, join, inverse=False)
        else:
            stockham_stages(lines, butterfly, cfg, caps)
        lines.append(f"    j = tl.arange(0, {axis})[None, :]")
    if finish:
        frequency = _frequency(cfg.stage_radices, "j") if cfg.prime_digit_order else "j"
        _load(lines, spec, cfg, "b_ptr", frequency, None, "br", "bi")
        lines.append("    real, imag = _cmul(real, imag, br, bi)")
        if cfg.prime_digit_order:
            _digit_order_stages(lines, spec, cfg, split, join, inverse=True)
        else:
            stockham_stages(lines, replace(butterfly, direction="inverse"), cfg, caps, conjugate_roots=True)
        lines.append(f"    j = tl.arange(0, {axis})[None, :]")
        _load(lines, spec, cfg, "chirp_ptr", "j", f"j < {n}", "hr", "hi")
        lines.append("    real, imag = _cmul(real, imag, hr, hi)")
        if packed_output:
            lines.extend(["    real, imag = tl.trans(real), tl.trans(imag)",
                          "    j = tl.trans(j)", "    batch = tl.trans(batch)"])
        _store_output(lines, spec, cfg, "j", valid)
    else:
        _store(lines, spec, cfg, "out_ptr", f"batch * {axis} + j", valid, "real", "imag")

    return name, "\n".join(lines) + "\n", params, cfg.stage_radices


def _emit_wave_column(spec, cfg, caps, name):
    """Keep each column's forward DIF, product and inverse DIT in one wave."""
    width, radix, pack = caps.warp_size, cfg.wave_radix, cfg.batch_pack
    params = ["in_ptr", "out_ptr", "roots_ptr", "chirp_ptr", "b_ptr", "tw_ptr",
              "nbatch", "in_dist", "out_dist"]
    name += f"_wave{width}"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    lane = tl.arange(0, {width})[None, :]",
        f"    column = tl.program_id(0) * {pack} + tl.arange(0, {pack})[:, None]",
        f"    offset = batch * {spec.conv_length} + column * {spec.n2}",
        "    valid = batch < nbatch",
    ]
    reals = [f"r{q}" for q in range(radix)]
    imags = [f"i{q}" for q in range(radix)]
    for q, (r, i) in enumerate(zip(reals, imags)):
        _load(lines, spec, cfg, "in_ptr", f"offset + lane + {q * width}", "valid", r, i)

    def cross_phase(direction):
        sign = -1 if direction == "forward" else 1
        for q in range(1, radix):
            step = sign * math.tau * q / spec.n2
            lines.extend(emit_trig("    ", twiddle_mode="fast_trig", dtype=spec.dtype,
                                   angle_expr=f"lane * {step:.17g}", cos_var="wr", sin_var="wi"))
            lines.append(f"    r{q}, i{q} = _cmul(r{q}, i{q}, wr, wi)")

    def wave_stage(half, inverse):
        sign = 1 if inverse else -1
        lines.append(f"    peer = tl.broadcast_to(lane ^ {half}, ({pack}, {width}))")
        lines.append(f"    high = (lane & {half}) != 0")
        lines.append(f"    phase = (lane & {half - 1}) * {sign * math.pi / half:.17g}")
        lines.extend(emit_trig("    ", twiddle_mode="fast_trig", dtype=spec.dtype,
                               angle_expr="phase", cos_var="wr", sin_var="wi"))
        for r, i in zip(reals, imags):
            lines.extend([
                f"    pr = tl.gather({r}, peer, axis=1)",
                f"    pi = tl.gather({i}, peer, axis=1)",
            ])
            if inverse:
                # The high lane held the rotated difference from forward DIF.
                lines.extend([
                    f"    dr, di = _cmul(tl.where(high, {r}, pr), tl.where(high, {i}, pi), wr, wi)",
                    f"    {r} = tl.where(high, pr - dr, {r} + dr)",
                    f"    {i} = tl.where(high, pi - di, {i} + di)",
                ])
            else:
                lines.extend([
                    f"    sr = pr + tl.where(high, -{r}, {r})",
                    f"    si = pi + tl.where(high, -{i}, {i})",
                    f"    dr, di = _cmul(sr, si, wr, wi)",
                    f"    {r}, {i} = tl.where(high, dr, sr), tl.where(high, di, si)",
                ])

    lines.extend(emit_codelet_call("    ", radix, "forward", reals, imags))
    cross_phase("forward")
    bits = width.bit_length() - 1
    for b in reversed(range(bits)):
        wave_stage(1 << b, inverse=False)
    reverse = _frequency((2,) * bits, "lane")
    lines.append(f"    k = column * {spec.n2} + ({reverse}) * {radix}")
    for q, (r, i) in enumerate(zip(reals, imags)):
        _load(lines, spec, cfg, "b_ptr", f"k + {q}", None, "br", "bi")
        lines.append(f"    {r}, {i} = _cmul({r}, {i}, br, bi)")
    for b in range(bits):
        wave_stage(1 << b, inverse=True)
    cross_phase("inverse")
    lines.extend(emit_codelet_call("    ", radix, "inverse", reals, imags))
    for q, (r, i) in enumerate(zip(reals, imags)):
        index = f"lane + {q * width}"
        _load(lines, spec, cfg, "tw_ptr", f"column * {spec.n2} + {index}", None, "wr", "wi")
        lines.append(f"    {r}, {i} = _cmul({r}, {i}, wr, -wi)")
        _store(lines, spec, cfg, "out_ptr", f"offset + {index}", "valid", r, i)
    return name, "\n".join(lines) + "\n", params, (radix,) if radix > 1 else ()


def _emit_stockham_convolution_row(spec, cfg, caps, name, stockham_stages):
    """Keep the contiguous column index as the inner digit across all register exchanges."""
    n, axis, pack = spec.length, spec.n1, cfg.batch_pack
    prepare = spec.kind == "bluestein_prepare_row"
    direction = "forward" if prepare else "inverse"
    params = ["in_ptr", "out_ptr", "roots_ptr", "chirp_ptr", "b_ptr", "tw_ptr", "nbatch", "in_dist", "out_dist"]
    name += "_row_stockham_" + "x".join(map(str, cfg.stage_radices))
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    col_tile = tl.program_id(0)",
        "    batch = tl.program_id(1).to(tl.int64)",
    ]
    # Interleave a batch group across the row tiles. Adjacent CTAs
    # then read the same chirp and phase sector for different batches.
    # A partial batch grid must keep its original rectangular mapping.
    tiles = spec.n2 // pack
    group = min(pack, tiles)
    if group > 1 and spec.batch_hint >= group:
        lines.extend([
            f"    if tl.num_programs(1) % {group} == 0:",
            f"        col_tile = tl.program_id(0) // {group} + (tl.program_id(1) % {group}) * {tiles // group}",
            f"        batch = batch // {group} * {group} + tl.program_id(0) % {group}",
        ])
    lines.extend([
        "    if batch >= nbatch:",
        "        return",
        f"    scratch = batch * {spec.conv_length}",
    ])

    def load(block, lanes, reals, imags):
        lines.append(f"    origin = k * {spec.n2} + col_tile * {pack} + slot")
        for d, (r, i) in enumerate(zip(reals, imags, strict=True)):
            off = d * lanes * spec.n2
            # Whole high digits lie in the zero padding of the chirped input.
            if prepare and off >= n:
                lines.append(f"    {r} = tl.full(({block * pack},), 0.0, tl.float32)")
                lines.append(f"    {i} = {r}")
                continue
            lines.append(f"    pos = origin + {off}")
            if prepare:
                mask = "True" if off + lanes * spec.n2 <= n else f"pos < {n}"
                _load_input(lines, spec, cfg, "pos", mask)
                _load(lines, spec, cfg, "chirp_ptr", "pos", mask, "hr", "hi")
                lines.append(f"    {r}, {i} = _cmul(real, imag, hr, hi)")
            else:
                _load(lines, spec, cfg, "in_ptr", "scratch + pos", None, r, i)

    def store(block, lanes, reals, imags):
        lines.append(f"    origin = k * {spec.n2} + col_tile * {pack} + slot")
        stop = n // 2 + 1 if spec.prime_io == "real_forward" and not spec.prime_real_pair else n
        for d, (r, i) in enumerate(zip(reals, imags, strict=True)):
            off = d * lanes * spec.n2
            if not prepare and off >= stop:
                continue
            lines.append(f"    pos = origin + {off}")
            if prepare:
                # Consecutive registers in the final butterfly are separated by
                # lanes rows. At a fixed column their phases form a geometric
                # progression with ratio W_M ** (lanes * column). The step is
                # read from the same table and reused over at most eight digits.
                if d == 0:
                    offset = f"{lanes * spec.n2} + col_tile * {pack} + slot"
                    _load(lines, spec, cfg, "tw_ptr", "pos", None, "wr", "wi")
                    _load(lines, spec, cfg, "tw_ptr", offset, None, "dr", "di")
                else:
                    lines.append("    wr, wi = _cmul(wr, wi, dr, di)")
                lines.append(f"    real, imag = _cmul({r}, {i}, wr, wi)")
                _store(lines, spec, cfg, "out_ptr", "scratch + pos", None, "real", "imag")
            else:
                _load(lines, spec, cfg, "chirp_ptr", "pos", f"pos < {n}", "hr", "hi")
                lines.append(f"    real, imag = _cmul({r}, {i}, hr, hi)")
                _store_output(lines, spec, cfg, "pos", "True")

    axis_spec = TransformSpec("leaf_c2c", axis, direction=direction, dtype=spec.dtype)
    tile = replace(cfg, io_layout="fourstep_row", inner_pack=pack)
    stockham_stages(lines, axis_spec, tile, caps, load=load, store=store, conjugate_roots=not prepare)
    return name, "\n".join(lines) + "\n", params, cfg.stage_radices


def emit_prime(spec: TransformSpec, cfg: OptimizationConfig, caps, dif_stages, factors_for, split, join,
               stockham_stages, split_bank, join_bank):
    """Fuse the prime boundary around whole CTA register FFTs."""
    n, axis, pack = spec.length, spec.prime_axis, cfg.batch_pack
    name = f"v2_{spec.kind}_{spec.prime_io}_{spec.direction}_n{n}_{spec.n1}x{spec.n2}_p{pack}_{spec.dtype_suffix}"
    if spec.prime_real_pair and spec.kind != "bluestein_pointwise_col":
        name += "_paired"
    if spec.prime_phase != "both":
        name += "_" + spec.prime_phase
    if natural_bluestein_row(spec, cfg):
        return _emit_stockham_convolution_row(spec, cfg, caps, name, stockham_stages)
    if spec.kind == "prime_direct":
        if cfg.algorithm == "prefetched_direct":
            return _emit_prefetched_direct(spec, cfg, name + "_prefetched")
        if cfg.algorithm == "dense_direct":
            if cfg.io_mode == "vector_interleaved":
                return _emit_vector_dense_direct(spec, pack, name + "_vector_dense", caps)
            return _emit_dense_direct(spec, cfg, name + "_dense")
        if cfg.io_mode == "vector_interleaved":
            return _emit_vector_direct(spec, name + "_vector")
        return _emit_paired_direct(spec, cfg, name)
    if cfg.algorithm == "wave_dif":
        return _emit_wave_column(spec, cfg, caps, name)
    if cfg.algorithm == "coop_smem":
        if cfg.stage_radices:
            name += "_paired_" + "x".join(map(str, cfg.stage_radices))
        if cfg.packed_register_exchange:
            name += "_packed_exchange"
        return _emit_cooperative(spec, cfg, caps, name, split_bank, join_bank)
    if cfg.algorithm == "stockham_reg" and spec.kind in ("prime_leaf", "prime_rader"):
        tag = "x".join(map(str, cfg.stage_radices))
        if spec.kind == "prime_rader":
            return _emit_register_rader(spec, cfg, f"{name}_dif_{tag}", split_bank, join_bank)
        layout = "dif" if cfg.prime_digit_order else "stockham"
        return _emit_stockham_prime(spec, cfg, caps, f"{name}_{layout}_{tag}", stockham_stages, split_bank, join_bank)

    if cfg.prime_digit_order:
        name += "_dif_" + "x".join(map(str, cfg.stage_radices))
        if cfg.packed_register_exchange:
            name += "_packed_exchange"
    if cfg.prime_natural_order:
        name += "_natural"
    leaf = spec.kind == "prime_leaf"
    prepare = spec.kind == "bluestein_prepare_row"
    pointwise = spec.kind == "bluestein_pointwise_col"
    params = ["in_ptr", "out_ptr", "roots_ptr", "chirp_ptr", "b_ptr", "tw_ptr",
              "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        f"    j = tl.arange(0, {axis})[None, :]",
    ]
    factors = cfg.stage_radices if cfg.prime_digit_order else factors_for(axis)
    if leaf:
        lines.append(f"    batch = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]")
        lines.append("    index = j")
        valid = "batch < nbatch"
    else:
        lines.append("    batch = tl.program_id(1).to(tl.int64)")
        if pointwise:
            if pack == 1:
                lines.append("    k1 = tl.program_id(0)")
            else:
                lines.append(f"    k1 = tl.program_id(0) * {pack} + tl.arange(0, {pack})[:, None]")
            valid = "batch < nbatch"
        else:
            lines.append(f"    j2 = tl.program_id(0) * {pack} + tl.arange(0, {pack})[:, None]")
            if cfg.prime_digit_order and pack > 1:
                lines.extend(["    j = tl.trans(j)", "    j2 = tl.trans(j2)"])
            lines.append(f"    index = j * {spec.n2} + j2")
            valid = "(batch < nbatch)"
        lines.append(f"    scratch = batch * {spec.conv_length}")

    if leaf or prepare:
        mask = f"({valid}) & (index < {n})"
        _load_input(lines, spec, cfg, "index", mask)
        _load(lines, spec, cfg, "chirp_ptr", "index", mask, "hr", "hi")
        lines.append("    real, imag = _cmul(real, imag, hr, hi)")
    elif pointwise:
        _load(lines, spec, cfg, "in_ptr", f"scratch + k1 * {spec.n2} + j", valid, "real", "imag")
    else:
        lines.append(f"    k1 = {_frequency(factors, 'j')}")
        _load(lines, spec, cfg, "in_ptr", f"scratch + k1 * {spec.n2} + j2", valid, "real", "imag")

    if leaf or prepare or pointwise:
        if cfg.prime_digit_order:
            _digit_order_stages(lines, spec, cfg, split_bank, join_bank, inverse=False)
        else:
            butterfly_spec = replace(spec, length=axis, direction="forward", prime_io="complex")
            dif_stages(lines, butterfly_spec, cfg)
        if cfg.prime_natural_order:
            _natural_register_order(lines, factors, axis)
            lines.append("    k = j")
        else:
            lines.append(f"    k = {_frequency(factors, 'j')}")
    if prepare:
        lines.append(f"    off = k * {spec.n2} + j2")
        _load(lines, spec, cfg, "tw_ptr", "off", None, "wr", "wi")
        lines.append("    real, imag = _cmul(real, imag, wr, wi)")
        _store(lines, spec, cfg, "out_ptr", "scratch + off", valid, "real", "imag")
    else:
        if leaf or pointwise:
            freq = "k" if leaf else f"k1 * {spec.n2} + k"
            _load(lines, spec, cfg, "b_ptr", freq, None, "br", "bi")
            lines.append("    real, imag = _cmul(real, imag, br, bi)")
        if cfg.prime_natural_order:
            # Inverse DIF uses the forward roots on conjugated data.
            lines.append("    imag = -imag")
            dif_stages(lines, butterfly_spec, cfg)
            _natural_register_order(lines, factors, axis)
            lines.append("    imag = -imag")
        elif cfg.prime_digit_order:
            _digit_order_stages(lines, spec, cfg, split_bank, join_bank, inverse=True)
        else:
            _inverse_stages(lines, spec, cfg, factors, split, join)
        if pointwise:
            lines.append(f"    off = k1 * {spec.n2} + j")
            _load(lines, spec, cfg, "tw_ptr", "off", None, "wr", "wi")
            lines.append("    real, imag = _cmul(real, imag, wr, -wi)")
            _store(lines, spec, cfg, "out_ptr", "scratch + off", valid, "real", "imag")
        else:
            _load(lines, spec, cfg, "chirp_ptr", "index", f"index < {n}", "hr", "hi")
            lines.append("    real, imag = _cmul(real, imag, hr, hi)")
            _store_output(lines, spec, cfg, "index", valid)
    if cfg.prime_digit_order:
        return name, "\n".join(lines) + "\n", params, factors
    return name, ("" if prepare else _INVERSE4) + "\n".join(lines) + "\n", params, ()


def _emit_cooperative(spec, cfg, caps, name, split_bank, join_bank):
    """Stockham codelets exchange natural-order axis stages in one CTA."""
    rader = spec.kind == "prime_rader"
    leaf = spec.kind in ("prime_leaf", "prime_rader")
    prepare = spec.kind == "bluestein_prepare_row"
    pointwise = spec.kind == "bluestein_pointwise_col"
    axis, pack = spec.prime_axis, cfg.batch_pack
    radices = cfg.stage_radices or prime_cooperative_radices(caps, spec)
    shared_size = next_power_of_two(axis) * pack
    boundary_ptr = "permutation_ptr" if rader else "chirp_ptr"
    params = ["in_ptr", "out_ptr", "roots_ptr", boundary_ptr, "b_ptr", "tw_ptr",
              "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
    ]
    if rader and cfg.packed_smem:
        lines.append(emit_smem_alloc("bank", shared_size, "tl.uint64"))
    elif not cfg.packed_register_exchange:
        lines.extend([
            emit_smem_alloc("tile_r", shared_size, spec.real_dtype_str),
            emit_smem_alloc("tile_i", shared_size, spec.real_dtype_str),
        ])
    if cfg.smem_buffers == 2:
        lines.extend([
            emit_smem_alloc("tile_r_alt", shared_size, spec.real_dtype_str),
            emit_smem_alloc("tile_i_alt", shared_size, spec.real_dtype_str),
        ])
    if not leaf:
        lines.extend([
            "    batch = tl.program_id(1).to(tl.int64)",
            f"    scratch = batch * {spec.conv_length}",
        ])
        if pointwise:
            lines.append(f"    base = tl.program_id(0) * {spec.n2}")
            # Keep the last butterfly in registers across the spectral product.
            if (cfg.smem_buffers == 1 and cfg.swizzle_smem
                    and (caps.warp_size >= 64 or has_large_exchange_tiles(caps))):
                _emit_reversed_cooperative_column(lines, spec, cfg, radices, caps)
                return name, "\n".join(lines) + "\n", params, radices
    if spec.kind == "prime_leaf" and cfg.stage_radices:
        lines.append("    batch = tl.program_id(0).to(tl.int64)")
        banks = (split_bank, join_bank) if cfg.packed_register_exchange else None
        _emit_reversed_cooperative_column(lines, spec, cfg, radices, caps, banks)
        return name, "\n".join(lines) + "\n", params, radices
    if (spec.kind == "prime_leaf" and spec.input_axis and spec.output_axis
            and spec.prime_io == "complex" and pack == 1 and cfg.smem_buffers == 1
            and (caps.warp_size > 32 or supports_sector_stockham(caps))
            and caps.supports_fast_trig and cfg.swizzle_smem):
        lines.append("    batch = tl.program_id(0).to(tl.int64)")
        _emit_reversed_cooperative_column(lines, spec, cfg, radices, caps)
        return name, "\n".join(lines) + "\n", params, radices
    if rader:
        if pack > 1:
            # Both DC stores and the final sum use the last butterfly's lane layout.
            width = next_power_of_two(axis // radices[-1]) * pack
            lines.append(f"    batch = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {width}) % {pack}")
        else:
            lines.append("    batch = tl.program_id(0).to(tl.int64)")
        lines.append("    valid = batch < nbatch")
        _load_input(lines, spec, cfg, "0", "valid")
        lines.append("    original_r, original_i = real, imag")
        if cfg.packed_smem:
            _emit_reversed_cooperative_column(lines, spec, cfg, radices, caps)
            return name, "\n".join(lines) + "\n", params, radices

    directions = ("forward", "inverse") if leaf or pointwise else ("forward",) if prepare else ("inverse",)

    def shared(index, span, radix):
        if cfg.swizzle_smem and not rader:
            index = f"(({index}) ^ ((({index}) // {span * radix}) % {radix}))"
        return f"({index}) * {pack} + slot"

    def natural(index):
        if leaf:
            return index
        if pointwise:
            return f"base + {index}"
        return f"({index}) * {spec.n2} + j2"

    def buffer(component, index):
        return f"tile_{component}" if index == 0 else f"tile_{component}_alt"

    write_buffer = 0
    previous = None
    for sweep, direction in enumerate(directions):
        span = 1
        inverse = direction == "inverse"
        for stage, radix in enumerate(radices):
            rows = axis // radix
            lanes = next_power_of_two(rows)
            first = sweep == 0 and stage == 0
            last = stage == len(radices) - 1
            global_output = sweep == len(directions) - 1 and last
            apply_spectrum = last and not global_output
            lines.extend([
                f"    lane = tl.arange(0, {lanes * pack})",
                f"    slot = lane % {pack}",
                f"    k = lane // {pack}",
                f"    j = k % {span}",
            ])
            if leaf:
                lines.append(f"    batch = tl.program_id(0).to(tl.int64) * {pack} + slot")
            elif not pointwise:
                lines.append(f"    j2 = tl.program_id(0) * {pack} + slot")
            mask = f"(batch < nbatch) & (k < {rows})" if rader else "batch < nbatch"
            lines.append(f"    valid = {mask}")
            stage_mask = ", mask=valid" if rader else ""
            real = [f"r{d}" for d in range(radix)]
            imag = [f"i{d}" for d in range(radix)]
            for d, (r, i) in enumerate(zip(real, imag)):
                index = f"(k + {rows * d})"
                if not first:
                    previous_span, previous_radix, read_buffer = previous
                    offset = shared(index, previous_span, previous_radix)
                    lines.extend([
                        f"    {r} = tl.load({smem_ptr(buffer('r', read_buffer), offset)}{stage_mask})",
                        f"    {i} = tl.load({smem_ptr(buffer('i', read_buffer), offset)}{stage_mask})",
                    ])
                elif rader:
                    lines.append(
                        f"    pos = tl.load(permutation_ptr + {index} * 2, valid, other=0).to(tl.int32)"
                    )
                    _load_input(lines, spec, cfg, "pos", "valid")
                    lines.append(f"    {r}, {i} = real, imag")
                elif leaf or prepare:
                    lines.append(f"    pos = {natural(index)}")
                    mask = f"valid & (pos < {spec.length})"
                    _load_input(lines, spec, cfg, "pos", mask)
                    _load(lines, spec, cfg, "chirp_ptr", "pos", mask, "hr", "hi")
                    lines.append(f"    {r}, {i} = _cmul(real, imag, hr, hi)")
                else:
                    _load(lines, spec, cfg, "in_ptr", f"scratch + {natural(index)}", "valid", r, i)

                if d and span > 1:
                    step = d * axis // (span * radix)
                    _load(lines, spec, cfg, "roots_ptr", f"j * {step}",
                          "valid" if rader else None, "wr", "wi")
                    sign = "-" if inverse else ""
                    lines.append(f"    {r}, {i} = _cmul({r}, {i}, wr, {sign}wi)")

            if not first and not global_output and cfg.smem_buffers == 1:
                lines.append(emit_smem_barrier())
            lines.extend(emit_codelet_call("    ", radix, direction, real, imag))
            lines.append(f"    start = {radix} * k - {radix - 1} * j")
            for d, (r, i) in enumerate(zip(real, imag)):
                index = f"(start + {span * d})"
                if apply_spectrum:
                    if rader and d == 0:
                        lines.append(f"    real, imag = {r} + original_r, {i} + original_i")
                        _store_output(lines, spec, cfg, "0", f"valid & ({index} == 0)")
                    _load(lines, spec, cfg, "b_ptr", natural(index),
                          "valid" if rader else None, "br", "bi")
                    lines.append(f"    {r}, {i} = _cmul({r}, {i}, br, bi)")
                if not global_output:
                    offset = shared(index, span, radix)
                    lines.extend([
                        f"    tl.store({smem_ptr(buffer('r', write_buffer), offset)}, {r}{stage_mask})",
                        f"    tl.store({smem_ptr(buffer('i', write_buffer), offset)}, {i}{stage_mask})",
                    ])
                elif prepare or pointwise:
                    lines.append(f"    pos = {natural(index)}")
                    _load(lines, spec, cfg, "tw_ptr", "pos", None, "wr", "wi")
                    sign = "-" if inverse else ""
                    lines.append(f"    real, imag = _cmul({r}, {i}, wr, {sign}wi)")
                    _store(lines, spec, cfg, "out_ptr", "scratch + pos", "valid", "real", "imag")
                elif rader:
                    lines.extend([
                        f"    pos = tl.load(permutation_ptr + {index} * 2 + 1, valid, other=0).to(tl.int32)",
                        f"    real, imag = {r} + original_r, {i} + original_i",
                    ])
                    _store_output(lines, spec, cfg, "pos", "valid")
                else:
                    lines.append(f"    pos = {natural(index)}")
                    _load(lines, spec, cfg, "chirp_ptr", "pos", f"pos < {spec.length}", "hr", "hi")
                    lines.append(f"    real, imag = _cmul({r}, {i}, hr, hi)")
                    _store_output(lines, spec, cfg, "pos", "valid")

            if not global_output:
                lines.append(emit_smem_barrier())
            previous = (span, radix, write_buffer)
            write_buffer = (write_buffer + 1) % cfg.smem_buffers
            span *= radix
    return name, "\n".join(lines) + "\n", params, radices


def _emit_reversed_cooperative_column(lines, spec, cfg, radices, caps, register_banks=None):
    """Undo the forward Stockham stages in reverse order around the spectrum."""
    axis = spec.prime_axis
    leaf = spec.kind == "prime_leaf"
    rader = spec.kind == "prime_rader"

    def coordinates(rows, span, radix):
        # Rader convolutions need ragged lane groups. Even masked local
        # pointers must stay inside the backing tile.
        lines.append(f"    k = tl.arange(0, {next_power_of_two(rows)})")
        if rader:
            lines.append(f"    valid = (k < {rows}) & (batch < nbatch)")
        lines.extend([
            f"    j = k % {span}",
            f"    start = {radix} * k - {radix - 1} * j",
        ])

    def phase(d, step):
        if d == 1 or cfg.twiddle_mode != "table_recurrence":
            _load(lines, spec, cfg, "roots_ptr", f"j * {step}", None, f"wr{d}", f"wi{d}")
        else:
            a, b = d // 2, d - d // 2
            lines.append(f"    wr{d}, wi{d} = _cmul(wr{a}, wi{a}, wr{b}, wi{b})")

    spans = [1]
    for radix in radices[:-1]:
        spans.append(spans[-1] * radix)

    paired = leaf and bool(cfg.stage_radices)

    def permute(stage, inverse):
        # The forward map takes [next digit, group, low bits, digit]
        # to [group, digit, low bits, next digit]. The return sweep
        # inverts this exact map, including across unequal radices.
        split_bank, join_bank = register_banks
        src, dst = radices[stage:stage + 2]
        span = spans[stage]
        groups = axis // (span * src * dst)
        shape, order = (dst, groups, span, src), (1, 3, 2, 0)
        if inverse:
            shape, order = (groups, src, span, dst), (3, 0, 2, 1)
            src, dst = dst, src
        for d in range(src):
            lines.append(f"    v{d} = tl.cast(tl.cast(r{d}, tl.uint32, bitcast=True), tl.uint64)"
                         f" | (tl.cast(tl.cast(i{d}, tl.uint32, bitcast=True), tl.uint64) << 32)")
        values = join_bank([f"v{d}" for d in range(src)])
        out = (axis // dst, *(2,) * (dst.bit_length() - 1))
        lines.append(f"    _bank = tl.reshape(tl.permute(tl.reshape({values}, {shape}), {order}), {out})")
        split_bank(lines, "_bank", [f"v{d}" for d in range(dst)])
        for d in range(dst):
            lines.extend([
                f"    r{d} = tl.cast(tl.cast(v{d}, tl.uint32), tl.float32, bitcast=True)",
                f"    i{d} = tl.cast(tl.cast(v{d} >> 32, tl.uint32), tl.float32, bitcast=True)",
            ])

    def exchange(index, span, radix):
        if rader:
            return f"tl.where(valid,{index},0)"
        if paired:
            # The producer inserts a digit above the contiguous low
            # bits. Fold high bits into just those vacant banks. Both
            # sweeps use this bijection, leaving full strips untouched.
            banks = caps.warp_size // 2
            groups = min(radix, banks // span)
            if groups <= 1:
                return f"({index})"
            stride = max(banks, span * radix)
            return f"(({index}) ^ (((({index}) // {stride}) % {groups}) * {span}))"
        return f"(({index}) ^ ((({index}) // {span * radix}) % {radix}))"

    def load_shared(index, r, i):
        if rader:
            lines.extend([
                f"    pair = tl.load({smem_ptr('bank', index)}, valid, other=0)",
                f"    {r} = tl.cast(tl.cast(pair,tl.uint32),tl.float32,bitcast=True)",
                f"    {i} = tl.cast(tl.cast(pair>>32,tl.uint32),tl.float32,bitcast=True)",
            ])
            return
        lines.extend([
            f"    {r} = tl.load({smem_ptr('tile_r', index)})",
            f"    {i} = tl.load({smem_ptr('tile_i', index)})",
        ])

    def store_shared(index, r, i):
        if rader:
            lines.extend([
                f"    pair = tl.cast(tl.cast({r},tl.uint32,bitcast=True),tl.uint64)"
                f" | (tl.cast(tl.cast({i},tl.uint32,bitcast=True),tl.uint64) << 32)",
                f"    tl.store({smem_ptr('bank', index)},pair,valid)",
            ])
            return
        lines.extend([
            f"    tl.store({smem_ptr('tile_r', index)}, {r})",
            f"    tl.store({smem_ptr('tile_i', index)}, {i})",
        ])

    for stage, (span, radix) in enumerate(zip(spans, radices)):
        rows = axis // radix
        coordinates(rows, span, radix)
        real, imag = [f"r{d}" for d in range(radix)], [f"i{d}" for d in range(radix)]
        for d, (r, i) in enumerate(zip(real, imag)):
            index = f"k + {rows * d}"
            if stage == 0 and rader:
                lines.append(f"    pos = tl.load(permutation_ptr + ({index})*2,valid,other=0).to(tl.int32)")
                _load_input(lines, spec, cfg, "pos", "valid")
                lines.append(f"    {r}, {i} = real, imag")
            elif stage == 0 and paired and d * rows >= spec.length:
                # A complete digit lies in the implicit zero padding.
                lines.append(f"    {r} = tl.full(({rows},), 0., tl.float32)")
                lines.append(f"    {i} = {r}")
            elif stage == 0 and leaf:
                mask = f"(batch < nbatch) & (({index}) < {spec.length})"
                _load_input(lines, spec, cfg, f"({index})", mask)
                _load(lines, spec, cfg, "chirp_ptr", index, mask, "hr", "hi")
                lines.append(f"    {r}, {i} = _cmul(real, imag, hr, hi)")
            elif stage == 0:
                _load(lines, spec, cfg, "in_ptr", f"scratch + base + {index}", "batch < nbatch", r, i)
            elif not register_banks:
                load_shared(exchange(index, spans[stage - 1], radices[stage - 1]), r, i)
            if d and span > 1:
                step = d * axis // (span * radix)
                phase(d, step)
                lines.append(f"    {r}, {i} = _cmul({r}, {i}, wr{d}, wi{d})")
        lines.extend(emit_codelet_call("    ", radix, "forward", real, imag))
        last = stage == len(radices) - 1
        if not stage and register_banks:
            lines.extend(["    if in_ptr.to(tl.uint64) == out_ptr.to(tl.uint64):",
                          "        tl.debug_barrier()"])
        if stage and not register_banks:
            lines.append(emit_smem_barrier())
        for d, (r, i) in enumerate(zip(real, imag)):
            index = f"start + {span * d}"
            if last:
                if rader and d == 0:
                    # DC is the unscaled forward sum before multiplication.
                    lines.append(f"    real, imag = {r} + original_r, {i} + original_i")
                    _store_output(lines, spec, cfg, "k", "valid & (k==0)")
                _load(lines, spec, cfg, "b_ptr", index if leaf or rader else f"base + {index}",
                      "valid" if rader else None, "br", "bi")
                lines.append(f"    {r}, {i} = _cmul({r}, {i}, br, bi)")
            elif not register_banks:
                store_shared(exchange(index, span, radix), r, i)
        if not last:
            if register_banks:
                permute(stage, False)
            else:
                lines.append(emit_smem_barrier())

    for stage in reversed(range(len(radices))):
        span, radix = spans[stage], radices[stage]
        rows = axis // radix
        real, imag = [f"r{d}" for d in range(radix)], [f"i{d}" for d in range(radix)]
        last = stage == len(radices) - 1
        if not last:
            coordinates(rows, span, radix)
            if not register_banks:
                for d, (r, i) in enumerate(zip(real, imag)):
                    load_shared(exchange(f"start + {span * d}", span, radix), r, i)
        lines.extend(emit_codelet_call("    ", radix, "inverse", real, imag))
        if stage and not last and not register_banks:
            lines.append(emit_smem_barrier())
        for d, (r, i) in enumerate(zip(real, imag)):
            index = f"k + {rows * d}"
            if d and span > 1:
                step = d * axis // (span * radix)
                if not last:
                    phase(d, step)
                lines.append(f"    {r}, {i} = _cmul({r}, {i}, wr{d}, -wi{d})")
            if stage:
                if not register_banks:
                    store_shared(exchange(index, spans[stage - 1], radices[stage - 1]), r, i)
            elif rader:
                lines.extend([
                    f"    pos = tl.load(permutation_ptr + ({index})*2+1,valid,other=0).to(tl.int32)",
                    f"    real, imag = {r} + original_r, {i} + original_i",
                ])
                _store_output(lines, spec, cfg, "pos", "valid")
            elif leaf:
                if paired and d * rows >= spec.length:
                    continue
                _load(lines, spec, cfg, "chirp_ptr", index, f"({index}) < {spec.length}", "hr", "hi")
                lines.append(f"    real, imag = _cmul({r}, {i}, hr, hi)")
                _store_output(lines, spec, cfg, f"({index})", "batch < nbatch")
            else:
                _load(lines, spec, cfg, "tw_ptr", f"base + {index}", None, "wr", "wi")
                lines.append(f"    {r}, {i} = _cmul({r}, {i}, wr, -wi)")
                _store(lines, spec, cfg, "out_ptr", f"scratch + base + {index}", "batch < nbatch", r, i)
        if stage:
            if register_banks:
                permute(stage - 1, True)
            else:
                lines.append(emit_smem_barrier())
