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

from .config import OptimizationConfig, TransformSpec
from .primitives import emit_complex_load, emit_complex_store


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


def _load_input(lines, spec, cfg, index, mask):
    if spec.prime_io == "real_forward":
        lines.extend([
            f"    real = tl.load(in_ptr + batch * in_dist + {index}, {mask}, other=0)",
            f"    imag = tl.full(real.shape, 0, {spec.real_dtype_str})",
        ])
    elif spec.prime_io == "real_inverse":
        n = spec.length
        lines.extend([
            f"    reflect = {index} > {n // 2}",
            f"    k = tl.where(reflect, {n} - {index}, {index})",
        ])
        _load(lines, spec, cfg, "in_ptr", "batch * in_dist + k", mask, "real", "imag")
        endpoints = "k == 0" if n % 2 else f"(k == 0) | (k == {n // 2})"
        lines.append(f"    imag = tl.where({endpoints}, 0.0, tl.where(reflect, -imag, imag))")
    else:
        _load(lines, spec, cfg, "in_ptr", f"batch * in_dist + {index}", mask, "real", "imag")


def _store_output(lines, spec, cfg, index, valid):
    extent = spec.length // 2 + 1 if spec.prime_io == "real_forward" else spec.length
    mask = f"({valid}) & ({index} < {extent})"
    dest = f"batch * out_dist + {index}"
    if spec.prime_io == "real_inverse":
        lines.append(f"    tl.store(out_ptr + {dest}, real, {mask})")
    else:
        if spec.prime_io == "real_forward":
            endpoints = f"{index} == 0"
            if spec.length % 2 == 0:
                endpoints = f"({endpoints}) | ({index} == {spec.length // 2})"
            lines.append(f"    imag = tl.where({endpoints}, 0.0, imag)")
        _store(lines, spec, cfg, "out_ptr", dest, mask, "real", "imag")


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


def emit_prime(spec: TransformSpec, cfg: OptimizationConfig, dif_stages, factors_for, split, join):
    """Fuse the prime boundary around whole CTA register FFTs."""
    n, axis, pack = spec.length, spec.prime_axis, cfg.batch_pack
    name = f"v2_{spec.kind}_{spec.prime_io}_{spec.direction}_n{n}_{spec.n1}x{spec.n2}_p{pack}_{spec.dtype_suffix}"
    if spec.kind == "prime_direct":
        params = ["in_ptr", "out_ptr", "dft_ptr", "nbatch", "in_dist", "out_dist"]
        lines = [
            "@triton.jit",
            f"def {name}({', '.join(params)}):",
            f"    batch = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]",
            f"    j = tl.arange(0, {axis})[None, :]",
        ]
        _load_input(lines, spec, cfg, "j", f"(batch < nbatch) & (j < {n})")
        lines.append(f"    out = tl.arange(0, {axis})[None, :]")
        _load(lines, spec, cfg, "dft_ptr", f"out[:, :, None] * {n} + j[:, None, :]",
              f"(out[:, :, None] < {n}) & (j[:, None, :] < {n})", "rr", "ri")
        lines.extend([
            "    real, imag = _cmul(real[:, None, :], imag[:, None, :], rr, ri)",
            "    real = tl.sum(real, 2)",
            "    imag = tl.sum(imag, 2)",
        ])
        _store_output(lines, spec, cfg, "out", "batch < nbatch")
        return name, "\n".join(lines) + "\n", params, ()

    leaf = spec.kind == "prime_leaf"
    prepare = spec.kind == "bluestein_prepare_row"
    pointwise = spec.kind == "bluestein_pointwise_col"
    params = ["in_ptr", "out_ptr", "roots_ptr", "chirp_ptr", "b_ptr", "tw_ptr",
              "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    j = tl.arange(0, {axis})[None, :]",
    ]
    factors = factors_for(axis)
    if leaf:
        lines.append(f"    batch = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]")
        lines.append("    index = j")
        valid = "batch < nbatch"
    else:
        lines.append("    batch = tl.program_id(1).to(tl.int64)")
        if pointwise:
            lines.append("    k1 = tl.program_id(0)")
            valid = "batch < nbatch"
        else:
            lines.append(f"    j2 = tl.program_id(0) * {pack} + tl.arange(0, {pack})[:, None]")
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
        butterfly_spec = replace(spec, length=axis, direction="forward", prime_io="complex")
        dif_stages(lines, butterfly_spec, cfg)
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
    return name, ("" if prepare else _INVERSE4) + "\n".join(lines) + "\n", params, ()
