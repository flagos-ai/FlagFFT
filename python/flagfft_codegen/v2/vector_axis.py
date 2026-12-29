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

"""Resident vector FFTs on lines of a plane or volume."""

from dataclasses import replace

from .config import VECTOR_DIF_SECTOR_WORDS
from .primitives import emit_codelet_call


def _emit_odd_bank(lines, odd, points, direction, trailing=0, bands=False):
    slab = points // (1 << (odd - 1).bit_length())
    for var, suffix in (("real", "r"), ("imag", "i")):
        if trailing:
            rows = slab // trailing
            lines.append(f"    bank = tl.reshape({var}, ({rows}, {points // rows}))")
        for d in range(odd):
            if trailing:
                lines.append(f"    x{d}{suffix} = tl.reshape(dsa.extract_slice(bank, [0, {d * trailing}], "
                             f"[{rows}, {trailing}], [1, 1]), ({slab},))")
            else:
                lines.append(f"    x{d}{suffix} = dsa.extract_slice({var}, [{d * slab}], [{slab}], [1])")
    if bands:
        lines.append(f"    p = tl.arange(0, {slab})")
        for d in range(1, odd):
            lines.extend([
                f"    wr = tl.load(roots_ptr + {points + d * slab} + p)",
                f"    wi = tl.load(roots_ptr + {2 * points + d * slab} + p)",
                f"    x{d}r, x{d}i = _cmul(x{d}r, x{d}i, wr, wi)",
            ])
    lines.extend(emit_codelet_call("    ", odd, direction,
                                   [f"x{d}r" for d in range(odd)], [f"x{d}i" for d in range(odd)]))
    if bands:
        return
    for var, suffix in (("real", "r"), ("imag", "i")):
        lines.append(f"    bank = tl.zeros(({points},), tl.float32)")
        for d in range(odd):
            lines.append(f"    bank = dsa.insert_slice(bank, x{d}{suffix}, [{d * slab}], [{slab}], [1])")
        lines.append(f"    {var} = bank")


def _emit_chirp_fft(lines, spec, cfg, emit_stages, root_elements):
    """Transform one Bluestein convolution in the same local tile.

    Use the transposed spectrum between FFTs, and swap real and imaginary
    components to reuse the forward twiddles for the unscaled inverse.
    """
    m, pack, a = spec.conv_length, cfg.batch_pack, cfg.tile_size
    points, b = m * pack, m // a
    phase = 4 * points + root_elements(a, points)
    second = phase + 2 * points

    def stage(length, offset):
        emit_stages(lines, replace(spec, length=length, direction="forward"), replace(cfg, batch_pack=1),
                    autosort=True, root_offset=offset, trailing=points // length, slices=True, expanded_roots=True)

    def transpose(rows):
        for var in ("real", "imag"):
            lines.append(f"    {var} = tl.reshape(tl.trans(tl.reshape({var}, ({rows}, {points // rows}))), ({points},))")

    def multiply(offset):
        lines.extend([
            f"    wr = tl.load(roots_ptr + {offset} + j)",
            f"    wi = tl.load(roots_ptr + {offset + points} + j)",
            "    real, imag = _cmul(real, imag, wr, wi)",
        ])

    if pack > 1 and not spec.input_axis.transposed:
        transpose(pack)
    multiply(0)
    stage(a, 4 * points)
    multiply(phase)
    transpose(a)
    stage(b, second)
    multiply(2 * points)
    lines.append("    real, imag = imag, real")
    stage(b, second)
    transpose(points // a)
    multiply(phase)
    stage(a, 4 * points)
    lines.append("    real, imag = imag, real")
    multiply(0)
    if pack > 1 and not spec.output_axis.transposed:
        transpose(m)


def _emit_fold(lines, points, pack, inverse, binary):
    """Pair conjugate frequencies across an even/odd split.

    The first pack of inverse bins is DC. Its peer is Nyquist, stored
    after the binary tile or in the odd-digit padding.
    """
    edge = "in_ptr" if inverse else "out_ptr"
    lines += [
        f"    peer = tl.load(roots_ptr + {2 * points} + j).to(tl.int32, bitcast=True)",
        "    pr = tl.gather(real, peer, 0)",
        "    pi = tl.gather(imag, peer, 0)",
        f"    take = tl.load(roots_ptr + {0 if inverse else points} + j).to(tl.int32, bitcast=True)",
        "    real = tl.gather(real, take, 0)",
        "    imag = tl.gather(imag, take, 0)",
        f"    wr = tl.load(roots_ptr + {3 * points} + j)",
        f"    wi = tl.load(roots_ptr + {4 * points} + j)",
    ]
    if inverse:
        if binary:
            lines += [
                f"    extra = tl.load({edge} + nyquist, lane < 2 * nbatch, 0.0)",
                f"    ny, unused = tl.split(tl.reshape(extra, ({pack}, 2)))",
                f"    pr = tl.where(j < {pack}, tl.gather(ny, j % {pack}, 0), pr)",
            ]
        lines += [
            f"    mask = tl.load(roots_ptr + {5 * points} + j)",
            "    imag = imag * mask",
            "    pi = pi * mask",
        ]
    elif binary:
        # Keep both outputs in the vector domain. A short extract from
        # this full butterfly tile can scalarize the whole recurrence.
        lines.append("    ny = real - imag")
    lines += [
        "    dr, di = real - pr, imag + pi",
        "    tr, ti = wr * di + wi * dr, wi * di - wr * dr",
    ]
    if inverse:
        lines += [
            "    real = real + pr - tr",
            "    imag = imag - pi - ti",
        ]
    else:
        lines += [
            "    real = 0.5 * (real + pr + tr)",
            "    imag = 0.5 * (imag - pi + ti)",
        ]


def emit_vector_axis_fft(spec, cfg, emit_stages, root_elements):
    """Compose an odd codelet with a sliced binary FFT.

    Good-Thomas maps each input to (digit * power + j * odd) modulo
    n, with optional Hermitian reflection. The output map selects
    (k % odd, k % power) in the final register layout. For contiguous
    frequency bands use a phased last digit instead. Both approaches
    fold the physical layout change into local operations.
    """
    src, dst = spec.input_axis, spec.output_axis
    n, padded, pack = spec.length, cfg.block_size, cfg.batch_pack
    power = n & -n
    odd = n // power
    digits = padded // power
    points = pack * padded
    forward = cfg.real_boundary == "packed_r2c_direct"
    inverse = cfg.real_boundary == "c2r_direct"
    pack_real = cfg.real_boundary == "packed_r2c"
    unpack_real = cfg.real_boundary == "packed_c2r"
    a, b = cfg.tile_size, power // cfg.tile_size
    # An aligned group of lines or low binary frequencies lets the last
    # codelet consume a whole sector per digit without a narrow transpose.
    tail = a if b > 1 else pack
    late_odd = odd != 1 and tail >= VECTOR_DIF_SECTOR_WORDS and not spec.conv_length
    name = f"v2_vector_axis_{spec.direction}_n{n}_p{pack}_a{a}"
    if spec.conv_length:
        name += f"_chirp{spec.conv_length}"
    if spec.vector_persistent_axis:
        name += "_persistent"
    groups = src.lines // src.inner_lines if src.inner_lines else 1
    planar_in = spec.vector_axis_planar and src.transposed
    pair_gather = late_odd and cfg.real_boundary == "none" and not planar_in
    planar_out = spec.vector_axis_planar and (not src.transposed or dst.group_pitch != dst.inner_lines)
    # Consecutive low frequencies form a full output slab. Phased odd
    # butterflies can place those slabs directly without a padded gather.
    bands = not cfg.use_pfa
    if spec.vector_axis_planar:
        name += "_planar"
    if groups > 1:
        name += f"_groups{groups}"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    plane_index = tl.program_id(1).to(tl.int64)",
    ]
    start = f"tl.program_id(0).to(tl.int64) * {pack}"
    if spec.vector_persistent_axis:
        lines.append(f"    for tile in range({start}, nbatch, tl.num_programs(0) * {pack}):")
    else:
        lines.append(f"    tile = {start}")
    body = len(lines)
    lines += [
        f"    row = tile + tl.arange(0, {pack})",
        f"    k = tl.arange(0, {padded})",
        f"    word = tl.arange(0, {2 * padded})",
        f"    lane = tile * 2 + tl.arange(0, {2 * pack})",
        f"    j = tl.arange(0, {points})",
    ]
    if groups > 1:
        lines += [
            f"    group = plane_index % {groups}",
            f"    plane = plane_index // {groups}",
            f"    base = plane * {src.plane_pitch} + group * {src.group_pitch}",
        ]
    else:
        lines += ["    plane = plane_index", f"    base = plane * {src.plane_pitch}"]
    width = n // 2 + 1 if inverse else n + int(unpack_real)
    complete_in = (src.inner_lines or src.lines) % pack == 0 and width == padded
    if planar_in:
        mask = "" if complete_in else ", live, 0.0"
        lines += [
            f"    pos = base + plane * {src.plane_pitch} + k[:, None] * {src.row_pitch} + row[None, :]",
            f"    live = (k[:, None] < {n}) & (row[None, :] < nbatch)",
            f"    real = tl.reshape(tl.load(in_ptr + pos{mask}), ({points},))",
            f"    imag = tl.reshape(tl.load(in_ptr + pos + {src.plane_pitch}{mask}), ({points},))",
        ]
    elif forward:
        lines += [
            f"    pos = base + row[:, None] * {src.row_pitch} + k[None, :]",
            "    raw = tl.load(in_ptr + pos)" if complete_in else
            f"    raw = tl.load(in_ptr + pos, (row[:, None] < nbatch) & (k[None, :] < {n}), 0.0)",
            f"    real = tl.reshape(raw, ({points},))",
            f"    imag = tl.zeros(({points},), tl.float32)",
        ]
    else:
        if src.transposed:
            lines += [
                f"    pos = 2 * (base + k[:, None] * {src.row_pitch}) + lane[None, :]",
                f"    live = (k[:, None] < {width}) & (lane[None, :] < 2 * nbatch)",
            ]
        else:
            factor = 1 if pack_real else 2
            lines += [
                f"    pos = {factor} * (base + row[:, None] * {src.row_pitch}) + word[None, :]",
                f"    live = (row[:, None] < nbatch) & (word[None, :] < {2 * width})",
            ]
        lines += [
            "    raw = tl.load(in_ptr + pos)" if complete_in else "    raw = tl.load(in_ptr + pos, live, 0.0)",
            f"    raw = tl.reshape(raw, ({2 * points},))" if pair_gather else
            f"    real, imag = tl.split(tl.reshape(raw, ({points}, 2)))",
        ]
    if spec.conv_length:
        _emit_chirp_fft(lines, spec, cfg, emit_stages, root_elements)
    else:
        if unpack_real:
            if odd == 1:
                lines.append(f"    nyquist = 2 * (base + {n * src.row_pitch}) + lane")
            _emit_fold(lines, points, pack, True, odd == 1)
        elif pair_gather:
            lines += [
                "    take = tl.load(roots_ptr + j).to(tl.int32, bitcast=True) * 2",
                "    real = tl.gather(raw, take, 0)",
                "    imag = tl.gather(raw, take + 1, 0)",
            ]
        elif odd != 1 or inverse or (not src.transposed and pack > 1):
            lines += [
                "    take = tl.load(roots_ptr + j).to(tl.int32, bitcast=True)",
                "    real = tl.gather(real, take, 0)",
            ]
            if not forward:
                lines.append("    imag = tl.gather(imag, take, 0)")
        offset = (6 if unpack_real else 5 if pack_real else 3 if bands else 2) * points
        if inverse:
            # DC and Nyquist have no imaginary input component.
            lines.append(f"    imag = imag * tl.load(roots_ptr + {offset} + j)")
            offset += points
        if odd != 1 and not late_odd:
            _emit_odd_bank(lines, odd, points, spec.direction)
            slab = power * pack
            for var in ("real", "imag"):
                lines.append(f"    {var} = tl.reshape(tl.trans(tl.reshape({var}, ({digits}, {slab}))), ({points},))")

        def binary(length, start):
            emit_stages(lines, replace(spec, length=length), replace(cfg, batch_pack=1),
                        autosort=True, root_offset=start, trailing=points // length, slices=True, expanded_roots=True)
            return start + root_elements(length, points)

        offset = binary(a, offset)
        if b > 1:
            lines += [
                f"    wr = tl.load(roots_ptr + {offset} + j)",
                f"    wi = tl.load(roots_ptr + {offset + points} + j)",
                "    real, imag = _cmul(real, imag, wr, wi)",
            ]
            for var in ("real", "imag"):
                lines.append(f"    {var} = tl.reshape(tl.trans(tl.reshape({var}, ({a}, {points // a}))), ({points},))")
            binary(b, offset + 2 * points)
        if late_odd:
            _emit_odd_bank(lines, odd, points, spec.direction, trailing=tail, bands=bands)
        if pack_real:
            _emit_fold(lines, points, pack, False, odd == 1)
        elif not bands and (odd != 1 or (pack > 1 and (not dst.transposed or b > 1))):
            lines += [
                f"    take = tl.load(roots_ptr + {points} + j).to(tl.int32, bitcast=True)",
                "    real = tl.gather(real, take, 0)",
            ]
            if not inverse:
                lines.append("    imag = tl.gather(imag, take, 0)")
    lines.append(f"    base = plane * {dst.plane_pitch}")
    if dst.inner_lines:
        lines.append(f"    base += group * {dst.group_pitch}")
        if dst.group_pitch != dst.inner_lines:
            phase = 2 * points + root_elements(n, points)
            lines += [
                f"    idx = {phase} + group * {2 * points} + j",
                "    wr = tl.load(roots_ptr + idx)",
                f"    wi = tl.load(roots_ptr + idx + {points})",
                "    real, imag = _cmul(real, imag, wr, wi)",
            ]
    width = n // 2 + 1 if forward else n + int(pack_real)
    complete_out = (dst.inner_lines or dst.lines) % pack == 0 and width == padded
    if bands:
        for d in range(odd):
            if planar_out:
                lines += [
                    f"    pos = 2 * base + tile * {dst.row_pitch} + {d * power} + p",
                    f"    tl.store(out_ptr + pos, x{d}r)",
                    f"    tl.store(out_ptr + pos + {dst.plane_pitch}, x{d}i)",
                ]
            elif dst.transposed:
                mask = "" if dst.lines % pack == 0 else ", lane[None, :] < 2 * nbatch"
                lines += [
                    f"    freq = {d * power} + tl.arange(0, {power})",
                    f"    pos = 2 * (base + freq[:, None] * {dst.row_pitch}) + lane[None, :]",
                    f"    value = tl.reshape(tl.join(x{d}r, x{d}i), ({power}, {2 * pack}))",
                    f"    tl.store(out_ptr + pos, value{mask})",
                ]
            else:
                lines += [
                    f"    pos = 2 * (base + tile * {dst.row_pitch} + {d * power}) + tl.arange(0, {2 * power})",
                    f"    value = tl.reshape(tl.join(x{d}r, x{d}i), ({2 * power},))",
                    "    tl.store(out_ptr + pos, value)",
                ]
    elif planar_out:
        mask = "" if complete_out else ", live"
        shape = (padded, pack) if dst.transposed else (pack, padded)
        lines.append(f"    base += plane * {dst.plane_pitch}")
        if dst.transposed:
            lines += [
                f"    pos = base + k[:, None] * {dst.row_pitch} + row[None, :]",
                f"    live = (k[:, None] < {n}) & (row[None, :] < nbatch)",
            ]
        else:
            lines += [
                f"    pos = base + row[:, None] * {dst.row_pitch} + k[None, :]",
                f"    live = (row[:, None] < nbatch) & (k[None, :] < {n})",
            ]
        lines += [
            f"    tl.store(out_ptr + pos, tl.reshape(real, {shape}){mask})",
            f"    tl.store(out_ptr + pos + {dst.plane_pitch}, tl.reshape(imag, {shape}){mask})",
        ]
    elif inverse:
        lines += [
            f"    pos = base + row[:, None] * {dst.row_pitch} + k[None, :]",
            f"    live = (row[:, None] < nbatch) & (k[None, :] < {n})",
            f"    value = tl.reshape(real, ({pack}, {padded}))",
        ]
    else:
        if pack_real and odd == 1:
            lines += [
                f"    extra = tl.reshape(tl.join(ny, tl.zeros(({points},), tl.float32)), ({2 * points},))",
                f"    q = tl.arange(0, {2 * points})",
                f"    nyquist = 2 * (base + {n * dst.row_pitch} + tile) + q",
                f"    tl.store(out_ptr + nyquist, extra, (q < {2 * pack}) & (q + 2 * tile < 2 * nbatch))",
            ]
        if forward or pack_real:
            freq = f"j // {pack}" if dst.transposed else f"j % {padded}"
            lines += [
                f"    freq = {freq}",
                f"    imag = tl.where((freq == 0) | (freq == {width - 1}), 0.0, imag)",
            ]
        if dst.transposed:
            lines += [
                f"    pos = 2 * (base + k[:, None] * {dst.row_pitch}) + lane[None, :]",
                f"    live = (k[:, None] < {width}) & (lane[None, :] < 2 * nbatch)",
                f"    value = tl.reshape(tl.join(real, imag), ({padded}, {2 * pack}))",
            ]
        else:
            factor = 1 if unpack_real else 2
            lines += [
                f"    pos = {factor} * (base + row[:, None] * {dst.row_pitch}) + word[None, :]",
                f"    live = (row[:, None] < nbatch) & (word[None, :] < {2 * width})",
                f"    value = tl.reshape(tl.join(real, imag), ({pack}, {2 * padded}))",
            ]
    if not planar_out and not bands:
        lines.append("    tl.store(out_ptr + pos, value)" if complete_out else "    tl.store(out_ptr + pos, value, live)")
    if spec.vector_persistent_axis:
        lines[body:] = ["    " + line for line in lines[body:]]
    return name, "\n".join(lines) + "\n", params, (odd,) if odd > 1 and not spec.conv_length else ()
