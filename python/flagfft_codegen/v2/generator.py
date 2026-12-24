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

"""Unified V2 Triton kernel generator for FlagFFT.

Single generator supporting:
  - Universal pure-Triton fallback paths covering 1D (Stockham, DIT/DIF Leaf,
    DirectDFT, FourStep twiddle-transpose, Bluestein prepare/pointwise/finish,
    real/Hermitian boundaries) and 2D/3D transposes.
  - Slice 1 orthogonal optimization paths for 1D C2C/Z2Z Leaf kernels:
      * ``wave_dif`` (warp/wave-local register FFT parameterized over warp_size)
      * ``dif_register`` (register-tiled radix-4/2 DIF for arbitrary power-of-2)
      * ``dit_register`` (auto-sort power-of-2 Stockham & thread-local mixed-radix)
      * orthogonal IO (``scalar`` / ``packed_u64``), twiddle
        (``compute`` / ``fast_trig`` / ``recurrence`` / ``table``),
        ``batch_pack``, and ``reorder_output_in_wave``.

ZERO vendor or backend name branches exist anywhere in this module.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any

from .capabilities import HardwareCapabilities
from .config import (
    MAX_POWER2_LEAF_LENGTH,
    FOURSTEP_COL_LAYOUTS,
    FOURSTEP_COLUMN_SEGMENTS,
    FOURSTEP_ROW_LAYOUTS,
    FOURSTEP_TWIDDLE_GROUP_SIZE,
    PACKED_FOURSTEP_BOUNDARIES,
    PRIME_KERNELS,
    SUPPORTED_CODELET_RADICES,
    VECTOR_LEAVES,
    OptimizationConfig,
    TransformSpec,
    TwiddleMode,
    choose_ct2d_split,
    cooperative_pfa_active,
    cooperative_radix_limit,
    cooperative_radices,
    cooperative_smem_pitch,
    resident_stockham_digit_major,
    factorize_radices,
    grouped_pitched_axis,
    is_power_of_two,
    next_power_of_two,
    real_band_factors,
    short_pitched_real_axis,
    tensor_axes,
    validate_config,
    vector_ct_factors,
)
from .prime import _axis_address, emit_prime, emit_prime_pair_unpack
from .primitives import (
    arg_signature,
    emit_codelet_call,
    emit_complex_load,
    emit_complex_store,
    emit_module_header,
    emit_smem_alloc,
    emit_smem_barrier,
    emit_trig,
    phase_angle,
    smem_ptr,
)


@dataclass(frozen=True)
class GeneratedKernelV2:
    """Complete emitted Triton module and launch contract."""

    kernel_name: str
    source: str
    arg_names: tuple[str, ...]
    signature: str
    num_warps: int
    num_stages: int
    warp_size: int
    batch_per_block: int
    block_size: int
    tile_size: int
    requires_root_table: bool
    fourstep_twiddle_group_size: int
    fourstep_twiddle_stride: int
    fourstep_twiddle_crt_step: int
    source_digest: str
    config: OptimizationConfig
    pfa_active: bool
    capabilities_fingerprint: str
    outer_pack: int = 1
    vector_root_axes: tuple[int, ...] = ()
    vector_root_prefix: int = 0
    blocks_per_transform: int = 1

    def metadata(self, module_path: str) -> dict[str, Any]:
        metadata = {
            "v2_schema_version": 1,
            "kernel_name": self.kernel_name,
            "module_path": module_path,
            "arg_names": list(self.arg_names),
            "signature": self.signature,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "warp_size": self.warp_size,
            "block_threads": self.num_warps * self.warp_size,
            "batch_per_block": self.batch_per_block,
            "block_size": self.block_size,
            "tile_size": self.tile_size,
            "requires_root_table": self.requires_root_table,
            "fourstep_twiddle_group_size": self.fourstep_twiddle_group_size,
            "fourstep_twiddle_stride": self.fourstep_twiddle_stride,
            "fourstep_twiddle_crt_step": self.fourstep_twiddle_crt_step,
            "source_digest": self.source_digest,
            "profile_id": self.capabilities_fingerprint,
            "config": self.config.to_dict(),
            "pfa_active": self.pfa_active,
            "outer_pack": self.outer_pack,
        }
        if self.vector_root_axes:
            metadata["vector_root_axes"] = list(self.vector_root_axes)
            metadata["vector_root_prefix"] = self.vector_root_prefix
        if self.blocks_per_transform > 1:
            metadata["blocks_per_transform"] = self.blocks_per_transform
        return metadata


def _sign(direction: str) -> float:
    return 1.0 if direction == "inverse" else -1.0


def _fmt_float(value: float) -> str:
    if abs(value) < 1e-15:
        return "0.0"
    if abs(value - 1.0) < 1e-15:
        return "1.0"
    if abs(value + 1.0) < 1e-15:
        return "-1.0"
    return repr(float(value))


def _bit_reverse_expr(var: str, bits: int) -> str:
    if bits <= 0:
        return "0"
    terms = [f"((({var} >> {b}) & 1) << {bits - 1 - b})" for b in range(bits)]
    return "(" + " | ".join(terms) + ")"


def _power2_radix4_factors(length: int) -> tuple[int, ...]:
    """Decompose power-of-two ``length`` into radix-4 stages plus optional trailing 2."""
    rem = length
    factors: list[int] = []
    while rem >= 4:
        factors.append(4)
        rem //= 4
    if rem == 2:
        factors.append(2)
    return tuple(factors)


def _radix_split_lines(
    indent: str,
    src_var: str,
    out_vars: list[str],
    radix: int,
) -> list[str]:
    """Split a tensor whose last dimension is ``radix`` (2 or 4) via binary ``tl.split``."""
    if radix == 2:
        return [f"{indent}{out_vars[0]}, {out_vars[1]} = tl.split({src_var})"]
    if radix == 4:
        return [
            f"{indent}_sp0, _sp1 = tl.split({src_var})",
            f"{indent}{out_vars[0]}, {out_vars[2]} = tl.split(_sp0)",
            f"{indent}{out_vars[1]}, {out_vars[3]} = tl.split(_sp1)",
        ]
    raise ValueError(f"unsupported binary split radix={radix}")


def _radix_join_expr(in_vars: list[str], radix: int) -> str:
    """Recombine 2 or 4 tensors into a trailing ``(2,)`` or ``(2, 2)`` axis via ``tl.join``."""
    if radix == 2:
        return f"tl.join({in_vars[0]}, {in_vars[1]})"
    if radix == 4:
        return f"tl.join(tl.join({in_vars[0]}, {in_vars[2]}), tl.join({in_vars[1]}, {in_vars[3]}))"
    raise ValueError(f"unsupported binary join radix={radix}")


# ---------------------------------------------------------------------------
# Slice 1 Leaf Emitters (Wave-DIF, Register-DIF, Register-DIT / Mixed-Radix)
# ---------------------------------------------------------------------------


def _leaf_parameters(spec: TransformSpec, cfg: OptimizationConfig, use_table: bool = False) -> list[str]:
    params = ["in_ptr", "out_ptr"]
    if use_table or cfg.uses_real_roots(spec) or cfg.io_layout == "fourstep_col_prepare":
        params.append("roots_ptr")
    if cfg.io_layout in FOURSTEP_ROW_LAYOUTS and cfg.fourstep_twiddle in ("table", "recurrence"):
        params.append("twiddle_ptr")
    return params + ["nbatch", "in_dist", "out_dist"]


def _root_index(spec: TransformSpec, cfg: OptimizationConfig, index: str) -> str:
    if cfg.io_layout in FOURSTEP_COLUMN_SEGMENTS:
        return f"({index}) * {spec.n2 // spec.length}"
    return f"({index}) * 2" if cfg.uses_real_roots(spec) else index


_FOURSTEP_RECURRENCE_INTERVAL = 8


def _fourstep_recurrence_stride(
    spec: TransformSpec, cfg: OptimizationConfig, factors: tuple[int, ...],
) -> int:
    if (cfg.algorithm == "coop_smem" and cfg.io_layout in FOURSTEP_ROW_LAYOUTS
            and cfg.fourstep_twiddle == "recurrence"):
        return spec.length // factors[-1]
    return 0


def _fourstep_outer_pack(spec: TransformSpec, cfg: OptimizationConfig) -> int:
    """Pack adjacent plane lines for a strided FourStep load or store."""
    if cfg.algorithm != "coop_smem" or cfg.io_layout == "contiguous":
        return 1
    edge = spec.input_axis if cfg.io_layout in FOURSTEP_ROW_LAYOUTS else spec.output_axis
    if edge and edge.transposed and edge.row_pitch * spec.complex_bytes >= 128 and edge.lines >= cfg.inner_pack:
        return cfg.inner_pack
    return 1


class _LeafIO:
    """Index mapping and real packing at the edges of an existing CTA FFT."""

    def __init__(self, spec: TransformSpec, cfg: OptimizationConfig, lines: list[str]):
        self.spec = spec
        # Preserve complete pairs in masked CT banks and the compact inverse
        # boundary. A transposed endpoint keeps its distinct strided access.
        contiguous_rows = cfg.io_layout == "contiguous" and not any(
            axis is not None and axis.transposed for axis in (spec.input_axis, spec.output_axis)
        )
        masked_ct = cfg.algorithm == "ct2d_register" and not is_power_of_two(spec.length)
        if (cfg.io_mode == "scalar" and spec.dtype == "complex64" and contiguous_rows
                and (masked_ct or cfg.real_boundary == "packed_c2r")):
            cfg = replace(cfg, io_mode="interleaved_pair")
        self.cfg = cfg
        self.lines = lines

    def bases(self, row: str = "row") -> list[str]:
        self.row = row
        spec, cfg = self.spec, self.cfg
        if cfg.io_layout == "contiguous":
            in_base = spec.input_axis.base(row) if spec.input_axis else f"{row} * in_dist"
            out_base = spec.output_axis.base(row) if spec.output_axis else f"{row} * out_dist"
            axis = grouped_pitched_axis(spec)
            order = []
            if axis:
                groups = axis.lines // axis.inner_lines
                pack = cfg.leaf_pack
                # Within a batch, distribute consecutive CTAs across nearby
                # groups while keeping neighboring lines together in each tile.
                # A partial batch in autotune retains its original line order.
                order = [
                    f"    _row_index = {row}.to(tl.int32)",
                    f"    _row_batch = _row_index // {axis.lines}",
                    f"    _row_local = _row_index % {axis.lines}",
                    f"    _row_block = _row_local // {pack}",
                    f"    _ordered = (_row_block % {groups}) * {axis.inner_lines}"
                    f" + (_row_block // {groups}) * {pack} + _row_local % {pack}",
                    f"    {row} = tl.where(_row_batch < nbatch // {axis.lines},"
                    f" _row_batch * {axis.lines} + _ordered, _row_index)",
                ]
            return [*order, f"    in_base = {in_base}", f"    out_base = {out_base}"]
        input_pitch = spec.n2 // 2 + 1 if spec.fold_hermitian_rows else spec.n2
        if cfg.io_layout in FOURSTEP_COLUMN_SEGMENTS:
            return [
                "    outer = tl.program_id(1).to(tl.int64)",
                f"    _column = ({row} % {spec.n1}).to(tl.int32)",
                f"    _subline = ({row} // {spec.n1}).to(tl.int32)",
                "    in_base = outer * in_dist + _column",
                "    out_base = outer * out_dist + _column",
            ]
        if spec.single_outer_batch:
            # The caller offsets the pointers before launching this tile.
            in_scale = f" * {input_pitch}" if cfg.io_layout in FOURSTEP_COL_LAYOUTS else ""
            return [
                f"    {row} = {row}.to(tl.int32)",
                f"    in_base = {row}{in_scale}",
                f"    out_base = {row}" + (f" * {spec.n1}" if spec.segmented_fourstep_row else ""),
            ]
        in_base = f"outer * in_dist + {row}"
        if cfg.io_layout in FOURSTEP_COL_LAYOUTS:
            in_base += f" * {input_pitch}"
        if spec.input_axis:
            in_base = spec.input_axis.base("outer")
        out_base = spec.output_axis.base("outer") if spec.output_axis else f"outer * out_dist + {row}"
        if spec.segmented_fourstep_row:
            out_base += f" * {spec.n1}"
        return [
            *(["    outer = tl.program_id(1).to(tl.int64)"]
              if _fourstep_outer_pack(spec, cfg) == 1 else []),
            *(["    hermitian_ptr = in_ptr + outer * in_dist * 2"]
              if cfg.io_layout == "fourstep_hermitian_row" and not spec.input_axis else []),
            f"    in_base = {in_base}",
            f"    out_base = {out_base}",
        ]

    def input_index(self, index: str) -> str:
        if self.cfg.io_layout in FOURSTEP_COLUMN_SEGMENTS:
            return self._column_index("in_base", index)
        if self.spec.input_axis:
            if self.cfg.io_layout in FOURSTEP_ROW_LAYOUTS:
                index = f"{self.row} + ({index}) * {self.spec.n2}"
            return f"in_base + {self.spec.input_axis.offset(index)}"
        scale = f" * {self.spec.n2}" if self.cfg.io_layout in FOURSTEP_ROW_LAYOUTS else ""
        return f"in_base + ({index}){scale}"

    def output_index(self, index: str) -> str:
        if self.spec.segmented_fourstep_row:
            return f"out_base + ({index})"
        if self.cfg.io_layout == "fourstep_col_prepare":
            return f"out_base + (_subline * {self.spec.length} + ({index})) * {self.spec.n1}"
        if self.cfg.io_layout == "fourstep_col_finish":
            return self._column_index("out_base", index)
        if self.spec.output_axis:
            if self.cfg.io_layout in FOURSTEP_COL_LAYOUTS:
                index = f"{self.row} + ({index}) * {self.spec.n1}"
            return f"out_base + {self.spec.output_axis.offset(index)}"
        scale = self.spec.n2 if self.cfg.io_layout in FOURSTEP_ROW_LAYOUTS else (
            self.spec.n1 if self.cfg.io_layout in FOURSTEP_COL_LAYOUTS else 1
        )
        if self.spec.fold_hermitian_rows and self.cfg.io_layout == "fourstep_hermitian_row":
            scale = self.spec.n2 // 2 + 1
        return f"out_base + ({index})" + (f" * {scale}" if scale != 1 else "")

    def _column_index(self, base: str, index: str) -> str:
        # CT column index j + Q*j_p in prepare and p + P*j_q in finish.
        return f"{base} + (_subline + ({index}) * {self.spec.n2 // self.spec.length}) * {self.spec.n1}"

    def load_contiguous_pairs(self, real: str, imag: str, *, scalar_base: bool = False) -> None:
        pack, n = self.cfg.leaf_pack, self.spec.length
        width = next_power_of_two(n)
        base = "in_base" if scalar_base else "in_base * 2"
        mask = "valid" if n == width else f"valid & (_io_lane < {2 * n})"
        self.lines.extend([
            f"    _io_lane = tl.arange(0, {2 * width})[None, :]",
            f"    _io_raw = tl.load(in_ptr + {base} + _io_lane, mask={mask}, other=0.0)",
            f"    {real}, {imag} = tl.split(tl.reshape(_io_raw, ({pack}, {width}, 2)))",
        ])

    def store_contiguous_pairs(self, real: str, imag: str, mask: str, *, scalar_base: bool = False) -> None:
        pack, n = self.cfg.leaf_pack, self.spec.length
        width = next_power_of_two(n)
        base = "out_base" if scalar_base else "out_base * 2"
        if n != width:
            mask = f"({mask}) & (_io_lane < {2 * n})"
        self.lines.extend([
            f"    _io_lane = tl.arange(0, {2 * width})[None, :]",
            f"    _io_raw = tl.reshape(tl.join({real}, {imag}), ({pack}, {2 * width}))",
            f"    tl.store(out_ptr + {base} + _io_lane, _io_raw, mask={mask})",
        ])

    def load(self, index: str, mask: str, r: str, i: str, tmp: str) -> None:
        spec, cfg, lines = self.spec, self.cfg, self.lines
        idx = self.input_index(index)
        kwargs = dict(io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr", mask_expr=mask)
        if cfg.io_layout == "fourstep_real_row" or cfg.real_boundary == "packed_r2c_direct":
            lines.extend([
                f"    {r} = tl.load(in_ptr + {idx}, mask={mask}, other=0.0)",
                f"    {i} = tl.zeros({r}.shape, dtype={spec.real_dtype_str})",
            ])
            return
        if cfg.real_boundary == "c2r_direct":
            n = spec.length
            lines.extend([
                f"    _k = {index}",
                f"    _negative = _k > {n // 2}",
                f"    _src_k = tl.where(_negative, {n} - _k, _k)",
            ])
            lines.extend(emit_complex_load("    ", idx_expr=self.input_index("_src_k"),
                                          r_var=r, i_var=i, pair_var=tmp, **kwargs))
            lines.append(f"    {i} = tl.where((_k == 0) | (_k == {n // 2}), 0.0,"
                         f" tl.where(_negative, -{i}, {i}))")
            return
        if cfg.io_mode == "vector_interleaved" and cfg.io_layout == "contiguous" and index == "idx" and (
            not spec.input_axis or not spec.input_axis.transposed
        ) and cfg.real_boundary != "packed_c2r":
            self.load_contiguous_pairs(r, i, scalar_base=cfg.real_boundary == "packed_r2c")
            return
        if cfg.real_boundary == "packed_r2c":
            idx = f"in_base + ({index}) * 2" if not spec.input_axis else self.input_index(f"({index}) * 2")
            second = f"{idx} + 1" if not spec.input_axis else self.input_index(f"({index}) * 2 + 1")
            if cfg.io_mode == "interleaved_pair" and (not spec.input_axis or not spec.input_axis.transposed):
                lines.append(
                    f"    {r}, {i} = tl.split(tl.load(in_ptr + tl.expand_dims({idx}, -1) + "
                    f"tl.arange(0, 2), mask=tl.expand_dims({mask}, -1), other=0.0))"
                )
                return
            if cfg.io_mode == "packed_u64":
                # The padded real distance is in scalars and is always even in-place.
                lines.extend(emit_complex_load(
                    "    ", idx_expr=f"in_base // 2 + ({index})", r_var=r, i_var=i,
                    pair_var=tmp, **kwargs,
                ))
            else:
                lines.extend([
                    f"    {r} = tl.load(in_ptr + {idx}, mask={mask}, other=0.0)",
                    f"    {i} = tl.load(in_ptr + {second}, mask={mask}, other=0.0)",
                ])
            return
        if cfg.io_mode == "vector_interleaved" and cfg.real_boundary == "packed_c2r" and index == "idx" and (
            not spec.input_axis or not spec.input_axis.transposed
        ):
            self.load_contiguous_pairs(r, i)
            n = spec.length
            pr, pi = self.gather_pair(r, i, f"({n} - idx) % {n}", (cfg.leaf_pack, next_power_of_two(n)))
            lines.extend([
                f"    _nyquist = tl.load(in_ptr + 2 * (in_base + {n}), mask=valid, other=0.0)",
                f"    _peer_r = tl.where(idx == 0, _nyquist, {pr})",
                f"    _peer_i = tl.where(idx == 0, 0.0, {pi})",
            ])
            self._unpack_hermitian_pairs(index, r, i)
            return
        if spec.fused_packed_inverse_row:
            n = spec.n1 * spec.n2
            k = f"{tmp}_frequency"
            lines.append(f"    {k} = {self.row} + ({index}) * {spec.n2}")
            lines.extend(emit_complex_load("    ", idx_expr=idx, r_var=r, i_var=i, pair_var=tmp, **kwargs))
            lines.extend(emit_complex_load(
                "    ", idx_expr=f"outer * in_dist + {n} - {k}",
                r_var="_peer_r", i_var="_peer_i", pair_var="_peer", **kwargs,
            ))
            self._compute_phase(k, math.pi / n, "fast_trig")
            self._combine_hermitian_pairs(k, r, i)
            return
        if cfg.io_layout == "fourstep_hermitian_row":
            n = spec.n1 * spec.n2
            pointer = "in_ptr" if spec.single_outer_batch else "hermitian_ptr"
            row = f"{self.row}.to(tl.int32)" if 2 * n < (1 << 31) else self.row
            lines.extend([
                f"    {tmp}_k = {row} + ({index}) * {spec.n2}",
                f"    {tmp}_reflect = {tmp}_k > {n // 2}",
            ])
            idx = f"tl.where({tmp}_reflect, {n} - {tmp}_k, {tmp}_k)"
            if spec.input_axis:
                pointer = "in_ptr"
                idx = f"in_base + {spec.input_axis.offset(idx)}"
            if spec.aligned_complex_edge:
                offset = f"({idx}) * 2"
                lines.append(
                    f"    {r}, {i} = tl.split(tl.load({pointer} + tl.expand_dims({offset}, -1) "
                    f"+ tl.arange(0, 2), mask=tl.expand_dims({mask}, -1), other=0.0))"
                )
            else:
                kwargs["ptr_expr"] = pointer
                lines.extend(emit_complex_load("    ", idx_expr=idx, r_var=r, i_var=i, pair_var=tmp, **kwargs))
            edge = f"({tmp}_k == 0)" + (f" | ({tmp}_k == {n // 2})" if n % 2 == 0 else "")
            lines.append(f"    {i} = tl.where({edge}, 0.0, tl.where({tmp}_reflect, -{i}, {i}))")
            return
        if spec.fold_hermitian_rows and cfg.io_layout == "fourstep_c2r_col":
            # The inverse FourStep phase cancels the shift from reflecting
            # j1 and j2 together. Each scratch column is Hermitian at fixed k1.
            lines.append(f"    {tmp}_reflected = ({index}) > {spec.n2 // 2}")
            idx = f"in_base + tl.where({tmp}_reflected, {spec.n2} - ({index}), ({index}))"
            lines.extend(emit_complex_load("    ", idx_expr=idx, r_var=r, i_var=i, pair_var=tmp, **kwargs))
            lines.append(f"    {i} = tl.where({tmp}_reflected, -{i}, {i})")
            return
        paired_spectrum = (cfg.real_boundary == "packed_c2r" and spec.input_axis is not None
                           and spec.input_axis.transposed)
        paired_ct_input = (
            cfg.real_boundary == "none" and cfg.algorithm == "ct2d_register"
            and cfg.io_layout == "contiguous" and not is_power_of_two(spec.length)
            and (not spec.input_axis or not spec.input_axis.transposed)
        )
        if cfg.io_mode == "scalar" and spec.dtype == "complex64" and (paired_spectrum or paired_ct_input):
            # Pair the pitched spectrum or contiguous CT input independently of the output store.
            kwargs["io_mode"] = "interleaved_pair"
        lines.extend(emit_complex_load("    ", idx_expr=idx, r_var=r, i_var=i, pair_var=tmp, **kwargs))
        if cfg.real_boundary != "packed_c2r":
            return
        n = spec.length
        lines.extend(emit_complex_load(
            "    ", idx_expr=self.input_index(f"{n} - ({index})"), r_var="_peer_r",
            i_var="_peer_i", pair_var="_peer", **kwargs,
        ))
        self._unpack_hermitian_pairs(index, r, i)

    def _unpack_hermitian_pairs(self, index: str, r: str, i: str) -> None:
        self._real_phase(index)
        self._combine_hermitian_pairs(index, r, i)

    def _combine_hermitian_pairs(self, index: str, r: str, i: str) -> None:
        self.lines.extend([
            f"    _dr = {r} - _peer_r",
            f"    _di = {i} + _peer_i",
            f"    _zr = {r} + _peer_r - (_wi * _dr + _wr * _di)",
            f"    _zi = {i} - _peer_i + (_wr * _dr - _wi * _di)",
            f"    {r}, {i} = tl.where(({index}) == 0, {r} + _peer_r, _zr), tl.where(({index}) == 0, _dr, _zi)",
        ])

    def _load_phase(self, ptr: str, index: str, mask: str | None, real: str, imag: str) -> None:
        mode = self.cfg.io_mode
        if mode == "vector_interleaved" and not is_power_of_two(self.spec.length):
            mode = "interleaved_pair"
        self.lines.extend(emit_complex_load(
            "    ", io_mode=mode, dtype=self.spec.dtype, ptr_expr=ptr,
            idx_expr=index, mask_expr=mask, r_var=real, i_var=imag, pair_var="_phase_pair",
        ))

    def _real_phase(self, index: str) -> None:
        step = _sign(self.spec.direction) * math.pi / self.spec.length
        if index.isdecimal():
            angle = int(index) * step
            self.lines.extend([
                f"    _wr = tl.full((), {_fmt_float(math.cos(angle))}, {self.spec.real_dtype_str})",
                f"    _wi = tl.full((), {_fmt_float(math.sin(angle))}, {self.spec.real_dtype_str})",
            ])
        elif self.cfg.uses_real_roots(self.spec):
            self._load_phase("roots_ptr", index, f"({index}) < {self.spec.length}", "_wr", "_wi")
        else:
            self._compute_phase(index, step, self.cfg.twiddle_mode)

    def _compute_phase(self, index: str, step: float, mode: TwiddleMode) -> None:
        self.lines.extend(emit_trig(
            "    ", twiddle_mode=mode, dtype=self.spec.dtype,
            angle_expr=phase_angle(index, _fmt_float(step), self.spec.dtype),
            cos_var="_wr", sin_var="_wi",
        ))

    def _fourstep_phase(self, index: str, row: str, mask: str) -> None:
        n1, n2 = self.spec.n1, self.spec.n2
        mode = self.cfg.fourstep_twiddle
        if mode == "table":
            self._load_phase("twiddle_ptr", f"({index}) * {n2} + {row}", mask, "_wr", "_wi")
        elif mode == "recurrence":
            # Reconstruct W^(row*k) from a group anchor and a short power of W^row.
            group = min(n1, FOURSTEP_TWIDDLE_GROUP_SIZE)
            self._load_phase(
                "twiddle_ptr", f"(({index}) // {group} + {group}) * {n2} + {row}",
                mask, "_anchor_r", "_anchor_i",
            )
            self._load_phase("twiddle_ptr", f"(({index}) % {group}) * {n2} + {row}",
                             mask, "_step_r", "_step_i")
            self.lines.append("    _wr, _wi = _cmul(_anchor_r, _anchor_i, _step_r, _step_i)")
        else:
            k = index if index.isdecimal() else f"({index}).to(tl.int64)"
            self._compute_phase(f"{k} * {row}", _sign(self.spec.direction) * math.tau / (n1 * n2), mode)

    def store(
        self, index: str, mask: str, r: str, i: str, tmp: str,
        *, row: str = "row", peer: tuple[str, str] | None = None, may_store_dc: bool = True,
        phase_prepared: bool = False, reflected_pair: bool = False,
    ) -> None:
        spec, cfg, lines = self.spec, self.cfg, self.lines
        linear_row = cfg.io_layout == "contiguous" and index == "idx" and (
            not spec.output_axis or not spec.output_axis.transposed
        )
        contiguous = linear_row and cfg.io_mode == "vector_interleaved"
        if cfg.real_boundary == "c2r_direct":
            lines.append(f"    tl.store(out_ptr + {self.output_index(index)}, {r}, mask={mask})")
            return
        if cfg.real_boundary == "packed_c2r":
            axis = spec.output_axis
            padded = axis is not None and (
                axis.row_pitch != 2 * spec.length or
                axis.plane_pitch != axis.lines * axis.row_pitch or axis.inner_lines != 0
            )
            if contiguous or (linear_row and padded and cfg.io_mode == "interleaved_pair"):
                # Write the logical real row as one linear tile within its
                # physical pitch, including when the buffer aliases the input.
                self.store_contiguous_pairs(r, i, mask, scalar_base=True)
                return
            if cfg.io_mode != "packed_u64":
                idx = f"out_base + ({index}) * 2" if not spec.output_axis else self.output_index(f"({index}) * 2")
                second = f"{idx} + 1" if not spec.output_axis else self.output_index(f"({index}) * 2 + 1")
                if cfg.io_mode == "interleaved_pair" and (not spec.output_axis or not spec.output_axis.transposed):
                    lines.append(
                        f"    tl.store(out_ptr + tl.expand_dims({idx}, -1) + tl.arange(0, 2), "
                        f"tl.join({r}, {i}), mask=tl.expand_dims({mask}, -1))"
                    )
                    return
                lines.extend([
                    f"    tl.store(out_ptr + {idx}, {r}, mask={mask})",
                    f"    tl.store(out_ptr + {second}, {i}, mask={mask})",
                ])
                return
            idx = f"out_base // 2 + ({index})"
        else:
            idx = self.output_index(index)

        if cfg.io_layout == "fourstep_c2r_col":
            lines.append(f"    tl.store(out_ptr + {idx}, {r}, mask={mask})")
            return
        if cfg.io_layout == "fourstep_r2c_col":
            n = spec.n1 * spec.n2
            k = f"{row} + ({index}) * {spec.n1}"
            mask = f"({mask}) & (({k}) <= {n // 2})"
            edge = f"(({k}) == 0)" + (f" | (({k}) == {n // 2})" if n % 2 == 0 else "")
            lines.append(f"    _hermitian_i = tl.where({edge}, 0.0, {i})")
            i = "_hermitian_i"

        def store_pair(offset: str, valid: str, real: str, imag: str) -> None:
            if spec.aligned_complex_edge and cfg.io_layout == "fourstep_r2c_col":
                lines.append(
                    f"    tl.store(out_ptr + tl.expand_dims(({offset}) * 2, -1) + tl.arange(0, 2), "
                    f"tl.join({real}, {imag}), mask=tl.expand_dims({valid}, -1))"
                )
                return
            lines.extend(emit_complex_store(
                "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
                idx_expr=offset, mask_expr=valid, r_expr=real, i_expr=imag, tmp_prefix=tmp,
            ))

        if cfg.io_layout in FOURSTEP_ROW_LAYOUTS:
            if not phase_prepared:
                self._fourstep_phase(index, row, mask)
            lines.append(f"    _fr, _fi = _cmul({r}, {i}, _wr, _wi)")
            r, i = "_fr", "_fi"
        if cfg.io_layout == "fourstep_col_prepare":
            self._load_phase("roots_ptr", f"_subline * ({index})", mask, "_wr", "_wi")
            lines.append(f"    _fr, _fi = _cmul({r}, {i}, _wr, _wi)")
            r, i = "_fr", "_fi"
        if cfg.real_boundary == "packed_r2c":
            assert peer is not None
            pr, pi = peer
            if not phase_prepared:
                self._real_phase(index)
            lines.extend([
                f"    _dr = {r} - {pr}",
                f"    _di = {i} + {pi}",
                f"    _xr = 0.5 * ({r} + {pr} + (_wi * _dr + _wr * _di))",
                f"    _xi = 0.5 * ({i} - {pi} + (_wi * _di - _wr * _dr))",
            ])
            if reflected_pair:
                # W_(2n)^(n-k) = -conj(W_(2n)^k). Both bins share the rotation.
                lines.extend([
                    f"    _qr = ({r} + {pr}) - _xr",
                    f"    _qi = _xi - ({i} - {pi})",
                ])
                store_pair(f"out_base + {spec.length} - ({index})",
                           f"({mask}) & (({index}) > 0) & (({index}) < {spec.length // 2})",
                           "_qr", "_qi")
            if may_store_dc:
                lines.append(f"    _xi = tl.where(({index}) == 0, 0.0, _xi)")
                if contiguous:
                    n, pack = spec.length, cfg.leaf_pack
                    lines.extend([
                        f"    _nyquist = tl.sum(tl.where(idx == 0, {r} - {i}, 0.0), axis=1)",
                        f"    _end = tl.reshape(tl.join(_nyquist, tl.zeros(({pack},), {spec.real_dtype_str})), ({pack}, 2))",
                        f"    tl.store(out_ptr + 2 * (out_base + {n}) + tl.arange(0, 2)[None, :], _end, mask=valid)",
                    ])
                else:
                    lines.extend([
                        f"    _nyquist = {r} - {i}",
                        f"    _zero = tl.full(_nyquist.shape, 0.0, {spec.real_dtype_str})"
                        if cfg.io_mode == "interleaved_pair" else
                        f"    _zero = tl.zeros((), dtype={spec.real_dtype_str})",
                    ])
                    # The offset and mask broadcast over the same shape as the values.
                    nyquist = f"out_base + ({index}) + {spec.length}"
                    if spec.output_axis:
                        nyquist = self.output_index(f"({index}) + {spec.length}")
                    store_pair(nyquist, f"({mask}) & (({index}) == 0)", "_nyquist", "_zero")
            r, i = "_xr", "_xi"
        if cfg.real_boundary == "packed_r2c_direct":
            mask = f"({mask}) & (({index}) < {spec.length // 2 + 1})"
            edge = f"(({index}) == 0)"
            if spec.length % 2 == 0:
                edge += f" | (({index}) == {spec.length // 2})"
            lines.append(f"    _hermitian_i = tl.where({edge}, 0.0, {i})")
            i = "_hermitian_i"
        if contiguous:
            if cfg.real_boundary == "packed_r2c_direct":
                mask = f"(valid & (_io_lane < {2 * (spec.length // 2 + 1)}))"
            self.store_contiguous_pairs(r, i, mask)
        else:
            store_pair(idx, mask, r, i)

    def coalesces_output(self) -> bool:
        axis = self.spec.output_axis
        pack = self.cfg.leaf_pack
        return (axis is not None and axis.transposed and pack > 1
                and self.cfg.io_layout == "contiguous" and self.cfg.real_boundary == "none"
                and all(pitch % pack == 0 for pitch in (
                    axis.lines, axis.row_pitch, axis.plane_pitch, axis.inner_lines, axis.group_pitch,
                )))

    def store_pitched(self, index: str, mask: str, real: str, imag: str,
                      lanes: int, *, interleaved: bool = False) -> None:
        """Store a codelet bank with neighboring transforms in the fast dimension."""
        pack = self.cfg.leaf_pack

        def coalesced(expr: str) -> str:
            if interleaved:
                return f"tl.reshape({expr}, ({lanes}, {pack}))"
            return f"tl.trans(tl.reshape({expr}, ({pack}, {lanes})))"

        lines = self.lines
        lines.append(f"    _store_k = {index}")
        # A full index bank preserves nontrivial frequency permutations.
        lines.append(f"    _store_idx = {coalesced(f'tl.broadcast_to(_store_k, {real}.shape)')}")
        lines.append(f"    _store_mask = {coalesced(f'tl.broadcast_to({mask}, {real}.shape)')}")
        saved_base = "_store_base"
        lines.append(f"    {saved_base} = out_base")
        base = coalesced(f"tl.broadcast_to(out_base, {real}.shape)")
        lines.append(f"    out_base = tl.max_contiguous(tl.multiple_of({base}, (1, {pack})), (1, {pack}))")
        if self.cfg.io_mode == "packed_u64":
            lines.extend([
                f"    _lo = tl.cast(tl.cast({real}, tl.uint32, bitcast=True), tl.uint64)",
                f"    _hi = tl.cast(tl.cast({imag}, tl.uint32, bitcast=True), tl.uint64)",
                f"    _packed = {coalesced('_lo | (_hi << 32)')}",
                f"    tl.store(tl.cast(out_ptr, tl.pointer_type(tl.uint64)) + "
                f"({self.output_index('_store_idx')}), _packed, mask=_store_mask)",
            ])
        else:
            self.store("_store_idx", "_store_mask", coalesced(real), coalesced(imag), "_out")
        lines.append(f"    out_base = {saved_base}")

    def gather_pair(
        self, r: str, i: str, index: str, shape: tuple[int, int], axis: int = 1,
    ) -> tuple[str, str]:
        self.lines.extend([
            f"    _peer_idx = tl.broadcast_to({index}, {shape})",
            f"    _pr = tl.gather({r}, _peer_idx, axis={axis})",
            f"    _pi = tl.gather({i}, _peer_idx, axis={axis})",
        ])
        return "_pr", "_pi"


def _emit_selected_bin(lines, spec, cfg, values, frequency, name, *, reuse_phase=False):
    """Evaluate one small DFT bin, combining symmetric input positions."""
    radix = len(values)
    r, i = f"{name}r", f"{name}i"
    lines.append(f"    {r}, {i} = {values[0][0]}, {values[0][1]}")
    for j in range(1, (radix + 1) // 2):
        ar, ai = values[j]
        br, bi = values[-j]
        if reuse_phase and j > 1:
            left = j // 2
            right = j - left
            lines.append(f"    _wr, _wi = _cmul(_br{left}, _bi{left}, _br{right}, _bi{right})")
        else:
            phase = phase_angle(f"({frequency} * {j}) % {radix}",
                                _fmt_float(_sign(spec.direction) * math.tau / radix), spec.dtype)
            lines.extend(emit_trig("    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
                                   angle_expr=phase, cos_var="_wr", sin_var="_wi"))
        if reuse_phase:
            lines.append(f"    _br{j}, _bi{j} = _wr, _wi")
        lines.extend([
            f"    {r} = {r} + _wr * ({ar} + {br}) - _wi * ({ai} - {bi})",
            f"    {i} = {i} + _wr * ({ai} + {bi}) + _wi * ({ar} - {br})",
        ])
    if radix % 2 == 0:
        ar, ai = values[radix // 2]
        lines.extend([
            f"    _edge = tl.where(({frequency} & 1) == 0, 1.0, -1.0)",
            f"    {r} = {r} + _edge * {ar}",
            f"    {i} = {i} + _edge * {ai}",
        ])
    return r, i


def _emit_antipodal_band_bin(lines, spec, cfg, values, *, complex_input=False):
    """Fold samples a half-band apart before applying their common phase."""
    half = len(values) // 2
    lines.append("    _band_sign = tl.where((band & 1) == 0, 1.0, -1.0)")
    for j in range(half):
        ar, ai = values[j]
        br, bi = values[j + half]
        lines.append(f"    _band_vr = {ar} + _band_sign * {br}")
        if complex_input:
            lines.append(f"    _band_vi = {ai} + _band_sign * {bi}")
        if j == 0:
            imag = "_band_vi" if complex_input else "0.0"
            lines.append(f"    _band_binr, _band_bini = _band_vr, {imag}")
            continue
        if j == 1:
            phase = phase_angle("band", _fmt_float(_sign(spec.direction) * math.tau / (2 * half)), spec.dtype)
            lines.extend(emit_trig("    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
                                   angle_expr=phase, cos_var="_band_wr1", sin_var="_band_wi1"))
        else:
            a, b = j // 2, j - j // 2
            lines.append(
                f"    _band_wr{j}, _band_wi{j} = _cmul(_band_wr{a}, _band_wi{a}, _band_wr{b}, _band_wi{b})"
            )
        if complex_input:
            rotation = f"_cmul(_band_vr, _band_vi, _band_wr{j}, _band_wi{j})"
        else:
            rotation = f"_band_vr * _band_wr{j}, _band_vr * _band_wi{j}"
        lines.extend([
            f"    _band_tr, _band_ti = {rotation}",
            "    _band_binr, _band_bini = _band_binr + _band_tr, _band_bini + _band_ti",
        ])
    return "_band_binr", "_band_bini"


def _emit_real_band_leaf(spec, cfg, caps):
    bands, *axes = real_band_factors(caps, spec)
    if len(axes) == 1:
        return _emit_wave_dif_leaf(spec, cfg, caps, bands=bands)
    a, b = axes
    n, width = spec.length, next_power_of_two(a * b)
    inverse = spec.direction == "inverse"
    blocks = bands if inverse else bands // 2 + 1
    name = f"v2_real_band_pfa_n{n}_{bands}x{a}x{b}"
    params = _leaf_parameters(spec, cfg)
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    pid = tl.program_id(0)",
        f"    band = pid % {blocks}",
        f"    row = (pid // {blocks}).to(tl.int64)",
        f"    lane = tl.arange(0, {width})",
        f"    p = tl.where(lane < {a * b}, lane // {b}, {a - 1})",
        f"    q = lane % {b}",
        f"    valid = (row < nbatch) & (lane < {a * b})",
    ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())
    values = [(f"r{j}", f"i{j}") for j in range(bands)]
    for j, (r, i) in enumerate(values):
        source = f"(p * {n // a} + q * {n // b} + {j * (n // bands)}) % {n}"
        io.load(source, "valid", r, i, f"_input{j}")
    r, i = _emit_selected_bin(lines, spec, cfg, values, "band", "_band_")
    for radix, stride, base, coordinate in ((a, b, "q", "p"), (b, 1, f"p * {b}", "q")):
        gathered = [(f"r{j}", f"i{j}") for j in range(radix)]
        for j, (ar, ai) in enumerate(gathered):
            index = f"{base} + {j * stride}"
            lines.extend([f"    {ar} = tl.gather({r}, {index}, 0)",
                          f"    {ai} = tl.gather({i}, {index}, 0)"])
        r, i = _emit_selected_bin(lines, spec, cfg, gathered, coordinate, "_axis_")
    crt_band, crt_a, crt_b = ((n // d) * pow(n // d, -1, d) for d in (bands, a, b))
    lines.append(f"    frequency = (band * {crt_band} + p * {crt_a} + q * {crt_b}) % {n}")
    if not inverse:
        lines.extend([
            f"    negative = frequency > {n // 2}",
            f"    valid = valid & ((frequency <= {n // 2}) | (band != 0))",
            f"    frequency = tl.where(negative, {n} - frequency, frequency)",
            f"    {i} = tl.where(negative, -{i}, {i})",
        ])
    io.store("frequency", "valid", r, i, "_out")
    return name, "\n".join(lines) + "\n", params, ()


def _folds_binary_real_bands(spec: TransformSpec, caps: HardwareCapabilities, bands: int) -> bool:
    return (spec.real_boundary == "packed_r2c_direct" and bands > 1
            and (bands > caps.warp_size // 4 or spec.length // bands > caps.warp_size))


def _emit_wave_dif_leaf(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
    *, bands: int = 1,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Warp/wavefront-local register DIF FFT parameterized over ``caps.warp_size``."""
    n = spec.length // bands
    radix = cfg.wave_radix or (n // caps.warp_size)
    w = n // radix
    w_bits = w.bit_length() - 1
    pack = cfg.leaf_pack
    grouped_inverse = (
        cfg.real_boundary == "packed_c2r" and cfg.twiddle_mode == "fast_trig"
        and cfg.io_layout == "contiguous" and not spec.input_axis and not spec.output_axis
        and caps.warp_size >= 64 and pack == 1 and 1 < cfg.num_warps <= radix
        and radix % cfg.num_warps == 0
    )
    groups = cfg.num_warps if grouped_inverse else 1
    radix //= groups
    # Place adjacent strided lines beside each other in the wave.
    adjacent_lines = w < caps.warp_size and pack > 1 and any(
        endpoint and endpoint.transposed for endpoint in (spec.input_axis, spec.output_axis)
    )
    axis = 0 if adjacent_lines else 1
    shape = (w, pack) if adjacent_lines else (max(pack, groups), w)
    row_dims, lane_dims = ("None, :", ":, None") if adjacent_lines else (":, None", "None, :")
    sign = _sign(spec.direction)
    use_table = cfg.twiddle_mode == "table"

    params = _leaf_parameters(spec, cfg, use_table)

    reord_tag = "reord" if cfg.reorder_output_in_wave else "bitrev"
    name = (
        f"v2_wave_dif_{spec.direction}_n{n}_w{w}_r{radix}_p{pack}_"
        f"{cfg.io_mode}_{cfg.twiddle_mode}_{reord_tag}_{spec.dtype_suffix}"
    )
    if grouped_inverse:
        name += f"_groups{groups}"
    if bands > 1:
        name += f"_bands{bands}"
        if cfg.real_boundary == "packed_r2c_direct":
            name += "_band_phase_ladder"

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    row = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[{row_dims}]",
        f"    lane = tl.arange(0, {w})[{lane_dims}]",
        "    valid = row < nbatch",
    ]
    fold_bands = _folds_binary_real_bands(spec, caps, bands)
    if bands > 1:
        blocks = bands // 2 + 1 if fold_bands else bands
        lines[2:3] = [
            f"    band = tl.program_id(0) % {blocks}",
            f"    row = (tl.program_id(0) // {blocks}).to(tl.int64) + tl.arange(0, 1)[:, None]",
        ]
        if fold_bands and n > caps.warp_size:
            lines[-1:] = [
                f"    if tl.program_id(0) // {blocks} >= nbatch:",
                "        return",
                "    valid = True",
            ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())

    if grouped_inverse:
        # One CTA owns the packed input. Rotate a short leading butterfly
        # into independent wave-local FFTs of length span.
        span = w * radix
        lines.append(f"    sample = tl.arange(0, {span})[None, :]")
        for g in range(groups):
            io.load(f"{g * span} + sample", "valid", f"r{g}", f"i{g}", f"_in_pair_{g}")
        lines.extend([
            "    if in_ptr.to(tl.uint64) == out_ptr.to(tl.uint64):",
            "        tl.debug_barrier()",
        ])
        lines.extend(emit_codelet_call(
            "    ", groups, spec.direction,
            [f"r{g}" for g in range(groups)], [f"i{g}" for g in range(groups)],
        ))
        step = _fmt_float(sign * math.tau / n)
        lines.extend(emit_trig(
            "    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
            angle_expr=phase_angle("sample", step, spec.dtype),
            cos_var="_base_wr", sin_var="_base_wi",
        ))
        lines.append("    _wr, _wi = _base_wr, _base_wi")
        for g in range(1, groups):
            if g > 1:
                lines.append("    _wr, _wi = _cmul(_wr, _wi, _base_wr, _base_wi)")
            lines.append(f"    r{g}, i{g} = _cmul(r{g}, i{g}, _wr, _wi)")
        for component in ("r", "i"):
            bank = _join_register_bank([f"{component}{g}" for g in range(groups)])
            lines.extend([
                f"    _ct = tl.trans(tl.reshape({bank}, ({span}, {groups})))",
                f"    _ct = tl.permute(tl.reshape(_ct, ({groups}, {radix}, {w})), (0, 2, 1))",
                f"    _ct = tl.reshape(_ct, ({groups}, {w}"
                + ", 2" * (radix.bit_length() - 1) + "))",
            ])
            _split_register_bank(lines, "_ct", [f"{component}{q}" for q in range(radix)])
        lines.append(f"    group = tl.arange(0, {groups})[:, None]")
    else:
        for q in range(radix):
            if bands == 1:
                io.load(f"{q * w} + lane", "valid", f"r{q}", f"i{q}", f"_in_pair_{q}")
                continue
            values = [(f"_ir{j}", f"_ii{j}") for j in range(bands)]
            for j, (r, i) in enumerate(values):
                io.load(f"{q * w + n * j} + lane", "valid", r, i, f"_in_band_{j}")
            compact_complex_band = (spec.disjoint_complex_bands and bands == caps.warp_size // 8
                                    and n >= 2 * caps.warp_size)
            if compact_complex_band or (fold_bands and n > caps.warp_size):
                r, i = _emit_antipodal_band_bin(lines, spec, cfg, values, complex_input=compact_complex_band)
            else:
                r, i = _emit_selected_bin(lines, spec, cfg, values, "band", "_bin_",
                                          reuse_phase=cfg.real_boundary == "packed_r2c_direct")
            phase = phase_angle(f"({q * w} + lane) * band", _fmt_float(sign * math.tau / spec.length), spec.dtype)
            lines.extend(emit_trig("    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
                                   angle_expr=phase, cos_var="_wr", sin_var="_wi"))
            lines.append(f"    r{q}, i{q} = _cmul({r}, {i}, _wr, _wi)")

    # Step 2: Local radix-R DFT across the R register elements in each lane
    if radix == 32:
        half = radix // 2
        # Split the codelet by input parity and combine its two natural spectra.
        for parity in range(2):
            lines.extend(emit_codelet_call(
                "    ", half, spec.direction,
                [f"r{q}" for q in range(parity, radix, 2)],
                [f"i{q}" for q in range(parity, radix, 2)],
                out_r_vars=[f"_r{parity}_{q}" for q in range(half)],
                out_i_vars=[f"_i{parity}_{q}" for q in range(half)],
            ))
        for q in range(half):
            angle = sign * math.tau * q / radix
            lines.extend([
                f"    _or, _oi = _cmul(_r1_{q}, _i1_{q}, {_fmt_float(math.cos(angle))}, {_fmt_float(math.sin(angle))})",
                f"    r{q}, i{q} = _r0_{q} + _or, _i0_{q} + _oi",
                f"    r{q+half}, i{q+half} = _r0_{q} - _or, _i0_{q} - _oi",
            ])
    elif radix > 1:
        lines.extend(emit_codelet_call(
            "    ", radix, spec.direction, [f"r{q}" for q in range(radix)],
            [f"i{q}" for q in range(radix)],
        ))

    # Step 3: Inter-stage twiddle multiply W_N^{sign * lane * q} for q = 1..R-1
    if radix > 1:
        if cfg.twiddle_mode == "recurrence":
            base_step = _fmt_float(sign * 2.0 * math.pi / n)
            lines.extend(
                emit_trig(
                    "    ",
                    twiddle_mode="compute",
                    dtype=spec.dtype,
                    angle_expr=phase_angle("lane", base_step, spec.dtype),
                    cos_var="_base_wr",
                    sin_var="_base_wi",
                )
            )
            lines.append("    _wr = _base_wr")
            lines.append("    _wi = _base_wi")
            for q in range(1, radix):
                if q > 1:
                    lines.append("    _wr, _wi = _cmul(_wr, _wi, _base_wr, _base_wi)")
                lines.append(f"    r{q}, i{q} = _cmul(r{q}, i{q}, _wr, _wi)")
        elif use_table:
            for q in range(1, radix):
                lines.extend(
                    emit_complex_load(
                        "    ",
                        io_mode=cfg.io_mode,
                        dtype=spec.dtype,
                        ptr_expr="roots_ptr",
                        idx_expr=_root_index(spec, cfg, f"lane * {q}"),
                        mask_expr=None,
                        r_var=f"_twr_{q}",
                        i_var=f"_twi_{q}",
                        pair_var=f"_tw_pair_{q}",
                    )
                )
                lines.append(f"    r{q}, i{q} = _cmul(r{q}, i{q}, _twr_{q}, _twi_{q})")
        else:
            for q in range(1, radix):
                step = _fmt_float(sign * 2.0 * math.pi * q * groups / n)
                lines.extend(
                    emit_trig(
                        "    ",
                        twiddle_mode=cfg.twiddle_mode,
                        dtype=spec.dtype,
                        angle_expr=phase_angle("lane", step, spec.dtype),
                        cos_var=f"_twr_{q}",
                        sin_var=f"_twi_{q}",
                    )
                )
                lines.append(f"    r{q}, i{q} = _cmul(r{q}, i{q}, _twr_{q}, _twi_{q})")

    # Step 4: Length-W DIF FFT across wave lanes via tl.gather
    for stage in reversed(range(w_bits)):
        half = 1 << stage
        lines.append(f"    _peer = tl.broadcast_to(lane ^ {half}, {shape})")
        lines.append(f"    _high = (lane & {half}) != 0")
        if half > 2 and use_table:
            root = f"tl.where(_high, (lane & {half - 1}) * {n // (2 * half)}, 0)"
            lines.extend(emit_complex_load(
                "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="roots_ptr",
                idx_expr=_root_index(spec, cfg, root), mask_expr=None, r_var="_w_cos", i_var="_w_sin",
                pair_var="_wave_twiddle",
            ))
        elif half > 2:
            step = _fmt_float(sign * math.pi / half)
            phase = phase_angle(f"lane & {half - 1}", step, spec.dtype)
            angle_expr = f"tl.where(_high, {phase}, 0.0)"
            lines.extend(
                emit_trig(
                    "    ",
                    twiddle_mode=cfg.twiddle_mode,
                    dtype=spec.dtype,
                    angle_expr=angle_expr,
                    cos_var="_w_cos",
                    sin_var="_w_sin",
                )
            )
        elif half == 2:
            lines.append("    _rot = (lane & 3) == 3")
        for q in range(radix):
            lines.extend(
                [
                    f"    _pr = tl.gather(r{q}, _peer, axis={axis})",
                    f"    _pi = tl.gather(i{q}, _peer, axis={axis})",
                    f"    _sr = _pr + tl.where(_high, -r{q}, r{q})",
                    f"    _si = _pi + tl.where(_high, -i{q}, i{q})",
                ]
            )
            if half > 2:
                lines.append(f"    r{q}, i{q} = _cmul(_sr, _si, _w_cos, _w_sin)")
            elif half == 2:
                if sign < 0:
                    # Multiply by -i: (sr, si) -> (si, -sr)
                    lines.append(f"    r{q} = tl.where(_rot, _si, _sr)")
                    lines.append(f"    i{q} = tl.where(_rot, -_sr, _si)")
                else:
                    # Multiply by +i: (sr, si) -> (-si, sr)
                    lines.append(f"    r{q} = tl.where(_rot, -_si, _sr)")
                    lines.append(f"    i{q} = tl.where(_rot, _sr, _si)")
            else:
                lines.append(f"    r{q} = _sr")
                lines.append(f"    i{q} = _si")

    # Step 5: Reorder in wave registers (optional) and store frequency outputs
    rev_expr = _bit_reverse_expr("lane", w_bits)
    if cfg.reorder_output_in_wave:
        lines.append(f"    _rev_lane = tl.broadcast_to({rev_expr}, {shape})")
        for q in range(radix):
            lines.append(f"    r{q} = tl.gather(r{q}, _rev_lane, axis={axis})")
            lines.append(f"    i{q} = tl.gather(i{q}, _rev_lane, axis={axis})")
        k1_expr = "lane"
    else:
        lines.append(f"    _k1 = {rev_expr}")
        k1_expr = "_k1"

    chunked_store = (
        not adjacent_lines and not cfg.reorder_output_in_wave and radix >= 8
        and cfg.twiddle_mode == "fast_trig" and cfg.num_warps == pack
        and cfg.io_mode == "packed_u64" and spec.output_axis and spec.output_axis.transposed
        and not spec.output_axis.lines % pack and not spec.output_axis.plane_pitch % pack
        and not spec.output_axis.group_pitch % pack
        and cfg.real_boundary in ("none", "packed_r2c_direct")
    )
    if chunked_store:
        # Convert a small bank at a time to the layout of the destination.
        # Bit reversal stays in the address, so no additional wave gather is needed.
        bank = min(radix, 4)
        lines.extend([
            "    out_base = tl.trans(out_base)",
            "    valid = tl.trans(valid)",
            f"    out_base = tl.max_contiguous(tl.multiple_of(out_base, (1, {pack})), (1, {pack}))",
            f"    store_lane = tl.arange(0, {w * bank})[:, None]",
            f"    store_wave = {_bit_reverse_expr(f'(store_lane // {bank})', w_bits)}",
        ])
        for start in range(0, radix, bank):
            values = []
            for q in range(start, start + bank):
                lines.extend([
                    f"    _lo = tl.cast(tl.cast(r{q}, tl.uint32, bitcast=True), tl.uint64)",
                    f"    _hi = tl.cast(tl.cast(i{q}, tl.uint32, bitcast=True), tl.uint64)",
                    f"    _pair{q} = _lo | (_hi << 32)",
                ])
                values.append(f"_pair{q}")
            lines.extend([
                f"    _packed = tl.trans(tl.reshape({_join_register_bank(values)}, ({pack}, {w * bank})))",
                f"    _idx = store_wave * {radix} + store_lane % {bank} + {start}",
            ])
            mask = "valid"
            if cfg.real_boundary == "packed_r2c_direct":
                mask = f"valid & (_idx <= {n // 2})"
                lines.append(f"    _packed = tl.where((_idx == 0) | (_idx == {n // 2}), _packed & 0xffffffff, _packed)")
            lines.append(
                f"    tl.store(tl.cast(out_ptr, tl.pointer_type(tl.uint64)) + "
                f"({io.output_index('_idx')}), _packed, mask={mask})"
            )
        return name, "\n".join(lines) + "\n", params, (radix if radix <= 16 else radix // 2,)

    if io.coalesces_output() and not adjacent_lines and cfg.reorder_output_in_wave:
        for component in ("r", "i"):
            bank = _join_register_bank([f"{component}{q}" for q in range(radix)])
            matrix = f"tl.reshape({bank}, ({pack}, {n}))"
            values = matrix if cfg.io_mode == "packed_u64" else f"tl.trans({matrix})"
            lines.append(f"    {component} = {values}")
        if cfg.io_mode == "packed_u64":
            lines.extend([
                "    _lo = tl.cast(tl.cast(r, tl.uint32, bitcast=True), tl.uint64)",
                "    _hi = tl.cast(tl.cast(i, tl.uint32, bitcast=True), tl.uint64)",
                "    z = _lo | (_hi << 32)",
                "    z = tl.trans(z)",
            ])
        lines.extend([
            f"    idx = tl.arange(0, {n})[:, None]",
            f"    out_base = tl.max_contiguous(tl.multiple_of(tl.trans(out_base), (1, {pack})), (1, {pack}))",
            "    valid = tl.trans(valid)",
        ])
        if cfg.io_mode == "packed_u64":
            lines.append(f"    tl.store(tl.cast(out_ptr, tl.pointer_type(tl.uint64)) + "
                         f"({io.output_index('idx')}), z, mask=valid)")
        else:
            io.store("idx", "valid", "r", "i", "_out")
        return name, "\n".join(lines) + "\n", params, (radix,) if radix > 1 else ()

    for q in range(radix):
        peer = None
        if cfg.real_boundary == "packed_r2c":
            # Use positive modulo before reversing the physical lane again.
            peer_lane = f"({w} - {k1_expr} - {int(q != 0)}) % {w}"
            if not cfg.reorder_output_in_wave:
                peer_lane = _bit_reverse_expr(f"({peer_lane})", w_bits)
            peer_q = (-q) % radix
            peer = io.gather_pair(f"r{peer_q}", f"i{peer_q}", peer_lane, shape, axis)
        index = f"{k1_expr} * {radix} + {q}"
        if bands > 1:
            index = f"({index}) * {bands} + band"
        if grouped_inverse:
            index = f"({index}) * {groups} + group"
        if fold_bands:
            lines.extend([
                f"    frequency = {index}",
                f"    negative = frequency > {spec.length // 2}",
                f"    active = valid & ((negative == 0) | ((band != 0) & (band != {bands // 2})))",
                f"    frequency = tl.where(negative, {spec.length} - frequency, frequency)",
                f"    imag = tl.where(negative, -i{q}, i{q})",
            ])
            io.store("frequency", "active", f"r{q}", "imag", f"_out_{q}")
        elif (io.coalesces_output() and not adjacent_lines and not cfg.reorder_output_in_wave
                and n <= 2 * caps.warp_size and cfg.num_warps == pack and cfg.twiddle_mode == "fast_trig"):
            io.store_pitched(index, "valid", f"r{q}", f"i{q}", w)
        else:
            io.store(index, "valid", f"r{q}", f"i{q}", f"_out_{q}", peer=peer, may_store_dc=(q == 0))

    used_radices = (*((groups,) if grouped_inverse else ()), *((min(radix, 16),) if radix > 1 else ()))
    return name, "\n".join(lines) + "\n", params, used_radices


def _emit_vector_stage_root(lines, name, index, quarter, groups, trailing):
    lines.append(f"    {name} = tl.load(roots_ptr + {index})")
    if trailing == 1:
        values = f"tl.broadcast_to({name}, ({groups}, {quarter}))"
    else:
        values = f"tl.broadcast_to({name}[:, :, None], ({groups}, {quarter}, {trailing}))"
    lines.append(f"    {name} = tl.reshape({values}, ({groups * quarter * trailing},))")


def _emit_dif_register_stages(
    lines: list[str], spec: TransformSpec, cfg: OptimizationConfig,
    *, autosort: bool = False, root_offset: int = 0,
    trailing: int = 1, rotate: bool = False,
) -> None:
    """Apply radix-4 DIF, optionally inserting each new frequency digit first."""
    n = spec.length
    pack = cfg.leaf_pack
    sign = _sign(spec.direction)
    factors = _power2_radix4_factors(n)
    use_table = cfg.twiddle_mode in ("table", "table_recurrence")
    groups = 1
    for stage_idx, radix in enumerate(factors):
        if radix == 4:
            quarter = n // (4 * groups)
            bg = pack * groups
            if autosort:
                lanes = quarter * trailing
                for component, c in (("real", "r"), ("imag", "i")):
                    lines.extend([
                        f"    _p = tl.permute(tl.reshape({component}, ({bg}, 4, {lanes})), (0, 2, 1))",
                        f"    _p0, _p1 = tl.split(tl.reshape(_p, ({2 * bg * lanes}, 2)))",
                        f"    a{c}, c{c} = tl.split(tl.reshape(_p0, ({bg * lanes}, 2)))",
                        f"    b{c}, d{c} = tl.split(tl.reshape(_p1, ({bg * lanes}, 2)))",
                    ])
            else:
                lines.extend(
                    [
                        f"    _g_r = tl.reshape(tl.permute(tl.reshape(real, ({bg}, 4, {quarter})), (0, 2, 1)), ({bg}, {quarter}, 2, 2))",
                        f"    _g_i = tl.reshape(tl.permute(tl.reshape(imag, ({bg}, 4, {quarter})), (0, 2, 1)), ({bg}, {quarter}, 2, 2))",
                    ]
                )
                lines.extend(_radix_split_lines("    ", "_g_r", ["ar", "br", "cr", "dr"], 4))
                lines.extend(_radix_split_lines("    ", "_g_i", ["ai", "bi", "ci", "di"], 4))
            lines.extend(
                [
                    "    e0r = ar + cr",
                    "    e0i = ai + ci",
                    "    e1r = ar - cr",
                    "    e1i = ai - ci",
                    "    o0r = br + dr",
                    "    o0i = bi + di",
                    "    o1r = br - dr",
                    "    o1i = bi - di",
                    "    y0r = e0r + o0r",
                    "    y0i = e0i + o0i",
                    "    y2r = e0r - o0r",
                    "    y2i = e0i - o0i",
                ]
            )
            if sign < 0:
                # Forward: y1 = e1 - i*o1 = (e1r + o1i, e1i - o1r), y3 = e1 + i*o1
                lines.extend(
                    [
                        "    y1r = e1r + o1i",
                        "    y1i = e1i - o1r",
                        "    y3r = e1r - o1i",
                        "    y3i = e1i + o1r",
                    ]
                )
            else:
                # Inverse: y1 = e1 + i*o1 = (e1r - o1i, e1i + o1r), y3 = e1 - i*o1
                lines.extend(
                    [
                        "    y1r = e1r - o1i",
                        "    y1i = e1i + o1r",
                        "    y3r = e1r + o1i",
                        "    y3i = e1i - o1r",
                    ]
                )
            if quarter > 1:
                lines.append(f"    _q = tl.arange(0, {quarter})[None, :]")
                if autosort and not use_table:
                    lines.append(f"    _q_flat = (tl.arange(0, {bg * lanes}) // {trailing}) % {quarter}")
                if cfg.twiddle_mode in ("recurrence", "table_recurrence"):
                    if use_table and autosort:
                        _emit_vector_stage_root(lines, "_w1r", f"{root_offset} + _q", quarter, bg, trailing)
                        _emit_vector_stage_root(lines, "_w1i", f"{root_offset + quarter} + _q", quarter, bg, trailing)
                        root_offset += 6 * quarter
                    elif use_table:
                        lines.extend(emit_complex_load(
                            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="roots_ptr",
                            idx_expr=_root_index(spec, cfg, f"_q * {groups}"), mask_expr=None,
                            r_var="_w1r", i_var="_w1i", pair_var=f"_tw_p_{stage_idx}",
                        ))
                    else:
                        step = _fmt_float(sign * 2.0 * math.pi * groups / n)
                        lines.extend(
                            emit_trig(
                                "    ",
                                twiddle_mode="compute",
                                dtype=spec.dtype,
                                angle_expr=phase_angle("_q", step, spec.dtype),
                                cos_var="_w1r",
                                sin_var="_w1i",
                            )
                        )
                    lines.extend(
                        [
                            "    _w2r, _w2i = _cmul(_w1r, _w1i, _w1r, _w1i)",
                            "    _w3r, _w3i = _cmul(_w2r, _w2i, _w1r, _w1i)",
                            "    y1r, y1i = _cmul(y1r, y1i, _w1r, _w1i)",
                            "    y2r, y2i = _cmul(y2r, y2i, _w2r, _w2i)",
                            "    y3r, y3i = _cmul(y3r, y3i, _w3r, _w3i)",
                        ]
                    )
                elif use_table:
                    for m in (1, 2, 3):
                        if autosort:
                            _emit_vector_stage_root(lines, f"_w{m}r", f"{root_offset} + _q", quarter, bg, trailing)
                            _emit_vector_stage_root(lines, f"_w{m}i", f"{root_offset + quarter} + _q", quarter, bg, trailing)
                            root_offset += 2 * quarter
                        else:
                            lines.extend(
                                emit_complex_load(
                                    "    ",
                                    io_mode=cfg.io_mode,
                                    dtype=spec.dtype,
                                    ptr_expr="roots_ptr",
                                    idx_expr=_root_index(spec, cfg, f"_q * {groups * m}"),
                                    mask_expr=None,
                                    r_var=f"_w{m}r",
                                    i_var=f"_w{m}i",
                                    pair_var=f"_tw_p_{stage_idx}_{m}",
                                )
                            )
                        lines.append(f"    y{m}r, y{m}i = _cmul(y{m}r, y{m}i, _w{m}r, _w{m}i)")
                else:
                    for m in (1, 2, 3):
                        step = _fmt_float(sign * 2.0 * math.pi * groups * m / n)
                        lines.extend(
                            emit_trig(
                                "    ",
                                twiddle_mode=cfg.twiddle_mode,
                                dtype=spec.dtype,
                                angle_expr=phase_angle("_q_flat" if autosort else "_q", step, spec.dtype),
                                cos_var=f"_w{m}r",
                                sin_var=f"_w{m}i",
                            )
                        )
                        lines.append(f"    y{m}r, y{m}i = _cmul(y{m}r, y{m}i, _w{m}r, _w{m}i)")
            jr = _radix_join_expr(["y0r", "y1r", "y2r", "y3r"], 4)
            ji = _radix_join_expr(["y0i", "y1i", "y2i", "y3i"], 4)
            if autosort:
                for component, joined in (("real", jr), ("imag", ji)):
                    if rotate and quarter == 1:
                        ordered = f"tl.permute(tl.reshape({joined}, ({pack}, {groups}, {trailing}, 4)), (0, 2, 3, 1))"
                    else:
                        ordered = f"tl.permute(tl.reshape({joined}, ({pack}, {groups * lanes}, 4)), (0, 2, 1))"
                    lines.append(f"    {component} = tl.reshape({ordered}, ({pack}, {n * trailing}))")
            else:
                lines.extend(
                    [
                        f"    real = tl.reshape(tl.permute(tl.reshape({jr}, ({bg}, {quarter}, 4)), (0, 2, 1)), ({pack}, {n}))",
                        f"    imag = tl.reshape(tl.permute(tl.reshape({ji}, ({bg}, {quarter}, 4)), (0, 2, 1)), ({pack}, {n}))",
                    ]
                )
        elif trailing != 1 or rotate:
            for component in ("real", "imag"):
                perm = (0, 2, 3, 1) if rotate else (0, 3, 1, 2)
                lines.extend([
                    f"    _low, _high = tl.split(tl.permute(tl.reshape({component}, "
                    f"({pack * groups}, 2, {trailing})), (0, 2, 1)))",
                    "    _pair = tl.join(_low + _high, _low - _high)",
                    f"    {component} = tl.reshape(tl.permute(tl.reshape(_pair, "
                    f"({pack}, {groups}, {trailing}, 2)), {perm}), ({pack}, {n * trailing}))",
                ])
        else:
            # Terminal radix-2 stage (groups = N // 2, half = 1)
            bg = pack * groups
            lines.extend(
                [
                    f"    _l_r, _h_r = tl.split(tl.reshape(real, ({bg}, 2)))",
                    f"    _l_i, _h_i = tl.split(tl.reshape(imag, ({bg}, 2)))",
                    f"    real = tl.reshape(tl.join(_l_r + _h_r, _l_r - _h_r), ({pack}, {n}))",
                    f"    imag = tl.reshape(tl.join(_l_i + _h_i, _l_i - _h_i), ({pack}, {n}))",
                ]
            )
            if autosort and groups > 1:
                for component in ("real", "imag"):
                    lines.append(
                        f"    {component} = tl.reshape(tl.permute(tl.reshape({component}, "
                        f"({pack}, {groups}, 2)), (0, 2, 1)), ({pack}, {n}))"
                    )
        groups *= radix



def _store_dif_half_plane(io: _LeafIO) -> None:
    """Write just the natural-order R2C bins, without forming upper-half pointers."""
    spec, pack, lines = io.spec, io.cfg.leaf_pack, io.lines
    axis = spec.output_axis
    assert axis is not None
    half = spec.n2 // 2
    # k = row + q*n1. Complete row packs cover [0, N/2) exactly for q < n2/2.
    for part in ("real", "imag"):
        lines.append(
            f"    _lo_{part}, _hi_{part} = tl.split(tl.permute("
            f"tl.reshape({part}, ({pack}, 2, {half})), (0, 2, 1)))"
        )
    lines.append(f"    _q = tl.arange(0, {half})[None, :]")
    io.store("_q", "valid", "_lo_real", "_lo_imag", "_out")

    # Only (row=0, q=n2/2) remains. Select its real component in registers,
    # without a gather, floating reduction, or a masked scatter to a dummy bin.
    lines.append("    if tl.program_id(0) == 0:")
    width = pack * half
    lines.append(f"        _edge = tl.reshape(_hi_real, ({width},))")
    while width > 1:
        width //= 2
        lines.append(f"        _edge, _unused = tl.split(tl.reshape(_edge, ({width}, 2)))")
    offset = axis.offset(str(spec.n1 * half))
    lines.extend([
        f"        _end = tl.reshape(tl.join(_edge, tl.zeros((1,), {spec.real_dtype_str})), (2,))",
        f"        tl.store(out_ptr + (out_base + {offset}) * 2 + tl.arange(0, 2), _end)",
    ])


def _gather_register_hermitian(
    io: _LeafIO, caps: HardwareCapabilities, peer_index: str,
) -> tuple[str, str]:
    n, pack = io.spec.length, io.cfg.leaf_pack
    if pack != 1 or caps.warp_size <= 32 or caps.supports_wave_gather or caps.supports_tle_smem:
        return io.gather_pair("real", "imag", peer_index, (pack, n))
    # A one-dimensional gather lets the compiler use a block exchange
    # when the backend cannot lower a multidimensional wave gather.
    io.lines.append(f"    _partner = tl.reshape({peer_index}, ({n},))")
    for component, peer_name in (("real", "_pr"), ("imag", "_pi")):
        io.lines.append(f"    {peer_name} = tl.reshape(tl.gather(tl.reshape({component}, ({n},)), "
                        f"_partner, axis=0), (1, {n}))")
    return "_pr", "_pi"


def _emit_dif_register_leaf(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Register-tiled power-of-two radix-4/2 DIF FFT (generalizes register DIF to any N)."""
    n = spec.length
    pack = cfg.leaf_pack
    factors = _power2_radix4_factors(n)
    use_table = cfg.twiddle_mode in ("table", "table_recurrence")

    params = _leaf_parameters(spec, cfg, use_table)

    name = (
        f"v2_dif_reg_{spec.direction}_n{n}_p{pack}_"
        f"{cfg.io_mode}_{cfg.twiddle_mode}_{spec.dtype_suffix}"
    )

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    row = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]",
        f"    idx = tl.arange(0, {n})[None, :]",
        "    valid = row < nbatch",
    ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())
    io.load("idx", "valid", "real", "imag", "_in_pair")

    _emit_dif_register_stages(lines, spec, cfg)

    # Digit-reverse to natural order:
    # If rank fits in <= 6 dims, permute in registers for coalesced store;
    # otherwise compute digit-reversed store indices directly.
    if len(factors) > 1 and (len(factors) + (1 if pack > 1 else 0)) <= 6:
        if pack == 1:
            shape = ", ".join(str(r) for r in factors)
            perm = ", ".join(str(i) for i in reversed(range(len(factors))))
            lines.extend(
                [
                    f"    real = tl.reshape(tl.permute(tl.reshape(real, ({shape})), ({perm})), (1, {n}))",
                    f"    imag = tl.reshape(tl.permute(tl.reshape(imag, ({shape})), ({perm})), (1, {n}))",
                ]
            )
        else:
            shape = ", ".join([str(pack)] + [str(r) for r in factors])
            perm = ", ".join(["0"] + [str(i + 1) for i in reversed(range(len(factors)))])
            lines.extend(
                [
                    f"    real = tl.reshape(tl.permute(tl.reshape(real, ({shape})), ({perm})), ({pack}, {n}))",
                    f"    imag = tl.reshape(tl.permute(tl.reshape(imag, ({shape})), ({perm})), ({pack}, {n}))",
                ]
            )
        dst_idx_expr = "idx"
    elif len(factors) > 1:
        # Compute digit-reversed index from bit-fields of idx
        bits_total = n.bit_length() - 1
        # factors = (4, 4, ..., [2]): each factor extracts its digit from MSB down
        pos = bits_total
        out_shift = 0
        terms: list[str] = []
        for r in factors:
            rbits = r.bit_length() - 1
            pos -= rbits
            mask = (1 << rbits) - 1
            terms.append(f"(((idx >> {pos}) & {mask}) << {out_shift})")
            out_shift += rbits
        lines.append("    _dst_idx = " + " | ".join(terms))
        dst_idx_expr = "_dst_idx"
    else:
        dst_idx_expr = "idx"

    peer = None
    if cfg.real_boundary == "packed_r2c":
        peer_index = f"({n} - {dst_idx_expr}) % {n}"
        if dst_idx_expr != "idx":
            shift = n.bit_length() - 1
            pos = 0
            terms = []
            for radix in factors:
                bits = radix.bit_length() - 1
                shift -= bits
                terms.append(f"(((_negative_k >> {pos}) & {radix - 1}) << {shift})")
                pos += bits
            lines.append(f"    _negative_k = {peer_index}")
            peer_index = " | ".join(terms)
        peer = _gather_register_hermitian(io, caps, peer_index)
    if (cfg.io_layout == "fourstep_r2c_col" and spec.output_axis is not None
            and dst_idx_expr == "idx" and spec.n1 % pack == 0):
        _store_dif_half_plane(io)
    elif io.coalesces_output():
        io.store_pitched(dst_idx_expr, "valid", "real", "imag", n)
    else:
        io.store(dst_idx_expr, "valid", "real", "imag", "_out", peer=peer)
    return name, "\n".join(lines) + "\n", params, ()


def _vector_root_elements(length: int) -> int:
    return 6 * sum(length // 4 ** stage for stage in range(1, (length.bit_length() - 1) // 2 + 1)
                   if length // 4 ** stage > 1)


def _vector_root_axes(spec: TransformSpec, cfg: OptimizationConfig, partitions: int) -> tuple[int, ...]:
    if cfg.twiddle_mode not in ("table", "table_recurrence"):
        return ()
    if cfg.algorithm == "vector_ct2d":
        return vector_ct_factors(spec.length)
    if cfg.algorithm == "vector_radix4":
        return (spec.length,)
    if cfg.algorithm == "fused_tensor":
        first, *rest = tensor_axes(spec)
        if cfg.exchange == "wave_gather":
            return (first // partitions,)
        return (first // partitions, *rest)
    return ()


def _emit_vector_axis(lines, spec, cfg, length, rows, offset):
    axis = replace(spec, length=length)
    tile = replace(cfg, io_layout="contiguous", batch_pack=rows)
    _emit_dif_register_stages(lines, axis, tile, autosort=True, root_offset=offset)
    return offset + _vector_root_elements(length)


def _emit_vector_ct2d(lines, spec, cfg, offset):
    a, b = vector_ct_factors(spec.length)
    pack = cfg.leaf_pack
    _emit_dif_register_stages(
        lines, replace(spec, length=a), cfg, autosort=True, root_offset=offset,
        trailing=b, rotate=True,
    )
    offset += _vector_root_elements(a)
    if cfg.twiddle_mode in ("table", "table_recurrence"):
        cross = offset + _vector_root_elements(b)
        lines.extend([
            f"    _cross = tl.arange(0, {a * b})[None, :]",
            f"    wr = tl.load(roots_ptr + {cross} + _cross)",
            f"    wi = tl.load(roots_ptr + {cross + a * b} + _cross)",
        ])
    else:
        lines.append(f"    phase = (tl.arange(0, {a * b}) // {a}) * (tl.arange(0, {a * b}) % {a})")
        lines.extend(emit_trig(
            "    ", twiddle_mode="compute", dtype=spec.dtype,
            angle_expr=phase_angle("phase", _fmt_float(_sign(spec.direction) * math.tau / spec.length), spec.dtype),
            cos_var="wr", sin_var="wi",
        ))
    lines.append("    real, imag = _cmul(real, imag, wr, wi)")
    _emit_dif_register_stages(
        lines, replace(spec, length=b), cfg, autosort=True, root_offset=offset, trailing=a,
    )


def _emit_vector_leaf(spec, cfg):
    n, pack = spec.length, cfg.leaf_pack
    name = f"v2_{cfg.algorithm}_{spec.direction}_n{n}_p{pack}_{cfg.io_mode}_{cfg.twiddle_mode}"
    params = _leaf_parameters(spec, cfg, cfg.twiddle_mode in ("table", "table_recurrence"))
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        f"    row = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]",
        f"    idx = tl.arange(0, {n})[None, :]",
        "    valid = row < nbatch",
    ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())
    packed_fourstep = cfg.io_mode == "vector_interleaved" and cfg.io_layout != "contiguous"
    native_row = (packed_fourstep and cfg.io_layout in FOURSTEP_ROW_LAYOUTS
                  and cfg.algorithm == "vector_radix4" and cfg.fourstep_twiddle == "table")
    input_batch = "" if spec.single_outer_batch else "2 * outer * in_dist + "
    output_batch = "" if spec.single_outer_batch else "2 * outer * out_dist + "
    if packed_fourstep and cfg.io_layout in FOURSTEP_ROW_LAYOUTS:
        # Each packed column belongs to a different FFT. Fetch adjacent
        # columns together and transpose only after the contiguous load.
        lines.extend([
            f"    _lane = tl.arange(0, {2 * pack})[None, :]",
            f"    _column_tile = 2 * (tl.program_id(0).to(tl.int64) * {pack}"
            f" + tl.arange(0, {n})[:, None] * {spec.n2}) + _lane",
            f"    _raw = tl.load(in_ptr + {input_batch}_column_tile)",
            f"    real, imag = tl.split(tl.reshape(_raw, ({n}, {pack}, 2)))",
        ])
        if not native_row:
            lines.append("    real, imag = tl.trans(real), tl.trans(imag)")
    elif packed_fourstep:
        io.load_contiguous_pairs("real", "imag")
    else:
        io.load("idx", "valid", "real", "imag", "_in_pair")

    offset = 4 * n if cfg.uses_real_roots(spec) else 0
    if native_row:
        # Carry the adjacent transforms as the trailing axis throughout
        # the butterflies so the output already matches the row DMA tile.
        _emit_dif_register_stages(
            lines, spec, replace(cfg, io_layout="contiguous"), autosort=True,
            root_offset=offset, trailing=pack,
        )
        lines.extend([
            "    _phase = tl.load(twiddle_ptr + _column_tile)",
            f"    _tr, _ti = tl.split(tl.reshape(_phase, (1, {n * pack}, 2)))",
            "    real, imag = _cmul(real, imag, _tr, _ti)",
            f"    _raw = tl.reshape(tl.join(real, imag), ({n}, {2 * pack}))",
            f"    tl.store(out_ptr + {output_batch}_column_tile, _raw)",
        ])
        return name, "\n".join(lines) + "\n", params, ()
    if cfg.algorithm == "vector_ct2d":
        _emit_vector_ct2d(lines, spec, cfg, offset)
    else:
        _emit_vector_axis(lines, spec, cfg, n, pack, offset)

    if packed_fourstep:
        if cfg.io_layout in FOURSTEP_ROW_LAYOUTS:
            if cfg.fourstep_twiddle == "table":
                lines.extend([
                    "    _phase = tl.load(twiddle_ptr + _column_tile)",
                    f"    _tr, _ti = tl.split(tl.reshape(_phase, ({n}, {pack}, 2)))",
                    "    _wr, _wi = tl.trans(_tr), tl.trans(_ti)",
                ])
            else:
                io._fourstep_phase("idx", "row", "valid")
            lines.append("    real, imag = _cmul(real, imag, _wr, _wi)")
        pitch = spec.n2 if cfg.io_layout in FOURSTEP_ROW_LAYOUTS else spec.n1
        lines.extend([
            f"    _lane = tl.arange(0, {2 * pack})[None, :]",
            f"    _base = {output_batch}2 * (tl.program_id(0).to(tl.int64) * {pack}"
            f" + tl.arange(0, {n})[:, None] * {pitch})",
            f"    _raw = tl.reshape(tl.join(tl.trans(real), tl.trans(imag)), ({n}, {2 * pack}))",
            "    tl.store(out_ptr + _base + _lane, _raw)",
        ])
    else:
        peer = None
        if cfg.real_boundary == "packed_r2c":
            peer = io.gather_pair("real", "imag", f"({n} - idx) % {n}", (pack, n))
        io.store("idx", "valid", "real", "imag", "_out", peer=peer)
    return name, "\n".join(lines) + "\n", params, ()


def _emit_tensor_real_load(lines, indent, index, r, i):
    lines.extend([
        f"{indent}{r} = tl.load(in_ptr + ({index}))",
        f"{indent}{i} = tl.full({r}.shape, 0.0, {r}.dtype)",
    ])


def _tensor_real_input_index(spec, index):
    if spec.tensor_padded_real:
        width = 2 * (spec.n2 // 2 + 1)
        return f"row * in_dist + ({index}) // {spec.n2} * {width} + ({index}) % {spec.n2}"
    return f"row * in_dist + {index}"


def _emit_tensor_spectrum_store(lines, spec, cfg, index):
    width = spec.n2 // 2 + 1
    lines.append(f"    freq = {index}")
    lines.extend(emit_complex_store(
        "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
        idx_expr=f"row * out_dist + freq // {spec.n2} * {width} + freq % {spec.n2}",
        mask_expr=f"freq % {spec.n2} < {width}", r_expr="real", i_expr="imag",
    ))


def _emit_folded_tensor_outer(lines, spec, cfg, partitions, plane):
    packed_input = cfg.io_mode == "packed_u64" and not spec.tensor_real_forward

    def load_slab(indent, slab, real, imag):
        index = "base_idx" if slab == 0 else f"base_idx + {slab} * {plane}"
        if spec.tensor_real_forward:
            lines.append(f"{indent}{real} = tl.load(in_ptr + ({index}))")
        else:
            lines.extend(emit_complex_load(
                indent, io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr",
                idx_expr=index, mask_expr=None, r_var=real, i_var=imag, pair_var=f"_{real}_packed",
                packed_ptr_expr="_input_row" if packed_input else None,
            ))

    lines.append(f"    residue = tl.program_id(0) % {partitions}")
    if packed_input:
        lines.extend([
            "    _input_row = tl.cast(in_ptr, tl.pointer_type(tl.uint64)) + row * in_dist",
            "    base_idx = lane",
        ])
    else:
        lines.append("    base_idx = row * in_dist + lane")
    load_slab("    ", 0, "real", "imag")
    if spec.tensor_real_forward:
        lines.append("    imag = tl.full(real.shape, 0.0, real.dtype)")

    half = partitions // 2
    if partitions % 2 == 0:
        load_slab("    ", half, "ar", "ai")
        lines.extend([
            "    odd = (residue & 1) != 0",
            "    real += tl.where(odd, -ar, ar)",
        ])
        if not spec.tensor_real_forward:
            lines.append("    imag += tl.where(odd, -ai, ai)")

    quarter = partitions // 4 if partitions % 4 == 0 else 0
    if quarter:
        load_slab("    ", quarter, "ar", "ai")
        load_slab("    ", 3 * quarter, "br", "bi")
        quarter_imag = "br - ar" if spec.direction == "forward" else "ar - br"
        lines.append("    negate = (residue & 2) != 0")
        if spec.tensor_real_forward:
            lines.extend([
                "    qr = tl.where(odd, 0.0, ar + br)",
                f"    qi = tl.where(odd, {quarter_imag}, 0.0)",
            ])
        else:
            quarter_real = "ai - bi" if spec.direction == "forward" else "bi - ai"
            lines.extend([
                f"    qr = tl.where(odd, {quarter_real}, ar + br)",
                f"    qi = tl.where(odd, {quarter_imag}, ai + bi)",
            ])
        lines.extend([
            "    real += tl.where(negate, -qr, qr)",
            "    imag += tl.where(negate, -qi, qi)",
        ])

    pair_stop = (partitions + 1) // 2
    if pair_stop > 1 + bool(quarter):
        lines.append(f"    root_row = 2 * residue * {partitions}")
        lines.append(f"    for slab in tl.static_range(1, {pair_stop}):")
        indent = "        "
        if quarter:
            lines.append(f"{indent}if slab != {quarter}:")
            indent += "    "
        load_slab(indent, "slab", "ar", "ai")
        load_slab(indent, f"({partitions} - slab)", "br", "bi")
        lines.extend([
            f"{indent}phase = root_row + 2 * slab",
            f"{indent}wr = tl.load(roots_ptr + phase)",
            f"{indent}wi = tl.load(roots_ptr + phase + 1)",
        ])
        # The two twiddles are conjugates, so each pair shares wr and wi.
        if spec.tensor_real_forward:
            lines.extend([
                f"{indent}real += wr * (ar + br)",
                f"{indent}imag += wi * (ar - br)",
            ])
        else:
            lines.extend([
                f"{indent}real += wr * (ar + br) - wi * (ai - bi)",
                f"{indent}imag += wr * (ai + bi) + wi * (ar - br)",
            ])


def _emit_flat_tensor(spec, cfg, partitions):
    shape = tensor_axes(spec)
    if partitions > 1:
        shape = shape[1:] or (1,)
    plane = math.prod(shape)
    root_period = max(shape)
    offset = 2 * partitions * partitions if partitions > 1 else 0
    folded = partitions > 1 and cfg.tile_size == 1
    packed_exchange = folded and cfg.io_mode == "packed_u64"
    name = f"v2_flat_tensor_{spec.direction}_" + "x".join(map(str, spec.tensor_shape))
    if spec.tensor_real_forward:
        name += "_r2c"
    params = _leaf_parameters(spec, cfg, True)
    row = f"tl.program_id(0).to(tl.int64) // {partitions}"
    if packed_exchange and not spec.tensor_real_forward:
        row = f"tl.cast(tl.program_id(0) // {partitions}, tl.int64)"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        f"    row = {row}",
        "    if row >= nbatch:",
        "        return",
        f"    lane = tl.arange(0, {plane})",
    ]
    stride = plane
    reverse_terms = []
    for axis, length in enumerate(shape):
        stride //= length
        if length > 1:
            digit = f"axis{axis}"
            lines.append(f"    {digit} = lane // {stride} % {length}")
            reverse_terms.append(f"{stride} * {_bit_reverse_expr(digit, length.bit_length() - 1)}")
    # The folded path uses DIF to load every slab in natural order and pays
    # for the permutation once at the output.
    reversed_lane = " + ".join(reverse_terms) or "lane"
    if not folded:
        lines.append(f"    source = {reversed_lane}")
    if cfg.io_mode == "scalar" and not spec.tensor_real_forward and not folded:
        lines.append("    src = 2 * (row * in_dist + source)")
    if partitions == 1 and spec.tensor_real_forward:
        _emit_tensor_real_load(lines, "    ", _tensor_real_input_index(spec, "source"), "real", "imag")
    elif partitions == 1:
        lines.extend(emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr",
            idx_expr="row * in_dist + source", mask_expr=None, r_var="real", i_var="imag", pair_var="_packed",
        ) if cfg.io_mode != "scalar" else [
            "    real = tl.load(in_ptr + src)",
            "    imag = tl.load(in_ptr + src + 1)",
        ])
    elif cfg.tile_size > 1:
        slabs = cfg.tile_size
        name += f"_slabs{slabs}"
        lines[1] = f"def {name}({', '.join(params)}):"
        lines.extend([
            f"    residue = tl.program_id(0) % {partitions}",
            f"    slab_lane = tl.arange(0, {slabs})",
            f"    real = tl.full(({plane},), 0.0, {spec.real_dtype_str})",
            f"    imag = tl.full(({plane},), 0.0, {spec.real_dtype_str})",
            f"    for first_slab in tl.static_range(0, {partitions}, {slabs}):",
            "        slab = first_slab + slab_lane",
            f"        phase = 2 * (residue * {partitions} + slab)",
            "        wr = tl.load(roots_ptr + phase)[:, None]",
            "        wi = tl.load(roots_ptr + phase + 1)[:, None]",
        ])
        if spec.tensor_real_forward:
            _emit_tensor_real_load(lines, "        ",
                f"row * in_dist + source[None, :] + slab[:, None] * {plane}", "ar", "ai")
        else:
            lines.extend(emit_complex_load(
                "        ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr",
                idx_expr=f"row * in_dist + source[None, :] + slab[:, None] * {plane}",
                mask_expr=None, r_var="ar", i_var="ai", pair_var="_slabs",
            ))
        lines.extend([
            "        pr, pi = _cmul(wr, wi, ar, ai)",
            "        real += tl.sum(pr, axis=0)",
            "        imag += tl.sum(pi, axis=0)",
        ])
    else:
        _emit_folded_tensor_outer(lines, spec, cfg, partitions, plane)
    if partitions == 1 and cfg.num_warps > 1:
        lines.extend(["    if in_ptr.to(tl.uint64) == out_ptr.to(tl.uint64):",
                      "        tl.debug_barrier()"])
    stride = 1
    for axis in reversed(range(len(shape))):
        length = shape[axis]
        if length > 1:
            stages = length.bit_length() - 1
            step = f"{length // 2} >> stage" if folded else "1 << stage"
            unity_stage = stages - 1 if folded else 0
            quarter_stage = stages - 2 if folded else 1
            lines.extend([
                f"    for stage in tl.static_range({stages}):",
                f"        step = {step}",
                f"        partner = lane ^ ({stride} * step)",
            ])
            lines.extend([
                "        packed = tl.cast(tl.cast(real, tl.uint32, bitcast=True), tl.uint64)",
                "        packed |= tl.cast(tl.cast(imag, tl.uint32, bitcast=True), tl.uint64) << 32",
                "        peer = tl.gather(packed, partner, 0)",
                "        pr = tl.cast(tl.cast(peer, tl.uint32), tl.float32, bitcast=True)",
                "        pi = tl.cast(tl.cast(peer >> 32, tl.uint32), tl.float32, bitcast=True)",
            ] if packed_exchange else [
                "        pr = tl.gather(real, partner, 0)",
                "        pi = tl.gather(imag, partner, 0)",
            ])
            lines.extend([
                f"        digit = axis{axis}",
                "        upper = (digit & step) != 0",
            ])
            lines.extend([
                "        br, bi = pr - real, pi - imag",
            ] if folded else [
                "        ar = tl.where(upper, pr, real)",
                "        ai = tl.where(upper, pi, imag)",
                "        br = tl.where(upper, real, pr)",
                "        bi = tl.where(upper, imag, pi)",
            ])
            lines.extend([
                f"        if stage == {unity_stage}:",
                "            tr, ti = br, bi",
            ])
            if length >= 4:
                quarter_r, quarter_i = ("bi", "-br") if spec.direction == "forward" else ("-bi", "br")
                lines.extend([
                    f"        elif stage == {quarter_stage}:",
                    f"            tr = tl.where((digit & 1) != 0, {quarter_r}, br)",
                    f"            ti = tl.where((digit & 1) != 0, {quarter_i}, bi)",
                ])
            if length >= 8:
                root_step = (f"({root_period // length} << stage)" if folded
                             else f"({root_period} >> (stage + 1))")
                lines.extend([
                    "        else:",
                    f"            phase = {offset} + 2 * (digit & (step - 1)) * {root_step}",
                    "            wr = tl.load(roots_ptr + phase)",
                    "            wi = tl.load(roots_ptr + phase + 1)",
                    "            tr, ti = _cmul(br, bi, wr, wi)",
                ])
            lines.extend([
                "        real = tl.where(upper, tr, real + pr)",
                "        imag = tl.where(upper, ti, imag + pi)",
            ] if folded else [
                "        real = tl.where(upper, ar - tr, ar + tr)",
                "        imag = tl.where(upper, ai - ti, ai + ti)",
            ])
        stride *= length
    output_lane = "lane"
    if folded:
        lines.append(f"    output_lane = {reversed_lane}")
        output_lane = "output_lane"
    if spec.tensor_real_forward:
        index = f"{output_lane} + residue * {plane}" if partitions > 1 else output_lane
        _emit_tensor_spectrum_store(lines, spec, cfg, index)
        return name, "\n".join(lines) + "\n", params, ()
    output = f"row * out_dist + {output_lane}"
    if partitions > 1:
        output += f" + residue * {plane}"
    lines.extend(emit_complex_store(
        "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
        idx_expr=output, mask_expr=None, r_expr="real", i_expr="imag", tmp_prefix="_store",
    ) if cfg.io_mode != "scalar" else [
        f"    dst = 2 * ({output})",
        "    tl.store(out_ptr + dst, real)",
        "    tl.store(out_ptr + dst + 1, imag)",
    ])
    return name, "\n".join(lines) + "\n", params, ()


def _emit_tensor_hermitian_load(lines, indent, spec, cfg, index):
    """Expand the compact spectrum at the input boundary of a tensor CTA."""
    plane = spec.n1 * spec.n2
    half = spec.n2 // 2 + 1
    lines.extend([
        f"{indent}freq = {index}",
        f"{indent}kx = freq // {plane}",
        f"{indent}ky = freq // {spec.n2} % {spec.n1}",
        f"{indent}kz = freq % {spec.n2}",
        f"{indent}mirror = kz >= {half}",
        f"{indent}sx = tl.where(mirror, ({spec.n0} - kx) % {spec.n0}, kx)",
        f"{indent}sy = tl.where(mirror, ({spec.n1} - ky) % {spec.n1}, ky)",
        f"{indent}sz = tl.where(mirror, {spec.n2} - kz, kz)",
        f"{indent}packed = row * in_dist + (sx * {spec.n1} + sy) * {half} + sz",
    ])
    lines.extend(emit_complex_load(
        indent, io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr", idx_expr="packed",
        mask_expr=None, r_var="r", i_var="i", pair_var="_spectrum",
    ))
    lines.append(f"{indent}i = tl.where(mirror, -i, i)")


def _emit_fused_tensor(spec, cfg, partitions, slabs=1):
    first, *rest = tensor_axes(spec)
    width, plane = first // partitions, math.prod(rest)
    shape = (width, *rest)
    n = spec.length // partitions
    name = f"v2_fused_tensor_{spec.direction}_" + "x".join(map(str, spec.tensor_shape)) + f"_p{partitions}"
    if slabs > 1:
        name += f"_dft{slabs}"
    if spec.tensor_real_forward:
        name += "_r2c"
    if spec.tensor_real_inverse:
        name += "_c2r"
    if spec.tensor_plane_columns:
        name += f"_columns{spec.tensor_plane_columns}"
    params = _leaf_parameters(spec, cfg, True)
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        f"    row = tl.program_id(0).to(tl.int64) // {partitions}",
        "    if row >= nbatch:",
        "        return",
    ]
    offset = 2 * partitions * first if partitions > 1 else 0

    if spec.tensor_plane_columns:
        columns = spec.tensor_plane_columns
        lines.extend([
            f"    volume, column = row // {columns}, row % {columns}",
            f"    cell = tl.arange(0, {n}) * {columns} + column",
        ])
        lines.extend(emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr",
            idx_expr="volume * in_dist + cell", mask_expr=None, r_var="real", i_var="imag",
        ))
    elif partitions == 1 and spec.tensor_real_forward:
        _emit_tensor_real_load(lines, "    ", _tensor_real_input_index(spec, f"tl.arange(0, {n})"),
                               "real", "imag")
    elif partitions == 1 and spec.tensor_real_inverse:
        _emit_tensor_hermitian_load(lines, "    ", spec, cfg, f"tl.arange(0, {n})")
        lines.append("    real, imag = r, i")
    elif partitions == 1:
        lines.extend([
            f"    raw = tl.load(in_ptr + row * in_dist * 2 + tl.arange(0, {2 * n}))",
            f"    real, imag = tl.split(tl.reshape(raw, ({n}, 2)))",
        ])
    else:
        # Each program computes one frequency residue on the leading axis.
        lines.extend([
            f"    residue = tl.program_id(0).to(tl.int32) % {partitions}",
            f"    lane = tl.arange(0, {n if spec.tensor_real_forward or spec.tensor_real_inverse else 2 * n})",
            f"    q = tl.arange(0, {width})[:, None]",
            f"    real = tl.zeros(({width}, {plane}), {spec.real_dtype_str})",
            f"    imag = tl.zeros(({width}, {plane}), {spec.real_dtype_str})",
        ])
        if slabs == 1:
            if spec.tensor_real_inverse:
                lines.append(f"    for slab in range(0, {partitions}):")
                _emit_tensor_hermitian_load(lines, "        ", spec, cfg, f"slab * {n} + lane")
                lines.append(f"        r, i = tl.reshape(r, {(width, plane)}), tl.reshape(i, {(width, plane)})")
            else:
                lines.extend([
                    f"    for slab in range(0, {partitions}):",
                    *([
                        f"        raw = tl.load(in_ptr + row * in_dist + slab * {n} + lane)",
                        f"        r = tl.reshape(raw, ({width}, {plane}))",
                        "        i = tl.full(r.shape, 0.0, r.dtype)",
                    ] if spec.tensor_real_forward else [
                        f"        raw = tl.load(in_ptr + row * in_dist * 2 + slab * {2 * n} + lane)",
                        f"        r, i = tl.split(tl.reshape(raw, ({width}, {plane}, 2)))",
                    ]),
                ])
            lines.extend([
                f"        phase = (residue * {partitions} + slab) * {2 * width} + q",
                "        wr = tl.load(roots_ptr + phase)",
                f"        wi = tl.load(roots_ptr + phase + {width})",
                "        r, i = _cmul(r, i, wr, wi)",
                "        real += r",
                "        imag += i",
            ])
        else:
            # Load several slabs together so the leading-axis reduction can
            # overlap memory accesses without keeping the entire volume live.
            if spec.tensor_real_inverse:
                lines.extend([
                    f"    for group in range(0, {partitions // slabs}):",
                    f"        slab = group * {slabs} + tl.arange(0, {slabs})",
                ])
                _emit_tensor_hermitian_load(
                    lines, "        ", spec, cfg, f"slab[:, None] * {n} + lane[None, :]",
                )
                tile = (slabs, width, plane)
                lines.append(f"        r, i = tl.reshape(r, {tile}), tl.reshape(i, {tile})")
            else:
                lines.extend([
                    f"    for group in range(0, {partitions // slabs}):",
                    f"        slab = group * {slabs} + tl.arange(0, {slabs})",
                    *([
                        f"        raw = tl.load(in_ptr + row * in_dist + slab[:, None] * {n} + lane[None, :])",
                        f"        r = tl.reshape(raw, ({slabs}, {width}, {plane}))",
                        "        i = tl.full(r.shape, 0.0, r.dtype)",
                    ] if spec.tensor_real_forward else [
                        f"        raw = tl.load(in_ptr + row * in_dist * 2 + slab[:, None] * {2 * n} + lane[None, :])",
                        f"        r, i = tl.split(tl.reshape(raw, ({slabs}, {width}, {plane}, 2)))",
                    ]),
                ])
            lines.extend([
                f"        phase = (residue * {partitions} + slab[:, None]) * {2 * width} + tl.trans(q)",
                "        wr = tl.load(roots_ptr + phase)[:, :, None]",
                f"        wi = tl.load(roots_ptr + phase + {width})[:, :, None]",
                "        r, i = _cmul(r, i, wr, wi)",
                "        real += tl.sum(r, axis=0)",
                "        imag += tl.sum(i, axis=0)",
            ])
    order = tuple(range(len(shape)))
    for axis, length in enumerate(shape):
        if length == 1:
            continue
        next_order = tuple(i for i in order if i != axis) + (axis,)
        perm = tuple(order.index(i) for i in next_order)
        old_shape = tuple(shape[i] for i in order)
        for component in ("real", "imag"):
            value = component
            if perm != tuple(range(len(shape))):
                value = f"tl.permute(tl.reshape({value}, {old_shape}), {perm})"
            lines.append(f"    {component} = tl.reshape({value}, ({n // length}, {length}))")
        offset = _emit_vector_axis(lines, spec, cfg, length, n // length, offset)
        order = next_order
    restore = tuple(order.index(i) for i in range(len(shape)))
    if restore != tuple(range(len(shape))):
        for component in ("real", "imag"):
            lines.append(
                f"    {component} = tl.permute(tl.reshape({component}, "
                f"{tuple(shape[i] for i in order)}), {restore})"
            )
    if spec.tensor_plane_columns:
        lines.extend(emit_complex_store(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
            idx_expr="volume * out_dist + cell", mask_expr=None,
            r_expr=f"tl.reshape(real, ({n},))", i_expr=f"tl.reshape(imag, ({n},))",
        ))
        return name, "\n".join(lines) + "\n", params, ()
    if spec.tensor_real_forward:
        for component in ("real", "imag"):
            lines.append(f"    {component} = tl.reshape({component}, ({n},))")
        index = f"tl.arange(0, {n})"
        if partitions > 1:
            index = f"(tl.arange(0, {n}) // {plane} * {partitions} + residue) * {plane} + tl.arange(0, {n}) % {plane}"
        _emit_tensor_spectrum_store(lines, spec, cfg, index)
        return name, "\n".join(lines) + "\n", params, ()
    if spec.tensor_real_inverse:
        index = f"tl.arange(0, {n})"
        if partitions > 1:
            index = f"({index} // {plane} * {partitions} + residue) * {plane} + {index} % {plane}"
        lines.append(f"    tl.store(out_ptr + row * out_dist + {index}, tl.reshape(real, ({n},)))")
        return name, "\n".join(lines) + "\n", params, ()
    output = "row * out_dist * 2"
    if partitions > 1:
        output += f" + 2 * {plane} * residue"
    lines.extend([
        f"    segment = tl.arange(0, {width})[:, None] * {2 * plane * partitions}",
        f"    lane = tl.arange(0, {2 * plane})[None, :]",
        f"    r = tl.reshape(real, ({width}, {plane}))",
        f"    i = tl.reshape(imag, ({width}, {plane}))",
        f"    packed = tl.reshape(tl.join(r, i), ({width}, {2 * plane}))",
        f"    tl.store(out_ptr + {output} + segment + lane, packed)",
    ])
    return name, "\n".join(lines) + "\n", params, ()


def _emit_dit_register_power2_leaf(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Auto-sort register-tiled power-of-two Stockham/DIT FFT (zero final permute)."""
    n = spec.length
    pack = cfg.leaf_pack
    sign = _sign(spec.direction)
    factors = _power2_radix4_factors(n) if n > 1 else ()
    use_table = cfg.twiddle_mode == "table"

    params = _leaf_parameters(spec, cfg, use_table)

    name = (
        f"v2_dit_reg_{spec.direction}_n{n}_p{pack}_"
        f"{cfg.io_mode}_{cfg.twiddle_mode}_{spec.dtype_suffix}"
    )

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    row = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})[:, None]",
        f"    idx = tl.arange(0, {n})[None, :]",
        "    valid = row < nbatch",
    ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())
    io.load("idx", "valid", "real", "imag", "_in_pair")

    span = 1
    for stage_idx, radix in enumerate(factors):
        k_groups = n // (radix * span)
        bk = pack * k_groups
        # View (pack, N) as (pack, radix, k_groups, span) -> permute to (pack, k_groups, span, radix)
        if radix == 4:
            lines.extend(
                [
                    f"    _t_r = tl.reshape(tl.permute(tl.reshape(real, ({pack}, 4, {k_groups}, {span})), (0, 2, 3, 1)), ({bk}, {span}, 2, 2))",
                    f"    _t_i = tl.reshape(tl.permute(tl.reshape(imag, ({pack}, 4, {k_groups}, {span})), (0, 2, 3, 1)), ({bk}, {span}, 2, 2))",
                ]
            )
            lines.extend(_radix_split_lines("    ", "_t_r", ["x0r", "x1r", "x2r", "x3r"], 4))
            lines.extend(_radix_split_lines("    ", "_t_i", ["x0i", "x1i", "x2i", "x3i"], 4))
        else:
            lines.extend(
                [
                    f"    _t_r = tl.reshape(tl.permute(tl.reshape(real, ({pack}, 2, {k_groups}, {span})), (0, 2, 3, 1)), ({bk}, {span}, 2))",
                    f"    _t_i = tl.reshape(tl.permute(tl.reshape(imag, ({pack}, 2, {k_groups}, {span})), (0, 2, 3, 1)), ({bk}, {span}, 2))",
                ]
            )
            lines.extend(_radix_split_lines("    ", "_t_r", ["x0r", "x1r"], 2))
            lines.extend(_radix_split_lines("    ", "_t_i", ["x0i", "x1i"], 2))

        # Apply DIT twiddle W_{radix * span}^{sign * d * j} for d = 1..radix-1
        if span > 1:
            lines.append(f"    _j = tl.arange(0, {span})[None, :]")
            if use_table:
                stride = n // (radix * span)
                for d in range(1, radix):
                    lines.extend(
                        emit_complex_load(
                            "    ",
                            io_mode=cfg.io_mode,
                            dtype=spec.dtype,
                            ptr_expr="roots_ptr",
                            idx_expr=_root_index(spec, cfg, f"_j * {d * stride}"),
                            mask_expr=None,
                            r_var=f"_w{d}r",
                            i_var=f"_w{d}i",
                            pair_var=f"_tw_p_{stage_idx}_{d}",
                        )
                    )
                    lines.append(f"    x{d}r, x{d}i = _cmul(x{d}r, x{d}i, _w{d}r, _w{d}i)")
            else:
                for d in range(1, radix):
                    step = _fmt_float(sign * 2.0 * math.pi * d / (radix * span))
                    lines.extend(
                        emit_trig(
                            "    ",
                            twiddle_mode=cfg.twiddle_mode,
                            dtype=spec.dtype,
                            angle_expr=phase_angle("_j", step, spec.dtype),
                            cos_var=f"_w{d}r",
                            sin_var=f"_w{d}i",
                        )
                    )
                    lines.append(f"    x{d}r, x{d}i = _cmul(x{d}r, x{d}i, _w{d}r, _w{d}i)")

        # Local radix-2 or radix-4 butterfly
        if radix == 4:
            lines.extend(
                [
                    "    e0r = x0r + x2r",
                    "    e0i = x0i + x2i",
                    "    e1r = x0r - x2r",
                    "    e1i = x0i - x2i",
                    "    o0r = x1r + x3r",
                    "    o0i = x1i + x3i",
                    "    o1r = x1r - x3r",
                    "    o1i = x1i - x3i",
                    "    y0r = e0r + o0r",
                    "    y0i = e0i + o0i",
                    "    y2r = e0r - o0r",
                    "    y2i = e0i - o0i",
                ]
            )
            if sign < 0:
                lines.extend(
                    [
                        "    y1r = e1r + o1i",
                        "    y1i = e1i - o1r",
                        "    y3r = e1r - o1i",
                        "    y3i = e1i + o1r",
                    ]
                )
            else:
                lines.extend(
                    [
                        "    y1r = e1r - o1i",
                        "    y1i = e1i + o1r",
                        "    y3r = e1r + o1i",
                        "    y3i = e1i - o1r",
                    ]
                )
            jr = _radix_join_expr(["y0r", "y1r", "y2r", "y3r"], 4)
            ji = _radix_join_expr(["y0i", "y1i", "y2i", "y3i"], 4)
            lines.extend(
                [
                    f"    real = tl.reshape(tl.permute(tl.reshape({jr}, ({bk}, {span}, 4)), (0, 2, 1)), ({pack}, {n}))",
                    f"    imag = tl.reshape(tl.permute(tl.reshape({ji}, ({bk}, {span}, 4)), (0, 2, 1)), ({pack}, {n}))",
                ]
            )
        else:
            lines.extend(
                [
                    "    y0r = x0r + x1r",
                    "    y0i = x0i + x1i",
                    "    y1r = x0r - x1r",
                    "    y1i = x0i - x1i",
                    f"    real = tl.reshape(tl.permute(tl.join(y0r, y1r), (0, 2, 1)), ({pack}, {n}))",
                    f"    imag = tl.reshape(tl.permute(tl.join(y0i, y1i), (0, 2, 1)), ({pack}, {n}))",
                ]
            )
        span *= radix

    peer = None
    if cfg.real_boundary == "packed_r2c":
        peer = io.gather_pair("real", "imag", f"({n} - idx) % {n}", (pack, n))
    if io.coalesces_output():
        io.store_pitched("idx", "valid", "real", "imag", n)
    else:
        io.store("idx", "valid", "real", "imag", "_out", peer=peer)
    return name, "\n".join(lines) + "\n", params, ()


def _emit_register_axis(
    lines: list[str], prefix: str, factors: tuple[int, ...], sign: float, direction: str,
) -> str:
    """Apply compile-time Stockham codelets to a list of register vectors."""
    n = math.prod(factors)
    src_prefix = prefix
    dst_prefix = prefix + "_tmp"
    span = 1
    for radix in factors:
        m = n // radix
        for k in range(m):
            j = k % span
            in_r: list[str] = []
            in_i: list[str] = []
            for d in range(radix):
                src_idx = k + d * m
                rv = f"{src_prefix}r_{src_idx}"
                iv = f"{src_prefix}i_{src_idx}"
                if d > 0 and j > 0:
                    angle = sign * 2.0 * math.pi * d * j / (radix * span)
                    cr = _fmt_float(math.cos(angle))
                    ci = _fmt_float(math.sin(angle))
                    tr = f"{prefix}_tr_{k}_{d}"
                    ti = f"{prefix}_ti_{k}_{d}"
                    lines.append(f"    {tr}, {ti} = _cmul({rv}, {iv}, {cr}, {ci})")
                    in_r.append(tr)
                    in_i.append(ti)
                else:
                    in_r.append(rv)
                    in_i.append(iv)
            dst_base = radix * k - (radix - 1) * j
            out_r = [f"{dst_prefix}r_{dst_base + d * span}" for d in range(radix)]
            out_i = [f"{dst_prefix}i_{dst_base + d * span}" for d in range(radix)]
            lines.extend(
                emit_codelet_call(
                    "    ",
                    radix,
                    direction,
                    in_r,
                    in_i,
                    out_r_vars=out_r,
                    out_i_vars=out_i,
                )
            )
        src_prefix, dst_prefix = dst_prefix, src_prefix
        span *= radix

    return src_prefix


def _emit_thread_local_leaf(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Batch-vectorized in-register mixed-radix Stockham leaf for arbitrary N <= 64."""
    n = spec.length
    factors = spec.factors or factorize_radices(n)
    pack = cfg.leaf_pack
    sign = _sign(spec.direction)
    params = _leaf_parameters(spec, cfg)
    if cfg.algorithm == "thread_local":
        factors = (n,) if n in SUPPORTED_CODELET_RADICES else factorize_radices(n)
    ftag = "x".join(str(r) for r in factors)
    variant = "thread_local" if cfg.algorithm == "thread_local" else "mixed_reg"
    name = (
        f"v2_{variant}_{spec.direction}_n{n}_f{ftag}_p{pack}_"
        f"{cfg.io_mode}_{spec.dtype_suffix}"
    )

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    row = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack})",
        "    valid = row < nbatch",
    ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())
    for i in range(n):
        io.load(str(i), "valid", f"ar_{i}", f"ai_{i}", f"_in_p_{i}")

    src_prefix = _emit_register_axis(lines, "a", factors, sign, spec.direction)

    for i in range(n):
        peer_index = (-i) % n
        io.store(str(i), "valid", f"{src_prefix}r_{i}", f"{src_prefix}i_{i}", f"_out_{i}",
                 peer=(f"{src_prefix}r_{peer_index}", f"{src_prefix}i_{peer_index}"),
                 may_store_dc=(i == 0))
    return name, "\n".join(lines) + "\n", params, tuple(sorted(set(factors)))


def _join_register_columns(columns: list[str], pack: int, lanes: int) -> str:
    """Join vectors in natural order on a binary register axis."""
    if len(columns) == 1:
        return columns[0]
    even = _join_register_columns(columns[::2], pack, lanes)
    odd = _join_register_columns(columns[1::2], pack, lanes)
    return f"tl.reshape(tl.join({even}, {odd}), ({pack}, {lanes}, {len(columns)}))"


def _split_register_columns(
    lines: list[str], matrix: str, prefix: str, pack: int, lanes: int, count: int,
    offset: int = 0, stride: int = 1,
) -> None:
    """Split the trailing axis in natural order using binary splits."""
    if count == 1:
        lines.append(f"    {prefix}_{offset} = tl.reshape({matrix}, ({pack}, {lanes}))")
        return
    half = count // 2
    even, odd = f"_{prefix}_ev_{count}_{offset}", f"_{prefix}_od_{count}_{offset}"
    shape = (pack, lanes, half, 2)
    lines.append(f"    {even}, {odd} = tl.split(tl.reshape({matrix}, {shape}))")
    _split_register_columns(lines, even, prefix, pack, lanes, half, offset, stride * 2)
    _split_register_columns(lines, odd, prefix, pack, lanes, half, offset + stride, stride * 2)


def _emit_ct2d_register_leaf(
    spec: TransformSpec, cfg: OptimizationConfig, caps: HardwareCapabilities,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    split = choose_ct2d_split(spec.length)
    assert split is not None  # checked by validate_config
    a, b = split
    pa, pb = next_power_of_two(a), next_power_of_two(b)
    fa, fb = factorize_radices(a), factorize_radices(b)
    n, pack, sign = spec.length, cfg.leaf_pack, _sign(spec.direction)
    vector = cfg.io_mode == "vector_interleaved"
    width = next_power_of_two(n)
    pfa = cfg.pfa_active(spec)
    use_table = not pfa and cfg.twiddle_mode == "table"
    # Roots are interleaved independently of either endpoint's layout.
    root_io = "interleaved_pair" if vector or (cfg.io_mode == "scalar" and spec.dtype == "complex64") else cfg.io_mode
    params = _leaf_parameters(spec, cfg, use_table)

    mapping = "pfa" if pfa else cfg.twiddle_mode
    name = f"v2_ct2d_{spec.direction}_n{n}_{a}x{b}_p{pack}_{cfg.io_mode}_{mapping}_{spec.dtype_suffix}"
    line_minor = spec.coalesced_fourstep or (pack * spec.complex_bytes >= 128
                                             and short_pitched_real_axis(caps, spec, cfg))
    if line_minor:
        name += "_line_minor"
    line_slice, axis_slice = ("[None, :]", "[:, None]") if line_minor else ("[:, None]", "[None, :]")
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    row = tl.program_id(0).to(tl.int64) * {pack} + tl.arange(0, {pack}){line_slice}",
        f"    jb = tl.arange(0, {pb}){axis_slice}",
        f"    in_valid = (row < nbatch) & (jb < {b})",
    ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())
    if vector:
        lines.extend([f"    idx = tl.arange(0, {width})[None, :]", "    valid = row < nbatch"])
        io.load("idx", f"valid & (idx < {n})", "_row_r", "_row_i", "_in")
    if pfa:
        # Good-Thomas uses additive residues for input and CRT residues for output.
        lines.append(f"    _input_residue_b = ({a} * jb) % {n}")
    for ia in range(a):
        index = f"{b * ia} + jb"
        if pfa:
            lines.append(f"    _idx = {b * ia} + _input_residue_b")
            index = f"tl.where(_idx < {n}, _idx, _idx - {n})"
        if vector:
            r, i = io.gather_pair("_row_r", "_row_i", f"tl.where(jb < {b}, {index}, 0)", (pack, pb))
            lines.extend([f"    ar_{ia} = {r}", f"    ai_{ia} = {i}"])
        else:
            io.load(index, "in_valid", f"ar_{ia}", f"ai_{ia}", f"_in_{ia}")
    axis_a = _emit_register_axis(lines, "a", fa, sign, spec.direction)
    if not pfa:
        for ka in range(1, a):
            if use_table:
                lines.extend(emit_complex_load(
                    "    ", io_mode=root_io, dtype=spec.dtype, ptr_expr="roots_ptr",
                    idx_expr=_root_index(spec, cfg, f"jb * {ka}"), mask_expr=f"jb < {b}",
                    r_var="_wr", i_var="_wi", pair_var="_cross_tw",
                ))
            else:
                step = _fmt_float(sign * 2.0 * math.pi * ka / n)
                lines.extend(emit_trig(
                    "    ", twiddle_mode="compute", dtype=spec.dtype,
                    angle_expr=phase_angle("jb", step, spec.dtype), cos_var="_wr", sin_var="_wi",
                ))
            real, imag = f"{axis_a}r_{ka}", f"{axis_a}i_{ka}"
            lines.append(f"    {real}, {imag} = _cmul({real}, {imag}, _wr, _wi)")

    if pa > a:
        shape = (pb, pack) if line_minor else (pack, pb)
        lines.append(f"    _pad = tl.zeros({shape}, dtype={spec.real_dtype_str})")
    for component in ("r", "i"):
        columns = [f"{axis_a}{component}_{ka}" for ka in range(a)] + ["_pad"] * (pa - a)
        if line_minor:
            joined = _join_register_columns(columns, pb, pack)
            matrix = f"tl.permute({joined}, (2, 1, 0))"
            _split_register_columns(lines, matrix, f"b{component}", pa, pack, pb)
            continue
        joined = _join_register_columns(columns, pack, pb)
        if pack == 1:
            transpose = f"tl.trans(tl.reshape({joined}, ({pb}, {pa})))"
        else:
            transpose = f"tl.permute({joined}, (0, 2, 1))"
        _split_register_columns(lines, transpose, f"b{component}", pack, pa, pb)

    axis_b = _emit_register_axis(lines, "b", fb, sign, spec.direction)
    if vector:
        for component in ("r", "i"):
            bins = [f"{axis_b}{component}_{kb}" for kb in range(b)]
            bins.extend([f"tl.zeros(({pack}, {pa}), {spec.real_dtype_str})"] * (pb - b))
            joined = _join_register_columns(bins, pack, pa)
            lines.append(
                f"    _bins_{component} = tl.reshape(tl.permute({joined}, (0, 2, 1)), ({pack}, {pa * pb}))"
            )
        index = f"(idx % {b}) * {pa} + idx % {a}" if pfa else f"idx // {a} * {pa} + idx % {a}"
        index = f"tl.where(idx < {n}, {index}, 0)"
        r, i = io.gather_pair("_bins_r", "_bins_i", index, (pack, width))
        lines.extend([f"    real = {r}", f"    imag = {i}"])
        peer = None
        if cfg.real_boundary == "packed_r2c":
            peer = io.gather_pair("real", "imag", f"({n} - idx % {n}) % {n}", (pack, width))
        io.store("idx", "valid", "real", "imag", "_out", peer=peer)
        return name, "\n".join(lines) + "\n", params, (*fa, *fb)
    lines.extend([
        f"    ka = tl.arange(0, {pa}){axis_slice}",
        f"    out_valid = (row < nbatch) & (ka < {a})",
    ])
    if pfa:
        crt_a, crt_b = b * pow(b, -1, a), a * pow(a, -1, b)
        lines.append(f"    _output_residue_a = (ka * {crt_a}) % {n}")
    for kb in range(b):
        index = f"ka + {a * kb}"
        if pfa:
            lines.append(f"    _idx = _output_residue_a + {(kb * crt_b) % n}")
            index = f"tl.where(_idx < {n}, _idx, _idx - {n})"
        peer = None
        if cfg.real_boundary == "packed_r2c":
            peer_ka = f"({a} - ka) % {a}"
            peer_kb = (-kb) % b
            if pfa:
                peer = io.gather_pair(
                    f"{axis_b}r_{peer_kb}", f"{axis_b}i_{peer_kb}", peer_ka, (pack, pa),
                )
            else:
                # In CT order, negating k = kb * a + ka borrows one
                # from kb precisely when ka is nonzero.
                borrowed_kb = (peer_kb - 1) % b
                peer = io.gather_pair(
                    f"{axis_b}r_{borrowed_kb}", f"{axis_b}i_{borrowed_kb}", peer_ka, (pack, pa),
                )
                peer = (f"tl.where(ka == 0, {axis_b}r_{peer_kb}, {peer[0]})",
                        f"tl.where(ka == 0, {axis_b}i_{peer_kb}, {peer[1]})")
        io.store(index, "out_valid", f"{axis_b}r_{kb}", f"{axis_b}i_{kb}", f"_out_{kb}", peer=peer, may_store_dc=(kb == 0))
    return name, "\n".join(lines) + "\n", params, (*fa, *fb)


# ---------------------------------------------------------------------------
# Universal Fallback Emitters (Stockham Stage, DirectDFT, FourStep, Bluestein,
# Real Boundaries, 2D/3D Transposes)
# ---------------------------------------------------------------------------


def _emit_stockham_twiddle(
    lines: list[str], spec: TransformSpec, cfg: OptimizationConfig, radix: int, span: int, d: int,
) -> None:
    if cfg.twiddle_mode == "table":
        stride = (spec.n2 if spec.n1 and spec.kind == "stockham_stage" else spec.length) // (radix * span)
        lines.extend(
            emit_complex_load(
                "    ",
                io_mode="interleaved_pair" if cfg.io_mode == "vector_interleaved" else cfg.io_mode,
                dtype=spec.dtype,
                ptr_expr="roots_ptr",
                idx_expr=_root_index(spec, cfg, f"j * {d * stride}"),
                mask_expr="mask",
                r_var=f"_w{d}r",
                i_var=f"_w{d}i",
                pair_var=f"_tw_p_{d}",
            )
        )
    else:
        step = _fmt_float(_sign(spec.direction) * 2.0 * math.pi * d / (radix * span))
        lines.extend(
            emit_trig(
                "    ",
                twiddle_mode=cfg.twiddle_mode,
                dtype=spec.dtype,
                angle_expr=phase_angle("j", step, spec.dtype),
                cos_var=f"_w{d}r",
                sin_var=f"_w{d}i",
            )
        )
    lines.append(f"    r{d}, i{d} = _cmul(r{d}, i{d}, _w{d}r, _w{d}i)")


def _join_register_bank(values: list[str]) -> str:
    if len(values) == 1:
        return values[0]
    return f"tl.join({_join_register_bank(values[::2])}, {_join_register_bank(values[1::2])})"


def _split_register_bank(lines, bank, values):
    if len(values) == 1:
        lines.append(f"    {values[0]} = {bank}")
    elif len(values) == 2:
        lines.append(f"    {values[0]}, {values[1]} = tl.split({bank})")
    else:
        lo, hi = f"{bank}_lo", f"{bank}_hi"
        lines.append(f"    {lo}, {hi} = tl.split({bank})")
        _split_register_bank(lines, lo, values[::2])
        _split_register_bank(lines, hi, values[1::2])


def _emit_padded_bank_split(lines, bank, values, *, pack, lanes, block, interleaved):
    radix = len(values)
    while lanes < block:
        pad_order = (3, 0, 1, 2) if interleaved else (0, 3, 1, 2)
        lanes *= 2
        shape = (lanes, pack, radix) if interleaved else (pack, lanes, radix)
        lines.append(
            f"    {bank} = tl.reshape(tl.permute(tl.join({bank}, tl.zeros_like({bank})), "
            f"{pad_order}), {shape})"
        )
    split_shape = (pack * block, *((2,) * (radix.bit_length() - 1)))
    lines.append(f"    {bank} = tl.reshape({bank}, {split_shape})")
    _split_register_bank(lines, bank, values)


def _uses_compact_stockham_tail(spec, cfg, caps):
    # The last codelet can write a smaller bank directly. Keep the
    # preceding banks padded so their cross-wave layouts still agree.
    factors = cfg.stage_radices
    return (spec.kind == "leaf_c2c" and cfg.real_boundary == "none"
            and cfg.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
            and cfg.leaf_pack == 1 and cfg.io_mode == "packed_u64" and caps.warp_size >= 64
            and spec.length <= MAX_POWER2_LEAF_LENGTH and spec.batch_hint >= caps.multiprocessor_count
            and factors[-1] > min(factors) and spec.length // factors[-1] >= 2 * caps.warp_size)


def _emit_stockham_register_stages(
    lines, spec, cfg, caps, *, load=None, store=None, conjugate_roots=False,
):
    """Exchange complete codelet banks using static permutations of the radix digits."""
    n, pack = spec.length, cfg.leaf_pack
    factors = cfg.stage_radices
    interleaved = cfg.io_layout != "contiguous" or any(
        axis and axis.transposed for axis in (spec.input_axis, spec.output_axis)
    )

    compact_tail = _uses_compact_stockham_tail(spec, cfg, caps)

    def lane_block(radix, stage):
        if compact_tail and stage + 1 == len(factors):
            return n // radix
        if caps.warp_size > 32:
            # Wide single-row CTAs can change the lane bank at a shorter
            # radix without padding all earlier exchanges to the tail.
            if (n > MAX_POWER2_LEAF_LENGTH and cfg.real_boundary == "none" and not interleaved):
                return n // radix
            return max(n // min(factors), 2 * caps.warp_size // pack)
        return max(n // radix, caps.warp_size // pack)

    span = 1
    for stage, radix in enumerate(factors):
        lanes = n // radix
        block = lane_block(radix, stage)
        last = stage == len(factors) - 1
        reals = [f"r{digit}" for digit in range(radix)]
        imags = [f"i{digit}" for digit in range(radix)]
        lines.append(f"    lane = tl.arange(0, {pack * block})")
        if interleaved:
            lines.extend([f"    k = lane // {pack}", f"    slot = lane % {pack}"])
        else:
            lines.extend([f"    k = lane % {block}", f"    slot = lane // {block}"])
        lines.append(f"    j = k % {span}")
        if stage == 0:
            if load is not None:
                load(block, lanes, reals, imags)
            else:
                for bank, values in (("real", reals), ("imag", imags)):
                    perm = (2, 0, 1) if interleaved else (0, 2, 1)
                    lines.append(
                        f"    _bank = tl.permute(tl.reshape({bank}, ({pack}, {radix}, {lanes})), {perm})"
                    )
                    _emit_padded_bank_split(lines, "_bank", values, pack=pack, lanes=lanes,
                                            block=block, interleaved=interleaved)
        if span > 1:
            for digit in range(1, radix):
                wr, wi = f"wr{digit}", f"wi{digit}"
                from_table = cfg.twiddle_mode == "table" or (cfg.twiddle_mode == "table_recurrence" and digit == 1)
                if from_table:
                    stride = n // (radix * span)
                    lines.extend(emit_complex_load(
                        "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="roots_ptr",
                        idx_expr=_root_index(spec, cfg, f"j * {digit * stride}"),
                        mask_expr=None, r_var=wr, i_var=wi, pair_var="_tw",
                    ))
                    if conjugate_roots:
                        lines.append(f"    {wi} = -{wi}")
                elif cfg.twiddle_mode in ("recurrence", "table_recurrence") and digit > 1:
                    a, b = digit // 2, digit - digit // 2
                    lines.append(f"    {wr}, {wi} = _cmul(wr{a}, wi{a}, wr{b}, wi{b})")
                else:
                    step = _fmt_float(_sign(spec.direction) * math.tau * digit / (radix * span))
                    lines.extend(emit_trig(
                        "    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
                        angle_expr=phase_angle("j", step, spec.dtype), cos_var=wr, sin_var=wi,
                    ))
                r, i = reals[digit], imags[digit]
                lines.append(f"    {r}, {i} = _cmul({r}, {i}, {wr}, {wi})")
        lines.extend(emit_codelet_call("    ", radix, spec.direction, reals, imags))
        if last and store is not None:
            store(block, lanes, reals, imags)
            break

        next_radix = 1 if last else factors[stage + 1]
        groups = lanes // (span * next_radix)
        bit_axes = (2,) * ((block // lanes).bit_length() - 1)
        pads = len(bit_axes)
        # Split the most significant group digit into the next codelet axis.
        # Move producer padding aside so it can be dropped as a whole bank.
        if interleaved:
            shape = (*bit_axes, next_radix, groups, span, pack, radix)
            group, inner, slot, digit, next_digit = pads + 1, pads + 2, pads + 3, pads + 4, pads
            padding = tuple(range(pads))
        else:
            shape = (pack, *bit_axes, next_radix, groups, span, radix)
            group, inner, slot, digit, next_digit = pads + 2, pads + 3, 0, pads + 4, pads + 1
            padding = tuple(range(1, pads + 1))
        lane_axes = (group, digit, inner)
        order = (*lane_axes, slot) if interleaved and not last else (slot, *lane_axes)
        order = (*order, next_digit, *padding)
        for bank, values in (("real", reals), ("imag", imags)):
            lines.append(
                f"    _bank = tl.permute(tl.reshape({_join_register_bank(values)}, {shape}), {order})"
            )
            for _ in bit_axes:
                lines.append("    _bank, _padding = tl.split(_bank)")
            if last:
                lines.append(f"    {bank} = tl.reshape(_bank, ({pack}, {n}))")
            else:
                next_lanes = n // next_radix
                layout = (next_lanes, pack, next_radix) if interleaved else (pack, next_lanes, next_radix)
                lines.append(f"    _bank = tl.reshape(_bank, {layout})")
                prefix = "r" if bank == "real" else "i"
                next_values = [f"{prefix}{d}" for d in range(next_radix)]
                _emit_padded_bank_split(lines, "_bank", next_values, pack=pack, lanes=next_lanes,
                                        block=lane_block(next_radix, stage + 1), interleaved=interleaved)
        span *= radix


def _emit_stockham_register_leaf(spec, cfg, caps):
    n, pack = spec.length, cfg.leaf_pack
    factors = cfg.stage_radices
    tag = "x".join(map(str, factors))
    name = f"v2_stockham_reg_{spec.direction}_n{n}_f{tag}_p{pack}_{cfg.io_mode}_{cfg.twiddle_mode}_{spec.dtype_suffix}"
    uniform_batch = (
        cfg.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
        and cfg.real_boundary == "none" and cfg.io_mode == "packed_u64" and pack == 1
        and caps.warp_size >= 64 and spec.length >= 16 * caps.warp_size
        and spec.batch_hint >= caps.multiprocessor_count
    )
    if uniform_batch:
        name += "_uniform_batch"
    if _uses_compact_stockham_tail(spec, cfg, caps):
        name += "_compact_tail"
    params = _leaf_parameters(spec, cfg, cfg.twiddle_mode in ("table", "table_recurrence") and len(factors) > 1)
    rolling_phase = (
        cfg.io_layout == "fourstep_row" and cfg.fourstep_twiddle == "fast_trig"
        and (n >= 8 * caps.warp_size or (
            spec.direction == "inverse" and pack * spec.complex_bytes >= 64
            and spec.n1 == spec.n2 and n >= 2 * caps.warp_size
        )) and not (spec.input_axis or spec.output_axis)
        and (spec.fused_packed_inverse_row or
             (not spec.packed_fourstep_axis and spec.batch_hint == spec.n2))
    )
    if rolling_phase:
        name += "_rolling_phase"
    lines = ["@triton.jit", f"def {name}({', '.join(params)}):"]
    io = _LeafIO(spec, cfg, lines)
    bound = "nbatch"
    if spec.single_outer_batch:
        bound = str(spec.n2 if cfg.io_layout in FOURSTEP_ROW_LAYOUTS else spec.n1)
        if spec.fold_hermitian_rows and cfg.io_layout == "fourstep_hermitian_row":
            bound = str(spec.n2 // 2 + 1)
        # The warmup launch passes null pointers and zero work.
        lines.extend(["    if nbatch == 0:", "        return"])

    if uniform_batch:
        lines.extend(["    if tl.program_id(0) >= nbatch:", "        return"])

    def setup(slot, mask):
        valid = "True" if uniform_batch else f"(row < {bound})"
        lines.extend([
            f"    row = tl.program_id(0).to(tl.int64) * {pack} + {slot}",
            f"    valid = {valid}{mask}",
            *io.bases(),
        ])

    def load(block, lanes, reals, imags):
        setup("slot", f" & (k < {lanes})" if block != lanes else "")
        for digit, (r, i) in enumerate(zip(reals, imags, strict=True)):
            io.load(f"k + {digit * lanes}", "valid", r, i, f"_in_{digit}")
        if cfg.num_warps > 1 and cfg.io_layout == "contiguous":
            lines.extend(["    if in_ptr.to(tl.uint64) == out_ptr.to(tl.uint64):",
                          "        tl.debug_barrier()"])

    def store(block, lanes, reals, imags):
        setup("slot", f" & (k < {lanes})" if block != lanes else "")
        if rolling_phase:
            step = _sign(spec.direction) * math.tau / (spec.n1 * spec.n2)
            io._compute_phase(f"row * {lanes}", step, "fast_trig")
            lines.append("    _step_r, _step_i = _wr, _wi")
        for digit, (r, i) in enumerate(zip(reals, imags, strict=True)):
            index = f"k + {digit * lanes}"
            if rolling_phase:
                if digit % _FOURSTEP_RECURRENCE_INTERVAL == 0:
                    io._compute_phase(f"({index}) * row", step, "fast_trig")
                else:
                    lines.append("    _wr, _wi = _cmul(_wr, _wi, _step_r, _step_i)")
            if io.coalesces_output():
                io.store_pitched(index, "valid", r, i, block, interleaved=True)
            else:
                io.store(index, "valid", r, i, f"_out_{digit}", phase_prepared=rolling_phase)

    packed_forward = cfg.real_boundary == "packed_r2c"
    _emit_stockham_register_stages(lines, spec, cfg, caps, load=load,
                                   store=None if packed_forward else store)
    if packed_forward:
        setup(f"tl.arange(0, {pack})[:, None]", "")
        lines.append(f"    idx = tl.arange(0, {n})[None, :]")
        peer = _gather_register_hermitian(io, caps, f"({n} - idx) % {n}")
        io.store("idx", "valid", "real", "imag", "_out", peer=peer)
    return name, "\n".join(lines) + "\n", params, factors


def _emit_paired_inverse_first_stage(io, shared_index, threads):
    """Reconstruct both mirrored packed values and consume them in radix two."""
    spec, cfg, lines = io.spec, io.cfg, io.lines
    n, half = spec.length, spec.length // 2
    lanes = min(threads, half // 2)
    stripes = half // (2 * lanes)
    start = len(lines)
    lines.extend([
        f"    k = tl.arange(0, {lanes}) + 1",
        *([f"    k += stripe * {lanes}"] if stripes > 1 else []),
        f"    q = {half} - k",
        "    batch = tl.program_id(0).to(tl.int64)",
        "    mask = batch < nbatch",
        "    slot = 0",
    ])
    lines.extend(io.bases("batch"))
    for index, name in (("k", "a"), (f"k + {half}", "b"), ("q", "c"), (f"q + {half}", "d")):
        lines.extend(emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr",
            idx_expr=io.input_index(index), mask_expr="mask", r_var=f"{name}r",
            i_var=f"{name}i", pair_var=f"_{name}",
        ))
    io._real_phase("k")
    lines.extend([
        "    tr, ti = _cmul(ar - dr, ai + di, _wr, _wi)",
        "    ur, ui = _cmul(br - cr, bi + ci, -_wi, _wr)",
        "    kr0, ki0 = ar + dr - ti, ai - di + tr",
        "    kr1, ki1 = br + cr - ui, bi - ci + ur",
        "    qr0, qi0 = br + cr + ui, ci - bi + ur",
        "    qr1, qi1 = ar + dr + ti, di - ai + tr",
    ])
    for name, mask in (("k", "mask"), ("q", "mask & (k != q)")):
        for digit, op in ((0, "+"), (1, "-")):
            ptr_index = shared_index(f"2 * {name} + {digit}", 1, 2)
            for component in "ri":
                ptr = smem_ptr(f"smem_0_{component}", ptr_index)
                lines.append(f"    tl.store({ptr}, {name}{component}0 {op} {name}{component}1, mask={mask})")
    # The first frequency is special. Use real-only DC and Nyquist and
    # the conjugate-paired midpoint of the spectrum.
    end_mask = "mask & (k == 1)"
    io.load("k * 0", end_mask, "zr0", "zi0", "_zero_bin")
    io.load(f"k * 0 + {half}", end_mask, "zr1", "zi1", "_mid_bin")
    for digit, op in ((0, "+"), (1, "-")):
        ptr_index = shared_index(f"k * 0 + {digit}", 1, 2)
        for component in "ri":
            ptr = smem_ptr(f"smem_0_{component}", ptr_index)
            lines.append(f"    tl.store({ptr}, z{component}0 {op} z{component}1, mask={end_mask})")
    if stripes > 1:
        lines[start:] = [f"    for stripe in tl.static_range({stripes}):",
                         *("    " + line for line in lines[start:])]
    lines.append(emit_smem_barrier())


def _emit_paired_forward_tail(io, shared_index, buffer):
    """Consume conjugate radix-two butterflies with one real root per pair."""
    spec, lines = io.spec, io.lines
    half = spec.length // 2
    lines.extend([
        f"    k = tl.arange(0, {half // 2}) + 1",
        "    slot = 0",
        "    batch = tl.program_id(0).to(tl.int64)",
        "    mask = True",
        *io.bases("batch"),
    ])

    def load(index, name, mask):
        for digit in range(2):
            offset = shared_index(f"({index}) + {digit * half}", 1, 2)
            for component in "ri":
                ptr = smem_ptr(f"smem_{buffer}_{component}", offset)
                lines.append(f"    {name}{digit}{component} = tl.load({ptr}, mask={mask}, other=0.0)")

    load("k", "a", "mask")
    load(f"{half} - k", "b", "mask")
    io._real_phase("k")
    lines.extend([
        "    wr, wi = _wr, _wi",
        "    tr, ti = _cmul(wr, wi, wr, wi)",
        "    a1r, a1i = _cmul(a1r, a1i, tr, ti)",
        "    b1r, b1i = _cmul(b1r, b1i, -tr, ti)",
    ])
    io.store("k", "mask", "(a0r + a1r)", "(a0i + a1i)", "_lower",
             peer=("(b0r - b1r)", "(b0i - b1i)"), may_store_dc=False,
             reflected_pair=True, phase_prepared=True)
    lines.append("    _wr, _wi = -wi, -wr")
    io.store(f"{half} - k", f"mask & (k < {half // 2})", "(b0r + b1r)", "(b0i + b1i)", "_upper",
             peer=("(a0r - a1r)", "(a0i - a1i)"), may_store_dc=False,
             reflected_pair=True, phase_prepared=True)
    # At zero residue the DC and midpoint inputs are their own mirrors.
    end = "mask & (k == 1)"
    load("k * 0", "edge", end)
    for index, op, root in ((0, "+", (1, 0)), (half, "-", (0, -1))):
        lines.append(f"    _wr, _wi = {float(root[0])}, {float(root[1])}")
        pair = tuple(f"(edge0{c} {op} edge1{c})" for c in "ri")
        io.store(f"k * 0 + {index}", end, *pair, "_edge",
                 peer=pair, may_store_dc=index == 0, phase_prepared=True)


def _emit_indexed_stockham_exchange(lines, length, pack, radix, span, previous_interleaved,
                                     frequencies, slots, valid, padded_bank=0, digit_major=False):
    """Gather the next butterfly's inputs from the preceding codelet bank.

    Invert the Stockham store index to identify the producer lane and the
    digit within that lane. The compiler materializes the indexed exchange
    in shared memory when the permutation crosses physical waves.
    """
    lanes = next_power_of_two(length // radix)
    digits = next_power_of_two(radix)
    producer = f"(({frequencies}) // {radix * span}) * {span} + ({frequencies}) % {span}"
    lane = f"({producer}) * {pack} + ({slots})" if previous_interleaved else (
        f"({slots}) * {lanes} + ({producer})"
    )
    digit = f"(({frequencies}) // {span}) % {radix}"
    index = f"({digit}) * {pack * lanes} + ({lane})" if digit_major else f"({lane}) * {digits} + ({digit})"
    lines.append(f"    _exchange_idx = tl.where({valid}, {index}, 0).to(tl.int32)")
    if padded_bank:
        lines.append(f"    _exchange_idx = tl.reshape(_exchange_idx, ({padded_bank},))")
    for component in "ri":
        lines.append(f"    _gather_{component} = tl.gather(_stockham_{component}, _exchange_idx, 0)")


def _emit_coop_smem_leaf(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Run each Stockham butterfly on one lane and exchange stages within the CTA."""
    n, pack = spec.length, cfg.leaf_pack
    factors = cfg.stage_radices or cooperative_radices(
        n, cooperative_radix_limit(caps, spec),
        fused=cfg.io_layout != "contiguous" or cfg.real_boundary != "none",
    )
    if ((cfg.io_layout in FOURSTEP_ROW_LAYOUTS and cfg.reverse_fourstep_axis in ("row", "both"))
            or (cfg.io_layout in FOURSTEP_COL_LAYOUTS and cfg.reverse_fourstep_axis in ("column", "both"))):
        factors = factors[::-1]
    indexed_crt = cfg.exchange == "indexed_smem" and cooperative_pfa_active(factors, cfg)
    pfa = cfg.exchange != "indexed_smem" and cooperative_pfa_active(factors, cfg)
    phase_stride = _fourstep_recurrence_stride(spec, cfg, factors)
    reuse_table = (cfg.reuse_fourstep_table and cfg.io_layout in FOURSTEP_ROW_LAYOUTS
                   and cfg.fourstep_twiddle == "table")
    phase_recurrence = (
        cfg.io_layout == "fourstep_row" and cfg.fourstep_twiddle == "fast_trig"
        and not pfa and caps.warp_size > 32 and cfg.io_mode == "packed_u64"
        and n >= 8 * caps.warp_size and pack * spec.complex_bytes >= 64
    )
    ftag = "x".join(str(r) for r in factors)
    indexed = cfg.exchange == "indexed_smem"
    digit_major = indexed and resident_stockham_digit_major(spec)
    layout = "_indexed" if indexed else "_b1" if cfg.smem_buffers == 1 else ""
    if digit_major:
        layout += "_digit_major"
    if indexed_crt:
        layout += "_crt"
    if cfg.swizzle_smem:
        layout += "_swizzle"
    fold_banks = (
        cfg.swizzle_smem and cfg.io_layout == "contiguous" and n > MAX_POWER2_LEAF_LENGTH
        and not (spec.input_axis or spec.output_axis) and caps.warp_size > 32
        and cfg.io_mode == "packed_u64" and cfg.real_boundary == "none"
        and cfg.twiddle_mode == "table_recurrence"
    )
    mixed_inverse_banks = (
        cfg.io_layout == "contiguous" and cfg.stage_radices and not is_power_of_two(n)
        and not (spec.input_axis or spec.output_axis) and cfg.io_mode == "packed_u64"
        and cfg.real_boundary == "c2r_direct" and caps.warp_size > 32 and pack > 1
    )
    paired_forward = (
        cfg.real_boundary == "packed_r2c" and cfg.io_layout == "contiguous"
        and not (spec.input_axis or spec.output_axis) and pack == 1
        and cfg.io_mode == "packed_u64"
        and (cfg.twiddle_mode == "table_recurrence"
             or (cfg.twiddle_mode == "fast_trig" and cfg.smem_buffers == 2
                 and 4 * caps.warp_size < n <= 8 * caps.warp_size))
        and cfg.swizzle_smem and caps.warp_size >= 64 and factors[-1] == 2
        and cfg.real_pair_exchange == "smem" and spec.batch_hint >= 2 * caps.multiprocessor_count
    )
    # The CTA owns a complete row, so bounds on a wide binary leaf can be
    # enforced once before its shared-memory exchanges.
    uniform_batch = (
        cfg.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
        and pack == 1 and cfg.io_mode == "packed_u64" and caps.warp_size >= 64
        and n >= 8 * caps.warp_size and spec.batch_hint >= 2 * caps.multiprocessor_count
        and (cfg.real_boundary == "packed_r2c"
             or (cfg.real_boundary == "none" and n > MAX_POWER2_LEAF_LENGTH and is_power_of_two(n)))
    )
    if uniform_batch:
        layout += "_uniform_batch"
    if paired_forward:
        layout += "_paired_tail"
    phase_ladder = (
        cfg.real_boundary in ("packed_r2c", "packed_c2r") and cfg.io_layout == "contiguous"
        and n > MAX_POWER2_LEAF_LENGTH and not (spec.input_axis or spec.output_axis)
        and cfg.io_mode == "packed_u64" and cfg.twiddle_mode == "fast_trig" and caps.warp_size > 32
    )
    wide_real_stripes = (phase_ladder and cfg.real_boundary == "packed_c2r"
                         and factors[0] <= 4 < max(factors))
    paired_inverse = wide_real_stripes and factors[0] == 2 and cfg.leaf_pack == 1
    short_phase_ladder = (
        cfg.real_boundary == "packed_r2c" and cfg.smem_buffers == 2
        and cfg.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
        and cfg.twiddle_mode == "fast_trig" and caps.warp_size > 32
    )
    if fold_banks or mixed_inverse_banks:
        layout += "_fold_banks"
    if phase_ladder or short_phase_ladder:
        layout += "_phase_ladder"
    if wide_real_stripes:
        layout += "_stripes"
    if paired_inverse:
        layout += "_paired_input_fold_banks"
    reflected_pair = (
        phase_ladder and cfg.real_boundary == "packed_r2c" and cfg.real_pair_exchange == "smem"
        and spec.batch_hint >= 2 * caps.multiprocessor_count
    )
    if reflected_pair:
        layout += "_paired_output"
    if reuse_table:
        layout += "_reuse"
    if phase_recurrence:
        layout += "_phase_recurrence"
    name = (
        f"v2_coop_smem_{spec.direction}_n{n}_f{ftag}_p{pack}_"
        f"{cfg.io_mode}_{cfg.twiddle_mode}{layout}_{spec.dtype_suffix}"
    )
    recurrence = cfg.twiddle_mode == "table_recurrence"
    use_table = not (pfa or indexed_crt) and cfg.twiddle_mode in ("table", "table_recurrence") and len(factors) > 1
    params = _leaf_parameters(spec, cfg, use_table)

    pitch = cooperative_smem_pitch(spec, pack)
    allocation_size = pack * next_power_of_two(n)
    pair_in_wave = cfg.real_pair_exchange == "wave"
    unpack = cfg.real_boundary == "packed_r2c" and not (pair_in_wave or paired_forward)
    buffer_count = 0 if indexed else min(cfg.smem_buffers, len(factors) - 1 + unpack)
    transpose_row = cfg.swizzle_smem and not is_power_of_two(n)
    skew_columns = (
        cfg.io_layout == "fourstep_col" and cfg.swizzle_smem and is_power_of_two(n)
        and caps.warp_size > 32 and caps.supports_fast_trig and cfg.io_mode == "packed_u64"
        and n >= 8 * caps.warp_size and pack * spec.complex_bytes >= 64
    )
    if skew_columns:
        name += "_skew_slots"
    lines = ["@triton.jit", f"def {name}({', '.join(params)}):"]
    if uniform_batch or paired_forward:
        lines.extend(["    if tl.program_id(0) >= nbatch:", "        return"])
    io = _LeafIO(spec, cfg, lines)
    for buf in range(buffer_count):
        for component in ("r", "i"):
            lines.append(emit_smem_alloc(f"smem_{buf}_{component}", allocation_size, spec.real_dtype_str))

    strided_plane = (
        (spec.input_axis and spec.input_axis.transposed) or
        (spec.output_axis and spec.output_axis.transposed)
    ) and cfg.io_layout == "contiguous"

    def shared_index(index: str, span: int, radix: int) -> str:
        if paired_forward or paired_inverse:
            index = f"(({index}) ^ (({index}) // {caps.warp_size // 4}))"
        elif fold_banks or mixed_inverse_banks:
            # Fold the bank-line number into the lane index on every edge.
            # This permutation is bijective over the power-of-two tile.
            index = f"(({index}) ^ (({index}) // {caps.warp_size // 2}))"
        elif cfg.swizzle_smem and not transpose_row:
            # Fold the butterfly group into the low bits to spread stride-radix writes.
            index = f"(({index}) ^ ((({index}) // {span * radix}) % {radix}))"
        if cfg.io_layout in FOURSTEP_ROW_LAYOUTS:
            return f"({index}) * {pack} + slot"
        if skew_columns or (strided_plane and pack > 1 and is_power_of_two(n)):
            # Neighboring FFTs occupy different banks when the output
            # interleaves their lanes after reading a slot-major tile.
            bank_skew = min(pitch // pack, max(1, 256 // spec.complex_bytes // pack))
            index = f"(({index}) ^ (slot * {bank_skew}))"
        return f"slot * {pitch} + {index}"

    def transposed_index(column: str, lane: str) -> str:
        width = n // factors[0]
        # A cyclic shift preserves the tile extent while avoiding an even
        # column stride across banks at the reader.
        if width % 2 == 0:
            lane = f"(({lane}) + ({column})) % {width}"
        return f"(({column}) * {width} + ({lane})) * {pack} + slot"

    if spec.single_outer_batch:
        rows = spec.n2 if cfg.io_layout in FOURSTEP_ROW_LAYOUTS else spec.n1
        batch_bound = str(rows // 2 + 1 if spec.fold_hermitian_rows and cfg.io_layout == "fourstep_hermitian_row" else rows)
    else:
        batch_bound = "nbatch"
    group_outer = _fourstep_outer_pack(spec, cfg) > 1
    span = 1
    previous_interleaved = False
    # CRT coefficients reconstruct natural frequency order after the
    # two independent, coprime DFTs.
    if pfa:
        a, b = factors
        stride_a = b * pow(b, -1, a)
        stride_b = a * pow(a, -1, b)
    for stage, radix in enumerate(factors):
        first, last = stage == 0, stage == len(factors) - 1
        if last and paired_forward:
            _emit_paired_forward_tail(io, shared_index, (stage - 1) % buffer_count)
            break
        if first and paired_inverse:
            _emit_paired_inverse_first_stage(io, shared_index, cfg.num_warps * caps.warp_size)
            span *= radix
            continue
        m = n // radix
        # Hold the same lane count across a short initial or terminal
        # codelet. The stripes only read or only write the shared tile.
        stripe_edge = (fold_banks and last) or (wide_real_stripes and (first or last))
        lanes = n // max(factors) if stripe_edge else next_power_of_two(m)
        stripes = m // lanes if stripe_edge else 1
        stripe_start = len(lines)
        strided_edge = ((first and spec.input_axis and spec.input_axis.transposed) or
                        (last and spec.output_axis and spec.output_axis.transposed))
        inner_first = strided_edge or (
            not group_outer and (cfg.io_layout in FOURSTEP_ROW_LAYOUTS or
                                 (last and cfg.io_layout in FOURSTEP_COL_LAYOUTS))
        )
        slot = f"lane % {pack}" if inner_first else f"lane // {lanes}"
        k = f"lane // {pack}" if inner_first else f"lane % {lanes}"
        lines.extend([
            f"    lane = tl.arange(0, {pack * lanes})",
            f"    slot = {slot}",
            f"    k = {k}",
            *([f"    k += stripe * {lanes}"] if stripes > 1 else []),
            f"    j = k % {span}",
        ])
        if group_outer:
            lines.extend([
                "    batch = tl.program_id(0).to(tl.int64)",
                f"    outer = tl.program_id(1).to(tl.int64) * {pack} + slot",
                f"    mask = (outer < nbatch) & (k < {m})",
            ])
        else:
            lines.extend([
                f"    batch = tl.program_id(0).to(tl.int64) * {pack} + slot",
                f"    mask = k < {m}" if uniform_batch else f"    mask = (batch < {batch_bound}) & (k < {m})",
            ])
        if first or last:
            lines.extend(io.bases("batch"))
        if pfa and last:
            lines.append(f"    frequency = (k * {stride_a}) % {n}")
        if indexed_crt and first:
            # In the producer's order, successive digits divide the
            # remaining span. Map those digits to CRT input residues.
            remaining = m
            residue_terms = []
            for factor in factors[1:]:
                remaining //= factor
                residue_terms.append(f"(k // {remaining} % {factor}) * {n // factor}")
            lines.append(f"    _input_residue = ({' + '.join(residue_terms)}) % {n}")
        if indexed_crt and last:
            # The output digits now grow from least significant to most
            # significant. Reconstruct their natural frequency.
            output_span = 1
            residue_terms = []
            for factor in factors[:-1]:
                multiplier = (n // factor) * pow(n // factor, -1, factor)
                residue_terms.append(f"(k // {output_span} % {factor}) * {multiplier}")
                output_span *= factor
            lines.append(f"    _output_residue = ({' + '.join(residue_terms)}) % {n}")
            crt_step = (n // radix) * pow(n // radix, -1, radix)
        if indexed and not first:
            # Gather a complete padded bank in one operation per component.
            # A single gather lets the compiler share its materialization
            # across all digits of the consuming butterfly.
            digits = next_power_of_two(radix)
            lines.extend([
                f"    _digit = tl.arange(0, {digits})[None, :]",
                f"    _frequency = k[:, None] + _digit * {m}",
                f"    _gather_valid = (k[:, None] < {m}) & (_digit < {radix})",
                f"    _gather_slot = slot[:, None]",
            ])
            prev_radix = factors[stage - 1]
            _emit_indexed_stockham_exchange(lines, n, pack, prev_radix, span // prev_radix,
                                             previous_interleaved, "_frequency", "_gather_slot",
                                             "_gather_valid", pack * lanes * digits, digit_major)
            dims = (pack * lanes, *((2,) * (digits.bit_length() - 1)))
            for component in "ri":
                source = f"_gather_{component}"
                lines.append(f"    {source} = tl.reshape({source}, {dims})")
                _split_register_bank(lines, source, [f"{component}{d}" for d in range(digits)])
        # Keep only the base root and the current power in large FP64
        # butterflies. Exact table entries bound the short dependency chains.
        short_recurrence = (spec.dtype == "complex128" and caps.warp_size >= 64
                            and cfg.io_layout != "contiguous" and radix >= 16)
        for d in range(radix):
            src = f"k + {d * m}"
            if indexed_crt and first:
                residue = f"_input_residue + {d * m}"
                src = f"tl.where(({residue}) < {n}, {residue}, ({residue}) - {n})"
            if pfa and first:
                residue = f"k * {radix} + {d * m}"
                src = f"tl.where(({residue}) < {n}, {residue}, ({residue}) - {n})"
            if first:
                io.load(src, "mask", f"r{d}", f"i{d}", f"_in_{d}")
            elif not indexed:
                prev_radix = factors[stage - 1]
                src_index = (transposed_index("k", str(d)) if transpose_row else
                             shared_index(src, span // prev_radix, prev_radix))
                for component in ("r", "i"):
                    ptr = smem_ptr(f"smem_{(stage - 1) % buffer_count}_{component}", src_index)
                    lines.append(f"    {component}{d} = tl.load({ptr}, mask=mask, other=0.0)")
            if not (pfa or indexed_crt) and d > 0 and span > 1:
                if phase_ladder or short_phase_ladder:
                    if d == 1:
                        _emit_stockham_twiddle(lines, spec, cfg, radix, span, d)
                        lines.append("    wr1, wi1 = _w1r, _w1i")
                    else:
                        a = d // 2
                        lines.append(f"    wr{d}, wi{d} = _cmul(wr{a}, wi{a}, wr{d-a}, wi{d-a})")
                        lines.append(f"    r{d}, i{d} = _cmul(r{d}, i{d}, wr{d}, wi{d})")
                elif recurrence:
                    if d == 1 or (short_recurrence and (d - 1) % 8 == 0):
                        lines.extend(emit_complex_load(
                            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="roots_ptr",
                            idx_expr=_root_index(spec, cfg, f"j * {d * (n // (radix * span))}"),
                            mask_expr="mask", r_var=f"wr{d}", i_var=f"wi{d}", pair_var="_tw",
                        ))
                    else:
                        a, b = (1, d - 1) if short_recurrence else (d // 2, d - d // 2)
                        lines.append(f"    wr{d}, wi{d} = _cmul(wr{a}, wi{a}, wr{b}, wi{b})")
                    lines.append(f"    r{d}, i{d} = _cmul(r{d}, i{d}, wr{d}, wi{d})")
                else:
                    _emit_stockham_twiddle(lines, spec, cfg, radix, span, d)
        if buffer_count == 1 and not first and (not last or unpack):
            # Every lane must finish reading before any lane overwrites the shared buffer.
            lines.append(emit_smem_barrier())
        lines.extend(emit_codelet_call(
            "    ", radix, spec.direction, [f"r{d}" for d in range(radix)], [f"i{d}" for d in range(radix)],
        ))
        lines.append(f"    dst = {radix} * k - {radix - 1} * j")
        if pair_in_wave and last:
            # For a nonzero residue j, -(j + d*span) has residue span-j
            # and quotient radix-1-d. At j=0 the partner stays in this lane.
            lines.append(f"    peer_lane = slot * {lanes} + ({span} - j) % {span}")
        phase_prepared = last and (phase_stride != 0 or reuse_table or phase_recurrence)
        if last and phase_recurrence:
            phase_scale = _sign(spec.direction) * math.tau / (spec.n1 * spec.n2)
            io._compute_phase(f"batch * {span}", phase_scale, "fast_trig")
            lines.append("    _step_r, _step_i = _wr, _wi")
        elif phase_prepared:
            step_index = (stride_b if pfa else span) * spec.n2 if reuse_table else 0
            # The grouped grid assigns a valid inner line to the whole CTA.
            # Its shared phase anchors are scalar even when some outer lanes are masked.
            phase_mask = None if group_outer else "mask"
            io._load_phase("twiddle_ptr", f"{step_index} + batch", phase_mask, "_step_r", "_step_i")
            if pfa:
                wrap_index = (n - stride_b) * spec.n2 if reuse_table else spec.n2
                io._load_phase("twiddle_ptr", f"{wrap_index} + batch", phase_mask, "_wrap_r", "_wrap_i")
                if reuse_table:
                    lines.append("    _wrap_i = -_wrap_i")
        for d in range(radix):
            index = f"dst + {d * span}"
            if indexed_crt and last:
                residue = f"_output_residue + {d * crt_step % n}"
                index = f"tl.where(({residue}) < {n}, {residue}, ({residue}) - {n})"
            if pfa and last:
                residue = f"frequency + {d * stride_b % n}"
                index = f"tl.where(({residue}) < {n}, {residue}, ({residue}) - {n})"
            if last and not unpack:
                if phase_prepared:
                    interval = _FOURSTEP_RECURRENCE_INTERVAL
                    if pfa:
                        lines.append(f"    phase_index = {index}")
                        index = "phase_index"
                    if d % interval == 0 and phase_recurrence:
                        io._compute_phase(f"({index}).to(tl.int64) * batch", phase_scale, "fast_trig")
                    elif d % interval == 0:
                        base = 1 + int(pfa) + (d // interval) * phase_stride
                        anchor = index if reuse_table else f"{base} + j"
                        io._load_phase("twiddle_ptr", f"({anchor}) * {spec.n2} + batch",
                                       "mask", "_wr", "_wi")
                    elif pfa:
                        lines.extend([
                            "    phase_wrapped = phase_index < phase_prev",
                            "    _sr = tl.where(phase_wrapped, _wrap_r, _step_r)",
                            "    _si = tl.where(phase_wrapped, _wrap_i, _step_i)",
                            "    _wr, _wi = _cmul(_wr, _wi, _sr, _si)",
                        ])
                    else:
                        lines.append("    _wr, _wi = _cmul(_wr, _wi, _step_r, _step_i)")
                    if pfa and d + 1 < radix and (d + 1) % interval:
                        lines.append("    phase_prev = phase_index")
                peer = None
                if pair_in_wave:
                    mirrored = radix - 1 - d
                    same_lane = (-d) % radix
                    for c in "ri":
                        lines.append(
                            f"    peer_{c} = tl.where(j == 0, {c}{same_lane}, "
                            f"tl.gather({c}{mirrored}, peer_lane, axis=0))"
                        )
                    peer = ("peer_r", "peer_i")
                if io.coalesces_output():
                    io.store_pitched(index, "mask", f"r{d}", f"i{d}", lanes, interleaved=inner_first)
                else:
                    io.store(index, "mask", f"r{d}", f"i{d}", f"_out_{d}", row="batch",
                             peer=peer, may_store_dc=(d == 0), phase_prepared=phase_prepared)
            elif not indexed:
                dst_index = transposed_index(str(d), "k") if transpose_row else shared_index(index, span, radix)
                for component in ("r", "i"):
                    ptr = smem_ptr(f"smem_{stage % buffer_count}_{component}", dst_index)
                    lines.append(f"    tl.store({ptr}, {component}{d}, mask=mask)")
        if stripes > 1:
            lines[stripe_start:] = [f"    for stripe in tl.static_range({stripes}):",
                                    *("    " + line for line in lines[stripe_start:])]
        if not last or unpack:
            if indexed:
                digits = next_power_of_two(radix)
                for component in "ri":
                    values = [f"{component}{d}" for d in range(radix)]
                    values.extend([f"tl.zeros_like({component}0)"] * (digits - radix))
                    joined = _join_register_bank(values)
                    if digit_major:
                        # Consecutive producer lanes store the same output
                        # digit into consecutive shared-memory addresses.
                        joined = f"tl.trans(tl.reshape({joined}, ({pack * lanes}, {digits})))"
                    lines.append(f"    _stockham_{component} = tl.reshape({joined}, ({digits * pack * lanes},))")
            else:
                lines.append(emit_smem_barrier())
        previous_interleaved = inner_first
        span *= radix
    if unpack:
        width = pitch // 2 if reflected_pair else pitch
        strided_output = spec.output_axis and spec.output_axis.transposed
        slot = f"lane % {pack}" if strided_output else f"lane // {width}"
        idx = f"lane // {pack}" if strided_output else f"lane % {width}"
        if reflected_pair:
            # The midpoint is its own peer. Process it with the lower half
            # and leave DC and Nyquist to the co-located zero-frequency lane.
            idx = f"({idx}) + 1"
        lines.extend([
            f"    lane = tl.arange(0, {pack * width})",
            f"    slot = {slot}",
            f"    idx = {idx}",
            f"    batch = tl.program_id(0).to(tl.int64) * {pack} + slot",
            f"    mask = idx < {n}" if uniform_batch else f"    mask = (batch < nbatch) & (idx < {n})",
        ])
        lines.extend(io.bases("batch"))
        for k, index in (("z", "idx"), ("p", f"({n} - idx) % {n}")):
            if indexed:
                _emit_indexed_stockham_exchange(lines, n, pack, factors[-1], span // factors[-1],
                                                 previous_interleaved, index, "slot", f"idx < {n}")
                lines.extend(f"    {k}{component} = _gather_{component}" for component in "ri")
                continue
            src = shared_index(index, span // factors[-1], factors[-1])
            for component in ("r", "i"):
                ptr = smem_ptr(f"smem_{(len(factors) - 1) % buffer_count}_{component}", src)
                lines.append(f"    {k}{component} = tl.load({ptr}, mask=mask, other=0.0)")
        io.store("idx", "mask", "zr", "zi", "_out", row="batch", peer=("pr", "pi"),
                 reflected_pair=reflected_pair)
        if reflected_pair:
            src = shared_index("idx * 0", span // factors[-1], factors[-1])
            for component in "ri":
                ptr = smem_ptr(f"smem_{(len(factors) - 1) % buffer_count}_{component}", src)
                lines.append(f"    dc_{component} = tl.load({ptr}, mask=mask & (idx == 1), other=0.0)")
            io.store("0", "mask & (idx == 1)", "dc_r", "dc_i", "_dc", row="batch", peer=("dc_r", "dc_i"))
    return name, "\n".join(lines) + "\n", params, factors


def _fourstep_column_tile(spec: TransformSpec, cfg: OptimizationConfig) -> tuple[int, int, int, int]:
    butterflies = spec.n2 // spec.stage_radix
    cols = min(128 // spec.complex_bytes, cfg.block_size, next_power_of_two(butterflies))
    rows = cfg.block_size // cols
    return rows, cols, (spec.n1 + rows - 1) // rows, (butterflies + cols - 1) // cols


def _emit_stockham_stage(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Universal Stockham stage for arbitrary length N and supported radix."""
    n = spec.length
    radix = spec.stage_radix
    span = spec.stage_span
    block = cfg.block_size
    m = n // radix
    use_table = cfg.twiddle_mode == "table"
    vector = cfg.io_mode == "vector_interleaved"
    io_mode = "interleaved_pair" if vector else cfg.io_mode

    params = ["in_ptr", "out_ptr"]
    if use_table:
        params.append("roots_ptr")
    params.extend(["nbatch", "in_dist", "out_dist"])

    name = (
        f"v2_stockham_{spec.direction}_n{n}_r{radix}_s{span}_b{block}_"
        f"{cfg.io_mode}_{cfg.twiddle_mode}_{spec.dtype_suffix}"
    )
    if spec.n1:
        name += f"_fourstep_col_{spec.n1}x{spec.n2}"
        # The fused row pass writes k1-major tiles. Rotate the first
        # column stage's intermediate so subsequent stages read and
        # write neighboring k1 frequencies.
        butterflies = spec.n2 // radix
        indices = [
            f"    q = (index % {m}).to(tl.int32)",
            f"    k1 = q % {spec.n1}",
            f"    k = q // {spec.n1}",
        ]
    else:
        butterflies = m
        indices = [f"    k = (index % {m}).to(tl.int32)" if vector else f"    k = index % {m}"]

    launch = [
        f"    index = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
        f"    mask = index < nbatch.to(tl.int64) * {m}",
        f"    batch = index // {m}",
        *indices,
    ]
    if spec.n1 and span == 1:
        rows, cols, row_tiles, col_tiles = _fourstep_column_tile(spec, cfg)
        tiles = row_tiles * col_tiles
        launch = [
            f"    batch = (tl.program_id(0) // {tiles}).to(tl.int64)",
            f"    tile = tl.program_id(0) % {tiles}",
            f"    lane = tl.arange(0, {block})",
            f"    k1 = tile // {col_tiles} * {rows} + lane // {cols}",
            f"    k = tile % {col_tiles} * {cols} + lane % {cols}",
            f"    mask = (batch < nbatch) & (k1 < {spec.n1}) & (k < {butterflies})",
        ]
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        *launch,
        f"    j = k % {span}",
        "    in_base = batch * in_dist",
        "    out_base = batch * out_dist",
    ]
    first = span == 1
    last = radix * span == n
    inverse = spec.direction == "inverse"
    pitched = spec.input_axis or spec.output_axis
    if pitched:
        lines.extend(_LeafIO(spec, cfg, lines).bases("batch"))
    for d in range(radix):
        index = f"k + {d * butterflies}"
        if spec.stockham_real and first:
            lines.append(f"    src = {index}")
            index = "src"
            if inverse:
                lines.append(f"    mirror = src > {n // 2}")
                lines.append(f"    src = tl.where(mirror, {n} - src, src)")
        src = f"in_base + {spec.input_axis.offset(index) if spec.input_axis else index}"
        if spec.stockham_real and first and not inverse:
            lines.extend([f"    r{d} = tl.load(in_ptr + {src}, mask=mask, other=0.0)",
                          f"    i{d} = tl.zeros(r{d}.shape, dtype={spec.real_dtype_str})"])
        else:
            if spec.n1:
                src = (f"in_base + k1 * {spec.n2} + {index}" if first
                       else f"in_base + ({index}) * {spec.n1} + k1")
            elif not pitched and not spec.stockham_real:
                src = f"in_base + k + {d * m}"
            lines.extend(
                emit_complex_load(
                    "    ",
                    io_mode=io_mode,
                    dtype=spec.dtype,
                    ptr_expr="in_ptr",
                    idx_expr=src,
                    mask_expr="mask",
                    r_var=f"r{d}",
                    i_var=f"i{d}",
                    pair_var=f"_in_p_{d}",
                )
            )
            if spec.stockham_real and first and inverse:
                endpoints = "src == 0" if n % 2 else f"(src == 0) | (src == {n // 2})"
                lines.append(f"    i{d} = tl.where({endpoints}, 0.0, tl.where(mirror, -i{d}, i{d}))")
        if d > 0 and span > 1:
            _emit_stockham_twiddle(lines, spec, cfg, radix, span, d)

    lines.extend(
        emit_codelet_call(
            "    ",
            radix,
            spec.direction,
            [f"r{d}" for d in range(radix)],
            [f"i{d}" for d in range(radix)],
        )
    )
    if pitched or spec.stockham_real or spec.n1:
        lines.append(f"    dst = {radix} * k - {radix - 1} * j")
    else:
        lines.append(f"    dst = out_base + {radix} * k - {radix - 1} * j")
    for d in range(radix):
        index = f"dst + {d * span}"
        dst = index
        mask = "mask"
        if spec.n1:
            dst = f"out_base + ({index}) * {spec.n1} + k1"
        elif pitched or spec.stockham_real:
            dst = f"out_base + {spec.output_axis.offset(index) if spec.output_axis else index}"
        if spec.stockham_real and last:
            if inverse:
                lines.append(f"    tl.store(out_ptr + {dst}, r{d}, mask=mask)")
                continue
            mask = f"mask & (({index}) <= {n // 2})"
            endpoints = f"({index}) == 0"
            if n % 2 == 0:
                endpoints = f"({endpoints}) | (({index}) == {n // 2})"
            lines.append(f"    i{d} = tl.where({endpoints}, 0.0, i{d})")
        lines.extend(
            emit_complex_store(
                "    ",
                io_mode=io_mode,
                dtype=spec.dtype,
                ptr_expr="out_ptr",
                idx_expr=dst,
                mask_expr=mask,
                r_expr=f"r{d}",
                i_expr=f"i{d}",
                tmp_prefix=f"_out_{d}",
            )
        )
    return name, "\n".join(lines) + "\n", params, (radix,)


def _emit_direct_dft(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Universal self-contained Direct DFT (works for any small/prime N)."""
    n = spec.length
    block = max(16, next_power_of_two(n))
    sign = _sign(spec.direction)
    acc_dtype = spec.real_dtype_str
    step = _fmt_float(sign * 2.0 * math.pi / n)
    phase = phase_angle(f"(j * k) % {n}", step, spec.dtype)
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    name = f"v2_direct_dft_{spec.direction}_n{n}_b{block}_{spec.dtype_suffix}"

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        "    row = tl.program_id(0).to(tl.int64)",
        "    if row >= nbatch:",
        "        return",
        f"    k = tl.arange(0, {block})",
        f"    k_mask = k < {n}",
        f"    acc_r = tl.zeros(({block},), dtype={acc_dtype})",
        f"    acc_i = tl.zeros(({block},), dtype={acc_dtype})",
    ]
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())
    input_index = io.input_index("j") if spec.input_axis else "in_base + j"
    lines.extend([
        f"    for j in range(0, {n}):",
        f"        xr = tl.load(in_ptr + ({input_index}) * 2)",
        f"        xi = tl.load(in_ptr + ({input_index}) * 2 + 1)",
        f"        angle = {phase}",
    ])
    lines.extend(
        emit_trig(
            "        ",
            twiddle_mode=cfg.twiddle_mode,
            dtype=spec.dtype,
            angle_expr="angle",
            cos_var="wr",
            sin_var="wi",
        )
    )
    lines.extend(
        [
            "        acc_r = acc_r + (xr * wr - xi * wi)",
            "        acc_i = acc_i + (xr * wi + xi * wr)",
        ]
    )
    lines.extend(
        emit_complex_store(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="out_ptr",
            idx_expr=io.output_index("k") if spec.output_axis else "out_base + k",
            mask_expr="k_mask",
            r_expr="acc_r",
            i_expr="acc_i",
            tmp_prefix="_out",
        )
    )
    return name, "\n".join(lines) + "\n", params, ()


def _emit_four_step_twiddle_transpose(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Tiled 2D transpose ``(n1, n2) -> (n2, n1)`` with optional fused FourStep twiddle."""
    if spec.tiled_transpose:
        return _emit_cyclic_transpose(spec, cfg, spec.n1, spec.n2)
    n1 = spec.n1
    n2 = spec.n2
    tile = cfg.tile_size
    io_mode = cfg.io_mode
    if io_mode == "scalar" and spec.dtype == "complex64" and (n1 % tile or n2 % tile):
        # Move complete complex samples through masked edge tiles. Separate
        # component transfers can lower to different physical tile layouts.
        io_mode = "interleaved_pair"
    sign = _sign(spec.direction)
    n_total = n1 * n2
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    tw_tag = f"tw_{spec.direction}" if spec.apply_twiddle else "plain"
    name = f"v2_transpose2d_{tw_tag}_{n1}x{n2}_t{tile}_{cfg.io_mode}_{spec.dtype_suffix}"

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    r = tl.program_id(0).to(tl.int64) * {tile} + tl.arange(0, {tile})[:, None]",
        f"    c = tl.program_id(1).to(tl.int64) * {tile} + tl.arange(0, {tile})[None, :]",
        "    batch = tl.program_id(2).to(tl.int64)",
        f"    mask = (batch < nbatch) & (r < {n1}) & (c < {n2})",
        f"    src_idx = batch * in_dist + r * {n2} + c",
    ]
    if io_mode == "vector_interleaved":
        lines.extend([
            f"    lanes = tl.arange(0, {2 * tile})[None, :]",
            f"    col_lane = tl.program_id(1) * {2 * tile} + lanes",
            f"    src = 2 * (batch * in_dist + r * {n2}) + col_lane",
            f"    src_mask = (batch < nbatch) & (r < {n1}) & (col_lane < {2 * n2})",
            "    raw = tl.load(in_ptr + src, mask=src_mask, other=0.0)",
            f"    pairs = tl.reshape(raw, ({tile}, {tile}, 2))",
        ])
        if spec.apply_twiddle:
            step = _fmt_float(sign * math.tau / n_total)
            lines.append("    xr, xi = tl.split(pairs)")
            lines.extend(emit_trig(
                "    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
                angle_expr=phase_angle("r * c", step, spec.dtype), cos_var="_wr", sin_var="_wi",
            ))
            lines.extend(["    xr, xi = _cmul(xr, xi, _wr, _wi)", "    pairs = tl.join(xr, xi)"])
        lines.extend([
            f"    row_lane = tl.program_id(0) * {2 * tile} + lanes",
            f"    dst = 2 * (batch * out_dist + tl.trans(c) * {n1}) + row_lane",
            f"    dst_mask = (batch < nbatch) & (tl.trans(c) < {n2}) & (row_lane < {2 * n1})",
            f"    exchanged = tl.reshape(tl.permute(pairs, (1, 0, 2)), ({tile}, {2 * tile}))",
            "    tl.store(out_ptr + dst, exchanged, mask=dst_mask)",
        ])
        return name, "\n".join(lines) + "\n", params, ()
    lines.extend(
        emit_complex_load(
            "    ",
            io_mode=io_mode,
            dtype=spec.dtype,
            ptr_expr="in_ptr",
            idx_expr="src_idx",
            mask_expr="mask",
            r_var="xr",
            i_var="xi",
            pair_var="_in_pair",
        )
    )
    if spec.apply_twiddle:
        step = _fmt_float(sign * 2.0 * math.pi / n_total)
        phase = phase_angle("r * c", step, spec.dtype)
        lines.append(f"    _angle = {phase}")
        lines.extend(
            emit_trig(
                "    ",
                twiddle_mode=cfg.twiddle_mode,
                dtype=spec.dtype,
                angle_expr="_angle",
                cos_var="_wr",
                sin_var="_wi",
            )
        )
        lines.append("    xr, xi = _cmul(xr, xi, _wr, _wi)")
    lines.extend(
        [
            "    tr = tl.trans(xr)",
            "    ti = tl.trans(xi)",
            f"    out_r = tl.program_id(1).to(tl.int64) * {tile} + tl.arange(0, {tile})[:, None]",
            f"    out_c = tl.program_id(0).to(tl.int64) * {tile} + tl.arange(0, {tile})[None, :]",
            f"    out_mask = (batch < nbatch) & (out_r < {n2}) & (out_c < {n1})",
            f"    dst_idx = batch * out_dist + out_r * {n1} + out_c",
        ]
    )
    lines.extend(
        emit_complex_store(
            "    ",
            io_mode=io_mode,
            dtype=spec.dtype,
            ptr_expr="out_ptr",
            idx_expr="dst_idx",
            mask_expr="out_mask",
            r_expr="tr",
            i_expr="ti",
            tmp_prefix="_out",
        )
    )
    return name, "\n".join(lines) + "\n", params, ()


def _emit_transpose3d(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Universal 3D axis permutation kernel for arbitrary (n0, n1, n2) and perm."""
    n0, n1, n2 = spec.n0, spec.n1, spec.n2
    perm = spec.perm
    if spec.tiled_transpose:
        if perm == "210":
            return _emit_cyclic_transpose(spec, cfg, n0, n2, slices=n1)
        rows, cols = (n0 * n1, n2) if perm == "201" else (n0, n1 * n2)
        return _emit_cyclic_transpose(spec, cfg, rows, cols, vector=not caps.is_simt)
    p0, p1, p2 = int(perm[0]), int(perm[1]), int(perm[2])
    dims = (n0, n1, n2)
    out_dims = (dims[p0], dims[p1], dims[p2])
    total = n0 * n1 * n2
    block = cfg.block_size
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    name = f"v2_transpose3d_{perm}_{n0}x{n1}x{n2}_b{block}_{cfg.io_mode}_{spec.dtype_suffix}"

    coord_vars = ("i0", "i1", "i2")
    o0, o1, o2 = coord_vars[p0], coord_vars[p1], coord_vars[p2]

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    idx = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    mask = (batch < nbatch) & (idx < {total})",
        f"    i0 = idx // {n1 * n2}",
        f"    rem = idx % {n1 * n2}",
        f"    i1 = rem // {n2}",
        f"    i2 = rem % {n2}",
        "    src_idx = batch * in_dist + idx",
        f"    dst_idx = batch * out_dist + ({o0} * {out_dims[1]} + {o1}) * {out_dims[2]} + {o2}",
    ]
    lines.extend(
        emit_complex_load(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="in_ptr",
            idx_expr="src_idx",
            mask_expr="mask",
            r_var="xr",
            i_var="xi",
            pair_var="_in_pair",
        )
    )
    lines.extend(
        emit_complex_store(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="out_ptr",
            idx_expr="dst_idx",
            mask_expr="mask",
            r_expr="xr",
            i_expr="xi",
            tmp_prefix="_out",
        )
    )
    return name, "\n".join(lines) + "\n", params, ()


def _emit_cyclic_transpose(spec, cfg, rows, cols, *, slices=None, vector=False):
    tile = cfg.tile_size
    row_tiles = (rows + tile - 1) // tile
    col_tiles = (cols + tile - 1) // tile
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    kind = f"transpose3d_{spec.perm}" if spec.kind == "transpose3d" else "transpose2d"
    dimensions = f"{rows}x{slices}x{cols}" if slices is not None else f"{rows}x{cols}"
    name = (f"v2_{kind}_{dimensions}_tile{tile}_"
            f"{cfg.transpose_order}_{cfg.io_mode}_{spec.dtype_suffix}")
    # CTA coordinates stay i32 when the padded plane fits. Batch distances
    # are signed i64 regardless of the tile geometry.
    bounded = row_tiles * col_tiles * tile * tile <= 1 << 31
    block = "tl.program_id(0)" + ("" if bounded else ".to(tl.int64)")
    batch = ["    batch = tl.program_id(1).to(tl.int64)"]
    src = f"(row[:, None] * {cols} + col[None, :])"
    dst = f"(col[:, None] * {rows} + row[None, :])"
    if slices is not None:
        tiles = row_tiles * col_tiles
        if slices <= 65535:
            # Make neighboring CTAs visit neighboring slices of the same
            # outer tile, so they reuse the same range of memory pages.
            index_type = "tl.int32" if tiles * slices <= 1 << 31 else "tl.int64"
            batch = ["    slice_id = tl.program_id(1)",
                     f"    batch = tl.cast(slice_id // {slices}, tl.int64)",
                     f"    linear = tl.cast(slice_id % {slices}, {index_type}) * {tiles} + tl.program_id(0)",
                     f"    middle = tl.cast(linear % {slices}, tl.int64)"]
            block = f"linear // {slices}"
        else:
            batch.append(f"    middle = tl.cast(tl.program_id(0) % {slices}, tl.int64)")
            block = f"tl.program_id(0) // {slices}"
        if not bounded:
            block = f"tl.cast({block}, tl.int64)"
        src = f"(row[:, None].to(tl.int64) * {slices} + middle) * {cols} + col[None, :]"
        dst = f"(col[:, None].to(tl.int64) * {slices} + middle) * {rows} + row[None, :]"
    if cfg.transpose_order == "source":
        row_tile, col_tile = f"block // {col_tiles}", f"block % {col_tiles}"
    else:
        col_tile = f"block // {row_tiles}"
        row_tile = f"block % {row_tiles}"
        if cfg.transpose_order == "diagonal" and row_tiles > 1:
            row_tile = f"(({row_tile}) + ({col_tile}) % {row_tiles}) % {row_tiles}"
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        *([f"    block = {block}", *batch] if slices is None else [*batch, f"    block = {block}"]),
        f"    row = ({row_tile}) * {tile} + tl.arange(0, {tile})",
        f"    col = ({col_tile}) * {tile} + tl.arange(0, {tile})",
    ]
    if vector:
        # Load and store contiguous strips containing both components so
        # the vector compiler can use its bulk transfers on both endpoints.
        name += "_vector"
        lines[1] = f"def {name}({', '.join(params)}):"
        lines.extend([
            f"    lanes = tl.arange(0, {2 * tile})[None, :]",
            f"    src_lane = ({col_tile}) * {2 * tile} + lanes",
            f"    dst_lane = ({row_tile}) * {2 * tile} + lanes",
            f"    src = 2 * (batch * in_dist + row[:, None] * {cols}) + src_lane",
            f"    dst = 2 * (batch * out_dist + col[:, None] * {rows}) + dst_lane",
            f"    src_mask = (batch < nbatch) & (row[:, None] < {rows}) & (src_lane < {2 * cols})",
            f"    dst_mask = (batch < nbatch) & (col[:, None] < {cols}) & (dst_lane < {2 * rows})",
            "    values = tl.load(in_ptr + src, mask=src_mask, other=0.0)",
            f"    pairs = tl.reshape(values, ({tile}, {tile}, 2))",
            f"    exchanged = tl.reshape(tl.permute(pairs, (1, 0, 2)), ({tile}, {2 * tile}))",
            "    tl.store(out_ptr + dst, exchanged, mask=dst_mask)",
        ])
        return name, "\n".join(lines) + "\n", params, ()
    if slices is not None and cfg.io_mode == "interleaved_pair":
        # Keep both components in one contiguous lane dimension through the
        # exchange to preserve aligned vector loads and stores.
        lines.extend([
            f"    lane = tl.arange(0, {2 * tile})[None, :]",
            f"    in_lane = ({col_tile}) * {2 * tile} + lane",
            f"    out_lane = ({row_tile}) * {2 * tile} + lane",
            f"    src_base = (batch * in_dist + (row[:, None].to(tl.int64) * {slices} + middle) * {cols}) * 2",
            f"    dst_base = (batch * out_dist + (col[:, None].to(tl.int64) * {slices} + middle) * {rows}) * 2",
            f"    src_mask = (batch < nbatch) & (row[:, None] < {rows}) & (in_lane < {2 * cols})",
            f"    dst_mask = (batch < nbatch) & (col[:, None] < {cols}) & (out_lane < {2 * rows})",
            "    values = tl.load(in_ptr + src_base + in_lane, mask=src_mask, other=0.0)",
            f"    pairs = tl.reshape(values, ({tile}, {tile}, 2))",
            f"    exchanged = tl.reshape(tl.permute(pairs, (1, 0, 2)), ({tile}, {2 * tile}))",
            "    tl.store(out_ptr + dst_base + out_lane, exchanged, mask=dst_mask)",
        ])
        return name, "\n".join(lines) + "\n", params, ()
    lines.extend([
        f"    src = batch * in_dist + {src}",
        f"    dst = batch * out_dist + {dst}",
        f"    src_mask = (batch < nbatch) & (row[:, None] < {rows}) & (col[None, :] < {cols})",
        "    dst_mask = tl.trans(src_mask)",
    ])
    if cfg.io_mode == "packed_u64":
        lines.extend([
            "    packed = tl.load(tl.cast(in_ptr, tl.pointer_type(tl.uint64)) + src, mask=src_mask, other=0)",
            "    tl.store(tl.cast(out_ptr, tl.pointer_type(tl.uint64)) + dst, tl.trans(packed), mask=dst_mask)",
        ])
    else:
        lines.extend(emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr", idx_expr="src",
            mask_expr="src_mask", r_var="xr", i_var="xi", pair_var="_in_pair",
        ))
        lines.extend(emit_complex_store(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr", idx_expr="dst",
            mask_expr="dst_mask", r_expr="tl.trans(xr)", i_expr="tl.trans(xi)", tmp_prefix="_out",
        ))
    return name, "\n".join(lines) + "\n", params, ()


def _convolution_pair_io(lines, cfg, ptr, distance, extent, real, imag, *, store=False):
    if cfg.io_mode != "vector_interleaved":
        return False
    width = cfg.block_size
    lines.extend([
        f"    _lane = tl.arange(0, {2 * width})",
        f"    _sample = tl.program_id(0).to(tl.int64) * {2 * width} + _lane",
        f"    _pair_mask = (batch < nbatch) & (_sample < {2 * extent})",
    ])
    base = "0" if distance is None else f"batch * {distance} * 2"
    address = f"{ptr} + {base} + _sample"
    if store:
        lines.extend([
            f"    _raw = tl.reshape(tl.join({real}, {imag}), ({2 * width},))",
            f"    tl.store({address}, _raw, mask=_pair_mask)",
        ])
    else:
        lines.extend([
            f"    _raw = tl.load({address}, mask=_pair_mask, other=0.0)",
            f"    {real}, {imag} = tl.split(tl.reshape(_raw, ({width}, 2)))",
        ])
    return True


def _emit_bluestein_prepare(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Zero-pad length-N input to M and multiply by chirp W_{2N}^{sign * k^2}."""
    n = spec.length
    m = spec.conv_length
    block = cfg.block_size
    sign = _sign(spec.direction)
    step = _fmt_float(sign * math.pi / n)
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    name = f"v2_bluestein_prepare_{spec.direction}_n{n}_m{m}_b{block}_{spec.dtype_suffix}"

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    out_mask = (batch < nbatch) & (k < {m})",
        f"    in_mask = (batch < nbatch) & (k < {n})",
        f"    src_idx = {_axis_address(spec.input_axis, 'k', 'in_dist')}",
        "    dst_idx = batch * out_dist + k",
    ]
    # A tile wholly in the padded region needs only a zero store. Avoid the
    # 64-bit chirp remainder and trigonometry on that tile.
    input_tiles = (n + block - 1) // block
    split_padding = m // block >= 2 * input_tiles
    work_begin = len(lines)
    if not _convolution_pair_io(lines, cfg, "in_ptr", "in_dist", n, "xr", "xi"):
        lines.extend(emit_complex_load(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="in_ptr",
            idx_expr="src_idx",
            mask_expr="in_mask",
            r_var="xr",
            i_var="xi",
            pair_var="_in_pair",
        ))
    lines.append(f"    _k2 = (k * k) % {2 * n}")
    lines.extend(
        emit_trig(
            "    ",
            twiddle_mode=cfg.twiddle_mode,
            dtype=spec.dtype,
            angle_expr=phase_angle("_k2", step, spec.dtype),
            cos_var="_wr",
            sin_var="_wi",
        )
    )
    lines.extend(
        [
            "    yr, yi = _cmul(xr, xi, _wr, _wi)",
            "    yr = tl.where(in_mask, yr, 0.0)",
            "    yi = tl.where(in_mask, yi, 0.0)",
        ]
    )
    if split_padding:
        lines[work_begin:] = [
            f"    if tl.program_id(0) < {input_tiles}:",
            *("    " + line for line in lines[work_begin:]),
            "    else:",
            f"        yr = tl.full(({block},), 0.0, {spec.real_dtype_str})",
            f"        yi = tl.full(({block},), 0.0, {spec.real_dtype_str})",
        ]
    if not _convolution_pair_io(lines, cfg, "out_ptr", "out_dist", m, "yr", "yi", store=True):
        lines.extend(emit_complex_store(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="out_ptr",
            idx_expr="dst_idx",
            mask_expr="out_mask",
            r_expr="yr",
            i_expr="yi",
            tmp_prefix="_out",
        ))
    return name, "\n".join(lines) + "\n", params, ()


def _emit_bluestein_pointwise(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Pointwise complex multiply A[batch, k] * B_fft[k] for k in 0..M-1."""
    m = spec.conv_length or spec.length
    block = cfg.block_size
    params = ["a_ptr", "b_ptr", "out_ptr", "nbatch"]
    name = f"v2_bluestein_pointwise_m{m}_b{block}_{cfg.io_mode}_{spec.dtype_suffix}"

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    mask = (batch < nbatch) & (k < {m})",
        f"    idx = batch * {m} + k",
    ]
    if not _convolution_pair_io(lines, cfg, "a_ptr", str(m), m, "ar", "ai"):
        lines.extend(emit_complex_load(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="a_ptr",
            idx_expr="idx",
            mask_expr="mask",
            r_var="ar",
            i_var="ai",
            pair_var="_a_pair",
        ))
    if not _convolution_pair_io(lines, cfg, "b_ptr", None, m, "br", "bi"):
        lines.extend(emit_complex_load(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="b_ptr",
            idx_expr="k",
            mask_expr="mask",
            r_var="br",
            i_var="bi",
            pair_var="_b_pair",
        ))
    lines.append("    yr, yi = _cmul(ar, ai, br, bi)")
    if not _convolution_pair_io(lines, cfg, "out_ptr", str(m), m, "yr", "yi", store=True):
        lines.extend(emit_complex_store(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="out_ptr",
            idx_expr="idx",
            mask_expr="mask",
            r_expr="yr",
            i_expr="yi",
            tmp_prefix="_out",
        ))
    return name, "\n".join(lines) + "\n", params, ()


def _emit_bluestein_finish(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Truncate M->N, scale by 1/M, and multiply by chirp W_{2N}^{sign * k^2}."""
    n = spec.length
    m = spec.conv_length
    block = cfg.block_size
    sign = _sign(spec.direction)
    step = _fmt_float(sign * math.pi / n)
    inv_m = _fmt_float(1.0 / m)
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    name = f"v2_bluestein_finish_{spec.direction}_n{n}_m{m}_b{block}_{spec.dtype_suffix}"

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    mask = (batch < nbatch) & (k < {n})",
        "    src_idx = batch * in_dist + k",
        f"    dst_idx = {_axis_address(spec.output_axis, 'k', 'out_dist')}",
    ]
    if not _convolution_pair_io(lines, cfg, "in_ptr", "in_dist", n, "xr", "xi"):
        lines.extend(emit_complex_load(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="in_ptr",
            idx_expr="src_idx",
            mask_expr="mask",
            r_var="xr",
            i_var="xi",
            pair_var="_in_pair",
        ))
    lines.append(f"    _k2 = (k * k) % {2 * n}")
    lines.extend(
        emit_trig(
            "    ",
            twiddle_mode=cfg.twiddle_mode,
            dtype=spec.dtype,
            angle_expr=phase_angle("_k2", step, spec.dtype),
            cos_var="_wr",
            sin_var="_wi",
        )
    )
    lines.extend(
        [
            "    yr, yi = _cmul(xr, xi, _wr, _wi)",
            f"    yr = yr * {inv_m}",
            f"    yi = yi * {inv_m}",
        ]
    )
    if not _convolution_pair_io(lines, cfg, "out_ptr", "out_dist", n, "yr", "yi", store=True):
        lines.extend(emit_complex_store(
            "    ",
            io_mode=cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="out_ptr",
            idx_expr="dst_idx",
            mask_expr="mask",
            r_expr="yr",
            i_expr="yi",
            tmp_prefix="_out",
        ))
    return name, "\n".join(lines) + "\n", params, ()


def _emit_packed_fourstep_boundary(
    spec: TransformSpec, cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Separate or reconstruct both partners of a packed half-length FFT."""
    inverse = spec.kind == "packed_c2r_preprocess"
    m = spec.length // 2
    block = cfg.block_size
    params = ["in_ptr", "out_ptr"]
    if cfg.twiddle_mode == "table":
        params.append("roots_ptr")
    params += ["nbatch", "in_dist", "out_dist"]
    name = f"v2_{spec.kind}_n{spec.length}_b{block}_{spec.dtype_suffix}"
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    k = tl.program_id(0) * {block} + tl.arange(0, {block})",
        "    batch = tl.program_id(1).to(tl.int64)",
        "    valid = k < nbatch",
        "    in_base = batch * in_dist",
        "    out_base = batch * out_dist",
        f"    peer = {m} - k",
    ]

    def load(ptr: str, index: str, r: str, i: str, tmp: str, mask: str = "valid") -> None:
        lines.extend(emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr=ptr, idx_expr=index,
            mask_expr=mask, r_var=r, i_var=i, pair_var=tmp,
        ))

    def store(index: str, r: str, i: str, tmp: str, mask: str = "valid") -> None:
        lines.extend(emit_complex_store(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr", idx_expr=index,
            mask_expr=mask, r_expr=r, i_expr=i, tmp_prefix=tmp,
        ))

    load("in_ptr", "in_base + k", "ar", "ai", "_a")
    peer_mask = "valid" if inverse else "valid & (k != 0)"
    load("in_ptr", "in_base + peer", "br", "bi", "_b", peer_mask)
    if cfg.twiddle_mode == "table":
        load("roots_ptr", "k", "wr", "wi", "_w")
    else:
        lines.extend(emit_trig(
            "    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
            angle_expr=phase_angle("k", _fmt_float(_sign(spec.direction) * math.pi / m), spec.dtype),
            cos_var="wr", sin_var="wi",
        ))
    lines.extend([
        "    cr, ci = ar + br, ai - bi",
        "    dr, di = _cmul(ar - br, ai + bi, wr, wi)",
    ])
    if inverse:
        lines.extend([
            "    zr = tl.where(k == 0, cr, cr - di)",
            "    zi = tl.where(k == 0, ar - br, ci + dr)",
        ])
        store("out_base + k", "zr", "zi", "_z")
        store("out_base + peer", "cr + di", "dr - ci", "_peer", "valid & (k != 0) & (k != peer)")
    else:
        lines.extend([
            "    xr = tl.where(k == 0, ar + ai, 0.5 * (cr + di))",
            "    xi = tl.where(k == 0, 0.0, 0.5 * (ci - dr))",
            f"    zero = tl.zeros((), dtype={spec.real_dtype_str})",
        ])
        store("out_base + k", "xr", "xi", "_x")
        store("out_base + peer", "0.5 * (cr - di)", "0.5 * (-ci - dr)", "_peer",
              "valid & (k != 0) & (k != peer)")
        store("out_base + peer", "ar - ai", "zero", "_nyquist", "valid & (k == 0)")
    return name, "\n".join(lines) + "\n", params, ()


def _emit_real_boundary(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Universal real/Hermitian boundary conversion kernels for 1D/2D/3D R2C & C2R."""
    n = spec.length
    half = n // 2 + 1
    block = cfg.block_size
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    name = f"v2_{spec.kind}_n{n}_b{block}_{spec.dtype_suffix}"

    if n == 1 and (spec.input_axis or spec.output_axis) and spec.kind in ("real_to_complex", "complex_to_real"):
        forward = spec.kind == "real_to_complex"
        source = _axis_address(spec.input_axis, "0", "in_dist")
        dest = _axis_address(spec.output_axis, "0", "out_dist")
        if not forward:
            source = f"2 * ({source})"
        if forward:
            dest = f"2 * ({dest})"
        lines = [
            "@triton.jit",
            f"def {name}({', '.join(params)}):",
            f"    batch = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
            "    mask = batch < nbatch",
            f"    val = tl.load(in_ptr + {source}, mask=mask, other=0.0)",
            f"    tl.store(out_ptr + {dest}, val, mask=mask)",
        ]
        if forward:
            lines.append(f"    tl.store(out_ptr + {dest} + 1, 0.0, mask=mask)")
        return name, "\n".join(lines) + "\n", params, ()

    if spec.kind == "real_to_complex":
        lines = [
            "@triton.jit",
            f"def {name}({', '.join(params)}):",
            f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
            "    batch = tl.program_id(1).to(tl.int64)",
            f"    mask = (batch < nbatch) & (k < {n})",
            "    val = tl.load(in_ptr + batch * in_dist + k, mask=mask, other=0.0)",
            "    dst = (batch * out_dist + k) * 2",
            "    tl.store(out_ptr + dst, val, mask=mask)",
            f"    tl.store(out_ptr + dst + 1, tl.zeros(({block},), dtype={spec.real_dtype_str}), mask=mask)",
        ]
    elif spec.kind == "complex_to_real":
        lines = [
            "@triton.jit",
            f"def {name}({', '.join(params)}):",
            f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
            "    batch = tl.program_id(1).to(tl.int64)",
            f"    mask = (batch < nbatch) & (k < {n})",
            "    val = tl.load(in_ptr + (batch * in_dist + k) * 2, mask=mask, other=0.0)",
            "    tl.store(out_ptr + batch * out_dist + k, val, mask=mask)",
        ]
    elif spec.kind == "r2c_half_pack":
        nyquist_cond = f" | (k == {n // 2})" if n % 2 == 0 else ""
        lines = [
            "@triton.jit",
            f"def {name}({', '.join(params)}):",
            f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
            "    batch = tl.program_id(1).to(tl.int64)",
            f"    mask = (batch < nbatch) & (k < {half})",
            "    src = (batch * in_dist + k) * 2",
            "    dst = (batch * out_dist + k) * 2",
            "    xr = tl.load(in_ptr + src, mask=mask, other=0.0)",
            "    xi = tl.load(in_ptr + src + 1, mask=mask, other=0.0)",
            f"    xi = tl.where((k == 0){nyquist_cond}, 0.0, xi)",
            "    tl.store(out_ptr + dst, xr, mask=mask)",
            "    tl.store(out_ptr + dst + 1, xi, mask=mask)",
        ]
    elif spec.kind == "c2r_hermitian_expand":
        nyquist_cond = f" | (k == {n // 2})" if n % 2 == 0 else ""
        lines = [
            "@triton.jit",
            f"def {name}({', '.join(params)}):",
            f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
            "    batch = tl.program_id(1).to(tl.int64)",
            f"    mask = (batch < nbatch) & (k < {n})",
            f"    src_k = tl.where(k < {half}, k, {n} - k)",
            "    src = (batch * in_dist + src_k) * 2",
            "    xr = tl.load(in_ptr + src, mask=mask, other=0.0)",
            "    xi = tl.load(in_ptr + src + 1, mask=mask, other=0.0)",
            f"    xi = tl.where(k < {half}, xi, -xi)",
            f"    xi = tl.where((k == 0){nyquist_cond}, 0.0, xi)",
            "    dst = (batch * out_dist + k) * 2",
            "    tl.store(out_ptr + dst, xr, mask=mask)",
            "    tl.store(out_ptr + dst + 1, xi, mask=mask)",
        ]
    else:
        raise ValueError(f"unsupported real boundary kind: {spec.kind}")
    return name, "\n".join(lines) + "\n", params, ()


def _emit_completion_wait(cfg: OptimizationConfig) -> tuple[str, str, list[str], tuple[int, ...]]:
    block = cfg.block_size
    name = f"v2_completion_wait_{block}"
    params = ["completion_ptr", "nbatch", "expected"]
    body = f"""@triton.jit
def {name}({', '.join(params)}):
    if nbatch == 0:
        return
    lanes = tl.arange(0, {block})
    for start in range(0, nbatch, {block}):
        slot = start + lanes
        valid = slot < nbatch
        if expected == 0:
            tl.store(completion_ptr + slot, 0, valid)
        else:
            pending = True
            while pending:
                count = tl.atomic_add(completion_ptr + slot, 0, valid, sem="acquire", scope="gpu")
                pending = tl.sum((valid & (count < expected.to(tl.uint64))).to(tl.int32), axis=0) != 0
"""
    return name, body, params, ()


# ---------------------------------------------------------------------------
# Unified Public Entry Point
# ---------------------------------------------------------------------------


def generate_kernel(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
) -> GeneratedKernelV2:
    """Emit a complete, self-contained Triton Python module for ``(spec, cfg, caps)``."""
    validate_config(caps, spec, cfg)

    partitions = 1
    if spec.kind == "fused_tensor":
        partitions = spec.length // cfg.block_size
        slabs = cfg.tile_size
        if cfg.exchange == "wave_gather":
            kernel_name, body, params, radices = _emit_flat_tensor(spec, cfg, partitions)
        else:
            kernel_name, body, params, radices = _emit_fused_tensor(spec, cfg, partitions, slabs)
    elif spec.kind == "leaf_c2c":
        if cfg.algorithm in VECTOR_LEAVES:
            kernel_name, body, params, radices = _emit_vector_leaf(spec, cfg)
        elif cfg.algorithm == "thread_local":
            kernel_name, body, params, radices = _emit_thread_local_leaf(spec, cfg)
        elif cfg.algorithm == "stockham_reg":
            kernel_name, body, params, radices = _emit_stockham_register_leaf(spec, cfg, caps)
        elif cfg.algorithm == "coop_smem":
            kernel_name, body, params, radices = _emit_coop_smem_leaf(spec, cfg, caps)
        elif cfg.algorithm == "real_band":
            kernel_name, body, params, radices = _emit_real_band_leaf(spec, cfg, caps)
            bands, *axes = real_band_factors(caps, spec)
            folded = len(axes) != 1 or _folds_binary_real_bands(spec, caps, bands)
            partitions = bands // 2 + 1 if folded and spec.direction == "forward" else bands
        elif cfg.algorithm == "wave_dif":
            kernel_name, body, params, radices = _emit_wave_dif_leaf(spec, cfg, caps)
        elif cfg.algorithm == "dif_register":
            kernel_name, body, params, radices = _emit_dif_register_leaf(spec, cfg, caps)
        elif cfg.algorithm == "dit_register":
            if is_power_of_two(spec.length):
                kernel_name, body, params, radices = _emit_dit_register_power2_leaf(spec, cfg)
            else:
                kernel_name, body, params, radices = _emit_thread_local_leaf(spec, cfg)
        elif cfg.algorithm == "ct2d_register":
            kernel_name, body, params, radices = _emit_ct2d_register_leaf(spec, cfg, caps)
        elif cfg.algorithm == "direct":
            kernel_name, body, params, radices = _emit_direct_dft(spec, cfg)
        else:
            raise ValueError(f"unsupported leaf_c2c algorithm: {cfg.algorithm}")
    elif spec.kind == "prime_direct" and not caps.is_simt and spec.prime_io == "complex" and cfg.io_mode == "scalar":
        kernel_name, body, params, radices = _emit_direct_dft(spec, cfg)
    elif spec.kind in PRIME_KERNELS:
        kernel_name, body, params, radices = emit_prime(
            spec, cfg, caps, _emit_dif_register_stages, _power2_radix4_factors,
            _radix_split_lines, _radix_join_expr, _emit_stockham_register_stages,
            _split_register_bank, _join_register_bank,
        )
    elif spec.kind == "stockham_stage":
        kernel_name, body, params, radices = _emit_stockham_stage(spec, cfg)
        if spec.n1 and spec.stage_span == 1:
            _, _, row_tiles, col_tiles = _fourstep_column_tile(spec, cfg)
            partitions = row_tiles * col_tiles
    elif spec.kind == "direct_dft":
        kernel_name, body, params, radices = _emit_direct_dft(spec, cfg)
    elif spec.kind in ("four_step_twiddle_transpose", "transpose2d"):
        kernel_name, body, params, radices = _emit_four_step_twiddle_transpose(spec, cfg)
    elif spec.kind == "transpose3d":
        kernel_name, body, params, radices = _emit_transpose3d(spec, cfg, caps)
    elif spec.kind == "completion_wait":
        kernel_name, body, params, radices = _emit_completion_wait(cfg)
    elif spec.kind == "bluestein_prepare":
        kernel_name, body, params, radices = _emit_bluestein_prepare(spec, cfg)
    elif spec.kind == "bluestein_pointwise":
        kernel_name, body, params, radices = _emit_bluestein_pointwise(spec, cfg)
    elif spec.kind == "bluestein_finish":
        kernel_name, body, params, radices = _emit_bluestein_finish(spec, cfg)
    elif spec.kind in PACKED_FOURSTEP_BOUNDARIES:
        kernel_name, body, params, radices = _emit_packed_fourstep_boundary(spec, cfg)
    elif spec.kind == "prime_pair_unpack":
        kernel_name, body, params, radices = emit_prime_pair_unpack(spec, cfg)
    elif spec.kind in ("real_to_complex", "complex_to_real", "r2c_half_pack", "c2r_hermitian_expand"):
        kernel_name, body, params, radices = _emit_real_boundary(spec, cfg)
    else:
        raise ValueError(f"unsupported V2 kernel kind: {spec.kind}")

    if cfg.io_layout != "contiguous" or cfg.real_boundary != "none":
        outer_tag = "_one_outer" if spec.single_outer_batch else ""
        alignment_tag = "_unaligned" if spec.packed_fourstep_axis else ""
        if spec.fused_packed_inverse_row:
            alignment_tag += "_packed_inverse"
        if spec.aligned_complex_edge:
            alignment_tag = "_aligned"
        fused_name = f"{kernel_name}_{cfg.io_layout}_{cfg.real_boundary}_{spec.n1}x{spec.n2}{outer_tag}{alignment_tag}"
        if spec.fold_hermitian_rows:
            fused_name += "_folded"
        body = body.replace(f"def {kernel_name}(", f"def {fused_name}(", 1)
        kernel_name = fused_name
    if spec.stockham_real:
        edge = f"{kernel_name}_real"
        body = body.replace(f"def {kernel_name}(", f"def {edge}(", 1)
        kernel_name = edge
    if spec.input_axis or spec.output_axis:
        # Keep distinct entry names for different physical mappings.
        tag = hashlib.sha256(repr((spec.input_axis, spec.output_axis)).encode()).hexdigest()[:12]
        axis_name = f"{kernel_name}_plane_{tag}"
        entry = f"def {kernel_name}({', '.join(params)}):\n"
        body = body.replace(entry, f"def {axis_name}({', '.join(params)}):\n"
                            "    if nbatch == 0:\n        return\n", 1)
        kernel_name = axis_name
    if spec.preflight_launch:
        entry = f"def {kernel_name}({', '.join(params)}):\n"
        guard = "    if nbatch == 0:\n        return\n"
        if entry + guard not in body:
            body = body.replace(entry, entry + guard, 1)
    if spec.completion_signal:
        if spec.kind != "leaf_c2c" or not (spec.input_axis and spec.output_axis):
            raise ValueError("completion signaling requires a pitched FFT leaf")
        args = ', '.join(params)
        entry = f"def {kernel_name}({args}):"
        kernel_name += "_completion"
        params.append("completion_ptr")
        body = body.replace(entry, f"def {kernel_name}({', '.join(params)}):", 1)
        # This release publishes both the scratch reads and all output stores.
        body += (
            "    if completion_ptr.to(tl.uint64) != 0:\n"
            "        tl.debug_barrier()\n"
            "        tl.atomic_add(completion_ptr + tl.program_id(0), 1, sem='release', scope='gpu')\n"
        )
    header = emit_module_header(cfg, radices)
    source = header + body
    source_digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:20]
    unaligned_chunk = (
        spec.input_axis or spec.output_axis or spec.stockham_real or spec.kind == "stockham_stage"
        # Staged transforms may start a chunk at an odd complex or real offset.
        or (spec.preflight_launch and spec.kind in (
            "bluestein_prepare", "bluestein_finish",
            "transpose2d", "four_step_twiddle_transpose", "real_to_complex",
            "complex_to_real", "r2c_half_pack", "c2r_hermitian_expand",
        ))
        or (spec.kind == "fused_tensor" and
            (spec.dtype == "complex128" or spec.tensor_real_forward or spec.tensor_real_inverse))
        or (spec.tiled_transpose and spec.dtype == "complex128")
        or spec.packed_fourstep_axis
        or (spec.resident_stockham_pack and cfg.io_layout != "contiguous")
        or spec.kind in PACKED_FOURSTEP_BOUNDARIES
        or cfg.io_layout in (
            "fourstep_real_row", "fourstep_hermitian_row", "fourstep_r2c_col", "fourstep_c2r_col",
        )
        or (spec.dtype == "complex64" and (
            cfg.real_boundary != "none"
            or (cfg.io_layout != "contiguous" and spec.n1 * spec.n2 % 2 != 0)
        ))
    )
    signature = ",".join(
        ("*fp64" if spec.dtype == "complex128" else "*fp32")
        if (spec.coalesced_fourstep or (unaligned_chunk and cfg.io_mode != "interleaved_pair"))
        and p in ("in_ptr", "out_ptr") and not (spec.aligned_complex_edge and (
            (p == "in_ptr" and cfg.io_layout == "fourstep_hermitian_row")
            or (p == "out_ptr" and cfg.io_layout == "fourstep_r2c_col")
        )) else arg_signature(p, spec)
        for p in params
    )
    if spec.kind in PRIME_KERNELS or spec.kind == "prime_pair_unpack":
        signature = signature.replace(":16", "")
    requires_root_table = "roots_ptr" in params
    recurrence_stride = _fourstep_recurrence_stride(spec, cfg, radices)
    recurrence_crt_step = 0
    if recurrence_stride and cooperative_pfa_active(radices, cfg):
        a, b = radices
        recurrence_crt_step = a * pow(a, -1, b)
    batch_per_block = cfg.leaf_pack if spec.kind == "leaf_c2c" and cfg.algorithm != "direct" else 1

    if spec.kind in PRIME_KERNELS:
        batch_per_block = cfg.batch_pack
    if spec.kind in PACKED_FOURSTEP_BOUNDARIES:
        batch_per_block = cfg.block_size

    return GeneratedKernelV2(
        kernel_name=kernel_name,
        source=source,
        arg_names=tuple(params),
        signature=signature,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        warp_size=caps.warp_size,
        batch_per_block=batch_per_block,
        block_size=cfg.block_size,
        tile_size=cfg.tile_size,
        requires_root_table=requires_root_table,
        fourstep_twiddle_group_size=(
            (_FOURSTEP_RECURRENCE_INTERVAL if recurrence_stride else min(spec.n1, FOURSTEP_TWIDDLE_GROUP_SIZE))
            if "twiddle_ptr" in params and cfg.fourstep_twiddle == "recurrence" else 0
        ),
        fourstep_twiddle_stride=recurrence_stride,
        fourstep_twiddle_crt_step=recurrence_crt_step,
        source_digest=source_digest,
        config=cfg,
        pfa_active=cfg.pfa_active(spec, caps),
        capabilities_fingerprint=caps.fingerprint,
        outer_pack=_fourstep_outer_pack(spec, cfg),
        vector_root_axes=_vector_root_axes(spec, cfg, partitions),
        blocks_per_transform=partitions,
        vector_root_prefix=(
            max(tensor_axes(spec)[1:] if partitions > 1 else tensor_axes(spec), default=1)
            if cfg.algorithm == "fused_tensor" and cfg.exchange == "wave_gather" else
            2 * spec.length if cfg.algorithm in VECTOR_LEAVES and cfg.uses_real_roots(spec) else 0
        ),
    )
