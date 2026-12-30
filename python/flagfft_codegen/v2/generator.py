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
    PRIME_AXES,
    PRIME_KERNELS,
    SUPPORTED_CODELET_RADICES,
    VECTOR_DIF_SECTOR_WORDS,
    VECTOR_LEAVES,
    OptimizationConfig,
    TransformSpec,
    TwiddleMode,
    cooperative_pfa_active,
    cooperative_stage_radices,
    cooperative_smem_pitch,
    has_large_exchange_tiles,
    resident_stockham_digit_major,
    dense_vector_real_rows,
    factorize_radices,
    grouped_pitched_axis,
    is_power_of_two,
    next_power_of_two,
    paired_vector_windows,
    real_band_factors,
    short_pitched_real_axis,
    supports_sector_stockham,
    paired_volume_rows,
    pack_stockham_components,
    compact_pencil_exchange,
    interleave_spectrum_columns,
    prefers_axis_exchange,
    short_static_exchange,
    _prefer_mixed_plane_pack,
    _wide_plane_columns,
    tensor_axes,
    validate_config,
    vector_ct_factors,
    vector_dif_align,
    vector_padded_columns,
    vector_volume_axis,
)
from .vector_axis import emit_vector_axis_fft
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
    vector_expanded_roots: bool = False
    vector_root_prefix: int = 0
    blocks_per_transform: int = 1
    auto_schedule_grid: bool = False
    single_buffer: bool = False
    stage_abi: dict[str, Any] | None = None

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
        if self.stage_abi is not None:
            metadata["stage_abi"] = self.stage_abi
        if self.vector_root_axes:
            metadata["vector_root_axes"] = list(self.vector_root_axes)
            metadata["vector_root_prefix"] = self.vector_root_prefix
        if self.vector_expanded_roots:
            metadata["vector_expanded_roots"] = True
        if self.blocks_per_transform > 1:
            metadata["blocks_per_transform"] = self.blocks_per_transform
        if self.auto_schedule_grid:
            metadata["auto_schedule_grid"] = True
        if self.single_buffer:
            metadata["single_buffer"] = True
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
    if spec.fused_packed_forward_col or (cfg.io_layout in FOURSTEP_ROW_LAYOUTS
                                          and cfg.fourstep_twiddle in ("table", "recurrence")):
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

    def __init__(self, spec: TransformSpec, cfg: OptimizationConfig, lines: list[str], *, inverse_table=False):
        self.spec = spec
        self.inverse_table = inverse_table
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
            return f"in_base + {self.spec.input_axis.offset(index, self.row)}"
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
            return f"out_base + {self.spec.output_axis.offset(index, self.row)}"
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

    def _load_real_pair(self, index: str, mask: str, r: str, i: str) -> None:
        # For odd lengths, Z = FFT(x + i y) covers two real sequences.
        # Only DC is self-conjugate. Preserve the highest bin's imaginary part.
        lines, spec = self.lines, self.spec
        sample = f"{self.row} + ({index}) * {spec.n2}"
        if spec.direction == "forward":
            lines.extend([
                f"    {r} = tl.load(in_ptr + 2 * outer * in_dist + {sample}, {mask}, other=0.0)",
                f"    {i} = tl.load(in_ptr + (2 * outer + 1) * in_dist + {sample}, {mask}, other=0.0)",
            ])
            return
        n = spec.n1 * spec.n2
        lines.extend([
            f"    bin_idx = {sample}",
            f"    low = tl.minimum(bin_idx, {n} - bin_idx)",
            f"    sign = tl.where(bin_idx <= {n // 2}, 1.0, -1.0)",
            "    sign = tl.where(low == 0, 0.0, sign)",
        ])
        for prefix, plane in (("a", "2 * outer"), ("b", "(2 * outer + 1)")):
            lines.extend(emit_complex_load(
                "    ", io_mode=self.cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr", mask_expr=mask,
                idx_expr=f"{plane} * in_dist + low", r_var=prefix + "r", i_var=prefix + "i", pair_var="_pair",
            ))
        lines.extend([f"    {r} = ar - bi * sign", f"    {i} = br + ai * sign"])

    def load(self, index: str, mask: str, r: str, i: str, tmp: str) -> None:
        if self.spec.paired_real_fourstep and self.cfg.io_layout == "fourstep_row":
            self._load_real_pair(index, mask, r, i)
            return
        spec, cfg, lines = self.spec, self.cfg, self.lines
        axis = spec.input_axis
        if axis and axis.valid_inner_lines:
            mask = f"({mask}) & ({self.row} % {axis.inner_lines or axis.lines} < {axis.valid_inner_lines})"
        idx = self.input_index(index)
        kwargs = dict(io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr", mask_expr=mask)
        if axis and axis.real_pair_stride and not axis.transposed:
            lines.extend([
                f"    {r} = tl.load(in_ptr + {idx}, mask={mask}, other=0.0)",
                f"    {i} = tl.load(in_ptr + {idx} + {axis.real_pair_stride}, mask={mask}, other=0.0)",
            ])
            return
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
        if (cfg.io_mode == "vector_interleaved" and cfg.real_boundary == "packed_c2r" and index == "idx"
                and (not spec.input_axis or not spec.input_axis.transposed
                     or spec.vector_structured_axis and cfg.algorithm == "vector_radix4")):
            n = spec.length
            pack = cfg.leaf_pack
            if spec.input_axis and spec.input_axis.transposed:
                stride = spec.input_axis.row_pitch
                lines.extend([
                    f"    _row0 = tl.program_id(0).to(tl.int64) * {pack}",
                    f"    _col_word = 2 * ({spec.input_axis.base('_row0')}) + tl.arange(0, {2 * pack})[None, :]",
                    f"    _bin_word = 2 * {stride} * tl.arange(0, {n})[:, None]",
                    "    _raw = tl.load(in_ptr + _col_word + _bin_word, _row0 < nbatch, 0.0)",
                    f"    _rr, _ii = tl.split(tl.reshape(_raw, ({n}, {pack}, 2)))",
                    f"    {r}, {i} = tl.trans(_rr), tl.trans(_ii)",
                ])
                # Every pack is contained in a single plane.
                nyquist = f"in_base + {n * stride}"
            else:
                self.load_contiguous_pairs(r, i)
                nyquist = f"in_base + {n}"
            pr, pi = self.gather_pair(r, i, f"({n} - idx) % {n}", (pack, next_power_of_two(n)))
            lines.extend([
                f"    _nyquist = tl.load(in_ptr + 2 * ({nyquist}), mask=valid, other=0.0)",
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
            if self.inverse_table:
                # W(2M, j2 + n2*j1) factors into two short tables.
                self._load_phase("roots_ptr", f"{spec.n1} + ({index})", mask, "_xr", "_xi")
                self._load_phase("roots_ptr", f"{2 * spec.n1} + {self.row}", mask, "_yr", "_yi")
                lines.append("    _wr, _wi = _cmul(_xr, _xi, _yr, _yi)")
            else:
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
        packed_result: str | None = None, align_pairs: bool = False,
    ) -> None:
        spec, cfg, lines = self.spec, self.cfg, self.lines
        if spec.paired_real_fourstep and cfg.io_layout == "fourstep_col" and spec.direction == "inverse":
            sample = f"{self.row} + ({index}) * {spec.n1}"
            lines.extend([
                f"    tl.store(out_ptr + 2 * outer * out_dist + {sample}, {r}, {mask})",
                f"    tl.store(out_ptr + (2 * outer + 1) * out_dist + {sample}, {i}, {mask})",
            ])
            return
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

        axis = spec.output_axis
        if axis and axis.real_pair_stride and not axis.transposed:
            lines.append(f"    tl.store(out_ptr + {idx}, {r}, mask={mask})")
            lines.append(f"    tl.store(out_ptr + {idx} + {axis.real_pair_stride}, {i}, mask={mask})")
            return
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
            if align_pairs and may_store_dc and cfg.twiddle_mode == "table" and cfg.uses_real_roots(spec):
                # Bin 2*lane uses the same root as the radix-two split.
                lines.append("    _wr, _wi = _twr_1, _twi_1")
            elif not phase_prepared:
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
                    if align_pairs:
                        # Each odd row starts its paired store at bin 1.
                        # Emit DC separately and put Nyquist in its slot.
                        end = f"out_base + ({index}) + tl.where(_odd, 0, {spec.length})"
                        lines.append("    _edge = tl.where(_odd, _xr, _nyquist)")
                        store_pair(end, f"({mask}) & (({index}) == 0)", "_edge", "_zero")
                        lines.append(f"    _xr = tl.where(_odd & (({index}) == 0), _nyquist, _xr)")
                    else:
                        store_pair(nyquist, f"({mask}) & (({index}) == 0)", "_nyquist", "_zero")
            r, i = "_xr", "_xi"
            if packed_result is not None:
                # The wave emitter joins even and odd bins before the store.
                # DC and Nyquist still use the same real recovery as above.
                lines.extend([
                    "    _lo = tl.cast(tl.cast(_xr, tl.uint32, bitcast=True), tl.uint64)",
                    "    _hi = tl.cast(tl.cast(_xi, tl.uint32, bitcast=True), tl.uint64)",
                    f"    {packed_result} = _lo | (_hi << 32)",
                ])
                return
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


def _emit_band_phase(lines, spec, cfg, index, period, real, imag):
    if cfg.twiddle_mode == "table":
        lines.extend(emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="roots_ptr",
            idx_expr=f"({index}) * {spec.length // period}", mask_expr=None,
            r_var=real, i_var=imag, pair_var="_band_root",
        ))
    else:
        step = _fmt_float(_sign(spec.direction) * math.tau / period)
        lines.extend(emit_trig("    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
                               angle_expr=phase_angle(index, step, spec.dtype),
                               cos_var=real, sin_var=imag))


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
            _emit_band_phase(lines, spec, cfg, f"({frequency} * {j}) % {radix}", radix, "_wr", "_wi")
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
            _emit_band_phase(lines, spec, cfg, "band", 2 * half, "_band_wr1", "_band_wi1")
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
    params = _leaf_parameters(spec, cfg, use_table=cfg.twiddle_mode == "table")
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        *(["    if nbatch == 0:", "        return"] if cfg.twiddle_mode == "table" else []),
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
    grouped_band = spec.disjoint_complex_bands and bands > 1 and cfg.num_warps > 1
    groups = cfg.num_warps if grouped_inverse or grouped_band else 1
    radix //= groups
    # Place adjacent strided lines beside each other in the wave.
    adjacent_lines = (w < caps.warp_size or spec.volume_strips) and pack > 1 and any(
        endpoint and endpoint.transposed for endpoint in (spec.input_axis, spec.output_axis)
    )
    axis = 0 if adjacent_lines else 1
    shape = (w, pack) if adjacent_lines else (max(pack, groups), w)
    row_dims, lane_dims = ("None, :", ":, None") if adjacent_lines else (":, None", "None, :")
    sign = _sign(spec.direction)
    use_table = cfg.twiddle_mode == "table"
    compact_complex_band = (spec.disjoint_complex_bands and bands == caps.warp_size // 8
                            and n >= 2 * caps.warp_size)
    # W^(lane*band) is shared by the local butterfly's inputs. Move it
    # through the butterfly and combine it with the following phase.
    delay_band_phase = compact_complex_band and radix == 2

    params = _leaf_parameters(spec, cfg, use_table)

    reord_tag = "reord" if cfg.reorder_output_in_wave else "bitrev"
    name = (
        f"v2_wave_dif_{spec.direction}_n{n}_w{w}_r{radix}_p{pack}_"
        f"{cfg.io_mode}_{cfg.twiddle_mode}_{reord_tag}_{spec.dtype_suffix}"
    )
    if grouped_inverse or grouped_band:
        name += f"_groups{groups}"
    if bands > 1:
        name += f"_bands{bands}"
        if spec.single_band_row:
            name += "_single_row"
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
    if grouped_inverse and caps.supports_fast_trig and spec.batch_hint >= caps.multiprocessor_count:
        # All waves share one row, including at the end of a partial grid.
        lines[-1:] = [
            "    if tl.program_id(0) >= nbatch:",
            "        return",
            "    valid = True",
        ]
    if spec.single_band_row:
        # One CTA per band and one transform. Keep pointer arithmetic
        # independent of the row pitches and retain the zero-work preflight.
        lines[2:] = [
            "    if nbatch == 0:",
            "        return",
            "    band = tl.program_id(0)",
            "    row = tl.full((1, 1), 0, tl.int64)",
            f"    lane = tl.arange(0, {w})[{lane_dims}]",
            "    valid = True",
        ]
    elif bands > 1:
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
        elif use_table:
            # Launch preflight passes a zero batch and null phase table.
            lines.extend(["    if nbatch == 0:", "        return"])
    io = _LeafIO(spec, cfg, lines)
    lines.extend(io.bases())

    paired_rows = paired_volume_rows(caps, spec, cfg) and bands == 1
    if grouped_band:
        # Project the contiguous samples onto one frequency residue. Split
        # position = lane * groups + group only after the coalesced loads.
        lines.extend([
            f"    group = tl.arange(0, {groups})[:, None]",
            f"    pos = tl.arange(0, {n})[None, :]",
        ])
        values = [(f"_ir{j}", f"_ii{j}") for j in range(bands)]
        for j, (r, i) in enumerate(values):
            io.load(f"{j * n} + pos", "valid", r, i, f"_in_band_{j}")
        r, i = _emit_antipodal_band_bin(lines, spec, cfg, values, complex_input=True)
        lines.extend(emit_trig(
            "    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
            angle_expr=phase_angle("band * pos", _fmt_float(sign * math.tau / spec.length), spec.dtype),
            cos_var="_wr", sin_var="_wi",
        ))
        lines.append(f"    r0, i0 = _cmul({r}, {i}, _wr, _wi)")
        for component in ("r0", "i0"):
            lines.append(f"    {component} = tl.trans(tl.reshape({component}, ({w}, {groups})))")
    elif grouped_inverse:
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
    elif paired_rows:
        # A dense real row consists of n even/odd pairs. Load neighbors
        # before splitting the two halves needed by the first butterfly.
        lines.extend([
            f"    _pr = tl.cast(in_ptr, tl.pointer_type(tl.uint64)) + in_base // 2 + tl.arange(0, {n})[None, :]",
            "    if (in_ptr.to(tl.uint64) & 15) == 0:",
            "        _bank = tl.load(tl.max_contiguous(tl.multiple_of(_pr, (1, 16)), (1, 2)), mask=valid, other=0)",
            "    else:",
            "        _bank = tl.load(_pr, mask=valid, other=0)",
            f"    _s0, _s1 = tl.split(tl.permute(tl.reshape(_bank, ({pack}, 2, {w})), (0, 2, 1)))",
        ])
        for q in range(2):
            lines.extend([
                f"    r{q} = tl.cast(tl.cast(_s{q}, tl.uint32), tl.float32, bitcast=True)",
                f"    i{q} = tl.cast(tl.cast(_s{q} >> 32, tl.uint32), tl.float32, bitcast=True)",
            ])
    else:
        for q in range(radix):
            if bands == 1:
                io.load(f"{q * w} + lane", "valid", f"r{q}", f"i{q}", f"_in_pair_{q}")
                continue
            values = [(f"_ir{j}", f"_ii{j}") for j in range(bands)]
            for j, (r, i) in enumerate(values):
                io.load(f"{q * w + n * j} + lane", "valid", r, i, f"_in_band_{j}")
            if compact_complex_band or (fold_bands and n > caps.warp_size):
                r, i = _emit_antipodal_band_bin(lines, spec, cfg, values, complex_input=compact_complex_band)
            else:
                r, i = _emit_selected_bin(lines, spec, cfg, values, "band", "_bin_",
                                          reuse_phase=cfg.real_boundary == "packed_r2c_direct")
            if delay_band_phase and q == 0:
                lines.append(f"    r{q}, i{q} = {r}, {i}")
            else:
                position = str(q * w) if delay_band_phase else f"({q * w} + lane)"
                _emit_band_phase(lines, spec, cfg, f"{position} * band", spec.length, "_wr", "_wi")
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
                        idx_expr=_root_index(spec, cfg, f"lane * {q * bands}"),
                        mask_expr=None,
                        r_var=f"_twr_{q}",
                        i_var=f"_twi_{q}",
                        pair_var=f"_tw_pair_{q}",
                    )
                )
                lines.append(f"    r{q}, i{q} = _cmul(r{q}, i{q}, _twr_{q}, _twi_{q})")
        else:
            for q in range(0 if delay_band_phase else 1, radix):
                step = _fmt_float(sign * math.tau / spec.length if delay_band_phase
                                  else sign * math.tau * q * groups / n)
                angle_index = f"lane * (band + {q * bands})" if delay_band_phase else "lane"
                lines.extend(
                    emit_trig(
                        "    ",
                        twiddle_mode=cfg.twiddle_mode,
                        dtype=spec.dtype,
                        angle_expr=phase_angle(angle_index, step, spec.dtype),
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
            root = f"tl.where(_high, (lane & {half - 1}) * {spec.length // (2 * half)}, 0)"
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
    # A short half spectrum leaves one bin outside the aligned strip.
    # Rotate the even bank in its own wave on odd-pitch rows.
    align_pairs = paired_rows and n < caps.warp_size and spec.output_axis.row_pitch % 2 == 1
    if align_pairs:
        lines.extend([
            "    _shift = out_base.to(tl.int32) & 1",
            "    _odd = _shift != 0",
        ])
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

    if grouped_band:
        # The wave transforms are interleaved subsequences of the band.
        # Combine equal frequencies in registers after the second transpose.
        lines.extend(emit_trig(
            "    ", twiddle_mode=cfg.twiddle_mode, dtype=spec.dtype,
            angle_expr=phase_angle(f"group * {k1_expr}", _fmt_float(sign * math.tau / n), spec.dtype),
            cos_var="_wr", sin_var="_wi",
        ))
        lines.append("    r0, i0 = _cmul(r0, i0, _wr, _wi)")
        dims = (1, w, *((2,) * (groups.bit_length() - 1)))
        for component in ("r", "i"):
            lines.append(f"    _bank = tl.reshape(tl.trans({component}0), {dims})")
            _split_register_bank(lines, "_bank", [f"{component}{g}" for g in range(groups)])
        lines.extend(emit_codelet_call(
            "    ", groups, spec.direction,
            [f"r{g}" for g in range(groups)], [f"i{g}" for g in range(groups)],
        ))
        for g in range(groups):
            index = f"({k1_expr} + {g * w}) * {bands} + band"
            io.store(index, "valid", f"r{g}", f"i{g}", f"_out_{g}")
        return name, "\n".join(lines) + "\n", params, (groups,)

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

    if io.coalesces_output() and not adjacent_lines and cfg.reorder_output_in_wave and is_power_of_two(radix):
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
            io.store(index, "valid", f"r{q}", f"i{q}", f"_out_{q}", peer=peer, may_store_dc=(q == 0),
                     packed_result=f"_z{q}" if paired_rows else None, align_pairs=align_pairs)
    if align_pairs:
        lines.extend([
            f"    _even = tl.gather(_z0, tl.broadcast_to((lane + 1) % {w}, {shape}), axis={axis})",
            "    _z0 = tl.where(_odd, _even, _z0)",
            "    _lo = tl.where(_odd, _z1, _z0)",
            "    _hi = tl.where(_odd, _z0, _z1)",
            f"    _z = tl.reshape(tl.join(_lo, _hi), ({pack}, {n}))",
            f"    _pw = tl.cast(out_ptr, tl.pointer_type(tl.uint64)) + out_base + _shift + tl.arange(0, {n})[None, :]",
            "    if (out_ptr.to(tl.uint64) & 15) == 0:",
            "        tl.store(tl.max_contiguous(tl.multiple_of(_pw, (1, 16)), (1, 2)), _z, mask=valid)",
            "    else:",
            "        tl.store(_pw, _z, mask=valid)",
        ])
    elif paired_rows:
        lines.extend([
            f"    _z = tl.reshape(tl.join(_z0, _z1), ({pack}, {n}))",
            f"    tl.store(tl.cast(out_ptr, tl.pointer_type(tl.uint64)) + out_base + tl.arange(0, {n})[None, :], _z, mask=valid)",
        ])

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
    trailing: int = 1, rotate: bool = False, slices: bool = False, expanded_roots: bool = False,
    direct_bands: bool = False,
) -> None:
    """Apply radix-4 DIF, optionally inserting each new frequency digit first."""
    n = spec.length
    pack = cfg.leaf_pack
    sign = _sign(spec.direction)
    factors = _power2_radix4_factors(n)
    use_table = cfg.twiddle_mode in ("table", "table_recurrence")
    if direct_bands:
        assert slices and expanded_roots and factors[0] == 4 and len(factors) > 1
    groups = 1
    for stage_idx, radix in enumerate(factors):
        if radix == 4:
            quarter = n // (4 * groups)
            bg = pack * groups
            if slices:
                lanes = quarter * trailing
                for component, c in (("real", "r"), ("imag", "i")):
                    if direct_bands and stage_idx == 0:
                        continue
                    lines.append(f"    _p = tl.reshape({component}, ({bg}, {4 * lanes}))")
                    for digit, var in enumerate("abcd"):
                        lines.append(f"    {var}{c} = tl.reshape(dsa.extract_slice(_p, [0, {digit * lanes}], "
                                     f"[{bg}, {lanes}], [1, 1]), ({bg * lanes},))")
            elif autosort:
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
                if expanded_roots:
                    lines.append(f"    _root_lane = tl.arange(0, {bg * lanes})")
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
                            if expanded_roots:
                                plane = bg * lanes
                                lines.extend([
                                    f"    _w{m}r = tl.load(roots_ptr + {root_offset} + _root_lane)",
                                    f"    _w{m}i = tl.load(roots_ptr + {root_offset + plane} + _root_lane)",
                                ])
                                root_offset += 2 * plane
                            else:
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
            if direct_bands and quarter == 1:
                return
            jr = _radix_join_expr(["y0r", "y1r", "y2r", "y3r"], 4)
            ji = _radix_join_expr(["y0i", "y1i", "y2i", "y3i"], 4)
            if slices:
                for component, c in (("real", "r"), ("imag", "i")):
                    if expanded_roots:
                        lines.append(f"    {component} = tl.zeros(({n * trailing},), tl.float32)")
                        for digit in range(4):
                            lines.append(f"    {component} = dsa.insert_slice({component}, y{digit}{c}, "
                                         f"[{digit * groups * lanes}], [{groups * lanes}], [1])")
                    else:
                        lines.append(f"    {component} = tl.zeros(({pack}, {n * trailing}), tl.float32)")
                        for digit in range(4):
                            lines.append(f"    {component} = dsa.insert_slice({component}, "
                                         f"tl.reshape(y{digit}{c}, ({pack}, {groups * lanes})), "
                                         f"[0, {digit * groups * lanes}], [{pack}, {groups * lanes}], [1, 1])")
                    if rotate and quarter == 1:
                        lines.append(f"    {component} = tl.reshape(tl.permute(tl.reshape({component}, "
                                     f"({pack}, 4, {groups}, {trailing})), (0, 3, 1, 2)), ({pack}, {n * trailing}))")
            elif autosort:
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
        elif slices:
            for component in ("real", "imag"):
                if direct_bands:
                    tag = "r" if component == "real" else "i"
                    lines += [
                        f"    _p = tl.reshape({component}, ({groups}, {2 * trailing}))",
                        f"    _a = tl.reshape(dsa.extract_slice(_p, [0, 0], [{groups}, {trailing}], [1, 1]), ({groups * trailing},))",
                        f"    _b = tl.reshape(dsa.extract_slice(_p, [0, {trailing}], [{groups}, {trailing}], [1, 1]), ({groups * trailing},))",
                        f"    y0{tag}, y1{tag} = _a + _b, _a - _b",
                    ]
                    continue
                if expanded_roots:
                    lines.extend([
                        f"    _p = tl.reshape({component}, ({groups}, {2 * trailing}))",
                        f"    _a = tl.reshape(dsa.extract_slice(_p, [0, 0], [{groups}, {trailing}], [1, 1]), ({groups * trailing},))",
                        f"    _b = tl.reshape(dsa.extract_slice(_p, [0, {trailing}], [{groups}, {trailing}], [1, 1]), ({groups * trailing},))",
                        f"    {component} = tl.zeros(({n * trailing},), tl.float32)",
                        f"    {component} = dsa.insert_slice({component}, _a + _b, [0], [{groups * trailing}], [1])",
                        f"    {component} = dsa.insert_slice({component}, _a - _b, [{groups * trailing}], [{groups * trailing}], [1])",
                    ])
                    continue
                lines.extend([
                    f"    _p = tl.reshape({component}, ({pack * groups}, {2 * trailing}))",
                    f"    _a = tl.reshape(dsa.extract_slice(_p, [0, 0], [{pack * groups}, {trailing}], [1, 1]), "
                    f"({pack}, {groups * trailing}))",
                    f"    _b = tl.reshape(dsa.extract_slice(_p, [0, {trailing}], [{pack * groups}, {trailing}], [1, 1]), "
                    f"({pack}, {groups * trailing}))",
                    f"    {component} = tl.zeros(({pack}, {n * trailing}), tl.float32)",
                    f"    {component} = dsa.insert_slice({component}, _a + _b, [0, 0], "
                    f"[{pack}, {groups * trailing}], [1, 1])",
                    f"    {component} = dsa.insert_slice({component}, _a - _b, [0, {groups * trailing}], "
                    f"[{pack}, {groups * trailing}], [1, 1])",
                ])
                if rotate:
                    lines.append(f"    {component} = tl.reshape(tl.permute(tl.reshape({component}, "
                                 f"({pack}, 2, {groups}, {trailing})), (0, 3, 1, 2)), ({pack}, {n * trailing}))")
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
    if short_static_exchange(caps) and is_power_of_two(n):
        # When even one CTA per core barely fits the grid, a sequence
        # of cross-lane swaps cannot overlap other rows. Materialize the
        # peer permutation once, with one private tile per CTA.
        lanes = caps.warp_size * io.cfg.num_warps
        size = n * pack
        if (io.spec.real_boundary == "packed_r2c" and n > caps.warp_size
                and size <= 2 * lanes and io.spec.batch_hint <= pack * caps.multiprocessor_count
                and size * io.spec.complex_bytes <= caps.max_shared_memory_bytes):
            io.lines.extend([
                emit_smem_alloc("_mirror_r", size, io.spec.real_dtype_str),
                emit_smem_alloc("_mirror_i", size, io.spec.real_dtype_str),
                f"    _slot = tl.arange(0, {size})",
                f"    tl.store({smem_ptr('_mirror_r', '_slot')}, tl.reshape(real, ({size},)))",
                f"    tl.store({smem_ptr('_mirror_i', '_slot')}, tl.reshape(imag, ({size},)))",
                emit_smem_barrier(),
                f"    _peer = tl.arange(0, {pack})[:, None] * {n} + ({peer_index})",
                f"    _pr = tl.load({smem_ptr('_mirror_r', '_peer')})",
                f"    _pi = tl.load({smem_ptr('_mirror_i', '_peer')})",
            ])
            return "_pr", "_pi"
        # Negating the frequency flips only bits above its lowest set bit.
        # The flip mask is invariant during these exchanges, even after
        # digit reversal. Swap each fixed pair of banks independently.
        io.lines.append(f"    _flip = idx ^ ({peer_index})")
        for value, peer in (("real", "_pr"), ("imag", "_pi")):
            io.lines.append(f"    {peer} = {value}")
            for bit in range(n.bit_length() - 1):
                stride = 1 << bit
                outer = n * pack // (2 * stride)
                io.lines.extend([
                    f"    _pair = tl.reshape({peer}, ({outer}, 2, {stride}))",
                    "    _lo, _hi = tl.split(tl.permute(_pair, (0, 2, 1)))",
                    f"    _swap = tl.reshape(tl.permute(tl.join(_hi, _lo), (0, 2, 1)), ({pack}, {n}))",
                    f"    {peer} = tl.where((_flip & {stride}) != 0, _swap, {peer})",
                ])
        return "_pr", "_pi"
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


def _vector_root_elements(length: int, points: int = 0) -> int:
    if points:
        return 6 * (points // 4) * ((length.bit_length() - 2) // 2)
    return 6 * sum(length // 4 ** stage for stage in range(1, (length.bit_length() - 1) // 2 + 1)
                   if length // 4 ** stage > 1)


def _vector_root_axes(spec: TransformSpec, cfg: OptimizationConfig, partitions: int) -> tuple[int, ...]:
    if spec.matrix_fourstep_stage == "short_axis":
        return (spec.output_axis.lines,)
    if cfg.twiddle_mode not in ("table", "table_recurrence"):
        return ()
    if cfg.algorithm == "vector_ct2d":
        return vector_ct_factors(spec.length)
    if cfg.algorithm == "vector_radix4":
        return (spec.length,)
    if cfg.algorithm == "fused_tensor":
        if cfg.exchange == "tle_smem":
            return ()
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
    expanded = _vector_ct_expanded_roots(spec, cfg)
    points = a * b if expanded else 0
    _emit_dif_register_stages(
        lines, replace(spec, length=a), cfg, autosort=True, root_offset=offset,
        trailing=b, rotate=not expanded, slices=spec.vector_structured_axis, expanded_roots=expanded,
    )
    offset += _vector_root_elements(a, points)
    if cfg.twiddle_mode in ("table", "table_recurrence"):
        cross = offset + _vector_root_elements(b, points)
        lines.extend([
            f"    _cross = tl.arange(0, {a * b})" + ("" if expanded else "[None, :]"),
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
    if expanded:
        for part in ("real", "imag"):
            lines.append(f"    {part} = tl.reshape(tl.trans(tl.reshape({part}, ({a}, {b}))), ({a * b},))")
    _emit_dif_register_stages(
        lines, replace(spec, length=b), cfg, autosort=True, root_offset=offset, trailing=a,
        slices=spec.vector_structured_axis, expanded_roots=expanded,
    )


def _vector_ct_expanded_roots(spec, cfg):
    return (cfg.algorithm == "vector_ct2d" and cfg.io_layout == "contiguous"
            and cfg.real_boundary in ("none", "packed_r2c", "packed_c2r")
            and not (spec.input_axis or spec.output_axis)
            and cfg.leaf_pack == 1 and spec.vector_expanded_roots and cfg.twiddle_mode == "table")


def _emit_structured_axis(spec, cfg, name, params, lines):
    n, pack = spec.length, cfg.leaf_pack
    first = cfg.io_layout == "fourstep_row"
    pitch = spec.n2 if first else spec.n1
    lines += [
        f"    tile = tl.program_id(0).to(tl.int64) * {pack}",
        f"    r = tl.arange(0, {n})[:, None]",
        f"    lane = tl.arange(0, {2 * pack})[None, :]",
        f"    src = 2 * (r * {pitch} + tile) + lane",
    ]
    # Only the internal transpose is planar. Its two components share a
    # single complex allocation and the same outer stride as interleaved IO.
    if spec.vector_planar_scratch and not first:
        lines += [
            f"    local = r * {pitch} + tile + tl.arange(0, {pack})[None, :]",
            f"    real = tl.reshape(tl.load(in_ptr + 2 * outer * in_dist + local), ({n * pack},))",
            f"    imag = tl.reshape(tl.load(in_ptr + 2 * outer * in_dist + {n * pitch} + local), ({n * pack},))",
        ]
    else:
        lines += [
            "    raw = tl.load(in_ptr + 2 * outer * in_dist + src)",
            f"    real, imag = tl.split(tl.reshape(raw, ({n * pack}, 2)))",
        ]
    if spec.bluestein_middle:
        # Forward and inverse FFTs along the same axis surround a
        # pointwise multiply. The spectrum follows the forward output order.
        stage = replace(cfg, io_layout="contiguous")
        _emit_dif_register_stages(lines, replace(spec, direction="forward"), stage,
                                  autosort=True, trailing=pack, slices=True, expanded_roots=True)
        lines += [
            "    spectrum = tl.load(spectrum_ptr + src)",
            f"    wr, wi = tl.split(tl.reshape(spectrum, ({n * pack}, 2)))",
            "    real, imag = _cmul(real, imag, wr, wi)",
            "    roots_ptr = reciprocal_roots_ptr",
        ]
    _emit_dif_register_stages(lines, spec, replace(cfg, io_layout="contiguous"),
                              autosort=True, trailing=pack, slices=True,
                              expanded_roots=spec.vector_expanded_roots)
    if first:
        lines += [
            "    phase = tl.load(twiddle_ptr + src)",
            f"    wr, wi = tl.split(tl.reshape(phase, ({n * pack}, 2)))"
            if spec.vector_expanded_roots else
            f"    wr, wi = tl.split(tl.reshape(phase, (1, {n * pack}, 2)))",
            "    real, imag = _cmul(real, imag, wr, wi)",
        ]
        for part in ("real", "imag"):
            lines.append(f"    {part} = tl.reshape(tl.trans(tl.reshape({part}, ({n}, {pack}))), ({n * pack},))")
        if spec.vector_planar_scratch:
            lines += [
                f"    dst = (tile + tl.arange(0, {pack})[:, None]) * {n} + tl.arange(0, {n})[None, :]",
                f"    tl.store(out_ptr + 2 * outer * out_dist + dst, tl.reshape(real, ({pack}, {n})))",
                f"    tl.store(out_ptr + 2 * outer * out_dist + {n * pitch} + dst, tl.reshape(imag, ({pack}, {n})))",
            ]
            return name, "\n".join(lines) + "\n", params, ()
        lines += [
            f"    dst = 2 * (tile + tl.arange(0, {pack})[:, None]) * {n} + tl.arange(0, {2 * n})[None, :]",
            f"    value = tl.reshape(tl.join(real, imag), ({pack}, {2 * n}))",
        ]
    else:
        lines += [
            "    dst = src",
            f"    value = tl.reshape(tl.join(real, imag), ({n}, {2 * pack}))",
        ]
    lines.append("    tl.store(out_ptr + 2 * outer * out_dist + dst, value)")
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_leaf(spec, cfg):
    n, pack = spec.length, cfg.leaf_pack
    name = f"v2_{cfg.algorithm}_{spec.direction}_n{n}_p{pack}_{cfg.io_mode}_{cfg.twiddle_mode}"
    params = _leaf_parameters(spec, cfg, cfg.twiddle_mode in ("table", "table_recurrence"))
    expanded = _vector_ct_expanded_roots(spec, cfg)
    if expanded and cfg.real_boundary == "none":
        name += "_expanded"
        lines = [
            "@triton.jit", f"def {name}({', '.join(params)}):",
            "    row = tl.program_id(0).to(tl.int64)",
            "    if row >= nbatch:",
            "        return",
            f"    lane = tl.arange(0, {2 * n})",
            "    raw = tl.load(in_ptr + 2 * row * in_dist + lane)",
            f"    real, imag = tl.split(tl.reshape(raw, ({n}, 2)))",
        ]
        _emit_vector_ct2d(lines, spec, cfg, 0)
        lines.extend([
            f"    raw = tl.reshape(tl.join(real, imag), ({2 * n},))",
            "    tl.store(out_ptr + 2 * row * out_dist + lane, raw)",
        ])
        if spec.vector_persistent_axis:
            name += "_persistent"
            lines[1] = f"def {name}({', '.join(params)}):"
            lines[2:5] = ["    for row in range(tl.program_id(0).to(tl.int64), nbatch, tl.num_programs(0)):"]
            lines[3:] = ["    " + line for line in lines[3:]]
        return name, "\n".join(lines) + "\n", params, ()
    if expanded and cfg.real_boundary == "packed_c2r":
        name += "_expanded"
        lines = [
            "@triton.jit", f"def {name}({', '.join(params)}):",
            "    row = tl.program_id(0).to(tl.int64)",
            "    if row >= nbatch:",
            "        return",
            f"    idx = tl.arange(0, {n})",
            f"    words = tl.arange(0, {4 * n})",
            f"    raw = tl.load(in_ptr + 2 * row * in_dist + words, words < {2 * n + 2}, 0.0)",
            "    real, imag = tl.gather(raw, 2 * idx, 0), tl.gather(raw, 2 * idx + 1, 0)",
            f"    mirror = 2 * ({n} - idx)",
            "    _peer_r, _peer_i = tl.gather(raw, mirror, 0), tl.gather(raw, mirror + 1, 0)",
            "    _peer_i = tl.where(idx == 0, 0.0, _peer_i)",
            f"    phase = tl.load(roots_ptr + tl.arange(0, {2 * n}))",
            f"    wr, wi = tl.split(tl.reshape(phase, ({n}, 2)))",
            "    dr, di = real - _peer_r, imag + _peer_i",
            "    real = tl.where(idx == 0, real + _peer_r, real + _peer_r - (wi * dr + wr * di))",
            "    imag = tl.where(idx == 0, dr, imag - _peer_i + (wr * dr - wi * di))",
        ]
        _emit_vector_ct2d(lines, spec, cfg, 4 * n)
        lines.extend([
            f"    value = tl.reshape(tl.join(real, imag), ({2 * n},))",
            f"    tl.store(out_ptr + row * out_dist + tl.arange(0, {2 * n}), value)",
        ])
        return name, "\n".join(lines) + "\n", params, ()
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
    if spec.vector_structured_axis and spec.io_layout != "contiguous":
        name += "_expanded" if spec.vector_expanded_roots else "_sliced"
        if spec.vector_planar_scratch:
            name += "_planar"
        if spec.bluestein_middle:
            name += "_bluestein_middle"
            params[4:4] = ["reciprocal_roots_ptr", "spectrum_ptr"]
        lines[1] = f"def {name}({', '.join(params)}):"
        return _emit_structured_axis(spec, cfg, name, params, lines)
    src, dst = spec.input_axis, spec.output_axis
    if cfg.algorithm == "vector_radix4" and vector_padded_columns(spec):
        tile = cfg.tile_size
        entry = name + f"_padded_columns_t{tile}"
        lines = [
            "@triton.jit", f"def {entry}({', '.join(params)}):",
            "    if nbatch == 0:", "        return",
            "    plane = tl.program_id(1).to(tl.int64)",
            f"    row = tl.arange(0, {n})[:, None]",
            f"    word = tl.program_id(0) * {2 * tile} + tl.arange(0, {2 * tile})",
            f"    src = 2 * (plane * {src.plane_pitch} + row * {src.row_pitch}) + word[None, :]",
            f"    raw = tl.load(in_ptr + src, word[None, :] < {2 * src.lines}, 0.0)",
            f"    real, imag = tl.split(tl.reshape(raw, ({n * tile}, 2)))",
        ]
        _emit_dif_register_stages(lines, spec, cfg, autosort=True, trailing=tile, slices=True)
        lines += [
            f"    value = tl.reshape(tl.join(real, imag), ({n}, {2 * tile}))",
            f"    dst = 2 * (plane * {dst.plane_pitch} + row * {dst.row_pitch}) + word[None, :]",
            f"    tl.store(out_ptr + dst, value, word[None, :] < {2 * dst.row_pitch})",
        ]
        return entry, "\n".join(lines) + "\n", params, ()
    volume_tile = (cfg.algorithm == "vector_radix4" and vector_volume_axis(spec)
                   and cfg.twiddle_mode == "table" and src.lines % pack == 0)
    if volume_tile and src.transposed:
        entry = name + "_cyclic_load"
        lines = [
            "@triton.jit", f"def {entry}({', '.join(params)}):",
            f"    tile = tl.program_id(0).to(tl.int64) * {pack}",
            f"    row = tile % {src.lines}",
            f"    batch = tile // {src.lines}",
            f"    k = tl.arange(0, {n})",
            f"    base = 2 * (batch * {src.plane_pitch} + row)",
            f"    lane = tl.arange(0, {2 * pack})",
            f"    offset = base + k[:, None] * {2 * src.row_pitch} + lane[None, :]",
            "    raw = tl.load(in_ptr + offset, tile < nbatch, 0.0)",
            f"    real, imag = tl.split(tl.reshape(raw, ({n * pack}, 2)))",
        ]
        inverse = cfg.real_boundary == "packed_c2r"
        if inverse:
            lines.extend([
                f"    end = tl.load(in_ptr + base + {2 * n * src.row_pitch} + lane, tile < nbatch, 0.0)",
                f"    nyquist, unused = tl.split(tl.reshape(end, ({pack}, 2)))",
                f"    pos = tl.arange(0, {n * pack})",
                f"    peer = (({n} - pos // {pack}) % {n}) * {pack} + pos % {pack}",
                f"    _peer_r = tl.reshape(tl.gather(real, peer, 0), ({n}, {pack}))",
                f"    _peer_i = tl.reshape(tl.gather(imag, peer, 0), ({n}, {pack}))",
                f"    real = tl.reshape(real, ({n}, {pack}))",
                f"    imag = tl.reshape(imag, ({n}, {pack}))",
                "    _peer_r = tl.where(k[:, None] == 0, nyquist[None, :], _peer_r)",
                f"    phase = tl.load(roots_ptr + tl.arange(0, {2 * n}))",
                f"    _wr, _wi = tl.split(tl.reshape(phase, ({n}, 1, 2)))",
            ])
            _LeafIO(spec, cfg, lines)._combine_hermitian_pairs("k[:, None]", "real", "imag")
        _emit_dif_register_stages(lines, spec, replace(cfg, batch_pack=1), root_offset=4 * n if inverse else 0,
                                  autosort=True, trailing=pack, slices=True, expanded_roots=True)
        lines.extend([
            f"    real = tl.trans(tl.reshape(real, ({n}, {pack})))",
            f"    imag = tl.trans(tl.reshape(imag, ({n}, {pack})))",
            f"    value = tl.reshape(tl.join(real, imag), ({pack}, {2 * n}))",
            f"    dst = {dst.plane_pitch if inverse else 2 * dst.plane_pitch} * batch + (row + tl.arange(0, {pack})) * {2 * n}",
            f"    tl.store(out_ptr + dst[:, None] + tl.arange(0, {2 * n})[None, :], value, tile < nbatch)",
        ])
        return entry, "\n".join(lines) + "\n", params, ()
    if (cfg.algorithm == "vector_radix4" and spec.vector_structured_axis
            and (cfg.real_boundary == "none" or volume_tile)
            and src and dst and not src.transposed and dst.transposed):
        entry = name + "_cyclic_store"
        lines = [
            "@triton.jit", f"def {entry}({', '.join(params)}):",
            f"    tile = tl.program_id(0).to(tl.int64) * {pack}",
            f"    row = tile % {src.lines}",
            f"    batch = tile // {src.lines}",
            f"    src = batch * {src.plane_pitch} + (row + tl.arange(0, {pack})[:, None]) * {n}",
        ]
        forward = cfg.real_boundary == "packed_r2c_direct"
        if forward:
            lines += [
                f"    real = tl.trans(tl.load(in_ptr + src + tl.arange(0, {n})[None, :], tile < nbatch, 0.0))",
                f"    imag = tl.zeros(({n}, {pack}), tl.float32)",
            ]
        else:
            lines += [
                f"    raw = tl.load(in_ptr + 2 * src + tl.arange(0, {2 * n})[None, :], tile < nbatch, 0.0)",
                f"    real, imag = tl.split(tl.reshape(raw, ({pack}, {n}, 2)))",
                "    real, imag = tl.trans(real), tl.trans(imag)",
            ]
        _emit_dif_register_stages(lines, spec, replace(cfg, batch_pack=1),
                                  autosort=True, trailing=pack, slices=True, expanded_roots=True)
        mask = "tile < nbatch"
        if forward:
            lines += [
                f"    bin_id = tl.arange(0, {n * pack}) // {pack}",
                f"    imag = tl.where((bin_id == 0) | (bin_id == {n // 2}), 0.0, imag)",
            ]
            mask = f"(tile < nbatch) & (tl.arange(0, {n})[:, None] <= {n // 2})"
        lines += [
            f"    dst = 2 * (batch * {dst.plane_pitch} + row + tl.arange(0, {n})[:, None] * {dst.row_pitch})",
            f"    raw = tl.reshape(tl.join(real, imag), ({n}, {2 * pack}))",
            f"    tl.store(out_ptr + dst + tl.arange(0, {2 * pack})[None, :], raw, {mask})",
        ]
        return entry, "\n".join(lines) + "\n", params, ()
    if cfg.algorithm == "vector_radix4" and src and dst and src.transposed and dst.transposed:
        entry = name + ("_strided_expanded" if spec.vector_expanded_roots else "_strided")
        lines[1] = f"def {entry}({', '.join(params)}):"
        lines += [
            f"    tile = tl.program_id(0).to(tl.int64) * {pack}",
            f"    r = tl.arange(0, {n})[:, None] * {src.row_pitch}",
            f"    lane = tl.arange(0, {2 * pack})[None, :]",
            f"    pos = 2 * (r + tile % {src.lines}) + lane",
            f"    src = 2 * (tile // {src.lines}) * {src.plane_pitch} + pos",
            "    raw = tl.load(in_ptr + src, tile < nbatch, 0.0)",
            f"    real, imag = tl.split(tl.reshape(raw, ({n * pack}, 2)))",
        ]
        _emit_dif_register_stages(lines, spec, replace(cfg, batch_pack=1),
                                  autosort=True, trailing=pack, slices=True,
                                  expanded_roots=spec.vector_expanded_roots)
        lines += [
            f"    dst = 2 * (tile // {dst.lines}) * {dst.plane_pitch} + pos",
            f"    value = tl.reshape(tl.join(real, imag), ({n}, {2 * pack}))",
            "    tl.store(out_ptr + dst, value, tile < nbatch)",
        ]
        return entry, "\n".join(lines) + "\n", params, ()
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
    dense_complex_rows = (src and dst and not (src.transposed or dst.transposed or src.inner_lines or dst.inner_lines)
                          and src.row_pitch == dst.row_pitch == n and cfg.real_boundary == "none"
                          and pack * spec.complex_bytes >= 8 * VECTOR_DIF_SECTOR_WORDS)
    if cfg.algorithm == "vector_radix4" and (dense_complex_rows or (
        cfg.real_boundary == "packed_c2r" and dense_vector_real_rows(spec)
    )):
        lines.append("    real, imag = tl.trans(real), tl.trans(imag)")
        _emit_dif_register_stages(lines, spec, replace(cfg, batch_pack=1), autosort=True,
                                  trailing=pack, slices=True, root_offset=offset)
        lines.extend([
            f"    real = tl.trans(tl.reshape(real, ({n}, {pack})))",
            f"    imag = tl.trans(tl.reshape(imag, ({n}, {pack})))",
        ])
    elif cfg.algorithm == "vector_ct2d":
        if spec.vector_structured_axis:
            entry = name + ("_expanded" if expanded else "_sliced")
            lines[1] = f"def {entry}({', '.join(params)}):"
            name = entry
        _emit_vector_ct2d(lines, spec, cfg, offset)
        if expanded:
            lines.append(f"    real, imag = tl.reshape(real, (1, {n})), tl.reshape(imag, (1, {n}))")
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


def _expanded_vector_plane(spec, cfg, partitions):
    axes = tensor_axes(spec)
    return (spec.vector_structured_axis and cfg.io_mode == "vector_interleaved"
            and partitions == 1 and len(axes) == 2 and axes[0] == axes[1]
            and axes[1] // 4 >= VECTOR_DIF_SECTOR_WORDS)


def _emit_complex_pairs(lines, read, offsets, reals, imags):
    """Adjacent FP32 complex values with a runtime guard for offset suballocations."""
    ptr = "in_ptr" if read else "out_ptr"
    lines.append(f"    if ({ptr}.to(tl.uint64) & 15) == 0:")
    for aligned in (True, False):
        if not aligned:
            lines.append("    else:")
        for offset, r, i in zip(offsets, reals, imags, strict=True):
            addr = f"tl.cast({ptr}, tl.pointer_type(tl.uint64)) + ({offset})"
            if aligned:
                addr = f"tl.max_contiguous(tl.multiple_of({addr}, 16), 2)"
            if read:
                lines.extend([
                    f"        v = tl.load({addr})",
                    f"        {r} = tl.cast(tl.cast(v, tl.uint32), tl.float32, bitcast=True)",
                    f"        {i} = tl.cast(tl.cast(v >> 32, tl.uint32), tl.float32, bitcast=True)",
                ])
            else:
                lines.extend([
                    f"        lo = tl.cast(tl.cast({r}, tl.uint32, bitcast=True), tl.uint64)",
                    f"        hi = tl.cast(tl.cast({i}, tl.uint32, bitcast=True), tl.uint64)",
                    f"        tl.store({addr}, lo | (hi << 32))",
                ])


def _emit_resident_planes(spec: TransformSpec, cfg: OptimizationConfig):
    """Two Stockham digits per axis. Store a whole digit bank in lane order."""
    forward = spec.tensor_real_forward
    complex_plane = not (forward or spec.tensor_real_inverse)
    folded = not complex_plane and cfg.batch_pack == 1
    h, w = spec.n1, spec.n2 // 2 if folded else spec.n2
    n, half = h * w, spec.n2 // 2 + 1
    edge = "c2c" if complex_plane else "fold" if folded else "pair"
    name = f"v2_plane_{spec.direction}_{h}x{w}_{edge}"
    if spec.tensor_plane_columns:
        name += f"_columns{spec.tensor_plane_columns}"
    distance = "in_dist" if forward else "out_dist"
    params = _leaf_parameters(spec, cfg, True)
    lines = ["@triton.jit", f"def {name}({', '.join(params)}):",
             f"    row = tl.program_id(0).to(tl.int64) * {cfg.batch_pack}",
             "    if row >= nbatch:", "        return",
             f"    pitch = {distance} // {h}",
             emit_smem_alloc("sr", n, "tl.float32"), emit_smem_alloc("si", n, "tl.float32")]

    # Alternate producer banks. A new store cannot overwrite data
    # still needed by another wave from the previous stage.
    alternate = cfg.smem_buffers == 2 and not (complex_plane or folded)
    if alternate:
        lines.extend([emit_smem_alloc("tr", n, "tl.float32"), emit_smem_alloc("ti", n, "tl.float32")])

    # Within each group, plane p starts at row p and subsequent rows
    # are separated by the middle dimension. Pairs can cross groups.
    stride = spec.tensor_plane_columns or 1
    if complex_plane:
        lines.append(f"    base = ((row // {stride}) * {h * stride} + row % {stride}) * {w}")
    elif stride > 1:
        for label, plane in (("a", "row"), ("b", "(row + 1)")):
            lines.append(f"    z{label} = ({plane} // {stride}) * {h * stride} + {plane} % {stride}")
        lines.extend([f"    sample_step = {stride} * pitch", f"    bin_step = {stride * half}"])
    elif not folded:
        lines.extend([f"    za = row * {h}", f"    zb = za + {h}", "    sample_step = pitch", f"    bin_step = {half}"])

    def load(index, r, i, mask=None, ptr="in_ptr"):
        lines.extend(emit_complex_load(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr=ptr, idx_expr=index,
            mask_expr=mask, r_var=r, i_var=i))

    def store(index, r, i, mask=None):
        lines.extend(emit_complex_store(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr", idx_expr=index,
            mask_expr=mask, r_expr=r, i_expr=i))

    def complex_edge(read, radix):
        step = b * stride * w if read else c
        offsets = [f"base + y * {stride * w} + x + {j * step}" for j in range(radix)]
        _emit_complex_pairs(lines, read, offsets, [f"r{j}" for j in range(radix)], [f"i{j}" for j in range(radix)])

    def start(y, x, r, i):
        if folded and not forward:
            # X[y,x] and conj(X[-y,w-x]) recover even and odd samples.
            # Absorb the inverse's factor of two in the unnormalized sum.
            load(f"row * in_dist + ({y}) * {half} + {x}", "ar", "ai")
            load(f"row * in_dist + (({h} - ({y})) % {h}) * {half} + {w} - {x}", "br", "bi")
            load(f"{x} * {h}", "wr", "wi", ptr="roots_ptr")
            lines.extend([f"    {r} = (ar + br) - (wi * (ar - br) + wr * (ai + bi))",
                          f"    {i} = (ai - bi) + (wr * (ar - br) - wi * (ai + bi))"])
            return
        if folded:
            sample = f"row * in_dist + ({y}) * pitch + 2 * {x}"
            lines.append(f"    {r} = tl.load(in_ptr + {sample})")
            lines.append(f"    {i} = tl.load(in_ptr + {sample} + 1)")
            return
        if forward:
            sample = f"({y}) * sample_step + {x}"
            lines.append(f"    {r} = tl.load(in_ptr + za * pitch + {sample})")
            lines.append(f"    {i} = tl.load(in_ptr + zb * pitch + {sample}, row + 1 < nbatch, 0.0)")
            return
        # Reconstruct both negative frequencies before forming A + i B.
        lines.extend([
            f"    mirror = {x} >= {half}",
            f"    sy = tl.where(mirror, ({h} - ({y})) % {h}, {y})",
            f"    sx = tl.where(mirror, {w} - {x}, {x})",
            f"    src = za * {half} + sy * bin_step + sx",
        ])
        load("src", "ar", "ai")
        load(f"zb * {half} + sy * bin_step + sx", "br", "bi", "row + 1 < nbatch")
        lines.append(f"    {r} = ar - tl.where(mirror, -bi, bi)")
        lines.append(f"    {i} = tl.where(mirror, -ai, ai) + br")

    a, b = cfg.tile_size, h // cfg.tile_size
    c, d = min(8, w // 4), w // min(8, w // 4)
    # In each exchange the physical address is producer_lane * radix + digit.
    # The next axis consumes Y in natural order, with both digits separated.
    for stage, radix in enumerate((a, b, c, d)):
        length = h if stage < 2 else w
        width = (w, w, d, c)[stage]
        lines.extend([f"    lane = tl.arange(0, {n // radix})", f"    y = lane // {width}",
                      f"    x = lane % {width}"])
        if not stage and complex_plane:
            complex_edge(True, radix)
        for j in range(radix):
            r, i = f"r{j}", f"i{j}"
            if stage == 0:
                if not complex_plane:
                    start(f"y + {j * b}", "x", r, i)
                continue
            index = (f"({j * w} + x) * {a} + y" if stage == 1 else
                     f"((y % {a}) * {w} + x + {j * d}) * {b} + y // {a}" if stage == 2 else
                     f"(y * {d} + {j}) * {c} + x")
            prefix = "t" if alternate and stage % 2 == 0 else "s"
            for buf, val in ((prefix + "r", r), (prefix + "i", i)):
                lines.append(f"    {val} = tl.load({smem_ptr(buf, index)})")
            if stage % 2 and j:
                digit = "y" if stage == 1 else "x"
                load(f"{digit} * {j * (spec.length // length)}", "wr", "wi", ptr="roots_ptr")
                lines.append(f"    {r}, {i} = _cmul({r}, {i}, wr, wi)")
        lines.extend(emit_codelet_call(
            "    ", radix, spec.direction, [f"r{j}" for j in range(radix)], [f"i{j}" for j in range(radix)]))
        if stage == 3 and complex_plane:
            complex_edge(False, radix)
            break
        if stage == 3 and not forward:
            for j in range(radix):
                if folded:
                    dest = f"row * out_dist + y * pitch + 2 * (x + {j * c})"
                    lines.append(f"    tl.store(out_ptr + {dest}, r{j})")
                    lines.append(f"    tl.store(out_ptr + {dest} + 1, i{j})")
                    continue
                dest = f"y * sample_step + x + {j * c}"
                lines.append(f"    tl.store(out_ptr + za * pitch + {dest}, r{j})")
                lines.append(f"    tl.store(out_ptr + zb * pitch + {dest}, i{j}, row + 1 < nbatch)")
            break
        if stage and not alternate:
            lines.append(emit_smem_barrier())
        dest_bank = "t" if alternate and stage % 2 else "s"
        for component in "ri":
            vals = _join_register_bank([f"{component}{j}" for j in range(radix)])
            ptr = smem_ptr(dest_bank + component, f"tl.arange(0, {n})")
            lines.append(f"    tl.store({ptr}, tl.reshape({vals}, ({n},)))")
        lines.append(emit_smem_barrier())
    if forward:
        # Split Z and conj(Z[-k]) inside the CTA, including DC and Nyquist.
        lines.extend([f"    lane = tl.arange(0, {n})", f"    y = lane // {w}", f"    x = lane % {w}",
                      f"    my = ({h} - y) % {h}", f"    mx = ({w} - x) % {w}"])
        for prefix in ("", "m"):
            x, y = prefix + "x", prefix + "y"
            idx = f"({y} * {c} + {x} % {c}) * {d} + {x} // {c}"
            for comp in "ri":
                lines.append(f"    {prefix}{comp} = tl.load({smem_ptr(dest_bank + comp, idx)})")
        if folded:
            # The DC pair also contains the Nyquist column, including
            # its imaginary part away from self-conjugate rows.
            load(f"x * {h}", "wr", "wi", ptr="roots_ptr")
            lines.extend(["    er, ei = (r + mr) * 0.5, (i - mi) * 0.5",
                          "    dr, di = (r - mr) * 0.5, (i + mi) * 0.5",
                          "    qr, qi = wi * dr + wr * di, wi * di - wr * dr"])
            store(f"row * out_dist + y * {half} + x", "er + qr", "ei + qi")
            store(f"row * out_dist + y * {half} + {w}", "er - qr", "ei - qi", "x == 0")
        else:
            store(f"za * {half} + y * bin_step + x", "(r + mr) * 0.5", "(i - mi) * 0.5", f"x < {half}")
            store(f"zb * {half} + y * bin_step + x", "(i + mi) * 0.5", "(mr - r) * 0.5",
                  f"(x < {half}) & (row + 1 < nbatch)")
    return name, "\n".join(lines) + "\n", params, tuple(sorted({a, b, c, d}))


def _emit_fused_tensor(spec, cfg, partitions, slabs=1):
    first, *rest = tensor_axes(spec)
    width, plane = first // partitions, math.prod(rest)
    shape = (width, *rest)
    n = spec.length // partitions
    name = f"v2_fused_tensor_{spec.direction}_" + "x".join(map(str, spec.tensor_shape)) + f"_p{partitions}"
    sliced = spec.vector_structured_axis and partitions == 1 and (
        not spec.tensor_real_forward or (spec.n0 == 1 and cfg.io_mode == "vector_interleaved")
    )
    if sliced:
        name += "_sliced"
    expanded = _expanded_vector_plane(spec, cfg, partitions)
    if expanded:
        name += "_expanded_roots"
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
    elif spec.tensor_real_inverse and cfg.io_mode == "vector_interleaved":
        assert partitions == 1
        width_in = spec.n2 // 2 + 1
        compact = spec.n1 * width_in
        words = next_power_of_two(2 * compact)
        lines.extend([
            f"    lane = tl.arange(0, {words})",
            f"    raw = tl.load(in_ptr + 2 * row * in_dist + lane, lane < {2 * compact}, 0.0)",
            f"    index = tl.arange(0, {n})",
            f"    k0 = index // {spec.n2}",
            f"    k1 = index % {spec.n2}",
            f"    reflect = k1 >= {width_in}",
            f"    p0 = tl.where(reflect, ({spec.n1} - k0) % {spec.n1}, k0)",
            f"    p1 = tl.where(reflect, {spec.n2} - k1, k1)",
            f"    sample = 2 * (p0 * {width_in} + p1)",
            "    real = tl.gather(raw, sample, axis=0)",
            "    imag = tl.gather(raw, sample + 1, axis=0)",
            "    imag = tl.where(reflect, -imag, imag)",
        ])
    elif partitions == 1 and spec.tensor_real_inverse:
        _emit_tensor_hermitian_load(lines, "    ", spec, cfg, f"tl.arange(0, {n})")
        lines.append("    real, imag = r, i")
    elif partitions == 1:
        lines.extend([
            f"    raw = tl.load(in_ptr + row * in_dist * 2 + tl.arange(0, {2 * n}))",
            f"    real, imag = tl.split(tl.reshape(raw, ({n}, 2)))",
        ])
    elif (width == 1 and 2 < partitions <= 16 and slabs == 1 and cfg.io_mode == "interleaved_pair"
          and not (spec.tensor_real_forward or spec.tensor_real_inverse)):
        lines.append(f"    lane = tl.arange(0, {plane})")
        _emit_folded_tensor_outer(lines, spec, cfg, partitions, plane)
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
    # End in physical row order so the full-complex and real-inverse
    # kernels can write the resident tile in one contiguous store.
    axes = reversed(order) if sliced and not expanded and not spec.tensor_real_forward else order
    for axis in axes:
        length = shape[axis]
        if length == 1:
            continue
        others = tuple(i for i in order if i != axis)
        next_order = (axis, *others) if sliced else (*others, axis)
        perm = tuple(order.index(i) for i in next_order)
        old_shape = tuple(shape[i] for i in order)
        for component in ("real", "imag"):
            value = component
            if perm != tuple(range(len(shape))):
                value = f"tl.permute(tl.reshape({value}, {old_shape}), {perm})"
            lines.append(f"    {component} = tl.reshape({value}, ({n // length}, {length}))")
        if sliced:
            _emit_dif_register_stages(lines, replace(spec, length=length), cfg, autosort=True,
                                      root_offset=offset, trailing=n // length, slices=True,
                                      expanded_roots=expanded)
            offset += _vector_root_elements(length, n if expanded else 0)
        else:
            offset = _emit_vector_axis(lines, spec, cfg, length, n // length, offset)
        order = next_order
    restore = tuple(order.index(i) for i in range(len(shape)))
    if expanded and spec.n0 == 1 and not (spec.tensor_real_forward or spec.tensor_real_inverse):
        # Each strip owns contiguous output rows. Transpose it locally so
        # the store needs neither scattered indices nor a plane-sized join.
        strip = VECTOR_DIF_SECTOR_WORDS
        for part in ("real", "imag"):
            lines.append(f"    {part} = tl.reshape({part}, ({spec.n2}, {spec.n1}))")
        for start in range(0, spec.n1, strip):
            for part in ("real", "imag"):
                lines.append(f"    {part}_slab = dsa.extract_slice({part}, [0, {start}], [{spec.n2}, {strip}], [1, 1])")
            lines.extend([
                "    pair = tl.join(tl.trans(real_slab), tl.trans(imag_slab))",
                f"    word = tl.arange(0, {2 * strip * spec.n2})",
                f"    tl.store(out_ptr + 2 * row * out_dist + {2 * start * spec.n2} + word,"
                f" tl.reshape(pair, ({2 * strip * spec.n2},)))",
            ])
        return name, "\n".join(lines) + "\n", params, ()
    if expanded:
        # Restore physical order while writing each output tile. This keeps
        # the full plane permutation and interleave out of the live tile.
        assert order == (1, 0)
        columns = spec.n2 // 2 + 1 if spec.tensor_real_forward else spec.n2
        output = spec.n1 * columns
        chunk = min(n // 2, 512)
        lines.extend(f"    {part} = tl.reshape({part}, ({n},))" for part in ("real", "imag"))
        for start in range(0, output, chunk):
            count = min(chunk, output - start)
            tile = next_power_of_two(count)
            lines.extend([
                f"    k = {start} + tl.arange(0, {tile})",
                f"    src = tl.where(k < {output}, (k % {columns}) * {spec.n1} + k // {columns}, 0)",
                "    r = tl.gather(real, src, 0)",
            ])
            if spec.tensor_real_inverse:
                lines.append(f"    tl.store(out_ptr + row * out_dist + k, r, k < {output})")
            else:
                lines.extend([
                    "    i = tl.gather(imag, src, 0)",
                    f"    pair = tl.reshape(tl.join(r, i), ({2 * tile},))",
                    f"    q = tl.arange(0, {2 * tile})",
                    f"    tl.store(out_ptr + 2 * (row * out_dist + {start}) + q, pair, q < {2 * count})",
                ])
        return name, "\n".join(lines) + "\n", params, ()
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
    separate = spec.input_axis and spec.input_axis.real_pair_stride
    combine = spec.output_axis and spec.output_axis.real_pair_stride
    if separate or combine:
        width = (separate or combine) // 2 + 1
        lines.append(f"    bin_id = row % {width}")
        lines.append(f"    reflected = tl.where(bin_id == 0, 0, {2 * width - 1} - 2 * bin_id)")

    if separate:
        # Recover both horizontal spectra from Z(k) and conj(Z(-k))
        # before applying the vertical transform.
        for j in range(0, n, 2):
            for tag, extra in (("a", ""), ("b", " + reflected")):
                lines.extend(emit_complex_load(
                    "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="in_ptr",
                    idx_expr=f"in_base + {j // 2 * separate}{extra}", mask_expr="valid",
                    r_var=tag + "r", i_var=tag + "i"))
            lines.extend([
                f"    ar_{j}, ai_{j} = (ar + br) * 0.5, (ai - bi) * 0.5",
                f"    ar_{j+1}, ai_{j+1} = (ai + bi) * 0.5, (br - ar) * 0.5",
            ])
    else:
        for i in range(n):
            io.load(str(i), "valid", f"ar_{i}", f"ai_{i}", f"_in_p_{i}")

    src_prefix = _emit_register_axis(lines, "a", factors, sign, spec.direction)
    if combine:
        for j in range(0, n, 2):
            lines.extend([
                f"    ar, br = {src_prefix}r_{j}, {src_prefix}r_{j+1}",
                f"    ai = tl.where(bin_id == 0, 0., {src_prefix}i_{j})",
                f"    bi = tl.where(bin_id == 0, 0., {src_prefix}i_{j+1})",
            ])
            for mirror in (False, True):
                extra = " + reflected" if mirror else ""
                lines.extend(emit_complex_store(
                    "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
                    idx_expr=f"out_base + {j // 2 * combine}{extra}",
                    mask_expr="valid & (bin_id != 0)" if mirror else "valid",
                    r_expr="ar + bi" if mirror else "ar - bi", i_expr="br - ai" if mirror else "br + ai"))
    else:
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
    split = spec.ct2d_split()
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
    packed_components = pack_stockham_components(caps, spec, cfg)
    # The odd high digit occupies a padded bank through the binary stages.
    # It is split off before the final codelet, so padding never contributes
    # to any valid lane and the roots still use the true transform period.
    padded = next_power_of_two(n)

    def lane_block(radix, stage):
        if n != padded:
            return padded // next_power_of_two(radix)
        if cfg.packed_register_exchange:
            return n // radix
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
        bank_radix = next_power_of_two(next_radix)
        if padded != n:
            groups = padded // (radix * span * bank_radix)
            pads, bit_axes = 0, ()
        if interleaved:
            shape = (*bit_axes, bank_radix, groups, span, pack, radix)
            group, inner, slot, digit, next_digit = pads + 1, pads + 2, pads + 3, pads + 4, pads
            padding = tuple(range(pads))
        else:
            shape = (pack, *bit_axes, bank_radix, groups, span, radix)
            group, inner, slot, digit, next_digit = pads + 2, pads + 3, 0, pads + 4, pads + 1
            padding = tuple(range(1, pads + 1))
        lane_axes = (group, digit, inner)
        order = (*lane_axes, slot) if interleaved and not last else (slot, *lane_axes)
        order = (*order, next_digit, *padding)
        banks = (("real", reals), ("imag", imags))
        if packed_components:
            # One bitwise permutation transports both FP32 components.
            # This also avoids a second LDS synchronization per exchange.
            for d in range(radix):
                lines.append(f"    v{d} = tl.cast(tl.cast(r{d}, tl.uint32, bitcast=True), tl.uint64)"
                             f" | (tl.cast(tl.cast(i{d}, tl.uint32, bitcast=True), tl.uint64) << 32)")
            banks = (("pair", [f"v{d}" for d in range(radix)]),)
        for bank, values in banks:
            lines.append(
                f"    _bank = tl.permute(tl.reshape({_join_register_bank(values)}, {shape}), {order})"
            )
            for _ in bit_axes:
                lines.append("    _bank, _padding = tl.split(_bank)")
            if last:
                lines.append(f"    {bank} = tl.reshape(_bank, ({pack}, {n}))")
            else:
                next_lanes = padded // bank_radix
                layout = (next_lanes, pack, bank_radix) if interleaved else (pack, next_lanes, bank_radix)
                lines.append(f"    _bank = tl.reshape(_bank, {layout})")
                prefix = "v" if bank == "pair" else bank[0]
                next_values = [f"{prefix}{d}" for d in range(bank_radix)]
                _emit_padded_bank_split(lines, "_bank", next_values, pack=pack, lanes=next_lanes,
                                        block=lane_block(next_radix, stage + 1), interleaved=interleaved)
        if packed_components:
            for d in range(next_radix):
                lines.extend([
                    f"    r{d} = tl.cast(tl.cast(v{d}, tl.uint32), tl.float32, bitcast=True)",
                    f"    i{d} = tl.cast(tl.cast(v{d} >> 32, tl.uint32), tl.float32, bitcast=True)",
                ])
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
    if cfg.packed_register_exchange:
        uniform_batch = pack == 1 and cfg.io_layout == "contiguous"
        name += "_packed_exchange" if pack_stockham_components(caps, spec, cfg) else "_component_exchange"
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

    def packed_row(read, block, lanes, reals, imags):
        # Each active thread needs two adjacent bins in its own bank.
        # A shorter bank would need a layout permutation for no gain.
        axis = spec.input_axis if read else spec.output_axis
        real = not read and cfg.real_boundary == "packed_c2r"
        if not (axis and uniform_batch and cfg.packed_register_exchange and spec.dtype == "complex64"
                and caps.warp_size > 32 and caps.supports_grouped_volume_exchange
                and cfg.io_mode == "packed_u64" and (cfg.real_boundary == "none" or real) and block == lanes
                and not axis.transposed and is_power_of_two(n) and lanes >= 2 * cfg.num_warps * caps.warp_size
                and not axis.valid_inner_lines and not axis.real_pair_stride
                and all(p % (4 if real else 2) == 0 for p in (axis.row_pitch, axis.group_pitch, axis.plane_pitch))):
            return False
        if real:
            offsets = [f"out_base // 2 + k + {d * lanes}" for d in range(len(reals))]
        else:
            index = io.input_index if read else io.output_index
            offsets = [index(f"k + {d * lanes}") for d in range(len(reals))]
        _emit_complex_pairs(lines, read, offsets, reals, imags)
        return True

    def load(block, lanes, reals, imags):
        if not is_power_of_two(n):
            # Stockham consumes the high group digits first. Insert the
            # padding at the low group digit that will be consumed last.
            tail = factors[-1]
            bank = next_power_of_two(tail)
            setup("slot", f" & (k % {bank} < {tail})")
            lines.append(f"    k = (k // {bank}) * {tail} + k % {bank}")
        else:
            setup("slot", f" & (k < {lanes})" if block != lanes else "")
        axis = spec.input_axis
        if (spec.volume_strips and cfg.real_boundary == "packed_c2r" and cfg.io_layout == "contiguous"
                and cfg.io_mode == "packed_u64" and spec.dtype == "complex64" and not spec.volume_rotation
                and caps.warp_size > 32 and caps.supports_wave_gather and caps.supports_grouped_volume_exchange
                and axis and not axis.transposed and not axis.inner_lines and not axis.valid_inner_lines
                and not axis.real_pair_stride and is_power_of_two(n) and axis.row_pitch == n + 1
                and block == lanes and pack * lanes == cfg.num_warps * caps.warp_size
                and caps.warp_size % lanes == 0 and pack > 1):
            # Reuse the mirrored lanes of each compact spectrum. A
            # zero lane keeps its own lane number without a borrow.
            # DC takes its partner from the extra Nyquist bin.
            radix = len(reals)
            src = "tl.cast(in_ptr, tl.pointer_type(tl.uint64)) + in_base"
            for d in range(radix):
                lines.append(f"    _raw{d} = tl.load({src} + k + {d * lanes}, mask=valid, other=0)")
            lines.extend([
                f"    _ny = tl.load({src} + {n}, mask=valid & (k == 0), other=0)",
                f"    _partner = slot * {lanes} + ({lanes} - k) % {lanes}",
            ])
            for d, (r, i) in enumerate(zip(reals, imags, strict=True)):
                other = f"_raw{radix - d}" if d else "_ny"
                lines.extend([
                    f"    _peer = tl.where(k == 0, {other}, tl.gather(_raw{radix - 1 - d}, _partner, axis=0))",
                    f"    {r} = tl.cast(tl.cast(_raw{d}, tl.uint32), tl.float32, bitcast=True)",
                    f"    {i} = tl.cast(tl.cast(_raw{d} >> 32, tl.uint32), tl.float32, bitcast=True)",
                    "    _peer_r = tl.cast(tl.cast(_peer, tl.uint32), tl.float32, bitcast=True)",
                    "    _peer_i = tl.cast(tl.cast(_peer >> 32, tl.uint32), tl.float32, bitcast=True)",
                ])
                io._unpack_hermitian_pairs(f"k + {d * lanes}", r, i)
        elif not packed_row(True, block, lanes, reals, imags):
            for digit, (r, i) in enumerate(zip(reals, imags, strict=True)):
                io.load(f"k + {digit * lanes}", "valid", r, i, f"_in_{digit}")
        if cfg.num_warps > 1 and cfg.io_layout == "contiguous":
            lines.extend(["    if in_ptr.to(tl.uint64) == out_ptr.to(tl.uint64):",
                          "        tl.debug_barrier()"])

    def store(block, lanes, reals, imags):
        setup("slot", f" & (k < {lanes})" if block != lanes else "")
        if packed_row(False, block, lanes, reals, imags):
            return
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
            # Matched column pitches already have neighboring bins in
            # adjacent lanes. Reshaping again forces a layout conversion.
            if io.coalesces_output() and not (supports_sector_stockham(caps)
                                              and spec.input_axis == spec.output_axis):
                io.store_pitched(index, "valid", r, i, block, interleaved=True)
            else:
                io.store(index, "valid", r, i, f"_out_{digit}", phase_prepared=rolling_phase)

    def recover(block, lanes, reals, imags):
        # Each low frequency writes its own bin and its reflection.
        # For k=0 the reflected register digit has no borrow. The one
        # remaining self-conjugate input supplies the middle output bin.
        setup("slot", "")
        radix = len(reals)
        lines.append(f"    peer = ({lanes} - k) % {lanes}")
        io._real_phase("k")
        lines.append("    _ak, _bk = _wr, _wi")
        for d in range(radix // 2):
            r, i = reals[radix - 1 - d], imags[radix - 1 - d]
            lines.extend([
                f"    mirror = tl.cast(tl.cast({r}, tl.uint32, bitcast=True), tl.uint64)"
                f" | (tl.cast(tl.cast({i}, tl.uint32, bitcast=True), tl.uint64) << 32)",
                "    vp = tl.gather(mirror, peer, axis=0)",
                f"    pr = tl.where(k == 0, {reals[-d]}, tl.cast(tl.cast(vp, tl.uint32), tl.float32, bitcast=True))",
                f"    pi = tl.where(k == 0, {imags[-d]},"
                " tl.cast(tl.cast(vp >> 32, tl.uint32), tl.float32, bitcast=True))",
            ])
            if d:
                t = -math.pi * d / radix
                lines.append(f"    _wr, _wi = _cmul(_ak, _bk, {_fmt_float(math.cos(t))}, {_fmt_float(math.sin(t))})")
            io.store(f"k + {d * lanes}", "valid", reals[d], imags[d], f"_out{d}",
                     peer=("pr", "pi"), reflected_pair=True, may_store_dc=d == 0, phase_prepared=True)
        lines.extend(emit_complex_store(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr", idx_expr=f"out_base + k + {n//2}",
            mask_expr="valid & (k == 0)", r_expr=reals[radix // 2], i_expr="-" + imags[radix // 2],
        ))

    packed_forward = cfg.real_boundary == "packed_r2c"
    final = (recover if cfg.packed_register_exchange else None) if packed_forward else store
    _emit_stockham_register_stages(lines, spec, cfg, caps, load=load, store=final)
    if final is None:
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


def _rotate_resident_column(io, digit):
    """Apply W_(rows*columns)^(k1*j2) to the transposed row tile."""
    spec, cfg, lines = io.spec, io.cfg, io.lines
    if digit == 1:
        if cfg.twiddle_mode == "table_recurrence":
            io._load_phase("roots_ptr", _root_index(spec, cfg, "k"), "mask", "wr1", "wi1")
        else:
            io._compute_phase("k", _sign(spec.direction) * math.tau / (spec.n1 * spec.n2), "fast_trig")
            lines.append("    wr1, wi1 = _wr, _wi")
    else:
        a = digit // 2
        lines.append(f"    wr{digit}, wi{digit} = _cmul(wr{a}, wi{a}, wr{digit-a}, wi{digit-a})")
    lines.append(f"    r{digit}, i{digit} = _cmul(r{digit}, i{digit}, wr{digit}, wi{digit})")


def _emit_packed_forward_column(io: _LeafIO, caps: HardwareCapabilities, lanes: int, radix: int) -> None:
    """Recover the real half-spectrum while both mirror columns are live."""
    lines, spec, cfg = io.lines, io.spec, io.cfg
    n1, pack = spec.n1, cfg.inner_pack
    wave = caps.warp_size
    total = pack * lanes
    span = spec.n2 // radix
    # A column paired with itself is computed in both halves. Only its
    # lower half writes. Column zero has no borrow into the second digit.
    if caps.supports_wave_gather:
        lines.append(f"    peer = tl.broadcast_to((tl.arange(0, {wave}) ^ {pack // 2})[None, :], ({total // wave}, {wave}))")
    lines.extend([
        "    no_borrow = (lower == 0) & (k == 0)",
        f"    write = mask & (lower <= {n1 // 2}) & ((slot < {pack // 2}) | ((lower > 0) & (2 * lower < {n1})))",
    ])
    # W_(2M)^(b + n1*(k + d*lanes)) = W_(2M)^b * W_(2*n2)^k * W_(2r)^d.
    # Use one exact anchor per lane and fixed rotations for the register digit.
    if not spec.paired_real_fourstep:
        io._load_phase("twiddle_ptr", "batch", None, "_lr", "_li")
        io._load_phase("twiddle_ptr", f"{n1} + k", None, "_hr", "_hi")
        lines.append("    _ar, _ai = _cmul(_lr, _li, _hr, _hi)")
    for d in range(radix):
        for c in ("r", "i"):
            if caps.supports_wave_gather:
                tile = f"tl.reshape({c}{d}, ({total // wave}, {wave}))"
                lines.append(f"    p{c}{d} = tl.reshape(tl.gather({tile}, peer, axis=1), ({total},))")
            else:
                # [group, half, slot] -> [group, slot, half]. Swap only
                # the half bit. Masked lanes stay in their original group.
                lines.extend([
                    f"    _pair = tl.reshape({c}{d}, ({lanes}, 2, {pack // 2}))",
                    "    _lo, _hi = tl.split(tl.permute(_pair, (0, 2, 1)))",
                    f"    p{c}{d} = tl.reshape(tl.permute(tl.join(_hi, _lo), (0, 2, 1)), ({total},))",
                ])
    for d in range(radix):
        for c in ("r", "i"):
            lines.append(f"    b{c} = tl.where(no_borrow, p{c}{(-d) % radix}, p{c}{radix - 1 - d})")
        lines.append(f"    freq = batch + (k + {span * d}) * {n1}")
        if spec.paired_real_fourstep:
            # Z = FFT(x + i y). Recover X and Y using Z[k] and conj(Z[-k]).
            for plane, real, imag in (
                ("2 * outer", f"(r{d} + br) * 0.5", f"(i{d} - bi) * 0.5"),
                ("(2 * outer + 1)", f"(i{d} + bi) * 0.5", f"(br - r{d}) * 0.5"),
            ):
                lines.extend(emit_complex_store(
                    "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
                    idx_expr=f"{plane} * out_dist + freq", mask_expr=f"write & (freq <= {n1 * spec.n2 // 2})",
                    r_expr=real, i_expr=imag,
                ))
            continue
        if d == 0:
            lines.append("    _wr, _wi = _ar, _ai")
        elif 2 * d == radix:
            lines.append("    _wr, _wi = _ai, -_ar")
        else:
            angle = -math.pi * d / radix
            wr, wi = _fmt_float(math.cos(angle)), _fmt_float(math.sin(angle))
            lines.append(f"    _wr, _wi = _cmul(_ar, _ai, {wr}, {wi})")
        lines.extend([
            f"    _dr, _di = _cmul(r{d} - br, i{d} + bi, _wr, _wi)",
            f"    _xr = 0.5 * (r{d} + br + _di)",
            f"    _xi = 0.5 * (i{d} - bi - _dr)",
        ])
        lines.extend(emit_complex_store(
            "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
            idx_expr="outer * out_dist + freq", mask_expr="write", r_expr="_xr", i_expr="_xi",
        ))
        if d == 0:
            lines.extend(emit_complex_store(
                "    ", io_mode=cfg.io_mode, dtype=spec.dtype, ptr_expr="out_ptr",
                idx_expr=f"outer * out_dist + freq + {n1 * spec.n2}", mask_expr="write & (freq == 0)",
                r_expr="r0 - i0", i_expr="tl.zeros_like(_xr)",
            ))


def _linear_read_index(src, span, radix, pack, lanes, interleaved, group):
    """Undo Stockham digit insertion and address the original producing lane."""
    step = span // radix
    butterfly = f"((({src}) // {span}) * {step} + ({src}) % {step})"
    lane = f"({butterfly} * {pack} + slot)" if interleaved else f"(slot * {lanes} + {butterfly})"
    digit = f"((({src}) // {step}) % {radix})"
    if group > 1:
        return f"(({lane} // {group} * {radix} + {digit}) * {group} + {lane} % {group})"
    return f"({lane} * {radix} + {digit})"


def _emit_linear_bank(lines, radix, extent, packed, group):
    # The padded bank has one writer per word. Invalid butterflies own
    # only padding and no later valid butterfly consumes those values.
    if packed:
        for q in range(radix):
            lines.extend([
                f"    _lo = tl.cast(tl.cast(r{q}, tl.uint32, bitcast=True), tl.uint64)",
                f"    _hi = tl.cast(tl.cast(i{q}, tl.uint32, bitcast=True), tl.uint64)",
                f"    v{q} = _lo | (_hi << 32)",
            ])
    for c in ("v" if packed else "ri"):
        ptr = smem_ptr("smem_0" if packed else f"smem_0_{c}", f"tl.arange(0, {extent})")
        bank = _join_register_bank([f"{c}{q}" for q in range(radix)])
        if group > 1:
            # Keep neighboring producers of each packed digit contiguous.
            shape = (extent // (group * radix), group, radix)
            bank = f"tl.permute(tl.reshape({bank}, {shape}), (0, 2, 1))"
        lines.append(f"    tl.store({ptr}, tl.reshape({bank}, ({extent},)))")


def _emit_coop_smem_leaf(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Run each Stockham butterfly on one lane and exchange stages within the CTA."""
    n, pack = spec.length, cfg.leaf_pack
    mirror_column = spec.fused_packed_forward_col or (
        spec.paired_real_fourstep and spec.direction == "forward" and cfg.io_layout == "fourstep_col"
    )
    factors = cooperative_stage_radices(caps, spec, cfg)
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
    if cfg.packed_smem:
        layout += "_packed_local"
    if cfg.linear_smem:
        layout += "_linear"
    if cfg.stripe_output:
        layout += "_striped"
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
    sector_pair = (supports_sector_stockham(caps) and cfg.real_boundary == "packed_r2c"
                   and cfg.io_layout == "contiguous" and cfg.io_mode in ("packed_u64", "interleaved_pair")
                   and cfg.twiddle_mode == "table_recurrence" and cfg.real_pair_exchange == "smem"
                   and pack == 1 and cfg.swizzle_smem and factors[-1] == 2 and not indexed
                   and is_power_of_two(n) and n > 16 * caps.warp_size
                   and not any(axis and axis.transposed for axis in (spec.input_axis, spec.output_axis)))
    table_real = (prefers_axis_exchange(caps, spec) and cfg.io_layout == "contiguous" and pack == 1
                  and cfg.io_mode == "packed_u64" and spec.dtype == "complex64" and cfg.swizzle_smem
                  and cfg.real_pair_exchange == "smem" and not indexed and is_power_of_two(n)
                  and n >= 4 * caps.warp_size and not spec.completion_signal and not spec.resident_real_fourstep
                  and not any(a and (a.transposed or a.inner_lines) for a in (spec.input_axis, spec.output_axis)))
    paired_forward = (paired_forward or sector_pair or
                      (table_real and cfg.real_boundary == "packed_r2c" and factors[-1] == 2))
    # The CTA owns a complete row, so bounds on a wide binary leaf can be
    # enforced once before its shared-memory exchanges.
    uniform_batch = (
        cfg.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
        and pack == 1 and cfg.io_mode == "packed_u64" and caps.warp_size >= 64
        and n >= 8 * caps.warp_size and spec.batch_hint >= 2 * caps.multiprocessor_count
        and (cfg.real_boundary == "packed_r2c"
             or (cfg.real_boundary == "none" and n > MAX_POWER2_LEAF_LENGTH and is_power_of_two(n)))
    )
    resident_real = spec.resident_real_fourstep
    uniform_batch = uniform_batch or resident_real
    if sector_pair:
        uniform_batch = True
        layout += "_pair"
    else:
        if uniform_batch:
            layout += "_uniform_batch"
        if paired_forward:
            layout += "_paired_tail"
    phase_ladder = (
        cfg.real_boundary in ("packed_r2c", "packed_c2r") and cfg.io_layout == "contiguous"
        and n > MAX_POWER2_LEAF_LENGTH and not (spec.input_axis or spec.output_axis)
        and cfg.io_mode == "packed_u64" and cfg.twiddle_mode == "fast_trig" and caps.warp_size > 32
    )
    phase_ladder = phase_ladder or (resident_real and cfg.twiddle_mode == "fast_trig")
    wide_real_stripes = (phase_ladder and cfg.real_boundary == "packed_c2r"
                         and factors[0] <= 4 < max(factors))
    paired_inverse = wide_real_stripes and factors[0] == 2 and cfg.leaf_pack == 1
    paired_inverse = paired_inverse or (table_real and cfg.real_boundary == "packed_c2r" and factors[0] == 2)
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
    if resident_real and cfg.real_boundary == "packed_r2c" and cfg.real_pair_exchange == "smem":
        reflected_pair = True
    # One lane owns k and n-k. An even mixed axis leaves a partially
    # occupied final wave, so limit the producer to the live half-band.
    mixed_pair = (
        spec.resident_stockham_pack == 1 and not is_power_of_two(n)
        and n % 2 == 0 and cfg.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
        and cfg.real_boundary == "packed_r2c" and cfg.real_pair_exchange == "smem"
        and (cfg.io_mode == "packed_u64" or (indexed and cfg.io_mode == "interleaved_pair"))
        and caps.warp_size > 32
    )
    # A packed natural plane row can emit the conjugate bin beside
    # its peer. Mask the padded tail independently of the plane pitch.
    folded_plane = (
        spec.real_plane_edge and cfg.real_boundary == "packed_r2c" and not indexed
        and n % 2 == 0 and n >= 4 * caps.warp_size and caps.warp_size > 1
        and caps.supports_tle_smem and caps.supports_wave_gather and caps.supports_fast_trig
        and cfg.real_pair_exchange == "smem"
        and spec.input_axis and spec.output_axis and not spec.output_axis.transposed
        and not spec.input_axis.transposed and cfg.io_layout == "contiguous"
    )
    reflected_pair = reflected_pair or mixed_pair or folded_plane
    if reflected_pair:
        layout += "_paired_output"
    if resident_real:
        # The real boundary and both dimensions are appended to the ABI name.
        layout = "_resident_fourstep"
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
    # PFA removes the inter-stage twiddles. A fused inverse still
    # reads the two recovery factors following the ordinary FFT roots.
    inverse_table = _inverse_recovery_table(spec, cfg, caps)
    params = _leaf_parameters(spec, cfg, use_table or inverse_table)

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
    # Complete binary columns write every internal digit, even for a
    # partial strip. Only global data accesses need a lane mask. During
    # preflight the roots pointer may be null, so skip the entire CTA.
    full_bank = (cfg.linear_smem and not cfg.packed_smem and not spec.completion_signal
                 and cfg.twiddle_mode == "table_recurrence" and interleave_spectrum_columns(caps, spec))
    if full_bank:
        lines.extend(["    if nbatch == 0:", "        return"])
    elif uniform_batch or paired_forward:
        lines.extend(["    if tl.program_id(0) >= nbatch:", "        return"])
    io = _LeafIO(spec, cfg, lines, inverse_table=inverse_table)
    for buf in range(buffer_count):
        if cfg.packed_smem:
            lines.append(emit_smem_alloc(f"smem_{buf}", allocation_size, "tl.uint64"))
            continue
        for component in ("r", "i"):
            lines.append(emit_smem_alloc(f"smem_{buf}_{component}", allocation_size, spec.real_dtype_str))

    strided_plane = (
        (spec.input_axis and spec.input_axis.transposed) or
        (spec.output_axis and spec.output_axis.transposed)
    ) and cfg.io_layout == "contiguous"

    table_plane = (prefers_axis_exchange(caps, spec) and spec.input_axis and spec.output_axis
                   and not spec.volume_strips and n <= 16 * caps.warp_size
                   and spec.input_axis.transposed == spec.output_axis.transposed
                   and not (spec.input_axis.inner_lines or spec.output_axis.inner_lines)
                   and cfg.real_boundary == "none" and spec.dtype == "complex64")
    table_pair = (prefers_axis_exchange(caps, spec) and cfg.io_layout in ("fourstep_row", "fourstep_col")
                  and spec.dtype == "complex64" and cfg.real_boundary == "none"
                  and cfg.swizzle_smem and not indexed and is_power_of_two(n) and cfg.stage_radices
                  and max(cfg.stage_radices) <= 8 and not spec.coalesced_fourstep)
    sector_layout = table_pair or (
        (table_plane or supports_sector_stockham(caps) or spec.volume_strips or _wide_plane_columns(caps, spec))
        and cfg.swizzle_smem and not indexed
        and cfg.io_layout == "contiguous" and cfg.stage_radices and is_power_of_two(n)
    )
    columns = ((table_pair and cfg.io_layout == "fourstep_row") or (
        sector_layout and cfg.real_boundary == "none" and spec.input_axis and spec.output_axis
        and spec.input_axis.transposed and spec.output_axis.transposed
    ))

    # Group a complete digit bank into one shared operation. Separate
    # stores through local pointers otherwise serialize between digits.
    # Reshaping a full digit bank can introduce another shared tile
    # during lowering. Keep wide table-driven column stores separate.
    table_strip = (prefers_axis_exchange(caps, spec) and spec.volume_strips and spec.dtype == "complex64"
                   and pack * spec.complex_bytes >= 2 * 64)
    uniform_bank = (columns and not table_pair and not _wide_plane_columns(caps, spec)
                    and (n > 16 * caps.warp_size or (spec.volume_strips and not table_strip))
                    and buffer_count == 1)

    table_mixed = (prefers_axis_exchange(caps, spec) and (spec.volume_strips or spec.resident_stockham_pack)
                   and spec.dtype == "complex64" and cfg.real_boundary == "none"
                   and cfg.stage_radices and max(cfg.stage_radices) <= 8
                   and spec.input_axis and spec.output_axis
                   and spec.input_axis.transposed == spec.output_axis.transposed)
    mixed_tile = ((spec.resident_stockham_pack or table_mixed) and not indexed and caps.supports_smem_swizzle
                  and cfg.io_layout == "contiguous" and not is_power_of_two(n))

    # A column tile owns adjacent frequencies. Keep the column digit
    # contiguous through shared exchange as well as on both global edges.
    mixed_columns = (mixed_tile and (spec.mixed_plane_columns or table_mixed) and pack > 1
                     and spec.input_axis and spec.input_axis.transposed
                     and spec.output_axis and spec.output_axis.transposed)
    columns = columns or mixed_columns or (
        indexed and spec.mixed_plane_columns and pack > 1 and spec.input_axis and spec.input_axis.transposed
        and spec.output_axis and spec.output_axis.transposed
    )

    mixed_banks = 256 // spec.complex_bytes // (pack if mixed_columns else 1)

    def shared_index(index: str, span: int, radix: int, slot="slot") -> str:
        if mixed_tile:
            # Every row has a power-of-two pitch. XOR only lower bits with
            # higher bits so the permutation is bijective even for odd digits.
            banks = mixed_banks
            if is_power_of_two(span * radix):
                groups = min(radix, banks // span)
                if groups > 1:
                    stride = max(banks, span * radix)
                    index = f"(({index}) ^ (((({index}) // {stride}) % {groups}) * {span}))"
            elif banks > 1:
                # When the slots already cover a full bank row,
                # x ^ (x // 1) would alias every lane to zero.
                index = f"(({index}) ^ (({index}) // {banks}))"
        elif resident_real:
            # Fold the next bank row into the low lane bits. Both sides of
            # every Stockham exchange use this same bijective permutation.
            index = f"(({index}) ^ (({index}) // {caps.warp_size}))"
        elif paired_forward or paired_inverse:
            index = f"(({index}) ^ (({index}) // {caps.warp_size // 4}))"
        elif fold_banks or mixed_inverse_banks:
            # Fold the bank-line number into the lane index on every edge.
            # This permutation is bijective over the power-of-two tile.
            index = f"(({index}) ^ (({index}) // {caps.warp_size // 2}))"
        elif sector_layout:
            banks = 256 // spec.complex_bytes // (pack if columns else 1)
            # Fold the high lane bits into the holes left by the inserted
            # radix digit. Contiguous span bits must stay unchanged.
            groups = min(radix, banks // span)
            if groups > 1:
                stride = max(banks, span * radix)
                index = f"(({index}) ^ (((({index}) // {stride}) % {groups}) * {span}))"
        elif cfg.swizzle_smem and not transpose_row:
            # Fold the butterfly group into the low bits to spread stride-radix writes.
            index = f"(({index}) ^ ((({index}) // {span * radix}) % {radix}))"
        if columns or cfg.io_layout in FOURSTEP_ROW_LAYOUTS:
            return f"({index}) * {pack} + {slot}"
        if skew_columns or ((strided_plane or table_pair) and pack > 1 and (mixed_tile or is_power_of_two(n))):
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
    # One lane group fits two waves. Short banks use all their lanes.
    group = 1
    span_groups = False
    if cfg.linear_smem:
        capacity = pack * next_power_of_two(n) // max(factors)
        if cfg.packed_smem:
            group = min(2 * caps.warp_size, capacity)
        elif compact_pencil_exchange(caps, spec, cfg):
            group = min(caps.warp_size // 2, capacity)
        elif (cfg.io_layout == "contiguous" and n * spec.complex_bytes >
              caps.warp_size * caps.register_file_bytes_per_thread and
              (spec.input_axis.lines * spec.complex_bytes % 64 == 0 or interleave_spectrum_columns(caps, spec))):
            # Keep the interleaved slot on each internal edge of a long
            # column. A half wave addresses a bank of scalar components.
            columns = True
            group = min(caps.warp_size // 2, capacity)
            span_groups = (caps.warp_size > 32 and caps.supports_grouped_volume_exchange
                           and is_power_of_two(n) and is_power_of_two(pack))
        group = 1 << (group.bit_length() - 1)
    group_limit = group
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
        stripe_edge = ((fold_banks or cfg.stripe_output) and last) or (wide_real_stripes and (first or last))
        lanes = n // max(factors) if stripe_edge else next_power_of_two(m)
        stripes = m // lanes if stripe_edge else 1
        stripe_start = len(lines)
        strided_edge = ((first and spec.input_axis and spec.input_axis.transposed) or
                        (last and spec.output_axis and spec.output_axis.transposed))
        inner_first = columns or strided_edge or (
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
        if mirror_column:
            # Each CTA spans two contiguous, oppositely directed strips.
            # Keep dividends nonnegative even for k=0 and the Nyquist pair.
            lines.extend([
                f"    lower = tl.program_id(0).to(tl.int64) * {pack // 2} + slot % {pack // 2}",
                f"    high = slot >= {pack // 2}",
                f"    batch = tl.where(high, ({spec.n1} - lower) % {spec.n1}, lower)",
            ])
            lines.append(f"    mask = (batch < {spec.n1}) & (k < {m})")
            if last:
                if lanes != m:
                    lines.append("    k = tl.where(mask, k, 0)")
                lines.extend([
                    f"    k = tl.where(high, ({m} - k - (lower != 0).to(tl.int32)) % {m}, k)",
                    "    j = k",
                ])
        elif (group_outer and cfg.io_layout == "fourstep_col" and n % 2
              and _prefer_mixed_plane_pack(caps, spec) and pack * spec.complex_bytes == 128
              and spec.output_axis.row_pitch % pack):
            # A split cache line can be shared by two consecutive blocks.
            # Make neighboring blocks cover adjacent strips of the same
            # output row. This is a permutation of the two grid indices,
            # including the partially filled final strip of every row.
            lines.extend([
                f"    tile = tl.program_id(1).to(tl.int64) * {spec.n1} + tl.program_id(0)",
                "    batch = tile // tl.num_programs(1)",
                f"    outer = (tile % tl.num_programs(1)) * {pack} + slot",
                f"    mask = (outer < nbatch) & (k < {m})",
            ])
        elif group_outer:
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
        # A binary bank fits a single tensor access. In a mixed tile
        # the padded lanes must be masked independently of the digits.
        joint_bank = uniform_bank or (mixed_columns and not table_mixed and not _wide_plane_columns(caps, spec)
                                      and is_power_of_two(radix))
        if cfg.linear_smem:
            joint_bank = False
        if joint_bank and not first:
            prev = factors[stage - 1]
            lines.append(f"    _offset = k[:, None] + tl.arange(0, {radix})[None, :] * {m}")
            addr = shared_index("_offset", span // prev, prev, "slot[:, None]")
            dims = (pack * lanes, *((2,) * (radix.bit_length() - 1)))
            for c in "ri":
                ptr = smem_ptr(f"smem_0_{c}", addr)
                guard = ", mask=mask[:, None], other=0.0" if mixed_columns else ""
                lines.append(f"    _bank = tl.reshape(tl.load({ptr}{guard}), {dims})")
                _split_register_bank(lines, "_bank", [f"{c}{q}" for q in range(radix)])
        # Keep only the base root and the current power in large FP64
        # butterflies. Exact table entries bound the short dependency chains.
        short_recurrence = (spec.dtype == "complex128" and caps.warp_size >= 64
                            and cfg.io_layout != "contiguous" and radix >= 16)
        # When each physical thread owns at least two neighboring
        # columns, read them as one vector before the first butterfly.
        # A partial grid or offset view must retain the masked loads.
        axis = spec.input_axis
        paired_load = (first and cfg.linear_smem and columns and cfg.io_layout == "contiguous"
                       and cfg.io_mode == "packed_u64" and spec.dtype == "complex64"
                       and caps.warp_size > 32 and caps.supports_grouped_volume_exchange
                       and axis and axis.transposed and not axis.inner_lines and not axis.valid_inner_lines
                       and not axis.real_pair_stride and not spec.completion_signal
                       and is_power_of_two(n) and pack >= 2 and pack * lanes >= 2 * caps.warp_size * cfg.num_warps
                       and all(value % 2 == 0 for value in (axis.lines, axis.plane_pitch, axis.row_pitch)))
        if paired_load:
            lines.append(f"    if (tl.program_id(0).to(tl.int64) + 1) * {pack} <= nbatch:")
            bank = []
            offsets = [io.input_index(f"k + {d * m}") for d in range(radix)]
            _emit_complex_pairs(bank, True, offsets, [f"r{d}" for d in range(radix)],
                                [f"i{d}" for d in range(radix)])
            lines.extend("    " + line for line in bank)
            lines.append("    else:")
            start = len(lines)
            for d in range(radix):
                io.load(f"k + {d * m}", "mask", f"r{d}", f"i{d}", f"_in_{d}")
            lines[start:] = ["    " + line for line in lines[start:]]
        for d in range(radix):
            src = f"k + {d * m}"
            if indexed_crt and first:
                residue = f"_input_residue + {d * m}"
                src = f"tl.where(({residue}) < {n}, {residue}, ({residue}) - {n})"
            if pfa and first:
                residue = f"k * {radix} + {d * m}"
                src = f"tl.where(({residue}) < {n}, {residue}, ({residue}) - {n})"
            if first:
                if not paired_load:
                    io.load(src, "mask", f"r{d}", f"i{d}", f"_in_{d}")
            elif not indexed and not joint_bank:
                prev_radix = factors[stage - 1]
                src_index = (transposed_index("k", str(d)) if transpose_row else
                             shared_index(src, span // prev_radix, prev_radix))
                if cfg.linear_smem:
                    src_index = _linear_read_index(src, span, prev_radix, pack,
                                                   next_power_of_two(n // prev_radix), previous_interleaved, group)
                if cfg.packed_smem:
                    ptr = smem_ptr("smem_0", src_index)
                    lines.extend([
                        f"    _local = tl.load({ptr}, mask=mask, other=0)",
                        f"    r{d} = tl.cast(tl.cast(_local, tl.uint32), tl.float32, bitcast=True)",
                        f"    i{d} = tl.cast(tl.cast(_local >> 32, tl.uint32), tl.float32, bitcast=True)",
                    ])
                else:
                    for component in ("r", "i"):
                        ptr = smem_ptr(f"smem_{(stage - 1) % buffer_count}_{component}", src_index)
                        guard = "" if full_bank else ", mask=mask, other=0.0"
                        lines.append(f"    {component}{d} = tl.load({ptr}{guard})")
            if resident_real and last and d > 0:
                # Row FFTs produced scratch[j2, k1]. Each lane owns k1
                # and finishes the column FFT in registers after rotation.
                _rotate_resident_column(io, d)
            elif not (pfa or indexed_crt) and d > 0 and span > 1:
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
                            mask_expr=None if full_bank else "mask",
                            r_var=f"wr{d}", i_var=f"wi{d}", pair_var="_tw",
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
        if last and mirror_column:
            _emit_packed_forward_column(io, caps, lanes, radix)
            break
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
                if not columns and io.coalesces_output():
                    io.store_pitched(index, "mask", f"r{d}", f"i{d}", lanes, interleaved=inner_first)
                else:
                    io.store(index, "mask", f"r{d}", f"i{d}", f"_out_{d}", row="batch",
                             peer=peer, may_store_dc=(d == 0), phase_prepared=phase_prepared)
            elif not indexed and not joint_bank and not cfg.linear_smem:
                dst_index = transposed_index(str(d), "k") if transpose_row else shared_index(index, span, radix)
                if cfg.packed_smem:
                    ptr = smem_ptr("smem_0", dst_index)
                    lines.extend([
                        f"    _lo = tl.cast(tl.cast(r{d}, tl.uint32, bitcast=True), tl.uint64)",
                        f"    _hi = tl.cast(tl.cast(i{d}, tl.uint32, bitcast=True), tl.uint64)",
                        f"    tl.store({ptr}, _lo | (_hi << 32), mask=mask)",
                    ])
                else:
                    for component in ("r", "i"):
                        ptr = smem_ptr(f"smem_{stage % buffer_count}_{component}", dst_index)
                        lines.append(f"    tl.store({ptr}, {component}{d}, mask=mask)")
        if cfg.linear_smem and not last:
            if span_groups:
                # A short Stockham span places just one strip of columns
                # between two digits. Keep those producers adjacent until
                # the strip fills half a wave. The next read uses this group.
                group = min(group_limit, pack * span)
            _emit_linear_bank(lines, radix, pack * lanes * radix, cfg.packed_smem, group)
        if joint_bank and not last:
            lines.append(f"    _offset = dst[:, None] + tl.arange(0, {radix})[None, :] * {span}")
            addr = shared_index("_offset", span, radix, "slot[:, None]")
            for c in "ri":
                ptr = smem_ptr(f"smem_0_{c}", addr)
                bank = _join_register_bank([f"{c}{q}" for q in range(radix)])
                guard = ", mask=mask[:, None]" if mixed_columns else ""
                lines.append(f"    tl.store({ptr}, tl.reshape({bank}, ({pack * lanes}, {radix})){guard})")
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
        # On FP32-only wide waves, interleaving slots can make the compiler
        # treat the reflected bank quotient as wave-uniform across a borrow.
        # Keep adjacent frequencies in adjacent lanes for the shared read.
        if (mixed_tile and not caps.supports_fp64
                and caps.warp_size > mixed_banks > caps.warp_size // pack):
            strided_output = False
        slot = f"lane % {pack}" if strided_output else f"lane // {width}"
        idx = f"lane // {pack}" if strided_output else f"lane % {width}"
        if reflected_pair and not indexed:
            # The midpoint is its own peer. Process it with the lower half
            # and leave DC and Nyquist to the co-located zero-frequency lane.
            idx = f"({idx}) + 1"
        live = n // 2 + 1 if mixed_pair else n
        lines.extend([
            f"    lane = tl.arange(0, {pack * width})",
            f"    slot = {slot}",
            f"    idx = {idx}",
            f"    batch = tl.program_id(0).to(tl.int64) * {pack} + slot",
            f"    mask = idx < {live}" if uniform_batch else f"    mask = (batch < nbatch) & (idx < {live})",
        ])
        if folded_plane:
            lines.append(f"    mask = mask & (idx <= {n // 2})")
        lines.extend(io.bases("batch"))
        if mixed_pair and indexed:
            # A non-binary even length leaves room for DC in the padded
            # half-width tile. The DC lane reads itself and emits Nyquist.
            peer = f"tl.where(idx == 0, 0, {n} - idx)"
        else:
            peer = f"({n} - idx)" if mixed_pair else f"({n} - idx) % {n}"
        for k, index in (("z", "idx"), ("p", peer)):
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
        if reflected_pair and not indexed:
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


def _emit_vector_dif_transposed_output(spec: TransformSpec, cfg: OptimizationConfig):
    """Compact padded frequency rows in the same tile that transposes the plane."""
    n, axis, tile = spec.length, spec.vector_dif_padded_prefix, cfg.tile_size
    row_tile = cfg.block_size
    pitch = vector_dif_align(axis)
    plane = n // axis * pitch
    rows = spec.output_axis.lines
    row_pitch = spec.output_axis.row_pitch
    freq_tiles = (axis + tile - 1) // tile
    name = f"v2_vector_dif_compact_transpose_n{n}_p{axis}_r{rows}_t{tile}"
    if row_tile != tile:
        name += f"x{row_tile}"
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    batch = tl.program_id(2).to(tl.int64)",
        f"    row = tl.program_id(0) * {row_tile} + tl.arange(0, {row_tile})",
        f"    wing = tl.program_id(1) // {freq_tiles}",
        f"    lane = tl.program_id(1) % {freq_tiles} * {tile} + tl.arange(0, {tile})",
        f"    src = 2 * (batch * {rows} + row[:, None]) * {plane} + wing * {pitch} + lane[None, :]",
        f"    valid = (row[:, None] < {rows}) & (lane[None, :] < {axis})",
        "    real = tl.load(in_ptr + src, valid, 0.0)",
        f"    imag = tl.load(in_ptr + src + {plane}, valid, 0.0)",
        f"    paired = tl.reshape(tl.join(tl.trans(real), tl.trans(imag)), ({tile}, {2 * row_tile}))",
        f"    word = tl.program_id(0) * {2 * row_tile} + tl.arange(0, {2 * row_tile})",
        f"    dst = 2 * ((batch * {n} + wing * {axis} + lane[:, None]) * {row_pitch}) + word[None, :]",
        f"    dst_valid = (lane[:, None] < {axis}) & (word[None, :] < {2 * rows})",
        "    tl.store(out_ptr + dst, paired, dst_valid)",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_hermitian_pair(lines, n, block, batch_base, start, r, i, *, mask="True"):
    """Read each complex pair once, conjugating the reflected half-spectrum."""
    width = n // 2 + 1
    lines += [
        f"    _k = ({start}) + tl.arange(0, {block})",
        f"    _reflected = _k >= {width}",
        f"    _source = tl.where(_reflected, {n} - _k, _k)",
        f"    _offset = 2 * ({batch_base} + _source)",
        f"    _valid = ({mask}) & (_k < {n})",
        f"    {r}, {i} = tl.split(tl.load(in_ptr + _offset[:, None] + tl.arange(0, 2)[None, :],"
        " _valid[:, None], 0.0))",
        f"    {i} = tl.where(_reflected, -{i}, {i})",
        f"    {i} = tl.where((_k == 0)" + (f" | (_k == {n // 2})" if n % 2 == 0 else "") + f", 0.0, {i})",
    ]

def _emit_vector_power_axis(spec, cfg):
    n, prefix, radix, lanes = spec.length, spec.stage_span, spec.stage_radix, cfg.block_size
    pitch = spec.vector_dif_plane_pitch or n
    fused_phase = bool(spec.vector_dif_plane_pitch)
    pack = spec.vector_dif_batch_group
    points = radix * lanes
    samples = n // radix
    pad = spec.vector_dif_row_padding
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    name = f"v2_vector_dif_{spec.direction}_n{n}_r{radix}_p{prefix}_b{lanes}_power_axis"
    if fused_phase:
        name += f"_padded{pitch}_g{pack}_expanded"
    if pad:
        name += f"_pad{pad}"
    if spec.vector_dif_keep_bands:
        name += "_bands"
    # A padded middle pass owns independent bands in both planes.
    # Carry the terminal butterfly directly to the destination, without
    # constructing and then splitting a full intermediate tensor.
    bands = pad and prefix > 1 and not spec.vector_dif_keep_bands
    if bands:
        name += "_bands_io"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    batch = tl.program_id(1).to(tl.int64)",
        "    tile = tl.program_id(0)",
        f"    digit = tl.arange(0, {radix})[:, None]",
        f"    lane = tl.arange(0, {lanes})[None, :]",
    ]
    if bands:
        lines += [
            f"    digit = tl.arange(0, {radix // 4})[:, None]",
            f"    src = digit * {samples + pad} + tile * {lanes} + lane",
            f"    src_base = in_ptr + 2 * batch * {pitch} + src",
        ]
        for d, tag in enumerate("abcd"):
            offset = d * (radix // 4) * (samples + pad)
            for component, pos in (("r", offset), ("i", offset + pitch)):
                lines.append(f"    {tag}{component} = tl.reshape(tl.load(src_base + {pos}), ({points // 4},))")
    elif prefix == 1:
        lines += [
            f"    src = 2 * (batch * in_dist + digit * {samples} + tile * {lanes})",
            f"    raw = tl.load(in_ptr + src + tl.arange(0, {2 * lanes})[None, :])",
            f"    real, imag = tl.split(tl.reshape(raw, ({points}, 2)))",
        ]
    else:
        lines += [
            f"    src = digit * {samples + pad} + tile * {lanes} + lane",
            f"    xr = tl.load(in_ptr + 2 * batch * {pitch if fused_phase else 'in_dist'} + src)",
            f"    xi = tl.load(in_ptr + 2 * batch * {pitch if fused_phase else 'in_dist'} + {pitch} + src)",
        ]
        if not fused_phase:
            lines += [
                "    wr = tl.load(roots_ptr + src)",
                f"    wi = tl.load(roots_ptr + {n} + src)",
                "    xr, xi = _cmul(xr, xi, wr, wi)",
            ]
        lines.append(f"    real, imag = tl.reshape(xr, ({points},)), tl.reshape(xi, ({points},))")
        if not fused_phase:
            lines.append(f"    roots_ptr += {2 * n}")
    fft = replace(spec, length=radix, n1=0, n2=0, vector_dif_layout="",
                  vector_dif_plane_pitch=0, vector_dif_batch_group=1, vector_dif_row_padding=0,
                  vector_dif_keep_bands=False)
    _emit_dif_register_stages(lines, fft, cfg, autosort=True, trailing=lanes, slices=True,
                              root_offset=2 * n if fused_phase and prefix == 1 else 0,
                              expanded_roots=fused_phase, direct_bands=bands)
    if bands:
        terminal = _power2_radix4_factors(radix)[-1]
        rows = radix // terminal
        lines += [
            f"    group = tile // {prefix // lanes}",
            f"    band = tile % {prefix // lanes} * {lanes} + lane",
            f"    dest_row = tl.arange(0, {rows})[:, None]",
            f"    dst = 2 * batch * {pitch} + (group * {radix} + dest_row) * {prefix} + band",
            f"    dst += group * {pad}",
        ]
        for d in range(terminal):
            start = d * rows * prefix
            for component, pos in (("r", start), ("i", start + pitch)):
                lines.append(f"    tl.store(out_ptr + dst + {pos}, tl.reshape(y{d}{component}, ({rows}, {lanes})))")
    elif prefix * radix == n:
        # Rank-two stores let each FFT digit write a contiguous frequency band.
        chunk = min(4 * lanes, points)
        rows = chunk // lanes
        for start in range(0, points, chunk):
            lines += [
                f"    pr = dsa.extract_slice(tl.reshape(real, ({points},)), [{start}], [{chunk}], [1])",
                f"    pi = dsa.extract_slice(tl.reshape(imag, ({points},)), [{start}], [{chunk}], [1])",
                f"    value = tl.reshape(tl.join(pr, pi), ({rows}, {2 * lanes}))",
                f"    freq = tl.arange(0, {rows})[:, None] + {start // lanes}",
                f"    dst = 2 * (batch * out_dist + freq * {prefix} + tile * {lanes})",
                f"    tl.store(out_ptr + dst + tl.arange(0, {2 * lanes})[None, :], value)",
            ]
    elif fused_phase and prefix == 1:
        lines += [
            f"    dst = (tile * {lanes} + tl.arange(0, {lanes})[:, None]) * {radix} + tl.arange(0, {radix})[None, :]",
            f"    xr = tl.trans(tl.reshape(real, ({radix}, {lanes})))",
            f"    xi = tl.trans(tl.reshape(imag, ({radix}, {lanes})))",
            "    wr = tl.load(roots_ptr + dst)",
            f"    wi = tl.load(roots_ptr + {n} + dst)",
            "    xr, xi = _cmul(xr, xi, wr, wi)",
        ]
        if pad:
            lines.append(f"    dst += tile // {2 * pad // lanes} * {pad}")
        lines += [
            f"    tl.store(out_ptr + 2 * batch * {pitch} + dst, xr)",
            f"    tl.store(out_ptr + 2 * batch * {pitch} + {pitch} + dst, xi)",
        ]
    elif spec.vector_dif_keep_bands:
        # Read a complete digit for these lanes, then replace just its
        # input locations. All other programs own disjoint lane ranges.
        lines += [
            f"    dst = 2 * batch * {pitch} + src",
            f"    tl.store(out_ptr + dst, tl.reshape(real, ({radix}, {lanes})))",
            f"    tl.store(out_ptr + dst + {pitch}, tl.reshape(imag, ({radix}, {lanes})))",
        ]
    elif prefix < lanes:
        # Rotate the new radix between sample and prefix axes before storing.
        for part, offset in (("real", 0), ("imag", pitch)):
            lines += [
                f"    value = tl.reshape(tl.permute(tl.reshape({part}, "
                f"({radix}, {lanes // prefix}, {prefix})), (1, 0, 2)), ({points},))",
                f"    tl.store(out_ptr + 2 * batch * {pitch if fused_phase else 'out_dist'} + {offset} + tile * {points} "
                f"+ tl.arange(0, {points}), value)",
            ]
    else:
        lines += [
            f"    group = tile // {prefix // lanes}",
            f"    band = tile % {prefix // lanes} * {lanes} + lane",
            f"    dst = 2 * batch * {pitch if fused_phase else 'out_dist'} + (group * {radix} + digit) * {prefix} + band",
        ]
        if pad:
            lines.append(f"    dst += group * {pad}")
        lines += [
            f"    tl.store(out_ptr + dst, tl.reshape(real, ({radix}, {lanes})))",
            f"    tl.store(out_ptr + dst + {pitch}, tl.reshape(imag, ({radix}, {lanes})))",
        ]
    if pack > 1:
        # Each iteration owns an independent transform and can reuse the
        # same tile shape, including the partial final batch group.
        body = lines[5:]
        lines[4:] = [
            f"    begin = tl.program_id(1) * {pack}",
            "    step = 0",
            f"    while step < tl.minimum({pack}, nbatch - begin):",
            "        batch = (begin + step).to(tl.int64)",
            *("    " + line for line in body),
            "        step += 1",
        ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_dif_matrix_suffix(spec, cfg):
    n, radix, prefix = spec.length, spec.stage_radix, spec.stage_span
    pitch, columns = spec.vector_dif_plane_pitch, cfg.block_size
    previous = prefix // spec.vector_dif_previous_radix
    reduction = 1 << (radix - 1).bit_length()
    rows = cfg.tile_size
    tiles = (radix + rows - 1) // rows
    pack = spec.vector_dif_batch_group
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    name = f"v2_vector_dif_{spec.direction}_n{n}_r{radix}_p{prefix}_matrix_{pitch}_g{pack}"
    if spec.vector_dif_keep_bands:
        name += "_bands"
    if spec.vector_dif_previous_radix == 1 or spec.vector_dif_wide or (spec.vector_dif_row_padding and rows == radix):
        return _emit_split_terminal(spec, cfg, name, params)
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        f"    band = tl.program_id(0) // {tiles}",
        f"    freq_tile = tl.program_id(0) % {tiles}",
        f"    digit = band // {previous // columns}",
        f"    col = band * {columns} + tl.arange(0, {columns})[None, :]",
        f"    k = tl.arange(0, {reduction})[:, None]",
        (f"    index = k * {previous} + col + digit * {(radix - 1) * previous + spec.vector_dif_row_padding}"
         if spec.vector_dif_keep_bands else f"    index = k * {prefix + spec.vector_dif_row_padding} + col"),
        f"    matrix = (digit * {tiles} + freq_tile) * {4 * rows * reduction}",
        f"    coefficient = matrix + tl.arange(0, {2 * rows})[:, None] * {2 * reduction} + tl.arange(0, {reduction})[None, :]",
        "    lhs_r = tl.load(roots_ptr + coefficient)",
        f"    lhs_i = tl.load(roots_ptr + coefficient + {reduction})",
        f"    begin = tl.program_id(1) * {pack}",
        f"    for step in range(tl.minimum({pack}, nbatch - begin)):",
        "        batch = (begin + step).to(tl.int64)",
        f"        src = in_ptr + 2 * batch * {pitch} + index",
        "        xr = tl.load(src)",
        f"        xi = tl.load(src + {pitch})",
        '        value = tl.dot(lhs_r, xr, input_precision="ieee")',
        '        value = tl.dot(lhs_i, xi, acc=value, input_precision="ieee")',
    ]
    strip = min(rows, 32)
    mask = f", freq < {radix}" if radix % rows else ""
    for start in range(0, rows, strip):
        lines += [
            f"        re = dsa.extract_slice(value, [{start}, 0], [{strip}, {columns}], [1, 1])",
            f"        im = dsa.extract_slice(value, [{rows + start}, 0], [{strip}, {columns}], [1, 1])",
            f"        packed = tl.reshape(tl.join(re, im), ({strip}, {2 * columns}))",
            f"        freq = freq_tile * {rows} + {start} + tl.arange(0, {strip})[:, None]",
            f"        dst = 2 * (batch * out_dist + freq * {prefix} + band * {columns})",
            f"        tl.store(out_ptr + dst + tl.arange(0, {2 * columns})[None, :], packed{mask})",
        ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_dif_trim(spec: TransformSpec, cfg: OptimizationConfig):
    n, rows, pitch, block = spec.length, spec.n1, spec.n2, cfg.block_size
    name = f"v2_vector_dif_trim_n{n}_r{rows}_p{pitch}_b{block}"
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    program = "tl.program_id(0)" if spec.vector_dif_i32_compact else "tl.program_id(0).to(tl.int64)"
    batch = "nbatch" if spec.vector_dif_i32_compact else "nbatch.to(tl.int64)"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        f"    lead = (out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // 4",
        f"    word = {program} * {block} + tl.arange(0, {block}) - lead",
        f"    valid = (word >= 0) & (word < 2 * {batch} * {n})",
        f"    source = word // {2 * rows} * {2 * pitch} + word % {2 * rows}",
        "    value = tl.load(in_ptr + source, valid, 0.0)",
        "    tl.store(out_ptr + word, value, valid)",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_dif_exchange(spec: TransformSpec, cfg: OptimizationConfig):
    """Apply the first prefix butterfly while switching the contiguous axis."""
    n, radix, prefix = spec.length, spec.stage_radix, spec.stage_span
    remaining = n // (prefix * radix)
    cols, rows = cfg.block_size, cfg.tile_size
    padded = bool(spec.vector_dif_padded_prefix)
    in_pitch = vector_dif_align(radix * remaining) if padded else radix * remaining
    out_pitch = vector_dif_align(prefix) if padded else prefix
    in_plane, out_plane = prefix * in_pitch, radix * remaining * out_pitch
    col_tiles = (remaining + cols - 1) // cols
    name = f"v2_vector_dif_{spec.direction}_n{n}_r{radix}_p{prefix}_t{rows}x{cols}_exchange"
    if padded:
        name += "_padded"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:",
        "        return",
        "    batch = tl.program_id(1).to(tl.int64)",
        "    tile = tl.program_id(0)",
        f"    p = tile // {col_tiles} * {rows} + tl.arange(0, {rows})",
        f"    j = tile % {col_tiles} * {cols} + tl.arange(0, {cols})",
        f"    src = 2 * batch * {in_plane} + p[:, None] * {in_pitch} + j[None, :]",
        f"    valid = (p[:, None] < {prefix}) & (j[None, :] < {remaining})",
    ]
    for digit in range(radix):
        lines += [
            f"    r{digit} = tl.load(in_ptr + src + {digit * remaining}, valid, 0.0)",
            f"    i{digit} = tl.load(in_ptr + src + {in_plane + digit * remaining}, valid, 0.0)",
        ]
    lines.extend(emit_codelet_call("    ", radix, spec.direction,
                                  [f"r{d}" for d in range(radix)], [f"i{d}" for d in range(radix)]))
    lines += [f"    dst_mask = (j[:, None] < {remaining}) & (p[None, :] < {out_pitch})"]
    for digit in range(radix):
        if digit:
            phase = 2 * (n - n // prefix + (digit - 1) * remaining)
            lines += [
                f"    wr = tl.load(roots_ptr + {phase} + j, j < {remaining}, 0.0)",
                f"    wi = tl.load(roots_ptr + {phase + remaining} + j, j < {remaining}, 0.0)",
                f"    r{digit}, i{digit} = _cmul(r{digit}, i{digit}, wr[None, :], wi[None, :])",
            ]
        lines += [
            f"    dst = 2 * batch * {out_plane} + (j[:, None] * {radix} + {digit}) * {out_pitch} + p[None, :]",
            f"    tl.store(out_ptr + dst, tl.trans(r{digit}), dst_mask)",
            f"    tl.store(out_ptr + dst + {out_plane}, tl.trans(i{digit}), dst_mask)",
        ]
    return name, "\n".join(lines) + "\n", params, (radix,)


def _emit_resident_dif_butterfly(lines, spec):
    radix = spec.stage_radix
    reals, imags = ([f"{part}{digit}" for digit in range(radix)] for part in "ri")
    if not spec.vector_dif_resident or radix < 13 or any(
        radix % factor == 0 for factor in range(2, math.isqrt(radix) + 1)
    ):
        lines.extend(emit_codelet_call("    ", radix, spec.direction, reals, imags))
        return radix

    # Rader maps a prime butterfly to a cyclic convolution in the same
    # vector tile. The permutations only rename the resident SIMD values.
    size = radix - 1
    for generator in range(2, radix):
        residues = [pow(generator, k, radix) for k in range(size)]
        if len(set(residues)) == size:
            break
    order = residues[:1] + residues[:0:-1]
    ur = [f"_conv_r{k}" for k in range(size)]
    ui = [f"_conv_i{k}" for k in range(size)]
    lines.extend(emit_codelet_call("    ", size, "forward", [reals[k] for k in order],
                                  [imags[k] for k in order], out_r_vars=ur, out_i_vars=ui))
    lines += ["    _x0r, _x0i = r0, i0", f"    r0, i0 = r0 + {ur[0]}, i0 + {ui[0]}"]
    inv = spec.direction == "inverse"
    for k in range(size):
        phase = [math.tau * ((residue / radix if inv else -residue / radix) - k * j / size)
                 for j, residue in enumerate(residues)]
        cr = math.fsum(map(math.cos, phase)) / size
        ci = math.fsum(map(math.sin, phase)) / size
        lines.append(f"    {ur[k]}, {ui[k]} = _cmul({ur[k]}, {ui[k]}, {cr!r}, {ci!r})")
    outputs_r, outputs_i = ([f"{part}{k}" for k in residues] for part in "ri")
    lines.extend(emit_codelet_call("    ", size, "inverse", ur, ui,
                                  out_r_vars=outputs_r, out_i_vars=outputs_i))
    for kr, ki in zip(outputs_r, outputs_i):
        lines.append(f"    {kr}, {ki} = {kr} + _x0r, {ki} + _x0i")
    return size


def _emit_vector_dif_tail(spec, cfg):
    """Keep the final two DIF codelets in one planar tile."""
    n, prefix, a, block = spec.length, spec.stage_span, spec.stage_radix, cfg.block_size
    b = n // (prefix * a)
    name = f"v2_vector_dif_{spec.direction}_n{n}_r{a}x{b}_p{prefix}_b{block}_tail"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    col = tl.program_id(0) * {block} + tl.arange(0, {block})",
        f"    words = tl.program_id(0) * {2 * block} + tl.arange(0, {2 * block})",
        f"    live = col < {prefix}",
        "    src = 2 * batch * in_dist + col",
        "    dst = 2 * batch * out_dist + words",
    ]
    for q in range(b):
        real = [f"r{d}_{q}" for d in range(a)]
        imag = [f"i{d}_{q}" for d in range(a)]
        for d in range(a):
            offset = (d * b + q) * prefix
            lines.extend([
                f"    {real[d]} = tl.load(in_ptr + src + {offset}, live, 0.0)",
                f"    {imag[d]} = tl.load(in_ptr + src + {offset + n}, live, 0.0)",
            ])
        lines.extend(emit_codelet_call("    ", a, spec.direction, real, imag))
        for d in range(1, a):
            root = 2 * (n - n // prefix + (d - 1) * b) + q
            lines.extend([
                f"    wr = tl.load(roots_ptr + {root})",
                f"    wi = tl.load(roots_ptr + {root + b})",
                f"    {real[d]}, {imag[d]} = _cmul({real[d]}, {imag[d]}, wr, wi)",
            ])
    for d in range(a):
        real = [f"r{d}_{q}" for q in range(b)]
        imag = [f"i{d}_{q}" for q in range(b)]
        lines.extend(emit_codelet_call("    ", b, spec.direction, real, imag))
        for q in range(b):
            offset = 2 * (q * a + d) * prefix
            lines.extend([
                f"    pair = tl.reshape(tl.join({real[q]}, {imag[q]}), ({2 * block},))",
                f"    tl.store(out_ptr + dst + {offset}, pair, words < {2 * prefix})",
            ])
    return name, "\n".join(lines) + "\n", params, (a, b)


def _emit_vector_dif_matrix_chain(spec, cfg):
    """Use the padded first digit as the contiguous axis after the producer."""
    n, first, middle = spec.length, spec.n1, spec.n2
    radix, prefix = spec.stage_radix, spec.stage_span
    pitch = spec.vector_dif_plane_pitch
    stride = pitch // (n // first)
    rows, lanes = cfg.tile_size, cfg.block_size
    reduction = next_power_of_two(radix)
    pack = spec.vector_dif_batch_group
    tiles = (radix + rows - 1) // rows
    remaining = n // (prefix * radix)
    head, tail = prefix == 1, remaining == 1
    column_tiles = ((remaining if head else first) + lanes - 1) // lanes
    name = f"v2_vector_dif_{spec.direction}_n{n}_r{radix}_p{prefix}_matrix_chain_{first}x{middle}_r{rows}_c{lanes}"
    phase_pitch = vector_dif_align(remaining) if head and spec.batch_hint > 1 else remaining
    if spec.batch_hint > 1:
        name += f"_pitch{stride}"
    if pack > 1:
        name += f"_g{pack}"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
    ]
    tile_setup = [
        f"    band = tl.program_id(0) // {tiles}",
        f"    freq_tile = tl.program_id(0) % {tiles}",
        f"    group = band // {column_tiles}",
        f"    start = (band % {column_tiles}) * {lanes}",
        f"    col = start + tl.arange(0, {lanes})",
        f"    digit = tl.arange(0, {reduction})[:, None]",
        f"    freq = freq_tile * {rows} + tl.arange(0, {rows})",
    ]
    if head:
        input_load = [
            f"    word = 2 * start + tl.arange(0, {2 * lanes})",
            f"    index = 2 * (batch * in_dist + digit * {remaining}) + word[None, :]",
            f"    raw = tl.load(in_ptr + index, (digit < {radix}) & (word[None, :] < {2 * remaining}), 0.0)",
            f"    xr, xi = tl.split(tl.reshape(raw, ({reduction}, {lanes}, 2)))",
        ]
    else:
        offset = (f"(digit * {middle} + group)" if tail else f"(digit * {remaining} + group)")
        input_load = [
            f"    index = 2 * batch * {pitch} + {offset} * {stride} + col[None, :]",
            f"    live = (digit < {radix}) & (col[None, :] < {first})",
            "    xr = tl.load(in_ptr + index, live, 0.0)",
            f"    xi = tl.load(in_ptr + index + {pitch}, live, 0.0)",
        ]
    matrix = f"(group * {tiles} + freq_tile)" if tail else "freq_tile"
    basis_load = [
        f"    matrix = {matrix} * {4 * rows * reduction}",
        f"    coeff = matrix + tl.arange(0, {2 * rows})[:, None] * {2 * reduction} + tl.arange(0, {reduction})[None, :]",
        "    lhs_r = tl.load(roots_ptr + coeff)",
        f"    lhs_i = tl.load(roots_ptr + coeff + {reduction})",
    ]
    multiply = [
        '    value = tl.dot(lhs_r, xr, input_precision="ieee")',
        '    value = tl.dot(lhs_i, xi, acc=value, input_precision="ieee")',
        f"    re = dsa.extract_slice(value, [0, 0], [{rows}, {lanes}], [1, 1])",
        f"    im = dsa.extract_slice(value, [{rows}, 0], [{rows}, {lanes}], [1, 1])",
    ]
    phase_load = []
    if head:
        phase_load = [
            f"    phase = {tiles * 4 * rows * reduction} + freq[:, None] * {phase_pitch} + col[None, :]",
            f"    live = (freq[:, None] < {radix}) & (col[None, :] < {remaining})",
            "    wr = tl.load(roots_ptr + phase, live, 0.0)",
            f"    wi = tl.load(roots_ptr + phase + {phase_pitch * radix}, live, 0.0)",
        ]
        store = [
            "    re, im = _cmul(re, im, wr, wi)",
            f"    dst = 2 * batch * {pitch} + col[:, None] * {stride} + freq[None, :]",
            *([
                f"    store = (col[:, None] < {remaining}) & (freq[None, :] < {stride})",
                "    tl.store(out_ptr + dst, tl.trans(re), store)",
                f"    tl.store(out_ptr + dst + {pitch}, tl.trans(im), store)",
            ] if spec.batch_hint > 1 else [
                "    tl.store(out_ptr + dst, tl.trans(re), tl.trans(live))",
                f"    tl.store(out_ptr + dst + {pitch}, tl.trans(im), tl.trans(live))",
            ]),
        ]
    elif tail:
        store = [
            f"    packed = tl.reshape(tl.join(re, im), ({rows}, {2 * lanes}))",
            f"    dst = 2 * (batch * out_dist + (freq[:, None] * {middle} + group) * {first} + start)",
            f"    word = tl.arange(0, {2 * lanes})[None, :]",
            f"    tl.store(out_ptr + dst + word, packed, (freq[:, None] < {radix}) & (2 * start + word < {2 * first}))",
        ]
    else:
        store = [
            f"    dst = 2 * batch * {pitch} + (group * {radix} + freq[:, None]) * {stride} + col[None, :]",
            f"    live = (freq[:, None] < {radix}) & (col[None, :] < {first})",
            "    tl.store(out_ptr + dst, re, live)",
            f"    tl.store(out_ptr + dst + {pitch}, im, live)",
        ]
    if pack > 1:
        # The basis and the producer's phase depend on the tile, so keep
        # them live while the same program streams through several batches.
        lines += tile_setup + basis_load + phase_load + [
            f"    begin = tl.program_id(1) * {pack}",
            f"    for step in range(tl.minimum({pack}, nbatch - begin)):",
            "        batch = (begin + step).to(tl.int64)",
            *("    " + line for line in input_load + multiply + store),
        ]
    else:
        lines += ["    batch = tl.program_id(1).to(tl.int64)"]
        lines += tile_setup + input_load + basis_load + multiply + phase_load + store
    return name, "\n".join(lines) + "\n", params, ()


def _emit_dif_batch_loop(lines, body, pack):
    """Stream independent rows through one tile, including a short final group."""
    if pack > 1:
        lines += [
            f"    begin = tl.program_id(1) * {pack}",
            f"    for step in range(tl.minimum({pack}, nbatch - begin)):",
            "        batch = (begin + step).to(tl.int64)",
        ]
    else:
        lines.append("    batch = tl.program_id(1).to(tl.int64)")
    lines.extend("    " + line if pack > 1 else line for line in body)


def _emit_vector_dif_sample_major_head(spec, cfg, name, params):
    """Emit the half-frequency dot in store order."""
    n, radix = spec.length, spec.stage_radix
    samples, pitch = n // radix, spec.vector_dif_plane_pitch
    rows, lanes = cfg.tile_size, cfg.block_size
    stride = 2 * rows
    pack = spec.vector_dif_batch_group
    name += "_sample_major"
    if spec.vector_dif_stacked and stride <= 64:
        name += "_slabs_rect" if spec.vector_dif_sample_group else "_slabs"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        f"    start = tl.program_id(0) * {lanes}",
    ]
    if spec.vector_dif_stacked and stride <= 64:
        # A full pair of projections fits alongside the sample tile.
        # Store the two components in adjacent, naturally aligned rows.
        extent = 2 * stride
        sample_pitch = stride if spec.vector_dif_sample_group else extent
        imag_offset = pitch if spec.vector_dif_sample_group else stride
        lines += [
            f"    reduction = tl.arange(0, {extent})",
            f"    basis = tl.load(roots_ptr + reduction[:, None] * {extent} + reduction[None, :])",
            f"    sample = (start + tl.arange(0, {lanes}))[:, None]",
            f"    freq = tl.arange(0, {stride})[None, :]",
            f"    active = sample < {samples}",
            f"    phase = roots_ptr + {extent ** 2} + sample * {stride} + freq",
            f"    wr = tl.load(phase, active, 0.)",
            f"    wi = tl.load(phase + {pitch}, active, 0.)",
        ]
        body = [
            f"    src = in_ptr + batch * {2 * n}",
            f"    block = tl.make_block_ptr(base=src, shape=({radix}, {2 * samples}), "
            f"strides=({2 * samples}, 1), offsets=(0, 2 * start), "
            f"block_shape=({stride}, {2 * lanes}), order=(1, 0))",
            '    raw = tl.load(block, boundary_check=(0, 1), padding_option="zero")',
            f"    lhs = tl.reshape(tl.trans(raw), ({lanes}, {extent}))",
            '    value = tl.dot(lhs, basis, input_precision="ieee")',
            f"    re = dsa.extract_slice(value, [0, 0], [{lanes}, {stride}], [1, 1])",
            f"    im = dsa.extract_slice(value, [0, {stride}], [{lanes}, {stride}], [1, 1])",
            "    re, im = _cmul(re, im, wr, wi)",
            f"    dst = out_ptr + 2 * batch * {pitch} + sample * {sample_pitch} + freq",
            "    tl.store(dst, re, active)",
            f"    tl.store(dst + {imag_offset}, im, active)",
        ]
        if spec.vector_dif_sample_group:
            # Let the dot transpose the input directly. Consecutive rows
            # correspond to the real and imaginary samples at the same
            # position; the second half of the basis supplies the sine.
            forward_real = spec.vector_real_boundary and spec.direction == "forward"
            inverse_real = spec.vector_real_boundary and spec.direction == "inverse"
            if spec.vector_real_boundary:
                name += "_real"
                lines[1] = f"def {name}({', '.join(params)}):"
            reduction = stride // 2 if inverse_real else radix
            words = 1 if forward_real else 2
            lines[3:5] = [f"    basis = tl.load({_matrix_block('roots_ptr', reduction, extent, extent)})"]
            body = [
                f"    src = in_ptr + batch * in_dist * {words}",
                f"    block = tl.make_block_ptr(base=src, shape=({reduction}, {words * samples}), "
                f"strides=({words * samples}, 1), offsets=(0, {words} * start), "
                f"block_shape=({reduction}, {words * lanes}), order=(1, 0))",
                '    raw = tl.load(block, boundary_check=(1,), padding_option="zero")',
                '    value = tl.dot(tl.trans(raw), basis, input_precision="ieee")',
                f"    planes = tl.reshape(value, ({lanes}, {2 * words * stride}))",
            ]
            if inverse_real:
                # Include the Nyquist sample in the spare row of the
                # reduction. An endpoint carries half an interior weight.
                body = [
                    f"    src = in_ptr + batch * in_dist * 2",
                    f"    word = 2 * start + tl.arange(0, {2 * lanes})[None, :]",
                    f"    pos = tl.arange(0, {reduction})[:, None] * {2 * samples} + word",
                    f"    raw = tl.load(src + pos, (word < {2 * samples}) & (pos <= {n}), 0.)",
                    f"    raw = tl.where((pos == 0) | (pos == {n}), raw, tl.where(pos == 1, 0., 2. * raw))",
                    '    value = tl.dot(tl.trans(raw), basis, input_precision="ieee")',
                    f"    planes = tl.reshape(value, ({lanes}, {4 * stride}))",
                ]
            for part, tag in enumerate(("cr", "sr", "ci", "si")[:2 * words]):
                body.append(f"    {tag} = dsa.extract_slice(planes, [0, {part * stride}],"
                            f" [{lanes}, {stride}], [1, 1])")
            if forward_real:
                body.append("    re, im = _cmul(cr, sr, wr, wi)")
            else:
                body.append("    re, im = _cmul(cr - si, ci + sr, wr, wi)")
            body += [
                f"    dst = out_ptr + 2 * batch * {pitch} + sample * {stride} + freq",
                "    tl.store(dst, re, active)",
                f"    tl.store(dst + {pitch}, im, active)",
            ]
        _emit_dif_batch_loop(lines, body, pack)
        return name, "\n".join(lines) + "\n", params, ()
    if spec.vector_dif_stacked:
        # The last sample tile can be short. Limit only that dimension,
        # keeping the dot reduction equal to the true first radix.
        basis = _matrix_block("roots_ptr", stride, radix, stride)
        lines.append(f"    basis = tl.load({basis})")
        body = [
            f"    src = in_ptr + batch * {2 * n}",
            f"    block = tl.make_block_ptr(base=src, shape=({radix}, {2 * samples}), "
            f"strides=({2 * samples}, 1), offsets=(0, 2 * start), "
            f"block_shape=({radix}, {2 * lanes}), order=(1, 0))",
            '    raw = tl.load(block, boundary_check=(1,), padding_option="zero")',
            '    value = tl.dot(tl.trans(raw), tl.trans(basis), input_precision="ieee")',
        ]
    else:
        lines += [
            f"    digit = tl.arange(0, {stride})[:, None]",
            f"    word = 2 * start + tl.arange(0, {2 * lanes})[None, :]",
        ]
        body = [
            f"    raw = tl.load(in_ptr + 2 * (batch * {n} + digit * {samples}) + word,"
            f" (digit < {radix}) & (word < {2 * samples}), 0.)",
            f"    row = tl.arange(0, {stride})[:, None]",
            f"    coeff = row * {stride} + tl.arange(0, {stride})[None, :]",
            "    basis = tl.load(roots_ptr + coeff)",
            '    value = tl.dot(tl.trans(raw), tl.trans(basis), input_precision="ieee")',
        ]
    for plane, offset, real, imag in (("cos", 0, "cr", "ci"), ("sin", rows, "sr", "si")):
        body += [
            f"    {plane} = dsa.extract_slice(value, [0, {offset}], [{2 * lanes}, {rows}], [1, 1])",
            f"    {plane} = tl.permute(tl.reshape({plane}, ({lanes}, 2, {rows})), (0, 2, 1))",
            f"    {real}, {imag} = tl.split({plane})",
        ]
    body += [
        f"    sample = (start + tl.arange(0, {lanes}))[:, None]",
        f"    freq = tl.arange(0, {rows})[None, :]",
    ]
    if spec.vector_dif_stacked:
        # Both planes of a sample are consecutive. Rotate into that layout
        # before the middle matrix reads the two blocks.
        body += [
            f"    live = sample < {samples}",
            f"    index = sample * {stride} + freq",
            f"    pair = 2 * batch * {pitch} + sample * {2 * stride} + freq",
        ]
        for offset in (0, rows):
            if offset:
                body += [
                    f"    lane = tl.arange(0, {rows * lanes})",
                    f"    take = (lane // {rows}) * {rows} + tl.maximum(0, {radix - rows} - lane % {rows})",
                ]
                for part, expr in (("re", "cr + si"), ("im", "ci - sr")):
                    body += [
                        f"    {part} = tl.gather(tl.reshape({expr}, ({rows * lanes},)), take, 0)",
                        f"    {part} = tl.reshape({part}, ({lanes}, {rows}))",
                    ]
            else:
                body += ["    re = cr - si", "    im = ci + sr"]
            # The padded twiddles are zero, including the unused reflected lanes.
            body += [
                f"    wr = tl.load(roots_ptr + {stride * stride + offset} + index, live, 0.)",
                f"    wi = tl.load(roots_ptr + {stride * stride + pitch + offset} + index, live, 0.)",
                "    re, im = _cmul(re, im, wr, wi)",
                f"    tl.store(out_ptr + pair + {offset}, re, live)",
                f"    tl.store(out_ptr + pair + {stride + offset}, im, live)",
            ]
    else:
        body += [
            f"    dst = 2 * batch * {pitch} + sample * {stride} + freq",
            f"    live = sample < {samples}",
            "    tl.store(out_ptr + dst, cr - si, live)",
            f"    tl.store(out_ptr + dst + {pitch}, ci + sr, live)",
            f"    lane = tl.arange(0, {rows * lanes})",
            f"    take = (lane // {rows}) * {rows} + tl.maximum(0, {radix - rows} - lane % {rows})",
        ]
        for part, expr, offset in (("re", "cr + si", rows), ("im", "ci - sr", rows + pitch)):
            body += [
                f"    {part} = tl.gather(tl.reshape({expr}, ({rows * lanes},)), take, 0)",
                f"    {part} = tl.where(lane % {rows} < {radix - rows}, {part}, 0.)",
                f"    tl.store(out_ptr + dst + {offset}, tl.reshape({part}, ({lanes}, {rows})), live)",
            ]
    _emit_dif_batch_loop(lines, body, pack)
    return name, "\n".join(lines) + "\n", params, ()


def _emit_single_dif_head(spec, cfg, name, params):
    """Rotate both frequency bands directly in sample-major order."""
    radix = spec.stage_radix
    samples, pitch = spec.length // radix, spec.vector_dif_plane_pitch
    rows, lanes = cfg.tile_size, cfg.block_size
    stride = 2 * rows
    name += "_rotated"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        f"    basis = tl.load({_matrix_block('roots_ptr', stride, stride, stride)})",
        f"    for tile in tl.range(tl.program_id(0), {math.ceil(samples / lanes)}, tl.num_programs(0),"
        f" num_stages={cfg.num_stages}):",
    ]
    body = [
        f"    start = tile * {lanes}",
        f"    digit = tl.arange(0, {stride})[:, None]",
        f"    word = 2 * start + tl.arange(0, {2 * lanes})[None, :]",
        f"    raw = tl.load(in_ptr + 2 * digit * {samples} + word,"
        f" (digit < {radix}) & (word < {2 * samples}), 0.)",
        '    value = tl.dot(tl.trans(raw), tl.trans(basis), input_precision="ieee")',
        f"    sample = (start + tl.arange(0, {lanes}))[:, None]",
        f"    index = tl.arange(0, {rows})[None, :]",
        f"    live = sample < {samples}",
    ]
    # Successive rows of the matrix accumulator alternate real and
    # imaginary samples. Read the two row strides without a transpose.
    for offset, real, imag in ((0, "cr", "ci"), (rows, "sr", "si")):
        body += [
            f"    {real} = dsa.extract_slice(value, [0, {offset}], [{lanes}, {rows}], [2, 1])",
            f"    {imag} = dsa.extract_slice(value, [1, {offset}], [{lanes}, {rows}], [2, 1])",
        ]
    for offset in (0, rows):
        if offset and radix + 1 == stride:
            # With a single padding column, a reversed half band fits a
            # complete terminal tile. Its rotation table uses this order.
            body += ["    re = cr + si", "    im = ci - sr"]
        elif offset:
            points = rows * lanes
            body += [
                f"    lane = tl.arange(0, {points})",
                f"    take = lane // {rows} * {rows} + tl.maximum(0, {radix - rows} - lane % {rows})",
                f"    re = tl.reshape(tl.gather(tl.reshape(cr + si, ({points},)), take, 0), ({lanes}, {rows}))",
                f"    im = tl.reshape(tl.gather(tl.reshape(ci - sr, ({points},)), take, 0), ({lanes}, {rows}))",
            ]
        else:
            body += ["    re = cr - si", "    im = ci + sr"]
        body += [
            f"    dst = sample * {stride} + {offset} + index",
            f"    wr = tl.load(roots_ptr + {stride * stride} + dst, live, 0.)",
            f"    wi = tl.load(roots_ptr + {stride * stride + pitch} + dst, live, 0.)",
            "    re, im = _cmul(re, im, wr, wi)",
            "    tl.store(out_ptr + dst, re, live)",
            f"    tl.store(out_ptr + {pitch} + dst, im, live)",
        ]
    lines.extend("    " + line for line in body)
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_dif_mixed_head(spec, cfg, name, params):
    """Keep one half-spectrum dot live while rotating bounded row slices."""
    n, radix = spec.length, spec.stage_radix
    samples, pitch = n // radix, spec.vector_dif_plane_pitch
    rows, lanes = cfg.tile_size, cfg.block_size
    stride = next_power_of_two(radix)
    half = radix // 2 + 1
    tiles = math.ceil(half / rows)
    positive = min(rows, radix) if tiles == 1 else half
    matrix_words = tiles * 2 * rows * stride
    fused_phase = spec.n2 == 0
    if not fused_phase:
        name += "_vector_phase"
    # Slice the dot accumulator before splitting and rotating complex
    # values. Only one slice and its twiddle occupy vector storage.
    # A single matrix digit can also write the full reflected tile with
    # its zero padding. This avoids a separate narrow store for each row.
    aligned_mirror = tiles == 1 and rows * 2 == stride and (not fused_phase or spec.batch_hint == 1)
    if aligned_mirror and spec.single_complex_fourstep and fused_phase:
        return _emit_single_dif_head(spec, cfg, name, params)
    if aligned_mirror and spec.batch_hint > 1 and spec.vector_dif_wide:
        return _emit_vector_dif_sample_major_head(spec, cfg, name, params)
    single_padding = spec.vector_dif_aligned_io and fused_phase and radix + 1 == stride
    strip = rows if aligned_mirror or single_padding else min(rows, max(16, 2048 // lanes))
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        f"    tile = tl.program_id(0) % {tiles}",
        f"    start = tl.program_id(0) // {tiles} * {lanes}",
        f"    digit = tl.arange(0, {stride})[:, None]",
        f"    word = 2 * start + tl.arange(0, {2 * lanes})[None, :]",
    ]
    setup, lines = lines, [
        f"    raw = tl.load(in_ptr + 2 * (batch * in_dist + digit * {samples}) + word,"
        f" (digit < {radix}) & (word < {2 * samples}), 0.)",
        f"    row = tl.arange(0, {2 * rows})[:, None]",
        f"    coeff = (tile * {2 * rows} + row) * {stride} + tl.arange(0, {stride})[None, :]",
        "    basis = tl.load(roots_ptr + coeff)",
        '    value = tl.dot(basis, raw, input_precision="ieee")',
        f"    base = 2 * batch * {pitch}",
        f"    sample = (start + tl.arange(0, {lanes}))[:, None]",
        f"    index = tl.arange(0, {strip})[None, :]",
        f"    lane = tl.arange(0, {strip * lanes})",
    ]
    if single_padding:
        setup[2:4] = []
        lines = [line.replace("batch * in_dist", f"batch * {n}") for line in lines]
    if aligned_mirror:
        if spec.batch_hint > 1:
            # The public dense route and packed real interior both have
            # this pitch. Expose the alignment to the DMA pass.
            setup[2:4] = []
            lines = [line.replace("batch * in_dist", f"batch * {n}") for line in lines]
        lines.append(f"    reverse = tl.maximum(0, {radix - rows} - lane // {lanes}) * {lanes} + lane % {lanes}")
    else:
        lines.append(f"    reverse = lane ^ {(strip - 1) * lanes}")
    for offset in range(0, rows, strip):
        lines += [
            f"    cosine = dsa.extract_slice(value, [{offset}, 0], [{strip}, {2 * lanes}], [1, 1])",
            f"    sine = dsa.extract_slice(value, [{rows + offset}, 0], [{strip}, {2 * lanes}], [1, 1])",
            f"    cr, ci = tl.split(tl.reshape(cosine, ({strip * lanes}, 2)))",
            f"    sr, si = tl.split(tl.reshape(sine, ({strip * lanes}, 2)))",
        ]
        for reflected in (False, True):
            if reflected and aligned_mirror:
                lines += [
                    f"    freq = {rows} + index",
                    "    re = tl.gather(cr + si, reverse, 0)",
                    "    im = tl.gather(ci - sr, reverse, 0)",
                    f"    re = tl.where(lane // {lanes} < {radix - rows}, re, 0.)",
                    f"    im = tl.where(lane // {lanes} < {radix - rows}, im, 0.)",
                    f"    live = sample < {samples}",
                ]
            elif reflected:
                lines += [
                    f"    freq = {radix - offset - strip + 1} - tile * {rows} + index",
                    "    re = tl.gather(cr + si, reverse, 0)",
                    "    im = tl.gather(ci - sr, reverse, 0)",
                    f"    live = (sample < {samples}) & (freq >= {positive}) & (freq < {stride if single_padding else radix})",
                ]
            else:
                lines += [
                    f"    freq = tile * {rows} + {offset} + index",
                    "    re = cr - si", "    im = ci + sr",
                    f"    live = (sample < {samples}) & (freq < {positive})",
                ]
            lines += [
                f"    dst = sample * {stride} + freq",
                f"    re = tl.trans(tl.reshape(re, ({strip}, {lanes})))",
                f"    im = tl.trans(tl.reshape(im, ({strip}, {lanes})))",
            ]
            if fused_phase:
                lines += [
                    f"    wr = tl.load(roots_ptr + {matrix_words} + dst, live, 0.)",
                    f"    wi = tl.load(roots_ptr + {matrix_words + pitch} + dst, live, 0.)",
                    "    re, im = _cmul(re, im, wr, wi)",
                ]
            if reflected and single_padding:
                lines += [f"    re = tl.where(freq < {radix}, re, 0.)",
                          f"    im = tl.where(freq < {radix}, im, 0.)"]
            lines += [
                "    tl.store(out_ptr + base + dst, re, live)",
                f"    tl.store(out_ptr + base + {pitch} + dst, im, live)",
            ]
    if stride > radix and not aligned_mirror and not single_padding:
        padding = next_power_of_two(stride - radix)
        lines += [
            f"    pad = tl.arange(0, {padding})[None, :]",
            f"    dst = base + sample * {stride} + {radix} + pad",
            f"    live = (tile == 0) & (sample < {samples}) & (pad < {stride - radix})",
            "    tl.store(out_ptr + dst, 0., live)",
            f"    tl.store(out_ptr + dst + {pitch}, 0., live)",
        ]
    _emit_dif_batch_loop(setup, lines, spec.vector_dif_batch_group)
    return name, "\n".join(setup) + "\n", params, ()


def _emit_vector_dif_mixed_group(spec, cfg, name, params):
    """Run a natural-order codelet over several complete frequency strips."""
    radix, prefix, first = spec.stage_radix, spec.stage_span, spec.n1
    pack, lanes = spec.vector_dif_batch_group, cfg.block_size
    remaining = spec.length // (prefix * radix)
    pitch, stride = spec.vector_dif_plane_pitch, next_power_of_two(first)
    physical_prefix = prefix // first * stride
    tiles = physical_prefix // lanes
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        f"    sample = tl.program_id(0) // {tiles}",
        f"    lane = tl.program_id(0) % {tiles} * {lanes} + tl.arange(0, {lanes})",
    ]
    # The ungrouped path uses a two-dimensional tile throughout.
    if pack == 1:
        batch_dims = "[:, None]"
        lines += [
            "    batch = tl.program_id(1).to(tl.int64)",
            "    col = lane[None, :]",
        ]
    else:
        batch_dims = "[:, None, None]"
        lines += [
            f"    batch = (tl.program_id(1) * {pack} + tl.arange(0, {pack}))[None, :, None].to(tl.int64)",
            "    col = lane[None, None, :]",
        ]
    lines.append("    read = batch < nbatch")
    groups = []
    begin = 0
    while begin < radix:
        count = 1 << ((radix - begin).bit_length() - 1)
        groups.append((begin, count))
        points = count * pack * lanes
        lines += [
            f"    digit = ({begin} + tl.arange(0, {count})){batch_dims}",
            f"    index = (digit * {remaining} + sample) * {physical_prefix} + col",
            f"    src = in_ptr + 2 * batch * {pitch} + index",
            "    re = tl.load(src, read, 0.)",
            f"    im = tl.load(src + {pitch}, read, 0.)",
        ]
        if spec.vector_dif_previous_radix:
            lines += [
                "    wr = tl.load(roots_ptr + index)",
                f"    wi = tl.load(roots_ptr + {pitch} + index)",
                "    re, im = _cmul(re, im, wr, wi)",
            ]
        for part, variables in (("re", "r"), ("im", "i")):
            lines.append(f"    {part} = tl.reshape({part}, ({points},))")
            for d in range(count):
                lines.append(f"    {variables}{begin + d} = dsa.extract_slice({part},"
                             f" [{d * pack * lanes}], [{pack * lanes}], [1])")
        begin += count
    real = [f"r{d}" for d in range(radix)]
    imag = [f"i{d}" for d in range(radix)]
    lines += emit_codelet_call("    ", radix, spec.direction, real, imag)
    for begin, count in groups:
        points = count * pack * lanes
        lines += [
            f"    digit = ({begin} + tl.arange(0, {count})){batch_dims}",
            f"    index = (sample * {radix} + digit) * {physical_prefix} + col",
            f"    dst = out_ptr + 2 * batch * {pitch} + index",
        ]
        shape = f"({count}, {lanes})" if pack == 1 else f"({count}, {pack}, {lanes})"
        for part, prefix_name, address in (("re", "r", "dst"), ("im", "i", f"dst + {pitch}")):
            lines.append(f"    {part} = tl.zeros(({points},), tl.float32)")
            for d in range(count):
                lines.append(f"    {part} = dsa.insert_slice({part}, {prefix_name}{begin + d},"
                             f" [{d * pack * lanes}], [{pack * lanes}], [1])")
            lines.append(f"    tl.store({address}, tl.reshape({part}, {shape}), batch < nbatch)")
    return name, "\n".join(lines) + "\n", params, (radix,)


def _emit_vector_dif_mixed_finish(spec, cfg, name, params):
    """Compact contiguous frequency bands from several batches per vector tile."""
    first, radix, prefix = spec.n1, spec.stage_radix, spec.stage_span
    stride, rows = next_power_of_two(first), cfg.tile_size
    pack, pitch = spec.vector_dif_batch_group, spec.vector_dif_plane_pitch
    points = pack * rows * stride
    words = 2 * rows * stride
    physical_prefix = prefix // first * stride
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        f"    batch = tl.program_id(1).to(tl.int64) * {pack} + tl.arange(0, {pack})",
        f"    band = tl.program_id(0) * {rows} + tl.arange(0, {rows})",
        f"    col = tl.arange(0, {stride})",
        f"    index = band[None, :, None] * {stride} + col[None, None, :]",
        f"    base = 2 * batch[:, None, None] * {pitch}",
        f"    live = (batch[:, None, None] < nbatch) & (band[None, :, None] < {prefix // first})",
    ]
    for d in range(radix):
        offset = d * physical_prefix
        lines += [
            f"    r{d} = tl.load(in_ptr + base + index + {offset}, live, 0.)",
            f"    i{d} = tl.load(in_ptr + base + index + {pitch + offset}, live, 0.)",
        ]
        if spec.vector_dif_previous_radix and d:
            lines += [
                f"    wr = tl.load(roots_ptr + index + {offset}, band[None, :, None] < {prefix // first}, 0.)",
                f"    wi = tl.load(roots_ptr + index + {pitch + offset}, band[None, :, None] < {prefix // first}, 0.)",
                f"    r{d}, i{d} = _cmul(r{d}, i{d}, wr, wi)",
            ]
    lines += emit_codelet_call("    ", radix, spec.direction,
                               [f"r{d}" for d in range(radix)], [f"i{d}" for d in range(radix)])
    lines += [
        f"    word = tl.arange(0, {words})[None, :]",
        f"    compact = word < {2 * rows * first}",
        f"    dst = tl.program_id(0) * {2 * rows * first} + word",
        f"    live = compact & (dst < {2 * prefix}) & (batch[:, None] < nbatch)",
    ]
    if rows > 1:
        lines += [
            f"    take = tl.where(compact, word + word // {2 * first} * {2 * (stride - first)}, 0)",
            f"    take = tl.reshape(take + tl.arange(0, {pack})[:, None] * {words}, ({2 * points},))",
        ]
    for d in range(radix):
        if rows > 1:
            lines += [
                f"    packed = tl.reshape(tl.join(r{d}, i{d}), ({2 * points},))",
                f"    value = tl.reshape(tl.gather(packed, take, 0), ({pack}, {words}))",
            ]
        else:
            lines.append(f"    value = tl.reshape(tl.join(r{d}, i{d}), ({pack}, {words}))")
        lines += [
            f"    tl.store(out_ptr + 2 * batch[:, None] * out_dist + {2 * d * prefix} + dst, value, live)",
        ]
    return name, "\n".join(lines) + "\n", params, (radix,)


def _emit_single_reflected_finish(spec, cfg, name, params):
    """Reverse the negative band while interleaving the two output planes."""
    first, prefix, radix = spec.n1, spec.stage_span, spec.stage_radix
    rows, lanes = cfg.tile_size, cfg.block_size
    stride = first + 1
    groups = prefix // first
    weights = _matrix_block("roots", 2 * rows, 2 * radix, 2 * rows)
    samples = _matrix_block("src", 2 * radix, lanes, groups * stride)
    # Balance the remaining frequencies across vector transfers instead
    # of gathering a full padded strip for the last few outputs.
    strips = math.ceil(radix * lanes / 2048)
    strip = math.ceil(radix / strips)
    name += "_reflected"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    pid = tl.program_id(0)",
        "    group = pid // 2",
        f"    start = (pid % 2) * {lanes}",
        f"    src = in_ptr + group * {stride} + start",
        f"    roots = roots_ptr + group * {4 * rows * rows}",
        f"    basis = tl.load({weights})",
        f"    x = tl.load({samples})",
        '    value = tl.dot(basis, x, input_precision="ieee")',
        f"    plane = tl.reshape(value, ({2 * rows * lanes},))",
        f"    slot = tl.arange(0, {2 * strip * lanes})",
        f"    reverse = (pid % 2) * {lanes - 1}",
        f"    pick = (slot & 1) * {rows * lanes} + ((slot // 2) ^ reverse)",
        f"    word = tl.arange(0, {2 * lanes})[None, :]",
    ]
    for offset in range(0, radix, strip):
        lines += [
            f"    pair = tl.gather(plane, pick + {offset * lanes}, 0)",
            f"    packed = tl.reshape(pair, ({strip}, {2 * lanes}))",
            f"    freq = {offset} + tl.arange(0, {strip})[:, None]",
            f"    dst = 2 * (freq * {prefix} + group * {first} + start)",
            f"    tl.store(out_ptr + dst + word, packed, (freq < {radix}) & (2 * start + word < {2 * first}))",
        ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_stacked_dif_axis(spec, cfg, name, params):
    radix, first, prefix = spec.stage_radix, spec.n1, spec.stage_span
    stride = next_power_of_two(first)
    rows, lanes = cfg.tile_size, cfg.block_size
    tail = prefix * radix == spec.length
    if tail and first + 1 == stride:
        return _emit_single_reflected_finish(spec, cfg, name, params)
    groups = prefix // first if tail else spec.length // (first * radix)
    name += "_stacked"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    pid = tl.program_id(0)",
        f"    group = pid // {stride // lanes}",
        f"    start = pid % {stride // lanes} * {lanes}",
        f"    col = start + tl.arange(0, {lanes})[None, :]",
        f"    row = tl.arange(0, {2 * rows})[:, None]",
        f"    bank = group * {4 * rows * rows if tail else 0}",
        f"    k = tl.arange(0, {2 * rows})[:, None]",
        f"    src = (k * {groups} + group) * {stride} + col",
        f"    x = tl.load(in_ptr + src, k < {2 * radix}, 0.)",
        f"    basis = roots_ptr + bank + row * {2 * rows} + tl.arange(0, {2 * rows})[None, :]",
        "    coef = tl.load(basis)",
        '    value = tl.dot(coef, x, input_precision="ieee")',
    ]
    if not tail:
        lines += [
            f"    dst = (group * {2 * radix} + row) * {stride} + col",
            f"    tl.store(out_ptr + dst, value, row < {2 * radix})",
        ]
    else:
        lines += [f"    word = tl.arange(0, {2 * lanes})[None, :]"]
        strip = min(rows, 2048 // lanes)
        for offset in range(0, rows, strip):
            lines += [
                f"    re = dsa.extract_slice(value, [{offset}, 0], [{strip}, {lanes}], [1, 1])",
                f"    im = dsa.extract_slice(value, [{rows + offset}, 0], [{strip}, {lanes}], [1, 1])",
                f"    packed = tl.reshape(tl.join(re, im), ({strip}, {2 * lanes}))",
                f"    freq = {offset} + tl.arange(0, {strip})[:, None]",
                f"    dst = 2 * (freq * {prefix} + group * {first} + start)",
                f"    tl.store(out_ptr + dst + word, packed, (freq < {radix}) & (2 * start + word < {2 * first}))",
            ]
    return name, "\n".join(lines) + "\n", params, ()


def _matrix_block(base, rows, cols, pitch):
    """Load or store an exact matrix rectangle inside a padded row pitch."""
    return (f"tl.make_block_ptr(base={base}, shape=({rows}, {cols}), strides=({pitch}, 1), "
            f"offsets=(0, 0), block_shape=({rows}, {cols}), order=(1, 0))")


def _emit_split_terminal(spec, cfg, name, params):
    """Project even and odd samples separately and combine both output bands."""
    radix, prefix = spec.stage_radix, spec.stage_span
    pitch, pack = spec.vector_dif_plane_pitch, spec.vector_dif_batch_group
    binary = spec.vector_dif_layout == "matrix_suffix"
    lanes = cfg.block_size
    first = lanes if binary else spec.n1
    half, width = radix // 2, next_power_of_two(radix)
    strip = min(half, 2048 // lanes)
    if binary and spec.vector_dif_keep_bands:
        strip = 1 << (strip.bit_length() - 1)
    # The vector producer keeps separate planes. The matrix producer
    # stacks real and imaginary rows within each frequency digit.
    plane_step = pitch if binary else spec.vector_dif_previous_radix * lanes
    sample_step = prefix + spec.vector_dif_row_padding if binary else 2 * plane_step
    name += "_split"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    group = tl.program_id(0)",
        f"    slot = tl.arange(0, {2 * lanes * strip})",
        f"    pick = (slot & 1) * {width // 2 * lanes} + slot // 2",
        f"    word = tl.arange(0, {2 * lanes})[None, :]",
    ]
    direct = binary and spec.vector_dif_previous_radix == 1
    bank = "group"
    if binary and spec.vector_dif_wide:
        # Several column tiles share the phase of one middle frequency.
        lines.append(f"    band = group // {prefix // spec.vector_dif_previous_radix // lanes}")
        bank = "band"
    # The retained layout keeps all samples for a middle digit in one
    # strip. Within each strip adjacent columns cover the original prefix.
    if spec.vector_dif_keep_bands:
        sample_step = prefix // spec.vector_dif_previous_radix
        extra = (radix - 1) * sample_step + spec.vector_dif_row_padding
        column = f"group * {lanes} + {bank} * {extra}"
    else:
        column = f"group * {lanes}"
    body = [f"    src = in_ptr + 2 * batch * {pitch} + {column}"]
    for part in range(2):
        for plane in range(2):
            offset = part * width * width + plane * (width // 2)
            ptr = f"roots_ptr + {offset}" if direct else f"roots_ptr + {bank} * {2 * width * width} + {offset}"
            weight = _matrix_block(ptr, width, half, width)
            index = part * sample_step + plane * plane_step
            source = _matrix_block(f"src + {index}", half, lanes, 2 * sample_step)
            lines.append(f"    lhs{part}{plane} = tl.load({weight})")
            acc = f"acc=y{part}, " if plane else ""
            body += [
                f"    x = tl.load({source})",
                f'    y{part} = tl.dot(lhs{part}{plane}, x, {acc}input_precision="ieee")',
            ]
        body.append(f"    f{part} = tl.reshape(y{part}, ({width * lanes},))")
    mask = "" if binary else ", live"
    start = 0
    pick = "pick"
    while start < half:
        # Vector producers use dense output. Decompose the final
        # partial strip into full transfers without a masked gather.
        if binary and start + strip > half:
            strip = 1 << ((half - start).bit_length() - 1)
            slot, pick = f"slot{start}", f"pick{start}"
            lines += [
                f"    {slot} = tl.arange(0, {2 * lanes * strip})",
                f"    {pick} = ({slot} & 1) * {width // 2 * lanes} + {slot} // 2",
            ]
        body += [
            f"    even = tl.gather(f0, {pick} + {start * lanes}, 0)",
            f"    odd = tl.gather(f1, {pick} + {start * lanes}, 0)",
            f"    freq = {start} + tl.arange(0, {strip})[:, None]",
            f"    dst = 2 * (batch * {spec.length} + freq * {prefix} + group * {first}) + word",
        ]
        if not binary:
            body.append(f"    live = (freq < {half}) & (word < {2 * first})")
        body += [
            f"    tl.store(out_ptr + dst, tl.reshape(even + odd, ({strip}, {2 * lanes})){mask})",
            f"    tl.store(out_ptr + dst + {spec.length}, tl.reshape(even - odd, ({strip}, {2 * lanes})){mask})",
        ]
        start += strip
    _emit_dif_batch_loop(lines, body, pack)
    return name, "\n".join(lines) + "\n", params, ()


def _emit_grouped_mixed_band(spec, cfg, name, params):
    """Consume full complex columns on the middle and terminal matrix axes."""
    radix, first, prefix = spec.stage_radix, spec.n1, spec.stage_span
    remaining = spec.length // (prefix * radix)
    tail = remaining == 1
    height = cfg.tile_size if tail else radix
    pitch, pack = spec.vector_dif_plane_pitch, spec.vector_dif_batch_group
    stride = next_power_of_two(first)
    cols = stride if tail else stride * spec.vector_dif_sample_group
    index = f"group * {2 * height * 2 * radix}" if tail else "0"
    real_inverse = spec.vector_real_boundary and spec.direction == "inverse"
    if spec.vector_real_boundary:
        name += "_real"
    outputs = height if real_inverse else 2 * height
    coeff = _matrix_block(f"roots_ptr + {index}", outputs, 2 * radix, 2 * radix)
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    group = tl.program_id(0)",
        f"    weight = tl.load({coeff})",
    ]
    column = 2 * radix * stride if tail else cols
    source = _matrix_block("src", 2 * radix, cols, remaining * stride)
    body = [
        f"    base = 2 * batch * {pitch}",
        f"    src = in_ptr + base + group * {column}",
        f"    x = tl.load({source})",
        '    value = tl.dot(weight, x, input_precision="ieee")',
    ]
    if not tail:
        target = _matrix_block("dst", 2 * radix, cols, remaining * stride)
        body += [
            f"    dst = out_ptr + base + group * {cols}",
            f"    tl.store({target}, value)",
        ]
    elif real_inverse:
        body += [
            f"    dst = out_ptr + batch * out_dist + group * {first}",
            f"    target = tl.make_block_ptr(base=dst, shape=({radix}, {first}),"
            f" strides=({prefix}, 1), offsets=(0, 0),"
            f" block_shape=({height}, {stride}), order=(1, 0))",
            "    tl.store(target, value, boundary_check=(0, 1))",
        ]
    elif spec.vector_real_boundary:
        # Store only complete rows as a rectangle. Giving a masked
        # whole plane to the backend can read and write past its column
        # group during an unaligned run. The last row is split explicitly.
        full = radix // 2
        groups, partial = divmod(spec.length // 2 + 1 - full * prefix, first)
        body += [
            f"    re = dsa.extract_slice(value, [0, 0], [{height}, {stride}], [1, 1])",
            f"    im = dsa.extract_slice(value, [{height}, 0], [{height}, {stride}], [1, 1])",
            f"    y = tl.reshape(tl.join(re, im), ({height}, {2 * stride}))",
            f"    dst = out_ptr + 2 * (batch * out_dist + group * {first})",
            f"    target = tl.make_block_ptr(base=dst, shape=({full}, {2 * first}),"
            f" strides=({2 * prefix}, 1), offsets=(0, 0),"
            f" block_shape=({height}, {2 * stride}), order=(1, 0))",
            "    tl.store(target, y, boundary_check=(0, 1))",
        ]
        for branch, width in ((f"group < {groups}", groups and first), (f"group == {groups}", partial)):
            if width:
                body += [
                    f"    if {branch}:",
                    f"        last = dsa.extract_slice(y, [{full}, 0], [1, {2 * stride}], [1, 1])",
                    f"        ptr = tl.make_block_ptr(base=dst + {2 * full * prefix}, shape=(1, {2 * width}),"
                    f" strides=({2 * prefix}, 1), offsets=(0, 0),"
                    f" block_shape=(1, {2 * stride}), order=(1, 0))",
                    "        tl.store(ptr, last, boundary_check=(1,))",
                ]
    else:
        body += [
            f"    re = dsa.extract_slice(value, [0, 0], [{height}, {stride}], [1, 1])",
            f"    im = dsa.extract_slice(value, [{height}, 0], [{height}, {stride}], [1, 1])",
            f"    y = tl.reshape(tl.join(re, im), ({height}, {2 * stride}))",
            f"    dst = out_ptr + 2 * (batch * out_dist + group * {first})",
            f"    target = tl.make_block_ptr(base=dst, shape=({radix}, {2 * first}),"
            f" strides=({2 * prefix}, 1), offsets=(0, 0),"
            f" block_shape=({height}, {2 * stride}), order=(1, 0))",
            "    tl.store(target, y, boundary_check=(0, 1))",
        ]
    _emit_dif_batch_loop(lines, body, pack)
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_dif_mixed_chain(spec, cfg):
    """Apply successive DIF digits down planar, power-of-two pitched bands."""
    n, first, radix, prefix = spec.length, spec.n1, spec.stage_radix, spec.stage_span
    pitch, stride = spec.vector_dif_plane_pitch, next_power_of_two(first)
    previous, pack = spec.vector_dif_previous_radix, spec.vector_dif_batch_group
    rows, lanes = cfg.tile_size, cfg.block_size
    remaining = n // (prefix * radix)
    tail = remaining == 1
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    name = (f"v2_vector_dif_{spec.direction}_n{n}_r{radix}_p{prefix}_mixed_chain_"
            f"{first}_r{rows}_c{lanes}_g{pack}")
    if spec.vector_dif_aligned_io:
        name += "_aligned"
    if spec.vector_dif_stacked:
        name += "_stacked"
        if spec.vector_dif_sample_group:
            name += f"_cols{spec.vector_dif_sample_group}"
        if prefix == 1:
            return _emit_vector_dif_sample_major_head(spec, cfg, name, params)
        if spec.vector_dif_sample_group:
            return _emit_grouped_mixed_band(spec, cfg, name, params)
        # A small terminal already fits one efficient matrix tile.
        if tail and radix > 32 and radix % 2 == 0:
            return _emit_split_terminal(spec, cfg, name, params)
        if not tail:
            extent = next_power_of_two(radix)
            # The basis has padded rows, but its live rectangle and the
            # sample planes need no padding. Block pointers allow a single
            # reduction per plane even for non-power-of-two matrix digits.
            lines = [
                "@triton.jit", f"def {name}({', '.join(params)}):",
                "    group = tl.program_id(0)",
            ]
            body = [f"    base = 2 * batch * {pitch}"]
            for plane in range(2):
                weight = _matrix_block(f"roots_ptr + {plane * extent}", 2 * radix, radix, 2 * extent)
                source = _matrix_block("source", radix, stride, remaining * 2 * stride)
                lines += [
                    f"    weight = {weight}",
                    f"    lhs{plane} = tl.load(weight)",
                ]
                acc = "acc=value, " if plane else ""
                body += [
                    f"    source = in_ptr + base + group * {2 * stride} + {plane * stride}",
                    f"    x = tl.load({source})",
                    f'    value = tl.dot(lhs{plane}, x, {acc}input_precision="ieee")',
                ]
            target = _matrix_block("target", 2 * radix, stride, stride)
            body += [
                f"    target = out_ptr + base + group * {2 * radix * stride}",
                f"    tl.store({target}, value)",
            ]
            _emit_dif_batch_loop(lines, body, pack)
            return name, "\n".join(lines) + "\n", params, ()
    if prefix == 1:
        return _emit_vector_dif_mixed_head(spec, cfg, name, params)
    if spec.single_complex_fourstep:
        return _emit_stacked_dif_axis(spec, cfg, name, params)
    if radix <= 16 and not tail:
        return _emit_vector_dif_mixed_group(spec, cfg, name + "_packed", params)
    inplace_middle = spec.n2 != 0
    if tail and radix <= 16 and pack > 1:
        return _emit_vector_dif_mixed_finish(spec, cfg, name + "_compact", params)
    if inplace_middle:
        name += "_sample_major"
    aligned_middle = spec.vector_dif_out_of_place_half
    if aligned_middle:
        name += "_aligned_reflection"
    setup, body, codelets = [], [], ()
    if radix <= 16:
        codelets = (radix,)
        physical_prefix = prefix // first * stride
        setup += [
            f"    band = tl.program_id(0) * {rows} + tl.arange(0, {rows})[:, None]",
            f"    col = tl.arange(0, {stride})[None, :]",
            f"    live = (band < {prefix // first}) & (col < {first})",
            f"    index = band * {stride} + col",
        ]
        if inplace_middle:
            setup.append(f"    sample_index = band * {radix * stride} + col")
        for d in range(radix):
            offset = d * physical_prefix
            sample = f"sample_index + {d * stride}" if inplace_middle else f"index + {offset}"
            if previous and d:
                setup += [
                    f"    wr{d} = tl.load(roots_ptr + index + {offset}, live, 0.)",
                    f"    wi{d} = tl.load(roots_ptr + index + {pitch + offset}, live, 0.)",
                ]
            body += [
                f"    r{d} = tl.load(in_ptr + base + {sample}, live, 0.)",
                f"    i{d} = tl.load(in_ptr + base + {pitch} + {sample}, live, 0.)",
            ]
            if previous and d:
                body.append(f"    r{d}, i{d} = _cmul(r{d}, i{d}, wr{d}, wi{d})")
        real = [f"r{d}" for d in range(radix)]
        imag = [f"i{d}" for d in range(radix)]
        body += emit_codelet_call("    ", radix, spec.direction, real, imag)
        points = rows * stride
        setup += [
            f"    word = tl.arange(0, {2 * points})",
            f"    compact = word < {2 * rows * first}",
            f"    take = tl.where(compact, (word & 1) * {points} + word // 2"
            f" + word // {2 * first} * {stride - first}, 0)",
            f"    dst = tl.program_id(0) * {2 * rows * first} + word",
        ]
        for d in range(radix):
            body += [
                f"    value = tl.zeros(({2 * points},), tl.float32)",
                f"    value = dsa.insert_slice(value, tl.reshape(r{d}, ({points},)), [0], [{points}], [1])",
                f"    value = dsa.insert_slice(value, tl.reshape(i{d}, ({points},)), [{points}], [{points}], [1])",
                f"    tl.store(out_ptr + 2 * batch * out_dist + {2 * d * prefix} + dst,"
                f" tl.gather(value, take, 0), compact & (dst < {2 * prefix}))",
            ]
    else:
        reduction = next_power_of_two(radix)
        tiles = math.ceil((radix if tail else radix // 2 + 1) / rows)
        column_tiles = stride // lanes
        setup += [
            f"    band = tl.program_id(0) // {tiles}",
            f"    tile = tl.program_id(0) % {tiles}",
            f"    group = band // {column_tiles}",
            f"    start = band % {column_tiles} * {lanes}",
            f"    col = start + tl.arange(0, {lanes})",
            f"    digit = tl.arange(0, {reduction})[:, None]",
            f"    freq = tile * {rows} + tl.arange(0, {rows})",
            f"    row = tl.arange(0, {2 * rows})[:, None]",
            f"    k = tl.arange(0, {reduction})[None, :]",
        ]
        physical_prefix = prefix // first * stride
        imag_offset = pitch
        if spec.vector_dif_stacked:
            index = f"digit * {2 * physical_prefix} + group * {stride}"
            imag_offset = physical_prefix
        elif tail:
            index = (f"(group * {radix} + digit) * {stride}" if inplace_middle else
                     f"digit * {physical_prefix} + group * {stride}")
        else:
            index = f"(digit * {remaining} + group) * {stride}"
        # Both references use the same pointer for an in-place pass. The
        # compiler must preserve the loads before writing these bands.
        src = "out_ptr" if inplace_middle and not tail else "in_ptr"
        body += [
            f"    src = {src} + base + {index} + col[None, :]",
            f"    live = digit < {radix}",
            "    xr = tl.load(src, live, 0.)",
            f"    xi = tl.load(src + {imag_offset}, live, 0.)",
        ]
        if tail:
            setup += [
                f"    matrix = ((group // {prefix // (first * previous)}) * {tiles} + tile) * {4 * rows * reduction}",
                f"    coeff = roots_ptr + matrix + row * {2 * reduction} + k",
                "    lhs_r = tl.load(coeff)",
                f"    lhs_i = tl.load(coeff + {reduction})",
            ]
            body += [
                '    value = tl.dot(lhs_r, xr, input_precision="ieee")',
                '    value = tl.dot(lhs_i, xi, acc=value, input_precision="ieee")',
                f"    word = tl.arange(0, {2 * lanes})[None, :]",
            ]
            strip = min(rows, max(1, 2048 // lanes))
            if spec.vector_dif_stacked:
                # Interleave directly from the accumulator. The gather index
                # is common to every row strip and every batch in the group.
                setup += [
                    f"    slot = tl.arange(0, {strip * 2 * lanes})",
                    f"    interleave = (slot & 1) * {rows * lanes} + slot // 2",
                ]
                body.append(f"    plane = tl.reshape(value, ({2 * rows * lanes},))")
            for offset in range(0, rows, strip):
                if spec.vector_dif_stacked:
                    body += [
                        f"    pair = tl.gather(plane, interleave + {offset * lanes}, 0)",
                        f"    packed = tl.reshape(pair, ({strip}, {2 * lanes}))",
                    ]
                else:
                    body += [
                        f"    re = dsa.extract_slice(value, [{offset}, 0], [{strip}, {lanes}], [1, 1])",
                        f"    im = dsa.extract_slice(value, [{rows + offset}, 0], [{strip}, {lanes}], [1, 1])",
                        f"    packed = tl.reshape(tl.join(re, im), ({strip}, {2 * lanes}))",
                    ]
                body += [
                    f"    out_freq = (tile * {rows} + {offset} + tl.arange(0, {strip}))[:, None]",
                    f"    dst = 2 * (batch * out_dist + out_freq * {prefix} + group * {first} + start)",
                    f"    tl.store(out_ptr + dst + word, packed, (out_freq < {radix}) & (2 * start + word < {2 * first}))",
                ]
        else:
            setup.append(f"    basis = tl.load(roots_ptr + tile * {2 * rows * reduction} + row * {reduction} + k)")
            body += [
                '    vr = tl.dot(basis, xr, input_precision="ieee")',
                '    vi = tl.dot(basis, xi, input_precision="ieee")',
            ]
            for accum, a, b in (("vr", "cr", "sr"), ("vi", "ci", "si")):
                body += [
                    f"    {a} = dsa.extract_slice({accum}, [0, 0], [{rows}, {lanes}], [1, 1])",
                    f"    {b} = dsa.extract_slice({accum}, [{rows}, 0], [{rows}, {lanes}], [1, 1])",
                ]
            # Use an aligned reflected tile when the half basis fits in one
            # tile. Otherwise reflect each tile in place, reversing its rows.
            single = tiles == 1
            mirror = f"{rows} + tl.arange(0, {rows})" if single else f"{radix - rows + 1} - tile * {rows} + tl.arange(0, {rows})"
            setup += [f"    mirror = {mirror}", f"    lane = tl.arange(0, {rows * lanes})"]
            if single:
                setup.append(f"    take = tl.minimum({rows - 1}, tl.maximum(0, {radix - rows} - lane // {lanes}))"
                             f" * {lanes} + lane % {lanes}")
            else:
                setup.append(f"    take = lane ^ {(rows - 1) * lanes}")
            positive = min(rows, radix) if single else radix // 2 + 1
            for freq, r, i, bound in (
                ("freq", "cr - si", "ci + sr", f"freq < {positive}"),
                ("mirror", "cr + si", "ci - sr", f"(mirror >= {positive}) & (mirror < {radix})"),
            ):
                body += [f"    re = {r}", f"    im = {i}"]
                if freq == "mirror":
                    body += [
                        f"    {part} = tl.reshape(tl.gather(tl.reshape({part}, ({rows * lanes},)), take, 0), ({rows}, {lanes}))"
                        for part in ("re", "im")
                    ]
                band = (f"{freq}[:, None] * {remaining} + group" if inplace_middle else
                        f"group * {radix} + {freq}[:, None]")
                if aligned_middle and freq == "mirror":
                    bound = f"mirror < {radix}"
                body += [
                    f"    dst = base + ({band}) * {stride} + col[None, :]",
                    f"    live = ({bound})[:, None]",
                    "    tl.store(out_ptr + dst, re, live)",
                    f"    tl.store(out_ptr + dst + {pitch}, im, live)",
                ]
    body.insert(0, f"    base = 2 * batch * {pitch}")
    lines = ["@triton.jit", f"def {name}({', '.join(params)}):", "    if nbatch == 0:", "        return"]
    lines += setup
    if spec.vector_dif_stacked:
        _emit_dif_batch_loop(lines, body, pack)
    elif pack > 1:
        lines += [
            f"    begin = tl.program_id(1) * {pack}",
            "    step = 0",
            f"    while step < tl.minimum({pack}, nbatch - begin):",
            "        batch = (begin + step).to(tl.int64)",
            *("    " + line for line in body),
            "        step += 1",
        ]
    else:
        lines += ["    batch = tl.program_id(1).to(tl.int64)"] + body
    return name, "\n".join(lines) + "\n", params, codelets


def _emit_vector_dif_stage(spec: TransformSpec, cfg: OptimizationConfig):
    """Switch the unit-stride lane axis once frequency prefixes fill a tile."""
    n, prefix = spec.length, spec.stage_span
    layout = spec.vector_dif_layout
    if layout == "power_axis":
        return _emit_vector_power_axis(spec, cfg)
    if layout == "matrix_suffix":
        return _emit_vector_dif_matrix_suffix(spec, cfg)
    if layout == "mixed_chain":
        return _emit_vector_dif_mixed_chain(spec, cfg)
    if layout == "matrix_chain":
        return _emit_vector_dif_matrix_chain(spec, cfg)
    if layout == "exchange":
        return _emit_vector_dif_exchange(spec, cfg)
    if layout == "tail":
        return _emit_vector_dif_tail(spec, cfg)
    axis = spec.vector_dif_padded_prefix
    axis_pitch = vector_dif_align(axis) if axis else 0
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    if layout == "trim":
        return _emit_vector_dif_trim(spec, cfg)
    if layout == "compact":
        if spec.output_axis and not spec.vector_dif_flat_output:
            return _emit_vector_dif_transposed_output(spec, cfg)
        plane = n // axis * axis_pitch
        block = cfg.block_size
        name = f"v2_vector_dif_compact_n{n}_p{axis}_b{block}"
        if spec.vector_dif_flat_output:
            real = spec.vector_dif_inverse_real
            rows = spec.output_axis.lines if spec.output_axis else 1
            words = 1 if real else 2
            name += f"_flat_r{rows}_w{words}"
            narrow = spec.vector_dif_i32_compact
            if narrow:
                name += "_i32"
            program = "tl.program_id(0)" if narrow else "tl.program_id(0).to(tl.int64)"
            batch_count = "nbatch" if narrow else "nbatch.to(tl.int64)"
            lines = [
                "@triton.jit", f"def {name}({', '.join(params)}):",
                "    if nbatch == 0:", "        return",
                f"    lead = (out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // 4",
                f"    word = {program} * {block} + tl.arange(0, {block}) - lead",
                f"    valid = (word >= 0) & (word < {words * n} * {batch_count})",
                f"    index = word // {words}",
            ]
            if spec.output_axis and not real:
                # Compute the plane address once per complex sample. Each
                # program still owns whole output sectors in the flat grid.
                lines[5:5] = [
                    "    if lead % 2 == 0:",
                    f"        pair = {program} * {block // 2} + tl.arange(0, {block // 2}) - lead // 2",
                    f"        live = (pair >= 0) & (pair < {n} * {batch_count})",
                    f"        row = pair // {n * rows} * {rows} + pair % {rows}",
                    f"        k = pair // {rows} % {n}",
                    f"        addr = 2 * row.to(tl.int64) * {plane} + k // {axis} * {axis_pitch} + k % {axis}",
                    "        re = tl.load(in_ptr + addr, live, 0.0)",
                    f"        im = tl.load(in_ptr + addr + {plane}, live, 0.0)",
                    f"        word = {program} * {block} + tl.arange(0, {block}) - lead",
                    f"        values = tl.reshape(tl.join(re, im), ({block},))",
                    f"        tl.store(out_ptr + word, values, (word >= 0) & (word < {2*n} * {batch_count}))",
                    "        return",
                ]
            if spec.output_axis:
                lines += [
                    f"    batch = index // {n * rows} * {rows} + index % {rows}",
                    f"    freq = index // {rows} % {n}",
                ]
            else:
                lines += [f"    batch = index // {n}", f"    freq = index % {n}"]
            component = "0" if real else "word % 2"
            batch_index = "batch.to(tl.int64)" if narrow else "batch"
            lines += [
                f"    src = (2 * {batch_index} + {component}) * {plane} + freq // {axis} * {axis_pitch} + freq % {axis}",
                "    value = tl.load(in_ptr + src, valid, 0.0)",
                "    tl.store(out_ptr + word, value, valid)",
            ]
            return name, "\n".join(lines) + "\n", params, ()
        lines = [
            "@triton.jit", f"def {name}({', '.join(params)}):",
            "    if nbatch == 0:", "        return",
            f"    lead = (out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // 4",
            f"    word = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block}) - lead",
            f"    valid = (word >= 0) & (word < 2 * nbatch.to(tl.int64) * {n})",
            f"    batch = word // {2 * n}",
            f"    freq = (word % {2 * n}) // 2",
            f"    src = (2 * batch + word % 2) * {plane} + freq // {axis} * {axis_pitch} + freq % {axis}",
            "    value = tl.load(in_ptr + src, valid, 0.0)",
            "    tl.store(out_ptr + word, value, valid)",
        ]
        return name, "\n".join(lines) + "\n", params, ()
    if layout == "transpose":
        tile, remaining = cfg.tile_size, n // prefix
        name = f"v2_vector_dif_transpose_n{n}_p{prefix}_t{tile}"
        if axis:
            name += "_padded"
        src_pitch = vector_dif_align(remaining) if axis else remaining
        dst_pitch = axis_pitch if axis else prefix
        src_plane = prefix * src_pitch
        dst_plane = remaining * dst_pitch
        src_base = f"2 * batch * {src_plane}" if axis else "2 * batch * in_dist"
        dst_base = f"2 * batch * {dst_plane}" if axis else "2 * batch * out_dist"
        lines = [
            "@triton.jit", f"def {name}({', '.join(params)}):",
            "    if nbatch == 0:", "        return",
            "    batch = tl.program_id(2).to(tl.int64)",
            f"    p = tl.program_id(0) * {tile} + tl.arange(0, {tile})",
            f"    j = tl.program_id(1) * {tile} + tl.arange(0, {tile})",
            f"    src = p[:, None] * {src_pitch} + j[None, :]",
            f"    dst = j[:, None] * {dst_pitch} + p[None, :]",
            f"    valid = (p[:, None] < {prefix}) & (j[None, :] < {remaining})",
        ]
        # Keep the destination bounds separable for the store lowering.
        # Transposing the source mask can turn this into an update of the
        # existing output tile, including lanes owned by other programs.
        lines.append(f"    dst_valid = (j[:, None] < {remaining}) & (p[None, :] < {dst_pitch})")
        for src_offset, dst_offset in ((0, 0), (src_plane, dst_plane)):
            lines += [
                f"    part = tl.load(in_ptr + {src_base} + {src_offset} + src, valid, 0.0)",
                f"    tl.store(out_ptr + {dst_base} + {dst_offset} + dst, tl.trans(part), dst_valid)",
            ]
        return name, "\n".join(lines) + "\n", params, ()

    radix, block = spec.stage_radix, cfg.block_size
    remaining = n // (prefix * radix)
    early = layout == "sample"
    first = prefix == 1
    last = remaining == 1 and not axis
    if early:
        src_pitch = vector_dif_align(radix * remaining) if axis else radix * remaining
    else:
        src_pitch = prefix // axis * axis_pitch if axis else prefix
    width = remaining if early else src_pitch
    store_width = vector_dif_align(remaining) if early and axis else width
    src_plane = (prefix * src_pitch if early else radix * remaining * src_pitch) if axis else n
    dst_plane = (radix * prefix if early else radix * remaining) * store_width if axis else n
    tiles = (store_width + block - 1) // block
    src_base = spec.input_axis.base("batch") if spec.input_axis else "batch * in_dist"
    dst_base = spec.output_axis.base("batch") if spec.output_axis else "batch * out_dist"
    if axis:
        if not first:
            src_base = f"batch * {src_plane}"
        dst_base = f"batch * {dst_plane}"
    name = f"v2_vector_dif_{spec.direction}_n{n}_r{radix}_p{prefix}_b{block}_{layout}"
    if spec.vector_dif_resident:
        name += "_resident"
    if spec.vector_dif_hermitian_input:
        name += "_hermitian"
    if axis:
        name += f"_padded{axis}"
    strided_edge = first and spec.input_axis and spec.input_axis.transposed
    if strided_edge:
        name += f"_stride{spec.input_axis.row_pitch}"
    params = ["in_ptr", "out_ptr"]
    if remaining > 1:
        params.append("roots_ptr")
    params += ["nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    batch = tl.program_id(1).to(tl.int64)",
        "    program = tl.program_id(0)",
        f"    lane = program % {tiles} * {block} + tl.arange(0, {block})",
        f"    group = program // {tiles}",
        "    p, j = group, lane" if early else "    p, j = lane, group",
        f"    valid = lane < {width}",
        f"    src_base = ({src_base})" if first and spec.stockham_real else f"    src_base = 2 * ({src_base})",
        f"    dst_base = 2 * ({dst_base})",
    ]
    for d in range(radix):
        if spec.vector_dif_hermitian_input:
            start = f"{d * remaining} + program * {block}"
            _emit_hermitian_pair(lines, n, block, "batch * in_dist", start, f"r{d}", f"i{d}", mask="valid")
        elif strided_edge and spec.vector_dif_resident:
            lines += [
                f"    src = src_base + 2 * ({d * remaining} + j[:, None]) * {spec.input_axis.row_pitch}",
                f"    r{d}, i{d} = tl.split(tl.load(in_ptr + src + tl.arange(0, 2), valid[:, None], 0.0))",
            ]
        elif strided_edge:
            stride = spec.input_axis.row_pitch
            lines += [
                f"    src = src_base + 2 * ({d * remaining} + j) * {stride}",
                f"    r{d} = tl.load(in_ptr + src, valid, 0.0)",
                f"    i{d} = tl.load(in_ptr + src + 1, valid, 0.0)",
            ]
        elif first and spec.stockham_real:
            lines += [
                f"    r{d} = tl.load(in_ptr + src_base + {d * remaining} + j, valid, 0.0)",
                f"    i{d} = tl.zeros(({block},), tl.float32)",
            ]
        elif first:
            lines += [
                f"    q = program % {tiles} * {2 * block} + tl.arange(0, {2 * block})",
                f"    pair = tl.load(in_ptr + src_base + {2 * d * remaining} + q, q < {2 * remaining}, 0.0)",
                f"    r{d}, i{d} = tl.split(tl.reshape(pair, ({block}, 2)))",
            ]
        else:
            src = f"p * {src_pitch} + {d * remaining} + j" if early else (
                f"({d * remaining} + j) * {src_pitch} + p"
            )
            lines += [
                f"    src = src_base + {src}",
                f"    r{d} = tl.load(in_ptr + src, valid, 0.0)",
                f"    i{d} = tl.load(in_ptr + src + {src_plane}, valid, 0.0)",
            ]
    codelet = _emit_resident_dif_butterfly(lines, spec)
    for d in range(radix):
        if d and remaining > 1:
            base = 2 * (n - n // prefix + (d - 1) * remaining)
            mask = ", valid, 0.0" if early else ""
            lines += [
                f"    wr = tl.load(roots_ptr + {base} + j{mask})",
                f"    wi = tl.load(roots_ptr + {base + remaining} + j{mask})",
                f"    r{d}, i{d} = _cmul(r{d}, i{d}, wr, wi)",
            ]
        if last:
            count = min(prefix, n // 2 + 1 - d * prefix) if spec.stockham_real else prefix
            if count <= 0:
                break
            if d == 0 and spec.stockham_real:
                endpoints = f"(p == 0) | (p == {n // 2})" if n % 2 == 0 else "p == 0"
                lines.append(f"    i0 = tl.where({endpoints}, 0.0, i0)")
            elif spec.stockham_real and n % 2 == 0 and d * prefix <= n // 2 < (d + 1) * prefix:
                lines.append(f"    i{d} = tl.where(p == {n // 2 - d * prefix}, 0.0, i{d})")
            lines += [
                f"    q = program % {tiles} * {2 * block} + tl.arange(0, {2 * block})",
                f"    pair = tl.reshape(tl.join(r{d}, i{d}), ({2 * block},))",
                f"    tl.store(out_ptr + dst_base + {2 * d * prefix} + q, pair, q < {2 * count})",
            ]
        else:
            dst = f"({d * prefix} + p) * {store_width} + j" if early else (
                f"j * {radix * store_width} + {d * store_width} + p"
            )
            mask = f"lane < {store_width}" if store_width != width else "valid"
            lines += [
                f"    dst = dst_base + {dst}",
                f"    tl.store(out_ptr + dst, r{d}, {mask})",
                f"    tl.store(out_ptr + dst + {dst_plane}, i{d}, {mask})",
            ]
    return name, "\n".join(lines) + "\n", params, (codelet,)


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


def _frequency_dft_output_length(spec: TransformSpec) -> int:
    return spec.length // 2 + 1 if spec.real_boundary == "packed_r2c_direct" else spec.length


def _emit_real_frequency_dft(spec: TransformSpec):
    n, tile = spec.length, spec.frequency_tile
    inverse = spec.real_boundary == "packed_c2r"
    inputs = n // 2 + 1 if inverse else n
    outputs = _frequency_dft_output_length(spec)
    width = next_power_of_two(inputs)
    blocks = (outputs + tile - 1) // tile
    boundary = "c2r" if inverse else "r2c"
    name = f"v2_frequency_dft_{boundary}_n{n}_t{tile}"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    pid = tl.program_id(0)",
        f"    row = (pid // {blocks}).to(tl.int64)",
        f"    tile = pid % {blocks}",
        f"    j = tl.arange(0, {width})",
        f"    k = tile * {tile} + tl.arange(0, {tile})",
        f"    offset = k[:, None] * {width} + j[None, :]",
        f"    wr = tl.load(roots_ptr + offset, k[:, None] < {outputs}, 0.0)",
        f"    wi = tl.load(roots_ptr + {outputs * width} + offset, k[:, None] < {outputs}, 0.0)",
    ]
    if inverse:
        endpoints = f"(j == 0) | (j == {n // 2})" if n % 2 == 0 else "j == 0"
        lines += [
            f"    word = tl.arange(0, {2 * width})",
            f"    raw = tl.load(in_ptr + 2 * row * in_dist + word, word < {2 * inputs}, 0.0)",
            f"    xr, xi = tl.split(tl.reshape(raw, ({width}, 2)))",
            f"    xi = tl.where({endpoints}, 0.0, xi)",
            "    yr = tl.sum(xr[None, :] * wr - xi[None, :] * wi, 1)",
            f"    tl.store(out_ptr + row * out_dist + k, yr, k < {outputs})",
        ]
    else:
        lines += [
            f"    xr = tl.load(in_ptr + row * in_dist + j, j < {inputs}, 0.0)",
            "    yr = tl.sum(xr[None, :] * wr, 1)",
            "    yi = tl.sum(xr[None, :] * wi, 1)",
            f"    word = tile * {2 * tile} + tl.arange(0, {2 * tile})",
            f"    value = tl.reshape(tl.join(yr, yi), ({2 * tile},))",
            f"    tl.store(out_ptr + 2 * row * out_dist + word, value, word < {2 * outputs})",
        ]
    return name, "\n".join(lines) + "\n", params, ()


def _matrix_dft_shape(spec):
    n = spec.length
    half = n // 2 + 1
    if spec.real_boundary == "packed_c2r":
        return 2 * half, n, 2, 1
    if spec.real_boundary == "packed_r2c_direct":
        return n, 2 * half, 1, 2
    return 2 * n, 2 * n, 2, 2


def _emit_dense_line_product(spec, cfg):
    """Tile the live reduction along the coefficient table's row stride."""
    inputs, outputs, input_scale, output_scale = _matrix_dft_shape(spec)
    rows, columns = cfg.batch_pack, cfg.tile_size
    stride = next_power_of_two(outputs)
    tiles = (outputs + columns - 1) // columns
    name = (f"v2_matrix_dft_{spec.direction}_n{spec.length}_{spec.real_boundary}"
            f"_r{rows}_c{columns}_line_blocks")
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    block = tl.program_id(0)",
        f"    first = block // {tiles} * {rows}",
        f"    column = block % {tiles} * {columns}",
        f"    src = in_ptr + first.to(tl.int64) * in_dist * {input_scale}",
        f"    dst = out_ptr + first.to(tl.int64) * out_dist * {output_scale}",
    ]
    # A padded final reduction still fits the power-of-two basis table.
    step = min(next_power_of_two(inputs), 512 if rows <= 16 and columns <= 32 else 256)
    for offset in range(0, inputs, step):
        k = min(step, (inputs - offset + 15) // 16 * 16)
        acc = "acc=result, " if offset else ""
        lines += [
            f"    x = tl.make_block_ptr(base=src, shape=(nbatch - first, {inputs}),"
            f" strides=(in_dist * {input_scale}, 1), offsets=(0, {offset}),"
            f" block_shape=({rows}, {k}), order=(1, 0))",
            '    lhs = tl.load(x, boundary_check=(0, 1), padding_option="zero")',
        ]
        if stride % columns:
            lines += [
                f"    table = tl.make_block_ptr(base=roots_ptr + {offset * stride}, shape=({k}, {stride}),"
                f" strides=({stride}, 1), offsets=(0, column), block_shape=({k}, {columns}), order=(1, 0))",
                '    rhs = tl.load(table, boundary_check=(1,), padding_option="zero")',
            ]
        else:
            lines += [
                f"    table = roots_ptr + {offset * stride} + column",
                f"    rhs = tl.load({_matrix_block('table', k, columns, stride)})",
            ]
        lines.append(f'    result = tl.dot(lhs, rhs, {acc}input_precision="ieee")')
    lines += [
        f"    target = tl.make_block_ptr(base=dst, shape=(nbatch - first, {outputs}),"
        f" strides=(out_dist * {output_scale}, 1), offsets=(0, column),"
        f" block_shape=({rows}, {columns}), order=(1, 0))",
        "    tl.store(target, result, boundary_check=(0, 1))",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_matrix_dft(spec, cfg):
    if spec.matrix_dft_line and cfg.tile_size <= next_power_of_two(_matrix_dft_shape(spec)[1]):
        return _emit_dense_line_product(spec, cfg)
    inputs, outputs, input_scale, output_scale = _matrix_dft_shape(spec)
    reduction = next_power_of_two(inputs)
    stride = next_power_of_two(outputs)
    rows, columns = cfg.batch_pack, cfg.tile_size
    # A transposed plane can supply its own padded grid. For contiguous
    # lines only schedule tiles that project at least one live column.
    grid_words = stride if spec.input_axis and not spec.output_axis else outputs
    tiles = (grid_words + columns - 1) // columns
    name = (f"v2_matrix_dft_{spec.direction}_n{spec.length}_{spec.real_boundary}"
            f"_r{rows}_c{columns}")
    axis = spec.input_axis
    if axis:
        name += "_transposed"
    if spec.matrix_dft_line:
        name += "_line"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    block = tl.program_id(0)",
        f"    row = (block // {tiles}).to(tl.int64) * {rows} + tl.arange(0, {rows})",
        f"    col = (block % {tiles}) * {columns} + tl.arange(0, {columns})",
    ]
    if axis:
        lines.append("    plane = tl.program_id(1).to(tl.int64)")
    mapped = spec.output_axis is not None
    # Split longer projections along the reduction. The same output
    # accumulator serves every chunk of the basis.
    # A mapped transposed input keeps both the paired load and its
    # permutation live. Use the split reduction budget for this edge too.
    full = spec.real_boundary == "none" and not (mapped and axis.transposed)
    step = reduction if full and reduction <= 512 else min(256, reduction)
    for offset in range(0, inputs, step):
        lines.append(f"    j = {offset} + tl.arange(0, {step})")
        if mapped and not axis.transposed:
            lines += [
                f"    base = plane * {axis.plane_pitch} + row * {axis.row_pitch}",
                f"    src = base[:, None] * {input_scale} + j[None, :]",
                f"    lhs = tl.load(in_ptr + src, (row[:, None] < nbatch) & (j[None, :] < {inputs}), 0.0)",
            ]
        elif mapped:
            # Read complete pairs across neighboring lines. Transpose the
            # tile locally so the dot sees one transform per matrix row.
            lines += [
                f"    word = 2 * (block // {tiles}).to(tl.int64) * {rows} + tl.arange(0, {2 * rows})",
                f"    k = {offset // 2} + tl.arange(0, {step // 2})",
                f"    src = 2 * (plane * {axis.plane_pitch} + k[:, None] * {axis.row_pitch}) + word[None, :]",
                f"    raw = tl.load(in_ptr + src, (k[:, None] < {inputs // 2}) & (word[None, :] < 2 * nbatch), 0.0)",
                f"    lhs = tl.reshape(tl.permute(tl.reshape(raw, ({step // 2}, {rows}, 2)), (1, 0, 2)), ({rows}, {step}))",
            ]
        elif axis:
            lines += [
                f"    word = 2 * (block // {tiles}).to(tl.int64) * {rows} + tl.arange(0, {2 * rows})",
                f"    k = tl.arange(0, {step // 2})",
                f"    src = 2 * (plane * {axis.plane_pitch} + k[:, None] * {axis.row_pitch}) + word[None, :]",
                f"    raw = tl.load(in_ptr + src, (k[:, None] < {spec.length}) & (word[None, :] < {2 * axis.lines}), 0.0)",
                f"    lhs = tl.reshape(tl.permute(tl.reshape(raw, ({step // 2}, {rows}, 2)), (1, 0, 2)), ({rows}, {step}))",
            ]
        else:
            lines.append(
                f"    lhs = tl.load(in_ptr + row[:, None] * in_dist * {input_scale} + j[None, :],"
                f" (row[:, None] < nbatch) & (j[None, :] < {inputs}), 0.0)"
            )
        lines.append(f"    rhs = tl.load(roots_ptr + j[:, None] * {stride} + col[None, :],"
                     f" col[None, :] < {stride}, 0.0)")
        if spec.matrix_dft_line:
            accumulator = "acc=result, " if offset else ""
            lines.append(f'    result = tl.dot(lhs, rhs, {accumulator}input_precision="ieee")')
            continue
        lines.append('    partial = tl.dot(lhs, rhs, input_precision="ieee")')
        if offset == 0:
            lines.append("    result = partial")
        else:
            lines.extend([
                "    rounded = result + partial",
                "    virtual = rounded - result",
                "    residual = (result - (rounded - virtual)) + (partial - virtual)",
                "    result = rounded + residual",
            ])
    if mapped:
        dst = spec.output_axis
        if dst.transposed:
            lines += [
                f"    word = 2 * (block // {tiles}).to(tl.int64) * {rows} + tl.arange(0, {2 * rows})",
                f"    k = (block % {tiles}) * {columns // 2} + tl.arange(0, {columns // 2})",
                f"    dst = 2 * (plane * {dst.plane_pitch} + k[:, None] * {dst.row_pitch}) + word[None, :]",
                f"    raw = tl.reshape(tl.permute(tl.reshape(result, ({rows}, {columns // 2}, 2)), (1, 0, 2)),"
                f" ({columns // 2}, {2 * rows}))",
                f"    tl.store(out_ptr + dst, raw, (k[:, None] < {outputs // 2}) & (word[None, :] < 2 * nbatch))",
            ]
        else:
            lines += [
                f"    base = plane * {dst.plane_pitch} + row * {dst.row_pitch}",
                f"    dst = base[:, None] * {output_scale} + col[None, :]",
                f"    tl.store(out_ptr + dst, result, (row[:, None] < nbatch) & (col[None, :] < {outputs}))",
            ]
    elif axis:
        lines.append(f"    tl.store(out_ptr + (plane * {axis.lines} + row[:, None]) * {outputs} + col[None, :],"
                     f" result, (row[:, None] < {axis.lines}) & (col[None, :] < {outputs}))")
    else:
        lines.append(f"    tl.store(out_ptr + row[:, None] * out_dist * {output_scale} + col[None, :], result,"
                     f" (row[:, None] < nbatch) & (col[None, :] < {outputs}))")
    return name, "\n".join(lines) + "\n", params, ()


def _emit_matrix_fourstep_direct_half_mix(spec, cfg, name, params):
    """Read API rows and write both first-axis frequency bands from the same half basis."""
    a, b = spec.n1, spec.n2
    pa = next_power_of_two(a)
    pitch = next_power_of_two(b)
    rows, cols = cfg.block_size, cfg.tile_size // 2
    real_in = spec.real_boundary == "packed_r2c_direct"
    reduction = pa if real_in else 2 * pa
    phase_start = reduction * 2 * pa
    positive = a // 2 + 1
    pack = spec.matrix_fourstep_batch_group
    if pack > 1:
        name += f"_g{pack}"
    lines = ["@triton.jit", f"def {name}({', '.join(params)}):"]
    if pack == 1:
        lines.append("    batch = tl.program_id(2).to(tl.int64)")
    lines += [
        f"    row = tl.program_id(1) * {rows} + tl.arange(0, {rows})",
        f"    freq = tl.program_id(0) * {cols} + tl.arange(0, {cols})",
        f"    word = tl.program_id(0) * {2 * cols} + tl.arange(0, {2 * cols})",
        f"    digit = tl.arange(0, {pa})",
        f"    basis = tl.load(roots_ptr + digit[:, None] * {2 * pa} + word[None, :])",
    ]
    if not real_in:
        lines.append(f"    words = tl.program_id(1) * {2 * rows} + tl.arange(0, {2 * rows})")
    if pack > 1:
        lines += [
            f"    begin = tl.program_id(2) * {pack}",
            f"    for step in range(tl.minimum({pack}, nbatch - begin)):",
            "        batch = (begin + step).to(tl.int64)",
        ]
    body_start = len(lines)
    if real_in:
        lines += [
            f"    src = batch * {a * b} + digit[:, None] * {b} + row[None, :]",
            f"    raw = tl.load(in_ptr + src, (digit[:, None] < {a}) & (row[None, :] < {b}), 0.0)",
            '    value = tl.dot(tl.trans(raw), basis, input_precision="ieee")',
            f"    cr, sr = tl.split(tl.reshape(value, ({rows}, {cols}, 2)))",
            "    pr, pi = cr, sr", "    nr, ni = cr, -sr",
        ]
    else:
        lines += [
            f"    src = 2 * (batch * {a * b} + digit[:, None] * {b}) + words[None, :]",
            f"    raw = tl.load(in_ptr + src, (digit[:, None] < {a}) & (words[None, :] < {2 * b}), 0.0)",
            '    value = tl.dot(tl.trans(raw), basis, input_precision="ieee")',
            f"    co, si = tl.split(tl.reshape(value, ({2 * rows}, {cols}, 2)))",
            f"    cr, ci = tl.split(tl.permute(tl.reshape(co, ({rows}, 2, {cols})), (0, 2, 1)))",
            f"    sr, si = tl.split(tl.permute(tl.reshape(si, ({rows}, 2, {cols})), (0, 2, 1)))",
            "    pr, pi = cr - si, ci + sr",
            "    nr, ni = cr + si, ci - sr",
        ]
    lines += [
        f"    reflected = {a} - tl.program_id(0) * {cols} - {cols - 1} + tl.arange(0, {cols})",
        f"    reverse = tl.broadcast_to(({cols - 1} - tl.arange(0, {cols}))[None, :], ({rows}, {cols}))",
        "    nr = tl.gather(nr, reverse, 1)",
        "    ni = tl.gather(ni, reverse, 1)",
    ]
    for freq, r, i, valid in (("freq", "pr", "pi", f"freq < {positive}"),
                              ("reflected", "nr", "ni", f"(reflected >= {positive}) & (reflected < {a})")):
        phase_offset = phase_start + (2 * pa * b if freq == "reflected" else 0)
        lines += [
            f"    phase = {phase_offset} + row[:, None] * {pa} + freq[None, :]",
            f"    wr = tl.load(roots_ptr + phase, row[:, None] < {b}, 0.0)",
            f"    wi = tl.load(roots_ptr + phase + {pa * b}, row[:, None] < {b}, 0.0)",
            f"    re, im = _cmul({r}, {i}, wr, wi)",
            f"    dst = (batch * {a} + {freq}[:, None]) * {2 * pitch} + row[None, :]",
            f"    write = ({valid})[:, None] & (row[None, :] < {pitch})",
            "    tl.store(out_ptr + dst, tl.trans(re), write)",
            f"    tl.store(out_ptr + dst + {pitch}, tl.trans(im), write)",
        ]
    if pack > 1:
        lines[body_start:] = ["    " + line for line in lines[body_start:]]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_matrix_half_finish(spec, cfg, name, params):
    """Combine cosine and sine projections into both complex frequency bands."""
    a, b, pack = spec.n1, spec.n2, spec.matrix_fourstep_batch_group
    pitch = next_power_of_two(b)
    lanes, rows = cfg.block_size, cfg.tile_size // 4
    name += f"_bands_g{pack}"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    tile = tl.program_id(0)",
        f"    start = tl.program_id(1) * {lanes}",
        f"    col = start + tl.arange(0, {lanes})",
        f"    digit = tl.arange(0, {pitch})",
        f"    coeff = tile * {2 * rows} + tl.arange(0, {2 * rows})",
        f"    basis = tl.load(roots_ptr + digit[:, None] * {2 * pitch} + coeff[None, :])",
        f"    word = 2 * start + tl.arange(0, {2 * lanes})",
        f"    freq = tile * {rows} + tl.arange(0, {rows})",
        f"    reflected = {b - rows + 1} - tile * {rows} + tl.arange(0, {rows})",
        f"    take = tl.arange(0, {rows * 2 * lanes}) ^ {(rows - 1) * 2 * lanes}",
        f"    begin = tl.program_id(2) * {pack}",
        f"    for step in range(tl.minimum({pack}, nbatch - begin)):",
        "        batch = (begin + step).to(tl.int64)",
        f"        src = (batch * {a} + col[:, None]) * {2 * pitch} + digit[None, :]",
        f"        live = (col[:, None] < {a}) & (digit[None, :] < {b})",
        "        xr = tl.load(in_ptr + src, live, 0.)",
        f"        xi = tl.load(in_ptr + src + {pitch}, live, 0.)",
        '        vr = tl.dot(tl.trans(basis), tl.trans(xr), input_precision="ieee")',
        '        vi = tl.dot(tl.trans(basis), tl.trans(xi), input_precision="ieee")',
        f"        cr, sr = tl.split(tl.permute(tl.reshape(vr, ({rows}, 2, {lanes})), (0, 2, 1)))",
        f"        ci, si = tl.split(tl.permute(tl.reshape(vi, ({rows}, 2, {lanes})), (0, 2, 1)))",
        f"        pos = tl.reshape(tl.join(cr - si, ci + sr), ({rows}, {2 * lanes}))",
        f"        neg = tl.reshape(tl.join(cr + si, ci - sr), ({rows * 2 * lanes},))",
        f"        neg = tl.reshape(tl.gather(neg, take, 0), ({rows}, {2 * lanes}))",
        f"        base = out_ptr + batch * {2 * a * b} + word[None, :]",
        f"        tl.store(base + freq[:, None] * {2 * a}, pos, (freq[:, None] < {b // 2 + 1}) & (word[None, :] < {2 * a}))",
        f"        valid = (reflected >= {b // 2 + 1}) & (reflected < {b})",
        f"        tl.store(base + reflected[:, None] * {2 * a}, neg, valid[:, None] & (word[None, :] < {2 * a}))",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_complex_line_panels(spec, cfg, name, params):
    """Apply the first DFT to interleaved components without a source permutation."""
    a, b = spec.n1, spec.n2
    pa, pb = next_power_of_two(a), (b + 15) // 16 * 16
    name += "_complex_panels"
    phase = 2 * pa * pa
    finish = phase + 2 * pa * pb
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    batch = tl.program_id(2).to(tl.int64)",
        "    if batch >= nbatch:", "        return",
        f"    base = batch * {2 * a * b}",
        f"    src = tl.make_block_ptr(base=in_ptr + base, shape=({a}, {2 * b}),"
        f" strides=({2 * b}, 1), offsets=(0, 0), block_shape=({a}, {2 * pb}), order=(1, 0))",
        '    x = tl.load(src, boundary_check=(1,), padding_option="zero")',
        f"    weight = {_matrix_block('roots_ptr', a, 2 * pa, 2 * pa)}",
        '    first = tl.dot(tl.trans(x), tl.load(weight), input_precision="ieee")',
        f"    parts = tl.reshape(first, ({pb}, {4 * pa}))",
    ]
    for j,tag in enumerate(("cr", "sr", "ci", "si")):
        lines.append(f"    {tag} = dsa.extract_slice(parts, [0, {j * pa}], [{pb}, {pa}], [1, 1])")
    lines += [
        f"    pr = tl.load({_matrix_block('roots_ptr + ' + str(phase), pb, pa, pa)})",
        f"    pi = tl.load({_matrix_block('roots_ptr + ' + str(phase + pa * pb), pb, pa, pa)})",
        "    ar, ai = _cmul(cr - si, ci + sr, pr, pi)",
        f"    basis = {_matrix_block('roots_ptr + ' + str(finish), 2 * pb, pb, pb)}",
        f"    pair = {_matrix_block('roots_ptr + ' + str(finish + 2 * pb * pb), 2 * pb, pb, pb)}",
        '    value = tl.dot(tl.load(basis), ar, input_precision="ieee")',
        '    value = tl.dot(tl.load(pair), ai, acc=value, input_precision="ieee")',
    ]
    height = 16
    for begin in range(0, b, height):
        lines += [
            f"    lo = dsa.extract_slice(value, [{begin}, 0], [{height}, {pa}], [1, 1])",
            f"    hi = dsa.extract_slice(value, [{begin + pb}, 0], [{height}, {pa}], [1, 1])",
            f"    out = tl.reshape(tl.join(lo, hi), ({height}, {2 * pa}))",
            f"    dst = tl.make_block_ptr(base=out_ptr + base, shape=({b}, {2 * a}),"
            f" strides=({2 * a}, 1), offsets=({begin}, 0), block_shape=({height}, {2 * pa}), order=(1, 0))",
            "    tl.store(dst, out, boundary_check=(0, 1))",
        ]
    if spec.matrix_fourstep_batch_group > 1:
        pack = spec.matrix_fourstep_batch_group
        lines[2:] = [
            f"    begin = tl.program_id(2).to(tl.int64) * {pack}",
            "    batch = begin",
            f"    while batch < tl.minimum(begin + {pack}, nbatch):",
            *("    " + row for row in lines[5:]),
            "        batch += 1",
        ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_matrix_line_tile(spec, cfg, name, params):
    """Process stripes of samples and frequencies on the two matrix axes.

    Store the rotated intermediate as two [v, r] planes. Neither projection
    needs a global transpose. A real inverse only reads half the first axis.
    """
    a, b = spec.n1, spec.n2
    pa, pb = next_power_of_two(a), next_power_of_two(b)
    real_in = spec.real_boundary == "packed_r2c_direct"
    real_out = spec.real_boundary == "packed_c2r"
    if spec.matrix_fourstep_stage == "line" and not (real_in or real_out):
        return _emit_complex_line_panels(spec, cfg, name, params)
    bank = pa if real_out else 2 * pa
    name += "_line_tile_planar"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    batch = tl.program_id(2).to(tl.int64)",
        "    if batch >= nbatch:", "        return",
    ]
    fused = spec.matrix_fourstep_stage == "line"
    if spec.matrix_fourstep_stage != "finish":
        stripe = cfg.block_size
        rows = a // 2 if real_out else a
        padded = pa // 2 if real_out else pa
        scale = 1 if real_in else 2
        reduction = padded * scale
        distance = spec.length + 2 if real_out else scale * spec.length
        lines += [
            f"    u = tl.arange(0, {padded})",
            f"    start = tl.program_id(1) * {stripe}",
            f"    word = start * {scale} + tl.arange(0, {stripe * scale})",
            f"    src = in_ptr + batch * {distance}",
            f"    x = tl.load(src + u[:, None] * {scale * b} + word[None, :],"
            f" (u[:, None] < {rows}) & (word[None, :] < {scale * b}), 0.0)",
        ]
        if real_out:
            # The projection doubles the interior Hermitian bins. Keep
            # DC real and add the Nyquist contribution after the first dot.
            lines += [
                "    x = tl.where((u[:, None] == 0) & (word[None, :] < 2),"
                " tl.where(word[None, :] == 0, x * 0.5, 0.0), x)",
                f"    nyquist = tl.load(src + {spec.length})",
            ]
        if real_in:
            lines.append("    lhs = tl.trans(x)")
        else:
            lines.append(f"    lhs = tl.reshape(tl.trans(x), ({stripe}, {reduction}))")
        lines += [
            f"    j = tl.arange(0, {reduction})",
            f"    col = tl.arange(0, {bank})",
            f"    basis = roots_ptr + j[:, None] * {bank} + col[None, :]",
            '    real = tl.dot(lhs, tl.load(basis), input_precision="ieee")',
            f"    shifted = tl.load(basis + {reduction * bank})",
            '    imag = tl.dot(lhs, shifted, input_precision="ieee")',
            f"    v = start + tl.arange(0, {stripe})",
            f"    r = tl.arange(0, {bank})",
            f"    pos = v[:, None] * {bank} + r[None, :]",
            f"    ph = roots_ptr + {reduction * 2 * bank} + pos",
            "    wr = tl.load(ph)",
            f"    wi = tl.load(ph + {pb * bank})",
            "    real, imag = _cmul(real, imag, wr, wi)",
        ]
        if real_out:
            lines += [
                "    term = tl.where(r % 2 == 0, nyquist, -nyquist)",
                "    real += tl.where(v[:, None] == 0, term[None, :], 0.0)",
            ]
        if not fused:
            lines += [
                f"    dst = out_ptr + batch * {2 * pb * bank} + pos",
                "    tl.store(dst, real)",
                f"    tl.store(dst + {pb * bank}, imag)",
            ]
    if spec.matrix_fourstep_stage != "mix":
        components = 1 if real_out else 2
        stripe = pb if fused else cfg.tile_size // components
        lines += [
            f"    start = tl.program_id(0) * {stripe}",
            f"    col = start + tl.arange(0, {stripe})",
            f"    r = tl.arange(0, {bank})",
        ]
        if fused:
            # Reuse the two rotated planes directly, keeping the full
            # intermediate in local memory across the matrix reductions.
            offset = (reduction + pb) * 2 * bank
            lines += [
                f"    j = tl.arange(0, {pb})",
                f"    basis = roots_ptr + {offset} + j[:, None] * {pb} + col[None, :]",
                '    result = tl.dot(tl.trans(tl.load(basis)), real, input_precision="ieee")',
                f"    sin = tl.load(basis + {pb * pb})",
                '    result = tl.dot(tl.trans(sin), imag, acc=result, input_precision="ieee")',
            ]
        else:
            lines += [
                f"    j = tl.arange(0, {2 * pb})",
                f"    basis = roots_ptr + j[:, None] * {pb} + col[None, :]",
                f"    lhs = tl.load(in_ptr + batch * {2 * pb * bank} + j[:, None] * {bank} + r[None, :])",
                '    result = tl.dot(tl.trans(tl.load(basis)), lhs, input_precision="ieee")',
            ]
        full = b // 2 if real_in else b
        lines += [
            f"    s = start + tl.arange(0, {stripe})",
            f"    word = tl.arange(0, {components * pa})",
            f"    offset = s[:, None] * {components * a} + word[None, :]",
            f"    dst = out_ptr + batch * {components * spec.output_axis.row_pitch}",
            f"    tl.store(dst + offset, result, (s[:, None] < {full}) & (word[None, :] < {components * a}))",
        ]
        # One independent vector owns the partial final row. A triangular
        # store mask spanning the batch boundary would race with the next row.
        if real_in:
            words = 2 * (spec.length // 2 + 1 - full * a)
            span = next_power_of_two(words)
            lines += [
                f"    if tl.program_id(0) == {full // stripe}:",
                f"        edge = dsa.extract_slice(result, [{full % stripe}, 0], [1, {span}], [1, 1])",
                f"        last = tl.arange(0, {span})",
                f"        tl.store(dst + {2 * full * a} + last, tl.reshape(edge, ({span},)), last < {words})",
            ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_matrix_fourstep(spec, cfg):
    a, b = spec.n1, spec.n2
    pa, pb = next_power_of_two(a), next_power_of_two(b)
    mix_rows = b // 2 + 1 if spec.matrix_fourstep_half_rows else b
    padded_mix_rows = next_power_of_two(mix_rows)
    stage = spec.matrix_fourstep_stage
    real_in = spec.real_boundary == "packed_r2c_direct"
    real_out = spec.real_boundary == "packed_c2r"
    components = 1 if real_out else 2
    first_k = pa if real_in else 2 * pa
    width = spec.length // 2 + 1 if real_in else spec.length
    compact_pitch = vector_dif_align(width * components)
    name = (f"v2_matrix_fourstep_{stage}_{spec.direction}_{a}x{b}_"
            f"{spec.real_boundary}_b{cfg.block_size}_t{cfg.tile_size}")
    if stage == "pack" and spec.matrix_fourstep_pack_group != VECTOR_DIF_SECTOR_WORDS // 2:
        name += f"_g{spec.matrix_fourstep_pack_group}"
    if spec.matrix_fourstep_half_rows:
        name += "_hermitian"
    def edge_source(x_tiles, y_tiles, planes):
        if not spec.matrix_fourstep_persistent_edge:
            return "\n".join(lines) + "\n"
        # Enumerate complete tiles, retaining the pack/rotate layout and
        # the flat writer's alignment relative to the original buffer.
        if stage == "write":
            setup = [f"    tiles = ({x_tiles} + {cfg.block_size - 1}) // {cfg.block_size}"]
        else:
            setup = [f"    tiles = {x_tiles * y_tiles} * ({planes})"]
        body = []
        for line in lines[4:]:
            for axis in range(3):
                line = line.replace(f"tl.program_id({axis})", f"tile_{axis}")
            body.append("    " + line)
        loop = ["    for work in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0)):"]
        if stage == "write":
            loop.append("        tile_0 = work")
        else:
            loop.extend([
                f"        tile_0 = work % {x_tiles}",
                f"        tile_1 = work // {x_tiles} % {y_tiles}",
                f"        tile_2 = work // {x_tiles * y_tiles}",
            ])
        return "\n".join(lines[:4] + setup + loop + body) + "\n"

    if stage == "short_axis":
        name += "_expanded"
    if stage == "mix" and spec.matrix_fourstep_tiled_mix:
        name += "_planar_phase"
    if spec.matrix_fourstep_tiled_mix:
        name += "_scheduled"
    if spec.matrix_fourstep_plane_accumulator:
        name += "_accum"
    if spec.matrix_fourstep_persistent_edge:
        name += "_persistent"
    if spec.matrix_fourstep_split_hermitian_input:
        name += "_split_input"
    params = ["in_ptr", "out_ptr"]
    if stage in ("mix", "finish", "line", "short_axis"):
        params.append("roots_ptr")
    params += ["nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
    ]
    if spec.matrix_fourstep_line_tile:
        return _emit_matrix_line_tile(spec, cfg, name, params)
    if stage == "short_axis":
        axis, rows, tile = spec.output_axis, cfg.block_size, cfg.tile_size
        lines += [
            "    plane = tl.program_id(1).to(tl.int64)",
            f"    row = tl.arange(0, {rows})",
            f"    word = tl.program_id(0) * {2 * tile} + tl.arange(0, {2 * tile})",
            f"    src = (plane * {rows} + row[:, None]) * {compact_pitch} + word[None, :]",
            f"    raw = tl.load(in_ptr + src, word[None, :] < {2 * width}, 0.0)",
            f"    real, imag = tl.split(tl.reshape(raw, ({rows * tile}, 2)))",
        ]
        _emit_dif_register_stages(lines, replace(spec, length=rows), cfg, autosort=True,
                                  trailing=tile, slices=True, expanded_roots=True)
        lines += [
            f"    value = tl.reshape(tl.join(real, imag), ({rows}, {2 * tile}))",
            f"    dst = 2 * (plane * {axis.plane_pitch} + row[:, None] * {axis.row_pitch}) + word[None, :]",
            f"    tl.store(out_ptr + dst, value, word[None, :] < {2 * width})",
        ]
        return name, "\n".join(lines) + "\n", params, ()

    if stage == "finish" and spec.matrix_fourstep_batch_group > 1:
        return _emit_matrix_half_finish(spec, cfg, name, params)
    if spec.matrix_fourstep_direct_half_mix:
        return _emit_matrix_fourstep_direct_half_mix(spec, cfg, name + "_direct_aligned_half", params)
    if stage == "pack":
        t = cfg.tile_size
        axis = spec.input_axis
        if axis and axis.transposed:
            rows = cfg.block_size
            group = spec.matrix_fourstep_pack_group
            lines += [
                "    tile = tl.program_id(2).to(tl.int64)",
                f"    outer = tile // {axis.lines // group}",
                f"    input_row = tile % {axis.lines // group} * {group}",
                f"    r = tl.program_id(0) * {rows} + tl.arange(0, {rows})",
                f"    c0 = tl.program_id(1) * {t}",
                f"    word = tl.arange(0, {t * group * 2})",
                f"    c = c0 + word // {2 * group}",
                f"    src = 2 * (outer * {axis.plane_pitch} + (r[:, None] * {b} + c[None, :])"
                f" * {axis.row_pitch} + input_row) + word[None, :] % {2 * group}",
                f"    live = (r[:, None] < {a}) & (c[None, :] < {b})",
                "    raw = tl.load(in_ptr + src, live, 0.0)",
                f"    real, imag = tl.split(tl.reshape(raw, ({rows}, {t}, {group}, 2)))",
                f"    line = tile * {group} + tl.arange(0, {group})",
                f"    j = c0 + tl.arange(0, {t})",
                f"    dst = (line[:, None, None] * {b} + j[None, :, None]) * {first_k} + r[None, None, :]",
                f"    valid = (j[None, :, None] < {b}) & (r[None, None, :] < {pa})",
                "    tl.store(out_ptr + dst, tl.permute(real, (2, 1, 0)), valid)",
                f"    tl.store(out_ptr + dst + {pa}, tl.permute(imag, (2, 1, 0)), valid)",
            ]
            x = (pa + rows - 1) // rows
            y = (mix_rows + t - 1) // t
            return name, edge_source(x, y, f"nbatch // {group}"), params, ()
        base = axis.base("batch") if axis else "batch * in_dist"
        lines += [
            "    batch = tl.program_id(2).to(tl.int64)",
            f"    r = tl.program_id(0) * {t} + tl.arange(0, {t})",
            f"    c = tl.program_id(1) * {t} + tl.arange(0, {t})",
            f"    base = {base}",
            f"    dst = (batch * {mix_rows} + c[:, None]) * {first_k} + r[None, :]",
            f"    valid = (c[:, None] < {mix_rows}) & (r[None, :] < {pa})",
        ]
        if real_in:
            lines += [
                f"    src = r[:, None] * {b} + c[None, :]",
                f"    value = tl.load(in_ptr + base + src, (r[:, None] < {a}) & (c[None, :] < {b}), 0.0)",
                "    tl.store(out_ptr + dst, tl.trans(value), valid)",
            ]
        elif real_out and spec.matrix_fourstep_split_hermitian_input:
            half = spec.length // 2 + 1
            lines += [
                f"    src = r[:, None] * {b} + c[None, :]",
                f"    word = tl.arange(0, {2 * t})",
                f"    first = r[:, None] * {b} + tl.program_id(1) * {t}",
                f"    reverse_start = {spec.length} - first - {t - 1}",
                f"    high = first >= {half}",
                f"    crossing = (first < {half}) & (first + {t - 1} >= {half})",
                "    read_start = tl.where(high, reverse_start, first)",
                "    sample = read_start + word[None, :] // 2",
                f"    words = tl.load(in_ptr + 2 * (base + read_start) + word[None, :],"
                f" (r[:, None] < {a}) & (sample >= 0) & (sample < {half}), 0.0)",
                f"    tail = reverse_start + word[None, :] // 2",
                f"    tail_words = tl.load(in_ptr + 2 * (base + reverse_start) + word[None, :],"
                f" crossing & (r[:, None] < {a}) & (tail > 0) & (tail < {half}), 0.0)",
                f"    real, imag = tl.split(tl.reshape(words, ({t}, {t}, 2)))",
                f"    tail_r, tail_i = tl.split(tl.reshape(tail_words, ({t}, {t}, 2)))",
                f"    reverse = tl.broadcast_to(({t - 1} - tl.arange(0, {t}))[None, :], ({t}, {t}))",
                "    mirror_r = tl.gather(tl.where(crossing, tail_r, real), reverse, 1)",
                "    mirror_i = tl.gather(tl.where(crossing, tail_i, imag), reverse, 1)",
                f"    real = tl.where(src >= {half}, mirror_r, real)",
                f"    imag = tl.where(src == 0, 0.0, tl.where(src >= {half}, -mirror_i, imag))",
                "    tl.store(out_ptr + dst, tl.trans(real), valid)",
                f"    tl.store(out_ptr + dst + {pa}, tl.trans(imag), valid)",
            ]
        elif real_out:
            half = spec.length // 2 + 1
            endpoint = "(src == 0)" + (f" | (src == {spec.length // 2})" if spec.length % 2 == 0 else "")
            lines += [
                f"    src = r[:, None] * {b} + c[None, :]",
                f"    reflect = src >= {half}",
                f"    word = tl.arange(0, {2 * t})",
                f"    first = r[:, None] * {b} + tl.program_id(1) * {t}",
                f"    direct = first + word[None, :] // 2",
                f"    mirror = {spec.length} - first - {t - 1} + word[None, :] // 2",
                f"    low = tl.load(in_ptr + 2 * (base + first) + word[None, :],"
                f" (r[:, None] < {a}) & (direct < {half}), 0.0)",
                f"    high = tl.load(in_ptr + 2 * (base + {spec.length} - first - {t - 1}) + word[None, :],"
                f" (r[:, None] < {a}) & (mirror > 0) & (mirror < {half}), 0.0)",
            ]
            lines += [
                f"    low_r, low_i = tl.split(tl.reshape(low, ({t}, {t}, 2)))",
                f"    high_r, high_i = tl.split(tl.reshape(high, ({t}, {t}, 2)))",
                f"    reverse = tl.broadcast_to(({t - 1} - tl.arange(0, {t}))[None, :], ({t}, {t}))",
                "    real = tl.where(reflect, tl.gather(high_r, reverse, 1), low_r)",
                f"    imag = tl.where({endpoint}, 0.0, tl.where(reflect, -tl.gather(high_i, reverse, 1), low_i))",
                "    tl.store(out_ptr + dst, tl.trans(real), valid)",
                f"    tl.store(out_ptr + dst + {pa}, tl.trans(imag), valid)",
            ]
        else:
            lines += [
                f"    word = 2 * tl.program_id(1) * {t} + tl.arange(0, {2 * t})",
                f"    off = 2 * (base + r[:, None] * {b}) + word[None, :]",
                f"    raw = tl.load(in_ptr + off, (r[:, None] < {a}) & (word[None, :] < {2 * b}), 0.0)",
                f"    real, imag = tl.split(tl.reshape(raw, ({t}, {t}, 2)))",
                "    tl.store(out_ptr + dst, tl.trans(real), valid)",
                f"    tl.store(out_ptr + dst + {pa}, tl.trans(imag), valid)",
            ]
        return name, edge_source((pa + t - 1) // t, (mix_rows + t - 1) // t, "nbatch"), params, ()

    if stage == "rotate":
        axis = spec.output_axis
        rows, tile = cfg.block_size, cfg.tile_size
        sector = VECTOR_DIF_SECTOR_WORDS // components
        pitch = axis.row_pitch
        # With an odd pitch, rebase the first tile to the output sector.
        # The launcher submits one plane at a time for this layout.
        lead = f"(out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // {4 * components}"
        shift = f"({lead} * {pow(pitch, -1, sector)}) % {sector}" if pitch % 2 else "0"
        lines += [
            "    plane = tl.program_id(2).to(tl.int64)",
            f"    row = tl.program_id(0) * {rows} + tl.arange(0, {rows})",
            f"    shift = {shift}",
            f"    word = (tl.program_id(1) * {tile} - shift) * {components} + tl.arange(0, {tile * components})",
            f"    k = word // {components}",
            f"    src = (plane * {axis.lines} + row[:, None]) * {compact_pitch} + word[None, :]",
            f"    live = (row[:, None] < {axis.lines}) & (word[None, :] >= 0) & (k[None, :] < {width})",
            "    raw = tl.load(in_ptr + src, live, 0.0)",
            f"    value = tl.reshape(tl.permute(tl.reshape(raw, ({rows}, {tile}, {components})), (1, 0, 2)),"
            f" ({tile}, {rows * components}))",
            f"    freq = tl.program_id(1) * {tile} - shift + tl.arange(0, {tile})",
            f"    outword = tl.program_id(0) * {rows * components} + tl.arange(0, {rows * components})",
            f"    dst = {components} * (plane * {axis.plane_pitch} + freq[:, None] * {pitch}) + outword[None, :]",
            f"    valid = (freq[:, None] >= 0) & (freq[:, None] < {width}) & (outword[None, :] < {axis.lines * components})",
            "    tl.store(out_ptr + dst, value, valid)",
        ]
        x = (axis.lines + rows - 1) // rows
        y = (width + (VECTOR_DIF_SECTOR_WORDS // 2) - 1 + tile - 1) // tile
        return name, edge_source(x, y, f"nbatch // {axis.lines}"), params, ()

    if stage == "write":
        if spec.input_axis:
            compact_pitch = spec.input_axis.row_pitch * components
        axis = spec.output_axis
        pitch = axis.row_pitch if axis else width
        block = cfg.block_size
        if spec.input_axis and pitch == width and not (axis and axis.transposed):
            # A block owns whole output sectors. Avoid a division and a
            # scattered load per lane by splitting at one scalar row edge.
            span = components * width
            gap = compact_pitch - span
            lines += [
                "    lead = (out_ptr.to(tl.uint64) % 32).to(tl.int32) // 4",
                f"    start = tl.program_id(0).to(tl.int64) * {block} - lead",
                f"    word = start + tl.arange(0, {block})",
                f"    next_row = (start + {span}) // {span}",
                f"    left = word < next_row * {span}",
                f"    valid = (word >= 0) & (word < nbatch.to(tl.int64) * {span})",
                f"    src = word + next_row * {gap}",
                f"    first = tl.load(in_ptr + (src - {gap}), valid & left, 0.0)",
                "    second = tl.load(in_ptr + src, valid & (left == 0), 0.0)",
                "    tl.store(out_ptr + word, first + second, valid)",
            ]
            return name, "\n".join(lines) + "\n", params, ()
        lines += [
            "    lead = (out_ptr.to(tl.uint64) % 32).to(tl.int32) // 4",
            f"    word = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block}) - lead",
            f"    index = word // {components}",
        ]
        if axis and axis.transposed:
            lines += [
                f"    outer = index // {axis.plane_pitch}",
                f"    row = index % {pitch}",
                f"    k = (index % {axis.plane_pitch}) // {pitch}",
                f"    batch = outer * {axis.lines} + row",
                f"    valid = (word >= 0) & (batch < nbatch) & (row < {axis.lines}) & (k < {width})",
            ]
        else:
            lines += [
                f"    batch, k = index // {pitch}, index % {pitch}",
                f"    valid = (word >= 0) & (batch < nbatch) & (k < {width})",
            ]
        lines += [
            f"    addr = batch * {compact_pitch} + k * {components} + word % {components}",
            "    val = tl.load(in_ptr + addr, valid, 0.0)",
            "    tl.store(out_ptr + word, val, valid)",
        ]
        extent = (f"(nbatch.to(tl.int64) // {axis.lines}) * {axis.plane_pitch * components}"
                  if axis and axis.transposed else f"nbatch.to(tl.int64) * {pitch * components}")
        lead = "(out_ptr.to(tl.uint64) % 32).to(tl.int32) // 4"
        return name, edge_source(f"{extent} + {lead}", 1, None), params, ()

    mixing = stage == "mix"
    m, t = cfg.block_size, cfg.tile_size
    reduction, stride = (first_k, 2 * pa) if mixing else (2 * padded_mix_rows, components * pb)
    source_rows = mix_rows if mixing else a
    lines += [
        "    batch = tl.program_id(2).to(tl.int64)",
        f"    row = tl.program_id(1) * {m} + tl.arange(0, {m})",
        f"    col = tl.program_id(0) * {t} + tl.arange(0, {t})",
    ]
    step = reduction if spec.matrix_fourstep_wide_mix else min(reduction, 256)
    for start in range(0, reduction, step):
        lines += [
            f"    j = {start} + tl.arange(0, {step})",
            f"    lhs = tl.load(in_ptr + (batch * {source_rows} + row[:, None]) * {reduction} + j[None, :],"
            f" row[:, None] < {source_rows}, 0.0)",
            f"    rhs = tl.load(roots_ptr + j[:, None] * {stride} + col[None, :], col[None, :] < {stride}, 0.0)",
        ]
        if spec.matrix_fourstep_plane_accumulator:
            acc = ", acc=result" if start else ""
            lines.append(f'    result = tl.dot(lhs, rhs{acc}, input_precision="ieee")')
            continue
        lines.append('    partial = tl.dot(lhs, rhs, input_precision="ieee")')
        if start == 0:
            lines.append("    result = partial")
            if step < reduction:
                lines.append(f"    error = tl.zeros(({m}, {t}), tl.float32)")
        else:
            lines += [
                "    rounded = result + partial",
                "    rounded_part = rounded - result",
                "    error += (result - (rounded - rounded_part)) + (partial - rounded_part)",
                "    result = rounded",
            ]
    if step < reduction and not spec.matrix_fourstep_plane_accumulator:
        lines.append("    result += error")
    if mixing:
        lines += [
            f"    real, imag = tl.split(tl.reshape(result, ({m}, {t // 2}, 2)))",
            f"    k = tl.program_id(0) * {t // 2} + tl.arange(0, {t // 2})",
        ]
        if spec.matrix_fourstep_tiled_mix:
            phase_pitch = vector_dif_align(a) if spec.matrix_fourstep_plane_accumulator else a
            lines += [
                f"    phase = {reduction * stride} + row[:, None] * {phase_pitch} + k[None, :]",
                f"    live = (row[:, None] < {mix_rows}) & (k[None, :] < {a})",
                "    wr = tl.load(roots_ptr + phase, live, 0.0)",
                f"    wi = tl.load(roots_ptr + phase + {phase_pitch * mix_rows}, live, 0.0)",
            ]
        else:
            lines += [
                f"    phase = {reduction * stride} + (row[:, None] * {a} + k[None, :]) * 2",
                f"    live = (row[:, None] < {mix_rows}) & (k[None, :] < {a})",
                "    wr, wi = tl.split(tl.load(roots_ptr + phase[:, :, None] + tl.arange(0, 2), live[:, :, None], 0.0))",
            ]
        lines += [
            "    real, imag = _cmul(real, imag, wr, wi)",
            f"    dst = (batch * {a} + k[:, None]) * {2 * padded_mix_rows} + row[None, :]",
            f"    valid = (k[:, None] < {a}) & (row[None, :] < {padded_mix_rows})",
            "    tl.store(out_ptr + dst, tl.trans(real), valid)",
            f"    tl.store(out_ptr + dst + {padded_mix_rows}, tl.trans(imag), valid)",
        ]
    else:
        f = t // components
        lines += [
            f"    value = tl.reshape(tl.permute(tl.reshape(result, ({m}, {f}, {components})), (1, 0, 2)),"
            f" ({f}, {m * components}))" if components == 2 else "    value = tl.trans(result)",
            f"    freq = tl.program_id(0) * {f} + tl.arange(0, {f})",
            f"    word = tl.program_id(1) * {m * components} + tl.arange(0, {m * components})",
        ]
        if spec.output_axis:
            mask = f"live & (offset < {width * components})" if real_in else "live"
            lines += [
                f"    base = {spec.output_axis.base('batch')}",
                f"    offset = freq[:, None] * {a * components} + word[None, :]",
                f"    live = (freq[:, None] < {b}) & (word[None, :] < {a * components})",
                f"    tl.store(out_ptr + base * {components} + offset, value, {mask})",
            ]
        else:
            lines += [
                f"    offset = freq[:, None] * {a * components} + word[None, :]",
                f"    live = (freq[:, None] < {b}) & (word[None, :] < {a * components})",
                f"    tl.store(out_ptr + batch * {compact_pitch} + offset, value, live"
                + (f" & (offset < {width * components}))" if real_in else ")"),
            ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_direct_dft(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Universal self-contained Direct DFT (works for any small/prime N)."""
    n = spec.length
    if spec.frequency_tile:
        if spec.real_boundary != "none":
            return _emit_real_frequency_dft(spec)
        width = next_power_of_two(n)
        tile = spec.frequency_tile
        blocks = (n + tile - 1) // tile
        name = f"v2_frequency_dft_{spec.direction}_n{n}_t{tile}"
        params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
        body = f"""@triton.jit
def {name}({', '.join(params)}):
    if nbatch == 0:
        return
    pid = tl.program_id(0)
    row = (pid // {blocks}).to(tl.int64)
    tile = pid % {blocks}
    word = tl.arange(0, {2 * width})
    raw = tl.load(in_ptr + 2 * row * in_dist + word, word < {2 * n}, 0.0)
    xr, xi = tl.split(tl.reshape(raw, ({width}, 2)))
    k = tile * {tile} + tl.arange(0, {tile})[:, None]
    j = tl.arange(0, {width})[None, :]
    offset = k * {width} + j
    wr = tl.load(roots_ptr + offset, k < {n}, 0.0)
    wi = tl.load(roots_ptr + {n * width} + offset, k < {n}, 0.0)
    yr = tl.sum(xr[None, :] * wr - xi[None, :] * wi, 1)
    yi = tl.sum(xr[None, :] * wi + xi[None, :] * wr, 1)
    word = tile * {2 * tile} + tl.arange(0, {2 * tile})
    value = tl.reshape(tl.join(yr, yi), ({2 * tile},))
    tl.store(out_ptr + 2 * row * out_dist + word, value, word < {2 * n})
"""
        return name, body, params, ()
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


def _emit_table_rotation(spec, rows, cols, tile):
    src_pitch = spec.input_axis.row_pitch if spec.input_axis else cols
    dst_pitch = spec.output_axis.row_pitch if spec.output_axis else rows
    row_tiles = (rows + tile - 1) // tile
    col_tiles = (cols + tile - 1) // tile
    words = 2 * tile * tile
    span = max((rows + tile) * (src_pitch + tile), (cols + tile) * (dst_pitch + tile))
    index_type = "int32" if 2 * span < 2**31 else "int64"
    name = f"v2_table_rotation_{rows}x{cols}_t{tile}"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    adjust = ""
    if cols < tile and src_pitch == cols:
        # The tile spans whole short rows. Compact the gather indices once
        # and read one contiguous range per iteration, including the tail.
        adjust = f"    index = index - (index // {2 * tile}) * {2 * (tile - cols)}\n"
        load = f"""        lane = tl.arange(0, {words})
        offset = tile_row * {2 * tile * cols} + lane
        values = tl.load(in_ptr + 2 * batch * in_dist + offset,
                         (batch < nbatch) & (lane < {2 * tile * cols}) & (offset < {2 * rows * cols}), 0.)"""
    else:
        load = f"""        src_row = tile_row * {tile} + row
        src_word = tile_col * {2 * tile} + word
        values = tl.load(in_ptr + 2 * batch * in_dist + src_row * {2 * src_pitch} + src_word,
                         (batch < nbatch) & (src_row < {rows}) & (src_word < {2 * cols}), 0.)"""
    body = f"""@triton.jit
def {name}({', '.join(params)}):
    if nbatch == 0:
        return
    batch = tl.program_id(1).to(tl.int64)
    tile_id = tl.program_id(0).to(tl.{index_type})
    index = tl.load(roots_ptr + tl.arange(0, {words})).to(tl.int32, bitcast=True)
{adjust}    row = tl.arange(0, {tile})[:, None]
    word = tl.arange(0, {2 * tile})[None, :]
    while tile_id < {row_tiles * col_tiles}:
        tile_row = tile_id // {col_tiles}
        tile_col = tile_id % {col_tiles}
{load}
        rotated = tl.reshape(tl.gather(tl.reshape(values, ({words},)), index, 0), ({tile}, {2 * tile}))
        dst_row = tile_col * {tile} + row
        dst_word = tile_row * {2 * tile} + word
        tl.store(out_ptr + 2 * batch * out_dist + dst_row * {2 * dst_pitch} + dst_word, rotated,
                 (batch < nbatch) & (dst_row < {cols}) & (dst_word < {2 * rows}))
        tile_id += tl.num_programs(0)
"""
    return name, body, params, ()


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
        if spec.vector_table_rotation:
            return _emit_table_rotation(spec, rows, cols, cfg.tile_size)
        return _emit_cyclic_transpose(spec, cfg, rows, cols, vector=cfg.io_mode == "vector_interleaved")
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
    if spec.vector_wide_rotation:
        height = cfg.block_size
        row_tiles = (rows + height - 1) // height
        params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
        name = f"v2_transpose3d_{spec.perm}_{rows}x{cols}_tile{height}x{tile}_vector_split"
        load = f"values = tl.load(in_ptr + src + tl.arange(0, {2 * tile})[None, :])"
        store = f"tl.store(out_ptr + dst + tl.arange(0, {2 * height})[None, :], rotated)"
        if rows % height or cols % tile:
            load = f"""in_words = tl.arange(0, {2 * tile})[None, :]
    incoming = (row[:, None] < {rows}) & (2 * col0 + in_words < {2 * cols})
    values = tl.load(in_ptr + src + in_words, incoming, 0.0)"""
            store = f"""out_words = tl.arange(0, {2 * height})[None, :]
    outgoing = (col[:, None] < {cols}) & (2 * row0 + out_words < {2 * rows})
    tl.store(out_ptr + dst + out_words, rotated, outgoing)"""
        body = f"""@triton.jit
def {name}({', '.join(params)}):
    batch = tl.program_id(1).to(tl.int64)
    if batch >= nbatch:
        return
    block = tl.program_id(0).to(tl.int64)
    row0 = (block % {row_tiles}) * {height}
    col0 = (block // {row_tiles}) * {tile}
    row = row0 + tl.arange(0, {height})
    col = col0 + tl.arange(0, {tile})
    src = 2 * (batch * in_dist + row[:, None] * {cols} + col0)
    {load}
    real, imag = tl.split(tl.reshape(values, ({height}, {tile}, 2)))
    rotated = tl.reshape(tl.join(tl.trans(real), tl.trans(imag)), ({tile}, {2 * height}))
    dst = 2 * (batch * out_dist + col[:, None] * {rows} + row0)
    {store}
"""
        return name, body, params, ()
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
        full_tiles = rows % tile == 0 and cols % tile == 0
        name += "_vector" + ("_full" if full_tiles else "")
        if spec.vector_split_rotation:
            name += "_split"
        lines[1] = f"def {name}({', '.join(params)}):"
        lines.extend([
            f"    lanes = tl.arange(0, {2 * tile})[None, :]",
            f"    src_lane = ({col_tile}) * {2 * tile} + lanes",
            f"    dst_lane = ({row_tile}) * {2 * tile} + lanes",
            f"    src = 2 * (batch * in_dist + row[:, None] * {cols}) + src_lane",
            f"    dst = 2 * (batch * out_dist + col[:, None] * {rows}) + dst_lane",
        ])
        if full_tiles:
            lines.extend([
                "    if batch >= nbatch:",
                "        return",
                "    values = tl.load(in_ptr + src)",
            ])
        else:
            lines.extend([
                f"    src_mask = (batch < nbatch) & (row[:, None] < {rows}) & (src_lane < {2 * cols})",
                "    values = tl.load(in_ptr + src, mask=src_mask, other=0.0)",
            ])
        lines.append(f"    pairs = tl.reshape(values, ({tile}, {tile}, 2))")
        if spec.vector_split_rotation:
            lines.extend([
                "    re, im = tl.split(pairs)",
                f"    exchanged = tl.reshape(tl.join(tl.trans(re), tl.trans(im)), ({tile}, {2 * tile}))",
            ])
        else:
            lines.append(f"    exchanged = tl.reshape(tl.permute(pairs, (1, 0, 2)), ({tile}, {2 * tile}))")
        if full_tiles:
            lines.append("    tl.store(out_ptr + dst, exchanged)")
        else:
            lines.extend([
                f"    dst_mask = (batch < nbatch) & (col[:, None] < {cols}) & (dst_lane < {2 * rows})",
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


def _convolution_pair_io(lines, cfg, ptr, distance, extent, real, imag, *, store=False, axis=None):
    if cfg.io_mode != "vector_interleaved":
        return False
    width = cfg.block_size
    lines.extend([
        f"    _lane = tl.arange(0, {2 * width})",
        f"    _sample = tl.program_id(0).to(tl.int64) * {2 * width} + _lane",
        f"    _pair_mask = (batch < nbatch) & (_sample < {2 * extent})",
    ])
    if axis is not None:
        base = f"2 * ({axis.base('batch')})"
    else:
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
    real = spec.prime_io == "real_forward"
    inverse_real = spec.prime_io == "real_inverse"
    params = ["in_ptr", "out_ptr"]
    if spec.bluestein_chirp_table:
        params.append("roots_ptr")
    params.extend(["nbatch", "in_dist", "out_dist"])
    name = f"v2_bluestein_prepare_{spec.direction}_n{n}_m{m}_b{block}_{spec.dtype_suffix}"

    if real or inverse_real:
        name += "_real"
    if spec.bluestein_chirp_table:
        name += "_chirp_table"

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
    if real:
        lines += [
            "    xr = tl.load(in_ptr + src_idx, in_mask, 0.0)",
            f"    xi = tl.zeros(({block},), {spec.real_dtype_str})",
        ]
    elif inverse_real:
        _emit_hermitian_pair(lines, n, block, "batch * in_dist",
                             f"tl.program_id(0) * {block}", "xr", "xi", mask="batch < nbatch")
    elif not _convolution_pair_io(lines, cfg, "in_ptr", "in_dist", n, "xr", "xi", axis=spec.input_axis):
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
    if not (spec.bluestein_chirp_table and _convolution_pair_io(
        lines, cfg, "roots_ptr", None, n, "_wr", "_wi"
    )):
        if spec.bluestein_chirp_table:
            lines.extend(emit_complex_load(
                "    ", io_mode="interleaved_pair", dtype=spec.dtype, ptr_expr="roots_ptr",
                idx_expr="k", mask_expr="in_mask", r_var="_wr", i_var="_wi", pair_var="_chirp",
            ))
        else:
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


def _emit_flat_complex_chirp(spec, cfg, name, params, inv_m):
    n, block = spec.length, cfg.block_size
    outer = spec.bluestein_cyclic_finish_outer
    if outer:
        width = spec.output_axis.lines // outer
        name += f"_cyclic{outer}x{width}"

        def map_source(index, tag):
            return [
                f"        {tag}_bin = {index} // {width} % {n}",
                f"        {tag}_volume = {index} // {outer * n * width}",
                f"        {tag}_row = ({tag}_volume * {width} + {index} % {width}) * {outer}"
                f" + {index} // {n * width} % {outer}",
                f"        {tag}_addr = 2 * ({tag}_row.to(tl.int64) * in_dist + {tag}_bin)",
            ]

        lines = [
            "@triton.jit", f"def {name}({', '.join(params)}):",
            f"    lead = (out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // 4",
            f"    word = tl.program_id(0) * {2 * block} + tl.arange(0, {2 * block}) - lead",
            f"    word_valid = (word >= 0) & (word < nbatch * {2 * n})",
            "    if lead % 2 == 0:",
            f"        pair_index = tl.program_id(0) * {block} + tl.arange(0, {block}) - lead // 2",
            f"        valid = (pair_index >= 0) & (pair_index < nbatch * {n})",
        ]
        lines.extend(map_source("pair_index", "pair"))
        lines += [
            "        part = tl.arange(0, 2)[None, :]",
            "        pr, pi = tl.split(tl.load(in_ptr + pair_addr[:, None] + part, valid[:, None], 0.0))",
            "        pwr, pwi = tl.split(tl.load(roots_ptr + 2 * pair_bin[:, None] + part, valid[:, None], 0.0))",
            "        pr, pi = _cmul(pr, pi, pwr, pwi)",
            f"        values = tl.reshape(tl.join(pr, pi), ({2 * block},))",
            "    else:",
            "        word_index = word // 2",
        ]
        lines.extend(map_source("word_index", "scalar"))
        lines += [
            "        r = tl.load(in_ptr + scalar_addr, word_valid, 0.0)",
            "        i = tl.load(in_ptr + scalar_addr + 1, word_valid, 0.0)",
            "        wr = tl.load(roots_ptr + 2 * scalar_bin, word_valid, 0.0)",
            "        wi = tl.load(roots_ptr + 2 * scalar_bin + 1, word_valid, 0.0)",
            "        r, i = _cmul(r, i, wr, wi)",
            "        values = tl.where(word % 2 == 0, r, i)",
            f"    tl.store(out_ptr + word, values * {inv_m}, word_valid)",
        ]
        return name, "\n".join(lines) + "\n", params, ()
    name += "_flat"
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    lead = (out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // 4",
        f"    start = tl.program_id(0).to(tl.int64) * {2 * block} - lead",
        f"    lane = tl.arange(0, {2 * block})",
        "    word = start + lane",
        f"    valid = (word >= 0) & (word < nbatch.to(tl.int64) * {2 * n})",
        "    if lead % 2 == 0:",
        "        sample = start // 2",
        f"        row, k = sample // {n}, (sample % {n}).to(tl.int32)",
        f"        if (start >= 0) & (row < nbatch) & (k + {block} <= {n}):",
        "            raw = tl.load(in_ptr + 2 * (row * in_dist + k) + lane)",
        "            phase = tl.load(roots_ptr + 2 * k + lane)",
        f"            r, i = tl.split(tl.reshape(raw, ({block}, 2)))",
        f"            wr, wi = tl.split(tl.reshape(phase, ({block}, 2)))",
        "        else:",
        f"            pair = sample + tl.arange(0, {block})",
        f"            mask = (pair >= 0) & (pair < nbatch.to(tl.int64) * {n})",
        f"            rows, bins = pair // {n}, (pair % {n}).to(tl.int32)",
        "            component = tl.arange(0, 2)[None, :]",
        "            r, i = tl.split(tl.load(in_ptr + (2 * (rows * in_dist + bins))[:, None]"
        " + component, mask[:, None], 0.0))",
        "            wr, wi = tl.split(tl.load(roots_ptr + (2 * bins)[:, None] + component, mask[:, None], 0.0))",
        "        r, i = _cmul(r, i, wr, wi)",
        f"        values = tl.reshape(tl.join(r * {inv_m}, i * {inv_m}), ({2 * block},))",
        "    else:",
        "        index = word // 2",
        f"        word_row, word_bin = index // {n}, (index % {n}).to(tl.int32)",
        "        src = 2 * (word_row * in_dist + word_bin)",
        "        xr = tl.load(in_ptr + src, valid, 0.0)",
        "        xi = tl.load(in_ptr + src + 1, valid, 0.0)",
        "        cr = tl.load(roots_ptr + 2 * word_bin, valid, 0.0)",
        "        ci = tl.load(roots_ptr + 2 * word_bin + 1, valid, 0.0)",
        "        yr, yi = _cmul(xr, xi, cr, ci)",
        f"        values = tl.where(word % 2 == 0, yr, yi) * {inv_m}",
        "    tl.store(out_ptr + word, values, valid)",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_transposed_chirp(spec, cfg, name, params, inv_m):
    n, block, pack = spec.length, cfg.block_size, cfg.batch_pack
    stride = spec.output_axis.row_pitch
    base = spec.output_axis.base("first")
    name += f"_tile{block}x{pack}"
    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    first = tl.program_id(1).to(tl.int64) * {pack}",
        f"    row = first + tl.arange(0, {pack})[:, None]",
        f"    sample = tl.program_id(0) * {block}",
        f"    lane = 2 * sample + tl.arange(0, {2 * block})[None, :]",
        f"    raw = tl.load(in_ptr + 2 * row * in_dist + lane, (row < nbatch) & (lane < {2 * n}), 0.0)",
        f"    phase = tl.load(roots_ptr + lane, lane < {2 * n}, 0.0)",
        f"    real, imag = tl.split(tl.reshape(raw, ({pack}, {block}, 2)))",
        f"    wr, wi = tl.split(tl.reshape(phase, (1, {block}, 2)))",
        "    real, imag = _cmul(real, imag, wr, wi)",
        f"    values = tl.reshape(tl.permute(tl.join(real * {inv_m}, imag * {inv_m}),"
        f" (1, 0, 2)), ({block}, {2 * pack}))",
        f"    k = sample + tl.arange(0, {block})[:, None]",
        f"    col = tl.arange(0, {2 * pack})[None, :]",
        f"    dst = 2 * (({base}) + k * {stride}) + col",
        f"    tl.store(out_ptr + dst, values, (k < {n}) & (first + col // 2 < nbatch))",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_bluestein_finish(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Truncate M->N, scale by 1/M, and multiply by chirp W_{2N}^{sign * k^2}."""
    n = spec.length
    m = spec.conv_length
    block = cfg.block_size
    sign = _sign(spec.direction)
    step = _fmt_float(sign * math.pi / n)
    inv_m = _fmt_float(1.0 / m)
    real = spec.prime_io == "real_forward"
    inverse_real = spec.prime_io == "real_inverse"
    width = n // 2 + 1 if real else n
    params = ["in_ptr", "out_ptr"]
    if spec.bluestein_chirp_table:
        params.append("roots_ptr")
    params.extend(["nbatch", "in_dist", "out_dist"])
    name = f"v2_bluestein_finish_{spec.direction}_n{n}_m{m}_b{block}_{spec.dtype_suffix}"

    if real or inverse_real:
        name += "_real"
    if spec.bluestein_chirp_table:
        name += "_chirp_table"
    if spec.bluestein_flat_finish_i32:
        name += "_i32_pair"
    if spec.bluestein_flat_complex_finish:
        return _emit_flat_complex_chirp(spec, cfg, name, params, inv_m)
    if cfg.io_mode == "vector_interleaved" and cfg.batch_pack > 1 and spec.output_axis and spec.output_axis.transposed:
        return _emit_transposed_chirp(spec, cfg, name, params, inv_m)

    lines = [
        "@triton.jit",
        f"def {name}({', '.join(params)}):",
        f"    k = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    mask = (batch < nbatch) & (k < {width})",
        "    src_idx = batch * in_dist + k",
        f"    dst_idx = {_axis_address(spec.output_axis, 'k', 'out_dist')}",
    ]
    if inverse_real:
        # Store consecutive scalar sectors across the full batch, including
        # the tile that straddles an odd-length row boundary.
        narrow = spec.bluestein_flat_finish_i32
        program = "tl.program_id(0)" if narrow else "tl.program_id(0).to(tl.int64)"
        batch_count = "nbatch" if narrow else "nbatch.to(tl.int64)"
        batch_index = "batch.to(tl.int64)" if narrow else "batch"
        lines[2:] = [
            f"    lead = (out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // 4",
            f"    offset = {program} * {block} + tl.arange(0, {block}) - lead",
            f"    mask = (offset >= 0) & (offset < {batch_count} * {n})",
            f"    batch, k = offset // {n}, offset % {n}",
            f"    src_idx = {batch_index} * in_dist + k",
            "    dst_idx = offset",
        ]
        tiles_per_row = (n + block - 1) // block
        if (narrow and spec.bluestein_chirp_table and cfg.io_mode == "vector_interleaved"
                and tiles_per_row >= max(1, caps.multiprocessor_count // 2)):
            # When most tiles are interior, compute the row address once
            # and read a contiguous window. Keep paired gathers at seams.
            lines[3:3] = [
                f"    start = tl.program_id(0) * {block} - lead",
                f"    local_row, local_k = start // {n}, start % {n}",
                f"    if (start >= 0) & (local_row < nbatch) & (local_k + {block} <= {n}):",
                f"        word = 2 * local_k + tl.arange(0, {2 * block})",
                "        samples = tl.load(in_ptr + 2 * local_row.to(tl.int64) * in_dist + word)",
                "        phases = tl.load(roots_ptr + word)",
                f"        ar, ai = tl.split(tl.reshape(samples, ({block}, 2)))",
                f"        wr, wi = tl.split(tl.reshape(phases, ({block}, 2)))",
                f"        real = (ar * wr - ai * wi) * {inv_m}",
                f"        tl.store(out_ptr + start + tl.arange(0, {block}), real)",
                "        return",
            ]
    if inverse_real or not _convolution_pair_io(lines, cfg, "in_ptr", "in_dist", width, "xr", "xi"):
        lines.extend(emit_complex_load(
            "    ",
            io_mode="interleaved_pair" if spec.bluestein_flat_finish_i32 else cfg.io_mode,
            dtype=spec.dtype,
            ptr_expr="in_ptr",
            idx_expr="src_idx",
            mask_expr="mask",
            r_var="xr",
            i_var="xi",
            pair_var="_in_pair",
        ))
    if inverse_real or not (spec.bluestein_chirp_table and _convolution_pair_io(
        lines, cfg, "roots_ptr", None, width, "_wr", "_wi"
    )):
        if spec.bluestein_chirp_table:
            lines.extend(emit_complex_load(
                "    ", io_mode="interleaved_pair", dtype=spec.dtype, ptr_expr="roots_ptr",
                idx_expr="k", mask_expr="mask", r_var="_wr", i_var="_wi", pair_var="_chirp",
            ))
        else:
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
    if real:
        edge = f"(k == 0) | (k == {n // 2})" if n % 2 == 0 else "k == 0"
        lines.append(f"    yi = tl.where({edge}, 0.0, yi)")
    if inverse_real:
        lines.append("    tl.store(out_ptr + dst_idx, yr, mask)")
    elif not _convolution_pair_io(lines, cfg, "out_ptr", "out_dist", width, "yr", "yi",
                                  store=True, axis=spec.output_axis):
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


def _reverse_complex_tile(lines, real, imag, block, name):
    lines.extend([
        f"    {name} = tl.reshape(tl.join({real}, {imag}), ({2 * block},))",
        f"    {name} = tl.gather({name}, 2 * ({block - 1} - lane // 2) + lane % 2, axis=0)",
    ])


def _emit_packed_inverse_windows(spec: TransformSpec, cfg: OptimizationConfig):
    half, block = spec.length // 2, cfg.block_size
    name = f"v2_packed_c2r_preprocess_n{spec.length}_b{block}_windows_f32"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    partial = half % block != 0
    if partial:
        name += "_tail"
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    start = tl.program_id(0) * {block}",
        f"    word = tl.arange(0, {2 * block})",
        f"    k = start + tl.arange(0, {block})",
    ]
    if partial:
        lines += [
            f"    peer = tl.maximum(0, {half} - start - {block} + 1)",
            "    source = in_ptr + 2 * batch * in_dist",
            f"    mask = 2 * start + word < {2 * half}",
            "    a = tl.load(source + 2 * start + word, mask, 0.0)",
            f"    b = tl.load(source + 2 * peer + word, 2 * peer + word < {2 * (half + 1)}, 0.0)",
            "    w = tl.load(roots_ptr + 2 * start + word, mask, 0.0)",
            f"    reverse_idx = tl.minimum(tl.maximum({half} - k - peer, 0), {block - 1})",
            f"    reverse_idx = tl.reshape(tl.join(2 * reverse_idx, 2 * reverse_idx + 1), ({2 * block},))",
            "    b = tl.gather(b, reverse_idx, axis=0)",
        ]
    else:
        lines += [
            f"    peer = {half} - start - {block} + 1",
            "    source = in_ptr + 2 * batch * in_dist",
            "    a = tl.load(source + 2 * start + word)",
            "    b = tl.load(source + 2 * peer + word)",
            "    w = tl.load(roots_ptr + 2 * start + word)",
            f"    b = tl.gather(b, 2 * ({block - 1} - word // 2) + word % 2, axis=0)",
        ]
    lines += [
        f"    ar, ai = tl.split(tl.reshape(a, ({block}, 2)))",
        f"    br, bi = tl.split(tl.reshape(b, ({block}, 2)))",
        f"    wr, wi = tl.split(tl.reshape(w, ({block}, 2)))",
        "    dr, di = _cmul(ar - br, ai + bi, wr, wi)",
        "    zr = ar + br - tl.where(k == 0, 0.0, di)",
        "    zi = ar - br",
        "    zi = tl.where(k == 0, zi, ai - bi + dr)",
        f"    value = tl.reshape(tl.join(zr, zi), ({2 * block},))",
        "    tl.store(out_ptr + 2 * (batch * out_dist + start) + word, value"
        + (", mask)" if partial else ")"),
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_packed_forward_windows(spec: TransformSpec, cfg: OptimizationConfig):
    half, block = spec.length // 2, cfg.block_size
    width = half + 1
    name = f"v2_packed_r2c_postprocess_n{spec.length}_b{block}_windows_f32"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        f"    lead = (out_ptr.to(tl.uint64) % {4 * VECTOR_DIF_SECTOR_WORDS}).to(tl.int32) // 8",
        f"    start = tl.program_id(0).to(tl.int64) * {block} - lead",
        f"    lane = tl.arange(0, {2 * block})",
        "    word = 2 * start + lane",
        "    index = word // 2",
        f"    valid = (index >= 0) & (index < nbatch.to(tl.int64) * {width})",
        f"    batch = start // {width}",
        f"    low = (start % {width}).to(tl.int32)",
        f"    k = (index % {width}).to(tl.int32)",
        f"    if (low > 0) & (low + {block} <= {half}) & (start >= 0) & (batch < nbatch):",
        "        row_ptr = in_ptr + 2 * batch * in_dist",
        "        a = tl.load(row_ptr + 2 * low + lane)",
        f"        b = tl.load(row_ptr + 2 * ({half} - low - {block - 1}) + lane)",
        f"        b = tl.gather(b, 2 * ({block - 1} - lane // 2) + lane % 2, axis=0)",
        "        w = tl.load(roots_ptr + 2 * low + lane)",
        "    else:",
        f"        lane_ptrs = in_ptr + 2 * (index // {width}) * in_dist",
        f"        local = k % {half}",
        "        a = tl.load(lane_ptrs + 2 * local + lane % 2, valid, 0.0)",
        f"        peer = ({half} - local) % {half}",
        "        b = tl.load(lane_ptrs + 2 * peer + lane % 2, valid, 0.0)",
        "        w = tl.load(roots_ptr + 2 * local + lane % 2, valid, 0.0)",
        f"    ar, ai = tl.split(tl.reshape(a, ({block}, 2)))",
        f"    br, bi = tl.split(tl.reshape(b, ({block}, 2)))",
        f"    wr, wi = tl.split(tl.reshape(w, ({block}, 2)))",
        f"    k = ((start + tl.arange(0, {block})) % {width}).to(tl.int32)",
        "    dr, di = _cmul(ar - br, ai + bi, wr, wi)",
        "    xr = 0.5 * (ar + br + di)",
        "    xi = 0.5 * (ai - bi - dr)",
        "    xr = tl.where(k == 0, ar + ai, xr)",
        f"    xr = tl.where(k == {half}, ar - ai, xr)",
        f"    xi = tl.where((k == 0) | (k == {half}), 0.0, xi)",
        f"    value = tl.reshape(tl.join(xr, xi), ({2 * block},))",
        "    tl.store(out_ptr + word, value, valid)",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_interleaved_pair_tail(spec: TransformSpec, cfg: OptimizationConfig):
    """Recombine partial windows without splitting or joining real and imaginary lanes."""
    half, block, pack = spec.length // 2, cfg.block_size, cfg.batch_pack
    inverse = spec.kind == "packed_c2r_preprocess"
    center = half // 2
    extent = math.ceil(center / block) * block
    name = f"v2_{spec.kind}_n{spec.length}_b{block}_interleaved_pairs_g{pack}"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        f"    start = tl.program_id(0) * {2 * block}",
        f"    lane = tl.arange(0, {2 * block})",
        "    pos = start + lane",
        f"    peer = {2 * (half - block + 1)} - start + lane",
        "    c = tl.load(roots_ptr + pos)",
        f"    s = tl.load(roots_ptr + {2 * extent} + pos)",
        f"    begin = tl.program_id(1).to(tl.int64) * {pack}",
        f"    for step in range(tl.minimum({pack}, nbatch - begin)):",
        "        batch = begin + step",
        "        src = in_ptr + 2 * batch * in_dist",
        "        dst = out_ptr + 2 * batch * out_dist",
        "        a = tl.load(src + pos)",
        "        b = tl.load(src + peer)" if inverse else
        f"        b = tl.load(src + peer, peer < {2 * half}, 0.)",
        f"        rev = lane ^ {2 * block - 2}",
        "        conj = tl.where(lane % 2 == 0, 1., -1.)",
        "        b = tl.gather(b, rev, axis=0) * conj",
    ]
    if inverse:
        lines += ["        a = tl.where(pos == 1, 0., a)", "        b = tl.where(pos == 1, 0., b)"]
    # Swapping the lanes of v and applying signed cosine weights gives
    # the cross terms of the phase rotation. Both outputs use that rotation.
    lines += [
        "        u = a + b",
        "        v = a - b",
        "        t = v * s + tl.gather(v, lane ^ 1, axis=0) * c",
        "        lo = u + t",
        "        hi = (u - t) * conj",
    ]
    if not inverse:
        lines += [
            "        scale = tl.where(pos == 0, 1., tl.where(pos == 1, 0., 0.5))",
            "        lo = lo * scale", "        hi = hi * scale",
        ]
    mask = f"peer >= {2 * (center + 1)}"
    if inverse:
        mask = f"({mask}) & (peer < {2 * half})"
    lines += [
        f"        tl.store(dst + pos, lo, pos < {2 * (center + 1)})",
        f"        tl.store(dst + peer, tl.gather(hi, rev, axis=0), {mask})",
    ]
    # Exact windows stop before the self-paired bin. One program owns
    # its two adjacent components, including in a partial batch group.
    if center % block == 0:
        scale = "2.0 * " if inverse else ""
        lines += [
            "        if tl.program_id(0) == 0:",
            "            pair = tl.arange(0, 2)",
            f"            mid = tl.load(src + {half} + pair)",
            f"            tl.store(dst + {half} + pair, {scale}mid * tl.where(pair == 0, 1., -1.))",
        ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_packed_boundary_pairs(spec: TransformSpec, cfg: OptimizationConfig):
    """Use one twiddle and one load of each input to produce both partners."""
    inverse = spec.kind == "packed_c2r_preprocess"
    half, block = spec.length // 2, cfg.block_size
    center = half // 2
    direct_midpoint = center % block == 0
    end = center if direct_midpoint else center + 1
    name = f"v2_{spec.kind}_n{spec.length}_b{block}_row_pairs_f32"
    pack = cfg.batch_pack
    if pack > 1:
        name += f"_g{pack}"
    params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        f"    start = tl.program_id(0) * {block}",
        f"    lane = tl.arange(0, {2 * block})",
        f"    k = start + tl.arange(0, {block})",
        f"    peer = {half} - start - {block} + 1",
        "    w = tl.load(roots_ptr + 2 * start + lane)",
        f"    wr, wi = tl.split(tl.reshape(w, ({block}, 2)))",
    ]
    if pack > 1:
        lines += [
            f"    begin = tl.program_id(1).to(tl.int64) * {pack}",
            f"    for step in range(tl.minimum({pack}, nbatch - begin)):",
            "        batch = begin + step",
        ]
    else:
        lines.append("    batch = tl.program_id(1).to(tl.int64)")
    body = [
        "    src = in_ptr + 2 * batch * in_dist",
        "    dst = out_ptr + 2 * batch * out_dist",
        "    a = tl.load(src + 2 * start + lane)",
        # The compact C2R input includes the Nyquist bin. The packed
        # forward input stops just before it.
        "    b = tl.load(src + 2 * peer + lane)" if inverse else
        f"    b = tl.load(src + 2 * peer + lane, 2 * peer + lane < {2 * half}, 0.0)",
        f"    b = tl.gather(b, 2 * ({block - 1} - lane // 2) + lane % 2, axis=0)",
        f"    ar, ai = tl.split(tl.reshape(a, ({block}, 2)))",
        f"    br, bi = tl.split(tl.reshape(b, ({block}, 2)))",
        "    dr, di = _cmul(ar - br, ai + bi, wr, wi)",
        "    sr, si = ar + br, ai - bi",
    ]
    if inverse:
        # Reconstruct twice the packed input of the half-length IFFT.
        # Only the real parts of DC and Nyquist enter its zero bin.
        body += [
            "    real = tl.where(k == 0, sr, sr - di)",
            "    imag = tl.where(k == 0, ar - br, si + dr)",
            "    real_peer = sr + di",
            "    imag_peer = dr - si",
        ]
    else:
        body += [
            "    real = tl.where(k == 0, ar + ai, 0.5 * (sr + di))",
            "    imag = tl.where(k == 0, 0.0, 0.5 * (si - dr))",
            "    real_peer = tl.where(k == 0, ar - ai, 0.5 * (sr - di))",
            "    imag_peer = tl.where(k == 0, 0.0, -0.5 * (si + dr))",
        ]
    body += [
        f"    value = tl.reshape(tl.join(real, imag), ({2 * block},))",
        f"    tl.store(dst + 2 * start + lane, value, 2 * start + lane < {2 * end})",
    ]
    _reverse_complex_tile(body, "real_peer", "imag_peer", block, "reflected")
    mask = f"2 * peer + lane >= {2 * (center + 1)}"
    if inverse:
        mask = f"({mask}) & (2 * peer + lane < {2 * half})"
    body.append(f"    tl.store(dst + 2 * peer + lane, reflected, {mask})")
    if direct_midpoint:
        scale = "2.0 * " if inverse else ""
        body += [
            "    if tl.program_id(0) == 0:",
            f"        tl.store(dst + {half}, {scale}tl.load(src + {half}))",
            f"        tl.store(dst + {half + 1}, -{scale}tl.load(src + {half + 1}))",
        ]
    lines.extend("    " + line if pack > 1 else line for line in body)
    return name, "\n".join(lines) + "\n", params, ()


def _emit_packed_fourstep_boundary(
    spec: TransformSpec, cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Separate or reconstruct both partners of a packed half-length FFT."""
    inverse = spec.kind == "packed_c2r_preprocess"
    if spec.packed_vector_dif_boundary and spec.vector_real_boundary:
        if paired_vector_windows(spec):
            return _emit_packed_boundary_pairs(spec, cfg)
        return _emit_packed_inverse_windows(spec, cfg)
    if spec.packed_vector_dif_boundary and not spec.vector_real_boundary:
        half, block = spec.length // 2, cfg.block_size
        width = half + 1
        name = f"v2_{spec.kind}_n{spec.length}_b{block}_flat_i32_f32"
        params = ["in_ptr", "out_ptr", "roots_ptr", "nbatch", "in_dist", "out_dist"]
        lines = [
            "@triton.jit", f"def {name}({', '.join(params)}):",
            "    if nbatch == 0:", "        return",
            "    lead = (out_ptr.to(tl.uint64) % 32).to(tl.int32) // 8",
            f"    start = tl.program_id(0) * {block} - lead",
            f"    word = 2 * start + tl.arange(0, {2 * block})",
            "    sample = word // 2",
            f"    batch, k = sample // {width}, sample % {width}",
            "    valid = (word >= 0) & (batch < nbatch)",
            "    base = 2 * batch.to(tl.int64) * in_dist + word % 2",
            f"    j = tl.where(k == {half}, 0, k)",
            f"    peer = tl.where(j == 0, 0, {half} - j)",
            "    a = tl.load(in_ptr + base + 2 * j, valid, 0.0)",
            "    b = tl.load(in_ptr + base + 2 * peer, valid, 0.0)",
            "    w = tl.load(roots_ptr + 2 * j + word % 2, valid, 0.0)",
            f"    ar, ai = tl.split(tl.reshape(a, ({block}, 2)))",
            f"    br, bi = tl.split(tl.reshape(b, ({block}, 2)))",
            f"    wr, wi = tl.split(tl.reshape(w, ({block}, 2)))",
            f"    k = (start + tl.arange(0, {block})) % {width}",
            "    dr, di = _cmul(ar - br, ai + bi, wr, wi)",
        ]
        lines += [
            f"    r = tl.where(k == 0, ar + ai, tl.where(k == {half}, ar - ai, 0.5 * (ar + br + di)))",
            f"    i = tl.where((k == 0) | (k == {half}), 0.0, 0.5 * (ai - bi - dr))",
            f"    value = tl.reshape(tl.join(r, i), ({2 * block},))",
            "    tl.store(out_ptr + word, value, valid)",
        ]
        return name, "\n".join(lines) + "\n", params, ()
    if spec.vector_real_boundary and cfg.io_mode == "vector_interleaved":
        return _emit_packed_inverse_windows(spec, cfg) if inverse else _emit_packed_forward_windows(spec, cfg)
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


def _emit_padded_hermitian_expansion(spec: TransformSpec, cfg: OptimizationConfig):
    n, block = spec.length, cfg.block_size
    name = f"v2_c2r_hermitian_expand_n{n}_b{block}_padded_f32"
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    if nbatch == 0:", "        return",
        "    row = tl.program_id(1).to(tl.int64)",
        f"    start = tl.program_id(0) * {block}",
    ]
    _emit_hermitian_pair(lines, n, block, "row * in_dist", "start", "real", "imag")
    lines += [
        f"    word = 2 * start + tl.arange(0, {2 * block})",
        f"    value = tl.reshape(tl.join(real, imag), ({2 * block},))",
        f"    tl.store(out_ptr + 2 * row * out_dist + word, value, word < {2 * n})",
    ]
    return name, "\n".join(lines) + "\n", params, ()


def _emit_vector_real_boundary(spec: TransformSpec, cfg: OptimizationConfig):
    n, block = spec.length, cfg.block_size
    half = n // 2 + 1
    expand = spec.kind == "c2r_hermitian_expand"
    truncate = spec.kind == "r2c_half_pack"
    width = half if expand or truncate else n
    name = f"v2_{spec.kind}_n{n}_b{block}_vector_f32"
    params = ["in_ptr", "out_ptr", "nbatch", "in_dist", "out_dist"]
    lines = [
        "@triton.jit", f"def {name}({', '.join(params)}):",
        "    batch = tl.program_id(1).to(tl.int64)",
        f"    k = tl.program_id(0) * {block} + tl.arange(0, {block})",
        f"    valid = (batch < nbatch) & (k < {width})",
    ]
    if spec.kind == "real_to_complex":
        lines += [
            "    real = tl.load(in_ptr + batch * in_dist + k, valid, 0.0)",
            f"    imag = tl.zeros(({block},), tl.float32)",
        ]
    else:
        _convolution_pair_io(lines, cfg, "in_ptr", "in_dist", width, "real", "imag")
    if spec.kind == "complex_to_real":
        lines.append("    tl.store(out_ptr + batch * out_dist + k, real, valid)")
    else:
        if expand or truncate:
            edge = f"(k == 0) | (k == {n // 2})" if n % 2 == 0 else "k == 0"
            lines.append(f"    imag = tl.where({edge}, 0.0, imag)")
        _convolution_pair_io(lines, cfg, "out_ptr", "out_dist", width, "real", "imag", store=True)
    if expand:
        lines += [
            f"    lane = tl.arange(0, {2 * block})",
            f"    offset = 2 * ({n} - (tl.program_id(0) + 1) * {block} + 1) + lane",
        ]
        _reverse_complex_tile(lines, "real", "-imag", block, "reflected")
        lines.append(f"    tl.store(out_ptr + 2 * batch * out_dist + offset, reflected,"
                     f" (batch < nbatch) & (offset >= {2 * half}) & (offset < {2 * n}))")
    return name, "\n".join(lines) + "\n", params, ()


def _emit_real_boundary(
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> tuple[str, str, list[str], tuple[int, ...]]:
    """Universal real/Hermitian boundary conversion kernels for 1D/2D/3D R2C & C2R."""
    if spec.vector_hermitian_padded:
        return _emit_padded_hermitian_expansion(spec, cfg)
    if cfg.io_mode == "vector_interleaved":
        return _emit_vector_real_boundary(spec, cfg)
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


def _inverse_recovery_table(spec, cfg, caps):
    return spec.fused_packed_inverse_row and cfg.algorithm == "coop_smem" and prefers_axis_exchange(caps, spec)


def _stage_abi(spec, cfg, params, signature, group, stride, crt_step, inverse_table,
               vector_axes, expanded, batch_per_block):
    """Describe the launch slots in order. Table offsets count complex elements."""
    prime = spec.kind in ("prime_leaf", *PRIME_AXES)
    if not prime and not (spec.kind == "leaf_c2c" and cfg.io_layout in (
            *FOURSTEP_ROW_LAYOUTS, *FOURSTEP_COL_LAYOUTS, *FOURSTEP_COLUMN_SEGMENTS)):
        return None
    n1, n2 = (spec.conv_length, 1) if spec.kind == "prime_leaf" else (spec.n1, spec.n2)
    tables = {}
    if prime:
        tables = {
            "roots_ptr": [("convolution_roots", spec.prime_axis)],
            "chirp_ptr": [("chirp", spec.length)],
            "b_ptr": [("normalized_spectrum_k1_major", spec.conv_length)],
            "tw_ptr": [("cross_phase", spec.conv_length if n2 > 1 else 0)],
        }
    else:
        if inverse_table:
            tables["roots_ptr"] = [("fft_roots", n1), ("inverse_row", n1), ("inverse_column", n2)]
        elif "roots_ptr" in params:
            if vector_axes:
                points = (spec.length if cfg.algorithm == "vector_ct2d" else
                          spec.length * batch_per_block) if expanded else 0
                count = sum(_vector_root_elements(axis, points) // 2 for axis in vector_axes)
                if cfg.algorithm == "vector_ct2d":
                    count += spec.length
                if cfg.uses_real_roots(spec):
                    count += 2 * spec.length
                tables["roots_ptr"] = [("vector_roots", count)]
                if spec.bluestein_middle:
                    # Both transforms use the same expanded axis, with opposite signs.
                    tables["reciprocal_roots_ptr"] = [("reciprocal_vector_roots", count)]
                    tables["spectrum_ptr"] = [("bluestein_spectrum", n1 * n2)]
            else:
                axis = n2 if cfg.io_layout in FOURSTEP_COLUMN_SEGMENTS else spec.length
                tables["roots_ptr"] = [("fft_roots", axis)]
        if spec.fused_packed_forward_col:
            tables["twiddle_ptr"] = [("forward_row", n1), ("forward_column", n2)]
        elif "twiddle_ptr" in params:
            count = n1
            if stride:
                count = 1 + int(bool(crt_step)) + ((n1 // stride + group - 1) // group) * stride
            elif group:
                count = group + (n1 + group - 1) // group
            tables["twiddle_ptr"] = [("cross_phase", count * n2)]

    slots = []
    for name, dtype in zip(params, signature.split(","), strict=True):
        segments, offset = [], 0
        for role, count in tables.get(name, ()):
            segments.append(dict(role=role, offset=offset, count=count))
            offset += count
        slots.append(dict(name=name, type=dtype, segments=segments))
    if set(tables).difference(params):
        raise ValueError("missing table pointer in stage signature")
    recovery = ("table" if inverse_table or spec.fused_packed_forward_col else
                "inline" if spec.fused_packed_inverse_row else "none")
    return dict(version=1, stage=spec.kind if prime else cfg.io_layout, recovery=recovery,
                length=spec.length, n1=n1, n2=n2, dtype=spec.dtype,
                direction=spec.direction, slots=slots)


def generate_kernel(
    spec: TransformSpec,
    cfg: OptimizationConfig,
    caps: HardwareCapabilities,
) -> GeneratedKernelV2:
    """Emit a complete, self-contained Triton Python module for ``(spec, cfg, caps)``."""
    validate_config(caps, spec, cfg)

    partitions = 1
    vector_expanded_roots = False
    if spec.kind == "fused_tensor":
        partitions = spec.length // cfg.block_size
        vector_expanded_roots = _expanded_vector_plane(spec, cfg, partitions)
        slabs = cfg.tile_size
        if cfg.exchange == "tle_smem":
            kernel_name, body, params, radices = _emit_resident_planes(spec, cfg)
        elif cfg.exchange == "wave_gather":
            kernel_name, body, params, radices = _emit_flat_tensor(spec, cfg, partitions)
        else:
            kernel_name, body, params, radices = _emit_fused_tensor(spec, cfg, partitions, slabs)
    elif spec.kind == "leaf_c2c":
        if cfg.algorithm == "vector_axis":
            kernel_name, body, params, radices = emit_vector_axis_fft(
                spec, cfg, _emit_dif_register_stages, _vector_root_elements)
        elif cfg.algorithm in VECTOR_LEAVES:
            kernel_name, body, params, radices = _emit_vector_leaf(spec, cfg)
            vector_expanded_roots = _vector_ct_expanded_roots(spec, cfg) or (
                cfg.algorithm == "vector_radix4" and spec.vector_structured_axis and spec.vector_expanded_roots
                and (cfg.io_layout in ("fourstep_row", "fourstep_col")
                     or kernel_name.endswith(("_cyclic_store", "_cyclic_load", "_strided_expanded")))
            )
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
    elif spec.vector_dif_layout:
        kernel_name, body, params, radices = _emit_vector_dif_stage(spec, cfg)
    elif spec.kind == "stockham_stage":
        kernel_name, body, params, radices = _emit_stockham_stage(spec, cfg)
        if spec.n1 and spec.stage_span == 1:
            _, _, row_tiles, col_tiles = _fourstep_column_tile(spec, cfg)
            partitions = row_tiles * col_tiles
    elif spec.kind == "direct_dft":
        if spec.matrix_fourstep_stage:
            kernel_name, body, params, radices = _emit_matrix_fourstep(spec, cfg)
        elif spec.matrix_dft:
            kernel_name, body, params, radices = _emit_matrix_dft(spec, cfg)
            _, words, _, _ = _matrix_dft_shape(spec)
            if spec.input_axis and not spec.output_axis:
                words = next_power_of_two(words)
            partitions = (words + cfg.tile_size - 1) // cfg.tile_size
        else:
            kernel_name, body, params, radices = _emit_direct_dft(spec, cfg)
            if spec.frequency_tile:
                partitions = (_frequency_dft_output_length(spec) + spec.frequency_tile - 1) // spec.frequency_tile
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
        kernel_name, body, params, radices = _emit_bluestein_finish(spec, cfg, caps)
    elif spec.kind in PACKED_FOURSTEP_BOUNDARIES:
        # Keep the rotation weights live across the row group.
        if (paired_vector_windows(spec) and spec.batch_hint > 1 and cfg.batch_pack > 1
                and 24 * cfg.block_size * spec.complex_bytes <= caps.max_shared_memory_bytes):
            vector_expanded_roots = True
            kernel_name, body, params, radices = _emit_interleaved_pair_tail(spec, cfg)
        else:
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
        if spec.fused_packed_forward_col:
            alignment_tag += "_packed_forward"
        if spec.paired_real_fourstep:
            alignment_tag += "_real_pair"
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
        # Keep the original axis keys for established layouts. The native
        # shared-memory probe path includes the valid-line field, even when
        # a particular axis has no padding to mask.
        native_smem_probe = (
            16 <= caps.warp_size <= 32 and not caps.supports_tle_smem
            and not caps.supports_wave_gather and not caps.standalone_compile_backend
            and caps.max_shared_memory_bytes >= 2 * caps.warp_size * caps.register_file_bytes_per_thread
        )
        axes = [
            axis.entry_key(include_valid_lines=spec.dense_volume_axis or native_smem_probe)
            if axis is not None else "None"
            for axis in (spec.input_axis, spec.output_axis)
        ]
        tag = hashlib.sha256(f"({', '.join(axes)})".encode()).hexdigest()[:12]
        axis_name = f"{kernel_name}_plane_{tag}"
        entry = f"def {kernel_name}({', '.join(params)}):\n"
        body = body.replace(entry, f"def {axis_name}({', '.join(params)}):\n"
                            "    if nbatch == 0:\n        return\n", 1)
        kernel_name = axis_name
    # The alignment sibling can also preflight an otherwise lazy outer axis.
    # Table loads in both aligned and scalar Stockham variants are
    # unmasked. A zero-work preflight supplies null pointers.
    sector_leaf = (spec.kind == "leaf_c2c" and cfg.io_layout == "contiguous"
                   and cfg.stage_radices and supports_sector_stockham(caps))
    collective_axis = (spec.single_outer_batch and has_large_exchange_tiles(caps)
                       and cfg.algorithm == "coop_smem")
    if spec.preflight_launch or sector_leaf or collective_axis:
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
    if "tle.gpu." in body and cfg.exchange != "tle_smem":
        header = "import triton.experimental.tle.language as tle\n" + header
    source = ("from triton.experimental.tle.language import dsa\n" if "dsa." in body else "") + header + body
    source_digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:20]
    unaligned_chunk = (
        (sector_leaf and cfg.io_mode == "scalar")
        or spec.input_axis or spec.output_axis or spec.stockham_real or (spec.kind == "stockham_stage" and not spec.vector_dif_aligned_io)
        # Staged transforms may start a chunk at an odd complex or real offset.
        or (spec.preflight_launch and spec.kind in (
            "bluestein_prepare", "bluestein_finish",
            "transpose2d", "four_step_twiddle_transpose", "real_to_complex",
            "complex_to_real", "r2c_half_pack", "c2r_hermitian_expand",
        ))
        or (spec.kind == "fused_tensor" and (
            spec.dtype == "complex128" or spec.tensor_real_forward or spec.tensor_real_inverse
            or cfg.exchange == "tle_smem"))
        or (spec.tiled_transpose and spec.dtype == "complex128")
        or spec.packed_fourstep_axis or spec.frequency_tile or spec.matrix_dft or spec.matrix_fourstep_stage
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
    if (spec.kind in PRIME_KERNELS or spec.kind == "prime_pair_unpack") and cfg.io_mode != "interleaved_pair":
        signature = signature.replace(":16", "")
    requires_root_table = "roots_ptr" in params
    recurrence_stride = _fourstep_recurrence_stride(spec, cfg, radices)
    recurrence_crt_step = 0
    if recurrence_stride and cooperative_pfa_active(radices, cfg):
        a, b = radices
        recurrence_crt_step = a * pow(a, -1, b)
    batch_per_block = cfg.leaf_pack if spec.kind == "leaf_c2c" and cfg.algorithm != "direct" else 1

    if spec.kind in PRIME_KERNELS or spec.matrix_dft or (spec.kind == "fused_tensor" and cfg.exchange == "tle_smem"):
        batch_per_block = cfg.batch_pack
    if spec.matrix_fourstep_stage:
        batch_per_block = spec.matrix_fourstep_batch_group
    if spec.vector_dif_plane_pitch:
        batch_per_block = spec.vector_dif_batch_group
    if spec.kind == "bluestein_finish" and cfg.io_mode == "vector_interleaved" and spec.output_axis:
        batch_per_block = cfg.batch_pack
    if spec.kind in PACKED_FOURSTEP_BOUNDARIES:
        batch_per_block = (cfg.batch_pack if spec.packed_vector_dif_boundary and spec.vector_real_boundary
                           else cfg.block_size)

    group = 0
    if "twiddle_ptr" in params and cfg.fourstep_twiddle == "recurrence":
        group = _FOURSTEP_RECURRENCE_INTERVAL if recurrence_stride else min(spec.n1, FOURSTEP_TWIDDLE_GROUP_SIZE)
    vector_axes = _vector_root_axes(spec, cfg, partitions)
    return GeneratedKernelV2(
        stage_abi=_stage_abi(spec, cfg, params, signature, group, recurrence_stride, recurrence_crt_step,
                             _inverse_recovery_table(spec, cfg, caps),
                             vector_axes, vector_expanded_roots, batch_per_block),
        kernel_name=kernel_name,
        source=source,
        arg_names=tuple(params),
        signature=signature,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        warp_size=caps.warp_size,
        batch_per_block=batch_per_block,
        auto_schedule_grid=bool(
            spec.vector_dif_plane_pitch and spec.vector_dif_layout == "power_axis"
            or spec.packed_vector_dif_boundary and spec.vector_real_boundary and cfg.batch_pack > 1
            or spec.matrix_fourstep_tiled_mix
            or spec.vector_dif_layout in ("matrix_chain", "matrix_suffix")
            or spec.vector_dif_layout == "mixed_chain"
        ),
        single_buffer=(spec.matrix_fourstep_line_tile or spec.vector_dif_layout in ("matrix_suffix", "matrix_chain")
                       or spec.vector_dif_layout == "mixed_chain"
                       and not (spec.stage_span == 1 and spec.n2 and spec.batch_hint > 1)
                       and not spec.vector_dif_out_of_place_half
                       and (spec.vector_dif_batch_group == 1 or spec.stage_radix > 32
                            or spec.stage_radix > 16 and spec.stage_span * spec.stage_radix != spec.length)),
        block_size=cfg.block_size,
        tile_size=cfg.tile_size,
        requires_root_table=requires_root_table,
        fourstep_twiddle_group_size=group,
        fourstep_twiddle_stride=recurrence_stride,
        fourstep_twiddle_crt_step=recurrence_crt_step,
        source_digest=source_digest,
        config=cfg,
        pfa_active=cfg.pfa_active(spec, caps),
        capabilities_fingerprint=caps.fingerprint,
        outer_pack=_fourstep_outer_pack(spec, cfg),
        vector_root_axes=vector_axes,
        vector_expanded_roots=vector_expanded_roots,
        blocks_per_transform=partitions,
        vector_root_prefix=(
            max(tensor_axes(spec)[1:] if partitions > 1 else tensor_axes(spec), default=1)
            if cfg.algorithm == "fused_tensor" and cfg.exchange == "wave_gather" else
            2 * spec.length if cfg.algorithm in VECTOR_LEAVES and cfg.uses_real_roots(spec) else 0
        ),
    )
