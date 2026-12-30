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

"""Problem specification, orthogonal optimization switches, and capability-driven selection.

ZERO vendor or backend names appear in this module. Every decision is derived
strictly from ``TransformSpec`` and ``HardwareCapabilities``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from itertools import zip_longest
from functools import lru_cache
from typing import Any, Literal, Mapping

from .capabilities import HardwareCapabilities

SUPPORTED_CODELET_RADICES: tuple[int, ...] = (
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 19
)


def _composite_codelet_axes(radix: int) -> tuple[int, int] | None:
    pairs = (
        (a, radix // a) for a in SUPPORTED_CODELET_RADICES
        if radix % a == 0 and a <= radix // a and radix // a in SUPPORTED_CODELET_RADICES
    )
    return min(pairs, key=lambda pair: (math.gcd(*pair) != 1, pair[1] - pair[0]), default=None)


COMPOSITE_CODELET_AXES = {
    radix: axes for radix in range(2, 33)
    if radix not in SUPPORTED_CODELET_RADICES and (axes := _composite_codelet_axes(radix))
}
RESIDENT_STOCKHAM_RADICES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17)
COOPERATIVE_CODELET_RADICES = tuple(sorted((*SUPPORTED_CODELET_RADICES, *COMPOSITE_CODELET_AXES)))
WAVE_LOCAL_RADICES: tuple[int, ...] = (1, 2, 4, 8, 16)
MAX_AUTO_WAVE_RADIX = 4
# Keep the structural bounds in sync with src/v2/v2_router.cpp.
MAX_POWER2_LEAF_LENGTH = 4096
MAX_CT2D_ELEMENTS = 1024
MAX_THREAD_LOCAL_MIXED_LENGTH = 64
VALID_PERM_3D: tuple[str, ...] = ("021", "102", "120", "201", "210")

KernelKindV2 = Literal[
    "leaf_c2c",
    "fused_tensor",
    "stockham_stage",
    "direct_dft",
    "four_step_twiddle_transpose",
    "bluestein_prepare",
    "bluestein_pointwise",
    "bluestein_finish",
    "real_to_complex",
    "complex_to_real",
    "prime_pair_unpack",
    "packed_r2c_postprocess",
    "packed_c2r_preprocess",
    "r2c_half_pack",
    "c2r_hermitian_expand",
    "transpose2d",
    "transpose3d",
    "completion_wait",
    "prime_direct",
    "prime_leaf",
    "prime_rader",
    "bluestein_prepare_row",
    "bluestein_pointwise_col",
    "bluestein_finish_row",
]

PRIME_AXES = ("bluestein_prepare_row", "bluestein_pointwise_col", "bluestein_finish_row")
PRIME_KERNELS = ("prime_direct", "prime_leaf", "prime_rader", *PRIME_AXES)
PRIME_DIRECT_LIMIT = 64


AlgorithmMode = Literal[
    "stockham", "dit_register", "dif_register", "wave_dif", "ct2d_register",
    "thread_local", "coop_smem", "stockham_reg", "direct", "dense_direct",
    "vector_radix4", "vector_ct2d", "vector_axis", "fused_tensor", "prefetched_direct", "real_band",
]
ExchangeMode = Literal["global_stage", "register_permute", "wave_gather", "thread_local", "tle_smem", "indexed_smem"]
IoMode = Literal["scalar", "packed_u64", "vector_interleaved", "interleaved_pair"]
TwiddleMode = Literal["compute", "fast_trig", "recurrence", "table", "table_recurrence"]
FourStepTwiddle = Literal["compute", "fast_trig", "recurrence", "table"]
FOURSTEP_TWIDDLE_GROUP_SIZE = 16
VECTOR_LEAVES = ("vector_radix4", "vector_ct2d")
VECTOR_CONVOLUTION_EDGES = ("bluestein_prepare", "bluestein_pointwise", "bluestein_finish")
VECTOR_REAL_EDGES = ("real_to_complex", "complex_to_real", "r2c_half_pack", "c2r_hermitian_expand")


def vector_local_elements(caps: HardwareCapabilities, spec: TransformSpec) -> int:
    # Reserve space for the live complex tile, butterfly and layout
    # temporaries, interleaved I/O, and the phase operands.
    live_tiles = 6 if spec.kind == "fused_tensor" else 12
    return caps.max_shared_memory_bytes // (live_tiles * spec.complex_bytes)


def vector_ct_row_limit(caps: HardwareCapabilities, spec: TransformSpec, algorithm: str) -> int:
    """Bound a contiguous CT block by padded, simultaneously live UB tiles."""
    width = spec.length
    tiles = 12  # paired I/O, split/join, butterflies, roots and exchange
    if algorithm == "ct2d_register":
        split = choose_ct2d_split(width)
        if split is None:
            return 0
        a, b = split
        width = next_power_of_two(a) * next_power_of_two(b)
        # Both register banks and the indices for the two permutations.
        tiles += 8
    if spec.real_boundary in ("packed_r2c", "packed_c2r"):
        # Reflected bins, recombination, masks and endpoint assembly.
        tiles += 8
    return caps.max_shared_memory_bytes // (tiles * width * spec.complex_bytes)


def paired_vector_windows(spec: TransformSpec) -> bool:
    return (spec.packed_vector_dif_boundary and spec.vector_real_boundary
            and (spec.kind == "packed_r2c_postprocess" or spec.batch_hint > 1))


def vector_io_supported(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    return not caps.is_simt and not caps.supports_packed_u64_io and spec.dtype == "complex64"


def _row_chirp_edge(spec: TransformSpec) -> bool:
    if not spec.bluestein_chirp_table or spec.prime_io != "complex":
        return False
    if spec.kind == "bluestein_prepare" and not spec.output_axis:
        return bool(spec.input_axis and not spec.input_axis.transposed)
    if spec.kind == "bluestein_finish" and not spec.input_axis:
        return bool(spec.output_axis and not spec.output_axis.transposed)
    return False


def transposed_chirp_pack(spec: TransformSpec) -> int:
    dst = spec.output_axis
    if (spec.kind == "bluestein_finish" and spec.bluestein_chirp_table and spec.prime_io == "complex"
            and not spec.input_axis and dst and dst.transposed and not dst.inner_lines
            and dst.row_pitch == dst.lines and dst.plane_pitch == dst.lines * spec.length):
        return math.gcd(dst.lines, 2 * VECTOR_DIF_SECTOR_WORDS)
    return 1


def dense_vector_real_rows(spec: TransformSpec) -> bool:
    src, dst = spec.input_axis, spec.output_axis
    if spec.real_boundary not in ("packed_c2r", "packed_r2c_direct") or spec.completion_signal:
        return False
    if not (src or dst):
        return spec.vector_real_boundary and spec.io_layout == "contiguous"
    if not (src and dst) or src.transposed or dst.transposed or src.inner_lines or dst.inner_lines:
        return False
    inverse = spec.real_boundary == "packed_c2r"
    input_width = spec.length + 1 if inverse else spec.length
    output_width = 2 * spec.length if inverse else spec.length // 2 + 1
    return (src.row_pitch == input_width and dst.row_pitch == output_width
            and src.plane_pitch == src.lines * input_width
            and dst.plane_pitch == dst.lines * output_width)


def _sliced_inverse_fits(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    # The sliced radix-4 C2R path keeps the reflected spectrum and
    # intermediate slices live. A single wide row can exceed 40 complex
    # tiles even when a multi-row pack of shorter butterflies fits.
    return spec.length <= vector_local_elements(caps, spec) // 4


def vector_ct_factors(length: int) -> tuple[int, int]:
    log_length = length.bit_length() - 1
    return 1 << (log_length // 2), 1 << ((log_length + 1) // 2)


def vector_ct_prefers_single_row(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    # For wide rows, reserve a second row's worth of local space for
    # the slice assembly and the inter-axis exchange. A packed real edge
    # also holds the reflected bins and the recombination operands.
    live_rows = 2 if spec.real_boundary == "none" else 4
    return (spec.vector_expanded_roots and spec.io_layout == "contiguous"
            and spec.real_boundary in ("none", "packed_r2c", "packed_c2r")
            and not (spec.input_axis or spec.output_axis)
            and vector_local_elements(caps, spec) // spec.length <= live_rows)


def tensor_axes(spec: TransformSpec) -> tuple[int, ...]:
    return tuple(length for length in spec.tensor_shape if length != 1) or (1,)


def tensor_partitions(caps: HardwareCapabilities, spec: TransformSpec) -> int:
    active = max(1, caps.multiprocessor_count // max(1, spec.batch_hint))
    budget = vector_local_elements(caps, spec)
    limit = max(1, budget // 2)
    tile = min(next_power_of_two(max(1, budget // active)), 1 << (limit.bit_length() - 1))
    return min(tensor_axes(spec)[0], max(1, spec.length // tile))


def _vector_tensor_configs(caps: HardwareCapabilities, spec: TransformSpec):
    if spec.tensor_plane_columns:
        return
    if not all(is_power_of_two(n) for n in spec.tensor_shape) or math.prod(spec.tensor_shape) != spec.length:
        return
    if spec.tensor_real_forward or spec.tensor_real_inverse:
        live = 1 if spec.tight_real_plane else 2
        if spec.n0 == 1 and spec.length <= vector_local_elements(caps, spec) // live:
            yield OptimizationConfig(
                algorithm="fused_tensor", exchange="register_permute", io_mode="vector_interleaved",
                twiddle_mode="table", block_size=spec.length, tile_size=1, num_warps=1,
            )
        return
    if spec.n0 == 1 and spec.vector_structured_axis and spec.length <= vector_local_elements(caps, spec):
        yield OptimizationConfig(
            algorithm="fused_tensor", exchange="register_permute", io_mode="vector_interleaved",
            twiddle_mode="table", block_size=spec.length, tile_size=1, num_warps=1,
        )
        return
    leading = min(32, tensor_axes(spec)[0])
    preferred = min(leading, tensor_partitions(caps, spec))
    counts = sorted((1 << bit for bit in range(leading.bit_length())),
                    key=lambda count: (abs(count.bit_length() - preferred.bit_length()), count))
    limit = vector_local_elements(caps, spec) // 2
    for count, slabs in dict.fromkeys(
        [(preferred, 1), (preferred * 2, 1), (preferred, 2)] +
        [(count, slabs) for slabs in (1, 2, 4) for count in counts]
    ):
        tile = spec.length // count
        if slabs <= count <= leading and tile * slabs <= limit:
            yield OptimizationConfig(
                algorithm="fused_tensor", exchange="register_permute", io_mode="vector_interleaved",
                twiddle_mode="table", block_size=tile, tile_size=slabs, num_warps=1,
            )


def _simt_tensor_configs(caps: HardwareCapabilities, spec: TransformSpec):
    """Enumerate resident tiles for a plane or a frequency residue of a volume."""
    if not all(is_power_of_two(n) for n in spec.tensor_shape) or math.prod(spec.tensor_shape) != spec.length:
        return
    if (spec.tensor_volume_plane and spec.tensor_plane_columns and spec.n0 == 0
            and not (spec.tensor_real_forward or spec.tensor_real_inverse)
            and spec.dtype == "complex64" and prefers_local_axis(caps)
            and caps.supports_grouped_volume_exchange and caps.warp_size > 32
            and min(spec.n1, spec.n2) >= 4**2 and max(spec.n1, spec.n2) <= 8**2
            and spec.length * spec.complex_bytes <= min(caps.max_shared_memory_bytes // 2,
                                                        caps.warp_size * caps.register_file_bytes_per_thread)):
        yield OptimizationConfig(
            algorithm="fused_tensor", exchange="tle_smem", io_mode="packed_u64",
            twiddle_mode="table", block_size=spec.length, tile_size=min(8, spec.n1 // 4),
            batch_pack=1, num_warps=1, smem_buffers=1,
        )
    if spec.tensor_volume_plane and spec.tensor_plane_columns:
        return
    # Two radix-4/8 digits on each axis. Pair independent real planes
    # while a full complex tile fits one wave's register budget. Larger
    # planes interleave adjacent even and odd samples before both FFTs.
    # A forward fold also recovers the mirrored edge. Limit a short
    # wave's folded tile to four register banks before that exchange.
    short_plane = (not spec.tensor_plane_columns and
                   (spec.tensor_real_inverse or spec.length * spec.complex_bytes
                    <= 8 * caps.warp_size * caps.register_file_bytes_per_thread))
    # Interleaved inverse planes use separate scalar stores for each
    # partner. Their contiguous half rows must span a complete wave.
    inverse_planes = (spec.tensor_real_inverse and spec.tensor_plane_columns and caps.warp_size <= 32
                      and supports_local_exchange(caps) and spec.n2 // 2 >= caps.warp_size)
    if (spec.n0 == 1 and spec.tight_real_plane and (spec.tensor_real_forward or spec.tensor_real_inverse)
            and spec.dtype == "complex64" and (inverse_planes or (
                prefers_local_axis(caps) and caps.supports_grouped_volume_exchange
                and (caps.warp_size > 32 or short_plane)))
            and 16 * spec.complex_bytes <= caps.register_file_bytes_per_thread):
        size = spec.length * spec.complex_bytes
        paired = ((spec.batch_hint % 2 == 0 or spec.tensor_plane_columns) and spec.n2 <= 8**2
                  and size <= caps.warp_size * caps.register_file_bytes_per_thread)
        width = spec.n2 if paired else spec.n2 // 2
        if ((paired or not spec.tensor_plane_columns) and 4**2 <= min(spec.n1, width) and max(spec.n1, width) <= 8**2
                and size <= caps.max_shared_memory_bytes):
            # For interleaved planes let each lane hold two short
            # butterflies instead of idling half the block on long digits.
            digit = 8 if spec.tensor_plane_columns else min(8, min(spec.n1, width) // 4)
            waves = max(1, spec.n1 * width // (digit * caps.warp_size))
            if waves in caps.legal_num_warps():
                yield OptimizationConfig(
                    algorithm="fused_tensor", exchange="tle_smem", io_mode="packed_u64",
                    twiddle_mode="table", block_size=spec.length, tile_size=min(8, spec.n1 // 4),
                    batch_pack=2 if paired else 1, num_warps=waves,
                    # A second bank removes the overwrite barrier on
                    # dense planes. Interleaved rows need the extra CTA
                    # residency to hide their longer memory accesses.
                    smem_buffers=(2 if paired and waves > 1 and not spec.tensor_plane_columns
                                  and 2 * size <= caps.max_shared_memory_bytes else 1),
                )
    if spec.tensor_plane_columns and spec.tight_real_plane:
        return
    leading = spec.n0 or 1
    useful_blocks = max(1, caps.multiprocessor_count // max(1, spec.batch_hint))
    partitions = [1]
    if 1 < leading <= caps.warp_size:
        partitions.extend(1 << bit for bit in range(1, leading.bit_length()))
    partitions.sort(key=lambda count: (abs(count - useful_blocks), count))
    registers_per_wave = caps.warp_size * caps.register_file_bytes_per_thread
    for count in partitions:
        tile = spec.length // count
        size = tile * spec.complex_bytes
        for slabs in (4, 2, 1):
            if slabs > count:
                continue
            live_bytes = 2 * slabs * size
            resident_warps = [
                warps for warps in caps.legal_num_warps()
                if live_bytes <= warps * registers_per_wave
            ]
            # Reserve a butterfly temporary tile when possible. Triton may
            # lower register permutations to shared memory across waves.
            resident_warps.sort(key=lambda warps: (3 * size > warps * registers_per_wave, warps))
            # A whole-volume CTA can trade occupancy for more live registers
            # per lane. Offer this trial only alongside a resident candidate.
            if (spec.n0 > 1 and count == 1 and resident_warps
                    and 4 in caps.legal_num_warps() and 4 not in resident_warps
                    and live_bytes <= 16 * registers_per_wave):
                resident_warps.append(4)
            for warps in resident_warps:
                cfg = OptimizationConfig(
                    algorithm="fused_tensor", exchange="register_permute", io_mode="scalar",
                    twiddle_mode="table", block_size=tile, tile_size=slabs, num_warps=warps,
                    smem_buffers=1,
                )
                yield cfg
                if caps.supports_fp64 and spec.dtype == "complex128":
                    yield replace(cfg, io_mode="interleaved_pair")


def _flat_tensor_configs(caps: HardwareCapabilities, spec: TransformSpec):
    if spec.tensor_real_inverse or spec.tensor_plane_columns:
        return
    if not caps.is_simt or not caps.supports_wave_gather:
        return
    if not all(is_power_of_two(n) for n in spec.tensor_shape) or math.prod(spec.tensor_shape) != spec.length:
        return
    outer = spec.n0 or 1
    plane = spec.length // outer
    if outer > min(16, caps.warp_size):
        return
    for warps in ((4, 2, 1) if spec.n0 > 1 else (4, 8, 2, 1)):
        tile_bytes = plane * spec.complex_bytes
        if (warps in caps.legal_num_warps()
                and 3 * tile_bytes <= warps * caps.warp_size * caps.register_file_bytes_per_thread):
            flat = OptimizationConfig(
                algorithm="fused_tensor", exchange="wave_gather", io_mode="scalar",
                twiddle_mode="table", block_size=plane, tile_size=1, num_warps=warps,
                smem_buffers=1,
            )
            yield flat
            if caps.supports_fp64 and spec.dtype == "complex128":
                pair = replace(flat, io_mode="interleaved_pair")
                yield pair
                for slabs in (2, 4):
                    if slabs <= outer and (2 * slabs + 1) * tile_bytes <= (
                        warps * caps.warp_size * caps.register_file_bytes_per_thread
                    ):
                        yield replace(pair, tile_size=slabs)
            if spec.n0 > 1 and spec.dtype == "complex64" and caps.supports_packed_u64_io:
                packed = replace(flat, io_mode="packed_u64")
                yield packed
                for slabs in (2, 4):
                    if slabs <= outer and (2 * slabs + 1) * tile_bytes <= (
                        warps * caps.warp_size * caps.register_file_bytes_per_thread
                    ):
                        yield replace(packed, tile_size=slabs)


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


# One transfer sector holds eight FP32 components on the vector DIF path.
VECTOR_DIF_SECTOR_WORDS = 8


def vector_dif_align(count: int) -> int:
    return ((count + VECTOR_DIF_SECTOR_WORDS - 1) // VECTOR_DIF_SECTOR_WORDS
            * VECTOR_DIF_SECTOR_WORDS)


def next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def factorize_radices(length: int) -> tuple[int, ...]:
    """Factorize ``length`` into supported radices, preferring larger power-of-2 factors."""
    if length < 1:
        raise ValueError(f"invalid FFT length: {length}")
    if length == 1:
        return ()
    rem = length
    factors: list[int] = []
    # Prefer power-of-2 radices 4/2 first for register-friendly stages, then
    # descending supported mixed radices.
    for radix in (16, 8, 4, 2, 19, 17, 15, 13, 12, 11, 10, 9, 7, 6, 5, 3):
        while rem % radix == 0:
            factors.append(radix)
            rem //= radix
    if rem != 1:
        return ()
    return tuple(factors)


def cooperative_register_budget(caps: HardwareCapabilities, spec: TransformSpec) -> int:
    if spec.cooperative_register_budget:
        return min(caps.register_file_bytes_per_thread, spec.cooperative_register_budget)
    return caps.register_file_bytes_per_thread


def cooperative_radix_limit(caps: HardwareCapabilities, spec: TransformSpec) -> int:
    # The capability reports an occupancy budget. A single butterfly may
    # use a larger live tile because composite groups are consumed in phases.
    if (spec.io_layout == "contiguous" and spec.input_axis and spec.output_axis
            and spec.dtype == "complex64"
            and not caps.supports_fast_trig and caps.warp_size > 32
            and is_power_of_two(spec.length) and spec.length <= 2 * caps.warp_size
            and spec.batch_hint > 2 * caps.multiprocessor_count):
        if (spec.volume_strips and spec.real_boundary == "none" and prefers_axis_exchange(caps, spec)
                and spec.input_axis.transposed and spec.output_axis.transposed and spec.length >= caps.warp_size
                and 16 * spec.complex_bytes <= cooperative_register_budget(caps, spec)):
            return 8
        # At high occupancy, keep four lines distributed across the wave
        # through the cooperative butterfly, including short final stages.
        return max(4, 4 * spec.length // caps.warp_size)
    if spec.io_layout != "contiguous" or spec.real_boundary != "none":
        return min(32, max(2, 4 * cooperative_register_budget(caps, spec) // spec.complex_bytes))
    return 19


@lru_cache(maxsize=1024)
def cooperative_radices(length: int, radix_limit: int = 19, *, fused: bool = False) -> tuple[int, ...]:
    """Balance per-thread radix work against shared-memory round trips."""
    if length <= 1:
        return ()
    if is_power_of_two(length):
        bits = length.bit_length() - 1
        bits_per_stage = radix_limit.bit_length() - 1
        stages = math.ceil(bits / bits_per_stage)
        per_stage, extra = divmod(bits, stages)
        return (1 << (per_stage + 1),) * extra + (1 << per_stage,) * (stages - extra)

    candidates = []
    for radix in COOPERATIVE_CODELET_RADICES if fused else SUPPORTED_CODELET_RADICES:
        if radix > radix_limit or length % radix:
            continue
        remainder = length // radix
        tail = cooperative_radices(remainder, radix_limit, fused=fused)
        if remainder == 1 or tail:
            candidates.append(tuple(sorted((radix, *tail), reverse=True)))
    if fused:
        return min(candidates, key=lambda rs: (
            len(rs), next_power_of_two(length // min(rs)),
            sum(r for r in rs if any(
                a >= 11 and a % 2 and a % 3 for a in COMPOSITE_CODELET_AXES.get(r, ())
            )),
            math.gcd(*rs) if len(rs) == 2 else 1,
            sum(rs), rs,
        ), default=())
    # The fixed term approximates two component loads/stores and a barrier.
    return min(candidates, key=lambda rs: (sum(rs) + 5 * len(rs), max(rs), rs), default=())


def _single_table_row_fits(caps, spec):
    """A sparse complex row can reuse one LDS bank between packed exchanges."""
    size = spec.complex_bytes
    threads = caps.warp_size * max(caps.legal_num_warps())
    radix = min(8, caps.register_file_bytes_per_thread // (2 * size))
    return (
        prefers_axis_exchange(caps, spec) and spec.kind == "leaf_c2c" and spec.dtype == "complex64"
        and spec.io_layout == "contiguous" and spec.real_boundary == "none"
        and not (spec.input_axis or spec.output_axis or spec.completion_signal
                 or spec.disjoint_complex_bands or spec.resident_stockham_pack)
        and spec.batch_hint < caps.multiprocessor_count and is_power_of_two(spec.length)
        and radix >= 4 and spec.length <= radix * threads
        and spec.length * size <= caps.max_shared_memory_bytes
        and 2 * spec.length * size <= threads * caps.register_file_bytes_per_thread
    )


def _wide_leaf_fits(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    threads = caps.warp_size * max(caps.legal_num_warps())
    return (
        spec.kind == "leaf_c2c" and caps.is_simt and caps.supports_wave_gather
        and spec.io_layout == "contiguous"
        and (2 * spec.batch_hint >= caps.multiprocessor_count or _single_table_row_fits(caps, spec))
        and 2 * spec.length * spec.complex_bytes <= threads * caps.register_file_bytes_per_thread
    )


def _stockham_axis(spec):
    if spec.kind == "prime_leaf" and spec.prime_phase != "both":
        return replace(spec, kind="leaf_c2c", length=spec.conv_length, input_axis=None,
                       output_axis=None, prime_phase="both")
    return spec


def stockham_factor_orders(caps: HardwareCapabilities, spec: TransformSpec) -> tuple[tuple[int, ...], ...]:
    """Choose a few factorizations with different codelet and exchange costs."""
    length = spec.prime_axis if spec.kind in ("prime_leaf", "prime_rader") else spec.length
    if not is_power_of_two(length) or length < 2 or (
        length > MAX_POWER2_LEAF_LENGTH and not _wide_leaf_fits(caps, _stockham_axis(spec))
    ):
        return ()
    budget = cooperative_register_budget(caps, spec)
    radix_limit = min(16, budget // spec.complex_bytes)
    orders = []
    # Fill early codelets before paying for another full-tile exchange.
    # A factorization with a smaller tail can reuse the same lane bank.
    if (length > MAX_POWER2_LEAF_LENGTH and caps.warp_size > 32
            and spec.real_boundary == "none" and radix_limit >= 4):
        bits, radix_bits = length.bit_length() - 1, radix_limit.bit_length() - 1
        bulk, tail = divmod(bits, radix_bits)
        packed = (1 << radix_bits,) * bulk + ((1 << tail,) if tail else ())
        orders.append(packed)
    for limit in (radix_limit, min(8, radix_limit), min(4, radix_limit)):
        if limit < 2:
            continue
        factors = cooperative_radices(length, limit)
        if len(factors) > 2:
            orders.append((factors[0], *reversed(factors[1:])))
        orders.append(factors)
        if len(factors) > 1 and factors[-1] % 4 == 0 and limit <= 4:
            last = factors[-1]
            orders.append((*factors[:-1], last // 2, 2))
    return tuple(dict.fromkeys(orders))


def natural_bluestein_row(spec, cfg):
    """The row communicates natural frequencies with the paired column."""
    return (spec.kind in ("bluestein_prepare_row", "bluestein_finish_row")
            and cfg.algorithm == "stockham_reg" and not cfg.prime_digit_order)


def _packed_stockham_bank(caps, spec, cfg):
    """One complex value per permutation, with at most one padded terminal digit."""
    if spec.kind in PRIME_AXES:
        return (supports_axis_exchange(caps, spec) and cfg.algorithm == "stockham_reg"
                and (cfg.prime_digit_order or natural_bluestein_row(spec, cfg))
                and spec.dtype == "complex64" and cfg.io_mode == "packed_u64"
                and not (spec.input_axis or spec.output_axis) and is_power_of_two(spec.prime_axis)
                and cfg.leaf_pack * spec.prime_axis * spec.complex_bytes <= caps.max_shared_memory_bytes)
    n = spec.length
    if (not supports_axis_exchange(caps, spec) or spec.kind != "leaf_c2c" or spec.dtype != "complex64"
            or cfg.real_boundary != spec.real_boundary
            or cfg.io_mode != "packed_u64" or cfg.algorithm != "stockham_reg"
            or not cfg.stage_radices or cfg.io_layout != spec.io_layout
            or any(axis and axis.inner_lines for axis in (spec.input_axis, spec.output_axis))):
        return False
    if spec.real_boundary in ("packed_r2c", "packed_c2r"):
        return (cfg.io_layout == "contiguous" and cfg.leaf_pack == 1 and is_power_of_two(n)
                and 2 * n * spec.complex_bytes <= caps.max_shared_memory_bytes
                and not any(axis and axis.transposed for axis in (spec.input_axis, spec.output_axis)))
    if (spec.real_boundary != "none" or spec.fused_packed_forward_col or spec.fused_packed_inverse_row
            or (cfg.io_layout == "contiguous" and not (spec.input_axis and spec.output_axis) and cfg.leaf_pack != 1)
            or cfg.io_layout not in ("contiguous", "fourstep_row", "fourstep_col")
            or spec.coalesced_fourstep or spec.packed_fourstep_axis
            or cfg.leaf_pack * next_power_of_two(n) * spec.complex_bytes > caps.max_shared_memory_bytes):
        return False
    return is_power_of_two(n) or (
        len(cfg.stage_radices) > 1 and cfg.stage_radices[-1] in (3, 5, 6, 7, 9, 15)
        and math.prod(cfg.stage_radices) == n and is_power_of_two(n // cfg.stage_radices[-1])
    )


def _validate_stockham_register(caps, spec, cfg):
    axis = spec.prime_axis if spec.kind in ("prime_leaf", "prime_rader", *PRIME_AXES) else spec.length
    radices = (2, 4, 8, 16, 32) if cfg.io_layout in ("fourstep_row", "fourstep_col") else (2, 4, 8, 16)
    if (not caps.is_simt or cfg.exchange != "register_permute"
            or cfg.twiddle_mode not in ("table", "table_recurrence", "recurrence", "compute", "fast_trig")
            or not cfg.stage_radices
            or any(radix not in radices and not (
                       spec.kind == "leaf_c2c" and (
                           (spec.volume_strips and spec.real_boundary in ("none", "packed_c2r", "packed_r2c_direct")
                            and cfg.io_layout == "contiguous" and spec.input_axis and spec.output_axis)
                           or (_packed_stockham_bank(caps, spec, cfg) and cfg.packed_register_exchange))
                       and stage > 0 and stage == len(cfg.stage_radices) - 1
                       and (radix in (3, 5, 7) or (cfg.packed_register_exchange and radix in (6, 9, 15)))
                   ) or radix * spec.complex_bytes > cooperative_register_budget(caps, spec)
                   for stage, radix in enumerate(cfg.stage_radices))
            or math.prod(cfg.stage_radices) != axis
            or (axis > MAX_POWER2_LEAF_LENGTH and not _wide_leaf_fits(caps, _stockham_axis(spec)))
            or cfg.reorder_output_in_wave or cfg.wave_radix or cfg.swizzle_smem
            or cfg.reuse_fourstep_table or cfg.reverse_fourstep_axis != "none"):
        raise ValueError("unsupported register Stockham factors, twiddles, or exchange")
    threads = caps.warp_size * cfg.num_warps
    # The radix stages can reuse registers after consuming a butterfly.
    # Keep the conservative two-tile estimate for analytical selection and
    # let timing decide whether a narrower single-axis CTA spills.
    two_tiles = axis > MAX_POWER2_LEAF_LENGTH or cfg.prime_digit_order or natural_bluestein_row(spec, cfg)
    live_tiles = 2 if two_tiles else 1
    if spec.kind == "prime_leaf" and spec.prime_phase == "both" and not cfg.prime_digit_order:
        live_tiles = 3
    tile = next_power_of_two(axis) if spec.volume_strips or cfg.packed_register_exchange else axis
    if live_tiles * cfg.leaf_pack * tile * spec.complex_bytes > threads * caps.register_file_bytes_per_thread:
        raise ValueError("register Stockham tile exceeds the CTA register budget")
    if cfg.io_layout != "contiguous":
        lines = spec.n2 if cfg.io_layout in FOURSTEP_ROW_LAYOUTS else spec.n1
        if cfg.leaf_pack > next_power_of_two(lines):
            raise ValueError("register Stockham pack exceeds the FourStep axis")


def cooperative_stage_radices(caps: HardwareCapabilities, spec: TransformSpec,
                              cfg: OptimizationConfig) -> tuple[int, ...]:
    """Resolve implicit digits identically for resource checks and emission."""
    return cfg.stage_radices or cooperative_radices(
        spec.length, cooperative_radix_limit(caps, spec),
        fused=cfg.io_layout != "contiguous" or cfg.real_boundary != "none",
    )


def cooperative_smem_pitch(spec: TransformSpec, pack: int) -> int:
    pitch = next_power_of_two(spec.length)
    if spec.io_layout in FOURSTEP_COL_LAYOUTS and pack > 1:
        # Use existing padding to skew the slots of a mixed-radix tile.
        # The allocation keeps its power-of-two extent.
        bank_elements = 256 // spec.complex_bytes
        slot_offset = max(1, bank_elements // pack)
        skew = (slot_offset - spec.length) % bank_elements
        pitch = min(pitch, spec.length + skew)
    return pitch


def cooperative_smem_bytes(spec: TransformSpec, batch_pack: int, stage_count: int, buffers: int) -> int:
    return next_power_of_two(spec.length) * batch_pack * spec.complex_bytes * min(
        buffers, stage_count - 1,
    )

def cooperative_pfa_active(factors: tuple[int, ...], cfg: OptimizationConfig) -> bool:
    if cfg.exchange == "indexed_smem":
        return (cfg.use_pfa and cfg.io_layout == "contiguous" and len(factors) > 1
                and all(math.gcd(a, b) == 1 for i, a in enumerate(factors) for b in factors[i + 1:]))
    # The input residues would make lanes stride across an otherwise
    # contiguous column load.
    fused = cfg.io_layout in FOURSTEP_ROW_LAYOUTS or cfg.real_boundary != "none"
    return fused and cfg.use_pfa and len(factors) == 2 and math.gcd(*factors) == 1


def _complex_band_waves(caps: HardwareCapabilities, spec: TransformSpec) -> int:
    """Distribute a band over one radix-four tile when both transposes fit."""
    waves = 4
    tile = waves * caps.warp_size
    bands, remainder = divmod(spec.length, tile)
    if (spec.disjoint_complex_bands and spec.single_band_row and caps.supports_tle_smem
            and not remainder and waves in caps.legal_num_warps()
            and waves <= bands <= min(caps.warp_size // 8, caps.multiprocessor_count)
            and 2 * tile * spec.complex_bytes <= caps.max_shared_memory_bytes
            and 4 * bands * spec.complex_bytes <= caps.register_file_bytes_per_thread):
        return waves
    return 1


@lru_cache(maxsize=1024)
def real_band_factors(caps: HardwareCapabilities, spec: TransformSpec) -> tuple[int, ...]:
    """Compose independent output bands from the resources of one CTA."""
    n, wave = spec.length, caps.warp_size
    if spec.disjoint_complex_bands:
        if (spec.kind != "leaf_c2c" or spec.real_boundary != "none" or spec.io_layout != "contiguous"
                or spec.input_axis or spec.output_axis or spec.completion_signal or wave < 64
                or spec.dtype != "complex64" or not is_power_of_two(n)
                or not (caps.supports_wave_gather and caps.supports_fast_trig and caps.supports_packed_u64_io)):
            return ()
        waves = _complex_band_waves(caps, spec)
        if waves > 1:
            return n // (wave * waves), wave * waves
        units = 1 << (caps.multiprocessor_count.bit_length() - 1)
        bands = min(wave // 4, units, n // wave)
        if bands >= 2 and 2 * spec.batch_hint <= caps.multiprocessor_count and n // bands in (wave, 2 * wave):
            # Forward tails spread their work across the device once
            # pairing needs more than two values per lane. The inverse
            # keeps a larger tile to limit redundant input traffic.
            paired_radix = 2 * (n // (bands * wave))
            tail_radix = 2 if spec.direction == "forward" else 4
            if (bands >= 4 and bands == wave // 4 and paired_radix <= tail_radix
                    and 4 * paired_radix * spec.complex_bytes <= caps.register_file_bytes_per_thread):
                bands //= 2
            return bands, n // bands
        return ()
    table_forward = (spec.real_boundary == "packed_r2c_direct" and not caps.supports_fast_trig
                     and caps.supports_tle_smem and spec.batch_hint == 1
                     and (spec.dtype == "complex64" or caps.supports_fp64))
    fast_real = (spec.dtype == "complex64" and caps.supports_fast_trig and caps.supports_packed_u64_io)
    if (not spec.disjoint_real_bands or spec.kind != "leaf_c2c"
            or spec.real_boundary not in ("packed_r2c_direct", "packed_c2r", "c2r_direct")
            or spec.io_layout != "contiguous"
            or spec.input_axis or spec.output_axis or wave <= 32
            or not caps.supports_wave_gather or not (fast_real or table_forward)):
        return ()
    if is_power_of_two(n):
        if table_forward and n < 8 * wave:
            return ()
        # Fewer forward bands read fewer copies of the real input. Each
        # block owns a conjugate pair and can keep several bins per lane.
        compact = min(wave // 8, n // wave)
        if (spec.real_boundary == "c2r_direct" and spec.single_band_row and compact >= 2
                and 2 * compact <= caps.multiprocessor_count and n // compact == 4 * wave):
            return compact, n // compact
        if (spec.real_boundary == "packed_r2c_direct" and compact >= 2
                and 2 * spec.batch_hint <= caps.multiprocessor_count):
            per_lane = n // (compact * wave)
            band_budget = caps.register_file_bytes_per_thread // (8 * spec.complex_bytes)
            if 2 <= per_lane <= min(4, band_budget):
                return compact, n // compact
        bands = min(wave // 4, n // wave)
        if (spec.real_boundary == "packed_r2c_direct" and n == 2 * wave * bands
                and bands * 2 <= 2 * caps.register_file_bytes_per_thread // spec.complex_bytes):
            # Pair the conjugate bands and keep one output butterfly per lane.
            bands *= 2
        if (bands >= 2 and n // bands in (wave, 2 * wave)
                and 2 * spec.batch_hint <= caps.multiprocessor_count):
            return bands, n // bands
        return ()
    if n > 4 * wave:
        return ()
    for bands in reversed(SUPPORTED_CODELET_RADICES):
        if (bands % 2 == 0 or n % bands or not wave // 4 <= n // bands <= wave
                or math.gcd(bands, n // bands) != 1):
            continue
        axes = cooperative_radices(n // bands, 8)
        if len(axes) == 2 and math.gcd(*axes) == 1:
            return bands, *axes
    return ()


def choose_ct2d_split(length: int, *, prefer_odd_pfa: bool = True) -> tuple[int, int] | None:
    """Choose a factorizable pair with the smallest padded register tile."""
    if length > MAX_CT2D_ELEMENTS:
        return None
    candidates = []
    for a in range(2, math.isqrt(length) + 1):
        if length % a:
            continue
        b = length // a
        padded = next_power_of_two(a) * next_power_of_two(b)
        if padded <= MAX_CT2D_ELEMENTS and factorize_radices(a) and factorize_radices(b):
            # A binary factor can be exchanged in registers cheaply.
            # With only odd factors, prefer coprime digits first: their
            # permutation removes a full inter-axis phase product.
            nested = a not in SUPPORTED_CODELET_RADICES or b not in SUPPORTED_CODELET_RADICES
            needs_phase = math.gcd(a, b) != 1
            cost = (needs_phase, nested) if prefer_odd_pfa and length % 2 else (nested, needs_phase)
            candidates.append((padded, *cost, b - a, a, b))
    if not candidates:
        return None
    _, _, _, _, a, b = min(candidates)
    return a, b


IoLayout = Literal[
    "contiguous", "fourstep_row", "fourstep_col", "fourstep_real_row",
    "fourstep_hermitian_row", "fourstep_r2c_col", "fourstep_c2r_col",
    "fourstep_col_prepare", "fourstep_col_finish",
]
FOURSTEP_ROW_LAYOUTS = ("fourstep_row", "fourstep_real_row", "fourstep_hermitian_row")
FOURSTEP_COL_LAYOUTS = ("fourstep_col", "fourstep_r2c_col", "fourstep_c2r_col")
FOURSTEP_COLUMN_SEGMENTS = ("fourstep_col_prepare", "fourstep_col_finish")
PACKED_FOURSTEP_BOUNDARIES = ("packed_r2c_postprocess", "packed_c2r_preprocess")
RealBoundary = Literal["none", "packed_r2c", "packed_c2r", "packed_r2c_direct", "c2r_direct"]


@dataclass(frozen=True)
class AxisLayout:
    """Logical FFT lines mapped onto a physical plane or volume in endpoint elements."""

    lines: int
    row_pitch: int
    plane_pitch: int
    transposed: bool = False
    inner_lines: int = 0
    group_pitch: int = 0
    valid_inner_lines: int = 0
    real_pair_stride: int = 0
    # Shift successive slices by this many elements in a dense scratch volume.
    slice_shift: int = 0

    def __post_init__(self) -> None:
        if min(self.lines, self.row_pitch, self.plane_pitch) < 1:
            raise ValueError("axis pitches and line count must be positive")
        if self.inner_lines < 0 or self.group_pitch < 0:
            raise ValueError("axis group dimensions must be non-negative")
        if self.inner_lines > 0:
            if self.lines % self.inner_lines != 0 or self.group_pitch < 1:
                raise ValueError("axis group pitch requires inner_lines dividing lines")
        if not 0 <= self.valid_inner_lines <= (self.inner_lines or self.lines):
            raise ValueError("valid lines must fit within an axis group")
        if self.slice_shift:
            # In the outer pass, one line indexes a bin of a full
            # slice. The other two passes shift whole contiguous rows.
            if (self.slice_shift < 0 or self.inner_lines or self.valid_inner_lines or self.real_pair_stride
                    or self.plane_pitch % self.row_pitch or self.slice_shift >= self.plane_pitch
                    or (self.transposed and self.lines != self.row_pitch)
                    or (not self.transposed and self.lines * self.row_pitch != self.plane_pitch)):
                raise ValueError("slice shifts require a compact volume")
            if self.shifts_outer_bins:
                if self.row_pitch % self.slice_shift or self.plane_pitch // self.row_pitch % (
                        self.row_pitch // self.slice_shift):
                    raise ValueError("outer bin shifts must cycle within each volume")
            elif self.slice_shift % self.row_pitch or self.plane_pitch % self.slice_shift:
                raise ValueError("shifted rows must divide the slice")

    @property
    def shifts_outer_bins(self) -> bool:
        return self.transposed and 0 < self.slice_shift < self.lines


    def entry_key(self, *, include_valid_lines: bool) -> str:
        """Serialize the physical mapping for a stable kernel entry name."""
        fields = (
            f"lines={self.lines}", f"row_pitch={self.row_pitch}",
            f"plane_pitch={self.plane_pitch}", f"transposed={self.transposed}",
            f"inner_lines={self.inner_lines}", f"group_pitch={self.group_pitch}",
        )
        if self.slice_shift:
            fields += (f"slice_shift={self.slice_shift}",)
        if self.real_pair_stride:
            fields += (f"real_pair_stride={self.real_pair_stride}",)
        if include_valid_lines or self.valid_inner_lines:
            fields += (f"valid_inner_lines={self.valid_inner_lines}",)
        return f"AxisLayout({', '.join(fields)})"

    def base(self, line: str) -> str:
        if self.slice_shift and not self.transposed:
            z = f"(({line}) // {self.lines})"
            return (f"{z} * {self.plane_pitch} + ((({line}) % {self.lines} * {self.row_pitch}"
                    f" + {z} * {self.slice_shift}) % {self.plane_pitch})")
        if self.shifts_outer_bins:
            return f"(({line}) // {self.lines}) * {self.plane_pitch}"
        if self.inner_lines > 0:
            index = f"({line}).to(tl.int32)"
            rem = f"({index} % {self.lines})"
            outer = f"({index} // {self.lines}).to(tl.int64) * {self.plane_pitch}"
            group = f"({rem} // {self.inner_lines}).to(tl.int64) * {self.group_pitch}"
            inner = f"({rem} % {self.inner_lines})"
            tail = inner if self.transposed else f"{inner}.to(tl.int64) * {self.row_pitch}"
            return f"{outer} + {group} + {tail}"
        if not self.transposed and self.lines * self.row_pitch == self.plane_pitch:
            return f"({line}) * {self.row_pitch}"
        stride = 1 if self.transposed else self.row_pitch
        # The launch bounds the line index to signed 32 bits. Widen the
        # quotient before multiplying by the physical batch pitch.
        index = f"({line}).to(tl.int32)"
        return f"({index} // {self.lines}).to(tl.int64) * {self.plane_pitch} + ({index} % {self.lines}) * {stride}"

    def offset(self, sample: str, line: str = "row") -> str:
        if self.slice_shift and self.transposed:
            if self.shifts_outer_bins:
                return (f"(({sample}) * {self.lines} + (({line}) + ({sample}) * {self.slice_shift}) % {self.lines})")
            return (f"((({sample}) * {self.row_pitch} + (({line}) // {self.lines}) * {self.slice_shift})"
                    f" % {self.plane_pitch})")
        return f"({sample}) * {self.row_pitch}" if self.transposed else f"({sample})"


@dataclass(frozen=True)
class TransformSpec:
    """Mathematical and layout specification of a single V2 kernel."""

    kind: KernelKindV2
    length: int
    direction: Literal["forward", "inverse"] = "forward"
    dtype: Literal["complex64", "complex128"] = "complex64"
    factors: tuple[int, ...] = ()
    stage_radix: int = 0
    stage_span: int = 0
    stockham_real: bool = False
    vector_dif_layout: Literal["", "sample", "exchange", "prefix", "tail", "transpose", "compact", "trim", "power_axis", "matrix_suffix", "matrix_chain", "mixed_chain"] = ""
    vector_wide_rotation: bool = field(default=False, repr=False)
    vector_dif_resident: bool = field(default=False, repr=False)
    vector_dif_wide: bool = field(default=False, repr=False)
    vector_dif_tile_hint: int = field(default=0, repr=False)
    vector_dif_hermitian_input: bool = field(default=False, repr=False)
    vector_dif_padded_prefix: int = 0
    vector_dif_plane_pitch: int = field(default=0, repr=False)
    vector_dif_batch_group: int = field(default=1, repr=False)
    vector_dif_previous_radix: int = field(default=0, repr=False)
    vector_dif_inverse_real: bool = field(default=False, repr=False)
    vector_hermitian_padded: bool = field(default=False, repr=False)
    vector_dif_flat_output: bool = field(default=False, repr=False)
    vector_dif_i32_compact: bool = field(default=False, repr=False)
    vector_dif_aligned_io: bool = field(default=False, repr=False)
    single_complex_fourstep: bool = field(default=False, repr=False)
    vector_dif_row_padding: int = field(default=0, repr=False)
    vector_dif_keep_bands: bool = field(default=False, repr=False)
    vector_dif_stacked: bool = field(default=False, repr=False)
    vector_dif_sample_group: int = field(default=0, repr=False)
    vector_dif_out_of_place_half: bool = field(default=False, repr=False)
    packed_vector_dif_boundary: bool = field(default=False, repr=False)
    frequency_tile: int = field(default=0, repr=False)
    matrix_dft: bool = field(default=False, repr=False)
    matrix_dft_wide_rows: bool = field(default=False, repr=False)
    matrix_dft_line: bool = field(default=False, repr=False)
    matrix_fourstep_stage: Literal["", "pack", "mix", "finish", "line", "write", "rotate", "short_axis"] = field(default="", repr=False)
    matrix_fourstep_persistent_edge: bool = field(default=False, repr=False)
    matrix_fourstep_wide_pack: bool = field(default=False, repr=False)
    matrix_fourstep_pack_group: int = field(default=4, repr=False)
    matrix_fourstep_tiled_mix: bool = field(default=False, repr=False)
    matrix_fourstep_line_tile: bool = field(default=False, repr=False)
    matrix_fourstep_wide_mix: bool = field(default=False, repr=False)
    matrix_fourstep_batch_group: int = field(default=1, repr=False)
    matrix_fourstep_direct_half_mix: bool = field(default=False, repr=False)
    matrix_fourstep_split_hermitian_input: bool = field(default=False, repr=False)
    matrix_fourstep_plane_accumulator: bool = field(default=False, repr=False)
    matrix_fourstep_half_rows: bool = field(default=False, repr=False)
    vector_axis_fft: bool = field(default=False, repr=False)
    vector_axis_planar: bool = field(default=False, repr=False)
    vector_structured_axis: bool = field(default=False, repr=False)
    vector_expanded_roots: bool = field(default=False, repr=False)
    vector_persistent_axis: bool = field(default=False, repr=False)
    vector_planar_scratch: bool = field(default=False, repr=False)
    vector_fourstep_full_sectors: bool = field(default=False, repr=False)
    n0: int = 0
    n1: int = 0
    n2: int = 0
    perm: str = ""
    conv_length: int = 0
    bluestein_chirp_table: bool = False
    bluestein_flat_finish_i32: bool = field(default=False, repr=False)
    bluestein_flat_complex_finish: bool = field(default=False, repr=False)
    bluestein_cyclic_finish_outer: int = field(default=0, repr=False)
    bluestein_middle: bool = field(default=False, repr=False)
    vector_real_boundary: bool = False
    vector_row_scratch: bool = field(default=False, repr=False)
    prime_io: Literal["complex", "real_forward", "real_inverse"] = "complex"
    prime_real_pair: bool = False
    prime_phase: Literal["both", "prepare", "finish"] = "both"
    apply_twiddle: bool = False
    batch_hint: int = 1
    single_outer_batch: bool = False
    packed_fourstep_axis: bool = False
    paired_real_fourstep: bool = False
    fused_packed_inverse_row: bool = False
    fused_packed_forward_col: bool = False
    resident_real_fourstep: bool = False
    aligned_complex_edge: bool = False
    fold_hermitian_rows: bool = False
    cooperative_register_budget: int = 0
    coalesced_fourstep: bool = False
    compact_fourstep: bool = False
    resident_stockham_pack: int = 0
    segmented_fourstep_row: bool = False
    io_layout: IoLayout = "contiguous"
    real_boundary: RealBoundary = "none"
    input_axis: AxisLayout | None = None
    output_axis: AxisLayout | None = None
    completion_signal: bool = False
    preflight_launch: bool = False
    tiled_transpose: bool = False
    volume_rotation: bool = False
    dense_volume_axis: bool = False
    volume_prime_axis: bool = False
    volume_strips: bool = False
    subwave_columns: bool = False
    real_plane_edge: bool = False
    mixed_plane_columns: bool = field(default=False, repr=False)
    vector_split_rotation: bool = field(default=False, repr=False)
    vector_table_rotation: bool = field(default=False, repr=False)
    tight_real_plane: bool = field(default=False, repr=False)
    tensor_real_forward: bool = False
    tensor_volume_plane: bool = False
    tensor_padded_real: bool = False
    disjoint_real_bands: bool = False
    disjoint_complex_bands: bool = False
    single_band_row: bool = False
    tensor_real_inverse: bool = field(default=False, repr=False)
    tensor_plane_columns: int = 0
    plane_prime_columns: bool = field(default=False, repr=False)
    natural_plane_row: bool = field(default=False, repr=False)
    compact_plane_axis: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.coalesced_fourstep and (
            self.kind != "leaf_c2c" or self.real_boundary != "none"
            or self.io_layout not in (*FOURSTEP_ROW_LAYOUTS, *FOURSTEP_COL_LAYOUTS,
                                      *FOURSTEP_COLUMN_SEGMENTS)
        ):
            raise ValueError("coalesced FourStep requires a FourStep leaf")
        if self.compact_fourstep and (
            not self.coalesced_fourstep or self.input_axis or self.output_axis
            or self.io_layout not in (*FOURSTEP_ROW_LAYOUTS, *FOURSTEP_COL_LAYOUTS)
        ):
            raise ValueError("compact FourStep requires an unpitched coalesced leaf")
        if self.segmented_fourstep_row and (
            not self.coalesced_fourstep or self.io_layout != "fourstep_row"
            or self.length != self.n1 or self.output_axis or self.input_axis
        ):
            raise ValueError("segmented FourStep requires a compact complex row")
        if self.io_layout in FOURSTEP_COLUMN_SEGMENTS and (
            not self.coalesced_fourstep or self.input_axis or self.output_axis
            or self.single_outer_batch or self.n1 < 2 or not 1 < self.length < self.n2
            or self.n2 % self.length
        ):
            raise ValueError("segmented column requires a proper divisor and compact complex endpoints")
        if self.bluestein_flat_complex_finish and (
            self.kind != "bluestein_finish" or self.prime_io != "complex" or self.input_axis
            or not _row_chirp_edge(self)
            or self.output_axis.row_pitch != self.length
            or self.output_axis.plane_pitch != self.output_axis.lines * self.length
        ):
            raise ValueError("flat complex chirp requires dense output rows")
        if self.bluestein_cyclic_finish_outer and (
            not self.bluestein_flat_complex_finish or self.bluestein_cyclic_finish_outer < 2
            or self.output_axis.lines % self.bluestein_cyclic_finish_outer
        ):
            raise ValueError("cyclic chirp output requires a whole number of volume slices")
        if self.matrix_dft_line and (not self.matrix_dft or self.input_axis or self.output_axis):
            raise ValueError("a matrix line projection requires contiguous endpoints")
        if self.kind == "stockham_stage" and self.vector_real_boundary and (
                not self.vector_dif_sample_group or self.n1 % 2 or
                (self.stage_span != 1 and self.stage_span * self.stage_radix != self.length)):
            raise ValueError("real matrix edges require an even first radix and a grouped endpoint")
        if self.vector_dif_sample_group and (
                not self.vector_dif_stacked or self.vector_dif_layout != "mixed_chain"
                or self.vector_dif_sample_group < 2):
            raise ValueError("sample grouping requires a stacked mixed transform")
        if self.single_complex_fourstep:
            matrix = self.kind == "direct_dft" and (
                self.matrix_fourstep_stage == "mix" and self.matrix_fourstep_direct_half_mix
                or self.matrix_fourstep_stage == "finish" and self.matrix_fourstep_plane_accumulator)
            dif = self.kind == "stockham_stage" and self.vector_dif_layout == "mixed_chain"
            if (self.batch_hint != 1 or self.real_boundary != "none" or self.packed_fourstep_axis
                    or not (matrix or dif) or self.vector_dif_batch_group != 1
                    or self.vector_dif_stacked or self.matrix_fourstep_batch_group != 1
                    or self.stockham_real or self.input_axis
                    or self.output_axis and (self.output_axis.lines != 1 or self.output_axis.transposed)):
                raise ValueError("single complex FourStep requires one dense complex transform")
        if self.vector_dif_layout and (
            self.kind != "stockham_stage" or self.vector_dif_layout not in (
                "sample", "exchange", "prefix", "tail", "transpose", "compact", "trim", "power_axis", "matrix_suffix", "matrix_chain", "mixed_chain")
            or (self.input_axis and self.input_axis.transposed and not self.vector_dif_padded_prefix)
            or (self.output_axis and self.output_axis.transposed and self.vector_dif_layout != "compact")
            or (self.stockham_real and self.direction != "forward")
        ):
            raise ValueError("vector DIF requires continuous lines and supports forward real edges")
        if self.vector_dif_keep_bands and (
            self.vector_dif_layout not in ("power_axis", "matrix_suffix")
            or self.stage_span <= 1 or not self.vector_dif_plane_pitch
            or not is_power_of_two(self.stage_span) or self.stage_radix <= 1
            or (self.vector_dif_layout == "matrix_suffix" and self.vector_dif_previous_radix <= 1)
        ):
            raise ValueError("retained digit bands require a planar power-of-two prefix")
        if (self.vector_dif_plane_pitch < 0 or not 1 <= self.vector_dif_batch_group <= 16
                or (self.vector_dif_plane_pitch and self.vector_dif_layout not in ("power_axis", "matrix_suffix", "matrix_chain", "mixed_chain"))
                or (self.vector_dif_row_padding and self.vector_dif_layout not in ("power_axis", "matrix_suffix"))
                or (self.vector_dif_previous_radix and self.vector_dif_layout not in ("matrix_suffix", "mixed_chain"))
                or (self.vector_dif_batch_group != 1 and not self.vector_dif_plane_pitch)):
            raise ValueError("invalid padded DIF workspace")
        axis = self.vector_dif_padded_prefix
        compact = self.vector_dif_layout == "compact"
        if self.vector_dif_hermitian_input and (
            self.vector_dif_layout != "sample" or self.stage_span != 1
            or self.direction != "inverse" or not self.vector_dif_padded_prefix
            or self.input_axis or self.stockham_real
        ):
            raise ValueError("Hermitian DIF input requires the first inverse sample tile")
        if (axis and (not self.vector_dif_layout or axis <= 1 or self.length % axis
                      or (self.input_axis and self.stage_span != 1)
                      or (self.output_axis and not compact) or self.stockham_real)
                or compact and not axis):
            raise ValueError("padded DIF requires a continuous complex axis exchange")
        if self.vector_dif_inverse_real and (not compact or not axis or self.direction != "inverse"):
            raise ValueError("real inverse DIF requires a padded inverse compact stage")
        if self.vector_hermitian_padded and (self.kind != "c2r_hermitian_expand"
                or self.input_axis or self.output_axis):
            raise ValueError("Hermitian expansion requires continuous scratch rows")
        if self.vector_dif_flat_output and not compact:
            raise ValueError("flat DIF compaction requires a compact output stage")
        if compact and self.output_axis:
            out = self.output_axis
            if (not out.transposed or out.inner_lines or out.row_pitch < out.lines
                    or (out.row_pitch != out.lines and out.row_pitch % (VECTOR_DIF_SECTOR_WORDS // 2))
                    or out.plane_pitch != out.row_pitch * self.length):
                raise ValueError("compact DIF requires a dense transposed output plane")
        if self.stockham_real and self.kind != "stockham_stage":
            raise ValueError("a Stockham real edge requires a global stage")
        if self.kind == "stockham_stage" and self.n1 and not self.vector_dif_layout and (
            self.n1 < 2 or self.n2 < 2 or self.n1 * self.n2 != self.length
            or self.stage_radix < 2 or self.stage_span < 1
            or self.n2 % (self.stage_radix * self.stage_span) or self.stockham_real
            or self.input_axis or self.output_axis
        ):
            raise ValueError("a split FourStep column requires a compatible Stockham stage")
        if self.tensor_real_forward and (self.kind != "fused_tensor" or self.direction != "forward"
                                         or self.n2 < 2):
            raise ValueError("compact real output requires a forward tensor")
        if self.tensor_padded_real and (not self.tensor_real_forward or self.n0):
            raise ValueError("padded real tensor input requires an independent plane")
        if self.tensor_real_inverse and (self.kind != "fused_tensor" or self.direction != "inverse"
                                         or self.n0 < 1 or self.n1 < 1 or self.n2 < 2):
            raise ValueError("compact Hermitian input requires an inverse volume tensor")
        interleaved = (self.n0 == 1 and self.tight_real_plane
                       and (self.tensor_real_inverse or self.tensor_real_forward))
        if self.tensor_plane_columns and (self.kind != "fused_tensor" or self.tensor_plane_columns < 2
                                          or not interleaved and (self.n0 or self.tensor_real_forward
                                                                  or self.tensor_real_inverse)):
            raise ValueError("pitched tensor planes require a complex matrix and multiple columns")
        if self.direction not in ("forward", "inverse"):
            raise ValueError(f"invalid direction: {self.direction}")
        if self.dtype not in ("complex64", "complex128"):
            raise ValueError(f"invalid dtype: {self.dtype}")
        if self.length <= 0:
            raise ValueError(f"invalid length: {self.length}")
        if self.single_band_row and (
            not (self.disjoint_complex_bands or self.disjoint_real_bands) or self.batch_hint != 1
        ):
            raise ValueError("a single band row requires a disjoint transform with batch one")
        if self.single_outer_batch and (
            self.io_layout == "contiguous" or not 0 < 2 * self.n1 * self.n2 < (1 << 31)
        ):
            raise ValueError("single outer batch requires a bounded FourStep tile")
        if self.aligned_complex_edge and (
            self.dtype != "complex128" or self.io_layout not in ("fourstep_hermitian_row", "fourstep_r2c_col")
        ):
            raise ValueError("aligned complex edge requires a direct FP64 spectrum layout")
        if self.fold_hermitian_rows and self.io_layout not in ("fourstep_hermitian_row", "fourstep_c2r_col"):
            raise ValueError("Hermitian row folding requires a direct inverse FourStep")
        if self.cooperative_register_budget < 0:
            raise ValueError("the cooperative register budget must be nonnegative")
        if self.kind == "transpose3d" and self.perm not in VALID_PERM_3D:
            raise ValueError(f"invalid 3D permutation: {self.perm!r}")
        if self.tiled_transpose:
            is_rotation = self.kind == "transpose3d" and self.perm in ("201", "120", "210")
            is_matrix = self.kind == "transpose2d" and self.n0 == 0
            if (not (is_rotation or is_matrix) or min(self.tensor_shape) <= 0
                    or math.prod(self.tensor_shape) != self.length):
                raise ValueError("tiled transpose requires a matrix or cyclic permutation with matching dimensions")

    @property
    def tensor_shape(self) -> tuple[int, ...]:
        return (self.n0, self.n1, self.n2) if self.n0 else (self.n1, self.n2)

    @property
    def prime_axis(self) -> int:
        if self.kind == "prime_direct":
            return next_power_of_two(self.length)
        if self.kind in ("prime_leaf", "prime_rader"):
            return self.conv_length
        return self.n2 if self.kind == "bluestein_pointwise_col" else self.n1

    def ct2d_split(self) -> tuple[int, int] | None:
        # One grid of columns has few independent waves to hide the cost
        # of a nested register permutation. Prefer two flat butterflies
        # at the same tile size, even if this requires a phase product.
        single_grid = self.io_layout == "fourstep_col" and self.batch_hint == self.n1
        return choose_ct2d_split(self.length, prefer_odd_pfa=not single_grid)

    @property
    def complex_bytes(self) -> int:
        return 16 if self.dtype == "complex128" else 8

    @property
    def real_dtype_str(self) -> str:
        return "tl.float64" if self.dtype == "complex128" else "tl.float32"

    @property
    def dtype_suffix(self) -> str:
        return "f64" if self.dtype == "complex128" else "f32"


@dataclass(frozen=True)
class OptimizationConfig:
    """Orthogonal optimization switches for the unified V2 Triton generator."""

    algorithm: AlgorithmMode = "stockham"
    exchange: ExchangeMode = "global_stage"
    io_mode: IoMode = "scalar"
    twiddle_mode: TwiddleMode = "compute"
    fourstep_twiddle: FourStepTwiddle = "compute"
    reuse_fourstep_table: bool = False
    reverse_fourstep_axis: Literal["none", "row", "column", "both"] = "none"
    batch_pack: int = 1
    block_size: int = 128
    tile_size: int = 16
    transpose_order: Literal["destination", "diagonal", "source"] = "destination"
    prime_natural_order: bool = False
    prime_digit_order: bool = False
    num_warps: int = 4
    num_stages: int = 1
    reorder_output_in_wave: bool = False
    wave_radix: int = 0
    use_pfa: bool = True  # Allow PFA when the axis factors are coprime.
    io_layout: IoLayout = "contiguous"
    real_boundary: RealBoundary = "none"
    inner_pack: int = 1
    smem_buffers: int = 2
    swizzle_smem: bool = False
    real_pair_exchange: Literal["smem", "wave"] = "smem"

    stage_radices: tuple[int, ...] = ()
    linear_smem: bool = False
    packed_smem: bool = False
    stripe_output: bool = False
    packed_register_exchange: bool = False

    def __post_init__(self) -> None:
        # JSON cache and CLI overrides represent tuples as arrays.
        object.__setattr__(self, "stage_radices", tuple(self.stage_radices))

    def uses_real_roots(self, spec: TransformSpec) -> bool:
        return self.real_boundary in ("packed_r2c", "packed_c2r") and self.algorithm != "thread_local" and (
            spec.dtype == "complex128" or self.twiddle_mode in ("table", "table_recurrence")
        )

    @property
    def leaf_pack(self) -> int:
        return self.batch_pack if self.io_layout == "contiguous" else self.inner_pack

    def pfa_active(self, spec: TransformSpec, caps: HardwareCapabilities | None = None) -> bool:
        if self.algorithm == "vector_axis":
            return self.use_pfa and not spec.conv_length and not is_power_of_two(spec.length)
        if spec.kind in PRIME_KERNELS:
            return False
        if self.algorithm == "coop_smem" and caps is not None:
            fused = self.io_layout != "contiguous" or self.real_boundary != "none"
            factors = self.stage_radices or cooperative_radices(
                spec.length, cooperative_radix_limit(caps, spec), fused=fused,
            )
            return cooperative_pfa_active(factors, self)
        split = spec.ct2d_split() if self.algorithm == "ct2d_register" else None
        return self.use_pfa and split is not None and math.gcd(*split) == 1

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for field in ("linear_smem", "packed_smem", "stripe_output", "packed_register_exchange"):
            if not result[field]:
                del result[field]
        if self.stage_radices:
            result["stage_radices"] = list(self.stage_radices)
        else:
            del result["stage_radices"]
        if not self.prime_digit_order:
            del result["prime_digit_order"]
        return result


def _clamp_warps(caps: HardwareCapabilities, wanted: int) -> int:
    legal = caps.legal_num_warps()
    for candidate in legal:
        if candidate >= wanted:
            return candidate
    return legal[-1]


def _independent_volume_columns(spec, cfg):
    # Column kernels compute both pitched addresses from each lane's
    # logical row. A strip can straddle a slice, including the extra
    # Hermitian bin, without changing the gather or the inverse pitch.
    src, dst = spec.input_axis, spec.output_axis
    return (spec.volume_strips and src and dst and src.transposed and dst.transposed
            and (cfg.algorithm == "stockham_reg" or
                 (cfg.algorithm == "wave_dif" and cfg.batch_pack > cfg.num_warps))
            and spec.real_boundary == "none")


def _short_pitched_stockham_real(caps, spec, cfg):
    # Pitched Stockham IO computes the plane and line for each lane.
    return (cfg.algorithm == "stockham_reg" and spec.input_axis and spec.output_axis
            and not spec.input_axis.transposed and spec.output_axis.transposed
            and caps.warp_size > 32 and not caps.supports_wave_gather and not caps.supports_tle_smem
            and spec.length <= 2 * caps.warp_size
            and spec.real_boundary == "packed_r2c_direct")


def fallback_config(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig:
    """Deterministic, 100% standard-Triton conservative configuration.

    Uses only portable ``tl.*`` operations (no fast_trig, no packed u64, no
    wave gather, no host twiddle tables). Guaranteed legal on every backend.
    """
    if spec.dtype == "complex128" and not caps.supports_fp64:
        raise ValueError("target hardware does not support FP64 complex128")

    warps = _clamp_warps(caps, 4 if caps.is_simt else 1)
    if spec.kind == "leaf_c2c":
        if spec.length > 256:
            raise ValueError("scalar fallback requires stockham_stage decomposition for length > 256")
        return OptimizationConfig(
            algorithm="direct",
            exchange="global_stage",
            io_mode="scalar",
            twiddle_mode="compute",
            batch_pack=1,
            block_size=min(256, max(16, next_power_of_two(spec.length))),
            num_warps=warps,
            num_stages=1,
        )

    if spec.kind == "stockham_stage":
        return OptimizationConfig(
            algorithm="stockham",
            exchange="global_stage",
            io_mode="scalar",
            twiddle_mode="compute",
            batch_pack=1,
            block_size=128 if caps.is_simt else 64,
            num_warps=warps,
            num_stages=1,
        )

    if spec.kind == "direct_dft":
        return OptimizationConfig(
            algorithm="direct",
            exchange="global_stage",
            io_mode="scalar",
            twiddle_mode="compute",
            batch_pack=1,
            block_size=max(16, next_power_of_two(spec.length)),
            num_warps=warps,
            num_stages=1,
        )

    if spec.kind in ("four_step_twiddle_transpose", "transpose2d", "transpose3d"):
        return OptimizationConfig(
            algorithm="stockham",
            exchange="global_stage",
            io_mode="scalar",
            twiddle_mode="compute",
            batch_pack=1,
            tile_size=16,
            block_size=16,
            num_warps=warps,
            num_stages=1,
        )

    # Pointwise / real / bluestein auxiliary kernels
    return OptimizationConfig(
        algorithm="stockham",
        exchange="global_stage",
        io_mode="scalar",
        twiddle_mode="compute",
        batch_pack=1,
        block_size=256 if caps.is_simt else 128,
        num_warps=warps,
        num_stages=1,
    )


def _vector_axis_config(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig:
    """Pack a group of complete lines, including the padding for an odd radix."""
    n, src, dst = spec.length, spec.input_axis, spec.output_axis
    power = n & -n
    odd = n // power
    packed = spec.real_boundary in ("packed_r2c", "packed_c2r")
    forward = spec.real_boundary in ("packed_r2c", "packed_r2c_direct")
    inverse = spec.real_boundary in ("packed_c2r", "c2r_direct")
    if (not vector_io_supported(caps, spec) or spec.kind != "leaf_c2c"
            or not spec.vector_axis_fft or spec.io_layout != "contiguous" or spec.completion_signal
            or not src or not dst or src.lines != dst.lines
            or src.inner_lines != dst.inner_lines or src.valid_inner_lines or dst.valid_inner_lines
            or spec.conv_length and (spec.real_boundary != "none" or n < VECTOR_DIF_SECTOR_WORDS
                                     or spec.conv_length != next_power_of_two(2 * n - 2))
            or not spec.conv_length and (power < VECTOR_DIF_SECTOR_WORDS
                                         or (odd != 1 and odd not in SUPPORTED_CODELET_RADICES))
            or not packed and spec.real_boundary not in ("none", "packed_r2c_direct", "c2r_direct")
            or packed and (n > vector_local_elements(caps, spec) // 2
                           or inverse and not _sliced_inverse_fits(caps, spec))
            or forward and (src.transposed or spec.direction != "forward")
            or inverse and (dst.transposed or spec.direction != "inverse")):
        raise ValueError("unsupported vector axis decomposition or layout")
    if src.inner_lines:
        # A split column FFT stores stage one as [sample, frequency, lane].
        # Stage two consumes that order and writes [high, low, lane].
        width = src.inner_lines
        if (spec.real_boundary != "none" or spec.conv_length or not src.transposed or not dst.transposed
                or width < VECTOR_DIF_SECTOR_WORDS or src.lines // width < 2
                or src.plane_pitch != dst.plane_pitch or src.plane_pitch != src.lines * n
                or src.row_pitch != src.lines or src.group_pitch != width
                or (dst.row_pitch, dst.group_pitch) not in ((width, width * n), (src.lines, width))
                or dst.group_pitch != width and odd != 1):
            raise ValueError("invalid split column pitches")
    else:
        full = 2 * n if packed else n
        for axis, width in ((src, full // 2 + 1 if inverse else full), (dst, full // 2 + 1 if forward else full)):
            rows, cols = (width, axis.lines) if axis.transposed else (axis.lines, width)
            if axis.row_pitch < cols or axis.plane_pitch < rows * axis.row_pitch:
                raise ValueError("vector axis pitches overlap")
    padded = spec.conv_length or next_power_of_two(n)
    capacity = vector_local_elements(caps, spec) // padded
    if capacity < 1:
        raise ValueError("vector axis exceeds local memory")
    pack = 1 << (min(capacity, next_power_of_two(src.inner_lines or src.lines)).bit_length() - 1)
    if src.inner_lines and min(pack, src.inner_lines) < VECTOR_DIF_SECTOR_WORDS:
        raise ValueError("split columns require a full sector")
    if spec.vector_axis_planar and (spec.real_boundary != "none" or spec.conv_length
            or src.inner_lines and src.inner_lines % VECTOR_DIF_SECTOR_WORDS
            or not src.inner_lines and src.transposed and (odd != 1 or not dst.transposed
                or src.row_pitch != src.lines or src.plane_pitch != n * src.lines
                or min(src.lines, pack) < VECTOR_DIF_SECTOR_WORDS)
            or not src.inner_lines and not src.transposed and (
                dst.transposed or dst.row_pitch != n or dst.plane_pitch != n * dst.lines)):
        raise ValueError("planar axis requires dense complex scratch")
    if packed and n == padded:
        edge = src if inverse else dst
        sector = 32 // spec.complex_bytes
        if not edge.transposed or min(pack, edge.lines) < sector or edge.row_pitch % sector or edge.lines % sector:
            raise ValueError("binary Nyquist tile requires full aligned sectors")
    # A short trailing digit turns the final butterfly into narrow slices.
    # Split the binary part to keep both sets of slices sector wide.
    trailing = pack * next_power_of_two(odd)
    first = power
    if spec.conv_length or trailing < VECTOR_DIF_SECTOR_WORDS:
        axis = spec.conv_length or power
        # Balance the actual transpose rectangle including independent
        # lines and odd digits. Retain one sector on the second axis.
        square = vector_ct_factors(padded * pack)[0]
        first = max(vector_ct_factors(axis)[0], min(axis // VECTOR_DIF_SECTOR_WORDS, square))
    # Replace the two planar gathers only when the final odd butterfly
    # needs at most that many phase multiplies and writes contiguous bands.
    bands = (not spec.conv_length and not src.inner_lines and spec.real_boundary == "none"
             and 0 < odd - 1 <= 2 and (
                 (first == power and pack >= VECTOR_DIF_SECTOR_WORDS and dst.transposed)
                 or (first < power and first >= VECTOR_DIF_SECTOR_WORDS and pack == 1 and not dst.transposed)))
    return OptimizationConfig(algorithm="vector_axis", exchange="register_permute", io_mode="vector_interleaved",
                              twiddle_mode="table", batch_pack=pack, tile_size=first, block_size=padded,
                              real_boundary=spec.real_boundary, use_pfa=not bands, num_warps=1, num_stages=1)


def _short_wave_real_pairs(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    """Reserve a full wave of complex values for each lane's live register bank."""
    return (caps.warp_size <= 32 and supports_axis_exchange(caps, spec)
            and caps.warp_size * spec.complex_bytes <= caps.register_file_bytes_per_thread)


def _validate_real_pair_axis(caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig) -> None:
    """Each physical Four-Step plane represents two independent odd real sequences."""
    row = spec.io_layout == "fourstep_row"
    inner = spec.n2 if row else spec.n1
    if (not supports_local_exchange(caps) or spec.dtype != "complex64"
            or spec.kind != "leaf_c2c" or spec.io_layout not in ("fourstep_row", "fourstep_col")
            or spec.length != (spec.n1 if row else spec.n2) or min(spec.n1, spec.n2) <= 1
            or (spec.n1 * spec.n2) % 2 == 0 or spec.batch_hint < inner or spec.batch_hint % inner
            or spec.input_axis or spec.output_axis or spec.coalesced_fourstep or spec.single_outer_batch
            or spec.real_boundary != "none" or spec.fold_hermitian_rows or spec.packed_fourstep_axis
            or spec.fused_packed_forward_col or spec.fused_packed_inverse_row or spec.completion_signal
            or cfg.io_layout != spec.io_layout or cfg.algorithm != "coop_smem" or cfg.exchange != "tle_smem"
            or cfg.io_mode != "packed_u64" or cfg.batch_pack != 1 or cfg.inner_pack < 2
            or not is_power_of_two(cfg.inner_pack) or cfg.inner_pack > inner or cfg.smem_buffers != 1
            or cfg.reverse_fourstep_axis != "none" or cfg.stripe_output or cfg.packed_smem):
        raise ValueError("paired real FourStep requires odd, unsegmented cooperative axes")
    # Reject nested butterflies and sparse grids. The mirror column keeps
    # both partners live, so each thread should own at most one strip.
    digits = cfg.stage_radices or cooperative_radices(
        spec.length, cooperative_radix_limit(caps, spec), fused=True)
    if (len(digits) != 2 or any(r not in SUPPORTED_CODELET_RADICES for r in digits)
            or next_power_of_two(spec.length // min(digits)) * cfg.inner_pack > cfg.num_warps * caps.warp_size
            or spec.batch_hint < 2 * cfg.inner_pack * caps.multiprocessor_count):
        raise ValueError("paired real FourStep needs dense single-bank butterfly groups")
    # A short wave with a full register bank uses indexed mirrors.
    # Smaller banks share a static tile and support both directions.
    static_pair = short_static_exchange(caps) and not _short_wave_real_pairs(caps, spec)
    if caps.warp_size <= 32 and not static_pair and (
            not _short_wave_real_pairs(caps, spec) or not caps.supports_wave_gather
            or spec.direction != "forward" or max(digits) > caps.warp_size or 2 * digits[-1] > caps.warp_size):
        raise ValueError("paired real FourStep needs room for both mirror partners")
    if not row and spec.direction == "forward":
        if (cfg.use_pfa or (caps.supports_wave_gather and (
                not is_power_of_two(caps.warp_size) or caps.warp_size % cfg.inner_pack
                or next_power_of_two(spec.n2 // digits[-1]) * cfg.inner_pack % caps.warp_size))):
            raise ValueError("paired real FourStep needs complete mirror groups in the final digit")


def validate_config(
    caps: HardwareCapabilities,
    spec: TransformSpec,
    cfg: OptimizationConfig,
) -> None:
    """Validate that ``cfg`` is strictly legal for ``(caps, spec)``."""
    for axis in (spec.input_axis, spec.output_axis):
        if axis and axis.slice_shift:
            extent = spec.length * axis.row_pitch if axis.transposed else spec.length * axis.lines
            if (spec.kind != "leaf_c2c" or cfg.io_layout != "contiguous" or cfg.real_boundary != "none"
                    or not spec.volume_strips or spec.volume_rotation or extent != axis.plane_pitch
                    or (not axis.transposed and spec.length != axis.row_pitch)):
                raise ValueError("shifted slices require dense complex volume strips")
        if not axis or not axis.real_pair_stride:
            continue
        if (spec.kind != "leaf_c2c" or spec.dtype != "complex64" or cfg.real_boundary != "none"
                or not ((caps.warp_size > 32 and prefers_axis_exchange(caps, spec))
                        or (_short_wave_real_pairs(caps, spec) and (not axis.transposed or spec.length <= caps.warp_size)))
                or axis.inner_lines or axis.valid_inner_lines or axis.real_pair_stride < 1):
            raise ValueError("incompatible paired real rows")
        if axis.transposed:
            if (cfg.algorithm != "thread_local" or cfg.io_layout != "contiguous" or spec.length % 2
                    or axis.row_pitch != 2 * axis.lines - 1 or axis.row_pitch != axis.real_pair_stride
                    or axis.plane_pitch != spec.length // 2 * axis.row_pitch):
                raise ValueError("paired rows require a dense half spectrum and register columns")
        elif (cfg.algorithm != "coop_smem" or axis.row_pitch != 2 * axis.real_pair_stride
              or axis.real_pair_stride < spec.n1 * spec.n2 or (spec.n1 * spec.n2) % 2 != 1
              or cfg.io_layout not in ("fourstep_row", "fourstep_col")):
            raise ValueError("unsupported long paired row boundary")
    if spec.dtype == "complex128" and not caps.supports_fp64:
        raise ValueError("complex128 requested on hardware without FP64 support")
    paired_prime = (spec.kind == "prime_leaf" and cfg.algorithm == "coop_smem"
                    and cfg.twiddle_mode == "table_recurrence")
    if cfg.packed_register_exchange and not paired_prime and not _packed_stockham_bank(caps, spec, cfg):
        raise ValueError("packed register exchange needs a compatible binary bank or one odd tail")
    if cfg.packed_smem and spec.kind == "prime_rader":
        if cfg != _resident_rader(caps, spec):
            raise ValueError("packed Rader exchange requires a resident complex convolution")
    elif cfg.packed_smem or cfg.stripe_output:
        if not (_can_tile_plane_access(caps, spec, cfg)
                or (not cfg.stripe_output and _can_pack_mixed_columns(caps, spec, cfg))):
            raise ValueError("packed or striped exchange requires an aligned binary plane tile")
        if cfg.stripe_output and (not spec.output_axis.transposed or not cfg.swizzle_smem
                                  or cfg.stage_radices[-1] >= max(cfg.stage_radices)):
            raise ValueError("output stripes need a shorter final radix on grouped columns")
    if spec.vector_axis_fft or cfg.algorithm == "vector_axis":
        if cfg != _vector_axis_config(caps, spec):
            raise ValueError("vector axis requires the resource-bounded tile")
        return
    if cfg.io_layout not in ("contiguous", *FOURSTEP_ROW_LAYOUTS, *FOURSTEP_COL_LAYOUTS,
                             *FOURSTEP_COLUMN_SEGMENTS):
        raise ValueError(f"invalid IO layout: {cfg.io_layout}")
    if (spec.disjoint_real_bands or spec.disjoint_complex_bands) and cfg.algorithm != "real_band":
        raise ValueError("disjoint real bands require their own launch grid")
    if cfg.real_boundary not in ("none", "packed_r2c", "packed_c2r", "packed_r2c_direct", "c2r_direct"):
        raise ValueError(f"invalid real boundary: {cfg.real_boundary}")
    if spec.input_axis or spec.output_axis:
        if spec.single_outer_batch:
            raise ValueError("pitched axes need a plane-aware grid")
        if ((spec.input_axis and cfg.io_layout in FOURSTEP_COL_LAYOUTS) or
                (spec.output_axis and cfg.io_layout in FOURSTEP_ROW_LAYOUTS)):
            raise ValueError("a FourStep pitch applies only to an external transform edge")
    if not is_power_of_two(cfg.inner_pack):
        raise ValueError(f"inner_pack must be a positive power of two, got {cfg.inner_pack}")
    if cfg.io_layout != "contiguous":
        axis = (spec.length if cfg.io_layout in FOURSTEP_COLUMN_SEGMENTS else
                spec.n1 if cfg.io_layout in FOURSTEP_ROW_LAYOUTS else spec.n2)
        if spec.kind != "leaf_c2c" or axis != spec.length or min(spec.n1, spec.n2) < 2:
            raise ValueError("a FourStep layout requires both dimensions and a matching leaf axis")
        if cfg.real_boundary != "none" or cfg.batch_pack != 1:
            raise ValueError("FourStep layouts cannot be combined with contiguous leaf packing")
        if cfg.io_layout in ("fourstep_real_row", "fourstep_r2c_col") and spec.direction != "forward":
            raise ValueError("real-input and half-spectrum output layouts require a forward FFT")
        if cfg.io_layout in ("fourstep_hermitian_row", "fourstep_c2r_col") and spec.direction != "inverse":
            raise ValueError("Hermitian input and real-output layouts require an inverse FFT")
    elif cfg.inner_pack != 1:
        raise ValueError("inner packing requires a FourStep axis")
    if spec.resident_real_fourstep and (
        spec.kind != "leaf_c2c" or cfg.io_layout != "contiguous" or spec.input_axis or spec.output_axis
        or spec.n1 * spec.n2 != spec.length or not is_power_of_two(spec.length)
        or spec.n2 != caps.warp_size // 4 or spec.n1 < 2 or not has_large_exchange_tiles(caps)
        or cfg.real_boundary != ("packed_r2c" if spec.direction == "forward" else "packed_c2r")
        or cfg.algorithm != "coop_smem" or cfg.smem_buffers != 2 or cfg.leaf_pack != 1
        or not cfg.stage_radices or cfg.stage_radices[-1] != spec.n2
        or math.prod(cfg.stage_radices[:-1]) != spec.n1 or cfg.io_mode != "packed_u64"
        or cfg.twiddle_mode not in ("table_recurrence", "fast_trig") or not cfg.swizzle_smem
    ):
        raise ValueError("resident real FourStep needs a packed shared row tile and one column codelet")
    if spec.paired_real_fourstep:
        _validate_real_pair_axis(caps, spec, cfg)
    if spec.fused_packed_forward_col and (
        not supports_local_exchange(caps) or spec.dtype != "complex64" or spec.kind != "leaf_c2c"
        or spec.direction != "forward" or not spec.packed_fourstep_axis or spec.n1 <= 0
        or spec.batch_hint < spec.n1 or spec.batch_hint % spec.n1 or spec.single_outer_batch
        or spec.input_axis or spec.output_axis or spec.real_boundary != "none" or spec.coalesced_fourstep
        or spec.io_layout != "fourstep_col" or cfg.io_layout != spec.io_layout or spec.length != spec.n2
        or spec.n1 < cfg.inner_pack or spec.n2 < 2
        or cfg.algorithm != "coop_smem" or cfg.exchange != "tle_smem" or cfg.io_mode != "packed_u64"
        or cfg.batch_pack != 1 or cfg.smem_buffers != 1 or cfg.reverse_fourstep_axis != "none"
        or cfg.use_pfa or cfg.stripe_output or cfg.packed_smem or not cfg.stage_radices
        or cfg.inner_pack < 2 or not is_power_of_two(cfg.inner_pack)
        or (caps.supports_wave_gather and (
            caps.warp_size % cfg.inner_pack or not is_power_of_two(caps.warp_size)
            or (next_power_of_two(spec.n2 // cfg.stage_radices[-1]) * cfg.inner_pack) % caps.warp_size
        ))
    ):
        raise ValueError("packed forward recovery requires paired FourStep columns within a wave")
    if (spec.volume_strips and spec.input_axis and spec.input_axis.transposed
            and cfg.algorithm == "coop_smem" and len(cfg.stage_radices) > 2
            and cfg.leaf_pack > 1 and prefers_local_axis(caps)
            and not caps.supports_grouped_volume_exchange):
        # A narrower pack alone is not a safety proof. Retain the original
        # strip planner's complete pack, wave count and digit order only.
        incumbent = _volume_strip_config(caps, spec, replace(cfg, batch_pack=1))
        if cfg != incumbent:
            raise ValueError("grouped volume exchange lacks target conformance")
    if cfg.linear_smem and not _can_linear_exchange(caps, spec, cfg):
        raise ValueError("linear exchange requires a complete binary producer bank")
    if spec.fused_packed_inverse_row and (
        cfg.io_layout != "fourstep_row" or not spec.packed_fourstep_axis or spec.direction != "inverse"
        or spec.input_axis or spec.output_axis or cfg.io_mode != "packed_u64"
        or not (caps.supports_fast_trig or (
            supports_local_exchange(caps) and spec.dtype == "complex64"
            and cfg.algorithm == "coop_smem" and cfg.exchange == "tle_smem"
            and cfg.twiddle_mode in ("table", "table_recurrence")
            and spec.n1 == spec.length and spec.n2 > 0 and spec.batch_hint % spec.n2 == 0
            and not spec.single_outer_batch and not spec.coalesced_fourstep
        ))
    ):
        raise ValueError("fused packed inverse requires a contiguous packed FourStep input")
    if cfg.real_boundary in ("packed_r2c_direct", "c2r_direct") and spec.length % 2:
        raise ValueError("full-length real input requires an even transform")
    if cfg.real_boundary != "none":
        direction = "inverse" if cfg.real_boundary in ("packed_c2r", "c2r_direct") else "forward"
        if spec.kind != "leaf_c2c" or spec.direction != direction:
            raise ValueError("packed real boundary requires a leaf with matching direction")
    if cfg.algorithm == "direct" and (cfg.io_layout != "contiguous" or cfg.real_boundary != "none"):
        raise ValueError("fused boundaries require a butterfly leaf")
    if cfg.num_warps not in caps.legal_num_warps():
        raise ValueError(
            f"illegal num_warps={cfg.num_warps} for legal_num_warps={caps.legal_num_warps()}"
        )
    rectangular = (spec.matrix_dft_line and spec.real_boundary == "none" and
                   spec.kind == "direct_dft" and spec.matrix_dft and caps.supports_matrix_unit and
                   cfg.tile_size <= min(128, next_power_of_two(2 * spec.length)) and
                   cfg.batch_pack <= 96 and cfg.tile_size % 16 == cfg.batch_pack % 16 == 0 and
                   (cfg.tile_size + cfg.batch_pack) * 256 * 4 <= caps.max_shared_memory_bytes)
    if cfg.batch_pack < 1 or not (rectangular or is_power_of_two(cfg.batch_pack)):
        raise ValueError(f"batch_pack must be a positive power of two, got {cfg.batch_pack}")
    if (spec.kind == "leaf_c2c" and spec.io_layout == "contiguous"
            and not _independent_volume_columns(spec, cfg)
            and not _short_pitched_stockham_real(caps, spec, cfg)
            and not (_compact_volume_store(spec) and cfg.algorithm in ("stockham_reg", "coop_smem"))
            and any(axis and axis.inner_lines % cfg.leaf_pack for axis in (spec.input_axis, spec.output_axis))):
        raise ValueError("leaf pack must divide the number of lines in each axis group")
    if cfg.block_size < 1 or not is_power_of_two(cfg.block_size):
        raise ValueError(f"block_size must be a positive power of two, got {cfg.block_size}")
    if cfg.tile_size < 1 or not (rectangular or is_power_of_two(cfg.tile_size)):
        raise ValueError(f"tile_size must be a positive power of two, got {cfg.tile_size}")
    if cfg.num_stages < 1:
        raise ValueError(f"num_stages must be positive, got {cfg.num_stages}")
    if cfg.prime_natural_order and (
        spec.kind != "prime_leaf" or cfg.algorithm != "dif_register" or cfg.batch_pack != 1
        or spec.prime_axis > MAX_POWER2_LEAF_LENGTH
    ):
        raise ValueError("natural-order prime DIF requires a single register transform")
    if cfg.prime_digit_order and (
        spec.kind not in ("prime_leaf", "prime_rader", *PRIME_AXES) or cfg.algorithm != "stockham_reg"
        or cfg.twiddle_mode != "table_recurrence" or spec.prime_phase != "both"
        or (spec.kind == "prime_leaf" and not (spec.input_axis and spec.output_axis))
    ):
        raise ValueError("digit-order convolution requires a pitched register transform")
    if cfg.transpose_order not in ("destination", "diagonal", "source"):
        raise ValueError("invalid cyclic transpose traversal")
    if spec.tiled_transpose and (
        (not caps.is_simt and (spec.kind != "transpose3d" or spec.perm not in ("120", "201")
                              or not vector_io_supported(caps, spec)))
        or cfg.tile_size not in ((16, 32, 64) if vector_io_supported(caps, spec) else (16, 32))
        or 2 * cfg.tile_size ** 2 * spec.complex_bytes > caps.max_shared_memory_bytes
        or (cfg.tile_size == 64 and 8 * cfg.tile_size ** 2 * spec.complex_bytes > caps.max_shared_memory_bytes)
    ):
        raise ValueError("cyclic transpose tile exceeds the shared-memory budget")
    if cfg.io_mode not in ("scalar", "packed_u64", "vector_interleaved", "interleaved_pair"):
        raise ValueError(f"invalid IO mode: {cfg.io_mode}")
    if cfg.io_mode == "interleaved_pair" and not _interleaved_pair_supported(caps, spec, cfg):
        raise ValueError("interleaved_pair requires a supported SIMT kernel")
    if spec.coalesced_fourstep and cfg != _coalesced_fourstep_config(caps, spec):
        raise ValueError("coalesced FourStep requires the register-budgeted configuration")
    if cfg.io_mode == "vector_interleaved" and (
        not vector_io_supported(caps, spec)
        or not (
            (spec.kind in (*VECTOR_CONVOLUTION_EDGES, *VECTOR_REAL_EDGES, "stockham_stage",
                           "transpose2d", "four_step_twiddle_transpose")
             and not (spec.input_axis or spec.output_axis))
            or bool(spec.vector_dif_layout)
            or spec.matrix_dft
            or bool(spec.matrix_fourstep_stage)
            or (spec.kind == "transpose3d" and spec.tiled_transpose)
            or (_row_chirp_edge(spec) and cfg.twiddle_mode == "table"
                and cfg.block_size <= vector_local_elements(caps, spec) // 2)
            or (cfg.twiddle_mode == "table" and cfg.batch_pack >= VECTOR_DIF_SECTOR_WORDS // 2
                and transposed_chirp_pack(spec) % cfg.batch_pack == 0)
            or (spec.kind in PACKED_FOURSTEP_BOUNDARIES
                and (spec.packed_vector_dif_boundary or
                     (spec.vector_real_boundary and spec.length % (2 * cfg.block_size) == 0))
                and not (spec.input_axis or spec.output_axis) and cfg.twiddle_mode == "table")
            or (spec.kind == "prime_direct" and (spec.prime_io == "complex" or cfg.algorithm == "dense_direct")
                and spec.input_axis is None and spec.output_axis is None)
            or (spec.kind == "leaf_c2c" and cfg.algorithm in ("dif_register", *VECTOR_LEAVES))
            or (spec.kind == "leaf_c2c" and cfg.algorithm == "ct2d_register"
                and spec.io_layout == "contiguous"
                and (not (spec.input_axis or spec.output_axis) or dense_vector_real_rows(spec))
                and cfg.leaf_pack * cfg.block_size <= vector_local_elements(caps, spec))
            or cfg.algorithm == "fused_tensor"
        )
    ):
        raise ValueError("vector_interleaved requires a supported FP32 vector FFT")
    if paired_prime and cfg not in _table_prime_tiles(caps, spec):
        raise ValueError("unsupported paired Stockham convolution tile")
    if cfg.stage_radices and not paired_prime and (
        (cfg.algorithm == "coop_smem" and (
            spec.kind != "leaf_c2c"
            or (cfg.exchange == "indexed_smem" and (
                not 2 <= len(cfg.stage_radices) <= 5
                or any(radix not in RESIDENT_STOCKHAM_RADICES for radix in cfg.stage_radices)
            ))
            or (cfg.exchange != "indexed_smem" and any(
                radix not in SUPPORTED_CODELET_RADICES or radix > cooperative_radix_limit(caps, spec)
                for radix in cfg.stage_radices
            ))
            or math.prod(cfg.stage_radices) != spec.length
        ))
        or cfg.algorithm not in ("stockham_reg", "coop_smem")
    ):
        raise ValueError("stage radices require a supported Stockham transform")
    if natural_bluestein_row(spec, cfg):
        if (not cfg.packed_register_exchange or cfg.twiddle_mode != "table_recurrence"
                or spec.prime_phase != "both" or spec.volume_prime_axis or caps.warp_size <= 32
                or max(cfg.stage_radices, default=0) > 8):
            raise ValueError("natural Bluestein rows require short packed register stages")
    elif cfg.algorithm == "stockham_reg" and not (spec.kind in ("leaf_c2c", "prime_leaf") or cfg.prime_digit_order):
        raise ValueError("register Stockham requires a leaf or prime convolution")
    if cfg.algorithm in ("dense_direct", "prefetched_direct") and spec.kind != "prime_direct":
        raise ValueError("dense DirectDFT requires a direct prime transform")
    if cfg.algorithm == "fused_tensor" and spec.kind != "fused_tensor":
        raise ValueError("fused_tensor requires a tensor specification")
    if cfg.io_mode == "packed_u64":
        if spec.dtype != "complex64":
            raise ValueError("packed_u64 IO is only legal for complex64")
        if not caps.supports_packed_u64_io:
            raise ValueError("packed_u64 IO requested on hardware without packed_u64 support")
        real_axis = _packed_scalar_axis(spec)
        if real_axis and (real_axis.transposed or real_axis.row_pitch % 2 or real_axis.plane_pitch % 2
                          or real_axis.group_pitch % 2):
            raise ValueError("packed real IO requires even contiguous scalar pairs")
    if cfg.twiddle_mode not in ("compute", "fast_trig", "recurrence", "table", "table_recurrence"):
        raise ValueError(f"invalid twiddle mode: {cfg.twiddle_mode}")
    if cfg.fourstep_twiddle not in ("compute", "fast_trig", "recurrence", "table"):
        raise ValueError(f"invalid FourStep twiddle mode: {cfg.fourstep_twiddle}")
    if cfg.reverse_fourstep_axis not in ("none", "row", "column", "both"):
        raise ValueError(f"invalid FourStep radix order: {cfg.reverse_fourstep_axis}")
    if cfg.fourstep_twiddle != "compute" and cfg.io_layout == "contiguous":
        raise ValueError("FourStep twiddles require a FourStep layout")
    if "fast_trig" in (cfg.twiddle_mode, cfg.fourstep_twiddle):
        if spec.dtype != "complex64":
            raise ValueError("fast_trig is only legal for complex64")
        if not caps.supports_fast_trig:
            raise ValueError("fast_trig requested on hardware without fast_trig support")

    if spec.kind in PACKED_FOURSTEP_BOUNDARIES:
        direction = "inverse" if spec.kind == "packed_c2r_preprocess" else "forward"
        if spec.direction != direction or spec.length % 2:
            raise ValueError("packed FourStep boundaries require an even length and matching direction")
        if paired_vector_windows(spec) and (spec.length % 4 or cfg.block_size > spec.length // 4):
            raise ValueError("paired packed windows require two disjoint input tiles")
        if cfg.twiddle_mode not in ("fast_trig", "table"):
            raise ValueError("packed FourStep boundaries require fast_trig or table phases")

    if cfg.twiddle_mode == "table_recurrence" and not paired_prime and not (
        (spec.kind == "leaf_c2c" and cfg.algorithm in ("coop_smem", "dif_register", *VECTOR_LEAVES))
        or (spec.kind in ("leaf_c2c", "prime_leaf", "prime_rader", *PRIME_AXES) and cfg.algorithm == "stockham_reg")
    ):
        raise ValueError("table_recurrence twiddles require a supported FFT leaf")
    if cfg.real_pair_exchange not in ("smem", "wave"):
        raise ValueError(f"invalid real pair exchange: {cfg.real_pair_exchange}")
    if cfg.real_pair_exchange == "wave" and (
        cfg.algorithm != "coop_smem" or cfg.real_boundary != "packed_r2c"
        or not caps.supports_wave_gather or not is_power_of_two(spec.length)
    ):
        raise ValueError("wave pairing requires power-of-two cooperative real output and wave gather")
    if cfg.exchange == "tle_smem" and (
        spec.kind not in ("leaf_c2c", *PRIME_KERNELS) or cfg.algorithm != "coop_smem"
    ) and not (spec.kind == "fused_tensor" and cfg in _simt_tensor_configs(caps, spec)):
        raise ValueError("tle_smem exchange requires a coop_smem leaf or a resident tensor")
    if spec.kind == "fused_tensor":
        if caps.is_simt:
            if (spec.input_axis or spec.output_axis or
                    cfg not in _simt_tensor_configs(caps, spec) and cfg not in _flat_tensor_configs(caps, spec)):
                raise ValueError("unsupported SIMT fused tensor layout or resource budget")
        elif (spec.input_axis or spec.output_axis or not vector_io_supported(caps, spec)
              or cfg not in _vector_tensor_configs(caps, spec)):
            raise ValueError("unsupported fused tensor shape, layout, or resource budget")
    elif spec.kind == "leaf_c2c":
        if spec.vector_planar_scratch and (
            cfg.algorithm != "vector_radix4" or not spec.vector_structured_axis or not spec.vector_expanded_roots
            or spec.bluestein_middle or spec.io_layout not in ("fourstep_row", "fourstep_col")
            or spec.batch_hint <= (spec.n2 if spec.io_layout == "fourstep_row" else spec.n1)
        ):
            raise ValueError("planar scratch requires paired batched vector axes")
        if spec.bluestein_middle and (
            cfg.algorithm != "vector_radix4" or not spec.vector_structured_axis or not spec.vector_expanded_roots
            or spec.direction != "inverse" or spec.io_layout != "fourstep_row" or spec.length != spec.n1
            or cfg.fourstep_twiddle != "table" or cfg.twiddle_mode != "table"
        ):
            raise ValueError("Bluestein middle pass requires paired expanded vector axes")
        if not caps.is_simt and is_power_of_two(spec.length) and spec.length > 1:
            if cfg.algorithm in ("dit_register", "ct2d_register"):
                raise ValueError("power-of-two vector blocks require the DIF register layout")
            if cfg.algorithm not in VECTOR_LEAVES and (
                cfg.twiddle_mode in ("table", "table_recurrence") or cfg.fourstep_twiddle != "compute"
            ):
                raise ValueError("power-of-two vector blocks require computed twiddles")
        if (short_static_exchange(caps) and spec.real_boundary == "packed_r2c"
                and cfg.algorithm in ("dit_register", "ct2d_register")):
            raise ValueError("this register layout requires indexed Hermitian exchange")
        if ((cfg.io_mode == "vector_interleaved" or cfg.algorithm in VECTOR_LEAVES)
                and cfg.leaf_pack * spec.length > vector_local_elements(caps, spec)):
            raise ValueError("vector pack exceeds the local-memory resource budget")
        if (vector_io_supported(caps, spec) and spec.io_layout == "contiguous"
                and cfg.algorithm in ("ct2d_register", "vector_ct2d")
                and cfg.leaf_pack > vector_ct_row_limit(caps, spec, cfg.algorithm)):
            raise ValueError("CT row pack exceeds the padded local-memory resource budget")
        if cfg.algorithm in VECTOR_LEAVES:
            if (
                not vector_io_supported(caps, spec) or cfg.exchange != "register_permute"
                or not is_power_of_two(spec.length) or spec.length < 2
                or cfg.twiddle_mode not in ("compute", "table", "table_recurrence")
            ):
                raise ValueError("unsupported vector leaf shape, twiddles, or resource budget")
            if (cfg.algorithm == "vector_radix4" and spec.real_boundary == "packed_c2r"
                    and dense_vector_real_rows(spec) and not _sliced_inverse_fits(caps, spec)):
                raise ValueError("sliced inverse row exceeds the local-memory resource budget")
            if cfg.algorithm == "vector_ct2d" and min(vector_ct_factors(spec.length)) < 2:
                raise ValueError("vector_ct2d requires two nontrivial power-of-two factors")
            if cfg.io_layout != "contiguous" and (
                cfg.io_layout not in ("fourstep_row", "fourstep_col")
                or not all(is_power_of_two(n) for n in (spec.n1, spec.n2))
                or spec.input_axis or spec.output_axis
                or cfg.leaf_pack > (spec.n2 if cfg.io_layout in FOURSTEP_ROW_LAYOUTS else spec.n1)
            ):
                raise ValueError("vector FourStep requires power-of-two contiguous complex endpoints")
        elif cfg.algorithm == "stockham_reg":
            _validate_stockham_register(caps, spec, cfg)
        elif cfg.algorithm == "thread_local":
            if cfg.exchange != "thread_local" or cfg.twiddle_mode != "compute":
                raise ValueError("thread_local requires thread_local exchange and compute twiddles")
            strided = (spec.input_axis and spec.output_axis and
                       spec.input_axis.transposed and spec.output_axis.transposed)
            if (spec.length > 16 or spec.length >= caps.warp_size) and not (
                spec.coalesced_fourstep or (strided and spec.length <= caps.warp_size and
                2 * spec.length * spec.complex_bytes <= 8 * caps.register_file_bytes_per_thread
                )
            ):
                raise ValueError("thread_local requires length <= 16 and shorter than a wave")
            if spec.length > 1 and not factorize_radices(spec.length):
                raise ValueError(f"thread_local cannot factorize length={spec.length}")
        elif cfg.algorithm == "coop_smem":
            explicit = cfg.exchange == "tle_smem" and caps.supports_tle_smem
            indexed = cfg.exchange == "indexed_smem" and spec.resident_stockham_pack > 0
            if not caps.is_simt or not (explicit or indexed):
                raise ValueError("cooperative Stockham requires a supported shared-memory exchange")
            factors = cooperative_stage_radices(caps, spec, cfg)
            if not factors:
                raise ValueError(f"coop_smem cannot factorize length={spec.length}")
            if not _qualified_volume_group(caps, spec, cfg.leaf_pack, factors):
                raise ValueError("grouped volume exchange lacks target conformance")
            if cfg.twiddle_mode not in ("compute", "fast_trig", "table", "table_recurrence"):
                raise ValueError("unsupported coop_smem twiddle mode")
            if cfg.smem_buffers not in (1, 2):
                raise ValueError("coop_smem requires one or two shared-memory buffers")
            swizzle_layout = is_power_of_two(spec.length) or (
                cfg.io_layout in FOURSTEP_ROW_LAYOUTS and len(factors) == 2
            )
            if cfg.swizzle_smem and not (caps.supports_smem_swizzle and swizzle_layout):
                raise ValueError("shared-memory swizzling requires a supported cooperative layout")
            if cfg.real_pair_exchange == "wave" and spec.length // factors[-1] > caps.warp_size:
                raise ValueError("real partners must fit in one wave")
            unpack = cfg.real_boundary == "packed_r2c" and cfg.real_pair_exchange == "smem"
            if cooperative_smem_bytes(spec, cfg.leaf_pack, len(factors) + unpack, cfg.smem_buffers) > caps.max_shared_memory_bytes:
                raise ValueError("coop_smem buffers exceed the device shared-memory budget")
        elif cfg.algorithm == "wave_dif":
            if not caps.is_simt or not caps.supports_wave_gather:
                raise ValueError("wave_dif requires SIMT hardware with supports_wave_gather=True")
            if cfg.exchange != "wave_gather":
                raise ValueError("wave_dif requires exchange='wave_gather'")
            radix = cfg.wave_radix or (spec.length // caps.warp_size)
            wide_codelet = radix == 2 * max(WAVE_LOCAL_RADICES) and cfg.wave_radix == radix
            mixed_plane = (spec.compact_plane_axis and radix in SUPPORTED_CODELET_RADICES and spec.length % radix == 0
                            and is_power_of_two(spec.length // radix))
            mixed_strip = (spec.volume_strips and spec.real_boundary in ("none", "packed_r2c_direct")
                           and spec.input_axis and spec.output_axis
                           and cfg.io_layout == "contiguous" and radix in SUPPORTED_CODELET_RADICES
                           and spec.length % radix == 0 and is_power_of_two(spec.length // radix))
            if not (mixed_plane or mixed_strip) and (
                    not is_power_of_two(spec.length) or (radix not in WAVE_LOCAL_RADICES and not wide_codelet)
                    or radix > spec.length):
                raise ValueError("wave_dif requires a binary lane FFT and a legal register radix")
            lanes = spec.length // radix
            independent_rows = (spec.io_layout == "contiguous"
                                and spec.real_boundary in ("none", "packed_r2c_direct", "c2r_direct")
                                and not spec.input_axis and not spec.output_axis and lanes == spec.length)
            subwave_tile = (
                ((spec.input_axis and spec.output_axis) or independent_rows)
                and caps.warp_size // 4 <= lanes < caps.warp_size
                and (lanes * cfg.leaf_pack == caps.warp_size * cfg.num_warps
                     or (independent_rows and cfg.leaf_pack == cfg.num_warps == 1))
            )
            if lanes != caps.warp_size and not subwave_tile:
                raise ValueError("wave_dif requires a full wave or a supported subwave layout")
        elif cfg.algorithm == "real_band":
            mode = "fast_trig" if caps.supports_fast_trig else "table"
            io = "packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io else "scalar"
            if (not real_band_factors(caps, spec) or cfg.num_warps != _complex_band_waves(caps, spec)
                    or cfg.batch_pack != 1 or cfg.wave_radix
                    or cfg.exchange != "wave_gather" or cfg.io_mode != io or cfg.twiddle_mode != mode):
                raise ValueError("invalid wave layout for disjoint output bands")
        elif cfg.algorithm == "dif_register":
            if not is_power_of_two(spec.length) or spec.length < 2 or spec.length > MAX_POWER2_LEAF_LENGTH:
                raise ValueError(
                    f"dif_register requires power-of-two length in [2, 4096], got {spec.length}"
                )
            if cfg.exchange != "register_permute":
                raise ValueError("dif_register requires exchange='register_permute'")
            if cfg.num_warps < _real_dif_min_warps(caps, spec, cfg):
                raise ValueError("packed real DIF exceeds its launched register budget")
        elif cfg.algorithm == "dit_register":
            if cfg.exchange != "register_permute":
                raise ValueError("dit_register requires exchange='register_permute'")
            if is_power_of_two(spec.length):
                if spec.length > MAX_POWER2_LEAF_LENGTH:
                    raise ValueError(f"dit_register power-of-two length exceeds 4096: {spec.length}")
            else:
                if cfg.twiddle_mode != "compute":
                    raise ValueError("mixed-radix register leaf requires twiddle_mode='compute'")
                factors = spec.factors or factorize_radices(spec.length)
                if not factors or math.prod(factors) != spec.length:
                    raise ValueError(f"dit_register cannot factorize length={spec.length}")
                if spec.length > MAX_THREAD_LOCAL_MIXED_LENGTH:
                    raise ValueError(
                        f"thread-local mixed-radix dit_register supports length <= 64, got {spec.length}"
                    )
        elif cfg.algorithm == "ct2d_register":
            if cfg.exchange != "register_permute":
                raise ValueError("ct2d_register requires exchange='register_permute'")
            if cfg.twiddle_mode not in ("compute", "table"):
                raise ValueError("ct2d_register requires compute or table twiddles")
            if spec.ct2d_split() is None:
                raise ValueError(f"ct2d_register cannot tile length={spec.length}")
        elif cfg.algorithm == "direct":
            if spec.length > 256:
                raise ValueError(f"direct leaf supports length <= 256, got {spec.length}")
        else:
            raise ValueError(f"unsupported algorithm {cfg.algorithm!r} for leaf_c2c")

    elif spec.kind in PRIME_KERNELS:
        _validate_prime_config(caps, spec, cfg)
    elif spec.kind == "stockham_stage":
        if spec.vector_dif_layout == "compact":
            return
        if spec.vector_dif_layout == "trim":
            if (not 0 < spec.n1 < spec.n2 or spec.n2 % (VECTOR_DIF_SECTOR_WORDS // 2)
                    or spec.input_axis or spec.output_axis):
                raise ValueError("DIF row trim requires aligned padded input and dense output")
            return
        if spec.vector_dif_layout == "transpose":
            if not 1 < spec.stage_span < spec.length or spec.length % spec.stage_span:
                raise ValueError("invalid vector DIF transpose extent")
            return
        if spec.vector_dif_layout == "mixed_chain":
            first, radix, prefix = spec.n1, spec.stage_radix, spec.stage_span
            previous = spec.vector_dif_previous_radix
            if spec.single_complex_fourstep:
                stride = next_power_of_two(first)
                rows = stride // 2 if prefix == 1 else next_power_of_two(radix)
                if (spec.n2 or cfg.tile_size != rows or prefix < 1
                        or prefix == 1 and not 64 < first < stride
                        or prefix > 1 and not 16 < radix <= 64
                        or prefix > 1 and stride % cfg.block_size
                        or previous and first + 1 == stride and 2 * cfg.block_size != stride
                        or previous and previous * first != prefix):
                    raise ValueError("invalid single complex DIF tile")
            if (not caps.supports_matrix_unit or not (17 if spec.vector_dif_stacked else 64) <= first <= 256
                    or first * 20 < 17 * next_power_of_two(first) or spec.length % first
                    or radix < 2 or spec.length % (prefix * radix)
                    or spec.vector_dif_plane_pitch != spec.length // first * next_power_of_two(first)
                    or prefix == 1 and (radix != first or previous or spec.n2 and not 2 <= spec.n2 <= 16)
                    or prefix > 1 and spec.n2 and (prefix not in (first, first * spec.n2)
                                    or (prefix == first and (radix != spec.n2
                                                              or radix // 2 + 1 > cfg.tile_size))
                                    or (prefix != first and (not previous or previous != spec.n2
                                                            or prefix * radix != spec.length)))
                    or prefix > 1 and (prefix % first or radix > 128 or previous and prefix % previous)
                    or prefix > 1 and radix > 16 and prefix * radix < spec.length and (previous or prefix != first)
                    or radix > 16 and prefix * radix == spec.length and previous < 2
                    or spec.input_axis or spec.output_axis or spec.stockham_real):
                raise ValueError("invalid mixed DIF chain")
            return
        if spec.vector_dif_layout == "matrix_chain":
            first, middle = spec.n1, spec.n2
            tail = spec.length // max(1, first * middle)
            if (not caps.supports_matrix_unit or not 16 <= first <= 256
                    or first % (VECTOR_DIF_SECTOR_WORDS // 2) or not 2 <= middle <= 128
                    or not 2 <= tail <= 128 or first * middle * tail != spec.length
                    or (spec.stage_span, spec.stage_radix) not in
                       ((1, first), (first, middle), (first * middle, tail))
                    or spec.vector_dif_plane_pitch != spec.length // first * (
                        next_power_of_two(first) if spec.batch_hint > 1 else vector_dif_align(first))
                    or spec.input_axis or spec.output_axis or spec.stockham_real):
                raise ValueError("invalid matrix DIF chain")
            return
        if spec.vector_dif_layout == "matrix_suffix":
            previous = spec.vector_dif_previous_radix
            split_mixed = (spec.vector_dif_keep_bands and spec.vector_dif_wide
                           and spec.stage_radix % (2 * VECTOR_DIF_SECTOR_WORDS) == 0
                           and cfg.tile_size == next_power_of_two(spec.stage_radix))
            if (not caps.supports_matrix_unit or spec.length != spec.stage_span * spec.stage_radix
                    or not 16 <= spec.stage_radix <= 128
                    or (previous == 1 and (spec.stage_radix % VECTOR_DIF_SECTOR_WORDS
                                           or cfg.tile_size != next_power_of_two(spec.stage_radix)))
                    or (spec.vector_dif_wide and (spec.vector_dif_row_padding or (
                        not split_mixed and (previous != 4 or cfg.tile_size != spec.stage_radix))))
                    or (previous != 1 and not split_mixed and not is_power_of_two(spec.stage_radix))
                    or previous < 1 or spec.stage_span % previous
                    or spec.stage_span // previous % cfg.block_size
                    or not 16 <= cfg.tile_size <= next_power_of_two(spec.stage_radix)
                    or spec.vector_dif_plane_pitch < spec.length
                    or spec.input_axis or spec.output_axis or spec.stockham_real):
                raise ValueError("invalid matrix DIF suffix")
            return
        if spec.vector_dif_layout == "power_axis":
            if (not is_power_of_two(spec.stage_span)
                    or not is_power_of_two(spec.stage_radix) or spec.stage_radix < 4
                    or (not is_power_of_two(spec.length) and (not spec.vector_dif_plane_pitch
                        or (spec.stage_span != 1 and not spec.vector_dif_keep_bands)
                        or cfg.block_size < VECTOR_DIF_SECTOR_WORDS
                        or spec.length % (cfg.block_size * spec.stage_radix)))
                    or spec.length % (spec.stage_span * spec.stage_radix)
                    or spec.input_axis or spec.output_axis or spec.vector_dif_padded_prefix
                    or spec.stockham_real or cfg.block_size * spec.stage_radix > spec.length
                    or (spec.vector_dif_plane_pitch and (
                        spec.vector_dif_plane_pitch < spec.length
                        or spec.vector_dif_plane_pitch % VECTOR_DIF_SECTOR_WORDS
                        or spec.stage_span * spec.stage_radix == spec.length))):
                raise ValueError("invalid vector power DIF axis")
            return
        if spec.stage_radix not in SUPPORTED_CODELET_RADICES:
            raise ValueError(f"unsupported stockham stage radix: {spec.stage_radix}")
        if spec.length % spec.stage_radix != 0:
            raise ValueError(f"length {spec.length} not divisible by radix {spec.stage_radix}")
        if spec.stage_span <= 0 or spec.length % (spec.stage_radix * spec.stage_span) != 0:
            raise ValueError(
                f"invalid stage_span={spec.stage_span} for length={spec.length}, radix={spec.stage_radix}"
            )
        if spec.vector_dif_layout == "exchange" and (
            spec.stage_span <= 1 or spec.length == spec.stage_span * spec.stage_radix
            or spec.input_axis or spec.output_axis or spec.stockham_real
        ):
            raise ValueError("fused DIF exchange requires an intermediate planar axis")
        if spec.vector_dif_layout == "tail":
            remaining = spec.length // (spec.stage_radix * spec.stage_span)
            if (spec.stage_span % VECTOR_DIF_SECTOR_WORDS or spec.stage_radix > 8
                    or not 2 <= remaining <= 8 or remaining not in SUPPORTED_CODELET_RADICES
                    or spec.input_axis or spec.output_axis or spec.vector_dif_padded_prefix
                    or spec.stockham_real or cfg.block_size < VECTOR_DIF_SECTOR_WORDS):
                raise ValueError("fused DIF tail requires two short codelets and aligned planar input")


def has_large_exchange_tiles(caps: HardwareCapabilities) -> bool:
    return (caps.warp_size == 32 and caps.supports_tle_smem and caps.supports_smem_swizzle
            and caps.supports_packed_u64_io and caps.max_shared_memory_bytes >= 8 * caps.warp_size**2 * 16)


def _table_prime_tiles(caps: HardwareCapabilities, spec: TransformSpec):
    """Mirror the two convolution sweeps and retain the product in registers."""
    # The middle dimension of stacked planes can read and write the
    # same strided bins. Keep each convolution local to its own line.
    src, dst = spec.input_axis, spec.output_axis
    pitched = (src and dst and src.transposed and dst.transposed
               and src.lines == dst.lines < spec.batch_hint and not (src.inner_lines or dst.inner_lines)
               and spec.prime_io == "complex" and caps.multiprocessor_count > 0
               and spec.batch_hint >= 4 * caps.multiprocessor_count)
    if (not prefers_axis_exchange(caps, spec) or spec.kind != "prime_leaf" or spec.prime_phase != "both"
            or spec.dtype != "complex64" or spec.prime_real_pair or spec.io_layout != "contiguous"
            or (not pitched and (spec.input_axis or spec.output_axis
                                 or spec.batch_hint >= caps.multiprocessor_count))):
        return
    n, wave = spec.prime_axis, caps.warp_size
    size = n * spec.complex_bytes
    wave_bytes = wave * caps.register_file_bytes_per_thread
    if (not is_power_of_two(n) or size < wave_bytes or 2 * size > caps.max_shared_memory_bytes
            or n > MAX_POWER2_LEAF_LENGTH):
        return
    limit = min(8, caps.register_file_bytes_per_thread // (2 * spec.complex_bytes))
    if limit < 4:
        return
    # A full final codelet avoids doubling the lane count at the spectral
    # product. Smaller convolutions can spread radix-four work over the
    # same minimum number of waves as a register-limited pair.
    wide = cooperative_radices(n, limit)
    small = cooperative_radices(n, 4)
    middle = (*wide[:-2], wide[-1], wide[-2]) if len(wide) > 1 else wide
    choices = (small, middle, wide) if size <= wave_bytes else (middle, wide, small)
    for factors in dict.fromkeys(choices):
        waves = _clamp_warps(caps, math.ceil(n / (wave * max(factors))))
        for count in dict.fromkeys((waves, 2 * waves)):
            if count not in caps.legal_num_warps() or 2 * size > count * wave_bytes:
                continue
            tile = OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=factors,
                block_size=n // min(factors), num_warps=count, smem_buffers=1, swizzle_smem=True,
            )
            # Offer the same codelets with a compiler-managed layout and
            # with an explicit shared tile for whole-plan comparisons.
            yield replace(tile, packed_register_exchange=True)
            yield tile


def prime_cooperative_radices(caps: HardwareCapabilities, spec: TransformSpec) -> tuple[int, ...]:
    limit = max(2, min(16, caps.register_file_bytes_per_thread // spec.complex_bytes))
    if spec.kind in PRIME_AXES and has_large_exchange_tiles(caps):
        # A full radix-16 butterfly leaves little room for the chirp and
        # mirrored inputs. Short axes can trade one exchange for occupancy.
        if spec.prime_axis <= 8 * caps.warp_size:
            limit = min(limit, 8)
        factors = cooperative_radices(spec.prime_axis, limit)
        # Put the widest butterfly next to the pointwise product, where
        # forward and inverse stages use the same lanes and roots.
        if spec.kind == "bluestein_pointwise_col" and spec.prime_axis > 8 * caps.warp_size:
            return factors[::-1]
        return factors
    factors = cooperative_radices(spec.prime_axis, limit, fused=spec.kind == "prime_rader")
    if (spec.kind == "prime_rader" and spec.dtype == "complex128" and spec.prime_io == "complex"
            and has_large_exchange_tiles(caps) and len(factors) >= 3):
        # Keep the largest codelet first and put binary exchanges ahead
        # of the remaining odd radices, shortening the strided stores.
        return (factors[0], *sorted(factors[1:], key=lambda r: not is_power_of_two(r)))
    return factors


def _vector_dense_direct_fits(caps: HardwareCapabilities, spec: TransformSpec, pack: int = 1) -> bool:
    # Budget the padded coefficient square and live vector tiles per row.
    if (spec.kind != "prime_direct" or not vector_io_supported(caps, spec)
            or spec.input_axis or spec.output_axis or pack not in (1, 2)):
        return False
    # Single complex rows can keep their input live while reducing successive
    # strips of the interleaved basis. Real transforms keep the full basis.
    strips = 2 if spec.prime_io == "complex" and pack == 1 else 1
    return pack * next_power_of_two(spec.length) ** 2 <= strips * vector_local_elements(caps, spec)


def _prime_direct_needs_gather_free(caps: HardwareCapabilities) -> bool:
    return caps.is_simt and caps.warp_size >= 64 and not caps.supports_wave_gather


def _volume_register_convolution(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig | None:
    """Amortize indexed IO across a digit-ordered convolution strip."""
    if (spec.volume_prime_axis and spec.kind == "prime_rader" and not caps.supports_tle_smem
            and is_power_of_two(spec.prime_axis) and spec.prime_io == "complex"
            and spec.input_axis and spec.output_axis and spec.input_axis.transposed and spec.output_axis.transposed
            and spec.prime_phase == "both" and caps.is_simt and caps.supports_packed_u64_io):
        axis_bytes = spec.prime_axis * spec.complex_bytes
        # Keep adjacent frequencies together at both convolution boundaries.
        # The pointwise product consumes the kernel in DIF digit order and
        # the inverse DIT returns to the original strip without a transpose.
        wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
        # Budget a codelet for DC, twiddle, and both permutation banks.
        # Each adjacent line needs a butterfly's worth of lanes, and the
        # live transform strips should occupy at most three register banks.
        factors = next((order for order in stockham_factor_orders(caps, spec)
                        if 4 * max(order) ** 2 * spec.complex_bytes <= wave_bytes), ())
        if not factors:
            return None
        bound = min(caps.warp_size // max(factors), 64 // spec.complex_bytes,
                    caps.max_shared_memory_bytes // (2 * axis_bytes),
                    max(caps.legal_num_warps()) * wave_bytes // (3 * axis_bytes),
                    spec.batch_hint // (2 * caps.multiprocessor_count),
                    spec.input_axis.lines, spec.output_axis.lines)
        pack = 1 << (max(1, bound).bit_length() - 1)
        if pack > 1:
            live = 3 * pack * axis_bytes
            warps = _clamp_warps(caps, math.ceil(live / wave_bytes))
            return OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", batch_pack=pack,
                io_mode="packed_u64" if spec.dtype == "complex64" else "scalar",
                twiddle_mode="table_recurrence", prime_digit_order=True, stage_radices=factors,
                num_warps=warps, block_size=pack * spec.prime_axis // min(factors),
            )
    return None


def _resident_rader(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig | None:
    """Fit a dense mixed convolution in one local tile, including lane padding."""
    if (spec.kind != "prime_rader" or spec.prime_io != "complex" or spec.dtype != "complex64"
            or spec.input_axis or spec.output_axis or spec.volume_prime_axis
            or not supports_local_exchange(caps) or caps.warp_size <= 32
            or spec.batch_hint < 2 or 2 * spec.batch_hint < caps.multiprocessor_count):
        return None
    axis = spec.prime_axis
    padded = next_power_of_two(axis)
    tile_bytes = padded * spec.complex_bytes
    if (padded <= MAX_POWER2_LEAF_LENGTH or not tile_bytes <= caps.max_shared_memory_bytes < 2 * tile_bytes):
        return None
    digits = prime_cooperative_radices(caps, spec)
    # Bound the unused part of the permutation by the shortest butterfly
    # strip. No lane should own more than two strips in either sweep.
    if not digits or padded - axis > axis // max(digits):
        return None
    warps = max(caps.legal_num_warps())
    threads = warps * caps.warp_size
    if (next_power_of_two(axis // min(digits)) > 2 * threads
            or 2 * tile_bytes > threads * caps.register_file_bytes_per_thread
            or max(digits) * spec.complex_bytes > caps.register_file_bytes_per_thread):
        return None
    return OptimizationConfig(
        algorithm="coop_smem", exchange="tle_smem", io_mode="packed_u64", twiddle_mode="table",
        num_warps=warps, batch_pack=1, smem_buffers=1, packed_smem=True,
    )


def _volume_rader_pack(caps: HardwareCapabilities, spec: TransformSpec) -> int:
    """Bound a strip of adjacent volume lines by residency and grid parallelism."""
    if not (spec.volume_prime_axis and spec.kind == "prime_rader" and spec.prime_io == "complex"
            and caps.is_simt and caps.supports_tle_smem and prime_cooperative_radices(caps, spec)
            and spec.input_axis and spec.input_axis.transposed
            and spec.output_axis and spec.output_axis.transposed):
        return 1
    tile = next_power_of_two(spec.prime_axis) * spec.complex_bytes
    limit = min(64 // spec.complex_bytes, caps.max_shared_memory_bytes // (2 * tile),
                caps.max_warps_per_block * caps.warp_size * caps.register_file_bytes_per_thread // (3 * tile),
                spec.batch_hint // (2 * caps.multiprocessor_count),
                spec.input_axis.lines, spec.output_axis.lines)
    return 1 << (max(1, limit).bit_length() - 1)


def _validate_prime_config(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> None:
    if spec.prime_io not in ("complex", "real_forward", "real_inverse"):
        raise ValueError("invalid prime transform boundary")
    if (spec.prime_io == "real_forward" and spec.direction != "forward") or (
        spec.prime_io == "real_inverse" and spec.direction != "inverse"
    ):
        raise ValueError("prime transform boundary requires a matching direction")
    direct = spec.kind == "prime_direct"
    if spec.prime_phase != "both" and (spec.kind != "prime_leaf"
            or spec.prime_phase not in ("prepare", "finish")
            or (spec.prime_io != "complex" and not spec.prime_real_pair)
            or spec.input_axis or spec.output_axis or cfg.algorithm != "stockham_reg"):
        raise ValueError("split prime leaves require one direction of a complex convolution")
    if spec.prime_real_pair and (spec.prime_io == "complex"
                                 or (spec.kind not in PRIME_AXES and spec.prime_phase == "both")
                                 or spec.input_axis or spec.output_axis):
        raise ValueError("paired Bluestein needs contiguous real transforms")
    if direct:
        if spec.length > PRIME_DIRECT_LIMIT:
            raise ValueError("prime DirectDFT exceeds the single-CTA bound")
    elif spec.kind == "prime_rader":
        if spec.conv_length != spec.length - 1 or spec.conv_length < 2:
            raise ValueError("Rader requires a convolution of length N - 1")
        if cfg.algorithm == "stockham_reg":
            if cfg != _volume_register_convolution(caps, spec):
                raise ValueError("register Rader requires a resident volume convolution")
        elif cfg.batch_pack > _volume_rader_pack(caps, spec) or cfg.algorithm != "coop_smem":
            raise ValueError("Rader pack exceeds the cooperative tile budget")
    else:
        if not is_power_of_two(spec.conv_length) or spec.conv_length < 2 * spec.length - 1:
            raise ValueError("invalid prime convolution length")
        if spec.kind in PRIME_AXES and (
            min(spec.n1, spec.n2) < 2 or not is_power_of_two(spec.n1)
            or not is_power_of_two(spec.n2) or spec.n1 * spec.n2 != spec.conv_length
        ):
            raise ValueError("invalid Bluestein FourStep decomposition")
        if spec.prime_axis > MAX_POWER2_LEAF_LENGTH and not (
            spec.kind == "prime_leaf" and spec.prime_phase != "both"
            and cfg.algorithm == "stockham_reg" and _wide_leaf_fits(caps, _stockham_axis(spec))
        ):
            raise ValueError("prime FFT axis exceeds the single-CTA bound")
    if spec.kind == "bluestein_pointwise_col" and cfg.algorithm == "wave_dif":
        radix = spec.prime_axis // caps.warp_size
        if (caps.supports_wave_gather and caps.supports_fast_trig and cfg.io_mode == "packed_u64"
                and cfg.exchange == "wave_gather" and cfg.twiddle_mode == "fast_trig"
                and radix in (1, 2, 4) and cfg.wave_radix == radix
                and cfg.batch_pack == cfg.num_warps and spec.n1 % cfg.batch_pack == 0
                and 3 * radix * spec.complex_bytes <= caps.register_file_bytes_per_thread):
            return
        raise PrimeCapacityError("invalid wave-local Bluestein column")
    if spec.kind == "bluestein_pointwise_col" and cfg.batch_pack != 1:
        wave_pack = (cfg.algorithm == "dif_register" and caps.warp_size >= 64
                     and caps.supports_wave_gather and cfg.io_mode == "packed_u64")
        if spec.n1 % cfg.batch_pack or not (cfg.prime_digit_order or wave_pack):
            raise ValueError("the pointwise CTA must own one complete column or an aligned group")
    elif spec.kind in PRIME_AXES and spec.n2 % cfg.batch_pack:
        raise ValueError("prime row packing must divide the FourStep row grid")
    choices = {("direct", "register_permute")} if direct else {
        ("dif_register", "register_permute"), ("coop_smem", "tle_smem")
    }
    if cfg.algorithm == "prefetched_direct":
        # One input window and two coefficient planes, plus pair gathers
        # and the complex accumulators for the independent rows.
        width = next_power_of_two(spec.length)
        elements = width * (next_power_of_two(spec.length // 2 + 1) + 5 * cfg.batch_pack)
        if (not direct or not vector_io_supported(caps, spec) or spec.prime_io != "complex"
                or spec.input_axis or spec.output_axis or spec.length < 3 or spec.length % 2 == 0
                or cfg.num_warps != 1 or cfg.io_mode != "vector_interleaved"
                or cfg.exchange != "register_permute" or cfg.twiddle_mode != "table"
                or cfg.batch_pack not in (1, 2, 4, 8)
                or elements * spec.complex_bytes > caps.max_shared_memory_bytes):
            raise PrimeCapacityError("prefetched pair tile exceeds the vector layout or memory budget")
        return
    if cfg.algorithm == "dense_direct" and not caps.is_simt:
        if (not _vector_dense_direct_fits(caps, spec, cfg.batch_pack) or cfg.num_warps != 1
                or cfg.io_mode != "vector_interleaved" or cfg.exchange != "register_permute"
                or cfg.twiddle_mode != "table" or cfg.reverse_fourstep_axis != "none"
                or cfg.reorder_output_in_wave or cfg.wave_radix):
            raise PrimeCapacityError("vector dense DirectDFT exceeds the layout or local memory budget")
        return
    if cfg.algorithm == "dense_direct":
        if (not caps.is_simt or cfg.batch_pack != 1 or cfg.twiddle_mode != "table"
                or ((spec.input_axis or spec.output_axis) and not _prime_direct_needs_gather_free(caps))):
            raise ValueError("dense DirectDFT requires one complete SIMT transform per CTA")
        choices.add(("dense_direct", "register_permute"))
    if direct and _prime_direct_needs_gather_free(caps) and cfg.algorithm == "direct" and cfg.twiddle_mode == "table":
        raise ValueError("table-based paired DirectDFT requires wave gather")
    if cfg.algorithm == "stockham_reg":
        _validate_stockham_register(caps, spec, cfg)
        choices.add(("stockham_reg", "register_permute"))
    if direct and spec.prime_io == "complex" and not caps.is_simt:
        phase_modes = ("table",) if cfg.io_mode == "vector_interleaved" else ("compute",)
    else:
        phase_modes = ("table", "compute") if direct and spec.dtype == "complex64" else ("table",)
    if cfg.algorithm == "stockham_reg":
        phase_modes = ("table", "table_recurrence", "recurrence")
    if spec.kind == "prime_leaf" and cfg.algorithm == "coop_smem" and cfg.stage_radices:
        phase_modes = ("table_recurrence",)
    if (cfg.algorithm, cfg.exchange) not in choices or cfg.twiddle_mode not in phase_modes:
        raise ValueError("invalid Prime FFT engine or phase representation")
    if cfg.reverse_fourstep_axis != "none" or cfg.reorder_output_in_wave or cfg.wave_radix:
        raise ValueError("prime kernels require the paired DIF/DIT layout")
    threads = caps.warp_size * cfg.num_warps
    axis = spec.prime_axis
    if direct:
        # Products are reduced across the input axis before any output is written.
        width = next_power_of_two(spec.length // 2 + 1)
        if cfg.algorithm == "dense_direct":
            register_bytes = 2 * next_power_of_two(spec.length) ** 2 * spec.complex_bytes
        elif cfg.io_mode == "vector_interleaved":
            if cfg.batch_pack != 1:
                raise ValueError("vector direct DFT requires one transform per block")
            register_bytes = 12 * axis * axis * spec.complex_bytes
        elif not caps.is_simt and spec.prime_io == "complex":
            if cfg.batch_pack != 1:
                raise ValueError("vector direct DFT requires one transform per block")
            register_bytes = 2 * next_power_of_two(spec.length) * spec.complex_bytes
        else:
            register_bytes = cfg.batch_pack * width * width * spec.complex_bytes * 2
        shared_bytes = cfg.batch_pack * axis * spec.complex_bytes
    elif cfg.algorithm == "coop_smem":
        if not caps.supports_tle_smem or not caps.is_simt or cfg.smem_buffers not in (1, 2):
            raise ValueError("prime cooperative FFTs require one or two CTA shared buffers")
        radix = max(cfg.stage_radices or prime_cooperative_radices(caps, spec))
        register_bytes = threads * radix * spec.complex_bytes
        shared_bytes = cfg.smem_buffers * cfg.batch_pack * next_power_of_two(axis) * spec.complex_bytes
    else:
        # DIF and inverse butterflies reuse the FFT tile. Each chirp or
        # spectrum multiply needs one more complex tile, consumed before
        # the next butterfly or coefficient load.
        shared_bytes = cfg.batch_pack * axis * spec.complex_bytes
        live_tiles = 3 if spec.kind == "bluestein_pointwise_col" and not cfg.prime_digit_order else 2
        register_bytes = live_tiles * shared_bytes
    register_budget = (caps.max_shared_memory_bytes if direct and not caps.is_simt and spec.prime_io == "complex"
                       else threads * caps.register_file_bytes_per_thread)
    if register_bytes > register_budget:
        raise PrimeCapacityError("prime kernel exceeds the CTA register budget")
    if shared_bytes > caps.max_shared_memory_bytes:
        raise PrimeCapacityError("prime kernel exceeds the CTA shared-memory budget")


class PrimeCapacityError(ValueError):
    """No single-CTA configuration fits this device."""


def _prime_prefers_cooperative(caps: HardwareCapabilities, length: int, complex_bytes: int) -> bool:
    return caps.supports_tle_smem and (
        caps.warp_size <= 32 or length * complex_bytes >
        2 * caps.warp_size * caps.register_file_bytes_per_thread
    )


def supports_sector_stockham(caps: HardwareCapabilities) -> bool:
    """Match the paired sector layout and radix-16 register budget in the router."""
    return (caps.warp_size == 32 and caps.supports_fp64 and caps.supports_fast_trig
            and caps.supports_wave_gather and caps.supports_tle_smem
            and caps.supports_smem_swizzle and caps.supports_packed_u64_io
            and caps.register_file_bytes_per_thread >= 16 * 16)


def _wide_register_only_exchange(caps: HardwareCapabilities) -> bool:
    return (caps.is_simt and caps.warp_size > 32 and not caps.supports_tle_smem
            and not caps.supports_wave_gather)


def _wide_prime_registers(
    caps: HardwareCapabilities, spec: TransformSpec, *, single_column: bool = False,
) -> OptimizationConfig | None:
    """Coalesce neighboring strided rows and reuse the DIF layout for the inverse."""
    wave = caps.warp_size
    # Count independent axis transforms across the batch. Two columns
    # with coefficients fit in a wave on short axes. For longer axes,
    # keep the shared layout if two radix-16 banks already fit per lane.
    bank = max(spec.n1, spec.n2) * spec.complex_bytes
    registers = caps.register_file_bytes_per_thread
    table_grid = (prefers_axis_exchange(caps, spec) and spec.dtype == "complex64"
                  and spec.conv_length * spec.complex_bytes > caps.max_shared_memory_bytes
                  and bank <= wave * registers
                  and (4 * bank <= wave * registers or registers < 2 * 16 * spec.complex_bytes)
                  and not (spec.input_axis or spec.output_axis))
    column = spec.kind == "bluestein_pointwise_col"
    # A single convolution can provide four independent CTAs per CU.
    # The register exchange adds layout barriers along the long axis.
    # Require at least one independent column per element of that axis
    # to hide the conversion cost across the grid.
    resident = (single_column and column and table_grid and wave > 32 and spec.batch_hint == 1
                and spec.n2 > 8 * wave and spec.n1 >= max(spec.n2, 4 * caps.multiprocessor_count)
                and not spec.volume_prime_axis)
    full = (spec.batch_hint >= 2
            and spec.batch_hint * min(spec.n1, spec.n2) >= 8 * caps.multiprocessor_count)
    if (spec.kind not in PRIME_AXES or not (table_grid or _wide_register_only_exchange(caps))
            or not caps.supports_packed_u64_io or min(spec.n1, spec.n2) < wave
            or not is_power_of_two(spec.prime_axis) or not (full or resident)):
        return None
    axis = spec.prime_axis
    size = axis * spec.complex_bytes
    wave_bytes = wave * caps.register_file_bytes_per_thread
    max_warps = min(8, max(caps.legal_num_warps()))
    # The digit-ordered inverse consumes the product directly. The chirp
    # and spectrum loads each need one temporary tile alongside the data.
    limit = min(caps.max_shared_memory_bytes // size, max_warps * wave_bytes // (2 * size))
    if column:
        limit = min(limit, spec.n1, max(1, wave * 8 // axis))
    else:
        limit = min(limit, spec.n2, 128 // spec.complex_bytes)
    if limit < 1:
        return None
    pack = 1 << (limit.bit_length() - 1)
    warps = _clamp_warps(caps, math.ceil(2 * size * pack / wave_bytes))
    io = "packed_u64" if spec.dtype == "complex64" else "interleaved_pair"
    if not column and spec.dtype == "complex128":
        # The native radix-four layout keeps adjacent pairs together
        # without transposing the wide operands into a second bank.
        return OptimizationConfig(
            algorithm="dif_register", exchange="register_permute", io_mode=io,
            twiddle_mode="table", num_warps=warps, batch_pack=pack,
        )
    radix = min(16 if axis > 8 * wave else 8, cooperative_register_budget(caps, spec) // spec.complex_bytes)
    if radix < 2:
        return None
    factors = cooperative_radices(axis, radix)
    if (column and axis >= 4 * wave) or axis > 8 * wave:
        factors = factors[::-1]
    # Short banks exchange a complex pair as a single integer. Give
    # the product one wave of radix-four lanes, the rows one sector.
    packed = table_grid and max(spec.n1, spec.n2) <= 2 * wave
    if packed:
        factors = cooperative_radices(axis, 4)
        pack = min(pack, 4 * wave // axis if column else 64 // spec.complex_bytes)
        warps = _clamp_warps(caps, math.ceil(pack * axis / (4 * wave)))
    return OptimizationConfig(
        algorithm="stockham_reg", exchange="register_permute", prime_digit_order=True,
        twiddle_mode="table_recurrence", stage_radices=factors, num_warps=warps, batch_pack=pack,
        io_mode=io, block_size=pack * axis // min(factors), packed_register_exchange=packed,
    )


def _stockham_prime_row(caps, spec):
    """Keep one contiguous sector of a long, unpitched convolution in a CTA."""
    if (spec.kind not in ("bluestein_prepare_row", "bluestein_finish_row")
            or spec.dtype != "complex64" or spec.prime_phase != "both"
            or spec.input_axis or spec.output_axis or spec.volume_prime_axis
            or caps.warp_size <= 32 or not prefers_axis_exchange(caps, spec)
            or not is_power_of_two(spec.n1) or not is_power_of_two(spec.n2)):
        return None
    axis, wave, word = spec.n1, caps.warp_size, spec.complex_bytes
    registers = caps.register_file_bytes_per_thread
    # Allow a data bank plus its coefficient bank. Keep the existing
    # layout on short axes or if two radix-16 banks already fit.
    if not 8 * wave <= axis <= MAX_POWER2_LEAF_LENGTH or not 2 * 8 * word <= registers < 2 * 16 * word:
        return None
    pack = 64 // word
    tile = pack * axis * word
    if spec.n2 < pack or tile > caps.max_shared_memory_bytes:
        return None
    warps = _clamp_warps(caps, math.ceil(2 * tile / (wave * registers)))
    if 2 * tile > warps * wave * registers:
        return None
    factors = cooperative_radices(axis, 8)
    # Finish with the widest butterfly. Its lanes then fit the
    # physical tile while emitting both the cross phase and the stores.
    factors = factors[1:] + factors[:1]
    return OptimizationConfig(
        algorithm="stockham_reg", exchange="register_permute", packed_register_exchange=True,
        twiddle_mode="table_recurrence", stage_radices=factors, num_warps=warps, batch_pack=pack,
        io_mode="packed_u64", block_size=pack * axis // min(factors),
    )


def _select_prime_config(
    caps: HardwareCapabilities, spec: TransformSpec, *, single_column: bool = False,
) -> OptimizationConfig:
    wide_registers = _wide_prime_registers(caps, spec, single_column=single_column)
    if wide_registers:
        return wide_registers
    if spec.prime_phase != "both":
        factors = stockham_factor_orders(caps, spec)
        if not factors:
            raise PrimeCapacityError("split prime leaf exceeds the CTA register budget")
        # The two separate kernels never hold both FFT directions.
        # Retain the transform and its coefficient tile, and let the
        # remaining waves start independent convolutions.
        warps = max(caps.legal_num_warps())
        if (caps.warp_size > 32 and caps.supports_wave_gather and caps.supports_tle_smem
                and spec.dtype == "complex64" and not (spec.input_axis or spec.output_axis)):
            footprint = 2 * spec.prime_axis * spec.complex_bytes
            warps = _clamp_warps(caps, math.ceil(footprint / (caps.warp_size * caps.register_file_bytes_per_thread)))
        cfg = OptimizationConfig(
            algorithm="stockham_reg", exchange="register_permute",
            io_mode="packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io else "scalar",
            twiddle_mode="table_recurrence", stage_radices=factors[0],
            num_warps=warps, block_size=spec.prime_axis // factors[0][0],
        )
        _validate_prime_config(caps, spec, cfg)
        return cfg
    if (spec.kind == "bluestein_pointwise_col" and caps.is_simt and caps.warp_size > 32
            and caps.supports_wave_gather and caps.supports_fast_trig and caps.supports_tle_smem
            and spec.dtype == "complex64" and caps.supports_packed_u64_io
            and caps.warp_size <= spec.prime_axis <= 4 * caps.warp_size
            and spec.batch_hint >= 2 * caps.multiprocessor_count):
        radix = spec.prime_axis // caps.warp_size
        for pack in reversed(caps.legal_num_warps()):
            if ((spec.n1 < 2 * caps.warp_size or pack * caps.warp_size <= 256)
                    and spec.n1 % pack == 0 and spec.n1 * spec.batch_hint >= 8 * pack * caps.multiprocessor_count
                    and 3 * radix * spec.complex_bytes <= caps.register_file_bytes_per_thread):
                return OptimizationConfig(
                    algorithm="wave_dif", exchange="wave_gather", io_mode="packed_u64",
                    twiddle_mode="fast_trig", wave_radix=radix, num_warps=pack, batch_pack=pack,
                    block_size=caps.warp_size * pack,
                )
    direct = spec.kind == "prime_direct"
    if _vector_dense_direct_fits(caps, spec):
        # Share the coefficient tile once the batch needs multiple waves.
        pair = spec.batch_hint > caps.multiprocessor_count and _vector_dense_direct_fits(caps, spec, 2)
        return OptimizationConfig(algorithm="dense_direct", exchange="register_permute",
                                  io_mode="vector_interleaved", twiddle_mode="table",
                                  num_warps=1, batch_pack=2 if pair else 1)
    wide = caps.warp_size
    if (direct and wide > 32 and caps.supports_wave_gather and caps.supports_packed_u64_io
            and spec.dtype == "complex64" and not (spec.input_axis or spec.output_axis)):
        width = next_power_of_two(spec.length)
        # Above half a wave the paired reduction spans multiple banks.
        # A single dense table needs no cross-bank gather, even for one
        # transform. Size the CTA for two live complex coefficient tiles.
        if width == wide:
            footprint = 2 * width * width * spec.complex_bytes
            warps = _clamp_warps(caps, math.ceil(footprint / (wide * caps.register_file_bytes_per_thread)))
        elif (width <= wide // 2 and width * width >= 8 * wide
              and spec.batch_hint >= 4 * caps.multiprocessor_count):
            entries_per_thread = 8 if spec.prime_io == "complex" else 4
            warps = _clamp_warps(caps, math.ceil(width * width / (wide * entries_per_thread)))
        else:
            warps = 0
        if warps:
            cfg = OptimizationConfig(algorithm="dense_direct", exchange="register_permute",
                                     io_mode="packed_u64", twiddle_mode="table", num_warps=warps)
            try:
                _validate_prime_config(caps, spec, cfg)
                return cfg
            except PrimeCapacityError:
                pass
    if direct and vector_io_supported(caps, spec) and spec.prime_io == "complex":
        # Keep independent tiles in flight while reusing the prefetched
        # coefficients across as many rows as the local memory permits.
        for pack in (8, 4, 2):
            if spec.batch_hint < pack * max(1, caps.multiprocessor_count // 8):
                continue
            cfg = OptimizationConfig(algorithm="prefetched_direct", exchange="register_permute",
                                     io_mode="vector_interleaved", twiddle_mode="table",
                                     num_warps=1, batch_pack=pack)
            try:
                _validate_prime_config(caps, spec, cfg)
            except PrimeCapacityError:
                continue
            return cfg
    if direct and _prime_direct_needs_gather_free(caps):
        io_mode = "packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io else "scalar"
        for count in caps.legal_num_warps():
            cfg = OptimizationConfig(algorithm="dense_direct", exchange="register_permute",
                                     io_mode=io_mode, twiddle_mode="table", num_warps=count, batch_pack=1)
            try:
                _validate_prime_config(caps, spec, cfg)
                return cfg
            except PrimeCapacityError:
                continue
        raise PrimeCapacityError("the gather-free DirectDFT exceeds the CTA register budget")
    short_real_inverse = (direct and spec.prime_io == "real_inverse" and spec.dtype == "complex64"
                          and not (spec.input_axis or spec.output_axis) and caps.warp_size > 32
                          and caps.supports_wave_gather and caps.supports_fast_trig
                          and caps.supports_packed_u64_io and caps.supports_tle_smem)
    packed = spec.kind in ("bluestein_prepare_row", "bluestein_finish_row") or (
        direct and not short_real_inverse and caps.is_simt
        and spec.batch_hint >= 4 * caps.multiprocessor_count
    )
    computed_direct = (
        direct and spec.prime_io == "complex" and (not caps.is_simt or (
            spec.dtype == "complex64" and caps.warp_size >= 2 * spec.prime_axis
        ))
    )
    parallel_table_direct = (
        direct and spec.dtype == "complex128" and spec.prime_io == "complex" and
        caps.is_simt and caps.warp_size < 2 * spec.prime_axis and
        spec.batch_hint <= caps.multiprocessor_count
    )
    rader = spec.kind == "prime_rader"
    if rader:
        if spec.preflight_launch and spec.prime_axis > MAX_POWER2_LEAF_LENGTH:
            tile = _resident_rader(caps, spec)
            if tile is None:
                raise PrimeCapacityError("prime permutation does not fit the resident exchange")
            return tile
        tile = _volume_register_convolution(caps, spec)
        if tile is not None:
            return tile
        bluestein_axis = next_power_of_two(2 * spec.length - 1)
        # Rader changes the boundary to indexed IO and exchanges mixed radices
        # in shared memory. Keep the binary leaf when its register tile fits.
        radices = prime_cooperative_radices(caps, spec)
        if not caps.is_simt or not caps.supports_tle_smem or not radices:
            raise PrimeCapacityError("Rader factors do not fit the cooperative register engine")
        # Prefer the shorter convolution on a populated grid when the
        # smooth axis needs fewer exchanges than the binary convolution.
        smooth_batch = (
            caps.supports_wave_gather and caps.supports_fast_trig and caps.supports_packed_u64_io
            and spec.dtype == "complex64" and not (spec.input_axis or spec.output_axis)
            and spec.batch_hint >= caps.multiprocessor_count
            and 2 * next_power_of_two(spec.prime_axis) <= bluestein_axis
            and len(radices) < bluestein_axis.bit_length() - 1
        )
        # Count the padded exchange tile. Indexed IO pays off when the
        # strip shares each permutation and at least halves the work.
        volume_pack = _volume_rader_pack(caps, spec)
        if volume_pack > 1 and 2 * next_power_of_two(spec.prime_axis) <= bluestein_axis:
            lanes = volume_pack * next_power_of_two(spec.prime_axis // min(radices))
            return OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", batch_pack=volume_pack,
                io_mode="packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io else "scalar",
                num_warps=_clamp_warps(caps, math.ceil(lanes / caps.warp_size)),
                smem_buffers=1, twiddle_mode="table",
            )
        if not smooth_batch and not _prime_prefers_cooperative(caps, bluestein_axis, spec.complex_bytes):
            raise PrimeCapacityError("the binary convolution fits the register FFT")
    prefer_cooperative = rader or (
        not direct and _prime_prefers_cooperative(caps, spec.prime_axis, spec.complex_bytes)
    )
    axis_bytes = spec.prime_axis * spec.complex_bytes
    # In the forward volume pass, the transposed store joins neighboring
    # lines. The inverse consumes the same strip from its input spectrum.
    inverse = spec.direction == "inverse"
    spectrum = spec.input_axis if inverse else spec.output_axis
    # Tile neighboring columns across a pair of small codelets. A
    # digit-major product lets the inverse consume the same two live
    # banks without materializing a natural-order convolution.
    if (spec.plane_prime_columns and spec.kind == "prime_leaf" and spec.prime_io == "complex"
            and spec.input_axis and spec.output_axis and spec.prime_phase == "both"
            and spec.dtype == "complex64" and caps.warp_size > 32
            and caps.supports_tle_smem and caps.supports_wave_gather and caps.supports_packed_u64_io
            and spec.batch_hint >= 4 * caps.multiprocessor_count and is_power_of_two(spec.prime_axis)
            and spec.prime_axis >= 8 * caps.warp_size):
        pack = 16 // spec.complex_bytes
        live = 2 * pack * axis_bytes
        wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
        waves = _clamp_warps(caps, math.ceil(live / wave_bytes))
        # A pair represents four live banks. If the single-axis
        # tile already fills a wave file, preserve the cooperative
        # convolution to avoid a cross-wave register transpose.
        if axis_bytes < wave_bytes and live <= min(caps.max_shared_memory_bytes, waves * wave_bytes):
            factors = cooperative_radices(spec.prime_axis, 128 // spec.complex_bytes)[::-1]
            return OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", batch_pack=pack,
                io_mode="packed_u64", twiddle_mode="table_recurrence", stage_radices=factors,
                prime_digit_order=True, num_warps=waves, block_size=pack * spec.prime_axis // min(factors),
            )
    if (spec.kind == "prime_leaf" and spec.input_axis and spec.output_axis
            and spec.prime_io == "complex" and spectrum.transposed
            and (inverse or (spec.input_axis.inner_lines and not spec.input_axis.transposed))
            and _wide_register_only_exchange(caps) and spec.batch_hint >= 4 * caps.multiprocessor_count
            and (spec.dtype == "complex128" or caps.supports_packed_u64_io)
            and cooperative_register_budget(caps, spec) >= 128
            and spec.prime_axis >= 8 * caps.warp_size and is_power_of_two(spec.prime_axis)):
        # Coalesce a 16-byte strip at the transposed edge. Start with the
        # smaller butterfly and keep the product in digit order, so that
        # the inverse reuses the same registers as the forward transform.
        pack = 16 // spec.complex_bytes
        tile = pack * axis_bytes
        wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
        warps = _clamp_warps(caps, math.ceil(2 * tile / wave_bytes))
        if (2 * tile <= min(caps.max_shared_memory_bytes, warps * wave_bytes)
                and (spectrum.inner_lines or spectrum.lines) % pack == 0):
            factors = cooperative_radices(spec.prime_axis, 128 // spec.complex_bytes)[::-1]
            return OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", batch_pack=pack,
                io_mode="packed_u64" if spec.dtype == "complex64" else "scalar",
                twiddle_mode="table_recurrence", stage_radices=factors, prime_digit_order=True,
                num_warps=warps, block_size=pack * spec.prime_axis // min(factors),
            )
    if (spec.kind == "prime_leaf" and spec.input_axis and spec.output_axis
            and spec.dtype == "complex64" and caps.supports_packed_u64_io
            and caps.warp_size > 32 and not caps.supports_tle_smem and not caps.supports_wave_gather
            and spec.batch_hint >= 4 * caps.multiprocessor_count):
        orders = stockham_factor_orders(caps, spec)
        wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
        pack = 1
        # Group adjacent frequency bins. Keep an inverse block with two
        # pitched endpoints within the smaller register budget.
        packed_forward = (spec.direction == "forward" and spec.input_axis.inner_lines > 0
                          and not spec.input_axis.transposed and spec.output_axis.transposed)
        packed_inverse = (spec.direction == "inverse" and spec.input_axis.transposed
                          and spec.output_axis.transposed)
        if packed_forward or packed_inverse:
            max_warps = max(caps.legal_num_warps())
            if packed_inverse:
                max_warps = min(8, max_warps)
            limit = min(32 // spec.complex_bytes, max_warps * wave_bytes // (3 * axis_bytes),
                        caps.max_shared_memory_bytes // axis_bytes,
                        spec.batch_hint // (2 * caps.multiprocessor_count))
            pack = 1 << (max(1, limit).bit_length() - 1)
            if packed_forward:
                pack = math.gcd(pack, spec.output_axis.inner_lines or spec.output_axis.lines)
        live = 3 * axis_bytes * pack
        warps = _clamp_warps(caps, math.ceil(live / wave_bytes))
        if orders and live <= warps * wave_bytes:
            order = orders[0]
            cfg = OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", io_mode="packed_u64",
                twiddle_mode="table_recurrence", num_warps=warps, batch_pack=pack,
                block_size=pack * spec.prime_axis // min(order), stage_radices=order, prime_digit_order=pack > 1,
            )
            _validate_prime_config(caps, spec, cfg)
            return cfg
    if (spec.kind == "prime_leaf" and spec.input_axis and spec.output_axis
            and supports_sector_stockham(caps) and spec.dtype == "complex64"
            and spec.prime_io == "complex"
            and spec.prime_axis > 16 * caps.warp_size
            and axis_bytes <= caps.max_shared_memory_bytes):
        factors = cooperative_radices(spec.prime_axis, 8)
        factors = (*factors[:-2], factors[-1], factors[-2])
        warps = _clamp_warps(caps, math.ceil(spec.prime_axis / (8 * caps.warp_size)))
        if 3 * axis_bytes <= warps * caps.warp_size * caps.register_file_bytes_per_thread:
            return OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", io_mode="packed_u64",
                twiddle_mode="table_recurrence", num_warps=warps, stage_radices=factors,
                block_size=spec.prime_axis // min(factors),
            )
    pitched_leaf = (
        spec.kind == "prime_leaf" and (spec.input_axis or spec.output_axis)
        and caps.warp_size >= 64 and caps.supports_tle_smem and caps.supports_fast_trig
        and spec.batch_hint >= 8 * caps.multiprocessor_count
        and axis_bytes >= caps.warp_size * caps.register_file_bytes_per_thread
        and 2 * axis_bytes <= caps.max_shared_memory_bytes
    )
    # Exchange the middle-axis convolution in shared memory on a dense
    # plane instead of keeping both butterfly directions live in registers.
    prefer_cooperative |= bool(pitched_leaf)
    populated_wide_grid = (
        caps.warp_size >= 64 and spec.batch_hint >= 2 * caps.multiprocessor_count
        and axis_bytes >= 2 * caps.warp_size * spec.complex_bytes
    )
    use_shared_for_exchange = (
        spec.kind in PRIME_AXES and not prefer_cooperative and caps.is_simt
        and caps.supports_tle_smem
        and (spec.prime_axis >= 8 * caps.warp_size or (packed and populated_wide_grid))
        and axis_bytes <= caps.max_shared_memory_bytes
    )
    # The fused axes exchange the complete tile at every radix. When a wave
    # holds several values per lane, keep those exchanges in shared memory.
    prefer_cooperative |= use_shared_for_exchange
    algorithm = "direct" if direct else "coop_smem" if prefer_cooperative else "dif_register"
    exchange = "tle_smem" if prefer_cooperative else "register_permute"
    packs = (4, 2, 1) if packed else (1,)
    if (spec.kind == "bluestein_pointwise_col" and not prefer_cooperative and populated_wide_grid
            and caps.supports_wave_gather and caps.supports_packed_u64_io):
        # Keep the forward FFT, spectral product, and inverse FFT register
        # tiles within one wave while reducing independent CTA submissions.
        resident = caps.warp_size * caps.register_file_bytes_per_thread // (3 * axis_bytes)
        grid = spec.n1 * spec.batch_hint // (8 * caps.multiprocessor_count)
        bound = max(1, min(resident, spec.n1, grid))
        pack = 1 << (bound.bit_length() - 1)
        # Two-column tiles do not amortize the inter-column layout
        # conversions on the three-register-tile pointwise kernel.
        packs = (pack, 1) if pack >= 4 else packs
    if packed and use_shared_for_exchange and 8 * axis_bytes <= caps.max_shared_memory_bytes:
        packs = (8, *packs)
        # Coalesce a 128-byte row segment with one packed load per sample.
        aligned_pack = 128 // spec.complex_bytes
        if (caps.supports_packed_u64_io and aligned_pack > 8 and populated_wide_grid
                and aligned_pack <= spec.n2
                and aligned_pack * axis_bytes <= caps.max_shared_memory_bytes):
            packs = (aligned_pack, *packs)
    for pack in packs:
        warps = caps.legal_num_warps()
        if prefer_cooperative:
            radices = prime_cooperative_radices(caps, spec)
            lanes = pack * next_power_of_two(spec.prime_axis // min(radices))
            if (spec.kind in ("prime_leaf", "prime_rader")
                    and spec.batch_hint >= 4 * caps.multiprocessor_count):
                # On a populated grid, size warps to the live tile's register
                # footprint so more independent prime transforms stay resident.
                min_threads = math.ceil(
                    pack * spec.prime_axis * spec.complex_bytes / caps.register_file_bytes_per_thread
                )
                wanted = max(2, min(4, next_power_of_two(max(1, math.ceil(min_threads / caps.warp_size)))))
            else:
                wanted = min(max(8, pack), next_power_of_two(max(1, lanes // caps.warp_size)))
            if has_large_exchange_tiles(caps) and spec.kind in PRIME_AXES:
                wanted = min(wanted, max(1, pack * spec.prime_axis // (max(radices) * caps.warp_size)))
            warps = tuple(sorted(warps, key=lambda w: (abs(w - wanted), w)))
        elif (spec.kind == "prime_leaf" and spec.dtype == "complex64" and caps.warp_size > 32
              and caps.supports_wave_gather and caps.supports_tle_smem
              and not (spec.input_axis or spec.output_axis) and pack == 1
              and spec.batch_hint >= caps.multiprocessor_count):
            # In an unsplit convolution input, spectrum, two butterflies
            # and output twiddles can overlap at the exchange.
            live = 5 * axis_bytes
            wanted = _clamp_warps(caps, math.ceil(live / (caps.warp_size * caps.register_file_bytes_per_thread)))
            warps = tuple(sorted(warps, key=lambda w: (w < wanted, abs(w - wanted))))
        elif computed_direct or parallel_table_direct:
            # Share the paired reductions across waves. For an exact complex
            # table, this also reduces that table's live registers per lane
            # when there are too few transforms to fill the device.
            width = next_power_of_two(spec.length // 2 + 1)
            wanted = min(4, next_power_of_two(max(1, pack * width * width // caps.warp_size)))
            warps = tuple(sorted(warps, key=lambda w: (abs(w - wanted), w)))
        # A second exchange tile can hide barriers on a sparse grid. On a
        # populated convolution grid it takes shared memory from other CTAs.
        use_ping_pong = (
            rader and
            spec.batch_hint <= caps.multiprocessor_count and
            2 * pack * next_power_of_two(spec.prime_axis) * spec.complex_bytes <= caps.max_shared_memory_bytes
        ) or (
            use_shared_for_exchange and not packed
            and spec.n1 * spec.batch_hint < 4 * caps.multiprocessor_count
            and 4 * axis_bytes <= caps.max_shared_memory_bytes
        )
        for count in warps:
            cfg = OptimizationConfig(
                algorithm=algorithm,
                exchange=exchange,
                io_mode="packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io else "scalar",
                twiddle_mode="compute" if computed_direct else "table",
                num_warps=count,
                batch_pack=pack,
                smem_buffers=2 if use_ping_pong or not prefer_cooperative else 1,
                swizzle_smem=prefer_cooperative,
            )
            if (spec.kind == "prime_leaf" and cfg.algorithm == "dif_register"
                    and 3 * spec.prime_axis * pack * spec.complex_bytes >
                    count * caps.warp_size * caps.register_file_bytes_per_thread
                    and count != warps[-1]):
                continue
            try:
                _validate_prime_config(caps, spec, cfg)
                return cfg
            except PrimeCapacityError:
                continue
    raise PrimeCapacityError("no legal single-CTA configuration for the prime kernel")


def _choose_batch_pack(
    caps: HardwareCapabilities,
    spec: TransformSpec,
    *,
    max_elements_per_block: int,
    max_pack: int = 16,
) -> int:
    """Choose power-of-two rows/CTA balancing register footprint vs device saturation."""
    budget_pack = max(1, max_elements_per_block // max(1, spec.length))
    # Do not pack so aggressively that the CTA grid under-fills the device MPs.
    small_transform = spec.length <= caps.warp_size * 2
    target_ctas = (
        max(1, (caps.multiprocessor_count + 3) // 4)
        if small_transform else caps.multiprocessor_count * 2
    )
    parallel_pack = max(1, spec.batch_hint // target_ctas)
    wanted = min(max_pack, budget_pack, max(1, parallel_pack))
    pack = 1
    while pack * 2 <= wanted:
        pack *= 2
    return pack


def _select_fused_cooperative(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    if not caps.is_simt or not caps.supports_tle_smem:
        return cfg
    factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
    # Split a single composite butterfly if its Hermitian mirror would
    # otherwise require an indexed register permutation.
    split_mirror = (len(factors) == 1 and short_static_exchange(caps)
                    and spec.real_boundary == "packed_r2c" and spec.length > 2)
    if split_mirror:
        factors = cooperative_radices(spec.length, spec.length - 1, fused=True)
    if len(factors) < 2:
        return cfg

    fourstep = spec.io_layout != "contiguous"
    lanes = max(next_power_of_two(spec.length // r) for r in factors)
    # Size the tile for two resident CTAs where possible. Live state grows
    # with the radix and the number of butterflies assigned to each thread.
    smem_per_fft = cooperative_smem_bytes(
        spec, 1, len(factors) + (spec.real_boundary == "packed_r2c"), 1,
    )
    if smem_per_fft > caps.max_shared_memory_bytes:
        return cfg
    wide_tile = fourstep and lanes > 128
    dense_power2 = (
        fourstep and spec.dtype == "complex64" and cfg.io_mode == "packed_u64"
        and caps.warp_size >= 64 and is_power_of_two(spec.length)
        and len(factors) == 2 and min(factors) >= caps.warp_size // 4
        and spec.batch_hint >= 8 * caps.multiprocessor_count
        and 8 * smem_per_fft <= caps.max_shared_memory_bytes
    )
    # A populated grid can cover a full cache line of interleaved complex
    # values per row even when the wider exchange admits one CTA per core.
    target_threads = min(256 if wide_tile or dense_power2 else 128, caps.max_threads_per_block)
    resident_ctas = 1 if dense_power2 else 2
    live_bytes = max(factors) * spec.complex_bytes
    register_budget = cooperative_register_budget(caps, spec)
    lane_capacity = max(1, register_budget // live_bytes)
    register_pack = target_threads * lane_capacity // lanes
    if wide_tile:
        # Different stages own the largest radix and the widest lane tile.
        # Bound each stage's live elements together for wide exchanges.
        tile_bytes = max(next_power_of_two(spec.length // r) * r for r in factors) * spec.complex_bytes
        register_pack = 2 * target_threads * register_budget // tile_bytes
    max_pack = min(
        8 if fourstep else 4,
        max(1, caps.max_shared_memory_bytes // (resident_ctas * smem_per_fft)),
        max(1, register_pack),
    )
    if fourstep:
        other = spec.n1 if spec.io_layout in FOURSTEP_COL_LAYOUTS else spec.n2
        max_pack = min(max_pack, next_power_of_two(other))
        grid_pack = max(1, spec.batch_hint // max(1, caps.multiprocessor_count // 2))
        if (spec.packed_fourstep_axis and spec.dtype == "complex128" and spec.single_outer_batch
                and caps.warp_size >= 64 and other >= caps.multiprocessor_count
                and live_bytes > 3 * caps.register_file_bytes_per_thread):
            # Give register-heavy sparse transforms more independent CTAs.
            grid_pack = min(grid_pack, max(1, other * 2 // (3 * caps.multiprocessor_count)))
        wanted = min(max_pack, grid_pack)
        pack = 1 << (wanted.bit_length() - 1)
    elif (spec.real_boundary == "packed_r2c" and caps.warp_size >= 64
          and spec.batch_hint < caps.multiprocessor_count
          and len(factors) == 2 and lanes <= caps.warp_size // 4):
        # Each short transform can occupy its own wave. Independent CTAs
        # distribute the final spectrum exchange across the sparse grid.
        pack = 1
    else:
        pack = _choose_batch_pack(
            caps, spec, max_elements_per_block=max_pack * spec.length, max_pack=max_pack,
        )
    work = lanes * pack
    wanted_warps = math.ceil(work / (lane_capacity * caps.warp_size))
    if wide_tile:
        wanted_warps = min(wanted_warps, target_threads // caps.warp_size)
    if spec.real_boundary == "packed_r2c" and is_power_of_two(spec.length):
        # The final spectrum exchange has one lane per frequency, rather
        # than one lane per butterfly. Give it a wider coalesced CTA.
        wanted_warps = max(wanted_warps, target_threads // caps.warp_size)
    return replace(
        cfg, algorithm="coop_smem", exchange="tle_smem", twiddle_mode="table_recurrence",
        stage_radices=factors if split_mirror else cfg.stage_radices,
        batch_pack=1 if fourstep else pack, inner_pack=pack if fourstep else 1,
        block_size=work, smem_buffers=1, num_warps=_clamp_warps(caps, wanted_warps),
        swizzle_smem=caps.supports_smem_swizzle and (
            is_power_of_two(spec.length)
            or (spec.io_layout in FOURSTEP_ROW_LAYOUTS and spec.dtype == "complex128"
                and caps.warp_size <= 32 and len(factors) == 2)
        ),
        wave_radix=0, reorder_output_in_wave=False,
    )


def _is_odd_prime(radix: int) -> bool:
    return radix > 2 and all(radix % d for d in range(2, math.isqrt(radix) + 1))


def _fourstep_register_tile_bytes(spec: TransformSpec, cfg: OptimizationConfig) -> int:
    if cfg.algorithm == "ct2d_register":
        split = spec.ct2d_split()
        if split is None:
            return 0
        a, b = split
        tile = next_power_of_two(a) * next_power_of_two(b)
        # Cross-axis phases, register exchange and the physical output edge
        # keep several tiles live. Nested mixed codelets need extra temporaries.
        nested = max(len(factorize_radices(a)), len(factorize_radices(b))) > 1
        return (4 if nested else 3) * tile * spec.complex_bytes
    return 0


def _fourstep_register_tile_fits(caps, spec, cfg):
    return (cfg.io_layout == "contiguous" or not caps.is_simt
            or cfg.inner_pack * _fourstep_register_tile_bytes(spec, cfg) <=
            cfg.num_warps * caps.warp_size * caps.register_file_bytes_per_thread)


def _fit_fourstep_register_tile(caps, spec, cfg):
    tile = _fourstep_register_tile_bytes(spec, cfg)
    if not caps.is_simt or not tile:
        return cfg
    wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
    max_pack = max(1, caps.max_warps_per_block * wave_bytes // tile)
    pack = min(cfg.inner_pack, 1 << (max_pack.bit_length() - 1))
    warps = _clamp_warps(caps, math.ceil(pack * tile / wave_bytes))
    return replace(cfg, inner_pack=pack, num_warps=max(cfg.num_warps, warps))


def _coalesced_fourstep_config(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig:
    # Put neighboring lines in the minor dimension of every codelet bank.
    # Count two padded exchange banks or the live butterfly banks, whichever
    # is larger. Nested codelets and CT phase loads need additional space.
    if not caps.is_simt or caps.warp_size <= 32 or caps.supports_wave_gather or caps.supports_tle_smem:
        raise ValueError("coalesced FourStep requires wide register exchange")
    segment = spec.io_layout in FOURSTEP_COLUMN_SEGMENTS
    split = spec.ct2d_split()
    direct = segment and spec.length in SUPPORTED_CODELET_RADICES
    if direct:
        lanes, live_per_line = 1, 4 * spec.length
    elif split:
        a, b = split
        pa, pb = map(next_power_of_two, split)
        nested = any(len(factorize_radices(axis)) > 1 for axis in split)
        live_per_line = max(2 * pa * pb, (3 if nested else 2) * max(a * pb, b * pa))
        if spec.compact_fourstep and a != b and all(_is_odd_prime(axis) for axis in split):
            # Two single-codelet coprime axes do not carry phase values
            # across the exchange. Count their populated complex values.
            live_per_line = 2 * spec.length
        if math.gcd(a, b) != 1:
            live_per_line += max(pa, pb)
        lanes = max(pa, pb)
    else:
        raise ValueError("coalesced FourStep leaf has no bounded local factorization")
    wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
    warps = max(w for w in caps.legal_num_warps() if w <= 4)
    lines_per_core = 1 if spec.compact_fourstep and spec.single_outer_batch else 2
    line_limit = spec.batch_hint // (lines_per_core * caps.multiprocessor_count)
    edge_limit = (spec.n1 if spec.io_layout in FOURSTEP_COL_LAYOUTS else spec.n2)
    if segment:
        edge_limit = max(1, 128 // lanes)
    else:
        edge_limit = min(edge_limit, 128 // spec.complex_bytes)
        if spec.compact_fourstep:
            edge_limit = min(edge_limit, 8)
    max_pack = min(edge_limit, max(1, line_limit), warps * wave_bytes // (live_per_line * spec.complex_bytes))
    if max_pack < 1:
        raise ValueError("coalesced FourStep exceeds the register budget")
    pack = 1 << (max_pack.bit_length() - 1)
    # Round up to legal wave groups, leaving the small line-only segments
    # enough lanes for their independent butterflies.
    needed = max(pack * lanes * 2 // caps.warp_size,
                 math.ceil(pack * live_per_line * spec.complex_bytes / wave_bytes))
    warps = min(w for w in caps.legal_num_warps() if w >= min(warps, needed))
    return OptimizationConfig(
        algorithm="thread_local" if direct else "ct2d_register",
        exchange="thread_local" if direct else "register_permute",
        io_mode="packed_u64" if caps.supports_packed_u64_io and spec.dtype == "complex64" else "interleaved_pair",
        twiddle_mode="compute" if direct else "table", io_layout=spec.io_layout,
        fourstep_twiddle="table" if spec.io_layout in FOURSTEP_ROW_LAYOUTS else "compute",
        inner_pack=pack, num_warps=warps, block_size=pack * lanes,
    )


def _select_binary_exchange(caps, spec, cfg):
    """Size cooperative FourStep tiles by the butterfly's live register bank."""
    wave = caps.warp_size
    row = cfg.io_layout == "fourstep_row"
    other = spec.n2 if row else spec.n1
    compact = max(spec.n1, spec.n2) <= 4 * wave and spec.batch_hint >= 8 * caps.multiprocessor_count
    large = min(spec.n1, spec.n2) >= 16 * wave and max(spec.n1, spec.n2) <= wave**2
    if compact and min(spec.n1, spec.n2) >= 2 * wave:
        radices = cooperative_radices(spec.length, 16)
        if not row:
            radices = radices[::-1]
        pack = 128 // spec.complex_bytes if row else 4
        warps = spec.length * pack // (max(radices) * wave)
    elif large and (spec.packed_fourstep_axis or spec.batch_hint > other):
        radices = cooperative_radices(spec.length, 16)[::-1]
        pack = 4 if row or spec.dtype == "complex64" else 2
        warps = spec.length * pack // (max(radices) * wave)
    else:
        return cfg
    if (warps not in caps.legal_num_warps() or pack > other
            or spec.length * pack * spec.complex_bytes > caps.max_shared_memory_bytes):
        return cfg
    return replace(cfg, stage_radices=radices, inner_pack=pack, num_warps=warps,
                   block_size=pack * spec.length // min(radices),
                   io_mode="interleaved_pair" if spec.dtype == "complex128" else cfg.io_mode)


def _balance_cooperative_stages(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    """Match the first exchange footprint to full transfer sectors."""
    if (cfg.algorithm == "stockham_reg" and _wide_register_only_exchange(caps)
            and spec.dtype == "complex128" and spec.io_layout == "fourstep_row"
            and is_power_of_two(spec.length) and is_power_of_two(spec.n2)
            and not (spec.input_axis or spec.output_axis or spec.completion_signal or spec.packed_fourstep_axis)
            and not spec.single_outer_batch and cfg.inner_pack > 1
            and spec.batch_hint >= 8 * cfg.inner_pack * caps.multiprocessor_count):
        # Amortize a phase seed over the adjacent transforms in the
        # register tile when dense grids saturate the table stream.
        return replace(cfg, fourstep_twiddle="recurrence")
    if (caps.warp_size > 32 and caps.supports_fast_trig and caps.supports_wave_gather
            and caps.supports_tle_smem and cfg.io_mode == "packed_u64"
            and spec.io_layout in ("fourstep_row", "fourstep_col")
            and not (spec.input_axis or spec.output_axis or spec.completion_signal
                     or spec.single_outer_batch or spec.packed_fourstep_axis)
            and cfg.algorithm in ("coop_smem", "stockham_reg") and spec.dtype == "complex64"):
        row = spec.io_layout == "fourstep_row"
        other = spec.n2 if row else spec.n1
        factors = cfg.stage_radices or cooperative_radices(
            spec.length, cooperative_radix_limit(caps, spec), fused=True)
        if (len(factors) == 2 and spec.batch_hint > other
                and spec.batch_hint >= 4 * cfg.inner_pack * caps.multiprocessor_count):
            # For two mixed digits of comparable length a second sector
            # consumes exchange storage without reducing the number of
            # strided transactions. The row can reuse the phase seed of
            # its neighbour while keeping the existing exchange tile.
            mixed = not (is_power_of_two(spec.length) or is_power_of_two(other))
            balanced = 2 * max(spec.length, other) <= 3 * min(spec.length, other)
            if mixed and balanced and cfg.algorithm == "coop_smem" and cfg.inner_pack > 1:
                limit = cooperative_radix_limit(caps, spec)
                peer = cooperative_radices(other, limit, fused=True)
                # Preserve narrower codelets and multi-stage peers. Their
                # exchange can exploit an extra independent line.
                if len(peer) == 2 and 2 * min(*peer, *factors) >= limit:
                    if row:
                        return replace(cfg, fourstep_twiddle="recurrence", reuse_fourstep_table=False)
                    return cfg
            # Move the wider butterfly to the store side when mixed rows
            # and columns both cross odd strides. The input then has
            # fewer live values while applying the cross-axis phase.
            if (cfg.algorithm == "coop_smem" and factors[0] > factors[1]
                    and not is_power_of_two(spec.length) and not is_power_of_two(other)):
                cfg = replace(cfg, reverse_fourstep_axis="row" if row else "column")
            # A full aligned sector can be distributed across independent
            # lanes. Limit the shared tile to one wave group's register
            # budget on mixed axes and retain the original pitch.
            pack = 128 // spec.complex_bytes
            lanes = next_power_of_two(max(factors))
            if not is_power_of_two(spec.length):
                while pack > 1 and lanes * pack > 4 * caps.warp_size:
                    pack //= 2
            warps = _clamp_warps(caps, math.ceil(pack * lanes / caps.warp_size))
            if (other % pack == 0 and pack > cfg.inner_pack
                    and spec.batch_hint >= 4 * pack * caps.multiprocessor_count
                    and pack * lanes <= warps * caps.warp_size
                    and pack * spec.length * spec.complex_bytes <= (
                        warps * caps.warp_size * cooperative_register_budget(caps, spec))
                    and cooperative_smem_bytes(spec, pack, len(factors), cfg.smem_buffers)
                    <= caps.max_shared_memory_bytes):
                cfg = replace(cfg, inner_pack=pack, block_size=lanes * pack, num_warps=warps)
        return cfg
    if (cfg.algorithm == "coop_smem" and cfg.exchange == "tle_smem" and not caps.supports_wave_gather
            and spec.dtype == "complex128" and spec.io_layout in ("fourstep_row", "fourstep_col")
            and not (spec.input_axis or spec.output_axis or spec.completion_signal)
            and spec.batch_hint >= 8 * caps.multiprocessor_count):
        # A fully populated mixed half-spectrum tile carries an extra
        # live pair. Keep the binary specialization for two dyadic axes.
        paired = (spec.packed_fourstep_axis and not spec.single_outer_batch
                  and not (is_power_of_two(spec.n1) and is_power_of_two(spec.n2)))
        # Two wide codelets may need more registers than a third, shorter
        # exchange. Keep at most two logical lanes per thread so a short
        # last stage can reuse the same warp without inflating the block.
        factors = cfg.stage_radices or cooperative_radices(
            spec.length, cooperative_radix_limit(caps, spec), fused=True)
        budget = 2 * cooperative_register_budget(caps, spec) // spec.complex_bytes
        limit = min(budget, max(factors) // 2) if paired and len(factors) == 2 else budget
        if ((paired or not is_power_of_two(spec.length)) and limit >= 2 and len(factors) == 2
                and min(factors) > limit // 2 and max(factors) > limit):
            narrow = cooperative_radices(spec.length, limit, fused=True)
            # If all codelets are small, give each lane its own
            # butterfly. The extra exchange stays within the live budget
            # and avoids reloading one wide odd codelet on each thread.
            distributed = (paired and len(narrow) == 4 and min(narrow) > 2
                           and max(narrow) <= budget // 2 and spec.length % 2 != 0)
            if not distributed and len(narrow) > 3 and limit < budget < max(factors):
                narrow = cooperative_radices(spec.length, budget, fused=True)
            if len(narrow) == 3 or distributed:
                if not distributed and (paired or (spec.packed_fourstep_axis and 2 * narrow[-1] <= narrow[0])):
                    # Use the widest lane bank for the intermediate exchange.
                    # The narrower final bank is cheaper to write out.
                    narrow = narrow[0], narrow[2], narrow[1]
                pack = cfg.inner_pack
                lanes = next_power_of_two(spec.length // min(narrow))
                width = next_power_of_two(spec.length // max(narrow))
                threads = lanes if distributed else max(lanes // 2, width)
                if paired:
                    wave_limit = 8 if distributed else 4
                    while pack > 1 and pack * threads > wave_limit * caps.warp_size:
                        pack //= 2
                warps = _clamp_warps(caps, math.ceil(pack * threads / caps.warp_size))
                while pack > 1 and pack * threads > warps * caps.warp_size:
                    pack //= 2
                if (pack * threads <= warps * caps.warp_size and
                        cooperative_smem_bytes(spec, pack, len(narrow), 1) <= caps.max_shared_memory_bytes):
                    return replace(cfg, stage_radices=narrow, block_size=pack * lanes, num_warps=warps,
                                   inner_pack=pack, reverse_fourstep_axis="none", smem_buffers=1,
                                   swizzle_smem=False, reuse_fourstep_table=False, use_pfa=False)
    if (cfg.algorithm == "coop_smem" and caps.warp_size > 32 and caps.supports_tle_smem
            and not caps.supports_fast_trig and not spec.packed_fourstep_axis
            and not (spec.input_axis or spec.output_axis or spec.completion_signal)
            and spec.io_layout in ("fourstep_row", "fourstep_col")):
        # A full set of cross phases competes with the input stream even
        # for one plane. Amortize the root load over neighboring butterflies
        # when the table is much larger than the local working set.
        row = spec.io_layout == "fourstep_row"
        other = spec.n2 if row else spec.n1
        one = spec.batch_hint == other
        footprint = spec.length * other * spec.complex_bytes
        # On a short binary row, the table already streams through the
        # same contiguous lanes as the local butterfly. Keep those loads
        # when the other axis is longer and there is only one plane.
        narrow_row = is_power_of_two(spec.length) and spec.length < other
        if (row and cfg.fourstep_twiddle == "table" and cfg.inner_pack > 1
                and ((one and not narrow_row and footprint >= 64 * caps.max_shared_memory_bytes)
                     or (not one and spec.dtype == "complex128" and is_power_of_two(spec.length)
                         and spec.batch_hint >= 8 * cfg.inner_pack * caps.multiprocessor_count
                         and footprint >= 16 * caps.max_shared_memory_bytes))):
            cfg = replace(cfg, fourstep_twiddle="recurrence", reuse_fourstep_table=False)
        # For skewed radix pairs, begin with the shorter butterfly.
        factors = cfg.stage_radices or cooperative_radices(
            spec.length, cooperative_radix_limit(caps, spec), fused=True)
        if (not one and len(factors) == 2 and spec.dtype == "complex128"
                and factors[0] >= 2 * factors[1] and is_power_of_two(other)
                and spec.batch_hint >= 8 * cfg.inner_pack * caps.multiprocessor_count):
            cfg = replace(cfg, reverse_fourstep_axis="row" if row else "column")
        return cfg
    if (cfg.algorithm != "coop_smem" or not supports_sector_stockham(caps)
            or spec.input_axis or spec.output_axis or spec.completion_signal
            or spec.io_layout not in ("fourstep_row", "fourstep_col")):
        return cfg
    if spec.dtype == "complex128" and has_large_exchange_tiles(caps):
        row = spec.io_layout == "fourstep_row"
        other = spec.n2 if row else spec.n1
        dense = spec.batch_hint >= 4 * cfg.inner_pack * caps.multiprocessor_count
        short = min(spec.n1, spec.n2)
        long = max(spec.n1, spec.n2)
        if (spec.packed_fourstep_axis and dense and is_power_of_two(short)
                and long == 2 * short and 4 * caps.warp_size <= short
                and cfg.inner_pack * spec.complex_bytes >= 128
                and cfg.num_warps // 2 in caps.legal_num_warps()):
            # A half spectrum consumes an additional register pair. Use
            # two narrow sectors in place of a single wide exchange.
            cfg = replace(cfg, inner_pack=cfg.inner_pack // 2,
                          num_warps=cfg.num_warps // 2, block_size=cfg.block_size // 2)
            if row:
                cfg = replace(cfg, fourstep_twiddle="recurrence", reuse_fourstep_table=False)
            return cfg
        factors = cfg.stage_radices or cooperative_radices(
            spec.length, cooperative_radix_limit(caps, spec), fused=True)
        mixed = not (is_power_of_two(spec.length) or is_power_of_two(other))
        if (mixed and len(factors) == 2 and min(factors) * spec.complex_bytes > caps.register_file_bytes_per_thread
                and 2 * long <= 3 * short):
            # A single row with comparable non-binary digits has a
            # naturally skewed transfer stride. The column projection can
            # consume the shorter digit first on full or paired grids.
            if (row and not spec.packed_fourstep_axis and spec.batch_hint == other
                    and 4 * max(factors) <= 5 * min(factors)):
                return replace(cfg, swizzle_smem=False)
            if not row and (dense or spec.packed_fourstep_axis) and factors[0] > factors[1]:
                return replace(cfg, reverse_fourstep_axis="column")
    if spec.packed_fourstep_axis:
        # A short, packed row has a second set of boundary operations.
        # Use both lane groups already present in the exchange block.
        if (not spec.single_outer_batch and spec.complex_bytes == 8
                and cfg.num_warps * caps.warp_size < cfg.block_size
                and not is_power_of_two(spec.length)):
            return replace(cfg, num_warps=_clamp_warps(caps, math.ceil(cfg.block_size / caps.warp_size)))
        return cfg
    factors = cfg.stage_radices or cooperative_radices(
        spec.length, cooperative_radix_limit(caps, spec), fused=True)
    first, last = factors[0], factors[-1]
    # A register-heavy binary head leaves too few lanes on a single
    # plane. On full grids, exhaust the trailing sub-sector first.
    heavy = first * spec.complex_bytes > caps.register_file_bytes_per_thread
    reverse = (len(factors) == 2 and heavy and 4 * first >= 5 * last and (
        (spec.single_outer_batch and is_power_of_two(spec.length)) or
        (not spec.single_outer_batch and not is_power_of_two(spec.length))))
    if (len(factors) == 3 and spec.n1 == spec.n2 and is_power_of_two(spec.length)
            and first == factors[1] and first < last and spec.batch_hint >= spec.length):
        reverse = True
    if reverse:
        return replace(cfg, reverse_fourstep_axis="row" if spec.io_layout == "fourstep_row" else "column")
    return cfg


def _select_fourstep_config(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    other = spec.n1 if spec.io_layout in FOURSTEP_COL_LAYOUTS else spec.n2
    direct_inverse_wave = (
        spec.single_outer_batch
        and spec.io_layout in ("fourstep_hermitian_row", "fourstep_c2r_col")
        and 4 * cfg.wave_radix * spec.complex_bytes <= caps.register_file_bytes_per_thread
    )
    sparse_wave = (
        cfg.algorithm == "wave_dif" and (cfg.wave_radix <= 2 or direct_inverse_wave)
        and spec.batch_hint <= other and other >= caps.multiprocessor_count
    )
    compact_real_edge = (
        sparse_wave and caps.warp_size > 32 and caps.supports_tle_smem
        and caps.supports_fast_trig and cfg.io_mode == "packed_u64" and spec.direction == "forward"
        and spec.io_layout in ("fourstep_real_row", "fourstep_r2c_col")
        and not (spec.input_axis or spec.output_axis) and spec.batch_hint == other
    )
    if (sparse_wave and cfg.io_mode == "packed_u64" and caps.warp_size >= 64
            and caps.supports_fast_trig and spec.direction == "inverse"
            and spec.io_layout in ("fourstep_row", "fourstep_col") and spec.batch_hint == other
            and not (spec.input_axis or spec.output_axis or spec.packed_fourstep_axis)
            and is_power_of_two(spec.length) and spec.length == other):
        factors = cooperative_radices(spec.length, min(16, cooperative_radix_limit(caps, spec)))
        pack = 64 // spec.complex_bytes
        if len(factors) == 2 and other >= pack * caps.multiprocessor_count:
            lanes = spec.length // min(factors)
            warps = _clamp_warps(caps, math.ceil(pack * lanes / caps.warp_size))
            if 2 * pack * spec.length * spec.complex_bytes <= warps * caps.warp_size * caps.register_file_bytes_per_thread:
                return replace(cfg, algorithm="stockham_reg", exchange="register_permute",
                               stage_radices=factors, batch_pack=1, inner_pack=pack,
                               block_size=pack * lanes, num_warps=warps, smem_buffers=1,
                               wave_radix=0, reorder_output_in_wave=False,
                               fourstep_twiddle="fast_trig" if spec.io_layout == "fourstep_row" else "compute")
    if compact_real_edge:
        other_lines = max(1, other // caps.multiprocessor_count)
        warps = _clamp_warps(caps, min(4, other_lines))
        pack = 128 // spec.complex_bytes
        if (spec.length == other and spec.length >= 2 * caps.warp_size
                and pack <= other and pack in caps.legal_num_warps()
                and 4 * spec.length * spec.complex_bytes <=
                caps.warp_size * caps.register_file_bytes_per_thread):
            # A square real tile can coalesce adjacent lines across the
            # strided edge while each full wave keeps one line resident.
            warps = pack
            cfg = replace(cfg, reorder_output_in_wave=False)
        cfg = replace(cfg, batch_pack=warps, num_warps=warps)
    elif sparse_wave:
        # A grid with one transform per wave spans the device at low batch
        # and avoids a CTA exchange when the lane's state fits in registers.
        cfg = replace(cfg, batch_pack=1, num_warps=1)
    elif cfg.algorithm != "thread_local":
        cfg = _select_fused_cooperative(caps, spec, cfg)
        if cfg.algorithm == "wave_dif":
            # Adjacent lanes in the transform axis incur strided IO.
            cfg = replace(cfg, algorithm="dif_register", exchange="register_permute",
                          twiddle_mode="table", block_size=spec.length, wave_radix=0,
                          reorder_output_in_wave=False)
    if cfg.algorithm != "coop_smem":
        pack = min(next_power_of_two(other), cfg.batch_pack)
        cfg = replace(cfg, batch_pack=1, inner_pack=pack)
        cfg = _fit_fourstep_register_tile(caps, spec, cfg)
        split = spec.ct2d_split() if cfg.algorithm == "ct2d_register" else None
        if (split and all(_is_odd_prime(axis) for axis in split) and caps.warp_size > 32
                and not caps.supports_wave_gather and not caps.supports_tle_smem):
            # Two prime codelets have no nested register expansion. Assign a
            # sector of adjacent lines to the strided side of the exchange.
            wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
            cta_warps = min(4, max(caps.legal_num_warps()))
            limit = min(64 // spec.complex_bytes, other, cta_warps * wave_bytes //
                        _fourstep_register_tile_bytes(spec, cfg))
            parallel = max(1, spec.batch_hint // (2 * caps.multiprocessor_count))
            limit = max(cfg.inner_pack, min(limit, parallel))
            cfg = replace(cfg, inner_pack=1 << (limit.bit_length() - 1), use_pfa=True)
            if spec.dtype == "complex128":
                cfg = replace(cfg, io_mode="interleaved_pair")
            cfg = _fit_fourstep_register_tile(caps, spec, cfg)
        elif (split and spec.packed_fourstep_axis and spec.dtype == "complex128"
              and caps.warp_size > 32 and not caps.supports_wave_gather and not caps.supports_tle_smem):
            cfg = replace(cfg, io_mode="interleaved_pair", use_pfa=True)
        elif (split and cfg.io_mode == "scalar" and spec.dtype == "complex128"
              and caps.warp_size <= 32 and not (caps.supports_wave_gather or caps.supports_tle_smem)
              and spec.io_layout in ("fourstep_row", "fourstep_col")
              and not (spec.input_axis or spec.output_axis or spec.packed_fourstep_axis)
              and spec.n1 <= caps.warp_size < spec.n2 <= 2 * caps.warp_size
              and spec.batch_hint >= other * caps.warp_size):
            # Dense scalar passes can amortize both halves of an FP64
            # exchange over several adjacent lines. Budget twice as many
            # waves on the shorter, phase-bearing axis and keep at least
            # two full waves of blocks for the entire machine.
            waves = caps.warp_size // (4 if spec.io_layout == "fourstep_row" else 8)
            wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
            limit = min(other, spec.batch_hint // (2 * max(1, caps.multiprocessor_count)),
                        waves * wave_bytes // _fourstep_register_tile_bytes(spec, cfg))
            if limit >= 2 * cfg.inner_pack:
                cfg = _fit_fourstep_register_tile(
                    caps, spec, replace(cfg, inner_pack=1 << (limit.bit_length() - 1)))
        elif (cfg.algorithm == "ct2d_register" and cfg.io_mode == "packed_u64"
                and not caps.supports_tle_smem and spec.io_layout in ("fourstep_row", "fourstep_col")
                and not (spec.input_axis or spec.output_axis)):
            # Pack adjacent lines on the strided edge while keeping the
            # combined tile within a compact CTA and its register budget.
            # Sparse transforms also need enough independent CTAs.
            wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
            tile_bytes = _fourstep_register_tile_bytes(spec, cfg)
            max_pack = min(32 // spec.complex_bytes, spec.batch_hint // caps.multiprocessor_count,
                           max(4, cfg.num_warps) * wave_bytes // tile_bytes, other)
            if caps.warp_size > 32 and not caps.supports_wave_gather:
                # Wider register-only waves need enough tiles to keep the
                # strided edge resident while other tiles exchange registers.
                max_pack = min(max_pack, spec.batch_hint // (2 * caps.multiprocessor_count))
            if max_pack > cfg.inner_pack:
                pack = 1 << (max_pack.bit_length() - 1)
                cfg = _fit_fourstep_register_tile(caps, spec, replace(cfg, inner_pack=pack))
    elif cfg.batch_pack != 1:
        cfg = replace(cfg, inner_pack=cfg.batch_pack, batch_pack=1)
    if (cfg.algorithm == "coop_smem" and caps.warp_size >= 64 and caps.supports_fast_trig
            and cfg.io_mode == "packed_u64" and spec.io_layout in ("fourstep_row", "fourstep_col")
            and spec.batch_hint == other and spec.n2 % 2 and spec.length >= 4 * caps.warp_size
            and not (spec.input_axis or spec.output_axis or spec.packed_fourstep_axis)
            and not is_power_of_two(spec.length)):
        factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
        lanes = next_power_of_two(spec.length // min(factors))
        pack = 64 // spec.complex_bytes
        warps = math.ceil(lanes * pack / caps.warp_size)
        if (len(factors) == 2 and cfg.inner_pack < pack and other >= 2 * pack * caps.multiprocessor_count
                and warps in caps.legal_num_warps()
                and lanes * pack * max(factors) * spec.complex_bytes
                <= warps * caps.warp_size * cooperative_register_budget(caps, spec)
                and cooperative_smem_bytes(spec, pack, len(factors), cfg.smem_buffers)
                <= caps.max_shared_memory_bytes // 2
                and spec.n1 * spec.n2 * spec.complex_bytes <= 16 * 1024 * 1024):
            row_axis = spec.io_layout == "fourstep_row"
            return replace(cfg, inner_pack=pack, block_size=lanes * pack,
                           num_warps=warps, fourstep_twiddle="table" if row_axis else "compute",
                           reuse_fourstep_table=row_axis)
    packed_forward = spec.packed_fourstep_axis and spec.direction == "forward"
    dense_packed_inverse = (spec.packed_fourstep_axis and spec.direction == "inverse"
                            and spec.batch_hint >= other * caps.warp_size // 2)
    sparse_complex = not spec.packed_fourstep_axis and spec.batch_hint == other
    if (cfg.algorithm == "coop_smem" and cfg.io_mode == "packed_u64"
            and caps.warp_size > 32 and caps.supports_fast_trig and caps.supports_wave_gather
            and spec.io_layout in ("fourstep_row", "fourstep_col")
            and not (spec.input_axis or spec.output_axis)
            and is_power_of_two(spec.length)
            and (sparse_complex or dense_packed_inverse or
                 ((not spec.packed_fourstep_axis or packed_forward)
                  and spec.batch_hint >= other * caps.warp_size // 2))):
        factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
        pack = 128 // spec.complex_bytes
        if len(factors) == 2 and math.gcd(other, pack) == pack:
            live = spec.length * pack * spec.complex_bytes
            work = spec.length // min(factors) * pack
            warps = _clamp_warps(caps, math.ceil(live / (caps.warp_size * caps.register_file_bytes_per_thread)))
            # Dense independent rows can overlap loads with the exchange.
            # Schedule at least one thread per live butterfly when two
            # register banks fit, instead of serializing the second half.
            # A long binary stride already crosses full sector groups.
            # Adding a wave for the short digit cuts the live grid in half.
            if (not spec.packed_fourstep_axis and not sparse_complex and spec.length <= other
                    and (spec.length == other or not is_power_of_two(other))
                    and spec.batch_hint // pack >= 2 * caps.multiprocessor_count):
                parallel = _clamp_warps(caps, math.ceil(work / caps.warp_size))
                budget = parallel * caps.warp_size * caps.register_file_bytes_per_thread
                if 2 * live <= budget:
                    warps = max(warps, parallel)
            if (live <= warps * caps.warp_size * caps.register_file_bytes_per_thread
                    and live <= caps.max_shared_memory_bytes
                    and max(factors) * spec.complex_bytes <= (
                        caps.register_file_bytes_per_thread if sparse_complex or dense_packed_inverse
                        else cooperative_register_budget(caps, spec))):
                return replace(cfg, algorithm="stockham_reg", exchange="register_permute",
                               stage_radices=factors, twiddle_mode="fast_trig", smem_buffers=1,
                               swizzle_smem=False, inner_pack=pack, block_size=work, num_warps=warps,
                               fourstep_twiddle="fast_trig" if spec.io_layout == "fourstep_row" else "compute")
    if (cfg.algorithm == "coop_smem" and cfg.io_mode == "packed_u64"
            and caps.warp_size >= 64 and spec.length >= 8 * caps.warp_size
            and spec.io_layout in ("fourstep_row", "fourstep_col")
            and not (spec.input_axis or spec.output_axis)
            and is_power_of_two(spec.length)
            and (spec.batch_hint == other or
                 (spec.packed_fourstep_axis and spec.direction == "forward"
                  and caps.supports_fast_trig and spec.batch_hint >= other * caps.warp_size // 2))):
        factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
        if len(factors) == 2:
            # A whole 128-byte segment reduces transactions across the
            # strided edge. The wider CTA must still fit the exchange.
            pack = 128 // spec.complex_bytes
            lanes = next_power_of_two(spec.length // min(factors))
            warps = math.ceil(lanes * pack / caps.warp_size)
            smem = cooperative_smem_bytes(spec, pack, len(factors), cfg.smem_buffers)
            # Native fast phase evaluation needs one live bank across the exchange.
            live_banks = 1 if caps.supports_fast_trig else 2
            live = spec.length * pack * spec.complex_bytes * live_banks
            if (other >= pack and smem <= caps.max_shared_memory_bytes
                    and warps <= caps.max_warps_per_block
                    and live <= warps * caps.warp_size * caps.register_file_bytes_per_thread):
                cfg = replace(cfg, inner_pack=pack, block_size=lanes * pack,
                              num_warps=_clamp_warps(caps, warps))
    twiddle: FourStepTwiddle = "compute"
    if spec.io_layout in FOURSTEP_ROW_LAYOUTS:
        if spec.dtype == "complex64" and caps.supports_fast_trig:
            twiddle = "fast_trig"
        elif not caps.is_simt and is_power_of_two(spec.length):
            twiddle = "compute"
        elif spec.n1 * spec.n2 * spec.complex_bytes <= 16 * 1024 * 1024:
            twiddle = "table"
        else:
            twiddle = "recurrence"
    if (cfg.algorithm == "coop_smem" and spec.dtype == "complex64"
            and spec.io_layout in ("fourstep_row", "fourstep_col")
            and not (spec.input_axis or spec.output_axis or spec.packed_fourstep_axis)
            and not is_power_of_two(spec.length)
            and spec.batch_hint >= other * max(2, math.ceil(caps.multiprocessor_count / caps.warp_size))):
        factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
        if len(factors) == 2:
            a, b = factors
            # For a dense tile, move the larger butterfly to the output
            # stage if both stages pad to one wave per line. This
            # reduces the number of live phase or strided address vectors
            # at that edge without increasing the shared exchange tile.
            if (a > b and next_power_of_two(spec.length // a) == caps.warp_size
                    and next_power_of_two(spec.length // b) == caps.warp_size):
                axis = "column" if spec.io_layout in FOURSTEP_COL_LAYOUTS else "row"
                cfg = replace(cfg, reverse_fourstep_axis=axis)
                # A table-driven row also transfers the cross-axis phases.
                # Pack a full 64-byte group of adjacent lines on both axes
                # when the grid can fill the wider CTAs and each line keeps
                # one wave for its butterflies.
                pack = 64 // spec.complex_bytes
                if (not caps.supports_fast_trig and cfg.inner_pack < pack <= other
                        and pack <= caps.max_warps_per_block
                        and spec.batch_hint >= 8 * pack * caps.multiprocessor_count
                        and a * spec.complex_bytes <= 2 * cooperative_register_budget(caps, spec)
                        and cooperative_smem_bytes(spec, pack, len(factors), cfg.smem_buffers)
                        <= caps.max_shared_memory_bytes):
                    cfg = replace(cfg, inner_pack=pack, block_size=pack * caps.warp_size,
                                  num_warps=pack)
    if caps.warp_size >= 64:
        dense_packed = (spec.packed_fourstep_axis and is_power_of_two(spec.length)
                        and spec.batch_hint >= 8 * caps.multiprocessor_count)
        reuse_table = (
            spec.io_layout in FOURSTEP_ROW_LAYOUTS and cfg.algorithm == "coop_smem"
            and spec.dtype == "complex128" and (spec.single_outer_batch or dense_packed)
            and (is_power_of_two(spec.length) or spec.cooperative_register_budget > 0)
            and twiddle == "table"
        )
        return replace(cfg, fourstep_twiddle=twiddle, reuse_fourstep_table=reuse_table)

    if cfg.algorithm != "coop_smem" or spec.dtype != "complex128":
        return replace(cfg, fourstep_twiddle=twiddle)

    factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
    if len(factors) != 2:
        return replace(cfg, fourstep_twiddle=twiddle)

    # Coalesced phase anchors amortize loads over the final register butterfly.
    # Leave room for its live outputs and the recurrence multipliers.
    a, b = factors
    binary_axis = is_power_of_two(spec.length)
    if (binary_axis and spec.single_outer_batch
            and spec.io_layout in ("fourstep_hermitian_row", "fourstep_c2r_col")):
        # The direct real edges add reflection and phase state to the
        # butterfly. Use shorter codelets when one extra local exchange
        # keeps the largest radix within the per-thread register budget
        # and the widest stage needs at most two lane groups per thread.
        limit = cooperative_register_budget(caps, spec) // spec.complex_bytes
        if 2 <= limit < max(factors):
            narrower = cooperative_radices(spec.length, limit, fused=True)
            lanes = spec.length // min(narrower) * cfg.inner_pack
            if (len(narrower) == len(factors) + 1
                    and lanes <= 2 * cfg.num_warps * caps.warp_size):
                cfg = replace(cfg, stage_radices=narrower, block_size=lanes,
                              num_warps=_clamp_warps(caps, math.ceil(lanes / caps.warp_size)))
    reverse_axis = "none"
    coalesced_reuse = (
        (spec.single_outer_batch or not binary_axis)
        and cfg.inner_pack * spec.complex_bytes >= 64
        and 2 * b * spec.complex_bytes <= 3 * cooperative_register_budget(caps, spec)
    )
    reuse_table = twiddle == "table" and (cooperative_pfa_active(factors, cfg) or coalesced_reuse)
    if spec.single_outer_batch and not binary_axis:
        # Exchanging mixed radices changes which lane strides alias shared-memory banks.
        bank_elements = 256 // spec.complex_bytes
        if spec.io_layout in FOURSTEP_ROW_LAYOUTS and _is_odd_prime(a) and _is_odd_prime(b):
            reverse_axis = "row"
        elif spec.io_layout in FOURSTEP_COL_LAYOUTS and math.gcd(a, bank_elements) > math.gcd(b, bank_elements):
            reverse_axis = "column"
    return replace(cfg, fourstep_twiddle=twiddle, reuse_fourstep_table=reuse_table,
                   reverse_fourstep_axis=reverse_axis)


def _select_packed_real_config(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    if cfg.algorithm == "thread_local" or spec.length > MAX_POWER2_LEAF_LENGTH:
        return cfg
    direct_layout = spec.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
    if (direct_layout and spec.real_boundary in ("packed_r2c_direct", "c2r_direct") and cfg.io_mode == "packed_u64"
            and caps.warp_size > 32 and caps.supports_wave_gather and caps.supports_fast_trig):
        # The direct short real leaf has no final Hermitian exchange.
        return cfg
    native_trig = (
        spec.dtype == "complex64" and caps.supports_fast_trig and caps.warp_size < 64
    )
    if caps.is_simt and is_power_of_two(spec.length) and spec.length >= 4 * caps.warp_size:
        tile_bytes = spec.length * spec.complex_bytes
        wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
        populated_forward = (
            spec.real_boundary == "packed_r2c" and spec.batch_hint * 2 >= caps.multiprocessor_count
        )
        inverse_exchange = spec.real_boundary == "packed_c2r" and 2 * tile_bytes >= wave_bytes
        pitched_forward = (
            spec.input_axis and spec.output_axis and spec.io_layout == "contiguous"
            and not spec.input_axis.transposed and not spec.input_axis.inner_lines
            and not spec.output_axis.inner_lines and spec.input_axis.row_pitch % 2 == 0
            and spec.input_axis.plane_pitch % 2 == 0
            and spec.batch_hint >= 8 * caps.multiprocessor_count
        )
        if (
            (direct_layout or pitched_forward) and spec.real_boundary == "packed_r2c"
            and (populated_forward or spec.batch_hint == 1) and cfg.io_mode == "packed_u64"
            and caps.warp_size >= 64 and caps.supports_tle_smem and caps.supports_fast_trig
            and 2 * tile_bytes <= wave_bytes <= 4 * tile_bytes
            and tile_bytes <= caps.max_shared_memory_bytes
        ):
            if direct_layout and spec.length <= caps.warp_size * 8 and not populated_forward:
                # The final radix places the conjugate bins in one wave.
                # Finish with shuffles of its codelet outputs.
                tail = spec.length // caps.warp_size
                factors = (*cooperative_radices(caps.warp_size, 8), tail)
                lanes = spec.length // min(factors)
                return replace(cfg, algorithm="coop_smem", exchange="tle_smem", batch_pack=1,
                               twiddle_mode="fast_trig", stage_radices=factors,
                               num_warps=_clamp_warps(caps, math.ceil(lanes / caps.warp_size)),
                               block_size=lanes, smem_buffers=1, swizzle_smem=caps.supports_smem_swizzle,
                               wave_radix=0, reorder_output_in_wave=False, real_pair_exchange="wave")
            # Short butterflies leave room for the forward phase and several
            # independent lanes per thread. A final radix-2 pass makes the
            # full Hermitian exchange coalesced across the CTA.
            first, *middle = cooperative_radices(spec.length // 2, 8)
            factors = (first, *reversed(middle), 2)
            warps = _clamp_warps(caps, math.ceil(spec.length / (4 * caps.warp_size)))
            resident = math.ceil(spec.batch_hint / caps.multiprocessor_count)
            buffers = 2 if direct_layout and 2 * resident * tile_bytes <= caps.max_shared_memory_bytes else 1
            return replace(cfg, algorithm="coop_smem", exchange="tle_smem", batch_pack=1,
                           twiddle_mode="fast_trig", stage_radices=factors, num_warps=warps,
                           block_size=spec.length // min(factors), smem_buffers=buffers,
                           swizzle_smem=caps.supports_smem_swizzle, wave_radix=0,
                           reorder_output_in_wave=False, real_pair_exchange="smem")
        wave_radix = spec.length // caps.warp_size
        if (
            direct_layout and spec.real_boundary == "packed_c2r" and 4 * tile_bytes >= wave_bytes
            and cfg.io_mode == "packed_u64" and caps.warp_size >= 64 and caps.supports_wave_gather and caps.supports_fast_trig
            and (spec.batch_hint >= 2 * caps.multiprocessor_count
                 or (spec.batch_hint == 1 and inverse_exchange))
            and wave_radix in WAVE_LOCAL_RADICES and 4 < wave_radix
        ):
            # Split a live Hermitian tile across waves before the lane FFT.
            # Allow at most four complex butterfly values per tail lane.
            groups = _clamp_warps(caps, max(wave_radix // 4, 4 if not inverse_exchange else 2))
            if 1 < groups <= wave_radix and wave_radix % groups == 0:
                return replace(cfg, algorithm="wave_dif", exchange="wave_gather", batch_pack=1,
                               twiddle_mode="fast_trig", num_warps=groups, block_size=caps.warp_size,
                               swizzle_smem=False, wave_radix=wave_radix, reorder_output_in_wave=True)
        if (
            direct_layout and (populated_forward or inverse_exchange) and cfg.io_mode == "packed_u64"
            and caps.warp_size >= 64 and caps.supports_wave_gather and caps.supports_tle_smem
        ):
            factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
            if (
                len(factors) == 2 and spec.length // min(factors) <= caps.warp_size
                and max(factors) * spec.complex_bytes <= caps.register_file_bytes_per_thread
                and 2 * tile_bytes <= caps.max_shared_memory_bytes
            ):
                # One row owns the exchange tile. Model that tile independently
                # of the total batch so the cooperative grid cannot repack it.
                shared = _select_fused_cooperative(caps, replace(spec, batch_hint=1), cfg)
                if shared.algorithm == "coop_smem":
                    return replace(shared, real_pair_exchange="wave") if populated_forward else shared
        if (
            direct_layout and spec.real_boundary == "packed_r2c" and spec.batch_hint == 1
            and spec.dtype == "complex128"
            and caps.warp_size == 32 and caps.supports_tle_smem and not caps.supports_wave_gather
            and cfg.leaf_pack == 1 and 4 in caps.legal_num_warps()
            and 2 * tile_bytes <= min(4 * wave_bytes, caps.max_shared_memory_bytes)
        ):
            # A sparse, complete tile can keep the partner exchange in the
            # register layout without paying the cooperative stage boundaries.
            return replace(
                cfg, algorithm="dif_register", exchange="register_permute",
                twiddle_mode="table_recurrence", block_size=spec.length, num_warps=4,
                swizzle_smem=False, wave_radix=0, reorder_output_in_wave=False,
            )
        if (spec.real_boundary == "packed_r2c" and not caps.supports_wave_gather
                and 2 * tile_bytes >= 128 * caps.register_file_bytes_per_thread):
            shared = _select_fused_cooperative(caps, spec, cfg)
            if shared.algorithm == "coop_smem":
                return shared
        # Distribute the boundary loads and stores across a full register
        # tile. Large thread-local butterflies leave these edges serialized.
        wide_wave = caps.warp_size >= 64
        fit_one_wave = (
            wide_wave and spec.length <= 8 * caps.warp_size
            and tile_bytes <= wave_bytes
        )
        # A direct packed edge does not need to gather a conjugate partner
        # from the final FFT tile. Keep that tile in one wave when two live
        # copies fit and each CTA owns a complete transform.
        fit_one_wave |= (
            wide_wave and not caps.supports_wave_gather and not caps.supports_tle_smem
            and direct_layout
            and spec.real_boundary in ("packed_r2c_direct", "packed_c2r")
            and cfg.io_mode == "packed_u64" and cfg.leaf_pack == 1
            and 2 * tile_bytes <= wave_bytes
        )
        warps = 1 if fit_one_wave else max(cfg.num_warps, 128 // caps.warp_size)
        if (
            caps.warp_size == 32 and not caps.supports_wave_gather and not caps.supports_tle_smem
            and direct_layout
            and spec.real_boundary == "packed_r2c_direct" and cfg.io_mode == "packed_u64"
            and cfg.leaf_pack == 1
        ):
            launch_warps = _clamp_warps(caps, warps)
            if wave_bytes < tile_bytes <= 2 * wave_bytes and 2 * tile_bytes <= launch_warps * wave_bytes:
                orders = stockham_factor_orders(caps, spec)
                if orders:
                    # Small early butterflies keep the input lanes populated.
                    # The final stage emits natural frequency order directly.
                    return replace(
                        cfg, algorithm="stockham_reg", exchange="register_permute",
                        twiddle_mode="table_recurrence", stage_radices=tuple(sorted(orders[0])),
                        num_warps=launch_warps, block_size=spec.length // min(orders[0]),
                    )
        twiddle: TwiddleMode = "table_recurrence" if wide_wave else "table"
        return replace(
            cfg, algorithm="dif_register", exchange="register_permute",
            twiddle_mode="fast_trig" if native_trig else twiddle,
            block_size=spec.length, num_warps=_clamp_warps(caps, warps),
            swizzle_smem=False, wave_radix=0, reorder_output_in_wave=False,
        )
    if cfg.algorithm == "coop_smem":
        if spec.real_boundary == "packed_r2c" and not caps.supports_wave_gather:
            split = spec.ct2d_split()
            if split and math.gcd(*split) == 1:
                tile = math.prod(map(next_power_of_two, split))
                wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
                need = math.ceil(3 * tile * spec.complex_bytes / wave_bytes)
                if need <= min(4, caps.max_warps_per_block):
                    return replace(cfg, algorithm="ct2d_register", exchange="register_permute",
                                   twiddle_mode="table", batch_pack=1, use_pfa=True,
                                   block_size=tile, num_warps=_clamp_warps(caps, need),
                                   smem_buffers=1, swizzle_smem=False)
        # Keep the pitched forward boundary in registers through Hermitian
        # separation when the two FFT axes use Good–Thomas indexing.
        register_boundary = spec.real_boundary == "packed_c2r" or (
            spec.real_boundary == "packed_r2c" and spec.output_axis is not None
        )
        split = spec.ct2d_split() if register_boundary else None
        if (direct_layout and spec.real_boundary == "packed_c2r" and spec.dtype == "complex64"
                and caps.warp_size > 32 and caps.supports_fast_trig and caps.supports_wave_gather
                and cfg.io_mode == "packed_u64" and spec.batch_hint >= caps.multiprocessor_count):
            factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
            if cooperative_pfa_active(factors, cfg) and math.ceil(spec.length / min(factors)) <= caps.warp_size:
                shared = _select_fused_cooperative(caps, replace(spec, batch_hint=1), cfg)
                if shared.algorithm == "coop_smem":
                    return replace(shared, twiddle_mode="fast_trig", num_warps=1)
        if split is not None and math.gcd(*split) == 1:
            tile = math.prod(next_power_of_two(axis) for axis in split)
            if tile <= 4 * caps.warp_size:
                sparse_wide_grid = (
                    caps.warp_size >= 64 and spec.dtype == "complex128"
                    and spec.batch_hint < 2 * caps.multiprocessor_count
                )
                if (direct_layout and spec.real_boundary == "packed_c2r" and caps.warp_size > 32
                        and caps.supports_wave_gather and caps.supports_fast_trig
                        and cfg.io_mode == "packed_u64" and spec.batch_hint >= caps.multiprocessor_count):
                    # Keep a separate CTA for each small PFA tile when the
                    # grid can feed several blocks per compute unit.
                    pack = _choose_batch_pack(caps, spec, max_elements_per_block=4 * caps.warp_size,
                                              max_pack=max(1, spec.batch_hint // (4 * caps.multiprocessor_count)))
                    return replace(cfg, algorithm="ct2d_register", exchange="register_permute",
                                   twiddle_mode="table", block_size=tile, batch_pack=pack,
                                   num_warps=_clamp_warps(caps, math.ceil(pack * tile / caps.warp_size)),
                                   smem_buffers=1, swizzle_smem=False)
                return replace(
                    cfg, algorithm="ct2d_register", exchange="register_permute",
                    twiddle_mode="table", block_size=tile,
                    batch_pack=1 if sparse_wide_grid else cfg.batch_pack,
                    num_warps=1 if sparse_wide_grid else cfg.num_warps,
                )
        cfg = _select_fused_cooperative(caps, spec, cfg)
        if spec.real_boundary == "packed_r2c" and spec.dtype == "complex64" and caps.supports_fast_trig:
            factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
            if cooperative_pfa_active(factors, cfg):
                # The coprime FFT stages use no runtime phase. Only the
                # Hermitian separation needs a twiddle.
                if native_trig:
                    cfg = replace(cfg, twiddle_mode="fast_trig")
                elif (spec.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
                      and spec.batch_hint >= 2 * caps.multiprocessor_count
                      and next_power_of_two(spec.length // min(factors)) <= caps.warp_size):
                    lanes = next_power_of_two(spec.length // min(factors))
                    cfg = replace(cfg, twiddle_mode="fast_trig", batch_pack=1,
                                  num_warps=1, block_size=lanes)
    if cfg.algorithm == "wave_dif" and spec.real_boundary == "packed_r2c":
        cfg = replace(cfg, algorithm="dif_register", exchange="register_permute", wave_radix=0)
    if cfg.twiddle_mode == "recurrence" and caps.is_simt:
        cfg = replace(cfg, twiddle_mode="table")
    return cfg


def _balance_short_real_codelets(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    direct_layout = spec.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
    if (direct_layout and supports_sector_stockham(caps) and not spec.completion_signal
            and cfg.algorithm == "coop_smem" and cfg.exchange == "tle_smem"
            and cfg.io_mode == "packed_u64" and cfg.num_warps == cfg.batch_pack == 1
            and cfg.block_size <= caps.warp_size
            and spec.real_boundary in ("packed_r2c", "packed_c2r") and not is_power_of_two(spec.length)):
        # The reflected pair shares a lane with its butterfly. Reserve a
        # second live vector before choosing the register codelet size.
        limit = cooperative_register_budget(caps, spec) // (2 * spec.complex_bytes)
        current = cfg.stage_radices or cooperative_radices(spec.length, cooperative_radix_limit(caps, spec),
                                                          fused=True)
        if len(current) == 2 and max(current) > limit >= 2:
            compact = cooperative_radices(spec.length, limit, fused=True)
            if len(compact) == 3:
                bank = next_power_of_two(spec.length // min(compact))
                if bank <= 2 * caps.warp_size:
                    cfg = replace(cfg, stage_radices=compact, block_size=bank)
    # Two composite codelets can occupy only a quarter wave while
    # consuming multiple vectors per lane. A short extra exchange
    # lets the two boundary operations share a wider active bank.
    if (direct_layout and caps.warp_size > 32 and caps.supports_fast_trig
            and cfg.algorithm == "coop_smem" and cfg.exchange == "tle_smem"
            and cfg.twiddle_mode == "fast_trig" and cfg.io_mode == "packed_u64"
            and cfg.batch_pack == 1 and cfg.num_warps == 1 and cfg.block_size <= caps.warp_size // 4
            and not is_power_of_two(spec.length)
            and spec.real_boundary in ("packed_r2c", "packed_c2r")):
        compact = cooperative_radices(spec.length, 6, fused=True)
        if len(compact) == 3:
            bank = next_power_of_two(spec.length // min(compact))
            if cfg.block_size < bank <= caps.warp_size:
                cfg = replace(cfg, stage_radices=compact, block_size=bank)
    elif (direct_layout and not spec.completion_signal and caps.warp_size > 32
          and cfg.algorithm == "coop_smem" and cfg.exchange == "tle_smem"
          and cfg.twiddle_mode == "table_recurrence" and cfg.num_warps == 1
          and not cfg.stage_radices and not is_power_of_two(spec.length)
          and spec.real_boundary in ("packed_r2c", "packed_c2r")):
        # A pair of broad butterflies uses few lanes yet retains both
        # components across the Hermitian projection. Trade one exchange
        # for more lanes while keeping all packed lines on one wave.
        current = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
        if len(current) == 2 and max(current) <= caps.warp_size // 4:
            compact = cooperative_radices(spec.length, 6, fused=True)
            if len(compact) == 3:
                bank = next_power_of_two(spec.length // min(compact))
                if max(current) < bank and bank * cfg.batch_pack <= caps.warp_size:
                    # With no companion line, consume the input through
                    # the widest active bank before loading any phases.
                    if cfg.batch_pack == 1:
                        compact = tuple(reversed(compact))
                    cfg = replace(cfg, stage_radices=compact, block_size=bank)
    return cfg


def _packed_scalar_axis(spec: TransformSpec) -> AxisLayout | None:
    if spec.real_boundary == "packed_r2c":
        return spec.input_axis
    if spec.real_boundary == "packed_c2r":
        return spec.output_axis
    return None


def _select_vector_config(caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig) -> OptimizationConfig:
    if spec.vector_hermitian_padded:
        if not vector_io_supported(caps, spec):
            raise ValueError("padded Hermitian expansion requires vector FP32 IO")
        elements = min(vector_local_elements(caps, spec) // 4, next_power_of_two(spec.length))
        if elements < VECTOR_DIF_SECTOR_WORDS:
            raise ValueError("padded Hermitian expansion exceeds the local tile budget")
        return replace(cfg, io_mode="vector_interleaved", block_size=1 << (elements.bit_length() - 1))
    if (spec.vector_real_boundary and vector_io_supported(caps, spec) and spec.kind in VECTOR_REAL_EDGES
            and not (spec.input_axis or spec.output_axis) and spec.length >= 8 * cfg.block_size):
        resident = vector_local_elements(caps, spec)
        work = math.ceil(spec.length * spec.batch_hint / (4 * caps.multiprocessor_count))
        elements = min(resident, work)
        if elements > cfg.block_size:
            return replace(cfg, io_mode="vector_interleaved",
                           block_size=1 << (elements.bit_length() - 1))
    if (spec.kind in PACKED_FOURSTEP_BOUNDARIES and spec.vector_real_boundary
            and vector_io_supported(caps, spec) and not (spec.input_axis or spec.output_axis)
            and spec.length % (2 * cfg.block_size) == 0):
        # Each program owns one aligned packed output window and reads the
        # reflected partner window in reverse. The half length has no tail.
        half = spec.length // 2
        elements = min(8 * cfg.block_size, vector_local_elements(caps, spec), half & -half)
        if paired_vector_windows(spec):
            elements = min(elements, half // 2)
        return replace(cfg, io_mode="vector_interleaved", twiddle_mode="table",
                       block_size=1 << (elements.bit_length() - 1))
    if spec.kind in VECTOR_CONVOLUTION_EDGES and (spec.input_axis or spec.output_axis):
        if spec.batch_hint > 1 and vector_io_supported(caps, spec):
            pack = transposed_chirp_pack(spec)
            available = vector_local_elements(caps, spec) // pack
            if pack >= VECTOR_DIF_SECTOR_WORDS // 2 and available >= VECTOR_DIF_SECTOR_WORDS:
                return replace(cfg, io_mode="vector_interleaved", twiddle_mode="table", batch_pack=pack,
                               block_size=min(64, 1 << (available.bit_length() - 1)))
        if spec.batch_hint > 1 and _row_chirp_edge(spec) and vector_io_supported(caps, spec):
            elements = min(vector_local_elements(caps, spec) // 2, spec.conv_length // 2)
            if spec.bluestein_flat_complex_finish:
                elements = min(vector_local_elements(caps, spec) // 8, next_power_of_two(spec.length))
                if elements < VECTOR_DIF_SECTOR_WORDS:
                    raise ValueError("flat chirp exceeds the local tile budget")
                return replace(cfg, io_mode="vector_interleaved", twiddle_mode="table",
                               block_size=1 << (elements.bit_length() - 1))
            if elements > cfg.block_size:
                return replace(cfg, io_mode="vector_interleaved", twiddle_mode="table",
                               block_size=1 << (elements.bit_length() - 1))
        return replace(cfg, io_mode="scalar")
    if vector_io_supported(caps, spec) and spec.kind in VECTOR_CONVOLUTION_EDGES:
        # Keep several vector blocks per core while increasing contiguous
        # work per program within the local tile budget.
        extent = max(spec.length, spec.conv_length or 0)
        parallel = (extent * spec.batch_hint + 4 * caps.multiprocessor_count - 1) // (
            4 * caps.multiprocessor_count
        )
        resident = vector_local_elements(caps, spec)
        if spec.prime_io == "real_inverse":
            # Bound live address state for reflected and compact IO.
            if spec.kind == "bluestein_prepare" and spec.bluestein_chirp_table:
                resident //= 2
            else:
                resident //= 4 if spec.bluestein_flat_finish_i32 else 8
            if resident < VECTOR_DIF_SECTOR_WORDS:
                raise ValueError("inverse chirp exceeds the local tile budget")
        elements = min(resident, parallel)
        if spec.prime_io == "real_inverse":
            elements = min(resident, max(cfg.block_size, elements))
        else:
            elements = max(cfg.block_size, elements)
        block = 1 << (elements.bit_length() - 1)
        return replace(cfg, io_mode="vector_interleaved", block_size=block,
                       twiddle_mode="table" if spec.bluestein_chirp_table else cfg.twiddle_mode)
    if (
        cfg.algorithm == "direct" and vector_io_supported(caps, spec)
        and spec.kind == "prime_direct" and spec.prime_io == "complex"
        and not (spec.input_axis or spec.output_axis)
        and spec.prime_axis ** 2 <= vector_local_elements(caps, spec)
    ):
        return replace(cfg, io_mode="vector_interleaved", twiddle_mode="table")
    if (vector_io_supported(caps, spec)
            and spec.kind in ("transpose2d", "four_step_twiddle_transpose")
            and not spec.tiled_transpose and not (spec.input_axis or spec.output_axis)
            and spec.length * spec.batch_hint >= caps.multiprocessor_count * cfg.tile_size ** 2):
        tile = cfg.tile_size
        if (32 ** 2 <= vector_local_elements(caps, spec)
                and spec.n1 >= 32 and spec.n2 >= 32):
            tile = 32
        return replace(cfg, io_mode="vector_interleaved", tile_size=tile, block_size=tile)
    if (vector_io_supported(caps, spec) and cfg.algorithm == "ct2d_register"
            and spec.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)):
        # Read and write paired rows in bulk. The padded local tile supplies
        # the mixed-radix permutations independently of external row pitch.
        resident = vector_local_elements(caps, spec) // cfg.block_size
        if resident and spec.batch_hint >= caps.multiprocessor_count:
            per_core = (spec.batch_hint + caps.multiprocessor_count - 1) // caps.multiprocessor_count
            pack = min(1 << (resident.bit_length() - 1), next_power_of_two(per_core))
            # Both permutations are local once the full row uses paired IO.
            # A coprime split can then omit the inter-axis phase entirely.
            return replace(cfg, io_mode="vector_interleaved", batch_pack=pack, use_pfa=True)
    if (
        not vector_io_supported(caps, spec) or spec.kind != "leaf_c2c"
        or not is_power_of_two(spec.length) or spec.length < 2
        or spec.input_axis or spec.output_axis
    ):
        return cfg
    fourstep = spec.io_layout in ("fourstep_row", "fourstep_col")
    if spec.io_layout != "contiguous" and (
        not fourstep or not all(is_power_of_two(n) for n in (spec.n1, spec.n2))
    ):
        return cfg
    if not fourstep and spec.real_boundary == "none" and spec.length * spec.batch_hint < caps.multiprocessor_count:
        return cfg
    available = vector_local_elements(caps, spec) // spec.length
    if available < 1:
        return cfg
    active_blocks = max(1, caps.multiprocessor_count // 2)
    pack = next_power_of_two((max(1, spec.batch_hint) + active_blocks - 1) // active_blocks)
    if fourstep:
        inner = spec.n2 if spec.io_layout == "fourstep_row" else spec.n1
        if spec.vector_fourstep_full_sectors:
            pack = max(pack, 16 * VECTOR_DIF_SECTOR_WORDS // spec.complex_bytes)
        pack = min(pack, inner)
    pack = min(pack, 1 << (available.bit_length() - 1))
    short_axis, long_axis = vector_ct_factors(spec.length)
    # Keep a single DIF tile when both factors fit in one radix-4 stage
    # and an optional radix-2. This saves a phase multiply and layout exchange.
    # When both factors cover a transfer sector, lookup and exchange
    # the short factors directly instead of generating phase by recurrence.
    sector_pair = (caps.supports_matrix_unit and min(short_axis, long_axis) >= VECTOR_DIF_SECTOR_WORDS
                   and not (spec.input_axis or spec.output_axis or spec.vector_row_scratch))
    if not fourstep and spec.real_boundary == "none" and long_axis < 4 * 4 and not sector_pair:
        return replace(cfg, io_mode="vector_interleaved", batch_pack=pack)
    # Splitting an axis that already fits one butterfly only adds a phase
    # multiply and a layout exchange. Use the balanced tile for more stages.
    algorithm = "vector_ct2d" if short_axis >= 4 and long_axis > 4 else "vector_radix4"
    if (dense_vector_real_rows(spec) and spec.real_boundary == "packed_c2r"
            and _sliced_inverse_fits(caps, spec)):
        algorithm = "vector_radix4"
        pack = min(pack, 1 << (max(1, available // 2).bit_length() - 1))
    if (fourstep and spec.vector_structured_axis) or (spec.vector_row_scratch and spec.io_layout == "fourstep_row"
            and pack * spec.complex_bytes == 4 * VECTOR_DIF_SECTOR_WORDS):
        # Carry a full sector of adjacent FFTs through the row codelet.
        # The native radix path can store the scratch tile without a transpose.
        algorithm = "vector_radix4"
    if algorithm == "vector_ct2d" and vector_ct_prefers_single_row(caps, spec):
        pack = 1
    return replace(
        cfg, algorithm=algorithm, exchange="register_permute", io_mode="vector_interleaved",
        twiddle_mode="table", block_size=spec.length, batch_pack=1 if fourstep else pack,
        inner_pack=pack if fourstep else 1,
        fourstep_twiddle="table" if spec.io_layout == "fourstep_row" else "compute",
    )


def vector_padded_columns(spec: TransformSpec) -> bool:
    src, dst = spec.input_axis, spec.output_axis
    return bool(spec.vector_structured_axis and not spec.vector_expanded_roots and spec.io_layout == "contiguous"
                and spec.real_boundary == "none" and not spec.completion_signal
                and is_power_of_two(spec.length) and spec.length >= 2
                and src and dst and src.transposed and dst.transposed
                and not (src.inner_lines or dst.inner_lines)
                and src.lines == dst.lines == src.row_pitch < dst.row_pitch
                and dst.row_pitch * spec.complex_bytes % (4 * VECTOR_DIF_SECTOR_WORDS) == 0
                and src.plane_pitch == src.row_pitch * spec.length
                and dst.plane_pitch == dst.row_pitch * spec.length)


def vector_volume_axis(spec: TransformSpec) -> bool:
    """Check dense rows and complete column tiles for a cyclic real volume."""
    src, dst = spec.input_axis, spec.output_axis
    if (not src or not dst or not spec.vector_structured_axis or not spec.vector_expanded_roots
            or spec.io_layout != "contiguous" or spec.completion_signal or src.inner_lines or dst.inner_lines
            or src.transposed == dst.transposed or src.lines != dst.lines
            or spec.length < 8 or not is_power_of_two(spec.length)):
        return False
    columns, rows = (src, dst) if src.transposed else (dst, src)
    if spec.real_boundary == "packed_c2r" and src.transposed:
        width, bins = 2 * spec.length, spec.length + 1
    elif spec.real_boundary == "packed_r2c_direct" and dst.transposed:
        width, bins = spec.length, spec.length // 2 + 1
    elif spec.real_boundary == "none" and src.transposed:
        width = bins = spec.length
    else:
        return False
    return (columns.row_pitch == rows.lines and rows.row_pitch == width
            and rows.plane_pitch >= width * rows.lines and columns.plane_pitch >= columns.lines * bins
            and columns.plane_pitch % VECTOR_DIF_SECTOR_WORDS == 0 and rows.lines % VECTOR_DIF_SECTOR_WORDS == 0)


def supports_local_exchange(caps: HardwareCapabilities) -> bool:
    """The packed local tile needs neither a gather nor a trigonometric unit."""
    return caps.is_simt and caps.supports_tle_smem and caps.supports_packed_u64_io


def _wide_register_banks(caps, spec):
    """Two radix-16 banks per lane and a cross-wave tile exchange."""
    return (caps.warp_size > 32 and supports_local_exchange(caps) and caps.supports_wave_gather
            and caps.register_file_bytes_per_thread >= 32 * spec.complex_bytes)


def pack_stockham_components(caps, spec, cfg):
    """Preserve compact digit geometry even when exchanging two FP32 banks separately."""
    separate = (_wide_register_banks(caps, spec) and spec.kind == "leaf_c2c"
                and spec.dtype == "complex64" and cfg.io_layout == "contiguous"
                and cfg.real_boundary in ("none", "packed_r2c"))
    return cfg.packed_register_exchange and not separate


def _sparse_fourstep_phase(caps, spec):
    # A register tile covers two sectors. Keep it when both binary axes
    # fit one wave of register storage per sector and fill every processor.
    other = spec.n2 if spec.io_layout == "fourstep_row" else spec.n1
    covered = (is_power_of_two(spec.length) and is_power_of_two(other)
               and min(spec.length, other) * spec.complex_bytes >= 2 * 64 * caps.multiprocessor_count
               and max(spec.length, other) * 64 <= caps.warp_size * caps.register_file_bytes_per_thread)
    return (_wide_register_banks(caps, spec) and caps.supports_fast_trig and caps.supports_smem_swizzle
            and spec.batch_hint == other and not covered)


def _paired_real_banks(caps, spec, cfg):
    """Give each mirrored digit its own lane in a two-stage odd transform."""
    if (not spec.paired_real_fourstep or not _wide_register_banks(caps, spec)
            or cfg.algorithm != "coop_smem" or cfg.inner_pack < 2):
        return cfg
    limit = min(16, cooperative_register_budget(caps, spec) // (2 * spec.complex_bytes))
    digits = cooperative_radices(spec.length, limit, fused=True)
    if len(digits) != 2:
        return cfg
    lanes = next_power_of_two(max(digits)) * cfg.inner_pack
    waves = _clamp_warps(caps, math.ceil(lanes / caps.warp_size))
    if waves * caps.warp_size < lanes:
        return cfg
    return replace(cfg, stage_radices=digits, block_size=lanes, num_warps=waves, use_pfa=False)


def _qualified_volume_group(caps, spec, width, factors):
    group = caps.multistage_volume_group_bytes
    return (not group or width == 1 or len(factors) <= 2 or not spec.volume_strips
            or not spec.input_axis or not spec.input_axis.transposed or width * spec.complex_bytes == group)


def _volume_group_fallback(caps, spec, cfg):
    # A generic cooperative seed can have implicit digits. Recheck
    # them before grouping and leave one column per CTA if necessary.
    if not (caps.multistage_volume_group_bytes and spec.volume_strips and cfg.algorithm == "coop_smem"):
        return cfg
    factors = cooperative_stage_radices(caps, spec, cfg)
    if _qualified_volume_group(caps, spec, cfg.leaf_pack, factors):
        return cfg
    work = next_power_of_two(spec.length // min(factors))
    return replace(cfg, batch_pack=1, block_size=work, linear_smem=False, packed_smem=False,
                   num_warps=_clamp_warps(caps, math.ceil(work / caps.warp_size)))


def _volume_endpoint(spec):
    return (spec.volume_strips or spec.dense_volume_axis or spec.volume_rotation
            or any(a and a.inner_lines for a in (spec.input_axis, spec.output_axis)))


def prefers_local_axis(caps: HardwareCapabilities) -> bool:
    """Native short-wave permutations remain the default on capable targets."""
    return (supports_local_exchange(caps) and not caps.probing_local_exchange
            and (caps.warp_size > 32 or not caps.supports_wave_gather))


def short_static_exchange(caps: HardwareCapabilities) -> bool:
    """Exchange packed digits in local tiles without an indexed lane shuffle."""
    return prefers_local_axis(caps) and caps.warp_size <= 32


def supports_axis_exchange(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    """Grouped volumes have their own conformance requirement, even for replay."""
    return supports_local_exchange(caps) and (not _volume_endpoint(spec) or caps.supports_grouped_volume_exchange)


def prefers_axis_exchange(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    return prefers_local_axis(caps) and (not _volume_endpoint(spec) or caps.supports_grouped_volume_exchange)


def _can_tile_plane_access(caps, spec, cfg):
    src, dst = spec.input_axis, spec.output_axis
    return (supports_axis_exchange(caps, spec) and spec.dtype == "complex64" and spec.kind == "leaf_c2c"
            and cfg.algorithm == "coop_smem" and cfg.exchange == "tle_smem" and cfg.smem_buffers == 1
            and cfg.io_mode == "packed_u64" and cfg.io_layout == "contiguous" and cfg.real_boundary == "none"
            and src and dst and src.transposed == dst.transposed and not (src.inner_lines or dst.inner_lines)
            and not (spec.resident_stockham_pack or spec.volume_strips or spec.volume_rotation or spec.dense_volume_axis)
            and cfg.stage_radices and is_power_of_two(spec.length) and max(cfg.stage_radices) <= 8
            and 4 * caps.warp_size <= spec.length <= 16 * caps.warp_size)


def _table_register_rows(caps: HardwareCapabilities, spec: TransformSpec):
    n, wave = spec.length, caps.warp_size
    footprint = n * spec.complex_bytes
    lane_budget = wave * caps.register_file_bytes_per_thread
    # A complete complex value can be permuted as one integer without
    # rounding. Match each stage's lane count to its own radix, starting
    # with the short digit so the terminal store has a full register bank.
    limit = min(8, cooperative_register_budget(caps, spec) // (2 * spec.complex_bytes))
    if (limit >= 4 and n >= 4 * wave and n <= MAX_POWER2_LEAF_LENGTH
            and 2 * footprint <= caps.max_shared_memory_bytes):
        narrow = cooperative_radices(n, 4)
        wide = footprint > lane_budget or (narrow[-1] == 2 and n <= wave * limit
                                           and spec.real_boundary != "packed_c2r")
        factors = tuple(reversed(cooperative_radices(n, limit))) if wide else narrow
        waves = _clamp_warps(caps, math.ceil(n / (max(factors) * wave)))
        if n <= waves * wave * max(factors) and 2 * footprint <= waves * lane_budget:
            yield OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=factors, packed_register_exchange=True,
                block_size=n // min(factors), num_warps=waves, smem_buffers=1, real_boundary=spec.real_boundary,
                num_stages=caps.preferred_num_stages,
            )


def _real_dif_min_warps(caps, spec, cfg):
    """The real edge holds the bins, their reflection and a forward recovery phase."""
    if (not _wide_register_banks(caps, spec) or cfg.algorithm != "dif_register"
            or spec.input_axis or spec.output_axis or spec.io_layout != "contiguous"
            or spec.real_boundary not in ("packed_r2c", "packed_c2r")):
        return 0
    banks = 3 if spec.real_boundary == "packed_r2c" else 2
    live = banks * cfg.leaf_pack * spec.length * spec.complex_bytes
    return math.ceil(live / (caps.warp_size * cooperative_register_budget(caps, spec)))


def _table_real_tiles(caps: HardwareCapabilities, spec: TransformSpec, *, expand_dif=False):
    """Give a lane the two reflected real bins on either side of a radix-two edge."""
    n, wave = spec.length, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or spec.kind != "leaf_c2c" or spec.dtype != "complex64"
            or spec.real_boundary not in ("packed_r2c", "packed_c2r") or spec.io_layout != "contiguous"
            or spec.resident_stockham_pack or spec.volume_strips or spec.dense_volume_axis
            or spec.disjoint_real_bands or spec.completion_signal or spec.resident_real_fourstep
            or spec.volume_rotation or not is_power_of_two(n) or n < 4 * wave
            or n > MAX_POWER2_LEAF_LENGTH or 2 * n * spec.complex_bytes > caps.max_shared_memory_bytes):
        return
    src, dst = spec.input_axis, spec.output_axis
    # The per-lane radix budget is insufficient for a sparse real DIF.
    # Size the live tile against the lanes that will actually launch.
    if not (src or dst or expand_dif) and caps.register_file_bytes_per_thread >= 2 * 16 * spec.complex_bytes:
        return
    if src or dst:
        scalar = _packed_scalar_axis(spec)
        if (not src or not dst or src.transposed or dst.transposed or src.inner_lines or dst.inner_lines
                or src.lines != dst.lines or not scalar or scalar.row_pitch % 2 or scalar.plane_pitch % 2):
            return
    limit = min(8, caps.register_file_bytes_per_thread // (2 * spec.complex_bytes))
    if limit < 4:
        return
    if not spec.completion_signal and caps.supports_wave_gather:
        yield from _table_register_rows(caps, spec)
    # Real recovery needs both reflected values in addition to the
    # complex butterfly. Use the narrow codelet first. A full grid of
    # inverse rows can instead finish a complete digit within one wave.
    inverse = spec.real_boundary == "packed_c2r"
    one_wave = n == limit * wave and spec.batch_hint >= caps.multiprocessor_count
    order = (limit, 4) if inverse and one_wave else (4, limit)
    for radix in dict.fromkeys(order):
        digits = cooperative_radices(n // 2, radix)
        if not digits:
            continue
        paired = (2, *digits) if inverse else (*digits, 2)
        natural = cooperative_radices(n, radix)
        # A leading radix two pays off when it replaces a partial
        # terminal digit and the live tile spans more than one wave.
        rotate = (inverse and natural[-1] == 2 and
                  n * spec.complex_bytes > wave * caps.register_file_bytes_per_thread)
        choices = (paired, natural) if not inverse or rotate else (natural, paired)
        for factors in dict.fromkeys(choices):
            waves = _clamp_warps(caps, math.ceil(n / (wave * max(factors))))
            if n > waves * wave * max(factors):
                continue
            yield OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=factors, block_size=n // min(factors),
                num_warps=waves, smem_buffers=1, swizzle_smem=caps.supports_smem_swizzle, real_boundary=spec.real_boundary,
                num_stages=caps.preferred_num_stages,
            )


def _can_pack_mixed_columns(caps, spec, cfg):
    src, dst = spec.input_axis, spec.output_axis
    return (supports_axis_exchange(caps, spec) and spec.dtype == "complex64" and spec.kind == "leaf_c2c"
            and spec.resident_stockham_pack and not spec.volume_strips and not is_power_of_two(spec.length)
            and spec.real_boundary == "none" and spec.io_layout == "contiguous"
            and src and dst and src.transposed and dst.transposed and src.lines == dst.lines
            and not (src.inner_lines or dst.inner_lines) and cfg.algorithm == "coop_smem"
            and cfg.exchange == "tle_smem" and cfg.io_mode == "packed_u64" and cfg.smem_buffers == 1
            and cfg.stage_radices and max(cfg.stage_radices) <= 8 and cfg.batch_pack > 1)


def compact_pencil_exchange(caps, spec, cfg):
    """Two resident strips across a compact half spectrum."""
    src = spec.input_axis
    order = cfg.stage_radices
    return (spec.volume_strips and not spec.volume_rotation and not spec.completion_signal
            and caps.warp_size > 32 and caps.supports_grouped_volume_exchange
            and spec.io_layout == "contiguous" and src and src.transposed and src == spec.output_axis
            and not (src.inner_lines or src.valid_inner_lines or src.slice_shift or src.real_pair_stride)
            and src.lines == src.row_pitch < spec.length and src.row_pitch % 2 == 1
            and src.plane_pitch == spec.length * src.row_pitch and spec.batch_hint > src.lines
            and spec.length <= 4 * caps.warp_size and is_power_of_two(spec.length)
            and len(order) == 3 and order.count(max(order)) == 2
            and 2 * cfg.leaf_pack * spec.length * spec.complex_bytes == caps.max_shared_memory_bytes)


def _can_linear_exchange(caps, spec, cfg):
    """A producer writes all its digits in lane order, including padding."""
    n = spec.length
    # A strided consumer can reuse both resident banks when the input
    # came from a local exchange and does not need a lane permutation.
    long_column = (spec.io_layout == "fourstep_col" and short_static_exchange(caps)
                   and n * spec.complex_bytes <= 2 * caps.warp_size * caps.register_file_bytes_per_thread)
    max_waves = 32 if spec.io_layout == "contiguous" or long_column else 16
    if (not supports_axis_exchange(caps, spec) or spec.kind != "leaf_c2c" or spec.dtype != "complex64"
            or spec.real_boundary != "none" or cfg.real_boundary != "none" or cfg.io_mode != "packed_u64"
            or cfg.algorithm != "coop_smem" or cfg.exchange != "tle_smem" or cfg.smem_buffers != 1
            or cfg.pfa_active(spec, caps) or cfg.stripe_output or cfg.leaf_pack < 2
            or (spec.volume_strips and n * spec.complex_bytes <= caps.warp_size * caps.register_file_bytes_per_thread
                and not compact_pencil_exchange(caps, spec, cfg))
            or cfg.io_layout != spec.io_layout or spec.coalesced_fourstep
            or not 2 * caps.warp_size <= n <= max_waves * caps.warp_size
            or len(cfg.stage_radices) < 2 or max(cfg.stage_radices) > 8
            or not all(is_power_of_two(d) for d in cfg.stage_radices[:-1])
            or cfg.leaf_pack * next_power_of_two(n) * spec.complex_bytes > caps.max_shared_memory_bytes):
        return False
    if cfg.io_layout in ("fourstep_col", "fourstep_row"):
        return is_power_of_two(n) and cfg.swizzle_smem
    a, b = spec.input_axis, spec.output_axis
    return bool(cfg.io_layout == "contiguous" and a and b and a.transposed and b.transposed
                and a.lines == b.lines and not (a.inner_lines or b.inner_lines)
                and (cfg.swizzle_smem if is_power_of_two(n) else spec.resident_stockham_pack))


def paired_volume_rows(caps, spec, cfg):
    """A radix-two wave produces adjacent bins in two register banks."""
    src, dst = spec.input_axis, spec.output_axis
    return (spec.volume_strips and not spec.volume_rotation and not spec.completion_signal
            and spec.kind == "leaf_c2c" and cfg.io_layout == "contiguous"
            and cfg.algorithm == "wave_dif" and cfg.real_boundary == "packed_r2c"
            and cfg.io_mode == "packed_u64" and spec.dtype == "complex64"
            and cfg.wave_radix == 2 and cfg.reorder_output_in_wave and cfg.leaf_pack > 1
            and caps.warp_size > 32 and prefers_axis_exchange(caps, spec)
            and caps.supports_grouped_volume_exchange and caps.supports_wave_gather
            and src is not None and dst is not None and not src.transposed and not dst.transposed
            and not (src.inner_lines or dst.inner_lines or src.real_pair_stride or dst.real_pair_stride)
            and src.row_pitch == 2 * spec.length and src.plane_pitch % 4 == 0)


def _subwave_plane_columns(caps, spec, cfg):
    """Keep short, strided complex butterflies inside a single wave."""
    src, dst, wave = spec.input_axis, spec.output_axis, caps.warp_size
    if (cfg.algorithm != "dit_register" or not src or not dst or src != dst or not src.transposed
            or cfg.real_boundary != "none" or spec.io_layout != "contiguous" or spec.completion_signal
            or src.inner_lines or src.real_pair_stride or src.valid_inner_lines or spec.volume_rotation
            or not prefers_axis_exchange(caps, spec) or not caps.supports_grouped_volume_exchange
            or not caps.supports_wave_gather or wave <= 32 or cfg.io_mode != "packed_u64"
            or spec.dtype != "complex64" or not is_power_of_two(spec.length)
            or not wave // 2 <= spec.length <= wave or src.lines < wave or src.row_pitch % wave == 0):
        return cfg
    lanes = spec.length // 2
    return OptimizationConfig(
        algorithm="wave_dif", exchange="wave_gather", io_mode=cfg.io_mode,
        batch_pack=wave // lanes, num_warps=1, block_size=wave,
        wave_radix=2, twiddle_mode="table", reorder_output_in_wave=False,
    )


def _prefer_mixed_plane_pack(caps, spec):
    # Keep the native grouping when each lane can hold two complete
    # radix-16 banks. Otherwise spread adjacent columns over a sector.
    return (prefers_axis_exchange(caps, spec) and caps.warp_size > 32
            and caps.register_file_bytes_per_thread < 2 * 16 * spec.complex_bytes)


def _pack_short_plane_rows(caps, spec, cfg):
    """Pack a strip of short, mixed-radix plane rows into one or two waves."""
    src, dst = spec.input_axis, spec.output_axis
    wave, size = caps.warp_size, spec.complex_bytes
    if (not _prefer_mixed_plane_pack(caps, spec) or spec.kind != "leaf_c2c"
            or not src or not dst or src.transposed or src.lines != dst.lines
            or src.inner_lines or dst.inner_lines or src.real_pair_stride or dst.real_pair_stride
            or spec.volume_strips or spec.volume_rotation or spec.completion_signal
            or spec.io_layout != "contiguous" or cfg.io_mode != "packed_u64"
            or spec.dtype != "complex64" or is_power_of_two(spec.length)
            or not wave // 4 <= spec.length <= wave or src.lines <= wave * wave
            or cfg.algorithm not in ("ct2d_register", "coop_smem") or cfg.num_warps != 1):
        return cfg
    # A row spans at most a wave. Pack a cache line of adjacent
    # columns at the rotated edge and bound both live register banks.
    pack = 128 // size
    # The forward real split exchanges mirrored bins. Keep their
    # partner lanes in one wave if both banks fit the wave budget.
    waves = 1 if (cfg.algorithm == "ct2d_register" and cfg.real_boundary == "packed_r2c"
                  and caps.supports_wave_gather
                  and 2 * pack * next_power_of_two(spec.length) * size <=
                  wave * caps.register_file_bytes_per_thread) else 2
    if (cfg.batch_pack >= pack or waves not in caps.legal_num_warps()
            or 2 * pack * next_power_of_two(spec.length) * size >
            waves * wave * caps.register_file_bytes_per_thread):
        return cfg
    block = cfg.block_size
    if cfg.algorithm == "coop_smem":
        block = block // cfg.batch_pack * pack
        if (block > caps.max_threads_per_block or
                cooperative_smem_bytes(spec, pack, len(cfg.stage_radices), cfg.smem_buffers)
                > caps.max_shared_memory_bytes):
            return cfg
    if (cfg.algorithm == "ct2d_register" and cfg.real_boundary == "packed_c2r"
            and cfg.pfa_active(spec) and cfg.twiddle_mode == "table" and not dst.transposed):
        # Each inverse butterfly reads both k and n-k. A power-of-two
        # lane dimension keeps both strips contiguous in natural order.
        # The real recovery table already contains the even FFT roots.
        _, lanes = spec.ct2d_split()
        if is_power_of_two(lanes):
            cfg = replace(cfg, use_pfa=False)
    return replace(cfg, batch_pack=pack, num_warps=waves, block_size=block)


def interleave_spectrum_columns(caps, spec):
    """Long columns over short compact spectra with alternating alignment."""
    src, dst = spec.input_axis, spec.output_axis
    return (spec.io_layout == "contiguous" and spec.dtype == "complex64" and is_power_of_two(spec.length)
            and caps.warp_size > 32 and caps.supports_grouped_volume_exchange and prefers_axis_exchange(caps, spec)
            and spec.length * spec.complex_bytes > caps.warp_size * caps.register_file_bytes_per_thread
            and src and dst and src.transposed and dst.transposed and not src.inner_lines and not dst.inner_lines
            and src.lines < spec.length and src.row_pitch % 2 == 1
            and (dst.row_pitch % 2 == 0 or (spec.volume_strips and src == dst)))


def _linear_exchange(caps, spec, cfg):
    if not prefers_local_axis(caps) or not _can_linear_exchange(caps, spec, cfg):
        return cfg
    # Without indexed shuffles, only short waves with a single bank
    # benefit from linear exchange. With two banks and a shuffle, keep
    # the swizzle on binary aligned strides.
    two_banks = caps.register_file_bytes_per_thread >= 32 * spec.complex_bytes
    if not caps.supports_wave_gather:
        if not short_static_exchange(caps) or two_banks:
            return cfg
    elif two_banks and (spec.io_layout != "contiguous" or not spec.input_axis or
                        (is_power_of_two(spec.length) and spec.input_axis.row_pitch * spec.complex_bytes % 64 == 0)):
        return cfg
    order = cfg.stage_radices
    if spec.io_layout != "contiguous":
        return replace(cfg, linear_smem=True, packed_smem=False)
    if (spec.length * spec.complex_bytes > caps.warp_size * caps.register_file_bytes_per_thread
            and spec.input_axis.lines < spec.length and spec.input_axis.lines * spec.complex_bytes % 64 == 0):
        # A long column over a short aligned row benefits from a
        # second resident block. Retain the narrow terminal codelet.
        return replace(cfg, linear_smem=True)
    if not is_power_of_two(spec.length):
        return replace(cfg, linear_smem=True, packed_smem=bool(_can_pack_mixed_columns(caps, spec, cfg)))
    n, wave, size = spec.length, caps.warp_size, spec.complex_bytes
    if compact_pencil_exchange(caps, spec, cfg):
        # Keep the wide digits on both global edges of a partial row.
        wide = max(order)
        return replace(cfg, linear_smem=True, stage_radices=(wide, min(order), wide))
    if n <= 4 * wave:
        return cfg
    # A compact spectrum can start each row on a different pair of
    # lanes. Spend the wide codelet on the irregular reads and keep
    # the narrow terminal digit for the aligned scratch writes.
    narrow_store = (not spec.volume_strips and n * size > wave * caps.register_file_bytes_per_thread
                    and spec.input_axis.row_pitch % 2 and spec.output_axis.row_pitch % 2 == 0)
    # Across slices of a compact volume, both endpoints have the
    # same odd pitch. Use more lanes for the terminal stores when
    # they would otherwise be split over several shorter strips.
    if interleave_spectrum_columns(caps, spec) and len(order) > 2 and min(order) < max(order):
        # Keep the wide butterflies on both global edges. The smaller
        # digit follows the first exchange inside the interleaved bank.
        narrow = min(order)
        other = list(order)
        other.remove(narrow)
        order = (other[0], narrow, *other[1:])
    elif (spec.volume_strips and spec.input_axis == spec.output_axis and spec.input_axis.row_pitch % 2
            and spec.input_axis.lines < n and len(order) > 2 and order[0] < order[-1]):
        order = (*order[1:], order[0])
    elif not narrow_store and len(order) > 2 and order[0] == max(order) and order[-1] < order[0]:
        # Place the widest codelet on both global edges.
        order = (*order[:1], *order[2:], order[1])
    pack = cfg.batch_pack
    cfg = replace(cfg, packed_smem=bool(_can_tile_plane_access(caps, spec, cfg)))
    # For an in-place compact plane a full LDS tile can leave only a
    # few groups per processor. Keep the smaller tile through the first
    # four rounds of work to spread both sides of the odd-pitch strip.
    axis = spec.input_axis
    sparse_strip = (caps.supports_grouped_volume_exchange and wave > 32 and spec.dtype == "complex64"
                    and not spec.volume_strips and axis == spec.output_axis and axis.transposed
                    and not axis.inner_lines and axis.row_pitch == axis.lines and axis.row_pitch % 2
                    and axis.lines < n and n * size > wave * caps.register_file_bytes_per_thread
                    and pack >= 4 and pack * n * size == caps.max_shared_memory_bytes
                    and 0 < spec.batch_hint <= 4 * pack * caps.multiprocessor_count)
    if sparse_strip and cfg.num_warps // 2 in caps.legal_num_warps():
        return replace(cfg, linear_smem=True, stage_radices=order, batch_pack=pack // 2,
                       num_warps=cfg.num_warps // 2, block_size=cfg.block_size // 2)
    if (pack * size < 64
            and (spec.input_axis.lines < n or n * size > wave * caps.register_file_bytes_per_thread)
            and 2 * pack * n * size <= caps.max_shared_memory_bytes
            and 2 * cfg.num_warps in caps.legal_num_warps()):
        return replace(cfg, linear_smem=True, stage_radices=order,
                       batch_pack=pack * 2, num_warps=cfg.num_warps * 2, block_size=cfg.block_size * 2)
    return replace(cfg, linear_smem=True, stage_radices=order)


def _table_terminal_tile(caps, spec):
    """Move a low binary digit into the last padded codelet on sparse mixed rows."""
    n, size, wave = spec.length, spec.complex_bytes, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or spec.kind != "leaf_c2c" or spec.dtype != "complex64"
            or spec.io_layout != "contiguous" or spec.real_boundary != "none" or spec.input_axis
            or spec.output_axis or not spec.resident_stockham_pack or spec.completion_signal
            or 2 * next_power_of_two(n) * size > caps.max_shared_memory_bytes):
        return None
    binary = n & -n
    odd = n // binary
    limit = min(8, cooperative_register_budget(caps, spec) // (2 * size))
    tail = 2 * odd if 2 * odd <= limit else odd
    if tail not in (6, 9, 15) or tail * size > cooperative_register_budget(caps, spec):
        return None
    prefix = n // tail
    if prefix < wave or not is_power_of_two(prefix) or limit < 4:
        return None
    # Fusing a binary bit halves the parallelism of the terminal stage.
    # On short rows the separate digit already keeps two waves busy.
    if tail == 2 * odd and prefix <= 2 * wave:
        return None
    order = (*cooperative_radices(prefix, limit), tail)
    if min(order) < 4:
        return None
    threads = next_power_of_two(n // max(order[:-1]))
    waves = _clamp_warps(caps, math.ceil(threads / wave))
    if threads > waves * wave:
        return None
    return OptimizationConfig(
        algorithm="stockham_reg", exchange="register_permute", io_mode="packed_u64",
        twiddle_mode="table_recurrence", stage_radices=order, packed_register_exchange=True,
        batch_pack=1, block_size=next_power_of_two(n // min(order)), num_warps=waves,
        smem_buffers=1, num_stages=caps.preferred_num_stages,
    )


def _table_resident_tile(caps, spec):
    """A regular binary prefix can carry one padded terminal digit."""
    # The odd digit widens each permuted bank. A contiguous producer
    # can use the natural mixed codelet with one shared buffer instead.
    if (_wide_register_banks(caps, spec) and spec.input_axis and not spec.input_axis.transposed
            and not is_power_of_two(spec.length)):
        return None
    fused = _table_terminal_tile(caps, spec)
    if fused:
        return fused
    src, dst = spec.input_axis, spec.output_axis
    n, wave = spec.length, caps.warp_size
    binary = n & -n
    odd = n // binary
    rows = (not (src or dst) or
            (src and dst and not src.transposed and not dst.transposed and not spec.completion_signal))
    if (rows and binary >= 2 * wave and odd in (3, 5, 7)
            and 2 * next_power_of_two(n) * spec.complex_bytes <= caps.max_shared_memory_bytes):
        # Match the radix budget of the regular prefix to the terminal
        # padded bank. Keep each row independent of its batch neighbors.
        digit = next_power_of_two(odd)
        for tile in _table_bank_tiles(caps, spec):
            if tile.batch_pack == 1 and max(tile.stage_radices[:-1]) == digit:
                return tile
    tile = next(_table_mixed_tiles(caps, spec), None)
    if tile and _can_pack_mixed_columns(caps, spec, tile):
        return replace(tile, packed_smem=True)
    return tile


def _table_mixed_tiles(caps: HardwareCapabilities, spec: TransformSpec):
    """Keep the odd codelet at the edge of a padded binary exchange."""
    src, dst = spec.input_axis, spec.output_axis
    n, size, wave = spec.length, spec.complex_bytes, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or spec.dtype != "complex64" or spec.kind != "leaf_c2c"
            or spec.io_layout != "contiguous" or spec.real_boundary != "none"
            or not (spec.volume_strips or spec.resident_stockham_pack)
            or not src or not dst or src.transposed != dst.transposed or src.lines != dst.lines
            or src.inner_lines or dst.inner_lines or n < wave // 2 or is_power_of_two(n)):
        return
    limit = min(8, cooperative_register_budget(caps, spec) // (2 * size))
    binary = n & -n
    odd = n // binary
    # Split the padded column over two banks. The tile search below
    # reduces the line count until each codelet fits its assigned lanes.
    paired_column = (short_static_exchange(caps) and spec.resident_stockham_pack and src.transposed
                     and odd <= limit and next_power_of_two(n) * size <= 2 * wave * caps.register_file_bytes_per_thread)
    if n > (32 if paired_column else 16) * wave:
        return
    smooth = cooperative_radices(n, limit) if limit >= 4 else ()
    if not smooth or len(smooth) < 2 or binary < wave // 8:
        return
    width = next_power_of_two(n)
    if not src.transposed and not spec.volume_strips:
        target = 1
    else:
        target = min(wave // 2, caps.max_shared_memory_bytes // (2 * width * size),
                     caps.max_threads_per_block * limit // width)
    if target < 1:
        return
    # Each lane computes its own plane and column from the logical
    # line index. Only the final global tile needs a tail mask.
    short_strips = spec.volume_strips and src.transposed and n <= wave * 2
    if short_strips:
        target = min(wave if n <= wave else wave // 4, caps.max_shared_memory_bytes // (2 * width * size),
                     caps.max_threads_per_block * max(smooth) // width)
    if target < 1:
        return
    pack = 1 << (target.bit_length() - 1)
    digits = cooperative_radices(binary, limit)
    for count in dict.fromkeys((pack, max(1, pack // 2), pack * 2)):
        if count * width * size > caps.max_shared_memory_bytes or count > spec.batch_hint:
            continue
        orders = [smooth]
        if odd <= limit and odd in SUPPORTED_CODELET_RADICES:
            orders = [(*digits, odd), (odd, *digits), smooth]
        if short_strips:
            # A sub-wave pencil uses the widest codelet at the write edge.
            orders.insert(0, tuple(reversed(smooth)) if n < wave else smooth)
        if not src.transposed and not spec.volume_strips:
            # A mixed middle digit can consume all non-wave factors in
            # one codelet without adding a narrow edge. On a longer row
            # keep four complex values live in the padded binary banks.
            middle = n // wave
            flanks = cooperative_radices(wave, limit)
            if n % wave == 0 and middle in SUPPORTED_CODELET_RADICES and middle <= limit and len(flanks) >= 2:
                orders.insert(0, (flanks[0], middle, *flanks[1:]))
            elif middle > limit and odd <= limit and odd in SUPPORTED_CODELET_RADICES:
                orders.insert(0, (*cooperative_radices(binary, 4), odd))
        for order in dict.fromkeys(orders):
            if not _qualified_volume_group(caps, spec, count, order):
                continue
            work = count * next_power_of_two(n // min(order))
            waves = _clamp_warps(caps, math.ceil(count * width / (wave * max(order))))
            if count * width > waves * wave * max(order):
                continue
            yield OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=order, batch_pack=count,
                block_size=work, num_warps=waves, smem_buffers=1, num_stages=caps.preferred_num_stages,
            )


def _table_volume_tiles(caps: HardwareCapabilities, spec: TransformSpec):
    """Issue contiguous column groups while leaving room for two resident CTAs."""
    src, dst = spec.input_axis, spec.output_axis
    n, size, wave = spec.length, spec.complex_bytes, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or not spec.volume_strips or spec.dtype != "complex64"
            or spec.kind != "leaf_c2c" or spec.real_boundary != "none" or spec.io_layout != "contiguous"
            or not src or not dst or not src.transposed or not dst.transposed or src.lines != dst.lines
            or src.inner_lines or dst.inner_lines or not is_power_of_two(n)
            or n < wave // 2):
        return
    # A compact inverse pencil can span several waves. Budget two
    # resident sectors in LDS instead of requiring both in one wave.
    sector = 64
    compact = (spec.direction == "inverse" and src.lines < spec.batch_hint
               and (src.row_pitch * size % sector or dst.row_pitch * size % sector))
    # A long pencil can revisit many sectors per wave. Use the full
    # batch footprint here, including all slices of a compact plane.
    streaming = (caps.multiprocessor_count > 0 and
                 spec.batch_hint * n * size > 8 * caps.multiprocessor_count * caps.max_shared_memory_bytes
                 and 4 * n * size <= caps.max_shared_memory_bytes)
    static = short_static_exchange(caps) and n <= 4 * wave
    if (n * sector > wave * cooperative_register_budget(caps, spec)
            and not streaming and not ((compact or static) and 2 * n * sector <= caps.max_shared_memory_bytes)):
        return
    radix = min(8, cooperative_radix_limit(caps, spec), caps.register_file_bytes_per_thread // (2 * size))
    if radix < 4:
        return
    radix = 1 << (radix.bit_length() - 1)
    digits, tail = divmod(n.bit_length() - 1, radix.bit_length() - 1)
    order = (radix,) * digits + ((1 << tail,) if tail else ())
    limit = min(wave, caps.max_shared_memory_bytes // (n * size), caps.max_threads_per_block * radix // n)
    if limit < 2:
        return
    full = 1 << (limit.bit_length() - 1)
    # A small pitch repeats within the volume. Use more independent
    # CTAs there and put the widest butterfly on the final stores.
    # A longer stride benefits from the wider contiguous transaction.
    short = (src.lines < spec.batch_hint and max(src.row_pitch, dst.row_pitch) * size
             <= wave * caps.register_file_bytes_per_thread)
    balanced = cooperative_radices(n, radix)
    reverse = tuple(reversed(balanced))
    preferred = full if n <= wave else (full // 4 if short and full // 4 >= 128 // size else full // 2)
    if not streaming and (short or static) and (src.row_pitch * size % sector or dst.row_pitch * size % sector):
        # A compact real spectrum may end one column past a sector.
        # Keep the next plane in the same bank and let its lane compute
        # a fresh base address. The last partial block uses row < nbatch.
        yield from _table_bank_tiles(caps, spec)
    for width in dict.fromkeys((preferred, full // 2, full, full // 4, 64 // size)):
        if width < 2 or width > full:
            continue
        for factors in dict.fromkeys((reverse if short else balanced, order, balanced,
                                      reverse, cooperative_radices(n, 4))):
            if not _qualified_volume_group(caps, spec, width, factors):
                continue
            waves = _clamp_warps(caps, math.ceil(width * n / (wave * max(factors))))
            if width * n > waves * wave * max(factors):
                continue
            yield OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=factors, batch_pack=width,
                smem_buffers=1, swizzle_smem=caps.supports_smem_swizzle, block_size=width * n // min(factors),
                num_warps=waves, num_stages=caps.preferred_num_stages,
            )


def _table_exchange_tiles(caps: HardwareCapabilities, spec: TransformSpec):
    """Keep one butterfly and its rotation temporaries within the lane budget."""
    n, wave = spec.length, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or spec.kind != "leaf_c2c" or spec.dtype != "complex64"
            or spec.real_boundary != "none" or spec.io_layout != "contiguous"
            or spec.resident_stockham_pack or spec.volume_strips or spec.dense_volume_axis
            or spec.volume_rotation or n < 4 * wave or n > MAX_POWER2_LEAF_LENGTH
            or n % wave or next_power_of_two(n) * spec.complex_bytes > caps.max_shared_memory_bytes):
        return
    src, dst = spec.input_axis, spec.output_axis
    if (not src or not dst or src.transposed != dst.transposed or src.inner_lines or dst.inner_lines
            or src.lines != dst.lines or src.lines < 4 * wave):
        return
    column = src.transposed
    limit = min(8, caps.register_file_bytes_per_thread // (2 * spec.complex_bytes))
    if limit < 4 or (column and not is_power_of_two(n)):
        return
    balanced = cooperative_radices(n, limit)
    if not balanced:
        return
    if (not column and is_power_of_two(n) and not spec.completion_signal
            and wave * caps.register_file_bytes_per_thread <= n * spec.complex_bytes
            <= 2 * wave * caps.register_file_bytes_per_thread):
        yield from _table_register_rows(caps, spec)
    small = cooperative_radices(n, 4)
    # Strip adjacent transforms on the strided edges. Leave a full grid
    # of row CTAs and bound the implicit scratch of a register permutation.
    sector = 64 // spec.complex_bytes
    pack_limit = min(sector, caps.max_shared_memory_bytes // (2 * n * spec.complex_bytes),
                     caps.max_threads_per_block * 4 // n)
    pack = math.gcd(src.lines, 1 << (max(1, pack_limit).bit_length() - 1)) if column else 1
    if column:
        pack = min(pack, sector // 2, 1 << ((n // (2 * wave)).bit_length() - 1))
    # An odd half-spectrum leaves one masked sector. The per-line
    # bounds on the global edges also protect a partial final CTA.
    full = min(sector, caps.max_shared_memory_bytes // (n * spec.complex_bytes),
               caps.max_threads_per_block * max(balanced) // n)
    full = 1 << (max(1, full).bit_length() - 1) if column else 1
    narrow = pack
    if column and (src.lines % sector or full * n * spec.complex_bytes <= caps.max_shared_memory_bytes // 2):
        pack = full
    short_column = column and n <= 4 * wave
    narrow_first = short_column or (not column and is_power_of_two(n))
    orders = (small, balanced) if narrow_first else (balanced, small)
    # Replace an isolated radix two with a full register digit at entry.
    # Preserve a power-of-four tail so the final store needs no padding.
    register_row = (not column and is_power_of_two(n) and small and small[-1] == 2
                    and limit >= 8 and n <= wave * limit)
    if register_row:
        orders = ((8, *cooperative_radices(n // 8, 4)), *orders)
    if is_power_of_two(n):
        radix = 1 << (limit.bit_length() - 1)
        digits, tail = divmod(n.bit_length() - 1, radix.bit_length() - 1)
        orders += ((radix,) * digits + ((1 << tail,) if tail else ()),)
    for width in dict.fromkeys((pack, full, narrow, max(1, narrow // 2), 1)):
        for order in dict.fromkeys(orders):
            if not order:
                continue
            work = width * next_power_of_two(n // min(order))
            digit = min(order) if register_row else max(order)
            waves = _clamp_warps(caps, math.ceil(width * n / (digit * wave)))
            if width * next_power_of_two(n) * spec.complex_bytes > caps.max_shared_memory_bytes:
                continue
            for registers in ((True, False) if register_row else (False, True)):
                if registers and (not is_power_of_two(n) or 2 * width * n * spec.complex_bytes
                                  > caps.max_shared_memory_bytes or width * n * spec.complex_bytes
                                  > waves * wave * caps.register_file_bytes_per_thread):
                    continue
                yield OptimizationConfig(
                    algorithm="stockham_reg" if registers else "coop_smem",
                    exchange="register_permute" if registers else "tle_smem",
                    io_mode="packed_u64", twiddle_mode="table_recurrence", stage_radices=order,
                    batch_pack=width, block_size=work, num_warps=waves, smem_buffers=1,
                    swizzle_smem=caps.supports_smem_swizzle and not registers and column,
                    num_stages=caps.preferred_num_stages,
                )


def _table_inverse_rows(caps: HardwareCapabilities, spec: TransformSpec):
    """Keep reflected bins in registers across short, contiguous real rows."""
    src, dst = spec.input_axis, spec.output_axis
    n, wave = spec.length, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or not spec.volume_strips or spec.dtype != "complex64"
            or spec.kind != "leaf_c2c" or spec.io_layout != "contiguous" or spec.direction != "inverse"
            or spec.real_boundary != "packed_c2r" or spec.volume_rotation
            or not src or not dst or src.transposed or dst.transposed or src.inner_lines or dst.inner_lines
            or src.lines != dst.lines or src.row_pitch != n + 1 or dst.row_pitch not in (2 * n, 2 * (n + 1))
            or not is_power_of_two(n) or not wave // 2 <= n <= 4 * wave):
        return
    # One narrow digit per lane. For shorter rows distribute four waves
    # across neighboring spectra. Keep a full wave per row at capacity.
    digit = 4
    # At high row counts the four-wave bank is sensitive to cache
    # placement. A single wave can cover all four neighboring codelets
    # without a cross-wave exchange or extra barriers.
    units = caps.multiprocessor_count
    footprint = spec.batch_hint * src.row_pitch * spec.complex_bytes
    if (n <= wave and units > 0 and footprint > units * caps.max_shared_memory_bytes
            and caps.register_file_bytes_per_thread >= 2 * digit * spec.complex_bytes):
        factors = cooperative_radices(n, digit)
        if factors and min(factors) == digit:
            pack = digit * wave // n
            yield OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=factors, real_boundary=spec.real_boundary,
                batch_pack=pack, block_size=wave, num_warps=1, smem_buffers=1,
                num_stages=caps.preferred_num_stages, swizzle_smem=caps.supports_smem_swizzle,
            )
    pack = 1 if n == wave * digit else 4 * wave * digit // n
    if (spec.batch_hint < 2 * pack * caps.multiprocessor_count or
            2 * pack * n * spec.complex_bytes > caps.max_shared_memory_bytes):
        return
    factors = cooperative_radices(n, digit)
    if factors and factors[-1] == 2:
        factors = tuple(reversed(cooperative_radices(n, 2 * digit)))
    waves = pack * n // (digit * wave)
    if (not factors or waves not in caps.legal_num_warps() or min(factors) != digit
            or 2 * max(factors) * spec.complex_bytes > caps.register_file_bytes_per_thread):
        return
    yield OptimizationConfig(
        algorithm="stockham_reg", exchange="register_permute", io_mode="packed_u64",
        twiddle_mode="table_recurrence", stage_radices=factors, real_boundary=spec.real_boundary,
        batch_pack=pack, block_size=pack * n // digit, num_warps=waves,
        smem_buffers=1, num_stages=caps.preferred_num_stages, packed_register_exchange=pack == 1,
    )


def _table_short_rows(caps: HardwareCapabilities, spec: TransformSpec):
    """Assign several short contiguous rows to the same register bank."""
    src, dst = spec.input_axis, spec.output_axis
    n, wave = spec.length, caps.warp_size
    if (not spec.volume_strips or not prefers_axis_exchange(caps, spec) or not is_power_of_two(n)
            or spec.real_boundary != "none" or not wave <= n <= 2 * wave
            or not src or not dst or src.transposed or dst.transposed or spec.completion_signal
            or src.row_pitch != n or dst.row_pitch != n):
        return
    radix = min(8, 4 * n // wave)
    pack = 2 * radix
    if spec.batch_hint < 2 * pack * caps.multiprocessor_count:
        return
    for candidate in _table_bank_tiles(caps, spec):
        if candidate.batch_pack == pack and max(candidate.stage_radices) == radix:
            yield candidate


def _table_bank_tiles(caps: HardwareCapabilities, spec: TransformSpec):
    """Compare packed permutations with LDS exchange under the same line layout."""
    n, size, wave = spec.length, spec.complex_bytes, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or spec.kind != "leaf_c2c" or spec.dtype != "complex64"
            or spec.real_boundary != "none" or spec.packed_fourstep_axis or spec.coalesced_fourstep
            or spec.io_layout not in ("fourstep_row", "fourstep_col", "contiguous")
            or spec.vector_axis_fft or spec.disjoint_complex_bands or spec.volume_rotation
            or spec.dense_volume_axis or spec.single_outer_batch or n < wave // 2
            or next_power_of_two(n) * size > caps.max_shared_memory_bytes):
        return
    fourstep = spec.io_layout != "contiguous"
    src, dst = spec.input_axis, spec.output_axis
    if fourstep:
        lines = spec.n2 if spec.io_layout == "fourstep_row" else spec.n1
        if src or dst or lines < wave or spec.batch_hint % lines:
            return
    elif src and dst:
        if src.inner_lines or dst.inner_lines or src.lines != dst.lines or src.transposed != dst.transposed:
            return
        if src.transposed:
            lines = src.lines
        elif spec.volume_strips and wave <= n <= 2 * wave:
            lines = min(src.lines, wave // 2, 16 * n // wave)
        else:
            lines = min(4, src.lines)
        if not (spec.volume_strips or spec.resident_stockham_pack) and n <= 2 * wave:
            lines = min(lines, 64 // size)
    elif src or dst or not spec.resident_stockham_pack:
        return
    else:
        lines = 1
    binary = n & -n
    odd = n // binary
    limit = min(8, cooperative_register_budget(caps, spec) // (2 * size))
    if binary < wave // 4 or odd not in (1, 3, 5, 7) or limit < max(odd, 4):
        return
    padded = next_power_of_two(n)
    width = min(lines, wave, caps.max_shared_memory_bytes // (size * padded),
                caps.max_threads_per_block * limit // padded)
    if width < 1:
        return
    full = 1 << (width.bit_length() - 1)
    for pack in dict.fromkeys((max(1, full // 2), full, max(1, full // 4), 1)):
        for radix in dict.fromkeys((limit, 4)):
            digits = cooperative_radices(binary, radix)
            order = (*digits, odd) if odd > 1 else digits
            if len(order) < 2:
                continue
            waves = _clamp_warps(caps, math.ceil(pack * padded / (wave * max(order))))
            if pack * padded > waves * wave * max(order):
                continue
            yield OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=order, packed_register_exchange=True,
                io_layout=spec.io_layout, batch_pack=1 if fourstep else pack, inner_pack=pack if fourstep else 1,
                fourstep_twiddle="recurrence" if spec.io_layout == "fourstep_row" else "compute",
                block_size=pack * next_power_of_two(n // min(order)), num_warps=waves,
                smem_buffers=1, num_stages=caps.preferred_num_stages,
            )


def _mixed_phase_banks(caps, spec, cfg):
    """Reuse a short cross-axis phase chain on a mixed one-dimensional row."""
    if (spec.kind != "leaf_c2c" or spec.io_layout != "fourstep_row" or spec.real_boundary != "none"
            or spec.dtype != "complex64" or spec.input_axis or spec.output_axis or spec.single_outer_batch
            or spec.completion_signal or spec.coalesced_fourstep or spec.volume_strips
            or caps.warp_size <= 32 or not prefers_axis_exchange(caps, spec)
            or cfg.algorithm != "coop_smem" or cfg.exchange != "tle_smem" or cfg.io_mode != "packed_u64"
            or cfg.reverse_fourstep_axis != "none" or cfg.smem_buffers != 1
            or cfg.fourstep_twiddle != "table" or cfg.reuse_fourstep_table or is_power_of_two(spec.length)):
        return cfg
    # The balanced three-stage row has already assigned enough lanes to
    # the phase stores. Reuse a step and periodic anchors when a final
    # butterfly would otherwise read at least a sector of coefficients.
    compact = 4 * cfg.inner_pack * next_power_of_two(spec.length) * spec.complex_bytes <= caps.max_shared_memory_bytes
    dense = spec.batch_hint >= 4 * cfg.inner_pack * caps.multiprocessor_count
    if (not spec.packed_fourstep_axis and len(cfg.stage_radices) == 3 and (compact or dense)
            and cfg.inner_pack * spec.complex_bytes >= 32
            and cfg.stage_radices[-1] * spec.complex_bytes >= 64
            and spec.length // cfg.stage_radices[-1] * cfg.inner_pack <= caps.warp_size * cfg.num_warps):
        return replace(cfg, fourstep_twiddle="recurrence")
    if (not spec.packed_fourstep_axis or not spec.fused_packed_inverse_row or spec.direction != "inverse"
            or cfg.stage_radices or not cfg.pfa_active(spec, caps)):
        return cfg
    # A composite first digit would keep both halves of the Hermitian
    # spectrum live simultaneously. Swapping the coprime digits moves
    # that expansion to the ordinary second butterfly.
    high, low = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
    if high <= max(SUPPORTED_CODELET_RADICES) or low not in SUPPORTED_CODELET_RADICES:
        return cfg
    pack, warps = 2 * cfg.inner_pack, 2 * cfg.num_warps
    # Preserve lanes per line, group up to a sector, and budget two
    # independent local tiles. Keep the original grid if either is tight.
    if (pack > spec.n2 or pack * spec.complex_bytes > 64 or warps not in caps.legal_num_warps()
            or 2 * pack * next_power_of_two(spec.length) * spec.complex_bytes > caps.max_shared_memory_bytes):
        return cfg
    return replace(cfg, reverse_fourstep_axis="row", inner_pack=pack, num_warps=warps,
                   block_size=2 * cfg.block_size, fourstep_twiddle="recurrence")


def _balance_mixed_banks(caps, spec, cfg, *, include_dense=False):
    """Bound live values in mixed, unpitched Four-Step butterflies."""
    inverse_tail = spec.packed_fourstep_axis and spec.io_layout == "fourstep_col" and spec.direction == "inverse"
    if (spec.io_layout not in ("fourstep_row", "fourstep_col") or spec.kind != "leaf_c2c"
            or spec.dtype != "complex64" or spec.real_boundary != "none"
            or spec.input_axis or spec.output_axis or spec.coalesced_fourstep
            or (spec.packed_fourstep_axis and not inverse_tail)
            or spec.completion_signal or spec.single_outer_batch or cfg.stage_radices
            or cfg.algorithm != "coop_smem" or cfg.exchange != "tle_smem" or cfg.io_mode != "packed_u64"
            or cfg.swizzle_smem or cfg.smem_buffers != 1 or cfg.inner_pack < 2
            or cfg.reverse_fourstep_axis != "none" or is_power_of_two(spec.length)
            or caps.warp_size <= 32 or not prefers_axis_exchange(caps, spec)):
        return cfg
    n, pack, wave = spec.length, cfg.inner_pack, caps.warp_size
    other = spec.n2 if spec.io_layout == "fourstep_row" else spec.n1
    limit = cooperative_radix_limit(caps, spec)
    budget = cooperative_register_budget(caps, spec) // spec.complex_bytes
    original = cooperative_radices(n, limit, fused=True)
    if (not original or max(original) <= budget or not other or spec.batch_hint % other
            or pack * next_power_of_two(n) * spec.complex_bytes > caps.max_shared_memory_bytes // 2):
        return cfg
    # A large composite can expand to a whole set of simultaneously
    # live temporaries. Factor it again using just native butterflies.
    order = cooperative_radices(n, min(limit, budget)) or original
    if len(order) != 3 or not all(r in SUPPORTED_CODELET_RADICES for r in order):
        return cfg
    # A compact strip admits four resident blocks. At high grid
    # occupancy a third pass through LDS can cost more than the extra
    # registers. Likewise, keep an irreducible digit's existing lanes.
    compact = 4 * pack * next_power_of_two(n) * spec.complex_bytes <= caps.max_shared_memory_bytes
    # The inverse real tail streams its packed outputs without a phase
    # table. It can trade a composite digit for one more local pass
    # even when four independent strips fit. Leave the input recovery
    # and its root-table contract alone.
    if inverse_tail and (len(original) != 2 or max(original) <= max(SUPPORTED_CODELET_RADICES)
                         or max(order) > budget):
        return cfg
    if (not include_dense and not inverse_tail and (compact or order == original)
            and spec.batch_hint >= 4 * pack * caps.multiprocessor_count):
        return cfg
    low = next_power_of_two(n // max(order))
    high = next_power_of_two(n // min(order))
    work = pack * max(low, high // 2)
    warps = _clamp_warps(caps, math.ceil(work / wave))
    if work > warps * wave or warps <= cfg.num_warps:
        return cfg
    if spec.io_layout == "fourstep_row":
        # The terminal digit must share physical lanes with the phase.
        last = min(r for r in order if pack * (n // r) <= warps * wave)
        digits = list(order)
        digits.remove(last)
        order = (*digits, last)
    return replace(cfg, stage_radices=order, block_size=pack * high, num_warps=warps,
                   use_pfa=cfg.use_pfa and not inverse_tail)


def _mixed_phase_order(caps, spec, order, limit):
    """Keep the final butterfly and the inter-axis rotation in the same lanes."""
    n = spec.length
    budget = cooperative_register_budget(caps, spec)
    if (spec.packed_fourstep_axis or spec.io_layout != "fourstep_row" or is_power_of_two(n)
            or len(order) < 4 or caps.warp_size <= 32
            or next_power_of_two(n) * spec.complex_bytes > caps.warp_size * budget):
        return order
    # If both terminal layouts already fit the physical lane bank,
    # a larger butterfly can raise register demand without removing
    # any layout exchanges.
    if next_power_of_two(n // order[-1]) <= next_power_of_two(n // max(order)):
        return order
    fused = cooperative_radices(n, min(2 * limit, budget // spec.complex_bytes), fused=True)
    if not 2 <= len(fused) < len(order):
        return order
    # Physical lanes follow the largest butterfly. A wider bank at
    # the phase stores would alternate scalar and vector layouts.
    lanes = next_power_of_two(n // max(fused))
    last = min((d for d in fused if is_power_of_two(d) and n // d <= lanes), default=0)
    if not last or next_power_of_two(n // min(fused)) > 2 * lanes:
        return order
    digits = sorted(fused)
    digits.remove(last)
    return (*digits, last)


def _table_fourstep_tiles(caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
                          *, balance_rows=True):
    """Pack neighboring lines of one smooth plane into a short-radix local exchange."""
    if (not prefers_axis_exchange(caps, spec) or spec.kind != "leaf_c2c" or spec.dtype != "complex64"
            or spec.real_boundary != "none" or spec.io_layout not in ("fourstep_row", "fourstep_col")
            or cfg.algorithm not in ("coop_smem", "wave_dif", "stockham_reg", "dif_register")
            or cfg.io_mode != "packed_u64" or spec.input_axis or spec.output_axis
            or spec.coalesced_fourstep or min(spec.n1, spec.n2) <= 0):
        return
    n, wave = spec.length, caps.warp_size
    other = spec.n2 if spec.io_layout == "fourstep_row" else spec.n1
    wide_phase = _sparse_fourstep_phase(caps, spec)
    phase_budget = 2 * wave * caps.register_file_bytes_per_thread
    if (wide_phase and is_power_of_two(n) and is_power_of_two(other)
            and min(n, other) * 64 >= phase_budget
            and (spec.packed_fourstep_axis or max(n, other) * 64 > phase_budget)):
        return
    # A tall, narrow producer already coalesces the entire direct
    # phase table. Do not introduce a serial recurrence on its long edge.
    if (not spec.packed_fourstep_axis and spec.io_layout == "fourstep_row"
            and n >= 4 * other and cfg.fourstep_twiddle == "table"):
        return
    # Keep the wave-only route for a single sparse plane with two
    # short axes. The extra LDS traffic costs more than the narrow load.
    if (not spec.packed_fourstep_axis and spec.batch_hint == other and max(n, other) <= 2 * wave
            and is_power_of_two(n) and is_power_of_two(other)):
        return
    # If a short binary column already moves an entire sector with
    # two butterflies, splitting that last pair adds an exchange
    # without improving either occupancy or transaction width.
    if (not spec.packed_fourstep_axis and spec.io_layout == "fourstep_col" and n < other
            and is_power_of_two(n) and is_power_of_two(other) and n <= 4 * wave
            and cfg.inner_pack * spec.complex_bytes >= 64 and cfg.algorithm == "coop_smem"):
        return
    # Dense binary grids can already fill an entire local-memory tile.
    if (not spec.packed_fourstep_axis and spec.batch_hint > other and n > 8 * wave
            and is_power_of_two(n) and is_power_of_two(other)):
        return
    # The producer and consumer each use one CTA-local buffer.
    # A wider padded axis can trade half the line count for another
    # wave of register budget while retaining two resident tiles.
    register_waves = 1 if spec.packed_fourstep_axis and caps.supports_wave_gather else 2
    if (min(n, other) < wave or spec.batch_hint < other or spec.batch_hint % other
            or next_power_of_two(n) * spec.complex_bytes >
            register_waves * wave * caps.register_file_bytes_per_thread):
        return
    limit = min(8, cooperative_register_budget(caps, spec) // (2 * spec.complex_bytes))
    if limit < 4:
        return
    order = cooperative_radices(n, limit)
    if not order and spec.fused_packed_forward_col:
        # A non-binary prime can exceed the two-bank budget. A
        # factored column still needs only one codelet at a time.
        ceiling = min(2 * limit, cooperative_register_budget(caps, spec) // spec.complex_bytes)
        order = cooperative_radices(n, ceiling, fused=True)
    if not order or len(order) < 2:
        return
    short_order = order
    order = _mixed_phase_order(caps, spec, order, limit)
    if (spec.packed_fourstep_axis and not is_power_of_two(n) and len(order) >= 4
            and spec.batch_hint >= wave * wave and spec.batch_hint >= 2 * other
            and next_power_of_two(n) * spec.complex_bytes <= wave * cooperative_register_budget(caps, spec)):
        # Keep short digits for axes needing two register banks. With one
        # bank, combining digits can avoid several padded LDS exchanges.
        fused = cooperative_radices(n, min(2 * limit, caps.register_file_bytes_per_thread // spec.complex_bytes),
                                    fused=True)
        if 2 <= len(fused) < len(order):
            order = fused
    padded = next_power_of_two(n)
    max_width = min(64 // spec.complex_bytes, other,
                    caps.max_shared_memory_bytes // (2 * padded * spec.complex_bytes),
                    max(order) * caps.max_threads_per_block // padded)
    if max_width < 2:
        return
    width = 1 << (max_width.bit_length() - 1)
    compact = cooperative_radices(n, 4)
    # A single packed grid may leave processors idle on the terminal
    # pass. Halve the line count for register-sized binary columns to
    # expose more blocks while retaining contiguous adjacent loads.
    if (short_static_exchange(caps) and spec.io_layout == "fourstep_col" and spec.packed_fourstep_axis
            and is_power_of_two(n) and n * spec.complex_bytes >= wave * caps.register_file_bytes_per_thread
            and width >= 4 and spec.batch_hint == other and other < width * caps.multiprocessor_count):
        width //= 2
    preferred = order
    if not is_power_of_two(n):
        # Place the odd digit on an edge with a full binary bank.
        preferred = tuple(sorted(order, key=lambda d: n // d != next_power_of_two(n // d), reverse=True))
    elif spec.io_layout == "fourstep_row" and order[-1] < max(order):
        # Emit the rotation when the last digit occupies exactly the
        # physical lane bank. A padded tail otherwise forces the phase
        # and the codelet to exchange twice. Preserve contiguous edges.
        if (n <= 4 * wave and short_static_exchange(caps) and not spec.fused_packed_inverse_row
                and spec.batch_hint > other and spec.batch_hint >= width * caps.multiprocessor_count
                and len(order) < len(compact)):
            # Finish a populated row with the largest digit, unless the
            # producer is already carrying a reflected input pair.
            preferred = tuple(reversed(order))
        elif n <= 4 * wave:
            preferred = compact
        else:
            high = max(order)
            digits = list(order)
            digits.remove(high)
            preferred = (*digits, high)
    # A dense binary row can trade registers for one more resident wave.
    # Keep a full grid after widening and leave room for two local tiles.
    if (balance_rows and wave > 32 and caps.supports_wave_gather and caps.supports_smem_swizzle
            and spec.io_layout == "fourstep_row" and is_power_of_two(n)
            and spec.batch_hint > other and not spec.single_outer_batch and not spec.completion_signal
            and spec.batch_hint >= width * caps.multiprocessor_count):
        if (spec.fused_packed_inverse_row and len(order) == 2 and len(compact) == 3
                and spec.batch_hint >= 2 * width * caps.multiprocessor_count
                and 2 * width <= other and other % (2 * width) == 0
                and 4 * width * n * spec.complex_bytes <= caps.max_shared_memory_bytes
                and 2 * width * n // min(compact) <= caps.max_threads_per_block):
            # Hermitian recovery reads two inputs per digit. Split the
            # first butterfly before increasing the contiguous line count.
            width *= 2
            preferred = compact
        elif (not spec.packed_fourstep_axis and len(order) == 3 and order[0] > order[1] == order[2]
              and len(compact) > len(order) and n <= 2 * wave):
            # Finish with the largest digit so the twiddle and store use
            # the same physical lanes without an extra binary exchange.
            preferred = (*order[1:], order[0])
    widths = (width, width // 2, 2 * width)
    if spec.fused_packed_forward_col and not caps.supports_wave_gather:
        widths += (width // 4,)
    for pack in widths:
        if pack > other or pack * padded * spec.complex_bytes > caps.max_shared_memory_bytes:
            continue
        for factors in dict.fromkeys((preferred, order, short_order, compact)):
            if not factors or (spec.fused_packed_forward_col and (
                    pack < 2 or (caps.supports_wave_gather and (pack * next_power_of_two(n // factors[-1])) % wave))):
                continue
            live = pack * next_power_of_two(n // max(factors))
            warps = _clamp_warps(caps, math.ceil(live / wave))
            if live > warps * wave:
                continue
            yield OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", io_mode="packed_u64",
                io_layout=spec.io_layout, stage_radices=factors, inner_pack=pack, num_warps=warps,
                block_size=pack * next_power_of_two(n // min(factors)), num_stages=caps.preferred_num_stages,
                twiddle_mode="table_recurrence",
                fourstep_twiddle=(("fast_trig" if wide_phase else "recurrence")
                                  if spec.io_layout == "fourstep_row" else "compute"),
                smem_buffers=1, swizzle_smem=caps.supports_smem_swizzle and is_power_of_two(n), use_pfa=False,
            )


def _select_plane_axis_config(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    src, dst = spec.input_axis, spec.output_axis
    if spec.io_layout != "contiguous":
        return cfg
    if cfg.exchange != "global_stage":
        tile = next(_table_exchange_tiles(caps, spec), None)
        if tile is not None:
            # A paired local access preserves the row lane order. Splitting
            # the last column digit changes the global write schedule and
            # is sensitive to the enclosing plan. Measure that separately.
            if not src.transposed and _can_tile_plane_access(caps, spec, tile):
                return replace(tile, packed_smem=True)
            return tile
    real_axis = _packed_scalar_axis(spec)
    if real_axis and (
        real_axis.transposed or real_axis.row_pitch % 2 or real_axis.plane_pitch % 2
        or (real_axis.inner_lines > 0 and real_axis.group_pitch % 2)
    ):
        cfg = replace(cfg, io_mode="scalar")
    if vector_io_supported(caps, spec) and vector_volume_axis(spec):
        row_width = 2 * spec.length if spec.real_boundary == "packed_c2r" else spec.length
        local = vector_local_elements(caps, spec) // row_width
        if local >= VECTOR_DIF_SECTOR_WORDS:
            pack = math.gcd(src.lines, 1 << (local.bit_length() - 1))
            return replace(cfg, algorithm="vector_radix4", exchange="register_permute",
                           io_mode="vector_interleaved", twiddle_mode="table",
                           batch_pack=pack, block_size=spec.length, num_warps=1)
    if (src and dst and vector_io_supported(caps, spec) and spec.vector_structured_axis
            and spec.real_boundary == "packed_c2r" and is_power_of_two(spec.length)
            and src.transposed and not dst.transposed and not (src.inner_lines or dst.inner_lines)
            and src.lines == dst.lines == src.row_pitch
            and src.plane_pitch == src.lines * (spec.length + 1)
            and dst.row_pitch == 2 * spec.length and dst.plane_pitch == dst.lines * dst.row_pitch):
        # Read adjacent transforms from the column FFT output and unpack the
        # Hermitian half-spectrum after rotating the tile in local memory.
        available = min(src.lines, caps.max_shared_memory_bytes // (24 * spec.length * spec.complex_bytes))
        if available:
            pack = math.gcd(src.lines, 1 << min(3, available.bit_length() - 1))
            if pack >= VECTOR_DIF_SECTOR_WORDS // 2:
                return replace(cfg, algorithm="vector_radix4", exchange="register_permute",
                               io_mode="vector_interleaved", twiddle_mode="table", batch_pack=pack,
                               block_size=spec.length, num_warps=1)
    if vector_io_supported(caps, spec) and vector_padded_columns(spec):
        sector = 4 * VECTOR_DIF_SECTOR_WORDS // spec.complex_bytes
        local = caps.max_shared_memory_bytes // (12 * spec.length * spec.complex_bytes)
        if local >= sector:
            work = math.ceil(spec.batch_hint / caps.multiprocessor_count)
            lanes = min(local, 64, max(sector, work))
            return replace(cfg, algorithm="vector_radix4", exchange="register_permute",
                           io_mode="vector_interleaved", twiddle_mode="table", batch_pack=1,
                           block_size=spec.length, tile_size=1 << (lanes.bit_length() - 1), num_warps=1)
    if (src and dst and vector_io_supported(caps, spec)
            and cfg.algorithm == "ct2d_register" and spec.real_boundary != "none"
            and not src.transposed and not (src.inner_lines or dst.inner_lines)
            and spec.batch_hint >= 8 * caps.multiprocessor_count):
        # The scalar mixed-radix leaf otherwise needs one launch block for
        # each short row. Carry adjacent rows in the same register tile.
        resident = vector_local_elements(caps, spec) // (4 * cfg.block_size)
        sector_rows = 4 * VECTOR_DIF_SECTOR_WORDS // spec.complex_bytes
        if resident >= sector_rows:
            if dense_vector_real_rows(spec):
                # Pack complete sectors even when the row width is odd.
                available = min(resident * 2, spec.batch_hint // (2 * caps.multiprocessor_count))
                pack = 1 << (available.bit_length() - 1)
                return replace(cfg, io_mode="vector_interleaved", batch_pack=pack, use_pfa=True)
            return replace(cfg, batch_pack=sector_rows)
    if (src and dst and vector_io_supported(caps, spec) and spec.vector_structured_axis
            and spec.real_boundary == "none" and not spec.completion_signal
            and not src.transposed and dst.transposed and not (src.inner_lines or dst.inner_lines)
            and src.lines == dst.lines == dst.row_pitch and src.row_pitch == spec.length
            and is_power_of_two(spec.length)):
        local_pack = vector_local_elements(caps, spec) // spec.length
        # Keep one sector of each component together while spreading
        # a single plane over the available vector cores.
        if spec.batch_hint == src.lines and src.lines < VECTOR_DIF_SECTOR_WORDS * caps.multiprocessor_count:
            local_pack = min(local_pack, VECTOR_DIF_SECTOR_WORDS)
        sector_rows = 2 * VECTOR_DIF_SECTOR_WORDS // spec.complex_bytes
        if local_pack >= sector_rows:
            pack = math.gcd(src.lines, 1 << (local_pack.bit_length() - 1))
            if (pack >= sector_rows and dst.plane_pitch % sector_rows == 0
                    and src.plane_pitch >= src.lines * spec.length
                    and dst.plane_pitch >= dst.lines * spec.length):
                return replace(cfg, algorithm="vector_radix4", exchange="register_permute",
                               io_mode="vector_interleaved", twiddle_mode="table",
                               batch_pack=pack, block_size=spec.length, num_warps=1)
    if (src and dst and vector_io_supported(caps, spec) and spec.real_boundary == "none"
            and src.transposed and dst.transposed and not (src.inner_lines or dst.inner_lines)
            and src.lines == dst.lines == src.row_pitch == dst.row_pitch
            and is_power_of_two(spec.length) and spec.length >= 4
            and (spec.batch_hint >= 8 * caps.multiprocessor_count
                 or (spec.batch_hint >= caps.multiprocessor_count and spec.length * spec.complex_bytes
                     <= 4 * VECTOR_DIF_SECTOR_WORDS * VECTOR_DIF_SECTOR_WORDS))):
        local_pack = vector_local_elements(caps, spec) // (2 * spec.length)
        pack = math.gcd(src.lines, 1 << (max(1, local_pack).bit_length() - 1))
        if pack * spec.complex_bytes >= 4 * VECTOR_DIF_SECTOR_WORDS:
            return replace(cfg, algorithm="vector_radix4", exchange="register_permute",
                           io_mode="vector_interleaved", twiddle_mode="table",
                           batch_pack=pack, block_size=spec.length, num_warps=1)
    if (src and dst and vector_io_supported(caps, spec)
            and not src.transposed and not dst.transposed
            and not src.inner_lines and not dst.inner_lines
            and spec.length >= 2 and is_power_of_two(spec.length)
            and spec.batch_hint >= 8 * caps.multiprocessor_count):
        input_width = 2 * spec.length if spec.real_boundary == "packed_r2c" else (
            spec.length + 1 if spec.real_boundary == "packed_c2r" else spec.length
        )
        output_width = 2 * spec.length if spec.real_boundary == "packed_c2r" else (
            spec.length + 1 if spec.real_boundary == "packed_r2c" else spec.length
        )
        # Reserve space for the compiler's masks, index vectors and
        # radix exchange in addition to the input/output tiles.
        resident = caps.max_shared_memory_bytes // (24 * spec.length * spec.complex_bytes)
        if (resident and src.row_pitch == input_width and dst.row_pitch == output_width
                and src.plane_pitch == src.lines * input_width
                and dst.plane_pitch == dst.lines * output_width):
            # Both bases reduce to a dense linear row offset, so a pack
            # may cross a plane boundary. The row mask handles the final tail.
            per_core = spec.batch_hint // (2 * caps.multiprocessor_count)
            available = min(resident, per_core)
            pack = 1 << (available.bit_length() - 1)
            short, long = vector_ct_factors(spec.length)
            algorithm = "vector_ct2d" if short >= 4 and long >= 16 else "vector_radix4"
            if (dense_vector_real_rows(spec) and spec.real_boundary == "packed_c2r"
                    and _sliced_inverse_fits(caps, spec)):
                algorithm = "vector_radix4"
            return replace(cfg, algorithm=algorithm, exchange="register_permute",
                           io_mode="vector_interleaved", twiddle_mode="table",
                           batch_pack=pack, block_size=spec.length, num_warps=1)
    if (src and dst and caps.is_simt and not caps.supports_fast_trig
            and not caps.supports_tle_smem and cfg.algorithm == "dif_register"
            and cfg.twiddle_mode == "recurrence" and spec.real_boundary == "none"
            and not src.transposed and not dst.transposed
            and src.row_pitch == dst.row_pitch == spec.length
            and spec.length * spec.complex_bytes >= caps.warp_size * caps.register_file_bytes_per_thread
            and spec.batch_hint >= 8 * caps.multiprocessor_count):
        # Reuse the base phase across the dense set of rows and retain
        # the radix recurrence for the remaining powers.
        return replace(cfg, twiddle_mode="table_recurrence")
    if (src and dst and not src.transposed and dst.transposed and dst.inner_lines
            and cfg.algorithm == "dit_register" and cfg.io_mode == "packed_u64"
            and spec.real_boundary == "none" and not caps.supports_tle_smem
            and caps.warp_size > 32 and spec.batch_hint >= 8 * caps.multiprocessor_count):
        # Use a wider strip of adjacent outputs when the live short FFTs
        # fit in the registers already assigned to the block.
        registers = cfg.num_warps * caps.warp_size * caps.register_file_bytes_per_thread
        resident = min(caps.warp_size // 2, registers // (2 * spec.length * spec.complex_bytes))
        if resident > cfg.leaf_pack:
            aligned = math.gcd(src.inner_lines or src.lines, dst.inner_lines)
            pack = math.gcd(aligned, 1 << (resident.bit_length() - 1))
            if pack > cfg.leaf_pack:
                return replace(cfg, batch_pack=pack)
    if (src and dst and not src.transposed and dst.transposed
            and not src.inner_lines and not dst.inner_lines and src.row_pitch == spec.length
            and dst.row_pitch == dst.lines and src.lines == dst.lines
            and cfg.algorithm == "thread_local" and cfg.io_mode == "packed_u64"
            and not spec.completion_signal and spec.real_boundary == "none"
            and caps.warp_size > 32 and caps.supports_wave_gather and caps.supports_fast_trig
            and caps.supports_tle_smem and is_power_of_two(spec.length)
            and caps.warp_size // 4 <= spec.length < caps.warp_size
            and spec.batch_hint >= 8 * caps.warp_size * caps.multiprocessor_count):
        # Read several contiguous short rows together, then distribute
        # their frequency columns across the wave for the transposed edge.
        warps = _clamp_warps(caps, 4)
        pack = warps * caps.warp_size // spec.length
        return replace(cfg, algorithm="wave_dif", exchange="wave_gather",
                       twiddle_mode="fast_trig", block_size=spec.length * pack,
                       batch_pack=pack, num_warps=warps, wave_radix=1,
                       reorder_output_in_wave=True)
    both_strided = src and dst and src.transposed and dst.transposed
    if spec.length == 1 or (both_strided and spec.real_boundary == "none" and
            spec.batch_hint >= caps.warp_size * caps.multiprocessor_count and
            spec.length <= caps.warp_size and 2 * spec.length * spec.complex_bytes <=
            8 * caps.register_file_bytes_per_thread):
        axis = src or dst
        pack = min(caps.warp_size, next_power_of_two(axis.lines))
        return replace(cfg, algorithm="thread_local", exchange="thread_local",
                       twiddle_mode="compute", block_size=pack, batch_pack=pack,
                       num_warps=1, wave_radix=0, reorder_output_in_wave=False)
    if cfg.algorithm == "wave_dif" and cfg.twiddle_mode == "compute":
        cfg = replace(cfg, twiddle_mode="table")
    if (src and dst and not src.inner_lines and not dst.inner_lines
            and spec.dtype == "complex64" and cfg.io_mode == "packed_u64"
            and caps.warp_size > 32 and caps.supports_wave_gather and caps.supports_fast_trig
            and not spec.completion_signal and is_power_of_two(spec.length)
            and caps.warp_size // 2 <= spec.length <= 2 * caps.warp_size
            and spec.batch_hint <= 8 * caps.multiprocessor_count):
        wave = caps.warp_size
        tile_bytes = spec.length * spec.complex_bytes
        if spec.real_boundary in ("none", "packed_r2c_direct") and spec.length >= wave:
            # Keep independent rows in different waves even when a compact
            # spectrum has a tail. Each row needs at most two values per lane.
            wanted = min(8, max(4, spec.batch_hint // max(1, caps.multiprocessor_count // 4)))
            pack = _clamp_warps(caps, wanted)
            if 2 * tile_bytes <= wave * caps.register_file_bytes_per_thread:
                return replace(cfg, algorithm="wave_dif", exchange="wave_gather",
                               twiddle_mode="fast_trig", batch_pack=pack, num_warps=pack,
                               block_size=wave * pack, wave_radix=spec.length // wave,
                               reorder_output_in_wave=not dst.transposed, swizzle_smem=False)
        if spec.real_boundary == "packed_r2c":
            split = spec.ct2d_split()
            if split:
                lanes = max(map(next_power_of_two, split))
                pack = min(16, max(4, next_power_of_two(spec.batch_hint) // 8))
                return replace(cfg, algorithm="ct2d_register", exchange="register_permute",
                               twiddle_mode="table", batch_pack=pack, block_size=spec.length,
                               num_warps=_clamp_warps(caps, math.ceil(pack * lanes / wave)),
                               wave_radix=0, reorder_output_in_wave=False)
    if (src and dst and caps.supports_wave_gather and caps.warp_size > 32
            and spec.real_boundary == "packed_r2c"
            and not src.transposed and not dst.transposed and is_power_of_two(spec.length)
            and caps.warp_size // 2 <= spec.length <= caps.warp_size
            and (split := spec.ct2d_split()) is not None):
        if spec.dtype == "complex128":
            # Keep the FFT and its Hermitian exchange in one wave. On a dense
            # grid, distribute the rows over smaller tiles to expose more CTAs.
            sparse = spec.batch_hint < 4 * caps.multiprocessor_count
            tile = (2 if sparse else 1) * caps.warp_size
            if 2 * tile * spec.complex_bytes <= caps.warp_size * caps.register_file_bytes_per_thread:
                return replace(cfg, algorithm="dit_register", exchange="register_permute",
                               twiddle_mode="table", batch_pack=tile // spec.length,
                               block_size=spec.length, num_warps=1, wave_radix=0,
                               reorder_output_in_wave=False)
            return cfg
        lanes = max(map(next_power_of_two, split))
        # Keep enough row tiles to cover the compute units before filling
        # the rest of each wave with independent transforms.
        resident_lines = max(1, spec.batch_hint // caps.multiprocessor_count)
        wanted = min(caps.warp_size // lanes, resident_lines)
        pack = 1 << (wanted.bit_length() - 1)
        return replace(cfg, algorithm="ct2d_register", exchange="register_permute",
                       twiddle_mode="table", batch_pack=pack,
                       block_size=spec.length, num_warps=1, wave_radix=0,
                       reorder_output_in_wave=False)
    if (spec.real_boundary == "packed_c2r" and not caps.supports_fast_trig
            and 2 <= spec.length <= caps.warp_size and is_power_of_two(spec.length)
            and spec.ct2d_split() is not None):
        pack = _choose_batch_pack(caps, spec, max_elements_per_block=2 * caps.warp_size)
        return replace(cfg, algorithm="ct2d_register", exchange="register_permute",
                       twiddle_mode="table", batch_pack=pack, block_size=spec.length,
                       num_warps=1, wave_radix=0, reorder_output_in_wave=False)

    strided = (src and src.transposed) or (dst and dst.transposed)
    if (src and dst and strided and caps.warp_size >= 64 and caps.supports_wave_gather
            and spec.real_boundary == "none" and is_power_of_two(spec.length)
            and spec.batch_hint >= 8 * caps.multiprocessor_count):
        wave_bytes = caps.warp_size * caps.register_file_bytes_per_thread
        aligned = math.gcd(src.inner_lines, dst.inner_lines)
        tile_bytes = spec.length * spec.complex_bytes
        if grouped_pitched_axis(spec) and spec.length >= 16 * caps.warp_size:
            target = min(8, max(caps.legal_num_warps()))
            budgeted_pack = max(1, min(4, target * wave_bytes // (2 * tile_bytes)))
            pack = math.gcd(aligned, 1 << (budgeted_pack.bit_length() - 1))
            if pack >= 2:
                return replace(cfg, algorithm="dit_register", exchange="register_permute",
                               twiddle_mode="compute", batch_pack=pack, block_size=spec.length,
                               num_warps=target, smem_buffers=1, swizzle_smem=False,
                               wave_radix=0, reorder_output_in_wave=False)
        if _wide_pitched_axis(caps, spec) and caps.warp_size <= spec.length <= 2 * caps.warp_size:
            lanes = caps.warp_size // 2
            radix = spec.length // lanes
            pack = math.gcd(aligned, 2 * min(8, max(caps.legal_num_warps())))
            if pack >= 4 and 2 * radix * spec.complex_bytes <= caps.register_file_bytes_per_thread:
                phase = "fast_trig" if spec.dtype == "complex64" and caps.supports_fast_trig else "table"
                return replace(cfg, algorithm="wave_dif", exchange="wave_gather",
                               twiddle_mode=phase, batch_pack=pack, block_size=pack * lanes,
                               num_warps=pack // 2, smem_buffers=1, swizzle_smem=False,
                               wave_radix=radix, reorder_output_in_wave=True)
    if (
        src and dst and caps.warp_size > 32 and caps.supports_wave_gather
        and caps.supports_fast_trig and caps.supports_tle_smem
        and cfg.io_mode == "packed_u64" and not spec.completion_signal
        and is_power_of_two(spec.length) and 8 <= spec.length // caps.warp_size <= 2 * max(WAVE_LOCAL_RADICES)
        and spec.length * spec.complex_bytes <= caps.warp_size * caps.register_file_bytes_per_thread
        and spec.real_boundary in ("none", "packed_r2c_direct", "packed_c2r")
        and (strided or spec.real_boundary == "packed_c2r")
    ):
        # A row lives in a single wave. Exchange only a register bank at
        # a time for strided stores, and retain enough CTAs per plane.
        radix = spec.length // caps.warp_size
        bank_bytes = min(radix, 4) * caps.warp_size * spec.complex_bytes
        aligned = math.gcd(src.inner_lines or src.lines, dst.inner_lines or dst.lines)
        for pack in reversed(caps.legal_num_warps()):
            if (pack >= 4 and aligned % pack == 0
                    and pack * bank_bytes <= caps.max_shared_memory_bytes // 2
                    and spec.batch_hint >= pack * caps.multiprocessor_count):
                return replace(cfg, algorithm="wave_dif", exchange="wave_gather",
                               twiddle_mode="fast_trig", batch_pack=pack, num_warps=pack,
                               block_size=pack * caps.warp_size, smem_buffers=1, swizzle_smem=False,
                               wave_radix=radix, reorder_output_in_wave=False)
    if (src and dst and strided and is_power_of_two(spec.length)
            and caps.warp_size > 32 and caps.supports_wave_gather and caps.supports_fast_trig
            and caps.supports_tle_smem and cfg.io_mode == "packed_u64"
            and not spec.completion_signal and spec.real_boundary in ("none", "packed_r2c_direct")
            and spec.batch_hint >= caps.warp_size * caps.multiprocessor_count
            and (src.inner_lines or dst.inner_lines or dst.row_pitch >= caps.warp_size ** 2)):
        lanes = caps.warp_size // 2
        radix = spec.length // lanes
        aligned = math.gcd(src.inner_lines or src.lines, dst.inner_lines or dst.lines)
        if radix in WAVE_LOCAL_RADICES and 2 * radix * spec.complex_bytes <= caps.register_file_bytes_per_thread:
            for warps in reversed(caps.legal_num_warps()):
                pack = 2 * warps
                if aligned % pack == 0 and spec.batch_hint >= 4 * pack * caps.multiprocessor_count:
                    return replace(cfg, algorithm="wave_dif", exchange="wave_gather",
                                   twiddle_mode="fast_trig", batch_pack=pack, num_warps=warps,
                                   block_size=pack * lanes, smem_buffers=1, swizzle_smem=False,
                                   wave_radix=radix, reorder_output_in_wave=False)
    short_complex = spec.real_boundary == "none" and (
        (spec.dtype == "complex64" and spec.length <= 2 * caps.warp_size
         and spec.batch_hint <= 16 * caps.multiprocessor_count)
        or (spec.length == caps.warp_size and spec.batch_hint <= 4 * caps.multiprocessor_count)
    )
    short_full_real = (
        spec.real_boundary == "packed_r2c_direct" and spec.dtype == "complex64"
        and spec.length <= 2 * caps.warp_size
    )
    # Use one wave per register tile to retain enough independent tiles
    # and keep exchanges within the wave on both FFT axes.
    if (src and dst and caps.supports_wave_gather and caps.warp_size > 32
            and spec.real_boundary == "none" and is_power_of_two(spec.length)
            and caps.warp_size < spec.length <= 2 * caps.warp_size
            and 2 * src.lines > spec.length + 2
            and spec.batch_hint >= 4 * caps.multiprocessor_count
            and 8 * spec.complex_bytes <= caps.register_file_bytes_per_thread):
        register_dit = spec.dtype == "complex128" and not both_strided
        return replace(cfg, algorithm="dit_register" if register_dit else "wave_dif",
                       exchange="register_permute" if register_dit else "wave_gather",
                       twiddle_mode="table", batch_pack=4 * caps.warp_size // spec.length,
                       block_size=caps.warp_size, num_warps=1, num_stages=1,
                       smem_buffers=1, wave_radix=0 if register_dit else 4, swizzle_smem=False,
                       reorder_output_in_wave=False)
    if (src and dst and caps.supports_wave_gather
            and caps.warp_size > 32 and spec.length >= caps.warp_size and is_power_of_two(spec.length)
            and (short_complex or short_full_real)):
        compact_columns = (spec.real_boundary == "none" and not src.transposed and dst.transposed
                           and spec.dtype == "complex64" and 2 * src.lines <= spec.length + 2)
        if (spec.length > caps.warp_size and spec.batch_hint >= 4 * caps.multiprocessor_count
                and (short_full_real or compact_columns)):
            # Two short FFTs amortize dispatch over a single register tile.
            return replace(cfg, algorithm="dit_register", exchange="register_permute",
                           twiddle_mode="table", batch_pack=2, block_size=spec.length,
                           num_warps=1, num_stages=1, smem_buffers=1, wave_radix=0,
                           swizzle_smem=False, reorder_output_in_wave=False)
        return replace(cfg, algorithm="wave_dif", exchange="wave_gather",
                       twiddle_mode="table", batch_pack=1, block_size=caps.warp_size,
                       num_warps=1, num_stages=1, smem_buffers=1, wave_radix=0,
                       swizzle_smem=False, reorder_output_in_wave=True)
    if spec.real_boundary != "none" and spec.length >= 4 * caps.warp_size:
        return cfg
    fast_scalar_phase = spec.dtype == "complex64" and caps.supports_fast_trig
    warp_register_bytes = caps.warp_size * caps.register_file_bytes_per_thread
    compact_register_tile = (
        spec.dtype == "complex128" and not caps.supports_fast_trig
        and caps.warp_size > 32 and spec.length <= 2 * caps.warp_size
        and spec.batch_hint <= 8 * caps.multiprocessor_count
    )
    if (strided and not fast_scalar_phase and is_power_of_two(spec.length) and spec.length >= 2
            and 4 * spec.length * spec.complex_bytes <= warp_register_bytes
            and (compact_register_tile or spec.batch_hint <= 2 * caps.multiprocessor_count)):
        pack = 2 if compact_register_tile and spec.batch_hint >= 4 * caps.multiprocessor_count else 1
        return replace(cfg, algorithm="dif_register", exchange="register_permute",
                       twiddle_mode="table_recurrence", batch_pack=pack, block_size=spec.length,
                       num_warps=1, smem_buffers=1, swizzle_smem=False, num_stages=1,
                       wave_radix=0, reorder_output_in_wave=False)
    cooperative_min = (4 if fast_scalar_phase else 1) * caps.warp_size
    if caps.supports_tle_smem and is_power_of_two(spec.length) and spec.length >= cooperative_min and strided:
        candidate = _select_fused_cooperative(caps, spec, cfg)
        if candidate.algorithm != "coop_smem":
            return cfg
        factors = cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
        tile_bytes = spec.length * spec.complex_bytes
        wanted = min(
            64 // spec.complex_bytes,
            max(1, caps.max_shared_memory_bytes // tile_bytes),
            next_power_of_two((src or dst).lines),
            max(2 if spec.length < 4 * caps.warp_size else 1,
                spec.batch_hint // (2 * caps.multiprocessor_count)),
        )
        pack = max(candidate.batch_pack, 1 << (wanted.bit_length() - 1))
        resident_pack_limited = (
            spec.dtype == "complex64" and pack > 2 and
            caps.max_shared_memory_bytes <= pack * tile_bytes
        )
        if resident_pack_limited:
            # Reserve room for a second resident CTA when the packed tile
            # would occupy the compute unit's entire shared memory.
            pack //= 2
        work = next_power_of_two(spec.length // min(factors)) * pack
        register_work = math.ceil(pack * tile_bytes / (2 * caps.register_file_bytes_per_thread))
        if resident_pack_limited:
            register_work = max(register_work, work // 2)
        warps = _clamp_warps(caps, math.ceil(min(work, register_work) / caps.warp_size))
        return replace(candidate, batch_pack=pack, block_size=work, num_warps=max(candidate.num_warps, warps))
    return cfg


def _wide_plane_columns(caps: HardwareCapabilities, spec: TransformSpec) -> bool:
    return (spec.mixed_plane_columns and caps.warp_size > 32 and caps.supports_tle_smem
            and caps.supports_smem_swizzle and caps.supports_wave_gather
            and caps.supports_packed_u64_io and caps.supports_fast_trig)


def _select_sector_stockham(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    """Balance a sector of neighboring transforms against live butterfly values."""
    n, wave, size = spec.length, caps.warp_size, spec.complex_bytes
    wide = _wide_plane_columns(caps, spec)
    wide_real = (spec.real_plane_edge and wave > 32 and caps.supports_tle_smem
                 and caps.supports_wave_gather and caps.supports_smem_swizzle and caps.supports_fast_trig
                 and cfg.io_mode == "packed_u64" and spec.input_axis and spec.output_axis
                 and not spec.input_axis.transposed and not spec.output_axis.transposed
                 and is_power_of_two(n) and 4 * wave <= n <= 16 * wave)
    if wide_real:
        # Hold the paired edge in a cooperative tile. Leave one other
        # tile and its reflected bank resident at the same time.
        pack = 2 if 8 * n * size <= caps.max_shared_memory_bytes else 1
        factors = cooperative_radices(n, 8)
        # Keep the mirrored pair in one wave if a single row occupies
        # all lanes and the row grid can cover the processors twice.
        if (cfg.real_boundary == "packed_r2c" and _wide_register_banks(caps, spec)
                and n // min(factors) == wave and 3 * n * size <= wave * caps.register_file_bytes_per_thread
                and spec.batch_hint >= 2 * caps.multiprocessor_count):
            pack = 1
        work = pack * n // min(factors)
        return OptimizationConfig(
            algorithm="coop_smem", exchange="tle_smem", io_mode=cfg.io_mode,
            real_boundary=cfg.real_boundary, batch_pack=pack, num_warps=_clamp_warps(caps, math.ceil(work / wave)),
            stage_radices=factors, block_size=work, smem_buffers=1, twiddle_mode="table_recurrence",
        )
    if (spec.natural_plane_row and spec.input_axis and spec.output_axis
            and not spec.input_axis.transposed and not spec.output_axis.transposed
            and spec.io_layout == "contiguous" and not spec.completion_signal and size == 8
            and cfg.real_boundary == "none" and is_power_of_two(n) and n >= 4 * wave
            and caps.supports_wave_gather and caps.supports_fast_trig and caps.warp_size > 32
            and n * size <= wave * caps.register_file_bytes_per_thread // 2):
        # Exchange two consecutive radix digits in a register block.
        # Keep neighboring natural rows independent at both edges.
        lanes = n // 8
        pack = max(1, 2 * wave // lanes)
        factors = cooperative_radices(n, 16)
        return OptimizationConfig(
            algorithm="stockham_reg", exchange="register_permute", io_mode=cfg.io_mode,
            batch_pack=pack, num_warps=_clamp_warps(caps, pack * lanes // wave), stage_radices=factors,
            block_size=pack * n // min(factors), twiddle_mode="table_recurrence",
        )
    if (not (supports_sector_stockham(caps) or wide)
            or cfg.io_layout != "contiguous" or spec.completion_signal
            or n < wave // 2 or n > MAX_POWER2_LEAF_LENGTH
            or cfg.real_boundary not in ("none", "packed_c2r", "packed_r2c")):
        return cfg
    if not is_power_of_two(n):
        # Keep the widest odd butterfly away from the Hermitian edge.
        # A forward tile distributes the extra unpack across all lanes,
        # while the inverse tile can overlap its two shared buffers.
        if (spec.input_axis or spec.output_axis or cfg.real_boundary == "none"
                or n % 2 == 0 or size != 16 or n > 4 * wave
                or 2 * next_power_of_two(n) * size > caps.max_shared_memory_bytes):
            return cfg
        factors = cooperative_radices(n, caps.register_file_bytes_per_thread // (2 * size))
        if len(factors) != 3:
            return cfg
        forward = cfg.real_boundary == "packed_r2c"
        work = next_power_of_two(n // min(factors))
        return OptimizationConfig(
            algorithm="coop_smem", exchange="tle_smem", io_mode=cfg.io_mode,
            real_boundary=cfg.real_boundary, twiddle_mode="table_recurrence", block_size=work,
            num_warps=_clamp_warps(caps, math.ceil(work / wave)) if forward else 1,
            smem_buffers=1 if forward else 2,
            stage_radices=factors if forward else (factors[1], factors[0], factors[2]),
        )
    if (cfg.algorithm == "dif_register" and size == 8 and cfg.real_boundary == "packed_r2c"
            and not (spec.input_axis or spec.output_axis) and spec.batch_hint == 1 and cfg.leaf_pack == 1
            and wave < n <= 8 * wave):
        # Keep the lone short packed row on one pair of warps, with a
        # register floor for the unpack and its reflected partner.
        lanes = math.ceil(2 * n * size / cooperative_register_budget(caps, spec))
        return replace(cfg, num_warps=_clamp_warps(caps, max(2, math.ceil(lanes / wave))))
    if spec.mixed_plane_columns:
        # Rows are already contiguous. Exchange a sector of adjacent
        # columns so both global edges stay coalesced without a rotation.
        pack = 64 // size
        # Sparse binary planes cannot fill two grid waves with two
        # sectors per CTA. Trade a sector for more independent CTAs.
        # A full (unmasked) pitch also frees the paired digit exchange.
        split = (not wide and spec.input_axis and spec.input_axis.transposed
                 and is_power_of_two(spec.input_axis.lines)
                 and spec.batch_hint < 2 * caps.multiprocessor_count * pack)
        if split:
            pack //= 2
        budget = caps.register_file_bytes_per_thread // ((2 if split else 1) * size)
        # A sector of long columns exceeds one wave's register file.
        # Use shorter butterflies and distribute them over more waves.
        spread = wide and pack * n * size > wave * caps.register_file_bytes_per_thread
        radix = min(8 if spread else 16, max(2, budget))
        factors = cooperative_radices(n, radix)
        if pack * n * size <= caps.max_shared_memory_bytes // 2 and len(factors) >= 2:
            work = pack * n // min(factors)
            lanes = work if split else n * pack // (max(factors) if spread else 16)
            return OptimizationConfig(
                algorithm="coop_smem", exchange="tle_smem", io_mode=cfg.io_mode,
                batch_pack=pack, num_warps=_clamp_warps(caps, math.ceil(lanes / wave)),
                stage_radices=factors, block_size=work, smem_buffers=1,
                swizzle_smem=True, twiddle_mode="table_recurrence",
            )
    pitched = bool(spec.input_axis and spec.output_axis)
    if pitched:
        # Contiguous Hermitian pairs amortize the masked edge with a
        # second row once at least one full grid of pairs can launch.
        paired_edge = (spec.real_plane_edge and cfg.real_boundary in ("packed_c2r", "packed_r2c")
                       and not spec.input_axis.transposed and not spec.output_axis.transposed
                       and 4 * wave <= n <= 16 * wave)
        waves = 2 if paired_edge else 8
        if spec.batch_hint < waves * caps.multiprocessor_count:
            return cfg
        strided = spec.input_axis.transposed or spec.output_axis.transposed
    else:
        if (spec.input_axis or spec.output_axis
                or (size == 8 and (cfg.real_boundary != "packed_r2c" or n <= 16 * wave))
                or n <= (8 if cfg.real_boundary != "none" else 16) * wave):
            return cfg
        strided = False
    if n < wave:
        if not strided or size != 16 or cfg.real_boundary != "none":
            return cfg
        # A short outer axis can rotate one cache line per codelet bank.
        radix = math.isqrt(n)
        pack = min(wave * radix // n, 128 // size)
        return OptimizationConfig(
            algorithm="coop_smem", exchange="tle_smem", io_mode=cfg.io_mode,
            batch_pack=pack, block_size=pack * n // radix, num_warps=1,
            stage_radices=cooperative_radices(n, radix), smem_buffers=1,
            swizzle_smem=True, twiddle_mode="table_recurrence",
        )
    pack = 1
    if strided:
        # Long columns span one sector, short ones up to two cache lines.
        tile = 8 * wave * max(caps.legal_num_warps())
        pack = 32 // size if n > 16 * wave else min(wave, tile // n, 256 // size)
    elif pitched and n <= 16 * wave:
        if cfg.real_boundary == "none" and n >= 2 * wave:
            pack = 8 if n <= 2 * wave else 2
        elif (spec.real_plane_edge and cfg.real_boundary in ("packed_r2c", "packed_c2r")
              and n >= 4 * wave and spec.batch_hint >= 2 * caps.multiprocessor_count):
            # The inverse holds two real edges live, the forward only one.
            # Amortize the endpoint roots over two rows while both fit.
            banks = 2 if cfg.real_boundary == "packed_c2r" else 1
            pack = 2 if 4 * banks * size * n <= caps.max_shared_memory_bytes else 1
        elif spec.dtype == "complex128" and cfg.real_boundary != "none" and n <= 4 * wave:
            pack = 4 if n <= wave or cfg.real_boundary == "packed_c2r" else 2
        elif cfg.real_boundary == "packed_r2c" and n <= wave:
            pack = 8
        else:
            return cfg
    # Leave room for a second resident tile, or for the ping-pong buffer
    # of a standalone real transform.
    if not pack or pack * n * size > caps.max_shared_memory_bytes // 2:
        return cfg
    # A wide dense plane can amortize a full register tile. With a
    # sector per lane group the register permutation needs only one
    # component's worth of scratch, and no explicit shared barriers.
    reg_columns = (strided and n > 16 * wave and size == 8 and cfg.real_boundary == "none"
                   and spec.input_axis.transposed and spec.output_axis.transposed
                   and min(spec.input_axis.lines, spec.output_axis.lines) > 16 * wave)
    reg = reg_columns or (not strided and cfg.real_boundary != "packed_r2c"
                          and (not pitched or n > 16 * wave))
    wave_pair = (pitched and not strided and cfg.real_boundary == "packed_r2c"
                 and size == 8 and n <= wave)
    wide_row = pitched and not strided and size == 8 and n > 32 * wave
    ept = 16 if (strided and n > 2 * wave) or wide_row else 8
    if not strided and (size == 8 or not pitched) and n > 16 * wave and cfg.real_boundary == "packed_r2c":
        # A radix-two tail can consume both conjugate butterflies with
        # one root, avoiding a separate shared-memory unpack pass.
        factors = (*cooperative_radices(n // 2, 8), 2)
        ept = 8
    elif reg_columns:
        factors = cooperative_radices(n, 16)
        if spec.output_axis.row_pitch % pack == 0:
            factors = factors[::-1]
        ept = caps.register_file_bytes_per_thread // size
    elif not pitched and n <= 16 * wave:
        factors = (*cooperative_radices(n // 8, 4), 8)
        ept = 4
    elif strided or (pitched and n <= 8 * wave) or (wide_row and cfg.real_boundary == "none"):
        factors = cooperative_radices(n, 16)
        if wave_pair or (not strided and cfg.real_boundary == "packed_c2r"):
            factors = factors[::-1]
    elif cfg.real_boundary == "packed_r2c" and n >= 32 * wave:
        # Keep the wide butterfly away from the Hermitian edges.
        factors = cooperative_radices(n, 16)
        factors = (*factors[1:-1], factors[0], factors[-1])
    else:
        factors = cooperative_radices(n, 8)
        if len(factors) > 2 and factors[-2] > factors[-1]:
            factors = (*factors[:-2], factors[-1], factors[-2])
    threads = min(n * pack // min(factors), n * pack // ept)
    warps = _clamp_warps(caps, math.ceil(threads / wave))
    if reg and n * pack * size > warps * wave * caps.register_file_bytes_per_thread:
        return cfg
    double_buffer = (not pitched and not reg
                     and (n <= 16 * wave or 2 * spec.batch_hint < caps.multiprocessor_count))
    return OptimizationConfig(
        algorithm="stockham_reg" if reg else "coop_smem",
        exchange="register_permute" if reg else "tle_smem",
        batch_pack=pack, num_warps=warps, stage_radices=factors,
        io_mode=cfg.io_mode, real_boundary=cfg.real_boundary,
        real_pair_exchange="wave" if wave_pair else "smem",
        block_size=n * pack // min(factors), smem_buffers=2 if double_buffer else 1,
        swizzle_smem=not reg, twiddle_mode="table_recurrence",
    )


def _compact_volume_store(spec: TransformSpec) -> bool:
    src, dst = spec.input_axis, spec.output_axis
    return (spec.dense_volume_axis and spec.real_boundary == "none"
            and src is not None and dst is not None and src.transposed and dst.transposed
            and src.inner_lines > 0 and not dst.inner_lines)


def _volume_strip_config(caps, spec, cfg):
    """Tile adjacent frequency columns together, keeping a whole strip in register banks."""
    src, dst = spec.input_axis, spec.output_axis
    n, size, wave = spec.length, spec.complex_bytes, caps.warp_size
    if (not caps.is_simt or not src or not dst or spec.io_layout != "contiguous"
            or spec.completion_signal or n < wave // 2 or n > MAX_POWER2_LEAF_LENGTH
            or src.transposed != dst.transposed):
        return cfg
    if (caps.supports_wave_gather and wave * size <= caps.max_shared_memory_bytes // 4
            and spec.real_boundary in ("packed_c2r", "packed_r2c") and is_power_of_two(n)
            and wave // 2 <= n <= 2 * wave and not src.transposed
            and cfg.algorithm != "wave_dif"):
        # A packed real axis uses consecutive rows and a reflected peer.
        # Reserve a subwave per Hermitian row for the mirror gather.
        lanes = min(n // 2, wave)
        return OptimizationConfig(
            algorithm="wave_dif", exchange="wave_gather", io_mode=cfg.io_mode,
            batch_pack=2 * wave // lanes, block_size=2 * wave, num_warps=2,
            real_boundary=spec.real_boundary, wave_radix=n // lanes,
            twiddle_mode="table", reorder_output_in_wave=True,
        )
    if spec.real_boundary not in ("none", "packed_c2r", "packed_r2c_direct"):
        return cfg
    binary = n & -n
    odd = n // binary
    # The terminal inverse already holds both Hermitian partners. Leave
    # small paired CT tiles together if the mixed terminal digit would
    # spend a whole extra exchange on register padding.
    if (spec.real_boundary == "packed_c2r" and odd > 1 and cfg.algorithm == "ct2d_register"
            and n <= 2 * wave):
        return cfg
    limit = min(8, cooperative_register_budget(caps, spec) // size)
    if limit < 2 or binary < wave // 4 or odd not in (1, 3, 5, 7) or odd > limit:
        return cfg
    shared_exchange = caps.supports_tle_smem and caps.supports_smem_swizzle and caps.supports_wave_gather
    # A sector of adjacent lines can remain in registers when the row
    # pitch is aligned, leaving short spectra on the subwave path.
    aligned = (src.row_pitch * size) % 64 == (dst.row_pitch * size) % 64 == 0
    resident_sector = aligned and n * 64 <= wave * cooperative_register_budget(caps, spec)
    # Pack four adjacent columns in each wave. Every butterfly partner
    # stays in the same subwave, even across compact group boundaries.
    if (spec.subwave_columns and shared_exchange and odd == 1 and src.transposed
            and spec.real_boundary == "none" and n <= wave):
        radix = min(limit, 4 * n // wave)
        lanes = n // radix
        return OptimizationConfig(
            algorithm="wave_dif", exchange="wave_gather", io_mode=cfg.io_mode,
            batch_pack=wave // lanes, num_warps=1, block_size=wave,
            wave_radix=radix, twiddle_mode="table", reorder_output_in_wave=False,
        )
    if (shared_exchange and odd == 1 and src.transposed and spec.real_boundary == "none"
            and wave < n and resident_sector):
        pack = 64 // size
        digits = cooperative_radices(n, limit)
        work = pack * n // min(digits)
        warps = _clamp_warps(caps, max(2, math.ceil(work / wave)))
        return OptimizationConfig(
            algorithm="stockham_reg", exchange="register_permute", io_mode=cfg.io_mode,
            twiddle_mode="table_recurrence", stage_radices=digits, batch_pack=pack,
            block_size=work, num_warps=warps,
        )
    # A strided subwave can carry independent neighboring Hermitian bins
    # even when a compact row ends inside its memory transaction.
    if (shared_exchange and odd == 1 and src.transposed and spec.real_boundary == "none"
            and n <= wave and (src.row_pitch * size) % 64):
        radix = max(2, 4 * n // wave)
        if (n >= wave // 2 and radix in WAVE_LOCAL_RADICES
                and 2 * radix * size <= cooperative_register_budget(caps, spec)):
            lanes = n // radix
            return OptimizationConfig(
                algorithm="wave_dif", exchange="wave_gather", io_mode=cfg.io_mode,
                batch_pack=wave // lanes, num_warps=1, block_size=wave,
                wave_radix=radix, twiddle_mode="table", reorder_output_in_wave=False,
            )
    if caps.supports_wave_gather:
        if (odd == 1 and caps.supports_tle_smem and caps.supports_smem_swizzle
                and caps.supports_packed_u64_io and src.transposed and spec.real_boundary == "none"
                and n > wave and 4 * 128 * n <= caps.max_shared_memory_bytes):
            # Carry the same neighboring columns through shared-memory
            # exchange. The low bits of the address select a frequency bin
            # and the exchange permutes only the higher butterfly digits.
            # An unaligned Hermitian pitch can split a line on both
            # ends. Use a single sector there to retain block occupancy.
            span = 128 if aligned else 64
            pack = math.gcd(span // size, src.inner_lines, dst.inner_lines)
            factors = cooperative_radices(n, limit)
            if pack > 1 and _qualified_volume_group(caps, spec, pack, factors):
                work = pack * n // min(factors)
                warps = _clamp_warps(caps, math.ceil(work / wave))
                return OptimizationConfig(
                    algorithm="coop_smem", exchange="tle_smem", io_mode=cfg.io_mode,
                    batch_pack=pack, block_size=work, num_warps=warps,
                    twiddle_mode="table_recurrence", stage_radices=factors,
                    smem_buffers=1, swizzle_smem=True,
                )
        # Consume the odd digit in a lane-local codelet. The remaining
        # binary DIF network exchanges only within one wave or subwave.
        lanes = min(binary, wave)
        radix = n // lanes
        # Wider register banks can hold a larger leading codelet and a
        # second bank for the complex phase rotation in a single gather.
        gather_limit = min(16, max(limit, cooperative_register_budget(caps, spec) // (2 * size)))
        if (odd > 1 and spec.real_boundary in ("none", "packed_r2c_direct") and radix in SUPPORTED_CODELET_RADICES
                and radix <= gather_limit):
            width = 64 // size if src.transposed else 1
            pack = max(width, wave // lanes)
            return OptimizationConfig(
                algorithm="wave_dif", exchange="wave_gather", io_mode=cfg.io_mode,
                batch_pack=pack, block_size=pack * lanes, num_warps=pack * lanes // wave,
                real_boundary=spec.real_boundary, wave_radix=radix, twiddle_mode="table",
                reorder_output_in_wave=False,
            )
        return cfg
    factors = cooperative_radices(binary, limit)
    if odd > 1:
        factors += (odd,)
    padded = next_power_of_two(n)
    # Distribute the final odd butterfly as a power-of-two lane bank.
    # A column strip spans a cache sector unless the padded register tile
    # would consume over half of the local exchange capacity.
    width = 64 // size if src.transposed else max(1, wave * min(factors) // padded)
    budget = min(caps.max_shared_memory_bytes // 2,
                 caps.max_threads_per_block * caps.register_file_bytes_per_thread // 2)
    while width > 1 and width * padded * size > budget:
        width //= 2
    if padded * size > budget or (src.transposed and width < 2):
        return cfg
    work = max(padded // next_power_of_two(radix) for radix in factors) * width
    warps = _clamp_warps(caps, math.ceil(work / wave))
    if width * padded * size > warps * wave * caps.register_file_bytes_per_thread:
        return cfg
    return OptimizationConfig(
        algorithm="stockham_reg", exchange="register_permute", io_mode=cfg.io_mode,
        twiddle_mode="table_recurrence", stage_radices=factors, batch_pack=width,
        real_boundary=spec.real_boundary, block_size=work, num_warps=warps,
    )


def _dense_volume_axis_config(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig:
    """Keep neighboring FFTs together through a dense volume pass."""
    src, dst = spec.input_axis, spec.output_axis
    if (not caps.supports_tle_smem or not caps.supports_smem_swizzle or not caps.supports_packed_u64_io
            or spec.kind != "leaf_c2c" or spec.io_layout != "contiguous" or spec.completion_signal
            or src is None or dst is None or not is_power_of_two(spec.length)
            or spec.real_boundary not in ("none", "packed_c2r", "packed_r2c")):
        raise ValueError("dense volume pass requires a pitched binary shared-memory leaf")

    wave, n, size = caps.warp_size, spec.length, spec.complex_bytes
    strided = src.transposed or dst.transposed
    packed_rows = spec.real_boundary == "packed_r2c" or (size == 16 and spec.real_boundary == "packed_c2r")
    register_exchange = packed_rows or (size == 16 and spec.real_boundary == "none")
    pack = 2 if register_exchange else 4
    if packed_rows:
        pack = 8
    if strided:
        pack = 64 // size
    # Each lane maps its own source bin when a padded row ends inside
    # the pack. Consecutive lanes still share a full output sector.
    if not _compact_volume_store(spec):
        pack = math.gcd(pack, src.inner_lines, dst.inner_lines)
    # Smaller codelets keep the live FP64 banks within the register file
    # while still preserving a sector of neighboring columns.
    radix_limit = 8 if register_exchange else min(16, cooperative_radix_limit(caps, spec))
    factors = cooperative_radices(n, radix_limit)
    if spec.real_boundary == "packed_c2r" and not register_exchange:
        factors = factors[::-1]
    work = pack * n // min(factors)
    lanes = pack * n // 8 if register_exchange else work
    warps = _clamp_warps(caps, math.ceil(lanes / wave))
    io_mode = "interleaved_pair" if size == 16 else "packed_u64"
    return OptimizationConfig(
        algorithm="stockham_reg" if register_exchange else "coop_smem",
        exchange="register_permute" if register_exchange else "tle_smem", io_mode=io_mode,
        real_boundary=spec.real_boundary, batch_pack=pack, num_warps=warps,
        stage_radices=factors, block_size=work, smem_buffers=1,
        swizzle_smem=not register_exchange, twiddle_mode="table_recurrence",
    )


def _table_sparse_tiles(caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig):
    """Share cached phase loads across lanes on sparse table-driven CTAs."""
    n, wave = spec.length, caps.warp_size
    if (not prefers_axis_exchange(caps, spec) or spec.dtype != "complex64" or spec.kind != "leaf_c2c"
            or spec.io_layout != "contiguous" or spec.input_axis or spec.output_axis
            or spec.real_boundary != "none" or spec.batch_hint >= caps.multiprocessor_count
            or spec.disjoint_complex_bands or spec.completion_signal or spec.resident_stockham_pack
            or cfg.io_mode != "packed_u64" or not is_power_of_two(n)):
        return
    footprint = n * spec.complex_bytes
    lane_budget = wave * caps.register_file_bytes_per_thread
    if n < wave:
        # Split one wave over whole transforms once the register tile
        # fills a lane and there are enough rows to fill every lane.
        if (caps.supports_wave_gather and wave // 4 <= n and wave % n == 0
                and footprint >= caps.register_file_bytes_per_thread
                and spec.batch_hint >= wave // n and cfg.algorithm in ("thread_local", "wave_dif")):
            for reorder in (True, False):
                yield OptimizationConfig(
                    algorithm="wave_dif", exchange="wave_gather", io_mode=cfg.io_mode,
                    twiddle_mode="table", wave_radix=1, batch_pack=wave // n, block_size=wave,
                    num_warps=1, num_stages=caps.preferred_num_stages, reorder_output_in_wave=reorder,
                )
            # Candidate enumeration starts from the selected wave kernel.
            # Retain the thread-local plan when it fits the device.
            yield _select_optimized(caps, spec) if cfg.algorithm == "wave_dif" else cfg
        return
    if n > MAX_POWER2_LEAF_LENGTH and _single_table_row_fits(caps, spec):
        # Put the widest digit on the global store. The two narrower
        # adjacent digits can then share the same lane distribution.
        limit = min(8, caps.register_file_bytes_per_thread // (2 * spec.complex_bytes))
        digits = cooperative_radices(n, limit)
        if digits:
            factors = (*digits[1:], digits[0])
            yield OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", io_mode="packed_u64",
                twiddle_mode="table_recurrence", stage_radices=factors, packed_register_exchange=True,
                num_warps=max(caps.legal_num_warps()), block_size=n // min(factors),
                smem_buffers=1, num_stages=caps.preferred_num_stages,
            )
        return
    yield from _table_register_rows(caps, spec)
    if cfg.algorithm == "wave_dif":
        for twiddle in ("table", "compute"):
            yield replace(cfg, twiddle_mode=twiddle)
        return
    if (cfg.algorithm not in ("dif_register", "stockham_reg", "coop_smem")
            or footprint > 2 * lane_budget or 2 * footprint > caps.max_shared_memory_bytes):
        return
    if footprint < lane_budget and cfg.algorithm == "dif_register":
        yield replace(cfg, twiddle_mode="table_recurrence")
        yield replace(cfg, twiddle_mode="table")
        return
    # A narrow butterfly avoids overfilling a resident wave. Spread a
    # longer FFT over more waves before increasing the register tile.
    limit = min(8, caps.register_file_bytes_per_thread // (2 * spec.complex_bytes))
    if limit < 4:
        return
    compact = footprint <= lane_budget
    for radix in dict.fromkeys((4, limit) if compact else (limit, 4)):
        factors = cooperative_radices(n, radix)
        waves = _clamp_warps(caps, math.ceil(n / (min(factors) * wave)))
        if 2 * footprint > waves * lane_budget:
            continue
        for registers in (compact, not compact):
            yield OptimizationConfig(
                algorithm="stockham_reg" if registers else "coop_smem",
                exchange="register_permute" if registers else "tle_smem",
                io_mode="packed_u64", twiddle_mode="table_recurrence", stage_radices=factors,
                block_size=n // min(factors), num_warps=waves, smem_buffers=1,
                num_stages=caps.preferred_num_stages,
            )


def _select_dense_standalone_cooperative(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    wave = caps.warp_size
    # Keep a complete complex transform in one CTA. A long register DIF
    # underfills the block and repeatedly shuffles full scalar vectors.
    # Spread one short codelet per lane across the resident waves instead.
    size = spec.length * spec.complex_bytes
    wave_bytes = wave * caps.register_file_bytes_per_thread
    if (prefers_axis_exchange(caps, spec) and cfg.algorithm == "dif_register" and cfg.io_mode == "packed_u64"
            and spec.io_layout == "contiguous" and spec.real_boundary == "none"
            and not (spec.input_axis or spec.output_axis) and is_power_of_two(spec.length)
            and 2 * wave_bytes < size <= caps.max_shared_memory_bytes // 2
            and spec.batch_hint < caps.multiprocessor_count):
        radix = min(8, caps.register_file_bytes_per_thread // (2 * spec.complex_bytes))
        if radix >= 4:
            order = cooperative_radices(spec.length, radix)
            warps = _clamp_warps(caps, math.ceil(spec.length / (wave * max(order))))
            if 2 * size <= warps * wave_bytes:
                return replace(cfg, algorithm="stockham_reg", twiddle_mode="table_recurrence",
                               num_warps=warps, batch_pack=1, stage_radices=order,
                               block_size=spec.length // min(order), smem_buffers=1)
    if (cfg.algorithm != "coop_smem" or cfg.io_mode != "packed_u64" or wave < 64
            or not caps.supports_fast_trig
            or spec.io_layout != "contiguous" or spec.input_axis or spec.output_axis
            or spec.completion_signal or spec.batch_hint < 2 * caps.multiprocessor_count):
        return cfg

    if (spec.real_boundary == "packed_r2c" and cfg.smem_buffers == 2
            and len(cfg.stage_radices) >= 3 and wave < spec.length <= 8 * wave):
        # Keep the Hermitian exchange on a compact CTA. A short real row
        # fits in full-wave butterflies with no separate radix-two pass.
        factors = cooperative_radices(spec.length, 8)
        warps = _clamp_warps(caps, min(cfg.num_warps, 2))
        return replace(cfg, stage_radices=factors, num_warps=warps, block_size=warps * wave)

    if is_power_of_two(spec.length) or spec.real_boundary not in ("none", "c2r_direct"):
        return cfg
    factors = cooperative_radices(spec.length)
    if len(factors) < 2 or next_power_of_two(spec.length // min(factors)) != wave:
        return cfg
    # One wave handles the butterflies of each row. Reserve shared memory
    # for two resident tiles and keep independent CTAs in the batch.
    tile_bytes = cooperative_smem_bytes(spec, 1, len(factors), 2)
    limit = min(caps.max_warps_per_block, spec.batch_hint // 4, caps.max_shared_memory_bytes // (2 * tile_bytes))
    if limit <= cfg.leaf_pack:
        return cfg
    pack = 1 << (limit.bit_length() - 1)
    # Leave the widest butterfly for the final stores. This also keeps
    # the number of Hermitian reflections per input lane small.
    factors = tuple(sorted(factors))
    return replace(cfg, stage_radices=factors, batch_pack=pack, num_warps=pack,
                   block_size=pack * wave, smem_buffers=2, twiddle_mode="table_recurrence")


def _select_paired_real_tail(
    caps: HardwareCapabilities, spec: TransformSpec, cfg: OptimizationConfig,
) -> OptimizationConfig:
    if (cfg.algorithm != "coop_smem" or cfg.io_mode != "packed_u64"
            or cfg.real_boundary != "packed_r2c" or cfg.io_layout != "contiguous"
            or spec.input_axis or spec.output_axis or not is_power_of_two(spec.length)
            or cfg.leaf_pack != 1 or cfg.real_pair_exchange != "smem"
            or caps.warp_size < 64 or not caps.supports_fast_trig or not caps.supports_smem_swizzle
            or spec.length <= 4 * caps.warp_size or spec.batch_hint < 2 * caps.multiprocessor_count):
        return cfg
    short_row = spec.length <= 8 * caps.warp_size
    if short_row and (cfg.smem_buffers != 2 or cfg.twiddle_mode != "fast_trig"):
        return cfg

    # Leave a radix-two terminal butterfly so conjugate pairs can read
    # directly from the previous Stockham exchange.
    limit = 16 if cfg.smem_buffers == 1 else 8
    factors = cooperative_radices(spec.length // 2, limit)
    if len(factors) >= 3 and factors[-1] < factors[0]:
        factors = (factors[0], factors[-1], *factors[1:-1])
    lanes = spec.length // min(factors)
    warps = cfg.num_warps
    if cfg.smem_buffers == 2:
        # A compact CTA leaves more independent rows resident. The two
        # exchange tiles must fit within the active waves' register budget.
        compact_lanes = spec.length // max(factors)
        compact_warps = _clamp_warps(caps, math.ceil(compact_lanes / caps.warp_size))
        if 2 * spec.length * spec.complex_bytes <= (
            compact_warps * caps.warp_size * caps.register_file_bytes_per_thread
        ):
            warps = min(warps, compact_warps)
    else:
        warps = _clamp_warps(caps, math.ceil(lanes / caps.warp_size))
    if short_row:
        block_size = cfg.block_size if warps == cfg.num_warps else warps * caps.warp_size
        return replace(cfg, stage_radices=(*factors, 2), block_size=block_size, num_warps=warps)
    return replace(cfg, twiddle_mode="table_recurrence", stage_radices=(*factors, 2),
                   block_size=max(lanes, warps * caps.warp_size), num_warps=warps)


def short_pitched_real_axis(caps, spec, cfg):
    src, dst = spec.input_axis, spec.output_axis
    return (
        spec.real_plane_edge and src is not None and dst is not None and src.transposed != dst.transposed
        and not (src.inner_lines or dst.inner_lines) and src.lines == dst.lines
        and src.lines >= caps.warp_size ** 2 and spec.length <= caps.warp_size
        and caps.is_simt and caps.warp_size > 32 and not caps.supports_tle_smem
        and not caps.supports_wave_gather and not spec.completion_signal
        and cfg.algorithm == "ct2d_register" and spec.dtype == "complex128"
        and spec.real_boundary == "packed_c2r"
    )


def _select_register_exchange_tile(caps, spec, cfg):
    """Budget short codelets and adjacent lines when explicit exchanges are unavailable."""
    if not _wide_register_only_exchange(caps) or spec.kind != "leaf_c2c":
        return cfg
    if spec.completion_signal:
        # A terminal inverse must retain the mirrored spectrum and
        # completion state. Share a saturated register tile across waves.
        if (spec.real_plane_edge and cfg.algorithm == "dif_register" and cfg.real_boundary == "packed_c2r"
                and cfg.leaf_pack > 1 and spec.dtype == "complex128"):
            live = 2 * cfg.leaf_pack * spec.length * spec.complex_bytes
            waves = math.ceil(live / (caps.warp_size * caps.register_file_bytes_per_thread))
            if waves > cfg.num_warps:
                return replace(cfg, num_warps=_clamp_warps(caps, waves))
        return cfg

    wave = caps.warp_size
    wave_bytes = wave * caps.register_file_bytes_per_thread
    cta_warps = min(8, max(caps.legal_num_warps()))
    src, dst = spec.input_axis, spec.output_axis
    fourstep = spec.io_layout in ("fourstep_row", "fourstep_col")
    dense = spec.batch_hint >= 8 * caps.multiprocessor_count
    line_bytes = spec.length * spec.complex_bytes
    compact_spectrum = (src and dst and spec.length >= 8 * wave
                        and min(src.lines, dst.lines) == spec.length // 2 + 1)
    standalone = src is None and dst is None and spec.io_layout == "contiguous"
    if spec.mixed_plane_columns and is_power_of_two(spec.length):
        # A register permutation has room for a smaller strip than the
        # explicit shared tile. Keep two live banks per block.
        pack = 32 // spec.complex_bytes
        order = cooperative_radices(spec.length, min(8, cooperative_register_budget(caps, spec) // spec.complex_bytes))
        if len(order) >= 2 and 2 * pack * line_bytes <= min(caps.max_shared_memory_bytes, cta_warps * wave_bytes):
            work = spec.length * pack // min(order)
            return OptimizationConfig(
                algorithm="stockham_reg", exchange="register_permute", io_mode=cfg.io_mode,
                batch_pack=pack, num_warps=_clamp_warps(caps, math.ceil(work / wave)),
                stage_radices=order, block_size=work, smem_buffers=1, twiddle_mode="table_recurrence",
            )
    if short_pitched_real_axis(caps, spec, cfg):
        # Neighboring rows share each sector at the transposed spectrum edge.
        # Budget the padded PFA tile and the live boundary operands together.
        tile_bytes = cfg.block_size * spec.complex_bytes
        warps = _clamp_warps(caps, 2)
        limit = min(128 // spec.complex_bytes, warps * wave_bytes // (3 * tile_bytes))
        if limit > cfg.leaf_pack:
            pack = 1 << (limit.bit_length() - 1)
            return replace(cfg, batch_pack=pack, num_warps=warps, io_mode="interleaved_pair")
    if not is_power_of_two(spec.length):
        return cfg

    contiguous_plane = (dense and src and dst and not src.transposed and not dst.transposed
                        and not src.inner_lines and not dst.inner_lines)
    packed_forward = (spec.dtype == "complex64" and spec.real_boundary == "packed_r2c"
                      and (standalone or contiguous_plane) and wave_bytes <= 2 * line_bytes <= 4 * wave_bytes)
    packed_single = (standalone and cfg.io_mode == "packed_u64" and cfg.algorithm == "dif_register"
                     and caps.standalone_compile_backend and 2 * line_bytes == wave_bytes
                     and (spec.real_boundary in ("packed_c2r", "packed_r2c_direct") or
                          (spec.real_boundary == "none" and 2 * spec.batch_hint < caps.multiprocessor_count)))
    radix_limit = min(16, cooperative_register_budget(caps, spec) // spec.complex_bytes)
    if (packed_forward or packed_single) and radix_limit >= 2:
        # Keep the FFT banks within the register budget of one resident CTA.
        # A smaller codelet also leaves room for Hermitian separation.
        order = tuple(sorted(cooperative_radices(spec.length, radix_limit), reverse=True))
        work = spec.length // min(order)
        warps = _clamp_warps(caps, max(2, math.ceil(work / wave)))
        return replace(cfg, algorithm="stockham_reg", exchange="register_permute",
                       twiddle_mode="table_recurrence", stage_radices=order, batch_pack=1,
                       num_warps=warps, block_size=work, wave_radix=0, reorder_output_in_wave=False)

    if (standalone and cfg.io_mode == "packed_u64" and cfg.leaf_pack == 1
            and spec.real_boundary == "packed_c2r"
            and 4 * line_bytes == wave_bytes and 2 * spec.batch_hint >= caps.multiprocessor_count):
        # Give the Hermitian loads and local butterfly banks separate space.
        order = cooperative_radices(spec.length, 8)
        return replace(cfg, algorithm="stockham_reg", exchange="register_permute",
                       twiddle_mode="table_recurrence", stage_radices=order,
                       num_warps=_clamp_warps(caps, 2), block_size=spec.length // min(order))
    if (standalone and spec.dtype == "complex128" and spec.real_boundary == "packed_c2r"
            and spec.length >= 8 * wave and wave_bytes < 2 * line_bytes <= 4 * wave_bytes):
        # Leave room for the conjugate loads by narrowing the local codelet
        # and spreading its exchanges across more waves.
        order = cooperative_radices(spec.length, 8)
        return replace(cfg, algorithm="stockham_reg", exchange="register_permute",
                       twiddle_mode="table_recurrence", stage_radices=order,
                       num_warps=_clamp_warps(caps, 4), block_size=spec.length // min(order))
    if fourstep:
        if (spec.single_outer_batch and not spec.packed_fourstep_axis and spec.dtype == "complex128"
                and 8 * wave <= spec.length <= 16 * wave
                and 8 * spec.complex_bytes <= caps.register_file_bytes_per_thread):
            # Leave room for phase and address registers at the strided edge.
            # Shorter later stages also spread the live values across more lanes.
            pack = 2 if spec.io_layout in FOURSTEP_ROW_LAYOUTS else 1
            order = (8, *cooperative_radices(spec.length // 8, 4))
            work = spec.length * pack // min(order)
            warps = _clamp_warps(caps, max(2, math.ceil(work / wave)))
            return replace(cfg, algorithm="stockham_reg", exchange="register_permute",
                           twiddle_mode="table_recurrence", io_mode="interleaved_pair",
                           stage_radices=order, num_warps=warps, block_size=work,
                           batch_pack=1, inner_pack=pack, reuse_fourstep_table=False)
        if not dense:
            return cfg
        lines = spec.n2 if spec.io_layout in FOURSTEP_ROW_LAYOUTS else spec.n1
        pack_limit = min(64 // spec.complex_bytes, lines)
    elif standalone:
        populated_complex = (spec.real_boundary == "none" and spec.dtype == "complex64"
                             and 2 * spec.batch_hint >= caps.multiprocessor_count
                             and 2 * line_bytes >= wave_bytes)
        # Keep a populated inverse boundary within half of a wave's registers.
        # The retained headroom covers Hermitian loads and the local FFT banks.
        populated_inverse = (spec.real_boundary == "packed_c2r" and cfg.io_mode == "packed_u64"
                             and 2 * spec.batch_hint >= caps.multiprocessor_count
                             and 2 * line_bytes < wave_bytes <= 4 * line_bytes)
        direct_double = (spec.real_boundary == "packed_r2c_direct" and spec.dtype == "complex128"
                         and line_bytes == wave_bytes)
        if ((spec.real_boundary == "packed_r2c_direct" and not direct_double) or
                (2 * line_bytes <= wave_bytes and not (populated_complex or populated_inverse))
                or spec.length < 8 * wave):
            return cfg
        pack_limit = 1
    elif src and dst and dense:
        rotated_tile = (spec.volume_rotation and not src.transposed and not dst.transposed
                        and spec.dtype == "complex64")
        paired_volume = (spec.dtype == "complex128" and spec.length <= 4 * wave
                         and min(src.lines, dst.lines) >= wave * wave)
        if not (spec.real_boundary != "none" or compact_spectrum or paired_volume or rotated_tile):
            return cfg
        # Keep a full 128-byte strip along the strided volume edge.
        # Leave space for two resident exchange tiles.
        if (paired_volume and spec.real_boundary in ("none", "packed_r2c_direct")
                and (src.inner_lines or dst.inner_lines or dst.transposed)
                and wave <= spec.length
                and 16 * spec.complex_bytes <= cooperative_register_budget(caps, spec)):
            pack = 128 // spec.complex_bytes
            order = cooperative_radices(spec.length, 4 if spec.length <= wave else 16)
            work = spec.length * pack // min(order)
            warps = _clamp_warps(caps, math.ceil(work / wave))
            if (pack * line_bytes <= min(warps * wave_bytes, caps.max_shared_memory_bytes // 2)
                    and all((axis.inner_lines or axis.lines) % pack == 0 for axis in (src, dst))):
                return replace(cfg, algorithm="stockham_reg", exchange="register_permute",
                               twiddle_mode="table_recurrence", stage_radices=order, batch_pack=pack,
                               block_size=work, num_warps=warps, wave_radix=0, reorder_output_in_wave=False,
                               smem_buffers=1, swizzle_smem=False)
        pack_limit = min(64 // spec.complex_bytes, src.lines, dst.lines) if (
            paired_volume or rotated_tile or compact_spectrum
        ) else 1
    else:
        return cfg

    # Bound the whole live tile and codelet size independently. Bigger
    # radices with a strided edge also keep more offsets and phases live.
    short_real = (src and dst and dense and spec.real_boundary in ("packed_r2c_direct", "packed_c2r")
                  and spec.length <= 2 * wave)
    if (spec.length < wave and not short_real) or line_bytes > cta_warps * wave_bytes // 2:
        return cfg
    if spec.real_boundary == "packed_r2c":
        # The Stockham postprocess gathers Hermitian partners across the
        # register tile. Use the DIF boundary on devices without wave gather.
        warps = _clamp_warps(caps, max(4, math.ceil(2 * line_bytes / wave_bytes)))
        return replace(cfg, algorithm="dif_register", exchange="register_permute",
                       twiddle_mode="table", num_warps=warps, batch_pack=1,
                       block_size=spec.length, swizzle_smem=False, wave_radix=0,
                       reorder_output_in_wave=False)
    if (compact_spectrum and not src.transposed and not dst.transposed
            and src.row_pitch == dst.row_pitch == spec.length and line_bytes >= wave_bytes):
        # A full contiguous column already uses the transfer sector. More
        # columns per block increase the scratch used for cross-wave exchange.
        pack_limit = 1
    grouped_inverse = (short_real and spec.real_boundary == "packed_c2r" and spec.dtype == "complex128"
                       and src.transposed and src.inner_lines and spec.length < wave)
    if short_real:
        # Let two waves span a full strip of grouped Hermitian inputs.
        # Leave room for the reflected spectrum and pair reconstruction.
        tile_budget = wave_bytes * (2 if grouped_inverse else 1)
        pack_limit = min(wave // 4, src.lines, dst.lines, max(1, tile_budget // (3 * line_bytes)))
    pack_limit = min(pack_limit, cta_warps * wave_bytes // (2 * line_bytes))
    pack = 1 << (pack_limit.bit_length() - 1)
    large_codelet = (standalone and line_bytes <= wave_bytes) or (
        src and dst and compact_spectrum and not src.transposed
    )
    radix_limit = min(16 if large_codelet else 8,
                      cooperative_register_budget(caps, spec) //
                      (spec.complex_bytes if large_codelet else 2 * spec.complex_bytes))
    if radix_limit < 2:
        return cfg
    order = cooperative_radices(spec.length, radix_limit)
    if len(order) < 2:
        return cfg
    # Put the narrow butterfly next to the strided edge. On grouped
    # inverse reads this frees registers for the scalar peer addresses.
    order = tuple(sorted(order, reverse=not grouped_inverse))
    work = spec.length // min(order) * pack
    lanes_per_thread = 2 if standalone and line_bytes > wave_bytes else 1
    warps = _clamp_warps(caps, min(cta_warps, max(
        math.ceil(2 * line_bytes * pack / wave_bytes), math.ceil(work / (lanes_per_thread * wave)),
    )))
    io_mode = "interleaved_pair" if short_real and spec.dtype == "complex128" else cfg.io_mode
    return replace(
        cfg, algorithm="stockham_reg", exchange="register_permute", twiddle_mode="table_recurrence",
        io_mode=io_mode,
        stage_radices=order, num_warps=warps, block_size=work,
        batch_pack=1 if fourstep else pack, inner_pack=pack if fourstep else 1,
        smem_buffers=1, swizzle_smem=False, wave_radix=0, reorder_output_in_wave=False,
        reuse_fourstep_table=False, reverse_fourstep_axis="none",
    )


def resident_stockham_digit_major(spec: TransformSpec) -> bool:
    if spec.mixed_plane_columns:
        # Strided terminal stores interleave transforms. Put one full
        # vector of producer lanes behind each gather digit.
        return True
    if not spec.packed_fourstep_axis:
        return (spec.io_layout != "contiguous"
                and (spec.dtype == "complex64" or max(spec.factors, default=1) <= 10))
    if is_power_of_two(spec.n1 * spec.n2):
        return True
    if (spec.io_layout != "fourstep_row" or spec.batch_hint <= spec.n2
            or max(spec.factors, default=1) > 10):
        return False
    if spec.dtype == "complex64":
        return math.gcd(spec.n1, spec.n2) > 1
    col = choose_ct2d_split(spec.n2)
    return col is not None and col[0] != col[1] and all(_is_odd_prime(radix) for radix in col)


def _indexed_line_digits(caps, spec, factors):
    """Fit successive padded banks to one indexed exchange group."""
    if (not _wide_register_only_exchange(caps) or spec.dtype != "complex64"
            or spec.input_axis or spec.output_axis or spec.completion_signal
            or len(factors) not in (3, 4)):
        return factors
    word = spec.complex_bytes
    width = cooperative_register_budget(caps, spec) // (2 * word)
    if width < 8:
        return factors
    n = spec.length
    candidate = ()
    if len(factors) == 3 and all(not is_power_of_two(r) for r in factors):
        # With a full complex input the dyadic digit coalesces the
        # load and leaves a pair of odd butterflies. Keep the shorter
        # one in the middle of the exchange.
        binary = n & -n
        if spec.real_boundary == "none" and 4 <= binary <= width:
            pair = cooperative_radices(n // binary, width, fused=True)
            if len(pair) == 2 and min(pair) >= 4 and binary >= min(pair):
                candidate = (binary, min(pair), max(pair))
        elif spec.real_boundary != "none" and spec.batch_hint * 2 >= caps.multiprocessor_count:
            # An extra Hermitian lane bank halves the available width.
            digits = cooperative_radices(n, width // 2, fused=True)
            if len(digits) == 4 and min(digits) >= 4:
                a, b, c, d = digits
                # Keep the unit-stride digit at the same edge for both
                # directions. Both runs need a full Hermitian lane bank.
                candidate = (d, c, b, a) if is_power_of_two(d) else (b, d, c, a)
    elif (len(factors) == 4 and spec.real_boundary == "none" and n % 4 == 0
          and spec.batch_hint >= caps.multiprocessor_count and max(factors) > width // 2):
        # Favor full lane groups in the two interior exchanges. A
        # naturally aligned first digit avoids an odd-width scatter.
        tail = cooperative_radices(n // 4, 5 * width // 8, fused=True)
        if len(tail) == 3 and min(tail) >= 4:
            a, b, c = tail
            if is_power_of_two(b) and is_power_of_two(c):
                candidate = (b, 4, c, a)
            elif is_power_of_two(factors[1]) and factors[0] > factors[-1]:
                # When only one interior bank is binary, keep the original
                # bank count and leave the largest butterfly until the end.
                candidate = factors[::-1]
    if (not candidate or any(r not in RESIDENT_STOCKHAM_RADICES for r in candidate)
            or max(next_power_of_two(n // r) * next_power_of_two(r) for r in candidate) * word
            > caps.max_shared_memory_bytes):
        return factors
    return candidate


def _resident_stockham_config(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig:
    pack = spec.resident_stockham_pack
    fourstep = spec.io_layout != "contiguous"
    factors = spec.factors
    compact = (not fourstep and spec.length > 4 * caps.warp_size and not is_power_of_two(spec.length))
    # Binary digits in a wide explicit plane do not need indexed
    # exchange padding. Check their live pair before using the codelet.
    full_digit = (compact and caps.supports_tle_smem and caps.warp_size > 32
                  and spec.input_axis and spec.output_axis
                  and 32 * spec.complex_bytes <= caps.register_file_bytes_per_thread)
    if (spec.kind != "leaf_c2c" or ((spec.input_axis or spec.output_axis) and not compact)
            or not 2 <= len(factors) <= 5
            or any(radix not in RESIDENT_STOCKHAM_RADICES and not (full_digit and radix == 16)
                   for radix in factors)
            or math.prod(factors) != spec.length):
        raise ValueError("resident Stockham requires a compact factorized axis")
    # A mixed axis between two full binary butterflies needs one
    # fewer exchange than the compact chain. Require a full grid and a
    # register budget for two simultaneous banks of the widest butterfly.
    projected = False
    if (compact and supports_sector_stockham(caps) and pack == 1
            and spec.dtype == "complex64" and spec.real_boundary == "none"
            and not (spec.input_axis or spec.output_axis or spec.completion_signal)
            and len(factors) >= 4 and spec.batch_hint >= caps.multiprocessor_count):
        budget = cooperative_register_budget(caps, spec) // (2 * spec.complex_bytes)
        width = max((r for r in SUPPORTED_CODELET_RADICES if is_power_of_two(r) and r <= budget),
                    default=1)
        inner, remainder = divmod(spec.length, width * width)
        if (not remainder and width // 2 < inner < width and inner in SUPPORTED_CODELET_RADICES
                and width * width <= caps.max_threads_per_block):
            factors = (width, inner, width)
            projected = True
    if (compact and pack == 1 and caps.warp_size > 32 and caps.supports_tle_smem
            and caps.supports_wave_gather and caps.supports_fast_trig and caps.supports_packed_u64_io
            and spec.dtype == "complex64" and spec.batch_hint == 1
            and not (spec.input_axis or spec.output_axis or spec.completion_signal)
            and spec.real_boundary in ("packed_r2c", "packed_c2r")):
        # A single mixed real line cannot hide a slow reflected gather
        # behind independent rows. Leave space for input, transformed,
        # reflected and rotated values. The inverse can reuse the first
        # narrow butterfly when it already fits the live vector budget.
        width = cooperative_register_budget(caps, spec) // (4 * spec.complex_bytes)
        if (2 <= width < max(factors)
                and (spec.real_boundary == "packed_r2c" or min(factors) > width)):
            alternate = cooperative_radices(spec.length, width, fused=True)
            if (len(factors) <= len(alternate) <= min(4, len(factors) + 1)
                    and all(r in RESIDENT_STOCKHAM_RADICES for r in alternate)
                    and next_power_of_two(spec.length // min(alternate)) <= min(512, caps.max_threads_per_block)):
                factors = alternate
    if (compact and _wide_register_only_exchange(caps) and pack == 1
            and not (spec.input_axis or spec.output_axis or spec.completion_signal)
            and len(factors) == 3
            and (spec.batch_hint * 2 >= caps.multiprocessor_count
                 or (spec.dtype == "complex128" and spec.real_boundary in ("packed_r2c", "packed_c2r")))):
        # A double-precision Hermitian pair holds both sides of the
        # spectrum even when only a single row fills the grid.
        # An indexed exchange keeps the current codelet live along with
        # its permuted successor. Limit the larger bank before folding
        # thread groups. A shorter codelet is worthwhile only if it adds
        # at most one exchange and does not force a bigger padded gather.
        limit = cooperative_register_budget(caps, spec) // (2 * spec.complex_bytes)
        if 2 <= limit < max(factors):
            alternate = cooperative_radices(spec.length, limit, fused=True)
            if (len(alternate) == len(factors) + 1 and min(alternate) >= 4
                    and all(r in RESIDENT_STOCKHAM_RADICES for r in alternate)):
                def banks(radices):
                    return [next_power_of_two(spec.length // r) * next_power_of_two(r) for r in radices]

                # A sparse grid cannot overlap extra padded gathers with
                # another row. Charge at most one additional padded row
                # for the extra exchange, in addition to the peak limit.
                before, after = banks(factors), banks(alternate)
                if (max(after) <= max(before)
                        and (spec.batch_hint * 2 >= caps.multiprocessor_count
                             or sum(after) <= sum(before) + next_power_of_two(spec.length))):
                    factors = alternate
    # Indexed shared-memory exchanges can use two logical groups per
    # wave when the codelet is short. With a single line in a CTA there
    # is no other live row during the gather. Split oversized three-pass
    # transforms if the extra exchange fits in the same storage budget.
    indexed_pair = False
    if (compact and pack == 1 and caps.is_simt and caps.warp_size <= 32
            and not (caps.supports_tle_smem or caps.supports_wave_gather
                     or spec.input_axis or spec.output_axis or spec.completion_signal)
            and len(factors) in (3, 4) and 2 * spec.batch_hint >= caps.multiprocessor_count):
        width = min(caps.warp_size // 4, caps.register_file_bytes_per_thread // spec.complex_bytes)
        shorter = cooperative_radices(spec.length, width, fused=True) if width >= 4 else ()
        if (len(shorter) == 4 and min(shorter) >= 4
                and all(r in RESIDENT_STOCKHAM_RADICES for r in shorter)
                and max(next_power_of_two(spec.length // r) * next_power_of_two(r)
                        for r in shorter) * spec.complex_bytes <= caps.max_shared_memory_bytes):
            # A forward real store gathers the reflected result. Leave
            # a naturally aligned final digit if the smallest one is odd.
            if (spec.real_boundary == "packed_r2c" and shorter[-1] % 2 and shorter[-2] % 2 == 0):
                shorter = (*shorter[:-2], shorter[-1], shorter[-2])
            factors = shorter
            indexed_pair = True
    tuned_exchange = False
    if compact and pack == 1:
        order = _indexed_line_digits(caps, spec, factors)
        tuned_exchange = order != factors
        factors = order
    work = pack * max(next_power_of_two(spec.length // radix) for radix in factors)
    # Wider codelets also increase the number of co-resident values per lane.
    # The largest gather determines the temporary shared allocation.
    elements = pack * max(next_power_of_two(spec.length // radix) * next_power_of_two(radix)
                          for radix in factors)
    if compact and caps.supports_tle_smem:
        elements = pack * next_power_of_two(spec.length)
    if elements * spec.complex_bytes > caps.max_shared_memory_bytes:
        raise ValueError("resident Stockham exchange exceeds shared-memory capacity")
    short_binary = (fourstep and spec.packed_fourstep_axis and pack * spec.complex_bytes >= 128
                    and is_power_of_two(spec.n1) and is_power_of_two(spec.n2)
                    and max(spec.n1, spec.n2) <= 2 * caps.warp_size)
    threads = min(512, max(256, work)) if fourstep else 2 * caps.warp_size
    if compact:
        # Distribute both padded banks across waves. This also keeps the
        # packed Hermitian gather out of the single-wave shuffle lowering.
        live = 2 * elements * spec.complex_bytes
        required = math.ceil(live / cooperative_register_budget(caps, spec))
        # With explicit shared memory a thread can process two lane
        # groups when that keeps a contiguous row within the live budget.
        if (spec.mixed_plane_columns and caps.supports_tle_smem and pack > 1
                and spec.input_axis and spec.output_axis and spec.input_axis.transposed
                and spec.output_axis.transposed):
            # Adjacent slots travel together. Let the padded stage with the
            # smallest codelet issue a second stripe, rather than idle half
            # of the waves on wider stages at the same pitch.
            work_threads = pack * next_power_of_two(spec.length // max(factors))
        elif caps.supports_tle_smem and spec.input_axis and spec.output_axis and pack == 1:
            work_threads = min(work, next_power_of_two(spec.length // 8))
        elif (caps.warp_size > 32 and caps.supports_tle_smem and pack == 1
              and spec.dtype == "complex128" and spec.real_boundary == "none"
              and spec.batch_hint > 1 and not (spec.input_axis or spec.output_axis or spec.completion_signal)
              and len(factors) >= 4):
            # Each lane consumes one bank while the other is resident
            # in the explicit exchange. The largest radix limits folding.
            required = math.ceil(elements * spec.complex_bytes / cooperative_register_budget(caps, spec))
            work_threads = min(work, next_power_of_two(math.ceil(spec.length / max(factors))))
        elif (supports_sector_stockham(caps) and pack == 1 and (spec.batch_hint > 1 or spec.dtype == "complex128")
              and not (spec.input_axis or spec.output_axis or spec.completion_signal)
              and (spec.dtype == "complex128" or spec.real_boundary in ("packed_r2c", "packed_c2r"))
              and len(factors) >= 4):
            # Long radix chains round the last exchange up to whole banks.
            # A sector can service two lane groups if the live pair still
            # fits the register budget. Keep pure FP32 complex rows wide.
            work_threads = min(work, next_power_of_two(math.ceil(spec.length / 8)))
        elif (not caps.supports_tle_smem and caps.warp_size > 32 and pack == 1
              and not (spec.input_axis or spec.output_axis)):
            # An indexed exchange consumes the previous padded bank
            # before building its successor. Keep the larger of a full
            # bank and two live vectors, folding excess lanes in pairs.
            live = max(elements, 2 * next_power_of_two(spec.length)) * spec.complex_bytes
            required = math.ceil(live / cooperative_register_budget(caps, spec))
            work_threads = min(work, next_power_of_two(spec.length // 16))
        else:
            work_threads = work
        if _wide_plane_columns(caps, spec):
            # Size for the padded widest digit, up to half of the
            # thread register budget for the pair of working banks.
            work_threads = min(work_threads, pack * next_power_of_two(spec.length) // 8)
        threads = min(512, max(2 * caps.warp_size, work_threads, next_power_of_two(required)))
    if (compact and prefers_axis_exchange(caps, spec) and spec.dtype == "complex64"
            and spec.real_boundary == "none" and pack == 1 and work <= caps.warp_size
            and spec.input_axis and spec.output_axis and not spec.input_axis.transposed
            and not spec.output_axis.transposed and spec.batch_hint >= caps.multiprocessor_count
            and 2 * next_power_of_two(spec.length) * spec.complex_bytes
            <= caps.warp_size * cooperative_register_budget(caps, spec)):
        # Every butterfly fits a single wave, including the narrowest
        # padded digit. Avoid a cross-wave barrier for each local store.
        threads = caps.warp_size
    # Only a packed half transform performs the extra partner exchange.
    if tuned_exchange and spec.real_boundary in ("packed_r2c", "packed_c2r"):
        threads = max(threads, min(4 * caps.warp_size, work))
    if indexed_pair:
        live_row = math.ceil(spec.length * spec.complex_bytes / caps.register_file_bytes_per_thread)
        threads = max(2 * caps.warp_size, next_power_of_two(live_row), work // 2)
    if short_binary:
        threads = min(8 * caps.warp_size, max(2 * caps.warp_size, work))
    fourstep_twiddle: FourStepTwiddle = "compute"
    if spec.io_layout == "fourstep_row":
        # Sparse wide rows can amortize their phase loads with one
        # anchor for a short group of butterfly outputs.
        amortize_phase = (spec.dtype == "complex128" and spec.single_outer_batch
                          and not spec.packed_fourstep_axis and spec.direction == "inverse"
                          and len(factors) >= 4 and factors[-1] >= 4
                          and spec.batch_hint >= 4 * caps.multiprocessor_count)
        phase_grid = 8 * caps.multiprocessor_count
        if (spec.dtype == "complex64" and not spec.packed_fourstep_axis and factors[-1] >= 8
                and spec.length * spec.n2 * spec.complex_bytes >= 8 * caps.max_shared_memory_bytes):
            phase_grid //= 2
        fourstep_twiddle = ("recurrence" if amortize_phase or (
            resident_stockham_digit_major(spec) and spec.batch_hint >= phase_grid
        ) else "table")
    io = ("packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io
          else "interleaved_pair" if fourstep or (compact and spec.dtype == "complex128") else "scalar")
    exchange = "tle_smem" if compact and caps.supports_tle_smem else "indexed_smem"
    # On wide waves the Hermitian edge otherwise adds a full padded
    # bank of root-table reads to the Stockham exchanges.
    inline_phase = (compact and caps.warp_size > 32 and caps.supports_fast_trig and caps.supports_tle_smem
                    and io == "packed_u64" and spec.real_boundary in ("packed_r2c", "packed_c2r")
                    and not (spec.input_axis or spec.output_axis))
    if projected:
        threads = work
        inline_phase = True
    return OptimizationConfig(
        algorithm="coop_smem", exchange=exchange, io_mode=io,
        twiddle_mode="fast_trig" if inline_phase else "table_recurrence", fourstep_twiddle=fourstep_twiddle,
        batch_pack=1 if fourstep else pack, inner_pack=pack if fourstep else 1,
        block_size=work, stage_radices=factors, num_warps=_clamp_warps(caps, threads // caps.warp_size),
        real_boundary=spec.real_boundary, io_layout=spec.io_layout, smem_buffers=1,
        use_pfa=not fourstep and not compact and spec.real_boundary in ("none", "packed_c2r"),
    )


def select_config(
    caps: HardwareCapabilities,
    spec: TransformSpec,
    *,
    mode: Literal["fallback", "slice1", "slice2", "slice3", "slice4", "auto"] = "auto",
    overrides: Mapping[str, Any] | None = None,
    prefer_paired_io: bool = True,
) -> OptimizationConfig:
    """Capability- and problem-feature-driven optimization selector.

    In ``fallback`` mode, returns the conservative pure-``tl.*`` configuration.
    In ``auto`` / ``slice1`` mode, enables orthogonal optimization switches
    strictly based on ``HardwareCapabilities`` and ``TransformSpec``.
    """
    if (spec.io_layout == "contiguous" and any(a and a.transposed and a.real_pair_stride
                                                  for a in (spec.input_axis, spec.output_axis))):
        cfg = OptimizationConfig(algorithm="thread_local", exchange="thread_local", io_mode="packed_u64",
                                 twiddle_mode="compute", batch_pack=caps.warp_size,
                                 block_size=caps.warp_size, num_warps=1)
        validate_config(caps, spec, cfg)
        return cfg
    if spec.vector_axis_fft:
        return _vector_axis_config(caps, spec)
    if (spec.compact_plane_axis and spec.input_axis and spec.output_axis and caps.warp_size > 32
            and spec.io_layout == "contiguous" and not spec.completion_signal and spec.complex_bytes == 8
            and spec.real_boundary == "none" and caps.supports_wave_gather and caps.supports_fast_trig):
        # Factor a short pitched transform into an odd codelet and a
        # binary lane FFT. Subwaves process independent pitched lines.
        lanes = spec.length & -spec.length
        digit = spec.length // lanes
        if (digit in SUPPORTED_CODELET_RADICES and caps.warp_size // 4 <= lanes <= caps.warp_size
                and 2 * digit * spec.complex_bytes <= caps.register_file_bytes_per_thread):
            pack = caps.warp_size // lanes
            io = "packed_u64" if caps.supports_packed_u64_io and prefer_paired_io else "scalar"
            cfg = OptimizationConfig(
                algorithm="wave_dif", exchange="wave_gather", io_mode=io, batch_pack=pack,
                num_warps=1, wave_radix=digit, block_size=pack * lanes,
                twiddle_mode="fast_trig", reorder_output_in_wave=True,
            )
            validate_config(caps, spec, cfg)
            return cfg
    if spec.resident_stockham_pack:
        cfg = _table_resident_tile(caps, spec) or _resident_stockham_config(caps, spec)
        if not overrides:
            cfg = _linear_exchange(caps, spec, cfg)
        if overrides and overrides.get("io_mode") == "scalar":
            cfg = replace(cfg, io_mode="scalar")
        validate_config(caps, spec, cfg)
        return cfg
    if spec.coalesced_fourstep:
        cfg = _coalesced_fourstep_config(caps, spec)
        validate_config(caps, spec, cfg)
        return cfg
    if spec.matrix_fourstep_stage:
        stage = spec.matrix_fourstep_stage
        if (not caps.supports_matrix_unit or not vector_io_supported(caps, spec)
                or spec.kind != "direct_dft" or not 16 <= min(spec.n1, spec.n2)
                or max(spec.n1, spec.n2) > 256 or spec.n1 * spec.n2 != spec.length
                or stage not in ("pack", "mix", "finish", "line", "write", "rotate", "short_axis")
                or (stage == "line" and not spec.matrix_fourstep_line_tile)
                or spec.real_boundary not in ("none", "packed_r2c_direct", "packed_c2r")
                or spec.real_boundary == "packed_r2c_direct" and spec.direction != "forward"
                or spec.real_boundary == "packed_c2r" and spec.direction != "inverse"
                or (spec.matrix_fourstep_half_rows
                    and (spec.real_boundary != "packed_c2r" or spec.n1 % 2 == 0 or spec.n2 % 2 == 0))
                or (spec.input_axis and (stage not in ("pack", "write") or spec.input_axis.inner_lines))
                or (stage == "write" and spec.input_axis and (
                    spec.real_boundary != "packed_r2c_direct" or spec.input_axis.transposed
                    or spec.input_axis.row_pitch < spec.length // 2 + 1
                    or spec.input_axis.plane_pitch != spec.input_axis.lines * spec.input_axis.row_pitch))
                or (stage == "rotate" and (not spec.output_axis or not spec.output_axis.transposed))
                or (stage == "short_axis" and (not spec.output_axis or spec.output_axis.transposed
                    or not is_power_of_two(spec.output_axis.lines) or spec.real_boundary == "packed_c2r"))
                or (spec.output_axis and (
                    stage not in ("finish", "line", "write", "rotate", "short_axis") or spec.output_axis.inner_lines))):
            raise ValueError("matrix FourStep requires bounded FP32 matrix axes and dense input lines")
        if spec.matrix_fourstep_persistent_edge and (
            stage not in ("pack", "rotate", "write") or
            (stage == "rotate" and spec.output_axis.row_pitch % (VECTOR_DIF_SECTOR_WORDS // 2))
        ):
            raise ValueError("persistent FourStep edge requires sector ownership")
        rows = 64 if caps.max_shared_memory_bytes >= 160 * 1024 else 32
        rotated_pack = stage == "pack" and spec.input_axis and spec.input_axis.transposed
        if rotated_pack and (spec.real_boundary != "none" or spec.matrix_fourstep_wide_pack
                             or spec.input_axis.lines % 4 or spec.input_axis.row_pitch % 4
                             or spec.input_axis.plane_pitch % 4):
            raise ValueError("rotated matrix input packs require aligned complex sectors")
        block = 1024 if stage == "write" else 32 if stage in ("pack", "rotate") else rows
        if stage == "write" and spec.input_axis:
            # Bound a flat transfer to at most two neighboring source rows.
            block = min(block, 1 << ((2 * (spec.length // 2 + 1)).bit_length() - 1))
        tile = 32 if stage == "pack" else 64
        if stage == "mix" and spec.matrix_fourstep_tiled_mix and rows == 64 and min(spec.n1, spec.n2) >= 128:
            # Reserve vector storage for the transposed output and compensated sum.
            tile = 128
        if spec.matrix_fourstep_wide_mix:
            if (stage != "mix" or not spec.matrix_fourstep_tiled_mix or not spec.matrix_fourstep_half_rows
                    or 3 * 128 ** 2 * spec.complex_bytes // 2 > caps.max_shared_memory_bytes):
                raise ValueError("wide Hermitian matrix tile exceeds its layout or local memory budget")
            block = tile = 128
        if rotated_pack:
            tile = 16
        if stage == "pack" and spec.matrix_fourstep_wide_pack:
            if ((spec.real_boundary == "packed_c2r" and not spec.matrix_fourstep_split_hermitian_input)
                    or 4 * 64 ** 2 * spec.complex_bytes > caps.max_shared_memory_bytes):
                raise ValueError("wide matrix pack exceeds its layout or local memory budget")
            block = tile = 64
        if spec.matrix_fourstep_pack_group != 4:
            group = spec.matrix_fourstep_pack_group
            if (not rotated_pack or group not in (8, 16)
                    or 4 * 16 * 16 * group * spec.complex_bytes > caps.max_shared_memory_bytes):
                raise ValueError("grouped matrix pack exceeds its layout or local memory budget")
            block = tile = 16
        if stage == "mix" and spec.matrix_fourstep_direct_half_mix:
            block, tile = 32, 64
            # A real input needs just one dot for the two conjugate
            # frequency bands. Read each sample tile once if it fits.
            if (spec.real_boundary == "packed_r2c_direct" and spec.n1 % 2
                    and spec.batch_hint > 1 and spec.batch_hint >= caps.multiprocessor_count
                    and next_power_of_two(spec.n1) == 256
                    and 6 * block * next_power_of_two(spec.n1) * 4 <= caps.max_shared_memory_bytes):
                tile = next_power_of_two(spec.n1)
        if spec.single_complex_fourstep:
            block, tile = (32, 128) if stage == "mix" else (32, 64)
        elif spec.matrix_fourstep_batch_group != 1 and stage != "line":
            # Keep the live rotated complex bands within vector storage.
            if (spec.matrix_fourstep_batch_group not in (VECTOR_DIF_SECTOR_WORDS, 2 * VECTOR_DIF_SECTOR_WORDS)
                    or spec.real_boundary != "none" or not spec.matrix_fourstep_tiled_mix
                    or min(spec.n1, spec.n2) <= 128 or spec.n1 % 2 == 0 or spec.n2 % 2 == 0
                    or 3 * 128 ** 2 * 4 > caps.max_shared_memory_bytes
                    or not ((stage == "mix" and spec.matrix_fourstep_direct_half_mix)
                            or (stage == "finish" and not spec.matrix_fourstep_direct_half_mix
                                and spec.output_axis and not spec.output_axis.transposed
                                and spec.output_axis.lines == 1 and spec.output_axis.row_pitch == spec.length))):
                raise ValueError("grouped matrix bands require dense odd complex axes")
            # A full half-spectrum tile reads each complex input row once.
            # Halve the sample count to keep the live output size fixed.
            if stage == "mix" and next_power_of_two(spec.n1) == 256:
                block, tile = 16, 256
            else:
                block, tile = 32, 128 if stage == "mix" else 256
        if spec.matrix_fourstep_line_tile:
            pa, pb = next_power_of_two(spec.n1), next_power_of_two(spec.n2)
            inverse_real = spec.real_boundary == "packed_c2r"
            if (stage not in ("mix", "finish", "line") or max(pa, pb) > 64
                    or (stage == "line" and 12 * pa * pb * 4 > caps.max_shared_memory_bytes)
                    or 12 * pa * pb * 4 > caps.max_shared_memory_bytes
                    or spec.input_axis or (spec.matrix_fourstep_batch_group != 1 and not (
                        stage == "line" and spec.real_boundary == "none"
                        and spec.matrix_fourstep_batch_group == 2))
                    or spec.matrix_fourstep_tiled_mix or spec.matrix_fourstep_half_rows
                    or spec.matrix_fourstep_direct_half_mix or spec.single_complex_fourstep
                    or (inverse_real and spec.n1 % 2)
                    or (stage in ("finish", "line") and (
                        not spec.output_axis or spec.output_axis.transposed
                        or spec.output_axis.lines != 1
                        or spec.output_axis.row_pitch != (
                            spec.length // 2 + 1 if spec.real_boundary == "packed_r2c_direct" else spec.length)))):
                raise ValueError("dense matrix tiles require a bounded contiguous line")
            # A complex projection carries two scalar planes on each
            # edge. Tile these axes to fit the local transpose and result.
            stripe = pb if inverse_real or stage == "line" else min(pb, 2048 // pa)
            block, tile = ((stripe, 2 * pa) if stage != "finish"
                           else (pa, stripe if inverse_real else 2 * stripe))
        if stage == "short_axis":
            block = spec.output_axis.lines
            lanes = min(128, caps.max_shared_memory_bytes // (12 * block * spec.complex_bytes))
            if lanes < VECTOR_DIF_SECTOR_WORDS:
                raise ValueError("short matrix axis does not fit a vector tile")
            tile = 1 << (lanes.bit_length() - 1)
        cfg = replace(fallback_config(caps, spec), io_mode="vector_interleaved", block_size=block,
                      tile_size=tile, twiddle_mode="table", num_warps=_clamp_warps(caps, 4))
    elif spec.matrix_dft:
        if (not caps.supports_matrix_unit or not vector_io_supported(caps, spec)
                or spec.kind != "direct_dft" or spec.length > (512 if spec.input_axis else 1024)
                or (spec.output_axis and (not spec.input_axis or spec.input_axis.lines != spec.output_axis.lines
                    or spec.input_axis.inner_lines or spec.output_axis.inner_lines
                    or (spec.real_boundary == "packed_r2c_direct" and spec.input_axis.transposed)
                    or (spec.real_boundary == "packed_c2r" and spec.output_axis.transposed)))
                or (not spec.output_axis and spec.input_axis and (not spec.input_axis.transposed or spec.input_axis.inner_lines
                    or spec.input_axis.row_pitch < spec.input_axis.lines
                    or spec.input_axis.plane_pitch != spec.input_axis.row_pitch * spec.length
                    or spec.real_boundary != "none" or spec.length % (VECTOR_DIF_SECTOR_WORDS // 2)))
                or spec.real_boundary not in ("none", "packed_r2c_direct", "packed_c2r")
                or spec.real_boundary == "packed_r2c_direct" and spec.direction != "forward"
                or spec.real_boundary == "packed_c2r" and spec.direction != "inverse"):
            raise ValueError("matrix DFT requires a supported FP32 matrix unit and contiguous layout")
        columns = 32 if spec.real_boundary == "none" else 64
        rows = 16
        if spec.matrix_dft_line:
            # Distribute independent frequency tiles over at least one
            # wave of matrix units before widening an output strip.
            words = (2 * spec.length if spec.real_boundary == "none" else
                     spec.length if spec.real_boundary == "packed_c2r" else 2 * (spec.length // 2 + 1))
            groups = (spec.batch_hint + rows - 1) // rows
            # Amortize the contiguous reduction across more output columns
            # once the widened grid already fills the available cores.
            wide = 4 * rows
            blocks = (words + wide - 1) // wide
            if words >= rows * wide and groups * blocks >= caps.multiprocessor_count:
                columns = wide
                if words > rows * wide and (groups + 1) // 2 * blocks >= caps.multiprocessor_count:
                    rows *= 2
                    groups = (groups + 1) // 2
            while columns > 16 and (words + columns - 1) // columns * groups < caps.multiprocessor_count:
                columns //= 2
            # A complex line reuses its complete reduction for each
            # frequency tile. With enough independent lines, target
            # one tile per pair of vector cores feeding a matrix unit.
            panel = 2 * wide
            panel_rows = wide // 2
            panels = math.ceil(words / panel) * math.ceil(spec.batch_hint / panel_rows)
            if (spec.real_boundary == "none" and words >= panel_rows * panel // 4
                    and spec.batch_hint >= 2 * panel_rows and 2 * panels >= caps.multiprocessor_count
                    and caps.max_shared_memory_bytes >= (panel_rows + panel) * 256 * 4):
                rows, columns = panel_rows, panel
                # Share a reduction strip between more transforms when
                # even the taller tile still fills one matrix wave. The
                # basis and the row slab must both fit the local budget.
                tall = 2 * panel_rows
                tall_grid = math.ceil(words / panel) * math.ceil(spec.batch_hint / tall)
                if (spec.batch_hint > tall and 2 * tall_grid >= caps.multiprocessor_count
                        and caps.max_shared_memory_bytes >= (tall + panel) * 256 * 4):
                    rows = tall
                    # Assign one wave of independent projection strips
                    # while keeping a short batch inside each strip.
                    slab = math.ceil(spec.batch_hint / 16) * 16
                    width = math.ceil(2 * words / (16 * caps.multiprocessor_count)) * 16
                    if slab <= 96 and width <= 128 and (slab + width) * 256 * 4 <= caps.max_shared_memory_bytes:
                        rows, columns = slab, width
        if spec.matrix_dft_wide_rows:
            input_words = (spec.length if spec.real_boundary == "packed_r2c_direct" else
                           2 * (spec.length // 2 + 1) if spec.real_boundary == "packed_c2r" else 2 * spec.length)
            reduction = next_power_of_two(input_words)
            scalars = 32 * reduction + reduction * 64 + 32 * 64
            if 3 * scalars * spec.complex_bytes // 2 <= caps.max_shared_memory_bytes:
                rows, columns = 32, 64
                if (spec.real_boundary != "none" and not is_power_of_two(spec.length)
                        and reduction <= columns and 9 * columns ** 2 * spec.complex_bytes // 2 <= caps.max_shared_memory_bytes):
                    rows = columns
        cfg = replace(fallback_config(caps, spec), io_mode="vector_interleaved",
                      twiddle_mode="table", batch_pack=rows,
                      tile_size=columns, num_warps=_clamp_warps(caps, 4))
    elif spec.frequency_tile:
        if spec.kind != "direct_dft" or not vector_io_supported(caps, spec):
            raise ValueError("a frequency tile requires a vector FP32 direct DFT")
        if (not is_power_of_two(spec.frequency_tile) or spec.input_axis or spec.output_axis
                or spec.real_boundary not in ("none", "packed_r2c_direct", "packed_c2r")
                or spec.real_boundary == "packed_r2c_direct" and spec.direction != "forward"
                or spec.real_boundary == "packed_c2r" and spec.direction != "inverse"):
            raise ValueError("invalid boundary or layout for a frequency tile")
        cfg = replace(fallback_config(caps, spec), twiddle_mode="table")
    elif spec.packed_vector_dif_boundary:
        if (spec.kind not in (PACKED_FOURSTEP_BOUNDARIES if spec.vector_real_boundary
                              else ("packed_r2c_postprocess",)) or not vector_io_supported(caps, spec)):
            raise ValueError("packed vector DIF recombination requires vector FP32 IO")
        cfg = fallback_config(caps, spec)
        elements = min(vector_local_elements(caps, spec) // 2,
                       max(cfg.block_size, math.ceil(spec.length * spec.batch_hint /
                                                     (8 * caps.multiprocessor_count))))
        if paired_vector_windows(spec):
            elements = min(elements, spec.length // 4)
            if elements < VECTOR_DIF_SECTOR_WORDS:
                raise ValueError("packed vector DIF recombination requires a full vector sector")
        cfg = replace(cfg, block_size=1 << (elements.bit_length() - 1),
                      io_mode="vector_interleaved", twiddle_mode="table")
    elif spec.disjoint_real_bands or spec.disjoint_complex_bands:
        if not real_band_factors(caps, spec):
            raise ValueError("real output bands exceed the wave budget")
        waves = _complex_band_waves(caps, spec)
        cfg = OptimizationConfig(
            algorithm="real_band", exchange="wave_gather",
            io_mode="packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io else "scalar",
            twiddle_mode="fast_trig" if caps.supports_fast_trig else "table",
            num_warps=waves, block_size=waves * caps.warp_size,
        )
    elif spec.tiled_transpose:
        short, long = sorted((spec.n1, spec.n2))
        spectrum_plane = (spec.kind == "transpose2d" and long >= 16 * caps.warp_size
                          and ((is_power_of_two(long) and short == long // 2 + 1)
                               or (short % 2 != 0 and short <= caps.warp_size)))
        dense_binary = (spec.kind == "transpose2d" and is_power_of_two(short)
                        and short >= 16 * caps.warp_size)
        tile = 32 if (spec.dtype == "complex64" and
                      2 * 32 ** 2 * spec.complex_bytes <= caps.max_shared_memory_bytes) else 16
        vector = vector_io_supported(caps, spec)
        if vector and spec.kind == "transpose3d":
            rows, cols = ((spec.n0 * spec.n1, spec.n2) if spec.perm == "201"
                          else (spec.n0, spec.n1 * spec.n2))
            # Full tiles avoid a masked vector transfer on either side.
            if (rows % 64 == 0 and cols % 64 == 0 and
                    8 * 64 ** 2 * spec.complex_bytes <= caps.max_shared_memory_bytes and
                    rows * cols * spec.batch_hint >= 4 * caps.multiprocessor_count * 64 ** 2):
                tile = 64
        block = tile
        if spec.vector_table_rotation:
            if (not vector or spec.kind != "transpose3d" or spec.perm != "201" or spec.n0 != 1
                    or 4 * 32 ** 2 * spec.complex_bytes > caps.max_shared_memory_bytes):
                raise ValueError("table rotation requires vector IO and a 2D tile")
            for axis, r, c in ((spec.input_axis, rows, cols), (spec.output_axis, cols, rows)):
                if axis and (axis.transposed or axis.inner_lines or axis.lines != r or
                             axis.row_pitch < c or axis.plane_pitch < r * axis.row_pitch):
                    raise ValueError("table rotation requires independent rows and planes")
            block = tile = 32
        if spec.vector_wide_rotation:
            if (not vector or spec.kind != "transpose3d" or spec.perm != "201"
                    or not spec.vector_split_rotation or rows < 64
                    or cols * spec.complex_bytes < 32
                    or 8 * 64 * 32 * spec.complex_bytes > caps.max_shared_memory_bytes):
                raise ValueError("rectangular rotation requires vector IO and sufficient local memory")
            block, tile = 64, 32
        cfg = replace(fallback_config(caps, spec), tile_size=tile, block_size=block,
                      io_mode="packed_u64" if spec.dtype == "complex64" and caps.supports_packed_u64_io
                      else "interleaved_pair" if spec.dtype == "complex128" and (
                          spec.perm == "210" or spec.volume_rotation or (
                              mode != "fallback" and (spec.kind == "transpose3d" or spectrum_plane or dense_binary)
                              and caps.is_simt and caps.warp_size > 32
                              and not caps.supports_tle_smem and not caps.supports_wave_gather
                          ))
                      else "vector_interleaved" if vector and spec.kind == "transpose3d"
                      else "scalar", num_warps=_clamp_warps(caps, 4))
    elif spec.vector_dif_layout:
        if not vector_io_supported(caps, spec):
            raise ValueError("vector DIF requires vector FP32 IO")
        cfg = fallback_config(caps, spec)
        pad = spec.vector_dif_row_padding
        if pad and (pad < 16 or not is_power_of_two(pad) or spec.length not in (2 * pad ** 3, 4 * pad ** 3)
                    or spec.vector_dif_plane_pitch < spec.length + 2 * pad ** 2):
            raise ValueError("invalid row padding for vector DIF")
        if spec.vector_dif_layout == "power_axis":
            radix = spec.stage_radix
            local = caps.max_shared_memory_bytes // (6 * radix * spec.complex_bytes)
            samples = spec.length // radix
            # A power-of-two strip must divide the actual sample count.
            lanes = min(samples & -samples, max(1, local))
            cfg = replace(cfg, block_size=1 << (lanes.bit_length() - 1),
                          io_mode="vector_interleaved", twiddle_mode="table")
            if pad and (spec.stage_span not in (1, pad) or cfg.block_size > pad
                        or radix != (pad if spec.stage_span == 1 else spec.length // (2 * pad ** 2))):
                raise ValueError("invalid padded vector digit")
            if spec.vector_dif_plane_pitch and spec.stage_span == 1 and spec.vector_dif_batch_group > 1:
                cfg = replace(cfg, num_stages=2)
        elif spec.vector_dif_layout == "mixed_chain":
            first, radix, prefix = spec.n1, spec.stage_radix, spec.stage_span
            stride = next_power_of_two(first)
            rows = spec.vector_dif_tile_hint
            lanes = 64 if spec.vector_dif_wide else 32
            tail = prefix * radix == spec.length
            if radix <= 16:
                rows = 1
                lanes = min(stride, 128) if not tail else stride
                if tail:
                    rows = min(8, 2 ** max(0, (4096 // (radix * stride * spec.vector_dif_batch_group)).bit_length() - 1))
            elif prefix > 1 and lanes == 64:
                lanes = min(stride, 256 if radix <= 32 or tail else 64)
            if spec.single_complex_fourstep:
                # The first dot keeps a half basis and both rotated bands.
                # Only the terminal needs vector space to interleave output.
                if rows <= 0:
                    raise ValueError("single complex DIF requires a positive row tile")
                lanes = 32 if prefix == 1 else min(stride, (4096 if tail else 8192) // rows)
                if tail and first + 1 == stride:
                    # A complete half band needs no cross-tile permutation.
                    lanes = stride // 2
                elif tail and first < stride and rows * 2 == stride:
                    lanes = stride // 4
                cfg = replace(cfg, num_warps=_clamp_warps(caps, 4))
            elif spec.vector_dif_stacked:
                if (not spec.vector_dif_wide or spec.n2 or stride not in (32, 64, 128) or first == stride
                        or caps.max_shared_memory_bytes < 3 * stride * stride * 4
                        or spec.batch_hint <= 1
                        or spec.vector_dif_out_of_place_half or spec.vector_dif_aligned_io
                        or (prefix == 1 and rows * 2 != stride)
                        or (prefix > 1 and not tail and not (prefix == first and 16 < radix < 128))
                        or (tail and not (16 < radix <= 64 and prefix == first * spec.vector_dif_previous_radix))):
                    raise ValueError("invalid stacked matrix axes")
                if spec.vector_dif_sample_group:
                    span = spec.vector_dif_sample_group
                    if (stride > 64 or (prefix > 1 and radix > 32) or
                            (tail and (rows < radix or radix % span)) or
                            (not tail and (spec.length // (prefix * radix)) % span)):
                        raise ValueError("invalid column group for stacked transform")
                if prefix > 1:
                    lanes = stride
            dense_head = prefix == 1 and (spec.n2 or spec.vector_dif_stacked) and spec.batch_hint > 1
            if prefix == 1 and spec.n2 and spec.batch_hint == 1 and rows * 2 == stride:
                lanes = 32
            if (dense_head or prefix == 1 and spec.vector_dif_aligned_io) and 4 in caps.legal_num_warps():
                cfg = replace(cfg, num_warps=4)
            row_tiles = (64, 128) if spec.single_complex_fourstep and prefix == 1 else (16, 32, 64)
            if radix > 16 and (rows not in row_tiles
                    or 4 * (2 * rows * lanes + 2 * next_power_of_two(radix) * lanes)
                    > 2 * caps.max_shared_memory_bytes):
                raise ValueError("mixed DIF chain tile exceeds local storage")
            cfg = replace(cfg, block_size=lanes, tile_size=rows,
                          num_stages=1 if tail or dense_head else 2,
                          io_mode="vector_interleaved", twiddle_mode="table")
            if spec.single_complex_fourstep and prefix > 1:
                cfg = replace(cfg, num_stages=1)
            elif tail and 16 < radix <= 32:
                cfg = replace(cfg, num_stages=2)
        elif spec.vector_dif_layout == "matrix_chain":
            rows = spec.vector_dif_tile_hint
            reduction = next_power_of_two(spec.stage_radix)
            lanes = 64 if rows == 32 or spec.vector_dif_wide else 32
            if (rows not in (16, 32, 64) or (rows == 64 and spec.stage_span != 1) or
                    (spec.vector_dif_wide and rows != 64) or
                    4 * (2 * rows * reduction + 2 * reduction * lanes + 3 * rows * lanes)
                    > caps.max_shared_memory_bytes):
                raise ValueError("matrix DIF chain tile exceeds local storage")
            cfg = replace(cfg, block_size=lanes, tile_size=rows,
                          io_mode="vector_interleaved", twiddle_mode="table")
        elif spec.vector_dif_layout == "matrix_suffix":
            radix = spec.stage_radix
            rows = spec.vector_dif_tile_hint
            if not spec.vector_dif_previous_radix:
                raise ValueError("matrix DIF suffix requires a previous frequency digit")
            previous = spec.stage_span // spec.vector_dif_previous_radix
            # The coefficient matrices reside in matrix-engine storage.
            # Reserve vector storage for input planes and output slices.
            columns = min(previous, 64, caps.max_shared_memory_bytes // (4 * (4 * radix + 2 * rows)))
            if pad and (columns != pad or previous != pad
                        or spec.vector_dif_previous_radix != spec.length // (2 * pad ** 2)):
                raise ValueError("split matrix suffix requires one complete digit tile")
            if columns < 16:
                raise ValueError("matrix DIF suffix exceeds the local tile budget")
            cfg = replace(cfg, block_size=1 << (columns.bit_length() - 1), tile_size=rows,
                          io_mode="vector_interleaved", twiddle_mode="table")
        elif spec.vector_dif_layout == "exchange":
            tile = 2 * VECTOR_DIF_SECTOR_WORDS
            lanes = caps.max_shared_memory_bytes // (8 * tile * spec.stage_radix * spec.complex_bytes)
            if lanes < VECTOR_DIF_SECTOR_WORDS:
                raise ValueError("fused DIF exchange exceeds the local tile budget")
            block = min(tile, 1 << (lanes.bit_length() - 1))
            if spec.vector_dif_wide:
                # Retain the same read strips and double the frequency
                # vector written by each transposed butterfly.
                tile *= 2
                if (spec.vector_dif_padded_prefix or spec.stage_span < tile
                        or 6 * tile * block * spec.stage_radix * spec.complex_bytes > caps.max_shared_memory_bytes):
                    raise ValueError("wide DIF exchange exceeds the local tile budget")
            cfg = replace(cfg, tile_size=tile, block_size=block,
                          io_mode="vector_interleaved", twiddle_mode="table")
        elif spec.vector_dif_layout == "tail":
            points = spec.length // spec.stage_span
            lanes = min(spec.stage_span, max(1, caps.max_shared_memory_bytes // (6 * points * spec.complex_bytes)))
            cfg = replace(cfg, block_size=1 << (lanes.bit_length() - 1),
                          io_mode="vector_interleaved", twiddle_mode="table")
        elif spec.vector_dif_layout == "trim":
            lanes = max(1, vector_local_elements(caps, spec))
            cfg = replace(cfg, block_size=1 << (lanes.bit_length() - 1), io_mode="vector_interleaved")
        elif spec.vector_dif_layout == "transpose" or (spec.vector_dif_layout == "compact" and spec.output_axis and not spec.vector_dif_flat_output):
            tile = 32 if 4 * 32 ** 2 * spec.complex_bytes <= caps.max_shared_memory_bytes else 16
            if spec.vector_dif_padded_prefix:
                compact = spec.vector_dif_layout == "compact"
                # Compaction keeps both transposed planes live while joining
                # them. Widen the frequency axis independently of the rows.
                wider = (7 * tile * 64 if compact else 4 * 64 ** 2) * spec.complex_bytes
                cfg = replace(cfg, io_mode="vector_interleaved",
                              tile_size=64 if wider <= caps.max_shared_memory_bytes else tile)
                cfg = replace(cfg, block_size=tile if compact else cfg.tile_size)
            else:
                cfg = replace(cfg, tile_size=tile, block_size=tile)
        elif spec.vector_dif_layout == "compact":
            if spec.vector_dif_flat_output and spec.vector_dif_inverse_real:
                resident = max(1, vector_local_elements(caps, spec) // 2)
                cfg = replace(cfg, block_size=1 << (resident.bit_length() - 1),
                              io_mode="vector_interleaved")
            elif spec.vector_dif_flat_output and spec.output_axis:
                resident = max(1, vector_local_elements(caps, spec) // 2)
                cfg = replace(cfg, block_size=1 << (resident.bit_length() - 1))
            else:
                cfg = replace(cfg, block_size=max(8, min(512, cfg.block_size * 4)))
        else:
            radix, prefix = spec.stage_radix, spec.stage_span
            remaining = spec.length // (radix * prefix)
            contiguous = remaining if spec.vector_dif_layout == "sample" else prefix
            if spec.vector_dif_padded_prefix:
                axis = spec.vector_dif_padded_prefix
                contiguous = (vector_dif_align(remaining) if spec.vector_dif_layout == "sample"
                              else prefix // axis * vector_dif_align(axis))
            live = 8
            if spec.vector_dif_wide:
                short_tail_limit = max(1, caps.max_shared_memory_bytes // (3 * radix * spec.complex_bytes))
                short_tail_tile = 1 << (short_tail_limit.bit_length() - 1)
                short_tail = (spec.vector_dif_layout == "prefix" and 1 < remaining <= radix
                              and radix >= 13 and prefix % VECTOR_DIF_SECTOR_WORDS == 0
                              and prefix // 4 >= short_tail_tile)
                live = 3 if short_tail else 5
            local = caps.max_shared_memory_bytes // (live * radix * spec.complex_bytes)
            elements = max(1, min(next_power_of_two(contiguous), local))
            if spec.vector_dif_tile_hint:
                tile = spec.vector_dif_tile_hint
                sample = spec.vector_dif_layout == "sample"
                radix2_rader = sample and prefix == 1 and radix >= 17 and is_power_of_two(radix - 1)
                live_vectors = 2 * radix + 10 if radix2_rader else 3 * radix + (2 if sample else 0)
                if (not spec.vector_dif_resident or spec.vector_dif_padded_prefix
                        or spec.input_axis or spec.output_axis or spec.stockham_real
                        or not is_power_of_two(tile) or tile > min(1024, next_power_of_two(contiguous))
                        or tile * live_vectors * spec.complex_bytes > caps.max_shared_memory_bytes):
                    raise ValueError("resident DIF tile exceeds its layout or local memory budget")
                elements = tile
            cfg = replace(cfg, block_size=1 << (elements.bit_length() - 1),
                          io_mode="vector_interleaved" if spec.vector_dif_resident else cfg.io_mode,
                          twiddle_mode="table" if remaining > 1 else "compute")
    elif spec.kind == "stockham_stage" and mode != "fallback":
        radix = spec.stage_radix
        cfg = fallback_config(caps, spec)
        # Limit each stage independently of total FFT extent and batch.
        # Odd radices keep more intermediates alive than binary codelets.
        streams = 4 * radix if radix % 2 else 2 * radix
        threads = cfg.num_warps * caps.warp_size
        budget = (threads * caps.register_file_bytes_per_thread if caps.is_simt
                  else caps.max_shared_memory_bytes // 4)
        vector = vector_io_supported(caps, spec) and not (spec.input_axis or spec.output_axis)
        if vector:
            # Paired loads, local layout exchange and the phase vector share
            # the same local storage as the butterfly.
            elements = max(1, budget // ((streams + radix) * spec.complex_bytes))
        else:
            elements = min(cfg.block_size, max(1, budget // (streams * spec.complex_bytes)))
        io = cfg.io_mode
        if spec.n1:
            io = "interleaved_pair" if spec.dtype == "complex128" else (
                "packed_u64" if caps.supports_packed_u64_io else io)
        cfg = replace(cfg, block_size=1 << (elements.bit_length() - 1),
                      io_mode="vector_interleaved" if vector else io,
                      twiddle_mode="table" if spec.stage_span > 1 else "compute")
    elif spec.kind == "fused_tensor":
        if caps.is_simt:
            volume_plane = (spec.tensor_volume_plane and caps.warp_size > 32
                            and caps.supports_fast_trig and caps.supports_tle_smem
                            and caps.supports_packed_u64_io and spec.dtype == "complex64")
            use_flat_plane = (spec.tensor_real_forward or volume_plane) and not spec.n0
            cfg = next(_flat_tensor_configs(caps, spec), None) if use_flat_plane else None
            if cfg is None:
                cfg = next(_simt_tensor_configs(caps, spec), None)
            if cfg is None:
                raise ValueError("tensor does not fit a SIMT fused tile")
            # Sparse grids favor one residue per CTA. Fold conjugate phase
            # pairs over the leading axis before transforming each plane.
            if (prefer_paired_io and _wide_register_only_exchange(caps) and spec.dtype == "complex128"
                    and not (spec.tensor_real_forward or spec.tensor_real_inverse or spec.tensor_plane_columns)
                    and 2 < spec.n0 <= 16 and spec.batch_hint * spec.n0 < caps.multiprocessor_count
                    and cfg.block_size * spec.n0 == spec.length
                    and cfg.block_size * spec.complex_bytes <= caps.warp_size * caps.register_file_bytes_per_thread // 4):
                cfg = replace(cfg, io_mode="interleaved_pair", tile_size=1)
        else:
            cfg = next(_vector_tensor_configs(caps, spec), None)
            if cfg is None:
                raise ValueError("tensor does not fit the vector fused tile budget")
    elif spec.kind == "completion_wait":
        cfg = replace(fallback_config(caps, spec), num_warps=1, block_size=caps.warp_size)
    elif spec.kind in PRIME_KERNELS:
        tile = next(_table_prime_tiles(caps, spec), None) if mode != "fallback" else None
        row = _stockham_prime_row(caps, spec) if mode != "fallback" else None
        cfg = tile or row or _select_prime_config(caps, spec, single_column=mode != "fallback")
    elif mode == "fallback":
        cfg = fallback_config(caps, spec)
    else:
        cfg = _select_optimized(caps, spec)

    cfg = replace(cfg, io_layout=spec.io_layout,
                  real_boundary="none" if spec.frequency_tile or spec.matrix_dft or spec.matrix_fourstep_stage
                  else spec.real_boundary)
    if mode != "fallback" and spec.io_layout != "contiguous":
        cfg = _select_fourstep_config(caps, spec, cfg)
    if mode != "fallback" and cfg.real_boundary != "none" and cfg.algorithm != "real_band":
        cfg = _select_packed_real_config(caps, spec, cfg)
        cfg = _balance_short_real_codelets(caps, spec, cfg)
    if spec.kind == "leaf_c2c" and (spec.input_axis or spec.output_axis):
        cfg = _select_plane_axis_config(caps, spec, cfg)
    if mode != "fallback":
        cfg = _select_register_exchange_tile(caps, spec, cfg)
        cfg = _select_vector_config(caps, spec, cfg)
        if (vector_io_supported(caps, spec) and spec.kind == "leaf_c2c" and spec.io_layout == "contiguous"
                and cfg.algorithm in ("ct2d_register", "vector_ct2d")):
            rows = vector_ct_row_limit(caps, spec, cfg.algorithm)
            if rows and rows < cfg.leaf_pack:
                cfg = replace(cfg, batch_pack=1 << (rows.bit_length() - 1))
        if spec.packed_vector_dif_boundary and spec.vector_real_boundary and spec.batch_hint > 1:
            # Reuse a pair of reflected windows' phase vector across rows
            # only when the grouped grid still fills the vector cores.
            # A full window can use the interleaved rotation too. Reserve
            # its signed weights and partner vectors before grouping rows.
            full = spec.length % (4 * cfg.block_size) == 0
            block = cfg.block_size
            if full and 24 * block * spec.complex_bytes > caps.max_shared_memory_bytes:
                block = max(VECTOR_DIF_SECTOR_WORDS, block // 2)
            tiles = math.ceil(spec.length / (4 * block))
            for group in ((8, 4) if full else (8,)):
                if tiles * (spec.batch_hint // group) >= caps.multiprocessor_count:
                    cfg = replace(cfg, block_size=block, batch_pack=group)
                    break
        if spec.kind == "leaf_c2c":
            cfg = _select_dense_standalone_cooperative(caps, spec, cfg)
            cfg = next(_table_sparse_tiles(caps, spec, cfg), cfg)
            cfg = _select_paired_real_tail(caps, spec, cfg)
            if cfg.algorithm in ("dif_register", "stockham_reg", "coop_smem"):
                required = _real_dif_min_warps(caps, spec, cfg)
                expand = required > cfg.num_warps
                cfg = next(_table_real_tiles(caps, spec, expand_dif=expand), cfg)
                if expand and cfg.algorithm == "dif_register":
                    # Two resident tiles may exceed the shared-memory
                    # limit. Spread the original DIF across more waves.
                    cfg = replace(cfg, num_warps=_clamp_warps(caps, required))
            if spec.dense_volume_axis:
                cfg = _dense_volume_axis_config(caps, spec)
            elif spec.volume_strips:
                cfg = (next(_table_inverse_rows(caps, spec), None)
                       or next(_table_short_rows(caps, spec), None)
                       or next(_table_volume_tiles(caps, spec), None)
                       or next(_table_mixed_tiles(caps, spec), None) or _volume_strip_config(caps, spec, cfg))
                if (prefers_axis_exchange(caps, spec) and cfg.algorithm == "wave_dif" and spec.dtype == "complex64"
                        and spec.real_boundary == "none" and spec.input_axis and not spec.input_axis.transposed
                        and spec.output_axis and not spec.output_axis.transposed and is_power_of_two(spec.length)
                        and spec.length > caps.warp_size and cfg.num_warps == 1):
                    cfg = replace(cfg, reorder_output_in_wave=True)
            else:
                cfg = _select_sector_stockham(caps, spec, cfg)
            # Register DIT and co-prime register rows use dynamic indexing
            # for the Hermitian partner. The cooperative tail can instead
            # read the reflected bin directly out of the last local tile.
            if (short_static_exchange(caps) and spec.real_boundary == "packed_r2c"
                    and cfg.algorithm in ("dit_register", "ct2d_register")):
                cfg = _select_fused_cooperative(caps, spec, cfg)
    if (spec.kind == "leaf_c2c" and spec.io_layout == "contiguous"
            and not (_compact_volume_store(spec) and cfg.algorithm in ("stockham_reg", "coop_smem"))
            and not _independent_volume_columns(spec, cfg)
            and not _short_pitched_stockham_real(caps, spec, cfg)):
        pack = cfg.leaf_pack
        for axis in (spec.input_axis, spec.output_axis):
            if axis:
                pack = math.gcd(pack, axis.inner_lines)
        if pack != cfg.leaf_pack:
            if cfg.algorithm == "wave_dif":
                lanes = spec.length // (cfg.wave_radix or (spec.length // caps.warp_size))
                if lanes < caps.warp_size and lanes * pack < caps.warp_size:
                    cfg = replace(cfg, algorithm="dit_register", exchange="register_permute",
                                  block_size=spec.length, num_warps=1, wave_radix=0,
                                  reorder_output_in_wave=False)
                else:
                    cfg = replace(cfg, block_size=lanes * pack,
                                  num_warps=_clamp_warps(caps, math.ceil(lanes * pack / caps.warp_size)))
            elif cfg.algorithm in ("thread_local", "coop_smem", "stockham_reg"):
                cfg = replace(cfg, block_size=cfg.block_size // cfg.leaf_pack * pack)
            cfg = replace(cfg, batch_pack=pack)
    if (prefer_paired_io and mode != "fallback" and spec.kind == "prime_leaf"
            and _interleaved_pair_supported(caps, spec, cfg)):
        cfg = replace(cfg, io_mode="interleaved_pair")
    if (mode != "fallback" and has_large_exchange_tiles(caps) and cfg.algorithm == "coop_smem"
            and not (spec.input_axis or spec.output_axis)):
        rader = spec.kind == "prime_rader" and spec.prime_io == "complex"
        if (spec.kind in PRIME_AXES or rader) and spec.dtype == "complex128":
            cfg = replace(cfg, io_mode="interleaved_pair")
        elif (cfg.io_layout in ("fourstep_row", "fourstep_col") and is_power_of_two(spec.n1)
              and is_power_of_two(spec.n2)):
            cfg = _select_binary_exchange(caps, spec, cfg)
    if mode != "fallback" and spec.io_layout != "contiguous":
        cfg = _balance_cooperative_stages(caps, spec, cfg)
        # Coalesce adjacent matrix columns at the external edge of a
        # mixed transform. All unpitched leaves retain their own layout.
        columns = spec.input_axis if spec.io_layout == "fourstep_row" else spec.output_axis
        if (columns and columns.transposed and not columns.inner_lines and not columns.real_pair_stride
                and spec.io_layout in ("fourstep_row", "fourstep_col") and spec.dtype == "complex64"
                and _prefer_mixed_plane_pack(caps, spec) and cfg.algorithm == "coop_smem"
                and cfg.exchange == "tle_smem" and cfg.io_mode == "packed_u64"
                and not is_power_of_two(spec.length) and spec.length % 2 and not spec.completion_signal):
            factors = cfg.stage_radices or cooperative_radices(spec.length, cooperative_radix_limit(caps, spec), fused=True)
            pack = 128 // spec.complex_bytes
            lanes = next_power_of_two(spec.length // min(factors)) * pack
            if (len(factors) == 2 and columns.lines >= pack and lanes <= caps.max_threads_per_block
                    and cfg.inner_pack < pack and lanes >= caps.warp_size
                    and spec.batch_hint >= pack * 2 * caps.multiprocessor_count
                    and cooperative_smem_bytes(spec, pack, len(factors), cfg.smem_buffers) <= caps.max_shared_memory_bytes):
                cfg = replace(cfg, inner_pack=pack, block_size=lanes, num_warps=lanes // caps.warp_size)
                # For a column with two different padded digit widths,
                # use the wider set of lanes on the contiguous input.
                # The pitched output already spans a sector per digit.
                if (spec.io_layout == "fourstep_col" and not overrides
                        and next_power_of_two(factors[0]) > next_power_of_two(factors[1])):
                    cfg = replace(cfg, reverse_fourstep_axis="column")

        # Avoid changing just the producer of a narrow strided plane.
        # Either the short axis covers a whole sector, or both padded
        # axes hold a pair of lines within half the local memory.
        # The other tiles remain available to the plan search.
        if (spec.packed_fourstep_axis
                or 2 * 64 * min(spec.n1, spec.n2) <= caps.max_shared_memory_bytes
                or 4 * spec.complex_bytes * next_power_of_two(max(spec.n1, spec.n2))
                <= caps.max_shared_memory_bytes):
            # Keep a register-resident producer on targets with space for
            # two full radix-16 banks. Offer its LDS peer to plan search.
            incumbent = (not spec.packed_fourstep_axis
                         and caps.register_file_bytes_per_thread >= 32 * spec.complex_bytes
                         and not _sparse_fourstep_phase(caps, spec)
                         and (cfg.algorithm == "stockham_reg" or cfg.fourstep_twiddle == "fast_trig"))
            # Paired mirrors need exactly two cooperative digits. A short
            # radix expansion may add a third bank at the recovery edge.
            if not incumbent and not (spec.paired_real_fourstep and short_static_exchange(caps)):
                cfg = next(_table_fourstep_tiles(caps, spec, cfg), cfg)
    if (not prefer_paired_io and cfg.io_mode == "interleaved_pair"
            and (has_large_exchange_tiles(caps) or spec.kind in PRIME_AXES)):
        cfg = replace(cfg, io_mode="scalar")
    if (prefer_paired_io and mode != "fallback" and spec.kind == "leaf_c2c"
            and _interleaved_pair_supported(caps, spec, cfg)):
        dense_plane = any(axis and axis.lines >= 4 * caps.warp_size
                          and axis.plane_pitch * spec.complex_bytes > caps.max_shared_memory_bytes
                          for axis in (spec.input_axis, spec.output_axis))
        packed_columns = cfg.io_layout in ("fourstep_row", "fourstep_col") and (
            cfg.inner_pack * spec.complex_bytes >= 64
        )
        sector_leaf = (cfg.io_layout == "contiguous" and cfg.stage_radices
                       and supports_sector_stockham(caps))
        if dense_plane or packed_columns or sector_leaf:
            cfg = replace(cfg, io_mode="interleaved_pair")
    if mode != "fallback" and spec.kind != "completion_wait" and overrides:
        valid_fields = set(OptimizationConfig.__dataclass_fields__)
        filtered = {k: v for k, v in overrides.items() if k in valid_fields and v is not None}
        cfg = replace(cfg, **filtered)

    if (not overrides and spec.paired_real_fourstep and spec.direction == "forward"
            and spec.io_layout == "fourstep_col"):
        # The mirror map operates on the last Stockham digit in natural frequency order.
        cfg = replace(cfg, use_pfa=False)
    if not overrides:
        if mode != "fallback":
            cfg = _balance_mixed_banks(caps, spec, cfg)
            cfg = _mixed_phase_banks(caps, spec, cfg)
            cfg = _paired_real_banks(caps, spec, cfg)
        cfg = _volume_group_fallback(caps, spec, cfg)
        cfg = _linear_exchange(caps, spec, cfg)
        if mode != "fallback":
            cfg = _pack_short_plane_rows(caps, spec, cfg)
            cfg = _subwave_plane_columns(caps, spec, cfg)
            # When a row occupies a fraction of a wave, group one sector
            # of half spectra while there are enough independent rows.
            if (paired_volume_rows(caps, spec, cfg) and spec.length < caps.warp_size
                    and cfg.leaf_pack * spec.complex_bytes < 128
                    and 2 * cfg.num_warps in caps.legal_num_warps()
                    and spec.batch_hint >= 2 * cfg.leaf_pack * caps.multiprocessor_count):
                cfg = replace(cfg, batch_pack=2 * cfg.batch_pack, num_warps=2 * cfg.num_warps,
                              block_size=2 * cfg.block_size)
            # Give each lane a pair of adjacent packed real stores
            # when a full row can occupy the reduced wave grid.
            if (cfg.algorithm == "stockham_reg" and cfg.packed_register_exchange
                    and cfg.io_mode == "packed_u64" and cfg.io_layout == "contiguous"
                    and cfg.real_boundary == "packed_c2r" and spec.dtype == "complex64"
                    and spec.input_axis and spec.output_axis and not spec.input_axis.transposed
                    and not spec.output_axis.transposed and not spec.completion_signal
                    and caps.warp_size > 32 and prefers_axis_exchange(caps, spec)
                    and caps.supports_grouped_volume_exchange and cfg.leaf_pack == 1
                    and is_power_of_two(spec.length) and cfg.num_warps >= 4
                    and all(p % 4 == 0 for p in (spec.output_axis.row_pitch, spec.output_axis.group_pitch,
                                                 spec.output_axis.plane_pitch))
                    and cfg.stage_radices[-1] == min(cfg.stage_radices)
                    and spec.length // cfg.stage_radices[-1] == caps.warp_size * cfg.num_warps
                    and 2 * max(cfg.stage_radices) * spec.complex_bytes <= cooperative_register_budget(caps, spec)):
                cfg = replace(cfg, num_warps=cfg.num_warps // 2)
    validate_config(caps, spec, cfg)
    if not _fourstep_register_tile_fits(caps, spec, cfg):
        raise ValueError("FourStep register tile exceeds the launch register budget")
    return cfg


def _select_optimized(caps: HardwareCapabilities, spec: TransformSpec) -> OptimizationConfig:
    io_mode: IoMode = (
        "packed_u64" if (spec.dtype == "complex64" and caps.supports_packed_u64_io) else "scalar"
    )
    twiddle_mode: TwiddleMode = (
        "fast_trig"
        if (spec.dtype == "complex64" and caps.supports_fast_trig)
        else "compute"
    )

    if spec.kind == "leaf_c2c":
        standalone = (
            spec.io_layout == "contiguous" and not (spec.input_axis or spec.output_axis)
            and not spec.completion_signal
        )
        if spec.length > MAX_POWER2_LEAF_LENGTH and _wide_leaf_fits(caps, spec):
            if (standalone and spec.resident_real_fourstep and has_large_exchange_tiles(caps)
                    and is_power_of_two(spec.length) and spec.n1 * spec.n2 == spec.length
                    and spec.real_boundary in ("packed_r2c", "packed_c2r") and io_mode == "packed_u64"
                    and 2 * spec.length * spec.complex_bytes <= caps.max_shared_memory_bytes):
                factors = (*cooperative_radices(spec.n1, 16), spec.n2)
                return OptimizationConfig(
                    algorithm="coop_smem", exchange="tle_smem", io_mode=io_mode,
                    twiddle_mode="fast_trig" if spec.direction == "inverse" else "table_recurrence",
                    real_boundary=spec.real_boundary, stage_radices=factors, block_size=spec.length // min(factors),
                    num_warps=max(caps.legal_num_warps()), smem_buffers=2, swizzle_smem=True,
                )
            if (standalone and caps.warp_size >= 64 and caps.supports_tle_smem
                    and caps.supports_fast_trig and io_mode == "packed_u64"
                    and (2 if spec.real_boundary != "none" else 1)
                        * spec.length * spec.complex_bytes <= caps.max_shared_memory_bytes):
                limit = min(16, cooperative_radix_limit(caps, spec))
                factors = cooperative_radices(spec.length, limit, fused=True)
                warps = max(caps.legal_num_warps())
                bulk, tail = divmod(spec.length.bit_length() - 1, limit.bit_length() - 1)
                if spec.real_boundary == "none":
                    factors = (limit,) * bulk + ((1 << tail,) if tail else ())
                    if (tail == 2 and bulk >= 2 and limit >= 8
                            and spec.batch_hint >= 2 * caps.multiprocessor_count):
                        # Spread the two-bit tail across the earlier register
                        # banks while keeping a wide final exchange.
                        bits = limit.bit_length() - 1 + tail
                        small, large = 1 << (bits // 2), 1 << ((bits + 1) // 2)
                        factors = (limit, small, large, *((limit,) * (bulk - 2)))
                elif spec.real_boundary == "packed_c2r" and 0 < tail <= 2 and bulk >= 2:
                    short = 1 << tail
                    wide = (limit,) * bulk
                    factors = (short, *wide)
                    warps = _clamp_warps(caps, math.ceil(spec.length / (limit * caps.warp_size)))
                if factors:
                    work = spec.length // min(factors)
                    return OptimizationConfig(
                        algorithm="coop_smem", exchange="tle_smem", io_mode=io_mode,
                        twiddle_mode="table_recurrence" if spec.real_boundary == "none" else "fast_trig",
                        stage_radices=factors, block_size=work, smem_buffers=1,
                        num_warps=warps,
                        swizzle_smem=caps.supports_smem_swizzle,
                    )
            orders = stockham_factor_orders(caps, spec)
            if orders:
                order = orders[0]
                return OptimizationConfig(
                    algorithm="stockham_reg", exchange="register_permute", io_mode=io_mode,
                    twiddle_mode="table_recurrence", num_warps=max(caps.legal_num_warps()),
                    block_size=spec.length // order[0], stage_radices=order,
                )
        short_transform = caps.is_simt and spec.length <= 16 and spec.length < caps.warp_size
        # Scalar complex IO on a populated grid benefits from lanes coalescing
        # the row when one transform fills the conservative per-thread budget.
        parallel_scalar_io = (
            is_power_of_two(spec.length)
            and io_mode == "scalar"
            and spec.length * spec.complex_bytes >= caps.register_file_bytes_per_thread
            and (4 * spec.batch_hint >= caps.multiprocessor_count
                 or (standalone and spec.batch_hint == 1 and caps.warp_size >= 64
                     and spec.dtype == "complex128"))
        )
        if (short_transform and standalone and spec.real_boundary in ("none", "packed_r2c_direct", "c2r_direct")
                and io_mode == "packed_u64" and caps.warp_size > 32
                and caps.supports_wave_gather and caps.supports_fast_trig
                and is_power_of_two(spec.length)
                and (spec.batch_hint == 1 or spec.batch_hint >= caps.multiprocessor_count)):
            lanes = spec.length
            if lanes >= caps.warp_size // 4:
                if spec.batch_hint == 1 and spec.real_boundary in ("none", "c2r_direct"):
                    return OptimizationConfig(
                        algorithm="wave_dif", exchange="wave_gather", io_mode=io_mode,
                        twiddle_mode="fast_trig", block_size=lanes, num_warps=1, wave_radix=1,
                    )
                # Map each independent FFT to a subwave and keep its
                # permutation local even when the CTA owns several waves.
                warps = _clamp_warps(caps, min(8, max(1, spec.batch_hint * lanes // (2 * caps.warp_size))))
                max_warps = max(caps.legal_num_warps())
                tile_lanes = spec.batch_hint * lanes
                wide_block_lanes = max_warps * caps.warp_size
                if (spec.real_boundary in ("none", "packed_r2c_direct") and max_warps > 8
                        and wide_block_lanes // 2 < tile_lanes <= wide_block_lanes):
                    # A single wide block can own the short batch and reuse its roots.
                    warps = max_warps
                pack = warps * caps.warp_size // lanes
                return OptimizationConfig(
                    algorithm="wave_dif", exchange="wave_gather", io_mode=io_mode,
                    twiddle_mode="table", batch_pack=pack, block_size=warps * caps.warp_size,
                    num_warps=warps, wave_radix=1, reorder_output_in_wave=True,
                )
        if short_transform and (not parallel_scalar_io or spec.real_boundary != "none"):
            batch_pack = _choose_batch_pack(
                caps, spec, max_elements_per_block=spec.length * caps.warp_size,
                max_pack=caps.warp_size,
            )
            return OptimizationConfig(
                algorithm="thread_local",
                exchange="thread_local",
                io_mode=io_mode,
                batch_pack=batch_pack,
                block_size=batch_pack,
                num_warps=1,
                num_stages=caps.preferred_num_stages,
            )

        register_bytes_per_wave = caps.register_file_bytes_per_thread * caps.warp_size
        mixed = not is_power_of_two(spec.length)
        tile_bytes = spec.length * spec.complex_bytes
        dense_plane_rows = (
            spec.input_axis and spec.output_axis and spec.io_layout == "contiguous"
            and not spec.completion_signal and not spec.input_axis.transposed
            and not spec.output_axis.transposed and not spec.input_axis.inner_lines
            and not spec.output_axis.inner_lines
            and spec.input_axis.row_pitch == spec.output_axis.row_pitch == spec.length
            and spec.batch_hint >= 8 * caps.multiprocessor_count
        )
        if ((standalone or dense_plane_rows) and spec.real_boundary == "none" and not mixed
                and caps.warp_size >= 64 and caps.supports_tle_smem and caps.supports_fast_trig
                and io_mode == "packed_u64" and spec.length >= 8 * caps.warp_size
                and 2 * tile_bytes <= caps.max_shared_memory_bytes
                and (spec.batch_hint >= caps.multiprocessor_count or
                     (spec.batch_hint == 1 and spec.length >= 16 * caps.warp_size))):
            # Small cooperative butterflies bound live registers and use
            # native phases while each CTA owns a single contiguous row.
            radix_limit = min(8, caps.register_file_bytes_per_thread // (4 * spec.complex_bytes))
            if (standalone and spec.batch_hint >= caps.multiprocessor_count
                    and tile_bytes <= 2 * register_bytes_per_wave):
                radix_limit = min(16, caps.register_file_bytes_per_thread // (2 * spec.complex_bytes))
            if radix_limit >= 2 and (factors := cooperative_radices(spec.length, radix_limit)):
                if standalone and len(factors) > 2 and factors[-1] < factors[0]:
                    factors = (factors[0], factors[-1], *factors[1:-1])
                work = spec.length // min(factors)
                warps = _clamp_warps(caps, math.ceil(work / (2 * caps.warp_size)))
                if standalone and spec.batch_hint >= caps.multiprocessor_count:
                    # Keep stage banks in registers while the tile fits
                    # across a few waves. Use a single root per butterfly.
                    warps = _clamp_warps(caps, math.ceil(work / caps.warp_size))
                    return OptimizationConfig(
                        algorithm="stockham_reg", exchange="register_permute", io_mode=io_mode,
                        twiddle_mode="fast_trig" if work <= caps.warp_size else "table_recurrence",
                        block_size=work, num_warps=warps, stage_radices=factors,
                    )
                return OptimizationConfig(
                    algorithm="coop_smem", exchange="tle_smem", io_mode=io_mode, twiddle_mode="fast_trig",
                    block_size=work, num_warps=warps, stage_radices=factors, smem_buffers=1,
                    swizzle_smem=caps.supports_smem_swizzle,
                )
        # Compare the live tile to a 256-thread CTA register budget. On a
        # sparse grid, cooperative stages can trade shared memory for registers.
        cta_register_budget = min(256, caps.max_threads_per_block) * caps.register_file_bytes_per_thread
        register_pressure = (
            spec.dtype == "complex128"
            and spec.length * spec.complex_bytes >= cta_register_budget
            and 4 * spec.batch_hint < caps.multiprocessor_count
        )
        if (standalone and spec.batch_hint == 1 and spec.real_boundary == "none" and not mixed
                and register_pressure and tile_bytes <= cta_register_budget
                and caps.warp_size > 32 and caps.supports_tle_smem and caps.supports_wave_gather
                and not caps.supports_fast_trig):
            # Split the butterfly bank across the resident waves and read
            # one root per butterfly, keeping full-row exchanges out of LDS.
            radix_limit = min(8, caps.register_file_bytes_per_thread // spec.complex_bytes)
            warps = min(256, caps.max_threads_per_block) // caps.warp_size
            if radix_limit >= 2 and warps in caps.legal_num_warps():
                factors = cooperative_radices(spec.length, radix_limit)
                return OptimizationConfig(
                    algorithm="stockham_reg", exchange="register_permute", io_mode=io_mode,
                    twiddle_mode="table_recurrence", stage_radices=factors, num_warps=warps,
                    block_size=spec.length // min(factors),
                )
        if caps.is_simt and caps.supports_tle_smem and (mixed or register_pressure):
            factors = cooperative_radices(spec.length)
            if factors:
                sparse_mixed_wave = (
                    mixed and standalone and spec.batch_hint == 1 and spec.real_boundary == "none"
                    and io_mode == "packed_u64" and caps.warp_size >= 64
                    and caps.supports_fast_trig and caps.supports_wave_gather and len(factors) == 3
                    and next_power_of_two(spec.length // min(factors)) == caps.warp_size
                    and next_power_of_two(spec.length // max(factors)) <= caps.warp_size // 2
                )
                if sparse_mixed_wave:
                    # Put the widest butterfly group in the middle, where
                    # the lane exchange benefits from a full wave. Reuse its
                    # base phase instead of loading the entire root bank.
                    factors = (factors[0], factors[2], factors[1])
                buffers = 2 if mixed else 1
                per_batch = cooperative_smem_bytes(spec, 1, len(factors), buffers)
                if per_batch <= caps.max_shared_memory_bytes:
                    max_pack = min(4, caps.max_shared_memory_bytes // max(1, per_batch))
                    batch_pack = _choose_batch_pack(
                        caps, spec, max_elements_per_block=spec.length * max_pack,
                        max_pack=max_pack,
                    )
                    if (mixed and standalone and spec.real_boundary == "none" and caps.warp_size >= 64
                            and spec.batch_hint >= 2 * caps.multiprocessor_count
                            and next_power_of_two(spec.length // min(factors)) <= caps.warp_size):
                        # One wave can exchange the whole mixed-radix tile.
                        # Independent CTAs keep its subgroups off other rows.
                        batch_pack = 1
                    work = max(next_power_of_two(spec.length // r) for r in factors) * batch_pack
                    lanes_per_thread = 1 if mixed and spec.batch_hint < caps.multiprocessor_count else 2
                    num_warps = _clamp_warps(
                        caps, math.ceil(work / (lanes_per_thread * caps.warp_size)),
                    )
                    return OptimizationConfig(
                        algorithm="coop_smem",
                        exchange="tle_smem",
                        io_mode=io_mode,
                        twiddle_mode="table" if mixed and not sparse_mixed_wave else "table_recurrence",
                        batch_pack=batch_pack,
                        block_size=work,
                        smem_buffers=buffers,
                        swizzle_smem=not mixed and caps.supports_smem_swizzle,
                        num_warps=num_warps,
                        num_stages=caps.preferred_num_stages,
                        stage_radices=factors if sparse_mixed_wave else (),
                    )

        # 1. Wave-local DIF (unifies warp32 and warp64 wave-level register FFTs)
        if (
            caps.is_simt
            and caps.supports_wave_gather
            and is_power_of_two(spec.length)
            and spec.length >= caps.warp_size
        ):
            radix = spec.length // caps.warp_size
            live_bytes_per_lane = radix * spec.complex_bytes
            if (
                radix <= MAX_AUTO_WAVE_RADIX
                and live_bytes_per_lane <= caps.register_file_bytes_per_thread
            ):
                # Pack multiple independent waves per CTA when batch is large
                max_waves = min(8, caps.max_warps_per_block)
                max_elems = max_waves * spec.length
                batch_pack = _choose_batch_pack(
                    caps, spec, max_elements_per_block=max_elems, max_pack=max_waves
                )
                num_warps = _clamp_warps(caps, max(1, batch_pack))
                return OptimizationConfig(
                    algorithm="wave_dif",
                    exchange="wave_gather",
                    io_mode=io_mode,
                    twiddle_mode="table" if spec.dtype == "complex128" else twiddle_mode,
                    batch_pack=batch_pack,
                    block_size=caps.warp_size,
                    num_warps=num_warps,
                    num_stages=caps.preferred_num_stages,
                    reorder_output_in_wave=True,
                    wave_radix=radix,
                )

        # 2. Register-tiled power-of-two DIF / DIT
        if is_power_of_two(spec.length) and 2 <= spec.length <= MAX_POWER2_LEAF_LENGTH:
            # Radix-4 DIF reduces twiddle operations and works cleanly for
            # larger transforms and FP64 where register pressure dominates.
            # Vector blocks use the DIF layout and compute stage roots.
            use_dif = not caps.is_simt or spec.length >= 256 or spec.dtype == "complex128"
            max_elems = register_bytes_per_wave // spec.complex_bytes
            batch_pack = _choose_batch_pack(
                caps,
                spec,
                max_elements_per_block=max_elems if caps.is_simt else spec.length,
                max_pack=16 if caps.is_simt else 1,
            )
            total_elems = batch_pack * spec.length
            wanted_warps = 1
            use_phase_table = False
            if caps.is_simt:
                # A compact CTA limits cross-wave layout exchanges. Widen it when
                # the live tile exceeds the conservative per-wave register estimate.
                compact_warps = max(1, 128 // caps.warp_size)
                tile_warps = total_elems // (caps.warp_size * 4)
                byte_budget = 2 * register_bytes_per_wave
                need_warps = (total_elems * spec.complex_bytes + byte_budget - 1) // byte_budget
                wanted_warps = max(need_warps, min(compact_warps, tile_warps))
                if (standalone and spec.real_boundary == "none" and spec.batch_hint == 1
                        and caps.warp_size >= 64 and not caps.supports_wave_gather
                        and not caps.supports_tle_smem and io_mode == "packed_u64"
                        and 2 * total_elems * spec.complex_bytes <= register_bytes_per_wave):
                    wanted_warps = 1
                    use_phase_table = use_dif
            phase: TwiddleMode = "table"
            if use_phase_table:
                phase = "table_recurrence"
            elif (standalone and spec.real_boundary == "none" and spec.batch_hint == 1
                    and caps.warp_size > 32 and caps.supports_wave_gather and not caps.supports_fast_trig
                    and io_mode == "packed_u64" and tile_bytes >= register_bytes_per_wave):
                # An isolated line cannot hide the recurrence chain once
                # it fills a wave's register budget. Read independent roots.
                phase = "table"
            elif use_dif and (not caps.is_simt or spec.dtype == "complex64"):
                phase = "recurrence"
            return OptimizationConfig(
                algorithm="dif_register" if use_dif else "dit_register",
                exchange="register_permute",
                io_mode=io_mode,
                twiddle_mode=phase,
                batch_pack=batch_pack,
                block_size=spec.length,
                num_warps=_clamp_warps(caps, wanted_warps),
                num_stages=caps.preferred_num_stages,
            )

        # 3. Factor the length across the two axes of a register tile.
        split = spec.ct2d_split()
        if split is not None:
            a, b = split
            p_a, p_b = next_power_of_two(a), next_power_of_two(b)
            tile_elements = p_a * p_b
            batch_pack = _choose_batch_pack(
                caps, spec,
                max_elements_per_block=max(
                    spec.length,
                    register_bytes_per_wave // (spec.complex_bytes * 2) * spec.length // tile_elements,
                ),
                max_pack=4 if caps.is_simt else 1,
            )
            live_bytes = batch_pack * tile_elements * spec.complex_bytes * 2
            wanted_warps = (live_bytes + register_bytes_per_wave - 1) // register_bytes_per_wave
            # Scalar vectors that fill at least half a wave benefit from CT's
            # unit-stride loading and storing. Packed IO and sparse vectors
            # favor PFA's elimination of the inter-axis root lookup.
            use_pfa = io_mode == "packed_u64" or 2 * max(p_a, p_b) < caps.warp_size
            return OptimizationConfig(
                algorithm="ct2d_register",
                exchange="register_permute",
                io_mode=io_mode,
                twiddle_mode="table",
                batch_pack=batch_pack,
                block_size=tile_elements,
                num_warps=_clamp_warps(caps, wanted_warps),
                num_stages=caps.preferred_num_stages,
                use_pfa=use_pfa,
            )

        # 4. Thread-local register mixed-radix leaf (arbitrary factorized N <= 64)
        factors = spec.factors or factorize_radices(spec.length)
        if factors and math.prod(factors) == spec.length and spec.length <= MAX_THREAD_LOCAL_MIXED_LENGTH:
            batch_pack = 32 if (caps.is_simt and spec.length <= 16) else (16 if caps.is_simt else 8)
            if spec.dtype == "complex128":
                batch_pack = max(4, batch_pack // 2)
            num_warps = _clamp_warps(caps, max(1, batch_pack // max(1, caps.warp_size // 4)))
            return OptimizationConfig(
                algorithm="dit_register",
                exchange="register_permute",
                io_mode=io_mode,
                twiddle_mode="compute",
                batch_pack=batch_pack,
                block_size=batch_pack,
                num_warps=num_warps,
                num_stages=caps.preferred_num_stages,
            )

    base = fallback_config(caps, spec)
    if spec.kind in PACKED_FOURSTEP_BOUNDARIES:
        # Keep enough CTAs in a sparse grid of conjugate pairs. For a
        # populated grid, retain the wider block for coalesced bandwidth.
        pairs = spec.length // 4 + 1
        pairs_per_unit = math.ceil(pairs * spec.batch_hint / caps.multiprocessor_count)
        if has_large_exchange_tiles(caps) and spec.dtype == "complex128":
            io_mode = "interleaved_pair"
        block = min(base.block_size, max(caps.warp_size, next_power_of_two(pairs_per_unit)))
        if spec.dtype == "complex128" and pairs_per_unit < 4 * block:
            # Assign one pair per lane while the grid is small. Each pair
            # keeps two complex operands and its phase live through the store.
            block = min(block, base.num_warps * caps.warp_size)
        return replace(base, io_mode=io_mode, block_size=block,
                       num_warps=_clamp_warps(caps, min(base.num_warps, block // caps.warp_size)),
                       twiddle_mode="fast_trig" if twiddle_mode == "fast_trig" else "table")

    if spec.kind == "stockham_stage":
        return replace(
            base,
            io_mode=io_mode,
            twiddle_mode=twiddle_mode,
            num_stages=caps.preferred_num_stages,
        )

    if spec.kind in ("four_step_twiddle_transpose", "transpose2d"):
        tile = 32 if (caps.is_simt and spec.dtype == "complex64" and caps.max_shared_memory_bytes >= 65536) else 16
        return replace(
            base,
            io_mode=io_mode,
            twiddle_mode=twiddle_mode,
            tile_size=tile,
            block_size=tile,
            num_stages=caps.preferred_num_stages,
        )

    if spec.kind in ("bluestein_prepare", "bluestein_pointwise", "bluestein_finish", "transpose3d"):
        return replace(
            base,
            io_mode=io_mode,
            twiddle_mode=twiddle_mode,
            num_stages=caps.preferred_num_stages,
        )

    return base


def _interleaved_pair_supported(caps, spec, cfg):
    if spec.coalesced_fourstep:
        return caps.is_simt and (spec.dtype == "complex64" or caps.supports_fp64)
    if not caps.is_simt or not caps.supports_fp64 or spec.dtype != "complex128":
        return False
    if _wide_register_only_exchange(caps):
        if spec.kind == "prime_leaf" and cfg.prime_digit_order and spec.input_axis and spec.output_axis:
            return True
        if spec.kind in PRIME_AXES and cfg.algorithm in ("dif_register", "stockham_reg"):
            return True
    if (supports_sector_stockham(caps)
            and spec.kind == "prime_leaf" and cfg.algorithm == "coop_smem"
            and spec.input_axis and spec.output_axis and spec.prime_io == "complex"
            and spec.prime_axis >= 16 * caps.warp_size):
        return True
    if (supports_sector_stockham(caps)
            and spec.kind == "leaf_c2c" and cfg.io_layout == "contiguous"
            and (cfg.stage_radices or (cfg.algorithm == "ct2d_register" and spec.input_axis
                                       and cfg.real_boundary == "packed_c2r"))):
        return True
    if has_large_exchange_tiles(caps) and spec.kind in PACKED_FOURSTEP_BOUNDARIES:
        return True
    if (has_large_exchange_tiles(caps) and cfg.algorithm == "coop_smem"
            and not (spec.input_axis or spec.output_axis)):
        if spec.kind in PRIME_AXES or (spec.kind == "prime_rader" and spec.prime_io == "complex"):
            return True
        if (cfg.io_layout in ("fourstep_row", "fourstep_col") and is_power_of_two(spec.n1)
                and is_power_of_two(spec.n2)):
            return True
    if spec.resident_stockham_pack:
        return True
    if spec.tiled_transpose or spec.kind == "fused_tensor":
        return True
    if spec.kind == "stockham_stage" and spec.n1:
        return True
    if (spec.kind == "leaf_c2c" and cfg.algorithm == "ct2d_register"
            and spec.real_boundary == "none" and caps.warp_size > 32
            and not caps.supports_wave_gather and not caps.supports_tle_smem):
        return True
    if (spec.kind == "leaf_c2c" and cfg.algorithm == "stockham_reg"
            and cfg.io_layout in ("fourstep_row", "fourstep_col")
            and not (spec.input_axis or spec.output_axis or spec.packed_fourstep_axis)):
        return True
    if spec.kind != "leaf_c2c" or cfg.io_layout != "contiguous" or not (spec.input_axis or spec.output_axis):
        return False
    if (caps.warp_size > 32 and not caps.supports_tle_smem and not caps.supports_wave_gather
            and cfg.algorithm in ("ct2d_register", "thread_local")):
        return True
    return cfg.algorithm in ("coop_smem", "stockham_reg", "wave_dif", "dit_register", "dif_register")


def _wide_pitched_axis(caps, spec):
    return any(axis and axis.transposed and axis.row_pitch > caps.warp_size ** 2
               and axis.lines >= 4 * caps.warp_size for axis in (spec.input_axis, spec.output_axis))


def grouped_pitched_axis(spec):
    """Continuous transform rows that can reuse pages across adjacent groups."""
    src, dst = spec.input_axis, spec.output_axis
    if (spec.kind != "leaf_c2c" or spec.io_layout != "contiguous" or not src or not dst
            or not src.inner_lines or src.inner_lines != dst.inner_lines or src.lines != dst.lines
            or src.transposed == dst.transposed):
        return None
    contiguous = dst if src.transposed else src
    if contiguous.row_pitch >= 4 * contiguous.group_pitch and contiguous.lines > contiguous.inner_lines:
        return contiguous
    return None


def _stockham_candidates(caps, spec, base, packed_axis):
    if not caps.is_simt:
        return []
    factors = stockham_factor_orders(caps, spec)
    if not factors:
        return []
    length = spec.prime_axis if spec.kind == "prime_leaf" else spec.length
    if spec.io_layout != "contiguous":
        packs = (4, 8, 16, 2, 1)
    elif _wide_pitched_axis(caps, spec):
        packs = (32, 16, 8, 4, 2, 1)
    elif packed_axis:
        packs = (4, 8, 2, 1)
    else:
        packs = (1, 2, 4)
    io_modes = (base.io_mode,)
    if spec.dtype == "complex64" and caps.supports_packed_u64_io:
        io_modes += ("scalar" if base.io_mode == "packed_u64" else "packed_u64",)
    phases = ("recurrence", "table") if spec.dtype == "complex64" else ("table", "recurrence")
    variants = []
    # Sweep one variable at a time before combining choices.
    choices = [
        (pack, factors[min(i, len(factors) - 1)], phases[0], io_modes[0])
        for i, pack in enumerate(packs)
    ]
    choices.append((packs[0], factors[0], phases[1], io_modes[0]))
    choices.extend((packs[0], order, phases[0], io_modes[0]) for order in factors[1:2])
    choices.extend((packs[0], factors[0], phases[1], io) for io in io_modes[1:])
    choices.extend((packs[0], order, phases[0], io_modes[0]) for order in factors[2:])
    if spec.io_layout != "contiguous" and caps.warp_size > 32 and not caps.supports_tle_smem:
        narrow = [order for order in factors if max(order) <= 4]
        if narrow:
            choices.insert(1, (packs[0], max(narrow), phases[0], io_modes[0]))
    for pack, order, phase, io_mode in choices:
        if pack > spec.batch_hint:
            continue
        work = pack * length // min(order)
        live_tiles = 3 if spec.kind == "prime_leaf" else 2
        register_threads = math.ceil(live_tiles * pack * length * spec.complex_bytes / caps.register_file_bytes_per_thread)
        compute_threads = 2 * caps.warp_size if caps.warp_size > 32 and pack == 1 else 256
        wanted = math.ceil(max(register_threads, min(compute_threads, work)) / caps.warp_size)
        fields = {"inner_pack": pack} if spec.io_layout != "contiguous" else {"batch_pack": pack}
        variants.append(replace(
            base, algorithm="stockham_reg", exchange="register_permute", io_mode=io_mode,
            twiddle_mode=phase, stage_radices=order, block_size=work,
            num_warps=_clamp_warps(caps, wanted), smem_buffers=1, swizzle_smem=False,
            wave_radix=0, reorder_output_in_wave=False, real_pair_exchange="smem",
            reuse_fourstep_table=False, reverse_fourstep_axis="none", **fields,
        ))
    if variants and (spec.input_axis or spec.output_axis) and length >= 16 * caps.warp_size:
        single = next((cfg for cfg in variants if cfg.leaf_pack == 1), None)
        if single is not None:
            desired = max(2, math.ceil(length * spec.complex_bytes /
                                       (caps.warp_size * caps.register_file_bytes_per_thread)))
            narrow = _clamp_warps(caps, next_power_of_two(desired))
            variants[:0] = [
                replace(single, stage_radices=factors[0], block_size=length // min(factors[0]),
                        twiddle_mode="table", num_warps=count)
                for count in dict.fromkeys((narrow, single.num_warps))
            ]
    if variants and not packed_axis and caps.warp_size >= 64 and length >= 16 * caps.warp_size:
        first = variants[0]
        measured_orders = [cfg for cfg in variants
                           if cfg.leaf_pack == 1 and cfg.io_mode == first.io_mode]
        extra = [
            replace(first, twiddle_mode="table_recurrence"),
            replace(first, twiddle_mode="table_recurrence", num_warps=2 * first.num_warps),
            replace(first, twiddle_mode="recurrence", num_warps=2 * first.num_warps),
            *[replace(cfg, twiddle_mode="table_recurrence") for cfg in measured_orders
              if cfg.stage_radices != first.stage_radices][:1],
        ]
        if spec.kind == "leaf_c2c" and spec.batch_hint >= caps.multiprocessor_count // 2:
            extra.append(replace(first, twiddle_mode="table_recurrence", batch_pack=2,
                                 block_size=2 * first.block_size, num_warps=2 * first.num_warps))
        variants = [first, *extra, *variants[1:]]
    return variants


def enumerate_configs(
    caps: HardwareCapabilities,
    spec: TransformSpec,
    *,
    mode: Literal["fallback", "slice1", "slice2", "slice3", "slice4", "auto"] = "auto",
    max_candidates: int = 8,
) -> list[OptimizationConfig]:
    """List legal candidates in a deterministic order for bounded measurement."""
    if not 1 <= max_candidates <= 32:
        raise ValueError("max_candidates must be in [1, 32]")
    # Time the actual analytic launch before testing alternatives.
    base = select_config(caps, spec, mode=mode)
    candidates = [base]
    if mode == "fallback" or max_candidates == 1 or spec.coalesced_fourstep or spec.vector_axis_fft:
        return candidates
    if base.linear_smem and short_static_exchange(caps):
        # Retain the analytic tile above. Register and double-buffered
        # alternatives cannot inherit its single-bank linear exchange.
        base = replace(base, linear_smem=False)
    if spec.tiled_transpose:
        # Cover each traversal and tile before filling in the warp sweep.
        tiles = ((4, 16), (4, 32), (2, 16), (8, 16), (2, 32), (8, 32))
        orders = ("destination", "diagonal", "source")
        preferred = [(warps, tile, order) for warps, tile in tiles[:2] for order in orders]
        preferred += [(warps, 16, "destination") for warps in (2, 8)]
        sweep = [(warps, tile, order) for warps, tile in tiles for order in orders]
        other_io = "scalar" if base.io_mode == "interleaved_pair" else base.io_mode
        scalar_tiles = [(*shape, other_io) for shape in (*preferred, *sweep)]
        pair_tiles = [
            (warps, tile, order, "interleaved_pair")
            for warps, tile, order in ((2, 16, "destination"), (4, 16, "destination"),
                                      (4, 32, "destination"), (4, 16, "source"),
                                      (4, 16, "diagonal"), (2, 32, "destination"), *sweep)
        ] if _interleaved_pair_supported(caps, spec, base) else []
        preferred_io = (*pair_tiles[:5], *scalar_tiles[:len(preferred)], *pair_tiles[5:], *scalar_tiles)
        for warps, tile, order, io_mode in dict.fromkeys(preferred_io):
            cfg = replace(base, tile_size=tile, block_size=tile, num_warps=warps,
                          transpose_order=order, io_mode=io_mode)
            if cfg in candidates:
                continue
            try:
                validate_config(caps, spec, cfg)
            except ValueError:
                continue
            candidates.append(cfg)
            if len(candidates) == max_candidates:
                return candidates
        return candidates
    if spec.kind == "fused_tensor" and caps.is_simt:
        # Try different tilings before sweeping the remaining warp counts.
        families = {}
        for cfg in (*_flat_tensor_configs(caps, spec), *_simt_tensor_configs(caps, spec)):
            families.setdefault((cfg.block_size, cfg.tile_size, cfg.exchange), []).append(cfg)
        families = dict(sorted(families.items(), key=lambda item: abs(item[0][0] - base.block_size)))
        flat = tuple(_flat_tensor_configs(caps, spec))
        whole = tuple(cfg for cfg in _simt_tensor_configs(caps, spec)
                      if cfg.block_size == spec.length and cfg != base)
        single_slab = tuple(cfg for cfg in flat if cfg.tile_size == 1)
        wide_slabs = tuple(cfg for cfg in flat if cfg.tile_size > 1)
        flat_starters = single_slab[:2]
        if any(cfg.io_mode != "scalar" for cfg in flat_starters):
            flat_starters += tuple(cfg for cfg in single_slab[2:] if cfg.io_mode == "scalar")[:1]
        narrow_tile = tuple(cfg for cfg in _simt_tensor_configs(caps, spec)
                            if cfg.tile_size == 1 and cfg.block_size * spec.n0 == spec.length)
        compact_whole = tuple(cfg for cfg in whole if cfg.num_warps <= 4 and cfg.io_mode == "scalar")
        groups = (compact_whole[:1] or whole[:1] if spec.n0 > 1 else (), flat_starters[:2], wide_slabs[:2],
                  narrow_tile[:1] if wide_slabs else (), flat_starters[2:3],
                  *zip_longest(*families.values()))
        for group in groups:
            for cfg in group:
                if cfg is not None and cfg not in candidates:
                    candidates.append(cfg)
                    if len(candidates) == max_candidates:
                        return candidates
        return candidates

    if spec.kind == "fused_tensor":
        return list(_vector_tensor_configs(caps, spec))[:max_candidates]

    warps = sorted(caps.legal_num_warps(),
                   key=lambda count: (abs(count.bit_length() - base.num_warps.bit_length()), count))
    occupancy = [replace(base, num_warps=count) for count in warps if count != base.num_warps]
    if spec.kind in PRIME_AXES:
        packs = (1,) if spec.kind == "bluestein_pointwise_col" else (1, 2, 4, 8)
        variants = (replace(base, batch_pack=pack, num_warps=count)
                    for count in warps for pack in packs)
        for cfg in variants:
            if cfg in candidates:
                continue
            try:
                validate_config(caps, spec, cfg)
            except ValueError:
                continue
            candidates.append(cfg)
            if len(candidates) == max_candidates:
                break
        return candidates

    stages = []
    if caps.preferred_num_stages > 1:
        stages = [replace(base, num_stages=count) for count in (1, caps.preferred_num_stages)]

    engines: list[OptimizationConfig] = []
    scalar_seed = select_config(caps, spec, mode=mode, prefer_paired_io=False)
    if scalar_seed != base:
        engines.append(scalar_seed)
    packing: list[OptimizationConfig] = []
    shared: list[OptimizationConfig] = []
    phases: list[OptimizationConfig] = []
    cooperative: list[OptimizationConfig] = []
    stockham: list[OptimizationConfig] = []
    wave: list[OptimizationConfig] = []
    if spec.kind == "leaf_c2c":
        strided = any(axis and axis.transposed for axis in (spec.input_axis, spec.output_axis))
        packed_axis = base.io_layout != "contiguous" or strided
        grouped_pitch = grouped_pitched_axis(spec)
        wide_pitch = grouped_pitch is not None or _wide_pitched_axis(caps, spec)
        stockham = _stockham_candidates(caps, spec, base, packed_axis)
        packs = (4, 8, 2, 1) if caps.is_simt and packed_axis else (
            max(1, base.leaf_pack // 2), base.leaf_pack * 2, 1, 2, 4, 8
        )
        if base.io_mode == "vector_interleaved":
            packs = (4, 8, 16, 2, 1) if packed_axis else (1, 4, 8, 2)
        elif caps.is_simt and wide_pitch:
            packs = (32, 16, 8, 4, 2, 1)
        for pack in dict.fromkeys(packs):
            if pack > (next_power_of_two(spec.batch_hint) if base.io_mode == "vector_interleaved"
                       else max(1, spec.batch_hint)):
                continue
            fields = ({"batch_pack": pack} if base.io_layout == "contiguous" else {"inner_pack": pack})
            if base.algorithm in ("thread_local", "coop_smem"):
                fields["block_size"] = base.block_size // base.leaf_pack * pack
            if base.algorithm == "wave_dif":
                lanes = spec.length // (base.wave_radix or (spec.length // caps.warp_size))
                if caps.is_simt:
                    fields["block_size"] = lanes * pack
                fields["num_warps"] = _clamp_warps(caps, math.ceil(lanes * pack / caps.warp_size))
            packing.append(replace(base, **fields))

        common = replace(base, smem_buffers=1, swizzle_smem=False, wave_radix=0, stage_radices=(),
                         reorder_output_in_wave=False, real_pair_exchange="smem")
        if base.algorithm in VECTOR_LEAVES:
            phases.append(replace(base, twiddle_mode="table_recurrence"))
        if base.algorithm == "dif_register" and base.io_mode == "vector_interleaved":
            phases.extend(replace(base, algorithm="vector_radix4", twiddle_mode="table", batch_pack=pack)
                          for pack in dict.fromkeys((base.batch_pack, *packs)) if pack <= spec.batch_hint)
        if base.algorithm == "dif_register" and base.io_mode == "vector_interleaved":
            engines.append(replace(base, io_mode="scalar"))
        register_mode = "table" if spec.dtype == "complex128" else "compute"
        power2 = is_power_of_two(spec.length)
        algorithms = VECTOR_LEAVES if base.algorithm in VECTOR_LEAVES else (
            "dit_register", "dif_register", "ct2d_register"
        )
        for algorithm in algorithms:
            if algorithm == base.algorithm:
                continue
            engines.append(replace(
                common, algorithm=algorithm, exchange="register_permute",
                block_size=next_power_of_two(spec.length),
                twiddle_mode=("table" if algorithm in VECTOR_LEAVES else
                              register_mode if power2 or algorithm == "ct2d_register" else "compute"),
            ))
        if power2 and caps.supports_wave_gather:
            for radix in WAVE_LOCAL_RADICES:
                lanes = spec.length // radix
                if wide_pitch and spec.input_axis and spec.output_axis and caps.warp_size // 4 <= lanes < caps.warp_size:
                    # Put consecutive transforms into subwaves to coalesce the
                    # transposed edge without a shared-memory exchange.
                    wave_tiles = tuple((count * caps.warp_size // lanes, count)
                                       for count in (8, 4, 2) if count * caps.warp_size // lanes <= 32)
                elif lanes != caps.warp_size:
                    continue
                elif wide_pitch:
                    wave_tiles = ((32, 8), (16, 4), (16, 8), (8, 4), (8, 8), (4, 4), (2, 2), (1, 1))
                elif packed_axis:
                    wave_tiles = ((8, 8), (4, 4), (2, 2), (1, 1))
                else:
                    wave_tiles = ((base.leaf_pack, base.leaf_pack),)
                for pack, count in wave_tiles:
                    if (pack > spec.batch_hint or count not in caps.legal_num_warps() or
                            (1 if wide_pitch else 2) * spec.length * pack * spec.complex_bytes >
                            count * caps.warp_size * caps.register_file_bytes_per_thread):
                        continue
                    fields = {"batch_pack": pack} if base.io_layout == "contiguous" else {"inner_pack": pack}
                    cfg = replace(
                        common, algorithm="wave_dif", exchange="wave_gather",
                        twiddle_mode=register_mode, block_size=lanes * pack, wave_radix=radix,
                        reorder_output_in_wave=True, num_warps=count, **fields,
                    )
                    if packed_axis and caps.warp_size > 32:
                        phase = "fast_trig" if pack >= 8 and spec.dtype == "complex64" and caps.supports_fast_trig else "table"
                        wave.append(replace(cfg, twiddle_mode=phase))
                        if phase == "fast_trig":
                            wave.append(replace(cfg, twiddle_mode="table"))
                    else:
                        (cooperative if packed_axis else engines).append(cfg)
        if caps.is_simt and caps.supports_tle_smem:
            factors = cooperative_radices(
                spec.length, cooperative_radix_limit(caps, spec),
                fused=base.io_layout != "contiguous" or base.real_boundary != "none",
            )
            if factors:
                # Keep one transform per CTA on the contiguous grid. On
                # strided axes, bring neighboring lines into the same CTA.
                shared_packs = packs if packed_axis else (1, base.leaf_pack)
                swizzle = caps.supports_smem_swizzle and (
                    power2 or (base.io_layout in FOURSTEP_ROW_LAYOUTS and len(factors) == 2)
                )
                variants = []
                for pack in dict.fromkeys(shared_packs):
                    if pack > spec.batch_hint:
                        continue
                    fields = {"batch_pack": pack} if base.io_layout == "contiguous" else {"inner_pack": pack}
                    work = pack * next_power_of_two(spec.length // min(factors))
                    min_warps = min(8 if wide_pitch else 4, max(1, pack // 2))
                    wanted = min(max(256, min_warps * caps.warp_size),
                                 max(min_warps * caps.warp_size, work))
                    target = _clamp_warps(caps, math.ceil(wanted / caps.warp_size))
                    variant = replace(
                        common, algorithm="coop_smem", exchange="tle_smem", twiddle_mode="table_recurrence",
                        block_size=work, num_warps=target, swizzle_smem=swizzle, **fields,
                    )
                    # The analytic leaf may use paired IO with explicit
                    # stages. Keep the implicit-stage candidate legal too.
                    if (variant.io_mode == "interleaved_pair"
                            and not _interleaved_pair_supported(caps, spec, variant)):
                        variant = replace(variant, io_mode="scalar")
                    variants.append(variant)
                cooperative = [
                    *variants[:2], *cooperative, *variants[2:],
                    *(replace(cfg, twiddle_mode="table", num_warps=_clamp_warps(caps, cfg.num_warps // 2))
                      for cfg in variants),
                ]
        if base.io_layout in ("fourstep_row", "fourstep_col") and cooperative and caps.is_simt:
            # A lower-radix codelet trades an extra exchange for more lanes
            # per stage. Pair it with CTA tilings absent from the base search.
            order = cooperative_radices(spec.length, 8)
            cooperative[:0] = [
                replace(cfg, stage_radices=order, block_size=cfg.inner_pack * spec.length // min(order),
                        num_warps=4, smem_buffers=buffers, swizzle_smem=False)
                for cfg in cooperative[:2] if cfg.algorithm == "coop_smem" and power2
                for buffers in (2 if cfg.inner_pack > 4 else 1,)
            ]
        if base.algorithm == "coop_smem":
            shared = [replace(base, smem_buffers=buffers, swizzle_smem=swizzle)
                      for buffers, swizzle in ((3 - base.smem_buffers, base.swizzle_smem),
                                               (base.smem_buffers, not base.swizzle_smem),
                                               (3 - base.smem_buffers, not base.swizzle_smem))]
        if base.pfa_active(spec, caps):
            phases.append(replace(base, use_pfa=False))
        elif replace(base, use_pfa=True).pfa_active(spec, caps):
            phases.append(replace(base, use_pfa=True))
        if base.io_layout in FOURSTEP_ROW_LAYOUTS:
            phases.extend(replace(base, fourstep_twiddle=phase, reuse_fourstep_table=False)
                          for phase in ("table", "compute", "recurrence")
                          if phase != base.fourstep_twiddle)
        if (caps.warp_size >= 64 and strided and not wide_pitch and spec.dtype == "complex128"
                and is_power_of_two(spec.length) and spec.length <= 2 * caps.warp_size
                and spec.real_boundary == "none"):
            stockham[:0] = [
                replace(common, algorithm="dit_register", exchange="register_permute",
                        twiddle_mode="table", block_size=spec.length, batch_pack=pack, num_warps=warps)
                for pack, warps in ((2, 1), (4, 2), (4, 1))
                if spec.batch_hint >= pack and 2 * pack * spec.length * spec.complex_bytes
                   <= warps * caps.warp_size * caps.register_file_bytes_per_thread
            ]
    elif spec.kind in PRIME_KERNELS and spec.kind not in PRIME_AXES:
        if spec.kind == "prime_leaf":
            stockham = _stockham_candidates(caps, spec, replace(base, prime_digit_order=False), False)
            if base.algorithm == "dif_register":
                smaller = [replace(base, num_warps=count) for count in warps if count < base.num_warps]
                natural = [replace(cfg, prime_natural_order=True) for cfg in (*smaller, base)]
                stockham[:0] = [*natural, *smaller]
        if spec.kind == "prime_direct" and vector_io_supported(caps, spec):
            engines.extend(
                replace(base, algorithm="prefetched_direct", exchange="register_permute",
                        io_mode="vector_interleaved", twiddle_mode="table", batch_pack=pack)
                for pack in (8, 4, 2, 1) if pack == 1 or pack <= next_power_of_two(spec.batch_hint)
            )
        if spec.kind == "prime_direct" and caps.is_simt:
            if _prime_direct_needs_gather_free(caps) and spec.dtype == "complex64":
                engines.append(replace(base, algorithm="direct", twiddle_mode="compute"))
            engines.extend(
                replace(base, algorithm="dense_direct", exchange="register_permute",
                        twiddle_mode="table", batch_pack=1, io_mode=io_mode, num_warps=count)
                for count in (4, 2, 1)
                for io_mode in dict.fromkeys((base.io_mode, "scalar"))
            )
        if spec.kind == "prime_leaf" and base.algorithm == "coop_smem":
            # Keep the search in the resident cooperative engine. A register
            # convolution can spill heavily even when its tile is legal.
            # The mirrored pair aliases one buffer by construction. Keep
            # the ordinary engine available for double buffering.
            ordinary = replace(base, stage_radices=(), twiddle_mode="table", packed_register_exchange=False)
            shared = [replace(ordinary, smem_buffers=3 - base.smem_buffers)]
            if base.stage_radices:
                cooperative.extend(_table_prime_tiles(caps, spec))
                shared.append(ordinary)
            if caps.supports_smem_swizzle:
                shared.extend(replace(cfg, swizzle_smem=not base.swizzle_smem)
                              for cfg in (ordinary, shared[0]))
            shared.extend(replace(shared[0], num_warps=count) for count in warps
                          if count != base.num_warps)
        elif spec.kind == "prime_leaf" and caps.is_simt and caps.supports_tle_smem:
            cooperative = [
                replace(base, algorithm="coop_smem", exchange="tle_smem",
                        num_warps=count, smem_buffers=buffers)
                for buffers in (1, 2) for count in warps
            ]
        elif base.algorithm == "coop_smem":
            shared = [replace(base, smem_buffers=3 - base.smem_buffers, num_warps=count)
                      for count in (base.num_warps, *warps)]
        if spec.kind != "prime_rader":
            packing = [replace(base, batch_pack=pack) for pack in (1, 2, 4)
                       if pack <= spec.batch_hint]
    else:
        return candidates

    # Interleave families so the default limit covers more than occupancy alone.

    seen = set(candidates)
    # Reserve early slots for distinct shared-memory tilings on packed axes
    # and for both phase forms on a contiguous cooperative leaf.
    reserved = 4 if spec.kind == "leaf_c2c" and packed_axis else 2
    early = []
    wave.sort(key=lambda cfg: (
        cfg.leaf_pack < (8 if spec.output_axis and spec.output_axis.transposed else 4),
        cfg.twiddle_mode == "table" and spec.dtype == "complex64" and caps.supports_fast_trig,
    ))
    if spec.kind == "leaf_c2c" and grouped_pitch is not None:
        wave.sort(key=lambda cfg: spec.length // cfg.wave_radix == caps.warp_size)
    elif spec.kind == "leaf_c2c" and wide_pitch:
        # Keep a high-pack subwave and a full-wave tile before sweeping
        # either width. Each also represents a different memory traversal.
        first_subwave = next((cfg for cfg in wave if spec.length // cfg.wave_radix < caps.warp_size), None)
        if first_subwave is not None:
            wave.remove(first_subwave)
            wave.insert(0, first_subwave)
    if stockham:
        if spec.kind == "leaf_c2c" and packed_axis:
            transposed_output = spec.output_axis is not None and spec.output_axis.transposed
            early = [cfg for group in zip_longest(
                wave[:3] if transposed_output else stockham[:4],
                stockham[:4] if transposed_output else wave[:3],
                cooperative[:3],
            ) for cfg in group if cfg is not None]
        elif spec.kind == "prime_leaf" and caps.warp_size < 64:
            early = stockham[:1]
        elif spec.batch_hint <= 1:
            early = stockham[:3]
        elif caps.warp_size >= 64 and spec.length >= 16 * caps.warp_size:
            first = stockham[0]
            preferred = [cfg for cfg in stockham if cfg.twiddle_mode == "table_recurrence"]
            alternate = [cfg for cfg in preferred if cfg.stage_radices != first.stage_radices]
            table = [cfg for cfg in stockham if cfg.twiddle_mode == "table"]
            scalar = [cfg for cfg in table if cfg.io_mode != first.io_mode]
            wider = preferred[1:2]
            table_warps = wider[0].num_warps if wider else first.num_warps
            table_tile = [replace(cfg, num_warps=table_warps) for cfg in table[:1]]
            early = [*wider, *cooperative[:1], first, *table_tile,
                     *alternate[:1], *scalar[:1], *preferred[:1], *cooperative[1:2]]
        else:
            # Keep both factor orders and distinct phase/IO forms on the grid.
            early = [stockham[0], *[cfg for cfg in stockham if cfg.leaf_pack == 1][1:4]]
    # A large FP64 leaf can spend more on register permutations than on
    # exchanging through swizzled shared memory. Try that tiling before the
    # alternate Stockham forms so it is measured early in a bounded search.
    if spec.kind == "leaf_c2c" and spec.real_boundary == "packed_r2c":
        packed_stockham = next((cfg for cfg in stockham if cfg.leaf_pack == base.leaf_pack), None)
        if packed_stockham is not None and packed_stockham not in early:
            early.insert(0, packed_stockham)
    wide_fp64 = [
        cfg for cfg in cooperative
        if spec.dtype == "complex128" and not packed_axis and cfg.swizzle_smem
        and cfg.twiddle_mode == "table_recurrence" and cfg.num_warps >= 8
    ][:1]
    pairs = []
    short_pitched = []
    if (spec.kind == "leaf_c2c" and spec.io_layout == "contiguous" and spec.real_boundary == "none"
            and spec.input_axis and not spec.input_axis.transposed
            and spec.output_axis and spec.output_axis.transposed
            and caps.supports_wave_gather and 4 * spec.length <= caps.warp_size
            and (split := spec.ct2d_split()) is not None):
        # Keep register tiles and a table-driven shared-memory tile in the
        # bounded search when a transform occupies only a fraction of a wave.
        bytes_per_line = 2 * spec.length * spec.complex_bytes
        wave_lines = max(1, caps.warp_size * caps.register_file_bytes_per_thread // bytes_per_line)
        pack = min(1 << (wave_lines.bit_length() - 1), spec.batch_hint)
        pack = 1 << (pack.bit_length() - 1)
        ct = replace(common, algorithm="ct2d_register", exchange="register_permute",
                     block_size=spec.length, twiddle_mode=register_mode)
        sparse_pack = max(1, caps.warp_size // max(map(next_power_of_two, split)) // 2)
        short_pitched = [replace(ct, batch_pack=p, num_warps=1)
                         for p in dict.fromkeys((pack, sparse_pack, max(1, pack // 2)))]
        if base.algorithm == "dif_register":
            short_pitched += [replace(base, batch_pack=p, num_warps=1) for p in (2, 8)]
        else:
            short_pitched += [replace(cfg, twiddle_mode="table", num_warps=1)
                              for cfg in cooperative if cfg.leaf_pack in (1, 4)]
    if (spec.kind == "leaf_c2c" and spec.dtype == "complex128"
            and (spec.input_axis or spec.output_axis)):
        def first_pair(family):
            for cfg in family:
                if not _interleaved_pair_supported(caps, spec, cfg):
                    continue
                candidate = replace(cfg, io_mode="interleaved_pair")
                try:
                    validate_config(caps, spec, candidate)
                except ValueError:
                    continue
                return candidate
            return None

        if spec.real_boundary != "none":
            pairs = [first_pair([base, *packing]), first_pair(cooperative), first_pair(stockham),
                     first_pair(engines)]
        elif not packed_axis:
            pairs = [first_pair([base]), first_pair(stockham), first_pair(cooperative)]
        elif wide_pitch:
            pairs = [first_pair(wave[:1]), first_pair(wave[1:]), first_pair(stockham),
                     first_pair(cooperative), first_pair([base, *packing, *engines])]
        elif spec.length <= 2 * caps.warp_size and spec.real_boundary == "none":
            # Keep both IO forms of the lower-warp Stockham tile as well as
            # the small register and wave candidates.
            register = [cfg for cfg in stockham if cfg.algorithm == "dit_register"]
            stock = [cfg for cfg in stockham if cfg.algorithm == "stockham_reg"]
            pairs = [*stock[:1], first_pair(stock), *register[:2], first_pair(wave)]
        else:
            pairs = [first_pair(stockham), first_pair(cooperative), first_pair([base, *packing, *engines])]
    dense_inverse = []
    if (spec.kind == "leaf_c2c" and base.algorithm == "ct2d_register" and caps.is_simt
            and spec.real_boundary == "packed_c2r" and spec.io_layout == "contiguous"
            and spec.input_axis and spec.output_axis and not packed_axis
            and (inverse_split := spec.ct2d_split()) is not None):
        # The contiguous real stores can run several transforms per wave.
        # Try wider register tiles before spending the bounded search on
        # one-line Stockham variants designed for sparse launches.
        lanes = max(map(next_power_of_two, inverse_split))
        dense_inverse = [
            replace(base, batch_pack=pack, num_warps=_clamp_warps(caps, math.ceil(pack * lanes / caps.warp_size)))
            for pack in (2 * base.leaf_pack, 4 * base.leaf_pack) if pack <= spec.batch_hint
        ]
    groups = (short_pitched, wide_fp64, pairs, dense_inverse, early, cooperative[:reserved], *zip_longest(
        engines, occupancy, packing, shared, phases, stages, stockham, wave, cooperative[reserved:],
    )) if early or caps.is_simt else (cooperative[:reserved], *zip_longest(
        occupancy, packing, engines, shared, phases, stages, cooperative[reserved:],
    ))
    for group in groups:
        for cfg in group:
            if cfg is None or cfg in seen or not _fourstep_register_tile_fits(caps, spec, cfg):
                continue
            try:
                validate_config(caps, spec, cfg)
            except ValueError:
                continue
            seen.add(cfg)
            candidates.append(cfg)
            if len(candidates) == max_candidates:
                return candidates
    return candidates


def plan_axis_candidates(
    caps: HardwareCapabilities, spec: TransformSpec, mode: str, *, max_candidates: int = 16,
) -> list[OptimizationConfig]:
    """Legal alternatives for replay in the owning plan, including its fixed endpoints."""
    base = select_config(caps, spec, mode=mode)
    if spec.kind == "prime_rader" and base.packed_smem and max_candidates > 1:
        # Keep the natural-order two-sweep implementation available to
        # whole-plan measurement. Its table layout and grid are identical.
        ordinary = replace(base, packed_smem=False)
        validate_config(caps, spec, ordinary)
        return [base, ordinary]
    if (spec.kind in PRIME_AXES and mode != "fallback" and prefers_axis_exchange(caps, spec)
            and (base.prime_digit_order or natural_bluestein_row(spec, base))):
        tiles = [base]
        single = spec.kind == "bluestein_pointwise_col" and spec.batch_hint == 1 and base.prime_digit_order
        if (natural_bluestein_row(spec, base) or single) and max_candidates > 1:
            # Keep the cooperative/DIF schedule available with the same ABI.
            ordinary = _select_prime_config(caps, spec)
            validate_config(caps, spec, ordinary)
            tiles.append(ordinary)
        elif base.packed_register_exchange and max_candidates > 1:
            tiles.append(replace(base, packed_register_exchange=False))
        # The consumer reads a full contiguous column. The producer
        # interleaves adjacent rows instead. Vary each edge independently.
        packs = (base.batch_pack, base.batch_pack // 2, 1)
        for pack in dict.fromkeys(packs):
            if pack < 1:
                continue
            for warps in (base.num_warps, 2 * base.num_warps, max(1, base.num_warps // 2)):
                if warps not in caps.legal_num_warps():
                    continue
                for digits in (base.stage_radices, base.stage_radices[::-1]):
                    if len(tiles) >= max_candidates:
                        return tiles
                    cfg = replace(base, stage_radices=digits, num_warps=warps, batch_pack=pack,
                                  block_size=pack * spec.prime_axis // min(digits))
                    if cfg not in tiles:
                        try:
                            validate_config(caps, spec, cfg)
                        except ValueError:
                            continue
                        tiles.append(cfg)
        return tiles
    if spec.kind == "prime_leaf" and mode != "fallback":
        tiles = [base]
        for cfg in _table_prime_tiles(caps, spec):
            if cfg not in tiles and len(tiles) < max_candidates:
                validate_config(caps, spec, cfg)
                tiles.append(cfg)
        return tiles
    if (mode == "fallback" or not supports_axis_exchange(caps, spec) or spec.dtype != "complex64"
            or spec.kind != "leaf_c2c" or spec.coalesced_fourstep or spec.vector_axis_fft
            or base.algorithm not in ("coop_smem", "stockham_reg", "wave_dif", "dif_register")):
        return [base]

    def proposals():
        if (spec.io_layout == "fourstep_row" and is_power_of_two(spec.length)
                and spec.batch_hint > spec.n2 and base.stage_radices and base.algorithm == "coop_smem"):
            # Measure the ordinary lane bank before varying phase generation.
            first = next(_table_fourstep_tiles(caps, spec, base), None)
            ordinary = next(_table_fourstep_tiles(caps, spec, base, balance_rows=False), None)
            if first and ordinary and first != ordinary and _linear_exchange(caps, spec, first) == base:
                yield _linear_exchange(caps, spec, ordinary)
        if (spec.fused_packed_inverse_row and base.reverse_fourstep_axis == "row"
                and base.fourstep_twiddle == "recurrence" and base.inner_pack >= 2):
            ordinary = replace(base, fourstep_twiddle="table", reverse_fourstep_axis="none",
                               inner_pack=base.inner_pack // 2, num_warps=base.num_warps // 2,
                               block_size=base.block_size // 2)
            if _mixed_phase_banks(caps, spec, ordinary) == base:
                yield ordinary
        if base.io_layout in ("fourstep_row", "fourstep_col") and not base.stage_radices:
            mixed = _balance_mixed_banks(caps, spec, base, include_dense=True)
            if mixed != base:
                yield mixed
        if (base.io_layout in ("fourstep_row", "fourstep_col") and base.algorithm == "coop_smem"
                and caps.warp_size > 32 and len(base.stage_radices) == 3
                and not is_power_of_two(spec.length) and max(base.stage_radices) > 8
                and ((base.use_pfa and not spec.packed_fourstep_axis)
                     or (spec.packed_fourstep_axis and spec.direction == "inverse"
                         and base.io_layout == "fourstep_col"))):
            # Compare the pre-rebalancing layout with the same endpoints.
            try:
                original = select_config(caps, spec, mode=mode, overrides={"stage_radices": ()})
            except ValueError:
                pass
            else:
                balanced = _balance_mixed_banks(caps, spec, original)
                if _mixed_phase_banks(caps, spec, balanced) == base:
                    yield original
                    if balanced != base:
                        yield balanced
        if base.packed_register_exchange:
            yield replace(base, packed_register_exchange=False)
            if spec.volume_strips and spec.input_axis and not spec.input_axis.transposed:
                wave = _select_optimized(caps, spec)
                if wave.algorithm == "wave_dif":
                    yield wave
                    yield replace(wave, reorder_output_in_wave=not wave.reorder_output_in_wave)
        if base.linear_smem and spec.io_layout == "contiguous":
            # The wider terminal digit can remove the old striped write.
            # Keep that measured alternative with its original tile shape.
            original = next(_table_exchange_tiles(caps, spec), None)
            if original and _can_tile_plane_access(caps, spec, original):
                yield original
                if original.stage_radices[-1] < max(original.stage_radices):
                    yield replace(original, stripe_output=True)
        if _can_tile_plane_access(caps, spec, base) or _can_pack_mixed_columns(caps, spec, base):
            yield replace(base, packed_smem=not base.packed_smem)
            if spec.output_axis.transposed and base.stage_radices[-1] < max(base.stage_radices):
                yield replace(base, stripe_output=not base.stripe_output)
        if (base.io_layout == "fourstep_row" and not spec.packed_fourstep_axis
                and base.stage_radices and not is_power_of_two(spec.length)
                and max(base.stage_radices) > 8 and is_power_of_two(base.stage_radices[-1])):
            # Measure the former short chain before spending a small
            # candidate budget on other phase-generation strategies.
            short = next((tile for tile in _table_fourstep_tiles(caps, spec, base)
                          if tile.stage_radices and max(tile.stage_radices) <= 8), None)
            if short:
                yield short
        if base.io_layout == "fourstep_row" and base.algorithm in ("coop_smem", "stockham_reg"):
            # Vary the cross-axis phase independently of stage roots.
            phases = ("fast_trig",) if caps.supports_fast_trig else ()
            for phase in (*phases, "recurrence", "table", "compute"):
                if phase != base.fourstep_twiddle:
                    yield replace(base, fourstep_twiddle=phase, reuse_fourstep_table=False)
            if base.twiddle_mode in ("table", "table_recurrence"):
                stage = "table" if base.twiddle_mode == "table_recurrence" else "table_recurrence"
                yield replace(base, twiddle_mode=stage)
        if _can_linear_exchange(caps, spec, base):
            yield replace(base, linear_smem=not base.linear_smem)
        # Spend the first few trials on distinct sources of resource pressure.
        tiles = [*_table_sparse_tiles(caps, spec, base), *_table_real_tiles(caps, spec),
                 *_table_inverse_rows(caps, spec), *_table_volume_tiles(caps, spec), *_table_mixed_tiles(caps, spec),
                 *_table_exchange_tiles(caps, spec), *_table_fourstep_tiles(caps, spec, base),
                 *_table_bank_tiles(caps, spec)]
        if base.algorithm == "stockham_reg" and spec.output_axis and not spec.output_axis.transposed:
            tile = next((t for t in tiles if _can_tile_plane_access(caps, spec, t)), None)
            if tile:
                yield replace(tile, packed_smem=True)
        for key in ("stage_radices", "leaf_pack", "algorithm", "twiddle_mode"):
            other = next((tile for tile in tiles if getattr(tile, key) != getattr(base, key)), None)
            if other:
                yield other
        if base.algorithm in ("coop_smem", "stockham_reg"):
            for waves in (base.num_warps * 2, base.num_warps // 2):
                if 0 < waves <= caps.max_warps_per_block:
                    yield replace(base, num_warps=waves)
            if base.algorithm == "coop_smem" and is_power_of_two(spec.length):
                yield replace(base, swizzle_smem=not base.swizzle_smem)
        if base.algorithm == "wave_dif" and spec.real_boundary == "none" and spec.io_layout == "contiguous":
            yield replace(base, reorder_output_in_wave=not base.reorder_output_in_wave)
        yield from tiles
        if not tiles and not spec.resident_stockham_pack:
            yield from enumerate_configs(caps, spec, mode=mode, max_candidates=8)

    candidates = [base]
    for cfg in proposals():
        if len(candidates) >= max_candidates:
            break
        if cfg in candidates or not _fourstep_register_tile_fits(caps, spec, cfg):
            continue
        try:
            validate_config(caps, spec, cfg)
        except ValueError:
            continue
        candidates.append(cfg)
    return candidates
