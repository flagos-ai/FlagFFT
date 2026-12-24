#!/usr/bin/env python3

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

"""Unified 30-operator acceptance runner: FlagFFT/platform FFT vs NumPy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import platform
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
FORMAT_VERSION = 4
ENV_INFO: dict[str, Any] = {}
WORKER_PROCESSES: list[multiprocessing.Process] = []
INTERRUPTED = False
GROUPS = (
    "1d_ct_single",
    "1d_ct_batch",
    "1d_fourstep_single",
    "1d_fourstep_batch",
    "1d_prime_single",
    "1d_prime_batch",
    "2d",
    "3d",
    "2d_batch",
    "3d_batch",
)
OP_APIS = ("c2c", "c2r", "r2c")
FLAGGEMS_DTYPES = ("torch.float32", "torch.float64")
API_BY_PRECISION = {
    "c2c": {"torch.float32": "c2c", "torch.float64": "z2z"},
    "c2r": {"torch.float32": "c2r", "torch.float64": "z2d"},
    "r2c": {"torch.float32": "r2c", "torch.float64": "d2z"},
}
# These backends are known to have no native FP64 implementation.  Their
# FP64 cases are omitted before aggregation so they do not enter any totals.
UNSUPPORTED_FP64_BACKENDS: dict[str, str] = {
    "ix": "Current IX acceptance policy disables native FP64.",
    "npu": "Ascend 910B does not support native FP64.",
}
DIRECTIONS = {
    "c2c": ("forward", "inverse"),
    "c2r": ("inverse",),
    "r2c": ("forward",),
    "z2z": ("forward", "inverse"),
    "z2d": ("inverse",),
    "d2z": ("forward",),
}
RED = GREEN = YELLOW = NC = ""


def init_colors(mode: str) -> None:
    global RED, GREEN, YELLOW, NC
    if mode == "always" or (mode == "auto" and sys.stderr.isatty()):
        RED, GREEN, YELLOW, NC = "\033[31m", "\033[32m", "\033[33m", "\033[0m"
    else:
        RED = GREEN = YELLOW = NC = ""


def pinfo(msg: str) -> None:
    print(f"{GREEN}[INFO]{NC} {msg}", flush=True)


def pwarn(msg: str) -> None:
    print(f"{YELLOW}[WARN]{NC} {msg}", file=sys.stderr, flush=True)


def perror(msg: str) -> None:
    print(f"{RED}[ERROR]{NC} {msg}", file=sys.stderr, flush=True)


MASK64 = (1 << 64) - 1
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
SPLITMIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
SPLITMIX_MULTIPLIER_2 = 0x94D049BB133111EB
SEED_TAG = 0x4654464654455354

TYPE_CODES = {
    "r2c": 0x2A,
    "c2r": 0x2C,
    "c2c": 0x29,
    "d2z": 0x6A,
    "z2d": 0x6C,
    "z2z": 0x69,
}

ACCURACY_CONSTANTS = {
    "complex": (1.2419386546059821, 1.9343969087678796),
    "real_forward": (1.234681000407627, 1.8260558195934091),
    "real_inverse": (0.97722970418819066, 1.372182697342486),
}

DEFAULT_SCALES = (2.0**-20, 1.0, 2.0**20)

# Accuracy runs can contain hundreds of millions of values.  Keep the NumPy
# oracle and the error reduction bounded even when a single batch is very
# large; the native capture processes already have their own peak memory.
REFERENCE_BATCH_CHUNK = 4
ERROR_STATS_CHUNK_ELEMENTS = 1 << 18
INPUT_GENERATION_CHUNK_ELEMENTS = 1 << 20

# The native capture writes the chosen plan to stderr between these delimiters
# when its output goes to stdout.  The runner lifts the text into the JSON and
# it also reaches the per-operator log, where it stays human-readable.
PLAN_BEGIN = "===== FLAGFFT PLAN BEGIN ====="
PLAN_END = "===== FLAGFFT PLAN END ====="

ACCURACY_LOG = "accuracy.log"
PERF_LOG = "perf.log"

# Column order the acceptance platform's performance table expects.  It is
# keyed by dtype; see flaggems_performance_rows for how FFT cases map onto it.
FLAGFFT_PERFORMANCE_COLUMNS = (
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "int16",
    "int32",
    "bool",
    "cfloat",
)


def product(shape: Iterable[int]) -> int:
    value = 1
    for dimension in shape:
        value *= int(dimension)
    return value


def api_class(api: str) -> str:
    if api in ("c2c", "z2z"):
        return "complex"
    if api in ("r2c", "d2z"):
        return "real_forward"
    if api in ("c2r", "z2d"):
        return "real_inverse"
    raise ValueError(f"unknown API: {api}")


def is_double(api: str) -> bool:
    return api in ("z2z", "d2z", "z2d")


def is_complex(api: str) -> bool:
    return api in ("c2c", "z2z")


def is_real_forward(api: str) -> bool:
    return api in ("r2c", "d2z")


def is_real_inverse(api: str) -> bool:
    return api in ("c2r", "z2d")


def real_dtype(api: str) -> np.dtype:
    return np.dtype(np.float64 if is_double(api) else np.float32)


def complex_dtype(api: str) -> np.dtype:
    return np.dtype(np.complex128 if is_double(api) else np.complex64)


def half_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    return (*shape[:-1], shape[-1] // 2 + 1)


def input_shape(api: str, shape: tuple[int, ...], batch: int) -> tuple[int, ...]:
    if is_real_inverse(api):
        return (batch, *half_shape(shape))
    return (batch, *shape)


def output_shape(api: str, shape: tuple[int, ...], batch: int) -> tuple[int, ...]:
    if is_real_forward(api):
        return (batch, *half_shape(shape))
    if is_real_inverse(api):
        return (batch, *shape)
    return (batch, *shape)


def numpy_reference_dtype(api: str) -> np.dtype:
    return np.dtype(
        np.complex128 if is_complex(api) or is_real_forward(api) else np.float64
    )


def splitmix_signed_unit(count: int, seed: int) -> np.ndarray:
    """Match ctest/flagfft_test.h's StableRng::signed_unit sequence."""

    if count == 0:
        return np.empty(0, dtype=np.float64)
    indices = np.arange(count, dtype=np.uint64)
    state = np.uint64(seed & MASK64) + indices * np.uint64(SPLITMIX_INCREMENT)
    value = state
    value = (value ^ (value >> np.uint64(30))) * np.uint64(SPLITMIX_MULTIPLIER_1)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(SPLITMIX_MULTIPLIER_2)
    value = value ^ (value >> np.uint64(31))
    bits = (value >> np.uint64(11)).astype(np.float64)
    return bits * (2.0 / 9007199254740992.0) - 1.0


def fill_splitmix_signed_unit(output: np.ndarray, seed: int, offset: int = 0) -> None:
    """Fill native-dtype output without materializing the full float64 stream.

    `offset` is the position of `output`'s first element in the whole stream, so
    a caller can fill an interior range and still get the values the
    uninterrupted stream would have placed there.
    """
    flat = np.asarray(output).reshape(-1)
    for start in range(0, flat.size, INPUT_GENERATION_CHUNK_ELEMENTS):
        stop = min(flat.size, start + INPUT_GENERATION_CHUNK_ELEMENTS)
        chunk_seed = (int(seed) + (int(offset) + start) * SPLITMIX_INCREMENT) & MASK64
        generated = splitmix_signed_unit(stop - start, chunk_seed)
        flat[start:stop] = generated.astype(flat.dtype, copy=False)


def accuracy_seed(
    api: str, transform_elements: int, batch: int, variant: int = 0
) -> int:
    return (
        SEED_TAG
        ^ ((TYPE_CODES[api] << 48) & MASK64)
        ^ ((int(transform_elements) << 16) & MASK64)
        ^ int(batch)
        ^ ((int(variant) * SPLITMIX_INCREMENT) & MASK64)
    ) & MASK64


def as_complex_from_interleaved(
    values: np.ndarray, api: str, shape: tuple[int, ...]
) -> np.ndarray:
    dtype = complex_dtype(api)
    scalar = values.astype(real_dtype(api), copy=False)
    return scalar.view(dtype).reshape(shape)


def make_input_batches(
    api: str,
    shape: tuple[int, ...],
    batch: int,
    scale: float,
    batch_start: int,
    batch_count: int,
) -> np.ndarray:
    """Generate `batch_count` consecutive batches of the deterministic input.

    The SplitMix64 stream is addressable and the Hermitian fix-up only ever
    touches planes inside a single batch, so a group is bit-identical to the
    matching slice of make_input(...).  The runner relies on that to regenerate
    the input group by group instead of parking a multi-gigabyte copy on disk.
    """
    seed = accuracy_seed(api, product(shape), batch)
    target_shape = input_shape(api, shape, batch)
    per_batch = product(target_shape[1:])
    group_shape = (batch_count, *target_shape[1:])
    count = batch_count * per_batch
    offset = batch_start * per_batch
    if is_complex(api) or is_real_inverse(api):
        # A complex element is two consecutive scalars in the stream.
        scalar = np.empty(count * 2, dtype=real_dtype(api))
        fill_splitmix_signed_unit(scalar, seed, offset * 2)
        result = scalar.view(complex_dtype(api)).reshape(group_shape)
        if is_real_inverse(api):
            # DC/Nyquist planes must be Hermitian across every preceding FFT
            # axis. Merely zeroing their imaginary parts is only valid in 1D.
            boundaries = [0] + ([shape[-1] // 2] if shape[-1] % 2 == 0 else [])
            for boundary in boundaries:
                plane = result[..., boundary]
                mirrored = plane
                for axis, length in enumerate(shape[:-1], 1):
                    mirrored = np.take(
                        mirrored, (-np.arange(length)) % length, axis=axis
                    )
                result[..., boundary] = (plane + mirrored.conj()) * 0.5
    else:
        result = np.empty(count, dtype=real_dtype(api)).reshape(group_shape)
        fill_splitmix_signed_unit(result, seed, offset)
    scale_value = np.asarray(scale, dtype=real_dtype(api)).item()
    result *= scale_value
    return np.ascontiguousarray(result)


def make_input(
    api: str, shape: tuple[int, ...], batch: int, scale: float
) -> tuple[np.ndarray, int]:
    """Generate deterministic native-dtype input, including valid real half spectra."""
    seed = accuracy_seed(api, product(shape), batch)
    return make_input_batches(api, shape, batch, scale, 0, batch), seed


def numpy_reference_batch(
    chunk: np.ndarray, api: str, shape: tuple[int, ...], direction: str
) -> np.ndarray:
    """The double-precision NumPy oracle for one group of consecutive batches.

    The conversion to double precision happens on the group, never on the whole
    input: converting a large native input array up front creates another
    full-size array, which is enough to exceed the MUSA test cgroup for the
    largest batched cases.
    """
    chunk = np.asarray(chunk)
    input_dtype = np.complex128 if np.iscomplexobj(chunk) else np.float64
    chunk = np.asarray(chunk, dtype=input_dtype)
    axes = tuple(range(1, len(shape) + 1))
    transform_size = product(shape)
    if is_complex(api):
        if direction == "forward":
            transformed = np.fft.fftn(chunk, s=shape, axes=axes)
        else:
            transformed = np.fft.ifftn(chunk, s=shape, axes=axes)
            transformed *= transform_size
    elif is_real_forward(api):
        transformed = np.fft.rfftn(chunk, s=shape, axes=axes)
    elif is_real_inverse(api):
        # The device APIs intentionally use the unnormalized inverse.
        transformed = np.fft.irfftn(chunk, s=shape, axes=axes)
        transformed *= transform_size
    else:
        raise ValueError(f"unknown API: {api}")
    return np.asarray(transformed, dtype=numpy_reference_dtype(api))


def numpy_reference_chunks(
    value: np.ndarray, api: str, shape: tuple[int, ...], direction: str
) -> Iterable[tuple[int, int, np.ndarray]]:
    """Yield bounded double-precision NumPy reference batches."""
    value = np.asarray(value)
    for start in range(0, value.shape[0], REFERENCE_BATCH_CHUNK):
        stop = min(value.shape[0], start + REFERENCE_BATCH_CHUNK)
        yield start, stop, numpy_reference_batch(
            value[start:stop], api, shape, direction
        )
        # The caller has finished comparing this chunk before requesting the
        # next one, so only one group is ever resident here.


def numpy_reference(
    value: np.ndarray, api: str, shape: tuple[int, ...], direction: str
) -> np.ndarray:
    """Materialize a NumPy reference for small direct callers and tests."""
    value = np.asarray(value)
    result = np.empty(
        output_shape(api, shape, value.shape[0]), dtype=numpy_reference_dtype(api)
    )
    for start, stop, transformed in numpy_reference_chunks(
        value, api, shape, direction
    ):
        result[start:stop] = transformed
    return result


def _component_arrays(
    value: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    value = np.asarray(value)
    reference = np.asarray(reference)
    if np.iscomplexobj(value) or np.iscomplexobj(reference):
        value_real = np.asarray(value.real, dtype=np.longdouble)
        value_imag = np.asarray(value.imag, dtype=np.longdouble)
        ref_real = np.asarray(reference.real, dtype=np.longdouble)
        ref_imag = np.asarray(reference.imag, dtype=np.longdouble)
        diff = np.hypot(value_real - ref_real, value_imag - ref_imag)
        ref_abs = np.hypot(ref_real, ref_imag)
        return diff, ref_abs, True
    value_real = np.asarray(value, dtype=np.longdouble)
    ref_real = np.asarray(reference, dtype=np.longdouble)
    return np.abs(value_real - ref_real), np.abs(ref_real), False


def error_stats(
    value: np.ndarray, reference: np.ndarray, elements_per_batch: int, batch: int
) -> dict[str, Any]:
    rel_l2 = np.longdouble(0.0)
    rel_linf = np.longdouble(0.0)
    max_abs = np.longdouble(0.0)
    mixed_pointwise = np.longdouble(0.0)
    worst_l2_batch = 0
    worst_linf_batch = 0

    value = np.asarray(value).reshape(batch, elements_per_batch)
    reference = np.asarray(reference).reshape(batch, elements_per_batch)
    for batch_index in range(batch):
        err_sq = np.longdouble(0.0)
        ref_sq = np.longdouble(0.0)
        err_max = np.longdouble(0.0)
        ref_max = np.longdouble(0.0)
        mixed_max = np.longdouble(0.0)
        for start in range(0, elements_per_batch, ERROR_STATS_CHUNK_ELEMENTS):
            stop = min(elements_per_batch, start + ERROR_STATS_CHUNK_ELEMENTS)
            batch_diff, batch_ref, _ = _component_arrays(
                value[batch_index, start:stop],
                reference[batch_index, start:stop],
            )
            finite = bool(
                np.all(np.isfinite(batch_diff)) and np.all(np.isfinite(batch_ref))
            )
            if not finite:
                return {
                    "rel_l2": float("inf"),
                    "rel_linf": float("inf"),
                    "max_abs": float("inf"),
                    "mixed_pointwise": float("inf"),
                    "worst_l2_batch": batch_index,
                    "worst_linf_batch": batch_index,
                    "finite": False,
                }
            err_sq += np.sum(batch_diff * batch_diff, dtype=np.longdouble)
            ref_sq += np.sum(batch_ref * batch_ref, dtype=np.longdouble)
            err_max = max(err_max, np.max(batch_diff, initial=np.longdouble(0.0)))
            ref_max = max(ref_max, np.max(batch_ref, initial=np.longdouble(0.0)))
            mixed_max = max(
                mixed_max,
                np.max(
                    batch_diff / np.maximum(batch_ref, np.longdouble(1.0)),
                    initial=np.longdouble(0.0),
                ),
            )

        batch_rel_l2 = (
            np.sqrt(err_sq / ref_sq)
            if ref_sq != 0
            else (np.longdouble(0.0) if err_sq == 0 else np.longdouble(np.inf))
        )
        batch_rel_linf = (
            err_max / ref_max
            if ref_max != 0
            else (np.longdouble(0.0) if err_max == 0 else np.longdouble(np.inf))
        )
        if batch_rel_l2 > rel_l2:
            rel_l2 = batch_rel_l2
            worst_l2_batch = batch_index
        if batch_rel_linf > rel_linf:
            rel_linf = batch_rel_linf
            worst_linf_batch = batch_index
        max_abs = max(max_abs, err_max)
        mixed_pointwise = max(mixed_pointwise, mixed_max)

    return {
        "rel_l2": float(rel_l2),
        "rel_linf": float(rel_linf),
        "max_abs": float(max_abs),
        "mixed_pointwise": float(mixed_pointwise),
        "worst_l2_batch": int(worst_l2_batch),
        "worst_linf_batch": int(worst_linf_batch),
        "finite": True,
    }


def merge_error_stats(
    aggregate: dict[str, Any] | None,
    chunk: dict[str, Any],
    batch_offset: int,
) -> dict[str, Any]:
    """Merge error statistics for a contiguous group of batches."""
    if aggregate is None:
        aggregate = {
            "rel_l2": 0.0,
            "rel_linf": 0.0,
            "max_abs": 0.0,
            "mixed_pointwise": 0.0,
            "worst_l2_batch": 0,
            "worst_linf_batch": 0,
            "finite": True,
        }
    if not aggregate["finite"]:
        return aggregate
    if not chunk["finite"]:
        return {
            "rel_l2": float("inf"),
            "rel_linf": float("inf"),
            "max_abs": float("inf"),
            "mixed_pointwise": float("inf"),
            "worst_l2_batch": int(batch_offset) + int(chunk["worst_l2_batch"]),
            "worst_linf_batch": int(batch_offset) + int(chunk["worst_linf_batch"]),
            "finite": False,
        }

    for metric, worst_batch in (
        ("rel_l2", "worst_l2_batch"),
        ("rel_linf", "worst_linf_batch"),
    ):
        if chunk[metric] > aggregate[metric]:
            aggregate[metric] = chunk[metric]
            aggregate[worst_batch] = int(batch_offset) + int(chunk[worst_batch])
    aggregate["max_abs"] = max(aggregate["max_abs"], chunk["max_abs"])
    aggregate["mixed_pointwise"] = max(
        aggregate["mixed_pointwise"], chunk["mixed_pointwise"]
    )
    return aggregate


def read_exactly(stream, count: int) -> bytes:
    """Read exactly `count` bytes; a pipe may deliver them in several pieces."""
    if count == 0:
        return b""
    blocks = []
    remaining = count
    while remaining > 0:
        block = stream.read(remaining)
        if not block:
            raise ValueError(
                f"native capture produced {count - remaining} of {count} output bytes"
            )
        blocks.append(block)
        remaining -= len(block)
    return blocks[0] if len(blocks) == 1 else b"".join(blocks)


def kill_test_process(process: subprocess.Popen, own_session: bool) -> None:
    try:
        if own_session:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass


def compare_stream(
    stream,
    groups: Iterable[np.ndarray],
    api: str,
    shape: tuple[int, ...],
    direction: str,
    batch: int,
) -> tuple[dict[str, Any], str, str]:
    """Fold a streamed native output into NumPy error statistics.

    The output never reaches the disk.  Each reference batch group is read from
    the pipe, hashed and compared before the next one is requested, so peak
    memory stays at one bounded group on each side.  Both digests accumulate
    here: the output one covers the bytes the capture emitted, the input one
    covers the generated input that produced them.
    """
    dtype = raw_dtype(api, is_input=False)
    elements = product(output_shape(api, shape, batch)[1:])
    bytes_per_batch = elements * dtype.itemsize
    output_digest = hashlib.sha256()
    input_digest = hashlib.sha256()
    aggregate = None
    start = 0
    for group in groups:
        count = int(group.shape[0])
        input_digest.update(memoryview(group).cast("B"))
        reference_chunk = numpy_reference_batch(group, api, shape, direction)
        buffer = read_exactly(stream, count * bytes_per_batch)
        output_digest.update(buffer)
        if aggregate is None or aggregate["finite"]:
            output = np.frombuffer(buffer, dtype=dtype).reshape(count, elements)
            aggregate = merge_error_stats(
                aggregate,
                error_stats(output, reference_chunk, elements, count),
                start,
            )
            del output
        # Once the aggregate goes non-finite the verdict is settled.  Keep
        # draining so the child is not left blocked on a full pipe, but stop
        # paying for the oracle.
        del reference_chunk, group
        start += count
    if aggregate is None:
        raise ValueError("NumPy reference produced no batches")
    return aggregate, output_digest.hexdigest(), input_digest.hexdigest()


def input_batch_groups(batch: int) -> Iterable[tuple[int, int]]:
    """The batch groups the writer and the reader both walk, in order."""
    for start in range(0, batch, REFERENCE_BATCH_CHUNK):
        yield start, min(REFERENCE_BATCH_CHUNK, batch - start)


def offer_group(groups: "queue.Queue", item: Any, stop: threading.Event) -> bool:
    """Hand one group to the reader, giving up if the case is being torn down.

    The queue is deliberately unbounded.  The native capture reads a whole chunk
    -- the entire batch for small transforms, up to `kMaxChunkBytes` otherwise --
    before it emits any output, so a writer that waited for the reader to drain
    would deadlock as soon as that chunk covered more than the groups already in
    flight.  The backpressure comes from the capture's stdin pipe instead: the
    writer can only run ahead of the reader by as much input as the pipe and the
    capture's own chunk absorb.
    """
    if stop.is_set():
        return False
    groups.put(item)
    return True


def queued_groups(groups: "queue.Queue") -> Iterable[np.ndarray]:
    """Yield generated groups until the writer signals that it is done."""
    while True:
        group = groups.get()
        if group is None:
            return
        yield group


def ceil_log2_covering(value: int) -> int:
    return max(0, (int(value) - 1).bit_length())


def work_factor(n: int) -> float:
    if n <= 64:
        return float(n)
    return float(3 * ceil_log2_covering(2 * n - 1) + 3)


def accuracy_limit(api: str, n: int) -> dict[str, float]:
    constants = ACCURACY_CONSTANTS[api_class(api)]
    unit_roundoff = float(np.finfo(real_dtype(api)).eps) / 2.0
    scale = unit_roundoff * work_factor(n)
    return {
        "rel_l2": constants[0] * scale,
        "rel_linf": constants[1] * scale,
        "normalized_scale": scale,
    }


def judged_stats(stats: dict[str, Any], limits: dict[str, float]) -> dict[str, Any]:
    result = dict(stats)
    result["normalized_l2"] = stats["rel_l2"] / limits["normalized_scale"]
    result["normalized_linf"] = stats["rel_linf"] / limits["normalized_scale"]
    result["passed"] = bool(
        stats["finite"]
        and stats["rel_l2"] <= limits["rel_l2"]
        and stats["rel_linf"] <= limits["rel_linf"]
    )
    return result


def raw_dtype(api: str, *, is_input: bool) -> np.dtype:
    """Native dtype of one side of the capture boundary.

    The acceptance runner knows which side it is handling, so it calls this
    directly instead of inferring the side from a filename.
    """
    complex_values = (
        (is_complex(api) or is_real_inverse(api))
        if is_input
        else (is_complex(api) or is_real_forward(api))
    )
    return complex_dtype(api) if complex_values else real_dtype(api)


def raw_spec(
    path: Path, api: str, shape: tuple[int, ...], batch: int
) -> tuple[np.dtype, tuple[int, ...]]:
    """Dtype and shape of a raw artifact, inferred from its filename.

    Retained for the standalone tools that still capture to named files.
    """
    is_input = path.name == "input.bin"
    expected_shape = (
        input_shape(api, shape, batch) if is_input else output_shape(api, shape, batch)
    )
    return raw_dtype(api, is_input=is_input), expected_shape


def load_raw(path: Path, api: str, shape: tuple[int, ...], batch: int) -> np.ndarray:
    dtype, expected_shape = raw_spec(path, api, shape, batch)
    data = np.fromfile(path, dtype=dtype)
    expected = product(expected_shape)
    if data.size != expected:
        raise ValueError(f"{path}: expected {expected} {dtype} values, got {data.size}")
    return data.reshape(expected_shape)


def json_safe(value: Any) -> Any:
    """Emit strict JSON even when failed numeric comparisons contain NaN/Inf."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")


def append_operator_log(
    op_dir: Path, log_name: str, case_id: str, label: str, scratch_log: Any
) -> None:
    """Append one case's console output to its operator's shared log.

    Workers capture each case into a scratch file outside the result tree and
    pass only the path here.  The main process is the single writer: two cases
    of one operator can land on different workers, and concurrent appends would
    interleave.  Appends follow completion order, not case order; the
    machine-readable record lives in the JSON, so the log only has to be
    readable.
    """
    if not scratch_log:
        return
    scratch_log = Path(scratch_log)
    if not scratch_log.is_file():
        return
    op_dir.mkdir(parents=True, exist_ok=True)
    text = scratch_log.read_text(errors="replace")
    with (op_dir / log_name).open("a") as out:
        out.write(f"----- {case_id} {label} -----\n")
        out.write(text)
        if text and not text.endswith("\n"):
            out.write("\n")
    scratch_log.unlink(missing_ok=True)


def append_log_verdict(op_dir: Path, log_name: str, block: dict, duration: Any) -> None:
    """Close an operator's log with a pytest-shaped verdict line.

    The platform parses each operator's execution log with the same pytest
    summary reader it uses for FlagGems, which keys on the plural "errors";
    pytest itself prints "error".  Without this line the log holds no counts at
    all, and a reader that derives status from the log alone would score every
    operator FAIL while summary.json says PASS.  The log is created when the
    operator ran nothing to log, so the directory convention always holds.
    """
    log_path = op_dir / log_name
    seconds = duration if isinstance(duration, (int, float)) else 0.0
    with log_path.open("a") as out:
        out.write(
            f"{block['failed']} failed, {block['passed']} passed, "
            f"{block['skipped']} skipped, {block['errors']} errors "
            f"in {seconds:.2f}s\n"
        )


def log_scratch(message: dict) -> Any:
    """The scratch log path a worker attached to one phase of a case."""
    return (message.get("result") or {}).get("capture", {}).get("log_file")


def load_operators(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text())
    ops = data.get("ops", [])
    seen = set()
    for op in ops:
        op_id = op["id"]
        if op_id in seen:
            raise ValueError(f"duplicate operator ID: {op_id}")
        seen.add(op_id)
        if (op.get("api") not in OP_APIS or type(op.get("rank")) is not int or
                op["rank"] not in (1, 2, 3)):
            raise ValueError(f"{op_id}: invalid logical api or rank")
        dtypes = op.get("dtypes")
        if not isinstance(dtypes, list) or tuple(dtypes) != FLAGGEMS_DTYPES:
            raise ValueError(f"{op_id}: dtypes must be {list(FLAGGEMS_DTYPES)}")
        if op["rank"] == 1:
            if op.get("algorithm") not in ("ct", "fourstep", "prime") or op.get("batch") not in ("single", "batch"):
                raise ValueError(
                    f"{op_id}: 1D requires algorithm ct/fourstep/prime and batch single/batch"
                )
            expected = f"1d_{op['algorithm']}_{op['batch']}_{op['api']}"
        else:
            if op.get("batch") not in ("single", "batch") or "algorithm" in op:
                raise ValueError(f"{op_id}: multidimensional ops require batch single/batch")
            batch_suffix = "" if op["batch"] == "single" else "_batch"
            expected = f"{op['rank']}d{batch_suffix}_{op['api']}"
        if op_id != expected or not isinstance(op.get("sizes"), str):
            raise ValueError(
                f"{op_id}: expected ID {expected} and a size-set reference"
            )
    expected_ids = set()
    for group in GROUPS:
        expected_ids.update(f"{group}_{api}" for api in OP_APIS)
    if seen != expected_ids:
        missing = ", ".join(sorted(expected_ids - seen))
        raise ValueError(
            f"operators.yaml must define all 30 acceptance operators; missing: {missing}"
        )
    return ops


def parse_scales(raw: str | None, matrix_scales: list[float]) -> list[float]:
    if raw is None:
        values = matrix_scales
    elif raw.strip().lower() == "all":
        values = DEFAULT_SCALES
    else:
        values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("scales must be finite positive numbers")
    if len(set(values)) != len(values):
        raise ValueError("duplicate scales")
    return values


def load_test_matrix(path: Path) -> dict[str, Any]:
    matrix = yaml.safe_load(path.read_text())
    if not isinstance(matrix, dict):
        raise ValueError("test matrix must be a mapping")
    profile = matrix.get("profile", "acceptance")
    if profile not in ("acceptance", "generalization"):
        raise ValueError("matrix profile must be acceptance or generalization")
    batches = matrix.get("batches")
    batch_modes = {"single", "batch", "2d", "2d_batch", "3d", "3d_batch"}
    if not isinstance(batches, dict) or set(batches) != batch_modes:
        raise ValueError("batches must define single, batch, 2d, 2d_batch, 3d, 3d_batch")
    for mode, values in batches.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"batches.{mode} must be a nonempty list")
        if any(type(value) is not int or value <= 0 for value in values) or len(
            set(values)
        ) != len(values):
            raise ValueError(f"batches.{mode} must contain distinct positive integers")
        if mode in ("single", "2d", "3d") and values != [1]:
            raise ValueError(f"batches.{mode} must be [1]")
        if mode in ("batch", "2d_batch", "3d_batch") and any(
            value <= 1 for value in values
        ):
            raise ValueError(f"batches.{mode} values must be greater than 1")
        if (
            profile == "acceptance"
            and mode in ("2d_batch", "3d_batch")
            and values != [4]
        ):
            raise ValueError(f"batches.{mode} must be [4]")
    if profile == "acceptance" and batches["batch"] != [64]:
        raise ValueError("batches.batch must be [64]")
    parse_scales(None, matrix.get("scales", [1.0]))
    return matrix


def operator_group(op: dict) -> str:
    if op["rank"] == 1:
        return f"1d_{op['algorithm']}_{op['batch']}"
    suffix = "" if op["batch"] == "single" else "_batch"
    return f"{op['rank']}d{suffix}"


def resolve_combination_names(value: str, matrix: dict | None = None) -> list[str]:
    """Group filters are derived from operators, not a second operator matrix."""
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise ValueError("no combination specified")
    if any(name in ("full", "all") for name in names):
        if len(names) != 1:
            raise ValueError("'full'/'all' must be used alone")
        return list(GROUPS)
    aliases = {"1d_bs_single": "1d_prime_single", "1d_bs_batch": "1d_prime_batch"}
    names = [aliases.get(name, name) for name in names]
    unknown = set(names) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown combinations: {', '.join(sorted(unknown))}")
    return list(dict.fromkeys(names))


def parse_shape_filter(raw: str | None) -> set[tuple[int, ...]] | None:
    if raw is None:
        return None
    shapes = set()
    for part in raw.split(","):
        dimensions = tuple(int(value) for value in part.strip().lower().split("x"))
        if len(dimensions) not in (1, 2, 3) or any(value <= 0 for value in dimensions):
            raise ValueError("shapes must be positive dimensions, e.g. 256,64x64")
        shapes.add(dimensions)
    return shapes


def case_name(case: dict, performance: bool = False) -> str:
    shape = "x".join(str(value) for value in case["shape"])
    dtype_suffix = "fp32" if case["dtype"] == "torch.float32" else "fp64"
    placement = case["placement"].replace("-", "")
    name = (
        f"{case['op_id']}__{dtype_suffix}__n{shape}__b{case['batch']}"
        f"__{case['direction']}__{placement}"
    )
    if not performance:
        scale = (
            f"{case['scale']:.17g}".replace("-", "m")
            .replace(".", "p")
            .replace("+", "p")
        )
        name += f"__s{scale}"
    return name


def expand_test_cases(
    ops: list[dict],
    matrix: dict,
    combination: str = "full",
    scales: str | None = None,
    shapes: set[tuple[int, ...]] | None = None,
    directions: set[str] | None = None,
) -> list[dict[str, Any]]:
    groups = set(resolve_combination_names(combination))
    scale_values = parse_scales(scales, matrix.get("scales", [1.0]))
    cases = []
    seen = set()
    for op in ops:
        group = operator_group(op)
        if group not in groups:
            continue
        sizes = matrix.get(op["sizes"])
        if not isinstance(sizes, list) or not sizes:
            raise ValueError(f"{op['id']}: missing or empty size set {op['sizes']}")
        if op["rank"] == 1:
            batch_key = op["batch"]
        elif op["batch"] == "single":
            batch_key = f"{op['rank']}d"
        else:
            batch_key = f"{op['rank']}d_batch"
        batches = matrix.get("batches", {}).get(batch_key)
        if not batches:
            raise ValueError(f"{op['id']}: missing batches.{batch_key}")
        for size in sizes:
            shape = size if isinstance(size, list) else [size]
            if len(shape) != op["rank"] or any(
                type(n) is not int or n <= 0 for n in shape
            ):
                raise ValueError(f"{op['id']}: invalid rank-{op['rank']} shape {shape}")
            if shapes is not None and tuple(shape) not in shapes:
                continue
            for batch in batches:
                placements = ("out-of-place",)
                for dtype in op["dtypes"]:
                    api = API_BY_PRECISION[op["api"]][dtype]
                    for placement in placements:
                        for scale in scale_values:
                            for direction in DIRECTIONS[api]:
                                if directions is not None and direction not in directions:
                                    continue
                                case = {
                                    "op_id": op["id"],
                                    "op_api": op["api"],
                                    "api": api,
                                    "dtype": dtype,
                                    "rank": op["rank"],
                                    "algorithm": op.get("algorithm", f"{op['rank']}d"),
                                    "batch_mode": op["batch"],
                                    "shape": list(shape),
                                    "batch": batch,
                                    "placement": placement,
                                    "scale": scale,
                                    "direction": direction,
                                }
                                if matrix.get("profile") == "generalization":
                                    # The group labels stratify inputs; the planner
                                    # remains free to select another legal route.
                                    case["require_fourstep_plan"] = False
                                case["case_id"] = case_name(case)
                                if case["case_id"] in seen:
                                    raise ValueError(f"duplicate case: {case['case_id']}")
                                seen.add(case["case_id"])
                                cases.append(case)
    return cases


def expand_all_test_cases(ops: list[dict], matrix: dict) -> list[dict[str, Any]]:
    return expand_test_cases(ops, matrix)


def performance_cases(cases: list[dict]) -> list[dict]:
    unique = {}
    for case in cases:
        key = case_name(case, performance=True)
        if key not in unique:
            perf_case = {key: value for key, value in case.items() if key != "scale"}
            perf_case["case_id"] = key
            unique[key] = perf_case
    return list(unique.values())


def build_accuracy_cmd(
    case: dict, capture_bin: Path, case_dir: Path, implementation: str,
    *, preserve_batch: bool = False,
) -> list[str]:
    """File-mode capture command, kept for the standalone profiling tools.

    The acceptance runner streams instead; see build_stream_accuracy_cmd.
    """
    command = [
        str(capture_bin),
        f"--api={case['api']}",
        f"--shape={'x'.join(str(value) for value in case['shape'])}",
        f"--batch={case['batch']}",
        f"--direction={case['direction']}",
        f"--placement={case['placement']}",
        f"--input={case_dir / 'input.bin'}",
        f"--output-dir={case_dir}",
        f"--implementation={implementation}",
    ]
    if preserve_batch:
        command.append("--preserve-batch=1")
    return command


def build_stream_accuracy_cmd(
    case: dict, capture_bin: Path, implementation: str, *, preserve_batch: bool = False,
) -> list[str]:
    """Streaming capture command: input on stdin, output on stdout.

    Neither the multi-gigabyte input nor the output ever lands in the result
    directory, which is what the acceptance platform has to upload and parse.
    """
    command = [
        str(capture_bin),
        f"--api={case['api']}",
        f"--shape={'x'.join(str(value) for value in case['shape'])}",
        f"--batch={case['batch']}",
        f"--direction={case['direction']}",
        f"--placement={case['placement']}",
        "--input=-",
        "--output-dir=-",
        f"--implementation={implementation}",
    ]
    if preserve_batch:
        command.append("--preserve-batch=1")
    return command


def build_perf_cmd(case: dict, build_dir: Path, warmup: int, iters: int) -> list[str]:
    return [
        str(build_dir / "flagfft-cli"),
        "bench",
        "--api",
        case["api"],
        "--rank",
        str(case["rank"]),
        "--shape",
        "x".join(str(n) for n in case["shape"]),
        "--batch",
        str(case["batch"]),
        "--direction",
        case["direction"],
        "--placement",
        case["placement"],
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--json",
        "--print-path",
    ]


def detect_backend(build_dir: Path) -> str:
    """Detect the backend from CMake, then from the installed Triton plugin."""
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        try:
            for line in cache.read_text(errors="replace").splitlines():
                if line.startswith("BACKEND:"):
                    value = line.split("=", 1)[1].strip().strip('"')
                    if value:
                        return value.lower()
        except OSError:
            pass

    try:
        from triton._C import libtriton

        if hasattr(libtriton, "ppu"):
            return "ppu"
        if hasattr(libtriton, "mthreads"):
            return "musa"
        if hasattr(libtriton, "metax"):
            return "maca"
        if hasattr(libtriton, "iluvatar"):
            return "ix"
        if hasattr(libtriton, "hcu"):
            return "hcu"
        if hasattr(libtriton, "cuda"):
            return "cuda"
    except ImportError:
        pass
    declared = (
        os.environ.get("TRITON_JIT_BACKEND", "")
        or os.environ.get("FLAGTREE_BACKEND", "")
    ).lower()
    if declared in {"hcu", "hygon"}:
        return "hcu"
    return "unknown"


def dtype_skip_reason(dtype: str, backend: str) -> str | None:
    if dtype == "torch.float64":
        return UNSUPPORTED_FP64_BACKENDS.get(backend)
    return None


def filter_unsupported_dtypes(
    ops: list[dict], cases: list[dict], backend: str
) -> tuple[list[dict], dict[str, dict[str, str]]]:
    omitted = {
        op["id"]: {dtype: reason}
        for op in ops
        for dtype in FLAGGEMS_DTYPES
        if (reason := dtype_skip_reason(dtype, backend)) is not None
    }
    runnable = [
        case
        for case in cases
        if case["dtype"] not in omitted.get(case["op_id"], {})
    ]
    return runnable, omitted


def _prime_factors(value: int) -> list[int]:
    factors = []
    candidate = 2
    while candidate * candidate <= value:
        while value % candidate == 0:
            factors.append(candidate)
            value //= candidate
        candidate += 1 if candidate == 2 else 2
    if value > 1:
        factors.append(value)
    return factors


def case_skip_reason(case: dict, backend: str) -> str | None:
    """Return a backend reference-library limitation for one concrete case.

    CANN 9 SiP documents FP32 out-of-place C2C/R2C/C2R for contiguous
    horizontal 1D, 2D and 3D FFTs on the Atlas A2/Ascend 910B family.  Its
    shape limits apply to every axis, including those in multidimensional plans.
    """
    if backend != "npu":
        return None
    rank = int(case["rank"])
    shape = tuple(int(n) for n in case["shape"])
    if case["api"] not in ("c2c", "r2c", "c2r"):
        return "SiP FFT on Ascend 910B supports FP32 C2C/R2C/C2R only."
    if case.get("placement") == "in-place":
        return "SiP FFT does not support in-place transforms."
    if rank not in (1, 2, 3) or len(shape) != rank:
        return f"SiP FFT does not implement rank-{rank} plans."
    if rank == 1 and shape == (16384,) and int(case["batch"]) == 64 and case["api"] == "c2c":
        return (
            "SiP C2C n=16384 batch=64 produced intermittent incorrect batch outputs in repeated "
            "CANN 9 runs; platform accuracy and performance are not a reliable baseline."
        )
    if any(n <= 0 or n > 2**27 for n in shape):
        return "SiP FFT limits each dimension to the range [1, 2^27]."
    if any(factor > 199 for n in shape for factor in _prime_factors(n)):
        return "SiP FFT rejects dimensions with a prime factor above 199."
    elements = int(case["batch"])
    for n in shape:
        elements *= n
    if elements > 2**30:
        return "SiP FFT limits the theoretical input size to 2^30 elements."
    return None


def git_commit(source: Path) -> str:
    commands = [["git", "-C", str(source), "rev-parse", "HEAD"]]
    git_pointer = source / ".git"
    if git_pointer.is_file():
        pointer = git_pointer.read_text().strip()
        if pointer.startswith("gitdir:"):
            gitdir = Path(pointer.split(":", 1)[1].strip())
            commands.append(["git", "--git-dir", str(gitdir), "rev-parse", "HEAD"])
            # A worktree created on the host may retain the host-side absolute
            # admin path in .git.  The standard development container mounts
            # the workspace at /workspace, so translate that one known mount
            # point when the first command cannot see the host path.
            host_workspace = Path("/rjs/llb/fft-dev")
            container_workspace = Path("/workspace")
            try:
                relative = gitdir.relative_to(host_workspace)
            except ValueError:
                pass
            else:
                commands.append(
                    [
                        "git",
                        "--git-dir",
                        str(container_workspace / relative),
                        "rev-parse",
                        "HEAD",
                    ]
                )
    for command in commands:
        try:
            completed = subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            continue
        return completed.stdout.strip()
    return "unknown"


def probe_env(build_dir: Path, gpu_id: int | None = None) -> None:
    # Archive-based remote source syncs intentionally omit .git.  Let the
    # caller provide the exact committed source SHA in that environment so
    # result manifests remain reproducible instead of recording "unknown".
    source_commit = os.environ.get("FLAGFFT_SOURCE_COMMIT") or git_commit(ROOT)
    ENV_INFO.update(
        {
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "git_commit": source_commit,
            "capture_full_batch": os.environ.get("FLAGFFT_NUMPY_CAPTURE_FULL_BATCH", "0") == "1",
            "backend": detect_backend(build_dir),
        }
    )
    ENV_INFO["reference_library"] = {
        "cuda": "cuFFT",
        "musa": "muFFT",
        "ppu": "PPU cuFFT-compatible FFT",
        "ix": "ixfft (CoreX cuFFT-compatible FFT)",
        "maca": "mcFFT",
        "npu": "SiP FFT (CANN)",
        "hcu": "hipFFT (DTK 26.04)",
    }.get(ENV_INFO["backend"], "unknown")
    try:
        import torch

        backend = ENV_INFO["backend"]
        if backend == "npu":
            try:
                import torch_npu  # noqa: F401

                npu_count = int(torch.npu.device_count())
                npu_name = torch.npu.get_device_name() if npu_count else "N/A"
            except Exception:
                npu_count = 0
                npu_name = "N/A"
            ENV_INFO["torch"] = {
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "device_count": npu_count,
                "npu_device_count": npu_count,
                "device_name": npu_name,
            }
        else:
            ENV_INFO["torch"] = {
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "device_count": torch.cuda.device_count(),
                "device_name": (
                    torch.cuda.get_device_name() if torch.cuda.is_available() else "N/A"
                ),
            }
    except ImportError:
        ENV_INFO["torch"] = {"version": "N/A", "device_count": 0}
    try:
        import triton

        ENV_INFO["triton"] = {"version": triton.__version__}
    except ImportError:
        ENV_INFO["triton"] = {"version": "N/A"}
    ENV_INFO["execution_policy"] = os.environ.get(
        "FLAGFFT_EXECUTION_POLICY",
        "balanced" if ENV_INFO["backend"] == "ix" else "legacy",
    )
    try:
        query_env = os.environ.copy()
        if gpu_id is not None:
            for variable in (
                "CUDA_VISIBLE_DEVICES",
                "MUSA_VISIBLE_DEVICES",
                "PPU_VISIBLE_DEVICES",
                "IX_VISIBLE_DEVICES",
                "ASCEND_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES",
                "NPU_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
            ):
                query_env[variable] = str(gpu_id)
        probe = subprocess.run(
            [str(build_dir / "flagfft-cli"), "device-info", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            env=query_env,
        )
        ENV_INFO["device"] = json.loads(probe.stdout)
        ENV_INFO["device"]["selected_gpu"] = gpu_id
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        ENV_INFO["device"] = {"status": "unknown", "reason": str(exc)}


def capture_env(gpu_id: int | None) -> dict[str, str]:
    env = os.environ.copy()
    if gpu_id is not None:
        for variable in (
            "CUDA_VISIBLE_DEVICES",
            "MUSA_VISIBLE_DEVICES",
            "PPU_VISIBLE_DEVICES",
            "IX_VISIBLE_DEVICES",
            "MACA_VISIBLE_DEVICES",
            "MC_VISIBLE_DEVICES",
            "ASCEND_VISIBLE_DEVICES",
            "ASCEND_RT_VISIBLE_DEVICES",
            "NPU_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
        ):
            env[variable] = str(gpu_id)
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def feed_generated_input(
    stream,
    groups: "queue.Queue",
    api: str,
    shape: tuple[int, ...],
    batch: int,
    scale: float,
    stop: threading.Event,
) -> None:
    """Generate the deterministic input a batch group at a time into stdin.

    The group is regenerated rather than read back from a file, so the input
    never reaches the disk.  The same object is handed to the reader, which
    only reads it, so the two threads share one group instead of copying it.
    """
    try:
        for start, count in input_batch_groups(batch):
            group = make_input_batches(api, shape, batch, scale, start, count)
            if not offer_group(groups, group, stop):
                return
            stream.write(memoryview(group).cast("B"))
        stream.flush()
    except (BrokenPipeError, OSError, ValueError):
        # The capture exited or was killed.  The reader reports the real
        # reason, so there is nothing useful to add here.
        pass
    finally:
        # Always release the reader: the sentinel goes in even when the case is
        # being torn down, so a reader parked on the queue cannot outlive the
        # writer.
        groups.put(None)


def read_plan(log_path: Path) -> str | None:
    """Lift the plan the native capture wrote between its stderr delimiters.

    The capture writes it twice: once before execution, so the chosen plan
    survives a hang or failure, and again afterwards with compiled execution
    details.  The last block is the most complete one.
    """
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return None
    begin = text.rfind(PLAN_BEGIN)
    if begin < 0:
        return None
    begin += len(PLAN_BEGIN)
    end = text.find(PLAN_END, begin)
    if end < 0:
        return None
    return text[begin:end].strip("\n") or None


def _has_fourstep_execution(plan: str, direction: str | None) -> bool:
    # Slice4 can lower FourStep to a matrix or a multi-stage vector DIF.
    # Check the execution root, since other plans can contain a nested FFT.
    if not re.search(r"^V2Router\(mode=slice4\)$", plan, re.MULTILINE):
        return "FourStep(n=" in plan
    if direction in ("forward", "inverse") and " execution --" in plan:
        _, _, plan = plan.partition(f"-- {direction.title()} execution --")
        plan = plan.strip().split("\n", 1)[0]
    return bool(re.search(
        r"^V2(?:(?:Fused|DirectReal|PackedReal|ResidentReal)?FourStep\(n=\d+"
        r"|MatrixFourStep\(\d+x\d+,|VectorDIF\(n=\d+, stages=(?:[2-9]|[1-9]\d+),"
        r"|PackedVectorDIF\(half=\d+,)",
        plan, re.MULTILINE,
    ))


def fourstep_path_error(case: dict, plan: str | None) -> str | None:
    if (
        case.get("require_fourstep_plan", True)
        and case.get("algorithm") == "fourstep"
        and not _has_fourstep_execution(plan or "", case.get("direction"))
    ):
        return "four-step operator selected a plan without a FourStep node"
    return None


def capture_batch_error(case: dict, plan: str | None) -> str | None:
    match = re.search(r"(?m)^rank=\d+ n=\[[^\]]+\] batch=(\d+) type=", plan or "")
    if match is None:
        return "capture plan is missing the executed batch size"
    executed = int(match.group(1))
    if executed != case["batch"]:
        return f"capture executed batch={executed}, requested batch={case['batch']}"
    return None


def tail_text(path: Path, limit: int = 4000) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            return stream.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def close_quietly(stream) -> None:
    try:
        stream.close()
    except (OSError, ValueError):
        pass


def run_accuracy_capture(
    case: dict,
    capture_bin: Path,
    case_scratch: Path,
    implementation: str,
    gpu_id: int | None,
    timeout: int,
    *, preserve_batch: bool = False,
) -> dict:
    """Run one native capture and judge its streamed output against NumPy.

    The input arrives on stdin and the output leaves on stdout, so neither the
    multi-gigabyte input nor the output is written anywhere. A watchdog stops
    the capture at the deadline, unblocking the reader and writer thread.
    """
    limits = accuracy_limit(case["api"], product(case["shape"]))
    case_scratch.mkdir(parents=True, exist_ok=True)
    log_path = case_scratch / f"{implementation}.log"
    command = build_stream_accuracy_cmd(case, capture_bin, implementation, preserve_batch=preserve_batch)
    result: dict[str, Any] = {
        "status": "Error",
        "reference": "numpy.fft",
        "limits": limits,
        "capture": {"command": command, "log_file": str(log_path)},
        "duration": 0.0,
        "plan": None,
    }
    started = time.monotonic()
    timed_out = threading.Event()
    stop = threading.Event()
    process = None
    # OpTest owns the device mask and process group when it calls pytest.
    own_session = gpu_id is not None
    writer = None
    watchdog = None
    # Unbounded on purpose -- see offer_group.  Gating the writer on the reader
    # deadlocks against a capture that reads its whole chunk before emitting any
    # output; the stdin pipe is what bounds how far ahead the writer may run.
    groups: queue.Queue = queue.Queue()
    try:
        with log_path.open("wb") as log_stream:
            process = subprocess.Popen(
                command,
                cwd=case_scratch,
                env=capture_env(gpu_id),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_stream,
                start_new_session=own_session,
            )
            watchdog = threading.Timer(
                timeout, lambda: (timed_out.set(), kill_test_process(process, own_session))
            )
            watchdog.daemon = True
            watchdog.start()
            writer = threading.Thread(
                target=feed_generated_input,
                args=(
                    process.stdin,
                    groups,
                    case["api"],
                    tuple(case["shape"]),
                    case["batch"],
                    case["scale"],
                    stop,
                ),
                daemon=True,
            )
            writer.start()
            try:
                stats, output_sha256, input_sha256 = compare_stream(
                    process.stdout,
                    queued_groups(groups),
                    case["api"],
                    tuple(case["shape"]),
                    case["direction"],
                    case["batch"],
                )
                if process.stdout.read(1):
                    raise ValueError("capture emitted bytes beyond the expected binary output")
            finally:
                stop.set()
                close_quietly(process.stdout)
            returncode = process.wait()
            metric = judged_stats(stats, limits)
            if returncode == 77:
                status = "Skipped"
            elif returncode != 0:
                # A capture that exited non-zero is reported as such even when
                # the bytes it managed to emit compare cleanly; otherwise a
                # crash after a complete write would read as a pass.
                status = "Error"
            else:
                status = "Passed" if metric["passed"] else "Failed"
            result.update(
                {
                    "status": status,
                    "returncode": returncode,
                    "metric": metric,
                    "output_sha256": output_sha256,
                    "input_sha256": input_sha256,
                }
            )
            if returncode != 0:
                result["error"] = f"process exited with code {returncode}"
    except ValueError as error:
        if timed_out.is_set():
            result.update(
                {"status": "Timeout", "error": f"exceeded {timeout}s timeout"}
            )
        else:
            result.update({"status": "Error", "error": str(error)})
    except OSError as error:
        result.update({"status": "Error", "error": str(error)})
    except BaseException:
        if process is not None and process.poll() is None:
            kill_test_process(process, own_session)
            process.wait()
        raise
    finally:
        stop.set()
        if watchdog is not None:
            watchdog.cancel()
        if writer is not None:
            writer.join(timeout=5)
        if process is not None:
            close_quietly(process.stdin)
            close_quietly(process.stdout)
            if process.poll() is None:
                kill_test_process(process, own_session)
                process.wait()
        result["duration"] = time.monotonic() - started
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if line.startswith("[capture-batch] "):
            try:
                fields = dict(item.split("=",1) for item in line.split()[1:])
                result["capture_batch"] = {key:int(value) for key,value in fields.items()}
            except (ValueError,TypeError):
                pass
    if os.environ.get("FLAGFFT_NUMPY_CAPTURE_FULL_BATCH") == "1" and result["status"] == "Passed":
        captured = result.get("capture_batch", {})
        if captured.get("execution") != case["batch"] or captured.get("requested") != case["batch"]:
            result["status"] = "Failed"
            result["error"] = "capture did not verify the requested full batch"
    if implementation == "flagfft":
        result["plan"] = read_plan(log_path)
        if preserve_batch and result["status"] == "Passed":
            if batch_error := capture_batch_error(case, result["plan"]):
                result.update(status="Error", error=batch_error)
        if result["status"] not in ("Error", "Timeout", "Skipped"):
            if path_error := fourstep_path_error(case, result["plan"]):
                result["status"] = "Failed"
                result["error"] = path_error
    if result["status"] in ("Error", "Timeout"):
        detail = tail_text(log_path)
        if detail:
            result["error"] = f"{result.get('error', result['status'])}: {detail}"
    return result


def pending_accuracy() -> dict:
    return {"status": "NotFound", "reference": "numpy.fft", "plan": None}


def run_accuracy_case(
    case: dict,
    capture_bin: Path,
    output_dir: Path,
    gpu_id: int | None,
    timeout: int,
    scratch_dir: Path,
    backend: str = "cuda",
) -> dict:
    """Run one accuracy case without materializing its input or output.

    The input is regenerated batch group by batch group as the capture consumes
    it, and the native output is streamed back and compared group by group.
    Only the JSON results and the per-operator log survive in `output_dir`;
    `scratch_dir` holds nothing but the capture's own console logs.
    """
    op_dir = output_dir / case["op_id"]
    op_dir.mkdir(parents=True, exist_ok=True)
    case_scratch = scratch_dir / "accuracy" / case["op_id"] / case["case_id"]
    case_scratch.mkdir(parents=True, exist_ok=True)
    reference_skip_reason = case.get("skip_reason") if backend == "npu" else None
    record = {
        "format_version": FORMAT_VERSION,
        **case,
        "accuracy": pending_accuracy(),
        "platform_accuracy": (
            {
                "status": "Skipped",
                "reference": ENV_INFO.get("reference_library", "SiP FFT (CANN)"),
                "plan": None,
                "skip_reason": reference_skip_reason,
                "error": reference_skip_reason,
            }
            if reference_skip_reason
            else pending_accuracy()
        ),
    }
    started = time.monotonic()
    try:
        # The input is a pure function of these, so recording the seed and the
        # dtype is enough to reproduce it byte for byte.
        record.update(
            {
                "seed": accuracy_seed(
                    case["api"], product(tuple(case["shape"])), case["batch"]
                ),
                "input_dtype": str(raw_dtype(case["api"], is_input=True)),
                "numpy_dtype": str(numpy_reference_dtype(case["api"])),
            }
        )

        implementations = [("flagfft", "accuracy")]
        if not reference_skip_reason:
            implementations.append(("platform", "platform_accuracy"))
        for implementation, field in implementations:
            record[field] = run_accuracy_capture(
                case,
                capture_bin,
                case_scratch,
                implementation,
                gpu_id,
                timeout,
                preserve_batch=backend == "npu",
            )
    except Exception as error:
        for field in ("accuracy", "platform_accuracy"):
            if record[field]["status"] == "NotFound":
                record[field] = {"status": "Error", "error": repr(error), "plan": None}
    finally:
        record["duration"] = time.monotonic() - started
    return record


def parse_perf_result(
    output: str, case: dict | None = None, backend: str | None = None
) -> dict:
    decoder = json.JSONDecoder()
    data = None
    for index, char in enumerate(output):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(output[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "cases" in candidate:
            data = candidate
            break
    if not data or not data.get("cases"):
        return {
            "status": "Error",
            "error": "no benchmark cases in output",
            "plan": None,
        }
    raw_case = data["cases"][0]
    timing = raw_case.get("timing", {})
    ff = timing.get("flagfft_median_ms", 0)
    ref = timing.get("ref_median_ms", 0)
    speedup = timing.get("speedup", 0)
    finite_positive = lambda value: (
        isinstance(value, (int, float)) and math.isfinite(value) and value > 0
    )
    valid = all(finite_positive(value) for value in (ff, ref, speedup))
    return {
        "status": "Passed" if valid else "Failed",
        "flagfft_median_ms": ff,
        "ref_median_ms": ref,
        "speedup": speedup,
        "reference_available": True,
        "plan": raw_case.get("plan_description"),
    }


def run_logged_command(
    command: list[str], timeout: int, gpu_id: int | None, cwd: Path, log_path: Path
) -> dict:
    """Run a command with both streams captured to one scratch log file."""
    started = time.monotonic()
    result: dict[str, Any] = {"command": command, "log_file": str(log_path)}
    process = None
    own_session = gpu_id is not None
    try:
        with log_path.open("wb") as log_stream:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=capture_env(gpu_id),
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                start_new_session=own_session,
            )
            returncode = process.wait(timeout=timeout)
        result.update(
            {
                "status": (
                    "Completed"
                    if returncode == 0
                    else ("Skipped" if returncode == 77 else "Error")
                ),
                "returncode": returncode,
            }
        )
        if returncode != 0:
            result["error"] = f"process exited with code {returncode}"
    except subprocess.TimeoutExpired:
        kill_test_process(process, own_session)
        process.wait()
        result.update({"status": "Timeout", "error": f"exceeded {timeout}s timeout"})
    except OSError as error:
        result.update({"status": "Error", "error": str(error)})
    except BaseException:
        if process is not None and process.poll() is None:
            kill_test_process(process, own_session)
            process.wait()
        raise
    finally:
        result["duration"] = time.monotonic() - started
    if result["status"] in ("Error", "Timeout"):
        detail = tail_text(log_path)
        if detail:
            result["error"] = f"{result.get('error', result['status'])}: {detail}"
    return result


def run_performance_case(
    case: dict,
    build_dir: Path,
    output_dir: Path,
    gpu_id: int | None,
    timeout: int,
    warmup: int,
    iters: int,
    baseline_valid: bool | None,
    scratch_dir: Path,
    backend: str = "cuda",
) -> dict:
    """Benchmark one case, keeping its console output for the operator log."""
    (output_dir / case["op_id"]).mkdir(parents=True, exist_ok=True)
    case_scratch = scratch_dir / "perf" / case["op_id"] / case["case_id"]
    case_scratch.mkdir(parents=True, exist_ok=True)
    log_path = case_scratch / "bench.log"
    command = build_perf_cmd(case, build_dir, warmup, iters)
    stage = run_logged_command(command, timeout, gpu_id, case_scratch, log_path)
    if stage["status"] == "Completed":
        result = parse_perf_result(log_path.read_text(errors="replace"), case, backend)
        if path_error := fourstep_path_error(case, result.get("plan")):
            result.update({"status": "Failed", "error": path_error})
    else:
        result = {"status": stage["status"], "error": stage.get("error"), "plan": None}
    result.update(
        {
            "duration": stage["duration"],
            "capture": stage,
            "baseline_valid": baseline_valid,
        }
    )
    return {"format_version": FORMAT_VERSION, **case, "performance": result}


def worker_proc(
    gpu_id: int,
    work_queue,
    display_queue,
    capture_bin: Path,
    build_dir: Path,
    output_dir: Path,
    scratch_dir: Path,
    args,
) -> None:
    def stop_worker(signum, frame):
        raise SystemExit(130)

    signal.signal(signal.SIGTERM, stop_worker)
    signal.signal(signal.SIGINT, stop_worker)
    backend = detect_backend(build_dir)
    while True:
        job = work_queue.get()
        if job is None:
            break
        baseline_valid = None if args.performance_only else True
        for case in job["accuracy_cases"] if not args.performance_only else []:
            record = run_accuracy_case(
                case,
                capture_bin,
                output_dir,
                gpu_id,
                args.timeout,
                scratch_dir,
                backend,
            )
            if backend != "npu":
                baseline_valid = (
                    baseline_valid and record["platform_accuracy"]["status"] == "Passed"
                )
            display_queue.put(
                {
                    **case,
                    "gpu": gpu_id,
                    "phase": "accuracy",
                    "status": record["accuracy"]["status"],
                    "duration": record["duration"],
                    "result": record["accuracy"],
                    "platform_result": record["platform_accuracy"],
                }
            )
        if not args.accuracy_only and not job["performance_case"].get("skip_reason"):
            case = job["performance_case"]
            try:
                record = run_performance_case(
                    case,
                    build_dir,
                    output_dir,
                    gpu_id,
                    args.timeout,
                    args.warmup,
                    args.iters,
                    baseline_valid,
                    scratch_dir,
                    backend,
                )
                result = record["performance"]
            except Exception as error:
                result = {"status": "Error", "error": repr(error), "plan": None}
            display_queue.put(
                {
                    **case,
                    "gpu": gpu_id,
                    "phase": "performance",
                    "status": result["status"],
                    "duration": result.get("duration", 0),
                    "result": result,
                }
            )


def policy_skip_message(case: dict, phase: str) -> dict:
    """Create a report/CSV message for a case excluded by backend policy."""
    if phase == "performance":
        # Timing identities have no accuracy scale. Keep the skip on the same
        # key as the pre-created performance row instead of adding a duplicate.
        case = {key: value for key, value in case.items() if key != "scale"}
        case["case_id"] = case_name(case, performance=True)
    reason = case.get("skip_reason", "unsupported by backend policy")
    reference = ENV_INFO.get("reference_library", "unknown")
    result = {
        "status": "Skipped",
        "reference": (reference if phase == "performance" else "numpy.fft"),
        "plan": None,
        "skip_reason": reason,
        "error": reason,
    }
    message = {
        **case,
        "gpu": None,
        "phase": phase,
        "status": "Skipped",
        "duration": 0.0,
        "result": result,
    }
    if phase == "accuracy":
        message["platform_result"] = {
            "status": "Skipped",
            "reference": reference,
            "plan": None,
            "skip_reason": reason,
            "error": reason,
        }
    return message


def aggregate_results(
    raw_results: list[dict],
    ops: list[dict],
    cases: list[dict] | None = None,
    run_accuracy: bool = True,
    run_performance: bool = True,
    skipped_op_ids: set[str] | None = None,
    skip_reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Judge all expected cases; a missing worker result cannot become Passed."""
    op_results = {}
    skipped_op_ids = skipped_op_ids or set()
    skip_reasons = skip_reasons or {}
    phases = ("accuracy", "platform_accuracy", "performance")
    for op in ops:
        op_results[op["id"]] = {}
        for phase in phases:
            enabled = run_performance if phase == "performance" else run_accuracy
            policy_skipped = op["id"] in skipped_op_ids and enabled
            skip_reason = skip_reasons.get(op["id"], "unsupported by backend policy")
            expected = (
                performance_cases(cases or [])
                if phase == "performance"
                else cases or []
            )
            entries = {}
            for case in expected:
                if case["op_id"] != op["id"]:
                    continue
                entry = {**case, "status": "NotFound", "plan": None}
                if case.get("skip_reason") and phase in (
                    "platform_accuracy",
                    "performance",
                ):
                    entry.update(
                        {
                            "status": "Skipped",
                            "skip_reason": case["skip_reason"],
                            "error": case["skip_reason"],
                        }
                    )
                entries[case["case_id"]] = entry
            op_results[op["id"]][phase] = {
                "status": (
                    "Skipped"
                    if policy_skipped
                    else ("NotFound" if enabled else "NotRun")
                ),
                "reference": (
                    ENV_INFO.get("reference_library")
                    if phase == "performance"
                    else "numpy.fft"
                ),
                "total": len(entries),
                "completed": 0,
                "passed": 0,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
                "missing": len(entries),
                "duration": 0,
                "data_file": f"{op['id']}/{phase}_result.json",
                "cases": entries if enabled else {},
                **(
                    {"policy_skipped": True, "skip_reason": skip_reason}
                    if policy_skipped
                    else {}
                ),
                **({"data": {}} if phase == "performance" else {"details": []}),
            }
            if policy_skipped:
                for entry in op_results[op["id"]][phase]["cases"].values():
                    entry.update(
                        {
                            "status": "Skipped",
                            "skip_reason": skip_reason,
                            "error": skip_reason,
                            "plan": None,
                        }
                    )
    for message in raw_results:
        if message.get("op_id") not in op_results:
            continue
        phase = message["phase"]
        fields = [
            ("accuracy", message["result"]),
            ("platform_accuracy", message.get("platform_result", {})),
        ]
        if phase == "performance":
            fields = [("performance", message["result"])]
        for field, result in fields:
            if not result:
                continue
            block = op_results[message["op_id"]][field]
            key = message["case_id"]
            meta = {
                key: message[key]
                for key in (
                    "case_id",
                    "op_id",
                    "op_api",
                    "api",
                    "dtype",
                    "rank",
                    "algorithm",
                    "batch_mode",
                    "shape",
                    "batch",
                    "placement",
                    "direction",
                    "scale",
                    "skip_reason",
                )
                if key in message
            }
            block["cases"][key] = {**meta, **result}
    for op_result in op_results.values():
        for block in op_result.values():
            if block["status"] == "NotRun":
                block.update({"total": 0, "missing": 0})
                continue
            entries = list(block["cases"].values())
            block["total"] = len(entries)
            block["passed"] = sum(entry["status"] == "Passed" for entry in entries)
            block["failed"] = sum(entry["status"] == "Failed" for entry in entries)
            # FlagGems separates assertion failures from execution errors.  The
            # platform report reads both, so keep them apart here; a missing
            # case counts as an error for that report.
            block["errors"] = sum(
                entry["status"] in ("Error", "Timeout") for entry in entries
            )
            block["skipped"] = sum(entry["status"] == "Skipped" for entry in entries)
            block["missing"] = sum(entry["status"] == "NotFound" for entry in entries)
            block["completed"] = block["total"] - block["missing"]
            block["duration"] = sum(entry.get("duration", 0) for entry in entries)
            if block["failed"] or block["errors"]:
                block["status"] = "Failed"
            elif block["missing"]:
                block["status"] = "Incomplete"
            elif block["total"] and block["passed"] == block["total"]:
                block["status"] = "Passed"
            elif (
                block["skipped"]
                and block["passed"] + block["skipped"] == block["total"]
            ):
                # A reference library can support only part of a mixed matrix
                # (for example, SiP's prime-factor limit). Policy-skipped cases
                # are acceptable when every runnable case passed.
                if block["passed"] == 0:
                    block["status"] = "Skipped"
                    block["policy_skipped"] = True
                    block.setdefault(
                        "skip_reason",
                        next(
                            (
                                entry.get("skip_reason")
                                for entry in entries
                                if entry.get("skip_reason")
                            ),
                            "unsupported by backend policy",
                        ),
                    )
                else:
                    block["status"] = "Passed"
                    block["policy_skipped_cases"] = block["skipped"]
        # Preserve the report consumer's existing accuracy.details and
        # performance.data structure alongside the richer per-case records.
        for phase in ("accuracy", "platform_accuracy"):
            block = op_result[phase]
            block["details"] = [
                {
                    "case": entry["case_id"],
                    "status": entry["status"],
                    "message": entry.get("error", "NumPy comparison failed"),
                    "metric": entry.get("metric", {}),
                    "limits": entry.get("limits", {}),
                }
                for entry in block["cases"].values()
                if entry["status"] in ("Failed", "Error", "Timeout")
            ]
        perf = op_result["performance"]
        details = {}
        speeds = []
        for entry in perf["cases"].values():
            if "speedup" not in entry:
                continue
            key = "[" + ",".join(str(n) for n in entry.get("shape", [])) + "]"
            if entry.get("batch", 1) > 1:
                key += f"batch={entry['batch']}"
            key += f"direction={entry.get('direction', 'unknown')}"
            details[key] = {
                "base": entry.get("ref_median_ms", 0),
                "gems": entry.get("flagfft_median_ms", 0),
                "speedup": entry["speedup"],
            }
            if entry["status"] == "Passed" and entry.get("baseline_valid") is not False:
                speeds.append(entry["speedup"])
        if details:
            perf["data"] = {
                "default": {
                    "result": "OK" if perf["status"] == "Passed" else "FAIL",
                    "details": details,
                    "speedup": math.exp(sum(math.log(s) for s in speeds) / len(speeds))
                    if speeds
                    else 0,
                }
            }
    return op_results


def compute_speedup_stats(op_results: dict) -> dict:
    values = [
        case["speedup"]
        for op in op_results.values()
        if op.get("accuracy", {}).get("status", "NotRun") in ("Passed", "NotRun")
        for case in op["performance"]["cases"].values()
        if case.get("status") == "Passed" and case.get("baseline_valid") is not False
    ]
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "geometric_mean_speedup": round(
            math.exp(sum(math.log(value) for value in values) / len(values)), 4
        ),
        "min_speedup": round(min(values), 4),
        "max_speedup": round(max(values), 4),
    }


def flaggems_accuracy_block(block: dict, log_path: Path) -> dict:
    """Reshape one accuracy block into what the acceptance platform parses.

    Field names and the PASS/FAIL rule are copied from
    ref/run_flaggems_test_new.py, which is what the platform's report and
    per-operator parsers were written against.  `data_file` is an extra key
    pointing at the detailed per-case record; unknown keys are ignored.
    """
    passed, failed, skipped = block["passed"], block["failed"], block["skipped"]
    errors = block["errors"] + block["missing"]
    total = passed + failed + skipped
    if failed > 0 or (errors > 0 and total == 0) or passed == 0:
        status = "FAIL"
    else:
        status = "PASS"
    return {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "errors": errors,
        "total": total,
        "status": status,
        "log_path": str(log_path),
        "exit_code": 0 if status == "PASS" else 1,
        "data_file": block.get("data_file"),
    }


def flaggems_performance_rows(block: dict, average: float | None) -> list[dict]:
    """One platform row per performance case, keyed by FlagGems dtype."""
    rows = []
    for case in block["cases"].values():
        row = {
            "func_name": case["case_id"],
            "dtype": case["dtype"],
            "placement": case["placement"],
        }
        row.update({column: "" for column in FLAGFFT_PERFORMANCE_COLUMNS})
        speedup = case.get("speedup")
        dtype_column = case["dtype"].removeprefix("torch.")
        row[dtype_column] = "" if speedup is None else f"{speedup:.6g}"
        row["avg_speedup"] = "" if average is None else f"{average:.6g}"
        rows.append(row)
    return rows


def operator_speedup_stats(block: dict) -> dict:
    values = [
        case["speedup"]
        for case in block["cases"].values()
        if case.get("status") == "Passed"
        and case.get("baseline_valid") is not False
        and case.get("speedup")
    ]
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "geometric_mean_speedup": round(
            math.exp(sum(math.log(value) for value in values) / len(values)), 4
        ),
        "min_speedup": round(min(values), 4),
        "max_speedup": round(max(values), 4),
    }


def write_summary(
    output_path: Path, op_results: dict, config: dict, total_duration: float
) -> dict:
    """Write the platform-facing summary as a flat array.

    ref/run_flaggems_test_new.py is the contract the platform parses for both
    the report and the per-operator results, and it emits a flat array of
    operator entries.  FlagFFT's own metadata rides along on every element.
    """
    output_dir = output_path.parent
    elements = []
    counts = {}
    for phase in ("accuracy", "platform_accuracy", "performance"):
        for status in (
            "Passed",
            "Failed",
            "Incomplete",
            "Skipped",
            "NotRun",
            "NotFound",
        ):
            counts[f"{phase}_{status.lower()}"] = sum(
                op[phase]["status"] == status for op in op_results.values()
            )
    for op_id, result in op_results.items():
        op_dir = output_dir / op_id
        op_dir.mkdir(parents=True, exist_ok=True)
        for phase, details in result.items():
            write_json(op_dir / f"{phase}_result.json", details)
        speedups = operator_speedup_stats(result["performance"])
        accuracy_block = flaggems_accuracy_block(
            result["accuracy"], op_dir / ACCURACY_LOG
        )
        append_log_verdict(
            op_dir, ACCURACY_LOG, accuracy_block, result["accuracy"].get("duration")
        )
        elements.append(
            {
                "operator": op_id,
                "accuracy": accuracy_block,
                "performance": flaggems_performance_rows(
                    result["performance"], speedups.get("geometric_mean_speedup")
                ),
                "platform_accuracy": flaggems_accuracy_block(
                    result["platform_accuracy"], op_dir / ACCURACY_LOG
                ),
                "perf_log_path": str(op_dir / PERF_LOG),
                "format_version": FORMAT_VERSION,
                "env": ENV_INFO,
                "reference": {
                    "implementation": "numpy.fft",
                    "dtype_policy": "float64/complex128 reference; device inputs and outputs retain native dtype",
                    "normalization": "device inverse is unnormalized; NumPy inverse multiplied by product(shape)",
                    "metric": "ctest/flagfft_test.h::error_stats (worst batch rel_l2 and rel_linf)",
                    "constants": ACCURACY_CONSTANTS,
                },
                "config": config,
                "speedup_stats": speedups,
            }
        )
    write_json(output_path, elements)
    pinfo(f"Summary written to {output_path}")
    return {
        "summary": {
            "format_version": FORMAT_VERSION,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "total_ops": len(op_results),
            **counts,
            "total_duration": round(total_duration, 3),
            "speedup_stats": compute_speedup_stats(op_results),
        }
    }


INC_COLUMNS = [
    "format_version",
    "phase",
    "case_id",
    "op_id",
    "op_api",
    "api",
    "dtype",
    "rank",
    "algorithm",
    "batch_mode",
    "shape",
    "batch",
    "placement",
    "direction",
    "scale",
    "status",
    "skip_reason",
    "flagfft_status",
    "platform_status",
    "flagfft_rel_l2",
    "flagfft_rel_linf",
    "platform_rel_l2",
    "platform_rel_linf",
    "limit_rel_l2",
    "limit_rel_linf",
    "flagfft_median_ms",
    "ref_median_ms",
    "speedup",
    "baseline_valid",
    "plan",
    "data_file",
    "duration_s",
    "error",
    "platform_error",
    "backend",
    "written_at",
]


def incremental_row(message: dict) -> dict:
    result = message.get("result", {})
    platform_result = message.get("platform_result", {})
    flag_metric = result.get("metric", {})
    platform_metric = platform_result.get("metric", {})
    limits = result.get("limits", {})
    row = {
        "format_version": FORMAT_VERSION,
        **{
            key: message.get(key, "")
            for key in (
                "phase",
                "case_id",
                "op_id",
                "op_api",
                "api",
                "dtype",
                "rank",
                "algorithm",
                "batch_mode",
                "batch",
                "placement",
                "direction",
                "scale",
            )
        },
        "shape": "x".join(str(n) for n in message.get("shape", [])),
        "status": result.get("status", "Error"),
        "skip_reason": result.get("skip_reason", message.get("skip_reason", "")),
        "flagfft_status": (
            result.get("status", "") if message["phase"] == "accuracy" else ""
        ),
        "platform_status": platform_result.get("status", ""),
        "flagfft_rel_l2": flag_metric.get("rel_l2", ""),
        "flagfft_rel_linf": flag_metric.get("rel_linf", ""),
        "platform_rel_l2": platform_metric.get("rel_l2", ""),
        "platform_rel_linf": platform_metric.get("rel_linf", ""),
        "limit_rel_l2": limits.get("rel_l2", ""),
        "limit_rel_linf": limits.get("rel_linf", ""),
        "flagfft_median_ms": result.get("flagfft_median_ms", ""),
        "ref_median_ms": result.get("ref_median_ms", ""),
        "speedup": result.get("speedup", ""),
        "baseline_valid": result.get("baseline_valid", ""),
        "plan": result.get("plan") or "",
        "data_file": result.get("data_file", ""),
        "duration_s": round(message.get("duration", 0), 3),
        "error": result.get("error", ""),
        "platform_error": platform_result.get("error", ""),
        "backend": ENV_INFO.get("backend", ""),
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    return json_safe(row)


def requested_phases_passed(
    op_results: dict, run_accuracy: bool, run_performance: bool
) -> bool:
    phases = (["accuracy"] if run_accuracy else []) + (
        ["performance"] if run_performance else []
    )
    return bool(op_results) and all(
        op[phase]["status"] == "Passed"
        or (op[phase]["status"] == "Skipped" and op[phase].get("policy_skipped", False))
        for op in op_results.values()
        for phase in phases
    )


def handle_interrupt(signum, frame) -> None:
    global INTERRUPTED
    if not INTERRUPTED:
        INTERRUPTED = True
        pwarn("Interrupted; stopping workers and saving completed results")


def terminate_workers() -> None:
    for worker in WORKER_PROCESSES:
        if worker.is_alive():
            worker.terminate()
    for worker in WORKER_PROCESSES:
        worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)


def read_op_list_file(path: str) -> list[str]:
    return [
        line.split("#", 1)[0].strip()
        for line in Path(path).read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ops", help="Comma-separated IDs from the 30-operator acceptance list"
    )
    parser.add_argument(
        "--op-list-file", help="One operator ID per line; # starts a comment"
    )
    parser.add_argument(
        "--start", help="Start at this operator in operators.yaml order"
    )
    parser.add_argument(
        "--combination",
        default="full",
        help="Group filter: full/all, or comma-separated " + ",".join(GROUPS),
    )
    parser.add_argument(
        "--matrix-file",
        type=Path,
        default=ROOT / "conf" / "test_matrix.yaml",
        help="YAML shape/batch matrix; default conf/test_matrix.yaml (acceptance)",
    )
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs or all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--accuracy-only", action="store_true")
    mode.add_argument("--performance-only", action="store_true")
    parser.add_argument("--build-dir", default=str(ROOT / "build"))
    parser.add_argument("--capture-bin", help="Override build/ctest/numpy_fft_capture")
    parser.add_argument(
        "--capability-report",
        type=Path,
        help="Attach an explicit device-matched probe_capabilities.py report",
    )
    parser.add_argument(
        "--output-dir",
        help="Result directory; default workspace results/<timestamp>_<suite>",
    )
    parser.add_argument(
        "--incremental-csv", help="CSV path; default <output-dir>/incremental.csv"
    )
    parser.add_argument(
        "--scales",
        help="Positive scales, comma-separated, or all; default matrix scales",
    )
    parser.add_argument(
        "--shapes", help="Exact configured shapes, comma-separated, e.g. 256,64x64"
    )
    parser.add_argument(
        "--directions", help="Comma-separated forward,inverse; only legal API directions are selected"
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        help="Select only the first N correctness cases (partial run)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print expanded cases without GPU execution or result files",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=200,
        help="Independent timeout per native implementation",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.timeout <= 0
        or args.iters <= 0
        or args.warmup < 0
        or (args.max_cases is not None and args.max_cases <= 0)
    ):
        parser.error(
            "timeout/iters/max-cases must be positive; warmup must be nonnegative"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    global INTERRUPTED
    args = parse_args(argv)
    init_colors(args.color)
    build_dir = Path(args.build_dir).resolve()
    backend = detect_backend(build_dir)
    ENV_INFO["backend"] = backend
    ops = load_operators(ROOT / "conf" / "operators.yaml")
    matrix_path = args.matrix_file.resolve()
    matrix = load_test_matrix(matrix_path)
    matrix_source = {
        "matrix_file": str(matrix_path),
        "matrix_sha256": hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
    }
    all_ids = {op["id"] for op in ops}
    selected = None
    if args.ops:
        selected = {part.strip() for part in args.ops.split(",") if part.strip()}
    if args.op_list_file:
        file_ids = set(read_op_list_file(args.op_list_file))
        selected = file_ids if selected is None else selected & file_ids
    if selected is not None:
        unknown = selected - all_ids
        if unknown:
            raise ValueError(f"unknown operator IDs: {', '.join(sorted(unknown))}")
        ops = [op for op in ops if op["id"] in selected]
    if args.start:
        ids = [op["id"] for op in ops]
        if args.start not in ids:
            raise ValueError(f"start operator not selected: {args.start}")
        ops = ops[ids.index(args.start) :]
    combinations = resolve_combination_names(args.combination)
    directions = None
    if args.directions is not None:
        directions = {part.strip() for part in args.directions.split(",") if part.strip()}
        if not directions or directions - {"forward", "inverse"}:
            raise ValueError("--directions must select forward and/or inverse")
    expanded_cases = expand_test_cases(
        ops, matrix, args.combination, args.scales, parse_shape_filter(args.shapes), directions
    )
    if directions is not None and not expanded_cases:
        raise ValueError("no cases match the selected operators, shapes, scales and directions")
    expanded_cases, omitted_dtypes = filter_unsupported_dtypes(ops, expanded_cases, backend)
    case_reasons = {
        case["case_id"]: case_skip_reason(case, backend)
        for case in expanded_cases
        if case_skip_reason(case, backend) is not None
    }
    # Reference-library limits do not prevent FlagFFT itself from being
    # checked against NumPy.  They suppress only the platform comparison and
    # the corresponding performance row. Unsupported precision cases were
    # removed above and are not represented as skipped tests or totals.
    runnable_cases = list(expanded_cases)
    if args.max_cases is not None:
        runnable_case_ids = {
            case["case_id"] for case in runnable_cases[: args.max_cases]
        }
    else:
        runnable_case_ids = {case["case_id"] for case in runnable_cases}
    all_cases = []
    for case in expanded_cases:
        if case["case_id"] in runnable_case_ids:
            if case["case_id"] in case_reasons:
                all_cases.append({**case, "skip_reason": case_reasons[case["case_id"]]})
            else:
                all_cases.append(case)
    cases = list(all_cases)
    skipped_cases = []
    reference_skipped_cases = [case for case in cases if case.get("skip_reason")]
    active_ids = {case["op_id"] for case in all_cases}
    ops = [op for op in ops if op["id"] in active_ids]
    omitted_dtypes = {op_id: reason for op_id, reason in omitted_dtypes.items() if op_id in active_ids}
    if not all_cases:
        raise ValueError("no test cases selected")
    perf_cases = performance_cases(all_cases)
    pinfo(
        f"Expanded {len(all_cases)} accuracy cases and {len(perf_cases)} performance cases "
        f"from {len(ops)} operators"
    )
    if omitted_dtypes:
        pwarn(f"Backend {backend} omitted FP64 from {len(omitted_dtypes)} operators; it is not counted")
    if reference_skipped_cases:
        pwarn(
            f"Reference library policy skipped {len(reference_skipped_cases)} "
            "platform/performance cases; FlagFFT accuracy still runs"
        )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "backend": backend,
                    **matrix_source,
                    "test_matrix": matrix,
                    "operators": [op["id"] for op in ops],
                    "omitted_dtypes": omitted_dtypes,
                    "cases": all_cases,
                    "performance_cases": perf_cases,
                },
                indent=2,
            )
        )
        return 0
    capture_bin = (
        Path(args.capture_bin).resolve()
        if args.capture_bin
        else build_dir / "ctest" / "numpy_fft_capture"
    )
    if not args.performance_only and not capture_bin.is_file():
        raise ValueError(
            f"capture executable not found: {capture_bin}; build with FLAGFFT_BUILD_TESTS=ON"
        )
    if not args.accuracy_only and not (build_dir / "flagfft-cli").is_file():
        raise ValueError(f"benchmark executable not found: {build_dir / 'flagfft-cli'}")
    probe_env(build_dir, None if args.gpus == "all" else int(args.gpus.split(",")[0]))
    if args.capability_report:
        capabilities = json.loads(args.capability_report.read_text())
        probed_device = capabilities.get("device", {})
        current_device = ENV_INFO.get("device", {})
        for field in ("backend", "device_arch", "warp_size", "max_threads_per_block"):
            if (
                field not in current_device
                or probed_device.get(field) != current_device[field]
            ):
                raise ValueError(
                    f"capability report does not match selected device: {field}"
                )
        ENV_INFO["capabilities"] = capabilities
    if args.gpus == "all":
        count = ENV_INFO.get("torch", {}).get("device_count", 0)
        if not count:
            raise ValueError("cannot discover GPUs; specify --gpus explicitly")
        gpu_ids = list(range(count))
    else:
        gpu_ids = [int(part.strip()) for part in args.gpus.split(",")]
    if (
        not gpu_ids
        or any(gpu < 0 for gpu in gpu_ids)
        or len(set(gpu_ids)) != len(gpu_ids)
    ):
        raise ValueError("GPU IDs must be distinct nonnegative integers")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (
            ROOT.parent
            / "results"
            / (
                datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
                + (
                    "_generalization30"
                    if matrix.get("profile") == "generalization"
                    else "_acceptance30"
                )
            )
        )
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"result directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (
        Path(args.incremental_csv).resolve()
        if args.incremental_csv
        else output_dir / "incremental.csv"
    )
    if csv_path.exists():
        raise ValueError(f"incremental CSV already exists: {csv_path}")
    config = {
        **matrix_source,
        "ops": [op["id"] for op in ops],
        "omitted_dtypes": omitted_dtypes,
        "combinations": combinations,
        "gpus": gpu_ids,
        "accuracy_only": args.accuracy_only,
        "performance_only": args.performance_only,
        "scales": parse_scales(args.scales, matrix.get("scales", [1.0])),
        "shapes": args.shapes,
        "directions": sorted(directions) if directions is not None else None,
        "max_cases": args.max_cases,
        "timeout": args.timeout,
        "warmup": args.warmup,
        "iters": args.iters,
        "build_dir": str(build_dir),
        "capture_bin": str(capture_bin),
        "test_matrix": matrix,
        "incremental_csv": str(csv_path),
    }
    write_json(
        output_dir / "manifest.json",
        {
            "format_version": FORMAT_VERSION,
            "env": ENV_INFO,
            "config": config,
            "operators": ops,
            "cases": all_cases,
            "performance_cases": perf_cases,
        },
    )
    # Keep a job for every selected accuracy case.  A reference-library
    # limitation suppresses only its platform/performance phases, while
    # FlagFFT still needs to run the NumPy accuracy check.  Such cases are
    # therefore absent from runnable_perf_cases but must not cause a lookup
    # failure when their accuracy case is attached below.
    # Keep the performance case canonical (without the accuracy scale suffix),
    # while still creating a job for every accuracy case.  The latter is
    # required for reference-library skips: FlagFFT accuracy still runs even
    # when the corresponding platform/performance case is suppressed.
    performance_by_name = {case["case_id"]: case for case in performance_cases(cases)}
    jobs = {
        key: {"performance_case": case, "accuracy_cases": []}
        for key, case in performance_by_name.items()
    }
    for case in cases:
        key = case_name(case, performance=True)
        jobs[key]["accuracy_cases"].append(case)
    # Spawn avoids forking an initialized CUDA/PyTorch runtime.
    context = multiprocessing.get_context("spawn")
    work_queue = context.Queue()
    display_queue = context.Queue()
    for job in jobs.values():
        work_queue.put(job)
    for _ in gpu_ids:
        work_queue.put(None)
    INTERRUPTED = False
    WORKER_PROCESSES.clear()
    signal.signal(signal.SIGINT, handle_interrupt)
    signal.signal(signal.SIGTERM, handle_interrupt)
    started = time.monotonic()
    messages = []
    total = (0 if args.performance_only else len(all_cases)) + (
        0 if args.accuracy_only else len(perf_cases)
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(tempfile.mkdtemp(prefix="flagfft-acceptance-"))
    try:
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=INC_COLUMNS)
            writer.writeheader()
            stream.flush()
            for gpu_id in gpu_ids:
                worker = context.Process(
                    target=worker_proc,
                    args=(
                        gpu_id,
                        work_queue,
                        display_queue,
                        capture_bin,
                        build_dir,
                        output_dir,
                        scratch_root,
                        args,
                    ),
                )
                worker.start()
                WORKER_PROCESSES.append(worker)

            def record(message):
                messages.append(message)
                writer.writerow(incremental_row(message))
                stream.flush()
                op_dir = output_dir / message["op_id"]
                if message["phase"] == "performance":
                    append_operator_log(
                        op_dir,
                        PERF_LOG,
                        message["case_id"],
                        "performance",
                        log_scratch(message),
                    )
                else:
                    append_operator_log(
                        op_dir,
                        ACCURACY_LOG,
                        message["case_id"],
                        "flagfft",
                        log_scratch(message),
                    )
                    append_operator_log(
                        op_dir,
                        ACCURACY_LOG,
                        message["case_id"],
                        "platform",
                        (message.get("platform_result") or {})
                        .get("capture", {})
                        .get("log_file"),
                    )
                extra = (
                    f", platform={message['platform_result']['status']}"
                    if "platform_result" in message
                    else ""
                )
                pinfo(
                    f"[{len(messages)}/{total}] GPU {message['gpu']} {message['phase']} "
                    f"{message['case_id']}: {message['status']}{extra}"
                )

            try:
                while any(worker.is_alive() for worker in WORKER_PROCESSES):
                    if INTERRUPTED:
                        terminate_workers()
                        break
                    try:
                        record(display_queue.get(timeout=0.2))
                    except queue.Empty:
                        pass
                # Process joins flush multiprocessing queue feeder threads first.
                for worker in WORKER_PROCESSES:
                    worker.join(timeout=5)
                while True:
                    try:
                        record(display_queue.get(timeout=0.2))
                    except queue.Empty:
                        break
            finally:
                if any(worker.is_alive() for worker in WORKER_PROCESSES):
                    terminate_workers()
            for case in skipped_cases:
                if not args.performance_only:
                    message = policy_skip_message(case, "accuracy")
                    messages.append(message)
                    writer.writerow(incremental_row(message))
                    stream.flush()
            for case in performance_cases(reference_skipped_cases):
                if not args.accuracy_only:
                    message = policy_skip_message(case, "performance")
                    messages.append(message)
                    writer.writerow(incremental_row(message))
                    stream.flush()
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)
    results = aggregate_results(
        messages,
        ops,
        all_cases,
        not args.performance_only,
        not args.accuracy_only,
    )
    config["interrupted"] = INTERRUPTED
    config["worker_exitcodes"] = [worker.exitcode for worker in WORKER_PROCESSES]
    summary = write_summary(
        output_dir / "summary.json", results, config, time.monotonic() - started
    )
    pinfo(json.dumps(summary["summary"]))
    if INTERRUPTED:
        return 130
    return (
        0
        if requested_phases_passed(
            results, not args.performance_only, not args.accuracy_only
        )
        else 1
    )


def cli() -> int:
    try:
        return main()
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        perror(str(error))
        return 2


if __name__ == "__main__":
    sys.exit(cli())
