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

"""Hardware and compiler capability model for the FlagFFT V2 unified generator.

All optimization eligibility and code generation decisions consume numeric and
boolean fields on ``HardwareCapabilities`` rather than branching on vendor or
backend names.  Only the thin ``capabilities_from_device`` adapter maps probed
device JSON (whose optional driver fields may be null) onto default hardware
facts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class HardwareCapabilities:
    """Pure physical and Triton-compiler capabilities of a target device."""

    # Execution geometry
    warp_size: int = 32
    max_threads_per_block: int = 1024
    max_shared_memory_bytes: int = 49152
    register_file_bytes_per_thread: int = 128
    multiprocessor_count: int = 64
    max_launch_blocks: int = 2147483647

    # Precision and Triton primitive support
    supports_fp64: bool = True
    supports_wave_gather: bool = True
    supports_packed_u64_io: bool = True
    supports_fast_trig: bool = False
    supports_tle_smem: bool = False
    supports_smem_swizzle: bool = True
    supports_matrix_unit: bool = False

    # Pipeline defaults
    preferred_num_stages: int = 1

    # Opaque identity forwarded only to compiler / cache keys (never branched on)
    target_triple: str = "generic:0:32"
    facts_source: str = "driver_query"

    def __post_init__(self) -> None:
        if self.warp_size not in (1, 16, 32, 64):
            raise ValueError(f"unsupported warp_size: {self.warp_size}")
        if self.max_threads_per_block < self.warp_size:
            raise ValueError(
                f"max_threads_per_block ({self.max_threads_per_block}) < warp_size ({self.warp_size})"
            )
        if self.max_shared_memory_bytes <= 0:
            raise ValueError(f"invalid max_shared_memory_bytes: {self.max_shared_memory_bytes}")
        if self.register_file_bytes_per_thread <= 0:
            raise ValueError(
                f"invalid register_file_bytes_per_thread: {self.register_file_bytes_per_thread}"
            )
        if self.multiprocessor_count <= 0:
            raise ValueError(f"invalid multiprocessor_count: {self.multiprocessor_count}")
        if self.preferred_num_stages < 1:
            raise ValueError(f"invalid preferred_num_stages: {self.preferred_num_stages}")

    @property
    def is_simt(self) -> bool:
        """True for warp/wavefront SIMT GPUs; False for warp_size==1 vector blocks."""
        return self.warp_size >= 16

    @property
    def max_warps_per_block(self) -> int:
        if not self.is_simt:
            return 1
        return min(16, self.max_threads_per_block // self.warp_size)

    def legal_num_warps(self) -> tuple[int, ...]:
        if not self.is_simt:
            return (1,)
        return tuple(
            w for w in (1, 2, 4, 8, 16) if w * self.warp_size <= self.max_threads_per_block
        )

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:20]

    @property
    def standalone_compile_backend(self) -> str | None:
        backend = self.target_triple.partition(":")[0]
        return _STANDALONE_COMPILE_BACKENDS.get(backend)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Hardware capability defaults used ONLY when driver attributes are unavailable.
# Keeping these isolated in one table means adding a new backend requires at
# most one capability entry (or none if the driver reports all attributes).
_DEFAULT_CAPABILITY_TABLE: dict[str, dict[str, Any]] = {
    "cuda": {
        "warp_size": 32,
        "max_threads_per_block": 1024,
        "max_shared_memory_bytes": 98304,
        "register_file_bytes_per_thread": 256,
        "multiprocessor_count": 108,
        "supports_fp64": True,
        "supports_wave_gather": True,
        "supports_packed_u64_io": True,
        "supports_fast_trig": True,
        "supports_tle_smem": True,
        "supports_smem_swizzle": True,
        "supports_matrix_unit": False,
        "preferred_num_stages": 2,
    },
    "ix": {
        "warp_size": 64,
        "max_threads_per_block": 4096,
        "max_shared_memory_bytes": 65536,
        "register_file_bytes_per_thread": 256,
        "multiprocessor_count": 64,
        # The CoreX Triton path has no qualified FP64 arithmetic.
        "supports_fp64": False,
        "supports_wave_gather": True,
        "supports_packed_u64_io": True,
        "supports_fast_trig": True,
        "supports_tle_smem": True,
        "supports_smem_swizzle": True,
        "supports_matrix_unit": False,
        "preferred_num_stages": 1,
    },
    "hcu": {
        "warp_size": 64,
        "max_threads_per_block": 1024,
        "max_shared_memory_bytes": 65536,
        "register_file_bytes_per_thread": 128,
        "multiprocessor_count": 60,
        "supports_fp64": True,
        "supports_wave_gather": True,
        "supports_packed_u64_io": True,
        "supports_fast_trig": False,
        "supports_tle_smem": True,
        "supports_smem_swizzle": True,
        "supports_matrix_unit": False,
        "preferred_num_stages": 1,
    },
    "maca": {
        "warp_size": 64,
        "max_threads_per_block": 1024,
        "max_shared_memory_bytes": 65536,
        "register_file_bytes_per_thread": 256,
        "multiprocessor_count": 104,
        "supports_fp64": True,
        "supports_wave_gather": False,
        "supports_packed_u64_io": True,
        "supports_fast_trig": False,
        "supports_tle_smem": False,
        "supports_smem_swizzle": True,
        "supports_matrix_unit": False,
        "preferred_num_stages": 1,
    },
    "musa": {
        "warp_size": 32,
        "max_threads_per_block": 1024,
        "max_shared_memory_bytes": 49152,
        "register_file_bytes_per_thread": 128,
        "multiprocessor_count": 64,
        "supports_fp64": True,
        "supports_wave_gather": False,
        "supports_packed_u64_io": True,
        "supports_fast_trig": False,
        "supports_tle_smem": False,
        "supports_smem_swizzle": True,
        "supports_matrix_unit": False,
        "preferred_num_stages": 1,
    },
    "ppu": {
        "warp_size": 32,
        "max_threads_per_block": 1024,
        "max_shared_memory_bytes": 49152,
        "register_file_bytes_per_thread": 128,
        "multiprocessor_count": 64,
        "supports_fp64": True,
        "supports_wave_gather": False,
        "supports_packed_u64_io": True,
        "supports_fast_trig": False,
        "supports_tle_smem": True,
        "supports_smem_swizzle": True,
        "supports_matrix_unit": False,
        "preferred_num_stages": 1,
    },
    "npu": {
        "warp_size": 1,
        "max_threads_per_block": 65535,
        "max_shared_memory_bytes": 196608,
        "register_file_bytes_per_thread": 256,
        "multiprocessor_count": 40,
        "supports_fp64": False,
        "supports_wave_gather": False,
        "supports_packed_u64_io": False,
        "supports_fast_trig": False,
        "supports_tle_smem": False,
        "supports_smem_swizzle": False,
        "supports_matrix_unit": True,
        "preferred_num_stages": 1,
    },
}

_GENERIC_DEFAULTS: dict[str, Any] = {
    "warp_size": 32,
    "max_threads_per_block": 1024,
    "max_shared_memory_bytes": 49152,
    "register_file_bytes_per_thread": 128,
    "multiprocessor_count": 32,
    "supports_fp64": False,
    "supports_wave_gather": False,
    "supports_packed_u64_io": False,
    "supports_fast_trig": False,
    "supports_tle_smem": False,
    "supports_smem_swizzle": False,
    "supports_matrix_unit": False,
    "preferred_num_stages": 1,
}

_STANDALONE_COMPILE_BACKENDS = {"maca": "MACA"}

_BACKEND_ALIASES = {"corex": "ix", "iluvatar": "ix", "metax": "maca", "hygon": "hcu"}


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def capabilities_from_device(
    device: Mapping[str, Any],
    *,
    overrides: Mapping[str, Any] | None = None,
) -> HardwareCapabilities:
    """Build ``HardwareCapabilities`` from driver-queried device JSON.

    Unknown backends fall back to conservative ``_GENERIC_DEFAULTS`` while still
    honoring every numeric attribute reported by the driver.
    """
    raw_backend = str(device.get("backend") or "generic").lower()
    canonical = _BACKEND_ALIASES.get(raw_backend, raw_backend)
    defaults = dict(_DEFAULT_CAPABILITY_TABLE.get(canonical, _GENERIC_DEFAULTS))
    facts_source = str(device.get("source") or "driver_query")

    warp = _positive_int(device.get("warp_size"))
    if warp in (1, 16, 32, 64):
        defaults["warp_size"] = warp
    else:
        facts_source = "capability_default"

    threads = _positive_int(device.get("max_threads_per_block"))
    if threads is not None and threads >= defaults["warp_size"]:
        defaults["max_threads_per_block"] = threads
    else:
        facts_source = "capability_default"

    smem = _positive_int(
        device.get("max_dynamic_shared_memory")
        or device.get("shared_memory_per_block")
        or device.get("max_shared_memory_bytes")
    )
    if smem is not None:
        defaults["max_shared_memory_bytes"] = smem

    mps = _positive_int(device.get("multiprocessor_count"))
    if mps is not None:
        defaults["multiprocessor_count"] = mps

    max_blocks = _positive_int(device.get("max_launch_blocks"))
    if max_blocks is not None:
        defaults["max_launch_blocks"] = max_blocks

    # Optional explicit capability booleans from driver/config JSON
    for key in (
        "register_file_bytes_per_thread",
        "supports_fp64",
        "supports_wave_gather",
        "supports_packed_u64_io",
        "supports_fast_trig",
        "supports_tle_smem",
        "supports_smem_swizzle",
        "supports_matrix_unit",
        "preferred_num_stages",
    ):
        if key in device and device[key] is not None:
            defaults[key] = device[key]

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                defaults[key] = value

    arch = str(device.get("device_arch") or "0")
    target_triple = str(
        device.get("target_triple") or f"{canonical}:{arch}:{defaults['warp_size']}"
    )
    defaults["target_triple"] = target_triple
    defaults["facts_source"] = facts_source
    return HardwareCapabilities(**defaults)
