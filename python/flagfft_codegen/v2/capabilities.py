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
backend names. Device JSON supplies the hardware facts and any standalone
compiler selector.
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
    probing_local_exchange: bool = False
    supports_smem_swizzle: bool = True
    supports_matrix_unit: bool = False

    # Pipeline defaults
    preferred_num_stages: int = 1

    # Opaque identity forwarded only to compiler / cache keys (never branched on)
    target_triple: str = "generic:0:32"
    facts_source: str = "driver_query"
    standalone_compile_backend: str | None = None

    # Qualification of cross-plane grouped stores is independent of 2-D
    # SMEM, transcendental instructions and the subgroup gather operation.
    supports_grouped_volume_exchange: bool = False
    # Some compilers qualify one transaction width for successive
    # cross-wave exchanges. Zero leaves the choice to the tile planner.
    multistage_volume_group_bytes: int = 0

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
        width = self.multistage_volume_group_bytes
        if width < 0 or width & (width - 1):
            raise ValueError("multistage volume group width must be zero or a power of two")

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
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:20]

    def to_dict(self) -> dict[str, Any]:
        facts = asdict(self)
        if not self.probing_local_exchange:
            del facts["probing_local_exchange"]
        if not self.multistage_volume_group_bytes:
            del facts["multistage_volume_group_bytes"]
        return facts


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
    "supports_grouped_volume_exchange": False,
    "supports_matrix_unit": False,
    "preferred_num_stages": 1,
}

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

    Missing fields use conservative generic defaults.
    """
    raw_backend = str(device.get("backend") or "generic").lower()
    defaults = dict(_GENERIC_DEFAULTS)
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
        "probing_local_exchange",
        "supports_smem_swizzle",
        "supports_grouped_volume_exchange",
        "multistage_volume_group_bytes",
        "supports_matrix_unit",
        "preferred_num_stages",
    ):
        if key in device and device[key] is not None:
            defaults[key] = device[key]

    defaults["standalone_compile_backend"] = device.get("standalone_compile_backend")
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                defaults[key] = value

    arch = str(device.get("device_arch") or "0")
    target_triple = str(
        device.get("target_triple") or f"{raw_backend}:{arch}:{defaults['warp_size']}"
    )
    defaults["target_triple"] = target_triple
    defaults["facts_source"] = facts_source
    return HardwareCapabilities(**defaults)
