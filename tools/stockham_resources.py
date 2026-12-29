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


"""Read code object notes and launch-time storage for offline plan selection."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Iterable, Protocol


def parse_kernel_notes(text: str, name: str) -> dict[str, int]:
    """The compiler emits one named entry per code object. Reject ambiguous evidence."""
    names = re.findall(r"^\s*\.name:\s*['\"]?([\w.$]+)", text, re.M)
    if names != [name]:
        raise ValueError(f"expected one kernel named {name}, got {names}")
    fields = ("vgpr_count", "sgpr_count", "private_segment_fixed_size", "group_segment_fixed_size",
              "sgpr_spill_count", "vgpr_spill_count", "wavefront_size")
    result = {}
    for field in fields:
        matches = re.findall(rf"^\s*\.{field}:\s*(\d+)\s*$", text, re.M)
        if len(matches) != 1:
            raise ValueError(f"missing or duplicate {field} in {name}")
        result[field] = int(matches[0])
    return result


def read_resources(binary: Path, llvm_bin: Path) -> dict:
    meta = json.loads(binary.with_suffix(".json").read_text())
    name = meta["name"]
    notes = subprocess.check_output([llvm_bin / "llvm-readelf", "--notes", binary], text=True)
    info = parse_kernel_notes(notes, name)
    asm = subprocess.check_output(
        [llvm_bin / "llvm-objdump", "-d", f"--mcpu={meta['target']['arch']}", binary], text=True,
    )
    opcodes = re.findall(r"^\s*([a-z][a-z_0-9]*)\s", asm, re.M)
    if not opcodes or not info["wavefront_size"] == meta["warp_size"]:
        raise ValueError(f"unrecognized instruction listing or wave size for {name}")
    info.update(
        kernel=name, code_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        threads=meta["num_warps"] * meta["warp_size"], dynamic_lds=meta["shared"],
        lds_bytes=meta["shared"] + info["group_segment_fixed_size"],
        barriers=opcodes.count("s_barrier"), waves_per_eu=meta.get("waves_per_eu"),
        **{op: opcodes.count(op) for op in ("global_load_dwordx2", "global_load_dwordx4",
                                            "global_store_dwordx2", "global_store_dwordx4")},
    )
    return info


def plan_cost(kernels: list[dict], limits: dict) -> tuple[int, int, int, int]:
    """Filter spills, then rank by per-lane budget tiers and local-storage pressure.

    The register allowance is a scheduling budget, not a physical SIMD file
    size. Avoid estimating achieved occupancy from an unknown allocation unit.
    """
    if not kernels:
        raise ValueError("no compiled kernels")
    tiers, peak_bytes, scalar, barriers = 0, 0, 0, 0
    for kernel in kernels:
        if any(kernel[key] for key in ("private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count")):
            raise ValueError(f"private allocation or spill in {kernel['kernel']}")
        if (kernel["wavefront_size"] != limits["warp_size"]
                or not 0 < kernel["threads"] <= limits["max_threads_per_block"]
                or not 0 <= kernel["lds_bytes"] <= limits["max_shared_memory_bytes"]):
            raise ValueError(f"launch exceeds target limits in {kernel['kernel']}")
        budget = limits["register_file_bytes_per_thread"]
        tiers += (4 * kernel["vgpr_count"] + budget - 1) // budget
        peak_bytes = max(peak_bytes, kernel["lds_bytes"])
        scalar += kernel["sgpr_count"]
        barriers += kernel["barriers"]
    return tiers, peak_bytes, scalar, barriers


def execution_kernels(description: str, direction: str) -> list[tuple[str, int]]:
    """Collect the kernels actually described for this direction, including fixed boundaries."""
    heading = f"-- {direction.capitalize()} execution --"
    if heading not in description:
        raise ValueError(f"missing {heading}")
    section = description.split(heading, 1)[1].split("\n-- ", 1)[0]
    kernels = re.findall(r"\bkernel=(\w+),[^\n]*?\bwarps=(\d+)", section)
    if not kernels or len(kernels) != section.count("kernel="):
        raise ValueError("incomplete kernel descriptions")
    return [(name, int(warps)) for name, warps in kernels]


class ResourceUnavailable(RuntimeError):
    """No reader or toolchain. Missing evidence must never certify zero spill."""


class ResourceReader(Protocol):
    """One compiler format per search. Readers also own their resource model."""

    def binaries(self, cache: Path, name: str) -> Iterable[Path]: ...
    def inspect(self, binary: Path) -> dict: ...
    def cost(self, kernels: list[dict], limits: dict) -> tuple[int, ...]: ...


class HsacoReader:
    def __init__(self, llvm_bin: Path):
        self.llvm_bin = llvm_bin

    def binaries(self, cache: Path, name: str):
        return cache.glob(f"*/{name}.hsaco")

    def inspect(self, binary: Path):
        try:
            return read_resources(binary, self.llvm_bin)
        except FileNotFoundError as exc:
            if Path(exc.filename).name not in ("llvm-readelf", "llvm-objdump"):
                raise ValueError(f"incomplete compiler artifact for {binary}") from exc
            raise ResourceUnavailable(str(exc)) from exc
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"cannot inspect {binary}") from exc

    cost = staticmethod(plan_cost)


class ResourceIndex:
    """Resolve launch names and widths in an isolated per-search compiler cache."""

    def __init__(self, cache: Path, llvm_bin: Path | None = None, *, reader: ResourceReader | None = None):
        self.cache = cache
        self.reader = reader if reader is not None else (HsacoReader(llvm_bin) if llvm_bin else None)
        self.records = {}

    def resolve(self, name: str, warps: int) -> dict:
        if self.reader is None:
            raise ResourceUnavailable("no compiler resource reader configured")
        binaries = list(self.reader.binaries(self.cache, name))
        if not binaries:
            raise ResourceUnavailable(f"no supported binary for {name}")
        matches = {}
        for binary in binaries:
            if binary not in self.records:
                self.records[binary] = self.reader.inspect(binary)
            record = self.records[binary]
            if record["kernel"] == name and record["threads"] == warps * record["wavefront_size"]:
                matches[(record["code_sha256"], record["dynamic_lds"])] = record
        if len(matches) != 1:
            raise ValueError(f"expected one code object for {name} with {warps} waves, got {len(matches)}")
        return next(iter(matches.values()))

    def cost(self, kernels: list[dict], limits: dict):
        if self.reader is None:
            raise ResourceUnavailable("no compiler resource reader configured")
        return self.reader.cost(kernels, limits)
