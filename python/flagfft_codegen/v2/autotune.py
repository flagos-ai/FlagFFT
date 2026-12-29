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

"""Persistent results for validated, capability-driven V2 autotuning."""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import asdict, fields
import fcntl
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from ..artifacts import write_text_atomic
from .capabilities import HardwareCapabilities
from .config import OptimizationConfig, TransformSpec, validate_config

_SCHEMA_VERSION = 2
_FAILURES = {"compile_error", "launch_error", "accuracy_error", "budget_exceeded"}


def autotune_mode_from_env() -> str:
    mode = os.environ.get("FLAGFFT_V2_AUTOTUNE", "off")
    if mode not in ("off", "cache", "online"):
        raise ValueError("FLAGFFT_V2_AUTOTUNE must be off, cache, or online")
    return mode


def autotune_limits_from_env() -> tuple[int, float | None]:
    raw_count = os.environ.get("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES", "8")
    if not raw_count.isascii() or not raw_count.isdecimal() or not 1 <= int(raw_count) <= 32:
        raise ValueError("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES must be an integer in [1, 32]")
    raw_budget = os.environ.get("FLAGFFT_V2_AUTOTUNE_BUDGET_MS")
    if raw_budget is None:
        return int(raw_count), None
    try:
        budget = float(raw_budget)
    except ValueError:
        budget = math.nan
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("FLAGFFT_V2_AUTOTUNE_BUDGET_MS must be a finite positive number")
    return int(raw_count), budget


def generator_digest() -> str:
    digest = hashlib.sha256()
    directory = Path(__file__).resolve().parent
    for name in ("capabilities.py", "config.py", "generator.py", "prime.py", "primitives.py", "vector_axis.py"):
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        digest.update((directory / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def compiler_version() -> str:
    try:
        # Keep compiler diagnostics out of the codegen CLI's JSON output.
        with redirect_stdout(sys.stderr):
            import triton
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            return "host"
        raise
    return str(triton.__version__)


def autotune_identity(caps: HardwareCapabilities, spec: TransformSpec, mode: str) -> dict[str, Any]:
    canonical_spec = json.loads(json.dumps(asdict(spec)))
    for key in ("coalesced_fourstep", "segmented_fourstep_row", "vector_axis_fft", "vector_axis_planar"):
        if not canonical_spec[key]:
            del canonical_spec[key]
    return {
        "caps_fingerprint": caps.fingerprint,
        "compiler_version": compiler_version(),
        "generator_digest": generator_digest(),
        "mode": mode,
        "spec": canonical_spec,
    }


def autotune_cache_path(out_dir: str | Path, caps: HardwareCapabilities) -> Path:
    return Path(out_dir) / "v2_autotune" / f"{caps.fingerprint}.json"


def _key(identity: dict[str, Any]) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _entries(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return {}
    if isinstance(payload, dict) and payload.get("schema_version") == _SCHEMA_VERSION:
        if isinstance(payload.get("entries"), dict):
            return payload["entries"]
    return {}


def load_autotuned_config(
    out_dir: str | Path, caps: HardwareCapabilities, spec: TransformSpec, mode: str,
    *, identity: dict[str, Any] | None = None,
) -> OptimizationConfig | None:
    if identity is None:
        identity = autotune_identity(caps, spec, mode)
    entry = _entries(autotune_cache_path(out_dir, caps)).get(_key(identity))
    if not isinstance(entry, dict) or entry.get("identity") != identity:
        return None
    raw = entry.get("config")
    optional = {"stage_radices", "prime_digit_order", "packed_smem", "stripe_output", "packed_register_exchange", "linear_smem"}
    required = {field.name for field in fields(OptimizationConfig)} - optional
    if not isinstance(raw, dict) or not required <= raw.keys() <= required | optional:
        return None
    try:
        cfg = OptimizationConfig(**raw)
        validate_config(caps, spec, cfg)
        if cfg.fingerprint == entry.get("config_fingerprint"):
            return cfg
    except (TypeError, ValueError):
        pass
    return None


def save_autotuned_config(
    out_dir: str | Path, caps: HardwareCapabilities, spec: TransformSpec, mode: str,
    cfg: OptimizationConfig | None, *, evaluations: list[dict[str, Any]],
    expected_identity: dict[str, Any] | None = None,
) -> Path:
    identity = autotune_identity(caps, spec, mode)
    if expected_identity is not None and expected_identity != identity:
        raise ValueError("Autotune fingerprint changed during evaluation")
    if any(row.get("status") not in {"ok", *_FAILURES} for row in evaluations):
        raise ValueError("invalid autotune evaluation status")
    if cfg is not None:
        validate_config(caps, spec, cfg)
        if not any(row.get("config") == cfg.to_dict() and row.get("status") == "ok"
                   and isinstance(row.get("ms"), (int, float))
                   and math.isfinite(row["ms"]) and row["ms"] > 0 for row in evaluations):
            raise ValueError("autotune winner was not validated and timed")
    path = autotune_cache_path(out_dir, caps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = _entries(path)
        entries[_key(identity)] = {
            "identity": identity,
            "config": cfg.to_dict() if cfg is not None else None,
            "config_fingerprint": cfg.fingerprint if cfg is not None else None,
            "evaluations": evaluations,
        }
        write_text_atomic(path, json.dumps(
            {"schema_version": _SCHEMA_VERSION, "entries": entries}, indent=2, sort_keys=True,
            allow_nan=False,
        ) + "\n")
    return path
