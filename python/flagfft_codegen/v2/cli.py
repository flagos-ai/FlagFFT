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

"""Standalone CLI for the FlagFFT V2 unified Triton generator.

Invoked by the C++ V2 bridge as ``python3 -m flagfft_codegen.v2.cli``.
Accepts a single JSON specification plus device capability JSON, selects (or
validates explicit) orthogonal optimization switches, writes the deterministic
Triton Python module and metadata JSON atomically, and prints metadata JSON to
stdout.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ..artifacts import write_text_atomic
from .autotune import (
    _key, autotune_identity, autotune_limits_from_env, autotune_mode_from_env,
    load_autotuned_config, save_autotuned_config,
)
from .capabilities import HardwareCapabilities, capabilities_from_device
from .config import (
    PRIME_AXES, PRIME_KERNELS, AxisLayout, OptimizationConfig, PrimeCapacityError,
    TransformSpec, enumerate_configs, plan_axis_candidates, select_config,
)
from .generator import GeneratedKernelV2, generate_kernel


def _parse_env_overrides() -> dict[str, Any]:
    """Optional orthogonal optimization overrides for autotuning / ablation."""
    overrides: dict[str, Any] = {}
    str_map = {
        "FLAGFFT_V2_OPT_ALGORITHM": "algorithm",
        "FLAGFFT_V2_OPT_EXCHANGE": "exchange",
        "FLAGFFT_V2_OPT_IO_MODE": "io_mode",
        "FLAGFFT_V2_OPT_TWIDDLE_MODE": "twiddle_mode",
        "FLAGFFT_V2_OPT_FOURSTEP_TWIDDLE": "fourstep_twiddle",
        "FLAGFFT_V2_OPT_REVERSE_FOURSTEP_AXIS": "reverse_fourstep_axis",
        "FLAGFFT_V2_OPT_REAL_PAIR_EXCHANGE": "real_pair_exchange",
    }
    int_map = {
        "FLAGFFT_V2_OPT_BATCH_PACK": "batch_pack",
        "FLAGFFT_V2_OPT_INNER_PACK": "inner_pack",
        "FLAGFFT_V2_OPT_SMEM_BUFFERS": "smem_buffers",
        "FLAGFFT_V2_OPT_BLOCK_SIZE": "block_size",
        "FLAGFFT_V2_OPT_TILE_SIZE": "tile_size",
        "FLAGFFT_V2_OPT_NUM_WARPS": "num_warps",
        "FLAGFFT_V2_OPT_NUM_STAGES": "num_stages",
    }
    for env_key, field in str_map.items():
        val = os.environ.get(env_key)
        if val:
            overrides[field] = val
    for env_key, field in int_map.items():
        val = os.environ.get(env_key)
        if val:
            overrides[field] = int(val)
    for option, field in (
        ("REORDER_WAVE", "reorder_output_in_wave"),
        ("USE_PFA", "use_pfa"),
        ("SWIZZLE_SMEM", "swizzle_smem"),
        ("REUSE_FOURSTEP_TABLE", "reuse_fourstep_table"),
    ):
        env_key = f"FLAGFFT_V2_OPT_{option}"
        value = os.environ.get(env_key)
        if value is not None:
            if value not in ("0", "1"):
                raise ValueError(f"{env_key} must be 0 or 1")
            overrides[field] = value == "1"
    stage_radices = os.environ.get("FLAGFFT_V2_OPT_STAGE_RADICES")
    if stage_radices:
        overrides["stage_radices"] = tuple(map(int, stage_radices.split(",")))
    wave_radix = os.environ.get("FLAGFFT_V2_OPT_WAVE_RADIX")
    if wave_radix:
        overrides["wave_radix"] = int(wave_radix)
    return overrides


def _trace_plan(event: str, **fields: Any) -> None:
    if os.environ.get("FLAGFFT_V2_TRACE_PLAN") == "1":
        try:
            print("[flagfft-v2-plan]", f"pid={os.getpid()}", f"us={time.monotonic_ns() // 1000}",
                  event, *(f"{key}={value}" for key, value in fields.items()), file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass  # Diagnostics must not invalidate a successful compilation.


def _plan_axis(spec, caps, mode, merged, autotune):
    """Replay only locally enumerated tiles for this generator, target and exact axis."""
    choices = os.environ.get("FLAGFFT_V2_OPT_AXIS_CONFIGS")
    trace = os.environ.get("FLAGFFT_V2_AXIS_LOG")
    resident_prime = spec.kind == "prime_rader" and spec.preflight_launch
    if (not (choices or trace) or mode == "fallback"
            or (not resident_prime and spec.kind not in ("leaf_c2c", "prime_leaf", *PRIME_AXES))):
        return None
    if merged or autotune != "off":
        raise ValueError("whole-plan tuning requires AUTOTUNE=off and no kernel overrides")
    requested = json.loads(choices or "{}")
    if not isinstance(requested, dict) or not all(isinstance(v, str) for v in requested.values()):
        raise ValueError("FLAGFFT_V2_OPT_AXIS_CONFIGS must map axis fingerprints to tile fingerprints")
    identity = autotune_identity(caps, spec, mode)
    key = _key(identity)
    candidates = plan_axis_candidates(caps, spec, mode)
    tiles = {cfg.fingerprint: cfg for cfg in candidates}
    selected = requested.get(key, candidates[0].fingerprint)
    if selected not in tiles:
        raise ValueError("requested axis tile is not legal for this transform")
    if trace:
        record = dict(key=key, identity=identity, selected=selected, tiles={
            fingerprint: cfg.to_dict() for fingerprint, cfg in tiles.items()
        }, max_shared_memory_bytes=caps.max_shared_memory_bytes,
            register_file_bytes_per_thread=caps.register_file_bytes_per_thread,
            max_threads_per_block=caps.max_threads_per_block, warp_size=caps.warp_size)
        with open(trace, "a", encoding="utf-8") as output:
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
    return tiles[selected]


def _resolve_config(spec, caps, out_dir, mode, overrides, prepare):
    autotune = autotune_mode_from_env()
    max_candidates, budget_ms = autotune_limits_from_env()
    merged = _parse_env_overrides() if mode != "fallback" else {}
    if mode != "fallback" and overrides:
        merged.update(overrides)
    if not overrides:
        tile = _plan_axis(spec, caps, mode, merged, autotune)
        if tile is not None:
            return tile, False, None
    eligible = not (spec.disjoint_real_bands or spec.disjoint_complex_bands or spec.coalesced_fourstep) and (
        spec.kind in ("leaf_c2c", "fused_tensor", *PRIME_KERNELS) or spec.tiled_transpose
    )
    reason = ("fallback" if mode == "fallback" else "overrides" if merged else
              "supported" if eligible else "unsupported_kind")
    _trace_plan("tuning", kind=spec.kind, length=spec.length, mode=autotune, eligibility=reason)
    if autotune != "off" and mode != "fallback" and not merged and eligible:
        identity = autotune_identity(caps, spec, mode)
        cached = load_autotuned_config(out_dir, caps, spec, mode, identity=identity)
        if cached is not None:
            return cached, True, None
        if prepare and autotune == "online":
            candidates = enumerate_configs(caps, spec, mode=mode, max_candidates=max_candidates)
            return None, False, {
                "identity": identity,
                "budget_ms": budget_ms,
                "candidates": [cfg.to_dict() for cfg in candidates],
            }
    return select_config(caps, spec, mode=mode, overrides=merged or None), False, None


def emit_v2_artifact(
    *,
    spec: TransformSpec,
    caps: HardwareCapabilities,
    out_dir: str | Path,
    mode: str = "auto",
    overrides: dict[str, Any] | None = None,
    compile_script: str | None = None,
    prepare_autotune: bool = False,
) -> dict[str, Any]:
    """Select optimization config, generate Triton source, and persist artifact."""
    cfg, cache_hit, search = _resolve_config(spec, caps, out_dir, mode, overrides, prepare_autotune)
    if search is not None:
        return {"autotune_search": search}
    _trace_plan("generate.begin", algorithm=cfg.algorithm, cache_hit=int(cache_hit))
    artifact: GeneratedKernelV2 = generate_kernel(spec, cfg, caps)
    _trace_plan("generate.end", kernel=artifact.kernel_name)

    target_dir = Path(out_dir) / "v2" / f"{caps.fingerprint}_{cfg.fingerprint}_{artifact.source_digest}"
    target_dir.mkdir(parents=True, exist_ok=True)
    module_path = target_dir / f"{artifact.kernel_name}.py"
    # Keep immutable source paths stable for native compiler caches. A
    # different batch that selects the same tile shares the generated module.
    try:
        source_matches = module_path.read_text() == artifact.source
    except FileNotFoundError:
        source_matches = False
    if not source_matches:
        write_text_atomic(module_path, artifact.source)
    metadata = artifact.metadata(str(module_path))

    if compile_script:
        compile_backend = caps.standalone_compile_backend
        if compile_backend:
            os.environ["TRITON_JIT_BACKEND"] = compile_backend
        # The adaptor supplies the standalone compiler selector. The target
        # triple is forwarded independently to the compiler.
        compile_spec = importlib.util.spec_from_file_location("standalone_compile", compile_script)
        if compile_spec is None or compile_spec.loader is None:
            raise RuntimeError(f"cannot load standalone compile script: {compile_script}")
        compiler = importlib.util.module_from_spec(compile_spec)
        sys.modules[compile_spec.name] = compiler
        compile_spec.loader.exec_module(compiler)
        from triton.backends.compiler import GPUTarget

        backend, arch, warp = caps.target_triple.split(":", 2)
        _trace_plan("standalone.begin", kernel=artifact.kernel_name)
        metadata["binary_dir"] = compiler.compile_a_kernel(
            metadata["module_path"],
            metadata["kernel_name"],
            metadata["signature"],
            metadata["num_warps"],
            metadata["num_stages"],
            0,
            {},
            compile_target=GPUTarget(backend, int(arch), int(warp)),
        )
        _trace_plan("standalone.end", kernel=artifact.kernel_name)
        compiled_path = Path(metadata["binary_dir"]) / f"{artifact.kernel_name}.json"
        compiled = json.loads(compiled_path.read_text())
        shared = compiled.get("shared", 0)
        if isinstance(shared, int) and shared > caps.max_shared_memory_bytes:
            raise RuntimeError("compiled shared-memory use exceeds the device launch budget")
        if compile_backend:
            if compiled.get("global_scratch_size", 0) or compiled.get("profile_scratch_size", 0):
                raise RuntimeError(
                    f"{compile_backend} kernel requires scratch allocation unsupported by raw launch"
                )

    write_text_atomic(module_path.with_suffix(".json"), json.dumps(metadata, sort_keys=True))
    if cache_hit:
        metadata["autotune_cache_hit"] = True
    return metadata


def _bundled_compile_script() -> str:
    repo = Path(__file__).resolve().parents[3]
    script = repo / "deps" / "libtriton_jit" / "scripts" / "standalone_compile.py"
    if script.is_file():
        return str(script)
    installed = importlib.util.find_spec("standalone_compile")
    if installed is not None and installed.origin is not None:
        return installed.origin
    wheel_script = Path(__file__).resolve().parents[1] / "_jit" / "standalone_compile.py"
    if wheel_script.is_file():
        return str(wheel_script)
    raise RuntimeError("the target requires the bundled standalone compiler")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FlagFFT V2 unified Triton code generator")
    parser.add_argument("--spec-json", required=True, help="JSON TransformSpec payload")
    parser.add_argument("--device-json", required=True, help="JSON device capabilities payload")
    parser.add_argument("--out-dir", required=True, help="Output cache directory")
    parser.add_argument("--mode", choices=("auto", "slice1", "slice2", "slice3", "slice4", "fallback"), default="auto")
    parser.add_argument("--overrides-json", default="", help="Optional JSON OptimizationConfig overrides")
    parser.add_argument("--compile-script", default="", help="Optional standalone compile script")
    parser.add_argument("--emit-unaligned", action="store_true", help="Emit the scalar IO sibling if needed")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-autotune", action="store_true")
    actions.add_argument("--save-autotune-json")
    args = parser.parse_args(argv)

    raw_spec = json.loads(args.spec_json)
    if "factors" in raw_spec and isinstance(raw_spec["factors"], list):
        raw_spec["factors"] = tuple(int(x) for x in raw_spec["factors"])
    for side in ("input_axis", "output_axis"):
        if side in raw_spec:
            raw_spec[side] = AxisLayout(**raw_spec[side])
    spec = TransformSpec(**raw_spec)
    device = json.loads(args.device_json)
    caps = capabilities_from_device(device)
    overrides = json.loads(args.overrides_json) if args.overrides_json else None
    if args.save_autotune_json:
        result = json.loads(args.save_autotune_json)
        config = OptimizationConfig(**result["config"]) if result["config"] is not None else None
        path = save_autotuned_config(
            args.out_dir, caps, spec, args.mode, config, evaluations=result["evaluations"],
            expected_identity=result["identity"],
        )
        print(json.dumps({"path": str(path)}))
        return
    compile_script = args.compile_script or None
    if compile_script is None and caps.standalone_compile_backend:
        compile_script = _bundled_compile_script()

    try:
        metadata = emit_v2_artifact(
            spec=spec,
            caps=caps,
            out_dir=args.out_dir,
            mode=args.mode,
            overrides=overrides,
            compile_script=compile_script,
            prepare_autotune=args.prepare_autotune,
        )
        if (args.emit_unaligned and compile_script and not spec.coalesced_fourstep and caps.warp_size > 32
                and not caps.supports_wave_gather and not caps.supports_tle_smem
                and metadata.get("config", {}).get("io_mode") == "interleaved_pair"):
            # Both variants use the same compiler target and launch layout.
            # Reuse interpreter and backend initialization for the second build.
            scalar = dict(metadata["config"], io_mode="scalar")
            metadata["unaligned"] = emit_v2_artifact(
                spec=spec, caps=caps, out_dir=args.out_dir, mode=args.mode,
                overrides=scalar, compile_script=compile_script,
            )
    except PrimeCapacityError as exc:
        metadata = {"prime_capacity_error": str(exc)}
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
