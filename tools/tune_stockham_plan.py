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


"""Offline resource-screened, whole-plan search for native FP32 Stockham transforms."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import run_tests as acceptance
from stockham_resources import ResourceIndex, ResourceUnavailable, execution_kernels


def replay(layout: str, choices: dict[str, str], recovery: str = "auto") -> dict[str, str]:
    return {
        "FLAGFFT_V2_AUTOTUNE": "off",
        "FLAGFFT_V2_MODE": "slice4",
        "FLAGFFT_V2_OPT_PLANE_LAYOUT": layout,
        "FLAGFFT_V2_OPT_REAL_RECOVERY": recovery,
        "FLAGFFT_V2_OPT_AXIS_CONFIGS": json.dumps(choices, sort_keys=True, separators=(",", ":")),
    }


def check(result: int, name: str):
    if result:
        raise RuntimeError(f"{name} failed with status {result}")


class Native:
    """Keep restoration, execution and both events on the same non-default stream."""

    def __init__(self, args):
        import torch

        self.args = args
        self.lib = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL)
        self.lib.flagfftGetPlanDescription.restype = ct.c_char_p
        self.shape = (ct.c_int * len(args.shape))(*args.shape)
        self.stream = torch.cuda.Stream()
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        host, self.seed = acceptance.make_input(args.api, args.shape, args.batch, 1.0)
        self.reference = acceptance.numpy_reference_batch(host, args.api, args.shape, args.direction)
        with torch.cuda.stream(self.stream):
            self.original = torch.from_numpy(host).to("cuda")
            self.source = torch.empty_like(self.original)
            dtype = torch.float32 if args.api == "c2r" else torch.complex64
            self.dest = torch.empty(self.reference.size, dtype=dtype, device="cuda")
        self.execute = getattr(self.lib, "flagfftExec" + args.api.upper())
        self.buffers = [ct.c_void_p(t.data_ptr()) for t in (self.source, self.dest)]
        if args.api == "c2c":
            self.buffers.append(-1 if args.direction == "forward" else 1)
        self.handles = []

    def build(self):
        args = self.args
        handle = ct.c_void_p()
        kind = {"c2c": 0x29, "r2c": 0x2a, "c2r": 0x2c}[args.api]
        check(self.lib.flagfftPlanMany(
            ct.byref(handle), len(args.shape), self.shape,
            None, 1, self.source.numel() // args.batch,
            None, 1, self.dest.numel() // args.batch, kind, args.batch,
        ), "plan")
        self.handles.append(handle)
        check(self.lib.flagfftSetStream(handle, ct.c_void_p(self.stream.cuda_stream)), "set stream")
        return handle, self.lib.flagfftGetPlanDescription(handle).decode()

    def run(self, handle):
        self.source.copy_(self.original)
        self.start.record(self.stream)
        check(self.execute(handle, *self.buffers), "FFT")
        self.end.record(self.stream)
        self.end.synchronize()
        elapsed = self.start.elapsed_time(self.end) * 1000
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid device timing")
        return elapsed

    def validate(self, handle):
        self.dest.fill_(math.nan)
        self.run(handle)
        actual = self.dest.cpu().numpy()
        return acceptance.judged_stats(
            acceptance.error_stats(actual, self.reference, actual.size // self.args.batch, self.args.batch),
            acceptance.accuracy_limit(self.args.api, math.prod(self.args.shape)),
        )

    def close(self):
        self.stream.synchronize()
        for handle in self.handles:
            check(self.lib.flagfftDestroy(handle), "destroy")
        check(self.lib.flagfftDrainConstantTables(), "drain")


def confirmation_order(trials):
    """Keep one speed and one resource contender, including the analytic control."""
    feasible = [r for r in trials if "pilot_us" in r]
    if not feasible:
        raise RuntimeError("no measured plan passed all checks")
    ranked = sorted(feasible, key=lambda r: r["pilot_us"])
    near = [r for r in ranked if r["pilot_us"] <= 1.10 * ranked[0]["pilot_us"]]
    compact = min(near, key=lambda r: (r["cost"], r["pilot_us"]))
    ids = [feasible[0]["id"], compact["id"], *(r["id"] for r in ranked[:3])]
    return list(dict.fromkeys(ids))


def choose_winner(finalists):
    """Protect against a fast interleaved result masking a slow standalone run."""
    for trial in finalists:
        trial["median_us"] = statistics.median(trial["samples_us"])
        trial["score_us"] = max(trial["pilot_us"], trial["median_us"])
    return min(finalists, key=lambda r: (r["score_us"], r["median_us"], r["cost"]))


def fresh_measurement(args, trial):
    """Build one plan in a new process with no cached modules or other trial plans."""
    path = args.out / f"fresh-{trial['id']}"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("FLAGFFT_V2_OPT_") and k != "FLAGFFT_V2_AXIS_LOG"}
    subprocess.run([
        sys.executable, str(Path(__file__).resolve()), "--out", str(path),
        "--library", str(args.library), *(["--llvm-bin", str(args.llvm_bin)] if args.llvm_bin else []),
        "--single-recovery", trial["recovery"],
        "--shape", *map(str, args.shape), "--api", args.api, "--direction", args.direction,
        "--batch", str(args.batch), "--warmup", str(args.warmup), "--pilot", str(args.pilot),
        "--iters", str(args.iters), "--budget", "1", "--single-layout", trial["layout"],
        "--single-choices", json.dumps(trial["choices"]),
    ], env=env, check=True)
    result = json.loads((path / "report.json").read_text())
    measured = result["trials"][0]
    if (not measured["accuracy"]["passed"] or measured["choices"] != trial["choices"]
            or measured["layout"] != trial["layout"] or measured["plan"] != trial["plan"]
            or measured["recovery"] != trial["recovery"] or measured.get("resource_unavailable")):
        raise RuntimeError("fresh process did not reproduce the selected plan")
    return measured["score_us"]


def confirm_selection(args, report):
    """Only promote a challenger if it also beats the control in a fresh process."""
    selected = report["winner"]
    if not selected:
        return
    control, candidate = report["trials"][0], report["trials"][selected]
    if "score_us" not in control:
        raise RuntimeError("the analytic control did not pass validation")
    report["provisional_winner"] = selected
    for trial in (control, candidate):
        trial["fresh_us"] = fresh_measurement(args, trial)
    if candidate["fresh_us"] >= control["fresh_us"]:
        report["winner"] = 0
        report["replay"] = replay(control["layout"], control["choices"], control.get("recovery", "auto"))


def search(args, engine, index):
    trials, plans, snapshots = [], {}, {}
    log_path = args.out / "axes.jsonl"
    os.environ["FLAGFFT_V2_AXIS_LOG"] = str(log_path)
    seen = set()

    def trial(layout, choices, recovery="auto"):
        env = replay(layout, choices, recovery)
        signature = tuple(sorted(env.items()))
        if signature in seen or len(trials) >= args.budget:
            return None
        seen.add(signature)
        os.environ.update(env)
        log_path.write_text("")
        rid = len(trials)
        record = dict(id=rid, layout=layout, choices=choices, recovery=recovery)
        trials.append(record)
        try:
            handle, description = engine.build()
            record["plan"] = description
            axes = [json.loads(s) for s in log_path.read_text().splitlines()]
            active = {r["key"]: r for r in axes if r["identity"]["spec"]["direction"] == args.direction}
            if not active or any(k not in active or active[k]["selected"] != v for k, v in choices.items()):
                raise ValueError("missing or stale axis selection")
            snapshots[rid] = active
            (args.out / f"axes-{rid}.json").write_text(json.dumps(active, indent=2))
            launches = execution_kernels(description, args.direction)
            fused = any("_packed_forward" in name or "_packed_inverse" in name for name, _ in launches)
            if recovery != "auto" and (fused != (recovery == "fused") or
                                       (not fused and not any("packed_" in name for name, _ in launches))):
                raise ValueError("the requested recovery path was not built")
            try:
                record["kernels"] = [index.resolve(name, waves) for name, waves in launches]
                record["cost"] = index.cost(record["kernels"], next(iter(active.values())))
            except ResourceUnavailable as exc:
                if rid or args.single_layout:
                    raise
                # Report the validated analytic baseline only. An absent
                # reader cannot authorize promotion of any unverified tile.
                record["resource_unavailable"] = str(exc)
                record["cost"] = None
            record["accuracy"] = engine.validate(handle)
            if not record["accuracy"]["passed"]:
                raise ValueError("NumPy validation failed")
            for _ in range(args.warmup):
                engine.run(handle)
            record["pilot_us"] = statistics.median(engine.run(handle) for _ in range(args.pilot))
            plans[rid] = handle
        except (ValueError, RuntimeError) as exc:
            record["rejected"] = str(exc)
        with (args.out / "trials.jsonl").open("a") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)
        print(rid, layout, record.get("cost"), record.get("pilot_us", record.get("rejected")), flush=True)
        return record

    base = trial(args.single_layout or "auto", json.loads(args.single_choices or "{}"), args.single_recovery)
    if "pilot_us" not in base:
        raise RuntimeError(f"analytic control failed: {base.get('rejected')}")
    if "resource_unavailable" not in base and args.budget > 1:
        if len(args.shape) == 2 and args.api == "c2c":
            trial("transpose", {})
        if len(args.shape) == 1 and args.api in ("r2c", "c2r"):
            stages = [a["identity"]["spec"] for a in snapshots[base["id"]].values()]
            if any(a.get("packed_fourstep_axis") for a in stages):
                fused = any(a.get("fused_packed_forward_col") or a.get("fused_packed_inverse_row") for a in stages)
                trial("auto", {}, "separate" if fused else "fused")
        axes = snapshots[base["id"]]
        partials = {key: [] for key in axes}
        # Round-robin the axes. Retain a trial for a simultaneous substitution.
        for depth in range(1, max(len(axis["tiles"]) for axis in axes.values())):
            for key, axis in axes.items():
                if len(trials) >= args.budget - int(len(axes) > 1):
                    break
                tiles = list(axis["tiles"])
                if depth < len(tiles):
                    candidate = trial("auto", {key: tiles[depth]})
                    if candidate and "pilot_us" in candidate:
                        partials[key].append(candidate)
        combo = {}
        for key, options in partials.items():
            if options:
                choice = min(options, key=lambda r: r["pilot_us"])
                combo.update(choice["choices"])
        if len(combo) > 1:
            trial("auto", combo)

    ids = confirmation_order(trials)
    for rid in ids:
        trials[rid]["samples_us"] = []
    for iteration in range(-args.warmup, args.iters):
        offset = iteration % len(ids)
        for rid in ids[offset:] + ids[:offset]:
            value = engine.run(plans[rid])
            if iteration >= 0:
                trials[rid]["samples_us"].append(value)
    winner = choose_winner([trials[rid] for rid in ids])
    report = dict(api=args.api, shape=args.shape, batch=args.batch, direction=args.direction,
                  seed=engine.seed, warmup=args.warmup, pilot=args.pilot, iterations=args.iters,
                  trials=trials, winner=winner["id"], replay=replay(winner["layout"], winner["choices"], winner["recovery"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--llvm-bin", type=Path, help="HSACO inspection tools. Omit for a control-only report.")
    parser.add_argument("--single-recovery", choices=["auto", "separate", "fused"], default="auto", help=argparse.SUPPRESS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shape", type=int, nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--api", choices=["c2c", "r2c", "c2r"], default="c2c")
    parser.add_argument("--direction", choices=["forward", "inverse"])
    parser.add_argument("--budget", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--pilot", type=int, default=21)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--single-layout", choices=["auto", "columns", "transpose"], help=argparse.SUPPRESS)
    parser.add_argument("--single-choices", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.single_layout is None) != (args.single_choices is None) or (args.single_layout and args.budget != 1):
        parser.error("single-plan workers require one layout, one mapping and a budget of one")
    args.shape = tuple(args.shape)
    if args.direction is None:
        args.direction = "inverse" if args.api == "c2r" else "forward"
    if args.direction not in acceptance.DIRECTIONS[args.api]:
        parser.error("direction incompatible with API")
    if not 1 <= args.budget <= 32 or min(args.pilot, args.iters, args.warmup) < 1:
        parser.error("budget must be in [1, 32] and sample counts must be positive")
    if len(args.shape) > 3 or min(*args.shape, args.batch) < 1 or math.prod(args.shape) >= 2**31:
        parser.error("expected one to three positive dimensions with int32 distances")
    if any(k.startswith("FLAGFFT_V2_OPT_") for k in os.environ):
        parser.error("remove existing FLAGFFT_V2_OPT_* overrides before searching")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    cache = args.out / "compiler"
    os.environ.update(TRITON_CACHE_DIR=str(cache), FLAGFFT_V2_CACHE_DIR=str(args.out / "generated"))
    os.environ.update(replay("auto", {}))
    engine = Native(args)
    try:
        import torch
        with torch.cuda.stream(engine.stream):
            report = search(args, engine, ResourceIndex(cache, args.llvm_bin.resolve() if args.llvm_bin else None))
    finally:
        engine.close()
    if not args.single_layout:
        (args.out / "shortlist.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        confirm_selection(args, report)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    winner = report["trials"][report["winner"]]
    print("winner", winner["id"], winner["median_us"], "us", flush=True)


if __name__ == "__main__":
    main()
