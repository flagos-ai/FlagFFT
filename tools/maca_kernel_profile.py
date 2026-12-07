#!/usr/bin/env python3
"""Time individual generated MACA kernels.

There is no MetaX profiler in the container and Triton's proton is not built,
so the only way to attribute time inside a plan is to build the generated
kernel directly and launch it in isolation.  The kernels are the exact codegen
output for the given plan; only the launch harness is ours.

Correctness is not checked here -- use the accuracy gate in the acceptance
runner for that.  Twiddle buffers are allocated generously and left
uninitialised because their values do not change the memory access pattern.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

DEVICE = {
    "backend": "maca",
    "device_arch": "102",
    "device_name": "MetaX GPU",
    "warp_size": 64,
    "max_threads_per_block": 1024,
    "max_dynamic_shared_memory": 65536,
    "shared_memory_per_block": 65536,
    "source": "backend_default",
}


def parse_factors(raw: str) -> tuple[int, ...]:
    return tuple(int(v) for v in raw.split(",") if v)


def build(args):
    import linecache

    from flagfft_codegen.v2.capabilities import capabilities_from_device
    from flagfft_codegen.v2.config import TransformSpec, select_config
    from flagfft_codegen.v2.generator import generate_kernel

    row = args.kernel == "four_step_row"
    length, inner_count = (args.n1, args.n2) if row else (args.n2, args.n1)
    if math.prod(parse_factors(args.factors)) != length:
        raise ValueError("--factors must multiply to the profiled axis length")
    caps = capabilities_from_device(DEVICE)
    spec = TransformSpec(
        kind="leaf_c2c", length=length, dtype=args.dtype, direction=args.direction,
        n1=args.n1, n2=args.n2, io_layout="fourstep_row" if row else "fourstep_col",
        batch_hint=inner_count * args.batch, single_outer_batch=args.batch == 1,
    )
    config = select_config(caps, spec, mode="slice4")
    generated = generate_kernel(spec, config, caps)
    filename = f"<maca_prof_{generated.kernel_name}>"
    source = generated.source
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"__name__": "maca_kernel_profile"}
    exec(compile(source, filename, "exec"), scope)
    grid = (math.ceil(inner_count / config.inner_pack), args.batch)
    return scope[generated.kernel_name], grid, config.inner_pack, generated.num_warps, generated.arg_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=("four_step_row", "four_step_col"), required=True)
    parser.add_argument("--n1", type=int, required=True)
    parser.add_argument("--n2", type=int, required=True)
    parser.add_argument("--factors", required=True)
    parser.add_argument("--lanes", type=int, help="accepted for compatibility; V2 derives lane usage")
    parser.add_argument("--num-warps", type=int, help="accepted for compatibility; V2 derives warp count")
    parser.add_argument("--dtype", default="complex64")
    parser.add_argument("--direction", default="forward")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--policy", help="accepted for compatibility; uses Slice4")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--compile-only", action="store_true",
                        help="compile and report resources without launching the kernel")
    args = parser.parse_args()
    if args.warmup < 0 or args.iters < 1:
        parser.error("warmup must be nonnegative and iters must be positive")

    import torch

    torch.cuda.set_device(0)
    kernel, grid, inner_pack, num_warps, params = build(args)

    n = args.n1 * args.n2
    total = n * args.batch
    real_dtype = torch.float64 if args.dtype == "complex128" else torch.float32
    # Over-allocate the tables: only the access pattern matters here.
    table_elems = 2 * 4 * n
    dev = "cuda"
    x = torch.zeros(total * 2, dtype=real_dtype, device=dev)
    y = torch.zeros(total * 2, dtype=real_dtype, device=dev)
    tensors = [torch.zeros(table_elems, dtype=real_dtype, device=dev) for _ in params]
    scalars = {
        "nbatch": args.batch,
        "in_dist": n,
        "out_dist": n,
    }

    argv = [
        x if name.endswith("in_ptr") else
        y if name.endswith("out_ptr") else
        tensors[i] if name.endswith("_ptr") else
        scalars[name]
        for i, name in enumerate(params)
    ]
    compiled = kernel.warmup(*argv, grid=grid, num_warps=num_warps)
    shared = int(compiled.metadata.shared)
    launchable = shared <= 65536 and num_warps * 64 <= 512
    resources = {
        "shared_bytes": shared,
        "num_warps": num_warps,
        "inner_pack": inner_pack,
        "kernel_hash": getattr(compiled, "hash", None),
        "launchable_c550": launchable,
        "correctness_checked": False,
    }
    if args.compile_only:
        print(json.dumps(resources))
        return
    if not launchable:
        raise RuntimeError(f"Refusing oversized C550 launch: {resources}")

    def launch():
        kernel[grid](*argv, num_warps=num_warps)

    launch()
    torch.cuda.synchronize()
    for _ in range(args.warmup):
        launch()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        launch()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / args.iters

    moved = total * (16 if args.dtype == "complex128" else 8) * 2 / 1e9
    report = {
        **resources,
        "kernel": args.kernel,
        "n1": args.n1,
        "n2": args.n2,
        "factors": args.factors,
        "inner_pack": inner_pack,
        "num_warps": num_warps,
        "batch": args.batch,
        "grid": list(grid),
        "blocks": grid[0] * grid[1],
        "ms": round(ms, 6),
        "gb_per_s": round(moved / ms * 1e3, 1),
        "active_lanes": max(args.n1 // r for r in parse_factors(args.factors))
        if args.kernel == "four_step_row"
        else max(args.n2 // r for r in parse_factors(args.factors)),
    }
    if args.json:
        print(json.dumps(report))
    else:
        for key, value in report.items():
            print(f"{key:>14}: {value}")


if __name__ == "__main__":
    main()
