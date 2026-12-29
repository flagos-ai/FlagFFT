#!/usr/bin/env python3
"""Isolated MACA timing for the V2 Bluestein prime convolution stages."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dtype", choices=("complex64", "complex128"), default="complex64")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    if args.shape < 3 or args.batch < 1 or args.iters < 1:
        parser.error("shape >= 3, batch >= 1, and iters >= 1 are required")

    import torch
    import linecache

    from flagfft_codegen.v2.capabilities import capabilities_from_device
    from flagfft_codegen.v2.config import TransformSpec, select_config
    from flagfft_codegen.v2.generator import generate_kernel
    from maca_kernel_profile import DEVICE

    caps = capabilities_from_device(DEVICE)
    torch.cuda.set_device(0)
    n = args.shape
    m = 1 << (2 * n - 2).bit_length()
    real_dtype = torch.float64 if args.dtype == "complex128" else torch.float32
    input_data = torch.ones((args.batch * n * 2,), device="cuda", dtype=real_dtype)
    fft_data = torch.ones((args.batch * m * 2,), device="cuda", dtype=real_dtype)
    work_data = torch.ones_like(fft_data)
    b_fft = torch.ones((m * 2,), device="cuda", dtype=real_dtype)
    output_data = torch.empty_like(input_data)

    stages = {
        "bluestein_prepare": (m, (input_data, work_data, args.batch, n, m)),
        "bluestein_pointwise": (m, (fft_data, b_fft, work_data, args.batch)),
        "bluestein_finish": (n, (fft_data, output_data, args.batch, m, n)),
    }
    for kind, (extent, argv) in stages.items():
        spec = TransformSpec(kind=kind, length=n, conv_length=m, dtype=args.dtype)
        config = select_config(caps, spec, mode="slice4")
        generated = generate_kernel(spec, config, caps)
        source = generated.source
        grid = (math.ceil(extent / generated.block_size), args.batch)
        filename = f"<maca_prime_profile_{kind}>"
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        scope = {"__name__": f"maca_prime_profile_{kind}"}
        exec(compile(source, filename, "exec"), scope)
        kernel = scope[generated.kernel_name]

        def launch():
            kernel[grid](*argv, num_warps=generated.num_warps)

        launch()
        torch.cuda.synchronize()
        for _ in range(args.warmup):
            launch()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            launch()
        stop.record()
        torch.cuda.synchronize()
        print(json.dumps({
            "kernel": kind,
            "shape": n,
            "batch": args.batch,
            "dtype": args.dtype,
            "grid": list(grid),
            "ms": start.elapsed_time(stop) / args.iters,
            "correctness_checked": False,
        }), flush=True)


if __name__ == "__main__":
    main()
