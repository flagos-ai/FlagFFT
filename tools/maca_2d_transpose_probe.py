#!/usr/bin/env python3
"""Correctness and paired event timings of generated complex64 transposes.

Run on one visible MACA GPU. The caller redirects JSON-lines to a results
directory. Kernels are generated in memory from the production builders.
"""

from __future__ import annotations

import argparse
import json
import linecache
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", default="2048x2048,2048x1025,1025x2048")
    parser.add_argument("--tiles", default="32")
    parser.add_argument("--warps", default="4")
    parser.add_argument("--variants", default="scalar,packed")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    import torch
    import triton
    from dataclasses import replace

    from flagfft_codegen.v2.capabilities import capabilities_from_device
    from flagfft_codegen.v2.config import TransformSpec, select_config
    from flagfft_codegen.v2.generator import generate_kernel
    from maca_kernel_profile import DEVICE

    caps = capabilities_from_device({**DEVICE, "supports_packed_u64_io": True})

    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().backend == "maca"
    torch.cuda.set_device(0)
    for shape in args.shapes.split(","):
        n0, n1 = map(int, shape.split("x"))
        # Integer payload covers arbitrary float bit patterns and checks that
        # NaNs, signed zero and infinities survive without numeric conversion.
        torch.manual_seed(20260922)
        x = torch.randint(
            -(2**31),
            2**31 - 1,
            (args.batch, n0, n1, 2),
            device="cuda",
            dtype=torch.int32,
        )
        y = torch.empty((args.batch, n1, n0, 2), device="cuda", dtype=torch.int32)
        expected = x.permute(0, 2, 1, 3).contiguous()
        for tile in map(int, args.tiles.split(",")):
            for variant in args.variants.split(","):
                if variant not in {"scalar", "legacy", "register", "packed"}:
                    parser.error(f"unknown transpose variant: {variant}")
                spec = TransformSpec(kind="transpose2d", length=n0 * n1, n1=n0, n2=n1)
                config = select_config(caps, spec, mode="slice4")
                grid = (math.ceil(n0 / tile), math.ceil(n1 / tile), args.batch)
                for warps in map(int, args.warps.split(",")):
                    kernel_config = replace(config, tile_size=tile, num_warps=warps,
                        io_mode="packed_u64" if variant == "packed" else "scalar")
                    generated = generate_kernel(spec, kernel_config, caps)
                    filename = f"<transpose_{shape}_{tile}_{variant}_{warps}>"
                    source = generated.source
                    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
                    scope = {"__name__": "maca_2d_transpose_probe"}
                    exec(compile(source, filename, "exec"), scope)

                    def launch():
                        return scope[generated.kernel_name][grid](
                            x.view(torch.float32), y.view(torch.float32),
                            args.batch, n0 * n1, n0 * n1, num_warps=warps,
                        )

                    kernel = launch()
                    torch.cuda.synchronize()
                    assert torch.equal(y, expected), (shape, tile, variant, warps)
                    for _ in range(args.warmup):
                        launch()
                    torch.cuda.synchronize()
                    samples = []
                    for _ in range(args.iters):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        launch()
                        end.record()
                        end.synchronize()
                        samples.append(start.elapsed_time(end))
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    for _ in range(args.iters):
                        launch()
                    end.record()
                    end.synchronize()
                    print(
                        json.dumps(
                            {
                                "shape": shape,
                                "batch": args.batch,
                                "tile": tile,
                                "variant": variant,
                                "warps": warps,
                                "correct": True,
                                "shared": kernel.metadata.shared,
                                "median_ms": statistics.median(samples),
                                "queued_ms": start.elapsed_time(end) / args.iters,
                                "samples_ms": samples,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
