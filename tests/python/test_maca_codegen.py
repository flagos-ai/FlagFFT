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

"""Opt-in numerical checks for the MetaX portable leaf implementation.

Run with FLAGFFT_TEST_MACA=1 and a single physical device filtered before
starting Python. These tests generate modules in memory and write no source.
"""
from __future__ import annotations

import linecache
import math
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
pytestmark = pytest.mark.skipif(
    os.environ.get("FLAGFFT_TEST_MACA") != "1",
    reason="requires explicit MetaX GPU test opt-in",
)


@pytest.fixture(scope="module")
def runtime():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    triton = pytest.importorskip("triton")
    assert (
        torch.cuda.device_count() == 1
    ), "filter a single physical device before running"
    torch.cuda.set_device(0)
    assert triton.runtime.driver.active.get_current_target().backend == "maca"
    from flagfft_codegen.target import set_codegen_target

    set_codegen_target("maca:80:64")
    yield np, torch
    set_codegen_target("")


@pytest.mark.parametrize(
    "n,factors,lanes",
    [
        (8, (8,), 1),
        (15, (15,), 1),
        (16, (16,), 1),
        (32, (32,), 1),
        (64, (2, 2, 2, 2, 2, 2), 32),
        (256, (2, 2, 2, 2, 2, 2, 2, 2), 128),
        (780, (13, 10, 6), 2),
    ],
)
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
@pytest.mark.parametrize("batch", [1, 2, 7, 16, 256])
def test_leaf_matches_numpy(runtime, n, factors, lanes, dtype, direction, batch):
    np, torch = runtime
    from flagfft_codegen.kernels_common import (
        LeafPlan,
        codelet_radices_for,
        contiguous_batch_pack_for,
        emitted_leaf_factors,
        lane_block_for,
    )
    from flagfft_codegen.kernels_leaf import _build_leaf_kernel_source
    from flagfft_codegen.metadata import _module_source

    plan = LeafPlan(n, factors, 1, lanes, 4, (), lane_block_for(n), direction, dtype)
    name, source = _build_leaf_kernel_source(plan)
    radices = codelet_radices_for(factors) | codelet_radices_for(
        emitted_leaf_factors(plan)
    )
    module = _module_source(source, tuple(sorted(radices)))
    filename = f"<maca_leaf_{n}_{dtype}_{direction}>"
    linecache.cache[filename] = (len(module), None, module.splitlines(True), filename)
    scope = {"__name__": __name__}
    exec(compile(module, filename, "exec"), scope)

    rng = np.random.default_rng(1234)
    x = (rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n))).astype(dtype)
    input_tensor = torch.from_numpy(x).cuda()
    output = torch.empty_like(input_tensor)
    args = [torch.view_as_real(input_tensor), torch.view_as_real(output)]
    real_dtype = torch.float64 if dtype == "complex128" else torch.float32
    for stage in range(1, len(factors)):
        prefix = math.prod(factors[:stage])
        count = n // factors[stage]
        angle = (
            (1 if direction == "inverse" else -1)
            * 2
            * np.pi
            * np.arange(factors[stage])[:, None]
            * (np.arange(count)[None, :] % prefix)
            / (prefix * factors[stage])
        )
        for table in (np.cos(angle), np.sin(angle)):
            args.append(
                torch.tensor(table.reshape(-1), dtype=real_dtype, device="cuda")
            )
    args.append(batch)
    scope[name][(math.ceil(batch / contiguous_batch_pack_for(plan)),)](
        *args, num_warps=2
    )
    expected = (
        np.fft.fft(x, axis=-1)
        if direction == "forward"
        else np.fft.ifft(x, axis=-1) * n
    )
    # A global norm avoids treating cancellation near zero as relative error.
    relative_error = np.linalg.norm(
        (output.cpu().numpy() - expected).ravel()
    ) / np.linalg.norm(expected.ravel())
    assert relative_error < (2e-6 if dtype == "complex64" else 2e-12)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_bluestein_boundary_leaf_matches_numpy(runtime, dtype, direction):
    """Exercise chirp signs, zero padding and inverse convolution scaling."""
    np, torch = runtime
    from flagfft_codegen.kernels_common import LeafPlan, codelet_radices_for
    from flagfft_codegen.kernels_leaf import _build_leaf_kernel_source_for_io
    from flagfft_codegen.metadata import _metadata, _module_source

    n, m = 997, 2048
    factors = (16, 16, 8)
    plan = LeafPlan(m, factors, 1, 128, 2, (), m, "forward", dtype)
    kernels = []
    for mode, kind in (
        ("bluestein_prepare_leaf", "leaf_bluestein_prepare"),
        ("bluestein_finish_leaf", "leaf_bluestein_finish"),
    ):
        name, source = _build_leaf_kernel_source_for_io(plan, io_mode=mode, prime_n=n)
        module = _module_source(source, tuple(sorted(codelet_radices_for(factors))))
        filename = f"<maca_{mode}_{dtype}>"
        linecache.cache[filename] = (
            len(module),
            None,
            module.splitlines(True),
            filename,
        )
        scope = {"__name__": __name__}
        exec(compile(module, filename, "exec"), scope)
        metadata = _metadata(
            module_path=Path(filename),
            kernel_name=name,
            arg_names=[],
            plan=plan,
            kernel_type=kind,
            n1=0,
            n2=0,
            dtype=dtype,
        )
        kernels.append((scope[name], metadata["num_warps"]))

    real_dtype = torch.float64 if dtype == "complex128" else torch.float32
    tables = []
    for stage in range(1, len(factors)):
        prefix = math.prod(factors[:stage])
        angle = (
            -2
            * np.pi
            * np.arange(factors[stage])[:, None]
            * (np.arange(m // factors[stage])[None, :] % prefix)
            / (prefix * factors[stage])
        )
        for table in (np.cos(angle), np.sin(angle)):
            tables.append(
                torch.tensor(table.reshape(-1), dtype=real_dtype, device="cuda")
            )

    sign = 1 if direction == "inverse" else -1
    chirp = np.exp(sign * 1j * np.pi * np.arange(n, dtype=np.float64) ** 2 / n)
    b = np.zeros(m, dtype=np.complex128)
    b[:n] = np.conj(chirp)
    b[m - n + 1 :] = np.conj(chirp[1:][::-1])

    def device_complex(values):
        return torch.view_as_real(
            torch.from_numpy(np.asarray(values, dtype=dtype)).cuda()
        )

    chirp_tensor = device_complex(chirp)
    b_fft = device_complex(np.fft.fft(b))
    work = device_complex(np.zeros(m))
    output = device_complex(np.zeros(n))
    rng = np.random.default_rng(997)
    impulse = np.zeros(n, dtype=dtype)
    impulse[n - 1] = 1 + 2j
    inputs = [
        rng.normal(size=n) + 1j * rng.normal(size=n),
        rng.normal(size=n),
        1j * rng.normal(size=n),
        impulse,
    ]
    for values in inputs:
        x = np.asarray(values, dtype=dtype)
        source = device_complex(x)
        prepare, prepare_warps = kernels[0]
        finish, finish_warps = kernels[1]
        prepare[(1,)](source, chirp_tensor, work, *tables, 1, num_warps=prepare_warps)
        finish[(1,)](
            work, b_fft, chirp_tensor, output, *tables, 1, num_warps=finish_warps
        )
        actual = torch.view_as_complex(output).cpu().numpy()
        expected = np.fft.fft(x) if direction == "forward" else np.fft.ifft(x) * n
        relative_error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        assert relative_error < (2e-6 if dtype == "complex64" else 2e-12)
