"""Check that the V2 package can load independently of legacy generators."""

import os
from pathlib import Path
import subprocess
import sys


def test_v2_import_and_lazy_legacy_exports():
    python_dir = Path(__file__).resolve().parents[2] / "python"
    subprocess.run(
        [sys.executable, "-c", """
import ast
import importlib
import sys

import flagfft_codegen.v2
import flagfft_codegen as package

def loaded_kernels():
    return {name for name in sys.modules if name.startswith('flagfft_codegen.kernels_')}

assert not loaded_kernels()
assert set(package.__all__) <= set(dir(package))
assert not loaded_kernels()
from flagfft_codegen import LeafPlan, _build_leaf_kernel_source
from flagfft_codegen.kernels_common import LeafPlan as original
assert LeafPlan is original
assert _build_leaf_kernel_source is package._build_leaf_kernel_source
assert 'flagfft_codegen.kernels_real' not in sys.modules
assert callable(package._build_complex_to_real_kernel_source)
assert 'flagfft_codegen.kernels_real' in sys.modules

namespace = {}
exec('from flagfft_codegen import *', namespace)
for name in package.__all__:
    assert namespace[name] is getattr(package, name)
assert not hasattr(package, 'missing_export')
assert len(package.__all__) == 15
for name, module in package._LEGACY_EXPORTS.items():
    value = getattr(package, name)
    assert value is getattr(importlib.import_module(module, package.__name__), name)
    assert value is package.__dict__[name]

plan = LeafPlan(4, (4,), 1, 1, 4, (), 4)
assert package.lane_block_for(5) == 8
assert (package._CODELET_DIR / "radix4.py").is_file()
for name in package.__all__:
    if not name.endswith('_kernel_source'):
        continue
    builder = getattr(package, name)
    if 'four_step' in name:
        args = (plan, 4, 4)
    elif 'leaf' in name:
        args = (plan,)
    else:
        args = (16, 'complex64')
    kernel, source, *metadata = builder(*args)
    tree = ast.parse(source)
    assert tree.body[0].name == kernel
    if metadata:
        parameters, rows = metadata
        assert [arg.arg for arg in tree.body[0].args.args] == parameters
        assert rows > 0
"""],
        env={**os.environ, "PYTHONPATH": str(python_dir)},
        check=True,
    )


def test_portable_compatibility_leaf_and_four_step_numerics():
    import numpy as np

    from flagfft_codegen import (
        LeafPlan,
        _build_four_step_col_kernel_source,
        _build_four_step_row_kernel_source,
        _build_leaf_kernel_source,
    )
    from test_v2_unified_generator import _SimPointer, _run_simulated_kernel

    n1, n2, batch = 4, 5, 2
    grid = (2, batch, 1)
    rows = LeafPlan(n1, (n1,), 1, 1, 4, (), n1)
    columns = LeafPlan(n2, (n2,), 1, 1, 4, (), n2)
    rng = np.random.default_rng(562)
    values = rng.normal(size=(batch, n1 * n2)) + 1j * rng.normal(size=(batch, n1 * n2))

    def run(builder, args, grid, inputs, size):
        name, body = builder(*args)
        blobs = [np.asarray(arg, dtype=np.complex64).ravel().view(np.float32).tolist() for arg in inputs]
        output = [float("nan")] * (2 * size)
        _run_simulated_kernel(
            "import triton\nimport triton.language as tl\n" + body,
            name, grid, *[_SimPointer(blob, "f32") for blob in blobs],
            _SimPointer(output, "f32"), batch,
        )
        return np.array(output, dtype=np.float32).view(np.complex64)

    contiguous = values[:, :n1]
    leaf = run(_build_leaf_kernel_source, (rows,), (1, 1, 1), [contiguous], batch * n1)
    np.testing.assert_allclose(leaf.reshape(batch, n1), np.fft.fft(contiguous), atol=1e-6)
    first = run(_build_four_step_row_kernel_source, (rows, n1, n2), grid, [values], values.size)
    twiddle = np.exp(-2j * np.pi * np.outer(np.arange(n2), np.arange(n1)) / (n1 * n2))
    result = run(_build_four_step_col_kernel_source, (columns, n1, n2), (n1, batch, 1),
                 [first, twiddle], values.size)
    np.testing.assert_allclose(result.reshape(batch, n1 * n2), np.fft.fft(values), rtol=2e-6, atol=2e-6)
