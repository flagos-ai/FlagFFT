"""Check that the V2 package can load independently of legacy generators."""

import os
from pathlib import Path
import subprocess
import sys


def test_v2_import_and_lazy_legacy_exports():
    python_dir = Path(__file__).resolve().parents[2] / "python"
    subprocess.run(
        [sys.executable, "-c", """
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
"""],
        env={**os.environ, "PYTHONPATH": str(python_dir)},
        check=True,
    )
