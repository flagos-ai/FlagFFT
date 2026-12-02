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

from importlib import import_module as _import_module


_LEGACY_EXPORTS = {
    "LeafPlan": ".kernels_common",
    "_CODELET_DIR": ".kernels_common",
    "_FOUR_STEP_NUM_WARPS": ".kernels_common",
    "_FOUR_STEP_TILE_COLS": ".kernels_common",
    "_FOUR_STEP_TILE_ROWS": ".kernels_common",
    "_build_c2r_packed_preprocess_kernel_source": ".kernels_real",
    "_build_compact_to_hermitian_full_kernel_source": ".kernels_real",
    "_build_complex_to_real_kernel_source": ".kernels_real",
    "_build_four_step_col_kernel_source": ".kernels_leaf",
    "_build_four_step_row_kernel_source": ".kernels_leaf",
    "_build_leaf_kernel_source": ".kernels_leaf",
    "_build_r2c_half_pack_kernel_source": ".kernels_real",
    "_build_r2c_packed_postprocess_kernel_source": ".kernels_real",
    "_build_real_to_complex_kernel_source": ".kernels_real",
    "lane_block_for": ".kernels_common",
}

__all__ = list(_LEGACY_EXPORTS)


def __getattr__(name: str):
    module = _LEGACY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(globals().keys() | _LEGACY_EXPORTS.keys())
