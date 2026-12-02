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

"""FlagFFT V2 unified Triton generator package."""

from .autotune import (
    autotune_cache_path,
    autotune_identity,
    autotune_limits_from_env,
    autotune_mode_from_env,
    compiler_version,
    generator_digest,
    load_autotuned_config,
    save_autotuned_config,
)
from .capabilities import HardwareCapabilities, capabilities_from_device
from .config import (
    OptimizationConfig,
    TransformSpec,
    enumerate_configs,
    factorize_radices,
    fallback_config,
    select_config,
    validate_config,
)
from .generator import GeneratedKernelV2, generate_kernel

__all__ = [
    "GeneratedKernelV2",
    "HardwareCapabilities",
    "OptimizationConfig",
    "TransformSpec",
    "autotune_cache_path",
    "autotune_identity",
    "autotune_limits_from_env",
    "autotune_mode_from_env",
    "capabilities_from_device",
    "compiler_version",
    "enumerate_configs",
    "emit_v2_artifact",
    "factorize_radices",
    "fallback_config",
    "generate_kernel",
    "generator_digest",
    "load_autotuned_config",
    "save_autotuned_config",
    "select_config",
    "validate_config",
]


def __getattr__(name: str):
    if name == "emit_v2_artifact":
        from .cli import emit_v2_artifact

        globals()[name] = emit_v2_artifact
        return emit_v2_artifact
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
