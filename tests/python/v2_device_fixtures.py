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

"""Explicit device capabilities for host-only V2 generator tests."""

def device_fixture(backend: str, device_arch: str = "0", **overrides) -> dict:
    device = {
        "backend": backend,
        "device_arch": device_arch,
        "warp_size": 64,
        "max_threads_per_block": 1024,
        "max_shared_memory_bytes": 65536,
        "register_file_bytes_per_thread": 128,
        "multiprocessor_count": 60,
        "supports_fp64": True,
        "supports_wave_gather": True,
        "supports_packed_u64_io": True,
        "supports_fast_trig": False,
        "supports_tle_smem": True,
        "supports_smem_swizzle": True,
        "supports_matrix_unit": False,
        "preferred_num_stages": 1,
    }
    profiles = {
        "cuda": {
            "warp_size": 32,
            "max_shared_memory_bytes": 98304,
            "register_file_bytes_per_thread": 256,
            "multiprocessor_count": 108,
            "supports_fast_trig": True,
            "preferred_num_stages": 2,
        },
        "ix": {
            "max_threads_per_block": 4096,
            "register_file_bytes_per_thread": 256,
            "multiprocessor_count": 64,
            "supports_fp64": False,
            "supports_fast_trig": True,
        },
        "hcu": {},
        "maca": {
            "register_file_bytes_per_thread": 256,
            "multiprocessor_count": 104,
            "supports_wave_gather": False,
            "supports_tle_smem": False,
            "standalone_compile_backend": "MACA",
        },
        "musa": {
            "warp_size": 32,
            "max_shared_memory_bytes": 49152,
            "multiprocessor_count": 64,
            "supports_wave_gather": False,
            "supports_tle_smem": False,
        },
        "ppu": {
            "warp_size": 32,
            "max_shared_memory_bytes": 49152,
            "multiprocessor_count": 64,
            "supports_wave_gather": False,
        },
        "npu": {
            "warp_size": 1,
            "max_threads_per_block": 65535,
            "max_shared_memory_bytes": 196608,
            "register_file_bytes_per_thread": 256,
            "multiprocessor_count": 40,
            "supports_fp64": False,
            "supports_wave_gather": False,
            "supports_packed_u64_io": False,
            "supports_tle_smem": False,
            "supports_smem_swizzle": False,
            "supports_matrix_unit": True,
        },
    }
    return {**device, **profiles[backend], **overrides}
