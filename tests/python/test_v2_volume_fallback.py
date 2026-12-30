"""Run the 3D real planner offline with failures injected in its optional JIT."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def volume_fallback_probe(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("planner test requires a C++20 compiler")
    includes = []
    try:
        import nlohmann_json
    except ImportError:
        if subprocess.run([compiler, "-std=c++20", "-E", "-x", "c++", "-"],
                          input=b"#include <nlohmann/json.hpp>", capture_output=True).returncode:
            pytest.skip("planner test requires nlohmann/json.hpp")
    else:
        includes.append("-I" + str(nlohmann_json.get_include()))
    exe = tmp_path_factory.mktemp("volume_fallback") / "probe"
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffunction-sections",
                    "-fdata-sections", "-Wl,--gc-sections", "-Iinclude", "-Isrc", "-Isrc/utils/include",
                    *includes, "tests/python/v2_volume_fallback_probe.cpp", "src/utils/base.cpp",
                    "src/v2/constant_table_cache.cpp", "-o", str(exe)], cwd=root, check=True)
    return exe


@pytest.mark.parametrize("direction", ["r2c", "c2r"])
@pytest.mark.parametrize("failure", ["none", "layout", "compile", "preflight", "metadata", "allocation", "analytic"])
def test_volume_optional_hybrid_fallback(volume_fallback_probe, tmp_path, direction, failure):
    env = {name: value for name, value in os.environ.items() if not name.startswith("FLAGFFT_")}
    env.update(FLAGFFT_PYTHON=str(volume_fallback_probe), FLAGFFT_V2_AUTOTUNE="off",
               FLAGFFT_V2_CACHE_DIR=str(tmp_path))
    if failure == "metadata":
        env["FLAGFFT_TEST_VOLUME_MISSING_ARG_NAMES"] = "1"
    outcome, counts = subprocess.check_output([volume_fallback_probe, direction, failure],
                                               text=True, env=env).splitlines()
    injected, compiles_after_fault = map(int, counts.split())
    assert (tmp_path / "missing-arg-names").is_file() == (failure == "metadata")
    assert injected == (failure != "none")
    if failure == "none":
        assert "decomposition=PlaneLocalHybrid," in outcome
        assert compiles_after_fault == 0
    elif failure == "allocation":
        assert outcome == "bad_alloc"
        assert compiles_after_fault == 0
    elif failure == "analytic":
        assert outcome == "injected analytic JIT error"
        assert compiles_after_fault == 1
    else:
        decomposition = "PlaneLocalCyclicCompactOuterFirst" if direction == "c2r" else "PlaneLocalCyclic"
        assert f"decomposition={decomposition})" in outcome
        assert compiles_after_fault > 0


def test_vector_inverse_plane_initialization(volume_fallback_probe, tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLAGFFT_")}
    env.update(FLAGFFT_PYTHON=str(volume_fallback_probe), FLAGFFT_V2_AUTOTUNE="off",
               FLAGFFT_V2_CACHE_DIR=str(tmp_path))
    plan, syncs = subprocess.check_output([volume_fallback_probe, "c2r", "vector"],
                                          text=True, env=env).splitlines()
    assert "workspace_bytes=557056, workspace_slots=2" in plan
    assert "launches_per_chunk=2, launches=2" in plan
    # The stub requests only the fused plane roots. Each preflight waits once.
    waits, tables = map(int, syncs.split())
    assert tables == 1
    assert waits == 2
