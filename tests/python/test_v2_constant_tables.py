"""Exercise V2 constant-table lifetime with a host-only adaptor."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_constant_table_cache(tmp_path):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("requires a C++20 compiler")
    exe = tmp_path / "constant_table_cache"
    subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
         "-I", str(ROOT), "-I", str(ROOT / "include"), "-I", str(ROOT / "src"),
         str(ROOT / "tests/python/v2_constant_table_probe.cpp"),
         str(ROOT / "src/adaptor/context.cpp"), "-o", str(exe)],
        check=True,
    )
    subprocess.run([exe], check=True)


@pytest.mark.parametrize(("backend", "native"), [
    ("cuda", True), ("hcu", True), ("maca", True), ("musa", True),
    ("ppu", True), ("ix", False), ("npu", False),
])
def test_workspace_stream_id_capability(backend, native):
    text = (ROOT / f"src/adaptor/backend/{backend}/adaptor.cpp").read_text()
    assert f"has_native_stream_id() noexcept {{ return {str(native).lower()}; }}" in text
    identity = re.search(r"bool try_stream_id\([^\n]* noexcept \{(.*?)\n?\}", text, re.S)
    assert identity and "throw" not in identity[1] and "check(" not in identity[1]
