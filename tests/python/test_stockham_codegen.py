"""V2 Stockham stage cache identity and specialization checks."""

import ast
from pathlib import Path

import pytest

from flagfft_codegen.v2.capabilities import HardwareCapabilities
from flagfft_codegen.v2.cli import emit_v2_artifact
from flagfft_codegen.v2.config import TransformSpec


def emit_stage(out_dir, n, span, block=32):
    return emit_v2_artifact(
        spec=TransformSpec(kind="stockham_stage", length=n, stage_radix=8, stage_span=span),
        caps=HardwareCapabilities(warp_size=32), out_dir=out_dir, mode="slice4",
        overrides={"block_size": block},
    )


def test_repeated_radix_stages_have_distinct_modules(tmp_path):
    metadata = [emit_stage(tmp_path, 512, span) for span in (1, 8, 64)]
    assert len({entry["module_path"] for entry in metadata}) == 3
    assert len({entry["kernel_name"] for entry in metadata}) == 3
    for entry in metadata:
        ast.parse(Path(entry["module_path"]).read_text())


@pytest.mark.parametrize("span", [-1, 3, 1024])
def test_reject_invalid_stage_span(span, tmp_path):
    with pytest.raises(ValueError, match="span"):
        emit_stage(tmp_path, 512, span)


def test_butterfly_block_identity_matches_launch_metadata(tmp_path):
    blocks = (8, 16, 32, 64, 128)
    metadata = [emit_stage(tmp_path, 1024, 1, block) for block in blocks]
    assert len({entry["module_path"] for entry in metadata}) == len(blocks)
    assert [entry["block_size"] for entry in metadata] == list(blocks)


@pytest.mark.parametrize("block", [0, -1, 3])
def test_reject_invalid_butterfly_block(block, tmp_path):
    with pytest.raises(ValueError, match="block"):
        emit_stage(tmp_path, 1024, 1, block)
