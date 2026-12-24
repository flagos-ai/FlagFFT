"""Exercise the single-row FourStep contract on non-benchmark factorizations."""

from dataclasses import replace

import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config


CAPS = HardwareCapabilities(
    warp_size=1, max_shared_memory_bytes=192 * 1024, multiprocessor_count=40,
    supports_matrix_unit=True, supports_packed_u64_io=False, supports_fp64=False,
)


def _digit(first, middle, last, index):
    radix = (first, middle, last)[index]
    stride = 1 << (first - 1).bit_length()
    return TransformSpec(
        "stockham_stage", first * middle * last, "forward", n1=first,
        stage_span=(1, first, first * middle)[index], stage_radix=radix,
        vector_dif_layout="mixed_chain", vector_dif_plane_pitch=stride * middle * last,
        vector_dif_previous_radix=middle if index == 2 else 0,
        vector_dif_tile_hint=1 << ((radix - 1).bit_length() - int(index == 0)),
        vector_dif_wide=True, single_complex_fourstep=True, batch_hint=1,
    )


@pytest.mark.parametrize("first,middle,last", [(113, 19, 23), (227, 51, 45), (254, 32, 64)])
def test_rotated_half_spectrum_and_matrix_suffix(first, middle, last):
    for index in range(3):
        spec = _digit(first, middle, last, index)
        cfg = select_config(CAPS, spec)
        kernel = generate_kernel(spec, cfg, CAPS)
        assert kernel.source.count("tl.dot(") == 1
        if index == 0:
            assert 2 * cfg.tile_size > first
            assert "_cmul(" in kernel.source
        else:
            assert cfg.tile_size >= spec.stage_radix
            assert (1 << (first - 1).bit_length()) % cfg.block_size == 0


@pytest.mark.parametrize("fields", [
    {"batch_hint": 2}, {"packed_fourstep_axis": True}, {"vector_dif_batch_group": 2},
    {"real_boundary": "packed_r2c_direct"},
])
def test_single_fourstep_rejects_incompatible_layout(fields):
    with pytest.raises(ValueError):
        replace(_digit(113, 19, 23, 0), **fields)


def test_single_fourstep_rejects_invalid_reduction():
    for spec in (replace(_digit(113, 19, 23, 2), vector_dif_previous_radix=17),
                 replace(_digit(113, 19, 23, 1), vector_dif_tile_hint=0)):
        with pytest.raises(ValueError):
            select_config(CAPS, spec)


def test_binary_suffix_only():
    with pytest.raises(ValueError):
        select_config(CAPS, _digit(64, 64, 32, 0))
    for index in (1, 2):
        spec = _digit(64, 64, 32, index)
        cfg = select_config(CAPS, spec)
        assert cfg.block_size == 64
        assert generate_kernel(spec, cfg, CAPS).requires_root_table


@pytest.mark.parametrize("stage", ["mix", "finish"])
def test_single_matrix_tiles_do_not_change_default(stage):
    spec = TransformSpec(
        "direct_dft", 181 * 193, "inverse", n1=181, n2=193,
        matrix_fourstep_stage=stage, matrix_fourstep_tiled_mix=True,
        matrix_fourstep_direct_half_mix=stage == "mix",
        matrix_fourstep_plane_accumulator=stage == "finish",
    )
    single = replace(spec, single_complex_fourstep=True)
    cfg = select_config(CAPS, single)
    assert (cfg.block_size, cfg.tile_size) == (32, 128 if stage == "mix" else 64)
    assert cfg != select_config(CAPS, spec)
    assert generate_kernel(single, cfg, CAPS).requires_root_table
