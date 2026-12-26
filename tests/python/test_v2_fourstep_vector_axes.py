"""Capacity and indexing checks for contiguous vector FourStep axes."""

from dataclasses import replace

import pytest

from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config


CAPS = HardwareCapabilities(
    warp_size=1, max_shared_memory_bytes=192 * 1024, multiprocessor_count=40,
    supports_matrix_unit=True, supports_packed_u64_io=False, supports_fp64=False,
)


def _generate(spec):
    kernel = generate_kernel(spec, select_config(CAPS, spec), CAPS)
    compile(kernel.source, "<vector fourstep>", "exec")
    return kernel


@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_even_terminal_shares_one_basis_across_column_blocks(direction):
    a, b = 256, 80
    head = TransformSpec(
        "stockham_stage", a * b, direction, stage_span=1, stage_radix=a,
        vector_dif_layout="power_axis", vector_dif_plane_pitch=a * b,
        vector_dif_batch_group=3, batch_hint=11,
    )
    tail = replace(head, stage_span=a, stage_radix=b, vector_dif_layout="matrix_suffix",
                   vector_dif_previous_radix=1, vector_dif_tile_hint=128)
    assert b % _generate(head).block_size == 0
    kernel = _generate(tail)
    assert kernel.block_size < a and a % kernel.block_size == 0
    assert kernel.batch_per_block == 3
    assert "roots_ptr + group" not in kernel.source
    assert "freq <" not in kernel.source
    assert "freq = 32 + tl.arange(0, 8)" in kernel.source
    assert f"dst + {a * b}, tl.reshape(even - odd" in kernel.source
    assert "tl.minimum(3, nbatch - begin)" in kernel.source
    with pytest.raises(ValueError):
        select_config(CAPS, replace(tail, vector_dif_tile_hint=64))
    with pytest.raises(ValueError):
        select_config(CAPS, replace(tail, length=a * (b - 1), stage_radix=b - 1))
    with pytest.raises(ValueError):
        select_config(CAPS, replace(head, length=a * (b - 2)))


@pytest.mark.parametrize("batch", [2, 3, 7, 19, 41])
def test_unpacked_stacked_grid_uses_outer_batch_index(batch):
    a, b, c = 117, 23, 30
    head = TransformSpec(
        "stockham_stage", a * b * c, "forward", n1=a, stage_span=1, stage_radix=a,
        vector_dif_layout="mixed_chain", vector_dif_plane_pitch=b * c * 128,
        vector_dif_batch_group=1, batch_hint=batch, vector_dif_stacked=True,
        vector_dif_tile_hint=64, vector_dif_wide=True,
    )
    middle = replace(head, stage_span=a, stage_radix=b, vector_dif_tile_hint=16)
    tail = replace(head, stage_span=a * b, stage_radix=c, vector_dif_previous_radix=b,
                   vector_dif_tile_hint=32)
    for spec in (head, middle, tail):
        kernel = _generate(spec)
        assert kernel.batch_per_block == 1
        assert "batch = tl.program_id(1).to(tl.int64)" in kernel.source
        assert "nbatch - begin" not in kernel.source


def test_padded_middle_has_independent_row_and_sample_counts():
    # The head stores a padded band per middle digit, but each such band
    # contains only the terminal sample count.
    a, b, c = 64, 128, 128
    spec = TransformSpec(
        "stockham_stage", a * b * c, "inverse", stage_span=1, stage_radix=a,
        vector_dif_layout="power_axis", vector_dif_plane_pitch=a * b * c + a * c,
        vector_dif_row_padding=a,
    )
    head = _generate(spec)
    assert f"dst += tile // {c // head.block_size} * {a}" in head.source
    middle = _generate(replace(spec, stage_span=a, stage_radix=b))
    assert f"digit * {a * c + a}" in middle.source
    tail = replace(spec, stage_span=a * b, stage_radix=c, vector_dif_layout="matrix_suffix",
                   vector_dif_previous_radix=b, vector_dif_tile_hint=c)
    assert f"strides=({2 * (a * b + a)}, 1)" in _generate(tail).source
    with pytest.raises(ValueError):
        select_config(CAPS, replace(spec, stage_span=a))


def test_short_middle_shares_phase_bank_across_column_tiles():
    a, b, c = 128, 4, 64
    tail = TransformSpec(
        "stockham_stage", a * b * c, "forward", stage_span=a * b, stage_radix=c,
        vector_dif_layout="matrix_suffix", vector_dif_plane_pitch=a * b * c,
        vector_dif_previous_radix=b, vector_dif_tile_hint=c, vector_dif_wide=True,
    )
    kernel = _generate(tail)
    assert f"band = group // {a // kernel.block_size}" in kernel.source
    assert f"roots_ptr + band * {2 * c * c}" in kernel.source
    with pytest.raises(ValueError):
        select_config(CAPS, replace(tail, vector_dif_tile_hint=c // 2))
