"""Host checks for legal per-axis replay, resource gates and whole-plan selection."""

import json
from pathlib import Path
import sys

import pytest

from flagfft_codegen.v2.cli import _resolve_config
from flagfft_codegen.v2.config import AxisLayout, HardwareCapabilities, TransformSpec, plan_axis_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from stockham_resources import execution_kernels, parse_kernel_notes, plan_cost
from tune_stockham_plan import choose_winner, confirmation_order


CAPS = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536)


def axis(col):
    axis = AxisLayout(512, 512, 512 ** 2, col)
    return TransformSpec("leaf_c2c", 512, input_axis=axis, output_axis=axis, batch_hint=512)


def test_axis_keys_are_specific_and_only_replay_legal_tiles(monkeypatch, tmp_path):
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "off")
    log = tmp_path / "axes.jsonl"
    monkeypatch.setenv("FLAGFFT_V2_AXIS_LOG", str(log))

    def config(col):
        return _resolve_config(axis(col), CAPS, tmp_path, "slice4", {}, False)[0]

    a, b = config(False), config(True)
    row, column = map(json.loads, log.read_text().splitlines())
    assert row["key"] != column["key"]
    assert a.fingerprint == row["selected"]
    assert b.fingerprint == column["selected"]
    target = next(k for k in column["tiles"] if k != column["selected"])
    monkeypatch.setenv("FLAGFFT_V2_OPT_AXIS_CONFIGS", json.dumps({column["key"]: target}))
    assert config(True).fingerprint == target
    assert config(False) == a
    monkeypatch.setenv("FLAGFFT_V2_OPT_AXIS_CONFIGS", json.dumps({column["key"]: "missing"}))
    with pytest.raises(ValueError, match="not legal"):
        config(True)
    monkeypatch.setenv("FLAGFFT_V2_OPT_AXIS_CONFIGS", "[]")
    with pytest.raises(ValueError, match="must map"):
        config(True)
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "online")
    with pytest.raises(ValueError, match="AUTOTUNE=off"):
        config(True)


def test_candidate_diversity():
    choices = plan_axis_candidates(CAPS, axis(True), "slice4")
    assert len({cfg.num_warps for cfg in choices}) > 1
    assert len({cfg.batch_pack for cfg in choices}) > 1
    assert len({cfg.stage_radices for cfg in choices}) > 1
    assert len(choices) == len(set(choices))


NOTES = """
    .name: axis
    .vgpr_count: 32
    .sgpr_count: 22
    .private_segment_fixed_size: 0
    .group_segment_fixed_size: 0
    .sgpr_spill_count: 0
    .vgpr_spill_count: 0
    .wavefront_size: 64
"""


@pytest.mark.parametrize("notes", [NOTES + NOTES, NOTES.split(".wavefront_size")[0],
                                  NOTES.replace("axis", "other")])
def test_require_one_complete_entry(notes):
    with pytest.raises(ValueError):
        parse_kernel_notes(notes, "axis")


@pytest.mark.parametrize("field, bad", [("private_segment_fixed_size", 4), ("vgpr_spill_count", 1),
                                         ("sgpr_spill_count", 1), ("wavefront_size", 32),
                                         ("lds_bytes", 65537), ("threads", 2048)])
def test_resource_gates_cover_every_kernel(field, bad):
    kernel = dict(parse_kernel_notes(NOTES, "axis"), kernel="axis", lds_bytes=8192, threads=64, barriers=2)
    limits = vars(CAPS)
    assert plan_cost([kernel, dict(kernel, vgpr_count=33)], limits) == (3, 8192, 44, 4)
    with pytest.raises(ValueError):
        plan_cost([kernel, dict(kernel, **{field: bad})], limits)


def test_plan_parse_and_finalists():
    description = ("-- Forward execution --\nrow=[kernel=a, alg=fft,warps=8], col=[kernel=b, warps=1]\n"
                   "-- Inverse execution --\nrow=[kernel=c, warps=2]")
    assert execution_kernels(description, "forward") == [("a", 8), ("b", 1)]
    assert execution_kernels(description, "inverse") == [("c", 2)]
    with pytest.raises(ValueError):
        execution_kernels(description.replace("warps=8", "missing"), "forward")
    trials = [dict(id=i, pilot_us=time, cost=cost) for i, (time, cost) in enumerate(
        [(31, 1), (21, 4), (20, 4), (20.1, 4), (21.5, 2), (23, 1)])] + [dict(id=6, rejected="spill")]
    assert confirmation_order(trials) == [0, 4, 2, 3, 1]


def test_column_stripes_require_plan_measurement():
    layout = AxisLayout(512, 512, 512 * 1024, True)
    spec = TransformSpec("leaf_c2c", 1024, input_axis=layout, output_axis=layout, batch_hint=512)
    choices = plan_axis_candidates(CAPS, spec, "slice4")
    assert not choices[0].stripe_output
    assert any(tile.stripe_output for tile in choices[1:])
    rows = plan_axis_candidates(CAPS, axis(False), "slice4")
    assert rows[0].algorithm == "stockham_reg" and not rows[0].stripe_output
    assert any(tile.packed_smem for tile in rows[1:])
    assert any(not tile.packed_smem and tile.algorithm == "coop_smem" for tile in rows[1:])


def test_consider_isolated_and_interleaved_timing():
    plans = [dict(pilot_us=90, samples_us=[51, 50, 52], cost=(1,)),
             dict(pilot_us=54, samples_us=[56, 55, 54], cost=(2,)),
             dict(pilot_us=51, samples_us=[60, 56, 58], cost=(1,))]
    assert choose_winner(plans) is plans[1]
    assert [r["score_us"] for r in plans] == [90, 55, 58]


@pytest.mark.parametrize("fresh, winner", [(20.1, 1), (21.0, 0), (40.0, 0)])
def test_recheck_in_fresh_process(monkeypatch, fresh, winner):
    import tune_stockham_plan as tuner

    control = dict(id=0, layout="auto", choices={}, score_us=21.0)
    candidate = dict(id=1, layout="columns", choices={"axis": "tile"}, score_us=20.0)
    reports = [tuner.replay(r["layout"], r["choices"]) for r in (control, candidate)]
    report = dict(winner=1, trials=[control, candidate], replay=reports[1])
    observed = []

    def measure(args, trial):
        observed.append(trial["id"])
        return (21.0, fresh)[trial["id"]]

    monkeypatch.setattr(tuner, "fresh_measurement", measure)
    tuner.confirm_selection(None, report)
    assert observed == [0, 1]
    assert report["winner"] == winner
    assert report["provisional_winner"] == 1
    assert report["replay"] == reports[winner]
    assert [r["fresh_us"] for r in report["trials"]] == [21.0, fresh]


def test_do_not_publish_unverified_plan(monkeypatch):
    import tune_stockham_plan as tuner

    report = dict(winner=1, trials=[dict(id=0, score_us=23.0), dict(id=1, score_us=18.0)])

    def invalid_plan(args, trial):
        raise RuntimeError("mismatched plan")

    monkeypatch.setattr(tuner, "fresh_measurement", invalid_plan)
    with pytest.raises(RuntimeError, match="mismatched plan"):
        tuner.confirm_selection(None, report)
