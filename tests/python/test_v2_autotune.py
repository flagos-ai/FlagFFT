"""Host qualification for V2 search, cache identity and import isolation."""

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from v2_device_fixtures import device_fixture

from flagfft_codegen.v2 import (
    TransformSpec,
    autotune_cache_path,
    autotune_limits_from_env,
    autotune_mode_from_env,
    capabilities_from_device,
    emit_v2_artifact,
    enumerate_configs,
    generate_kernel,
    generator_digest,
    load_autotuned_config,
    save_autotuned_config,
    select_config,
    validate_config,
)
from flagfft_codegen.v2 import autotune
from flagfft_codegen.v2.config import AxisLayout, PrimeCapacityError

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("cuda", "hcu", "maca", "ix", "musa", "ppu", "npu")
BACKENDS = {*PROFILES, "ascend", "metax", "hygon"}


def device(profile="maca"):
    return capabilities_from_device(device_fixture(profile, "80"))


@pytest.mark.parametrize("profile", PROFILES)
def test_candidate_matrix(profile):
    caps = device(profile)
    axis = AxisLayout(128, 128, 16384)
    specs = [
        TransformSpec("leaf_c2c", length, batch_hint=64)
        for length in (16, 64, 105, 1024, 2048)
    ] + [
        TransformSpec("leaf_c2c", 128, batch_hint=384, input_axis=axis,
                      output_axis=replace(axis, transposed=True)),
        TransformSpec("leaf_c2c", 128, n1=128, n2=128, batch_hint=256, io_layout="fourstep_row"),
        TransformSpec("prime_direct", 23, batch_hint=8),
    ]
    for spec in specs:
        for mode in ("slice4", "auto"):
            try:
                baseline = select_config(caps, spec, mode=mode)
            except PrimeCapacityError:
                with pytest.raises(PrimeCapacityError):
                    enumerate_configs(caps, spec, mode=mode)
                continue
            candidates = enumerate_configs(caps, spec, mode=mode, max_candidates=32)
            assert candidates[0] == baseline
            assert len(set(candidates)) == len(candidates) <= 32
            assert enumerate_configs(caps, spec, mode=mode, max_candidates=1) == [baseline]
            assert candidates[:8] == enumerate_configs(caps, spec, mode=mode)
            for config in candidates:
                validate_config(caps, spec, config)
                if not caps.is_simt:
                    assert config.num_warps == 1
                    assert config.exchange not in ("wave_gather", "tle_smem")
    fallback = TransformSpec("leaf_c2c", 16)
    assert enumerate_configs(caps, fallback, mode="fallback") == [select_config(caps, fallback, mode="fallback")]
    if not caps.supports_fp64:
        with pytest.raises(ValueError, match="FP64"):
            enumerate_configs(caps, replace(specs[0], dtype="complex128"))


def test_orthogonal_candidate_families():
    caps = device("cuda")
    candidates = enumerate_configs(device(), TransformSpec("leaf_c2c", 1024, batch_hint=64),
                                   max_candidates=32)
    assert {2, 4} <= {cfg.num_warps for cfg in candidates}
    assert {"dit_register", "dif_register", "ct2d_register"} <= {cfg.algorithm for cfg in candidates}
    assert len({cfg.batch_pack for cfg in candidates}) > 1

    wave = enumerate_configs(caps, TransformSpec("leaf_c2c", 64, batch_hint=64), max_candidates=32)
    assert any(cfg.algorithm == "wave_dif" for cfg in wave)

    spec = TransformSpec("leaf_c2c", 105, n1=105, n2=64, io_layout="fourstep_row", batch_hint=512)
    fourstep = enumerate_configs(caps, spec, max_candidates=32)
    assert {"table", "compute"} <= {cfg.fourstep_twiddle for cfg in fourstep}
    assert len({cfg.inner_pack for cfg in fourstep}) > 1
    assert {True, False} == {cfg.pfa_active(spec, caps) for cfg in fourstep}
    assert len({cfg.num_stages for cfg in fourstep}) > 1
    assert any(cfg.algorithm == "coop_smem" for cfg in fourstep)
    shared = enumerate_configs(caps, TransformSpec("leaf_c2c", 128, n1=128, n2=128,
                                                     io_layout="fourstep_row", batch_hint=512),
                               max_candidates=32)
    assert {1, 2} == {cfg.smem_buffers for cfg in shared if cfg.algorithm == "coop_smem"}
    assert {False, True} == {cfg.swizzle_smem for cfg in shared if cfg.algorithm == "coop_smem"}

    spec = TransformSpec("prime_leaf", 997, conv_length=2048, batch_hint=16)
    for profile in PROFILES:
        prime_caps = device(profile)
        try:
            prime = enumerate_configs(prime_caps, spec, max_candidates=32)
        except PrimeCapacityError:
            with pytest.raises(PrimeCapacityError):
                select_config(prime_caps, spec)
            continue
        for cfg in prime:
            validate_config(prime_caps, spec, cfg)
        if prime[0].algorithm == "coop_smem":
            assert len({cfg.num_warps for cfg in prime if cfg.algorithm == "coop_smem"}) > 1
            assert {1, 2} == {cfg.smem_buffers for cfg in prime if cfg.algorithm == "coop_smem"}


@pytest.mark.parametrize("batch", [1, 16])
def test_prime_search_keeps_cooperative_and_register_convolutions(batch):
    caps = device("cuda")
    spec = TransformSpec("prime_leaf", 997, conv_length=2048, batch_hint=batch)
    candidates = enumerate_configs(caps, spec)
    assert candidates[0] == select_config(caps, spec)
    assert {cfg.algorithm for cfg in candidates} == {"coop_smem", "stockham_reg"}
    assert {cfg.smem_buffers for cfg in candidates if cfg.algorithm == "coop_smem"} == {1, 2}
    assert {cfg.swizzle_smem for cfg in candidates} == {False, True}
    assert len({cfg.num_warps for cfg in candidates}) > 1
    assert {cfg.batch_pack for cfg in candidates} == ({1} if batch == 1 else {1, 2})


def test_register_stockham_candidate_order_and_layouts():
    for profile in ("maca", "ix"):
        caps = device(profile)
        spec = TransformSpec("leaf_c2c", 2048, batch_hint=64)
        stockham = [cfg for cfg in enumerate_configs(caps, spec) if cfg.algorithm == "stockham_reg"]
        assert {(16, 8, 16), (16, 16, 8)} <= {cfg.stage_radices for cfg in stockham}
        assert {"recurrence", "table"} <= {cfg.twiddle_mode for cfg in stockham}
        assert {"scalar", "packed_u64"} <= {cfg.io_mode for cfg in stockham}
        assert all(cfg.exchange == "register_permute" for cfg in stockham)
        with pytest.raises(ValueError, match="Stockham"):
            validate_config(caps, spec, replace(stockham[0], stage_radices=(16, 8, 3)))
    for layout in ("fourstep_row", "fourstep_col"):
        spec = TransformSpec("leaf_c2c", 128, n1=128, n2=128, io_layout=layout, batch_hint=128)
        pool = enumerate_configs(device("ppu"), spec)
        assert {4, 8, 16} <= {cfg.inner_pack for cfg in pool if cfg.algorithm == "stockham_reg"}
        assert any(cfg.stage_radices == (8, 4, 4) and cfg.inner_pack == 8
                   and cfg.smem_buffers == 2 and cfg.num_warps == 4 and not cfg.swizzle_smem
                   for cfg in pool)


@pytest.mark.parametrize("profile", ["cuda", "ix", "ppu"])
@pytest.mark.parametrize("length", [1024, 2048])
def test_default_search_includes_cooperative_phases(profile, length):
    caps = device(profile)
    dtype = "complex128" if caps.supports_fp64 else "complex64"
    spec = TransformSpec("leaf_c2c", length, dtype=dtype, batch_hint=64)
    candidates = enumerate_configs(caps, spec)
    shared = [cfg for cfg in candidates if cfg.algorithm == "coop_smem"]
    assert any(cfg.twiddle_mode == "table_recurrence" and cfg.swizzle_smem == caps.supports_smem_swizzle
               for cfg in shared)
    assert any(cfg.num_warps * caps.warp_size in (128, 256) for cfg in shared)


def test_default_search_couples_axis_pack_and_warps():
    caps = device("ix")
    for layout in ("fourstep_row", "fourstep_col"):
        spec = TransformSpec("leaf_c2c", 128, n1=128, n2=128, io_layout=layout, batch_hint=128)
        candidates = enumerate_configs(caps, spec)
        assert {4, 8} <= {cfg.inner_pack for cfg in candidates
                          if cfg.algorithm == "coop_smem" and cfg.num_warps > 1}
        assert any(cfg.algorithm == "wave_dif" and cfg.inner_pack == cfg.num_warps == 8
                   for cfg in candidates)
    axis = AxisLayout(128, 128, 16384, transposed=True)
    spec = TransformSpec("leaf_c2c", 128, input_axis=axis, output_axis=axis, batch_hint=128)
    assert any(cfg.algorithm == "wave_dif" and cfg.batch_pack == cfg.num_warps == 8
               for cfg in enumerate_configs(caps, spec))


@pytest.mark.parametrize("autotune_mode", ["off", "cache", "online"])
def test_ix_fp64_capability_applies_before_autotuning(monkeypatch, tmp_path, autotune_mode):
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", autotune_mode)
    caps = device("ix")
    assert not caps.supports_fp64
    with pytest.raises(ValueError, match="FP64"):
        emit_v2_artifact(
            spec=TransformSpec("leaf_c2c", 128, dtype="complex128"),
            caps=caps,
            mode="slice4",
            out_dir=tmp_path,
            prepare_autotune=True,
        )
    assert not list(tmp_path.iterdir())


@pytest.fixture
def tuned(monkeypatch):
    monkeypatch.setattr(autotune, "compiler_version", lambda: "1.0.test")
    caps = device()
    spec = TransformSpec("leaf_c2c", 1024, batch_hint=64)
    config = enumerate_configs(caps, spec)[1]
    evaluations = [{"config": config.to_dict(), "status": "ok", "relative_l2": 2e-7, "ms": .004}]
    return caps, spec, config, evaluations


def test_cache_identity_and_entry_validation(tmp_path, monkeypatch, tuned):
    caps, spec, cfg, evaluations = tuned
    path = save_autotuned_config(tmp_path, caps, spec, "slice4", cfg, evaluations=evaluations)
    assert load_autotuned_config(tmp_path, caps, spec, "slice4") == cfg
    for changed in (
        replace(spec, direction="inverse"),
        replace(spec, dtype="complex128"),
        replace(spec, input_axis=AxisLayout(8, 8, 2048, True)),
        replace(spec, output_axis=AxisLayout(8, 1028, 8224)),
    ):
        assert load_autotuned_config(tmp_path, caps, changed, "slice4") is None
    assert load_autotuned_config(tmp_path, replace(caps, multiprocessor_count=200), spec, "slice4") is None
    assert load_autotuned_config(tmp_path, caps, spec, "slice3") is None
    with monkeypatch.context() as patch:
        patch.setattr(autotune, "compiler_version", lambda: "2.0.test")
        assert load_autotuned_config(tmp_path, caps, spec, "slice4") is None
    with monkeypatch.context() as patch:
        patch.setattr(autotune, "generator_digest", lambda: "0" * 64)
        assert load_autotuned_config(tmp_path, caps, spec, "slice4") is None
    payload = json.loads(path.read_text())
    entry = next(iter(payload["entries"].values()))
    assert entry["identity"]["generator_digest"] == generator_digest()
    assert entry["identity"]["compiler_version"] == "1.0.test"
    entry["identity"]["compiler_version"] = "stale"
    path.write_text(json.dumps(payload))
    assert load_autotuned_config(tmp_path, caps, spec, "slice4") is None
    path.write_text("{broken")
    assert load_autotuned_config(tmp_path, caps, spec, "slice4") is None


def test_concurrent_atomic_cache_preserves_failures(tmp_path, tuned):
    caps, spec, cfg, evaluations = tuned
    failures = [{"status": reason, "message": reason} for reason in
                ("compile_error", "launch_error", "accuracy_error", "budget_exceeded")]
    with ThreadPoolExecutor(max_workers=8) as workers:
        def save(batch):
            return save_autotuned_config(tmp_path, caps, replace(spec, batch_hint=batch),
                                         "slice4", cfg, evaluations=evaluations + failures)
        assert set(workers.map(save, range(1, 17))) == {autotune_cache_path(tmp_path, caps)}
    path = autotune_cache_path(tmp_path, caps)
    payload = json.loads(path.read_text())
    assert len(payload["entries"]) == 16
    for batch in range(1, 17):
        assert load_autotuned_config(tmp_path, caps, replace(spec, batch_hint=batch), "slice4") == cfg
    assert all(entry["evaluations"][1:] == failures for entry in payload["entries"].values())
    assert sorted(file.suffix for file in path.parent.iterdir()) == [".json", ".lock"]
    with pytest.raises(ValueError, match="winner"):
        save_autotuned_config(tmp_path, caps, spec, "slice4", cfg, evaluations=failures)
    save_autotuned_config(tmp_path, caps, spec, "slice4", None, evaluations=failures)
    assert load_autotuned_config(tmp_path, caps, spec, "slice4") is None


def test_cli_cache_and_overrides(tmp_path, monkeypatch, tuned):
    caps, spec, cfg, evaluations = tuned
    save_autotuned_config(tmp_path, caps, spec, "slice4", cfg, evaluations=evaluations)
    args = dict(spec=spec, caps=caps, out_dir=tmp_path, mode="slice4")
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "off")
    baseline = emit_v2_artifact(**args)
    assert "autotune_cache_hit" not in baseline
    assert baseline["config"] == select_config(caps, spec, mode="slice4").to_dict()
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "cache")
    cached = emit_v2_artifact(**args)
    assert cached["autotune_cache_hit"] and cached["config"] == cfg.to_dict()
    override = emit_v2_artifact(**args, overrides={"num_warps": baseline["num_warps"]})
    assert "autotune_cache_hit" not in override and override["config"] == baseline["config"]
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "online")
    args["spec"] = replace(spec, direction="inverse")
    search = emit_v2_artifact(**args, prepare_autotune=True)["autotune_search"]
    assert search["candidates"][0] == select_config(caps, args["spec"], mode="slice4").to_dict()


@pytest.mark.parametrize(("name", "value"), [
    ("FLAGFFT_V2_AUTOTUNE", "bogus"), ("FLAGFFT_V2_AUTOTUNE", ""),
    ("FLAGFFT_V2_AUTOTUNE", "1"), ("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES", "0"),
    ("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES", "33"), ("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES", "2.5"),
    ("FLAGFFT_V2_AUTOTUNE_BUDGET_MS", "NaN"), ("FLAGFFT_V2_AUTOTUNE_BUDGET_MS", "-1"),
    ("FLAGFFT_V2_AUTOTUNE_BUDGET_MS", "inf"), ("FLAGFFT_V2_AUTOTUNE_BUDGET_MS", ""),
])
def test_invalid_environment(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        emit_v2_artifact(spec=TransformSpec("leaf_c2c", 16), caps=device(), out_dir=tmp_path)


def test_default_environment(monkeypatch):
    for name in ("AUTOTUNE", "AUTOTUNE_MAX_CANDIDATES", "AUTOTUNE_BUDGET_MS"):
        monkeypatch.delenv("FLAGFFT_V2_" + name, raising=False)
    assert autotune_mode_from_env() == "off"
    assert autotune_limits_from_env() == (8, None)
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE_BUDGET_MS", "12.5")
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE_MAX_CANDIDATES", "32")
    assert autotune_limits_from_env() == (32, 12.5)


def test_no_vendor_literals_or_legacy_imports():
    for name in ("config.py", "autotune.py", "cli.py", "__init__.py"):
        path = ROOT / "python" / "flagfft_codegen" / "v2" / name
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value.lower() not in BACKENDS, (name, node.lineno)
            if isinstance(node, ast.ImportFrom):
                assert node.level < 2 or node.module == "artifacts"
    subprocess.run([sys.executable, "-c", """
import sys
class RejectLegacy:
    def find_spec(self, fullname, *args):
        if fullname.startswith('flagfft_codegen.kernels_') or fullname == 'triton':
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectLegacy())
import flagfft_codegen.v2 as v2
assert 'flagfft_codegen.v2.cli' not in sys.modules
assert callable(v2.emit_v2_artifact)
assert not any(name.startswith('flagfft_codegen.kernels_') for name in sys.modules)
"""], env=dict(os.environ, PYTHONPATH=str(ROOT / "python")), check=True)


def test_wide_fp64_cooperative_candidate_in_default_budget():
    caps = capabilities_from_device(device_fixture(
        "cuda", "sm_80", max_dynamic_shared_memory=166912, shared_memory_per_block=49152,
    ))
    spec = TransformSpec("leaf_c2c", 2048, batch_hint=64, dtype="complex128")
    for direction in ("forward", "inverse"):
        configs = enumerate_configs(caps, replace(spec, direction=direction))
        assert len(configs) == 8
        assert any(
            cfg.algorithm == "coop_smem" and cfg.twiddle_mode == "table_recurrence"
            and cfg.num_warps == 8 and cfg.swizzle_smem for cfg in configs[:3]
        )


def test_packed_wave_transposes_complex_values_once():
    caps = device("ix")
    axis = AxisLayout(64, 72, 64 * 72)
    spec = TransformSpec("leaf_c2c", 64, batch_hint=64, input_axis=axis,
                         output_axis=replace(axis, transposed=True))
    config = replace(select_config(caps, spec, mode="slice4"),
                     algorithm="wave_dif", exchange="wave_gather", io_mode="packed_u64",
                     wave_radix=1, reorder_output_in_wave=True, batch_pack=4,
                     block_size=256, num_warps=4, twiddle_mode="table")
    source = generate_kernel(spec, config, caps).source
    assert source.count("tl.trans(z)") == 1
    assert "tl.trans(r)" not in source and "tl.trans(i)" not in source
    assert "tl.store(tl.cast(out_ptr, tl.pointer_type(tl.uint64)) + (out_base + (idx) * 72), z, mask=valid)" in source


@pytest.mark.parametrize("kind", ["bluestein_prepare_row", "bluestein_pointwise_col", "bluestein_finish_row"])
def test_bluestein_axes_prepare_and_replay(kind, tmp_path, monkeypatch):
    caps = device("ppu")
    spec = TransformSpec(kind, 8191, n1=128, n2=128, conv_length=16384, batch_hint=1)
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "online")
    args = dict(spec=spec, caps=caps, out_dir=tmp_path, mode="slice3")
    search = emit_v2_artifact(**args, prepare_autotune=True)["autotune_search"]
    candidates = enumerate_configs(caps, spec, mode="slice3")
    assert search["candidates"] == [cfg.to_dict() for cfg in candidates]
    assert candidates[0] == select_config(caps, spec, mode="slice3")
    assert len(candidates) > 1
    if kind == "bluestein_pointwise_col":
        assert all(cfg.batch_pack == 1 for cfg in candidates)
    winner = candidates[-1]
    save_autotuned_config(tmp_path, caps, spec, "slice3", winner,
                          evaluations=[{"config": winner.to_dict(), "status": "ok", "ms": 0.01}],
                          expected_identity=search["identity"])
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "cache")
    replay = emit_v2_artifact(**args)
    assert replay["autotune_cache_hit"]
    assert replay["config"] == winner.to_dict()


def test_wide_leaf_uses_dense_grid_and_cta_capacity():
    caps = device("ix")
    spec = TransformSpec("leaf_c2c", 16384, batch_hint=64)
    cfg = select_config(caps, spec)
    assert cfg.algorithm == "stockham_reg"
    assert cfg.num_warps * caps.warp_size * caps.register_file_bytes_per_thread >= 2 * 16384 * 8
    kernel = generate_kernel(spec, cfg, caps)
    assert kernel.batch_per_block == 1
    assert kernel.config.stage_radices
    for less in (replace(caps, register_file_bytes_per_thread=128),
                 replace(caps, supports_wave_gather=False)):
        with pytest.raises(ValueError):
            select_config(less, spec)
    with pytest.raises(ValueError):
        select_config(caps, replace(spec, batch_hint=1))


def test_fourstep_register_exchange_limits_pack_and_warps():
    caps = device("maca")
    spec = TransformSpec("leaf_c2c", 476, dtype="complex128", n1=390, n2=476,
                         io_layout="fourstep_col", batch_hint=390)
    cfg = select_config(caps, spec, mode="slice2")
    assert cfg.algorithm == "ct2d_register" and cfg.num_warps >= 2
    with pytest.raises(ValueError, match="launch register budget"):
        select_config(caps, spec, mode="slice2", overrides={"num_warps": 1, "inner_pack": 4})


@pytest.mark.parametrize("batch", [1, 64])
def test_bounded_global_stage_has_batch_independent_source(batch, tmp_path, monkeypatch):
    caps = device("npu")
    spec = TransformSpec("stockham_stage", 663000, stage_span=15, stage_radix=13, batch_hint=batch)
    cfg = select_config(caps, spec, mode="slice2")
    other = replace(spec, batch_hint=2 * batch)
    src = generate_kernel(spec, cfg, caps)
    assert cfg.block_size * 4 * 13 * spec.complex_bytes <= caps.max_shared_memory_bytes // 4
    assert src.source == generate_kernel(other, select_config(caps, other, mode="slice2"), caps).source
    assert len(src.source.splitlines()) < 1000
    monkeypatch.setenv("FLAGFFT_V2_AUTOTUNE", "off")
    first = emit_v2_artifact(spec=spec, caps=caps, out_dir=tmp_path, mode="slice2")
    path = Path(first["module_path"])
    stamp = path.stat().st_mtime_ns
    second = emit_v2_artifact(spec=other, caps=caps, out_dir=tmp_path, mode="slice2")
    assert second["module_path"] == first["module_path"]
    assert path.stat().st_mtime_ns == stamp


@pytest.mark.parametrize("kind,eligible", [("leaf_c2c", True), ("stockham_stage", False)])
def test_trace_preserves_cli_json_and_cache_identity(tmp_path, kind, eligible):
    spec = dict(kind=kind, length=64)
    if not eligible:
        spec.update(stage_span=1, stage_radix=8)
    args = [sys.executable, "-m", "flagfft_codegen.v2.cli", "--spec-json", json.dumps(spec),
            "--device-json", json.dumps(device_fixture("ppu")), "--out-dir", str(tmp_path),
            "--mode", "slice2", "--prepare-autotune"]

    def run(trace):
        env = dict(os.environ, FLAGFFT_V2_TRACE_PLAN=trace, FLAGFFT_V2_AUTOTUNE="online")
        return subprocess.run(args, capture_output=True, text=True, check=True, env=env)

    before = run("0")
    snapshot = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    after = run("1")
    assert before.stdout == after.stdout
    assert ("autotune_search" in json.loads(after.stdout)) == eligible
    assert "[flagfft-v2-plan]" not in before.stderr
    assert ("eligibility=supported" if eligible else "eligibility=unsupported_kind") in after.stderr
    assert {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()} == snapshot


@pytest.mark.parametrize("boundary,direction", [("packed_r2c", "forward"), ("packed_c2r", "inverse")])
def test_wide_real_preflight_codegen(boundary, direction):
    caps = device("cuda")
    spec = TransformSpec("leaf_c2c", 8192, direction, real_boundary=boundary, batch_hint=64,
                         preflight_launch=True, factors=(16, 16, 16, 2))
    cfg = select_config(caps, spec, mode="slice2")
    assert cfg.algorithm == "stockham_reg" and cfg.stage_radices == (16, 8, 8, 8)
    assert cfg.num_warps == 16
    # Exercise the explicit leaf, independent of the default plan's CTA guard.
    kernel = generate_kernel(spec, cfg, caps)
    if boundary == "packed_r2c":
        assert kernel.source.count("tl.gather(") == 2
        assert "_peer_idx = tl.broadcast_to(" in kernel.source
        assert "_phase_pair = tl.load(" in kernel.source
    else:
        assert "tl.gather(" not in kernel.source
    larger = replace(spec, batch_hint=128)
    assert kernel.source == generate_kernel(larger, select_config(caps, larger, mode="slice2"), caps).source
    for less in (replace(caps, register_file_bytes_per_thread=255),
                 replace(caps, max_threads_per_block=511)):
        with pytest.raises(ValueError, match="stockham_stage"):
            select_config(less, spec, mode="slice2")
