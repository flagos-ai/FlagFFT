# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "flagfft_run_tests", ROOT / "tools" / "run_tests.py"
)
assert SPEC is not None and SPEC.loader is not None
RUN_TESTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN_TESTS)


@pytest.fixture
def operators():
    return RUN_TESTS.load_operators(ROOT / "conf" / "operators.yaml")


@pytest.fixture
def matrix():
    return RUN_TESTS.load_test_matrix(ROOT / "conf" / "test_matrix.yaml")


# A CPU stand-in for the native capture.  It speaks the same stdin/stdout
# protocol as capture.cpp, so the runner's pipe path, plan parsing and
# comparison are exercised for real without a GPU.
FAKE_CAPTURE = """#!{python}
import os
import sys

import numpy as np

sys.path.insert(0, {tools!r})
import run_tests

args = dict(arg[2:].split("=", 1) for arg in sys.argv[1:])
if args.get("input") != "-" or args.get("output-dir") != "-":
    print("fake capture requires stream mode", file=sys.stderr)
    sys.exit(2)
implementation = args["implementation"]
api, direction = args["api"], args["direction"]
shape = tuple(int(n) for n in args["shape"].replace("x", ",").split(","))
batch = int(args["batch"])
if os.environ.get("FAKE_CAPTURE_BATCH_REPORT", "1") == "1":
    execution_batch = int(os.environ.get("FAKE_CAPTURE_EXECUTION_BATCH", str(batch)))
    print(f"[capture-batch] requested={{batch}} execution={{execution_batch}}", file=sys.stderr)
mode = os.environ.get("FAKE_CAPTURE_PLATFORM_MODE", "ok")
if implementation == "platform" and mode == "error":
    print("platform capture failed", file=sys.stderr)
    sys.exit(1)

in_shape = run_tests.input_shape(api, shape, batch)
in_dtype = run_tests.raw_dtype(api, is_input=True)
wanted = run_tests.product(in_shape) * in_dtype.itemsize
raw = sys.stdin.buffer.read(wanted)
if len(raw) != wanted:
    print(f"short input: {{len(raw)}} of {{wanted}}", file=sys.stderr)
    sys.exit(3)
value = np.frombuffer(raw, dtype=in_dtype).reshape(in_shape)

hang = os.environ.get("FAKE_CAPTURE_HANG", "")
hang_direction = os.environ.get("FAKE_CAPTURE_HANG_DIRECTION", "inverse")
if hang == implementation and direction == hang_direction:
    pid_file = os.environ.get("FAKE_CAPTURE_PID_FILE")
    if pid_file:
        with open(pid_file, "w") as stream:
            stream.write(str(os.getpid()))
    import time

    time.sleep(60)

reference = run_tests.numpy_reference(value, api, shape, direction)
out_dtype = run_tests.raw_dtype(api, is_input=False)
output = np.ascontiguousarray(reference.astype(out_dtype))
if implementation == "platform" and mode == "corrupt":
    output.reshape(-1)[0] += 100

sys.stderr.write(
    "===== FLAGFFT PLAN BEGIN =====\\n" + {plan!r} + "===== FLAGFFT PLAN END =====\\n"
)
sys.stderr.flush()
sys.stdout.buffer.write(output.tobytes())
sys.stdout.buffer.flush()
"""

PLAN = 'LeafPlan(n=256, factors=[4,4,4,4])\nCompiledRawLeaf(kernel="fft")\n'


def fake_capture(tmp_path):
    """Write the CPU capture stand-in and return its executable path."""
    script = tmp_path / "fake_capture"
    script.write_text(
        FAKE_CAPTURE.format(
            python=sys.executable,
            tools=str(ROOT / "tools"),
            plan=PLAN,
        )
    )
    script.chmod(0o755)
    return script


def test_optest_records_cases_on_the_scheduled_device(tmp_path):
    build = tmp_path / "build"
    capture_dir = build / "ctest"
    capture_dir.mkdir(parents=True)
    (build / "CMakeCache.txt").write_text("BACKEND:STRING=PPU\n")
    fake_capture(capture_dir).rename(capture_dir / "numpy_fft_capture")
    cli = build / "flagfft-cli"
    cli.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == '3'\n"
        "assert os.environ['PPU_VISIBLE_DEVICES'] == '3'\n"
        "print(json.dumps({'cases': [{'timing': {"
        "'flagfft_median_ms': 0.01, 'ref_median_ms': 0.02, 'speedup': 2.0"
        "}}]}))\n"
    )
    cli.chmod(0o755)
    env = {
        **os.environ,
        "FLAGFFT_BUILD_DIR": str(build),
        "FLAGFFT_OPTEST_FULL": "0",
        "FLAGFFT_NUMPY_CAPTURE_FULL_BATCH": "0",
        "FAKE_CAPTURE_PLATFORM_MODE": "corrupt",
        "CUDA_VISIBLE_DEVICES": "3",
        "PPU_VISIBLE_DEVICES": "0",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    op = "1d_ct_single_c2c"
    for path, option, argument, phase in (
        ("tests/", "--ref", "cpu", "accuracy"),
        ("benchmark/", "--level", "core", "performance"),
    ):
        output = tmp_path / f"{phase}.json"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             path, "-m", op, "--quick", "--record", "json", "--output", str(output),
             option, argument],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        data = json.loads(output.read_text())
        if phase == "accuracy":
            assert len(data) == 4
            assert all(case["result"] == "passed" for case in data.values())
            assert all(case["platform_accuracy"]["status"] == "Failed" for case in data.values())
        else:
            assert data[op]["result"] == "passed"
            assert len(data[op]["details"]) == 2
            for dtype in data[op]["details"]:
                assert dtype["native_baseline_skip_reason"]
                assert len(dtype["result"]) == 2
                for timing in dtype["result"]:
                    assert timing["latency"] == 0.01
                    assert timing["speedup"] is None


def summary_op_entry(summary, op_id):
    """Look one operator up in the flat, FlagGems-shaped summary array."""
    assert isinstance(summary, list), "summary.json must be a flat array"
    return next(entry for entry in summary if entry["operator"] == op_id)


def test_acceptance_has_30_ordered_operators_and_distinct_cases(operators, matrix):
    apis = RUN_TESTS.OP_APIS
    expected_ids = [f"{group}_{api}" for group in RUN_TESTS.GROUPS for api in apis]
    assert [op["id"] for op in operators] == expected_ids
    assert "combinations" not in matrix
    cases = RUN_TESTS.expand_all_test_cases(operators, matrix)
    assert len(cases) == 400
    assert len({case["case_id"] for case in cases}) == len(cases)
    assert {case["op_id"] for case in cases} == set(expected_ids)
    assert {case["dtype"] for case in cases} == set(RUN_TESTS.FLAGGEMS_DTYPES)
    assert {case["placement"] for case in cases} == {"out-of-place"}
    for op in operators:
        op_cases = [case for case in cases if case["op_id"] == op["id"]]
        batch_key = (
            op["batch"]
            if op["rank"] == 1
            else f"{op['rank']}d" if op["batch"] == "single" else f"{op['rank']}d_batch"
        )
        assert {case["batch"] for case in op_cases} == set(matrix["batches"][batch_key])
        assert {case["dtype"] for case in op_cases} == set(op["dtypes"])
        for dtype in op["dtypes"]:
            api = RUN_TESTS.API_BY_PRECISION[op["api"]][dtype]
            dtype_cases = [case for case in op_cases if case["dtype"] == dtype]
            assert {case["api"] for case in dtype_cases} == {api}
            assert {case["direction"] for case in dtype_cases} == set(RUN_TESTS.DIRECTIONS[api])
        assert {case["placement"] for case in op_cases} == {"out-of-place"}


def test_requested_sizes_and_batch_counts(matrix):
    assert matrix["sizes_1d_ct"] == [16, 210, 1024, 2048]
    assert matrix["sizes_1d_fourstep"] == [16384, 46189, 185640, 340200, 524288, 663000]
    assert matrix["sizes_1d_prime"] == [23, 1009, 8191, 16381, 524287]
    assert matrix["sizes_2d"] == [
        [64, 64],
        [128, 128],
        [2048, 2048],
        [46189, 48],
        [32, 46189],
    ]
    assert matrix["sizes_3d"] == [
        [16, 16, 16],
        [32, 32, 32],
        [16, 997, 64],
        [128, 2048, 64],
        [256, 256, 256],
    ]
    assert matrix["batches"] == {
        "single": [1],
        "batch": [64],
        "2d": [1],
        "2d_batch": [4],
        "3d": [1],
        "3d_batch": [4],
    }


def test_group_selection_and_alias_do_not_duplicate_cases(operators, matrix):
    cases = RUN_TESTS.expand_test_cases(operators, matrix, "1d_prime_batch,1d_bs_batch")
    prime_ref = next(op["sizes"] for op in operators if op.get("algorithm") == "prime")
    assert len(cases) == len(matrix[prime_ref]) * len(matrix["batches"]["batch"]) * 8
    assert {case["algorithm"] for case in cases} == {"prime"}
    assert {case["batch"] for case in cases} == set(matrix["batches"]["batch"])
    assert {case["rank"] for case in cases} == {1}


def test_fourstep_cases_require_a_fourstep_runtime_plan():
    case = {"algorithm": "fourstep"}
    assert RUN_TESTS.fourstep_path_error(case, PLAN) == (
        "four-step operator selected a plan without a FourStep node"
    )
    assert RUN_TESTS.fourstep_path_error(case, "FourStep(n=16384)\n") is None


@pytest.mark.parametrize("node", [
    "V2MatrixFourStep(55x77, direct_input=1)",
    "V2VectorDIF(n=8192, stages=3, radix=32)",
    "V2PackedVectorDIF(half=4096, batch_chunk=2)",
])
def test_fourstep_accepts_slice4_execution(node):
    plan = f"V2Router(mode=slice4)\n\n-- Forward execution --\n{node}\n"
    assert RUN_TESTS.fourstep_path_error({"algorithm": "fourstep"}, plan) is None


@pytest.mark.parametrize("plan", [
    None, "", "V2Router(mode=slice4)",
    "V2Router(mode=slice4)\nV2Leaf(n=256)",
    "V2Router(mode=slice4)\nV2BluesteinFourStep(n=97, ...)",
    "V2Router(mode=slice4)\nV2VectorDIF(n=256, stages=1, radix=256)",
    "V2Router(mode=slice4)\nV2ThreeDim(first=V2MatrixFourStep(55x77, ...))",
    "V2Router(mode=slice3)\nV2VectorDIF(n=8192, stages=3, radix=32)",
])
def test_fourstep_rejects_missing_or_unrelated_execution(plan):
    assert RUN_TESTS.fourstep_path_error({"algorithm": "fourstep"}, plan)


def test_fourstep_checks_requested_direction():
    case = {"algorithm": "fourstep", "direction": "inverse"}
    plan = ("V2Router(mode=slice4)\n-- Forward execution --\nV2FusedFourStep(n=8192)\n"
            "-- Inverse execution --\nV2Leaf(n=8192)")
    assert RUN_TESTS.fourstep_path_error(case, plan)
    assert RUN_TESTS.fourstep_path_error(dict(case, direction="forward"), plan) is None
    assert RUN_TESTS.fourstep_path_error(dict(case, require_fourstep_plan=False), None) is None


@pytest.mark.parametrize("backend", ["ix", "npu"])
def test_unsupported_fp64_is_omitted_from_case_totals(operators, matrix, backend):
    op = operators[0]
    expanded = RUN_TESTS.expand_test_cases([op], matrix, "1d_ct_single")
    cases, omitted = RUN_TESTS.filter_unsupported_dtypes([op], expanded, backend)
    assert omitted == {op["id"]: {"torch.float64": RUN_TESTS.UNSUPPORTED_FP64_BACKENDS[backend]}}
    assert cases
    assert all(case["dtype"] == "torch.float32" for case in cases)
    assert len(cases) == len(expanded) // 2


def test_ix_backend_detection_and_fp64_policy(tmp_path, operators, matrix):
    build_dir = tmp_path / "ix-build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text("BACKEND:STRING=IX\n")
    assert RUN_TESTS.detect_backend(build_dir) == "ix"

    assert "FP64" in RUN_TESTS.UNSUPPORTED_FP64_BACKENDS["ix"]
    assert RUN_TESTS.dtype_skip_reason("torch.float32", "ix") is None
    assert RUN_TESTS.dtype_skip_reason("torch.float64", "ix")


def test_npu_backend_detection_and_fp64_policy(tmp_path, operators, matrix):
    build_dir = tmp_path / "npu-build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text("BACKEND:STRING=NPU\n")
    assert RUN_TESTS.detect_backend(build_dir) == "npu"
    assert "Ascend 910B" in RUN_TESTS.UNSUPPORTED_FP64_BACKENDS["npu"]
    assert RUN_TESTS.dtype_skip_reason("torch.float32", "npu") is None
    assert RUN_TESTS.dtype_skip_reason("torch.float64", "npu")


def test_npu_benchmark_parser_accepts_sip_reference_timing():
    payload = {
        "cases": [
            {
                "timing": {
                    "flagfft_median_ms": 1.25,
                    "ref_median_ms": 2.5,
                    "speedup": 2.0,
                },
                "plan_description": PLAN,
            }
        ]
    }
    result = RUN_TESTS.parse_perf_result(json.dumps(payload), backend="npu")
    assert result["status"] == "Passed"
    assert result["flagfft_median_ms"] == 1.25
    assert result["ref_median_ms"] == 2.5
    assert result["speedup"] == 2.0
    assert result["reference_available"] is True


def test_npu_sip_case_policy_limits(operators, matrix):
    npu_cases = RUN_TESTS.expand_test_cases(
        [op for op in operators if op["api"] in RUN_TESTS.OP_APIS],
        matrix,
        "full",
    )
    npu_cases = [case for case in npu_cases if case["dtype"] == "torch.float32"]
    reasons = {
        case["case_id"]: RUN_TESTS.case_skip_reason(case, "npu") for case in npu_cases
    }
    assert any(reason and "prime factor" in reason for reason in reasons.values())
    supported = [
        case
        for case, reason in ((case, reasons[case["case_id"]]) for case in npu_cases)
        if reason is None
    ]
    assert supported
    assert all(case["api"] in ("c2c", "r2c", "c2r") for case in supported)
    assert any(case["rank"] == 2 and case["api"] == "r2c" for case in supported)
    assert any(case["rank"] == 3 and case["api"] == "c2r" for case in supported)
    assert all(all(max(RUN_TESTS._prime_factors(n), default=1) <= 199 for n in case["shape"])
               for case in supported)


def test_npu_sip_skips_intermittent_16384_batched_c2c_reference():
    case = {
        "api": "c2c",
        "rank": 1,
        "shape": [16384],
        "batch": 64,
        "placement": "out-of-place",
    }
    reason = RUN_TESTS.case_skip_reason(case, "npu")
    assert reason is not None
    assert "intermittent incorrect batch outputs" in reason

    case["batch"] = 1
    assert RUN_TESTS.case_skip_reason(case, "npu") is None


def test_npu_reference_skip_keeps_flagfft_accuracy(operators):
    op = next(op for op in operators if op["id"] == "2d_c2c")
    case = {
        "case_id": "npu-2d-reference-skip",
        "op_id": op["id"],
        "op_api": "c2c",
        "api": "c2c",
        "dtype": "torch.float32",
        "rank": 2,
        "algorithm": "ct",
        "batch_mode": "single",
        "shape": [32, 997],
        "batch": 1,
        "placement": "out-of-place",
        "direction": "forward",
        "scale": 1.0,
        "skip_reason": "SiP FFT dimension has a prime factor above 199",
    }
    passed = {"status": "Passed", "metric": {"passed": True}, "plan": "plan"}
    skipped = {
        "status": "Skipped",
        "skip_reason": case["skip_reason"],
        "error": case["skip_reason"],
        "plan": None,
    }
    result = RUN_TESTS.aggregate_results(
        [{**case, "phase": "accuracy", "result": passed, "platform_result": skipped}],
        [op],
        [case],
        True,
        True,
    )
    op_result = result[op["id"]]
    assert op_result["accuracy"]["status"] == "Passed"
    assert op_result["platform_accuracy"]["status"] == "Skipped"
    assert op_result["platform_accuracy"]["policy_skipped"]
    assert op_result["performance"]["status"] == "Skipped"


def test_reference_performance_skip_has_one_identity_across_scales(operators):
    op = next(op for op in operators if op["id"] == "2d_c2c")
    cases = []
    for scale in (0.5, 1.0, 2.0):
        case = dict(op_id=op["id"], op_api="c2c", api="c2c", dtype="torch.float32",
                    rank=2, algorithm="2d", batch_mode="single", shape=[32, 997], batch=1,
                    placement="out-of-place", direction="forward", scale=scale,
                    skip_reason="fixed SiP reference factor limit")
        case["case_id"] = RUN_TESTS.case_name(case)
        cases.append(case)
    direct = RUN_TESTS.policy_skip_message(cases[0], "performance")
    expected = RUN_TESTS.case_name(cases[0], performance=True)
    assert direct["case_id"] == expected and "scale" not in direct
    messages = [RUN_TESTS.policy_skip_message(case, "performance")
                for case in RUN_TESTS.performance_cases(cases)]
    assert len(messages) == 1
    result = RUN_TESTS.aggregate_results(messages, [op], cases, False, True)
    performance = result[op["id"]]["performance"]
    assert performance["status"] == "Skipped"
    assert performance["total"] == 1 and list(performance["cases"]) == [expected]


def test_dtype_and_placement_are_visible_in_incremental_csv(operators, matrix):
    op = operators[0]
    case = next(
        case
        for case in RUN_TESTS.expand_test_cases([op], matrix, "1d_ct_single")
        if case["dtype"] == "torch.float32"
    )
    message = {
        **case,
        "phase": "accuracy",
        "duration": 0.01,
        "result": {"status": "Passed"},
    }
    row = RUN_TESTS.incremental_row(message)
    assert row["dtype"] == "torch.float32"
    assert row["placement"] == "out-of-place"


@pytest.mark.parametrize("flag", ["--artifacts", "--analyze-only", "--dump-output"])
def test_removed_result_tree_flags_are_rejected(flag):
    # Raw arrays and per-case evidence no longer reach the result tree, so the
    # flags that controlled them are gone rather than silently ignored.
    with pytest.raises(SystemExit):
        RUN_TESTS.parse_args([flag, "x"])


def test_source_commit_override_is_recorded_for_archive_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGFFT_SOURCE_COMMIT", "c3ca9d2")
    monkeypatch.setattr(RUN_TESTS, "git_commit", lambda _source: "unknown")
    monkeypatch.setattr(RUN_TESTS, "detect_backend", lambda _build: "npu")
    RUN_TESTS.ENV_INFO.clear()
    RUN_TESTS.probe_env(tmp_path)
    assert RUN_TESTS.ENV_INFO["git_commit"] == "c3ca9d2"


def test_ix_dry_run_omits_fp64_without_counting_it(tmp_path, capsys):
    build_dir = tmp_path / "ix-build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text("BACKEND:STRING=IX\n")

    assert (
        RUN_TESTS.main(
            ["--dry-run", "--build-dir", str(build_dir), "--combination", "2d"]
        )
        == 0
    )
    output = capsys.readouterr().out
    payload = json.loads(output[output.index("{") :])
    assert payload["backend"] == "ix"
    assert len(payload["operators"]) == 3
    assert len(payload["cases"]) == 20
    assert len(payload["omitted_dtypes"]) == 3
    assert {case["dtype"] for case in payload["cases"]} == {"torch.float32"}


def test_npu_dry_run_omits_fp64_without_counting_it(tmp_path, capsys):
    build_dir = tmp_path / "npu-build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text("BACKEND:STRING=NPU\n")

    assert (
        RUN_TESTS.main(
            ["--dry-run", "--build-dir", str(build_dir), "--combination", "2d"]
        )
        == 0
    )
    output = capsys.readouterr().out
    payload = json.loads(output[output.index("{") :])
    assert payload["backend"] == "npu"
    assert len(payload["operators"]) == 3
    assert len(payload["cases"]) == 20
    assert len(payload["omitted_dtypes"]) == 3
    assert {case["dtype"] for case in payload["cases"]} == {"torch.float32"}


def test_missing_operator_is_not_accepted_as_a_complete_suite(tmp_path, operators):
    path = tmp_path / "operators.yaml"
    path.write_text(yaml.safe_dump({"ops": operators[:-1]}))
    with pytest.raises(ValueError, match="30 acceptance operators"):
        RUN_TESTS.load_operators(path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group signals")
def test_interrupt_saves_completed_cases_and_stops_native_process(
    tmp_path, operators, matrix
):
    # A CPU-only capture fixture exercises the real CLI/worker/signal path.
    capture = fake_capture(tmp_path)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text("BACKEND:STRING=CUDA\n")
    size = min(matrix[operators[0]["sizes"]])
    cases = RUN_TESTS.expand_test_cases(
        [operators[0]], matrix, shapes={(size,)}, scales="1"
    )
    inverse = next(case for case in cases if case["direction"] == "inverse")
    output = tmp_path / "output"
    pid_file = tmp_path / "native.pid"
    process = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tools/run_tests.py"),
            "--accuracy-only",
            "--ops",
            operators[0]["id"],
            "--shapes",
            str(size),
            "--scales",
            "1",
            "--capture-bin",
            str(capture),
            "--build-dir",
            str(build_dir),
            "--output-dir",
            str(output),
        ],
        env={
            **os.environ,
            "FAKE_CAPTURE_HANG": "flagfft",
            "FAKE_CAPTURE_HANG_DIRECTION": "inverse",
            "FAKE_CAPTURE_PID_FILE": str(pid_file),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60
        while (
            not pid_file.is_file()
            and process.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        assert pid_file.is_file(), "inverse fixture did not start"
        native_pid = int(pid_file.read_text())
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode == 130, stdout + stderr
        summary = json.loads((output / "summary.json").read_text())
        entry = summary_op_entry(summary, operators[0]["id"])
        assert entry["config"]["interrupted"]
        assert entry["accuracy"]["passed"] == 1
        accuracy = json.loads(
            (output / operators[0]["id"] / "accuracy_result.json").read_text()
        )
        assert accuracy["status"] == "Incomplete"
        assert accuracy["passed"] == 1 and accuracy["missing"] == len(cases) - 1
        with pytest.raises(ProcessLookupError):
            os.kill(native_pid, 0)
        assert (output / "manifest.json").is_file()
        assert (output / "incremental.csv").is_file()
        assert not any(output.rglob("*.bin"))
        assert not (output / inverse["op_id"] / inverse["case_id"]).exists()
    finally:
        if pid_file.is_file():
            try:
                os.killpg(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout=5)


@pytest.mark.parametrize("mode,expected", [("timeout", "Timeout"), ("error", "Error")])
def test_native_process_timeout_and_error_retain_logs(tmp_path, mode, expected):
    script = (
        "import time; print('started', flush=True); time.sleep(30)"
        if mode == "timeout"
        else "import sys; print('native failure', file=sys.stderr); sys.exit(1)"
    )
    log_path = tmp_path / "bench.log"
    stage = RUN_TESTS.run_logged_command(
        [sys.executable, "-c", script], 1, 0, tmp_path, log_path
    )
    assert stage["status"] == expected
    assert log_path.is_file()
    if mode == "timeout":
        assert "started" in log_path.read_text()
    else:
        assert "native failure" in log_path.read_text()


@pytest.mark.parametrize(
    "value", ["full,1d_ct_single", "1d_ct_single,all", "full,all", "2d_bs", ""]
)
def test_invalid_group_filters_are_rejected(value):
    with pytest.raises(ValueError):
        RUN_TESTS.resolve_combination_names(value)


def test_scale_expansion_keeps_performance_unique(operators, matrix):
    cases = RUN_TESTS.expand_test_cases(operators, matrix, scales="all")
    baseline_count = len(RUN_TESTS.expand_test_cases(operators, matrix, scales="1"))
    assert len(cases) == baseline_count * 3
    perf_cases = RUN_TESTS.performance_cases(cases)
    assert len(perf_cases) == baseline_count
    assert all("scale" not in case for case in perf_cases)
    matrix.pop("scales")
    assert {
        case["scale"] for case in RUN_TESTS.expand_all_test_cases(operators, matrix)
    } == {1.0}


@pytest.mark.parametrize(
    "mode,values",
    [
        ("single", [2]),
        ("batch", [1, 16]),
        ("3d", [16]),
        ("batch", []),
        ("batch", [16, 16]),
        ("2d_batch", [3]),
        ("3d_batch", [8]),
    ],
)
def test_invalid_batch_matrix_is_rejected(tmp_path, matrix, mode, values):
    matrix["batches"][mode] = values
    path = tmp_path / "test_matrix.yaml"
    path.write_text(yaml.safe_dump(matrix))
    with pytest.raises(ValueError):
        RUN_TESTS.load_test_matrix(path)


@pytest.mark.parametrize(
    "filename,count",
    [
        ("test_matrix_generalization.yaml", 736),
        ("test_matrix_generalization_holdout.yaml", 624),
    ],
)
def test_generalization_matrices_cover_all_ops_with_unseen_shapes(
    operators, matrix, filename, count
):
    candidate = RUN_TESTS.load_test_matrix(ROOT / "conf" / filename)
    cases = RUN_TESTS.expand_all_test_cases(operators, candidate)
    assert len(cases) == count
    assert len(RUN_TESTS.performance_cases(cases)) == count
    assert len({case["case_id"] for case in cases}) == count
    assert {case["op_id"] for case in cases} == {op["id"] for op in operators}
    acceptance_shapes = {
        tuple(case["shape"]) for case in RUN_TESTS.expand_all_test_cases(operators, matrix)
    }
    assert not acceptance_shapes & {tuple(case["shape"]) for case in cases}
    assert all(not case["require_fourstep_plan"] for case in cases)
    fourstep = next(case for case in cases if case["algorithm"] == "fourstep")
    assert RUN_TESTS.fourstep_path_error(fourstep, PLAN) is None


def test_discovery_and_holdout_have_distinct_transform_shapes(operators):
    shapes = []
    for filename in (
        "test_matrix_generalization.yaml", "test_matrix_generalization_holdout.yaml"
    ):
        candidate = RUN_TESTS.load_test_matrix(ROOT / "conf" / filename)
        cases = RUN_TESTS.expand_all_test_cases(operators, candidate)
        shapes.append({tuple(case["shape"]) for case in cases})
    assert not shapes[0] & shapes[1]


@pytest.mark.parametrize(
    "mode,values",
    [("batch", [1, 3]), ("2d_batch", [1]), ("3d_batch", [True]), ("2d_batch", [3, 3])],
)
def test_generalization_keeps_batch_legality_checks(tmp_path, matrix, mode, values):
    matrix["profile"] = "generalization"
    matrix["batches"][mode] = values
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(matrix))
    with pytest.raises(ValueError):
        RUN_TESTS.load_test_matrix(path)


def test_matrix_profile_and_batch_keys_are_validated(tmp_path, matrix):
    path = tmp_path / "matrix.yaml"
    matrix["profile"] = "generlization"
    path.write_text(yaml.safe_dump(matrix))
    with pytest.raises(ValueError, match="profile"):
        RUN_TESTS.load_test_matrix(path)
    matrix["profile"] = "generalization"
    del matrix["batches"]["3d_batch"]
    path.write_text(yaml.safe_dump(matrix))
    with pytest.raises(ValueError, match="batches must define"):
        RUN_TESTS.load_test_matrix(path)


def test_generalization_dry_run_selects_matrix_and_omits_npu_fp64(tmp_path, capsys):
    build_dir = tmp_path / "npu-build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text("BACKEND:STRING=NPU\n")
    path = ROOT / "conf" / "test_matrix_generalization.yaml"
    output_dir = tmp_path / "results"
    assert RUN_TESTS.main(
        [
            "--dry-run", "--matrix-file", str(path),
            "--build-dir", str(build_dir), "--output-dir", str(output_dir),
        ]
    ) == 0
    output = capsys.readouterr().out
    payload = json.loads(output[output.index("{") :])
    assert payload["matrix_file"] == str(path)
    assert payload["matrix_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert payload["test_matrix"]["split"] == "discovery"
    assert len(payload["operators"]) == 30
    assert len(payload["cases"]) == 368
    assert len(payload["performance_cases"]) == 368
    assert {case["dtype"] for case in payload["cases"]} == {"torch.float32"}
    assert {
        case["batch"] for case in payload["cases"] if case["rank"] == 1
    } == {1, 3, 16, 65}
    assert not output_dir.exists()


@pytest.mark.parametrize("scales", ["nan", "inf", "0", "-1", "1,1", ""])
def test_invalid_scales_are_rejected(scales):
    with pytest.raises(ValueError):
        RUN_TESTS.parse_scales(scales, [1.0])


def test_missing_or_wrong_rank_size_set_is_rejected(operators, matrix):
    matrix[operators[0]["sizes"]] = [[16, 16]]
    with pytest.raises(ValueError):
        RUN_TESTS.expand_all_test_cases(operators, matrix)
    del matrix[operators[0]["sizes"]]
    with pytest.raises(ValueError):
        RUN_TESTS.expand_all_test_cases(operators, matrix)


def test_capture_command_uses_api_instead_of_id_prefix(tmp_path, operators, matrix):
    case = RUN_TESTS.expand_test_cases(operators, matrix, "3d")[0]
    cmd = RUN_TESTS.build_accuracy_cmd(
        case, tmp_path / "numpy_fft_capture", tmp_path, "flagfft"
    )
    assert cmd[0] == str(tmp_path / "numpy_fft_capture")
    assert "--api=c2c" in cmd
    assert f"--shape={'x'.join(str(n) for n in case['shape'])}" in cmd
    assert "--batch=1" in cmd
    assert "--direction=forward" in cmd
    assert "--implementation=flagfft" in cmd
    perf_cmd = RUN_TESTS.build_perf_cmd(case, tmp_path, 2, 5)
    assert "--print-path" in perf_cmd
    assert "--scale" not in perf_cmd


def test_full_batch_capture_is_explicit_without_changing_bounded_default(tmp_path, operators, matrix):
    case = RUN_TESTS.expand_test_cases(operators, matrix, "3d")[0]
    for builder in (
        lambda **kw: RUN_TESTS.build_accuracy_cmd(case,tmp_path/'capture',tmp_path,'flagfft',**kw),
        lambda **kw: RUN_TESTS.build_stream_accuracy_cmd(case,tmp_path/'capture','flagfft',**kw),
    ):
        assert '--preserve-batch=1' not in builder()
        assert '--preserve-batch=1' in builder(preserve_batch=True)


@pytest.mark.parametrize('plan,error', [
    ('=== FlagFFT Plan ===\nrank=3 n=[128,2048,64] batch=4 type=41\n',None),
    ('=== FlagFFT Plan ===\nrank=3 n=[128,2048,64] batch=1 type=41\n','capture executed batch=1, requested batch=4'),
    (None,'capture plan is missing the executed batch size'),
])
def test_preserved_batch_checks_the_actual_plan(plan,error):
    assert RUN_TESTS.capture_batch_error({'batch':4},plan)==error


@pytest.mark.parametrize("api", ["c2r", "z2d"])
@pytest.mark.parametrize("shape", [(23,), (8, 10), (8, 7), (4, 5, 6)])
def test_real_inverse_input_is_a_valid_multidimensional_half_spectrum(api, shape):
    value, seed = RUN_TESTS.make_input(api, shape, 2, 1.0)
    same, same_seed = RUN_TESTS.make_input(api, shape, 2, 1.0)
    np.testing.assert_array_equal(value, same)
    assert seed == same_seed
    axes = tuple(range(1, len(shape) + 1))
    real = np.fft.irfftn(value.astype(np.complex128), s=shape, axes=axes)
    restored = np.fft.rfftn(real, s=shape, axes=axes)
    np.testing.assert_allclose(restored, value, rtol=1e-13, atol=1e-13)


def test_input_generation_fills_splitmix_stream_in_bounded_chunks(monkeypatch):
    seed = 0x123456789ABCDEF0
    expected = RUN_TESTS.splitmix_signed_unit(37, seed).astype(np.float32)
    actual = np.empty(expected.size, dtype=np.float32)
    monkeypatch.setattr(RUN_TESTS, "INPUT_GENERATION_CHUNK_ELEMENTS", 5)
    RUN_TESTS.fill_splitmix_signed_unit(actual, seed)
    np.testing.assert_array_equal(actual, expected)


def test_make_input_preserves_chunked_splitmix_values(monkeypatch):
    monkeypatch.setattr(RUN_TESTS, "INPUT_GENERATION_CHUNK_ELEMENTS", 3)
    value, seed = RUN_TESTS.make_input("c2c", (7,), 2, 1.0)
    expected = RUN_TESTS.as_complex_from_interleaved(
        RUN_TESTS.splitmix_signed_unit(28, seed), "c2c", (2, 7)
    )
    np.testing.assert_array_equal(value, expected)


def test_input_batch_groups_cover_the_batch_exactly():
    for batch in (0, 1, 3, 4, 5, 8, 9):
        groups = list(RUN_TESTS.input_batch_groups(batch))
        assert [start for start, _ in groups] == sorted(start for start, _ in groups)
        assert all(count > 0 for _, count in groups)
        assert sum(count for _, count in groups) == batch
        # Consecutive and gap-free.
        cursor = 0
        for start, count in groups:
            assert start == cursor
            cursor += count


@pytest.mark.parametrize(
    "api",
    ["c2c", "z2z", "c2r", "r2c", "z2d", "d2z"],
)
@pytest.mark.parametrize("shape", [(23,), (8, 10), (8, 7), (4, 5, 6)])
@pytest.mark.parametrize("batch", [1, 3, 4, 5])
@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_grouped_input_generation_equals_whole_array_generation(
    monkeypatch, api, shape, batch, scale
):
    """The runner regenerates the input group by group instead of parking it on disk.

    That is only sound if the concatenation of the groups is byte-identical to the
    single whole-array generation the old file-backed path wrote out.  The Hermitian
    fix-up for real inverse APIs is the risky part: it reaches across planes, so this
    also pins down that it never crosses a batch boundary.
    """
    # A chunk size that does not divide the group size, so the addressable stream is
    # exercised mid-group as well as at the seams.
    monkeypatch.setattr(RUN_TESTS, "INPUT_GENERATION_CHUNK_ELEMENTS", 7)
    monkeypatch.setattr(RUN_TESTS, "REFERENCE_BATCH_CHUNK", 2)
    whole, seed = RUN_TESTS.make_input(api, shape, batch, scale)
    groups = [
        RUN_TESTS.make_input_batches(api, shape, batch, scale, start, count)
        for start, count in RUN_TESTS.input_batch_groups(batch)
    ]
    assert all(group.flags["C_CONTIGUOUS"] for group in groups)
    assert all(group.dtype == whole.dtype for group in groups)
    assert all(group.shape[1:] == whole.shape[1:] for group in groups)
    rebuilt = np.concatenate(groups, axis=0)
    np.testing.assert_array_equal(rebuilt, whole)
    assert RUN_TESTS.accuracy_seed(api, RUN_TESTS.product(shape), batch) == seed


def test_feed_generated_input_writes_the_whole_input_to_the_stream(monkeypatch):
    """The writer must hand the capture exactly the bytes the old input file held."""
    monkeypatch.setattr(RUN_TESTS, "REFERENCE_BATCH_CHUNK", 2)
    api, shape, batch, scale = "z2d", (8, 10), 5, 0.5
    value, _ = RUN_TESTS.make_input(api, shape, batch, scale)
    stream = io.BytesIO()
    stop = threading.Event()
    groups: "queue.Queue" = queue.Queue(maxsize=1)
    drained: list[np.ndarray] = []

    def reader() -> None:
        drained.extend(RUN_TESTS.queued_groups(groups))

    thread = threading.Thread(target=reader)
    thread.start()
    RUN_TESTS.feed_generated_input(stream, groups, api, shape, batch, scale, stop)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert stream.getvalue() == value.tobytes()
    np.testing.assert_array_equal(np.concatenate(drained, axis=0), value)


def test_feed_generated_input_releases_the_reader_when_the_pipe_breaks(monkeypatch):
    """A killed capture closes stdin; the writer must still terminate the reader."""
    monkeypatch.setattr(RUN_TESTS, "REFERENCE_BATCH_CHUNK", 1)

    class BrokenStream:
        def write(self, _data) -> int:
            raise BrokenPipeError("capture exited")

        def flush(self) -> None:
            raise AssertionError("flush must not run after a broken pipe")

    groups: "queue.Queue" = queue.Queue(maxsize=1)
    drained: list[np.ndarray] = []
    thread = threading.Thread(
        target=lambda: drained.extend(RUN_TESTS.queued_groups(groups))
    )
    thread.start()
    RUN_TESTS.feed_generated_input(
        BrokenStream(), groups, "c2c", (8,), 4, 1.0, threading.Event()
    )
    # The sentinel is queued even though every write failed, so the reader returns
    # instead of blocking forever on a capture that is already gone.
    thread.join(timeout=5)
    assert not thread.is_alive()
    # Only the group that made it into the queue before the pipe broke is seen.
    expected = RUN_TESTS.make_input_batches("c2c", (8,), 4, 1.0, 0, 1)
    assert len(drained) == 1
    np.testing.assert_array_equal(drained[0], expected)


def test_feed_generated_input_does_not_wait_for_the_reader(monkeypatch):
    """Filling stdin must not depend on the reader making progress.

    The native capture reads its whole chunk -- the entire batch for a small
    transform -- before it emits any output, so a writer gated on the reader
    draining the handoff queue deadlocks as soon as that chunk covers more
    groups than are already in flight.
    """
    monkeypatch.setattr(RUN_TESTS, "REFERENCE_BATCH_CHUNK", 1)
    api, shape, batch, scale = "c2c", (16,), 8, 1.0
    value, _ = RUN_TESTS.make_input(api, shape, batch, scale)
    stream = io.BytesIO()
    groups: "queue.Queue" = queue.Queue()
    writer = threading.Thread(
        target=RUN_TESTS.feed_generated_input,
        args=(stream, groups, api, shape, batch, scale, threading.Event()),
    )
    writer.start()
    writer.join(timeout=10)
    assert not writer.is_alive(), "the writer blocked waiting for the reader"
    assert stream.getvalue() == value.tobytes()
    # The reader still finds every group, and the sentinel that ends it.
    np.testing.assert_array_equal(
        np.concatenate(list(RUN_TESTS.queued_groups(groups)), axis=0), value
    )


def test_batched_accuracy_case_feeds_a_capture_that_reads_before_it_writes(
    tmp_path, operators, matrix
):
    """The same deadlock, through the real case runner.

    `fake_capture` reads its whole input before writing any output, exactly like
    the native capture.  Only a batch larger than one handoff group exposes the
    difference: every batched accuracy case hung until its watchdog fired, with
    the capture having produced neither a plan nor a byte.
    """
    case = next(
        case
        for case in RUN_TESTS.expand_all_test_cases(operators, matrix)
        if case["op_id"] == "1d_ct_batch_c2c"
    )
    assert case["batch"] > RUN_TESTS.REFERENCE_BATCH_CHUNK
    record = RUN_TESTS.run_accuracy_case(
        case, fake_capture(tmp_path), tmp_path / "output", 0, 20, tmp_path / "scratch"
    )
    assert record["accuracy"]["status"] == "Passed"
    assert record["platform_accuracy"]["status"] == "Passed"


def test_numpy_reference_uses_double_precision_and_unnormalized_inverse():
    value, _ = RUN_TESTS.make_input("c2c", (23,), 1, 1.0)
    forward = RUN_TESTS.numpy_reference(value, "c2c", (23,), "forward")
    inverse = RUN_TESTS.numpy_reference(forward, "c2c", (23,), "inverse")
    assert forward.dtype == np.complex128
    np.testing.assert_allclose(
        inverse, value.astype(np.complex128) * 23, rtol=1e-13, atol=1e-13
    )


def test_numpy_reference_chunks_batched_transforms(monkeypatch):
    value, _ = RUN_TESTS.make_input("c2c", (8,), 3, 1.0)
    expected = np.fft.fftn(value.astype(np.complex128), s=(8,), axes=(1,))
    monkeypatch.setattr(RUN_TESTS, "REFERENCE_BATCH_CHUNK", 1)
    actual = RUN_TESTS.numpy_reference(value, "c2c", (8,), "forward")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("api", "direction"),
    [
        ("c2c", "forward"),
        ("c2r", "inverse"),
        ("r2c", "forward"),
        ("z2z", "forward"),
        ("z2d", "inverse"),
        ("d2z", "forward"),
    ],
)
def test_compare_stream_matches_materialized_reference(monkeypatch, api, direction):
    shape = (8,)
    batch = 3
    value, _ = RUN_TESTS.make_input(api, shape, batch, 1.0)
    reference = RUN_TESTS.numpy_reference(value, api, shape, direction)
    output_dtype = RUN_TESTS.raw_dtype(api, is_input=False)
    payload = np.ascontiguousarray(reference.astype(output_dtype)).tobytes()

    monkeypatch.setattr(RUN_TESTS, "REFERENCE_BATCH_CHUNK", 1)
    groups = [
        RUN_TESTS.make_input_batches(api, shape, batch, 1.0, start, count)
        for start, count in RUN_TESTS.input_batch_groups(batch)
    ]
    streaming, digest, input_digest = RUN_TESTS.compare_stream(
        io.BytesIO(payload), groups, api, shape, direction, batch
    )
    elements = RUN_TESTS.product(RUN_TESTS.output_shape(api, shape, batch)[1:])
    materialized = RUN_TESTS.error_stats(
        reference.astype(output_dtype), reference, elements, batch
    )
    assert streaming == materialized
    assert digest == hashlib.sha256(payload).hexdigest()
    assert input_digest == hashlib.sha256(value.tobytes()).hexdigest()


def test_compare_stream_reports_a_truncated_pipe(monkeypatch):
    shape = (8,)
    batch = 2
    monkeypatch.setattr(RUN_TESTS, "REFERENCE_BATCH_CHUNK", 1)
    groups = [
        RUN_TESTS.make_input_batches("c2c", shape, batch, 1.0, start, count)
        for start, count in RUN_TESTS.input_batch_groups(batch)
    ]
    with pytest.raises(ValueError, match="of"):
        RUN_TESTS.compare_stream(
            io.BytesIO(b"\0" * 8), groups, "c2c", shape, "forward", batch
        )


def test_error_metric_detects_worst_batch_and_nonfinite_values():
    reference = np.ones((2, 8), dtype=np.float64)
    value = reference.copy()
    value[1, 0] += 0.1
    stats = RUN_TESTS.error_stats(value, reference, 8, 2)
    assert stats["worst_l2_batch"] == stats["worst_linf_batch"] == 1
    assert stats["rel_l2"] > 0
    value[1, 0] = np.nan
    stats = RUN_TESTS.error_stats(value, reference, 8, 2)
    assert stats["rel_l2"] == float("inf")
    assert stats["worst_l2_batch"] == 1
    assert not RUN_TESTS.judged_stats(stats, RUN_TESTS.accuracy_limit("z2z", 8))[
        "passed"
    ]


def test_error_stats_reduces_in_bounded_chunks(monkeypatch):
    reference = np.arange(24, dtype=np.float64).reshape(2, 12)
    value = reference.copy()
    value[1, 7] += 0.1
    monkeypatch.setattr(RUN_TESTS, "ERROR_STATS_CHUNK_ELEMENTS", 3)
    chunked = RUN_TESTS.error_stats(value, reference, 12, 2)
    monkeypatch.setattr(RUN_TESTS, "ERROR_STATS_CHUNK_ELEMENTS", 100)
    whole = RUN_TESTS.error_stats(value, reference, 12, 2)
    assert chunked == whole


def test_accuracy_case_streams_without_writing_arrays_into_the_result_tree(
    tmp_path, operators, matrix
):
    case = RUN_TESTS.expand_all_test_cases(operators, matrix)[0]
    output = tmp_path / "output"
    scratch = tmp_path / "scratch"
    record = RUN_TESTS.run_accuracy_case(
        case, fake_capture(tmp_path), output, 0, 60, scratch
    )
    assert record["accuracy"]["status"] == "Passed"
    assert record["platform_accuracy"]["status"] == "Passed"
    assert record["accuracy"]["plan"] == PLAN.strip()
    assert record["accuracy"]["metric"]["passed"]
    # The streamed bytes are hashed as they arrive, so the digest still covers
    # the whole output even though no output file exists.
    assert len(record["accuracy"]["output_sha256"]) == 64
    assert len(record["accuracy"]["input_sha256"]) == 64
    op_dir = output / case["op_id"]
    assert list(op_dir.iterdir()) == []
    assert not (op_dir / case["case_id"]).exists()
    assert not any(path.suffix in (".bin", ".npy") for path in output.rglob("*"))
    # Nothing but the capture's own console logs ever reaches the scratch dir:
    # the input is regenerated group by group and the output is compared in memory.
    assert not any(scratch.rglob("input.bin"))
    assert {path.suffix for path in scratch.rglob("*") if path.is_file()} <= {".log"}


def test_operator_logs_collect_every_case(tmp_path, operators, matrix):
    case = RUN_TESTS.expand_all_test_cases(operators, matrix)[0]
    scratch = tmp_path / "scratch"
    record = RUN_TESTS.run_accuracy_case(
        case, fake_capture(tmp_path), tmp_path / "output", 0, 60, scratch
    )
    message = accuracy_message(case, record)
    op_dir = tmp_path / "output" / case["op_id"]
    for field, label in (("result", "flagfft"), ("platform_result", "platform")):
        RUN_TESTS.append_operator_log(
            op_dir,
            RUN_TESTS.ACCURACY_LOG,
            case["case_id"],
            label,
            (message[field].get("capture") or {}).get("log_file"),
        )
    text = (op_dir / RUN_TESTS.ACCURACY_LOG).read_text()
    assert f"----- {case['case_id']} flagfft -----" in text
    assert f"----- {case['case_id']} platform -----" in text
    assert RUN_TESTS.PLAN_BEGIN in text and RUN_TESTS.PLAN_END in text
    assert PLAN.strip() in text
    # The scratch copy is consumed, so nothing is left outside the result tree.
    assert not any(scratch.rglob("*.log"))


def accuracy_message(case, record):
    return {
        **case,
        "phase": "accuracy",
        "duration": record["duration"],
        "result": record["accuracy"],
        "platform_result": record["platform_accuracy"],
    }


@pytest.mark.parametrize(
    "hang,platform_mode,platform_status",
    [(True, "ok", "Timeout"), (False, "error", "Error"), (False, "corrupt", "Failed")],
)
def test_platform_failures_do_not_fail_flagfft_acceptance(
    tmp_path, monkeypatch, operators, matrix, hang, platform_mode, platform_status
):
    case = RUN_TESTS.expand_all_test_cases(operators, matrix)[0]
    monkeypatch.setenv("FAKE_CAPTURE_PLATFORM_MODE", platform_mode)
    if hang:
        monkeypatch.setenv("FAKE_CAPTURE_HANG", "platform")
        monkeypatch.setenv("FAKE_CAPTURE_HANG_DIRECTION", case["direction"])
    record = RUN_TESTS.run_accuracy_case(
        case, fake_capture(tmp_path), tmp_path / "output", 0, 5, tmp_path / "scratch"
    )
    assert record["accuracy"]["status"] == "Passed"
    assert record["accuracy"]["plan"] == PLAN.strip()
    assert record["platform_accuracy"]["status"] == platform_status
    results = RUN_TESTS.aggregate_results(
        [accuracy_message(case, record)], [operators[0]], [case], True, False
    )
    assert results[case["op_id"]]["accuracy"]["status"] == "Passed"
    assert results[case["op_id"]]["platform_accuracy"]["status"] == "Failed"
    assert RUN_TESTS.requested_phases_passed(results, True, False)


def test_both_scales_survive_in_the_operator_result(tmp_path, operators, matrix):
    case1 = RUN_TESTS.expand_test_cases([operators[0]], matrix, scales="1,2")[0]
    case2 = {**case1, "scale": 2.0}
    case2["case_id"] = RUN_TESTS.case_name(case2)
    assert case1["case_id"] != case2["case_id"]
    capture = fake_capture(tmp_path)
    output = tmp_path / "output"
    records = [
        RUN_TESTS.run_accuracy_case(case, capture, output, 0, 60, tmp_path / "scratch")
        for case in (case1, case2)
    ]
    # The two scales really did see different input bytes, and each digest covers
    # the whole streamed input.
    digests = [record["accuracy"]["input_sha256"] for record in records]
    assert all(len(digest) == 64 for digest in digests)
    assert digests[0] != digests[1]
    assert (
        records[0]["accuracy"]["input_sha256"]
        == records[0]["platform_accuracy"]["input_sha256"]
    )
    results = RUN_TESTS.aggregate_results(
        [
            accuracy_message(case, record)
            for case, record in zip((case1, case2), records)
        ],
        [operators[0]],
        [case1, case2],
        True,
        False,
    )
    block = results[operators[0]["id"]]["accuracy"]
    assert set(block["cases"]) == {case1["case_id"], case2["case_id"]}
    assert block["status"] == "Passed" and block["passed"] == 2
    RUN_TESTS.write_summary(output / "summary.json", results, {}, 0.0)
    saved = json.loads(
        (output / operators[0]["id"] / "accuracy_result.json").read_text()
    )
    assert {entry["scale"] for entry in saved["cases"].values()} == {1.0, 2.0}
    assert all(entry["plan"] == PLAN.strip() for entry in saved["cases"].values())


def test_flaggems_status_follows_the_platform_rule():
    def shaped(**overrides):
        block = {
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 0,
            "missing": 0,
            "data_file": "op/accuracy_result.json",
            "cases": {},
        }
        block.update(overrides)
        return RUN_TESTS.flaggems_accuracy_block(block, Path("/run/op/accuracy.log"))

    assert shaped(passed=3)["status"] == "PASS"
    assert shaped(passed=2, failed=1)["status"] == "FAIL"
    # A pure execution failure has no cases to count, which the platform reads
    # as a failure rather than as a vacuous pass.
    assert shaped(errors=1)["status"] == "FAIL"
    assert shaped(passed=0, skipped=2)["status"] == "FAIL"
    assert shaped(passed=1, skipped=1)["status"] == "PASS"
    assert shaped(passed=1, missing=2)["errors"] == 2
    for overrides in ({"passed": 3}, {"passed": 2, "failed": 1}, {"errors": 1}):
        entry = shaped(**overrides)
        assert entry["total"] == entry["passed"] + entry["failed"] + entry["skipped"]
        assert entry["exit_code"] == (0 if entry["status"] == "PASS" else 1)


def test_summary_json_is_a_flat_flaggems_array(tmp_path, operators, matrix):
    case = RUN_TESTS.expand_all_test_cases(operators, matrix)[0]
    record = RUN_TESTS.run_accuracy_case(
        case, fake_capture(tmp_path), tmp_path, 0, 60, tmp_path / "scratch"
    )
    results = RUN_TESTS.aggregate_results(
        [accuracy_message(case, record)], [operators[0]], [case], True, False
    )
    RUN_TESTS.write_summary(tmp_path / "summary.json", results, {"ops": []}, 1.5)
    summary = json.loads((tmp_path / "summary.json").read_text())
    entry = summary_op_entry(summary, operators[0]["id"])
    assert entry["accuracy"]["status"] == "PASS"
    assert entry["accuracy"]["passed"] == 1
    assert Path(entry["accuracy"]["log_path"]).name == RUN_TESTS.ACCURACY_LOG
    assert Path(entry["perf_log_path"]).name == RUN_TESTS.PERF_LOG
    assert entry["format_version"] == RUN_TESTS.FORMAT_VERSION
    assert entry["performance"] == []
    # The per-case detail lives in the operator file, not in the platform view.
    assert "result" not in entry and "cases" not in entry["accuracy"]


def test_accuracy_log_carries_a_verdict_the_platform_parser_reads(
    tmp_path, operators, matrix
):
    """A reader that only sees the log must reach the same verdict as summary.json.

    This mirrors parse_pytest_summary_from_text in ref/run_flaggems_test_new.py,
    including its PASS/FAIL rule and its plural "errors" key.
    """
    case = RUN_TESTS.expand_all_test_cases(operators, matrix)[0]
    record = RUN_TESTS.run_accuracy_case(
        case, fake_capture(tmp_path), tmp_path, 0, 60, tmp_path / "scratch"
    )
    results = RUN_TESTS.aggregate_results(
        [accuracy_message(case, record)], [operators[0]], [case], True, False
    )
    RUN_TESTS.write_summary(tmp_path / "summary.json", results, {"ops": []}, 1.5)
    entry = summary_op_entry(
        json.loads((tmp_path / "summary.json").read_text()), operators[0]["id"]
    )

    text = (tmp_path / operators[0]["id"] / RUN_TESTS.ACCURACY_LOG).read_text()
    counters = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for match in re.finditer(r"(\d+)\s+([A-Za-z_]+)", text):
        key = match.group(2).lower()
        if key in counters:
            counters[key] = int(match.group(1))
    total = counters["passed"] + counters["failed"] + counters["skipped"]
    if (
        counters["failed"] > 0
        or (counters["errors"] > 0 and total == 0)
        or counters["passed"] == 0
    ):
        status = "FAIL"
    else:
        status = "PASS"

    assert counters["passed"] == entry["accuracy"]["passed"]
    assert counters["failed"] == entry["accuracy"]["failed"]
    assert counters["errors"] == entry["accuracy"]["errors"]
    assert total == entry["accuracy"]["total"]
    assert status == entry["accuracy"]["status"]


def test_performance_rows_put_speedup_in_the_matching_dtype_column():
    block = {
        "cases": {
            "op_n256": {
                "case_id": "op_n256",
                "dtype": "torch.float32",
                "placement": "out-of-place",
                "speedup": 3.4123,
            },
            "op_n512": {
                "case_id": "op_n512",
                "dtype": "torch.float64",
                "placement": "in-place",
                "speedup": 1.5,
            },
        }
    }
    rows = RUN_TESTS.flaggems_performance_rows(block, 2.2627)
    assert [row["func_name"] for row in rows] == ["op_n256", "op_n512"]
    assert rows[0]["float32"] == "3.4123"
    assert rows[0]["float64"] == ""
    assert rows[1]["float64"] == "1.5"
    assert rows[1]["float32"] == ""
    assert rows[1]["placement"] == "in-place"
    assert all(row["avg_speedup"] == "2.2627" for row in rows)


def test_operator_speedup_stats_is_the_geometric_mean():
    block = {
        "cases": {
            "a": {"status": "Passed", "speedup": 2.0, "baseline_valid": True},
            "b": {"status": "Passed", "speedup": 8.0, "baseline_valid": True},
            "c": {"status": "Failed", "speedup": 100.0, "baseline_valid": True},
            "d": {"status": "Passed", "speedup": 100.0, "baseline_valid": False},
        }
    }
    assert RUN_TESTS.operator_speedup_stats(block) == {
        "count": 2,
        "geometric_mean_speedup": 4.0,
        "min_speedup": 2.0,
        "max_speedup": 8.0,
    }
    assert RUN_TESTS.operator_speedup_stats({"cases": {}}) == {"count": 0}


def test_missing_case_prevents_operator_pass(operators, matrix):
    cases = RUN_TESTS.expand_test_cases([operators[0]], matrix)[:2]
    message = {
        **cases[0],
        "phase": "accuracy",
        "result": {"status": "Passed", "plan": PLAN},
        "platform_result": {"status": "Passed"},
    }
    result = RUN_TESTS.aggregate_results([message], [operators[0]], cases, True, False)
    assert result[operators[0]["id"]]["accuracy"]["status"] == "Incomplete"
    assert result[operators[0]["id"]]["accuracy"]["missing"] == 1
    assert not RUN_TESTS.requested_phases_passed(result, True, False)


def test_csv_roundtrip_preserves_plan_and_both_accuracy_results(operators, matrix):
    case = RUN_TESTS.expand_all_test_cases(operators, matrix)[0]
    message = {
        **case,
        "phase": "accuracy",
        "duration": 0.1,
        "result": {
            "status": "Passed",
            "plan": PLAN,
            "metric": {"rel_l2": 1e-8},
            "limits": {"rel_l2": 1e-5},
            "data_file": "case.json",
        },
        "platform_result": {"status": "Failed", "metric": {"rel_l2": 1e-3}},
    }
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=RUN_TESTS.INC_COLUMNS)
    writer.writeheader()
    writer.writerow(RUN_TESTS.incremental_row(message))
    stream.seek(0)
    row = next(csv.DictReader(stream))
    assert row["plan"] == PLAN
    assert row["op_id"] == case["op_id"]
    assert row["flagfft_status"] == "Passed"
    assert row["platform_status"] == "Failed"
    assert float(row["flagfft_rel_l2"]) == 1e-8


def test_benchmark_parser_keeps_actual_plan_and_ref_timing():
    payload = {
        "cases": [
            {
                "timing": {
                    "flagfft_median_ms": 1.0,
                    "ref_median_ms": 2.0,
                    "speedup": 2.0,
                },
                "plan_description": PLAN,
            }
        ]
    }
    result = RUN_TESTS.parse_perf_result(
        "[device caps] {not JSON}\n" + json.dumps(payload)
    )
    assert result["status"] == "Passed"
    assert result["ref_median_ms"] == 2
    assert result["plan"] == PLAN
    assert "cufft_median_ms" not in result


def test_existing_report_structure_keeps_both_benchmark_directions(operators, matrix):
    cases = RUN_TESTS.expand_test_cases([operators[0]], matrix)[:2]
    messages = [
        {
            **case,
            "case_id": RUN_TESTS.case_name(case, performance=True),
            "phase": "performance",
            "result": {
                "status": "Passed",
                "flagfft_median_ms": 1.0,
                "ref_median_ms": 2.0,
                "speedup": 2.0,
                "plan": PLAN,
            },
        }
        for case in cases
    ]
    results = RUN_TESTS.aggregate_results(messages, [operators[0]], cases, False, True)
    op = results[operators[0]["id"]]
    assert op["accuracy"]["details"] == []
    report = op["performance"]["data"]["default"]
    assert report["result"] == "OK" and report["speedup"] == 2.0
    assert len(report["details"]) == 2
    assert any("direction=forward" in key for key in report["details"])
    assert any("direction=inverse" in key for key in report["details"])
    assert all(
        value["base"] == 2.0 and value["gems"] == 1.0
        for value in report["details"].values()
    )


def test_speedup_summary_excludes_incorrect_baseline():
    result = {
        "op": {
            "performance": {
                "cases": {
                    "valid": {
                        "status": "Passed",
                        "speedup": 2.0,
                        "baseline_valid": True,
                    },
                    "invalid": {
                        "status": "Passed",
                        "speedup": 100.0,
                        "baseline_valid": False,
                    },
                }
            }
        }
    }
    assert RUN_TESTS.compute_speedup_stats(result)["geometric_mean_speedup"] == 2.0


def test_speedup_summary_excludes_incorrect_flagfft_output():
    results = {
        "failed_op": {
            "accuracy": {"status": "Failed"},
            "performance": {
                "cases": {
                    "fast_but_wrong": {
                        "status": "Passed",
                        "speedup": 100.0,
                        "baseline_valid": True,
                    }
                }
            },
        }
    }
    assert RUN_TESTS.compute_speedup_stats(results)["count"] == 0


def test_failed_numeric_metrics_are_written_as_strict_json(tmp_path):
    path = tmp_path / "result.json"
    RUN_TESTS.write_json(
        path, {"finite": False, "rel_l2": np.float64(np.inf), "rel_linf": np.nan}
    )
    data = json.loads(path.read_text(), parse_constant=lambda value: pytest.fail(value))
    assert data == {"finite": False, "rel_l2": None, "rel_linf": None}


def test_capture_rejects_extra_stdout_bytes(tmp_path, operators, matrix):
    case = RUN_TESTS.expand_test_cases([operators[0]], matrix, scales="1")[0]
    capture = fake_capture(tmp_path)
    capture.write_text(capture.read_text() + '\nsys.stdout.buffer.write(b"unexpected compiler log")\nsys.stdout.buffer.flush()\n')
    record = RUN_TESTS.run_accuracy_case(
        case, capture, tmp_path / "output", 0, 20, tmp_path / "scratch"
    )
    assert record["accuracy"]["status"] == "Error"
    assert "beyond the expected binary output" in record["accuracy"]["error"]


@pytest.mark.parametrize("timeout", [False, True])
def test_fourstep_capture_preserves_compile_failure_and_timeout(tmp_path, operators, matrix, timeout):
    case = next(c for c in RUN_TESTS.expand_all_test_cases(operators, matrix)
                if c["algorithm"] == "fourstep" and c["dtype"] == "torch.float32")
    executable = tmp_path / "failed_capture"
    executable.write_text(f"#!{sys.executable}\nimport sys,time\n"
                          "sys.stderr.write('compiler diagnostic before plan creation\\n')\n"
                          "sys.stderr.flush()\n" +
                          ("time.sleep(30)\n" if timeout else "sys.exit(1)\n"))
    executable.chmod(0o755)
    result = RUN_TESTS.run_accuracy_capture(case, executable, tmp_path / "capture",
                                           "flagfft", 0, 1)
    assert result["status"] == ("Timeout" if timeout else "Error")
    assert "compiler diagnostic before plan creation" in result["error"]
    assert "without a FourStep node" not in result["error"]
@pytest.mark.parametrize("execution_batch,report,expected", [(4,"1","Passed"),(1,"1","Failed"),(4,"0","Failed")])
def test_full_batch_accuracy_requires_matching_execution_plan(monkeypatch,tmp_path,operators,matrix,
                                                              execution_batch,report,expected):
    monkeypatch.setenv("FLAGFFT_NUMPY_CAPTURE_FULL_BATCH","1")
    monkeypatch.setenv("FAKE_CAPTURE_EXECUTION_BATCH",str(execution_batch))
    monkeypatch.setenv("FAKE_CAPTURE_BATCH_REPORT",report)
    case = dict(RUN_TESTS.expand_all_test_cases(operators,matrix)[0])
    case["batch"] = 4
    case["case_id"] = RUN_TESTS.case_name(case)
    record=RUN_TESTS.run_accuracy_case(case,fake_capture(tmp_path),tmp_path/"out",0,30,tmp_path/"scratch")
    assert record["accuracy"]["status"]==expected
    if expected=="Passed":
        assert record["accuracy"]["capture_batch"]=={"requested":4,"execution":4}
    else:
        assert "requested full batch" in record["accuracy"]["error"]
