"""CPU replay of M3-03 admissions and layered rejections."""
import hashlib
from types import SimpleNamespace

import pytest

from jit_witness_receipt import (
    PREFIX, classify, observe_compiler, oracle_receipt, read_json, read_trace, strict_json,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trace_row(event, call, ns, **data):
    return dict(schema=1, invocation="offline", pid=512, call=call, ns=ns, event=event, data=data)


@pytest.fixture
def replay(tmp_path):
    root = tmp_path / "objects"
    root.mkdir()

    def artifact(path, body):
        sha = digest(body)
        (root / sha).write_bytes(body)
        return dict(path=path, sha256=sha, bytes=len(body))

    rows = []
    events = []
    # Reuse the identical output paths for different sources and binaries.
    # Registrations and launches retain the two actual generations.
    for generation in range(2):
        call = 1 + 2 * generation
        kernel, module, function = 10 + call, 20 + call, 30 + call
        source = artifact(f"/cache/{generation}/leaf.py", f"source-{generation}".encode())
        metadata = artifact("/triton/leaf.json", strict_json({"generation": generation}).encode())
        binary = artifact("/triton/leaf.npubin", f"binary-{generation}".encode())
        start = 1000 + generation * 2000
        args = dict(entry="leaf", signature="*fp32,i32", warps=1, stages=1)
        rows.extend([
            trace_row("v2.metadata", call + 1, start, kernel=kernel, entry="leaf",
                      source_path=source["path"], source_digest=source["sha256"][:20]),
            trace_row("compile.begin", call, start + 1, kernel=kernel, source_path=source["path"],
                      **args),
            trace_row("compile.options", call, start + 2, device=0, extra={}, jit=60 + call),
            trace_row("compiler.output", call, start + 3, device=0, extra={}, platform="Ascend",
                      source=source, metadata=metadata, binary=binary, **args),
            trace_row("driver.binary", call, start + 4, module=module, sha256=binary["sha256"],
                      bytes=binary["bytes"]),
            trace_row("driver.function", call, start + 5, module=module, function=function, entry="leaf"),
            trace_row("compile.end", call, start + 6, prepared_function=function),
        ])
        for index in range(50):
            ns = start + 10 + 10 * index
            launch = 100 + 50 * generation + index
            events.append(dict(us=12.5, stream=88, window_ns=[ns, ns + 9]))
            rows.extend([
                trace_row("launch.begin", launch, ns + 1, kernel=kernel, entry="leaf",
                          stream=88, grid=[2, 1, 1], signature=args["signature"], warps=1,
                          args=[["ptr", 512], ["i32", 64]]),
                trace_row("driver.launch", launch, ns + 2, function=function,
                          stream=88, blocks=2, arg_bytes=12),
                trace_row("launch.end", launch, ns + 3, direct_function=function),
            ])
    stats = dict(finite=True, passed=True, rel_l2=5e-7, rel_linf=4e-7)
    receipt = dict(invocation="offline", pid=512, phase="complete", termination="exit_ok", arm="v2", batch=1,
                   events=events, oracle=oracle_receipt(dict(full=stats, batches=[stats])))
    return rows, receipt, root


def test_replay_same_paths_distinct_generations(replay):
    rows, receipt, root = replay
    log = "native log noise\n" + "\n".join(PREFIX + strict_json(row) for row in rows)
    result = classify(read_trace(log), receipt, root)
    assert result["classification"] == "eligible_diagnostic"
    assert result["formal"] is False
    joins = result["joins"]
    assert len(joins) == 100
    assert {(row["generation"], row["load"], row["function"], row["binary_sha256"])
            for row in joins} == {(1, 1, 31, digest(b"binary-0")), (3, 3, 33, digest(b"binary-1"))}


def test_replay_remains_eligible_with_slow_events(replay):
    rows, receipt, root = replay
    for event in receipt["events"]:
        event["us"] *= 1000
    assert classify(rows, receipt, root)["classification"] == "eligible_diagnostic"


def test_stale_handle_after_same_name_rewrite(replay):
    rows, receipt, root = replay
    for row in rows:
        if row["event"] in ("driver.binary", "driver.function") and row["call"] == 3:
            row["event"] = "dropped_for_test"
        if row["event"] == "compile.end" and row["call"] == 3:
            row["data"]["prepared_function"] = 31
        if row["event"] == "driver.launch" and row["call"] >= 150:
            row["data"]["function"] = 31
        if row["event"] == "launch.end" and row["call"] >= 150:
            row["data"]["direct_function"] = 31
    assert classify(rows, receipt, root)["classification"] == "binary_rewrite"


@pytest.mark.parametrize(
    "event,changes,category",
    [
        ("compiler.output", {"warps": 4}, "wrong_object"),
        ("driver.binary", {"sha256": "0" * 64}, "wrong_object"),
        ("driver.function", {"entry": "wrong_entry"}, "wrong_object"),
        ("driver.function", {"module": 999}, "missing_load"),
        ("driver.launch", {"function": 999}, "missing_load"),
        ("driver.launch", {"stream": 999}, "event_failure"),
        ("v2.metadata", {"source_digest": "a" * 20}, "source_rewrite"),
        ("launch.begin", {"signature": "i64"}, "wrong_object"),
        ("launch.end", {"direct_function": 888}, "wrong_object"),
    ],
)
def test_evidence_layers(replay, event, changes, category):
    rows, receipt, root = replay
    next(row for row in rows if row["event"] == event)["data"].update(changes)
    assert classify(rows, receipt, root)["classification"] == category


def test_wrong_compiler_file_role(replay):
    rows, receipt, root = replay
    output = next(row["data"] for row in rows if row["event"] == "compiler.output")
    output["binary"] = output["metadata"]
    assert classify(rows, receipt, root)["classification"] == "wrong_object"


@pytest.mark.parametrize("missing,category", [
    ("compiler.output", "missing_compiler"), ("v2.metadata", "missing_compiler"),
    ("driver.binary", "missing_load"),
    ("driver.launch", "missing_load"), ("launch.end", "missing_launch"),
])
def test_missing_layer(replay, missing, category):
    rows, receipt, root = replay
    assert classify([r for r in rows if r["event"] != missing], receipt, root)["classification"] == category


def test_wrong_invocation(replay):
    rows, receipt, root = replay
    rows[0]["invocation"] = "different-run"
    assert classify(rows, receipt, root)["classification"] == "receipt_gate"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_receipt_is_strict_and_rejected(replay, value):
    rows, receipt, root = replay
    stats = dict(finite=True, passed=True, rel_l2=value)
    receipt["oracle"] = read_json(strict_json(oracle_receipt(dict(full=stats, batches=[stats]))))
    assert receipt["oracle"]["full"]["finite"] is False
    assert receipt["oracle"]["full"]["passed"] is False
    assert receipt["oracle"]["full"]["rel_l2"]["nonfinite"] in ("NaN", "Inf", "-Inf")
    assert classify(rows, receipt, root)["classification"] == "nonfinite_oracle"


def test_receipt_rejects_unserializable_object(replay):
    rows, receipt, root = replay
    receipt["oracle"]["full"]["rel_l2"] = object()
    assert classify(rows, receipt, root)["classification"] == "receipt_gate"


def test_incomplete_batch_is_never_eligible(replay):
    rows, receipt, root = replay
    receipt["batch"] = 64
    assert classify(rows, receipt, root)["classification"] == "receipt_gate"


@pytest.mark.parametrize("bad_json", ['{"x":NaN}', '{"x":1e900}', '{"x":1,"x":2}'])
def test_strict_reader_rejects_bad_tokens(bad_json):
    with pytest.raises(ValueError):
        read_json(bad_json)


@pytest.mark.parametrize("change", ["empty", "zero", "negative", "nonfinite_sentinel"])
def test_device_event_failure(replay, change):
    rows, receipt, root = replay
    if change == "empty":
        receipt["events"].clear()
    else:
        receipt["events"][0]["us"] = {
            "zero": 0, "negative": -1, "nonfinite_sentinel": {"nonfinite": "NaN"},
        }[change]
    assert classify(rows, receipt, root)["classification"] == "event_failure"


@pytest.mark.parametrize(
    "phase,termination,category",
    [
        ("initialization", "interrupted", "initialization_interrupted"),
        ("initialization", "timeout", "initialization_interrupted"),
        ("plan", "timeout", "compiler_timeout"),
        ("warmup", "timeout", "execution_timeout"),
        ("execute", "timeout", "execution_timeout"),
    ],
)
def test_phase_keeps_initialization_and_execution_separate(replay, phase, termination, category):
    _, receipt, root = replay
    receipt.update(phase=phase, termination=termination)
    assert classify([], receipt, root)["classification"] == category


class Recorder:
    def __init__(self):
        self.rows = []
        self.flagfft_jit_witness_call = lambda: 42
        self.flagfft_jit_witness_record = lambda event, data: self.rows.append((event, read_json(data)))


def test_compiler_capture_survives_in_place_rewrites(tmp_path):
    source = tmp_path / "leaf.py"
    objects = tmp_path / "objects"
    calls = []
    recorder = Recorder()

    def compile_kernel(*args):
        calls.append(args)
        (tmp_path / "leaf.json").write_text(strict_json({"count": len(calls)}))
        (tmp_path / "leaf.npubin").write_bytes(b"kernel bytes")
        return str(tmp_path)

    compiler = SimpleNamespace(compile_a_kernel=compile_kernel)
    with observe_compiler(recorder, compiler, "Ascend", objects):
        for version in (b"original", b"rewrite"):
            source.write_bytes(version)
            assert compiler.compile_a_kernel(str(source), "leaf", "i32", 1, 1, 0, {}) == str(tmp_path)
    assert compiler.compile_a_kernel is compile_kernel
    assert [kind for kind, _ in recorder.rows] == [b"compiler.output", b"compiler.output"]
    first, second = [row for _, row in recorder.rows]
    assert first["source"]["path"] == second["source"]["path"]
    assert first["metadata"]["path"] == second["metadata"]["path"]
    assert first["binary"]["sha256"] == second["binary"]["sha256"]
    for capture, version in zip((first, second), (b"original", b"rewrite")):
        assert (objects / capture["source"]["sha256"]).read_bytes() == version
    assert len(calls) == 2


def test_capture_failure_preserves_compiler_return(tmp_path):
    source = tmp_path / "leaf.py"
    source.write_text("original")
    recorder = Recorder()

    def compile_kernel(*args):
        source.write_text("rewritten")
        return str(tmp_path)

    compiler = SimpleNamespace(compile_a_kernel=compile_kernel)
    with observe_compiler(recorder, compiler, "Ascend", tmp_path / "objects"):
        assert compiler.compile_a_kernel(str(source), "leaf", "i32", 1, 1, 0, {}) == str(tmp_path)
    assert recorder.rows == [(b"compiler.gap", {"reason": "source changed during compilation"})]
