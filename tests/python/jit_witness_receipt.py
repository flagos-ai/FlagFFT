"""Collect and replay optional FlagFFT JIT evidence without consulting live cache paths."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile

PREFIX = "[flagfft-jit-witness] "
OBJECT_SUFFIXES = {
    "Ascend": (".npubin", ".o", ".ttadapter", ".bin"),
    "MACA": (".mcfatbin",),
    "MUSA": (".mubin", ".o", ".so", ".llir"),
    "IX": (".cubin",),
    "A100": (".cubin",),
    "BW1000": (".hsaco",),
    "PPU": (".hgbin",),
}
NONFINITE = ("NaN", "Inf", "-Inf")


def strict_json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True)


def read_json(text):
    def bad_constant(value):
        raise ValueError(f"non-JSON number {value}")

    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    result = json.loads(text, parse_constant=bad_constant, object_pairs_hook=pairs)
    # json.loads also accepts exponent overflow as infinity.
    strict_json(result)
    return result


def oracle_receipt(score):
    """Preserve the frozen judge's result and the M1 strict JSON sentinels."""
    def encode(stats):
        result = dict(stats)
        for name, value in stats.items():
            if isinstance(value, float) and not math.isfinite(value):
                marker = "NaN" if math.isnan(value) else ("Inf" if value > 0 else "-Inf")
                result.update({name: {"nonfinite": marker}, "finite": False, "passed": False})
        return result

    result = {"full": encode(score["full"]), "batches": [encode(x) for x in score["batches"]]}
    strict_json(result)
    return result


def _snapshot(path):
    def stamp(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    with path.open("rb") as file:
        before = os.fstat(file.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("expected a regular compiler file")
        data = file.read()
        if not data or len(data) != before.st_size or not (
            stamp(before) == stamp(os.fstat(file.fileno())) == stamp(path.stat())
        ):
            raise ValueError(f"compiler file changed during capture: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data), "stamp": list(stamp(before))}, data


def _save(root, snapshot):
    identity, data = snapshot
    destination = root / identity["sha256"]
    if not destination.exists():
        with tempfile.NamedTemporaryFile(dir=root) as pending:
            pending.write(data)
            pending.flush()
            try:
                os.link(pending.name, destination)
            except FileExistsError:
                pass
    return identity


@contextmanager
def observe_compiler(library, compiler, platform, objects):
    """Wrap the resident standalone_compile module before plan/execute in one worker."""
    suffixes = OBJECT_SUFFIXES[platform]
    objects.mkdir(parents=True, exist_ok=True)
    current = library.flagfft_jit_witness_call
    current.restype = ctypes.c_uint64
    record = library.flagfft_jit_witness_record
    record.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
    record.restype = None
    original = compiler.compile_a_kernel

    def capture(source_path, fn_name, signature, num_warps, num_stages, device_id, extra_options):
        if not current():
            return original(source_path, fn_name, signature, num_warps, num_stages,
                            device_id, extra_options)
        try:
            source = _snapshot(Path(source_path))
            extra = dict(extra_options)
        except Exception:
            source = None
        folder = original(source_path, fn_name, signature, num_warps, num_stages,
                          device_id, extra_options)
        try:
            if source is None or source[0] != _snapshot(Path(source_path))[0]:
                raise ValueError("source changed during compilation")
            if extra != extra_options:
                raise ValueError("options changed during compilation")
            directory = Path(folder)
            binary = next(directory / (fn_name + ext) for ext in suffixes
                          if (directory / (fn_name + ext)).is_file())
            metadata = _snapshot(directory / (fn_name + ".json"))
            if not isinstance(read_json(metadata[1]), dict):
                raise ValueError("compiler metadata is not a JSON object")
            evidence = {
                "entry": fn_name, "signature": signature, "warps": num_warps,
                "stages": num_stages, "device": device_id, "extra": extra,
                "platform": platform, "source": _save(objects, source),
                "metadata": _save(objects, metadata),
                "binary": _save(objects, _snapshot(binary)),
            }
            record(b"compiler.output", strict_json(evidence).encode())
        except Exception as error:
            try:
                record(b"compiler.gap", strict_json({"reason": str(error)}).encode())
            except Exception:
                pass
        return folder

    compiler.compile_a_kernel = capture
    try:
        yield
    finally:
        compiler.compile_a_kernel = original


class Rejected(ValueError):
    def __init__(self, classification, detail):
        self.classification = classification
        super().__init__(detail)


def require(condition, classification, detail):
    if not condition:
        raise Rejected(classification, detail)


def read_trace(log):
    return [read_json(line[len(PREFIX):]) for line in log.splitlines() if line.startswith(PREFIX)]


def _artifact(objects, identity):
    sha = identity["sha256"]
    require(re.fullmatch(r"[0-9a-f]{64}", sha), "wrong_object", "invalid object digest")
    try:
        data = (objects / sha).read_bytes()
    except FileNotFoundError as error:
        raise Rejected("missing_compiler", f"missing captured object {sha}") from error
    require(len(data) == identity["bytes"] > 0 and hashlib.sha256(data).hexdigest() == sha,
            "wrong_object", "captured bytes disagree with their identity")
    return data


def _check_compiler(compiled, output, generator, objects):
    entry = compiled["entry"]
    require(all(output[k] == compiled[k] for k in
                ("entry", "signature", "warps", "stages", "device", "extra")),
            "wrong_object", "compiler arguments differ")
    require(compiled["source_path"] == output["source"]["path"] and
            Path(output["metadata"]["path"]).name == entry + ".json" and
            Path(output["binary"]["path"]).name in {
                entry + suffix for suffix in OBJECT_SUFFIXES[output["platform"]]
            } and Path(output["metadata"]["path"]).parent == Path(output["binary"]["path"]).parent,
            "wrong_object", "compiler object role differs")
    source = _artifact(objects, output["source"])
    if generator:
        require(generator["entry"] == entry and generator["source_path"] == compiled["source_path"],
                "wrong_object", "generator entry differs")
        require(hashlib.sha256(source).hexdigest().startswith(generator["source_digest"]) and
                re.fullmatch(r"[a-f0-9]{20}", generator["source_digest"]),
                "source_rewrite", "compiler source differs from generated source")
    require(isinstance(read_json(_artifact(objects, output["metadata"])), dict),
            "wrong_object", "compiler metadata is not a JSON object")
    _artifact(objects, output["binary"])
    return output


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _check_oracle(oracle, batch):
    require(type(batch) is int and batch > 0 and isinstance(oracle["batches"], list) and
            len(oracle["batches"]) == batch,
            "receipt_gate", "missing full-batch oracle evidence")
    for stats in [oracle["full"], *oracle["batches"]]:
        require(isinstance(stats, dict), "receipt_gate", "invalid oracle record")
        for value in stats.values():
            if isinstance(value, dict) and "nonfinite" in value:
                require(set(value) == {"nonfinite"} and value["nonfinite"] in NONFINITE and
                        stats["finite"] is False and stats["passed"] is False,
                        "receipt_gate", "invalid nonfinite sentinel")
                raise Rejected("nonfinite_oracle", "frozen oracle reported a nonfinite error")
        require(stats["finite"] is True, "nonfinite_oracle", "frozen oracle reported nonfinite data")
        require(stats["passed"] is True, "numerical_failure", "frozen oracle failed")


def _check_events(events):
    require(isinstance(events, list) and len(events) == 100, "event_failure",
            "expected 100 device events")
    previous = 0
    stream = events[0]["stream"]
    require(type(stream) is int and stream >= 0, "event_failure", "invalid event stream")
    for event in events:
        elapsed = event["us"]
        start, end = event["window_ns"]
        require(_number(elapsed) and elapsed > 0, "event_failure", "nonpositive or invalid event")
        require(type(start) is int and type(end) is int and previous <= start < end and
                event["stream"] == stream, "event_failure", "event window or stream differs")
        previous = end


def _take(records, event, category):
    require(len(records[event]) == 1, category, f"expected one {event} record")
    return records[event][0]


def _index_trace(rows, receipt):
    """Replay in observation order. Only live handle bindings enter the join."""
    calls = defaultdict(lambda: defaultdict(list))
    metadata = {}
    live_kernels = {}
    cached_compilers = {}
    modules = {}
    functions = {}
    bindings = defaultdict(list)
    launches = []
    for row in rows:
        require(row["schema"] == 1 and row["invocation"] == receipt["invocation"] and
                row["pid"] == receipt["pid"], "receipt_gate", "trace invocation or process differs")
        event, call, data = row["event"], row["call"], row["data"]
        require(type(call) is int and call > 0 and type(row["ns"]) is int and row["ns"] > 0
                and isinstance(data, dict), "receipt_gate", "invalid trace envelope")
        records = calls[call]
        records[event].append(row)
        if event == "v2.metadata":
            metadata[data["kernel"]] = data
        elif event == "compile.begin":
            live_kernels[data["kernel"]] = {
                "call": call, "generator": metadata.pop(data["kernel"], None), "complete": False,
            }
        elif event == "compile.end":
            begin = _take(records, "compile.begin", "missing_compiler")["data"]
            state = live_kernels[begin["kernel"]]
            require(state["call"] == call and not state["complete"],
                    "wrong_object", "compiler generation changed")
            state.update(complete=True, prepared=data["prepared_function"], records=records)
            options = records["compile.options"]
            if len(options) == 1:
                args = begin | options[0]["data"]
                key_fields = ("jit", "source_path", "entry", "signature", "warps", "stages", "device", "extra")
                key = strict_json({k: args[k] for k in key_fields})
                outputs = records["compiler.output"]
                if outputs:
                    cached_compilers[key] = _take(records, "compiler.output", "wrong_object")
                state.update(args=args, output=cached_compilers.get(key))
        elif event == "driver.binary":
            modules[data["module"]] = (call, data, tuple(records["compiler.output"]))
        elif event == "driver.function":
            binary = modules.get(data["module"])
            functions[data["function"]] = (data, binary if binary and binary[0] == call else None)
        elif event == "launch.begin":
            begin = data
            state = live_kernels.get(begin["kernel"])
            launches.append({"call": call, "start": row["ns"], "state": state, "records": records})
        elif event == "driver.launch":
            # Snapshot this binding before any subsequent registration can reuse
            # the numeric handle. Store it separately from the input record.
            bindings[call].append(functions.get(data["function"]))
    for launch in launches:
        launch["bindings"] = bindings[launch["call"]]
    return launches


def _check_launch(launch, event, objects, arm):
    records = launch["records"]
    begin = _take(records, "launch.begin", "missing_launch")["data"]
    finish = _take(records, "launch.end", "missing_launch")
    require(launch["start"] <= finish["ns"] <= event["window_ns"][1] and
            begin["stream"] == event["stream"], "event_failure", "launch outside its event window")
    state = launch["state"]
    require(state and state["complete"], "missing_compiler", "launch lacks a completed generation")
    require(arm != "v2" or state["generator"], "missing_compiler", "missing V2 generator evidence")
    require(not state["records"]["compiler.gap"] and state.get("output"),
            "missing_compiler", "no captured output for this compilation")
    if "verified_output" not in state:
        state["verified_output"] = _check_compiler(
            state["args"], state["output"]["data"], state["generator"], objects
        )
    args = state["args"]
    require(all(begin[key] == args[key] for key in ("entry", "signature", "warps")) and
            len(begin["grid"]) == 3 and all(type(x) is int and x > 0 for x in begin["grid"]) and
            all(kind in ("ptr", "i32", "i64") and type(value) is int for kind, value in begin["args"]),
            "wrong_object", "launch arguments differ from the compiled entry")
    driver = _take(records, "driver.launch", "missing_load")
    require(len(launch["bindings"]) == 1, "missing_load", "expected one driver binding")
    loaded = launch["bindings"][0]
    require(loaded and loaded[1], "missing_load", "driver function lacks a binary registration")
    function, (load_call, binary, load_outputs) = loaded
    actual = driver["data"]
    require(launch["start"] <= driver["ns"] <= finish["ns"] and
            actual["stream"] == begin["stream"] and actual["blocks"] > 0,
            "event_failure", "driver launch differs from the event stream")
    direct = finish["data"].get("direct_function", 0)
    require((not direct or direct == actual["function"]) and
            (not direct or not state["prepared"] or direct == state["prepared"]) and
            function["entry"] == begin["entry"], "wrong_object", "driver used a different function")
    output = state["verified_output"]
    expected = output["binary"]
    if len(load_outputs) == 1:
        loaded_output = load_outputs[0]["data"]["binary"]
        require(loaded_output["path"] != expected["path"] or
                loaded_output["sha256"] == expected["sha256"] or
                loaded_output["sha256"] != binary["sha256"],
                "binary_rewrite", "the same path names a different compiler generation")
    require(binary["bytes"] == expected["bytes"] and binary["sha256"] == expected["sha256"],
            "wrong_object", "registered binary differs from the per-call compiler artifact")
    return {"launch": launch["call"], "generation": state["call"], "load": load_call,
            "function": actual["function"], "compiler_call": state["output"]["call"],
            "source_sha256": output["source"]["sha256"], "metadata_sha256": output["metadata"]["sha256"],
            "binary_sha256": binary["sha256"]}


def classify(rows, receipt, objects):
    """Return one diagnostic admission result. Formal scoring stays with the frozen scorer."""
    try:
        strict_json(receipt)
        phase, termination = receipt["phase"], receipt["termination"]
        require(phase in ("initialization", "plan", "warmup", "execute", "complete"),
                "receipt_gate", "unknown progress phase")
        if termination in ("interrupted", "timeout") and phase == "initialization":
            raise Rejected("initialization_interrupted", "worker never completed initialization")
        if termination == "timeout":
            category = "execution_timeout" if phase in ("warmup", "execute") else "compiler_timeout"
            raise Rejected(category, f"watchdog expired during {phase}")
        require(phase == "complete" and termination == "exit_ok", "incomplete_execution",
                "worker did not complete")
        arm = receipt["arm"]
        require(arm in ("legacy", "v2"), "receipt_gate", "invalid arm")
        _check_oracle(receipt["oracle"], receipt["batch"])
        events = receipt["events"]
        _check_events(events)
        launches = sorted(_index_trace(rows, receipt), key=lambda row: row["start"])
        starts = [launch["start"] for launch in launches]
        joins = []
        for event in events:
            start, end = event["window_ns"]
            measured = launches[bisect_left(starts, start):bisect_left(starts, end)]
            require(measured, "missing_launch", "event has no witnessed launch")
            joins.extend(_check_launch(launch, event, objects, arm) for launch in measured)
        return {"classification": "eligible_diagnostic", "formal": False, "joins": joins}
    except Rejected as error:
        return {"classification": error.classification, "formal": False, "detail": str(error)}
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, OSError) as error:
        return {"classification": "receipt_gate", "formal": False, "detail": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("objects", type=Path)
    args = parser.parse_args()
    try:
        result = classify(read_trace(args.trace.read_text()), read_json(args.receipt.read_text()), args.objects)
    except (ValueError, OSError) as error:
        result = {"classification": "receipt_gate", "formal": False, "detail": str(error)}
    print(strict_json(result))
    return 0 if result["classification"] == "eligible_diagnostic" else 1


if __name__ == "__main__":
    raise SystemExit(main())
