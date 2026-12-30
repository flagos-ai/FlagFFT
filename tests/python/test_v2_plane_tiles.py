"""Host-only execution of the 2D pass scheduler with pitched, independent lines."""

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


@pytest.fixture(scope="module")
def schedule(tmp_path_factory):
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
    tmp = tmp_path_factory.mktemp("plane")
    probe = tmp / "schedule.cpp"
    probe.write_text(r"""
#include "v2/v2_router.cpp"
#include <cassert>
#include <iostream>

int main(int argc, char **argv) {
  using namespace flagfft::v2;
  if (argc == 3) {
    const auto request = nlohmann::json::parse(argv[2]);
    std::cout << scalar_axis_warps(request.at("spec"), request.at("config"), request.at("caps"));
    return 0;
  }
  if (argc == 2) {
    try {
      auto request = nlohmann::json::parse(argv[1]);
      const auto abi = validate_stage_abi(request.at("meta"), request.at("spec"));
      auto bytes = request.at("bytes").get<std::array<std::size_t, 4>>();
      abi.check_buffers(bytes[0], bytes[1], bytes[2], bytes[3]);
      std::cout << "ok";
    } catch (const std::exception &) {
      std::cout << "rejected";
    }
    return 0;
  }
  if (argc == 4) {
    std::cout << fits_pitched_real_leaf(std::stoi(argv[1]), std::stoi(argv[2]), 8, std::stoi(argv[3])) << "\n";
    return 0;
  }
  if (argc == 10) {
    const auto n = std::stoi(argv[1]), p = std::stoi(argv[2]), a = std::stoi(argv[3]);
    const int sign = std::stoi(argv[4]), conv = std::stoi(argv[9]);
    const auto table = conv ? vector_chirp_table(n, conv, p, a, sign)
        : vector_axis_table(n, p, a, sign * 2 * flagfft::kPi, std::stoi(argv[5]), std::stoi(argv[6]),
                            std::stoi(argv[7]), std::stoi(argv[8]), append_expanded_axis_roots,
                            !std::stoi(argv[7]) && !std::stoi(argv[8]));
    for (float value : table) std::cout << std::bit_cast<uint32_t>(value) << "\n";
    return 0;
  }
  assert(argc == 9);
  const int64_t h = std::stoi(argv[1]), n = std::stoi(argv[2]), batch = std::stoi(argv[3]);
  const int kind = std::stoi(argv[4]);  // complex, real forward, real inverse
  const bool transposed = std::stoi(argv[5]);
  const int64_t limit = std::stoi(argv[6]), available = std::stoi(argv[7]);
  const bool alias = std::stoi(argv[8]);
  const int64_t w = kind ? n / 2 + 1 : n, plane = h * w;
  const auto side = [&](bool real, int gap) {
    const auto pitch = (real ? 2 : 1) * (w + gap);
    return PlaneSide{pitch, pitch*h, pitch*(h+1), real ? 4 : 8};
  };
  const PlaneLayout layout{side(kind == 1, 2), side(kind == 2, alias ? 2 : 3)};
  const AxisPitch inner{h, transposed ? h : w, plane, transposed};
  const AxisPitch outer{w, inner.row_pitch, plane, !transposed};
  const bool inverse = kind == 2;
  const auto first = inverse ? outer : inner, second = inverse ? inner : outer;
  const auto pass = [&](int i, const AxisEndpoints &ends, int64_t in, int64_t out) {
    Slice4Axis axis{[i](auto, auto src, auto scratch, auto dst, auto count, auto completion) {
      assert(completion == 0);
      std::cout << i << " " << src << " " << dst << " " << count << " " << scratch << "\n";
    }, limit, 64, 2, "axis"};
    tile_plane_axis(axis, ends, in, out, available);
    return Slice4Passes::Pass{ends.input.lines, std::move(axis)};
  };
  try {
    auto a = pass(0, {plane_axis(layout.input, first.lines, inverse), first}, layout.input.element_bytes, 8);
    auto b = pass(1, {second, plane_axis(layout.output, second.lines, !inverse)}, 8, layout.output.element_bytes);
    const Slice4Passes plan(layout, std::move(a), std::move(b), 8*plane, batch, 8*plane+available);
    assert(plan.chunk * plan.bytes_per_batch <= 8*plane + available);
    std::cout << plan.chunk << " " << plan.bytes_per_batch << " "
              << plan.passes[0].second.launches + plan.passes[1].second.launches << "\n";
    launch_slice4(plan, batch, nullptr, 0, 1000000, alias ? 0 : 2000000);
  } catch (const std::invalid_argument &) {
    std::cout << "rejected\n";
  }
}
""")
    exe = tmp / "schedule"
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffunction-sections",
                    "-fdata-sections", "-Wl,--gc-sections", "-Iinclude", "-Isrc", "-Isrc/utils/include",
                    *includes, str(probe), "src/utils/base.cpp", "-o", str(exe)], cwd=root, check=True)

    def run(*args):
        return subprocess.check_output([exe, *map(str, args)], text=True).splitlines()
    return run


@pytest.mark.parametrize("length", [256, 512, 1024, 2048])
def test_pitched_real_leaf_budget(schedule, length):
    # Neither the height nor the user's row padding changes the UB limit.
    assert schedule(length, 192 * 1024, 1) == [str(int(length <= 256))]
    assert schedule(length // 2, 192 * 1024, 0) == ["1"]
    assert schedule(length, 72 * length * 8, 1) == ["1"]
    assert schedule(length, 72 * length * 8 - 1, 1) == ["0"]


@pytest.mark.parametrize("kind", range(3))
@pytest.mark.parametrize("transposed", [0, 1])
@pytest.mark.parametrize("alias", [0, 1])
@pytest.mark.parametrize("h,n,batch,limit,space", [(7, 10, 3, 3, 2048), (9, 11, 1, 20, 4 * 64)])
def test_plane_tile_offsets(schedule, kind, transposed, alias, h, n, batch, limit, space):
    """Use actual launch offsets and counts with NumPy as the per-line FFT."""
    records = schedule(h, n, batch, kind, transposed, limit, space, alias)
    chunk, size, launches = map(int, records[0].split())
    tile = min(limit, space // 64)
    w = n // 2 + 1 if kind else n
    assert chunk == 1 and size == 8 * h * w + tile * 64
    assert launches * batch == 2 * (len(records) - 1)
    rng = np.random.default_rng(17)
    x = rng.standard_normal((batch, h, n))
    if not kind:
        x = x + 1j * rng.standard_normal(x.shape)
    data = np.fft.rfft2(x) if kind == 2 else x
    target = (np.fft.fft2(x), np.fft.rfft2(x.real), x.real * h * n)[kind]
    marker = np.float32(1234.5)
    src = np.full((batch, h + 1, w + 2), marker, np.complex64)
    dst = src if alias else np.full((batch, h + 1, w + 3), marker, np.complex64)
    inputs = src.view(np.float32) if kind == 1 else src
    outputs = dst.view(np.float32) if kind == 2 else dst
    inputs[:, :h, :data.shape[2]] = data
    before = src.copy()
    preserved = outputs.copy()
    temp = np.empty((w, h) if transposed else (h, w), np.complex64)
    temp = temp.T if transposed else temp
    pos = 1
    for b in range(batch):
        temp.fill(np.nan)
        for phase in (0, 1):
            rows = (phase == 0) != (kind == 2)
            left = inputs[b, :h, :data.shape[2]] if phase == 0 else temp
            right = temp if phase == 0 else outputs[b, :h, :target.shape[2]]
            if not rows:
                left, right = left.T, right.T
            for start in range(0, len(left), tile):
                op, si, so, count, scratch = map(int, records[pos].split())
                pos += 1
                assert op == phase and count == min(tile, len(left) - start)
                assert scratch == 1000000 + 8 * h * w
                assert si == (1000000 if phase else b * src.strides[0]) + start * left.strides[0]
                out_base = (0 if alias else 2000000) + b * dst.strides[0]
                assert so == (out_base if phase else 1000000) + start * right.strides[0]
                sl = slice(start, start + count)
                if kind == 2:
                    right[sl] = np.fft.irfft(left[sl], n=n) * n if rows else np.fft.ifft(left[sl]) * h
                else:
                    right[sl] = np.fft.rfft(left[sl]) if kind and rows else np.fft.fft(left[sl])
    assert pos == len(records)
    if not alias:
        np.testing.assert_array_equal(src, before)
    np.testing.assert_array_equal(outputs[:, h:], preserved[:, h:])
    np.testing.assert_array_equal(outputs[:, :h, target.shape[2]:], preserved[:, :h, target.shape[2]:])
    np.testing.assert_allclose(outputs[:, :h, :target.shape[2]], target, atol=5e-5, rtol=1e-5)


def test_plane_tile_limits(schedule):
    def run(limit, space):
        return schedule(8, 8, 3, 0, 1, limit, space, 0)
    assert run(0, 4096) == run(1, 63) == ["rejected"]
    assert run(1, 64)[0] == "1 576 32"
    assert run(7, 4096)[0] == "1 960 8"
    assert run(8, 512)[0] == "1 1024 4"
    assert run(24, 4096)[0] == "3 1024 4"


def test_wave_banked_store_requires_aligned_group_base():
    from dataclasses import replace

    from flagfft_codegen.v2 import HardwareCapabilities, TransformSpec, generate_kernel, select_config
    from flagfft_codegen.v2.config import AxisLayout

    caps = HardwareCapabilities(warp_size=64, max_threads_per_block=1024, max_shared_memory_bytes=131072,
                                register_file_bytes_per_thread=256, multiprocessor_count=16,
                                supports_fast_trig=True, supports_tle_smem=True)
    source = AxisLayout(64, 512, 64 * 512, False, 16, 16 * 512)
    destination = AxisLayout(64, 80, 80 * 512, True, 16, 16)
    spec = TransformSpec("leaf_c2c", 512, batch_hint=256, input_axis=source, output_axis=destination)
    for offset in (16, 17):
        pitched = replace(spec, output_axis=replace(destination, group_pitch=offset))
        config = select_config(caps, pitched)
        assert config.algorithm == "wave_dif" and config.batch_pack == 16
        kernel = generate_kernel(pitched, config, caps)
        assert ("tl.multiple_of(out_base" in kernel.source) == (offset == 16)


@pytest.mark.parametrize("n, lines, edge, inverse, chirp", [
    (96, 13, "c2r_direct", True, False),
    (240, 11, "packed_c2r", True, False),
    (512, 8, "packed_r2c", False, False),
    (1536, 2, "none", True, False), (48, 12, "none", False, False),
    (1536, 2, "none", False, False), (144, 16, "none", False, False),
    (257, 3, "none", True, True),
    (509, 4, "none", False, True),
])
def test_nd_axis_constants(schedule, n, lines, edge, inverse, chirp):
    """Compare uploaded indices, phases and expanded roots with the NumPy simulator."""
    from flagfft_codegen.v2 import TransformSpec, select_config
    from flagfft_codegen.v2.config import AxisLayout
    from test_v2_vector import VECTOR
    from test_v2_vector_axis import _chirp_table, _tables

    packed = edge in ("packed_c2r", "packed_r2c")
    width = n * 2 if packed else n
    bins = width if edge == "none" else width // 2 + 1
    rows = AxisLayout(lines, width, lines * width)
    columns = AxisLayout(lines, lines, lines * bins, True)
    spec = TransformSpec("leaf_c2c", n, "inverse" if inverse else "forward", real_boundary=edge,
                         input_axis=columns if inverse else rows, output_axis=rows if inverse else columns,
                         vector_axis_fft=True, conv_length=1 << (2 * n - 3).bit_length() if chirp else 0)
    cfg = select_config(VECTOR, spec, mode="slice4")
    values = schedule(n, cfg.batch_pack, cfg.tile_size, 1 if inverse else -1, int(inverse), int(not inverse),
                      int(edge == "c2r_direct"), int(packed), spec.conv_length)
    observed = np.array(values, dtype=np.uint32).view(np.float32)
    expected = np.asarray(_chirp_table(spec, cfg) if chirp else _tables(spec, cfg), dtype=np.float32)
    maps = 0 if chirp else cfg.batch_pack * cfg.block_size * (1 + int(cfg.use_pfa) + int(packed))
    np.testing.assert_array_equal(observed[:maps].view(np.uint32), expected[:maps].view(np.uint32))
    np.testing.assert_allclose(observed[maps:], expected[maps:], atol=1e-7)

def test_stage_abi_binds_ordered_tables_and_rejects_corruption(schedule):
    import copy
    import json
    from dataclasses import asdict
    from flagfft_codegen.v2.config import PRIME_AXES, HardwareCapabilities, TransformSpec, select_config
    from flagfft_codegen.v2.generator import generate_kernel

    caps = HardwareCapabilities(warp_size=64, supports_tle_smem=True, max_shared_memory_bytes=65536,
                                multiprocessor_count=96)
    row = TransformSpec("leaf_c2c", 255, n1=255, n2=364, io_layout="fourstep_row", batch_hint=364,
                        direction="inverse", packed_fourstep_axis=True, fused_packed_inverse_row=True)
    col = TransformSpec("leaf_c2c", 256, n1=192, n2=256, io_layout="fourstep_col", batch_hint=192,
                        packed_fourstep_axis=True, fused_packed_forward_col=True)
    specs = [row, col, TransformSpec("prime_leaf", 997, conv_length=2048)]
    specs.extend(TransformSpec(kind, 12289, n1=128, n2=256, conv_length=32768, batch_hint=16)
                 for kind in PRIME_AXES)
    for spec in specs:
        cfg = select_config(caps, spec, mode="slice2" if spec.kind == "leaf_c2c" else "slice3")
        meta = generate_kernel(spec, cfg, caps).metadata("unused")
        slots = meta["stage_abi"]["slots"]
        if spec == row:
            assert [p["offset"] for p in slots[2]["segments"]] == [0, 255, 510]
            phase = sum(p["count"] for p in slots[3]["segments"])
            counts = [510 + 364, phase, 0, 0]
        elif spec == col:
            counts = [256, 192 + 256, 0, 0]
        else:
            counts = [spec.prime_axis, spec.length, spec.conv_length,
                      0 if spec.kind == "prime_leaf" else spec.conv_length]
        request = dict(meta=meta, spec=asdict(spec), bytes=[n * 8 for n in counts])
        assert schedule(json.dumps(request)) == ["ok"]
        for mutate in (
            lambda r: r["bytes"].__setitem__(0, r["bytes"][0] + 8),
            lambda r: r["meta"].update(requires_root_table=False),
            lambda r: r["meta"].update(signature=meta["signature"] + ",i32"),
            lambda r: r["meta"]["arg_names"].reverse(),
            lambda r: r["meta"]["stage_abi"]["slots"][2]["segments"][0].update(offset=1),
            lambda r: r["meta"]["stage_abi"]["slots"][2]["segments"][0].update(role="chirp"),
            lambda r: r["meta"]["stage_abi"].update(n2=9),
        ):
            invalid = copy.deepcopy(request)
            mutate(invalid)
            assert schedule(json.dumps(invalid)) == ["rejected"]


@pytest.mark.parametrize("rows,root_count", [(128, 2304), (256, 4608)])
def test_bluestein_middle_stage_abi(schedule, rows, root_count):
    import copy
    import json
    from dataclasses import asdict
    from flagfft_codegen.v2 import TransformSpec, generate_kernel, select_config
    from test_v2_vector import VECTOR

    cols = 128
    spec = TransformSpec("leaf_c2c", rows, direction="inverse", n1=rows, n2=cols, batch_hint=cols,
                         io_layout="fourstep_row", vector_structured_axis=True, vector_expanded_roots=True,
                         bluestein_middle=True, preflight_launch=True)
    cfg = select_config(VECTOR, spec, mode="slice2")
    meta = generate_kernel(spec, cfg, VECTOR).metadata("unused")
    counts = [root_count, rows * cols, root_count, rows * cols]
    request = dict(meta=meta, spec=asdict(spec), bytes=[n * 8 for n in counts])
    slots = meta["stage_abi"]["slots"]
    assert [p["name"] for p in slots[2:7]] == [
        "roots_ptr", "twiddle_ptr", "reciprocal_roots_ptr", "spectrum_ptr", "nbatch"]
    assert schedule(json.dumps(request)) == ["ok"]

    # Even a self-consistent signature must agree with the fixed launcher.
    swapped = copy.deepcopy(request)
    for params in (swapped["meta"]["arg_names"], swapped["meta"]["stage_abi"]["slots"]):
        params[4], params[5] = params[5], params[4]
    assert schedule(json.dumps(swapped)) == ["rejected"]
    for index in (4, 5):
        invalid = copy.deepcopy(request)
        invalid["bytes"][index - 2] -= 8
        assert schedule(json.dumps(invalid)) == ["rejected"]
        invalid = copy.deepcopy(request)
        invalid["meta"]["stage_abi"]["slots"][index]["segments"][0]["count"] -= 1
        assert schedule(json.dumps(invalid)) == ["rejected"]
        invalid = copy.deepcopy(request)
        types = meta["signature"].split(",")
        types[index] = "*fp64"
        invalid["meta"]["signature"] = ",".join(types)
        invalid["meta"]["stage_abi"]["slots"][index]["type"] = types[index]
        assert schedule(json.dumps(invalid)) == ["rejected"]
    request["spec"]["bluestein_middle"] = False
    assert schedule(json.dumps(request)) == ["rejected"]

@pytest.mark.parametrize(("kind", "algorithm", "waves"), [
    ("prime_leaf", "coop_smem", 4), ("leaf_c2c", "stockham_reg", 8),
])
def test_scalar_plane_register_budget(schedule, kind, algorithm, waves):
    import json

    caps = dict(warp_size=32, supports_fp64=True, supports_wave_gather=True, supports_fast_trig=True,
                supports_tle_smem=True, supports_smem_swizzle=True, supports_packed_u64_io=True,
                register_file_bytes_per_thread=256, max_threads_per_block=1024)
    spec = dict(kind=kind, length=2048, conv_length=2048, dtype="complex128", input_axis={}, output_axis={})
    config = dict(algorithm=algorithm, num_warps=waves)

    def budget():
        request = json.dumps(dict(spec=spec, config=config, caps=caps))
        return int(schedule("scalar", request)[0])

    assert budget() == 2 * waves
    caps["max_threads_per_block"] = waves * caps["warp_size"]
    assert budget() == waves
    caps["max_threads_per_block"] *= 2
    spec.update(length=256, conv_length=256)
    assert budget() == waves
    spec.update(length=2048, conv_length=2048, dtype="complex64")
    assert budget() == waves
