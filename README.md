# FlagFFT

FlagFFT is a JIT-compiled GPU FFT library. It generates backend-targeted GPU
kernels at runtime via [Triton/TLE](https://github.com/FlagTree/flagtree) and
[libtriton_jit](https://github.com/Artlesbol/libtriton_jit), targeting
arbitrary-length transforms that vendor FFT libraries may not optimally
support. The current CMake build supports CUDA, MUSA, PPU, IX
(Iluvatar/Tianshu), MACA (MetaX), NPU (Ascend), and HCU (Hygon BW1000)
backends.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Dependencies](#dependencies)
- [Building](#building)
- [API](#api)
- [CLI Tool](#cli-tool)
- [Testing](#testing)
- [License](#license)

---

## Quick Start

Build the library, install the Python codegen package, and run the full test
suite:

```bash
# 1. Clone
git clone https://github.com/flagos-ai/FlagFFT.git
cd FlagFFT

# 2. Initialize submodule
git submodule update --init --recursive

# 3. Build the library, CLI, and test binaries
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DFLAGFFT_BUILD_CLI=ON \
      -DFLAGFFT_BUILD_TESTS=ON
cmake --build build -j$(nproc)

# 4. Install the Python codegen package (required for JIT kernel generation)
pip install .

# 5. Run the full accuracy + performance test suite
python tools/run_tests.py --combination full --gpus 0
```

The runner prints a live progress table and writes `summary.json` as a flat
array with one element per operator: accuracy (pass/fail), performance
(geometric mean speedup vs the selected backend's reference FFT library) and
the path of the operator's console log. The result directory holds nothing but
JSON and logs.

### Docker

A CUDA development environment with the default dependencies is available:

```bash
docker build -t flagfft-dev -f docker/Dockerfile .
docker run --gpus all -v $(pwd):/workspace/FlagFFT -it flagfft-dev
# Inside the container, run steps 3-5 from above.
```

The Docker image and CI configuration use Python 3.12. MUSA, PPU, IX, MACA,
NPU, and HCU builds require their corresponding vendor SDK/runtime environment
and should be configured with `-DBACKEND=MUSA`, `-DBACKEND=PPU`,
`-DBACKEND=IX`, `-DBACKEND=MACA`, `-DBACKEND=NPU`, or `-DBACKEND=HCU`.

---

## Dependencies

### Required

| Dependency | Minimum Version | Notes |
|---|---|---|
| CMake | 3.18 | Build system |
| C++ compiler | C++20 support | GCC 11+, Clang 14+ |
| Python | 3.10 | JIT codegen + test runner; the provided CUDA Docker/CI environments use 3.12 |
| flagtree | 0.5.0 | triton TLE support |
| Backend SDK | — | CUDA Toolkit, MUSA SDK, PPU SDK, CoreX CUDA-compatible SDK for IX, MACA SDK, CANN/Ascend runtime for NPU, or DTK 26.04/HIP + hipFFT for HCU |
| libtriton_jit | submodule | Triton JIT compiler (`deps/libtriton_jit`) |
| PyYAML | — | Test runner (`pip install pyyaml`) |

### Optional

| Dependency | Purpose |
|---|---|
| Google Test | C++ unit tests (auto-fetched via FetchContent when `FLAGFFT_BUILD_TESTS=ON`) |
| Ninja | Faster build backend (`cmake -G Ninja`) |
| pytest | Python codegen tests |

### Submodule

Initialize the required submodule before building:

```bash
git submodule update --init --recursive
```

This pulls in `deps/libtriton_jit`, which provides the Triton JIT compiler and
`nlohmann_json`.

---

## Building

### Basic Build (library only)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

This produces `build/libflagfft.so`.

### Build Options

| Option | Default | Description |
|---|---|---|
| `FLAGFFT_BUILD_CLI` | `OFF` | Build the `flagfft-cli` benchmark/verification tool |
| `FLAGFFT_BUILD_TESTS` | `OFF` | Build the C++ test suite (requires Google Test; NPU also builds the NumPy capture target, other backends also require a reference FFT library) |
| `BACKEND` | `CUDA` | Backend selector: `CUDA`, `MUSA`, `PPU`, `IX`, `MACA`, `NPU`, or `HCU` |
| `CMAKE_BUILD_TYPE` | — | `Release`, `Debug`, `RelWithDebInfo` |

### Full Build (library + CLI + tests)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DFLAGFFT_BUILD_CLI=ON \
      -DFLAGFFT_BUILD_TESTS=ON
cmake --build build -j$(nproc)
```

The default backend is CUDA. Select another supported backend at configure
time, for example `-DBACKEND=MUSA`, `-DBACKEND=PPU`, `-DBACKEND=IX`,
`-DBACKEND=MACA`, `-DBACKEND=NPU`, or `-DBACKEND=HCU`; the
corresponding SDK and runtime libraries must be installed.

### Iluvatar/Tianshu (IX) Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DBACKEND=IX \
      -DCUDAToolkit_ROOT=/usr/local/corex-4.4.0 \
      -DFLAGFFT_BUILD_CLI=ON \
      -DFLAGFFT_BUILD_TESTS=ON
cmake --build build -j$(nproc)
```

The IX backend uses the CoreX CUDA-compatible driver/runtime and ixfft
reference library. It also requires an Iluvatar-enabled FlagTree/Triton
runtime (for example `flagtree===0.5.1+iluvatar3.1`).

### MetaX C550 (MACA) Build

Use the tested MetaX container and the SDK's `cmake_maca` / `make_maca`
wrappers. Set `-DBACKEND=MACA -DMACA_PATH=/opt/maca`; set all three device
filters to the physical card being tested. The card-4 build and validation
procedure is recorded with the MACA validation results in the workspace
`results/` tree (`20260917_165501_maca_hw_profile/REPORT.md`).

### Ascend (NPU) Build

Use the CANN 9 toolchain and the Ascend-enabled Triton/libtriton_jit checkout:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source /usr/local/Ascend/nnal/asdsip/set_env.sh
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DBACKEND=NPU \
      -DFLAGFFT_TRITON_JIT_SOURCE_DIR=/path/to/libtriton_jit \
      -DFLAGFFT_BUILD_CLI=ON \
      -DFLAGFFT_BUILD_TESTS=ON
cmake --build build -j$(nproc)
```

The FlagFFT Ascend 910B profile is FP32 `C2C`, `R2C`, and `C2R` for
contiguous 1D, 2D, and 3D plans. Native FP64 is unavailable on Ascend 910B:
`Z2Z`, `Z2D`, and `D2Z` plans return `FLAGFFT_NOT_SUPPORTED`; they are never
silently downcast or moved to a CPU fallback. The unified acceptance runner
omits the FP64 dtype cases on NPU before calculating totals and averages.

The native comparison and performance baseline uses the SiP FFT library from
the CANN NNAL installation (`ASCEND_SIP_ROOT` can override the default
`/usr/local/Ascend/nnal/asdsip/latest`). SiP accepts device tensors and covers
FP32 `C2C`/`R2C`/`C2R` in contiguous 1D/2D/3D out-of-place plans on 910B.
Each dimension must be at most `2^27` with no prime factor above 199, and the
documented input-element limit is `2^30`. The runner still checks FlagFFT
against NumPy when SiP is unavailable for a case; only its platform and
performance rows are `Skipped`. SiP may modify the input of a power-of-two
horizontal 1D transform of length at least 32768, so the benchmark refreshes
its reference input before each execution.

When built with `-DFLAGFFT_NPU_ENABLE_SIP_EXECUTION=ON` (on by default for
`BACKEND=NPU`), FlagFFT also exposes `FLAGFFT_NPU_EXECUTION_BACKEND=auto|sip|triton`.
The default `auto` mode delegates eligible contiguous, out-of-place 1D FP32
plans to the installed SiP library and falls back to FlagFFT's Triton executor
for unsupported shapes or in-place calls. `sip` requires SiP support, while
`triton` forces the independent FlagFFT kernels. Plan descriptions include the
selected execution backend. Since `auto` uses the same SiP library as the
benchmark reference, its speedup measures wrapper/delegation overhead rather
than the performance of FlagFFT's own FFT kernels; use `triton` for native
kernel comparisons.

### Hygon BW1000 (HCU) Build

Use the HCU 3.6 DTK 26.04 image from the
[FlagTree HCU user manual](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-hcu).
The FlagFFT HCU adaptor uses HIP for device memory, streams, events, and
graphs, and hipFFT as the correctness/performance reference. BW1000 reports
`gfx936` with 64-thread wavefronts, so the generated target is
`hcu:gfx936:64`. Set `HIP_VISIBLE_DEVICES` to the physical BW1000 IDs under
test; the acceptance runner sets it per worker when `--gpus` is used:

```bash
export FLAGTREE_BACKEND=hcu
export HIP_VISIBLE_DEVICES=6,7
cmake -S . -B build-hcu -DCMAKE_BUILD_TYPE=Release \
      -DBACKEND=HCU -DFLAGFFT_BUILD_CLI=ON -DFLAGFFT_BUILD_TESTS=ON
cmake --build build-hcu -j$(nproc)
```

On BW1000 (`gfx936`), FP32 and FP64 plans automatically use the qualified
runtime settings in [`conf/hcu_bw1000.sh`](conf/hcu_bw1000.sh), including
resource-based packing, native execution and graph replay for 2D real plans.
Individual environment settings override these defaults. Set
`FLAGFFT_HCU_OPTIMIZED_DEFAULTS=0` to disable the automatic settings; explicit
overrides remain in effect. No profile needs to be sourced for normal library
use. The profile also enables full-batch capture for acceptance runs.
See [BW1000 acceptance results](docs/hcu-bw1000-acceptance.md) for qualified
revisions, the passing canonical suite and the remaining expanded-suite gaps.

### Environment Variables

| Variable | Description |
|---|---|
| `FLAGFFT_PYTHON` | Path to the Python interpreter used by JIT codegen (default: `python3` from PATH); keep its Python minor version aligned with the CMake build interpreter |
| `FLAGFFT_V2_MODE` | Unset, empty, and `slice4` use Slice4. Diagnostic modes are `auto`, `slice1`, `slice2`, `slice3`, and `fallback`. |
| `FLAGFFT_V2_TRACE_PLAN` | Set to `1` to trace plan selection, tuning eligibility and compilation on stderr (process ID and monotonic microseconds). Leave unset for measurements. Does not affect cache keys. |
| `FLAGFFT_V2_AUTOTUNE` | `off` selects analytically, `online` measures and persists supported candidates, and `cache` reuses measurements when present. |
| `FLAGFFT_V2_CACHE_DIR` | V2 artifact and tuning cache root. Uses `.flagfft` beside the executable when writable, otherwise the user cache directory. |
| `FLAGFFT_HCU_PREPARED_LAUNCH` | HCU reuses prepared native kernel handles for explicit streams by default; set `0` to use generic dispatch. Default streams and installed launch hooks use the generic path. |


R5.3 returns `FLAGFFT_NOT_SUPPORTED` (14) with a null output handle when a
descriptor has no V2 plan, including when `FLAGFFT_V2_REQUIRE` is unset.
Explicit `FLAGFFT_V2_MODE=off` and `0` return the same status and null handle.
An invalid mode name returns `FLAGFFT_SETUP_FAILED` (7). Partial input/output
overlap returns `FLAGFFT_INVALID_VALUE` (4). Supported exact in-place layouts
use the same handle and stream APIs as out-of-place layouts.
`flagfftPlanMany` returns `FLAGFFT_ALLOC_FAILED` (2) with a null handle after
allocation failure.

The hardware-specific experiments below describe releases prior to R5.3.

### Hardware profiles and IX experiments

On IX arch `71`, contiguous FP32 1D single requests select scoped policies:

| Length | Complex FFT policy | Real FFT policy |
|---|---|---|
| 1024 | `[16,8,8]`, tensor exchange, two physical warps | Same leaf with real input/output |
| 2048 | Tensor exchange, two physical warps | R2C packs even/odd samples into a 1024-point complex leaf and reconstructs the half spectrum in one kernel; C2R keeps the real-boundary leaf |
| 16384 | TLE exchange, 16 FFTs per row/column tile, four physical warps | Full-length real-boundary Four-Step with warp FFTs |
| 328050, 340200 | Interleaved shared exchange and twiddle recurrence | Half-length complex FFT plus pre/postprocess |
| 663000 | Grouped TLE exchange, four FFTs per tile | Half-length complex FFT with grouped exchange and packed pre/postprocess |
| 1048576 | Resource-bounded dense Four-Step tiles | Half-length complex FFT plus pre/postprocess |

Single real transforms of length 16 use one physical warp; disable this with
`FLAGFFT_IX_SMALL_REAL=0`. Single complex transforms of length 16/210/1024/2048
and single real boundaries of length 210/1024/2048 use packed complex I/O.
The 1024/2048 leaves specialize single-batch indexing where eligible; disable
this with `FLAGFFT_IX_STATIC_SINGLE=0`, or use `FLAGFFT_IX_VEC_IO=0` for scalar I/O. The
16384 single real path can be rolled back with `FLAGFFT_IX_SHORT_REAL=0`.

For IX arch `71`, contiguous FP32 1D batch-64 requests at length 1024 or 2048
use tensor exchange and four physical warps. The 1024-point leaf uses
`[8,8,4,4]`; the 2048-point C2C/C2R leaf uses its measured factor order.
The 2048-point R2C path uses the fused 1024-point `[16,8,8]` leaf with two
physical warps.
The 16384-point batch-64 C2C plan uses one TLE CTA per transform, with
`[16,16,16,4]`, sixteen physical warps, and 128 KiB of shared memory. Its
shared-memory permutation and disjoint-write scheduling keep the transform
inside the block. `FLAGFFT_IX_FOURSTEP_CTA=0` restores the earlier path.
The 8191/16381 batch-64 Bluestein plans use their qualified TLE presets:
respectively 32/16 FFTs per tile, four physical warps, and narrowly scoped
removal of redundant shared-memory write/write fences. Read/write fences and
explicit barriers remain. The 8191 preset also reorders row-stage registers
for contiguous output. The 663000-point single/batch plans use four FFTs per
tile, with the same dependence checks on statically unrolled mixed-radix
stages. `FLAGFFT_IX_TLE_FOURSTEP_DEFAULTS=0` restores the earlier Four-Step and
prime policies; `FLAGFFT_IX_CT_SINGLE=0` or `FLAGFFT_IX_CT_BATCH=0` disables
the corresponding single or batched presets.
For 23-point batch-64 R2C/C2R, a direct real DFT folds the two conversion
kernels into the transform; `FLAGFFT_IX_REAL_DIRECT_DFT=0` restores the prior path.
At length 16384, batch-64 R2C/C2R use a fused, packed 8192-point complex
child: R2C uses `[32,16,16]` with eight physical warps; C2R uses
`[8,8,8,16]` with sixteen. Both use one transform per CTA.
`FLAGFFT_IX_FOURSTEP_CTA=0` restores the earlier multi-kernel child;
`FLAGFFT_PACKED_REAL=0` disables this real-transform path.
At lengths 185640, 340200, 524288, and 663000, batch-64 R2C/C2R also use
the packed half-length complex Four-Step child. These cases keep the full-length
path when `FLAGFFT_IX_CT_BATCH=0` or `FLAGFFT_PACKED_REAL=0`.
Set `FLAGFFT_IX_FUSED_R2C=0` before starting the process to
disable fused packed R2C reconstruction. Set `FLAGFFT_IX_CT_BATCH=0` to
compare with the previous batch path.

For dense FP32 batch-64 CT requests at N=1024, request preset 11 selects radices 16-by-8-by-8, two physical warps, one FFT per
CTA, and portable recurrence exchange for C2C, R2C, and C2R. All twelve scoped
NumPy checks across three input amplitudes passed; minimum speedups were
0.7804x for C2C, 0.8695x for C2R, and 0.8521x for R2C. At N=16, C2C and R2C pack four FFTs into one physical warp; C2R uses
one FFT per warp after its three-amplitude qualification reached 0.9884x; `FLAGFFT_IX_SMALL_CT_BATCH_WARP=0` disables that route.
At N=210, C2C and C2R retain the 7-by-6-by-5 geometry and eight FFTs per
CTA, with recurrence twiddles selected by request preset 12. Their three-amplitude
checks passed with minimum speedups of 1.1764x and 0.8776x respectively.
The N=210 R2C request uses preset 13: sixteen FFTs per CTA, sixteen physical
warps, and recurrence twiddles. Its intermediate shared stores are permutations
of independent FFT-slot/frequency addresses. The existing CoreX postpass removes
only adjacent write-only fences; read/write dependencies and explicit stage
barriers remain. Three-amplitude scoped checks passed at warmup 10 / iterations
100 with a 1.0380x speedup. `FLAGFFT_IX_TLE_REAL_DISJOINT=0` retains the original
compiler fences. Other launch widths or batch tiles retain their fences.
The N=2048 batch-64 fused R2C leaf also loads adjacent even/odd FP32 input
samples as aligned pairs; `FLAGFFT_IX_PACKED_R2C_INPUT=0` restores scalar loads.
`FLAGFFT_IX_CT_BATCH_PACKED_IO=0` disables the short-CT request presets.

The dense FP32 C2C request at N=340200 and batch=64 uses packed complex I/O,
recurrence twiddles, interleaved shared FFT slots, and eight axis FFTs per CTA tile.
Request preset 10 transports these settings while retaining the 504-by-675
Four-Step geometry. Both directions passed scoped NumPy checks at input scales
2^-20, 1, and 2^20 with warmup 10 / iterations 100; the scoped minimum speedup
was 0.7623x. The complete frozen 30-operator run remains the acceptance gate.
`FLAGFFT_IX_CT_BATCH=0` or `FLAGFFT_IX_TLE_FOURSTEP_DEFAULTS=0` rolls back this policy.

Other lengths, batch sizes, ranks, architectures and FP64 retain their existing
paths. Set `FLAGFFT_IX_CT_SINGLE=0` **before starting the process** to disable
the single CT policy and request-level Four-Step presets; use the per-path
switches above for other comparisons. Use `FLAGFFT_PACKED_REAL=0` together with `FLAGFFT_IX_FUSED_R2C=0`
to compare R2C with the full-length real path; the fused reconstruction
has its own switch. The policies select matching stage-twiddle
tables and have separate in-process and filesystem kernel cache entries.

Use `tools/ix_ct_single_sweep.py --binary <build>/flagfft-cli --batches 1,64 --output-dir
<workspace>/results/<timestamp>_ix_ct_single` for serial, alternating
baseline/default measurements on physical GPU 2 (`--gpu` selects another card).
Accuracy validation remains
the responsibility of `tools/run_tests.py`; screening timings alone are not
acceptance results.

`flagfft-cli device-info --json` reports the current device's driver-queried
warp size, thread-block limit and shared-memory limits. Code generation receives
these facts explicitly. `balanced` uses the device warp width for leaf launch
heuristics and bounds packing by queried shared-memory and live-value limits.
`native` uses the device warp width without the live-value packing guard.
Algorithmic
radices and transpose tile dimensions retain their existing meaning.
`packed` additionally targets one device warp when packing small leaf FFTs;
it is an experiment, not a claim of better performance for every shape.
Generated modules use profile-specific directories, and compiled plan text
records warp size, block threads, packing and the profile identifier.

Run isolated FP64 diagnostics and correctness-gated paired experiments in the
backend's container, with `PYTHONPATH` pointing at this checkout's `python/`:

```bash
./build/flagfft-cli device-info --json
python tools/probe_capabilities.py --build-dir build \
  --output-dir ../results/20260917_000000_ix_fp64_probe
python tools/benchmark_hardware_profile.py --build-dir build --policies legacy,balanced --repeats 3 \
  --output-dir ../results/20260917_001000_ix_hardware_policy
```

Use a fresh timestamped output directory for each run. The paired experiment
uses warmup 5 / iterations 20, rotates policy order across repetitions, checks
FlagFFT against NumPy, and writes incremental CSV plus per-case logs. Times
cover the complete FFT execution, excluding plan creation/JIT and host copies.
For acceptance use `tools/run_tests.py`; the experiment is a representative
matrix, not a replacement for the complete 30-operator report.

FP64 diagnostics test native-SDK arithmetic (CoreX `clang++`, otherwise `nvcc`), Triton arithmetic and small
FlagFFT/platform FFTs in separate bounded processes. A failed compiler or
library probe does not prove missing hardware support; passing a small probe
does not certify every transform. Diagnostics do not enable IX FP64 acceptance.
Pass `--capability-report <probe-dir>/capabilities.json` to `tools/run_tests.py`
to attach the probe to the acceptance JSON. The runner checks the device identity
and launch limits before accepting this report; its recorded environment and
tested scope remain relevant when interpreting the results.

### Install

```bash
cmake --install build --prefix /usr/local
```

Installs `libflagfft.so`, the public header (`flagfft.h`), and `flagfft-cli` (if
built), plus the private `libflagfft_triton_jit.so` runtime and the Python
helper scripts it needs, so an installed build does not depend on the source
checkout or on a separately installed `libtriton_jit`. The `flagfft_codegen`
Python package (`pip install .`), PyTorch, and the CUDA runtime remain external
prerequisites.

---

## API

FlagFFT exposes a cuFFT-compatible C API in `include/flagfft.h`.

### Plan Creation

```c
flagfftPlan1d(plan, nx, type, batch)
flagfftPlan2d(plan, nx, ny, type)
flagfftPlan3d(plan, nx, ny, nz, type)        // contiguous row-major rank-3 plan
flagfftPlanMany(plan, rank, n, inembed, istride, idist,
                onembed, ostride, odist, type, batch)
```

### Execution

```c
// Complex-to-Complex (single & double precision)
flagfftExecC2C(plan, idata, odata, direction)
flagfftExecZ2Z(plan, idata, odata, direction)

// Real-to-Complex (forward)
flagfftExecR2C(plan, idata, odata)
flagfftExecD2Z(plan, idata, odata)

// Complex-to-Real (inverse)
flagfftExecC2R(plan, idata, odata)
flagfftExecZ2D(plan, idata, odata)
```

### Management

```c
flagfftSetStream(plan, stream)    // Attach a backend stream
flagfftDestroy(plan)              // Free plan resources
flagfftGetPlanDescription(plan)   // Human-readable plan summary
```

### Data Types

| FlagFFT Type | C Type | Description |
|---|---|---|
| `flagfftComplex` | `float2` | Single-precision complex |
| `flagfftDoubleComplex` | `double2` | Double-precision complex |
| `flagfftReal` | `float` | Single-precision real |
| `flagfftDoubleReal` | `double` | Double-precision real |

### Transform Types

| Type Constant | Transform |
|---|---|
| `FLAGFFT_C2C` | Complex → Complex |
| `FLAGFFT_Z2Z` | Double Complex → Double Complex |
| `FLAGFFT_R2C` | Real → Complex |
| `FLAGFFT_D2Z` | Double Real → Double Complex |
| `FLAGFFT_C2R` | Complex → Real |
| `FLAGFFT_Z2D` | Double Complex → Double Real |

`flagfftPlan3d` supports contiguous row-major rank-3 plans for all six
transform types. The corresponding contiguous rank-3 forms are also available
through `flagfftPlanMany`; arbitrary custom strides and layouts beyond the
supported forms remain unsupported.

### Currently Supported

| Feature | Status |
|---|---|
| Rank-1 arbitrary-length C2C, Z2Z | ✅ Cooley-Tukey + Bluestein/Rader |
| Rank-1 arbitrary-length R2C, D2Z (forward) | ✅ |
| Rank-1 arbitrary-length C2R, Z2D (inverse) | ✅ |
| Rank-1 roundtrip (R2C→C2R, D2Z→Z2D) | ✅ |
| Rank-2 contiguous row-major C2C, Z2Z | ✅ RTRT decomposition |
| Rank-2 contiguous row-major R2C, D2Z, C2R, Z2D | ✅ |
| Rank-3 contiguous row-major C2C, Z2Z | ✅ RTRT decomposition (n2 → n1 → n0 + 3D axis permutations) |
| Rank-3 contiguous row-major R2C, D2Z, C2R, Z2D | ✅ half-packed on the innermost axis |
| Ascend 910B FP32 profile | ✅ FlagFFT C2C, R2C, C2R for contiguous 1D/2D/3D; FP64 Z2Z/Z2D/D2Z return `FLAGFFT_NOT_SUPPORTED`; SiP is the FP32 platform reference |
| Batched transforms | ✅ |
| In-place and out-of-place | ✅ |
| Backend adaptors | ✅ CUDA, MUSA, PPU, IX, NPU (selected at build time) |
| Backend stream attachment | ✅ |

For the CUDA backend, `2^20` rank-1 transforms on `sm_80` select a `1024 x 1024`
Four-Step decomposition. The TLE kernels apply contiguous, asynchronously
loaded twiddles in the row pass, pack two adjacent row FFTs and four adjacent
column FFTs per block for single precision, and XOR-swizzle shared-memory
indices to reduce bank conflicts.

### Planned / Not Yet Supported

| Feature | Status |
|---|---|
| Rank-2 more exec algos | RTRT only now |

---

## CLI Tool

`flagfft-cli` is a native benchmark and verification tool. Build it with
`-DFLAGFFT_BUILD_CLI=ON`.

### Subcommands

#### `bench` — Benchmark FFT performance

```bash
flagfft-cli bench [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--rank` | `1` | Transform rank: `1`, `2`, or `3` |
| `--api` | `c2c` | Transform type: `c2c`, `z2z`, `r2c`, `d2z`, `c2r`, `z2d` |
| `--shape` | required | Transform size(s), comma-separated: `1024`, `256x256`, `16x16x16`, `1024,2048,4096` |
| `--batch` | `1` | Batch size |
| `--direction` | `forward` | `forward` or `inverse` |
| `--placement` | `out-of-place` | `out-of-place` or `in-place` |
| `--warmup` | `10` | Warmup iterations |
| `--iters` | `100` | Measurement iterations |
| `--json` | — | Output results as JSON |
| `--print-path` | — | Print the execution plan decomposition path (use with `--json`) |

**Examples:**

```bash
# Benchmark 1D C2C FFT of size 4096, batch 256
flagfft-cli bench --api c2c --shape 4096 --batch 256

# Benchmark 2D Z2Z FFT
flagfft-cli bench --rank 2 --api z2z --shape 256x256

# Benchmark 3D C2C FFT
flagfft-cli bench --rank 3 --api c2c --shape 16x16x16

# Compare multiple sizes with JSON output
flagfft-cli bench --api r2c --shape 1024,2048,4096,8192 --json

# Print the kernel execution plan
flagfft-cli bench --api c2c --shape 997 --print-path --json
```

#### `verify`

`flagfft-cli verify` takes the same case options as `bench` and compares a
single execution with the platform's reference FFT. Its JSON report includes
relative L2 error for each case. An unavailable reference returns exit 77,
and a failed comparison returns exit 1.

#### `tune`

```bash
flagfft-cli tune --api c2c --shape 1048576 --batch 256
```

`tune` uses V2 online selection and then recreates the plan in cache mode.
It verifies both directions against the reference FFT and reports timings
for the selected plans. `--max-candidates` controls the V2 search limit.
The screen and final warmup/iteration options control the online and cache
report measurements. `--finalists` remains accepted for existing invocations.

`--db PATH` selects `PATH.v2` as the cache root. The original SQLite file can
stay in place. Use `FLAGFFT_V2_CACHE_DIR=PATH.v2` with
`FLAGFFT_V2_AUTOTUNE=cache` to reuse results in other commands.
`--no-save` uses a temporary cache and removes it when the command exits.

### Exit Codes

| Code | Meaning |
|---|---|
| `0` | Passed |
| `1` | Failed / invalid arguments |
| `2` | Runtime error |
| `77` | Skipped / unsupported |

---

## Testing

FlagFFT has three layers of testing: a unified Python test runner, C++ unit
tests (Google Test), and Python codegen tests (pytest).

### Unified Test Runner

`tools/run_tests.py` is the single entry point for the 30 acceptance operators.
Correctness compares FlagFFT and, when available, the platform FFT library
independently against a float64/complex128 NumPy reference. An operator passes
correctness only when all selected FlagFFT-vs-NumPy cases pass; platform-library
failures are reported under `platform_accuracy` and do not fail FlagFFT
correctness. Performance continues to use `flagfft-cli bench`.

Install test dependencies with `pip install -e '.[test]'` and build with
`-DFLAGFFT_BUILD_TESTS=ON -DFLAGFFT_BUILD_CLI=ON`. The test build includes
`build/ctest/numpy_fft_capture`; no separate validation build is required.

`conf/operators.yaml` defines the following 30 logical operators. Each operator
expands to `torch.float32` and `torch.float64`; the runner maps those dtype
values to C2C/R2C/C2R or Z2Z/D2Z/Z2D internally.

| Group | Operator ID example |
|---|---|
| 1D CT single | `1d_ct_single_c2c` |
| 1D CT batch | `1d_ct_batch_c2c` |
| 1D four-step single | `1d_fourstep_single_c2c` |
| 1D four-step batch | `1d_fourstep_batch_c2c` |
| 1D prime single | `1d_prime_single_c2c` |
| 1D prime batch | `1d_prime_batch_c2c` |
| 2D single | `2d_c2c` |
| 3D single | `3d_c2c` |
| 2D batch | `2d_batch_c2c` |
| 3D batch | `3d_batch_c2c` |

`batch: single/batch` in an operator is a category, not a numeric batch
count. `conf/test_matrix.yaml` sets 1D batch to 64, 2D/3D batch to 4, and keeps
single-transform batch at 1. All cases run out-of-place, including 2D/3D batch
cases through contiguous PlanMany layouts without custom embeds or strides.
The current full matrix expands to 400 cases before backend dtype omissions.
The four-step group also checks that the captured runtime plan contains a
FourStep node.

The current IX acceptance policy disables FP64. The runner omits
`torch.float64` cases from the manifest's expanded case list on IX and does
not count them as skipped or completed work; every logical operator still runs
for FP32.

IX acceptance must set `FLAGFFT_NUMPY_CAPTURE_FULL_BATCH=1`. The capture's
historical 128 MiB transfer chunk also changes the execution plan's batch;
without this setting, a large batch case can validate smaller independent
plans and miss a batch-layout error. The runner records the requested and
executed batches and rejects a missing or mismatched full-batch report.
Memory-limited chunked checks remain useful diagnostics, but do not certify
the requested batch plan.

For a complete IX qualification, use one committed source/build and an idle
GPU, with tuning disabled and diagnostic kernel overrides cleared:

```bash
FLAGFFT_EXECUTION_POLICY=balanced FLAGFFT_TUNE_DISABLE=1 \
FLAGFFT_NUMPY_CAPTURE_FULL_BATCH=1 \
python tools/run_tests.py --build-dir /absolute/path/to/build \
  --gpus 2 --combination full --scales all --warmup 10 --iters 100 \
  --timeout 600 --output-dir /absolute/path/to/results/YYYYMMDD_HHMMSS_ix_30op
```

This expands to 600 FP32 accuracy cases (three amplitudes) and 200 performance
cases across 30 operators. Acceptance requires each operator's geometric
mean speedup, computed from its own cases, to reach `0.85`, and every case to
reach `0.65x`. A successful runner exit checks execution and numerical status;
it does not enforce these performance thresholds. Keep incorrect reference
timings visible and report their raw ratios separately from statistics over
valid references. A collection of faster targeted runs is screening evidence;
the complete final-source run is the acceptance result.

On NPU, Ascend 910B does not support FP64, so the runner omits those cases
before launch and aggregation. The FP32 cases run FlagFFT against NumPy. SiP
is used for its supported out-of-place 1D/2D/3D C2C/R2C/C2R shapes. Cases
outside SiP's size or prime-factor limits retain the FlagFFT NumPy result while
their platform and performance rows are marked `Skipped`. NPU performance
reports SiP reference timing and speedup wherever that reference exists.

Complex APIs test both directions; real-to-complex APIs test forward and
complex-to-real APIs test inverse. Real-inverse inputs have valid
multidimensional Hermitian half spectra. NumPy inverse results are multiplied
by the transform size to match the unnormalized device APIs. Both comparisons
use the existing size/precision-aware worst-batch `rel_l2` and `rel_linf`
limits and reject nonfinite values.

#### Usage

| Flag | Default | Description |
|---|---|---|
| `--ops` | All 30 | Comma-separated acceptance operator IDs |
| `--op-list-file` | — | One operator ID per line; `#` starts a comment |
| `--start` | — | Start at this operator in configuration order |
| `--combination` | `full` | Group filter: the six groups above; comma-separated, or `full/all` alone |
| `--gpus` | `0` | Comma-separated device IDs or `all` |
| `--build-dir` | `build` beside the runner | CMake build directory |
| `--capture-bin` | `<build-dir>/ctest/numpy_fft_capture` | Optional native capture override |
| `--output-dir` | Workspace `results/<timestamp>_acceptance30` | Fresh result directory |
| `--incremental-csv` | `<output-dir>/incremental.csv` | One flushed row per completed case/phase |
| `--accuracy-only` / `--performance-only` | Both phases | Mutually exclusive phase filters |
| `--scales` | Matrix scales, or `[1.0]` if omitted | Comma-separated positive input amplitudes, or `all` for `2^-20,1,2^20` |
| `--shapes` | All configured sizes | Exact shapes, e.g. `256,64x64` |
| `--max-cases` | — | Select the first N cases for a partial run |
| `--timeout` | `200` | Independent timeout for each FlagFFT/platform/benchmark process |
| `--warmup` / `--iters` | `10 / 100` | Benchmark warmup and measurement iterations |
| `--dry-run` | — | Print selected cases without execution or result files |
| `--color` | `auto` | `auto/always/never` |

The old 18 API/rank IDs are replaced by the acceptance IDs above. The old
`1d_bs_single/batch` group filters are accepted as aliases for
`1d_prime_single/batch`; 2D is now one group containing both CT and Prime
sizes. Stages are no longer configured or filtered.

```bash
# Full acceptance suite; results are outside the repository/worktree.
python tools/run_tests.py --gpus 0

# Inspect the entire 30-operator execution matrix without using a GPU.
python tools/run_tests.py --dry-run

# NumPy correctness for selected operators.
python tools/run_tests.py --accuracy-only \
  --ops 1d_ct_single_c2c,1d_prime_batch_c2r

# Prime batch group.
python tools/run_tests.py --combination 1d_prime_batch --gpus 0

# All three correctness scales. Benchmark runs once per shape/batch/direction.
python tools/run_tests.py --scales all --ops 1d_ct_single_c2c
```

For a survey beyond the acceptance shapes, select the discovery matrix with
`--matrix-file conf/test_matrix_generalization.yaml`. A separate fixed holdout is available
in `conf/test_matrix_generalization_holdout.yaml`; see the
[test matrix guide](conf/README.md) for coverage, counts and remote execution.

#### Output

All outputs use format version 3. `summary.json` is a flat array with one
element per operator, matching the shape the acceptance platform parses.
Filtered runs contain the selected operators, and the manifest records the
exact partial selection.

- `manifest.json`: selected operators, complete expected case lists, parameter matrix and runtime environment.
- `summary.json`: one element per operator, in acceptance order, carrying `accuracy`, `platform_accuracy`, `performance`, `perf_log_path` and the run metadata.
- `incremental.csv`: case/phase, operator ID, shape, numeric batch, direction, scale, both correctness statuses and errors, policy skip reason, limits, timings and actual plan. CSV quoting preserves multiline plan text.
- `{op_id}/{accuracy,platform_accuracy,performance}_result.json`: aggregate per-operator results, including the per-case metrics, seeds, hashes and plans. The `accuracy.details` and `performance.data.default` report fields are retained here.
- `{op_id}/accuracy.log`: the FlagFFT and platform capture console output for every accuracy case of that operator, with each plan between `FLAGFFT PLAN BEGIN/END` delimiters and each case introduced by a `----- <case_id> <impl> -----` header. The file closes with a pytest-shaped verdict line, so a platform log parser derives the same counts and status as `summary.json`.
- `{op_id}/perf.log`: the benchmark console output for every performance case.

Neither the generated input nor the captured output ever touches the disk. The
input is regenerated from its seed one batch group at a time and pushed into the
capture's stdin as the capture consumes it, and the output is streamed back
through a pipe and folded into the NumPy comparison batch by batch. The scratch
directory holds nothing but the capture's own console logs. No `.bin`, `.npy`,
`case.json`, `flagfft_plan.txt` or per-case directory is produced, so a full run
writes exactly five files per operator.

In `summary.json`, `accuracy` and `platform_accuracy` carry the counts, the
`PASS`/`FAIL` status and the log path the platform reads; `performance` is one
row per case with the measured speedup in the complex column and the operator's
geometric mean in `avg_speedup`.

Correctness and performance have separate case IDs; scale is omitted from
performance IDs. A missing result cannot make an operator pass. Numeric
failures serialize nonfinite metrics as JSON null while retaining failure
status. A plan is saved as soon as its creation succeeds and refreshed after
successful execution; creation failures have `plan: null`.

Performance rows retain the raw speedup and record `baseline_valid`. NPU rows
for SiP-supported cases include reference timing and speedup; policy-skipped
reference cases serialize those fields as `null`.
An incorrect platform baseline is excluded from the aggregate speedup
statistics; operators failing FlagFFT correctness are excluded as well.
Performance-only runs have an unknown baseline validity.

Exit code is 0 when all requested FlagFFT correctness and/or performance phases
pass; unsupported fp64 dtypes are omitted from the totals. Exit code 1
indicates a failure, incomplete phase, or unexpected skip; 2 is a configuration
error and 130 is interruption. Platform correctness is reported independently.

### FlagOS OpTest

Use a vendor runtime with PyTorch, FlagTree/Triton, and the SDK and reference
FFT library for the device under test. The build needs CMake, Ninja, a C++
toolchain. Install FlagFFT and
[OpTest](https://github.com/flagos-ai/optest) with FlagFFT support in the same
Python environment. From the FlagFFT checkout, run:

```bash
uv pip install -e '.[test]'
flagos-gpu-check --format json
export FLAGOS_GPU_VENDOR=nvidia
export FLAGFFT_BUILD_DIR="$PWD/build-optest"
tools/build_optest.sh
flagos-optest --ops 1d_ct_single_c2c,2d_batch_r2c,3d_c2r \
  --gpus "$AVAILABLE_GPUS" --quick --dump-output --output-dir "$RESULT_DIR"
flagos-add-labels "$RESULT_DIR"
flagos-psum-html "$RESULT_DIR" -o "$RESULT_DIR/result.html"
python tools/check_optest_summary.py "$RESULT_DIR" \
  --ops 1d_ct_single_c2c,2d_batch_r2c,3d_c2r
```

Set `FLAGOS_GPU_VENDOR` and `AVAILABLE_GPUS` from the device check, and use a
unique absolute `RESULT_DIR` outside the checkout. Install the vendor SDK and
activate its environment in the build and test shell. Set `FLAGFFT_PYTHON` to
the active interpreter if it differs from `python3`. The build script accepts
additional CMake arguments after the vendor name. For example, SDKs with a
custom CMake executable can set `FLAGFFT_CMAKE`.

Accuracy uses the NumPy reference and existing case matrix. `--quick` in
OpTest and `--level core` in the benchmark suite select one shape per operator
with its supported precisions, directions and batches. For the full default
matrix, set `FLAGFFT_OPTEST_FULL=1` and run OpTest with `--stages stable` and
`--dump-output`. Use `--timeout` for the whole pytest subprocess per operator.
Set `FLAGFFT_CASE_TIMEOUT`, `FLAGFFT_BENCH_WARMUP` and `FLAGFFT_BENCH_ITERS` to
adjust native timeouts and timing rounds. The defaults are 200 seconds,
10 warmups and 100 iterations.

The detailed JSON records each supported case and the native reference verdict.
Only timings with a validated vendor reference contribute to the speedup.
Keep the per-operator directories with `summary.json` when archiving a run.
Use an independent checkout for each concurrent OpTest job.

### C++ Tests (ctest/)

Built with `-DFLAGFFT_BUILD_TESTS=ON`. Each test binary compares FlagFFT
output against the selected backend's reference FFT library using normwise
relative error metrics (`rel_l2`, `rel_linf`). On NPU, the reference-based
GTest binaries are skipped; `ctest/numpy_fft_capture` is used by the unified
runner. It runs FlagFFT for every selected FP32 case, compares against NumPy,
and invokes SiP for cases inside its support matrix.

#### Structure

| Test Pattern | Coverage |
|---|---|
| `test_plan` | Plan lifecycle, error codes, unsupported API contracts |
| `test_2d_correctness` | Rank-2 all-API correctness and complex/real roundtrips |
| `test_3d_correctness` | Rank-3 all-API correctness and complex/real roundtrips |
| `test_exec_c2c_{fwd,inv}_{ct,bs}_{s,b}` | C2C forward/inverse, Cooley-Tukey/Bluestein, single/multi-batch |
| `test_exec_z2z_{fwd,inv}_{ct,bs}_{s,b}` | Double-precision complex |
| `test_exec_r2c_{ct,bs}_{s,b}` | Float real → complex |
| `test_exec_d2z_{ct,bs}_{s,b}` | Double real → complex |
| `test_exec_c2r_{ct,bs}_{s,b}` | Complex → float real |
| `test_exec_z2d_{ct,bs}_{s,b}` | Double complex → double real |
| `test_exec_r2c_c2r_{ct,bs}_{s,b}` | Real roundtrip validation |
| `test_exec_d2z_z2d_{ct,bs}_{s,b}` | Double real roundtrip |

Suffix key: `s` = single-batch, `b` = multi-batch; `ct` = Cooley-Tukey, `bs`
= Bluestein/Rader.

The unified acceptance runner is the supported entry point for IX and NPU. It
keeps the three FP64 APIs in the report but filters them before native
execution. On NPU it also applies the SiP 1D/2D/3D support matrix per case:
FlagFFT accuracy continues to run, while an unavailable platform comparison or
benchmark is recorded as `Skipped`. Direct invocation of bundled FP64 C++ test
binaries is not an IX or NPU acceptance test and may call unsupported vendor
functionality. NPU `FLAGFFT_BUILD_TESTS` builds the capture executable and
links the installed SiP FFT library.

#### Running Individual Tests

```bash
# Run a specific test
./build/ctest/test_exec_c2c_fwd_ct_s

# With custom parameters
./build/ctest/test_exec_c2c_fwd_ct_s --nx 4096 --batch 64 --direction forward

# Run all ctest tests
cd build && ctest --output-on-failure
```

Test binaries accept the applicable subset of: `--nx`, `--ny`, `--nz`,
`--batch`, `--direction`, `--api`, `--scale`, `--json-file`.

### Python Tests

Tests for the `flagfft_codegen` Python package. Requires the package installed
(`pip install .`).

```bash
# Run all Python tests
pytest tests/python/ -v

# Run only codegen-marked tests
pytest tests/python/ -v -m codegen
```

Tests cover codelet structure, kernel source generation, JIT CSV parsing, and
Bluestein/reshape/R2C metadata. Tests that require Triton/TLE are
automatically skipped when dependencies are unavailable.

### Test Configuration

The test parameter space is defined in `conf/`:

- `conf/operators.yaml` — the fixed 30-operator acceptance list and dtype pairs
- `conf/test_matrix.yaml` — CT/four-step/prime and 2D/3D sizes, batch counts, and scales

---

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) for the full text.
