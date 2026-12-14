# matmul-kernel

Study repo for FP32 SGEMM kernels on an NVIDIA GTX 1650 SUPER (`sm_75`,
4 GB, CUDA 12.0). The harness owns allocation, random initialization, the
cuBLAS reference, verification, timing, and CSV output. A kernel is just a
launch wrapper plus a registry entry.

## Build

Requirements: CMake >= 3.24, a CUDA toolkit, and Ninja (default generator).

```bash
make                        # configure + build into build/
make rebuild                # clean + build
make GENERATOR="Unix Makefiles"   # if Ninja is unavailable
```

`CMakeLists.txt` pins `CMAKE_CUDA_ARCHITECTURES 75`. Change it if you move to a
different GPU. The build passes `-lineinfo` and `--ptxas-options=-v`, so
register/shared-memory usage and source line info are available.

## Quick start

```bash
make list                   # kernels in the registry
make run                    # cuBLAS + naive at 1024, 50 reps
make run KERNEL=naive SIZE=2048 REPS=20
make test                   # full correctness suite, all kernels
make csv                    # 128,256,512,1024 -> results/bench.csv + results/summary.csv
make csv CSV=results/f2.csv
```

## CLI

Run the binary directly for full control:

```bash
./build/matmul --help
./build/matmul --list-kernels
```

| Flag | Meaning |
|---|---|
| `--kernel <name\|all>` | `cublas`, `naive`, or `all` (default: `all`) |
| `--size <n>` | one square problem (default: `1024`) |
| `--sizes <n,n,...>` | several square problems |
| `--shape <M,N,K>` | one rectangular problem |
| `--reps <n>` | timed launches (default: `50`) |
| `--warmup <n>` | warmup launches (default: `5`) |
| `--seed <n>` | RNG seed (default: `0`) |
| `--alpha <f>` | scale on `A*B` (default: `1.0`) |
| `--beta <f>` | scale on the initial `C` (default: `0.0`) |
| `--verify-only` | reference + comparison, no timing |
| `--test-suite` | verify every kernel on the built-in shape set |
| `--csv <path>` | write benchmark rows (truncates the file) |
| `--summary <path>` | per-kernel GFLOPs table for the largest shape |
| `--no-verify` | skip the reference (timing only) |
| `--help` | usage |

`--size`, `--sizes`, and `--shape` are mutually exclusive. Exit codes: `0`
pass, `2` verification failure, `1` usage error.

### Examples

```bash
# one shape
./build/matmul --kernel all --size 1024 --reps 50

# size sweep into a CSV plus summary (both rewritten)
./build/matmul --kernel all --sizes 128,256,512,1024 --csv results/f2.csv

# only the compact table
./build/matmul --kernel all --size 1024 --summary results/summary.csv

# non-square, catches swapped M/N
./build/matmul --kernel naive --shape 128,256,64 --reps 20

# full formula: C = alpha*A*B + beta*C, no timing
./build/matmul --kernel all --size 512 --verify-only --alpha 0.5 --beta 0.5

# every shape in the suite, all kernels
./build/matmul --kernel all --test-suite

# timing only, no reference
./build/matmul --kernel naive --size 1024 --no-verify
```

`--test-suite` uses `alpha=beta=0.5` on each shape in
`src/main.cu:kTestShapes` (1, 2, 3, 7, 16, 31–33, 63–65, 127–129, 255–257,
511–512, 1000, plus `(17,19,23)`, `(128,256,64)`, `(1000,999,1001)`), then runs
one `beta=0` pass at `(1000,999,1001)`. `--verify-only` defaults to `beta=0.5`
unless you pass `--beta`.

## Make targets

| Target | Action |
|---|---|
| `make` | configure + build |
| `make run` | run `KERNEL` at `SIZE` with `REPS` |
| `make sizes` | run `SIZES` (default `128,256,512,1024`) |
| `make shape` | run `SHAPE` (default `128,256,64`) |
| `make verify` | `--verify-only` with `alpha=beta=0.5` |
| `make test` | full `--test-suite` |
| `make csv` | benchmark `SIZES` into `CSV` and `SUMMARY` |
| `make list` | show the registry |
| `make clean` / `make rebuild` | remove `build/` / rebuild |

Overridable variables: `KERNEL`, `SIZE`, `REPS`, `SIZES`, `SHAPE`, `CSV`,
`SUMMARY`, `ALPHA`, `BETA`, `BUILD_TYPE`, `GENERATOR`, `JOBS`.

## Results and CSV

Console lines look like:

```text
kernel=naive      M=1024 N=1024 K=1024 alpha=1.000 beta=0.000 PASS max_abs=... min_ms=61.96 ... gflops=34.66
```

- `max_abs` / `max_rel` are against the cuBLAS reference with
  `atol=1e-2`, `rtol=1e-3`.
- With verification on, the `cublas` row compares cuBLAS to itself, so it
  always shows `0` and PASS.
- `min_ms = median_ms = mean_ms` today: there is one timing batch. Real
  statistics land in F4.
- `--no-verify` prints `SKIP (no reference)` and writes `passed=unknown`.

CSV columns:

```text
schema_version,kernel,config,M,N,K,alpha,beta,warmup,reps,
min_ms,median_ms,mean_ms,std_ms,metric,value,max_abs_err,max_rel_err,passed
```

Each run truncates the file and rewrites the header, so `bench.csv` always
holds exactly the current invocation. `results/` is gitignored.

### `summary.csv`

`--csv` also writes a compact table beside it (`summary.csv` in the CSV's
directory) unless you pass `--summary <path>` to choose the name. It has one
row per kernel, measured on the **largest shape in the invocation**, with
cuBLAS last as the denominator:

```text
schema_version,index,kernel,config,gflops,relative_to_cublas_pct,passed
1,1,naive,block=32x32,34.7,1.5,true
1,2,coalesced,block=32x32,486.1,20.6,true
1,0,cublas,cuBLAS SGEMM,2364.2,100.0,true
```

- `index` is the registry position, so the `0: cuBLAS` / `1: naive` numbering
  matches the kernel ladder in `next.md`.
- `relative_to_cublas_pct = 100 * gflops / gflops_cublas` at that shape.
- The shape is not in the file: every row is the same shape, and the tool
  prints it on the summary line (`summary: results/summary.csv (1024x1024x1024)`).
- If cuBLAS is not in the selection the percentage is blank and a note is
  printed. `--no-verify` writes `passed=unknown`.
- Both files are rewritten, not appended; `--summary` is ignored for
  `--verify-only` and `--test-suite`.

To build a table at one size, run a single size:

```bash
./build/matmul --sizes 4096 --reps 20 --csv results/bench.csv
```

Measurement caveats:

- Clock noise is real on this card; early naive runs varied 57–69 ms at 1024².
  Compare kernels in the same session, and wait for F4 before trusting <5%.
- Timed launches reuse the same `C`. With `beta != 0` every rep compounds
  (`C <- alpha*A*B + beta*C`). Keep `beta=0` for timing.

## Adding a kernel

1. Create `src/kernels/02_coalesced.cu` with a launch wrapper:

   ```cpp
   #include "common.cuh"
   #include "kernel.cuh"

   __global__ void sgemm_coalesced(...) { ... }

   void launch_coalesced(const GemmProblem& p, cudaStream_t stream) {
     // choose grid/block, then launch
   }
   ```

2. Add the file to `add_executable(matmul ...)` in `CMakeLists.txt`.
3. Forward-declare it and add one entry to `kKernels` in `src/main.cu`:

   ```cpp
   {"coalesced", "block=32x8", launch_coalesced, Metric::Gflops},
   ```

4. `make test && make sizes`.

The kernel gets `A` (`M x K`), `B` (`K x N`), `C` (`M x N`), all row-major,
plus `alpha` and `beta`. Entry 0 is the cuBLAS reference, not a custom kernel.

## Inspecting the compiled kernel

Because the build uses `-lineinfo`, SASS maps back to source lines.

```bash
# registers, stack, shared memory, local memory per kernel
cuobjdump -res-usage build/matmul
cuobjdump -res-usage build/matmul | grep -A2 sgemm_naive

# disassemble to SASS (instructions the GPU actually runs)
cuobjdump -sass build/matmul | less
cuobjdump -sass build/matmul | sed -n '/sgemm_naive/,/^$/p'

# PTX (the virtual ISA before ptxas)
cuobjdump -ptx build/matmul | less

# compile one kernel to a cubin, then disassemble it separately
nvcc -arch=sm_75 -cubin -lineinfo src/kernels/01_naive.cu \
    -Iinclude -Isrc -o /tmp/naive.cubin
cuobjdump -sass /tmp/naive.cubin
nvdisasm /tmp/naive.cubin | less    # raw dump, includes debug sections

# compiler-level register/shared-memory report (also printed during `make`)
nvcc -arch=sm_75 -Xptxas -v -c src/kernels/01_naive.cu \
    -Iinclude -Isrc -o /tmp/naive.o
```

What to look for in SASS: `FFMA` count (the real work), global `LDG`/`STG`
widths, shared `LDS`/`STS` and bank-conflict patterns, and branches in the
inner loop.

## Debugging with Compute Sanitizer

Use small sizes; these tools are slow.

```bash
compute-sanitizer --tool memcheck   ./build/matmul --kernel naive --size 127
compute-sanitizer --tool racecheck  ./build/matmul --kernel naive --size 64
compute-sanitizer --tool synccheck  ./build/matmul --kernel naive --size 127
compute-sanitizer --tool initcheck  ./build/matmul --kernel naive --size 127
```

`memcheck` catches out-of-bounds and misaligned accesses — useful the moment
you add tiled kernels with edge cases. `racecheck`/`synccheck` matter once you
use shared memory.

This machine has a CUDA 12.0 toolkit with a much newer driver (595.99.02). If
you see `Unable to find injection library libsanitizer-collection.so`, point
the tool at the packaged libraries:

```bash
compute-sanitizer --injection-path /usr/lib/nvidia-cuda-toolkit/compute-sanitizer \
    --tool memcheck ./build/matmul --kernel naive --size 33
```

At the time of setup that loads the library but still reports `Target
application terminated before first instrumented API call` — the toolkit's
sanitizer is older than the driver. A newer toolkit whose sanitizer matches the
driver should fix it; until then, `cuobjdump` and `ncu` cover most of what you
need.

## Stepping through a kernel with cuda-gdb

```bash
cuda-gdb --args ./build/matmul --kernel naive --size 64
```

```text
(cuda-gdb) break sgemm_naive
(cuda-gdb) run
(cuda-gdb) info cuda kernels
(cuda-gdb) cuda thread
(cuda-gdb) print row
(cuda-gdb) print col
```

`cuda-gdb` may warn `CUDA ELF Image contains unknown ABI version: 8`; answer
`y` to continue. That is the same toolkit/driver mismatch seen above, so treat
debugger behavior as best-effort until the toolkit is upgraded.

## Profiling

`ncu` currently fails on this machine with `ERR_NVGPUCTRPERM`. Quick check:

```bash
sudo ncu --set default --launch-count 1 ./build/matmul --kernel naive --size 1024
```

If that works, make it permanent (then reboot):

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | \
  sudo tee /etc/modprobe.d/nvidia-profiler.conf
sudo update-initramfs -u
```

Useful invocations:

```bash
# limited set, first matching launch
ncu --set default --kernel-name regex:sgemm_naive --launch-count 1 \
    ./build/matmul --kernel naive --size 1024

# memory/occupancy investigation
ncu --set detailed --kernel-name regex:sgemm_naive --launch-count 1 \
    ./build/matmul --kernel naive --size 1024

# timeline, not microarchitecture
nsys profile --stats=true -o /tmp/naive \
    ./build/matmul --kernel naive --size 1024
```

Sections to read in `ncu`: SpeedOfLight (compute vs memory roof),
LaunchStats, Occupancy, MemoryWorkloadAnalysis, ComputeWorkloadAnalysis,
WarpStateStats, SourceCounters. `ncu` timings are not benchmark timings — it
serializes and replays kernels.

For clocks and temperature while benchmarking:

```bash
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw \
           --format=csv -l 1
```

## Roadmap

`next.md` has the full F2–F7 framework plan and the kernel ladder (coalesced,
shared-memory tiling, 1D/2D register tiling, vectorization, bank conflicts,
warp tiling, double buffering). F1 and F2 are done.
