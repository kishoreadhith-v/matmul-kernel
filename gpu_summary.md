# GPU summary

Measured on this machine with `cudaGetDeviceProperties` and `cudaMemGetInfo`.

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1650 SUPER |
| Compute capability | `sm_75` (Turing TU116) |
| Driver | 620.73.04 (CUDA UMD 13.5) |
| Toolkit used to query | CUDA 12.0.140 |
| Measured on | 2026-12-13 |

Turing notes: no TF32, no BF16 tensor cores, no `cp.async`. FP32 SGEMM is a
SIMT FMA problem, and double buffering uses ordinary loads plus
`__syncthreads`.

## Limits

```text
SMs: 20    warp: 32
max threads/block: 1024    max threads/SM: 1024    max blocks/SM: 16

GLOBAL
  total VRAM                   3,907,387,392 B  (3.64 GiB)
  free at measurement          3,771,334,656 B  (3.60 GiB)
  used at measurement            136,052,736 B  (129.8 MiB)
  bus / peak bandwidth         128-bit, 192.0 GB/s

SHARED
  per block (default)             49,152 B  (48 KiB)
  per block (opt-in max)          65,536 B  (64 KiB)
  per SM                          65,536 B  (64 KiB)

REGISTERS
  per block                       65,536
  per SM                          65,536

OTHER
  constant memory                 65,536 B  (64 KiB)
  L2 cache                     1,048,576 B  (1 MiB)
  persisting L2 (max)                  0 B  (not supported)
  texture alignment                  512 B
```

`nvidia-smi` reports 4096 MiB total, while CUDA reports 3.64 GiB. The
difference is memory reserved by the driver/firmware. Use `cudaMemGetInfo` when
you need to know what is actually allocatable; use `totalGlobalMem` for the
device limit.

Peak bandwidth formula: `memoryClockRate * 2 * (memoryBusWidth / 8)`.
Here: `6.0 GHz * 2 * 16 B = 192 GB/s`.

## How to query

### Global memory

```bash
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
nvidia-smi -q -d MEMORY
```

```cpp
size_t free_b = 0, total_b = 0;
cudaMemGetInfo(&free_b, &total_b);
```

### Device limits

```cpp
int dev = 0;
cudaDeviceProp p{};
cudaGetDeviceProperties(&p, dev);

p.totalGlobalMem;               // global memory (bytes)
p.sharedMemPerBlock;            // shared per block, default (48 KiB)
p.sharedMemPerBlockOptin;       // shared per block, opt-in max (64 KiB)
p.sharedMemPerMultiprocessor;   // shared per SM (64 KiB)
p.regsPerBlock;                 // registers per block
p.regsPerMultiprocessor;        // registers per SM
p.totalConstMem;                // constant memory (64 KiB)
p.l2CacheSize;                  // L2 (1 MiB)
p.multiProcessorCount;          // 20
p.maxThreadsPerBlock;           // 1024
p.maxThreadsPerMultiProcessor;  // 1024
p.maxBlocksPerMultiProcessor;   // 16
p.warpSize;                     // 32
```

Individual attributes:

```cpp
int v = 0;
cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
```

### Reproducible program

```cpp
#include <cuda_runtime.h>
#include <cstdio>

int main() {
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, 0);

  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);

  std::printf("%s sm_%d%d, %d SMs\n", p.name, p.major, p.minor,
              p.multiProcessorCount);
  std::printf("global: %zu total, %zu free\n", total_b, free_b);
  std::printf("shared: %zu/block, %zu opt-in/block, %zu/SM\n",
              p.sharedMemPerBlock, p.sharedMemPerBlockOptin,
              p.sharedMemPerMultiprocessor);
  std::printf("regs: %d/block, %d/SM\n", p.regsPerBlock,
              p.regsPerMultiprocessor);
  std::printf("constant: %zu, L2: %d\n", p.totalConstMem, p.l2CacheSize);
}
```

```bash
nvcc -arch=sm_75 -O2 -o device_info device_info.cu
./device_info
```

### Per-kernel usage

Device limits say what is available. `cuobjdump` says what a specific kernel
uses:

```bash
cuobjdump -res-usage build/matmul | grep -A2 sgemm_naive
```

```text
Function _Z11sgemm_naiveiiifPKfS0_fPf:
  REG:49 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:400 ...
```

| Field | Meaning |
|---|---|
| `REG` | registers per thread |
| `SHARED` | static shared memory bytes |
| `LOCAL` | local memory bytes (register spills) |
| `STACK` | per-thread stack bytes |
| `CONSTANT[0]` | constant bank 0 usage |

The build also prints `Used N registers` from ptxas because of `-Xptxas -v`.

### Occupancy

```cpp
int blocks = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &blocks, kernel, block_threads, dynamic_smem_bytes);
```

This accounts for the actual register and shared-memory usage of the compiled
kernel.

## What this means for the kernel ladder

- **Shared memory budget.** `BM*BK + BK*BN` floats must fit in 48 KiB by
  default (12,288 floats). Above that, opt in once in the launch wrapper:

  ```cpp
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       smem_bytes);
  ```

  The opt-in max is 64 KiB per block, which is the entire SM's shared memory,
  so a 64 KiB block means occupancy of only 1 block/SM.

- **Tile sizes.** A 64×64 float tile is 16 KiB. A double-buffered `BK=16`
  pipeline is `2*(64*16 + 16*64)*4 = 16 KiB`. A 128×128 tile is 64 KiB, which
  fits single-buffered but immediately limits occupancy.

- **Registers.** 65,536 registers per SM. At 1024 threads/SM that is 64
  registers/thread. A 2D register tile (for example 8×8 per thread) uses more,
  so 512 threads/block (2 blocks/SM) or 256 threads/block (4 blocks/SM) is
  often the right trade. The hardware limit is 255 registers per thread.

- **Local memory.** There is no fixed local pool. Register spills go to global
  memory; watch `LOCAL:` in `cuobjdump` and `spill stores/loads` from ptxas.

- **Constant memory.** 64 KiB, best for values every thread reads identically
  (tile sizes, strides, alpha/beta).

- **L2.** 1 MiB. `persistingL2CacheMaxSize = 0` means no L2 persistence API on
  this card. Do not design around L2 residency.

- **VRAM budget for benchmarks.** The harness allocates `dA`, `dB`, `dC`, and
  `dRef`. At 4096² that is `4 × 64 MiB = 256 MiB`; at 8192² it is `4 × 256 MiB
  = 1 GiB`, which fits but is tight with the desktop using ~130 MiB.
