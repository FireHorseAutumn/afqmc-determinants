# afqmc-determinants

Auxiliary-field quantum Monte Carlo represents a trial wavefunction as a sum of Slater determinants. Propagating many walkers can require millions of small overlap determinants, each formed from a different selection of rows in a shared orbital pool.

This repository implements that narrow linear-algebra workload. It gathers the required submatrices, computes each determinant's logarithmic magnitude and sign with LU factorization, and reduces the signed walker weights without allowing very small determinants to underflow to zero prematurely.

It is a batched determinant kernel with an AFQMC-shaped workload, not a complete AFQMC simulation. There is no walker propagation, population control, constraint, or physical-observable result here.

## Implemented paths

- A host reference using Eigen, with independent 100-digit `mpmath` checks.
- CUDA warp-per-determinant factorization for `N<=32`.
- CUDA block-per-determinant paths using shared-memory panels through `N=112` and global memory above that size.
- A signed log-sum-exp reduction over determinants for each walker.
- The vendor comparison path: standalone gather, `cublasDgetrfBatched`, and sign/log extraction.

The shared-panel limit is set by the RTX 5060 Laptop's approximately 98 KB dynamic shared-memory ceiling. The original `N<=128` design assumption came from larger A100/H100-class devices.

## The performance result is negative

The fused custom kernel lost to the vendor path at every measured point. Across `N=16..128` and batches from `1.6e3` to `8.2e5`, the vendor path took **0.26x to 0.48x as long** as the custom path. The worst case was 3.8x behind at `N=128`.

The diagnosis is block synchronization at every LU column step. Closing that gap would require a blocked batched LU, which is the algorithm class already used by the vendor implementation. The useful production choice is therefore the vendor factorization path; the fused kernel remains as a checked reference.

These are FP64 CUDA-event medians of 11 repetitions on an RTX 5060 Laptop, with `K=5N` and `D=100N`. Raw timings are in [`data/afqmc_det_bench.json`](data/afqmc_det_bench.json). `N=256` was not measured: at one walker, the vendor panel buffers alone would require 27 GB on an 8 GB GPU.

## Numerical behavior

The 100-digit reference suite passes 210 determinant checks for condition numbers from `1e0` to `1e12`, exact singularities, and determinants with logarithmic magnitudes down to `-1000`. Observed maximum error constant is `C=32` against the prewritten `C<=100` bound, with zero sign mismatches and zero NaN/Inf outputs. The same harness passes on both CUDA kernel selections.

A separate regression test covers batch tails that are not multiples of four. The original extraction kernel read and wrote out of bounds there; the guarded version is now tested with sentinel-padded outputs. CTest has five test targets.

## Build and test

Requires CMake, a CUDA toolchain, Eigen3, Python 3, and `mpmath`.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/bench_det
```

[DESIGN.md](DESIGN.md) contains the overlap algebra, reuse analysis, stability bounds, complete performance verdict, and batch-tail fix record. Core interfaces are in `include/msd/overlap.hpp` and `include/msd/overlap_gpu.cuh`.
