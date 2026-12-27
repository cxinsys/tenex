# Supported Kernels

The histogram estimator counts joint states of the source, the current
target, and the future target. A kernel is the routine that performs this
computation. Start with automatic selection. Inspect `scores.kernel` and
`scores.bin_max_alg` after [computing scores](compute.md#the-basic-workflow).

The largest bin count after dense remapping, before any limit or coarsening,
is `bin_max_alg`. TENEX uses this count and the device's shared memory to
select a kernel. The default native backend handles binary inputs with
Full-SMEM on CUDA.

| Kernel | When it runs | How it counts |
| --- | --- | --- |
| **Full-SMEM** | CUDA, `bin_max_alg^3 <= 65,536` and the histogram fits in shared memory | Keeps a complete 3-D histogram on chip for each pair. |
| **Adaptive-SMEM** | CUDA, a uniform histogram would exceed the limit | Sizes each histogram for the pair. The default can [merge bins](#bin-coarsening). With coarsening off, oversized pairs use global memory. |
| **CPU-Kernel** | CPU, up to 1,024 bins per gene | Counts pairs in parallel in C++ and accumulates occupied bins in a fixed order. |
| **GEMM-B2** | CUDA with `backend="torch"`, binary data, one bin per observation and no source filter | Three matrix products count binary states. A compiled CUDA kernel converts the counts to scores. |
| **MTL-HTE-B2**, **MTL-HTE** | `device="metal"` with two bins or up to 64 bins, respectively | Counts transitions on the GPU and returns float32 scores on the CPU. |
| **MTL-HTE-EX** | `device="metal"` with 65–1,024 bins or an explicit request | Counts joint states on the GPU and uses the CPU reduction order. |
| **MTL-HTE-MPS** | Explicit `device="mps"` on Apple silicon | One threadgroup per ordered pair with integer counts and a fixed-point reduction. |
| **Scatter-Add** | Explicit `kernel="Scatter-Add"` with `backend="torch"` | Provides a PyTorch reference on a CPU or GPU. |

## Apple Metal

The `MTL-` prefix identifies a Metal implementation. TENEX uses `HTE`
for histogram TE, `GTE` for Gaussian TE and a lowercase `m` for
multivariate estimators. Choose the device with `device="metal"` and
use these names to select a histogram kernel or inspect `scores.kernel`.

| Kernel | How to run it |
| --- | --- |
| `MTL-HTE` | General histogram kernel on Metal, up to 64 bins |
| `MTL-HTE-B2` | Two-bin specialization on Metal |
| `MTL-HTE-EX` | Exact histogram scoring on Metal, up to 1,024 bins |
| `MTL-HTE-MPS` | Histogram scoring with GPU-resident results via `device="mps"` |
| `MTL-GTE` | `GaussianTE` with `device="metal"` |
| `MTL-mHTE` | `MultivariateHistogramTE(conditioning="summaries")` with `device="metal"`. Target-only conditioning reports `MTL-HTE`. |
| `MTL-mGTE` | `MultivariateGaussianTE` with a [device group](apple-devices.md) containing Metal |

Gaussian device groups append their members to the kernel name, for
example `MTL-mGTE-cpu+metal`. Gaussian and multivariate estimators select
their implementations through the device argument. Only the pairwise
histogram kernels above accept an explicit `kernel=` selection.

```python
import numpy as np
import tenex as tx

x = np.random.default_rng(17).normal(size=(32, 512))
est = tx.HistogramTE(backend="torch", kernel="MTL-HTE", bin_max_fix=8)
scores = est(x, device="metal")
print(scores.kernel)  # MTL-HTE
```

The [MPS path](compute.md#apple-gpu-scoring) groups source and target
genes by occupied bin count. Each group of GPU threads builds a joint
histogram for one ordered pair. Tables of up to 4,096 entries use threadgroup
memory. Larger tables use batches in device memory. Both use the same bins
and reduction. Self-edges and pairs involving a constant gene score zero.

The native path computes each target's marginal counts once and reuses
them for all sources. When every gene has at most two states, it packs
32 observations per word and counts intersections with bitwise operations
and population counts. This avoids atomic histogram updates. For multiple
series, only lag pairs within each series enter the packed words.

For future target state $A$, past target state $B$, and past source state
$C$, define $F(X) = \sum_x n_x \log_2(n_x)/N$ over occupied states. $N$ is
the number of valid lagged observations. The shader computes
$F(ABC) - F(AB) - F(BC) + F(B)$. A host lookup table stores each term in
units of $2^{-57}$ bits. The reduction uses signed 64-bit integers and the
output uses float32. Different summation methods can affect low-order bits.

## Discretization and remapping

Continuous expression is discretized with one of the FastTENET/MATE methods:
FSBW, FSBW-L, FSBW-R, FSBW-B, FSBW-I, FSBW-T, FSBN, FSBQ, k-means, or log.
TENEX then renumbers the states that each gene actually uses to consecutive
integers `0, 1, 2, ...`; this injective relabeling leaves TE unchanged. The
largest count across all genes is `bin_max_alg`. It drives kernel selection in
every mode, so a bin limit or coarsening does not change the kernel.

The original FastTENET/MATE implementation on the matrix returned by its
cell-alignment step is the semantic reference. That matrix is F-contiguous, so
NumPy reduces each gene's strided row sequentially in float32. The TENEX NumPy
path canonicalizes to this layout and the CUDA port reproduces the same
reduction, boundary, and tie rules. Thus backend choice and caller input layout
change where discretization runs, not the resulting partition. The native
pipeline, the default backend, implements all ten methods in C++/CUDA, and the
CUDA binning backend of `backend="torch"` accelerates FSBW-L.

## Bin coarsening

A few highly variable genes can produce histograms too large for shared memory.
On CUDA, when `bin_max_alg` exceeds the largest count the device shared memory can hold
(`bin_max_dev`, derived from the opt-in shared-memory capacity), TENEX coarsens those
genes once, before computation, by uniformly merging adjacent bins so that every
pair fits on chip. Merging occupied bins can change TE scores and selected edges.
To preserve the original partition, use `coarsening=False` without a fixed cap.

Set `bin_max_fix=N` to apply an explicit maximum before TE computation.
Genes with more than `N` bins are coarsened to at most `N` bins, and TENEX
disables the additional device-dependent coarsening step. This setting is
useful when every device must use an identical maximum bin count.

Set `coarsening=False` together with `bin_max_fix=N` to apply the maximum
during FSBW-L binning instead. A gene whose FastTENET bins occupy more than `N`
values is then binned again with the wider bin width `(max - min) / (N - 1)`,
and no bins are merged afterwards. Genes with at most `N` occupied bins keep
their FastTENET bins.

## How the kernel is selected

During automatic selection, `tenex.kernels.select_kernel()` walks the kernels in
priority order and picks the first one whose `supports()` predicate holds for the
current data and device. Because those predicates depend on `bin_max_alg`, whether the
data is binary, whether a source filter is active, GPU availability, and the
device shared-memory capacity, the same dataset can select a different kernel on
different hardware. Kernels whose `supports_components(K)` is false for the
number of bins of each sample `K` are skipped (`tenex.kernels.component_exclusions`):
GEMM-B2 takes `K = 1` only, so the three-grid bins of `FSBW-B` and `FSBW-T`
go to a histogram kernel. A histogram that fits in shared memory on one GPU, for
example, may exceed it on another and fall through from Full-SMEM to
Adaptive-SMEM.

On CPU and CUDA, request a specific kernel by name on the `"torch"` backend of
`HistogramTE` (`backend="torch"`; with `backend="auto"` or `"native"` a kernel
raises `ValueError`). The default coarsening applies to the bins of a requested
kernel as to an automatic choice (`coarsening=None` merges them to the
shared-memory limit of the device), so `coarsening=False` keeps every bin. The
request is checked against the same `supports()` predicate,
so a kernel that does not fit the data or device (or the number of bins of each
sample) raises `ValueError` instead of running. This path is intended for benchmarking and debugging, not normal use:

```python
te = tnx.HistogramTE(backend="torch", kernel="Full-SMEM")
scores = te(data, device="cuda")
```

Use `[k.name for k in tenex.kernels.registered_kernels()]` to list available histogram kernels. Names are case-insensitive, and `_` or a space is read as `-`.
