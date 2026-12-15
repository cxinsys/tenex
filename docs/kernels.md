# Supported Kernels

Counting the 3-D joint histogram is the bottleneck of TE computation, so TENEX
provides several kernels and `tenex.kernels.select_kernel()` picks one from `bin_max_alg`
(the largest bin count of any gene after dense remapping, before any limit or
coarsening) and the available GPU shared memory.

| Kernel | Selected when | How it optimizes |
|--------|---------------|------------------|
| **GEMM-B2** | `backend="torch"` only (the default native backend counts binary data with Full-SMEM), all genes are binary after remapping (`bin_max_alg = 2`), one bin for each sample (`K = 1`, not `FSBW-B` or `FSBW-T`), CUDA available, no TF-gene filter | Recasts the counting for all `n(n-1)` pairs as three matrix multiplications, run on Tensor Cores through cuBLAS, followed by one fused Triton kernel (PyTorch operations when Triton is not installed, with a `RuntimeWarning` once per process). No per-pair histogram is built. |
| **Full-SMEM** | the full 3-D joint histogram fits on chip (`bin_max_alg^3 <= 65,536` and within the shared-memory capacity) | Holds the entire joint-count histogram in shared memory, one gene pair per CUDA block, using on-chip atomics that are roughly 80x faster than global-memory atomics. |
| **Adaptive-SMEM** | `bin_max_alg` is too large for a uniform shared-memory histogram (CUDA available) | Sizes the shared-memory histogram per pair (`b_i * b_i * b_j`) instead of the global maximum, and coarsens bins for the few high-cardinality genes whose histogram would still overflow the on-chip capacity. |
| **CPU-Kernel** | CPU selected, at most 1,024 bins for each gene | Counts histograms in C++ over the samples off the dominant value of the source or off the dominant row of the target (whichever list is shorter; the other cells follow from integer totals), parallelizes independent pairs, and accumulates in a fixed bin order with a correctly rounded log2, evaluated over the occupied cells of several pairs at once, eight values at a time with AVX-512 or four with AVX2, as the CPU has them (the same bits on every CPU). |
| **Scatter-Add** | requested by name only (`kernel="Scatter-Add"`), on the CPU or a GPU | Retained PyTorch reference implementation. Automatic selection never picks it, and a failed AOT load never retries through it. |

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
When `bin_max_alg` exceeds the largest count the device shared memory can hold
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

You do not choose a kernel directly. `tenex.kernels.select_kernel()` walks the kernels in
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

A specific kernel can be requested by name on the `"torch"` backend of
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

Available names are reported by `tenex.kernels.registered_kernels()` (`GEMM-B2`,
`Full-SMEM`, `Adaptive-SMEM`, `CPU-Kernel`, `Scatter-Add`). Names are case-insensitive, and `_` or a space is read as `-`.
