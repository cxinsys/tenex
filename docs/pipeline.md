# Composing pipelines

Use `|` to pass scores from an estimator to a selector. Add a transform
between them to change the scores before selection. A transform after a
selector receives the selected edges.

## Building a pipeline

Run this example on the CPU. Reuse the pipeline when you have another
matrix with the variables in rows and observations in columns.

```python
import numpy as np
import tenex as tnx

data = np.random.default_rng(42).normal(size=(3, 500)).astype("float32")
data[1, 1:] = data[0, :-1]
te = tnx.HistogramTE(tau=1)
selector = tnx.FDR(top_k=1, dpi_trim=False)
pipe = te | selector
res = pipe(data, variable_names=["A", "B", "C"], device="cpu")
print(res.grn.to_edge_list())
```

Expect the strongest edge to point from A to B. You can also construct
`pipe` with `tnx.Pipeline([te, selector])`. The examples below use `data`
as input. For real files, see [the mESC walkthrough](mesc.md).
Calls that specify `device="cuda"` require a CUDA build.

Structural incompatibilities (such as placing `CLR` after a selector, or placing
`SurrogateTest` / `TRACE` / `POINT` after score transforms) are rejected
immediately at pipeline construction time, before any GPU work runs.

## Pre-selection vs. post-selection transforms

- Placing `NetworkDeconvolution` **before** a selector deconvolves the full
  `(n, n)` score matrix prior to thresholding.
- Placing `NetworkDeconvolution` **after** a selector reweights only the
  selected directed edges on the GPU without copying data to the host.
  The original selected graph is preserved on `result.raw_grn`.

```python
weighted = (
    tnx.HistogramTE(tau=1)
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
    | tnx.NetworkDeconvolution(scale=0.99)
)(data, device="cuda")

weighted.grn       # deconvolved edge weights
weighted.raw_grn   # original effective-TE edge weights
```

## Automatic native fusion & `explain()`

Inspect how TENEX will execute a pipeline before running it.

```python
print(pipe.explain(device="cuda"))
# {'mode': 'staged_device', 'device': 'cuda:0', 'estimator': 'histogram', ...}
```

The returned dictionary identifies the device, estimator, transforms,
selector and which stages TENEX can run together. It takes no input matrix,
runs no kernels and reports no timings. Pass the same `device` to
`pipe(data, device=...)` to execute the pipeline. Input-dependent kernel
selection happens during that call.

| Mode | Triggered when | Memory behavior |
|---|---|---|
| `staged_trajectory` | Apple Silicon with `trajectory=...` | CPU lineage selection and stable sort, then histogram TE on the requested devices |
| `host_gaussian_surrogate` | Apple Silicon with `GaussianTE` and `SurrogateTest` | Native CPU shifts and statistics, optional Metal and Core ML products |
| `native_trajectory` | CUDA with `trajectory=...` | Single C++/CUDA call (`run_device`): cell selection, stable sort, column gather, binning, TE, testing, DPI on one GPU |
| `native_surrogate` | Single GPU + `HistogramTE` + `SurrogateTest(shuffle="auto"\|"mirror"\|"circular", p_method="auto"\|"pooled")` | Single C++/CUDA call (`native_pipeline`) with device-resident outputs |
| `native_gaussian_surrogate` | GPU(s) + `GaussianTE` + `SurrogateTest` | Native CUDA Gaussian surrogate kernels |
| `native_point` | Apple Silicon CPU or CUDA GPU(s) + `POINT` (standalone or after `HistogramTE`/`GaussianTE`) | Native C++ or CUDA POINT engine |
| `staged_device` | All other combinations (e.g. `NetworkDeconvolution`, `CLR`, `FDR`, `TRACE`, multi-GPU, CPU) | Stage-by-stage execution keeping `ScoreMatrix` and `GRN` tensors resident on device |

> **Note on `NetworkDeconvolution(spectral_norm=...)`**:
> `spectral_norm="auto"` consistently uses $O(n^2)$ Lanczos across both eager
> calls and `Pipeline` (bit-identical across GPUs and CPU, scaling to 25,000+
> genes). Pass `spectral_norm="svd"` explicitly when you want exact cuSOLVER SVD.

## Retaining scores and intermediates

Add the CLR transform to the pipeline above. Keep the outputs of each
stage so you can check the scores before and after normalization.

```python
normalized = te | tnx.CLR() | selector
res = normalized(data, device="cpu", keep_scores=True, return_intermediates=True)
te_tensor = res.intermediates["te"].to_torch()
clr_tensor = res.intermediates["clr"].to_torch()
print(list(res.intermediates))  # ['te', 'clr', 'fdr']
```

## Reusing one TE matrix across multiple methods

In eager mode, compute `ScoreMatrix` once and pass it to as many transforms and
selectors as needed. Analytic p-value selection uses host copies. `TRACE` reads the TE of every pair, so this example assumes that `data`
carries no source list (a `ScoreMatrix` computed with sources raises
`ValueError` in `TRACE`):

```python
scores = tnx.HistogramTE(tau=1)(data, device="cuda")

r_fdr   = tnx.FDR(alpha=0.01, dpi_trim=True)(scores)
r_clr   = (tnx.CLR() | tnx.FDR(alpha=0.01, dpi_trim=False))(scores)
r_nd    = (tnx.NetworkDeconvolution() | tnx.FDR(alpha=0.01, dpi_trim=False))(scores)
r_surr  = tnx.SurrogateTest(n_surrogates=100, alpha=0.01)(scores)
r_trace = tnx.TRACE(n_surrogates=100)(scores)
```

## End-to-end trajectory to GRN

The fused trajectory pipeline computes histogram TE. Use the default
`FDR(use_p_values=False)` or `SurrogateTest`. Requesting analytic p-values
through `FDR(use_p_values=True)` raises `ValueError`.

Pass a `PseudotimeResult` or a method specification to a compatible
`Pipeline` or to `tnx.trajectory_grn`. This example needs an AnnData object
with coordinates in `adata.obsm["X_pca"]` and labels in `adata.obs["leiden"]`,
including the starting cluster `"0"`.

```python
pt = tnx.pseudotime.run("slingshot", adata, basis="X_pca", cluster_key="leiden", start_cluster="0", device="cuda")
pipe = tnx.HistogramTE(tau=1) | tnx.FDR(alpha=0.01, dpi_trim=True) | tnx.NetworkDeconvolution()
res = pipe(adata, trajectory=pt, lineage="Lineage1", device="cuda")
```

## Disk-backed Gaussian scores and FDR

!!! note "Development feature"
    The storage arguments below require a
    [development build](installation.md#development-features).
    With a published wheel, omit them to run in memory.

By default, TENEX keeps scores and sorting buffers in memory (`storage="inmem"`).
Use memory-mapped files (`storage="mmap"`) when the pairwise score arrays or
the sorting workspace would exceed available host RAM. Choose a local SSD directory with enough
free space. TENEX refuses a `storage_dir` on a file system that keeps its
files in host memory (`tmpfs`, `ramfs` or a compressed RAM disk), before it
makes any file.

```python
import tenex as tnx

pipe = tnx.GaussianTE() | tnx.FDR(alpha=0.05, use_p_values=True)
result = pipe.run(
    data, device="cuda", storage="mmap",
    storage_dir="./tenex-scratch", max_host_memory="4GB",
)
edges = result.grn
```

`pipe(data, ...)` and `pipe.run(data, ...)` accept the same arguments.
You can also pass the three storage options when calling a `GaussianTE`
estimator or calling `FDR(use_p_values=True)` on an existing `ScoreMatrix`.
Only `storage="mmap"` accepts `storage_dir` and `max_host_memory`. Other estimators,
selectors, transforms and trajectory pipelines reject `storage="mmap"`.

- Gaussian TE runs on the requested device. Mapped score tensors live on
  the host. Native CPU code sorts p-values in runs, merges them for a
  single global Benjamini–Hochberg cutoff or top-k selection, and applies
  optional DPI trimming. Self-pairs, tie ordering and precision follow the
  in-memory rules. Disk I/O can increase runtime.
- Each sort forms runs in memory and merges them through buffers that the
  available host memory sizes. Every pass reads and writes the files in
  order and writes each buffer back to its file before the next one. On
  Linux the passes go through the file descriptors without read-ahead and
  drop the pages they are done with from the file cache. The DPI trim holds
  the selected network in host memory: 16 bytes for each selected edge, or
  8 bytes for each selected edge and 4 bytes for each tested pair when that
  is less.
- The working blocks take the host memory that is available when each step
  starts, less the file cache that the process maps (the code of the
  libraries in use). `max_host_memory` limits them further and accepts positive
  integer bytes or binary sizes such as `"4GB"` or `"4GiB"`. Each write into
  a mapped file is flushed before the next, so its pages are clean file cache
  again. The OS manages the file cache. The kernels that the estimator may
  still load after the check of a pipeline are checked against the available
  host memory, outside `max_host_memory`, as the initialization of the
  runtime is. Process memory also
  includes inputs, the Python and CUDA runtimes, allocator overhead and
  cached pages. Initialization and the smallest calculation blocks still
  need RAM. CUDA runs also need device memory for the final network and,
  with DPI, the network before trimming.
- `storage_dir` defaults to the system temporary directory, or to the
  `storage` folder of the TENEX cache folder (`$XDG_CACHE_HOME/tenex` or
  `~/.cache/tenex`) when the temporary directory is held in memory. TENEX
  creates the directory if needed and checks free space before scoring.
  With `s` sources, `n` variables and default output types, the score files
  occupy `20 × s × n` bytes. The selection needs up to another 44 bytes for
  each tested pair (64 with the DPI trim) for its sorts and networks. With
  `top_k`, it needs 40 bytes for each tested pair and 20 bytes for each of
  the `top_k` edges, or 64 bytes for each of those edges with the DPI trim
  when that is more. The pipeline checks the worst case before it knows the
  selected edge count. Dtype conversion and reordering may require temporary
  files.
- Private temporary files are released with the last array or tensor that
  references them. Keeping scores, intermediates or tensor views extends
  their lifetime. With a source subset the selector reads compact rows.
  Accessing a full score property later creates an additional mapped
  `n × n` array. Export a network explicitly for permanent storage.
