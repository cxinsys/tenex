# Composing Pipelines

`tenex.Pipeline` unifies end-to-end execution across estimators, score
transforms, link selectors, and post-selection edge transforms in a single
immutable object.

Every pipeline follows one grammar:

```
[Estimator?, *ScoreTransforms, Selector?, *EdgeTransforms]
```

## Building a pipeline

Pass a list of components to `Pipeline(...)` or chain them with the pipe
operator (`|`):

```python
import tenex as tnx

te = tnx.HistogramTE(tau=1, binning="FSBW-L")
nd = tnx.NetworkDeconvolution(scale=0.99)
clr = tnx.CLR()
fdr = tnx.FDR(alpha=0.01, dpi_trim=False)

pipe = te | nd | clr | fdr
# Equivalent to: tnx.Pipeline([te, nd, clr, fdr])

res = pipe(data, device="cuda")
```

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

Inspect how TENEX will execute a pipeline before running it:

```python
pipe.explain(device="cuda")
# {'mode': 'staged_device', 'device': 'cuda:0', 'estimator': 'histogram', ...}
```

Execution modes chosen deterministically before execution:

| Mode | Triggered when | Memory behavior |
|---|---|---|
| `native_trajectory` | `trajectory=...` is passed | Single C++/CUDA call (`run_device`): cell selection, stable sort, column gather, binning, TE, testing, DPI on one GPU |
| `native_surrogate` | Single GPU + `HistogramTE` + `SurrogateTest(shuffle="auto"\|"mirror"\|"circular", p_method="auto"\|"pooled")` | Single C++/CUDA call (`native_pipeline`) with device-resident outputs |
| `native_gaussian_surrogate` | GPU(s) + `GaussianTE` + `SurrogateTest` | Native CUDA Gaussian surrogate kernels |
| `native_point` | GPU(s) + `POINT` (standalone or after `HistogramTE`/`GaussianTE`) | Native CUDA POINT engine |
| `staged_device` | All other combinations (e.g. `NetworkDeconvolution`, `CLR`, `FDR`, `TRACE`, multi-GPU, CPU) | Stage-by-stage execution keeping `ScoreMatrix` and `GRN` tensors resident on device |

> **Note on `NetworkDeconvolution(spectral_norm=...)`**:
> `spectral_norm="auto"` consistently uses $O(n^2)$ Lanczos across both eager
> calls and `Pipeline` (bit-identical across GPUs and CPU, scaling to 25,000+
> genes). Pass `spectral_norm="svd"` explicitly when you want exact cuSOLVER SVD.

## Retaining scores and intermediates

Pass `keep_scores=True`, `keep_statistics=True`, or `return_intermediates=True`
to inspect intermediate GPU-resident stages without copying them to the host:

```python
res = pipe(data, device="cuda", keep_scores=True, return_intermediates=True)
te_tensor = res.intermediates["te"].to_torch()
clr_cupy = res.intermediates["clr"].to_cupy()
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

Pass a `PseudotimeResult` (or method specification) directly to any compatible
`Pipeline` or to `tnx.trajectory_grn`:

```python
pt = tnx.pseudotime.run("slingshot", adata, basis="X_pca", cluster_key="leiden", start_cluster="0", device="cuda")
pipe = tnx.HistogramTE(tau=1) | tnx.FDR(alpha=0.01, dpi_trim=True) | tnx.NetworkDeconvolution()
res = pipe(adata, trajectory=pt, lineage="Lineage1", device="cuda")
```
