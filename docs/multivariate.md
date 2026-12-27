# Multivariate estimators

These estimators use longitudinal counts. Each cell contributes a separate
time series with multiple measurements. A pseudotime ordering of different
cells cannot provide repeated measurements of an individual cell.

Start with synthetic counts to check the input shape. Each of eight
cells has 80 time points and 24 genes. We treat the first three genes
as candidate regulators. These random data carry no designed signal.

```python
import numpy as np
import tenex as tnx

counts = np.random.default_rng(42).poisson(3, size=(8, 80, 24)).astype("int32")
tf_indices = [0, 1, 2]
```

Both examples produce a 3 × 24 matrix. On your own data, choose the lag and burn-in based on the sampling
interval and allow enough observations after both are applied.

## Choosing a device

CPU support for mGTE and multi-GPU support for both estimators require
a [build from this checkout](installation.md#development-features).

Use the same `device` argument with `MultivariateGaussianTE` and
`MultivariateHistogramTE`.

| Device | Execution and result |
| --- | --- |
| `"auto"` or `None` | Keep a CUDA input on its GPU. Otherwise use the current CUDA GPU when available, or CPU. |
| `"cpu"` | Native C++ on the CPU. |
| `"cuda"`, `"cuda:0"` or `0` | Run on one NVIDIA GPU. |
| `[0, 1]` or `"cuda:all"` | Divide target columns across NVIDIA GPUs and gather on the first GPU. |

Each NVIDIA GPU uses the full source set and the same conditioning variables.
For CUDA input, include its device in the list. Each worker needs space for
its own input and design. After gathering the scores, TENEX computes optional
CLR, network deconvolution or analytic p-values once on the first GPU.
Network selection uses the complete matrix.

For mGTE on Apple Silicon, [device groups](compute.md#apple-device-groups) share float64 regression products across devices.
For mHTE with `device="metal"`, see [Metal scoring](compute.md#apple-gpu-scoring).

## Multivariate Gaussian transfer entropy

The mGTE estimator, `tnx.MultivariateGaussianTE`, takes a contiguous count
array or PyTorch tensor of shape `(cells, time, genes)`. Each cell is a separate
series. For each target it fits its current expression, every candidate TF
other than itself, and optional expression PCs to predict the target's future
expression. The score of a TF is its Gaussian conditional TE given the other
predictors at the current time.

```python
mv = tnx.MultivariateGaussianTE(
    tau=4, half_life=24.0, n_components=20, burn_in=48, deconvolve=True, p_values=True,
)
fit = mv(counts, sources=tf_indices, device="auto")
fit.matrix               # conditional Gaussian TE in bits, tensor (n_sources, n_genes)
fit.partial_correlation  # signed partial correlation tensor
fit.p_values             # two-sided float64 p-values (when p_values=True)
fit.deconvolved          # directed ND of absolute partial correlations
net = tnx.FDR(alpha=0.01, dpi_trim=False, use_p_values=True)(fit)
```

### Analytic p-values

Set `p_values=True` to test each source coefficient in the regression for
its target. The model predicts expression at `t + tau` from the target,
other candidate sources and PCs at `t`, without an intercept. For each target,
let `p` count the predictors retained after excluding the target from the
source list and dropping dependent columns. The pivot threshold is `1e-12`
times the column variance. Self-pairs and unidentifiable effects get a p-value
of 1.

- For `C >= max(20, p + 2)` independent cells, TENEX uses a cluster-robust
  variance estimate scaled by `C / (C - p)`. The t distribution has
  `max(1, (C_eff - 1)(C - p) / C)` degrees of freedom, where `C_eff` is
  the effective number of cells based on their regression weights.
- With fewer cells, TENEX uses a Bartlett adjustment for autocorrelation
  in the residuals within each cell. It uses the larger of the pooled and
  maximum individual adjustment factors. The degrees of freedom are limited
  by the least informative cell, with a further division of that limit by
  `tau` when `tau >= 2`.

For an identifiable source with a nondegenerate reduced fit, a full residual
norm at most `1e-12` times the reduced norm gives the minimum p-value
`2^-149`. TENEX compares both norms in float64. A partial correlation can
round to +1 or −1 even when the residual exceeds this threshold. For such
inexact fits, negligible cluster variance gives a p-value of 1.

**Limitations.** The test assumes independent cells. Nearly identical cells
or a source that varies in only one cell can make inference unreliable.
In simulations with independent genes and BH at `q = 0.01` (20 to 40 data
sets in each setting), the cluster test selected no false edges with 25 or
60 cells. At most 0.5% of pairs had a p-value at or below 0.01. The Bartlett
adjustment selected no false edges in the settings with 5 or 24 cells.
For a single slowly varying trajectory, up to 4.8% of pairs passed the
nominal 0.01 threshold and up to 12 of 40 data sets had a false edge.
Treat single-trajectory p-values as approximate.

For the analytic test, the native extension fits the regression in float64
and evaluates the two-sided t tail with the routine used by `GaussianTE`.
The test returns float64 p-values. See
[analytic selection](inference.md#analytic-p-values) for how to select edges.

### Precision and memory

CPU runs accumulate cross products in a fixed order using float64 by default. Explicit `gemm_precision="float32"` rounds the within-cell
products to float32 and preserves a separate float64 fit for analytic tests.
The `exact_form` switch applies to CUDA.

On CUDA the default score computation uses float32 matrix products over fixed
blocks and accumulates them in float64. It retries poorly conditioned fits
in exact form. With the default `gemm_precision="float64"`, set
`exact_form=True` to use integer sums of digit products for reproducible
scores across GPU models. Explicit `gemm_precision="float32"` keeps
regression products in float32 even with `exact_form=True`. Poorly
conditioned fits in that mode raise an error. `output_dtype` controls
storage separately.

The default CUDA regression partitions the input into segments of 16,384 lagged
rows and splits wide inputs into column tiles. Available memory and
`batch_cells` affect how many segments run together. They leave product
shapes unchanged on a given GPU model.

The native test sums rows within each cell and then sums across cells
in input order. Available memory and `batch_cells` affect how much work
runs in parallel. The summation order stays fixed, so the p-values are
bit-identical across batch sizes and GPU models. TENEX checks
the memory required for the test before computing the scores. It raises
`ValueError` if the GPU cannot hold one cell and one target, the PCA
covariance and eigensolver workspace, a single target fit or one fallback
target. It also raises `ValueError` if the host memory cannot hold the arrays
of the fallback fits and their groups.
The function `tenex.multivariate.multivariate_gaussian_te` returns a
`memory_plan` dict with the planned peak device memory of the p-values
(`p_value_planned_bytes`), the cells of one launch
(`p_value_cells_per_launch`) and the genes of one block
(`p_value_genes_per_block`). The `ScoreMatrix` of `tnx.MultivariateGaussianTE`
does not carry it.

### Preprocessing and outputs

Passing a half-life applies exponential accumulation to the TF counts before
taking `log1p` and standardizing, with a fresh filter for each cell. The fit
excludes predictor times before `burn_in` and never forms a pair across cells.
PCA uses at most 50,000 rows selected with seed 0 by default. The optional
`pca_sample_indices` parameter pins the flattened row indices.

On Apple Silicon, the native CPU extension fits in fixed order with
`gemm_precision="float64"` for both settings of `exact_form`. Results stay on CPU.

The CUDA extension computes the preprocessing, PCA, cross products and
regressions, and optional deconvolution. Only the final matrices are exposed
as GPU tensors. Host counts are uploaded in cell batches, and a CUDA input
from PyTorch, CuPy or another DLPack producer is read in place on a single GPU.
Multi-GPU runs also copy it to the other selected GPUs. The accepted
input dtypes are signed integers through int64, uint8, uint16, uint32,
float32 and float64. Host inputs are uploaded in their original dtype.
The TE and partial correlation outputs are float32 by default. Use
`output_dtype="float64"` with CPU or CUDA. The optional ND output is float32. Set `nd_scale`
strictly between zero and one to control the strength of the correction.
It defaults to `0.99`.
`torch.from_dlpack(fit)` and
`cupy.from_dlpack(fit)` share the TF-by-gene TE matrix on CUDA. Pass a result
attribute such as `fit.deconvolved` to share that matrix instead.

PCA accumulates the covariance over cell batches, with one batch of sampled
rows in device memory at a time. Deconvolution solves a system of size equal
to the number of candidate TFs.

## Multivariate histogram transfer entropy

The mHTE estimator, `tnx.MultivariateHistogramTE`, computes conditional
histogram TE on 3-D `(cells, time, genes)` count series on CPU, CUDA or Metal.
For each target it constructs linear summaries of the conditioning TFs and
optional expression PCs, applies exact quantile binning (`num_bins`, default
`2`), and estimates $I(x_i(t); F_g \mid \hat{y}, \hat{x})$ in bits. Results are
bit-identical across CUDA GPUs, CPU, and batch plans.

```python
mvhte = tnx.MultivariateHistogramTE(
    tau=4,
    half_life=24.0,
    n_components=20,
    burn_in=48,
    num_bins=2,
    target_form="change",
    conditioning="summaries",
    clr=True,
)
fit = mvhte(counts, sources=tf_indices, device="cpu")
print(tuple(fit.matrix.shape))  # (3, 24)
fit.clr      # CLR-normalized score matrix (when clr=True)
```

Setting `conditioning="target"` evaluates pairwise histogram TE (`TNX-HTE`) on
the exact same aligned rows, while `target_form="level"` predicts $y_g(t+\tau)$
instead of the change $y_g(t+\tau) - y_g(t)$.
