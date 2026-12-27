# API reference

Import TENEX with `import tenex as tnx`. Signatures below use the full
package name. In examples, `data` is an ordered matrix of variables by
observations. For `adata`, see [AnnData input](inputs.md#use-anndata).
For runnable code from installation to export, see the
[quick start](quickstart.md).

| Task | Entry points |
| --- | --- |
| Prepare observations | [ExpressionData](#tenexexpressiondata) · [load_scrna](#tenexioload_scrna-also-tenexload_scrna) |
| Order cells | [pseudotime.run](#tenexpseudotimerun) · [trajectory_grn](#tenextrajectory_grn) |
| Compute pairwise TE | [HistogramTE](#tenexhistogramte) · [GaussianTE](#tenexgaussiante) |
| Condition on multiple regulators | [MultivariateGaussianTE](#tenexmultivariategaussiante) · [MultivariateHistogramTE](#tenexmultivariatehistogramte) |
| Transform scores | [CLR](#tenexclr) · [NetworkDeconvolution](#tenexnetworkdeconvolution) |
| Select edges | [FDR](#tenexfdr) · [SurrogateTest](#tenexsurrogatetest) · [TRACE](#tenextrace) · [POINT](#tenexpoint) |
| Combine steps | [Pipeline](#tenexpipeline) · [transfer_entropy](#tenextransfer_entropy) · [infer_network](#tenexinfer_network) |
| Inspect results | [ScoreMatrix](#tenexscorematrix) · [GRN](#tenexgrn) · [NetworkResult](#tenexnetworkresult-subclasses) |

!!! note "Development builds"
    [Build from this checkout](installation.md#development-features) for
    CPU mGTE, multi-GPU mGTE and mHTE, disk-backed Gaussian scoring and FDR,
    and the CUDA reference option for Monocle 3.

## tenex.set_cpu_threads

`tenex.set_cpu_threads(threads="all") -> int` sets the PyTorch intra-op
thread budget and returns the configured count. Pass a positive integer
up to the available CPU count, `"all"` or `"auto"`. Invalid settings raise
`ValueError`. See [CPU threads](cpu-threads.md) for startup behavior and scope.

## Namespace Overview

| Submodule | Curated top-level exports | Purpose |
|---|---|---|
| `tenex.io` | `ExpressionData`, `load_scrna`, `log_total_counts` | Input containers, scRNA alignment, binarization |
| `tenex.te` | `HistogramTE`, `GaussianTE`, `MultivariateGaussianTE`, `MultivariateHistogramTE`, `ScoreMatrix` | Transfer entropy estimators and device-native score matrices |
| `tenex.transforms` | `NetworkDeconvolution`, `CLR` | Score-matrix and GRN edge transforms |
| `tenex.inference` | `FDR`, `SurrogateTest`, `TRACE`, `POINT`, `GRN`, `NetworkResult`, `SurrogateResult`, `TRACEResult`, `POINTResult`, `TrajectoryResult` | Network selectors and structured result containers |
| `tenex` (composition) | `Pipeline`, `transfer_entropy`, `infer_network`, `trajectory_grn` | Pipelines, execution plans, and convenience functions |
| `tenex.pseudotime` | `pseudotime` *(submodule)* | Native GPU/CPU pseudotime (`run`, `dpt`, `paga`, `slingshot`, `monocle3`, `ops`) |
| `tenex.kernels` | `kernels` *(submodule)* | TE kernel registry and selection (`TEKernel`, `registered_kernels`, `get_kernel`, `select_kernel`) |
| `tenex` (runtime) | `SmallDataCUDAWarning`, `set_cpu_threads`, `set_verbose`, `is_verbose`, `verbose_mode` | CPU thread budget, device warnings and thread-safe logging |

---

## Unified `device` Convention

Every execution entry point accepts a single `device` parameter:

| Value | Behavior |
|---|---|
| `None` or `"auto"` *(default)* | Keep the input's CUDA device if the input is already on CUDA; otherwise use the current default CUDA GPU if available, else `"cpu"`. Every function of `tenex.pseudotime` (`run`, the methods and the steps) differs for `None`, which keeps the device of the input (the CPU for NumPy input), and follows this rule for `"auto"`; the Monocle 3 functions default to `"cpu"`, their exact path. See [pseudotime](pseudotime.md). |
| `"cpu"` / `torch.device("cpu")` | Force CPU execution. |
| `"metal"` | [Apple GPU execution with host results](apple-devices.md) for supported operations. |
| `"mps"` | [Apple GPU scoring](compute.md#apple-gpu-scoring) for pairwise histogram TE. Native execution requires a build with `TENEX_METAL=1`. |
| `["cpu", "metal"]`, `["cpu", "coreml"]`, `["metal", "coreml"]`, `["cpu", "metal", "coreml"]` | [Apple Silicon groups](compute.md#apple-device-groups) for GaussianTE, MultivariateGaussianTE, binary HistogramTE and the first binary POINT scan. |
| `"cuda"` | Current default CUDA GPU (single GPU). |
| `"cuda:i"` / `i` (`int`) / `torch.device("cuda", i)` | Specific single CUDA GPU `i`. |
| `[0, 1]` / `["cuda:0", "cuda:1"]` | Explicit multi-GPU list (multi-GPU capable operations only). |
| `"cuda:all"` | All available CUDA GPUs (explicit multi-GPU opt-in). |

- TENEX **never** silently falls back across devices or copies tensors between GPUs.
- Running a small CPU-originated dataset on CUDA emits a one-time
  `tenex.SmallDataCUDAWarning` (`UserWarning`) advising that `device="cpu"` may
  be faster, without switching devices automatically.

---

## Runtime & Logging Control

| Symbol | Signature | Description |
|---|---|---|
| `tenex.set_verbose` | `set_verbose(value=True) -> None` | Globally enable or disable `[TENEX]` status messages. |
| `tenex.is_verbose` | `is_verbose() -> bool` | Return whether verbose logging is active in the current scope. |
| `tenex.verbose_mode` | `verbose_mode(value=True)` | Thread-safe context manager (`contextvars`) temporarily overriding verbosity. Per-call `verbose=` arguments use `verbose_mode` internally and never clobber global state. |
| `tenex.SmallDataCUDAWarning` | `class SmallDataCUDAWarning(UserWarning)` | Emitted once when a small CPU-originated dataset is dispatched to CUDA. |
| `tenex.__version__` | `str` | Version of the imported TENEX module. |

```python
import warnings
import tenex as tnx

with tnx.verbose_mode(True):
    scores = tnx.HistogramTE()(data, device="cuda")

# Silence small-data CUDA advisory warnings if desired
warnings.filterwarnings("ignore", category=tnx.SmallDataCUDAWarning)
```

---

## Data loading & I/O (`tenex.io`)

Use `ExpressionData` for ordered arrays. Use `load_scrna` when cell
order comes from pseudotime and branch vectors. See the [input layout
table](inputs.md) before passing an array.

### `tenex.ExpressionData`

```python
tenex.ExpressionData(
    values,
    variable_names=None,
    sources=None,
    layout="auto",
    segments=None,
    segment_ids=None,
    total_counts=None,
    total_counts_over_given_genes=False,
)
```

Domain-neutral container for multivariate time-series or single-cell expression
data. Metadata (`variable_names`, `sources`, `total_counts`, `segments`) is
propagated automatically through estimators, selectors, and `Pipeline`.

| Attribute / Method | Description |
|---|---|
| `.values` *(alias `.data`)* | 2-D `(n_vars, T)` or `(T, n_vars)`, 3-D `(n_segments, n_steps, n_vars)`, list of 2-D series, `scipy.sparse` matrix, or CUDA `torch.Tensor` / CuPy array. |
| `.variable_names` *(alias `.gene_names`)* | `(n_vars,)` array of variable/gene names. |
| `.sources` | Optional `(n_sources,)` candidate regulators; automatically honored by all estimators and pipelines. |
| `.layout` | `"auto"`, `"variables_first"`, `"samples_first"`, or `"segments_first"`. |
| `.segments`, `.segment_ids` | Optional segment boundaries (the first sample of each series) or per-sample segment labels for `HistogramTE`, `GaussianTE` and `POINT`; no lag pair crosses a boundary. The histogram routes (`HistogramTE`, `POINT(density="histogram")`) split a 2-D host matrix (NumPy, CPU `torch.Tensor` or `AnnData`, `layout="variables_first"` or `"samples_first"`) into its series. Segments with a CUDA tensor, a sparse matrix, a list of series or a 3-D array raise `ValueError` there (a list or a 3-D array already gives its series). |
| `.total_counts`, `.total_counts_over_given_genes` | Optional total UMI counts per cell for `conditions="log_total_counts"`. |
| `.device`, `.shape`, `.n_vars`, `.n_samples`, `.is_sparse` | Read-only properties inspecting the backing array. |
| `.to(device)` | Return a copy whose dense `.values` tensor resides on `device`. |

### `tenex.io.load_scrna` *(also `tenex.load_scrna`)*

```text
tenex.io.load_scrna(
    expression,
    pseudotime,
    branch,
    *,
    gene_names=None,
    branch_id=1,
    sources=None,
    make_binary=False,
    total_counts=None,
) -> ExpressionData
```

Loads scRNA-seq expression (CSV path or array), filters cells by
`branch == branch_id`, sorts stably by float32 pseudotime, and returns an
`ExpressionData` carrying aligned `.values`, `.variable_names`, `.sources`, and
`.total_counts`. A selected cell with a NaN pseudotime raises `ValueError` (it
has no place in the order); cells of other branches may hold NaN. Selected
cells with an infinite pseudotime come last with a `UserWarning`. The cell
order of `PseudotimeResult.order` and `trajectory_grn` follows the same rule.

| Parameter | Default | Description |
|---|---|---|
| `expression` | *(required)* | CSV with one row per cell, gene names in the header and cell IDs in the first column, or a `(genes, cells)` array. |
| `pseudotime` | *(required)* | Path to 1-D text file or array of pseudotime values. |
| `branch` | *(required)* | Path to 1-D text file or array of integer branch labels (a float array must hold whole numbers, else `ValueError`). |
| `gene_names` | `None` | Required when `expression` is a raw NumPy array instead of a CSV path. |
| `branch_id` | `1` | Integer branch label to select. |
| `sources` | `None` | Optional path to text file or iterable of candidate regulator (TF) names. Names that are not among the genes are dropped with a `UserWarning` that gives their count; `ValueError` when none is a gene. |
| `make_binary` | `False` | If `True`, binarize expression (`> 0`) on load. |
| `total_counts` | `None` | Optional per-cell total UMI counts aligned with `expression`. |

### `tenex.io.log_total_counts` *(also `tenex.log_total_counts`)*

```text
tenex.io.log_total_counts(counts, *, axis=None) -> np.ndarray
```

Computes exact `int64` total counts and IEEE-reproducible `float64`
`log(1 + n)` (bit-identical across CPUs) for use with
`GaussianTE(conditions="log_total_counts")`.

### `tenex.io.binarize` & `tenex.io.available_binarizers`

```text
tenex.io.binarize(arr, method="detection", *, device=None, backend="numpy", quantile=0.5, devices=None) -> tuple
tenex.io.available_binarizers() -> list[str]
```

Vectorized binarization supporting `"detection"` (`x > 0`), `"mean"`,
`"median"`, and `"quantile"` (`x` above the per-variable quantile `quantile`).
`backend` is `"numpy"`, `"torch"`, `"cupy"`, or `"cuda"`, and `devices` lists
the GPUs of the `"cuda"` backend. The call returns
`(bins, n_bins, bin_max, n_bins_used)`, where `bins` is an `(n, T, 1)` `int8`
tensor on `device`.

---

## Transfer Entropy Estimators (`tenex.te`)

All estimators inherit from `tenex.te.TEEstimator`, accept keyword-only
hyperparameters at construction, are immutable and reusable across datasets,
support `|` pipeline composition, and return a device-native `ScoreMatrix`.
See [computing transfer entropy](compute.md) for examples and reproducibility
settings. The [benchmarks](benchmarks.md) specify timing boundaries and hardware.

### `tenex.HistogramTE`

```python
tenex.HistogramTE(
    tau=1,
    binning="FSBW-L",
    kp=0.5,
    num_bins=None,
    binarization=None,
    binarization_kwargs=None,
    coarsening=None,
    bin_max_fix=None,
    backend="auto",
    kernel=None,
    binning_backend="auto",
    binarization_backend=None,
)
```

Computes histogram TE using FastTENET binning. Automatic
[bin coarsening](kernels.md#bin-coarsening) can change the scores.
Use `coarsening=False` without a fixed cap to preserve the original bins.

| Parameter | Default | Description |
|---|---|---|
| `tau` | `1` | Time lag between source and target (`l_eff = T - tau`). |
| `binning` | `"FSBW-L"` | Discretizer: `"FSBW-L"`, `"FSBW"`, `"FSBW-R"`, `"FSBW-B"`, `"FSBW-I"`, `"FSBW-T"`, `"FSBN"`, `"FSBQ"`, `"k-means"`, or `"log"`. |
| `kp` | `0.5` | Bandwidth left-shift parameter for `FSBW-L`. |
| `num_bins` | `None` | Fixed bin count for `FSBN`, `FSBQ`, `"k-means"`, or `"log"`. |
| `binarization` | `None` | Optional binarization method (`"detection"`, `"mean"`, `"median"`, `"quantile"`). |
| `binarization_kwargs` | `None` | `{"q": quantile}` for `binarization="quantile"` (e.g., `{"q": 0.75}`; default `0.5`). `"q"` is the only key; another key raises `ValueError`. |
| `coarsening` | `None` | The default and `True` merge bins as needed on CUDA. Metal only merges bins for an explicit fixed cap. Use `False` without a fixed cap to preserve the original partition. |
| `bin_max_fix` | `None` | Fixed cap of 2 to 255 bins. By default, merge adjacent occupied bins. With `coarsening=False`, limit bins during FSBW-L discretization without binarization. See [bin coarsening](kernels.md#bin-coarsening). |
| `backend` | `"auto"` | `"auto"` selects `"native"` on CPU and CUDA. On MPS it selects `"native"` for FSBW-L, detection, median and quantile with the default binning backends. See [backend options](compute.md#choosing-the-backend) for restrictions. |
| `kernel` | `None` | Choose a [kernel](kernels.md) by name with `backend="torch"`. MPS accepts only `None` or `"Metal"`. |
| `binning_backend` | `"auto"` | `"auto"`, `"cuda"`, or `"numpy"`. |
| `binarization_backend` | `None` | `"numpy"`, `"torch"`, `"cupy"`, or `"cuda"`. |

**Call signature:**

```text
te(data, *, variable_names=None, sources=None, device="auto", profile=False, verbose=None) -> ScoreMatrix
```

Accepts `ExpressionData`, `AnnData`, NumPy, SciPy sparse, CPU/CUDA
`torch.Tensor`, and CuPy/DLPack arrays. CUDA inputs run in place on GPU with
zero host copy. Several series come as a list of `(T_i, n_vars)` series, a 3-D
array, or `ExpressionData(values, segments=...)` on a 2-D host matrix in either
layout; the TE counts the lag pairs within each series, and `scores.segments`
holds the first sample of each series.

```python
te = tnx.HistogramTE(tau=1, binning="FSBW-L", kp=0.5)
scores = te(data, device="cuda")
```

### `tenex.GaussianTE`

See [Gaussian TE](gaussian.md) for multiple recordings and conditions.
For [disk-backed scoring](pipeline.md#disk-backed-gaussian-scores-and-fdr),
pass `storage`, `storage_dir`, and `max_host_memory` at call time.

```python
tenex.GaussianTE(
    tau=1,
    history=1,
    history_step=1,
    source_lags=None,
    conditions=None,
    segments=None,
    segment_ids=None,
    segment_standardize=True,
    gemm_path="auto",
    gemm_precision="float64",
    target_tile=None,
    sparse="auto",
    outputs=("te", "partial_correlation", "p_values"),
    output_dtype=None,
)
```

Pairwise linear Gaussian Transfer Entropy (`-0.5 * log2(1 - r^2)` in bits).

| Parameter | Default | Description |
|---|---|---|
| `tau` | `1` | Time lag. |
| `history`, `history_step` | `1`, `1` | Number and spacing of target self-history lags. |
| `source_lags` | `None` | Optional tuple of source lags entered jointly as a block. |
| `conditions` | `None` | `"log_total_counts"`, array, or `{name: array}` dict of per-sample covariates. |
| `segments`, `segment_ids` | `None`, `None` | Segment boundaries or per-sample labels preventing lags from crossing boundaries. |
| `segment_standardize` | `True` | Standardize each variable within each segment. |
| `gemm_path` | `"auto"` | `"auto"`, `"int8"` (`"crt"`), `"int8_slices"` (`"ozaki"`), `"fp64"` (`"dgemm"`), `"fp64_emulated"`, `"fp32"` (`"sgemm"`), or `"fp16"`. |
| `gemm_precision` | `"float64"` | Cross-product accuracy level: `"float64"`, `"float32"`, or `"float16"` (also accepts NumPy/PyTorch dtype objects). |
| `target_tile` | `None` | Target tile width (multiple of 64). |
| `sparse` | `"auto"` | `"auto"`, `True`, or `False` for CSR sparse-source acceleration. |
| `outputs` | `("te", "partial_correlation", "p_values")` | Subset of outputs to compute and retain (e.g., `("te",)` to minimize memory). |
| `output_dtype` | `None` | `"float32"` to store both TE and partial correlation in float32 (default: float32 TE, float64 partial correlation). |

**Call signature:**

```text
gte(
    data,
    *,
    variable_names=None,
    sources=None,
    layout=None,
    total_counts=None,
    total_counts_over_given_genes=None,
    device="auto",
    profile=False,
    verbose=None,
) -> ScoreMatrix
```

```python
gte = tnx.GaussianTE(tau=1, conditions="log_total_counts", gemm_precision="float64")
scores = gte(adata, device="cuda")
```

### `tenex.MultivariateGaussianTE`

```python
tenex.MultivariateGaussianTE(
    tau=1,
    half_life=None,
    n_components=0,
    burn_in=0,
    pca_sample_indices=None,
    deconvolve=False,
    nd_scale=0.99,
    batch_cells=None,
    gemm_precision="float64",
    output_dtype="float32",
    exact_form=False,
    p_values=False,
)
```

Conditional Gaussian TE (TNX-mGTE, [device options](multivariate.md#choosing-a-device)) on 3-D `(cells, time, genes)`
count series, conditioning each target on its own lag, all other candidate
sources, and optional top principal components.

| Parameter | Default | Description |
|---|---|---|
| `tau` | `1` | Time lag. |
| `half_life` | `None` | Optional exponential moving average half-life before regression. |
| `n_components` | `0` | Number of top principal components added to the conditioning set. |
| `burn_in` | `0` | Leading time steps excluded after EMA smoothing. |
| `pca_sample_indices` | `None` | Optional sample indices used to fit the PCA covariance. |
| `deconvolve` | `False` | If `True`, also compute deconvolved TF-by-gene scores (`.deconvolved`). |
| `nd_scale` | `0.99` | Deconvolution scaling factor strictly in `(0, 1)` when `deconvolve=True`. |
| `batch_cells` | `None` | At most this many cells per launch. In the default CUDA form a regression launch still holds the cells of one segment of 16,384 lagged rows. The [native p-value calculation](multivariate.md#precision-and-memory) keeps its summation order for every batch size, so the p-values do not depend on it. |
| `gemm_precision` | `"float64"` | Regression cross-product precision (`"float64"` or `"float32"`). |
| `output_dtype` | `"float32"` | Storage dtype for `.matrix` and `.partial_correlation` (`"float32"` or `"float64"`). |
| `exact_form` | `False` | With the default `gemm_precision="float64"`, set this to `True` for reproducible scores across CUDA GPU models. CPU and Apple use a fixed summation order. Explicit float32 regression products remain float32. |
| `p_values` | `False` | Return two-sided float64 p-values for each source and target. See [multivariate Gaussian TE](multivariate.md#multivariate-gaussian-transfer-entropy) for assumptions, test selection and precision. |

**Call signature:**

```text
mvte(data, *, sources=None, variable_names=None, device="auto", profile=False, verbose=None) -> ScoreMatrix
```

`sources` accepts integer gene indices or string names (when `variable_names`
is provided). Returns a `ScoreMatrix` with `.matrix`,
`.partial_correlation`, `.p_values` (when `p_values=True`), `.deconvolved`
(when `deconvolve=True`), and `.source_indices`. Matrix rows follow the
requested source order, even when all genes are sources. Columns follow
`variable_names`.

### `tenex.MultivariateHistogramTE`

```python
tenex.MultivariateHistogramTE(
    tau=1,
    half_life=None,
    n_components=0,
    burn_in=0,
    num_bins=2,
    target_form="change",
    conditioning="summaries",
    clr=False,
    pca_sample_indices=None,
    batch_cells=None,
    batch_targets=None,
    output_dtype="float32",
)
```

Conditional histogram TE (TNX-mHTE, [device options](multivariate.md#choosing-a-device)) on 3-D `(cells, time, genes)`
count series, computing $I(x_i(t); F_g \mid \hat{y}, \hat{x})$ in bits with exact
quantile binning and linear summary conditioning (or `conditioning="target"` for
pairwise histogram TE on the same rows). Produces bit-identical scores across
CUDA GPUs, CPU, and batch plans.

| Parameter | Default | Description |
|---|---|---|
| `tau` | `1` | Time lag. |
| `half_life` | `None` | Optional exponential moving average half-life for source counts. |
| `n_components` | `0` | Number of top principal components added to the conditioning set. |
| `burn_in` | `0` | Leading time steps excluded after EMA smoothing. |
| `num_bins` | `2` | Quantile bin count per variable and summary (2, 3 or 4). |
| `target_form` | `"change"` | `"change"` ($y_g(t+\tau) - y_g(t)$) or `"level"` ($y_g(t+\tau)$). |
| `conditioning` | `"summaries"` | `"summaries"` (TNX-mHTE) or `"target"` (pairwise TNX-HTE on the same rows). |
| `clr` | `False` | If `True`, also compute CLR scores (`.clr`) on the TE matrix. |
| `pca_sample_indices` | `None` | Optional sample indices used to fit the PCA covariance. |
| `batch_cells`, `batch_targets` | `None`, `None` | Optional cell/target batch sizes for memory planning. |
| `output_dtype` | `"float32"` | Storage dtype for `.matrix` (`"float32"` or `"float64"`). |

**Call signature:**

```text
mvhte(data, *, sources=None, variable_names=None, device="auto", profile=False, verbose=None) -> ScoreMatrix
```

### `tenex.ScoreMatrix`

Estimators return a matrix with source rows and target columns. For
pairwise scores, `scores.matrix[i, j]` measures TE from `i` to `j`.
For a multivariate fit, the source for row `i` is `scores.source_indices[i]`.
See [results and exports](results.md).

| Attribute / Method | Description |
|---|---|
| `.matrix` *(alias `.values`)* | `torch.Tensor` on `.device` (materialized on GPU from compact pair storage on first access when source-filtered). |
| `.variable_names`, `.sources`, `.source_indices` | Variable names, active source names, and integer source indices for multivariate fits. Pairwise results can have `source_indices=None` even when `sources` is set. |
| `.estimator`, `.transforms` | Estimator name and tuple of applied score transform names. |
| `.device`, `.shape`, `.dtype`, `.n_vars`, `.tau` | Tensor metadata and time lag. |
| `.backend`, `.backend_reason`, `.kernel`, `.timings` | Execution diagnostics and per-phase timing breakdown (`profile=True`). `.timings` maps phases to seconds, except the counts `binning_blocks` and `te_tiles` and the 0/1 flag `te_class_execution` of the native CUDA path. |
| `.bins`, `.n_per_var`, `.bin_max`, `.bin_max_alg` | Histogram diagnostics (device-resident tensors consumed by `SurrogateTest` and `TRACE`). |
| `.partial_correlation`, `.p_values`, `.deconvolved` | Gaussian / multivariate TE diagnostics (device-resident tensors). A `GaussianTE` run with `sources` on one GPU keeps the `(n_sources, n)` rows of the sources on the device; the first access makes the `(n, n)` tensor with the values of the CPU run (on the GPU when it fits the free device memory, else in host memory), and `.to_numpy()` and `.cpu()` build the host arrays from the rows. |
| `.segments` | The first sample of each series of a run on several series (`None` for one series). `SurrogateTest` shuffles every source within each series, and `TRACE` counts the lag pairs within the series. |
| `.n_samples`, `.history`, `.history_step`, `.source_lags`, `.condition_names`, `.condition_sources`, `.path_choice` | Gaussian TE provenance and reproducibility metadata. |
| `.to_torch()`, `.to_cupy()`, `__dlpack__()` | Zero-copy GPU tensor interoperability. |
| `.matrix_numpy(dtype=None)` | Explicit host copy of `.matrix` as a NumPy array. |
| `.to_numpy(dtype=None, index_dtype=None)` | Explicit host export dictionary (`dtype="float16"\|"float32"\|"float64"`, `index_dtype="auto"`). |
| `.cpu()` | Return a CPU-resident copy. |
| `.release_device()` | Explicitly free GPU buffers held by this container. |
| `.save_tsv(path)` | Write the score matrix to a tab-separated file. |

---

## Score & Edge Transforms (`tenex.transforms`)

Transforms inherit from `tenex.transforms.Transform`, are immutable and
callable directly or via `|`, and preserve device locality. See
[Inferring Gene Regulatory Networks](inference.md) for mathematical details.

### `tenex.NetworkDeconvolution`

```python
tenex.NetworkDeconvolution(
    scale=0.99,
    spectral_norm="auto",
    solve="auto",
)
```

Directed Network Deconvolution ($G_{\mathrm{dir}} = (I + G)^{-1} G$, Feizi et al., 2013).

| Parameter | Default | Description |
|---|---|---|
| `scale` | `0.99` | Spectral scaling factor strictly in `(0, 1)` (`.nd_scale` read-only property alias). |
| `spectral_norm` | `"auto"` | `"auto"` (consistent $O(n^2)$ `"lanczos"` across eager calls and `Pipeline`), `"lanczos"`, or `"svd"` ($O(n^3)$ cuSOLVER SVD; enables single-call C++ workflow fusion). |
| `solve` | `"auto"` | `"auto"` / `"library"` (cuSOLVER / LAPACK) or `"fixed"` (bit-identical fixed-order LU kernels on CUDA). |

**Call signature:** `nd(target, *, device=None)`

| Input `target` | Output |
|---|---|
| `ScoreMatrix` | Deconvolved `ScoreMatrix` on device |
| `GRN` | Reweighted `GRN` on device (zero host copy on GPU) |
| `NetworkResult` | Copy with reweighted `.grn` and original `.raw_grn` |
| 2-D `torch.Tensor` / `np.ndarray` | Deconvolved `torch.Tensor` |

### `tenex.CLR`

```python
tenex.CLR(statistics="fixed")
```

Context Likelihood of Relatedness transform (Faith et al., 2007).

| Parameter | Default | Description |
|---|---|---|
| `statistics` | `"fixed"` | `"fixed"` (exact integer sums and IEEE arithmetic for cross-GPU/CPU bit identity) or `"library"` (PyTorch float32 reductions). |

**Call signature:** `clr(target, *, device=None)` — accepts `ScoreMatrix` or 2-D
tensor/array and returns the corresponding transformed type.

---

## Network Selectors & Results (`tenex.inference`)

All selectors inherit from `tenex.inference.Selector`, support `|` composition,
and return a structured `NetworkResult` (or method-specific subclass). See
[Inferring Gene Regulatory Networks](inference.md) for guidance on choosing a
selector.

### `tenex.FDR`

The default selector ranks scores using nominal probabilities. This rule
does not guarantee false discovery control. For the meaning of `alpha`,
see [edge selection](inference.md). See [disk-backed selection](pipeline.md#disk-backed-gaussian-scores-and-fdr)
for storage options with analytic p-values.

```python
tenex.FDR(
    alpha=0.01,
    top_k=0,
    dpi_trim=True,
    dpi_trim_threshold=0.0,
    use_p_values=False,
)
```

Z-score / Benjamini-Hochberg threshold (or `top_k`) selection with optional
Data Processing Inequality (DPI) trimming.

| Parameter | Default | Description |
|---|---|---|
| `alpha` | `0.01` | Nominal BH cutoff (ignored when `top_k > 0`). |
| `top_k` | `0` | Positive values skip BH. Select the largest scores, or the smallest p-values with `use_p_values=True`. Higher TE breaks p-value ties. |
| `dpi_trim` | `True` | Apply DPI triangle trimming after selection. |
| `dpi_trim_threshold` | `0.0` | Tolerance threshold for DPI trimming. |
| `use_p_values` | `False` | Use analytic p-values from the estimator. Missing values, nonfinite or out-of-range tested values, and transformed scores raise `ValueError`. See [analytic selection](inference.md#analytic-p-values). |

**Call signature:**

```text
fdr(scores, *, sources=None, device=None, keep_scores=False, verbose=None) -> NetworkResult
```

Always returns `NetworkResult` with `.grn` (final) and `.pre_trim_grn` (before
DPI when `dpi_trim=True`). `plan["storage"]` records `"inmem"` or
`"mmap"`. Only `FDR(use_p_values=True)` supports `"mmap"`.

`sources` must be a subset of the sources of
`scores` (a `ScoreMatrix` computed with sources holds only their rows;
`ValueError` otherwise). FDR also reads the `(n_sources, n)` rows of a
multivariate `ScoreMatrix` (`source_indices`); `CLR` and
`NetworkDeconvolution` need the square `(n, n)` matrix and raise `ValueError`
on such rows unless every variable is a source.

### `tenex.SurrogateTest`

```python
tenex.SurrogateTest(
    n_surrogates=None,
    alpha=0.01,
    shuffle="auto",
    p_method="auto",
    n_strata=None,
    min_distinct=10,
    block_length=None,
    strata_key=None,
    shift_targets=None,
    dpi_trim=False,
    dpi_trim_threshold=0.0,
    seed=42,
    taus=None,
    lag_combine="max",
)
```

Time-axis surrogate hypothesis test producing empirical p-values and effective
transfer entropy (`observed_te - mean_surrogate_te`).

| Parameter | Default | Description |
|---|---|---|
| `n_surrogates` | `None` | Number of surrogate realizations per pair (`None`: `min(R, 1000)` on single-series histogram TE, `1000` on segmented histogram TE, `100` on Gaussian TE). A given value is at least `3`, and at least `min_distinct` under the pooled null (`p_method="pooled"`, the histogram default); a smaller value raises `ValueError` on every device. A circular or mirror shift of one series uses `min(n_surrogates, R)` surrogates, with `R` the source offsets of the series; under the pooled null a count below `max(3, min_distinct)` (a short series) raises `ValueError` before the test. |
| `alpha` | `0.01` | BH-adjusted p-value cutoff for selecting edges. |
| `shuffle` | `"auto"` | Time-axis randomization: `"auto"` (mirror for $l \ge 250 b_{\max}$ else circular on histogram TE; mirror on Gaussian TE), `"mirror"`, `"circular"`, `"block"`, or `"random"`. |
| `p_method` | `"auto"` | `"auto"` (`"pooled"` for `HistogramTE`, `"scaled_chi2"` for `GaussianTE`), `"pooled"`, `"scaled_chi2"` ($F_{d,dN_s}$ tail + heavy-tail MC fallback), or `"mc"`. |
| `n_strata` | `None` | Number of quantile strata for pooled null (`None` -> `10` for histogram, `1` for Gaussian). |
| `min_distinct` | `10` | Minimum distinct surrogate values required to test a pair under `"pooled"` (a pair with fewer gets `p = 1`). |
| `block_length` | `None` | Block size when `shuffle="block"`. |
| `strata_key` | `None` | Stratification variable for histogram pooled null. |
| `shift_targets` | `None` | Gaussian surrogate target shifting (`None`: auto, `True`: block-shift target+conditions, `False`: source only). |
| `dpi_trim`, `dpi_trim_threshold` | `False`, `0.0` | Optional DPI trimming after surrogate selection. |
| `seed` | `42` | Deterministic RNG seed. |
| `taus`, `lag_combine` | `None`, `"max"` | Multi-lag tuple (e.g., `(1, 2, 3)`) and lag aggregation (`"max"`, `"adaptive_select"`, `"weighted_sum"`) in `Pipeline([HistogramTE(...), SurrogateTest(taus=...)])` (with `GaussianTE`, `taus` raises `ValueError`). The minimum p-value over the lags is Bonferroni-corrected and Benjamini-Hochberg runs over the tested pairs (the rows of the sources). `"weighted_sum"` weights each lag with `p < alpha` by `-log p`. `dpi_trim`, `keep_scores` and `return_intermediates` apply to the combined edges; `scores` holds the observed TE at the lag selected for each pair (no bins), and the intermediates hold the TE of each lag (`"te_tau1"`, ...). |

**Call signature:**

```text
surr(scores, *, sources=None, device=None, keep_scores=False, return_statistics=True, verbose=None) -> SurrogateResult
```

Can be called eagerly on a histogram `ScoreMatrix` or composed as
`HistogramTE | SurrogateTest` / `GaussianTE | SurrogateTest` for single-call
native execution. `sources` must be a subset of the sources of `scores`
(`ValueError` otherwise).

### `tenex.TRACE`

```python
tenex.TRACE(n_surrogates=100, significance=2.0)
```

TRACE marginal key-driver inference (OutTE / InTE) on a histogram `ScoreMatrix`.

| Parameter | Default | Description |
|---|---|---|
| `n_surrogates` | `100` | Number of surrogates for marginal TE significance. |
| `significance` | `2.0` | Z-score significance cutoff. |

**Call signature:** `trace(scores, *, device=None, keep_scores=False, verbose=None) -> TRACEResult`

For a `ScoreMatrix` of several series (`scores.segments`), OutTE and InTE count
the lag pairs within each series, as the TE does.

### `tenex.POINT`

```python
tenex.POINT(
    density="histogram",
    tau=None,
    alpha=0.05,
    n_surrogates=100,
    test="paper",
    surrogate="sample",
    rng="bijection",
    fdr=False,
    conditions=None,
    pruning=True,
    final_test=True,
    max_steps=None,
    seed=42,
    binning="FSBW-L",
    kp=0.5,
    num_bins=None,
    binarization=None,
    binarization_kwargs=None,
    segments=None,
    segment_ids=None,
    segment_standardize=True,
)
```

Stepwise conditional Transfer Entropy (Lee, 2025) on one or more CUDA GPUs.

| Parameter | Default | Description |
|---|---|---|
| `density` | `"histogram"` | `"histogram"` or `"gaussian"` conditional TE estimator. |
| `tau` | `None` | Time lag (`None`: the `tau` of the estimator before POINT in a `Pipeline`, else `1`; a different value given with an estimator raises `ValueError`). |
| `alpha` | `0.05` | Significance threshold for forward selection and pruning, a number in the open interval (0, 1) for both densities. |
| `n_surrogates` | `100` | Surrogates per conditional test. |
| `test` | `"paper"` | `"paper"` (standard sequential test) or `"maxstat"` (max-statistic correction). |
| `surrogate` | `"sample"` | `"sample"` or `"segment"` permutation mode. |
| `rng` | `"bijection"` | `"bijection"`, `"device"`, or `"shared"`. |
| `fdr` | `False` | `False` or a float BH cutoff applied across selected edges. |
| `conditions` | `None` | Covariates for `density="gaussian"` (e.g., `"log_total_counts"`). |
| `pruning`, `final_test` | `True`, `True` | Backward pruning pass and final omnibus test. |
| `max_steps` | `None` | Optional cap on parents selected per target. |
| `seed` | `42` | Deterministic RNG seed. |
| `binning`, `kp`, `num_bins`, `binarization`, `binarization_kwargs` | `"FSBW-L"`, `0.5`, `None`, `None`, `None` | Discretization options when `density="histogram"`. |
| `segments`, `segment_ids`, `segment_standardize` | `None`, `None`, `True` | Segment options. With `density="histogram"` the segments split the input into series (no lag pair crosses a boundary). |

In `Pipeline([HistogramTE(...), POINT(...)])` and `Pipeline([GaussianTE(...), POINT(...)])` POINT takes the lag, the
discretization or the segments and conditions from the estimator; estimator settings that POINT does not use
(`coarsening=True`, `bin_max_fix`, `kernel`, `history`, `source_lags`, and so on) and POINT discretization or segment
settings given next to an estimator raise `ValueError`. POINT runs on the native bins before coarsening, so
`HistogramTE(coarsening=False)` is accepted. After `HistogramTE`, give the series starts with the input,
`tnx.ExpressionData(values, segments=...)`. Settings that name the same value (`gemm_precision=np.float64` and
`"float64"`) are the same setting.

**Call signature:**

```text
point(
    data,
    *,
    variable_names=None,
    sources=None,
    layout=None,
    total_counts=None,
    total_counts_over_given_genes=None,
    device="auto",
    verbose=None,
) -> POINTResult
```

Callable directly on expression data or inside `HistogramTE | POINT` /
`GaussianTE | POINT`.

### `tenex.GRN`

Device-native directed graph container.

| Attribute / Method | Description |
|---|---|
| `.pairs` | `(n_edges, 2)` `int64` `torch.Tensor` on `.device` storing `(source_idx, target_idx)`. |
| `.edge_scores` | `(n_edges,)` `float32` `torch.Tensor` on `.device`. |
| `.source`, `.target` | Lazily materialized host string arrays of source and target gene names. |
| `.device`, `len(grn)` | Device of edge tensors and number of directed edges. |
| `.to_torch()`, `.to_cupy()` | Zero-copy PyTorch / CuPy dictionary of `pairs` and `edge_scores`. |
| `.to_numpy(dtype=None, index_dtype=None)` | Explicit host export dictionary with the keys `pairs` and `edge_scores` (gene names stay on `.source` and `.target`). |
| `.cpu()`, `.to(device)` | Move edge tensors to CPU or another device. |
| `.to_edge_list()` | List of `(source_name, target_name, score)` tuples. |
| `.to_sif()` | `(n_edges, 3)` host string array of rows `[source, score, target]` in Cytoscape Simple Interaction Format order (write it with `np.savetxt(path, grn.to_sif(), fmt="%s", delimiter="\t")`). |

### `tenex.NetworkResult` & Subclasses

Common base class for `NetworkResult`, `SurrogateResult`, `TRACEResult`,
`POINTResult`, and `TrajectoryResult`:

| Attribute / Method | Available on | Description |
|---|---|---|
| `.method`, `.grn`, `.pre_trim_grn`, `.raw_grn` | All | Selector name, final `GRN`, pre-DPI `GRN` (when trimmed), and pre-edge-transform `GRN`. |
| `.scores`, `.intermediates` | All | Retained `ScoreMatrix` (`keep_scores=True`) and intermediate `ScoreMatrix` dict (`return_intermediates=True`). |
| `.plan`, `.timings`, `.backend`, `.device`, `len(res)` | All | Execution plan, timings (seconds, except the counts `binning_blocks` and `te_tiles` and the 0/1 flag `te_class_execution` of the native CUDA histogram path), backend metadata, device, and edge count (`len(res.grn)`). |
| `.to_numpy(dtype=None, index_dtype=None)`, `.release_device()` | All | Explicit host export and explicit GPU memory release. |
| `.observed_te`, `.mean_surrogate_te`, `.std_surrogate_te`, `.effective_te`, `.p_values`, `.path`, `.path_reason` | `SurrogateResult` | Device-native surrogate statistics and selected implementation path. |
| `.out_te`, `.in_te`, `.top_drivers(k=10)`, `.top_receivers(k=10)` | `TRACEResult` | Device-native OutTE/InTE tensors and top driver/receiver queries. |
| `.selected_sources`, `.target_p_values`, `.selection_log` | `POINTResult` | Per-target selected parent indices, p-values, and stepwise selection trace. |
| `.trajectory`, `.lineage`, `.cell_order` | `TrajectoryResult` | Attached `PseudotimeResult`, selected lineage name (`None` when no lineage is given), and device-resident `int64` indices of the selected cells in pseudotime order (the number of cells is `len(res.cell_order)`). |
| `.observed_te`, `.mean_surrogate_te`, `.std_surrogate_te`, `.effective_te`, `.p_values` | `TrajectoryResult` | Device-native surrogate statistics when the pipeline selects with `SurrogateTest` and `keep_statistics=True`, else `None`. |

---

## Composable Pipeline & Functional Shortcuts

See [Composable Pipelines](pipeline.md) for the full execution-plan matrix and
fusion rules.

### `tenex.Pipeline`

```python
tenex.Pipeline(steps=())
```

Immutable workflow composing
`[Estimator?, *ScoreTransforms, Selector?, *EdgeTransforms]`.

- `pipe.run(data, ...)` is an alias for `pipe(data, ...)`.
- See [disk-backed Gaussian scores and FDR](pipeline.md#disk-backed-gaussian-scores-and-fdr)
  for `storage="mmap"`, the scratch directory and the host memory of the working blocks.
- `pipe | step` or `pipe.add(*steps)` returns a new validated `Pipeline`.
- `pipe.explain(*, device="auto", trajectory=False) -> dict` inspects the
  planned execution mode (`"native_surrogate"`,
  `"native_trajectory"`, `"native_point"`, `"native_gaussian_surrogate"`, or
  `"staged_device"`) without executing.

**Call signature:**

```text
pipe(
    data,
    *,
    variable_names=None,
    sources=None,
    trajectory=None,
    lineage=None,
    device="auto",
    keep_scores=False,
    keep_statistics=False,
    return_intermediates=False,
    profile=False,
    verbose=None,
) -> ScoreMatrix | NetworkResult
```

```python
pipe = tnx.HistogramTE(tau=1) | tnx.NetworkDeconvolution(scale=0.99) | tnx.FDR(alpha=0.01)
print(pipe.explain(device="cuda"))
res = pipe(data, device="cuda")
```

### `tenex.transfer_entropy`

```text
tenex.transfer_entropy(
    data,
    *,
    method="histogram",
    variable_names=None,
    sources=None,
    device="auto",
    profile=False,
    verbose=None,
    **kwargs,
) -> ScoreMatrix
```

Use an estimator instance as `method` or supply a name.

| Method | Estimator |
| --- | --- |
| `"histogram"` | [HistogramTE](#tenexhistogramte) |
| `"gaussian"` | [GaussianTE](#tenexgaussiante) |
| `"multivariate"` or `"multivariate_gaussian"` | [MultivariateGaussianTE](#tenexmultivariategaussiante) |
| `"multivariate_histogram"` | [MultivariateHistogramTE](#tenexmultivariatehistogramte) |

### `tenex.infer_network`

```text
tenex.infer_network(
    data,
    *,
    estimator="histogram",
    selector="fdr",
    transforms=(),
    edge_transforms=(),
    variable_names=None,
    sources=None,
    trajectory=None,
    lineage=None,
    device="auto",
    keep_scores=False,
    keep_statistics=False,
    return_intermediates=False,
    profile=False,
    verbose=None,
    estimator_kwargs=None,
    selector_kwargs=None,
) -> NetworkResult
```

This shortcut builds and runs a `Pipeline` in one call. By default it
computes histogram TE and selects edges with `FDR()`. Pass a configured
estimator or use `"histogram"` or `"gaussian"`. Selectors accept `"fdr"`,
`"surrogate_test"` or `"surrogate"`, `"trace"`, and `"point"`. Transforms
accept `"nd"` or `"deconvolution"` and `"clr"`.
With `selector="point"` and the estimator given by name without
`estimator_kwargs`, POINT runs on the data by itself with its own `tau` and
discretization (`estimator="gaussian"` or `POINT(density="gaussian")` selects
the Gaussian density). An estimator instance or `estimator_kwargs` builds
`Pipeline([estimator, POINT])`.

### `tenex.trajectory_grn`

```text
tenex.trajectory_grn(
    expression,
    trajectory,
    *,
    lineage=None,
    pipeline=None,
    variable_names=None,
    sources=None,
    device="auto",
    keep_scores=False,
    keep_statistics=False,
    profile=False,
    verbose=None,
    **options,
) -> TrajectoryResult
```

On Apple Silicon, the CPU orders cells and the histogram pipeline accepts automatic selection, CPU, Metal or a binary TE device group. CUDA runs the full pipeline on one GPU. See the [data transfers](pseudotime.md#from-pseudotime-to-a-gene-regulatory-network-on-one-gpu). When `pipeline` is omitted, defaults to `HistogramTE() | FDR()`
(accepting estimator/selector overrides in `**options`). Histogram TE provides
no analytic p-values. A pipeline with `FDR(use_p_values=True)` raises `ValueError`.

---

## Pseudotime (`tenex.pseudotime`)

See [Pseudotime Estimation](pseudotime.md) for algorithm descriptions,
numerical parity tables, and `AnnData` integration.

### `tenex.pseudotime.run`

```text
tenex.pseudotime.run(
    method,
    data,
    *,
    root=None,
    clusters=None,
    device=None,
    basis=None,
    cluster_key=None,
    input_dtype=None,
    **options,
) -> PseudotimeResult
```

| Parameter | Default | Description |
|---|---|---|
| `method` | *(required)* | `"dpt"`, `"paga"`, `"slingshot"`, or `"monocle3"`. |
| `data` | *(required)* | 2-D embedding array/tensor or `AnnData`. |
| `root` | `None` | Root cell index or `obs_names` entry (DPT/PAGA) or root cell(s) (Monocle 3). Slingshot takes `start_cluster=` in `options` instead. |
| `clusters` | `None` | Cluster labels array (or extracted from `adata.obs[cluster_key]`). Monocle 3 with clusters also needs `partitions=` in `options` unless `use_partition=False`; without both it runs `cluster_cells` first. |
| `device` | `None` | `None` runs on the device of the input (the CPU for NumPy input); `"auto"` keeps a CUDA input on its GPU and runs a CPU input on the current GPU when CUDA is available, else on the CPU. The same rule holds for every function of `tenex.pseudotime`. |
| `basis` | `None` | `adata.obsm` key (e.g., `"X_pca"`, `"X_umap"`). |
| `cluster_key` | `None` | `adata.obs` column for cluster labels. |
| `input_dtype` | `None` | Optional representation dtype (`"float32"` or `"float64"`). Monocle 3 takes `"float64"` for UMAP coordinates and both for principal components, from which its UMAP step runs first. |

### Direct Method Functions

- `tenex.pseudotime.dpt(data, root, *, n_neighbors=15, n_comps=15, n_dcs=10, device=None, random_state=0, n_threads=None, eigensolver="native", subspace_dim=None, output="torch", return_details=False, **knn_kwargs)`
- `tenex.pseudotime.paga(data, clusters, root, *, n_neighbors=15, n_comps=15, n_dcs=10, device=None, random_state=0, n_threads=None, eigensolver="native", subspace_dim=None, output="torch", return_details=False, **knn_kwargs)`
- `tenex.pseudotime.slingshot(data, clusters=<omitted>, *, start_cluster=None, end_cluster=None, cluster_names=None, approx_points=None, shrink=True, extend="y", reweight=True, reassign=True, max_iterations=15, threshold=1e-3, stretch=2.0, smoother="smoothing_spline", df=5.0, tol=1e-4, shrink_method="cosine", shrinkage_profile=None, allow_breaks=True, dist_method="slingshot", use_median=False, omega=False, omega_scale=1.5, singular_policy="reference", device=None, output="torch", return_details=False, return_result=False)`
  When you omit `clusters`, all cells form a single cluster. Explicit
  `None` is invalid. See [cluster labels](slingshot.md#labels-and-lineage-membership).
- To [start Monocle 3 from raw counts](monocle3.md#from-raw-counts-the-size-factors-and-preprocess_cds), pass `counts` and set `preprocess_options` as needed.
- `tenex.pseudotime.monocle3(embedding=None, root_cells=None, *, counts=None, preprocess_options=None, clusters=None, partitions=None, reduce_dimension=None, umap_options=None, cluster_options=None, cell_names=None, random_seed=None, rng_state=None, use_partition=True, close_loop=True, prune_graph=True, ncenter=None, minimal_branch_len=10, euclidean_distance_ratio=1.0, geodesic_distance_ratio=1/3, maxiter=10, eps=1e-5, gamma=0.5, sigma=0.01, partition_qval=0.05, device="cpu", return_details=False, neighbor_search=None, louvain_draws=True, reference=False)`. On CUDA, [`reference=True`](monocle3.md#comparing-cell-order-with-monocle-3-in-r) selects the serial UMAP layout, Annoy searches and the reference CPU arithmetic for SimplePPT. `embedding` is the UMAP coordinates or, with other than two columns (or `reduce_dimension=True`), the principal components, from which `ops.umap_embedding` runs first; without `clusters` and `partitions`, `ops.cluster_cells` runs first. `counts` (raw counts, cells x genes, mutually exclusive with `embedding`) runs the pathway from `ops.estimate_size_factors` and `ops.preprocess_cds` (with `preprocess_options`; with `{"method": "LSI"}` the UMAP step runs from the LSI matrix); `root_cells` is required.
- `tenex.pseudotime.monocle3_simpleppt_approximate(embedding, root, *, clusters=None, n_nodes=None, kmeans_iterations=100, max_iterations=10, tolerance=1e-5, gamma=0.5, sigma=0.01, device=None, output="torch", return_details=False, path="auto", tile_cells=None)`

### `PseudotimeResult`

| Attribute / Method | Description |
|---|---|
| `.method`, `.device`, `.lineages`, `.details` | Method name, device of tensors, lineage names, and optional algorithm diagnostics. |
| `.pseudotime`, `.weights` | Device-native `torch.Tensor` of pseudotime values (`(n_cells,)` or `(n_cells, n_lineages)`) and optional lineage weights. |
| `.lineage_mask(lineage)`, `.order(lineage)`, `.lineage_pseudotime(lineage)` | Device-native boolean mask, sorted cell index order, and per-lineage pseudotime tensor. `order` and `tenex.trajectory_grn` follow the rule of `load_scrna`: a cell of the lineage with a NaN pseudotime raises `ValueError`, and cells with an infinite pseudotime come last with a `UserWarning`. |
| `.to_torch()`, `.to_cupy()`, `__dlpack__()` | Zero-copy GPU interoperability. |
| `.to_numpy(dtype=None)`, `.cpu()`, `.to(device)` | Explicit host export and device transfer. |
| `.write_to_anndata(adata)` | Write pseudotime and weights into `adata.obs` / `adata.obsm`. |

### Low-Level Building Blocks (`tenex.pseudotime.ops`)

`knn`, `scanpy_neighbors`, `scanpy_n_neighbors`, `smooth_knn_dist`,
`umap_connectivities`, `transitions_sym`, `diffusion_map`,
`connected_components`, `dpt_from_diffmap`, `estimate_size_factors`,
`preprocess_cds`, `umap_embedding`, `cluster_cells`, `SizeFactors`,
`PrincipalComponents`, `LatentSemanticIndexing`, `UMAPEmbedding`,
`CellClusters`, `to_cupy`.

- `tenex.pseudotime.ops.estimate_size_factors(counts, *, round_exprs=True, method="mean-geometric-mean-total", device="cpu") -> SizeFactors`: Monocle 3 `estimate_size_factors()` of cells x genes raw counts (exact on the CPU and on a CUDA device). `SizeFactors` holds `size_factors`, `device` and `details` (`cell_totals`).
- `tenex.pseudotime.ops.preprocess_cds(counts, *, size_factors=None, method="PCA", num_dim=50, norm_method="log", use_genes=None, pseudo_count=None, scaling=True, gene_names=None, device="cpu", return_details=False) -> PrincipalComponents | LatentSemanticIndexing`: Monocle 3 `preprocess_cds(method = "PCA")` or `preprocess_cds(method = "LSI")` of cells x genes raw counts (exact on the CPU and on a CUDA device). `PrincipalComponents` holds `pca`, `svd_v`, `svd_sdev`, `svd_center`, `svd_scale`, `prop_var_expl`, `genes_kept`, `rng_state`, `converged`, `device` and `details`. `LatentSemanticIndexing` (`method="LSI"`) holds `lsi`, `svd_v`, `svd_sdev`, `col_sums`, `row_sums`, `num_cols`, `scale_factor`, `genes_kept`, `rng_state`, `converged`, `device` and `details`. See [Pseudotime](monocle3.md#from-raw-counts-the-size-factors-and-preprocess_cds).

- `tenex.pseudotime.ops.umap_embedding(pcs, *, n_neighbors=15, n_trees=50, search_k=None, seed=2016, n_epochs=None, dtype="float64", device="cpu", neighbor_search=None, layout=None, return_details=False) -> UMAPEmbedding`: Monocle 3 `reduce_dimension(reduction_method = "UMAP")` with its defaults (exact on the CPU). `UMAPEmbedding` holds `embedding`, `rng_state`, `start`, `device` and `details`.
- `tenex.pseudotime.ops.cluster_cells(embedding, *, k=20, resolution=1e-4, num_iter=2, random_seed=42, partition_qval=0.05, device="cpu", neighbor_search=None, return_details=False) -> CellClusters`: Monocle 3 `cluster_cells()` with its defaults (exact on the CPU). `CellClusters` holds one-based `clusters` and `partitions`, `n_clusters`, `n_partitions`, `modularity`, `device` and `details`.
- `neighbor_search` (`None`, `"annoy"` or `"exact"`) and `layout` (`None`, `"serial"` or `"parallel"`) choose the CUDA path options; `"exact"` and `"parallel"` raise `ValueError` on the CPU. See [Pseudotime](monocle3.md#from-principal-components-the-umap-step-and-cluster_cells).

---

## Kernels (`tenex.kernels`)

See [Kernels](kernels.md) for architecture details and how to register custom
kernels.

| Symbol | Signature | Description |
|---|---|---|
| `tenex.kernels.TEKernel` | `class TEKernel(ABC)` | Abstract base class for custom TE compute kernels. |
| `tenex.kernels.register` | `register(kernel: TEKernel) -> TEKernel` | Add a kernel instance to the registry and return it. |
| `tenex.kernels.registered_kernels` | `registered_kernels() -> list[TEKernel]` | Priority-ordered kernel list (`GEMM-B2`, `Full-SMEM`, `Adaptive-SMEM`, `CPU-Kernel`, `Scatter-Add`). |
| `tenex.kernels.get_kernel` | `get_kernel(name: str) -> TEKernel` | Case-insensitive kernel lookup by name. |
| `tenex.kernels.select_kernel` | `select_kernel(bin_max_alg, on_cuda, smem_optin, smem_bytes, n_bins, source_filter, exclude=None) -> TEKernel` | Deterministic kernel selector matching the runtime contract. |
| `tenex.kernels.component_exclusions` | `component_exclusions(n_components, exclude=None) -> set[str] \| None` | `exclude` plus every kernel whose `supports_components(n_components)` is false (GEMM-B2 for `K > 1`), for `select_kernel(..., exclude=...)`. |
