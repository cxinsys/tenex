# Computing Transfer Entropy

This page covers the workflow most users run every day. It loads a dataset,
computes the pairwise transfer-entropy (TE) matrix, and inspects or saves it.
Later examples assume the indicated inputs and device are available.

## The basic workflow

```python
import tenex as tnx

# 1. Load and align the data (filter by branch, order by pseudotime).
data = tnx.io.load_scrna(
    expression="expression_data.csv",
    pseudotime="pseudotime.txt",
    branch="branch.txt",
)

# 2. Compute the n x n TE matrix. The kernel and device are chosen automatically.
te = tnx.HistogramTE(tau=1, binning="FSBW-L")
scores = te(data, device="auto")

# 3. Use the device-native ScoreMatrix (torch.Tensor on scores.device).
print(scores.shape, scores.device, scores.kernel)
te_numpy = scores.matrix_numpy()       # explicit host NumPy copy when needed
```

`scores` is a device-native `ScoreMatrix`. Its `.matrix` is a `torch.Tensor`
on `.device` (`cuda:0` or `cpu`), and it carries the discretized bins and
metadata that downstream transforms and selectors reuse without host copies.

## What `HistogramTE` does

A single call runs the whole estimation pipeline:

1. **Discretization and dense remapping.** Continuous expression is binned with
   the bandwidth-based FSBW-L scheme, then the used bins of each gene are
   renumbered to consecutive integers. The largest count across genes is
   `scores.bin_max_alg`. The largest count in the TE computation, after
   coarsening or a bin limit, is `scores.bin_max`.
2. **Kernel selection.** TENEX picks the fastest CUDA kernel that fits the data
   and the device, or the native C++ CPU kernel when running on CPU. The choice
   is deterministic and reported as `scores.kernel`. See
   [Kernels and Performance](kernels.md).
3. **TE computation.** The kernel counts the joint histograms and evaluates the
   TE formula for every ordered gene pair.

These stages run by default in one native call (`backend="auto"` → `"native"`):
C++/CUDA on a GPU, and C++ on the CPU for FSBW-L binning. `scores.backend`
reports which implementation ran. See
[Choosing the backend](#choosing-the-backend).

You do not need to configure any of this for a normal run. The options below are
there when you want to control the device, the lag, or the output.

## Device-resident end-to-end execution

On CUDA, `HistogramTE` keeps its outputs in device memory: `scores.matrix` and
`scores.bins` are CUDA `torch.Tensor` objects, and no host copy is performed
unless you call `.to_numpy()`, `.matrix_numpy()`, or `.cpu()`. With fewer
sources than genes the result holds only the computed pair values (`4 * s * (n - 1)`
bytes) and materializes the full `(n, n)` tensor on the GPU only when `.matrix`
is accessed. `FDR(scores)` reads those pair values in place on the GPU:

```python
scores = tnx.HistogramTE(tau=1)(data, device="cuda")   # TE matrix and bins on GPU
res = tnx.FDR(alpha=0.01, dpi_trim=True)(scores)       # thresholded in place on GPU
te_np = scores.matrix_numpy()                          # explicit host copy, only when needed
```

`Pipeline` chains estimation, optional transforms, and selection into a single
native GPU workflow with zero intermediate host copies:

```python
net = (tnx.HistogramTE(tau=1) | tnx.FDR(alpha=0.01, dpi_trim=True))(data, device="cuda")
src, tgt = net.grn.pairs[:, 0], net.grn.pairs[:, 1]    # CUDA int64 tensors

test = (
    tnx.HistogramTE(tau=1)
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
)(data, device="cuda", keep_statistics=True)
effective_te = test.grn.edge_scores                     # CUDA float32 tensor
p = test.p_values                                       # (n, n) CUDA tensor
```

Both produce the exact same edges bit for bit as the established reference path.
The native entries return unused PyTorch cache blocks to the device before
planning memory from free VRAM, and restore the caller's current device
afterwards.

This is a native pipeline rather than one monolithic kernel: global operations
such as sorting and BH correction require synchronization between kernel
launches. Runs without coarsening (TENEX-NC) use shared-memory histograms where
they fit and route only oversized gene pairs through a batched global-memory
histogram kernel. The `"torch"` backend of `HistogramTE` remains the reference
implementation. For every supported native configuration, the final bins, TE
matrix, statistical outputs, selected edge pairs, and selected-edge values
match the established path bit for bit.

For the pooled empirical null, raw surrogate TE values remain in CUDA memory
when they fit, and otherwise stream through planned tiles. The native backend
standardizes and sorts one sparsity stratum at a time; strata exceeding one
radix-sort call are split into sorted chunks whose exceedance counts are
summed, producing the exact same empirical p-values.

## Choosing the device

All TENEX estimators, transforms, selectors, pipelines, and pseudotime entry
points use a single `device` parameter:

- `"auto"` / `None` *(default)*: stays on the input's CUDA device if input is
  already on CUDA; otherwise selects the current default CUDA GPU (single GPU)
  if available, or `"cpu"` otherwise.
- `"cpu"`: force CPU execution.
- `"cuda"` / `"cuda:i"` / `i` (`int`): specific single CUDA GPU.
- `[0, 1]` / `"cuda:all"`: explicit multi-GPU execution.

Running a small CPU-originated dataset on CUDA emits a one-time
`tnx.SmallDataCUDAWarning` advising that `device="cpu"` may be faster, without
ever switching devices automatically.

```python
te = tnx.HistogramTE(tau=1, coarsening=False)

# Single GPU (GPU 0)
scores = te(data, device=0)

# Several specific GPUs (work is split across them)
scores = te(data, device=[0, 1, 2, 3])

# All available GPUs
scores = te(data, device="cuda:all")

# CPU only
scores = te(data, device="cpu")
```

## Choosing the backend

`backend` selects the implementation of `HistogramTE`, independently of the device:

```python
# One native call (the default)
scores = tnx.HistogramTE(backend="native")(data, device="cuda")

# Stage-by-stage execution from Python, for explicit kernel selection
scores = tnx.HistogramTE(backend="torch", kernel="Full-SMEM")(data, device="cuda")
```

- `"native"` runs discretization, dense remapping, coarsening, the TE
  computation, and the assembly of the matrix in one C++/CUDA call. On the CPU
  it runs FSBW-L binning, dense remapping, merge to `bin_max_fix`, CPU-Kernel
  TE, and assembly in one C++ call, matching `"torch"` bit for bit.
- `"torch"` runs the stages one by one from Python with PyTorch tensors
  between them. It is required for `kernel`, `binning_backend="numpy"` and
  `binarization_backend`, and on the CPU for binarization and binning methods
  other than FSBW-L.
- `"auto"` (the default) is `"native"`. One of these settings with `"auto"` or
  `"native"` raises `ValueError` that names it; give `backend="torch"` to run it.

The selection is made before the computation. A failure of the selected backend
raises an error and is never retried on the other backend. Both backends return
identical matrices and bins bit for bit, so `SurrogateTest` and `TRACE` work on
either result.

`scores.backend_reason` records why `"torch"` ran (or `None` for `"native"`).
On GPUs with different shared-memory sizes, the native backend merges the bins
of every GPU to the limit of the smallest one, as `"torch"` does.

For large datasets, multiple GPUs shorten the compute phase roughly linearly.

## Setting the time lag

The lag `tau` controls how far ahead the future of a gene is read. The default
of `1` matches FastTENET:

```python
scores = tnx.HistogramTE(tau=2)(data, device="cuda")
```

## Gaussian transfer entropy

`tnx.GaussianTE` computes the TE of a linear Gaussian model from continuous
values instead of histogram bins. It equals Granger causality divided by
`2 ln 2`, in bits:

```
TE(y -> x) = -0.5 log2(1 - r^2)
```

where `r` is the partial correlation of `x(t + tau)` and `y(t)` given the own
lags `x(t), ..., x(t - history + 1)` and the optional conditions at `t + tau`
and `t`. Samples are pooled over segments (for example the time series of
individual cells), a lag pair never crosses a segment boundary, and every
variable is standardized within each segment by default.

On the CPU the TE, partial correlation and p-value of each pair use their own
logarithm, exponential and complementary error function, built from float64
additions, multiplications and divisions in a fixed order (within one unit in
the last place of the exact values). The CPU results are therefore the same
bits on every host, whatever its C library or instruction set (see
[Reproducibility across devices](#reproducibility-across-devices)).

On the CPU a call plans its host memory before any work. The plan counts the
float64 copies of the input, the native work space of a block of targets, the
float64 outputs, the requested outputs, and the least blocks of the later steps.
The later steps are the exact test of pairs with `|r| = 1`, the analytic
p-values and the heavy-tail rule. Each of them sizes its blocks to the memory
available when it runs, so on a host with more room its blocks, and the peak of
the call, grow beyond the plan while they stay within the memory that was
available. The plan is the least requirement of the call. When the host cannot
hold a block of 256 targets, the call takes the largest block that it holds.
When it cannot hold a block of one target, the call raises `ValueError` before
any work. The block changes no value.

On a GPU a call plans its host memory before any work as well. The plan counts
the copy of an input that is not float32 or float64 in C order, the copies of
the conditions, the host outputs (when they do not stay on the device) and the
least parts of the steps. These are two page-locked staging pieces of one row
on each GPU and one page-locked result piece for the writes to host outputs,
the host copy of one row of the exact test of pairs with `|r| = 1`, the
smallest blocks of the analytic p-values, and the heavy-tail rule with its bound
over 1024 x 1024 cells of factors (up to 160 MB). The plan also counts the
kernels that cuBLAS may load after the checks for the shapes of the products of
the call, from the measured bounds of each GEMM path and level (see below).
When the host cannot hold the plan, the call raises `ValueError` before any
work. While the call runs, those kernels and the outputs that the writes have
not reached yet count as taken when the staging and result pieces are sized
(each piece a power of two bytes, the size that the page-locked allocator of
PyTorch takes). The pieces that a call keeps for the next calls go back to the
system before the later steps when those steps need the memory.

The first call of a route in a process keeps host memory for the rest of the
process. On the CPU these are the modules it imports and the extensions it
loads. On a GPU they are mostly the kernels of PyTorch, cuBLAS and the TENEX
extensions, which the CUDA driver loads at their first launch. So before its
first memory check, a call runs its route once on a small input of its own: 8
variables of independent values at the sample count and segment starts of the
call, centered within each segment, with the device, the input type, the
outputs and the options that choose the kernels. Every GEMM path resolves this
input at its level, whatever the segments and their standardization. The exact
test of pairs with `|r| = 1` then runs on a second small input with a constant
variable and a copy of another variable at the lag of the call, so that the
filter finds a degenerate pair and decides it. On a GPU the steps of that
filter are kernels of the TENEX extension with exact integer arithmetic (the
residues, the projections, the null spaces and the determinants of the pairs),
so cuBLAS picks no kernel for them. Every check reads the available memory
with that runtime already in place. Nothing of the small inputs reaches the
caller: their notes are not issued. A small input that fails leaves its route
uninitialized (a later call runs it again), and the plans of the call then
count the bound of that runtime as taken.

Before the runtime of a route is loaded, on a GPU or on the CPU, a call checks
the available host memory against an upper bound of that runtime and raises
`ValueError` when the host cannot hold it. The bounds are measured readings
in the state of a first call: an empty kernel cache of the CUDA driver (the
kernels that the libraries hold as PTX are compiled at their first launch)
and, for the probes of the GEMM paths, no probe file in the cache folder of
TENEX. Each part is the largest reading over many option sets (outputs,
conditions, lags, segments, input layouts and types, every GEMM path at every
level, three processes or more each) plus the largest range of the readings
of one set between processes on that build and GPU. The parts are the first
route of a process, the probes of the GEMM paths (counted when the process
holds no probes of the device and no fresh probe file of it exists, as after
an installation or an upgrade, on a new GPU model or driver, or with a cache
folder that cannot be written), a route on a further GPU and a later route,
with terms for the samples and conditions of the small inputs, and the
kernels of the shapes of each GEMM path family. The small inputs of a route
check no plan of their own, since its bound counts them. They were measured
for the builds pt215cu132, pt212cu132 and pt211cu128 (the wheels of the
release workflow) on an RTX PRO 6000 Blackwell Max-Q (compute capability
12.0), a GeForce RTX 4090 (8.9) and a GeForce RTX 2080 Ti (7.5). There the
first GPU route of a process read 0.52 to 1.67 GB of host memory with the
probe file present and up to 2.01 GB without it (the most on the RTX PRO
6000, whose kernel cache varies by up to about 140 MB between processes of
the same options), a later route up to 0.45 GB, the kernels of the shapes of
a call up to 80 MB, and the first CPU route up to 63 MB. A build
or a GPU architecture without a reading takes the largest value of each part
over these readings. The exact test of a call copies the rows of its blocks
into memory of their own, which goes back to the system after each block.

```python
# X: cells x time points x genes
# total_counts: cells x time points, total counts (UMIs) of each cell over all genes
gte = tnx.GaussianTE(
    tau=20,                          # lag in time steps
    history=1,                       # own lags of the target
    conditions="log_total_counts",   # removes the factor shared by every gene of a cell
)
scores = gte(
    X,
    variable_names=genes,
    sources=tfs,
    total_counts=total_counts,
    device="cuda",
)
scores.matrix                        # TE(i -> j) as CUDA torch.Tensor
scores.partial_correlation, scores.p_values
```

The segments follow from the shape of `X`. Other forms of the same data:

```python
# cells joined in one samples x genes matrix, with a cell label for each row
scores = tnx.GaussianTE(
    tau=20, segment_ids=cell_id, conditions=log_total_counts,
)(M, variable_names=genes, layout="samples_first", device="cuda")

# one series for each cell, of any lengths
scores = tnx.GaussianTE(tau=20)([X_cell1, X_cell2, X_cell3], variable_names=genes, device="cuda")

# several named conditions
scores = tnx.GaussianTE(
    tau=20, conditions={"log_total_counts": "auto", "cycle": cycle_score},
)(X, variable_names=genes, total_counts=total_counts, device="cuda")
```

### Total counts

`conditions="log_total_counts"` asks TENEX for `log(1 + n)` of the total
counts `n` (UMIs) of each sample over all genes. The counts are summed in
int64, which is exact and independent of the order of the sums. The sums are
converted to float64, and the logarithm uses only IEEE basic operations
(`+`, `-`, `*` and `/`, each rounded once, and the exact `np.frexp`). The
values are therefore the same bits on every machine. They equal
`tnx.log_total_counts(...)` of the same counts bit for bit, and so do the TE
results of the two forms. TENEX takes the counts from the first source that
applies:

1. `total_counts=` on `ExpressionData` or the `GaussianTE(...)` call, in sample order.
2. An `AnnData` given as `data`:
   - `adata.obs["total_counts"]` (`scanpy.pp.calculate_qc_metrics`)
   - `adata.obs["nCount_RNA"]` (objects converted from Seurat)
   - the row sums of `adata.layers["counts"]`, `adata.raw.X`, and `adata.X`
     when holding non-negative integers (non-integer layers are skipped with a warning).
3. The expression data itself when it holds non-negative integer counts.

A sum over only the provided variables issues a warning unless
`total_counts_over_given_genes=True`. When no source applies, an error is
raised listing how to provide total counts. The resolved source is recorded in
`scores.condition_sources` and printed when `verbose=True`.

```python
# an AnnData with log-normalized X and the raw counts summed by scanpy.pp.calculate_qc_metrics
# (adata.obs["total_counts"]), its cells taken in pseudotime order
order = np.argsort(adata.obs["dpt_pseudotime"].to_numpy(), kind="stable")
ordered = adata[order]
scores = tnx.GaussianTE(conditions="log_total_counts")(ordered, device="cuda")
scores.condition_sources       # {"log_total_counts": "adata.obs['total_counts']"}

# the same values as an explicit array of the same cells
X = np.asarray(ordered.X, dtype=np.float32).T        # genes x cells
genes = list(ordered.var_names)
scores = tnx.GaussianTE(
    conditions={"log_total_counts": tnx.log_total_counts(ordered.obs["total_counts"].to_numpy())}
)(X, variable_names=genes, device="cuda")
```

The logarithm writes `1 + n = m 2^k` with `m` in `[sqrt(2)/2, sqrt(2))` and
`f = m - 1`, and takes `log(1 + n) = k ln 2 + 2 atanh(f / (2 + f))`. The
series of `atanh` runs to the power 21, and `ln 2` is split in two parts so
that `k ln 2` keeps its accuracy. `1 + n` is exact for integers below `2^53`,
and a correction term covers the rounding of `1 + x` for other values. The
error against mpmath (160 bits) is at most 0.592 ulp over 5.6 million
integers, and at most 0.765 ulp over 262,144 random non-integers.

The total counts must follow the samples of the data. `tnx.io.load_scrna(..., total_counts=...)`
filters and orders the counts with the expression columns and attaches them on
the returned `ExpressionData.total_counts`, which `GaussianTE` reads
automatically.

### Multivariate Gaussian transfer entropy

The mGTE estimator, `tnx.MultivariateGaussianTE`, takes a contiguous count
array or CUDA tensor of shape `(cells, time, genes)`. Each cell is a separate
series. For each target it fits its current expression, every candidate TF
other than itself, and optional expression PCs to predict the target's future
expression. The score of a TF is its Gaussian conditional TE given the other
predictors at the current time.

```python
mv = tnx.MultivariateGaussianTE(
    tau=4, half_life=24.0, n_components=20, burn_in=48, deconvolve=True, p_values=True,
)
fit = mv(counts, sources=tf_indices, device=0)  # integer indices into the gene axis
fit.matrix               # conditional Gaussian TE in bits, CUDA tensor (n_sources, n_genes)
fit.partial_correlation  # signed partial correlation tensor on CUDA
fit.p_values             # two-sided float64 p-values on CUDA (when p_values=True)
fit.deconvolved          # directed ND of absolute partial correlations on CUDA
net = tnx.FDR(alpha=0.01, dpi_trim=False, use_p_values=True)(fit)
```

#### Analytic p-values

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

In 0.2.1, the CUDA extension fits the regression in float64 and evaluates
the two-sided t tail with the routine used by `GaussianTE`.
Version 0.2.0 evaluates the t tail with SciPy on the CPU.
Both versions return float64 p-values on the selected GPU. See
[analytic selection](inference.md#analytic-p-values) for how to select edges.

#### Precision and memory

The default score computation uses float32 matrix products over fixed
blocks and accumulates them in float64. It retries poorly conditioned fits
in exact form. With the default `gemm_precision="float64"`, set
`exact_form=True` to use integer sums of digit products for reproducible
scores across GPU models. Explicit `gemm_precision="float32"` keeps
regression products in float32 even with `exact_form=True`. Poorly
conditioned fits in that mode raise an error. `output_dtype` controls
storage separately.

The default regression partitions the input into segments of 16,384 lagged
rows and splits wide inputs into column tiles. Available memory and
`batch_cells` affect how many segments run together. They leave product
shapes unchanged on a given GPU model.

With the 0.2.0 wheels, keep `batch_cells` fixed when comparing p-values.
From 0.2.1, the native test sums rows within each cell and then sums across
cells in input order. Changing available memory or `batch_cells` changes how much
work runs together while preserving this order, so the p-values have the
same bits for every `batch_cells`, free memory and GPU model. TENEX checks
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

#### Preprocessing and outputs

Passing a half-life applies exponential accumulation to the TF counts before
taking `log1p` and standardizing, with a fresh filter for each cell. The fit
excludes predictor times before `burn_in` and never forms a pair across cells.
PCA uses at most 50,000 rows selected with seed 0 by default. The optional
`pca_sample_indices` parameter pins the flattened row indices.

The CUDA extension computes the preprocessing, PCA, cross products and
regressions, and optional deconvolution. Only the final matrices are exposed
as GPU tensors. Host counts are uploaded in cell batches, and a CUDA input
from PyTorch, CuPy or another DLPack producer is read in place. The accepted
input dtypes are signed integers through int64, uint8, uint16, uint32,
float32 and float64. Host inputs are uploaded in their original dtype.
The TE and partial correlation outputs are float32 by default and support
`output_dtype="float64"`. The optional ND output is float32. Set `nd_scale`
strictly between zero and one to control the strength of the correction.
It defaults to `0.99`.
`torch.from_dlpack(fit)` and
`cupy.from_dlpack(fit)` share the TF-by-gene TE matrix on CUDA. Pass a result
attribute such as `fit.deconvolved` to share that matrix instead.

PCA accumulates the covariance over cell batches, with one batch of sampled
rows in device memory at a time. Deconvolution solves a system of size equal
to the number of candidate TFs.
The combined number of TFs, PCs, and the target's current value can be at
most 72.

### Multivariate histogram transfer entropy

The mHTE estimator, `tnx.MultivariateHistogramTE`, computes conditional
histogram TE on 3-D `(cells, time, genes)` count series on either CUDA or CPU.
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
fit = mvhte(counts, sources=tf_indices, device="auto")
fit.matrix   # conditional histogram TE in bits (n_sources, n_genes)
fit.clr      # CLR-normalized score matrix (when clr=True)
```

Setting `conditioning="target"` evaluates pairwise histogram TE (`TNX-HTE`) on
the exact same aligned rows, while `target_form="level"` predicts $y_g(t+\tau)$
instead of the change $y_g(t+\tau) - y_g(t)$.

### Lags

`history` sets the number of own lags of the target and `history_step` their
spacing, so that the conditioning set can reach as far back as the lag
itself. `source_lags` enters several lags of the source as one block:

```python
scores = tnx.GaussianTE(tau=20, history=3, history_step=10)(data, device="cuda")
scores = tnx.GaussianTE(tau=20, source_lags=(10, 20, 30))(data, device="cuda")
```

### GEMM path and precision

On a GPU the products of the sources and the targets dominate the time of
all-pairs problems. They run on int8 tensor cores by default (`gemm_path="int8"`,
on every GPU of the Turing generation or newer after a short accuracy probe on
first use): the values are rounded to integers, the products are computed modulo
small primes with exact integer sums, and the exact integer result is rebuilt by
the Chinese remainder theorem. The sums are exact, so the int8 path gives the
same bits on every GPU model, GPU count and memory bound.

`gemm_path="auto"` (the default) takes this path at every precision level wherever
int8 tensor cores pass the probe. Without them, as on Volta, it takes `"fp64"`,
and `"fp32"` or `"fp16"` below the float64 level. The rule reads only the
precision level and the GPU model (its architecture and the accuracy probe). It
never reads a measured rate or the load, so the same input takes the same path
and gives the same bits in every process and under any load. cuBLAS float64
(`"fp64"`), the FP64 emulation of cuBLAS 13 (`"fp64_emulated"`), the int8 slices
(`"int8_slices"`), `"fp32"` and `"fp16"` run only on request. Their last bits can
differ between GPU models. Measured rates (cached under `$XDG_CACHE_HOME/tenex`, by default `~/.cache/tenex`) choose only the GPU count and the split of a call, which change
no bit. `result.path_choice` shows the path, the reason and the arguments that
give the same bits again (`"pinned"`).

The rule follows the GEMM rates measured on an RTX 2080 Ti, an RTX 4090 and an
RTX PRO 6000 without other processes. The int8 path of each level was the
fastest path of the level, or within 10% of it, for blocks of 512 sources on
all three GPUs. Its rates were 1.2 to 4.7 times those of the int8 slices and of
cuBLAS at float64 and float32. FP16 was within 10% at float16. Only blocks of 32
sources on the RTX PRO 6000 ran faster on the slices (1.2 times at float64 and
1.7 times at float32), where the products take a small share of a call.

`gemm_precision` sets the accuracy of these products; every other moment stays
in float64, and `"auto"` never lowers the level. Maximum difference of the
partial correlation from a float64 GEMM on the CeNGEN matrix (300 sources, all
targets) and time of all pairs (22,469 genes, 100,955 cells) on RTX PRO 6000
GPUs with the default `gemm_path="auto"`:

| `gemm_precision` | Dense path | Max difference | All pairs, 1 GPU | All pairs, 3 GPUs |
|---|---|---|---|---|
| `"float64"` | int8, 16 moduli | 1.8e-13 (the rounding of the float64 GEMM itself) | 4.7 s | 2.8 s |
| `"float32"` | int8, 8 moduli | 2.7e-6 | 3.8 s | 2.5 s |
| `"float16"` | int8, 7 moduli | 4.4e-5 | not measured | not measured |

At `"float16"` the int8 path takes 7 moduli, the fewest that meet the limit of the
level (1e-4) on CeNGEN. 6 moduli reach 7.0e-4 there, and FP16 tensor cores
(`gemm_path="fp16"`, on request) 1.6e-4.

At `"float64"` and `"float32"`, 18,386 of the 22,469 sources of CeNGEN take the
sparse path (see [Sparse data](#sparse-data)); without it the same calls take
9.6 s and 5.5 s on one GPU.

```python
scores = tnx.GaussianTE()(data, device="cuda")                               # float64, int8
scores = tnx.GaussianTE(gemm_precision="float32")(data, device="cuda")       # faster products
scores = tnx.GaussianTE(gemm_path="fp64")(data, device="cuda")               # cuBLAS float64
```

Below `"float64"`, a call of at least 1e13 source rows x variables x samples
first checks its path on a fixed sample of its own data against the float64 int8
path and raises an error when the partial correlation differs by more than the
limit of the level. Whether the check runs, and its result, depend only on the
data and the arguments.

`gemm_precision` also takes the NumPy names `"half"`, `"single"` and `"double"`
and the float types of NumPy and PyTorch, which are resolved once at the call to
the level name:

| Level | Accepted values |
|---|---|
| `"float64"` | `"double"`, `np.float64`, `np.dtype("float64")`, `torch.float64`, `torch.double`, `float` |
| `"float32"` | `"single"`, `np.float32`, `np.dtype("float32")`, `torch.float32`, `torch.float` |
| `"float16"` | `"half"`, `np.float16`, `np.dtype("float16")`, `torch.float16`, `torch.half` |

Strings are case-insensitive and stripped of surrounding spaces. The string
`"float"` raises a `ValueError` because it is ambiguous (`torch.float` is
float32 and the NumPy `float` is float64). bfloat16 and other types raise one
too. `result.kernel` and `result.path_choice["precision"]` hold the level name.
The two arguments are different. `gemm_precision="float64"` sets the accuracy
level, whereas `gemm_path="fp64"` selects the cuBLAS float64 path.

`gemm_path="int8_slices"` keeps the 7-bit slices of earlier builds for
reproducing their results.

### Sparse data

Snapshot single-cell data are mostly zeros. With `gemm_path="auto"`, a source
whose products touch few nonzero entries is summed over its nonzero samples
only, from compressed (CSR) copies of the data on the GPU. The compressed copy
is built once on the host by several threads and copied to every GPU, which
makes its second copy itself. Zeros still count as
samples, so the estimator is the same as on the dense path; the two differ only
in float64 rounding (at most 5.5e-15 in partial correlation with one segment and
5e-14 with several standardized segments in our tests). Each
output value is one chain of fused multiply-adds over the samples in a fixed
order, so the sparse path gives the same bits on every GPU model and GPU count.

A source takes the sparse path when the entries its products touch are at most
0.001 of the dense work at `"float64"` and `"float32"` and 0.0005 at
`"float16"`, whose dense products are faster. The rule reads only the data and `gemm_precision`, never the GPU
count or memory, so every machine takes the same paths. The rows that stay
dense get their own GPU count and split. The sparse path covers own lags
(`history`, `history_step`), source lags, conditions and segments, every shape
of the dense path. With several standardized segments, each value is divided by the
standard deviation of its segment (zeros stay zeros), and the segment means
enter through sums over the segments where a variable has nonzero values. Their
cost counts in the rule, so data with many short segments stay dense. Data
whose CSR copies would exceed 4 GiB stay dense. CSR copies above half of the
memory bound of the GPU go to the GPU piece by piece (blocks of targets and
groups of sources), which takes more time and gives the same bits. The sources that took the
sparse path appear in `result.kernel` (for example `/sparse-18386of22469`) and
in `result.path_choice["sparse"]`, whose `"mask"` marks them among the sources. The rows of the other sources and of the
targets are then made on the GPU from the compressed copy that the sparse path
keeps there, instead of being copied from the host input once for each block.
They have the same values. Data with NaN, infinite or -0.0 values and several
standardized segments copy them from the host. The rule applies with any
`gemm_path`. `sparse=False` turns the sparse path off, and the dense results
then differ in their last bits. `sparse=True` sums every source over its
nonzero samples.

### Approximations and pinned settings

Every element of a Gaussian call that rounds values or that changes the last bits
by an automatic choice is controlled by a parameter of `GaussianTE`. The automatic choices
follow fixed rules of the data, the arguments and the GPU model, never of the
load or of a measured time.

| Element | Argument | Default (`"auto"` rule) | Same bits on every GPU |
|---|---|---|---|
| Accuracy level of the products | `gemm_precision` | `"float64"` | yes |
| GEMM path | `gemm_path` | `"int8"` where int8 tensor cores exist | `"int8"`, `"int8_slices"` |
| Integer rounding and moduli of the int8 path | `gemm_precision` | 16, 8 and 7 moduli at float64, float32 and float16 | yes |
| Sparse route (sums over nonzero samples) | `sparse` | `"auto"`, a rule of the data sparsity and the level | yes |
| Target tile | `target_tile` | from the number of variables | changes bits on the float paths only |
| Standardization within segments | `segment_standardize` | `True` | yes |

GPU count, split, memory bound, blocks, steps and the tiles of the integer
products change no bit. `result.path_choice["pinned"]` holds the arguments that
reproduce the bits of a call on the same input. The pinned exact configuration
gives the same bits on every GPU model, GPU count and host:

```python
# the default: the rules above (the int8 path, the sparse route by the data)
scores = tnx.GaussianTE()(data, device="cuda")
# the same configuration, pinned (as scores.path_choice["pinned"] shows it)
scores = tnx.GaussianTE(gemm_precision="float64", gemm_path="int8", sparse="auto")(data, device="cuda")
# exact without the sparse route: every source on the int8 path
scores = tnx.GaussianTE(gemm_precision="float64", gemm_path="int8", sparse=False)(data, device="cuda")
# GPU-model-dependent last bits, on request only
scores = tnx.GaussianTE(gemm_path="fp64", target_tile=256)(data, device="cuda")
```

### Memory and GPUs

The work is split automatically into sample chunks and target and source tiles
based on available device memory, so memory usage on each GPU stays bounded and
the result does not depend on GPU memory or GPU count:

```python
scores = tnx.GaussianTE()(data, device=[0, 1, 2])
```

A call takes a block of sources and, as a rule, every target. Within each chunk the
targets go to the GPU in steps of at most 2,048 targets (whole target tiles). The
sources of the chunk are copied and converted once, and the targets step by step.
So the chunk buffers grow with a step and not with all targets. A smaller bound
splits the sources into more blocks of equal size, each of which passes over
every target once per chunk, or takes smaller steps. The step changes no value.
For CeNGEN (22,469 genes, 100,955 cells, 4,083 sources on the dense path) an
RTX 2080 Ti runs 2 calls instead of 30, an RTX 4090 1 call instead of 8, and an
RTX PRO 6000 uses 13 GB instead of 66 GB for its call.

The int8 GEMM paths (`"crt"` and `"ozaki"`) make their exact integer products
for every source of a block at once when they fit the memory bound, and for
1,024 sources at a time when the bound requires it. The tiled workspace grows
with the targets of a block and not with its pairs: with history 1 and 4,096
genes, a block needs 40 bytes per pair on the CRT path instead of 114, and 54 on
the Ozaki path instead of 79 (RTX 2080 Ti). The memory model of the blocks
counts these tiles and the outputs that a call builds, so a memory bound fits
larger blocks with the same values.

On a GPU `GaussianTE` keeps the TE (float32), the partial correlation and the
p-value (float64) on the first GPU of the call when they take at most a quarter
of its memory bound. `scores.matrix`, `scores.partial_correlation` and
`scores.p_values` are then CUDA `torch.Tensor`s (use `.to_numpy()` or
`.matrix_numpy()` to copy them to the host). The blocks of
the other GPUs reach it through page-locked host memory.

On the host, the result arrays dominate the memory of all-pairs problems.
Each GPU copies a large result block to page-locked pieces and goes on, while
eight host threads of the process write the pieces into the result arrays
(writing new arrays costs page faults, which several threads share); a block of
at most 4 MB is written directly. `outputs=("te",)` returns the TE matrix only and skips the partial correlation
and the p-value (for CeNGEN, 22,469 genes, the peak drops from about 22 GB to
about 14 GB). The GPUs then compute and keep only the TE, in float32 (4 bytes
per pair instead of 24 for three float64 outputs), with the same values:

```python
scores = tnx.GaussianTE(outputs=("te",))(data, device="cuda")
```

With `gemm_path="auto"`, the GEMM path is chosen from the rates measured on one
GPU, so the same call takes the same path and gives the same bits on one or
several GPUs. The calibration then chooses only the GPU count and the split:
target and source blocks for many sources, sample chunks for few sources and
many samples. Samples-first input prefers the sample split, since a block
split copies the whole input to each GPU. A call predicted to take less than
10 ms stays on one GPU. `target_tile` sets the targets of a target tile (a multiple of 64); a
non-default tile can change the last bits on the `"fp64"` and
`"fp64_emulated"` paths only.

### Surrogate test of the Gaussian TE

The p-value of `GaussianTE` is the chi-square test of the partial correlation
with one sample for each time step. It assumes independent samples. Cells
ordered along a pseudotime and time series are autocorrelated, so their samples
carry less information than as many independent ones, and these p-values are
too small. Composing `GaussianTE | SurrogateTest` measures the empirical null
distribution on the data instead:

```python
pipe = (
    tnx.GaussianTE(tau=1, history=1, conditions="log_total_counts")
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
)
net = pipe(adata, device="cuda", keep_scores=True, keep_statistics=True)
net.grn            # device-native GRN: BH-adjusted p < alpha and positive effective TE
net.p_values       # (n, n) CUDA float32 p-values, 1 outside tested pairs
net.effective_te   # observed TE minus mean surrogate TE (CUDA tensor)
net.scores         # ScoreMatrix of GaussianTE (TE matrix only, .p_values and .partial_correlation are None)
```

Every option of `GaussianTE` applies (`tau`, `history`, `history_step`,
`source_lags`, `conditions`, `segments`, `segment_ids`, `segment_standardize`,
`gemm_path`, `gemm_precision`, `sparse`, `target_tile`). `SurrogateTest`
contributes `alpha`, `n_surrogates`, `seed`, `shuffle`, `p_method`, `n_strata`,
`min_distinct`, and `shift_targets`; `net.plan` records what ran.

- **Surrogates.** A surrogate replaces the series of a variable, within each
  segment, by a window of the segment length taken from the mirrored segment
  `[x, reversed(x)]` at a random offset in `[ceil(0.1 L), floor(1.9 L)]`
  (`shuffle="mirror"`, default), or by a circular shift with an offset
  in `[ceil(0.1 L), floor(0.9 L)]` (`"circular"`), and standardizes it again
  within the segment. The TE of a surrogate is the TE of `GaussianTE` on the
  replaced series: the same samples, centering, own lags, conditions and
  source lags, so a lag pair never crosses a segment boundary.
- **Which variables are shifted** (`shift_targets`). Without conditions
  (`shift_targets=None`, default), every variable is shifted with its own
  offset, the source and the target with its own lags, as in the histogram
  surrogate test. With conditions only the source is shifted, because the
  conditions (for example the log total counts) describe each sample of the
  target, so the target, its own lags and the conditions stay aligned.
  `shift_targets=False` shifts only the source in every case.
  `shift_targets=True` with conditions shifts the target and its conditions
  as one block: each condition is read at the offset of the target and
  standardized again within the segment, so the target, its own lags and the
  conditions stay aligned while the source moves. Why the default shifts the
  targets without conditions, and why it keeps the source-only shift with
  them, is explained below.
- **Random offsets.** The offset of variable `v` in segment `g` of surrogate
  `s` is the first output of Philox4x32-10 with key `seed + s` at subsequence
  `g * n_vars + v`, reduced to the range of the segment. With one segment
  these are the offsets of the histogram surrogate test for the same seed
  (`torch.randint` after `manual_seed(seed + s)`).
- **p-values** (`p_method`). With `R^2 = 1 - 2^(-2 TE)`, the squared partial
  correlation (the squared multiple partial correlation of a block of `d`
  source lags):
  - `"scaled_chi2"` (default): the upper tail of the chi-square distribution
    with `d` degrees of freedom at `d R^2 / mean(R^2 of the surrogates)`, which
    is the analytic test with the sample count replaced by the effective
    sample count `d / mean(R^2)` of the null. Its p-values have no floor. With
    several source lags `d` is estimated from the surrogates as
    `2 mean(R^2)^2 / variance(R^2)` (Satterthwaite), within `[1, lags]`: the lags
    of a smooth source are almost collinear, so the block has fewer than
    `lags` degrees of freedom.
  - `"pooled"`: the pooled empirical null of the histogram surrogate test. The
    observed TE is standardized by the mean and sample standard deviation of
    its own surrogates, every surrogate value by those of the other surrogates
    of its pair, and `p = (1 + #pool >= z) / (1 + #pool)`. `n_strata=1`
    (default) pools all tested pairs, and `n_strata` above 1 pools within that
    many quantile strata of the fraction of samples outside the most frequent
    value of the sparser variable of a pair. Pairs whose surrogates take fewer than
    `min_distinct` values or have no spread get `p = 1`.
  - `"parametric"`: the upper Gaussian tail of the z-score of the observed TE.
  - `"mc"`: `(1 + #surrogates >= observed) / (1 + n_surrogates)`.
- **Edges.** Benjamini-Hochberg runs over the tested pairs (the sources times
  the other variables); an edge has a BH-adjusted p-value below `alpha` and a
  positive effective TE, and the GRN holds its effective TE.

The defaults come from the calibration below: synthetic data of 30 variables
with 100 surrogates, 8 datasets for each condition, run through
`GaussianTE | SurrogateTest` (`gemm_path="int8"`). AR(1) series with coefficients 0.5, 0.9,
0.98 or mixed (0 to 0.98); smooth trajectories, Gaussian-filtered noise with a
correlation length of 2%, 10% or 30% of the series plus noise; counts, Poisson
draws of smooth latent levels (correlation length 5% or 20%) with mean levels
from 0.05 to 20, as log1p values; the same counts with a shared smooth size
factor and the log total counts as the condition; 20 segments of AR(1) series.
Each cell holds the share of independent pairs with p below 0.01, then below
0.05, then the share of datasets with at least one BH discovery at FDR 0.05
(every discovery is false). "z-score" is the threshold of
`GaussianTE | FDR`, which ranks the pairs against each other. The last
two columns are `"scaled_chi2"` with every variable shifted (the default
without conditions) and with the source only (the default with conditions).

| Null data (T samples) | analytic | z-score | `"parametric"` | `"mc"` | `"pooled"` | `"scaled_chi2"`, every variable | `"scaled_chi2"`, source only |
|-----------------------|----------|---------|------------|----|--------|-----------------------------|--------------------------|
| AR(1) 0.5, T 2,000 | 0.011/0.055/0.12 | 0.041/0.068/1.00 | 0.049/0.076/1.00 | 0.011/0.053/0.00 | 0.012/0.054/0.00 | 0.014/0.057/0.12 | 0.013/0.057/0.00 |
| AR(1) 0.98, T 500 | 0.023/0.088/0.00 | 0.043/0.073/1.00 | 0.052/0.089/1.00 | 0.007/0.050/0.00 | 0.007/0.050/0.00 | 0.006/0.050/0.00 | 0.012/0.056/0.12 |
| 20 segments, AR(1) 0.9, T 2,000 | 0.016/0.065/0.25 | 0.039/0.070/1.00 | 0.041/0.070/1.00 | 0.009/0.049/0.00 | 0.009/0.051/0.00 | 0.009/0.053/0.00 | 0.010/0.049/0.25 |
| smooth 2%, T 2,000 | 0.208/0.326/1.00 | 0.036/0.064/1.00 | 0.054/0.085/1.00 | 0.005/0.038/0.00 | 0.005/0.038/0.00 | 0.008/0.043/0.00 | 0.016/0.059/0.12 |
| smooth 10%, T 2,000 | 0.629/0.703/1.00 | 0.042/0.073/1.00 | 0.089/0.133/1.00 | 0.003/0.036/0.00 | 0.002/0.037/0.00 | 0.004/0.042/0.00 | 0.032/0.093/0.50 |
| smooth 30%, T 2,000 | 0.822/0.869/1.00 | 0.037/0.097/0.00 | 0.090/0.167/1.00 | 0.008/0.064/0.00 | 0.005/0.059/0.00 | 0.002/0.047/0.00 | 0.015/0.074/0.00 |
| counts 5%, T 2,000 | 0.441/0.554/1.00 | 0.038/0.061/1.00 | 0.070/0.115/1.00 | 0.008/0.051/0.00 | 0.007/0.052/0.00 | 0.007/0.052/0.00 | 0.017/0.071/0.25 |
| counts 20%, T 2,000 | 0.674/0.753/1.00 | 0.043/0.072/1.00 | 0.067/0.135/1.00 | 0.012/0.085/0.00 | 0.011/0.084/0.25 | 0.006/0.081/0.12 | 0.006/0.053/0.12 |
| counts 5% with size factor, condition, T 2,000 | 0.450/0.553/1.00 | 0.037/0.060/1.00 | 0.072/0.117/1.00 | 0.033/0.079/0.00 | 0.030/0.077/0.62 | (not with conditions) | 0.023/0.073/0.38 |
| smooth 10%, source lags (0, 1), T 2,000 | 0.613/0.701/1.00 | 0.042/0.070/1.00 | 0.089/0.128/1.00 | 0.003/0.038/0.00 | 0.002/0.037/0.00 | 0.006/0.047/0.00 | 0.044/0.102/0.88 |
| smooth 10%, source lags (0, 2, 4), T 2,000 | 0.585/0.666/1.00 | 0.040/0.069/1.00 | | 0.003/0.035/0.00 | 0.001/0.035/0.00 | 0.006/0.045/0.00 | 0.046/0.103/0.88 |

The `"mc"` and `"pooled"` columns shift every variable, as the default does without
conditions (only the source on the row with a condition), and the parametric
column only the source. Over the 22 null conditions without conditions and with one source
lag (T 500 and 2,000, history 1 and 3), the share of independent pairs below
0.01 was 0.002 to 0.014 with the default (every variable shifted,
`"scaled_chi2"`), against 0.006 to 0.032 when only the source was shifted, and
0.010 to 0.822 with the analytic p-values. With two or three source lags the
default gave 0.003 to 0.010. On 10 coupled pairs among 30 variables
(`x_j(t + 1) += c x_i(t)`) the default kept the power of the source-only shift
on AR(1) series: at the weakest couplings, 24 to 30 datasets each, the BH power
at FDR 0.05 was 0.55, 0.09 and 0.44 for both conventions within 0.02, and the
power at 0.01 within 0.02. On smooth trajectories (c = 0.2) the BH power was
0.32 to 0.35 with no false discovery, against 0.32 to 0.37 with a false
discovery proportion up to 0.15 for the source-only shift. `"mc"` cannot reach
the p-values that BH needs (its floor is `1 / (n_surrogates + 1)`), and
`"parametric"` reported false discoveries in every null dataset.

Why the default shifts the targets. With only the source shifted, the null
scale `mean(R^2)` comes from shifts of one realization of the source against
one realization of the target, and every shift shares their spectra. On smooth
series few frequencies carry the cross-correlation, so the scale has only about
8 to 12 independent values (the R^2 of two shifts stays correlated over 150 to
220 samples of offset at T 2,000, against 4 samples for AR(1) series), and the
ratio of R^2 to the scale is F-like rather than chi-square. Measured on smooth
trajectories with a correlation length of 10% of the series (20 variables, 8
datasets): the scale of 100 surrogates, of 1,000 surrogates and of every
offset put 2.9%, 3.0% and 2.9% of independent pairs below 0.01, so more
surrogates do not help; a minimum offset of 0.25 L gave 3.0%, and the
standardization of the shifted series changed no value. The scale of 400 fresh
independent draws of the source against the same target gave 0.95%, and the
rank of R^2 among those draws 0.86%. The surrogate scale differed from that
true scale by a factor with a median of 0.83 and a log standard deviation of
0.50 (AR(1) 0.9: 0.99 and 0.19). Shifting the target too gives every surrogate
its own window of the target, which removes the excess. An F test with the
degrees of freedom of the spectra (Satterthwaite) over-corrected: 0.03% to 0.56%
below 0.01 on smooth trajectories, with a BH power of 0.00 to 0.02 instead of
0.32 to 0.37. With conditions the default still shifts only the source; there
the rate stayed at 0.016 to 0.023 on the counts with a shared size factor.

The block shift with conditions (`shift_targets=True`) was measured on the
float64 reference of the test (30 variables, 8 datasets for each condition,
`"scaled_chi2"`, T 500 and 2,000). It brought the moderately smooth cases to
the level. The counts with a size factor and the log total counts as the
condition (correlation length 5%) went from 1.6% and 2.3% of independent pairs
below 0.01 with the source only to 1.2% and 1.5%. Smooth trajectories with the
exact shared factor as the condition (5% and 10%) went from 1.9% to 2.5% to
0.7% to 0.9%, and smooth trajectories with an independent smooth condition
(10%) from 1.7% and 2.1% to 0.7% and 0.9%. On the smoothest series it exceeded
the level instead: 3.7% and 2.8% on the counts with the size factor at 20%,
3.3% on smooth trajectories with the shared factor at 30% (T 500), and 1.6%
and 2.9% on counts at 20% with an independent condition, where the source
only stayed between 0.6% and 1.5%. In each mirrored window the target and its
conditions turn at the same sample, a shared event that the conditioning set
absorbs. A circular block shift (a jump at one sample instead of a turn) gave
4% to 16% on smooth trajectories. The AR(1) power was unchanged: at the
weakest coupling (24 datasets) the power at 0.01 was 0.44 against 0.45 and
the BH power 0.07 for both. Neither convention stays within the level in every
condition, so the default keeps the source-only shift with conditions.

With conditions and several source lags, the Satterthwaite degrees of freedom
lowered the source-only rate below 0.01 from 4.7% to 6.1% (`d` fixed at 2) to
3.4% to 4.1%, which is still above the level. The block shift gave 1.0% to 1.9%
there (lags (0, 1): counts with the size factor, smooth trajectories with the
shared factor or with the mean of the variables as the condition), and AR(1)
series stayed at 0.85% to 1.0% in every convention.

The same checks with 300 variables (4 datasets of 89,700 independent pairs for
each condition, the native test) gave 0.25% to 1.4% below 0.01 with the
default over 20 single-lag null conditions without conditions (the most, 1.4%
and 1.2%, on 20 segments of AR(1) series) and 0.45% to 0.96% with source lags
(0, 1). With the log total counts or a shared factor as the condition (source
only) the rate was 0.94% to 2.1%. The power at 0.01 with 50 coupled pairs
matched the source-only shift (AR(1) 0.5 with c = 0.1: 0.87; AR(1) 0.9 with
c = 0.05: 0.78), and the BH power at FDR 0.05 fell with the number of tested
pairs for both conventions (0.18 and 0.08 against 0.17 and 0.12).

- `shift_targets=None`: the measurements above.
- `shuffle="mirror"`: the circular shift of the source put 2.5% to
  43% of independent pairs below 0.01 on smooth trajectories and counts,
  against 1.5% to 5.7% for the mirrored window (pooled p-values, source only,
  a float64 reference of the same test).
- `p_method="scaled_chi2"`: the rates above. On real data (TF sources, 100
  surrogates, FDR 0.01, source only), `"pooled"` gave 0 edges on mESC, CeNGEN
  and zebrafish (0 at FDR 0.05 on the last two): over millions of pairs the pool
  holds the most extreme standardized surrogates of all pairs, which almost no
  observed value exceeds. With the default, `"scaled_chi2"` gave 8 edges on
  mESC (log1p of the counts; 22 with the source only), 5,192 on skin (6,706),
  179,124 on a CeNGEN subset (every 5th cell; 180,245) and 281,569 on
  zebrafish (295,457), against 8,857, 1,522, 279 and 186,202 for the z-score
  FDR before DPI.
- Satterthwaite degrees of freedom for several source lags: with `d` fixed at
  the number of lags the rate was 0.020 to 0.025 for lags (0, 1) on smooth and
  count data (every variable shifted, the float64 reference), with the
  estimated `d` 0.003 to 0.008, with the same power on AR(1) series (BH 0.94
  against 0.95).
- `n_surrogates=100`: with 50 surrogates the AR(1) rate below 0.01 rose to
  0.016 (0.012 with 100), and 200 surrogates changed no rate by more than
  0.006 (source only).
- `n_strata=1`: the strata of the fraction of nonzero samples changed
  the rate of `"pooled"` below 0.01 by at most 0.002 in every condition, so
  the pool is not split.
- `min_distinct=10` (`"pooled"` only, as in the histogram test): on
  zebrafish (1,052 TFs x 25,258 genes) 23,859 of 26.6 million pairs (0.09%)
  fell below it, pairs of sources with few nonzero cells.

**Computation.** Everything that does not depend on the source is made once
for each block of targets and reused by every surrogate: the standardized
target rows and their lags, the target and condition moments, and the
Cholesky factor of the conditioning set of each target with the forward
solution of its future. A surrogate then costs the products of its source rows
with the target rows, on the GEMM path and precision of the observed TE
(`result.path_choice`), and one forward substitution per pair. The surrogate
rows are made on the device from the source rows. The work is split into
units of a group of sources with all their surrogates times a block of
targets, and the blocks go to the GPUs in turn. On the int8 paths every
product is an exact integer sum and every other sum runs in a fixed order for
each pair, so the results do not depend on the units: they are the same bits
on every GPU model and GPU count, and the units grow with the free memory (up
to 40% of it and 24 GiB for the rows of a block, 8 GiB for the products of a
unit, and blocks of 4,096 targets) and with the size of the problem (at most 8
times the bytes of the surrogate values of all pairs and of the data as
float64; at least 2.5 GiB for a block and 256 MiB for a unit), so a small
problem leaves the memory of a shared GPU free. With the source-only shift the
peak device memory of the test was 1.2 GiB on mESC (2.3 GiB with units of at
least 2.5 GiB, at the same time), and 14.5 GiB on zebrafish (21.5 GiB with
units of up to 24 GiB, within 3% of the time), below the 15.8 GiB of its
observed TE. On the other paths the units
follow from the problem sizes only (a working set of at most 2.5 GiB, which
fits an 11 GB GPU, and blocks of at most 1,024 targets), so the results are
the same bits on every GPU count of one GPU model.
With every variable shifted the target rows, their moments and factors depend
on the surrogate, so they are made for each block and surrogate, and a call
holds one surrogate of a group of sources. With one segment a shifted series
is the series standardized once over the segment and read at the shifted
positions: the standardization of a window is an affine map of the series,
which leaves the TE unchanged when there is one segment. On the CRT int8 path
its residues take the exponent of the whole series, so the int8 products read
them straight from the residue planes of the series, made once for each block
as one period of the shifted sequence (mirror: the segment and its reverse, 2L
columns; circular: L) and its first columns again. The rows of a target are
runs of that period at the offset of the target, so no conversion and no
gathered copy is made for each surrogate (`crt_cross_windows` of
`gaussian_te_cuda`: int8 tensor-core products whose rows start at any byte,
with exact int32 sums, so the same bits as gathered residues; on `sm_75` the
units with 512 or more source rows keep the gathered residues and cuBLAS, which
are faster there). Every row of a shifted block reads a sequence of period 2L
(mirror: the segment, then its reverse; circular: L) over N consecutive
positions, so the moments of every surrogate are range sums: the sums of a
row and the products of two rows (the product sequence at their lag) come from
segment trees of these sequences, made once for each block, in O(n L) for the
block instead of O(S n L) for its surrogates, with pairwise sums that do not
depend on the chunks. The tests check the window products against gathered
residues and against rows made as float64 and converted, and the moments
against their definition computed on the host, bit for bit, on every GEMM path.
With several segments and the mirror shift each shifted window is standardized
again within its segment, which is part of the definition there: the series
standardized once within each segment keeps the mean and sd of the mirrored
window, and on smooth segmented series that inflated the null (30 variables, 8
datasets, independent pairs below 0.01 with `scaled_chi2`: 7.5% against 1.7%
with 4 segments of smooth series of length scale 30% of the segment, 5.6%
against 0.8% with 20 segments; standardizing only the mean of each window gave
3.0% and 1.9%). These rows are made for every surrogate by two kernels: one
makes the rows of each target with their moments and the exponent of each row,
the other their residue planes, with the arithmetic of `target_rows`,
`target_moments` and `crt_residues`, so with the same bits (tests). With the
circular shift the window of a segment holds the values of the segment, so its
mean and sd are those of the segment and the series standardized once within
each segment gives the same TE: the rows are gathered from the series with the
offset of each segment, and the moments are range sums of a segment tree for
each segment, added in segment order (with one segment these are the sums of
one segment; the tests check the gathered rows and the moments against
references made from this definition, bit for bit). On CeNGEN every 10th cell
(TF sources, 100 surrogates, development timings on an RTX PRO 6000) the test
with 4 and 20 equal segments took 4.8 s and 4.6 s with the circular shift
(7.1 s and 7.0 s with every window standardized again; the same p-values and
edges) and 6.0 s and 5.9 s with the mirror shift (7.1 s and 6.9 s with the
rows of `target_rows`, `target_moments` and `crt_residues`; the same bits),
against 3.5 s with one segment.
With one segment, on the small tier the gathered rows took 12% to 36% off the test
(mESC, skin, the first 1,000, 2,000 and 4,000 zebrafish genes, the first 2,000
CeNGEN genes and CeNGEN every 10th cell: 0.13 s to 5.0 s against 0.16 s to
7.1 s with every window standardized again; the float32 outputs differed in 5
mean surrogate values of 10.1 million pairs and in no p-value or edge).

**Sparse sources.** A source that the observed TE sums over its nonzero
samples (`sparse` of `compute(density="gaussian")`: `"auto"`, the rule of the
data sparsity and the precision level, `True` or `False`) takes the same sparse
products for its surrogates: the test follows the route of each source in the
observed call. With one segment a shifted series is used as it is, so it keeps
its zeros: its rows are a CSR made from the nonzeros of the series, at most two
runs of positions per window, and their products with the target rows come
from the sparse products of the observed TE, one chain of fused multiply-adds
over the nonzeros of the source in increasing order for each output. With
every variable shifted the targets are a CSR by sample of their shifted series,
and the surrogates of a batch run in one call, each on its own copy of the
sample axis. With the block shift the conditions read at the offset of each
target are dense rows, and their products with a sparse row are summed over
its nonzeros in the same way. The CSR of the observed call goes whole to every
device (one that does not fit raises), so the route never depends on the free
memory. `net.plan["sparse_sources"]` counts the sources on this route.

With several segments the surrogates of sparse sources take the GEMM path,
while their observed TE takes the sparse route (with its corrections for the
standardization of each segment): the surrogate values do not depend on
`sparse`, and the observed TE differs from the GEMM path within float64
rounding. On CeNGEN every 10th cell (449 TFs, 4 or 20 equal segments) the
observed TE of the two routes differed by a relative 4e-16 at the median, at
most 5e-13 for 99.99% of the pairs and 2.5e-9 at most below 10 bits; 146 of
10.1 million pairs fit perfectly on one route (10 bits or more), and up to 120
of them differed by more than one bit. The surrogate test gave the same float32
p-values and edges with `sparse="auto"`, `True` and `False` there.

Development timings (TF sources, 100 surrogates, FDR 0.01, median of 3 timed
runs after a warm-up run, RTX PRO 6000 on a shared host), with every variable
shifted and with the source only: mESC 0.09 s and 0.08 s, skin 0.11 s and
0.07 s, zebrafish (1,052 TFs, 433 of them sparse) 12.7 s and 9.4 s, the CeNGEN
subset (every 5th cell) 3.7 s and 2.1 s, with 8 and 22, 5,192 and 6,706,
281,569 and 295,457, and 179,124 and 180,245 edges. Of the GPU time of zebrafish
with every variable shifted, 67% are the int8 window products and their CRT
rebuild, 13% the sparse products, 6% the source rows and 6% the TE of the
pairs.

`"scaled_chi2"`, `"parametric"` and `"mc"` reduce the surrogates of each unit
at once. `"pooled"` reads them twice: they stay on the GPUs when they fit in
half of the free memory, else in host memory when they fit in half of the
available memory, else every unit recomputes them for the second pass, with
the same outputs. On the CRT int8 path the residues of the target rows of a
block are made once and reused by every group of sources (the same bits as one
conversion per product with the same exponents). `net.plan` records the units,
the sizes and what ran (`shift_targets`, `block_shift`, `shifted_rows`:
`"gathered"` or `"rebuilt"`, `store`, `sparse_sources`, `gemm_path`), and
`net.timings` the stages.

**Pinned runs.** The results are the same bits on every GPU model and GPU
count when the observed TE is pinned (`result.path_choice["pinned"]`: an int8
`gemm_path` and `sparse`): the units, blocks, batches and the store of the
pooled null follow the free memory but change no bit on the int8 paths and the
sparse products.

## Binary data

The default native backend counts binary data (`bin_max_alg == 2`) with the
Full-SMEM kernel on a GPU and the CPU-Kernel on the CPU. The GEMM-B2 kernel,
which recasts the counting as matrix multiplication, runs only with
`backend="torch"`. That backend selects it on a GPU when every gene is binary
after discretization, no source filter is active, and each sample has one bin
(the bins of every method except `FSBW-B` and `FSBW-T`, which bin each sample
on three grids). Binary bins of three grids take a histogram kernel instead, and
`HistogramTE(kernel="GEMM-B2", backend="torch")` for them raises `ValueError`
before any work. You can force binarization at load time:

```python
scrna = tnx.load_scrna(
    expression="expression_data.csv",
    pseudotime="pseudotime.txt",
    branch="branch.txt",
    make_binary=True,
)
```

## Numerical reproducibility

TENEX uses the FastTENET/MATE discretizers as one semantic reference. The
NumPy path ports those routines directly, including float interpolation for
FSBW-I, `digitize` for FSBN and log, `qcut` tie handling for FSBQ, and the
scikit-learn K-means defaults. The CUDA path reproduces the same partitions,
including the boundary-sensitive sequential float32 reduction order used on
FastTENET's aligned matrix.

```python
# Follow the device. FSBW-L uses its exact CUDA port on a GPU.
scores = tnx.HistogramTE(binning_backend="auto")(data, device="cuda")

# Force the FastTENET/MATE NumPy reference on any device (a setting of the "torch" backend).
scores = tnx.HistogramTE(backend="torch", binning_backend="numpy")(data, device="cuda")

# Select the compiled FSBW-L CUDA port explicitly.
scores = tnx.HistogramTE(binning_backend="cuda")(data, device="cuda")

# FastTENET binning_opt={"num_bins": 5} equivalent for supported methods.
scores = tnx.HistogramTE(binning="FSBQ", num_bins=5)(data, device="cuda")
```

Backend selection and bin coarsening are independent. `binning_backend` chooses
where the original discretizer is evaluated. Coarsening, when requested, is a
subsequent lossy merge of already occupied states. Use `coarsening=False` for
the unmodified FastTENET partition.

To apply an identical maximum state count on every device, set
`bin_max_fix`. For example, the following call merges adjacent dense states
only for genes with more than 24 states:

```python
scores = tnx.HistogramTE(bin_max_fix=24)(data, device="cuda")
```

A raw bin is `floor((x - origin) / width)` in float32. When the shifted
origin or `x - origin` overflows, or a floored quotient exceeds `2^24` in
magnitude (a very large `kp`, or a very small one for `FSBW`), float32 can no
longer tell neighboring bins apart. For such a gene with more than one value,
every route (NumPy, C++ and CUDA, for `FSBW`, `FSBW-L`, `FSBW-R`, `FSBW-B` and
`FSBW-T`) raises the same
`ValueError` that names the method and the row, instead of putting distinct
values into one bin. Scale the values or change `kp`. A gene of one value keeps
one bin for any `kp`.

When `coarsening=False` is also set, the maximum applies during FSBW-L binning
and no states are merged afterwards. A gene whose FastTENET bins occupy more
than 24 values is binned again with the bin width `(max - min) / 23`, and the
other genes keep their FastTENET bins:

```python
scores = tnx.HistogramTE(coarsening=False, bin_max_fix=24)(data, device="cuda")
```

### Reproducibility across devices

- **Histogram TE on CUDA.** Given the same bin partition, the native CUDA
  backend reproduces scores across GPU models and GPU counts. Automatic
  coarsening can change the partition when devices have different amounts
  of shared memory. Disable coarsening or choose a fixed cap for comparisons.
- **CPU TE, TRACE and Gaussian TE.** The CPU-Kernel and the CPU TRACE evaluate
  log2 with a correctly rounded implementation in C++, and the CPU Gaussian TE
  evaluates log1p, exp and erfc with fixed algorithms. All of them use IEEE
  basic operations only, so the CPU results are the same on every CPU, C
  library and compiler. The CPU and the GPU do not compute the same bits,
  because the CUDA kernels evaluate log2 in float32.
- **Gaussian TE and its tests on CUDA.** The TE of each pair, the `log1p`
  series and the TE of TNX-mGTE, the analytic p-values, and the `R^2` and
  F tail of the Gaussian surrogate test use these fixed functions on the GPU
  too. Their bits therefore do not depend on the CUDA version. The extrapolated
  tail of the pooled null uses the same fixed exponential on every route: the
  native histogram test on the CPU and on the GPU host, and the Python routes of
  the pooled p-values of the histogram and Gaussian surrogate tests.
- **FDR.** The z-score p-values equal `1.0 - scipy.stats.norm.cdf(z)` of the
  running host. The native conversion is checked against SciPy once per
  process and device, and SciPy converts them when the check fails. A host
  with another C library or SciPy build can therefore select different pairs
  at the cutoff.
- **NumPy version.** The mean and standard deviation of the FDR rule, the
  TRACE cutoff and the other host sums add the values as one pairwise tree on
  every NumPy version, the order of `np.add.reduce` from NumPy 2.3 on. NumPy
  2.2 and earlier add blocks of 8,192 values one after another, so FastTENET
  gives the FDR edges of TENEX bit for bit only with NumPy 2.3 or later.
- **Network deconvolution on the CPU.** It uses the LAPACK of PyTorch (`gesdd`
  and `getrf`/`getrs`), whose results depend on the instruction set and the
  number of threads.
- **`log` binning.** It follows the `np.log10` and `np.logspace` of the
  FastTENET/MATE reference, whose last bits differ between AVX-512 and AVX2
  hosts because NumPy evaluates them with its own vector code on CPUs with
  AVX-512. The native backend computes one fixed result on every host, equal
  to the NumPy reference on an AVX-512 host. The NumPy path takes the decades
  of `np.log10` from fixed tables of those results but computes the edges with
  `np.logspace` of the running host, so a value at a bin edge can still fall
  into another bin on another host.

## Understanding `ScoreMatrix`

`ScoreMatrix` is more than the matrix. Downstream transforms and selectors
(`FDR`, `SurrogateTest`, `TRACE`) reuse its device-resident tensors and bins
without copying them to the host:

| Attribute | Meaning |
|-----------|---------|
| `.matrix` | `(n_genes, n_genes)` `torch.Tensor` on `.device`, `matrix[i, j] = TE(i -> j)` |
| `.variable_names` | gene names aligned to the matrix |
| `.kernel` | the kernel that ran |
| `.bin_max_alg`, `.bin_max` | the largest number of bins of a gene set by the binning algorithm without a limit, and in the TE computation |
| `.tau` | the lag used |
| `.bins`, `.n_per_var` | discretized bins consumed by `SurrogateTest` and `TRACE` (device-resident) |
| `.timings` | per-phase durations in seconds and three entries that are not durations (populated when `profile=True`, see [Profiling the run](#profiling-the-run)) |

### Choosing storage and export dtypes

`GaussianTE` and `MultivariateGaussianTE` accept `gemm_precision` independently
of `output_dtype`. For `GaussianTE`, `output_dtype="float32"` stores both TE and
partial correlation in float32, including on CUDA. Gaussian pairwise p-values
use float64. The default is float32 TE and float64 partial correlation.

Explicit host export via `.to_numpy(dtype=..., index_dtype=...)` accepts
`dtype="float16"`, `"float32"`, or `"float64"`. Boolean arrays and p-values keep their
original dtypes, and `index_dtype="auto"` picks the smallest lossless integer
dtype for index arrays:

```python
scores = tnx.HistogramTE()(data, device="cuda")
arrays = scores.to_numpy(dtype="float16", index_dtype="auto")

net = tnx.POINT(density="histogram")(data, device="cuda")
edges = net.grn.to_numpy(dtype="float32", index_dtype="auto")

trajectory = tnx.pseudotime.run("dpt", pca, root=0, input_dtype="float32")
pseudotime = trajectory.to_numpy(dtype="float32")["pseudotime"]
```

The pseudotime `input_dtype` applies to the representation; each method retains
its own reduction, solver, and cell-ordering precision. Monocle 3 requires a
float64 representation.

## Inspecting the matrix

```python
import numpy as np

te = scores.matrix_numpy()
names = scores.variable_names
n = te.shape[0]

# The strongest directed relationships (ignoring the zero diagonal).
order = np.argsort(te.ravel())[::-1]
for fi in order[:10]:
    i, j = divmod(int(fi), n)
    if i != j:
        print(f"{names[i]} -> {names[j]}  TE={te[i, j]:.6f}")
```

## Saving the matrix

Use `.matrix_numpy()` or `.save_tsv(path)` for host serialization:

```python
import numpy as np
import pandas as pd

# Compact binary form.
np.save("te_matrix.npy", scores.matrix_numpy())

# Built-in labeled TSV export.
scores.save_tsv("te_matrix.tsv")

# Or via pandas (optional dependency):
pd.DataFrame(
    scores.matrix_numpy(),
    index=scores.variable_names,
    columns=scores.variable_names,
).to_csv("te_matrix.csv")
```

## Restricting to transcription factors

To compute TE only **from** a known set of regulators, pass them as `sources`
to `load_scrna` / `ExpressionData` (automatically forwarded to every estimator
and pipeline):

```python
tfs = ["Gata4", "Gata6", "Foxa2"]          # transcription factors among the genes of the mESC data (data/mesc)
data = tnx.io.load_scrna(
    expression="expression_data.csv",
    pseudotime="pseudotime.txt",
    branch="branch.txt",
    sources=tfs,
)
scores = tnx.HistogramTE()(data, device="cuda")
```

## Profiling the run

Pass `profile=True` to record per-phase timings on `scores.timings`. The
dictionary holds durations in seconds and, on the native CUDA path, three
entries that are not durations. These are `binning_blocks` (the number of
binning blocks), `te_tiles` (the number of TE tiles), and
`te_class_execution` (a flag, 1 when the TE ran the gene pairs in classes, else 0).

```python
COUNT_KEYS = {"binning_blocks", "te_tiles", "te_class_execution"}

scores = tnx.HistogramTE()(data, device="cuda", profile=True)
for phase, value in scores.timings.items():
    if phase in COUNT_KEYS:
        print(f"{phase:18s} {int(value)}")
    else:
        print(f"{phase:18s} {value:.4f} s")
```

## Selecting a kernel

You normally do not choose a kernel. `HistogramTE` selects one automatically
from the data (`bin_max_alg`, binary status, source filter) and hardware. To
request a specific kernel by name (benchmarking/debugging), set `backend="torch"`
and `kernel=...` (a kernel with `backend="auto"` or `"native"` raises
`ValueError`). The default coarsening still applies to the bins of a requested
kernel; give `coarsening=False` to keep every bin:

```python
scores = tnx.HistogramTE(backend="torch", kernel="Full-SMEM")(data, device="cuda")
```

See [Kernels and Performance](kernels.md) for the conditions under which each
kernel is selected.

## End to end: from data to a network

```python
import tenex as tnx

data = tnx.io.load_scrna(
    expression="expression_data.csv",
    pseudotime="pseudotime.txt",
    branch="branch.txt",
)

pipe = tnx.HistogramTE(tau=1) | tnx.FDR(alpha=0.01, dpi_trim=True)
res = pipe(data, device="cuda")
print(f"{len(res.pre_trim_grn)} edges (after trimming: {len(res.grn)})")
```

See [Inferring Gene Networks](inference.md) for the inference methods and how to
export the result.
