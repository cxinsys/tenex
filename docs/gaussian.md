# Gaussian transfer entropy

Use `GaussianTE` when you want to model a continuous response as a
linear function of past observations. The following CPU example contains
two independent recordings. Each has 200 observations of three variables.
The first variable predicts the second with a delay of one step.

```python
import numpy as np
import tenex as tnx

rng = np.random.default_rng(42)
series = rng.normal(size=(2, 200, 3)).astype("float64")
series[:, 1:, 1] += 2 * series[:, :-1, 0]
scores = tnx.GaussianTE(tau=1, history=1)(
    series, variable_names=["A", "B", "C"], device="cpu"
)
print(tuple(scores.shape))
print(scores.matrix[0, 1].item(), scores.matrix[1, 0].item())
```

Expect a 3 × 3 matrix with a higher score for A → B than for B → A.
TENEX excludes the transition between the last observation of one
recording and the first observation of the next.

## Model and assumptions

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

## Lags

`history` sets the number of own lags of the target and `history_step` their
spacing, so that the conditioning set can reach as far back as the lag
itself. `source_lags` enters several lags of the source as one block:

```python
scores = tnx.GaussianTE(tau=20, history=3, history_step=10)(series, device="cpu")
scores = tnx.GaussianTE(tau=20, source_lags=(10, 20, 30))(series, device="cpu")
```

## Multiple series and conditions

For the examples below, provide an array `X` with shape
`(cells, time points, genes)`, the matching `genes` and `tfs`, and a
matrix of `total_counts` with one value for each cell at each time point.
The examples with `device="cuda"` require a CUDA wheel.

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

TENEX derives the segments from the shape of `X`. To concatenate the
series, give each observation a cell label. For the last example, supply
a measured `cycle_score` for each cell and time point.

```python
# cells joined in one samples x genes matrix, with a cell label for each row
M = X.reshape(-1, X.shape[-1])
cell_id = np.repeat(np.arange(len(X)), X.shape[1])
depth = np.log1p(np.asarray(total_counts).reshape(-1))
scores = tnx.GaussianTE(
    tau=20, segment_ids=cell_id, conditions=depth,
)(M, variable_names=genes, layout="samples_first", device="cuda")

# A list also accepts recordings of unequal lengths.
scores = tnx.GaussianTE(tau=20)(list(X), variable_names=genes, device="cuda")

# several named conditions
scores = tnx.GaussianTE(
    tau=20, conditions={"log_total_counts": "auto", "cycle": cycle_score},
)(X, variable_names=genes, total_counts=total_counts, device="cuda")
```

## Total counts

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
time = adata.obs["dpt_pseudotime"].to_numpy()
keep = np.flatnonzero(np.isfinite(time))
order = keep[np.argsort(time[keep], kind="stable")]
ordered = adata[order].copy()
scores = tnx.GaussianTE(conditions="log_total_counts")(ordered, device="cuda")
scores.condition_sources       # {"log_total_counts": "adata.obs['total_counts']"}

# the same values as an explicit array of the same cells
# For a dense matrix that fits in memory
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

## Choose a next step

- [Select edges from analytic p-values](inference.md#analytic-p-values) if the statistical assumptions apply.
- [Generate Gaussian surrogates](gaussian-surrogates.md) for a time-shift comparison.
- [Estimate memory and choose precision](gaussian-performance.md) for larger runs.
- [Fit multiple regulators jointly](multivariate.md) for longitudinal data.
