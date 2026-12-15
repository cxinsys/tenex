# Quick Start

## Try TENEX without input files

This example runs on CPU with the native extensions installed. It creates
eight time series, computes histogram TE and reports the five highest scores.
Ranking edges by score does not test statistical significance.

```python
import numpy as np
import tenex as tnx

rng = np.random.default_rng(42)
x = rng.lognormal(size=(8, 400)).astype(np.float32)
x[1, 1:] += 3 * x[0, :-1]
names = [f"g{i}" for i in range(len(x))]
scores = tnx.HistogramTE()(x, variable_names=names, device="cpu")
result = tnx.FDR(top_k=5, dpi_trim=False)(scores, device="cpu")
print(result.grn.to_edge_list())
```

## 1. Load data

`tnx.io.load_scrna` filters cells by branch and sorts them by pseudotime into a
universal `ExpressionData` container. For CSV files, supply one row per cell,
gene names in the header and cell IDs in the first column. For a NumPy
array, supply genes as rows, cells as columns and pass `gene_names`.
A NumPy array, SciPy sparse matrix,
PyTorch tensor (CPU or CUDA), CuPy array, or `AnnData` object can also be passed
directly to TENEX estimators and pipelines.

```python
import tenex as tnx

data = tnx.io.load_scrna(
    expression="data/mesc/expression.csv",
    pseudotime="data/mesc/pseudotime.txt",
    branch="data/mesc/branch.txt",
    sources=None,  # or pass a list of source gene names
)
```

## 2. Compute transfer entropy (device-native)

Estimators are immutable, callable components. On CUDA, `ScoreMatrix` keeps its
tensors in GPU memory with zero unrequested host-device copies.

```python
te = tnx.HistogramTE(tau=1, binning="FSBW-L")
scores = te(data, device="auto")   # -> ScoreMatrix (torch.Tensor on GPU or CPU)

# Explicit exports when needed:
te_torch = scores.to_torch()       # zero-copy torch.Tensor on scores.device
te_numpy = scores.matrix_numpy()   # explicit host NumPy copy
```

For continuous series with target history, conditioning variables, or segments,
use `GaussianTE`:

```python
gte = tnx.GaussianTE(
    tau=1,
    history=1,
    conditions="log_total_counts",
    gemm_precision="float64",
)
gte_scores = gte(adata, device="cuda")
```

## 3. Infer a gene regulatory network

Selectors consume a `ScoreMatrix` and always return a structured `NetworkResult`
whose `.grn` is a device-native `GRN`.

```python
fdr = tnx.FDR(alpha=0.01, dpi_trim=True)
res = fdr(scores)

res.grn                 # final GRN (after DPI trimming)
res.pre_trim_grn        # GRN prior to DPI trimming
res.grn.to_sif()        # (n_edges, 3) array of [source, score, target]
res.grn.to_edge_list()  # [(source, target, score), ...]
```

## 4. Surrogate-based statistical test

```python
surr = tnx.SurrogateTest(n_surrogates=100, alpha=0.01, shuffle="mirror")
sur_res = surr(scores)

sur_res.effective_te    # (n, n) bias-corrected TE tensor on device
sur_res.p_values        # (n, n) empirical p-value tensor on device
sur_res.grn             # BH-FDR-thresholded GRN
```

## 5. Composable pipelines (`|`) & automatic native fusion

Chain estimators, transforms (`NetworkDeconvolution`, `CLR`), and selectors with
`Pipeline([...])` or the pipe operator (`|`). When compatible, TENEX fuses the
entire workflow into a single C++/CUDA call with zero intermediate host copies.

```python
# Score transforms before selection:
pipe = (
    tnx.HistogramTE(tau=1)
    | tnx.NetworkDeconvolution(scale=0.99)
    | tnx.CLR()
    | tnx.FDR(alpha=0.01, dpi_trim=False)
)
res = pipe(data, device="cuda")

# Edge reweighting after selection (place NetworkDeconvolution after the selector):
reweighted = (
    tnx.HistogramTE(tau=1)
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
    | tnx.NetworkDeconvolution(scale=0.99)
)(data, device="cuda")
```

## 6. Functional one-liners

```python
scores = tnx.transfer_entropy(data, method="histogram", tau=1, device="cuda")
res = tnx.infer_network(data, estimator="histogram", selector="fdr", device="cuda")
```
