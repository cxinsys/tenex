# Prepare your data

Start by identifying which axis holds observations and how they are
ordered. A lag of one links adjacent observations. Sorting the wrong axis
changes the question you ask.

| Input | Rows | Columns | Start with |
| --- | --- | --- | --- |
| Ordered array or tensor | Variables | Observations | `tnx.HistogramTE()(x, ...)` |
| Array with observations first | Observations | Variables | `tnx.ExpressionData(x, layout="samples_first")` |
| Expression CSV | Cells | Genes, after a cell ID column | `tnx.load_scrna` |
| AnnData | Cells | Genes | Order `adata.obs` rows before scoring |
| Repeated measurements | Series × time × variables | Three axes | [Multiple series](gaussian.md) |

## Order cells with known pseudotime

Pass an expression array with genes as rows. The two vectors must follow
the original column order. This example selects branch 1, sorts the cells
by pseudotime, and keeps A as the only candidate source.

```python
import numpy as np
import tenex as tnx

x = np.array([[2, 1, 9, 3, 4], [1, 0, 8, 2, 3]], dtype="float32")
time = np.array([0.2, 0.1, 0.0, 0.3, 0.4])
branch = np.array([1, 1, 2, 1, 1])
data = tnx.load_scrna(
    x, time, branch, gene_names=["A", "B"], branch_id=1, sources=["A"]
)
print(data.shape)       # (2, 4)
print(data.values[0])   # [1. 2. 3. 4.]
```

This small example checks alignment. Use more observations to estimate
transfer entropy. For files, see the [mESC walkthrough](mesc.md).

## Use an ordered matrix

If the observations are already in order, skip pseudotime inference.
An explicit layout lets you pass a matrix with observations as rows.

```python
import numpy as np
import tenex as tnx

samples = np.random.default_rng(7).normal(size=(200, 3)).astype("float32")
data = tnx.ExpressionData(
    samples, layout="samples_first", variable_names=["A", "B", "C"]
)
scores = tnx.HistogramTE()(data, device="cpu")
print(tuple(scores.shape))  # (3, 3)
```

## Use AnnData

For an existing `adata` object, align its cells with the pseudotime
column before calling an estimator. Choose one lineage and check the
root direction. This example assumes the object already contains only
that lineage and `adata.X` holds the expression values to score.

```python
import numpy as np
import tenex as tnx

time = adata.obs["pseudotime"].to_numpy()
keep = np.flatnonzero(np.isfinite(time))
order = keep[np.argsort(time[keep], kind="stable")]
ordered = adata[order].copy()
scores = tnx.HistogramTE()(ordered, device="cpu")
```

This explicitly omits unreachable cells. If your data have multiple branches,
analyze each lineage separately. To start from principal components or an
embedding, see [pseudotime](pseudotime.md).

## Keep independent observations separate

A sample from one recording cannot be the past of a sample from a different
recording. For several time series, mark segment boundaries or use the
[Gaussian estimator](gaussian.md). For longitudinal counts with a separate
trajectory for each cell, see [multivariate estimators](multivariate.md).

Check the [data loading API](api.md#data-loading-io-tenexio) for accepted
types, layouts, and metadata.
