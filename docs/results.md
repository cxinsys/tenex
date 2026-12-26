# Inspect and save results

The estimator returns a `ScoreMatrix`. An edge selector returns a network
result with a `.grn` attribute. Keep the scores if you plan to compare
selection rules. Export just the edges if you only need the network.

## Compare both directions

This example uses a small ordered array and names the variables so the
exports remain interpretable.

```python
import numpy as np
import tenex as tnx

x = np.random.default_rng(42).normal(size=(3, 500)).astype("float32")
x[1, 1:] = x[0, :-1]
scores = tnx.HistogramTE()(x, variable_names=["A", "B", "C"], device="cpu")
print(scores.device, scores.shape, scores.kernel)
print("A to B", scores.matrix[0, 1].item())
print("B to A", scores.matrix[1, 0].item())
```

For pairwise scores the axes follow `scores.variable_names`. With a
multivariate estimator, match the source rows to `scores.source_indices`
and the target columns to the input gene names.

## Export the matrix or the network

Each output below writes to the current directory. Choose the smallest
format that preserves the information you need.

```python
scores.save_tsv("scores.tsv")
np.save("scores.npy", scores.matrix_numpy())

result = tnx.FDR(top_k=2, dpi_trim=False)(scores, device="cpu")
print(result.grn.to_edge_list())
np.savetxt("edges.sif", result.grn.to_sif(), delimiter="\t", fmt="%s")
```

| Call | Output | Use |
| --- | --- | --- |
| `scores.save_tsv(path)` | Matrix with row and column labels | Check names in a spreadsheet |
| `scores.matrix_numpy()` | Dense host array | Save numerical values with `np.save` and keep names separately |
| `result.grn.to_edge_list()` | Tuples of source, target, score | Iterate over named edges in Python |
| `result.grn.to_sif()` | Array with source, score, target | Write a network file with the score in the middle |

GPU exports to NumPy or Python require host memory. Accessing the full
matrix can expand compact source-filtered storage. For tensor operations
on the compute device, use `scores.matrix` or `result.grn.to_torch()`.

## Check the effect of trimming

When DPI trimming is enabled, compare the two networks retained by the
selector. If you disabled trimming, `pre_trim_grn` can be `None`.

```python
trimmed = tnx.FDR(top_k=5, dpi_trim=True)(scores, device="cpu")
if trimmed.pre_trim_grn is not None:
    print("Before DPI", len(trimmed.pre_trim_grn))
print("After DPI", len(trimmed.grn))
```

To interpret an edge, record the estimator, input order, lag, source list,
selection rule, and whether you applied DPI. See [edge selection](inference.md)
and the [result attributes](api.md#tenexscorematrix).

## Choosing storage and export dtypes

`GaussianTE` and `MultivariateGaussianTE` accept `gemm_precision` independently
of `output_dtype`. For `GaussianTE`, `output_dtype="float32"` stores both TE and
partial correlation in float32, including on CUDA. Gaussian pairwise p-values
use float64. The default is float32 TE and float64 partial correlation.

Explicit host export via `.to_numpy(dtype=..., index_dtype=...)` accepts
`dtype="float16"`, `"float32"`, or `"float64"`. Boolean arrays and p-values keep their
original dtypes, and `index_dtype="auto"` picks the smallest lossless integer
dtype for index arrays. Reuse `scores` and `result` from the first two sections.

```python
arrays = scores.to_numpy(dtype="float16", index_dtype="auto")
edges = result.grn.to_numpy(dtype="float32", index_dtype="auto")
print(arrays["matrix"].dtype, edges["edge_scores"].dtype)  # float16 float32
```

For [pseudotime](pseudotime.md), `input_dtype` applies to the input coordinates.
Each method retains its own reduction, solver, and cell-ordering precision.
Monocle 3 takes float64 UMAP coordinates and accepts either float32 or
float64 principal components.
