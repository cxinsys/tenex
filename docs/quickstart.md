# Quick start

Find a relationship with a known direction in three small time series.
[Install TENEX](installation.md) and run the blocks in one Python session.
The example creates its own input. For a CPU build, set `device = "cpu"`
in the first block.

<a id="try-tenex-without-input-files"></a>

## Create a signal with a one-step delay

The rows represent A, B, and C. We copy A into B one step later and leave C
independent. A useful check is whether the strongest pair points from A to B.

```python
import numpy as np
import tenex as tnx
import torch

device = "cuda"
x = np.random.default_rng(42).normal(size=(3, 500)).astype("float32")
x[1, 1:] = x[0, :-1]
x = torch.as_tensor(x, device=device)
names = ["A", "B", "C"]
```

<a id="2-compute-transfer-entropy-device-native"></a>

## Compute transfer entropy

Set `tau=1` to match the delay. The histogram estimator groups values into
bins before counting transitions.

```python
scores = tnx.HistogramTE(tau=1)(x, variable_names=names, device=device)
matrix = scores.matrix_numpy()
print(matrix.shape)
print(round(float(matrix[0, 1]), 2), round(float(matrix[1, 0]), 2))
```

Expected output

```text
(3, 3)
2.02 0.15
```

Read the **source along rows** and the **target along columns**.
The score for A → B is larger than the score for B → A. The reverse score
can be positive even though we only copied in one direction.

<a id="3-infer-a-gene-regulatory-network"></a>

## Keep the strongest edge

A positive `top_k` requests a ranking. It skips the statistical threshold
in `FDR`. Turning off DPI trimming keeps the selected edge for inspection.

```python
result = tnx.FDR(top_k=1, dpi_trim=False)(scores, device=device)
source, target, score = result.grn.to_edge_list()[0]
print(f"{source} -> {target}")
assert (source, target) == ("A", "B")
```

You should see `A -> B`. Ranking always seeks a top pair, even for
unrelated data. For a statistical comparison, review the assumptions of
the [edge selection rules](inference.md).

## Save the result

Save the score matrix with labels and the selected edge as a three-column
file. These commands write to the current working directory.

```python
scores.save_tsv("scores.tsv")
np.savetxt("edges.sif", result.grn.to_sif(), fmt="%s", delimiter="\t")
```

The SIF columns are source, score, and target. The Python edge list above
uses source, target, and score. See [results and exports](results.md) for
the difference between a score matrix and an edge list.

## Next steps

- <a id="1-load-data"></a>Load real data in the [mouse stem cell example](mesc.md) or [prepare your own files](inputs.md).
- <a id="4-surrogate-based-statistical-test"></a>Compare scores with a [time-shift null model](inference.md#surrogate-based-statistical-test-surrogatetest).
- <a id="5-composable-pipelines-automatic-native-fusion"></a>Combine steps into a reusable [pipeline](pipeline.md).
- <a id="6-functional-one-liners"></a>Use [functional shortcuts](api.md#tenextransfer_entropy) for a single call.
- Diagnose an import failure with the [installation checks](troubleshooting.md).
