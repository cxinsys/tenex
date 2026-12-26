# Infer a network from mouse stem cells

Use the mouse embryonic stem cell (mESC) example to go from files to a
ranked list of candidate regulatory edges. You need the
[CPU or CUDA build](installation.md) and four files from the
[example data directory](https://github.com/cxinsys/tenex/tree/v0.2.1/data/mesc).
The wheel does not install the example files.

## Get the data

Run this block in a writable working directory. It downloads the public
files from the release tag and leaves them in `data/mesc`. If you already
have the files, copy the `data/mesc` directory into your working directory
and skip the download. When using a wheel, run outside the source checkout
so Python loads the installed package.

```python
from pathlib import Path
from urllib.request import urlretrieve

folder = Path("data/mesc")
folder.mkdir(parents=True, exist_ok=True)
base = "https://raw.githubusercontent.com/cxinsys/tenex/v0.2.1/data/mesc/"
for name in ["expression.csv", "pseudotime.txt", "branch.txt", "tfs.txt"]:
    if not (folder / name).exists():
        urlretrieve(base + name, folder / name)
```

Each row in `expression.csv` starts with a cell ID and contains expression
values for the genes in the header. The two vectors follow the CSV row
order. The file `tfs.txt` lists candidate transcription factors (TFs).

## Align cells and restrict the sources

The loader selects branch 1 and orders the cells by pseudotime. Use a TF
list to limit the source genes while keeping all genes as candidate targets.

```python
import tenex as tnx

data = tnx.load_scrna(
    expression="data/mesc/expression.csv",
    pseudotime="data/mesc/pseudotime.txt",
    branch="data/mesc/branch.txt",
    sources="data/mesc/tfs.txt",
    branch_id=1,
)
print(data.n_vars, data.n_samples, len(data.sources))
```

Expect `3281 459 188`. The TF list covers more genes than this matrix.
A warning about dropping 821 names is expected for these files. If none
match your own data, check the species and gene identifier convention.

## Rank candidate edges

In the README, [`tnx.infer_network`](api.md#tenexinfer_network) uses all
genes as candidate sources and selects edges with the default `FDR()` rule.
Here we restrict sources to the TF list and keep the ten highest scores
before trimming.
The pipe operator passes histogram scores to the selector. For a CPU
build, change `device="cuda"` to `device="cpu"`.

```python
network = tnx.HistogramTE(tau=1) | tnx.FDR(top_k=10, dpi_trim=False)
result = network(data, device="cuda")
edges = result.grn.to_edge_list()
print(len(edges))
for source, target, score in edges[:3]:
    print(f"{source} -> {target}  {score:.4f}")
```

This gives ten candidates. The highest scoring pair in this example
is `Pou5f1 -> Gm13024`. The selection is a ranking and gives no
false discovery guarantee. Pseudotime orders different cells, so validate
candidate regulators independently.

## Export the network

Write a tab-separated file with explicit headers in the order returned
by `to_edge_list()`.

```python
import csv

with open("mesc-edges.tsv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file, delimiter="\t")
    writer.writerow(["source", "target", "score"])
    writer.writerows(edges)
```

To choose a threshold or trim indirect edges, see
[edge selection](inference.md). For dataset provenance and attribution,
see the [data notes](https://github.com/cxinsys/tenex/blob/v0.2.1/data/README.md).
