# Pseudotime

Pseudotime assigns positions along a trajectory to individual cells.
Choose a method and a biologically justified starting point. If you already
have a pseudotime vector and branch labels, [load those directly](inputs.md).

| What you have | Method | What to supply |
| --- | --- | --- |
| Principal components and a root cell | [Diffusion pseudotime](diffusion.md) | A cell index |
| Principal components, clusters, and a root | [PAGA-DPT](diffusion.md#paga-dpt) | Cluster labels and a cell index |
| A branching trajectory | [Slingshot](slingshot.md) | Cluster labels and optionally a starting cluster |
| Raw counts, principal components, or UMAP coordinates | [Monocle 3](monocle3.md) | Root cells and one input representation |

## Order a small example on the CPU

This example constructs a smooth curve with 128 cells. Rows are cells
and columns are coordinates. The first row is the root because we know
how we constructed the curve.

```python
import numpy as np
import tenex as tnx

t = np.linspace(0, 1, 128)
pca = np.column_stack([t, t**2, np.sin(t)]).astype("float32")
pt = tnx.pseudotime.run("dpt", pca, root=0, device="cpu")
order = pt.order().numpy()
print(len(order), order[0])
```

Expect 128 indices with the root first. Use the indices to reorder the
**columns** of a genes-by-cells expression matrix. Verify that the
original column order matches the rows of `pca`. For real data, check
lineage membership and exclude unreachable cells as appropriate.

```python
x = np.random.default_rng(7).normal(size=(4, len(t))).astype("float32")
ordered = x[:, order]
scores = tnx.HistogramTE()(ordered, device="cpu")
print(tuple(scores.shape))  # (4, 4)
```

This checks alignment only. The random expression values carry no
designed regulatory signal.

## Python API and end-to-end use

The examples below assume an existing `pca` matrix, a vector of cluster
`labels` where needed, and a CUDA build for GPU calls. Use
`tnx.pseudotime.run` for a common result type. For disconnected groups,
inspect finite values before applying a cell order to expression data.

### One entry point for every method

```python
import tenex as tnx

result = tnx.pseudotime.run("dpt", pca, root=0, device="cuda")
result.pseudotime            # (n_cells,) torch tensor on the GPU
order = result.order()       # cell indices in pseudotime order, on the GPU

sling = tnx.pseudotime.run("slingshot", pca[:, :10], clusters=labels,
                           start_cluster=2, device="cuda")
sling.lineages               # ("Lineage1", "Lineage2", ...)
mask = sling.lineage_mask("Lineage1")
```

| `method` | Function called | `pseudotime` | `weights` | `lineages` |
|---|---|---|---|---|
| `"dpt"` | `dpt` | `(n_cells,)` | `None` | `("all",)` |
| `"paga"` | `paga` | `(n_cells,)` | `None` | `("all",)` |
| `"slingshot"` | `slingshot` (structured result) | `(n_cells, n_lineages)`, `NaN` outside a lineage | curve weights `(n_cells, n_lineages)` | `"Lineage1"`, `"Lineage2"`, ... |
| `"monocle3"` | `monocle3` (CPU & CUDA) | `(n_cells,)` | `None` | `("all",)` |

`root` is the root cell of DPT and PAGA and the root cells of Monocle 3.
Slingshot takes `start_cluster` instead. `clusters` are the cluster labels of
PAGA, Slingshot and Monocle 3. Monocle 3 without `clusters` runs
`cluster_cells` first, and from principal components (more than two columns)
its UMAP step before that. All other keyword arguments go to the method
function unchanged, for example `n_neighbors` of DPT. `details` holds the
further outputs of the method: the detail outputs of DPT, PAGA and Monocle 3
when `return_details=True` is given, or the structured `SlingshotResult` and
the cluster path of every lineage.

The input can be a NumPy array, a PyTorch tensor on the CPU or a GPU, a CuPy
array or any other DLPack producer, or an AnnData object. PyTorch tensors,
NumPy arrays and DLPack producers are used without a copy, and the dtype is
not changed. `device=None` (the default) runs on the device of the input, so
NumPy arrays and AnnData objects with NumPy arrays run on the CPU. To run a
NumPy input on the GPU, pass `device="auto"` or `device="cuda"`.
`device="auto"` keeps a CUDA input on its GPU and moves a CPU input to the
default CUDA GPU when one is available. Pass
`device="cpu"` to force CPU execution. The method functions (`dpt`, `paga`,
`slingshot`, `monocle3`, `monocle3_simpleppt_approximate`) and the steps of
`tenex.pseudotime.steps` follow the same rule for `None` and `"auto"`, with
their labels and other array inputs. The Monocle 3 functions (`monocle3`,
`steps.umap_embedding`, `steps.cluster_cells`) default to `device="cpu"`, the
exact path. A call on a GPU holds that GPU for the whole call (one TENEX call
at a time on each GPU). `output="cupy"` needs a call on a CUDA device and
raises `ValueError` on the CPU before any computation. An input on another GPU is rejected
instead of being copied between GPUs. A method that does not support the
requested device raises an error, and no other device is tried. Monocle 3 is
exact on the CPU, and a CUDA device runs its CUDA path.

The default paths of DPT, PAGA, Slingshot and `monocle3_simpleppt_approximate`
give the same bits on the CPU and on a GPU. Two optional paths are the
exceptions, and their results for a NumPy input therefore depend on the device
that `device` selects.

- `eigensolver="lanczos"` of DPT and PAGA: its bits can differ between the CPU
  and a GPU and between GPU models.
- `path="dense"` of `monocle3_simpleppt_approximate`: its bits can differ
  between the CPU and a GPU and between GPU models.

### AnnData

For AnnData input, the representation is `adata.obsm[basis]` (default
`"X_pca"`, and `"X_umap"` for Monocle 3 when the object has it; otherwise
Monocle 3 starts from `"X_pca"` and runs its UMAP step first), the cluster labels come from
`adata.obs[cluster_key]`, a root can be given by its `obs_names` entry, and
the cell names of Monocle 3 default to `obs_names`. AnnData is
imported only when such an object is passed.

```python
result = tnx.pseudotime.run("paga", adata, cluster_key="leiden",
                            root="AAACCTGAGCGTTCCG-1", device="cuda")
result.write_to_anndata(adata)                   # adata.obs["tenex_pseudotime"]

sling = tnx.pseudotime.run("slingshot", adata, cluster_key="leiden",
                           start_cluster="3", device="cuda")
sling.write_to_anndata(adata, key_added="slingshot")
# adata.obs["slingshot_Lineage1"], adata.obs["slingshot_weight_Lineage1"], ...
# adata.uns["slingshot"]: method, lineages, columns, device, membership rule
```

### Lineages and cell order

`PseudotimeResult` is a frozen dataclass with the fields `method`,
`pseudotime`, `weights`, `lineages`, `device` and `details`. A lineage is
selected by its position or its name.

- `lineage_mask(lineage)` returns the membership of every cell as a boolean
  tensor on the device of the result.
- `order(lineage)` returns the cell indices of the lineage in pseudotime
  order (int64, on the device of the result).
- `lineage_pseudotime(lineage)` returns the pseudotime vector of the lineage.
- `to_numpy()` returns host copies of the pseudotime and the weights.
- `write_to_anndata(adata, key_added="tenex_pseudotime")` writes `obs` columns and
  `uns[key_added]`.

Lineage membership is defined for each method.

- DPT, PAGA and Monocle 3 have one lineage that contains every cell. Cells
  with an infinite pseudotime (cells that the root does not reach: another
  connected component, or a Monocle 3 partition without a root cell) stay in
  it and come last in the order.
- The cell order (`order` and `tenex.trajectory_grn`) follows the rule of
  `tnx.load_scrna`: a cell of the lineage with a `NaN` pseudotime has no place
  in it and raises `ValueError`, and cells with an infinite pseudotime come
  last with a `UserWarning`, because a time series in that order puts them
  after the last reachable cell. Pass the cells with a finite pseudotime
  (`torch.isfinite(result.lineage_pseudotime())`) to leave them out.
- Slingshot: the cells whose curve weight for the lineage is greater than
  zero. These are the cells with a finite lineage pseudotime.

A result with several lineages needs an explicit lineage. A result can also
be built from given values, for example
`tnx.pseudotime.PseudotimeResult("custom", pseudotime, weights)`, where a
cell belongs to a lineage when its weight is greater than zero.

The order follows one rule everywhere. The pseudotime is first rounded to
float32. The cells of the lineage are then sorted in ascending order with a
stable sort. Cells with equal values keep their cell order, and `-0` equals
`+0`. Cells with an infinite pseudotime (cells that the root does not reach)
come last with a `UserWarning`. A cell of the lineage with a `NaN`
pseudotime raises `ValueError`. This is the order that `tnx.load_scrna`
produces for the same pseudotime and lineage, which is
`numpy.argsort(kind="stable")` of the float32 pseudotime of the selected
cells. The CPU extension orders the cells of a result on the CPU, and the
native pipeline extension orders the cells of a result on a GPU.

### From pseudotime to a gene regulatory network on one GPU

Supply a float32 `expression` matrix with genes as rows and `genes` as
their names. Column `i`, `pca[i]`, and `labels[i]` must refer to the same cell.
The example uses cluster 2 as the starting cluster.

```python
import torch
import tenex as tnx

expr = torch.as_tensor(expression, device="cuda")      # genes x cells, float32
sling = tnx.pseudotime.run("slingshot", pca[:, :10], clusters=labels,
                           start_cluster=2, device="cuda")
pipe = tnx.HistogramTE(tau=1) | tnx.FDR(alpha=0.01, dpi_trim=True)
res = tnx.trajectory_grn(
    expr, sling, lineage="Lineage1",
    pipeline=pipe, variable_names=genes, keep_scores=True,
)
# Equivalent via Pipeline directly:
res = pipe(expr, trajectory=sling, lineage="Lineage1", variable_names=genes, keep_scores=True)

res.grn                          # device-native GRN (CUDA .pairs and .edge_scores)
res.scores.matrix                # TE matrix (CUDA torch.Tensor, source x target)
res.cell_order                   # cells in the order used for TE (CUDA int64)
```

The trajectory can also be a method with its settings. The method then runs
first on the same device.

```python
res = tnx.trajectory_grn(
    expr,
    {"method": "dpt", "data": pca_on_gpu, "root": 0},
    variable_names=genes,
)
res = tnx.trajectory_grn(adata, ("dpt", {"root": 0}), device="cuda")
```

With AnnData, the dense `adata.X` (cells by genes) is read through a
transposed view without a copy, `var_names` are the gene names, and the
method reads `adata.obsm`. Pass a `Pipeline` (supporting `HistogramTE`, `FDR`
or `SurrogateTest`, and optional post-selection `NetworkDeconvolution`) via
`pipeline=...`, or pass direct options (`binning`, `tau`, `alpha`, `dpi_trim`,
`n_surrogates`). `HistogramTE` and `Pipeline` also accept a CUDA tensor or CuPy
array whose cells are already ordered and read it in place with zero host copy.

The native pipeline extension performs the whole step from the device
inputs to the network.

1. It selects the cells of the lineage and sorts them by the rule above.
2. It gathers their expression columns on the device into the pipeline input.
3. It checks the values (no `NaN` or infinite value, and positive values for
   the log discretizer), as the Python layer does for a NumPy input.
4. It runs discretization, TE, statistics, BH correction and DPI on the GPU.

Before TE, the host reads only these values from the device.

- The numbers of cells of the lineage with a `NaN` and with an infinite
  pseudotime, for the rule above, in one read of two integers.
- The number of selected cells and the result of the value check (four bytes
  each).
- The gene metadata that the pipeline also reads with a NumPy input.

The returned `TrajectoryResult`
keeps `grn`, `cell_order`, and optional `scores` / surrogate statistics on the
GPU; call `.to_numpy()` for explicit host export. The results are bit-identical
to aligning on host with `tnx.io.load_scrna` and running the native pipeline.
A missing extension, an unavailable device, or an unsupported option raises an
error without falling back.

## Diffusion pseudotime (DPT)

<a id="native-eigensolver-contract"></a><a id="explicit-reference-settings"></a><a id="exact-neighbors"></a><a id="paga-dpt"></a>

To compare against a Scanpy order, match the root, input representation,
neighbor search, and solver. See the [diffusion guide](diffusion.md)
for DPT, PAGA-DPT, and exact neighbor settings.

## Slingshot

Use `lineage_mask` and `order` to keep branches separate. The
[Slingshot guide](slingshot.md) explains how cluster labels affect
lineage membership, curve fitting, and weights.

## Monocle 3

<a id="from-principal-components-the-umap-step-and-cluster_cells"></a><a id="comparing-cell-order-with-monocle-3-in-r"></a><a id="from-raw-counts-the-size-factors-and-preprocess_cds"></a><a id="how-preprocessing-uses-memory"></a><a id="approximate-simpleppt-core"></a>

Choose a starting point in the [Monocle 3 guide](monocle3.md).
For raw counts, pass cells in rows. For an existing embedding, keep cell
IDs and root indices aligned with the embedding rows.

## License notices

TENEX uses [Apache-2.0](licensing.md). Third-party code retains its own
license as detailed in `tenex/THIRD_PARTY_NOTICES`. Parts of
`tenex.pseudotime` contain code ported or derived from permissively licensed
projects, among them NumPy, SciPy (ARNAUD and ARPACK),
scikit-learn, Scanpy, umap-learn, Numba, OpenBLAS, LAPACK, Arm
Optimized Routines, and Sun fdlibm. Their notices and license texts are listed
in `THIRD_PARTY_NOTICES`, which is installed as `tenex/THIRD_PARTY_NOTICES`.
Each of these projects except Sun fdlibm also has a folder with its notice
under `tenex/csrc/third_party/`. The fdlibm notice is kept in the header that
follows that code (`tenex/csrc/trajectory/elementary/log1p.h`, entry 20 of
`THIRD_PARTY_NOTICES`). Source files that follow such code name their origin
and point to these notices. The binary80 arithmetic of
`tenex/csrc/trajectory/curve` adapts Berkeley SoftFloat 3e and
`tenex/csrc/trajectory/elementary` ports Arm Optimized Routines and Sun fdlibm
(`log1p`; all notices are retained). The exact Monocle 3 path follows the control flow of Monocle 3
(MIT). It compiles the Annoy headers (two comments shortened; on Windows the
memory-mapped index paths are compiled out, other code unchanged)
and uses modified adaptations of the Annoy index build and query code
(Apache-2.0, entry 14 of `THIRD_PARTY_NOTICES`, with the changes stated in
each file). The Slingshot path reproduces the results of Slingshot 2.20.0
(Street et al., 2018) without including its code; Slingshot and the other
methods reproduced this way are cited in [References](references.md). The random-number generator of the exact Monocle 3 path
retains the notice of the CPython statistics module (PSF-2.0), and the PCG32 generator
of its layout optimizer follows the PCG C library (MIT, entry 24 of
`THIRD_PARTY_NOTICES`). The spectral start of
the Monocle 3 UMAP step compiles the headers of Eigen 3.4.0 and Spectra 0.9.0
(MPL-2.0, file-level copyleft: those files keep their license; entry 23 of
`THIRD_PARTY_NOTICES` lists the one modified Spectra header and the Eigen
files under Apache-2.0, BSD-3-Clause or other permissive notices).

## CPU, CUDA, and reference benchmark

<a id="speed"></a>

The [pseudotime benchmark](benchmarks.md#cpu-cuda-and-reference-benchmark)
separates cell ordering from the time to estimate a network.
