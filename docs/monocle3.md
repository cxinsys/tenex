# Monocle 3

Start at the earliest stage for which you have data. Each input has one
row for each cell. Pass `root_cells` in the order used by that input.
The examples use the first cell as a placeholder for a known root.

| Starting point | Call | First step |
| --- | --- | --- |
| [Raw counts](#from-raw-counts-the-size-factors-and-preprocess_cds) | `monocle3(counts=counts, root_cells=[0])` | Estimate size factors |
| [Principal components](#from-principal-components-the-umap-step-and-cluster_cells) | `monocle3(pcs, root_cells=[0], reduce_dimension=True)` | Compute a UMAP embedding |
| UMAP coordinates | `monocle3(umap, root_cells=[0], reduce_dimension=False)` | Use the supplied coordinates |

Use one representation at a time. If you supply clusters, also provide
partitions or set `use_partition=False`.

## Order cells from supplied coordinates

This CPU example uses a synthetic curve in two dimensions. It skips
dimensionality reduction and clustering so you can inspect the graph step.

```python
import numpy as np
import tenex as tnx
from tenex.pseudotime import monocle3

t = np.linspace(0, 1, 128)
umap = np.column_stack([t, t**2])
pt = monocle3(
    umap, root_cells=[0], clusters=np.repeat([1, 2, 3, 4], 32),
    ncenter=12, use_partition=False, random_seed=42, device="cpu",
)
order = pt.argsort(stable=True).numpy()
print(len(order))  # 128
```

The direct call returns a vector of pseudotime values, one per cell.
Check for unreachable cells before [reordering expression
columns](pseudotime.md#order-a-small-example-on-the-cpu).

## Learn a graph from an embedding

`tnx.pseudotime.monocle3` runs the Monocle 3 steps `learn_graph` and
`order_cells` on a UMAP embedding (exact on the CPU; a CUDA device runs the
CUDA path), with several partitions, loop
closure and pruning, from the random-number state at `learn_graph` entry
(`random_seed` or the 626-word generator state as `rng_state`). It returns the
pseudotime and, on request, the principal graph, the cell projections and the
generator state after `learn_graph`. Its stages are native C++
implementations (`tenex/csrc/trajectory/`). On the CPU, in 188 Monocle 3 runs
over the 11 real datasets, synthetic edge cases and a 62,500-cell Tabula
Sapiens subset (default settings, no partitions, no loop closure, no pruning,
other node counts and core parameters, several seeds and root policies) every
output equals the reference bit for bit, including the random-number state after
`learn_graph`. The contract is Monocle 3 1.4.27 with OpenBLAS
0.3.33 at one thread on the Cooperlake/SkylakeX dispatch. The extension
reproduces those BLAS and LAPACK routines natively
(`tenex/csrc/openblas_native`, ported from OpenBLAS 0.3.33 and the LAPACK
3.12.0 it ships) and loads no BLAS library at run time. Its AVX-512, AVX2 and
scalar kernels are selected at run time and give identical results
(the developer hook `ob033_isa` forces one of `scalar`, `avx2` or `avx512`).

The steps over the cells run on the ATen intra-op threads
(`torch.get_num_threads()`, by default the number of physical cores, set with
`torch.set_num_threads` or `OMP_NUM_THREADS`). These steps are the Annoy
index builds and queries, the cells x principal points steps of SimplePPT and
the solve of its principal-point system. Every element keeps the operations
and every sum keeps the order of the one-thread run, so the outputs
are the same for every thread count. One Annoy index of each partition serves
both the density neighbors and the connection graph of `close_loop`, because
the first neighbors of a search are those of a search for fewer neighbors.
The Annoy index of the largest partition is built on one background thread
while the other indices, the partitions before it and its own k-means run (the
k-means does not use the neighbors), so for a while at most one thread more
than `torch.get_num_threads()` works. The queries run in the Morton order of
the cells, in chunks that the threads take in turn, and make the candidates of
each query unique with a stamped visited array instead of a sort. They return
the neighbors of Annoy's own query, so the outputs are unchanged bit for bit.
The k-means start-up assigns the cells
to their nearest centers on the threads. Its later transfer passes test only
the clusters that can still take a cell, and its tests of all clusters use
AVX2 kernels when the CPU has them (the developer hook `kmeans_isa` requests
`scalar` or `avx2`, and an unavailable request is an error). SimplePPT holds its cells x
principal points assignment in row tiles of about 16 MiB. The whole matrix is
kept only with `return_details=True`, which returns it in `details["partitions"]`.

In each SimplePPT iteration the weight of a cell on a principal point is
`exp(-(d - d_min) / sigma)`, with `d` their squared distance and `d_min` the
smallest one of the cell. It is exactly +0 when the exponent is below -746,
because the C math library returns +0 there (checked once). The CPU soft
assignment therefore forms the distances of a cell only to the principal
points that a certified bound does not rule out. The points are binned on a
grid, and a bin is skipped only when its distance to the cell proves that the
exponent of each of its points is below -746, with margins that cover every
rounding of the computed distance. The weights that are formed, the row and
column sums and the product with the cells keep the operations and the orders
of the computation over all points, so the outputs are unchanged bit for bit.

Every partition (all cells with `use_partition=False`) needs at least four
cells; Monocle 3 stops with an error on partitions of one to three cells.
TENEX checks this and its other input rules before any numerical work and
raises a `ValueError` that names the reason, for example
`Monocle 3: input outside the supported reference scope: partition 3 contains
2 cells; ...`. With `device="cuda"` the same checks run first and raise the
same errors. Labels that `cluster_cells` computes on the analyzed cells
usually meet this rule; cluster and partition labels carried over from a
larger data set to a subset of its cells can leave partitions of very few
cells.

The exact SimplePPT path uses the reference `exp` and `log` implementations
in TENEX for soft assignments and the objective. This fixes the rounding
order across host math libraries. Initialization and partition statistics
still use host math functions for cell densities, center counts, normal
deviates and normal tails. These steps can differ in the last bits between
hosts. The approximate SimplePPT core (`path="tiled"`, also taken by
`"auto"`) uses the TENEX port of `exp` and gives the same bits on the CPU and
on every GPU model. Only `path="dense"` uses ATen for `exp` and other PyTorch
operations, so its results can differ in the last bits between hosts and GPU
models.

Each SimplePPT iteration inverts twice the Laplacian of the principal tree plus
a diagonal. Its LU factors keep a few non-zeros per row, so from 256 principal
points on the solve forms only the products whose factors are both non-zero,
in the order and partial sums of the reference DGESV. The pivots and every
non-zero value of the inverse are those of DGESV, and the principal points are
unchanged bit for bit. A system whose factors fill in goes back to DGESV.

Known limit: with 256 or more principal points in a partition, the
reciprocal condition number that dgecon estimates can differ from the reference
in the last bits, because the DASUM kernel of the reference depends on the
64-byte alignment of its buffer, which differs between the reference and TENEX.
The reference uses that number only for the singularity test of its solve, so a
difference can matter only for a system at that threshold.

```python
pseudotime, details = tnx.pseudotime.monocle3(
    umap,                      # float64, cells x 2
    root_cells=[0],
    clusters=clusters_codes,   # one-based codes of clusters(cds)
    partitions=partition_codes,
    cell_names=adata.obs_names,
    random_seed=0,
    return_details=True,
)
```

`tnx.pseudotime.monocle3_simpleppt_approximate` keeps an approximate
SimplePPT core for CPU and CUDA. It uses a different initialization and
geodesic and is not a Monocle 3 replacement. It requires an explicit
`n_nodes`.

## From principal components: the UMAP step and `cluster_cells`

`tnx.pseudotime.monocle3` and `tnx.pseudotime.run("monocle3", ...)` also start
from the principal components: an input with other than two columns, or
`reduce_dimension=True` (for AnnData, `obsm["X_pca"]` when there is no
`obsm["X_umap"]`). The two upstream steps of the Monocle 3 pathway then run
first, on the device of the call. Both are also separate calls in
`tnx.pseudotime.ops`:

- `ops.umap_embedding(pcs)` runs the Monocle 3 step
  `reduce_dimension(reduction_method = "UMAP")` with its defaults and returns
  a `UMAPEmbedding`. It holds the stored UMAP coordinates, the generator state
  after the step and the initial coordinates that were used (`"spectral"`, or
  `"pca"` for a disconnected neighbor graph). When the UMAP step runs inside
  `monocle3` and neither `rng_state` nor `random_seed` is given, `learn_graph`
  starts from that generator state.
- `ops.cluster_cells(embedding)` runs `cluster_cells()` with its defaults
  (Leiden communities with the CPM quality, resolution `1e-4`, two
  repetitions, seed 42, and the partitions at `partition_qval = 0.05`) and
  returns a `CellClusters` with the one-based clusters and partitions.
  `monocle3` runs it on the UMAP coordinates when neither `clusters` nor
  `partitions` is given. `partitions` without `clusters` raises `ValueError`.

`umap_options` and `cluster_options` of `monocle3` pass keyword arguments to
the two steps (`device` and `return_details` are those of the call). With
`return_details=True`, `details["reduce_dimension"]` and
`details["cluster_cells"]` hold the results of the steps that ran.

```python
pseudotime, details = tnx.pseudotime.monocle3(
    pcs,                       # cells x principal components (float32 or float64)
    root_cells=[0],
    return_details=True,
)
umap = details["reduce_dimension"].embedding     # the stored UMAP coordinates
```

On the CPU both steps are exact. The angular Annoy neighbors, the fuzzy
neighbor graph, the spectral initial coordinates, the gradient descent of the
layout, the placement of the cells into that layout (the coordinates that
Monocle 3 stores), the generator state after the step, the neighbor graph of
the clusters, the Leiden membership, quality and modularity, and the
partitions equal Monocle 3 1.4.27 in R at one thread bit for bit, on every
`torch.get_num_threads()`. So do the pseudotime and the principal points of
`learn_graph` and `order_cells` that follow. The spectral start uses the
eigensolver of Spectra 0.9.0 on Eigen 3.4.0 (MPL-2.0, vendored in
`tenex/csrc/third_party`). The principal-component start of a disconnected
graph needs at least six input dimensions.

By default the CUDA path accelerates cell-level work. The results are
deterministic for a fixed seed on one GPU model whatever the memory plan: a
stage splits into batches when the device memory is short, and a device
without room for the least unit of a stage raises an error before it.

- Up to 200,000 cells (the defaults `neighbor_search=None` and `layout=None`)
  the Annoy index of the exact path is built on the host and searched on the
  GPU with the same walk, and the layout and the placement run the serial
  method of the exact path on the host. The coordinates, the generator state,
  the clusters and the partitions are then those of the exact path bit for
  bit.
- Above 200,000 cells the defaults take the exact nearest cells by the
  binary32 angular distance of the index on the GPU (`neighbor_search="exact"`,
  no index to build) and the parallel layout (`layout="parallel"`): the edges
  are colored so that the edges of a color move distinct cells, and the
  negative samples come from a counter-based generator. Its results are another
  sample of the variation of Monocle 3 across seeds, not the bits of the exact
  path. Both options can be set explicitly at every size on a CUDA device and
  raise `ValueError` on the CPU.
- `cluster_cells` searches the same two-dimensional Annoy index on the GPU up
  to 200,000 cells and takes the exact nearest cells above
  (`neighbor_search`). The communities and the partitions run on the host.

## Comparing cell order with Monocle 3 in R

!!! note "Development feature"
    The CUDA argument `reference=True` below requires a
    [development build](installation.md#development-features).
    To run the comparison with a published wheel, omit `reference` and
    set `device="cpu"`.

Use the same principal components in the same cell order, the same root and
the same graph settings. For a single graph over all cells, run Monocle 3
1.4.27 with one OpenBLAS thread (`OPENBLAS_NUM_THREADS=1` before starting R).

```r
cds <- reduce_dimension(cds, reduction_method = "UMAP", preprocess_method = "PCA",
                        umap.fast_sgd = FALSE, cores = 1)
cds <- cluster_cells(cds, reduction_method = "UMAP", random_seed = 42)
cds <- learn_graph(cds, use_partition = FALSE, close_loop = TRUE)
cds <- order_cells(cds, root_cells = colnames(cds)[1])
```

```python
pt = tnx.pseudotime.monocle3(
    pcs, root_cells=[0], device="cuda", reference=True,
    cluster_options={"random_seed": 42}, use_partition=False, close_loop=True,
)
```

The Leiden seed defaults to 42. In R a seed of zero leaves Leiden unseeded.
Leave the top-level `random_seed` and `rng_state` unset so graph learning
continues from the generator state after UMAP. When supplying UMAP coordinates
directly, pass the R generator state at graph entry as `rng_state` for a replay.

Small rounding differences can change the tree when two principal points
nearly coincide. On CUDA, `reference=True` selects the serial UMAP layout,
Annoy searches and Louvain draws at every input size. SimplePPT runs on the
CPU using the reference summation order and linear solve. The GPU still
searches the Annoy indices and finds the nearest principal points. Allow
extra CPU time and host memory for large graphs. Explicitly incompatible
options raise an error before processing. On CPU these settings are already
the defaults. The reference covers the same inputs and R arithmetic described
above. Different seeds or BLAS configurations can change the R result.

## From raw counts: the size factors and `preprocess_cds`

`tnx.pseudotime.monocle3(counts=X, root_cells=...)` runs the full Monocle 3
workflow on CPU or CUDA. It estimates size factors as in `new_cell_data_set`,
then runs `preprocess_cds` (method `"PCA"`), `reduce_dimension`,
`cluster_cells`, `learn_graph` and `order_cells`. Supply either `counts` or
`embedding`. The counts are a cells x genes matrix, the orientation of AnnData and
of every other input of `tnx.pseudotime` (a Monocle 3 matrix of genes x cells
is passed transposed, for example `counts_matrix.T` of a SciPy CSC matrix,
which is a CSR matrix without a copy). Accepted inputs are SciPy sparse
matrices (CSR as it is; CSC, COO, BSR, DIA, LIL and DOK converted to CSR after
a check of their arrays; the stored zeros of CSR, CSC, COO, LIL and DOK are
kept as stored entries, while BSR and DIA hold none: the zeros of the blocks
of BSR and of the diagonals of DIA are dropped), torch tensors (dense, or sparse CSR, CSC or COO, also on a
GPU, where they are read on the host), NumPy arrays and data frames. Dense
input stores its values other than zero, as `new_cell_data_set` does.
TENEX converts SciPy and PyTorch COO values to float64 before summing
duplicate entries. This preserves totals that exceed the input dtype.
Duplicate entries in the other formats raise `ValueError`. These are two
stored entries of a gene in a cell of CSR or CSC input, a block column
repeated in a block row of BSR input, an index repeated in a row of LIL input
and an offset repeated in DIA input.
`preprocess_options` passes keyword arguments to `preprocess_cds` (for example
`num_dim`, `norm_method`, `use_genes` with `gene_names`, `size_factors`, or
`method="LSI"`, after which the UMAP step runs from the LSI matrix as
`reduce_dimension(preprocess_method = "LSI")` does). With
`return_details=True`, `details["preprocess_cds"]` holds its result.

```python
pseudotime, details = tnx.pseudotime.monocle3(
    counts=adata.X,            # cells x genes raw counts (SciPy CSR)
    root_cells=[0],
    cell_names=adata.obs_names,
    return_details=True,
)
pcs = details["preprocess_cds"].pca    # reducedDims(cds)$PCA
```

Both steps are also separate calls in `tnx.pseudotime.steps` (and
`tnx.pseudotime.ops`):

- `steps.estimate_size_factors(counts, *, round_exprs=True,
  method="mean-geometric-mean-total", device="cpu")` returns a `SizeFactors`.
  The size factor of a cell is the total of its counts, each rounded half to
  even, divided by the geometric mean of the totals of all cells (the mean of
  the logarithms as R forms it, with an extended-precision sum and one
  correction pass). A NaN size factor becomes 1. The method
  `"mean-geometric-mean-log-total"` takes the logarithms of the totals instead.
- `steps.preprocess_cds(counts, *, size_factors=None, method="PCA",
  num_dim=50, norm_method="log", use_genes=None, pseudo_count=None,
  scaling=True, gene_names=None, device="cpu", return_details=False)` returns
  a `PrincipalComponents` with `pca` (the scores), `svd_v`, `svd_sdev`,
  `svd_center`, `svd_scale`, `prop_var_expl`, `genes_kept` (the zero-based
  genes of the rows of `svd_v`), `rng_state` (the 626-word generator state
  after the step), `converged`, `device` and `details`. With `method="LSI"` it
  returns a `LatentSemanticIndexing` with `lsi` (the scores), `svd_v`,
  `svd_sdev`, `col_sums`, `row_sums`, `num_cols`, `scale_factor`,
  `genes_kept`, `rng_state`, `converged`, `device` and `details` (the model
  that Monocle 3 keeps with `reducedDims(cds)$LSI`). `size_factors=None`
  computes them with the defaults above. `use_genes` takes gene names of
  `gene_names` or zero-based column indices, in their order, duplicates kept.

`preprocess_cds` normalizes every stored count `x` of a cell with size factor
`sf` as `log2(x / sf + 1)` (`"log"`), `x / sf` (`"size_only"`) or `x`
(`"none"`) and keeps the genes whose normalized values have a finite sum other
than 0. PCA then centers and scales them (with `scaling`) and computes the
leading `k = min(num_dim, min(n_kept, n_cells) - 1)` singular triplets of the
cells x kept genes matrix by the augmented implicitly restarted Lanczos
bidiagonalization of Baglama and Reichel (working dimension `k + 7`,
tolerance `1e-5`, at most 1000 restarts, a random start from
`set.seed(2016)`). Fewer than six cells or kept genes take the full SVD. The
scores are `U d`. LSI forms the TF-IDF matrix instead:

- the term frequency `x / s` of every value, with `s` the sum of the kept
  values of its cell (`col_sums`), as `log1p(1e5 x / s)`;
- times the inverse document frequency `log(1 + n_cells / n_g)` of its gene,
  with `n_g` the number of cells with a positive value (`row_sums`).

LSI then takes the leading `k` singular triplets of the cells x kept genes
TF-IDF matrix in the same way, without centering or scaling, and its scores
are `U %*% diag(d)` as a matrix product. `svd_sdev` is
`d / sqrt(max(1, n_cells - 1))` for both methods.

Both steps give the results of Monocle 3 1.4.27 in R 4.4.3 with OpenBLAS
0.3.33 at one thread bit for bit, on the CPU at every
`torch.get_num_threads()` and on a CUDA device. These results are the size
factors, the normalized values, the kept genes, the column statistics, the
start vector, the singular values and vectors, the scores, the rotation,
`svd_sdev`, `prop_var_expl` (PCA), `col_sums` and `row_sums` (LSI), the
restarts and products of the SVD, and the generator state after the step. The
reference runs that give numbers in R are these:

- PCA on the sparse normalization path: 19 runs on synthetic sets with stored
  zeros, non-integer counts, a constant gene, 7 kept genes that never
  converge, 5 kept genes on the full-SVD branch, 995 genes x 80 cells and
  12,000 cells, every `norm_method`, `scaling=False`, `use_genes` and
  `num_dim=10`, and two real sets of 1,087 and 1,012 cells with 15,099 and
  30,452 genes.
- PCA with `num_dim` 125, 150 (1,087 cells) and 200, whose working
  dimensions are above 128, and with `num_dim` 79 of 80 cells.
- PCA on the dense normalization path: 10 runs with pseudo counts 0, 0.5, 2
  and 3 (`"log"`) and 1 and 2 (`"size_only"`), with and without scaling, on
  synthetic sets and on 1,087 cells.
- LSI: 18 runs on the synthetic sets above, every `norm_method`, the dense
  normalization path (pseudo count 2, and 1 with `"size_only"`), `use_genes`
  with duplicates, `num_dim` 10 and 150, the full-SVD branch and the three
  larger sets.

The pseudotime of the whole pathway from counts equals the reference bit for
bit on the five pathway sets with PCA and on four sets with LSI (synthetic
sets of 400 and 600 cells, and the two real sets).

### Normalization and numerical differences

The normalization uses a port of the `log2` of Arm Optimized Routines, and
LSI uses a port of the `log1p` of Sun fdlibm and of the `log` of Arm
Optimized Routines, all with the results of the C math library of the
reference. The small SVD of every restart uses the DGESDD of OpenBLAS 0.3.33
(`tnx_ob033::dgesdd`, a variant of the LAPACK port of
`tenex/csrc/openblas_native` used only here).

A `pseudo_count` other than the default with `"log"` (other than 1) or
`"size_only"` (other than 0) makes the normalized matrix dense, as in Monocle
3 (`log2(x / sf + p)` or `x / sf + p` in every entry). PCA then takes the
variant of the truncated SVD that Monocle 3 reaches for a dense matrix. That
variant has its own products, acceptance and restart rules. LSI drops the
TF-IDF values that are 0 and continues on a sparse matrix.

Differences from Monocle 3, by design:

- Cells without counts raise `ValueError` in `estimate_size_factors`, naming
  the cells. Monocle 3 keeps no size factors then (with a warning) and its
  `preprocess_cds` stops with an error.
- A kept gene with the same normalized value in every cell (zero standard
  deviation) with `scaling=True` (PCA) raises `ValueError`, naming the genes.
  Monocle 3 does not check this on its sparse path and returns NaN scores. On
  its dense path it stops with an error.
- LSI raises `ValueError` where its TF-IDF matrix is not finite. These cases
  are a cell whose kept values sum to 0, a kept gene without positive values,
  and negative normalized values below the range of `log1p`. Monocle 3
  returns NaN results there.
- LSI with one component (`num_dim=1`) raises `ValueError` unless the
  singular value lies in [1, 2). Monocle 3 forms `diag(d)` of a single value
  as an identity matrix of size `floor(d)`, and R stops with a dimension error
  in the matrix product for the other values.
- Counts that are not finite raise `ValueError`.
- A `pseudo_count` that is not finite (NaN or infinity) raises `ValueError`.
  Monocle 3 accepts it, and its run then ends without kept genes.

`num_dim` is limited by the working dimension `k + 7` of the truncated SVD,
which may be at most 17,514 (the workspace of the small SVD of every restart
is counted in 32-bit integers); a larger one raises `ValueError` before the
SVD. Before any work the CPU path compares an upper bound of its host memory
(the largest of its phases, with the size factors when the call makes them)
with the memory that is available, and raises `MemoryError` stating both when
it does not fit. Both devices check the arguments first, then the host memory,
then (on a GPU) the device, with the copies of the results that the call
makes on the device, and only then make the size factors, so the same input
gives the same exception on both.

### Sparse products on CUDA

With a CUDA device, the following stages run on the GPU, each value in the
order of the CPU path:

- the normalization, the order of the entries by gene and by cell, and the
  gene sums;
- the column statistics (PCA) and the TF-IDF values (LSI);
- the Gram-Schmidt passes (in the order of the DGEMV kernels of OpenBLAS) and
  the restart products of the SVD for the bases that the device holds;
- the sparse products of the SVD whose estimated time is shorter there.

A sparse product forms the value of a cell (`A x`) or of a kept gene
(`A^T z`) as one sequential chain over its stored entries. On the GPU one warp
forms a chain, so a product takes at least the time of its longest chain (78
ns for each entry on an RTX PRO 6000) and the time of all its entries and
chains at the rate of the device (61 ps for each entry, 230 ps for each
chain); on the host the threads share the chains (in timed runs of the call,
about 566 ps for each entry and 5.6 ns for each chain divided by the square
root of the threads). Each product runs where these fixed estimates, with the
move of a column of the left basis between host and device, give the shorter
time: the products `A^T z` of a few long genes run on the host, and the
products `A x` of many cells mostly on the GPU. When the host memory does not
hold the arrays that this placement keeps on the host, both compressed forms
stay on the GPU as far as it holds them (the same bits, only the time
changes). This check counts the other stages in their smallest batches, so the
forms move only when the host memory cannot hold the SVD arrays that the
placement keeps there. They stay when smaller batches of another stage fit, or
when another stage exceeds the host memory anyway. The arrays of the
SVD that a product or a basis needs live where its operations run, and the
operations on the host are those of the CPU path. The norms, the inner
products and the partial sums of the restart products that the reference forms
with long sequential chains run on the host from copies of the vectors. So do
the small SVD and the control of the method. The results are those of the CPU
bit for bit, wherever each operation runs.

The pseudotime of the pathway from counts on a GPU has a Spearman correlation
of 1.000000 with that on the CPU on the sets of 1,087, 1,012 and 12,000
cells, with PCA and with LSI. On the two real sets it is identical. On the
12,000 cells the later CUDA steps leave relative differences up to `7e-14`.
The runtimes below come from one timed run each (the CUDA call after one
warm-up run on a subset of the cells), with one RTX PRO 6000 GPU and 32 host
threads (synthetic counts of `tests/test_monocle3_preprocess.py`, and for the
1,000,000 cells counts of 30 genes with 7 of them empty):

| Input | Method | CUDA path | CPU path |
|---|---|---|---|
| 1,087 cells x 15,099 genes | PCA | 0.27 s | 0.61 s |
| 1,087 cells x 15,099 genes | LSI | 0.25 s | 0.60 s |
| 12,000 synthetic cells x 2,000 genes (7.7 million stored counts) | PCA | 0.56 s | 1.39 s |
| 12,000 synthetic cells x 2,000 genes (7.7 million stored counts) | LSI | 0.51 s | 1.56 s |
| 100,000 synthetic cells x 3,000 genes (96 million stored counts) | PCA | 12.7 s | 16.3 s |
| 100,000 synthetic cells x 3,000 genes (96 million stored counts) | LSI | 17.5 s | 24.9 s |
| 1,000,000 synthetic cells x 30 genes (6.7 million stored counts) | PCA | 10.8 s | 26.7 s |
| 1,000,000 synthetic cells x 30 genes (6.7 million stored counts) | LSI | 0.69 s | 1.21 s |

## How preprocessing uses memory

TENEX checks the host memory required for preprocessing before it checks
device memory. The host estimate includes the largest working set of any
stage, the results, and space for thread stacks and allocator buffers. It
covers the preprocessing arrays after conversion of the input to compressed
rows. Allow additional memory for the original input, the conversion and
the first initialization of CUDA. A process that has already initialized
its worker threads may use less additional memory than the estimate.

When device memory is limited, TENEX processes cells in batches. Each gene
sum continues in cell order across batches. The stable sort handles at most
`2^31 - 1` entries at once. Column statistics and TF-IDF calculations use
blocks of genes or cells. The SVD can keep compressed matrices and basis
vectors on the host and perform the corresponding operations there.
The order of arithmetic stays fixed as the batch sizes change.

The dense normalization path and matrices with fewer than six cells or
retained genes use the host implementation. In these cases,
`details["on_device"]` is `False`. For a CUDA request, the device still
needs space for the results.

If the host cannot hold the required arrays, TENEX raises `MemoryError`.
If the device cannot hold the smallest unit of work or the result tensors,
TENEX raises `MemoryRefusalError`, a subclass of `ValueError`. The checks
use the memory available at the time of planning. Other processes can
change that amount during execution.

## Approximate SimplePPT core

Two implementations of the same algorithm are available through `path`.
`"auto"`, the default, runs `"tiled"`.

- `"dense"` is kept as a reference. It forms
  cells x nodes matrices for the k-means and soft assignments and nodes x
  nodes matrices for the spanning tree and the update of the principal points
  (a dense solve) with PyTorch operations. Their reductions round differently
  on different GPU models, so its results depend on the GPU model: about
  1e-13 relative, and about one changed discrete choice (such as a closest
  edge) per 7,490 to 10,000 cells. Its peak device memory is about 49 bytes for
  each pair of a cell and a node, plus the K x K matrices. On an RTX 2080 Ti
  (11,264 MiB) it fits up to products N K of about 1.97e8 (development
  measurements: for example 1,965 nodes for 100,000 cells and 7,917 for
  25,000), fewer when K approaches N.
- `"tiled"` keeps O(N D + K D) memory and one tile of partial sums. The passes
  over the cells run on tiles of whole chunks of 256 cells. The spanning tree
  is grown from the principal points without the distance matrix, and the
  update solves the system with the
  sparsity of the tree by elimination from the leaves, in O(K D) operations
  instead of O(K^3).
- Both paths refuse a `sigma` so large that every soft weight of the first
  soft assignment rounds to 1 (far above the squared distances): that
  assignment carries no information and the update puts every principal
  point at the mean of the cells, so they raise `ValueError`. A smaller
  `sigma` that is still above the squared distances passes and pulls the
  principal points toward the mean.
- The spanning tree of the tiled path is the one minimum spanning tree
  (forest) under the order of the edges by (weight, smaller index, larger
  index). The order is strict, so the tree does not depend on the algorithm
  that finds it. The CPU and the GPU run Boruvka rounds (each component adds
  its smallest edge to another component). They give the tree that Kruskal's
  algorithm gives in that order, and that a scan from point 0 gives (each step
  adds the smallest edge that leaves the tree). Equal weights arise when principal
  points coincide or are equally spaced, for example when nodes without cells
  are placed exactly between their neighbors. Without equal weights the tree
  is the cluster tree of the dense path. With them the order selects one tree
  of minimum total weight, which can differ from the tree of the dense path
  (the heap rules of the cluster tree); both are equally valid minimum
  spanning trees. Coinciding points (zero weight) are not joined directly.
- On the CPU and the GPU the cells and the principal points are ordered along
  a space-filling curve, in groups of 32 nearby points (the threads of a warp
  on the GPU). Lower bounds with rounding margins then skip the principal
  points that cannot be the nearest one of a cell, the soft weights that are
  exactly zero, and the edges that cannot be the closest edge of a cell (the
  boxes of the edges are widened to hold every point that the rounded
  projection can compute). The skipped terms would add nothing or lose every
  comparison, so the results do not change. The passes over the cells thus
  take time for the pairs of nearby cells and principal points instead of all
  N K pairs.
- In each Boruvka round every component keeps the smallest weight found so far
  for an edge that leaves it, and the search of each principal point skips the
  points that are farther than that weight. A skipped edge is heavier than an
  edge already found from the same component, so it can be neither the
  smallest edge of the component nor equal to it, and the tree is the same in
  every run. On the GPU the search of the points of a warp is split over
  several warps.
- Every sum over cells of the tiled path adds the cells of a chunk in order
  and then the chunk sums in chunk order, exp and log are the table functions
  shared by the host and the device, and every other step is one binary64
  operation in a fixed order. The tiled path therefore gives the same bits on
  the CPU (for every thread count) and on every GPU model for every
  `tile_cells`. Tests compare them on `sm_75`, `sm_89` and `sm_120`.
- On the CPU the soft-assignment passes and the nearest-point searches run
  AVX-512, AVX2 or scalar loops, chosen at run time
  (the developer hook `tiled_isa` requests one of `scalar`, `avx2` or
  `avx512`, and an unavailable request is an error). The vector loops apply the scalar operations lane by lane (no
  fused multiply-add, the same table exp, the same smallest (distance, index)
  rule), so all three give the same bits.
- `"tiled"` is not slower than `"dense"` at any size measured (development
  timings, 459 to 1,136,218 cells). Up to 1,000 cells on an RTX PRO 6000 both
  take 13 to 22 ms (within 3%, below the run-to-run variation); from 5,000
  cells the tiled path is faster there, from 1.6 times (skin) to 15 times
  (Tabula Sapiens, 100,000 cells). At 459 to 10,000 cells it is 2.3 to 13
  times faster on an RTX 2080 Ti, 3 to 5 times on an RTX 4090 and 3 to 11
  times on one CPU core.

The two paths compute the same quantities with sums in different orders. On
the 18 inputs of the pseudotime benchmark that the dense path completes (459
to 100,955 cells, 90 to 8,175 nodes) the pseudotime of the tiled path differs
from that of the dense path by at most 1.7e-10 (5.2e-12 of its range). One
minus the Pearson or Spearman correlation is at most 2.2e-16, and the
principal points differ by at most 8.7e-12. The principal graphs are the same
except one of 8,174 edges for CeNGEN with 100,000 cells. The closest edge of a
cell is the same for 99.6% to 100% of the cells. For the other cells the
closest point is the node that both edges share, at squared distances that
differ by at most 8e-15.
