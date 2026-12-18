# Pseudotime

TENEX orders cells along a trajectory before it computes transfer entropy. The
`tenex.pseudotime` module provides CPU and CUDA implementations of DPT,
PAGA-DPT, Slingshot, and an approximate SimplePPT
principal graph, and the exact Monocle 3 pipeline on the CPU. Final arrays
are returned as PyTorch tensors or, with
`output="cupy"`, as CuPy arrays that share the device memory.

Reference compatibility and native execution are distinct guarantees. The
default DPT eigensolver is a native C++ and CUDA replay of SciPy 1.18.1
`eigsh`, which reproduces Scanpy 1.12.4 bit for bit for exact neighbors with
one BLAS thread (see below). A native Lanczos solver is available as
`eigensolver="lanczos"`. It agrees within floating-point
tolerance but need not produce identical bits. Its cuBLAS and cuSOLVER calls
make the bits depend on the GPU model (the RTX 2080 Ti and RTX 4090 differ from
the RTX PRO 6000 on skin, CeNGEN 10,000 cells and zebrafish 1,000 cells), so it
cannot be pinned. The default `eigensolver="native"` gives the same bits on
every GPU model and on the CPU. `eigensolver="arpack"` names the eigsh call of
the ARPACK path of Scanpy and runs the native replay of that call, so it gives
the results of `"native"` without SciPy. Slingshot reproduces the smoothing
spline of its reference natively on the CPU and on CUDA, and its lineage paths,
pseudotime, and curve weights are all compared explicitly with Slingshot 2.20.0.

The compiled extension `tenex._ext.pseudotime` carries ABI version 8. A
missing, incompatible or outdated AOT extension raises an error. TENEX does
not compile a replacement automatically or change the requested device.
Rebuild and install the wheel after updating native sources. A development
JIT build is a separate explicit choice made before the first call through the
developer hook `pseudotime_jit` (`tenex._hooks.override(pseudotime_jit="1")`),
and it requires a complete CUDA toolkit for CUDA calls.

## Python API and end-to-end use

`tnx.pseudotime.run` calls any of the methods below with one signature and
returns a `PseudotimeResult`. `tnx.trajectory_grn` passes such a result to the
native TE pipeline on the same GPU, so the expression matrix, the pseudotime
and the lineage weights never travel through the host. Both functions only
convert containers, check arguments and package results. Every numerical
step runs in the native call of the method or of the pipeline.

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

`tnx.pseudotime.dpt` reproduces the diffusion pseudotime of Scanpy
(`sc.pp.neighbors`, `sc.tl.diffmap` and `sc.tl.dpt` with their defaults).
It runs on the device of the input by default (`device=None`): on the CPU for
a NumPy array. Pass `device="auto"` or `"cuda"` for the GPU.

```python
import numpy as np
import tenex as tnx

pca = np.load("pca.npy")                       # (n_cells, n_components) float32
pt = tnx.pseudotime.dpt(pca, root=0)            # native eigsh replay (default)
pt_lanczos = tnx.pseudotime.dpt(pca, root=0, eigensolver="lanczos")
pt_ref = tnx.pseudotime.dpt(pca, root=0, eigensolver="arpack")  # native replay of the eigsh call of Scanpy's ARPACK path
order = pt.argsort(stable=True).cpu().numpy()   # cell order for TENEX
```

The low-level building blocks are available under `tenex.pseudotime.ops`.

| Function | Reference |
|---|---|
| `ops.knn(data, k)` | `NearestNeighbors(n_neighbors=k, algorithm="brute").kneighbors(data)` of scikit-learn |
| `ops.scanpy_neighbors(data, 15)` | the neighbors that `sc.pp.neighbors` passes to UMAP |
| `ops.smooth_knn_dist(dist, k)` | `smooth_knn_dist` of umap-learn |
| `ops.umap_connectivities(idx, dist)` | `fuzzy_simplicial_set` of umap-learn, as called by Scanpy |
| `ops.transitions_sym(conn)` | `Neighbors.compute_transitions` of Scanpy |
| `ops.diffusion_map(transitions, 15)` | `Neighbors.compute_eigen` of Scanpy: native replay of SciPy 1.18.1 `eigsh` by default, `solver="lanczos"` or `solver="arpack"` optional |
| `ops.dpt_from_diffmap(evals, evecs, root)` | `sc.tl.dpt` |
| `ops.estimate_size_factors(counts)` | `estimate_size_factors()` of Monocle 3 1.4.27, as `new_cell_data_set` calls it (see [Monocle 3](#from-raw-counts-the-size-factors-and-preprocess_cds)) |
| `ops.preprocess_cds(counts)` | `preprocess_cds(method = "PCA")` of Monocle 3 1.4.27 with its defaults (`method="LSI"`: `preprocess_cds(method = "LSI")`) |
| `ops.umap_embedding(pcs)` | `reduce_dimension(reduction_method = "UMAP")` of Monocle 3 1.4.27 with its defaults (see [Monocle 3](#from-principal-components-the-umap-step-and-cluster_cells)) |
| `ops.cluster_cells(umap)` | `cluster_cells()` of Monocle 3 1.4.27 with its defaults |

### Native eigensolver contract

The default eigensolver replays `scipy.sparse.linalg.eigsh(T, k=n_comps,
which="LM", v0=numpy.random.RandomState(random_state).standard_normal(n))`
on the float64 copy of `transitions_sym` in its stored order. It follows the
Arnaud implicitly restarted Lanczos code of SciPy 1.18.1 step by step and the
operation order of the `libscipy_openblas` 0.3.31 SkylakeX kernels at one BLAS
thread, including the x87 extended-precision `dnrm2`. The CPU version uses
self-contained kernels and refuses to run when the host arithmetic differs
from that contract. The CUDA version keeps every intermediate on the device.

* On the CPU the loops over the cells (the operator, the DGEMV 'T' blocks and
  'N' rows of the reorthogonalization, the restart update) run on the ATen
  intra-op threads (`torch.get_num_threads()`). The reorthogonalization and
  restart loops use AVX2 kernels when the CPU has them
  (the developer hook `dpt_cpu_isa` requests `scalar` or `avx2`, and an
  unavailable request is an error). A vector lane holds one row, or one of the four DGEMV 'T' lanes of a
  column, with the operations of the scalar code, so the eigenvectors are the
  same for every thread count and instruction set.
* `random_state` must be an integer in [0, 2**32 - 1]. `None` is treated as 0,
  because Scanpy's global NumPy random state cannot be reproduced natively.
* `subspace_dim` applies only to `eigensolver="lanczos"`.
* With several OpenBLAS threads, SciPy itself changes the eigenvector bits
  above about 14,865 cells. Reference runs should pin `OPENBLAS_NUM_THREADS=1`.
* If the Krylov space becomes exactly invariant, SciPy restarts from an
  unseeded random vector and is not reproducible. The native solver stops
  with an error instead. Three cells always lead there in `dpt` and `paga`,
  so with `eigensolver="native"` or `"arpack"` they need at least four cells
  and raise `ValueError` for three before any computation
  (`eigensolver="lanczos"` takes three).

### Explicit reference settings

Bit identity with Scanpy depends on how scikit-learn computed the neighbors on
the reference machine. These settings are keyword arguments of `knn`, `dpt`,
and `paga`.

| Argument | Accepted values | Default when omitted |
|---|---|---|
| `ddot_kernel` | `"skylakex"`, `"haswell"`, optionally with `"_scalar"` or `"_vectorized"` | `"skylakex"` |
| `n_threads` | positive integer | `1` |
| `chunk_size` | positive integer | `256` |
| `strategy` | `"auto"`, `"parallel_on_X"`, `"parallel_on_Y"` | `"auto"` |
| `sort_variant` | `0` (scikit-learn before 1.9), `1` (1.9 and later) | `1` |

* Invalid explicit settings raise `ValueError`, including `chunk_size=0`,
  booleans and floats. Environment variables and installed reference packages
  do not determine the native defaults.
* Native `dpt` and `paga` use a fixed numerical profile without importing
  SciPy, scikit-learn, joblib, threadpoolctl or Numba to discover settings.
  Supply explicit settings to reproduce another supported reference profile.
* `dpt(return_details=True)` checks its keyword arguments and converts its
  input as the call without details does. Undocumented arguments such as
  `metric` raise `TypeError`, and NumPy arrays with negative strides are
  rejected. With `eigensolver="native"` or `"lanczos"` the details come from
  the same single native call as the pseudotime, which releases the GIL.

Bitwise reference results also depend on details below the level of the
algorithm. The native DPT and PAGA-DPT paths reproduce the following ones.

- The squared norms follow the summation order of the OpenBLAS `ddot` kernel
  of the CPU (SkylakeX or Haswell), as scikit-learn computes them.
- When several neighbors are at the same distance, scikit-learn keeps the one
  that its heaps and its OpenMP split of the cells keep. The module replays
  these heaps for such cells. `n_threads` sets the OpenMP threads of the
  scikit-learn run to reproduce. The native default is one thread and does
  not inspect `OMP_NUM_THREADS` or the installed scikit-learn configuration.
- `exp` and `expf` follow Arm Optimized Routines (the build for CPUs with
  FMA), the algorithm of the C library (glibc 2.28 and later) that Numba
  calls inside umap-learn.
- `np.mean` inside umap-learn follows the one-thread reduction of Numba. It
  only matters for cells whose neighbors are all at distance zero.

### Exact neighbors

Scanpy computes exact neighbors below 8,192 cells and switches to approximate
neighbors (PyNNDescent) above that size. `tnx.pseudotime.dpt` always computes
exact neighbors, so on large datasets it matches Scanpy run with
`transformer="sklearn"`. The GPU proposes candidate neighbors in float32. A
rigorous error bound then certifies that the exact distances of these
candidates contain the true neighbors, and any cell that the bound cannot
certify is scored against all cells.

On the CPU, from 8,192 cells on, the cells are split by a k-d tree into
leaves of at most 128 cells, each with the box of its coordinates. The cells
of a leaf visit the tree nearest first and consider only the leaves that a
rigorous lower bound (the distance to the box, with the error bound of the
distance formula) does not rule out. Each pair of such a leaf first gets a
float32 distance, and only the pairs that a rigorous error bound of this
float32 distance does not rule out are scored with the distance formula of
scikit-learn, as on the GPU. The bound covers the float32 rounding for any
magnitude of the coordinates and any cancellation, and a pair whose float32
distance overflows is always scored. The visit of a cell stops once the bound
proves that no other cell can enter its neighbors, so the neighbors and the
treatment of ties are those of a scan of all cells. Below 8,192 cells every
cell is scored against all cells, in blocks of cells against blocks of
cells. Both paths use vector kernels (AVX-512, AVX2 or scalar, chosen
at run time; the developer hook `knn_isa` requests one of `scalar`, `avx2` or `avx512`,
and an unavailable request is an error). In the scan each lane holds one pair and gets the operations of the
distance formula of scikit-learn. The few pairs that scikit-learn's chunk layout accumulates
in another order are scored with that order. Both run on the ATen
intra-op threads, as the other CPU paths of TENEX do: `torch.get_num_threads()`,
by default the number of physical cores, set with `torch.set_num_threads` or
`OMP_NUM_THREADS`. The neighbors are the same for every thread count and
instruction set. `n_threads` above describes the scikit-learn run to
reproduce and does not set the threads TENEX uses.

## PAGA-DPT

`tnx.pseudotime.paga` calculates the PAGA cluster connectivity matrix and
maximum-connectivity spanning forest, then returns cell-level DPT. Cluster
label coding, the exact neighbor graph, cluster edge counting, null-model
scaling, the spanning forest, graph construction, the diffusion map, and DPT
run in one native call with CPU and CUDA paths. Labels follow the category
codes of `sc.tl.paga` (Categorical order, natural order of strings, sorted
numbers). As in Scanpy, the first neighbor column of every row is removed, so
a duplicated cell sorted before the cell itself stays as a self-loop edge.
The `eigensolver` argument takes the same values as for DPT (`"native"`,
`"lanczos"`, `"arpack"`). With the default native eigsh replay, the PAGA-DPT
pseudotime equals `sc.tl.dpt` bit for bit under the contract above.

Cluster labels are coded as `sc.tl.paga` codes them.

* A pandas `Categorical` keeps its category order and codes. The cluster
  matrix has `max(code) + 1` rows, so an unused interior category keeps an
  empty row and unused trailing categories are dropped.
* Strings are ordered as AnnData sanitizes them, in natural order (`"c2"`
  before `"c10"`), and must be ASCII. Numbers and booleans are sorted.
* Missing labels, all-distinct string labels, and partitions without any
  neighbor edge between two clusters raise `ValueError`, as Scanpy fails on
  them.
* With `return_details=False` only the pseudotime leaves the native call. The
  cluster graph is still built, so these failure conditions are checked in
  both modes.

```python
pt, details = tnx.pseudotime.paga(
    pca, clusters, root=0, return_details=True)
cluster_graph = details["cluster_connectivities"]
```

## Slingshot

`tnx.pseudotime.slingshot` returns one pseudotime column per lineage. Cells
outside a lineage contain `NaN`. The native call includes covariance-scaled
cluster distances, the cluster MST, root-to-leaf lineage construction,
simultaneous principal-curve fitting, curve projection, and lineage weights.
If the cluster argument is omitted, all cells form one cluster. Explicit
`None` is invalid. Missing hard labels (`None`, `pandas.NA`, masked entries and
the NA payload, a NaN whose low 32 bits are 1954) and numeric or character `-1`
labels mark unclustered cells, which are projected onto curves but remain
outside every inferred lineage. In a numeric label vector, a floating `NaN`
label is a value, not a missing label: as in the reference, those cells form a
cluster named `"NaN"`, and `slingshot` emits a `UserWarning` ("NaN cluster
labels form a cluster named 'NaN', as in the reference; drop or relabel those
cells to exclude them"). In a string label vector a `NaN` entry marks a missing
label. Empty-string labels are rejected with a `ValueError` (the reference
renames such a cluster by its position, which is not reproduced).

Cluster identity and root or endpoint matching follow the default character
conversion of the reference. For example, integer label `7` matches
`start_cluster="7"`. Floating labels `0.3` and `0.1 + 0.2` identify one cluster
after conversion. The reserved `"-1"` rule also applies after conversion.
Numeric metadata uses a native formatter that writes at most 15
significant digits and chooses fixed notation unless it is longer than
scientific notation (decimal point `"."`). Integer `100000` and floating
`100000.0` therefore have different character names, `"100000"` and `"1e+05"`.
For very small and very large magnitudes the formatter scales the value by a
binary80 power of ten, which TENEX rounds correctly. The powers that the
reference uses on x86-64 Linux differ from these in the last bit for 55 decades
between 1e-296 and 1.8e308 (none between 1e-22 and 1e57). For a value in one of
those decades whose 16th and later significant digits read 5000 or 4999 to about
four places (about 6 in a million random values of those decades, and no
label-like value), the name can therefore differ from the reference in its last
digits. Public result metadata retains the first original typed label of each
cluster. This input-label handling is distinct from trajectory arithmetic.

```python
pt, details = tnx.pseudotime.slingshot(
    embedding,
    clusters,
    start_cluster="progenitor",
    singular_policy="reference",
    return_details=True,
)
weights = details["weights"]
lineages = details["lineage_cluster_codes"]
cluster_distances = details["cluster_distances"]
```

The reference covariance policy uses the sample covariance of each observed
cluster, the full or diagonal rule of Slingshot hard labels, and the LAPACK
solve and reciprocal condition threshold of the reference. It applies the
positive-distance floor before endpoint constraints. Partially coincident
cluster centers therefore remain valid. A singular covariance raises an
error. `singular_policy="regularized"` is a separate TENEX extension for
datasets that require a ridge. For each cluster pair it regularizes the
covariance sum S when the full rule is used and the clustered cells of the
two clusters give fewer degrees of freedom than coordinates, or when S is rank
deficient: an entry is not finite, or the largest absolute eigenvalue is at
most `DBL_EPSILON`, or the smallest is at most 1e-12 times the largest. The
eigenvalues come from a cyclic Jacobi iteration with a fixed sweep order
(rows in order, at most 100 sweeps; a matrix on which it does not stop counts
as rank deficient). A regularized pair solves
S + 1e-8 max(max_i |S_ii|, `DBL_EPSILON`) I instead of S. Both kinds of pairs
use the DGESV and DGEMM order of the reference solve, so a pair that is not
regularized gets the distance of the reference policy, and on inputs where the
reference succeeds without a ridge the results equal the reference. No condition
threshold applies and no reciprocal condition number is reported for this
policy. The regularized distances are the same on the CPU and on CUDA; the
reference has no equivalent of them.

On the CPU, centers and covariances use the reference row order and the
binary80 accumulator (native x87 where available, integer emulation elsewhere).
On CUDA, labels are stably segmented and
each segment is scanned in the identical row order with a software binary80
accumulator, which gives the bits of the x87 binary80 arithmetic of the
reference. `return_details=True` reports the active accumulation and the
reference contract, which is the same on both devices. Both devices compute the
same reciprocal condition number of every covariance sum and raise an error when
it is below `DBL_EPSILON`.

The reference solve (`dgesv`, `dlange`, `dgecon` and `dgemm`) and the
single-cluster SVD with at most 128 cells or at most 128 coordinates use a
native reproduction of OpenBLAS 0.3.34 and LAPACK 3.12.0
(`tenex/csrc/openblas_native`). The validated source-level fixtures match
the reference bit for bit. Larger CPU SVDs use the pinned, verified DGESDD
binary included in the TENEX wheel with one library thread. Numerical libraries
are not discovered from NumPy, SciPy or system directories.

The cluster distances (the reference solve with its reciprocal condition
numbers, the regularized policy and the simple distances), the
positive-distance floor, the endpoint constraint, the cluster tree, the
outgroup, the edge gains and the lineages use one implementation for the CPU
and CUDA (`tenex/csrc/slingshot_geometry/`). The reference solve follows the
operation order of the OpenBLAS 0.3.34 reproduction above, and on CUDA it
runs in one thread per cluster pair; the graph steps run in single-thread
kernels, the edge gains in one thread per tree edge. CPU and CUDA therefore
give the same bits, including the decision at `DBL_EPSILON`. On CUDA
these numbers stay on the device: the host reads
back only integer status codes and the lineage cluster indices (and, for the
message of a singular covariance, its reciprocal condition number). The
scalars that steer the curve fitting stage (grid ends, shifts, hinges,
whiskers, fences, the shrinkage abscissae, the loss and its change) are
computed on the device as well, and the host reads only boolean flags.

The first principal component of a single-cluster lineage (the column means
of the member rows and DGESDD of the centered rows) follows the same
reproduction for at most 128 cells or at most 128 coordinates. On CUDA it
runs on the device (`tenex/csrc/slingshot_pc1/`) with the operation order of
the CPU path and the same bits. Only the diagonal factor and VT of the
decomposition are formed on the device; U is not needed. The column sums of the means and the DNRM2 kernel of the Householder
vectors are sequential binary80 reductions in the reference, so on CUDA each
of them runs in one thread (one thread per column for the means, one thread
for each of the four partial sums of DNRM2) with an exact integer emulation of
the binary80 operations. The other steps over the cells run in parallel with
the operation order of the reference kernels, except the rows of the DGEMV of
the wide shape (at most 128 cells), each of which the reference evaluates as
one chain over the coordinates; the bidiagonal SVD of at most 128 x 128 runs
in one thread block. The host reads back one integer status record. Direct
cuSOLVER and cuBLAS variants are
compiled as diagnostic operators and are not selected by the public API.
Agreement of the principal axis up to its sign does not establish agreement
of the pseudotime direction.

- CPU single-cluster inputs exceeding both 128 cells and 128 coordinates
  are supported through the packaged DGESDD provider. On CUDA such inputs
  raise an error instead of using a CPU SVD implicitly.
- With 256 or more coordinates the reciprocal condition number of `dgecon`
  can differ from the reference in the last bits, because the DASUM kernel of
  the reference depends on the alignment of its buffer. TENEX gives that kernel
  64-byte aligned buffers on both devices, so CPU and CUDA agree. The number
  enters only the singularity threshold.

The center of a single cluster is the weighted column mean that Slingshot
computes for every cluster, on the CPU and CUDA. Rows with zero total curve
weight receive the NaN payload of the reference (`0xfff8000000000000`) on both
devices, and `return_details=True` reports the native LAPACK (`lapack_provider`)
also for a single cluster.

The shrinkage of nested lineages toward their average curves weights the
cells by a survival profile of 512 values on a regular grid. By default
(`shrinkage_profile=None`) TENEX computes it once: the share of the cosine
kernel density of one point at 0 (unit standard deviation, linear binning on
512 points over [-7, 7], exact convolution, linear interpolation at 512 points
over [-3, 3], each density value correctly rounded) that lies beyond each grid
point, with binary80 sums. `shrinkage_profile` also accepts a one-dimensional
array of 512 values or the path of a `.npy` file (finite, in [0, 1],
non-increasing), used unchanged on the CPU and on CUDA. A supplied stored
reference profile reproduces the stored reference results bit for bit, and
`details["shrinkage_profile"]` records the choice (`"computed"` or the SHA-256
of the values).

The cluster tree, the endpoint constraint, the outgroup (`omega`), the
lineages, the curve projection, the tie means of the linear interpolation and
the smoothing spline (`df = 5` and its prediction) are native C++ and
CUDA implementations (`tenex/csrc/trajectory/`). The curve fitting stage
(initial curves, weight updates, iterations, the shrinkage of nested lineages
toward their average curves and the break rule of `allow_breaks`) is one
native function on ATen tensors for both devices
(`tenex/csrc/slingshot_curves/`). On the 11 real datasets of the reference
benchmark, with the stored reference shrinkage profile supplied as
`shrinkage_profile`, they give the same bits as the Slingshot 2.20.0 reference
on the CPU and on CUDA. These behaviors need a note:

- If the banded factorization of the smoothing spline fails while the
  smoothing parameter is searched, or the search meets a criterion value that
  is not finite or is at least 1e100, the input is outside the supported scope:
  TENEX raises a `RuntimeError` and returns no fit. For such inputs the
  reference returns a fit, so there is no TENEX result to compare with it.
- If all cells shared by the members of a group of nested lineages have one
  and the same pseudotime, shrinkage is supported only without resampling or
  with `approx_points` equal to the number of cells; otherwise TENEX raises a
  `RuntimeError` that names the group.
- With `return_result=True`, `messages` holds TENEX's own wording: "No cluster
  labels were given, so all cells form one cluster." when the cluster labels
  were omitted, and one message per break of `allow_breaks`, for example "The
  curves of lineage 1 and lineage 2 point in opposite directions at their
  shared start, so they are no longer forced to share it (allow_breaks=False
  keeps them together)."
- If no cluster tree can have every requested end cluster as a leaf, TENEX
  raises a `RuntimeError` that names this condition; request fewer end
  clusters.
- On CUDA, when cells have equal projection position keys, the projection
  orders them on one CPU core with the host form of the order of the CPU
  (standard library) sort (`curve_host_order.h`, including its depth-limit
  step), so `curve_orders` and all other outputs equal the CPU result for every
  key array. The tests `test_curve_host_order.py` check that routine against
  the C++ standard library of the build on the host and on the device.
- The CUDA curve stage runs its long ordered chains on one CPU core with the
  code of the CPU path: the order of tied projection keys, the arc-length and
  squared-distance sums of every projection, the binary80 cumulative sum and
  sum of the weight update and the loss, and, in the smoothing spline, the
  binary80 weight sum and mean, the binary64 df sum of every trial of the
  smoothing-parameter search with its banded factorizations, and the GCV sums.
  With at most 16,384 pooled points the leverages of every trial are computed
  on that core as well. One GPU thread runs such a chain far slower than a CPU
  core; the copies use page-locked host memory from the PyTorch cache (16 bytes
  per cell for a projection or a spline, 8 bytes per cell and lineage for the
  cumulative sum). The other steps of the spline
  (input checks, normalization, pooling, group sums, basis values, band
  entries, leverages and predictions) run in grid kernels. The projection
  kernel evaluates with the binary64 arithmetic of the CPU only the segments
  that can hold the closest point: a binary32 estimate of every segment's
  squared distance, with a proven bound on its rounding error, excludes the
  others (long polylines, such as the first curve through the cells of a
  lineage, are first split into blocks with a binary64 distance bound, their
  estimates are made in the local frame of each block, and the cells are
  sorted by a first candidate before the remaining candidates are evaluated,
  so that neighboring threads share their work). The selected
  segment, ties included, is the one of the scan of all segments; the
  exclusion is used for at most 16 coordinates of magnitude at most 1e100.
  On the CPU the projection onto a curve of more than 32 segments groups the
  segments in a tree (32 segments in a leaf, 32 groups in a node) with the
  same binary64 distance bound, visits the groups nearest first and skips
  those that the bound excludes, so that a point evaluates the segments near
  it instead of all of them (up to magnitude 1e100; above it every segment is
  scanned). The segments of a leaf are evaluated by AVX-512, AVX2 or scalar
  loops, chosen at run time (the developer hook `curve_isa` requests one of `scalar`, `avx2` or
  `avx512`, and an unavailable request is an error), which apply the scalar operations to
  four or eight segments at once (no fused multiply-add) and keep the same
  first minimum. The selected segment is the one of the scan of all segments
  (`test_curve_projection_culling.py`). The lineages of each curve iteration
  and the members of each shrinkage group run on the threads of the caller,
  each on one thread with the arithmetic of the sequential loop, so the
  outputs do not depend on the thread count (`test_slingshot_cpu_threads.py`).
  The order of the pseudotimes of a curve (stable, ties in increasing index) and
  the sort of the pooling step of its smoothing spline come from the projection
  order of the cells, along which the pseudotimes do not decrease: one counting
  pass puts the cells of equal pseudotime in increasing index, which is the
  stable order, in O(n) instead of a sort (checked, with the sort as before if
  the order does not hold).
  All outputs keep the bits of the CPU path
  (`test_slingshot_cuda_host_steps.py`).

The native host entry points of Slingshot, the exact Monocle 3 path, the
approximate Monocle 3 core, DPT and PAGA run with the default floating-point state (round to nearest, no flush
to zero, no denormals-are-zero) on the calling thread and restore the caller's
state afterwards. A caller that enabled flush to zero therefore gets the same
results as with the default state.

## Monocle 3

`tnx.pseudotime.monocle3` runs Monocle 3 1.4.27 `learn_graph` and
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

### From principal components: the UMAP step and `cluster_cells`

`tnx.pseudotime.monocle3` and `tnx.pseudotime.run("monocle3", ...)` also start
from the principal components: an input with other than two columns, or
`reduce_dimension=True` (for AnnData, `obsm["X_pca"]` when there is no
`obsm["X_umap"]`). The two upstream steps of the Monocle 3 pathway then run
first, on the device of the call. Both are also separate calls in
`tnx.pseudotime.ops`:

- `ops.umap_embedding(pcs)` runs Monocle 3 1.4.27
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

### Comparing cell order with Monocle 3 in R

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

### From raw counts: the size factors and `preprocess_cds`

**Added in 0.2.1.** You can start from raw counts on CPU or CUDA.
Version 0.2.0 accepts embeddings and principal components.

`tnx.pseudotime.monocle3(counts=X, root_cells=...)` runs the whole Monocle 3
pathway from raw counts: the size factors of `new_cell_data_set`,
`preprocess_cds` (method `"PCA"`), `reduce_dimension`, `cluster_cells`,
`learn_graph` and `order_cells`, on the device of the call. `counts` and
`embedding` are mutually exclusive, and calls with `embedding` keep working as
before. The counts are a cells x genes matrix, the orientation of AnnData and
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

### How preprocessing uses memory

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

### Approximate SimplePPT core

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

## License notices

TENEX is distributed under the TENEX Non-Commercial License, which does not
apply to the third-party code listed in `THIRD_PARTY_NOTICES`. Parts of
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

`benchmarks/pseudotime_reference.py` generates one input, runs TENEX on the
CPU and CUDA (DPT, PAGA, Slingshot and the approximate Monocle 3 core) and
executes Scanpy in its Python environment, given with `--reference-python` (default: `python3` on the `PATH`). It records wall time, direct pseudotime agreement, finite-value
agreement and PAGA connectivity error.

### Speed

On all 1,136,218 cells of Tabula Sapiens 2.0 (one NVIDIA RTX PRO
6000 Blackwell Max-Q GPU; medians of five timed runs after one warm-up for
TENEX and Scanpy with 8 OpenMP threads and exact neighbors):

| Method | Original package (CPU) | TENEX (1 GPU) |
|---|---|---|
| DPT | 11.2 min (Scanpy 1.12.4) | **27.8 s** |
| PAGA-DPT | 11.3 min (Scanpy 1.12.4) | **27.8 s** |
| Slingshot | 62.3 h (Slingshot 2.20.0, 1 thread) | **83.4 s** |
| Monocle 3 (5,539 centers) | 7.3 h (Monocle 3 1.4.27, 1 thread) | **28.0 s** |

Given matching inputs and settings (and the reference shrinkage profile for Slingshot),
TENEX DPT, PAGA-DPT, and Slingshot match the original packages bit for bit,
while GPU Monocle 3 reaches Spearman correlation `>= 0.99996` with the exact
C++ implementation.
