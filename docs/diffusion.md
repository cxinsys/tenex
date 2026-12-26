# Diffusion pseudotime and PAGA

Start with one row of principal components for each cell. Choose a root
that represents the beginning of the process. Set `device="cpu"` to
check the input on a CPU or `device="cuda"` for a CUDA build.

```python
import numpy as np
import tenex as tnx

t = np.linspace(0, 1, 128)
pca = np.column_stack([t, t**2, np.sin(t)]).astype("float32")
clusters = np.repeat([0, 1, 2, 3], 32)
pt = tnx.pseudotime.run("dpt", pca, root=0, device="cpu")
print(pt.order()[:5])
```

For PAGA-DPT, also pass one cluster label for each row of the embedding.
Use `result.order()` to obtain ordered indices and `result.pseudotime`
to inspect the underlying values.

```python
result = tnx.pseudotime.run("paga", pca, clusters=clusters, root=0, device="cpu")
print(result.pseudotime.shape)
```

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
| `ops.diffusion_map(transitions, 15)` | `Neighbors.compute_eigen` of Scanpy: native replay of SciPy `eigsh` by default, `solver="lanczos"` or `solver="arpack"` optional |
| `ops.dpt_from_diffmap(evals, evecs, root)` | `sc.tl.dpt` |
| `ops.estimate_size_factors(counts)` | `estimate_size_factors()` of Monocle 3, as `new_cell_data_set` calls it (see [Monocle 3](monocle3.md#from-raw-counts-the-size-factors-and-preprocess_cds)) |
| `ops.preprocess_cds(counts)` | `preprocess_cds(method = "PCA")` of Monocle 3 with its defaults (`method="LSI"`: `preprocess_cds(method = "LSI")`) |
| `ops.umap_embedding(pcs)` | `reduce_dimension(reduction_method = "UMAP")` of Monocle 3 with its defaults (see [Monocle 3](monocle3.md#from-principal-components-the-umap-step-and-cluster_cells)) |
| `ops.cluster_cells(umap)` | `cluster_cells()` of Monocle 3 with its defaults |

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

## Reproducing an order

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

TENEX raises an error if the `tenex._ext.pseudotime` extension is missing
or incompatible. It does not compile a replacement automatically or change
the requested device.
Rebuild and install the wheel after updating native sources. A development
JIT build is a separate explicit choice made before the first call through the
developer hook `pseudotime_jit` (`tenex._hooks.override(pseudotime_jit="1")`),
and it requires a complete CUDA toolkit for CUDA calls.
