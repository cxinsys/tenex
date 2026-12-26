# Slingshot

Fit a trajectory when cells can follow different lineages. Use a matrix of
cell coordinates, a cluster label for each cell, and a starting cluster.
The example makes three consecutive clusters along one curve.

```python
import numpy as np
import tenex as tnx

rng = np.random.default_rng(7)
t = np.linspace(0, 1, 120)
pca = np.column_stack([t, t**2]) + rng.normal(0, 0.01, (120, 2))
labels = np.repeat([0, 1, 2], 40)
pt = tnx.pseudotime.run(
    "slingshot", pca, clusters=labels, start_cluster=0, device="cpu"
)
print(pt.lineages)
order = pt.order(pt.lineages[0])
```

Choose the lineage explicitly for branching data. Use the resulting indices
to select the corresponding columns from a genes-by-cells matrix as in
[ordering cells](pseudotime.md#order-a-small-example-on-the-cpu).

## Labels and lineage membership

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

## Cluster distances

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

## Single-cluster inputs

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

## Curve fitting and shrinkage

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
