# Computing transfer entropy

Start with [ordered observations](inputs.md). Pick an estimator that matches
the data you have and the variables you want to condition on. All four
estimators return scores in bits.

| Data and question | Estimator | Device |
| --- | --- | --- |
| Count transitions between expression levels | [`HistogramTE`](#the-basic-workflow) | CPU, CUDA or [Apple GPU](#apple-gpu-scoring) |
| Fit a linear model to continuous observations | [`GaussianTE`](gaussian.md) | CPU, CUDA or [Apple GPU](#apple-gpu-scoring) |
| Condition on other regulators in repeated measurements | [`MultivariateGaussianTE`](multivariate.md#multivariate-gaussian-transfer-entropy) | CPU, one or more CUDA GPUs or [Apple device groups](#apple-device-groups) |
| Use binned summaries of other regulators | [`MultivariateHistogramTE`](multivariate.md#multivariate-histogram-transfer-entropy) | CPU, CUDA or [Apple GPU](#apple-gpu-scoring) |

## The basic workflow

For a pairwise score, put variables in rows and ordered observations in
columns. This CPU example works without any input files.

```python
import numpy as np
import tenex as tnx

x = np.random.default_rng(42).normal(size=(3, 500)).astype("float32")
x[1, 1:] = x[0, :-1]
data = tnx.ExpressionData(x, variable_names=["A", "B", "C"])
te = tnx.HistogramTE(tau=1, binning="FSBW-L")
scores = te(data, device="cpu")
print(scores.shape, scores.device, scores.kernel)
```

The output is a 3 × 3 matrix on the CPU. `scores.matrix[0, 1]` measures
A → B. To keep only the strongest pairs, continue to [edge selection](inference.md).
For file input, follow the [mESC example](mesc.md).

## Setting the time lag

`tau` is the number of observation positions to predict ahead. Try
`tnx.HistogramTE(tau=2)` for a two-step lag. When cells are ordered along
pseudotime, that distance has no fixed duration.

## Restricting to transcription factors

Pass gene names as `sources` when creating `ExpressionData` or calling
`load_scrna`. This limits candidate regulators while preserving the set of
targets. In the example, only A can be a source.

```python
subset = tnx.ExpressionData(x, variable_names=["A", "B", "C"], sources=["A"])
filtered = te(subset, device="cpu")
print(filtered.sources.tolist())  # ['A']
```

If the final output is a network, pass the scores directly to a selector.
Accessing `.matrix` can allocate a dense array even for filtered scores.

## What `HistogramTE` does

A single call runs the whole estimation pipeline:

1. **Discretization and dense remapping.** Continuous expression is binned with
   fixed-size bin width with left shift (FSBW-L) by default. TENEX then
   renumbers the occupied bins of each gene to consecutive integers. The largest count across genes is
   `scores.bin_max_alg`. The largest count in the TE computation, after
   coarsening or a bin limit, is `scores.bin_max`.
2. **Kernel selection.** TENEX selects a CUDA kernel based on the data
   and the device, uses Metal on Apple GPUs, and runs the native C++ kernel
   on CPU. Inspect the selection with `scores.kernel`. See
   [Kernels and Performance](kernels.md).
3. **TE computation.** The kernel counts the joint histograms and evaluates the
   TE formula for every ordered gene pair.

With the default FSBW-L settings, these stages run in one native call using
C++ on CPU, C++/CUDA on NVIDIA GPUs or C++/Metal on Apple GPUs.
`scores.backend` identifies the implementation. See
[Choosing the backend](#choosing-the-backend).

## Gaussian transfer entropy

Use [Gaussian TE](gaussian.md) for continuous measurements when the linear
model fits your question. You can specify the history of the target,
additional covariates, and boundaries between independent recordings.

<a id="total-counts"></a><a id="lags"></a><a id="gemm-path-and-precision"></a><a id="sparse-data"></a><a id="approximations-and-pinned-settings"></a><a id="memory-and-gpus"></a>

For model setup, see [total counts](gaussian.md#total-counts) and
[lags](gaussian.md#lags). For larger runs, check the [precision
settings](gaussian-performance.md), [sparse inputs](gaussian-performance.md#sparse-data),
and [memory requirements](gaussian-performance.md#memory-and-gpus).

### Surrogate test of the Gaussian TE

When autocorrelation matters, review the [Gaussian surrogate test](gaussian-surrogates.md)
before treating the nominal p-values as evidence.

## Multivariate Gaussian transfer entropy

<a id="analytic-p-values"></a><a id="precision-and-memory"></a><a id="preprocessing-and-outputs"></a>

With repeated measurements of individual cells you can condition on
multiple candidate regulators. Review the [input shape](multivariate.md),
[analytic p-values](multivariate.md#analytic-p-values), and
[precision and memory](multivariate.md#precision-and-memory).

## Multivariate histogram transfer entropy

For a discrete estimate with additional regulators, see
[multivariate histogram TE](multivariate.md#multivariate-histogram-transfer-entropy).
It uses summaries of the conditioning variables to reduce the number of
states that must be counted.

## Choosing the device

For all four estimators, set `device` to choose where the computation runs.
The [device reference](api.md#unified-device-convention) covers exceptions
such as pseudotime, where `None` keeps a NumPy array on the CPU.
Check the device support of each operation before composing a pipeline.

- `"auto"` / `None` *(default)*: stays on the input's CUDA device if input is
  already on CUDA; otherwise selects the current default CUDA GPU (single GPU)
  if available, or `"cpu"` otherwise.
- `"metal"` uses the [Apple GPU](#apple-gpu-scoring) and returns scores on the CPU.
- `"mps"` keeps pairwise histogram TE scores on the Apple GPU.
- `"cpu"`: force CPU execution.
- `"cuda"` / `"cuda:i"` / `i` (`int`): specific single CUDA GPU.
- `[0, 1]` / `"cuda:all"`: explicit multi-GPU execution for supported operations.

Running a small CPU-originated dataset on CUDA emits a one-time
`tnx.SmallDataCUDAWarning` advising that `device="cpu"` may be faster, without
ever switching devices automatically.

```python
te = tnx.HistogramTE(tau=1, coarsening=False)

# Single GPU (GPU 0)
scores = te(data, device=0)

# Several specific GPUs (work is split across them)
scores = te(data, device=[0, 1, 2, 3])

# All available GPUs
scores = te(data, device="cuda:all")

# CPU only
scores = te(data, device="cpu")
```

### Automatic execution on Apple silicon

Use the same functions and pipelines as on other hosts. See the [Apple Silicon guide](apple-silicon.md) for installation, [CPU threads](cpu-threads.md) and [device comparisons](apple-devices.md).

```python
network = tnx.infer_network(data)
est = tnx.HistogramTE(binarization="detection")
binary_network = (est | tnx.FDR())(data, keep_scores=True)
print(binary_network.scores.backend_reason)
```

Only choose detection if the analysis calls for presence or absence.
For eligible binary workloads the Apple wheel automatically uses packed
CPU operations and can combine them with Core ML on macOS 15 or later.
The default preserves CPU score precision. Existing device overrides
remain available for benchmarking.

### Apple GPU scoring

Use `device="metal"` for host inputs and results. PyTorch compiles the
packaged shaders on first use. This path supports pairwise histogram TE,
Gaussian TE and multivariate histogram TE with 2–4 bins. For example,
with the input from [the basic workflow](#the-basic-workflow), run

```python
scores = tnx.HistogramTE()(data, device="metal")
network = tnx.FDR()(scores)
```

To keep pairwise histogram scores on the GPU, use `device="mps"`.
The native path requires the [Apple silicon source build](installation.md#apple-silicon-from-source).

```python
scores = tnx.HistogramTE(tau=1)(data, device="mps")
print(scores.kernel, scores.device)
network = tnx.FDR()(scores.cpu())
```

With the default FSBW-L settings, one native call handles binning, dense
remapping and GPU scoring. C++ writes the bins into shared memory that the
Apple GPU reads directly. The GPU computes the pairwise scores. MPS input
tensors are copied to the host for binning. The score matrix stays on MPS.
Bins and per-gene bin counts remain on the host. Use `scores.cpu()` before
network selection. Gaussian TE, multivariate TE, and the full pipeline
do not accept `device="mps"`.

The [Metal kernel](kernels.md#apple-metal) supports up to 255 occupied bins
per gene. The default keeps the original partition. A larger count raises
an error. Use `bin_max_fix` only when a fixed cap is appropriate for the
analysis. With `profile=True`, `timings["te"]` includes preparation for the
kernel and the wait for GPU completion. For end-to-end comparisons with
the staged implementation, run `python benchmarks/metal_hte.py` on an
otherwise idle Apple GPU.

### Apple device groups

To assign targets explicitly, pass two or three distinct names. Order does
not set priority. Each requested backend gets at least one target.
Omit `device` to keep automatic selection.

```python
groups = [
    ["cpu", "metal"],
    ["cpu", "coreml"],
    ["metal", "coreml"],
    ["cpu", "metal", "coreml"],
]
for devices in groups:
    scores = tnx.HistogramTE(binarization="detection")(data, device=devices)
    print(scores.backend_reason)
    network = tnx.POINT(binarization="detection")(data, device=devices)
    print(network.plan["first_scan"])
```

For histogram groups, use one series with binary bins, all sources, no extra conditions and
at least as many variables as requested backends. The list does not
binarize the data. For HistogramTE, use the default backend or
`backend="torch"` without a kernel override. Unsupported combinations
raise an error. The same lists work in pipelines starting from raw data.

The list selects the workers for counting. Results stay on the host. The
CPU prepares inputs, reduces counts and performs later POINT steps even
when the list omits `"cpu"`. Core ML requires macOS 15 or later and an
available Neural Engine. Its runtime can schedule operations on CPU or ANE.
A small input may be faster with automatic selection.

#### Metal histogram memory and calibration

For dense binary all-pairs runs with at least 128 rows and one component,
the Apple wheel packs past and future bits into a shared Metal buffer.
For more than 1,024 lag pairs, the CPU also counts each target's four
transition states while packing. The shader counts the four intersections
where the source is one and obtains the remaining counts by subtraction.
The CPU sees the completed source-by-target matrix directly. Each result
owns its allocation, so views survive later calls.

The native Apple wheel also writes eligible all-pairs histograms directly
into a shared source-by-target result. This covers byte bins with up to
five states and at least 128 variables. With at least 256 observations and
a zero-heavy sample, the CPU checks the exact number of nonzero source
states. At most 25% nonzero permits a sparse list of (sample, source bin)
entries. The GPU recovers counts for source bin zero by subtraction from
the per-target transition totals. The dense path handles other inputs.
The public `device="metal"` option and score orientation stay the same.

The fast histogram path selects 32, 64 or 128 threads per group. On
zero-heavy inputs each SIMD group combines updates to the first histogram
cell. For eligible dense all-pairs inputs with 6–16 bins, 128–4,096 rows
and at least 75% of rows using up to four bins, a smaller table handles
pairs within that subset. Other pairs use the full table. Only row indices
are sent to the GPU. No bins are merged. Sparse compact tables take
precedence where they apply.

Inspect a pipeline before running it with the existing
[`Pipeline.explain()`](pipeline.md#automatic-native-fusion-explain) method.
Pass the same device to the pipeline call.

```python
pipe = tnx.Pipeline([tnx.HistogramTE(binning="FSBQ", num_bins=4)])
print(pipe.explain(device="metal"))
scores = pipe(data, device="metal")
print(scores.kernel, scores.device)
```

The plan describes the stages and requested device. The input determines
kernel details at execution time. Ordinary calls do not time competing
kernels. To measure performance on representative data, follow the
[device comparison example](apple-devices.md#benchmark-tnx-hte-nc-with-detection).

#### Gaussian Metal working memory

For pairwise `GaussianTE` on `device="metal"`, each native fit owns three
shared buffers. When the source fits, the CPU gathers and centers it directly
in Metal storage. With all sources in input order and a single source lag
of zero, the first history term reuses those same rows. Within a target panel
backed by those rows, the diagonal square computes each unordered pair once.

The second buffer can hold future samples and all remaining history rows.
When it fits, the CPU writes the rows where the shader will read them,
including for multiple source lags. The native gather reads strided data
and conditions, standardizing during the gather for filtered and reordered
sources as well. It retains segment boundaries and per-variable scales
instead of a sample index and a standardized copy of the full series.
For float64 input contiguous in either orientation, the Python bridge can
pass a view through to the native gather when no scaling or centering
correction is required.

The shader accumulates each dot product in sample order using binary64
arithmetic. When the third buffer holds all products, the CPU normalizes
each one in place. The solver finishes reading them before the next panel
reuses that space. Smaller budgets can retain the last product alone or
split the work into subtiles. The input and product layouts are chosen
independently within `max_gpu_memory`.

Copies can still occur during dtype conversion, packing noncontiguous
inputs for statistics, preparing conditions, numerical corrections and
staging oversized panels. CPU data and final results have separate storage.
These optimizations apply to the single-device Metal route. Device groups
use their own buffers.

#### Gaussian device groups

The same four groups are available for pairwise and multivariate Gaussian
TE. Both return CPU tensors. Inspect `scores.kernel` to see the requested
group. The automatic policy still uses the CPU on Apple Silicon.

```python
devices = ["cpu", "metal", "coreml"]
scores = tnx.GaussianTE()(data, device=devices)
mv = tnx.MultivariateGaussianTE(p_values=True)
scores = mv(counts, sources=[0, 1], device=devices)
network = (mv | tnx.FDR(use_p_values=True, dpi_trim=False))(
    counts, sources=[0, 1], device=devices
)
```

Metal computes ordered binary64 dot products. Core ML multiplies binary
support masks in chunks of up to 512 samples. A pair with no simultaneous
nonzero samples in any chunk has a zero dot product. This test uses the
centered operands, so sparse raw measurements can become dense here.

For large products with little overlap, a group containing both Metal and
Core ML can pipeline the work. A small deterministic sample selects the
route. Only the full support test can exclude a pair. The host packs the
Core ML output into 4-by-4 bit masks and writes the surviving pair indices
into a shared Metal buffer. While Metal evaluates one tile, Core ML can
screen the next. The producer retains at most one pending GPU job. When
the group includes CPU, the CPU also handles a separate range of rows.

Other products use independent row partitions. The host computes the
remaining products of a Core ML partition and handles regression and tests
in every group, including `["metal", "coreml"]`. Packing and submission
can cost more than CPU execution. The Core ML runtime chooses CPU or Neural
Engine placement. The group label alone does not establish hardware usage.

Pairwise groups require standardized segments, `sparse="auto"` or
`False`, and `gemm_path="auto"` or `"dgemm"`. Each product block needs
at least as many source-lag rows or targets as selected backends.
Multivariate fits require `gemm_precision="float64"`. Small regressions
are batched across cells. Other products split by matrix rows. Additional
packing and device buffers use unified memory outside the CPU workspace
estimate. Gaussian POINT runs on CPU. [Gaussian surrogate tests](gaussian-surrogates.md#apple-silicon) accept the same groups as pairwise Gaussian TE.

## Choosing the backend

`backend` selects the implementation of `HistogramTE`, independently of the device:

```python
# One native call (the default)
scores = tnx.HistogramTE(backend="native")(data, device="cuda")

# Stage-by-stage execution from Python, for explicit kernel selection
scores = tnx.HistogramTE(backend="torch", kernel="Full-SMEM")(data, device="cuda")
```

- `"native"` runs discretization, dense remapping, coarsening, the TE
  computation, and the assembly of the matrix in one C++/CUDA call. On the CPU
  it runs FSBW-L binning, dense remapping, merge to `bin_max_fix`, CPU-Kernel
  TE, and assembly in one C++ call, matching `"torch"` bit for bit.
  On MPS, native execution requires the [Metal build](installation.md#apple-silicon-from-source).
  It supports FSBW-L and the `detection`, `median` and `quantile` binarizers
  with the default binning backends.
- `"torch"` runs the stages one by one from Python with PyTorch tensors
  between them. It is required for explicit CPU or CUDA kernel selection,
  `binning_backend="numpy"` and
  `binarization_backend`, and on the CPU for binarization and binning methods
  other than FSBW-L.
- With automatic device selection on Apple silicon, the default backend
  uses staged preprocessing when required by the histogram settings.
  Explicit `"native"` keeps its original restrictions.
- For explicit CPU and CUDA devices, `"auto"` selects `"native"`. For the settings above, specify
  `backend="torch"` there. On MPS, `"auto"` selects `"native"` for the
  supported settings above. Other MPS settings such as FSBQ and mean
  binarization select the staged `"torch"` path, which uses
  `torch.mps.compile_shader`. A missing native module raises an error.

Backend selection happens before computation. Failures raise an error.
On a given CPU or CUDA device the two backends return bitwise identical
matrices and bins for the same supported settings. Compare Metal scores
at float32 precision.

`scores.backend_reason` records why the torch backend ran.
On CUDA GPUs with different shared-memory sizes, the native backend merges the bins
of every GPU to the limit of the smallest one, as `"torch"` does.

## Device-resident end-to-end execution

On CUDA, `HistogramTE` keeps its outputs in device memory: `scores.matrix` and
`scores.bins` are CUDA `torch.Tensor` objects, and no host copy is performed
unless you call `.to_numpy()`, `.matrix_numpy()`, or `.cpu()`. With fewer
sources than genes the result holds only the computed pair values (`4 * s * (n - 1)`
bytes) and materializes the full `(n, n)` tensor on the GPU only when `.matrix`
is accessed. `FDR(scores)` reads those pair values in place on the GPU:

```python
scores = tnx.HistogramTE(tau=1)(data, device="cuda")   # TE matrix and bins on GPU
res = tnx.FDR(alpha=0.01, dpi_trim=True)(scores)       # thresholded in place on GPU
te_np = scores.matrix_numpy()                          # explicit host copy, only when needed
```

`Pipeline` chains estimation, optional transforms, and selection. In the
following examples, both pipelines keep intermediate scores on the GPU.
Use [`explain()`](pipeline.md#automatic-native-fusion-explain) to inspect
which stages run together.

```python
net = (tnx.HistogramTE(tau=1) | tnx.FDR(alpha=0.01, dpi_trim=True))(data, device="cuda")
src, tgt = net.grn.pairs[:, 0], net.grn.pairs[:, 1]    # CUDA int64 tensors

test = (
    tnx.HistogramTE(tau=1)
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
)(data, device="cuda", keep_statistics=True)
effective_te = test.grn.edge_scores                     # CUDA float32 tensor
p = test.p_values                                       # (n, n) CUDA tensor
```

The native entries return unused PyTorch cache blocks to the device before
planning memory from free VRAM, and restore the caller's current device
afterwards.

Global operations such as sorting and Benjamini–Hochberg correction require
synchronization between kernel launches. Runs without coarsening (TENEX-NC) use shared-memory histograms where
they fit and route only oversized gene pairs through a batched global-memory
histogram kernel. The `"torch"` backend of `HistogramTE` remains the reference
implementation. For every supported native configuration, the final bins, TE
matrix, statistical outputs, selected edge pairs, and selected-edge values
match the established path bit for bit.

For the pooled empirical null, raw surrogate TE values remain in CUDA memory
when they fit, and otherwise stream through planned tiles. The native backend
standardizes and sorts one sparsity stratum at a time; strata exceeding one
radix-sort call are split into sorted chunks whose exceedance counts are
summed, producing the exact same empirical p-values.

## Binary data

The default native backend counts binary data (`bin_max_alg == 2`) with the
Full-SMEM kernel on CUDA and the CPU-Kernel on the CPU. The GEMM-B2 kernel,
which recasts the counting as matrix multiplication, runs only with
`backend="torch"`. That backend selects it on CUDA when every gene is binary
after discretization, no source filter is active, and each sample has one bin
(the bins of every method except `FSBW-B` and `FSBW-T`, which bin each sample
on three grids). Binary bins of three grids take a histogram kernel instead, and
`HistogramTE(kernel="GEMM-B2", backend="torch")` for them raises `ValueError`
before any work. To binarize the [mESC files](mesc.md#get-the-data) at
load time, set `make_binary=True`.

```python
scrna = tnx.load_scrna(
    expression="data/mesc/expression.csv",
    pseudotime="data/mesc/pseudotime.txt",
    branch="data/mesc/branch.txt",
    make_binary=True,
)
```

## Numerical reproducibility

TENEX uses the FastTENET/MATE discretizers as one semantic reference. The
NumPy path ports those routines directly, including float interpolation for
FSBW-I, `digitize` for FSBN and log, `qcut` tie handling for FSBQ, and the
scikit-learn K-means defaults. The CUDA path reproduces the same partitions,
including the boundary-sensitive sequential float32 reduction order used on
FastTENET's aligned matrix.

```python
# Follow the device. FSBW-L uses its exact CUDA port on a GPU.
scores = tnx.HistogramTE(binning_backend="auto")(data, device="cuda")

# Force the FastTENET/MATE NumPy reference on any device (a setting of the "torch" backend).
scores = tnx.HistogramTE(backend="torch", binning_backend="numpy")(data, device="cuda")

# Select the compiled FSBW-L CUDA port explicitly.
scores = tnx.HistogramTE(binning_backend="cuda")(data, device="cuda")

# FastTENET binning_opt={"num_bins": 5} equivalent for supported methods.
scores = tnx.HistogramTE(binning="FSBQ", num_bins=5)(data, device="cuda")
```

Backend selection and bin coarsening are independent. `binning_backend` chooses
where the original discretizer is evaluated. Coarsening, when requested, is a
subsequent lossy merge of already occupied states. Use `coarsening=False` for
the unmodified FastTENET partition.

To apply an identical maximum state count on every device, set
`bin_max_fix`. For example, the following call merges adjacent dense states
only for genes with more than 24 states:

```python
scores = tnx.HistogramTE(bin_max_fix=24)(data, device="cuda")
```

A raw bin is `floor((x - origin) / width)` in float32. When the shifted
origin or `x - origin` overflows, or a floored quotient exceeds `2^24` in
magnitude (a very large `kp`, or a very small one for `FSBW`), float32 can no
longer tell neighboring bins apart. For such a gene with more than one value,
every route (NumPy, C++ and CUDA, for `FSBW`, `FSBW-L`, `FSBW-R`, `FSBW-B` and
`FSBW-T`) raises the same
`ValueError` that names the method and the row, instead of putting distinct
values into one bin. Scale the values or change `kp`. A gene of one value keeps
one bin for any `kp`.

When `coarsening=False` is also set, the maximum applies during FSBW-L binning
and no states are merged afterwards. A gene whose FastTENET bins occupy more
than 24 values is binned again with the bin width `(max - min) / 23`, and the
other genes keep their FastTENET bins:

```python
scores = tnx.HistogramTE(coarsening=False, bin_max_fix=24)(data, device="cuda")
```

### Reproducibility across devices

- **Histogram TE on CUDA.** Given the same bin partition, the native CUDA
  backend reproduces scores across GPU models and GPU counts. Automatic
  coarsening can change the partition when devices have different amounts
  of shared memory. Disable coarsening or choose a fixed cap for comparisons.
- **CPU TE, TRACE and Gaussian TE.** The CPU-Kernel and the CPU TRACE evaluate
  log2 with a correctly rounded implementation in C++, and the CPU Gaussian TE
  evaluates log1p, exp and erfc with fixed algorithms. All of them use IEEE
  basic operations only, so the CPU results are the same on every CPU, C
  library and compiler. The CPU and the GPU do not compute the same bits,
  because the CUDA kernels evaluate log2 in float32.
- **Gaussian TE and its tests on CUDA.** The TE of each pair, the `log1p`
  series and the TE of TNX-mGTE, the analytic p-values, and the `R^2` and
  F tail of the Gaussian surrogate test use these fixed functions on the GPU
  too. Their bits therefore do not depend on the CUDA version. The extrapolated
  tail of the pooled null uses the same fixed exponential on every route: the
  native histogram test on the CPU and on the GPU host, and the Python routes of
  the pooled p-values of the histogram and Gaussian surrogate tests.
- **FDR.** The z-score p-values equal `1.0 - scipy.stats.norm.cdf(z)` of the
  running host. The native conversion is checked against SciPy once per
  process and device, and SciPy converts them when the check fails. A host
  with another C library or SciPy build can therefore select different pairs
  at the cutoff.
- **NumPy version.** The mean and standard deviation of the FDR rule, the
  TRACE cutoff and the other host sums add the values as one pairwise tree on
  every NumPy version, the order of `np.add.reduce` from NumPy 2.3 on. NumPy
  2.2 and earlier add blocks of 8,192 values one after another, so FastTENET
  gives the FDR edges of TENEX bit for bit only with NumPy 2.3 or later.
- **Network deconvolution on the CPU.** It uses the LAPACK of PyTorch (`gesdd`
  and `getrf`/`getrs`), whose results depend on the instruction set and the
  number of threads.
- **`log` binning.** It follows the `np.log10` and `np.logspace` of the
  FastTENET/MATE reference, whose last bits differ between AVX-512 and AVX2
  hosts because NumPy evaluates them with its own vector code on CPUs with
  AVX-512. The native backend computes one fixed result on every host, equal
  to the NumPy reference on an AVX-512 host. The NumPy path takes the decades
  of `np.log10` from fixed tables of those results but computes the edges with
  `np.logspace` of the running host, so a value at a bin edge can still fall
  into another bin on another host.

## Understanding `ScoreMatrix`

<a id="choosing-storage-and-export-dtypes"></a><a id="inspecting-the-matrix"></a><a id="saving-the-matrix"></a>

Keep the score object to try additional selectors without recomputing TE.
Use [results and exports](results.md) to inspect directions, save a matrix,
or write a network. See [output precision](results.md#choosing-storage-and-export-dtypes)
for conversions.

## Profiling the run

Pass `profile=True` to record per-phase timings on `scores.timings`. The
dictionary holds durations in seconds and, on the native CUDA path, three
entries that are not durations. These are `binning_blocks` (the number of
binning blocks), `te_tiles` (the number of TE tiles), and
`te_class_execution` (a flag, 1 when the TE ran the gene pairs in classes, else 0).

```python
COUNT_KEYS = {"binning_blocks", "te_tiles", "te_class_execution"}

scores = tnx.HistogramTE()(data, device="cuda", profile=True)
for phase, value in scores.timings.items():
    if phase in COUNT_KEYS:
        print(f"{phase:18s} {int(value)}")
    else:
        print(f"{phase:18s} {value:.4f} s")
```

## Selecting a kernel

On CPU and CUDA, `HistogramTE` selects a kernel automatically
from the data (`bin_max_alg`, binary status, source filter) and hardware. To
request a specific kernel by name (benchmarking/debugging), set `backend="torch"`
and `kernel=...` (a kernel with `backend="auto"` or `"native"` raises
`ValueError`). The default coarsening still applies to the bins of a requested
kernel; give `coarsening=False` to keep every bin:

```python
scores = tnx.HistogramTE(backend="torch", kernel="Full-SMEM")(data, device="cuda")
```

See [Kernels and Performance](kernels.md) for the conditions under which each
kernel is selected.

## End to end: from data to a network

Chain a histogram estimator and selector to get a named edge list directly
from `data` above. For options and validation rules, see [pipelines](pipeline.md).

```python
pipeline = tnx.HistogramTE() | tnx.FDR(top_k=1, dpi_trim=False)
network = pipeline(data, device="cpu")
print(network.grn.to_edge_list())
```
