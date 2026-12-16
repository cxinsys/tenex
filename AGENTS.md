# TENEX for AI coding agents

This guide is written for AI coding agents that help researchers **use** or
**extend** TENEX. It captures the architecture, the public API, the invariants that must
hold, and the workflow for changing the code. Read it before proposing edits or
generating example code.

(The same content lives in `AGENTS.md` at the repository root, which most agents
discover automatically.)

---

## 1. What TENEX is

**TENEX** (TENET eXtremely optimized) computes pairwise **transfer entropy (TE)**
on the GPU to infer **gene regulatory networks (GRNs)** from single-cell RNA-seq
data. It is a high-performance GPU implementation of TENET-style TE that
reproduces the results of [FastTENET](https://github.com/cxinsys/fasttenet)
(itself a fast version of TENET).

The core idea: estimating TE for every ordered gene pair reduces to counting a
**3-D joint histogram** over three discretized values per cell, namely the
future level of the target gene, its own present level, and the present level
of the candidate regulator. This counting is the bottleneck. TENEX accelerates it by

1. packing each `(future, past-self, past-other)` bin triplet into a single
   integer address and counting directly on the GPU (no sorting), and
2. auto-selecting, per dataset and device, the fastest of several CUDA kernels.

The NumPy and CUDA paths reproduce the same FastTENET/MATE discretized states,
including boundary cases. Given those bins, TENEX reproduces the FastTENET TE
kernel within float32 rounding. Automatic bin coarsening is a separate,
deliberately approximate step and is the only intended partition difference.

---

## 2. Repository layout

```
tenex/
├── __init__.py            curated top-level public API surface (see §4)
├── _device.py             unified device resolution, SmallDataCUDAWarning
├── _log.py                thread-safe verbose_mode, set_verbose, warn_once
├── _result.py             zero-copy tensor/CuPy/DLPack/NumPy export helpers
├── io.py                  ExpressionData, load_scrna, log_total_counts, binarize
├── te/                    TE estimators and device-native ScoreMatrix
│   ├── __init__.py          HistogramTE, GaussianTE, MultivariateGaussianTE, MultivariateHistogramTE, ScoreMatrix
│   ├── histogram.py         HistogramTE estimator
│   ├── gaussian.py          GaussianTE estimator
│   ├── multivariate.py      MultivariateGaussianTE estimator (TNX-mGTE, CUDA)
│   ├── multivariate_histogram.py  MultivariateHistogramTE estimator (TNX-mHTE, CUDA/CPU)
│   └── result.py            ScoreMatrix container
├── transforms/            score and edge transforms
│   ├── __init__.py          NetworkDeconvolution, CLR
│   ├── deconvolution.py     NetworkDeconvolution (ScoreMatrix / GRN / NetworkResult)
│   └── clr.py               CLR (Context Likelihood of Relatedness)
├── inference/             network selectors and result containers
│   ├── __init__.py          FDR, SurrogateTest, TRACE, POINT, GRN, NetworkResult, ...
│   ├── selectors.py         FDR, SurrogateTest, TRACE, POINT callable selectors
│   ├── results.py           NetworkResult, SurrogateResult, TRACEResult, POINTResult, TrajectoryResult
│   ├── grn.py               device-native GRN container
│   ├── fdr.py / clr.py / nd.py   matrix-based inference primitives
│   ├── surrogate_testing.py histogram surrogate statistical test
│   ├── gaussian_surrogate.py     Gaussian surrogate statistical test
│   ├── trace.py             TRACE marginal key-driver inference (OutTE/InTE)
│   └── point.py / point_gaussian.py  stepwise conditional TE (POINT)
├── pseudotime/            native GPU/CPU pseudotime estimation
│   ├── __init__.py          run, dpt, paga, slingshot, monocle3, PseudotimeResult, steps, ops
│   └── steps.py / ops.py    low-level kNN, UMAP connectivities, diffusion map ops
├── pipeline.py            Pipeline (| composition + native C++/CUDA fusion planner)
├── functional.py          transfer_entropy, infer_network functional shortcuts
├── trajectory.py          trajectory_grn (device-resident pseudotime -> GRN)
├── preprocess.py          FSBW-L discretization, dense remap, bin coarsening
├── kernels/               TE compute kernels
│   ├── __init__.py          TEKernel ABC, registry, tenex.kernels.select_kernel()
│   ├── gemm_b2.py           GEMM kernel (binary data, bin_max_alg == 2)
│   ├── full_smem.py         Full-SMEM kernel (small bin_max_alg)
│   ├── adaptive_smem.py     Adaptive-SMEM kernel (large bin_max_alg, per-pair sizing)
│   ├── cpu_kernel.py        CPU-Kernel: native C++ CPU TE (default on CPU)
│   ├── scatter_add.py       Scatter-Add: retained PyTorch TE, requested by name only
│   └── *_surrogate_test.py  fused surrogate-test variants
├── csrc/                  CUDA & C++ kernel sources (*.cu, *.cpp), compiled into tenex/_ext
└── _ext/                  AOT-compiled extension modules (built at install)

tests/        pytest suite        tutorials/  runnable examples
docs/         mkdocs site         .github/    CI (wheels, docs, index)
```

---

## 3. Installation and environment

- Python >= 3.10, Linux x86_64 or Windows x86_64, an NVIDIA GPU for the CUDA
  path (an explicitly selected CPU implementation also exists). Install PyTorch
  separately as a Python package. Select the CUDA-matched wheel before
  installing the corresponding TENEX AOT wheel. The native CPU routines do not
  require system BLAS or LAPACK libraries. For unpublished wheels, follow
  the source build instructions in `INSTALL.md`.

```bash
# Install PyTorch first, then TENEX (PyPI stays primary, TENEX wheels are extra)
# CUDA 13.2 line, Linux or Windows: Python 3.11-3.13 (on Python 3.10 use torch==2.12.1)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# For Python 3.10 use tnx==0.2.1+pt212cu132 with torch==2.12.1
pip install "tnx==0.2.1+pt215cu132" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu132/

# CUDA 12.8 line, Linux or Windows: Python 3.10-3.13
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install "tnx==0.2.1+pt211cu128" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu128/
```

Pick the line that the user's NVIDIA driver supports (`cu132` or `cu128`) and
use it in both URLs. See `INSTALL.md` for the wheel matrix, source builds, and
explicit development JIT.

---

## 4. Public API (top-level `tenex` & structured submodules)

TENEX exposes a modular, PyTorch-style API organized into six focused submodules
(`tenex.io`, `tenex.te`, `tenex.transforms`, `tenex.inference`,
`tenex.pseudotime`, `tenex.kernels`) with curated top-level exports. All result
tensors (`ScoreMatrix`, `GRN`, `NetworkResult`, `PseudotimeResult`) are
**device-native** (`torch.Tensor` on the compute device). Analytic p-value
selection uses host copies of scores and p-values.

```python
import tenex as tnx

# 1. Load + align scRNA-seq data -> ExpressionData (sources & total_counts auto-propagated)
data = tnx.io.load_scrna(
    expression, pseudotime, branch,  # positional; every argument after branch is keyword-only
    gene_names=None, branch_id=1, sources=None, make_binary=False, total_counts=None,
)

# 2. Estimators (tenex.te) -> device-native ScoreMatrix
te = tnx.HistogramTE(
    tau=1, binning="FSBW-L", kp=0.5, num_bins=None,
    binarization=None, binarization_kwargs=None,
    coarsening=None, bin_max_fix=None, backend="auto", kernel=None,
)
gte = tnx.GaussianTE(
    tau=1, history=1, history_step=1, source_lags=None,
    conditions=None, segments=None, segment_ids=None, segment_standardize=True,
    gemm_path="auto", gemm_precision="float64", target_tile=None,
    sparse="auto", outputs=("te", "partial_correlation", "p_values"), output_dtype=None,
)
mvte = tnx.MultivariateGaussianTE(
    tau=1, half_life=None, n_components=0, burn_in=0,
    deconvolve=False, nd_scale=0.99, gemm_precision="float64", output_dtype="float32",
    exact_form=False, p_values=False,
)
mvhte = tnx.MultivariateHistogramTE(
    tau=1, half_life=None, n_components=0, burn_in=0, num_bins=2,
    target_form="change", conditioning="summaries", clr=False, output_dtype="float32",
)

scores = te(data, device="auto")           # unified device: "auto"|"cpu"|"cuda"|"cuda:i"|i|[0,1]|"cuda:all"

# 3. Transforms (tenex.transforms) & Selectors (tenex.inference)
nd = tnx.NetworkDeconvolution(scale=0.99, spectral_norm="auto", solve="auto")
clr = tnx.CLR(statistics="fixed")
fdr = tnx.FDR(alpha=0.01, top_k=0, dpi_trim=True, dpi_trim_threshold=0.0, use_p_values=False)
surr = tnx.SurrogateTest(n_surrogates=None, alpha=0.01, shuffle="auto", p_method="auto")
trace = tnx.TRACE(n_surrogates=100, significance=2.0)
point = tnx.POINT(density="histogram", alpha=0.05, n_surrogates=100)

# Reuse one ScoreMatrix across selectors
fdr_res = fdr(scores)                      # -> NetworkResult (.grn, .pre_trim_grn)
surr_res = surr(scores)                    # -> SurrogateResult (.grn, .effective_te, .p_values)
trace_res = trace(scores)                  # -> TRACEResult (.grn, .out_te, .in_te, .top_drivers())

# 4. Composable Pipeline (| syntax, automatic native C++/CUDA fusion)
pipe = te | nd | clr | fdr                 # pre-selection transforms
res = pipe(data, device="cuda", keep_scores=False, return_intermediates=False)

weighted = (te | surr | nd)(data, device="cuda")  # post-selection edge reweighting (.grn, .raw_grn)

# 5. Functional shortcuts
scores = tnx.transfer_entropy(data, method="histogram", tau=1, device="auto")
res = tnx.infer_network(data, estimator="histogram", selector="fdr", device="auto")

# 6. Pseudotime -> GRN on one GPU (zero host copy)
pt = tnx.pseudotime.run(
    "slingshot", adata, basis="X_pca", cluster_key="leiden", start_cluster="0", device="cuda",
)
# trajectory_grn fuses HistogramTE and FDR or SurrogateTest on the device; it refuses
# pre-selection transforms (nd, clr before the selector), so use estimator | selector
# (optionally followed by a post-selection transform such as | nd).
traj_pipe = te | fdr
traj = tnx.trajectory_grn(adata, pt, lineage="Lineage1", pipeline=traj_pipe, device="cuda")
# or directly: traj_pipe(adata, trajectory=pt, lineage="Lineage1", device="cuda")

# 7. Thread-safe verbosity control (never clobbered by calls)
with tnx.verbose_mode(True):
    res = pipe(data, device="cuda")
```

- **Device contract**: `device="auto"` keeps an existing CUDA input's GPU, else
  selects the current default CUDA GPU (single GPU) if available, else `"cpu"`.
  Multi-GPU requires explicit `device=[0, 1]` or `device="cuda:all"`. Small
  CPU-originated CUDA workloads emit a one-time `tnx.SmallDataCUDAWarning`
  without ever auto-switching to CPU.
- **Kernels**: `tenex.kernels.registered_kernels()`, `tenex.kernels.select_kernel(...)`,
  `tenex.kernels.get_kernel(name)`, `tenex.kernels.TEKernel`.
- **Low-level pseudotime steps**: `tenex.pseudotime.ops` (`knn`, `scanpy_neighbors`,
  `smooth_knn_dist`, `umap_connectivities`, `transitions_sym`, `diffusion_map`,
  `connected_components`, `dpt_from_diffmap`, `to_cupy`).

---

## 5. How it works (3-stage pipeline)

**Stage 1. Discretization and dense remapping** (`preprocess.py`). Continuous
expression is binned with the bandwidth-based **FSBW-L** scheme (`kp = 0.5`).
Because most genes use only a few of the available bins, TENEX renumbers the
used bins of each gene to consecutive integers `0..b_g-1`. The global maximum
`bin_max_alg = max_g b_g` drives kernel selection in every mode.

**Stage 2. Kernel selection and TE computation** (`kernels/`). `tenex.kernels.select_kernel`
returns the first supported kernel in priority order:

| Kernel | Selected when | Mechanism |
|--------|---------------|-----------|
| `GEMM-B2` | `bin_max_alg == 2`, CUDA, no source/TF filter | binary counts become 3 matrix multiplications + 1 fused Triton kernel; no per-pair histogram |
| `Full-SMEM` | `bin_max_alg**3 <= 65536` and the histogram fits the device shared-memory capacity | full 3-D histogram in on-chip shared memory (SMEM), one gene pair per CUDA block, fast SMEM atomics |
| `Adaptive-SMEM` | CUDA available, larger `bin_max_alg` | per-pair histogram sized `b_i*b_i*b_j` instead of the global max; high-cardinality genes are coarsened to fit |
| `CPU-Kernel` | CPU selected, 1-1024 bins for each gene | native C++ histograms and independent-pair workers; default CPU TE |
| `Scatter-Add` | requested by name only | retained PyTorch reference; `auto_selectable` is False, so automatic selection and AOT failures never pick it |

Key sizing facts (for reasoning about kernel choice and memory):

- Full-SMEM per-block size: `SMEM(b_max, W) = [b_max*(b_max+1)^2 + W] * 4` bytes
  (`W` = warps per block; count arrays are `int32`, hence `* 4`).
- `S_opt-in` is the device opt-in shared memory, queried at runtime via the CUDA
  attribute `cudaDevAttrMaxSharedMemoryPerBlockOptin`. **It is device-dependent.**
  On the workstation GPUs used for the paper benchmarks (RTX A5000, RTX 4090,
  RTX PRO 6000 Blackwell Max-Q, all compute capability with 99 KB opt-in) it is
  101,376 bytes (99 KB), giving `bin_max_dev = 28`. Data-center cards differ. Never
  hard-code a single value; derive it from the device.
- `bin_max_dev` = largest `b` with `[b*(b+1)^2 + W] * 4 <= S_opt-in`. When
  `bin_max_alg > bin_max_dev`, **bin coarsening** uniformly merges adjacent bins down to
  `bin_max_dev` so every pair fits on chip. Coarsening is lossy but its accuracy
  impact is small. It deliberately changes the bins. Without coarsening, TENEX
  reproduces the FastTENET-aligned FSBW-L boundary assignments exactly.

**Stage 3. Integration and GRN inference** (`inference/`). Per-pair (and
per-GPU) TE values are assembled into the `n x n` matrix; edges are selected by
the default nominal z-score/BH threshold and optionally trimmed by the data
processing inequality (DPI) to remove indirect edges. The Gaussian p-values are
not calibrated under the dependent, non-Gaussian TE distribution, so this
default acts as a data-driven cutoff rather than guaranteed FDR control.

Multi-GPU: the SMEM kernels split gene pairs across devices via a thread pool;
GEMM-B2 splits output rows.

---

## 6. Notation (used across code, docs, and the paper)

- `n`: number of genes
- `g`: gene index (`g = 1..n`), the subscript in `max_g` and `b_g`
- `i, j`: gene-pair indices, used in `T[i, j]`, `b_i`, `b_j`
- `l`: number of cells along pseudotime
- `l_eff`: `l - tau`, the number of valid lagged time points
- `tau`: time lag (default 1, FastTENET's `dt`)
- `kp`: FSBW-L bandwidth left-shift parameter (kappa, default 0.5)
- `b_g`: bin count after dense remapping (bins are `0..b_g-1` for gene `g`)
- `bin_max_alg`: global max bin count set by the binning algorithm without a
  limit, `max_g b_g` (kernel-selection criterion in every mode);
  `run_info['bin_max_alg']`, `result.bin_max_alg`
- `bin_max_fix`: bin limit fixed by the user, the argument of `HistogramTE`; `run_info['bin_max_fix']`
- `bin_max_dev`: max bin count fitting the device SMEM capacity (coarsening
  limit of TENEX-C); `run_info['bin_max_dev']`
- `bin_max` (paper `b_max`): global max bin count in the TE computation, after
  coarsening or a bin limit; `run_info['bin_max']`, `result.bin_max`
- `b_i, b_j`: per-pair bin counts
    - Adaptive-SMEM sizes each pair histogram as `b_i*b_i*b_j`
- `W`: warps per CUDA block (appears in the SMEM size formula)
- `S_opt-in`: device opt-in shared-memory capacity, in bytes
    - queried at runtime
    - sets `bin_max_dev`
- `X_r`: raw binned matrix (FSBW-L output)
- `X_d`: dense-remapped binned matrix
- `X_c`: coarsened binned matrix
- `T`: TE matrix
    - internal layout: `T[i, j] = TE(j -> i)`
    - public layout: `result.matrix[i, j] = TE(i -> j)`

---

## 7. Build, test, and develop

- **Build the AOT wheel** (compiles `csrc/*.cu` into `tenex/_ext`):
  ```bash
  python setup.py bdist_wheel
  ```
  `setup.py` imports `torch` at build time and lists the CUDA extensions; the
  `_ext` `.so` files are gitignored and produced by the build.
- **Run tests:** `pytest` (suite under `tests/`; CUDA tests are marked `cuda`).
- **Verify binary architecture coverage.** The default CUDA AOT build targets
  SM75, SM86, SM89 and SM120. A narrower explicit list is for research builds.
  Before replacing distribution binaries, run
  `python benchmarks/verify_wheel_architectures.py dist/*.whl` and retain the
  result. Passing tests on SM120 does not validate execution on other GPUs.
- **Docs:** `mkdocs serve` (config in `mkdocs.yml`, sources under `docs/`).
- **CI:** `.github/workflows/build-wheels.yml` builds the wheel matrix
  (PyTorch x CUDA x Python); `docs.yml` deploys the docs; `publish-index.yml`
  publishes the wheel index.

### Adding a kernel
Subclass `TEKernel` (`kernels/__init__.py`), implement `supports(...)` (the
selection predicate) and the compute entry points, then `register(...)` it. The
registry is priority-ordered; `tenex.kernels.select_kernel` returns the first whose `supports`
is true. If it needs a CUDA source, add the `.cu` to `csrc/` and a matching
`CUDAExtension` in `setup.py`.

### Adding an inference selector or transform
Subclass `tenex.inference.Selector` (in `inference/selectors.py`) or
`tenex.transforms.Transform` (in `transforms/_base.py`), export it from the
submodule `__init__.py` (and `tenex/__init__.py` if it belongs in the curated
top-level namespace), and wire any native fusion path in `pipeline.py`.

---

## 8. Invariants and guardrails (important for AI edits)

These are hard constraints. Violating them is a regression.

1. **Numerical fidelity.** TENEX must reproduce FastTENET TE values (float32
   precision) on every code path except where bin coarsening is explicitly
   applied. Never introduce overflow, NaN, or silent precision loss. Count
   arrays are `int32` (assumes `l_eff < 2^31`); bin indices are `int8` when
   `bin_max <= 127`.
2. **No data-specific hyperparameters.** The pipeline must work across all data
   scales. Do not tune thresholds, batch sizes, or `bin_max_dev` to one dataset;
   derive device-dependent quantities at runtime.
3. **Rebuild after kernel/source changes.** Editing `csrc/*.cu` or anything that
   affects the compiled extensions requires rebuilding and reinstalling the AOT
   wheel; the installed `_ext/*.so` will otherwise be stale.
4. **CPU/GPU parity.** The CPU and GPU kernels must agree
   numerically. The `tenex.kernels.select_kernel` decision is deterministic from `(bin_max_alg,
   device, source_filter)`.
5. **`binning_backend` semantics.** `"auto"` follows the device. For FSBW-L on
   CUDA it selects the compiled TENEX CUDA backend; on the CPU it selects NumPy.
   `"numpy"` and `"cuda"` override that selection. NumPy is the
   FastTENET/MATE semantic reference. CUDA must reproduce the same occupied
   states, including the sequential float32 reduction of FastTENET's aligned
   matrix, boundary placement, and tie handling. The native CUDA pipeline supports all discretizers. Backend
   selection is independent of optional bin coarsening.
6. **`bin_max_fix` semantics.** A fixed cap from 2 through 255 disables
   device-dependent coarsening. By default, TENEX merges adjacent occupied
   bins as needed. With `coarsening=False`, it applies the cap during FSBW-L
   binning. This combination requires FSBW-L without binarization.
7. **Match CUDA versions.** A TENEX wheel is tied to a specific PyTorch x CUDA
   build; never assume a wheel works across CUDA majors.
8. **No automatic fallback.** If the requested backend, device, numerical
   provider, execution mode or AOT module is unavailable, unsupported or fails
   validation, raise an actionable error and preserve the original cause.
   Do not warn and continue through CPU, Python/ATen, another solver, an
   approximate implementation, a discovered system library or a JIT build.
   Alternative execution requires an explicit selection before the call.
   Failed configuration discovery must not substitute guessed defaults.
   Algorithm-defined kernel selection within the requested backend must
   preserve its numerical contract and is distinct from failure recovery.
   Documented ``auto``/``device=None`` selection happens before execution;
   it does not authorize retrying on CPU after CUDA fails. Omitted numerical
   settings select a fixed native profile, not optional-package discovery.
   Verified CPU BLAS/LAPACK and native GPU cuBLAS/cuSOLVER/cuSPARSE remain
   permitted. References to CPU or JIT paths in this guide describe explicit
   implementations, not permission to switch to them automatically.
9. **Python-package-managed dependencies.** End users must not need system
   BLAS/LAPACK installation or library-path environment variables. Vendor
   pinned, verified CPU numerical binaries and their support libraries in
   the TENEX wheel, or declare supported Python package dependencies. Obtain
   GPU userspace libraries from matching NVIDIA Python wheels. Base OS/Python
   ABI requirements and the NVIDIA kernel driver are platform prerequisites,
   not dependencies that pip can replace. Missing packaged libraries must
   raise errors without searching system directories.

---

## 9. Common pitfalls

- Passing a NumPy array to `load_scrna` requires `gene_names`.
- `result.matrix[i, j]` is `TE(i -> j)` (the public layout is transposed from the
  internal `T[i, j] = TE(j -> i)`).
- TRACE and the surrogate test consume the discretized bins on the
  `ScoreMatrix`; run them on a result produced with the default
  single-lag binning.
- Forcing `kernel="GEMM-B2"` fails unless the data is binary (`bin_max == 2`) and
  no source filter is active.

---

## 10. References

- Paper: a manuscript describing TENEX (citation will be added on publication).
- Upstream: FastTENET (Sung et al.) and TENET.
- License: TENEX Non-Commercial License (see `LICENSE`). Non-commercial use only.
  The third-party code listed in `THIRD_PARTY_NOTICES` keeps its own license.
