<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cxinsys/tenex/main/tenex/assets/tenex_logo_darkmode.png" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/cxinsys/tenex/main/tenex/assets/tenex_logo_lightmode.png" />
    <img alt="TENEX" src="https://raw.githubusercontent.com/cxinsys/tenex/main/tenex/assets/tenex_logo_lightmode.png" width="400" />
  </picture>
</p>

<h3 align="center">TENET eXtremely optimized</h3>

<p align="center">
  GPU-accelerated Transfer Entropy &amp; Gene Regulatory Network inference framework for single-cell RNA-seq and multivariate time-series data
</p>

<p align="center">
  <a href="https://github.com/cxinsys/tenex/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/cxinsys/tenex/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://pypi.org/project/tnx/"><img alt="PyPI" src="https://img.shields.io/pypi/v/tnx.svg" /></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg" />
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-12.8%20%7C%2013.2-76B900.svg" />
  <img alt="Platform" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey.svg" />
  <a href="https://github.com/cxinsys/tenex/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Non--Commercial-green.svg" /></a>
</p>

<p align="center">
  <a href="https://cxinsys.github.io/tenex/"><b>Documentation</b></a> ·
  <a href="https://github.com/cxinsys/tenex/blob/main/INSTALL.md"><b>Installation</b></a> ·
  <a href="https://github.com/cxinsys/tenex/releases"><b>Releases</b></a>
</p>

---

**TENEX** computes pairwise and multivariate transfer entropy (TE) for
gene regulatory network inference from scRNA-seq and time-series data.
TE measures directed statistical dependence. Along pseudotime, successive
observations can come from different cells, so an edge alone cannot establish
causal regulation.

On the four [benchmark datasets](#performance), uncoarsened histogram TE
(`HistogramTE(coarsening=False)`) matched [FastTENET](https://github.com/cxinsys/fasttenet)
within float32 rounding. The default uses automatic bin coarsening when needed.
This approximation can change scores and selected edges across GPUs. On CeNGEN,
the default achieved **38,639x** speedup on one GPU and **139,620x** on four
GPUs relative to single-GPU FastTENET.

## Features

- **Composable, PyTorch-style modular API**: `HistogramTE`, `GaussianTE`, `MultivariateGaussianTE`, `MultivariateHistogramTE`, `NetworkDeconvolution`, `CLR`, `FDR`, `SurrogateTest`, `TRACE`, `POINT`, and unified `Pipeline` (`|`)
- **Device-native results** include PyTorch tensors with explicit NumPy export. For limited host RAM, `GaussianTE` and `FDR(use_p_values=True)` support [optional disk storage](docs/pipeline.md#disk-backed-gaussian-scores-and-fdr).
- **Native C++/CUDA execution** fuses compatible pipelines into a single call.
- **Device selection** uses `device` throughout. Available choices depend on the operation. For example, `MultivariateGaussianTE` requires one CUDA GPU.
- **FastTENET-complete discretization**: FSBW, FSBW-L, FSBW-R, FSBW-B, FSBW-I, FSBW-T, FSBN, FSBQ, k-means, and log with matching boundary and tie rules
- **Native GPU/CPU pseudotime**: DPT, PAGA, Slingshot, and Monocle 3 (CPU & CUDA, from UMAP coordinates or from principal components with the native Monocle 3 UMAP step and `cluster_cells`), linked directly to GRN inference via `trajectory_grn`

## Quick Start

These examples use the **0.2.1 API**. For a runnable example with synthetic
data, see [the basic tutorial](https://github.com/cxinsys/tenex/blob/main/tutorials/tutorial_basic.py).
The example below uses [the bundled mESC files](https://github.com/cxinsys/tenex/tree/main/data/mesc)
from the repository root. In the expression CSV, rows represent cells and
columns represent genes. The first column contains cell IDs. The pseudotime
and branch files each have one entry for every cell in the same order.

```python
import tenex as tnx

# 1. Load scRNA-seq data (aligned by pseudotime within selected branch)
data = tnx.io.load_scrna(
    expression="data/mesc/expression.csv",
    pseudotime="data/mesc/pseudotime.txt",
    branch="data/mesc/branch.txt",
    sources=None,  # or pass a list of source gene names
)

# 2. Compute TE once and reuse the resulting GPU tensor
te = tnx.HistogramTE(tau=1, binning="FSBW-L")
scores = te(data, device="cuda")          # -> ScoreMatrix (CUDA torch.Tensor)

# Reuse the same GPU-resident ScoreMatrix across selectors & transforms:
fdr_res = tnx.FDR(alpha=0.01, dpi_trim=True)(scores)
fdr_res.grn                               # final GRN (after DPI trimming)
fdr_res.pre_trim_grn                      # GRN before DPI trimming

surr_res = tnx.SurrogateTest(n_surrogates=100, alpha=0.01)(scores)
surr_res.effective_te                     # (n, n) bias-corrected TE tensor on GPU
surr_res.p_values                         # (n, n) empirical p-value tensor on GPU
surr_res.grn                              # significant directed GRN
```

Compose score transforms, selectors, and post-selection edge reweighting with `Pipeline` or the pipe operator (`|`):

```python
# Score transforms before selection:
pipe = (
    tnx.HistogramTE(tau=1)
    | tnx.NetworkDeconvolution(scale=0.99)
    | tnx.CLR()
    | tnx.FDR(alpha=0.01, dpi_trim=False)
)
res = pipe(data, device="cuda")

# Post-selection edge deconvolution (place ND after the selector):
weighted = (
    tnx.HistogramTE(tau=1)
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
    | tnx.NetworkDeconvolution(scale=0.99)
)(data, device="cuda")
```

For the next two examples, `adata` is an AnnData object. The Slingshot
example expects PCA coordinates in `adata.obsm["X_pca"]` and cluster labels
in `adata.obs["leiden"]`, including a starting cluster named `"0"`.

```python
# Gaussian TE on AnnData
gte = tnx.GaussianTE(tau=1, history=1, conditions="log_total_counts")
g_res = (gte | tnx.SurrogateTest(n_surrogates=100, alpha=0.01))(adata, device="cuda")

# Pseudotime -> GRN on one GPU (zero host round-trip)
pt = tnx.pseudotime.run("slingshot", adata, basis="X_pca", cluster_key="leiden", start_cluster="0", device="cuda")
traj = tnx.trajectory_grn(adata, pt, lineage="Lineage1", device="cuda")

# Concise functional one-liners:
scores = tnx.transfer_entropy(data, method="histogram", tau=1, device="cuda")
res = tnx.infer_network(data, estimator="histogram", selector="fdr", device="cuda")
```

## Installation

Check [Releases](https://github.com/cxinsys/tenex/releases) for a matching
0.2.1 wheel. If it is unavailable, [build this checkout from source](https://github.com/cxinsys/tenex/blob/main/INSTALL.md#2-build-from-source).
The older 0.1.0 package uses a different API.

[TENEX 0.2.1](https://github.com/cxinsys/tenex/releases/tag/v0.2.1) adds
Monocle 3 from raw counts and native p-values for multivariate Gaussian TE.

For GPU builds, install matching PyTorch first, then install TENEX. Keeping
PyPI as the primary index lets NumPy, SciPy, and the
other runtime dependencies resolve normally, while the TENEX wheel index is
added as an extra source.

The release workflow targets two CUDA lines on Linux x86_64 and
Windows x86_64, each for Python 3.10–3.13. Pick the line that your NVIDIA
driver supports and use the same line in both URLs.

```bash
# CUDA 13.2 (cu132), Linux or Windows
# Step 1: install PyTorch (Python 3.11–3.13; on Python 3.10 use torch==2.12.1)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# Step 2: install TENEX from the matching CUDA sub-index
# For Python 3.10 use tnx==0.2.1+pt212cu132 with torch==2.12.1
pip install "tnx==0.2.1+pt215cu132" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu132/

# CUDA 12.8 (cu128), Linux or Windows, for drivers older than CUDA 13
# Step 1: install PyTorch (Python 3.10–3.13)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# Step 2: install TENEX from the matching CUDA sub-index
pip install "tnx==0.2.1+pt211cu128" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu128/
```

For CPU use on Linux x86_64, Windows x86_64 or macOS (arm64 and x86_64),
install the [matching CPU build of PyTorch](https://github.com/cxinsys/tenex/blob/main/INSTALL.md#4-cpu-only-no-gpu)
first. Then install TENEX from the CPU wheel index.

```bash
pip install "tnx==0.2.1" --only-binary=tnx --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cpu/
```

Both wheel types include native CPU TE and pseudotime.
CPU wheels declare the PyTorch dependency. CUDA users install the matching
PyTorch build separately. On Linux the wheels link the system OpenMP runtime (`libgomp.so.1`
of GCC), which they do not bundle. See [INSTALL.md](https://github.com/cxinsys/tenex/blob/main/INSTALL.md) for source builds, CPU-only mode, and troubleshooting.

## Currently supported kernels

The counting of the 3-D joint histogram is the bottleneck of TE computation,
so TENEX provides several kernels and `tenex.kernels.select_kernel()` picks one from
`bin_max_alg` (the largest bin count of any gene after dense remapping, before
any limit or coarsening) and the available GPU shared memory.

| Kernel | Selected when | How it optimizes |
|--------|---------------|------------------|
| **GEMM-B2** | `backend="torch"` only (the default native backend counts binary data with Full-SMEM), all genes are binary after remapping (`bin_max_alg = 2`), one bin for each sample (`K = 1`), CUDA available, no TF-gene filter | Recasts the counting for all `n(n-1)` pairs as three matrix multiplications, run on Tensor Cores through cuBLAS, followed by one fused Triton kernel. No histogram specific to one pair is built. |
| **Full-SMEM** | the full 3-D joint histogram fits on chip (`bin_max_alg^3 <= 65,536` and within the shared-memory capacity) | Holds the entire joint-count histogram in shared memory, one gene pair per CUDA block, using on-chip atomics that are roughly 80x faster than global-memory atomics. |
| **Adaptive-SMEM** | `bin_max_alg` is too large for a uniform shared-memory histogram (CUDA available) | Sizes the shared-memory histogram per pair (`b_i * b_i * b_j`) instead of the global maximum, and coarsens bins for the few high-cardinality genes whose histogram would still overflow the on-chip capacity. |
| **CPU-Kernel** | CPU selected, at most 1,024 bins for each gene | Counts histograms in C++, parallelizes independent pairs, and accumulates in a fixed bin order. |
| **Scatter-Add** | requested by name only (`kernel="Scatter-Add"`), on the CPU or a GPU | Retained PyTorch reference implementation. Automatic selection never picks it, and a failed AOT load never retries through it. |

## Performance

The table measures computation of the TE matrix from aligned data. It excludes
pseudotime inference and edge selection. The four-GPU speedup uses single-GPU
FastTENET as its baseline.

Matched comparison on NVIDIA RTX PRO 6000 Blackwell Max-Q GPUs with
FastTENET 0.1.18 (1 GPU baseline) and TENEX 0.2.0 (`TNX-HTE-C`, default
automatic coarsening). TENEX runtimes are medians of five timed runs after one
warm-up run. FastTENET runtimes are medians of three timed runs without warm-up.

| Dataset | Genes | Cells | FastTENET (1 GPU) | TENEX (1 GPU) | Speedup (1 GPU) | TENEX (4 GPUs) |
|---------|------:|------:|------------------:|--------------:|----------------:|---------------:|
| mESC | 3,281 | 459 | 30.90 s | 0.045 s | **688x** | 0.038 s |
| Skin | 1,960 | 7,490 | 114.77 s | 0.028 s | **4,103x** | 0.020 s |
| Zebrafish | 25,258 | 26,022 | 17.50 h | 5.32 s | **11,845x** | 1.39 s |
| CeNGEN | 22,469 | 100,955 | 53.25 h | 4.96 s | **38,639x** | **1.37 s (139,620x)** |

On Tabula Sapiens 2.0 (1,136,218 cells, 3,333-gene panel), `TNX-HTE-C` computes
the all-pairs TE matrix in **3.89 s** on one GPU (**1.76 s** on four GPUs),
and a complete single-GPU workflow from 28 organ files through GPU DPT
pseudotime (28.0 s) and GRN inference finishes in **2.7 minutes**.

### Surrogate test calibration

The optional native time-shift surrogate test (`SurrogateTest`, default
`n_surrogates=None` using up to 1,000 admissible shifts, pooled empirical null
in ten sparsity strata, Benjamini–Hochberg at `alpha=0.01`, without DPI
trimming) had an observed family-wise error rate of 0.000–0.010 across 1,800
simulated global-null datasets. The table shows the observed networks and
the corresponding permuted and shifted controls.

| Dataset | Candidate TF–gene pairs | Observed edges (`q=0.01`) | Permuted control | Shifted control |
|---------|------------------------:|--------------------------:|-----------------:|----------------:|
| mESC | 616,640 | 0 | 0 | 0 |
| Skin | 209,613 | 0 | 0 | 0 |
| Zebrafish | 26,570,364 | 547,292 | 0 | 0 |
| CeNGEN | 10,088,132 | 4,735 | 0 | 0 |

## Reproduce the benchmarks

The public timing harness, exact paper command wrapper, input-file layout, and
JSON record format are documented in [`benchmarks/README.md`](https://github.com/cxinsys/tenex/blob/main/benchmarks/README.md).

## Citation

If you use TENEX in your work, cite the software using the metadata in
[CITATION.cff](https://github.com/cxinsys/tenex/blob/main/CITATION.cff).

## License

TENEX is released under the **TENEX Non-Commercial License** (see
[LICENSE](https://github.com/cxinsys/tenex/blob/main/LICENSE)). For commercial use, contact Daewon Lee (dwlee@cau.ac.kr) for a commercial license.
This license does not apply to the third-party code listed in
[THIRD_PARTY_NOTICES](https://github.com/cxinsys/tenex/blob/main/THIRD_PARTY_NOTICES) (the files under
`tenex/csrc/third_party/` and the portions of other files ported or derived
from that code), which is governed by its own license.

Parts of TENEX contain code ported or derived from permissively licensed
projects. In `tenex.pseudotime` these are NumPy, SciPy, scikit-learn,
Scanpy, umap-learn, Numba, OpenBLAS, LAPACK, ARPACK, Arm Optimized Routines,
Berkeley SoftFloat, Monocle 3, Annoy, fdlibm, the CPython statistics module
and the PCG C library. Outside `tenex.pseudotime` they are SciPy xsf and
Cephes (the normal tail of the FDR rule), scikit-learn, NumPy (the k-means
discretizer and its random draws), PyTorch (the batched draws of
`randint` in POINT and in the surrogate tests), MATE (the discretizers) and
FastTENET (the data loading, the cell alignment and the source indices).
Methods and software whose behavior TENEX reproduces without including their
code, such as Slingshot and statsmodels, are cited in [docs/references.md](https://github.com/cxinsys/tenex/blob/main/docs/references.md). On Linux the pseudotime extension modules link the system OpenMP
runtime (libgomp, GPL-3.0 with the GCC Runtime Library Exception), which the
wheels do not bundle. The spectral start of the Monocle 3 UMAP step compiles
the headers of Eigen and Spectra, which keep their Mozilla Public License 2.0
(a few Eigen files carry Apache-2.0, BSD-3-Clause or other permissive notices).
Their notices and license texts are listed in
[THIRD_PARTY_NOTICES](https://github.com/cxinsys/tenex/blob/main/THIRD_PARTY_NOTICES).
