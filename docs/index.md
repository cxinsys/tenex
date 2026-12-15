# TENEX

**TENEX** (TENET eXtremely optimized) computes pairwise and multivariate
transfer entropy (TE) on the GPU to infer gene regulatory networks (GRNs) from
single-cell RNA-seq and time-series data. It is a high-performance GPU
implementation of TENET-style TE. The default histogram estimator can merge
bins to fit GPU shared memory. This approximation can affect scores and
edges. Use `HistogramTE(coarsening=False)` to retain the original bins.

## Why TENEX

Transfer entropy quantifies directed statistical dependence between genes along
pseudotime or time series. Adjacent observations along pseudotime can come
from different cells. A directed edge alone does not establish causality.
Estimating histogram TE for every ordered gene pair requires
counting a 3-D joint histogram over discretized expression values, and this
counting is the bottleneck. TENEX accelerates it by

- compacting occupied bins to consecutive integers (dense bin remapping) and
  counting histograms directly in on-chip shared memory without sorting, and
- selecting, per dataset and device, the fastest of several CUDA kernels.

## Performance

The table covers TE matrix computation from aligned data, excluding
pseudotime and edge selection. We compared both implementations on NVIDIA RTX PRO 6000 Blackwell Max-Q GPUs using
FastTENET 0.1.18 (1 GPU baseline) and TENEX 0.2.0 (`TNX-HTE-C`, default
automatic coarsening). TENEX runtimes are medians of five timed runs after one
warm-up run. FastTENET runtimes are medians of three timed runs without warm-up.

| Dataset | Genes | Cells | FastTENET (1 GPU) | TENEX (1 GPU) | Speedup (1 GPU) | TENEX (4 GPUs) |
|---------|------:|------:|------------------:|--------------:|----------------:|---------------:|
| mESC | 3,281 | 459 | 30.90 s | 0.045 s | **688x** | 0.038 s |
| Skin | 1,960 | 7,490 | 114.77 s | 0.028 s | **4,103x** | 0.020 s |
| Zebrafish | 25,258 | 26,022 | 17.50 h | 5.32 s | **11,845x** | 1.39 s |
| CeNGEN | 22,469 | 100,955 | 53.25 h | 4.96 s | **38,639x** | **1.37 s (139,620x)** |

Across all datasets, uncoarsened `TNX-HTE-NC` reproduces FastTENET within
float32 rounding, and default coarsened `TNX-HTE-C` shares all top 1,000 TE
pairs on every dataset (TE Pearson `r >= 0.9967`, DPI-trimmed edge Jaccard
`>= 0.922`). On Tabula Sapiens 2.0 (1.14 million cells, 3,333-gene panel), a
full single-GPU workflow including GPU DPT pseudotime finishes in **2.7 min**.

## Features

- **Composable, PyTorch-style API**: `HistogramTE`, `GaussianTE`,
  `MultivariateGaussianTE`, `MultivariateHistogramTE`, `NetworkDeconvolution`,
  `CLR`, `FDR`, `SurrogateTest`, `TRACE`, `POINT`, and `Pipeline` (`|`).
- **Device-native results**: `ScoreMatrix`, `GRN`, `NetworkResult`,
  and `PseudotimeResult` expose PyTorch tensors. Compatible pipelines fuse
  into a single C++/CUDA call. Analytic p-value selection uses host memory.
- **Adaptive kernel selection & multi-GPU support**: automatic selection of the
  best CUDA kernel and explicit multi-GPU execution (`device=[0, 1]` or
  `device="cuda:all"`).
- **Native GPU/CPU pseudotime**: DPT, PAGA, Slingshot, and Monocle 3 graph
  learning and ordering connected directly to `trajectory_grn`.

## Where to next

- [Installation](installation.md)
- [Quick Start](quickstart.md)
- [Computing Transfer Entropy](compute.md)
- [Inferring Gene Networks](inference.md)
- [Running a Pipeline](pipeline.md)
- [Kernels and Performance](kernels.md)
- [Pseudotime](pseudotime.md)
- [AI Agents](agents.md)
- [API Reference](api.md)

## License

TENEX is released under the **TENEX Non-Commercial License**. Use is permitted
for non-commercial purposes only, and the license must be reproduced in copies
and derivative works. For commercial licensing, contact Daewon Lee
(dwlee@cau.ac.kr). This license does not apply to the third-party code
listed in `THIRD_PARTY_NOTICES` (the files under `tenex/csrc/third_party/`
and the portions of other files ported or derived from that code), which is
governed by its own license. The methods and software that TENEX reproduces
without including their code are cited in [References](references.md).
