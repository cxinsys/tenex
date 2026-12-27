# Benchmarks

The matrix timings below measure scoring. The complete atlas workflow also
loads files, selects genes, estimates pseudotime, and selects edges. Compare
runs with matching hardware, input panels, and binning settings.

For CPU, Metal and Core ML timings on the same Mac, see
[Apple Silicon benchmarks and recommendations](apple-benchmarks.md).

## Transfer entropy matrix

The [benchmark harness](https://github.com/cxinsys/tenex/blob/v0.2.1dev/benchmarks/README.md)
gives the commands, dataset layout, and timing records. See the
[data notes](https://github.com/cxinsys/tenex/blob/v0.2.1dev/data/README.md)
for input files and attribution.

Matched comparison on NVIDIA RTX PRO 6000 Blackwell Max-Q GPUs with
FastTENET 0.1.18 (1 GPU baseline) and TENEX 0.2.0 (`TNX-HTE-C`, default
automatic coarsening). TENEX runtimes are medians of five timed runs after one
warm-up run. FastTENET used one warm-up and five timed runs for mESC and
skin, and three timed runs without warm-up for zebrafish and CeNGEN.
Each CeNGEN baseline run used a separate GPU. Speedups use unrounded
medians.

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

With coarsening disabled, histogram scores agree with FastTENET within
float32 rounding on the four datasets. With automatic coarsening, all
1,000 highest-ranked pairs agree on each dataset. The correlation of TE
scores is at least 0.9967 and the Jaccard index of DPI-trimmed edges is at
least 0.922. See [bin coarsening](kernels.md#bin-coarsening) before comparing
results across devices.

## Surrogate test calibration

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
