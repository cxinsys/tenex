# Select network edges { #link-inference }

Start with a [score matrix](compute.md). A selection rule keeps a subset
of directed pairs. You can then trim indirect edges and export a network.
A pair selected from pseudotime data needs independent evidence before
you can interpret it as causal regulation.

| Goal | Rule | Interpretation |
| --- | --- | --- |
| Inspect a fixed number of candidates | `FDR(top_k=10, dpi_trim=False)` | Ten highest scores when enough pairs are available |
| Use the TENET cutoff | [`FDR()`](#default-z-score-threshold-fdr) | Nominal threshold on standardized scores |
| Use analytic probabilities | [`FDR(use_p_values=True)`](#analytic-p-values) | Requires p-values from a compatible estimator |
| Compare to shifted data | [`SurrogateTest`](#surrogate-based-statistical-test-surrogatetest) | Tests against a specified time-shift null |
| Rank drivers or condition on other candidates | [TRACE](#key-driver-analysis-trace) or [POINT](#stepwise-conditional-te-point) | Method-specific driver or parent selection |

## Start with a ranked list

This example creates `scores` for the following sections. The strongest
edge should point from A to B. Later CUDA examples require the matching
wheel and a GPU.

```python
import numpy as np
import tenex as tnx

data = np.random.default_rng(42).normal(size=(3, 500)).astype("float32")
data[1, 1:] = data[0, :-1]
scores = tnx.HistogramTE()(data, variable_names=["A", "B", "C"], device="cpu")
ranked = tnx.FDR(top_k=1, dpi_trim=False)(scores, device="cpu")
print(ranked.grn.to_edge_list())
```

Use [results and exports](results.md) to write the network to disk.
A positive `top_k` bypasses the nominal cutoff.

## Default z-score threshold (`FDR`)

The default workflow standardizes the TE values across all candidate pairs,
converts the resulting `z`-scores to one-sided nominal `p`-values under a
Gaussian null, and applies the Benjamini-Hochberg procedure at `alpha=0.01`.
Because the pairwise TE values are dependent and their empirical distribution
is not Gaussian, these numbers are not calibrated null p-values and the
procedure does **not** guarantee FDR control. The monotone transform makes this
workflow a data-driven global TE cutoff.

```python
fdr = tnx.FDR(alpha=0.01, dpi_trim=True)
res = fdr(scores)

res.grn             # final GRN after DPI trimming (device-native)
res.pre_trim_grn    # GRN prior to DPI trimming
```

### Analytic p-values

Use `FDR(use_p_values=True)` with `GaussianTE` that includes `"p_values"` in
`outputs`, or with `MultivariateGaussianTE(p_values=True)`. The selector
tests the requested source rows and excludes self-pairs. It uses
`source_indices` to identify each multivariate source, even when every gene
is a source and the rows are reordered.

On the development branch, [disk-backed selection](pipeline.md#disk-backed-gaussian-scores-and-fdr)
supports both selection rules and optional DPI trimming.

With in-memory storage, the selector copies only the requested rows of scores and p-values to host
memory, a block of rows per transfer. Its host plan holds these rows, the
tested p-values, one block of rows and the selected edges at their largest
number, with their DPI trim when `dpi_trim=True` (the default). With
`top_k=0` that number is every tested pair. With `top_k > 0` it is `top_k`.
The selection never holds more than this plan. Selected pairs whose TE is 0
or negative (for example the pairs of a constant gene that `top_k` reaches)
go through the same trim, which holds arrays of the selected edges and no
n x n matrix. Before its first check the selector runs a small selection of
its own, so that the modules and extensions that a first selection keeps are
already in place when the check reads the available memory. A pipeline checks
the plan before its estimator works, after the runtime of a Gaussian estimator
is initialized (see [initialization costs](gaussian-performance.md#initialization-costs)). This check counts the host outputs
that the estimator keeps while the selection runs, on the CPU and on a GPU whose
outputs go to the host. The selector checks the plan again before it copies a
row. If the host cannot hold the plan with a block of one row, either check
raises `ValueError`, so a call refuses before its scores rather than after
them. The check of the selector plans for the edges that the p-values can
select: with `top_k=0` the tested pairs whose p-value is at most `alpha`,
counted in one pass over the rows where they lie, at most every tested pair. On
a GPU the check of the pipeline also counts the kernels that cuBLAS can load for
the shapes of the products of the estimator, from the measured bound of its GEMM
path and level, and the bound of a runtime that a failed small input left
uninitialized (see [memory planning](gaussian-performance.md#host-memory-planning)). The
pipeline also raises `ValueError` before
its estimator for an estimator without p-values or a score transform before
FDR. The check reads the available memory on Linux (`MemAvailable`, or the
room under a cgroup memory limit). Under a limit the room leaves one charge
batch of 64 pages for each CPU on which the process can run (the smallest of the
configured and online CPUs, the CPUs of its affinity mask and those of the
cpuset of its cgroup; 16 MiB on 64 CPUs), and the check of the pipeline counts
the batches that the CPUs can take before the check of the selector. The kernel
charges pages to a cgroup in such batches on each CPU, and it gives the unused
part back only after an allocation at the limit has failed. Without a limit no
batch is counted. Where the available host memory is unknown
(Windows and macOS), the selector skips the check and copies all rows as one
block.

- With `top_k=0`, apply Benjamini-Hochberg to the tested p-values at `alpha`.
- With `top_k > 0`, keep the smallest p-values without a multiple-testing
  correction. Higher TE breaks ties. The selected edges retain their TE weights.
- Every tested p-value must be finite and in `[0, 1]`. Missing p-values and
  transformed scores raise `ValueError`. Select before applying a score
  transform. `NetworkDeconvolution` can reweight edges after selection.

The example expects counts in `(cells, time, genes)` order, a list of gene
names and a subset of those names as candidate sources. See the
[assumptions of the multivariate test](multivariate.md#multivariate-gaussian-transfer-entropy).

```python
pipe = (
    tnx.MultivariateGaussianTE(tau=3, half_life=33.8, n_components=18, p_values=True)
    | tnx.FDR(alpha=0.01, dpi_trim=False, use_p_values=True)
)
mv_result = pipe(counts, sources=tf_names, variable_names=gene_names, device="cuda:0")
```

### Indirect-edge trimming (DPI)

A regulatory chain such as `i -> k -> j` can make gene `i` appear to act
directly on gene `j` even when it does not. With `dpi_trim=True`, TENEX removes
these indirect artifacts by a transitive reduction based on the Data Processing
Inequality (DPI). A direct edge `i -> j` is pruned when a stronger mediating
path `i -> k -> j` exists.

The rule keeps `i -> j` with TE `v` when
`v >= max(0, max_k min(TE(i -> k), TE(k -> j))) + dpi_trim_threshold` in float32.
`dpi_trim_threshold` defaults to `0.0`. A positive value requires the direct
edge to exceed the strongest two-hop bottleneck by that margin in bits. It
must be a finite number (`FDR` and `SurrogateTest` raise `ValueError`
otherwise). TENEX evaluates it in native code on the GPU and on the CPU as an
existence test over the mediators. On the CPU the test also takes edges whose
TE is 0, negative, infinite or NaN, without an n x n matrix. An edge whose TE
is NaN is removed. A variable whose edges hold a NaN, or both `+inf` and
`-inf`, is no mediator.

## Inspecting and exporting the network

A `GRN` holds the retained directed edges as device-native tensors (`.pairs`,
`.edge_scores`). Use the `res` object from the default FDR example to
inspect its tensors or write an edge list. The small example can yield
zero edges at `alpha=0.01`.

```python
print(f"{len(res.pre_trim_grn)} edges (after trimming: {len(res.grn)})")

# Tensors on the compute device
arrays = res.grn.to_torch()     # {"pairs": ..., "edge_scores": ...}

# Explicit host exports:
edges = res.grn.to_edge_list()      # [(source, target, score), ...]
for source, target, score in edges[:10]:
    print(f"{source} -> {target}  {score:.4f}")

import numpy as np
np.savetxt("grn.sif", res.grn.to_sif(), fmt="%s", delimiter="\t")
```

## Surrogate-based statistical test (`SurrogateTest`)

As an alternative to the default global z-score threshold, `SurrogateTest` asks
a pair-specific question. For each candidate edge it compares the observed TE
against an empirical null obtained after the temporal relationship between the
two genes has been deliberately broken by shifting or shuffling each gene along
the time axis.

The default uses an automatic shift rule (`shuffle="auto"`, which selects
mirrored shifts on long series $l \ge 250 b_{\max}$ and circular shifts on
shorter series for `HistogramTE`, and mirrored shifts for `GaussianTE`) with
`n_surrogates=None` (up to `min(R, 1000)` unique shifts on single-series
histogram TE, `1000` on segmented histogram TE, and `100` on Gaussian TE) and
`p_method="auto"` (`"pooled"` for `HistogramTE`, `"scaled_chi2"` for
`GaussianTE`). A given `n_surrogates` is at least 3, and under the pooled null
at least `min_distinct` (default 10), since a pair whose surrogates take fewer
distinct values gets `p = 1`; a smaller value raises `ValueError` on every
device. A shift of one series uses `min(n_surrogates, R)` surrogates, `R` the
source offsets of the series, so under the pooled null a series too short for
`max(3, min_distinct)` offsets raises `ValueError` before the test; use a longer
series, a lower `min_distinct`, or `p_method="mc"`.

- **Mirrored shift** (`shuffle="mirror"`). Each gene is read as a window of its
  mirrored series `[x, reversed(x)]` at its own random offset. The gene keeps
  its whole temporal structure, and the window has no jump.
- **Circular shift** (`shuffle="circular"`). Each gene is rotated by its own
  offset, which joins the end of the series to its start.
- **Block shuffle** (`shuffle="block"`) and **random permutation**
  (`shuffle="random"`). These break temporal structure within or across blocks,
  so they are anti-conservative when expression changes slowly along pseudotime.

The p-value of a pair is computed in one of three ways:

- **Pooled empirical null** (`p_method="pooled"`, histogram default). The
  observed TE of each pair is standardized by the mean and standard deviation
  of its own surrogates, and every surrogate value by those of the other
  surrogates of the same pair. Pairs are grouped into `n_strata=10` strata by
  the sparser of the two genes.
- **Scaled F / chi-square tail** (`p_method="scaled_chi2"`, Gaussian default;
  also supported on histogram TE). Upper tail of $F_{d, d N_s}$ calibrated to
  the surrogate mean scale (with Satterthwaite effective degrees of freedom for
  multi-lag designs and automatic Monte Carlo fallback on heavy-tail pairs).
- **Monte Carlo** (`p_method="mc"`). Rank p-value `(1 + #{surr >= obs}) / (1 + N)`.

```python
# Eager on a histogram ScoreMatrix (reuses GPU-resident bins):
surr = tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
res = surr(scores)
res.effective_te    # (n, n) bias-corrected TE tensor on device
res.p_values        # (n, n) p-value tensor on device
res.grn             # significant edges (BH-FDR, positive effective TE)

# Or end-to-end in a single native C++/CUDA Pipeline call:
res = (tnx.HistogramTE(tau=1) | tnx.SurrogateTest(n_surrogates=100, alpha=0.01))(
    data, device="cuda", keep_statistics=True,
)
```

For Gaussian TE, the surrogate test shifts the continuous source (and target
when unconditioned) series and recomputes Gaussian TE, so compose it with
`GaussianTE` in a `Pipeline`:

```python
g_res = (
    tnx.GaussianTE(tau=1, conditions="log_total_counts")
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
)(adata, device="cuda", keep_statistics=True)
```

Calling `SurrogateTest()(gaussian_scores)` directly raises a `ValueError`
pointing to `Pipeline([GaussianTE(...), SurrogateTest(...)])`.

On the CPU, the pooled histogram test with mirror shifts runs in native C++ in
memory-bounded tiles. `res.path` records `"native"` vs `"established"`, and
`res.path_reason` records why the established path ran when applicable.

## Score transforms: CLR and Network Deconvolution (`tenex.transforms`)

`CLR` and `NetworkDeconvolution` are composable transforms that operate on a
`ScoreMatrix` (or 2-D tensor) before edge selection:

```python
nd = tnx.NetworkDeconvolution(scale=0.99)
clr = tnx.CLR(statistics="fixed")
fdr = tnx.FDR(alpha=0.01, dpi_trim=False)

# Eager on GPU (zero host copies):
clr_res = fdr(clr(scores))
nd_res  = fdr(nd(scores))
nd_clr  = fdr(clr(nd(scores)))

# Or as a composable Pipeline:
pipe = tnx.HistogramTE(tau=1) | nd | clr | fdr
res = pipe(data, device="cuda")
```

Network Deconvolution follows [Feizi et al. (2013)](https://doi.org/10.1038/nbt.2635).
The directed TENEX implementation rescales the score matrix to spectral norm
`scale` (default `0.99`; smaller values weaken the indirect-path correction)
and solves `(I + G) X = G`.

- `spectral_norm="auto"` (default) consistently uses $O(n^2)$ Golub-Kahan-Lanczos
  bidiagonalization across every path (both eager calls and `Pipeline`, on GPU
  and CPU), scaling to 25,000+ genes in ~1–2 s.
- `spectral_norm="svd"` requests a full cuSOLVER/LAPACK SVD ($O(n^3)$).
- `solve="auto"` / `"library"` uses cuSOLVER/LAPACK; `solve="fixed"` uses
  fixed-order CUDA LU kernels for bit-identical outputs across GPU models.

### Deconvolving the weights of selected edges

Place `NetworkDeconvolution` **after** any selector (or call `nd(result)` /
`nd(grn)` directly) to reweight only the selected directed edges on the GPU
with zero host copy:

```python
nd = tnx.NetworkDeconvolution(scale=0.5)
res = (tnx.POINT(density="gaussian") | nd)(data, device="cuda")

res.raw_grn    # selected edges with their original conditional TE scores
res.grn        # the same directed edges with dimensionless ND weights
```

ND scores are dimensionless; a selected edge can receive weight zero and still
remain in the graph. The original test statistics and `raw_grn` are preserved
on the same result. For scoring a fixed multivariate candidate set, see
[Multivariate Gaussian TE](multivariate.md#multivariate-gaussian-transfer-entropy).

## Restricting to transcription factors

By default TENEX computes TE for every ordered variable pair. To restrict
computation to a set of candidate regulators (transcription factors), pass
`sources` to `ExpressionData` / `load_scrna` (automatically propagated to every
estimator and pipeline) or directly when invoking an estimator/pipeline:

```python
tfs = ["Gata4", "Gata6", "Foxa2"]          # transcription factors among the genes of the mESC data (data/mesc)

data = tnx.io.load_scrna(
    expression="expression_data.csv",
    pseudotime="pseudotime.txt",
    branch="branch.txt",
    sources=tfs,
)
scores = tnx.HistogramTE(tau=1)(data, device="cuda")
```

The GEMM-B2 kernel computes the full `n x n` matrix and is therefore not used
when a source filter is active.

## Key-driver analysis (`TRACE`)

`TRACE` ranks genes as global regulators or targets using marginal transfer
entropy, summarizing each gene by its total outgoing (`out_te`) and incoming
(`in_te`) information flow. It descends from TENET and uses the OutTE/InTE
formulation of Julian Lee (2025).

```python
# TRACE reads the TE of every pair: compute it without a source list
full = tnx.HistogramTE(tau=1)(data.values, variable_names=data.variable_names, device="cuda")
tr = tnx.TRACE(n_surrogates=100, significance=2.0)(full)
tr.top_drivers(10)     # [(gene, OutTE), ...]  strongest regulators
tr.top_receivers(10)   # [(gene, InTE), ...]   most-regulated genes
tr.out_te               # (n,) device-native tensor
tr.in_te                # (n,) device-native tensor
```

`TRACE` consumes the discretized bins carried by a histogram `ScoreMatrix`, so
run it on a K=1 binning result (such as `FSBW-L`). A `ScoreMatrix` computed with
a subset of the genes as sources raises `ValueError`, as on the engine route. On CPU it runs in one native
C++ call using correctly rounded `log2`.

## Stepwise conditional TE (`POINT`)

`POINT` implements the network selection stage of
[Lee (2025)](https://doi.org/10.1103/PhysRevE.111.024308), following the
stepwise conditional TE framework of
[Novelli et al. (2019)](https://doi.org/10.1162/netn_a_00092). Both histogram
and Gaussian densities operate directly on expression data on Apple Silicon CPUs or CUDA GPUs.
Omit `device` to select automatically.

On Apple Silicon, an all-source binary histogram with a single series,
no extra conditions, 256–46,340 variables and at least 128 lag pairs can
use Metal for the first forward search. The input must fit the native
32-bit indexing limit. With 2,048 or more variables, at least 256 lag pairs,
multiple host threads and an available Neural Engine on macOS 15+, Core ML
can process a separate set of targets concurrently. The model allows CPU
and Neural Engine execution. Core ML decides the physical placement.

Both paths return integer counts. The CPU scores them, resolves ties in
source order, and performs conditional searches and surrogate tests.
Only the first scan is accelerated, so the overall gain depends on how
many sources pass the tests. `result.plan.get("first_scan")` shows
the target counts submitted to Metal and Core ML. A missing entry means
the scan ran on the host for Apple Silicon. Use `device="cpu"` for a CPU
comparison. Use `binarization="detection"` only if zero versus nonzero
expression is the desired scientific model. Automatic routing never
changes the user's binning.

```python
# Histogram POINT
res = tnx.POINT(density="histogram", alpha=0.05, n_surrogates=100)(data)
res.grn                 # directed edges weighted by selection CMI (bits)
res.selected_sources    # {target_idx: [source_indices in selection order]}
res.target_p_values     # {target_idx: final joint-test p-value}

# Gaussian POINT (or composed with GaussianTE / NetworkDeconvolution in a Pipeline)
g_res = tnx.POINT(density="gaussian", alpha=0.05, n_surrogates=100)(data)
```

For every target `y`, sources are added greedily by conditional mutual
information `I(x; y(t+tau) | y(t), c, S)` while a surrogate test is significant
(`test="paper"` or `"maxstat"`), pruned by backward elimination (`pruning=True`),
and retained if a final joint test passes (`final_test=True`, with optional
BH-FDR across targets via `fdr`). Permutations use one of three streams:
`rng="bijection"` (default, O(n) Fisher-Yates / keyed generalized Feistel with
cross-GPU bit identity), `rng="device"`, or `rng="shared"`.

With `density="gaussian"`, POINT estimates conditional mutual information from
float64 linear projections and also supports `segments`, `segment_ids`,
`segment_standardize`, and `surrogate="segment"`. With `density="histogram"`,
`segments` and `segment_ids` split the input into series. With
`tnx.infer_network(data, selector="point")` and the estimator given by name, POINT
runs by itself with its own `tau` (`estimator="gaussian"` selects the Gaussian
density). `alpha` is a number
in the open interval (0, 1) for both densities. For scoring a fixed candidate
set jointly, see [Multivariate Gaussian TE](multivariate.md#multivariate-gaussian-transfer-entropy).
