# Gaussian surrogate tests

Use this test when a time shift provides a meaningful null model. The
example assumes an ordered `adata` object with total counts, a CUDA GPU,
and `import tenex as tnx`. For the histogram estimator see
[histogram surrogates](inference.md#surrogate-based-statistical-test-surrogatetest).

## Apple Silicon

With the native Apple wheel, use the same pipeline on a variables-by-time
matrix. Automatic selection uses CPU. Pass `device="metal"` or a supported
[Gaussian device group](compute.md) to accelerate observed and shuffled
products. Start with a small run to check memory use and throughput.

```python
test = tnx.GaussianTE() | tnx.SurrogateTest(n_surrogates=101, p_method="mc")
net = test(data, device=["cpu", "metal"], keep_statistics=True)
```

The CPU generates segment-specific shifts and evaluates the null distribution.
Statistics are CPU tensors. The host stores all draws, requiring 4 bytes per
surrogate per source per target, plus working memory. Sparse inputs are
materialized as dense arrays. With conditions, source-only shifting is the
default. Explicit `shift_targets=True` repeats scoring for each target to
keep its conditioning series aligned, which can be expensive.

## Choose the test

The p-value of `GaussianTE` is the chi-square test of the partial correlation
with one sample for each time step. It assumes independent samples. Cells
ordered along a pseudotime and time series are autocorrelated, so their samples
carry less information than as many independent ones, and these p-values can be
too small. Composing `GaussianTE | SurrogateTest` measures the empirical null
distribution on the data instead:

```python
pipe = (
    tnx.GaussianTE(tau=1, history=1, conditions="log_total_counts")
    | tnx.SurrogateTest(n_surrogates=100, alpha=0.01)
)
net = pipe(adata, device="cuda", keep_scores=True, keep_statistics=True)
net.grn            # device-native GRN: BH-adjusted p < alpha and positive effective TE
net.p_values       # (n, n) CUDA float32 p-values, 1 outside tested pairs
net.effective_te   # observed TE minus mean surrogate TE (CUDA tensor)
net.scores         # ScoreMatrix of GaussianTE (TE matrix only, .p_values and .partial_correlation are None)
```

Every option of `GaussianTE` applies (`tau`, `history`, `history_step`,
`source_lags`, `conditions`, `segments`, `segment_ids`, `segment_standardize`,
`gemm_path`, `gemm_precision`, `sparse`, `target_tile`). `SurrogateTest`
contributes `alpha`, `n_surrogates`, `seed`, `shuffle`, `p_method`, `n_strata`,
`min_distinct`, and `shift_targets`; `net.plan` records what ran.

- **Surrogates.** A surrogate replaces the series of a variable, within each
  segment, by a window of the segment length taken from the mirrored segment
  `[x, reversed(x)]` at a random offset in `[ceil(0.1 L), floor(1.9 L)]`
  (`shuffle="mirror"`, default), or by a circular shift with an offset
  in `[ceil(0.1 L), floor(0.9 L)]` (`"circular"`), and standardizes it again
  within the segment. The TE of a surrogate is the TE of `GaussianTE` on the
  replaced series: the same samples, centering, own lags, conditions and
  source lags, so a lag pair never crosses a segment boundary.
- **Which variables are shifted** (`shift_targets`). Without conditions
  (`shift_targets=None`, default), every variable is shifted with its own
  offset, the source and the target with its own lags, as in the histogram
  surrogate test. With conditions only the source is shifted, because the
  conditions (for example the log total counts) describe each sample of the
  target, so the target, its own lags and the conditions stay aligned.
  `shift_targets=False` shifts only the source in every case.
  `shift_targets=True` with conditions shifts the target and its conditions
  as one block: each condition is read at the offset of the target and
  standardized again within the segment, so the target, its own lags and the
  conditions stay aligned while the source moves. Why the default shifts the
  targets without conditions, and why it keeps the source-only shift with
  them, is explained below.
- **Random offsets.** The offset of variable `v` in segment `g` of surrogate
  `s` is the first output of Philox4x32-10 with key `seed + s` at subsequence
  `g * n_vars + v`, reduced to the range of the segment. With one segment
  these are the offsets of the histogram surrogate test for the same seed
  (`torch.randint` after `manual_seed(seed + s)`).
- **p-values** (`p_method`). With `R^2 = 1 - 2^(-2 TE)`, the squared partial
  correlation (the squared multiple partial correlation of a block of `d`
  source lags):
  - `"scaled_chi2"` (default): the upper tail of the chi-square distribution
    with `d` degrees of freedom at `d R^2 / mean(R^2 of the surrogates)`, which
    is the analytic test with the sample count replaced by the effective
    sample count `d / mean(R^2)` of the null. Its p-values have no floor. With
    several source lags `d` is estimated from the surrogates as
    `2 mean(R^2)^2 / variance(R^2)` (Satterthwaite), within `[1, lags]`: the lags
    of a smooth source are almost collinear, so the block has fewer than
    `lags` degrees of freedom.
  - `"pooled"`: the pooled empirical null of the histogram surrogate test. The
    observed TE is standardized by the mean and sample standard deviation of
    its own surrogates, every surrogate value by those of the other surrogates
    of its pair, and `p = (1 + #pool >= z) / (1 + #pool)`. `n_strata=1`
    (default) pools all tested pairs, and `n_strata` above 1 pools within that
    many quantile strata of the fraction of samples outside the most frequent
    value of the sparser variable of a pair. Pairs whose surrogates take fewer than
    `min_distinct` values or have no spread get `p = 1`.
  - `"parametric"`: the upper Gaussian tail of the z-score of the observed TE.
  - `"mc"`: `(1 + #surrogates >= observed) / (1 + n_surrogates)`.
- **Edges.** Benjamini-Hochberg runs over the tested pairs (the sources times
  the other variables); an edge has a BH-adjusted p-value below `alpha` and a
  positive effective TE, and the GRN holds its effective TE.

## Calibration with simulated data

The defaults come from the calibration below: synthetic data of 30 variables
with 100 surrogates, 8 datasets for each condition, run through
`GaussianTE | SurrogateTest` (`gemm_path="int8"`). AR(1) series with coefficients 0.5, 0.9,
0.98 or mixed (0 to 0.98); smooth trajectories, Gaussian-filtered noise with a
correlation length of 2%, 10% or 30% of the series plus noise; counts, Poisson
draws of smooth latent levels (correlation length 5% or 20%) with mean levels
from 0.05 to 20, as log1p values; the same counts with a shared smooth size
factor and the log total counts as the condition; 20 segments of AR(1) series.
Each cell holds the share of independent pairs with p below 0.01, then below
0.05, then the share of datasets with at least one BH discovery at FDR 0.05
(every discovery is false). "z-score" is the threshold of
`GaussianTE | FDR`, which ranks the pairs against each other. The last
two columns are `"scaled_chi2"` with every variable shifted (the default
without conditions) and with the source only (the default with conditions).

| Null data (T samples) | analytic | z-score | `"parametric"` | `"mc"` | `"pooled"` | `"scaled_chi2"`, every variable | `"scaled_chi2"`, source only |
|-----------------------|----------|---------|------------|----|--------|-----------------------------|--------------------------|
| AR(1) 0.5, T 2,000 | 0.011/0.055/0.12 | 0.041/0.068/1.00 | 0.049/0.076/1.00 | 0.011/0.053/0.00 | 0.012/0.054/0.00 | 0.014/0.057/0.12 | 0.013/0.057/0.00 |
| AR(1) 0.98, T 500 | 0.023/0.088/0.00 | 0.043/0.073/1.00 | 0.052/0.089/1.00 | 0.007/0.050/0.00 | 0.007/0.050/0.00 | 0.006/0.050/0.00 | 0.012/0.056/0.12 |
| 20 segments, AR(1) 0.9, T 2,000 | 0.016/0.065/0.25 | 0.039/0.070/1.00 | 0.041/0.070/1.00 | 0.009/0.049/0.00 | 0.009/0.051/0.00 | 0.009/0.053/0.00 | 0.010/0.049/0.25 |
| smooth 2%, T 2,000 | 0.208/0.326/1.00 | 0.036/0.064/1.00 | 0.054/0.085/1.00 | 0.005/0.038/0.00 | 0.005/0.038/0.00 | 0.008/0.043/0.00 | 0.016/0.059/0.12 |
| smooth 10%, T 2,000 | 0.629/0.703/1.00 | 0.042/0.073/1.00 | 0.089/0.133/1.00 | 0.003/0.036/0.00 | 0.002/0.037/0.00 | 0.004/0.042/0.00 | 0.032/0.093/0.50 |
| smooth 30%, T 2,000 | 0.822/0.869/1.00 | 0.037/0.097/0.00 | 0.090/0.167/1.00 | 0.008/0.064/0.00 | 0.005/0.059/0.00 | 0.002/0.047/0.00 | 0.015/0.074/0.00 |
| counts 5%, T 2,000 | 0.441/0.554/1.00 | 0.038/0.061/1.00 | 0.070/0.115/1.00 | 0.008/0.051/0.00 | 0.007/0.052/0.00 | 0.007/0.052/0.00 | 0.017/0.071/0.25 |
| counts 20%, T 2,000 | 0.674/0.753/1.00 | 0.043/0.072/1.00 | 0.067/0.135/1.00 | 0.012/0.085/0.00 | 0.011/0.084/0.25 | 0.006/0.081/0.12 | 0.006/0.053/0.12 |
| counts 5% with size factor, condition, T 2,000 | 0.450/0.553/1.00 | 0.037/0.060/1.00 | 0.072/0.117/1.00 | 0.033/0.079/0.00 | 0.030/0.077/0.62 | (not with conditions) | 0.023/0.073/0.38 |
| smooth 10%, source lags (0, 1), T 2,000 | 0.613/0.701/1.00 | 0.042/0.070/1.00 | 0.089/0.128/1.00 | 0.003/0.038/0.00 | 0.002/0.037/0.00 | 0.006/0.047/0.00 | 0.044/0.102/0.88 |
| smooth 10%, source lags (0, 2, 4), T 2,000 | 0.585/0.666/1.00 | 0.040/0.069/1.00 | | 0.003/0.035/0.00 | 0.001/0.035/0.00 | 0.006/0.045/0.00 | 0.046/0.103/0.88 |

The `"mc"` and `"pooled"` columns shift every variable, as the default does without
conditions (only the source on the row with a condition), and the parametric
column only the source. Over the 22 null conditions without conditions and with one source
lag (T 500 and 2,000, history 1 and 3), the share of independent pairs below
0.01 was 0.002 to 0.014 with the default (every variable shifted,
`"scaled_chi2"`), against 0.006 to 0.032 when only the source was shifted, and
0.010 to 0.822 with the analytic p-values. With two or three source lags the
default gave 0.003 to 0.010. On 10 coupled pairs among 30 variables
(`x_j(t + 1) += c x_i(t)`) the default kept the power of the source-only shift
on AR(1) series: at the weakest couplings, 24 to 30 datasets each, the BH power
at FDR 0.05 was 0.55, 0.09 and 0.44 for both conventions within 0.02, and the
power at 0.01 within 0.02. On smooth trajectories (c = 0.2) the BH power was
0.32 to 0.35 with no false discovery, against 0.32 to 0.37 with a false
discovery proportion up to 0.15 for the source-only shift. `"mc"` cannot reach
the p-values that BH needs (its floor is `1 / (n_surrogates + 1)`), and
`"parametric"` reported false discoveries in every null dataset.

### Shifting targets

Why the default shifts the targets. With only the source shifted, the null
scale `mean(R^2)` comes from shifts of one realization of the source against
one realization of the target, and every shift shares their spectra. On smooth
series few frequencies carry the cross-correlation, so the scale has only about
8 to 12 independent values (the R^2 of two shifts stays correlated over 150 to
220 samples of offset at T 2,000, against 4 samples for AR(1) series), and the
ratio of R^2 to the scale is F-like rather than chi-square. Measured on smooth
trajectories with a correlation length of 10% of the series (20 variables, 8
datasets): the scale of 100 surrogates, of 1,000 surrogates and of every
offset put 2.9%, 3.0% and 2.9% of independent pairs below 0.01, so more
surrogates do not help; a minimum offset of 0.25 L gave 3.0%, and the
standardization of the shifted series changed no value. The scale of 400 fresh
independent draws of the source against the same target gave 0.95%, and the
rank of R^2 among those draws 0.86%. The surrogate scale differed from that
true scale by a factor with a median of 0.83 and a log standard deviation of
0.50 (AR(1) 0.9: 0.99 and 0.19). Shifting the target too gives every surrogate
its own window of the target, which removes the excess. An F test with the
degrees of freedom of the spectra (Satterthwaite) over-corrected: 0.03% to 0.56%
below 0.01 on smooth trajectories, with a BH power of 0.00 to 0.02 instead of
0.32 to 0.37. With conditions the default still shifts only the source; there
the rate stayed at 0.016 to 0.023 on the counts with a shared size factor.

The block shift with conditions (`shift_targets=True`) was measured on the
float64 reference of the test (30 variables, 8 datasets for each condition,
`"scaled_chi2"`, T 500 and 2,000). It brought the moderately smooth cases to
the level. The counts with a size factor and the log total counts as the
condition (correlation length 5%) went from 1.6% and 2.3% of independent pairs
below 0.01 with the source only to 1.2% and 1.5%. Smooth trajectories with the
exact shared factor as the condition (5% and 10%) went from 1.9% to 2.5% to
0.7% to 0.9%, and smooth trajectories with an independent smooth condition
(10%) from 1.7% and 2.1% to 0.7% and 0.9%. On the smoothest series it exceeded
the level instead: 3.7% and 2.8% on the counts with the size factor at 20%,
3.3% on smooth trajectories with the shared factor at 30% (T 500), and 1.6%
and 2.9% on counts at 20% with an independent condition, where the source
only stayed between 0.6% and 1.5%. In each mirrored window the target and its
conditions turn at the same sample, a shared event that the conditioning set
absorbs. A circular block shift (a jump at one sample instead of a turn) gave
4% to 16% on smooth trajectories. The AR(1) power was unchanged: at the
weakest coupling (24 datasets) the power at 0.01 was 0.44 against 0.45 and
the BH power 0.07 for both. Neither convention stays within the level in every
condition, so the default keeps the source-only shift with conditions.

With conditions and several source lags, the Satterthwaite degrees of freedom
lowered the source-only rate below 0.01 from 4.7% to 6.1% (`d` fixed at 2) to
3.4% to 4.1%, which is still above the level. The block shift gave 1.0% to 1.9%
there (lags (0, 1): counts with the size factor, smooth trajectories with the
shared factor or with the mean of the variables as the condition), and AR(1)
series stayed at 0.85% to 1.0% in every convention.

### Larger networks

The same checks with 300 variables (4 datasets of 89,700 independent pairs for
each condition, the native test) gave 0.25% to 1.4% below 0.01 with the
default over 20 single-lag null conditions without conditions (the most, 1.4%
and 1.2%, on 20 segments of AR(1) series) and 0.45% to 0.96% with source lags
(0, 1). With the log total counts or a shared factor as the condition (source
only) the rate was 0.94% to 2.1%. The power at 0.01 with 50 coupled pairs
matched the source-only shift (AR(1) 0.5 with c = 0.1: 0.87; AR(1) 0.9 with
c = 0.05: 0.78), and the BH power at FDR 0.05 fell with the number of tested
pairs for both conventions (0.18 and 0.08 against 0.17 and 0.12).

- `shift_targets=None`: the measurements above.
- `shuffle="mirror"`: the circular shift of the source put 2.5% to
  43% of independent pairs below 0.01 on smooth trajectories and counts,
  against 1.5% to 5.7% for the mirrored window (pooled p-values, source only,
  a float64 reference of the same test).
- `p_method="scaled_chi2"`: the rates above. On real data (TF sources, 100
  surrogates, FDR 0.01, source only), `"pooled"` gave 0 edges on mESC, CeNGEN
  and zebrafish (0 at FDR 0.05 on the last two): over millions of pairs the pool
  holds the most extreme standardized surrogates of all pairs, which almost no
  observed value exceeds. With the default, `"scaled_chi2"` gave 8 edges on
  mESC (log1p of the counts; 22 with the source only), 5,192 on skin (6,706),
  179,124 on a CeNGEN subset (every 5th cell; 180,245) and 281,569 on
  zebrafish (295,457), against 8,857, 1,522, 279 and 186,202 for the z-score
  FDR before DPI.
- Satterthwaite degrees of freedom for several source lags: with `d` fixed at
  the number of lags the rate was 0.020 to 0.025 for lags (0, 1) on smooth and
  count data (every variable shifted, the float64 reference), with the
  estimated `d` 0.003 to 0.008, with the same power on AR(1) series (BH 0.94
  against 0.95).
- `n_surrogates=100`: with 50 surrogates the AR(1) rate below 0.01 rose to
  0.016 (0.012 with 100), and 200 surrogates changed no rate by more than
  0.006 (source only).
- `n_strata=1`: the strata of the fraction of nonzero samples changed
  the rate of `"pooled"` below 0.01 by at most 0.002 in every condition, so
  the pool is not split.
- `min_distinct=10` (`"pooled"` only, as in the histogram test): on
  zebrafish (1,052 TFs x 25,258 genes) 23,859 of 26.6 million pairs (0.09%)
  fell below it, pairs of sources with few nonzero cells.

## Computation

Everything that does not depend on the source is made once
for each block of targets and reused by every surrogate: the standardized
target rows and their lags, the target and condition moments, and the
Cholesky factor of the conditioning set of each target with the forward
solution of its future. A surrogate then costs the products of its source rows
with the target rows, on the GEMM path and precision of the observed TE
(`result.path_choice`), and one forward substitution per pair. The surrogate
rows are made on the device from the source rows. The work is split into
units of a group of sources with all their surrogates times a block of
targets, and the blocks go to the GPUs in turn. On the int8 paths every
product is an exact integer sum and every other sum runs in a fixed order for
each pair, so the results do not depend on the units: they are the same bits
on every GPU model and GPU count, and the units grow with the free memory (up
to 40% of it and 24 GiB for the rows of a block, 8 GiB for the products of a
unit, and blocks of 4,096 targets) and with the size of the problem (at most 8
times the bytes of the surrogate values of all pairs and of the data as
float64; at least 2.5 GiB for a block and 256 MiB for a unit), so a small
problem leaves the memory of a shared GPU free. With the source-only shift the
peak device memory of the test was 1.2 GiB on mESC (2.3 GiB with units of at
least 2.5 GiB, at the same time), and 14.5 GiB on zebrafish (21.5 GiB with
units of up to 24 GiB, within 3% of the time), below the 15.8 GiB of its
observed TE. On the other paths the units
follow from the problem sizes only (a working set of at most 2.5 GiB, which
fits an 11 GB GPU, and blocks of at most 1,024 targets), so the results are
the same bits on every GPU count of one GPU model.
With every variable shifted the target rows, their moments and factors depend
on the surrogate, so they are made for each block and surrogate, and a call
holds one surrogate of a group of sources. With one segment a shifted series
is the series standardized once over the segment and read at the shifted
positions: the standardization of a window is an affine map of the series,
which leaves the TE unchanged when there is one segment. On the CRT int8 path
its residues take the exponent of the whole series, so the int8 products read
them straight from the residue planes of the series, made once for each block
as one period of the shifted sequence (mirror: the segment and its reverse, 2L
columns; circular: L) and its first columns again. The rows of a target are
runs of that period at the offset of the target, so no conversion and no
gathered copy is made for each surrogate (`crt_cross_windows` of
`gaussian_te_cuda`: int8 tensor-core products whose rows start at any byte,
with exact int32 sums, so the same bits as gathered residues; on `sm_75` the
units with 512 or more source rows keep the gathered residues and cuBLAS, which
are faster there). Every row of a shifted block reads a sequence of period 2L
(mirror: the segment, then its reverse; circular: L) over N consecutive
positions, so the moments of every surrogate are range sums: the sums of a
row and the products of two rows (the product sequence at their lag) come from
segment trees of these sequences, made once for each block, in O(n L) for the
block instead of O(S n L) for its surrogates, with pairwise sums that do not
depend on the chunks.
With several segments and the mirror shift each shifted window is standardized
again within its segment, which is part of the definition there: the series
standardized once within each segment keeps the mean and sd of the mirrored
window, and on smooth segmented series that inflated the null (30 variables, 8
datasets, independent pairs below 0.01 with `scaled_chi2`: 7.5% against 1.7%
with 4 segments of smooth series of length scale 30% of the segment, 5.6%
against 0.8% with 20 segments; standardizing only the mean of each window gave
3.0% and 1.9%). For circular shifts, each segment retains its original values,
mean and standard deviation. TENEX can standardize each segment once,
gather the shifted rows and sum the moments in segment order.

On every tenth CeNGEN cell, the test took 3.5 s with one segment
(TF sources, 100 surrogates, RTX PRO 6000). With equal-length segments,
the timings depended on the shift method.

| Shift | 4 segments | 20 segments | Comparison with the reference calculation |
| --- | --- | --- | --- |
| Circular | 4.8 s | 4.6 s | Standardizing each window again took 7.1 s and 7.0 s and gave the same p-values and edges. |
| Mirror | 6.0 s | 5.9 s | Computing rows, moments and residues separately took 7.1 s and 6.9 s and gave bitwise identical results. |

With one segment, on the small tier the gathered rows took 12% to 36% off the test
(mESC, skin, the first 1,000, 2,000 and 4,000 zebrafish genes, the first 2,000
CeNGEN genes and CeNGEN every 10th cell: 0.13 s to 5.0 s against 0.16 s to
7.1 s with every window standardized again; the float32 outputs differed in 5
mean surrogate values of 10.1 million pairs and in no p-value or edge).

### Sparse sources

A source that the observed TE sums over its nonzero
samples (`sparse` of `compute(density="gaussian")`: `"auto"`, the rule of the
data sparsity and the precision level, `True` or `False`) takes the same sparse
products for its surrogates: the test follows the route of each source in the
observed call. With one segment a shifted series is used as it is, so it keeps
its zeros: its rows are a CSR made from the nonzeros of the series, at most two
runs of positions per window, and their products with the target rows come
from the sparse products of the observed TE, one chain of fused multiply-adds
over the nonzeros of the source in increasing order for each output. With
every variable shifted the targets are a CSR by sample of their shifted series,
and the surrogates of a batch run in one call, each on its own copy of the
sample axis. With the block shift the conditions read at the offset of each
target are dense rows, and their products with a sparse row are summed over
its nonzeros in the same way. The CSR of the observed call goes whole to every
device (one that does not fit raises), so the route never depends on the free
memory. `net.plan["sparse_sources"]` counts the sources on this route.

With several segments the surrogates of sparse sources take the GEMM path,
while their observed TE takes the sparse route (with its corrections for the
standardization of each segment): the surrogate values do not depend on
`sparse`, and the observed TE differs from the GEMM path within float64
rounding. On CeNGEN every 10th cell (449 TFs, 4 or 20 equal segments) the
observed TE of the two routes differed by a relative 4e-16 at the median, at
most 5e-13 for 99.99% of the pairs and 2.5e-9 at most below 10 bits; 146 of
10.1 million pairs fit perfectly on one route (10 bits or more), and up to 120
of them differed by more than one bit. The surrogate test gave the same float32
p-values and edges with `sparse="auto"`, `True` and `False` there.

### Performance and reproducibility

Development timings (TF sources, 100 surrogates, FDR 0.01, median of 3 timed
runs after a warm-up run, RTX PRO 6000 on a shared host), with every variable
shifted and with the source only: mESC 0.09 s and 0.08 s, skin 0.11 s and
0.07 s, zebrafish (1,052 TFs, 433 of them sparse) 12.7 s and 9.4 s, the CeNGEN
subset (every 5th cell) 3.7 s and 2.1 s, with 8 and 22, 5,192 and 6,706,
281,569 and 295,457, and 179,124 and 180,245 edges. Of the GPU time of zebrafish
with every variable shifted, 67% are the int8 window products and their CRT
rebuild, 13% the sparse products, 6% the source rows and 6% the TE of the
pairs.

`"scaled_chi2"`, `"parametric"` and `"mc"` reduce the surrogates of each unit
at once. `"pooled"` reads them twice: they stay on the GPUs when they fit in
half of the free memory, else in host memory when they fit in half of the
available memory, else every unit recomputes them for the second pass, with
the same outputs. On the CRT int8 path the residues of the target rows of a
block are made once and reused by every group of sources (the same bits as one
conversion per product with the same exponents). `net.plan` records the units,
the sizes and what ran (`shift_targets`, `block_shift`, `shifted_rows`:
`"gathered"` or `"rebuilt"`, `store`, `sparse_sources`, `gemm_path`), and
`net.timings` the stages.

**Pinned runs.** The results are the same bits on every GPU model and GPU
count when the observed TE is pinned (`result.path_choice["pinned"]`: an int8
`gemm_path` and `sparse`): the units, blocks, batches and the store of the
pooled null follow the free memory but change no bit on the int8 paths and the
sparse products.
