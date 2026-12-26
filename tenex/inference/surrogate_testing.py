"""
Surrogate-based statistical test for Transfer Entropy.

Computes two quantities from N surrogate TE matrices. In surrogate ``k``
every variable has its own shift or permutation of the time axis, and the
surrogate TE of a pair is the TE from the shifted source to the
**unshifted** target (the classical source-only surrogate). The target
keeps its own past, and no pair is ever compared at its observed
alignment, whatever the number of variables. Every route computes it this
way: the native test, the loop and the fused CUDA paths. On one GPU they
agree bit for bit on the observed TE, on the null TE of every pair and
surrogate, and on the mean, the standard deviation and the p-values:
both add the surrogate values of a pair one after the other in double
precision, and with ``p_method="scaled_chi2"`` or ``"mc"`` the loop calls
the ``Full-SMEM`` kernel with the block of the fused kernel, so this holds
for every series length.

From each surrogate matrix we derive:

- **Effective TE** (bias-corrected):  ``effective_te = te_observed - mean(te_surrogate)``
  Marschinski & Kantz, *Eur. Phys. J. B* 30:275 (2002).

- **Significance** against the null of the surrogates via one of four modes:
    - ``p_method="pooled"`` (default): pooled empirical null. The observed
      TE of each pair is standardized by the mean and std of its own
      surrogates, and each surrogate value by the mean and std of the other
      ``N - 1`` surrogates of the same pair (leave one out; for the circular
      and the mirror shift of one series by the alignments at least as far
      from its own as the surrogates lie from the observed one, the observed
      value included: the symmetric guard, ``_SymmetricGuard``). The standardized
      surrogate values of all pairs in the same stratum form the null, and
      ``p = (1 + #{null >= z_observed}) / (1 + M)`` with ``M`` null values.
      Pairs are stratified into deciles of the sparser of the two series
      (fraction of time points outside the most frequent bin), because
      sparse series have heavier surrogate tails. Pairs whose surrogates take
      fewer than ``min_distinct`` distinct values (at least two, where a value
      below the next larger value by at most ``2**-19`` of it counts as that
      value, so on the CPU as on a GPU), or
      have zero spread, get ``p = 1``. A pair above every null value of its stratum gets the
      p-value of an exponential tail fitted to the largest null values of
      the stratum (at least 250 of them, as in Knijnenburg et al.,
      *Bioinformatics* 25:i161, 2009), which is at most ``1 / (1 + M)``,
      so a strong edge can be selected in a network of any size (see
      docs/inference.md); with the symmetric guard it gets ``1 / (1 + M)``
      (the tail fit selected false edges on smooth independent series). It stores the surrogate TE of the tested pairs
      (``4 * N`` bytes per pair), so restrict the pairs with ``sources``
      for large inputs.
    - ``p_method="scaled_chi2"``: the surrogate TE of a pair is taken as a
      scaled chi-square variable ``a * chi2(d)``, with ``d = 2 m**2 / v``
      from the mean ``m`` and the sample variance ``v`` of its surrogates
      (moment matching, Satterthwaite). The p-value is the upper tail of the
      F distribution with ``(d, d * N)`` degrees of freedom at
      ``te_observed / m``: the scale ``a`` is estimated from the ``N``
      surrogates, and the chi-square tail at ``d * te_observed / m`` is its
      limit for many surrogates (the rule of ``p_method="scaled_chi2"`` of the
      Gaussian surrogate test). Allows arbitrarily small p-values and scales
      to millions of pairs. A pair whose surrogate values are all equal (no
      spread, decided from their smallest and largest value) or whose mean
      is 0 gets ``p = 1``, and a p-value below the float32 range is stored
      as the smallest positive float32 (never 0).
    - ``p_method="mc"``: Monte Carlo p-value
      ``p = (1 + #{te_surrogate >= te_observed}) / (1 + N)`` with +1
      smoothing (Phipson & Smyth 2010). A surrogate value counts when its TE
      is at or above the observed TE in exact arithmetic. Every float32 TE
      value of a pair lies within a bound of its exact value, computed from
      the counts of the target, the number of terms that the kernel adds and
      the unit roundoff (``_te_error_bounds``), so a surrogate value more than
      twice the bound above the observed value counts and one more than that
      below does not. The loop records every value in between, and each of
      them is decided from the counts of its series: by the native CPU
      extension in long double with a bound of its error, else from the
      integer coefficients of the logarithms of primes of the two count
      tables (an exact tie counts on every path although float32 can round
      two equal values apart). Only these values are counted again. Floor of
      ``1/(N+1)`` makes this mode unusable for large ``N_pairs × BH-FDR``.
  In all modes, Benjamini–Hochberg FDR is applied to the tested pairs, and
  the pairs outside ``sources`` get ``p = 1``.

  A variable that has one bin after discretization (a constant series)
  carries no information: the TE of every pair with such a variable is
  exactly 0, for the observed series and for every surrogate. Such a pair has
  no spread, so it gets ``p = 1`` in every mode, is never an edge, and adds no
  value to a pooled null. It is still a tested pair: it counts in the number
  ``m`` of tests of BH and in the quantiles that set the strata.

Surrogate generation methods (per the ``shuffle_method`` parameter):

- ``"block"``: split each variable's time series into blocks of length
  ``block_length`` (default ``sqrt(T - tau)``, at least 2 and at most
  ``T // 2``, so at least two blocks) and permute the block order
  **independently per variable**. Preserves marginal distribution and
  short-range autocorrelation within blocks.
  Reference: Lancaster et al., *Phys. Rep.* 748:1–60 (2018).

- ``"random"``: random permutation of time points (fastest, strictest
  null), again applied independently per variable.

- ``"mirror"`` (default for one series when ``T >= 250 b_max``, for the
  series length ``T`` and the largest number of bins of a variable ``b_max``,
  _default_mirror): the source is read as a window of
  length ``T`` from its mirrored series ``[x, reversed(x)]`` (period ``2 T``)
  at an offset in ``[ceil(0.1 T), floor(1.9 T)]`` against its unshifted
  target. The offsets of a source over the surrogates are distinct: the first
  ``N`` values of a random permutation of the offsets, so no window is counted
  twice, and when ``N`` reaches their number ``R`` every window is used once
  (without randomness). The mirrored series has no jump, so a window keeps the
  local autocorrelation of the source. A window reads part of a series twice
  and folds it, which lowers the surrogate TE of short, strongly
  autocorrelated series (docs/inference.md).

- ``"circular"`` (default for several series, and for one series when
  ``T < 250 b_max``): rotate the series of each
  source by an offset ``s`` in ``[lo, hi] = [g, T - g]``
  (``x'_t = x_{(t + s) mod T}``) against its unshifted target, with the guard
  ``g = max(1, ceil(0.1 T))``. The offsets are distinct over the surrogates as
  for ``"mirror"``. The source keeps its autocorrelation apart from a single
  wrap point, which breaks the dependence across that point in every
  surrogate.

Both shifts keep every surrogate away from the observed alignment. With
``p_method="pooled"`` and one series the pooled null takes the symmetric guard
(``_SymmetricGuard``): every surrogate value is standardized with the
alignments that lie as far from its own offset as the surrogates lie from the
observed alignment (the observed value included), so the observed value and
the surrogate values are standardized alike. Without it, on series whose
correlation length is a sizable share of ``T``, the observed TE is compared
with values that differ from it more than they differ from each other and its
p-value is too small (docs/inference.md, Long correlation lengths). A pair
above every pooled value of its stratum then gets ``1 / (1 + M)``.
Block shuffling with ``sqrt(T)`` blocks breaks structure longer than one
block, and the test then becomes anti-conservative for autocorrelated series.

The loop uses streaming accumulation (``sum``, ``sum_sq``, ``count_ge``) so
memory stays at ``O(n_vars^2)`` regardless of ``n_surrogates``. On this
established path the pooled null additionally keeps the surrogate TE of the
tested pairs on the host (``n_surrogates * n_tested_pairs`` float32 values)
and always runs on the loop path, because the fused kernels reduce the
surrogates inside the kernel. The native test keeps them on the device, in a
host store, or nowhere (recomputed for each tile), chosen from the sizes.

Execution paths
---------------

For ``Full-SMEM`` and ``Adaptive-SMEM`` kernels there is a fused CUDA
variant that runs all ``N`` surrogate TE computations per pair inside a
single block (target history cached in SMEM, accumulators kept on the
GPU). The fused path saves kernel launches and accumulator round-trips
but pays an indirect-indexing cost in the histogram phase, so it only
wins for short time series. Crossover sits around ``L = T - tau < 1500``;
the dispatch in :class:`SurrogateTestMethod` picks fused vs loop
automatically based on ``L``, and with ``p_method="mc"`` it picks the loop,
which records the surrogate values in the band of the count (when the
fused path is forced, the loop runs again for them when a band holds a
value). The tests force either path with the private hook
``surrogate_path`` (``"fused"`` or ``"loop"``, tenex._hooks), which gives
the bits of the automatic choice. A fused extension that cannot be loaded
switches the test to the loop path with a ``RuntimeWarning`` that names
the reason; a forced fused path raises the error instead.

The Scatter-Add kernel always uses the loop path because no fused
variant exists for it.
"""

from tenex._memory_plan import device_reserved_bytes
from tenex._memory_plan import release_cache
from tenex._memory_plan import reserved_bytes
from tenex._memory_plan import segmented_sort_sizes
from tenex._memory_plan import stable_sort_sizes
from tenex._pairwise_sum import pairwise_sum
from tenex._worker_pool import ThreadPoolExecutor
import contextlib
import contextvars

import functools
import os

import numpy as np
import torch
from tenex.kernels import device_shared_limit as _device_shared_limit

from tenex.inference import InferenceMethod
from tenex.inference import bh_fdr_gpu
from tenex.inference import build_pairs
from tenex.inference import make_grn
from tenex.kernels import get_kernel
from tenex._current_device import keeps_current_device
from tenex import _hooks
from tenex._log import vprint
from tenex._warnings import warn
from tenex._device_calls import DeviceLeaseError
from tenex._device_calls import hold_for_call
from tenex._device_calls import holding_gpus
from tenex._device_calls import carried


_MASK64 = (1 << 64) - 1

# The p-value methods of the test.
P_METHODS = ('pooled', 'scaled_chi2', 'mc')

# The smallest positive float32: a p-value below the float32 range is stored as this value, never as 0.
_SMALLEST_P = float(np.nextafter(np.float32(0), np.float32(1)))

# Two TE values that are equal in exact arithmetic (the same counts in another order) can differ in the last bits of
# float32. The pooled null counts the distinct surrogate values of a pair with a tie rule: a value is the same as the
# next larger one when it is at least that value minus _TIE_RELATIVE times its magnitude. Measured on short, binary
# and tied series (GPU and CPU kernels, against the TE recomputed in float64 from the counts), the two float32 values
# of an exact tie differed by at most 9.2e-7 of the value, and two values that differ in exact arithmetic differed by
# at least 3.2e-6 of it, so the rule takes twice the largest difference of a tie, rounded up to a power of two.
_TIE_RELATIVE = 2.0 ** -19

# The unit roundoff of float32 and of float64 (half the distance from 1 to the next value).
_UNIT32 = 2.0 ** -24
_UNIT64 = 2.0 ** -53


def _te_error_bounds(bin_data: np.ndarray, n_per_var: np.ndarray, tau: int, kernel_name: str | None,
                     b_space: int) -> np.ndarray:
    """(n, n) float64: a bound (bits) of the difference between the float32 TE of the pair (source i, target j) that
    the kernel ``kernel_name`` computes and the TE in exact arithmetic, for the observed source series and for any
    series of the source bins against the unshifted target (every surrogate of the pair).

    The kernels compute ``N TE = sum c3 log2(c3 c1 / (c2a c2b))`` over the occupied cells of the count table (N = (T -
    tau) K samples) and divide by N. With ``a`` the ratio of a cell, each term carries the error of its products and
    quotient (at most 6 units of the ratio, 2 ulp for the fast division), of the logarithm (``__log2f``: 4 units of
    its value, at least 4 units absolute) and of its product with c3, at most ``c3 (alpha + beta |log2 a|)``. The sum
    of the terms adds at most ``gamma_h sum |terms|`` with ``h`` the largest number of rounded additions on the way of
    a term to the result. ``sum c3 |log2 a|`` is at most ``2 N H(F|P)``, twice the conditional entropy of the future of
    the target given its past (log2 a is log2(c3 / c2b) + log2(c1 / c2a), and conditioning on the source lowers the
    entropy), which depends on the target only. The division by N adds 2 ulp. So the bound is
    ``alpha + beta A + gamma_h (A (1 + beta) + alpha) + 4 u (1 + gamma_h) (A (1 + beta) + alpha)`` with
    ``A = 2 H(F|P)`` and the unit roundoff ``u`` raised by a thousandth for the second order terms.

    ``h`` follows the order of the additions of the kernel. The histogram kernels on the GPU (``Full-SMEM``,
    ``Adaptive-SMEM`` and ``GMEM``, their class execution, the fused kernels and the native pipeline) add the cells of
    a pair in a block of V >= max(128, min(1024, next power of two of N)) threads: each thread adds its cells (at most
    ``ceil(b_space**3 / V)`` of them, and at most the occupied cells) one after the other, then a tree of 5 levels in
    a warp and 5 over the warps. ``Scatter-Add`` halves the ``b_max**3`` terms in place (``ceil(log2(b_max**3))``
    levels), ``GEMM-B2`` adds 8 terms in 3 levels. Another kernel takes the number of occupied cells minus one, a bound
    for any order. The ``CPU-Kernel`` computes the terms in float64 (correctly rounded log2, or the C library within 2
    ulp), adds them in order and rounds the TE to float32: a float64 bound of the same form, plus one rounding to
    float32 of a value of at most ``H(F|P)``. The number of occupied cells of a pair is at most ``min(N, n_fp b_s)``
    with ``n_fp`` the occupied (future, past) cells of the target and ``b_s`` the bins of the source."""
    bins = bin_data if bin_data.ndim == 3 else bin_data[..., None]
    n_vars, T, K = bins.shape
    L = T - tau
    N = L * K
    counts = np.asarray(n_per_var, dtype=np.int64).reshape(-1)
    entropy = np.zeros(n_vars)
    occupied = np.zeros(n_vars, dtype=np.int64)
    for j in range(n_vars):
        bt = int(counts[j])
        future = bins[j, tau:].reshape(-1).astype(np.int64)
        past = bins[j, :L].reshape(-1).astype(np.int64)
        # the occupied cells only (no array of b^2 cells for a large declared bin count)
        c2a = np.unique(future * bt + past, return_counts=True)[1]
        c1 = np.unique(past, return_counts=True)[1]
        e1 = float(pairwise_sum(c1[c1 > 1] * np.log2(c1[c1 > 1])))
        e2a = float(pairwise_sum(c2a[c2a > 1] * np.log2(c2a[c2a > 1])))
        entropy[j] = max(0.0, (e1 - e2a) / N)
        occupied[j] = int(c2a.size)
    cells = np.minimum(N, occupied[None, :] * counts[:, None]).astype(np.float64)     # [source, target]
    big = N >= (1 << 24)                 # counts above 2**24 are rounded when they become float32
    if kernel_name in ('CPU-Kernel', 'Metal-Exact'):
        u = _UNIT64 * 1.001
        alpha = (u / np.log(2.0)) * (1.0 + u)
        beta = 5.0 * u
        h = np.maximum(cells - 1.0, 0.0)
        division = u
    else:
        u = _UNIT32 * 1.001
        ratio = (10.0 if big else 6.0) * u
        alpha = ratio / np.log(2.0) * (1.0 + ratio) + 4.0 * u * (1.0 + ratio / np.log(2.0))
        beta = (6.0 if big else 5.0) * u
        division = (5.0 if big else 4.0) * u
        if kernel_name in ('Full-SMEM', 'Adaptive-SMEM', 'GMEM'):
            block = max(128, min(1024, 1 << max(0, int(N - 1).bit_length())))
            h = np.minimum(cells, float(-(-int(b_space) ** 3 // block))) - 1.0 + 10.0
        elif kernel_name == 'Scatter-Add':
            h = np.full_like(cells, float(max(1, int(np.ceil(np.log2(float(int(b_space) ** 3)))))))
        elif kernel_name == 'GEMM-B2':
            h = np.full_like(cells, 3.0)
        else:
            h = np.maximum(cells - 1.0, 0.0)
    a = 2.0 * entropy[None, :]
    gamma = h * u / (1.0 - h * u)
    total = a * (1.0 + beta) + alpha
    bound = alpha + beta * a + gamma * total + division * (1.0 + gamma) * total
    if kernel_name in ('CPU-Kernel', 'Metal-Exact'):
        bound = bound * (1.0 + _UNIT32) + _UNIT32 * 1.001 * (entropy[None, :] + bound)
    return bound


def _count_band(observed_te: np.ndarray, bound: np.ndarray, band: np.ndarray,
                observed_bound: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The two float32 thresholds of the Monte Carlo count: ``lower``, the largest float32 at or below ``observed -
    2 bound``, and ``upper``, the smallest float32 above ``observed + 2 bound``, for the pairs of ``band`` (the observed
    value for the other pairs, where no value lies between them). Both the observed and a surrogate value lie within
    ``bound`` of their exact TE (_te_error_bounds), so a surrogate value at or above ``upper`` is above the observed TE
    in exact arithmetic and one below ``lower`` is below it. A value in between is decided from the counts
    (_exact_band_counts). ``observed_bound`` is the bound of the observed values when another kernel computed them
    (the band is then ``bound + observed_bound`` wide on each side)."""
    observed = np.asarray(observed_te, dtype=np.float32)
    wide = observed.astype(np.float64)
    half = bound + (bound if observed_bound is None else observed_bound)
    low = wide - half
    high = wide + half
    lower = low.astype(np.float32)
    lower = np.where(lower.astype(np.float64) > low, np.nextafter(lower, np.float32(-np.inf)), lower)
    upper = high.astype(np.float32)
    upper = np.where(upper.astype(np.float64) <= high, np.nextafter(upper, np.float32(np.inf)), upper)
    return (np.where(band, lower, observed).astype(np.float32), np.where(band, upper, observed).astype(np.float32))


def _tie_distinct(sorted_values: torch.Tensor) -> torch.Tensor:
    """The distinct values of every column of ``sorted_values`` (float64 copies of float32 values, sorted along
    dim 0) with the tie rule of the pooled null: a value is new when the value below it is below the float32 of the
    value minus _TIE_RELATIVE times its magnitude, so values that are equal in exact arithmetic count once although
    float32 rounds them apart. The native routes (GPU and CPU) count the same way."""
    if sorted_values.shape[0] == 0:
        return torch.zeros(sorted_values.shape[1:], dtype=torch.long, device=sorted_values.device)
    upper = sorted_values[1:]
    threshold = (upper - _TIE_RELATIVE * torch.abs(upper)).to(torch.float32).to(torch.float64)
    return (sorted_values[:-1] < threshold).sum(dim=0) + 1


# The bytes of a block of the tie rule where the available host memory is unknown (_tie_distinct_rows).
_TIE_UNKNOWN_BYTES = 1 << 28


def _tie_distinct_rows(sorted_rows: torch.Tensor, block_bytes: int | None = None) -> torch.Tensor:
    """_tie_distinct of the rows of ``sorted_rows`` (float32 values of a pair in each row, sorted along dim 1): the
    float64 copy of each value and the rule of _tie_distinct, in blocks of rows whose tensors (_tie_row_sizes) fit the
    memory available where the rows are, in the segments of the PyTorch allocator on a GPU (at least one row;
    _TIE_UNKNOWN_BYTES of them where the available host memory is unknown). ``block_bytes`` sets the bytes of a block
    instead (48 for each value; tests of the blocks). The float32 to float64 conversion is exact and monotone, so the
    counts equal those of _tie_distinct on the sorted float64 copies, bit for bit."""
    rows, width = int(sorted_rows.shape[0]), int(sorted_rows.shape[1])
    out = torch.empty(rows, dtype=torch.long, device=sorted_rows.device)
    if width == 0:
        out.zero_()
        return out
    if block_bytes is not None:
        step = max(1, int(block_bytes) // max(1, 48 * width))
    elif sorted_rows.is_cuda:
        # (placed in the free blocks of the held segments first, beside the new segments of the room)
        step = _placed_device_items(rows, lambda r: (_tie_row_sizes(r, width),), sorted_rows.device)
    else:
        from tenex._memory_plan import host_room
        from tenex._memory_plan import items
        step = items(rows, int(sum(_tie_row_sizes(1, width))), host_room(),
                     unknown=max(1, _TIE_UNKNOWN_BYTES // int(sum(_tie_row_sizes(1, width)))))
    for a in range(0, rows, step):
        block = sorted_rows[a:a + step].to(torch.float64)
        upper = block[:, 1:]
        threshold = (upper - _TIE_RELATIVE * torch.abs(upper)).to(torch.float32).to(torch.float64)
        out[a:a + step] = (block[:, :-1] < threshold).sum(dim=1) + 1
        del block, upper, threshold
    return out


def _pair_moments(s: torch.Tensor, N: int) -> tuple:
    """The float64 mean and the sum of squared deviations of the columns of ``s`` (N surrogates x pairs), added in
    surrogate order (the arithmetic of the pooled null)."""
    acc = s[0].clone()
    for i in range(1, N):
        acc += s[i]
    m = acc / N
    acc = (s[0] - m) ** 2
    for i in range(1, N):
        acc += (s[i] - m) ** 2
    return m, acc


def _prime_factors(limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The prime factorization of every integer 1 .. limit: the factors of n are primes[start[n]:start[n + 1]]
    with the exponents exponents[start[n]:start[n + 1]] (none for 1)."""
    smallest = np.zeros(limit + 1, dtype=np.int64)
    for p in range(2, limit + 1):
        if smallest[p] == 0:
            smallest[p::p][smallest[p::p] == 0] = p
    primes, exponents, start = [], [], np.zeros(limit + 2, dtype=np.int64)
    for n in range(1, limit + 1):
        m = n
        while m > 1:
            p = int(smallest[m])
            e = 0
            while m % p == 0:
                m //= p
                e += 1
            primes.append(p)
            exponents.append(e)
        start[n + 1] = len(primes)
    return np.asarray(primes, dtype=np.int64), np.asarray(exponents, dtype=np.int64), start


def _table_terms(target: np.ndarray, sources: np.ndarray, tau: int, bt: int, bs: int) -> tuple:
    """The cell counts of every source row of ``sources`` ((R, T, K) bins) against ``target`` ((T, K) bins) that
    decide the TE: (row, n, weight) with weight +1 for every occupied cell (future, past, source) with count n and
    -1 for every occupied cell (past, source) with count n. With the target-only counts c1 (past) and c2a (future,
    past), N TE = E(c3) + E(c1) - E(c2a) - E(c2b) with E(c) the sum of n log2 n over the cells, so two rows of one
    target differ in TE by the difference of their sums of weight n log2 n."""
    R = sources.shape[0]
    T, K = target.shape
    L = T - tau
    N = L * K
    future_past = (target[tau:].reshape(-1).astype(np.int64) * bt + target[:L].reshape(-1).astype(np.int64))
    codes = np.sort(future_past[None, :] * bs + sources[:, :L].reshape(R, N).astype(np.int64), axis=1)
    starts = np.ones((R, N), dtype=bool)
    starts[:, 1:] = codes[:, 1:] != codes[:, :-1]
    rows, columns = np.nonzero(starts)
    ends = np.minimum(np.append(rows[1:] * N + columns[1:], R * N), (rows + 1) * N)
    c3 = ends - (rows * N + columns)
    cell = codes[rows, columns]
    pair_key = rows * (bt * bs) + ((cell // bs) % bt) * bs + cell % bs
    unique_keys, inverse = np.unique(pair_key, return_inverse=True)
    c2b = np.bincount(inverse, weights=c3, minlength=unique_keys.size).astype(np.int64)
    return (np.concatenate([rows, unique_keys // (bt * bs)]), np.concatenate([c3, c2b]),
            np.concatenate([np.ones(len(c3), np.int64), -np.ones(len(c2b), np.int64)]))


def _exact_at_or_above(target: np.ndarray, observed: tuple, sources: np.ndarray, tau: int, bt: int, bs: int,
                       factors) -> np.ndarray:
    """For every source row of ``sources`` ((R, T, K) bins), whether the TE to ``target`` is at or above the TE of
    the observed source in exact arithmetic (``observed``: _table_terms of the observed source, one row).

    The difference of N TE is the sum of weight n log2 n over the cells of the row minus those of the observed
    source (_table_terms). Every n log2 n is n sum e_p log2 p over the prime factors p^e_p of n, so the difference
    is sum a_p log2 p with integer a_p. It is 0 exactly when every a_p is 0 (the logarithms of the primes and 1 are
    linearly independent over the rationals): an exact tie, which counts. Otherwise its sign is that of the float64
    sum, or of a sum with 50 digits when the float64 sum lies within the bound of its rounding error of 0."""
    R = sources.shape[0]
    rows, counts, weights = _table_terms(target, sources, tau, bt, bs)
    _, observed_counts, observed_weights = observed
    rows = np.concatenate([rows, np.repeat(np.arange(R, dtype=np.int64), len(observed_counts))])
    counts = np.concatenate([counts, np.tile(observed_counts, R)])
    weights = np.concatenate([weights, -np.tile(observed_weights, R)])
    primes, exponents, start = factors
    size = start[counts + 1] - start[counts]
    at = np.repeat(start[counts], size) + (np.arange(int(size.sum())) - np.repeat(np.cumsum(size) - size, size))
    width = int(primes.max(initial=1)) + 1
    key = np.repeat(rows, size) * width + primes[at]
    unique_coefficients, where = np.unique(key, return_inverse=True)
    coefficient = np.bincount(where, weights=np.repeat(weights * counts, size) * exponents[at],
                              minlength=unique_coefficients.size).astype(np.int64)
    kept = coefficient != 0
    k_rows = unique_coefficients[kept] // width
    k_primes = unique_coefficients[kept] % width
    coefficient = coefficient[kept]
    terms = coefficient * np.log2(k_primes.astype(np.float64))
    difference = np.bincount(k_rows, weights=terms, minlength=R)
    # each term and the sum of the n terms of a row within (n + 10) units of float64 of the sum of their magnitudes
    bound = (1.1 * 2.0 ** -53 * (np.bincount(k_rows, minlength=R) + 10.0)
             * np.bincount(k_rows, weights=np.abs(terms), minlength=R))
    unsure = np.flatnonzero((np.abs(difference) <= bound) & (np.bincount(k_rows, minlength=R) > 0))
    if unsure.size:
        from decimal import Decimal
        from decimal import localcontext
        with localcontext() as context:
            context.prec = 50
            two = Decimal(2).ln()
            for row in unsure:
                mine = k_rows == row
                exact = sum(Decimal(int(c)) * Decimal(int(p)).ln() / two
                            for c, p in zip(coefficient[mine], k_primes[mine]))
                difference[row] = float(exact)
    return difference >= 0.0


def _surrogate_index_rows(n_vars: int, T: int, shuffle_method: str, block_length: int, seed: int,
                          variables: np.ndarray, surrogates: np.ndarray) -> np.ndarray:
    """(len(variables), T) int64: the time index of the series of variable ``variables[r]`` in surrogate
    ``surrogates[r]`` of the block and random shuffles (row t of the surrogate series is time index[t] of the
    series): the stable order of the outputs of the stream of key k, variable by variable, as _permutation_draw
    draws them on the host (blocks of ``block_length`` time points and the tail in place for ``"block"``)."""
    blocks = shuffle_method == 'block' and 1 < block_length < T
    width = T // block_length if blocks else T
    keys = np.array([_surrogate_key(seed, int(k)) for k in surrogates], dtype=np.uint64)[:, None]
    starts = (np.asarray(variables, dtype=np.uint64) * np.uint64(width))[:, None]
    outputs = _stream_outputs(np.broadcast_to(keys, (len(keys), width)),
                              starts + np.arange(width, dtype=np.uint64)[None, :])
    perm = np.argsort(outputs, axis=1, kind='stable')
    if not blocks:
        return perm.astype(np.int64)
    head = (perm[:, :, None] * block_length + np.arange(block_length)[None, None, :]).reshape(len(keys), -1)
    tail = np.broadcast_to(np.arange(head.shape[1], T), (len(keys), T - head.shape[1]))
    return np.concatenate([head, tail], axis=1).astype(np.int64)


class _RecountBins:
    """The bins of the exact recount of the Monte Carlo band (_exact_band_counts): the (n, T, K) array and its int32
    CPU tensor, which the native recount reads, made at the first recount and kept for the later ones (one copy for
    the test instead of one for every recount)."""

    def __init__(self, bin_data: np.ndarray):
        self.array = bin_data if bin_data.ndim == 3 else bin_data[..., None]
        self._tensor = None

    def tensor(self) -> torch.Tensor:
        if self._tensor is None:
            self._tensor = torch.from_numpy(np.ascontiguousarray(self.array, dtype=np.int32))
        return self._tensor


def _exact_band_counts(bin_data, n_per_var: np.ndarray, tau: int, shuffle_method: str, block_length: int,
                       seed: int, shift_offsets, entries: list, series=None) -> tuple[np.ndarray, np.ndarray]:
    """(pairs, counts), int64: for every pair (flat index i * n + j) with a surrogate value in the band of the Monte
    Carlo count (``entries``: (surrogate k, flat indices of the pairs whose value lies in the band)) and with at least
    one of them at or above the observed TE in exact arithmetic, the number of such values (sparse: memory and work
    follow the values of ``entries``, not the number of pairs). Each value is decided from the counts of the two tables by the native
    CPU extension (te_cpu.surrogate_exact_order: a long double sum with a bound of its error, else the integer
    coefficients of the logarithms of primes), in parallel, and the rare value that this leaves open by the 50-digit
    sum of _exact_at_or_above. Only the values in the band are counted again. ``bin_data``: the bins, or a
    _RecountBins of them. With ``series`` (a _SeriesShuffle of a result of several series, ``bin_data`` the bins of its
    lag pairs) the source of a surrogate is read from the bins of all samples at the positions of
    _SeriesShuffle.index."""
    recount = bin_data if isinstance(bin_data, _RecountBins) else _RecountBins(bin_data)
    bins = recount.array
    n_vars, T, K = bins.shape
    if not entries:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    surrogate = np.concatenate([np.full(len(flat), k, dtype=np.int64) for k, flat in entries])
    flat = np.concatenate([np.asarray(flat, dtype=np.int64) for _, flat in entries])
    sources, targets = np.divmod(flat, n_vars)
    from tenex.kernels.cpu_kernel import _load_module as _cpu_module
    module = _cpu_module()
    if not hasattr(module, 'surrogate_exact_order'):
        raise RuntimeError("the installed CPU extension tenex._ext.te_cpu has no surrogate_exact_order; rebuild the "
                           "wheel from the current source tree")
    bins_t = recount.tensor()
    counts_t = torch.from_numpy(np.asarray(n_per_var, dtype=np.int64).reshape(-1))
    order = np.empty(len(flat), dtype=np.int8)
    samples_t = None
    if series is not None:
        samples = series.samples if series.samples.ndim == 3 else series.samples[..., None]
        samples_t = torch.from_numpy(np.ascontiguousarray(samples.astype(np.int32)))
        pairs, row = np.unique(np.stack([surrogate, sources], axis=1), axis=0, return_inverse=True)
        row = row.reshape(-1)
        from tenex._memory_plan import items
        step = items(len(pairs), 16 * T, _available_host_bytes(), unknown=(1 << 24) // T)
        for a in range(0, len(pairs), step):
            b = min(len(pairs), a + step)
            table = np.concatenate([series.index(int(k), np.array([v])).numpy() for k, v in pairs[a:b]], axis=0)
            tables_rows = np.flatnonzero((row >= a) & (row < b))
            order[tables_rows] = module.surrogate_exact_order(
                bins_t, counts_t, tau, torch.from_numpy(sources[tables_rows]),
                torch.from_numpy(targets[tables_rows]), 2, torch.empty(0, dtype=torch.int64),
                torch.from_numpy(row[tables_rows] - a), torch.from_numpy(table), source_bins=samples_t).numpy()
    elif shuffle_method in ('circular', 'mirror'):
        offsets = np.asarray(shift_offsets)[surrogate, sources]
        order[:] = module.surrogate_exact_order(
            bins_t, counts_t, tau, torch.from_numpy(sources), torch.from_numpy(targets),
            0 if shuffle_method == 'circular' else 1, torch.from_numpy(np.ascontiguousarray(offsets)),
            torch.empty(0, dtype=torch.int64), torch.empty((0, T), dtype=torch.int64)).numpy()
    else:
        # the index tables of the (variable, surrogate) of the entries, a block of them at a time: as many as the
        # available host memory holds (an int64 table and its temporaries, 16 T bytes each; 2^24 / T tables where
        # the available memory is unknown)
        pairs, row = np.unique(np.stack([surrogate, sources], axis=1), axis=0, return_inverse=True)
        row = row.reshape(-1)
        from tenex._memory_plan import items
        step = items(len(pairs), 16 * T, _available_host_bytes(), unknown=(1 << 24) // T)
        for a in range(0, len(pairs), step):
            b = min(len(pairs), a + step)
            table = _surrogate_index_rows(n_vars, T, shuffle_method, block_length, seed, pairs[a:b, 1], pairs[a:b, 0])
            tables_rows = np.flatnonzero((row >= a) & (row < b))
            order[tables_rows] = module.surrogate_exact_order(
                bins_t, counts_t, tau, torch.from_numpy(sources[tables_rows]),
                torch.from_numpy(targets[tables_rows]), 2, torch.empty(0, dtype=torch.int64),
                torch.from_numpy(row[tables_rows] - a), torch.from_numpy(table)).numpy()
    open_rows = np.flatnonzero(order == 2)
    if open_rows.size:
        factors = _prime_factors((T - tau) * K)
        for e in open_rows:
            i, j, k = int(sources[e]), int(targets[e]), int(surrogate[e])
            bt, bs = int(n_per_var[j]), int(n_per_var[i])
            if series is not None:
                index = series.index(k, np.array([i])).numpy()[0]
                observed = _table_terms(bins[j], bins[i][None], tau, bt, bs)
                source = samples_t.numpy()[i][index]
                order[e] = 1 if _exact_at_or_above(bins[j], observed, source[None], tau, bt, bs, factors)[0] else -1
                continue
            if shuffle_method in ('circular', 'mirror'):
                index = _shift_index(torch.as_tensor([int(np.asarray(shift_offsets)[k, i])]), T,
                                     shuffle_method == 'mirror').numpy()[0]
            else:
                index = _surrogate_index_rows(n_vars, T, shuffle_method, block_length, seed, np.array([i]),
                                              np.array([k]))[0]
            observed = _table_terms(bins[j], bins[i][None], tau, bt, bs)
            above = _exact_at_or_above(bins[j], observed, bins[i][index][None], tau, bt, bs, factors)[0]
            order[e] = 1 if above else -1
    pairs, counts = np.unique(flat[order >= 0], return_counts=True)
    return pairs.astype(np.int64), counts.astype(np.int64)


# The band record of the exact Monte Carlo count holds at most this many surrogate values of a worker of the loop
# before they are decided (_BandRecord): as many as the available host memory holds for every worker with the
# temporaries of the recount (_exact_band_counts, measured 75 to 92 bytes for each value, 128 counted), at least
# 4,096 values, and _BAND_RECORD_VALUES where the available memory is unknown. A surrogate with more values in its
# bands is decided in parts of this size. The decided counts are kept sparse: 16 bytes for each pair with a value
# in its band at or above the observed TE (three times that while two parts are added). The counts are integer
# sums, so the size of the parts changes no result.
_BAND_RECORD_VALUES = 1 << 22
_BAND_VALUE_BYTES = 128


def _band_record_values(workers: int) -> int:
    """The values that the band record of each of ``workers`` workers holds before it decides them."""
    avail = _available_host_bytes()
    if avail is None:
        return _BAND_RECORD_VALUES
    return int(max(1 << 12, avail // (_BAND_VALUE_BYTES * max(1, workers))))


class _BandRecord:
    """The surrogate values in the band of the exact Monte Carlo count that one worker of the loop records
    (``append((k, flat))``, flat indices i * n + j of the pairs). They are decided from their counts by ``decide``
    (_exact_band_counts) whenever ``limit`` of them are held, and at the end: ``add_to(count)`` adds, for every pair,
    the number of its values in the band at or above the observed TE in exact arithmetic. The counts of the decided
    parts are kept sparse (one count for each pair with such a value), and they are integer sums, so the parts in
    which they are decided do not change them."""

    def __init__(self, decide, limit: int = _BAND_RECORD_VALUES):
        self.decide = decide
        self.limit = int(limit)
        self.entries = []
        self.held = 0
        self.pairs = np.empty(0, dtype=np.int64)
        self.counts = np.empty(0, dtype=np.int64)

    def append(self, entry):
        k, flat = entry
        start = 0
        while start < len(flat):
            part = flat[start:start + self.limit - self.held]
            self.entries.append((k, part))
            self.held += len(part)
            start += len(part)
            if self.held >= self.limit:
                self._decide()

    def _add(self, pairs, counts):
        if len(pairs):
            pairs, where = np.unique(np.concatenate([self.pairs, pairs]), return_inverse=True)
            total = np.zeros(len(pairs), dtype=np.int64)
            np.add.at(total, where.reshape(-1), np.concatenate([self.counts, counts]))
            self.pairs, self.counts = pairs, total

    def _decide(self):
        if self.entries:
            self._add(*self.decide(self.entries))
        self.entries, self.held = [], 0

    def merge(self, records):
        """Add the counts of the records of other workers."""
        for record in records:
            record._decide()
            self._add(record.pairs, record.counts)

    def add_to(self, count: np.ndarray) -> None:
        """Add the counts to ``count`` ((n, n) int64, the counts above the bands)."""
        self._decide()
        np.add.at(count.reshape(-1), self.pairs, self.counts)


def _surrogate_key(seed: int, k: int) -> int:
    """The 64-bit key ``k`` (k = 0, 1, ...) of a test with seed ``seed``: output ``k + 1`` of a SplitMix64 stream
    started at ``seed``. The shifts take key ``v`` for variable ``v``, the block and random shuffles key ``k`` for
    surrogate ``k``. Two seeds share a key only if their difference is a multiple of
    0x9E3779B97F4A7C15 within the stream, so the seeds s and s + 1 share none."""
    z = (int(seed) + (int(k) + 1) * 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_LOW32 = np.uint64(0xFFFFFFFF)


def _stream_outputs(keys: np.ndarray, counters: np.ndarray) -> np.ndarray:
    """Output ``counters + 1`` of the SplitMix64 streams started at ``keys`` (uint64 arrays, wrapping arithmetic):
    the same function as _surrogate_key, vectorized."""
    with np.errstate(over='ignore'):
        z = keys + (counters + np.uint64(1)) * _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _bounded_draws(keys: np.ndarray, counters: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    """One unbiased draw in [0, r) from each stream (Lemire): the next output x, the high 64 bits of x * r, and a
    new output while the low 64 bits are below 2**64 mod r. ``counters`` (the outputs used) advance in place.
    Every range is below 2**32, so x * r is formed from two 32-bit halves of x in uint64."""
    r = np.asarray(ranges, dtype=np.uint64)
    with np.errstate(over='ignore'):
        threshold = (np.uint64(0) - r) % r                      # 2**64 mod r
        out = np.empty(r.shape, dtype=np.uint64)
        pending = np.arange(r.size)
        while pending.size:
            x = _stream_outputs(keys[pending], counters[pending])
            counters[pending] += np.uint64(1)
            rp = r[pending]
            a = (x >> np.uint64(32)) * rp
            b = (x & _LOW32) * rp
            low = (a << np.uint64(32)) + b
            high = (a >> np.uint64(32)) + (low < b).astype(np.uint64)
            accept = low >= threshold[pending]
            out[pending[accept]] = high[accept]
            pending = pending[~accept]
    return out


class _KeyStream:
    """The SplitMix64 stream started at a 64-bit key (output i, from 1, mixes key + i * 0x9E3779B97F4A7C15), read in
    order. The host draws of surrogate ``k`` of the block and random shuffles come from the stream of key ``k``."""

    device = torch.device('cpu')

    def __init__(self, key: int):
        self.key = np.uint64(key)
        self.position = 0

    def outputs(self, count: int) -> np.ndarray:
        """The next ``count`` outputs (uint64)."""
        counters = np.arange(self.position, self.position + count, dtype=np.uint64)
        self.position += count
        return _stream_outputs(np.full(count, self.key, dtype=np.uint64), counters)


def _surrogate_generator(seed: int, k: int) -> '_KeyStream':
    """The host stream of key ``k`` of the seed (_KeyStream). Every path draws the permutations of surrogate ``k`` of
    the block and random shuffles from it on the host and copies them to its device, so one seed gives the same
    surrogates on every device (the shifts: _shift_offsets)."""
    return _KeyStream(_surrogate_key(seed, k))


def _permutation_draw(n_vars: int, n: int, rng, device: torch.device) -> torch.Tensor:
    """(n_vars, n) permutations: the stable argsort of the next n_vars * n outputs of the stream ``rng`` (variable
    by variable, on the host), copied to ``device``."""
    if not isinstance(rng, _KeyStream):
        raise TypeError("the surrogate draws come from the host SplitMix64 stream of a key (_surrogate_generator)")
    keys = rng.outputs(n_vars * n).reshape(n_vars, n)
    return torch.from_numpy(np.argsort(keys, axis=1, kind='stable')).to(device)


def _block_shuffle_gpu(
    bin_arrs: torch.Tensor,
    block_length: int,
    rng: '_KeyStream',
) -> torch.Tensor:
    """Shuffle each variable's time axis in blocks of length ``block_length``.

    Each variable receives an independent block-order permutation. Marginal
    distribution is preserved exactly; short-range autocorrelation is
    preserved within blocks.

    Parameters
    ----------
    bin_arrs : (n_vars, T, K) int tensor on CUDA.
    block_length : int — block size.
    rng : _KeyStream — the host stream of the surrogate.

    Returns
    -------
    Tensor of same shape/dtype/device with time axis block-shuffled.
    """
    n_vars, T, K = bin_arrs.shape
    if block_length <= 1 or block_length >= T:
        return _random_shuffle_gpu(bin_arrs, rng)

    n_blocks = T // block_length
    t_trunc = n_blocks * block_length

    # Reshape: (n_vars, n_blocks, block_length, K)
    head = bin_arrs[:, :t_trunc].reshape(n_vars, n_blocks, block_length, K)
    perm = _permutation_draw(n_vars, n_blocks, rng, bin_arrs.device)
    idx = perm[:, :, None, None].expand(-1, -1, block_length, K)
    shuffled_head = torch.gather(head, 1, idx).reshape(n_vars, t_trunc, K)

    # Leave the tail untouched (fewer than block_length samples)
    if T > t_trunc:
        tail = bin_arrs[:, t_trunc:]
        return torch.cat([shuffled_head, tail], dim=1)
    return shuffled_head


def _random_shuffle_gpu(
    bin_arrs: torch.Tensor,
    rng: '_KeyStream',
) -> torch.Tensor:
    """Independent random permutation of time axis per variable."""
    n_vars, T, K = bin_arrs.shape
    perm = _permutation_draw(n_vars, T, rng, bin_arrs.device)
    idx = perm[:, :, None].expand(-1, -1, K)
    return torch.gather(bin_arrs, 1, idx)


def _shuffle_into(bin_arrs: torch.Tensor, out: torch.Tensor, shuffle_method: str, block_length: int,
                  rng: '_KeyStream') -> None:
    """_shuffle(bin_arrs, shuffle_method, block_length, rng) written into ``out`` (the shape of bin_arrs), by blocks of
    variables: the permutation of variable v is the stable argsort of the outputs [v n, (v + 1) n) of the stream (n
    time points or blocks), as _permutation_draw draws them, so the rows are those of _shuffle. A block takes as many
    variables as the host (16 bytes for each output: the outputs and their argsort) and the device (8 bytes for each
    output and its gathered rows) hold."""
    from tenex import _memory_plan
    if shuffle_method not in ('block', 'random'):
        raise ValueError(f"_shuffle draws the block and random shuffles; {shuffle_method!r} takes _shift_offsets")
    if not isinstance(rng, _KeyStream):
        raise TypeError("the surrogate draws come from the host SplitMix64 stream of a key (_surrogate_generator)")
    n_vars, T, K = bin_arrs.shape
    blocks = shuffle_method == 'block' and 1 < block_length < T
    width = T // block_length if blocks else T
    t_trunc = width * block_length if blocks else T
    per_variable = max(1, width)
    step = _memory_plan.items(n_vars, 16 * per_variable, _memory_plan.host_room())
    if bin_arrs.is_cuda:
        # (a tensor each: the int64 permutation of a variable, its gathered bins and their reshaped copy)
        step = min(step, _memory_plan.tensor_items(
            n_vars, (8 * per_variable, T * K * bin_arrs.element_size(), T * K * bin_arrs.element_size()),
            _memory_plan.device_room(bin_arrs.device), device=bin_arrs.device))
    if step >= n_vars:
        # every variable at once: the draw of _shuffle
        out.copy_(_shuffle(bin_arrs, shuffle_method, block_length, rng))
        return
    start = rng.position
    for v0 in range(0, n_vars, step):
        v1 = min(n_vars, v0 + step)
        counters = (np.uint64(start) + np.arange(v0 * width, v1 * width, dtype=np.uint64)).reshape(v1 - v0, width)
        keys = _stream_outputs(np.full(counters.shape, rng.key, dtype=np.uint64), counters)
        perm = torch.from_numpy(np.argsort(keys, axis=1, kind='stable')).to(bin_arrs.device)
        if blocks:
            head = bin_arrs[v0:v1, :t_trunc].reshape(v1 - v0, width, block_length, K)
            idx = perm[:, :, None, None].expand(-1, -1, block_length, K)
            out[v0:v1, :t_trunc].copy_(torch.gather(head, 1, idx).reshape(v1 - v0, t_trunc, K))
            if T > t_trunc:
                out[v0:v1, t_trunc:].copy_(bin_arrs[v0:v1, t_trunc:])
        else:
            out[v0:v1].copy_(torch.gather(bin_arrs[v0:v1], 1, perm[:, :, None].expand(-1, -1, K)))
        del perm, keys
    rng.position = start + n_vars * width


def _circular_guard(T: int) -> int:
    """The guard of the circular shift: g = max(1, ceil(T / 10)), in integers (the same value on every route)."""
    return max(1, -(-int(T) // 10))


# The default shift of the histogram surrogate test. Several series (segments) take the circular shift, whose
# surrogates draw a combination of offsets (_SeriesShuffle). One series takes the shift that is calibrated for its
# length and bins (_default_mirror): the mirrored window when the series is long for its bins, else the circular
# shift. Both take the pooled null with the symmetric guard (_SymmetricGuard).
_DEFAULT_SHUFFLE_SERIES = 'circular'
# The rule of _default_mirror, measured on independent series (white noise and AR(1) series with the coefficients 0.9
# and 0.99, 30 to 12,000 time points, the default binning and FSBQ and FSBW with fixed bins) and on independent smooth
# trajectories (the null design of the calibration, 500 to 10,000 cells, with the default and with fixed bins): the
# mirrored window when T >= _MIRROR_TIME_PER_BIN * b_max for the series length T (the columns of the bins) and the
# largest number of bins of a variable b_max, else the circular shift. The native pipeline applies the same rule
# (default_mirror in native_pipeline_cuda.cu).
_MIRROR_TIME_PER_BIN = 250


def _default_mirror(n_time: int, bin_max: int) -> bool:
    """The default shift of one series: True (the mirrored window) when n_time >= _MIRROR_TIME_PER_BIN * bin_max, False
    (the circular shift) otherwise. A mirrored window repeats part of the series, so its histogram TE is lower than
    that of the observed alignment when the series is short for its bins; a rotation joins the two ends of a long
    smooth series. Integers only: the same choice on every route."""
    return int(n_time) >= _MIRROR_TIME_PER_BIN * int(bin_max)


def default_shuffle(segments=None, n_time=None, bin_max=None) -> str:
    """The shuffle_method of a request that gives none: 'circular' for several series; for one series 'mirror' or
    'circular' by the series length ``n_time`` and the largest number of bins of a variable ``bin_max``
    (_default_mirror), 'mirror' while they are not known (the larger set of offsets, for the checks before the
    bins are read)."""
    if segments is not None:
        return _DEFAULT_SHUFFLE_SERIES
    if n_time is None or bin_max is None:
        return 'mirror'
    return 'mirror' if _default_mirror(n_time, bin_max) else 'circular'


def _shuffle_of(options, segments=None, n_time=None, bin_max=None) -> str:
    """The shuffle_method of the options of a request (a dict), or the default rule (default_shuffle) of its segments
    (``segments``, else options['segments']), series length and bins (``bin_max``, else options['b_max'])."""
    value = options.get('shuffle_method')
    if value is not None:
        return value
    return default_shuffle(options.get('segments') if segments is None else segments, n_time,
                           options.get('b_max') if bin_max is None else bin_max)


def _shift_offset_range(T: int, mirror: bool) -> tuple[int, int]:
    """[lo, hi] of the source offsets of a shift: [g, T - g] with the guard g = max(1, ceil(0.1 T)) for the circular
    shift ([1, T - 1] for very short series), [ceil(0.1 T), floor(1.9 T)] for the mirrored window."""
    if mirror:
        lo = max(1, int(np.ceil(0.1 * T)))
        return lo, max(lo, min(2 * T - 1, int(np.floor(1.9 * T))))
    lo = _circular_guard(T)
    hi = T - lo
    if hi < lo:
        lo, hi = 1, max(1, T - 1)
    return lo, hi


# The default n_surrogates=None: min(R, _DEFAULT_SURROGATES) for the circular and mirror shifts, every offset once
# (the exact rotation test) when a source has at most _DEFAULT_SURROGATES offsets, else that many distinct offsets
# drawn at random; _DEFAULT_SURROGATES for the block and random shuffles.
_DEFAULT_SURROGATES = 1000


def _resolve_surrogates(n_surrogates, T: int, shuffle_method: str, segments=None) -> int:
    """The surrogate count of a request: an integer is kept. None (the default) is min(R, 1000) for a shift with R
    offsets (the exact rotation test when R <= 1000) and 1000 for the block and random shuffles and for several
    series (``segments``, whose offsets are drawn for every series)."""
    if n_surrogates is not None:
        return int(n_surrogates)
    if shuffle_method in ('circular', 'mirror') and segments is None:
        lo, hi = _shift_offset_range(T, shuffle_method == 'mirror')
        return min(hi - lo + 1, _DEFAULT_SURROGATES)
    return _DEFAULT_SURROGATES


def _surrogates_used(n_surrogates: int, T: int, shuffle_method: str, segments=None) -> int:
    """The surrogates of a test: n_surrogates, or for a shift of one series the R = hi - lo + 1 source offsets when
    n_surrogates >= R (every offset once: the exact rotation test)."""
    if shuffle_method not in ('circular', 'mirror') or segments is not None:
        return n_surrogates
    lo, hi = _shift_offset_range(T, shuffle_method == 'mirror')
    return min(n_surrogates, hi - lo + 1)


def _partial_fisher_yates(keys: np.ndarray, size: int, n_used: int) -> np.ndarray:
    """(n, n_used) int64: for each stream of ``keys`` the first n_used values of the Fisher-Yates permutation of
    range(size) whose step i swaps positions i and j_i = i + (a draw in [0, size - i), _bounded_draws), in O(n_used)
    for each stream. Step i fixes position i, so out[i] is the value at j_i before step i: the value w_k stored at
    j_i by the latest earlier step k with j_k = j_i, or j_i itself. Step k stores the value at k before it: the w_m
    of the latest m < k with j_m = k, or k."""
    n = keys.size
    counters = np.zeros(n, dtype=np.uint64)
    j = np.empty((n, n_used), dtype=np.int64)
    for i in range(n_used):
        j[:, i] = i + _bounded_draws(keys, counters, np.full(n, size - i, dtype=np.uint64)).astype(np.int64)
    rows = np.arange(n)
    steps = np.arange(n_used, dtype=np.int64)
    # every draw (j_k, k) of a stream in one sorted key, the streams one after the other
    width = np.int64(size) * n_used + n_used
    order = np.argsort(j * n_used + steps[None, :], axis=1)
    sorted_j = np.take_along_axis(j, order, axis=1)
    flat = (np.take_along_axis(j * n_used + steps[None, :], order, axis=1) + rows[:, None] * width).reshape(-1)
    # prev: the latest earlier step with the same j
    same = np.zeros((n, n_used), dtype=bool)
    same[:, 1:] = sorted_j[:, 1:] == sorted_j[:, :-1]
    prev_sorted = np.where(same, np.concatenate([np.full((n, 1), -1), order[:, :-1]], axis=1), -1)
    prev = np.empty_like(prev_sorted)
    np.put_along_axis(prev, order, prev_sorted, axis=1)
    # q: the latest step m < k with j_m = k
    query = rows[:, None] * width + steps[None, :] * n_used + steps[None, :]
    at = np.searchsorted(flat, query.reshape(-1), side='left').reshape(n, n_used) - 1 - rows[:, None] * n_used
    valid = at >= 0
    at_c = np.clip(at, 0, n_used - 1)
    q = np.where(valid & (np.take_along_axis(sorted_j, at_c, axis=1) == steps[None, :]),
                 np.take_along_axis(order, at_c, axis=1), -1)
    w = np.empty((n, n_used), dtype=np.int64)
    for k in range(n_used):
        w[:, k] = np.where(q[:, k] >= 0, w[rows, np.maximum(q[:, k], 0)], k)
    return np.where(prev >= 0, w[rows[:, None], np.maximum(prev, 0)], j)


def _variable_keys(seed: int, n_vars: int) -> np.ndarray:
    """(n_vars,) uint64 keys of the variables: key v of the seed (_surrogate_key(seed, v))."""
    return _stream_outputs(np.full(n_vars, np.uint64(int(seed) & _MASK64), dtype=np.uint64),
                           np.arange(n_vars, dtype=np.uint64))


def _shift_offsets(seed: int, n_vars: int, T: int, mirror: bool, n_used: int) -> torch.Tensor:
    """(n_used, n_vars) int64 source offsets of a shift on the host. The offsets of variable v over the surrogates
    are distinct: lo plus the first n_used values of a Fisher-Yates permutation of range(R) drawn from the SplitMix64
    stream of key v of the seed (_partial_fisher_yates, O(n_used) for each variable). With n_used = R (every offset)
    surrogate k takes the offset lo + k for every variable, without a draw. The native test draws the same offsets,
    so one seed gives the same surrogates on every device and number of devices."""
    lo, hi = _shift_offset_range(T, mirror)
    size = hi - lo + 1
    if n_used >= size:
        return (lo + torch.arange(n_used, dtype=torch.int64))[:, None].expand(n_used, n_vars).contiguous()
    if size >= 1 << 32:
        raise ValueError(f"the shift has {size} offsets, more than the draws support (2**32 - 1)")
    keys = _variable_keys(seed, n_vars)
    values = np.empty((n_vars, n_used), dtype=np.int64)
    # a block of variables: as many as the available host memory holds with the temporaries of the draws (about
    # 128 bytes for each offset; 2^22 offsets where the available memory is unknown)
    from tenex._memory_plan import items
    rows = items(n_vars, 128 * n_used, _available_host_bytes(), unknown=max(1, (1 << 22) // n_used))
    for a in range(0, n_vars, rows):
        values[a:a + rows] = _partial_fisher_yates(keys[a:a + rows], size, n_used)
    return torch.from_numpy(np.ascontiguousarray(values.T + lo))


def _shift_index(s: torch.Tensor, T: int, mirror: bool, out: torch.Tensor | None = None) -> torch.Tensor:
    """(len(s), T) gather index for the offsets ``s``: ``(t + s) mod T`` for the circular shift, and for the mirror
    shift the window of length ``T`` at offset ``s`` of the mirrored series ``[x, reversed(x)]`` (period ``2 T``).
    One int64 block of len(s) x T, in ``out`` (int64, at least that size) when given: the steps after the sum work in
    place. The mirror index min(i, 2 T - 1 - i) of i = (t + s) mod 2 T is T - 1 - |2 i - (2 T - 1)| // 2."""
    t = torch.arange(T, device=s.device)
    if out is None:
        idx = t[None, :] + s[:, None]
    else:
        idx = torch.add(t[None, :], s[:, None], out=out.reshape(-1)[:len(s) * T].view(len(s), T))
    if not mirror:
        return idx.remainder_(T)
    idx.remainder_(2 * T)
    return idx.mul_(2).sub_(2 * T - 1).abs_().floor_divide_(2).neg_().add_(T - 1)


def _shift_rows(n_vars: int, T: int, K: int, max_index_bytes: int | None = None, device=None, held: int = 0) -> int:
    """The variables of a block of _shift_gather: the gather index of a block (rows x T int64) stays below
    ``max_index_bytes`` / K, or with ``max_index_bytes`` None takes as many rows as the memory available on
    ``device`` (the host for a CPU device) holds after ``held`` bytes of the same step still to come (2^28 / K index
    bytes where the available memory is unknown). The shifted bins do not depend on it."""
    if max_index_bytes is None:
        from tenex._memory_plan import fitting_items
        from tenex._memory_plan import items
        from tenex._memory_plan import room
        if device is not None and torch.device(device).type == 'cuda':
            # the int64 index of the rows and the int64 time points that _shift_index adds to the offsets, in the
            # segments of the PyTorch allocator, beside the bytes still to come
            return fitting_items(n_vars, lambda rows: (8 * int(T) * rows, 8 * int(T)), room(device),
                                 held_of=lambda rows: held, device=device)
        return items(n_vars, 8 * int(T), room('cpu' if device is None else device), held,
                     unknown=max(1, (1 << 28) // (8 * int(T) * int(K))))
    return min(int(n_vars), max(1, int(max_index_bytes) // (8 * int(T) * int(K))))


def _shift_gather(bin_arrs: torch.Tensor, s: torch.Tensor, mirror: bool,
                  max_index_bytes: int | None = None, out: torch.Tensor | None = None,
                  index: torch.Tensor | None = None) -> torch.Tensor:
    """Apply the shift with offsets ``s`` to every variable, a block of
    variables at a time, so that the int64 gather index stays below
    ``max_index_bytes`` (for 22,469 genes by 100,955 cells, the full index
    would take 17 GiB). The blocks share one index buffer of _shift_rows x T
    int64 (``index`` when given), and the shifted bins go to ``out`` when
    given (a contiguous tensor of the shape and type of ``bin_arrs``). With
    ``max_index_bytes`` None the blocks take the rows of ``index``, or as many
    rows as the available memory holds (_shift_rows)."""
    n_vars, T, K = bin_arrs.shape
    if out is None:
        out = torch.empty_like(bin_arrs)
    if max_index_bytes is None and index is not None:
        rows = min(int(n_vars), int(index.shape[0]))
    else:
        rows = _shift_rows(n_vars, T, K, max_index_bytes, bin_arrs.device)
    if index is None:
        index = torch.empty((rows, T), dtype=torch.int64, device=bin_arrs.device)
    for a in range(0, n_vars, rows):
        b = min(n_vars, a + rows)
        idx = _shift_index(s[a:b], T, mirror, index)
        torch.gather(bin_arrs[a:b], 1, idx[:, :, None].expand(-1, -1, K), out=out[a:b])
    return out


_PHILOX_M0, _PHILOX_M1 = 0xD2511F53, 0xCD9E8D57
_PHILOX_W0, _PHILOX_W1 = 0x9E3779B9, 0xBB67AE85
_LOW32_INT = 0xFFFFFFFF


def _philox_block(key: int, block: int, subsequence: torch.Tensor) -> tuple:
    """The four 32-bit outputs of Philox4x32-10 block ``block`` (counter (block low, block high, subsequence low,
    subsequence high), the key split into two 32-bit words, ten rounds) for every value of the int64 tensor
    ``subsequence`` (at most 2^63 - 1), as int64 tensors on its device: outputs 4 block to 4 block + 3 of the stream of
    the key at the subsequence (tenex/csrc/philox4x32.h). The 32 x 32-bit products run in int64, whose wrap-around
    keeps their 64 bits: the low word is the product and 2^32 - 1, the high word the arithmetic shift by 32 and
    2^32 - 1."""
    c0 = torch.full_like(subsequence, int(block) & _LOW32_INT)
    c1 = torch.full_like(subsequence, (int(block) >> 32) & _LOW32_INT)
    c2 = subsequence & _LOW32_INT
    c3 = subsequence >> 32
    k0, k1 = int(key) & _LOW32_INT, (int(key) >> 32) & _LOW32_INT
    for _ in range(10):
        p0 = c0 * _PHILOX_M0
        p1 = c2 * _PHILOX_M1
        c0, c1, c2, c3 = (((p1 >> 32) & _LOW32_INT) ^ c1 ^ k0, p1 & _LOW32_INT,
                          ((p0 >> 32) & _LOW32_INT) ^ c3 ^ k1, p0 & _LOW32_INT)
        k0, k1 = (k0 + _PHILOX_W0) & _LOW32_INT, (k1 + _PHILOX_W1) & _LOW32_INT
    return c0, c1, c2, c3


def _philox_first(key: int, subsequence: torch.Tensor) -> torch.Tensor:
    """The first 32-bit output of the Philox4x32-10 stream of the key at the subsequence for every value of the int64
    tensor ``subsequence`` (_philox_block)."""
    return _philox_block(key, 0, subsequence)[0]


class _SeriesShuffle:
    """The surrogates of a result of several series (``segments``, the first sample of each series): every source is
    shuffled within each series, and the lag pairs (t, t + tau) lie within one series, as in its TE.

    The TE of a surrogate is the TE over the lag L of the bins of the L lag pairs (the values at t in the columns 0
    to L - 1, the values at t + tau in the columns L to 2 L - 1): the observed bins of the pairs for the targets, and
    for the shuffled source the bins of all samples read at the shuffled positions of the pairs. ``bins`` holds the
    bins of all samples (n, W, K), W the samples (or the 2 n - 1 columns of a series of n samples of FSBW-I, whose
    midpoints between series stay in place).

    - circular: series g of variable v rotated by an offset of its rotations, drawn with the Philox4x32-10 stream of
      the key of surrogate k (_surrogate_key) at subsequence g * n_vars + v, as the segments of the Gaussian surrogate
      test draw it, so that at least one series of n samples that holds a lag pair is rotated by its guard
      max(1, ceil(n / 10)) or more from the observed alignment (the guard of _shift_offset_range, see offsets): a
      uniform draw of the combinations far from the observed alignment;
    - mirror: the window of the series length of the mirrored series [x, reversed(x)] of each series at an offset
      drawn the same way on the circle of twice the series length;
    - random: the samples of each series in the stable order of the outputs of the stream of key k (n_vars * W
      outputs, variable by variable), sorted within the series;
    - block: blocks of the block length of each series (min(max(2, isqrt(n - tau)), n // 2) of a series of n
      samples by default, a given ``block_length`` at most n // 2, at least 1) permuted within the series in the
      stable order of the outputs of the stream of key k (one output for each block, variable by variable), the
      tail of each series in place.
    With one series the random and the block shuffle are those of a single series (_random_shuffle_gpu,
    _block_shuffle_gpu)."""

    def __init__(self, segments, n_samples: int, bins_shape, tau: int, shuffle_method: str, block_length, seed: int):
        from tenex.transferentropy import _lag_pair_columns
        from tenex.transferentropy import _series_columns
        n_vars, width = int(bins_shape[0]), int(bins_shape[1])
        self.n_vars, self.width, self.tau, self.method, self.seed = n_vars, width, int(tau), shuffle_method, int(seed)
        first, end = _series_columns(np.asarray(segments, dtype=np.int64), int(n_samples), width)
        self.first, self.lengths = first, end - first
        self.past = _lag_pair_columns(segments, int(n_samples), width, self.tau)
        if self.past.size == 0:
            raise ValueError(f"tau={tau} leaves no lag pair: a lag pair lies within one series, and no series of the "
                             f"result is longer than tau")
        self.L = int(self.past.size)
        series = np.searchsorted(first, self.past, side='right') - 1          # the series of every pair column
        self.series_of_pair = series
        self.position = self.past - first[series]
        # the series of every column (a midpoint between two series of FSBW-I: a series of its own, kept in place)
        column_series = np.full(width, -1, dtype=np.int64)
        for g, (a, n) in enumerate(zip(first.tolist(), self.lengths.tolist())):
            column_series[a:a + n] = g
        outside = np.flatnonzero(column_series < 0)
        column_series[outside] = len(first) + np.arange(outside.size)
        self.column_series = column_series
        self.block_length = None
        if shuffle_method == 'block':
            if block_length is None:
                lengths = self.lengths - self.tau
                default = np.minimum(np.maximum(2, np.floor(np.sqrt(np.maximum(lengths, 0))).astype(np.int64)),
                                     self.lengths // 2)
                self.block_lengths = np.maximum(default, 1)
            else:
                # a given block length, at most half the length of a series (two blocks in every series)
                b = int(block_length)
                self.block_lengths = np.maximum(np.minimum(b, self.lengths // 2), 1)
                self.block_length = b
            self.block_counts = self.lengths // self.block_lengths
            self.block_first = np.concatenate([[0], np.cumsum(self.block_counts)[:-1]]).astype(np.int64)
        elif shuffle_method in ('circular', 'mirror'):
            # the period of the offsets of a series and its guard: the offsets of one series lie at the guard or more
            # from 0 on the circle of the period (_shift_offset_range)
            mirror = shuffle_method == 'mirror'
            self.period = self.lengths * (2 if mirror else 1)
            self.guard = np.array([_shift_offset_range(int(n), mirror)[0] for n in self.lengths.tolist()],
                                  dtype=np.int64)

    def pair_bins(self, bins: np.ndarray) -> np.ndarray:
        """The bins of the lag pairs (n, 2 L, K) of the bins of all samples."""
        return np.ascontiguousarray(np.concatenate((bins[:, self.past], bins[:, self.past + self.tau]), axis=1))

    def offsets(self, k: int, variables: torch.Tensor) -> torch.Tensor:
        """(len(variables), n_series) int64 offsets of surrogate k (circular and mirror) on the device of
        ``variables``: in draw j = 0, 1, ... the offset of variable v in series g is output j of the Philox stream of
        the key of surrogate k at subsequence g * n_vars + v, modulo the period of the series (its length, twice its
        length for the mirror); the first draw in which at least one series that holds a lag pair lies at its guard
        or more from the observed alignment is taken (a uniform draw of the combinations of offsets far from it)."""
        device = variables.device
        n_series = len(self.first)
        series = torch.arange(n_series, dtype=torch.int64, device=device)
        sub = series[None, :] * self.n_vars + variables[:, None]
        key = _surrogate_key(self.seed, k)
        period = torch.as_tensor(self.period, device=device)[None, :]
        guard = torch.as_tensor(self.guard, device=device)[None, :]
        counted = torch.as_tensor(self.lengths > self.tau, device=device)[None, :]
        out = torch.zeros_like(sub)
        pending = torch.ones(len(variables), dtype=torch.bool, device=device)
        draw = 0
        while bool(pending.any()):
            block = _philox_block(key, draw // 4, sub)[draw % 4]
            offset = torch.remainder(block, period)
            far = (torch.minimum(offset, period - offset) >= guard) & counted
            take = pending & far.any(dim=1)
            out[take] = offset[take]
            pending &= ~take
            draw += 1
        return out

    def _shuffled_columns(self, k: int, variables: np.ndarray) -> np.ndarray:
        """(len(variables), W) int64 host table of the random and block shuffles: column t of the surrogate series
        is column table[t] of the series."""
        n = len(variables)
        if self.method == 'random':
            keys = _KeyStream(_surrogate_key(self.seed, k))
            outputs = keys.outputs(self.n_vars * self.width).reshape(self.n_vars, self.width)[variables]
            groups = np.broadcast_to(self.column_series, outputs.shape)
            return np.lexsort((outputs, groups), axis=-1).astype(np.int64)
        n_blocks = int(self.block_counts.sum())
        keys = _KeyStream(_surrogate_key(self.seed, k))
        outputs = keys.outputs(self.n_vars * n_blocks).reshape(self.n_vars, n_blocks)[variables]
        groups = np.broadcast_to(np.repeat(np.arange(len(self.first)), self.block_counts), outputs.shape)
        order = np.lexsort((outputs, groups), axis=-1)                     # global block indices, series by series
        table = np.broadcast_to(np.arange(self.width, dtype=np.int64), (n, self.width)).copy()
        for g in range(len(self.first)):
            count = int(self.block_counts[g])
            if count == 0:
                continue
            b, a, f = int(self.block_lengths[g]), int(self.first[g]), int(self.block_first[g])
            local = order[:, f:f + count] - f                               # the block of each block position
            table[:, a:a + count * b] = (a + local[:, :, None] * b + np.arange(b)[None, None, :]).reshape(n, -1)
        return table

    def index(self, k: int, variables, device=None) -> torch.Tensor:
        """(len(variables), 2 L) int64 index of surrogate k into the bins of all samples: the shuffled positions of
        the pair columns t of every variable, then the columns t + tau (the future part of a source row, which no
        TE reads)."""
        variables_t = torch.as_tensor(np.asarray(variables, dtype=np.int64), device=device)
        past = torch.as_tensor(self.past, device=device)
        if self.method in ('circular', 'mirror'):
            offsets = self.offsets(k, variables_t)[:, torch.as_tensor(self.series_of_pair, device=device)]
            n = torch.as_tensor(self.lengths[self.series_of_pair], device=device)[None, :]
            start = torch.as_tensor(self.first[self.series_of_pair], device=device)[None, :]
            position = torch.as_tensor(self.position, device=device)[None, :] + offsets
            if self.method == 'circular':
                shifted = torch.remainder(position, n)
            else:
                position = torch.remainder(position, 2 * n)
                shifted = torch.where(position < n, position, 2 * n - 1 - position)
            columns = start + shifted
        else:
            table = torch.as_tensor(self._shuffled_columns(k, np.asarray(variables, dtype=np.int64)), device=device)
            columns = table[:, past]
        future = (past + self.tau)[None, :].expand(len(variables_t), -1)
        return torch.cat((columns, future), dim=1)

    def draw_into(self, samples: torch.Tensor, k: int, out: torch.Tensor, rows: int | None = None) -> torch.Tensor:
        """The bins of the lag pairs of surrogate k into ``out`` (n, 2 L, K): every variable read from ``samples``
        (the bins of all samples on the device of ``out``) at its shuffled positions, ``rows`` variables at a time
        (as many as the memory available on the device holds for their int64 index where None)."""
        n_vars, _, K = samples.shape
        if rows is None:
            from tenex._memory_plan import items
            from tenex._memory_plan import room
            from tenex._memory_plan import tensor_items
            if out.is_cuda:
                # (three int64 arrays of 2 L values of a variable, a tensor each)
                rows = tensor_items(n_vars, (16 * self.L,) * 3, room(out.device), device=out.device)
            else:
                rows = items(n_vars, 3 * 8 * 2 * self.L, room(out.device),
                             unknown=max(1, (1 << 26) // (16 * self.L)))
        for a in range(0, n_vars, rows):
            b = min(n_vars, a + rows)
            idx = self.index(k, np.arange(a, b), out.device)
            torch.gather(samples[a:b], 1, idx[:, :, None].expand(-1, -1, K), out=out[a:b])
        return out


def _shuffle(bin_arrs: torch.Tensor, shuffle_method: str, block_length: int,
             rng: '_KeyStream') -> torch.Tensor:
    """One surrogate of the block or random shuffle, drawn from the host stream ``rng`` of the surrogate. The
    circular and mirror shifts take the offsets of _shift_offsets (_shift_gather)."""
    if shuffle_method == 'block':
        return _block_shuffle_gpu(bin_arrs, block_length, rng)
    if shuffle_method == 'random':
        return _random_shuffle_gpu(bin_arrs, rng)
    raise ValueError(f"_shuffle draws the block and random shuffles; {shuffle_method!r} takes _shift_offsets")


def _build_block_perm(
    n_vars: int,
    T: int,
    L: int,
    shuffle_method: str,
    block_length: int,
    k_start: int,
    k_end: int,
    seed: int,
    device: torch.device,
    shift_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Build the ``(n_surrogates_chunk, n_vars, n_blocks)`` int32 permutation
    tensor that the fused surrogate kernel consumes.

    The draws match the loop exactly: for the block and random shuffles surrogate
    ``k`` is drawn on the host from ``_surrogate_generator(seed, k)``, so
    bit-for-bit agreement with ``_block_shuffle_gpu`` / ``_random_shuffle_gpu``
    is preserved. For the circular and mirror shifts surrogate ``k`` takes row
    ``k`` of ``shift_offsets`` (see :func:`_shift_offsets`).

    Returns ``(block_perm, effective_block_length, n_blocks)`` where the
    effective block length / n_blocks reflect the ``block_length > T`` → random
    fall-back inside ``_block_shuffle_gpu``.
    """
    if (shuffle_method in ('random', 'circular', 'mirror')
            or block_length <= 1 or block_length >= T):
        # _random_shuffle_gpu permutes over T (full time axis) using rand(n_vars, T).
        # A circular shift is also a permutation of single time points.
        eff_block_length = 1
        n_blocks = T
    else:
        eff_block_length = int(block_length)
        n_blocks = T // eff_block_length  # matches reshape in _block_shuffle_gpu

    n_chunk = k_end - k_start
    if shuffle_method in ('circular', 'mirror') and shift_offsets is None:
        shift_offsets = _shift_offsets(seed, n_vars, T, shuffle_method == 'mirror',
                                       _surrogates_used(k_end, T, shuffle_method))
    out = torch.empty(
        (n_chunk, n_vars, n_blocks), dtype=torch.int32, device=device,
    )
    for ki, k in enumerate(range(k_start, k_end)):
        if shuffle_method in ('circular', 'mirror'):
            out[ki].copy_(_shift_index(shift_offsets[k].to(device), T, shuffle_method == 'mirror').to(torch.int32))
            continue
        gen = _surrogate_generator(seed, k)
        if shuffle_method == 'random' or block_length <= 1 or block_length >= T:
            perm = _permutation_draw(n_vars, T, gen, device)
        else:
            perm = _permutation_draw(n_vars, n_blocks, gen, device)
        out[ki].copy_(perm.to(torch.int32))
    return out, eff_block_length, n_blocks


def _run_surrogate_chunk_fused(
    bin_cpu: torch.Tensor,
    observed_te: np.ndarray,
    device: torch.device,
    n_vars: int,
    b_max: int,
    tau: int,
    shuffle_method: str,
    block_length: int,
    k_start: int,
    k_end: int,
    seed: int,
    log_prefix: str = "",
    log_stride: int = 0,
    pair_offset: int = 0,
    n_pairs_local: int | None = None,
    perm_batch: int = 8,
    kernel_name: str = 'Full-SMEM',
    n_per_var_cpu: torch.Tensor | None = None,
    block_bins: int | None = None,
    shift_offsets: torch.Tensor | None = None,
    upper_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused-kernel variant of :func:`_run_surrogate_chunk`.

    Supports both Full-SMEM and Adaptive-SMEM fused kernels. Dispatch is
    controlled by ``kernel_name``. The Adaptive-SMEM path additionally needs
    ``n_per_var_cpu`` (forwarded to the CUDA kernel as an int32 device
    tensor). ``block_bins`` is the bin count that sets the ``Full-SMEM`` block
    (see :func:`_full_smem_block_bins`). Returns the two sums, ``count_ge``,
    the count at or above ``upper_te`` (the upper threshold of
    :func:`_count_band`, default the values of ``observed_te``), and the
    minimum and the maximum of the surrogate values of every pair (+inf and
    -inf outside the local pairs).
    """
    # bins of other types become int32 on the host, so that the device holds one copy of the bins
    if bin_cpu.dtype not in (torch.int8, torch.int16, torch.int32):
        bin_cpu = bin_cpu.to(torch.int32)
    bin_tensor = bin_cpu.to(device)
    T, K = bin_tensor.shape[1], bin_tensor.shape[2]
    L = T - tau

    obs_t = torch.as_tensor(observed_te, dtype=torch.float32, device=device)
    upper_t = torch.as_tensor(observed_te if upper_te is None else upper_te, dtype=torch.float32,
                              device=device).contiguous()
    count_upper = torch.zeros((n_vars, n_vars), dtype=torch.int32, device=device)
    count_upper_total = torch.zeros((n_vars, n_vars), dtype=torch.int32, device=device)
    extremes = torch.empty((2, n_vars, n_vars), dtype=torch.float32, device=device)
    extremes[0].fill_(float('inf'))
    extremes[1].fill_(float('-inf'))
    bounds = (upper_t, count_upper, extremes)

    if n_pairs_local is None:
        n_pairs_local = n_vars * (n_vars - 1) - pair_offset

    # Resolve kernel-specific compute callable.
    if kernel_name == 'Full-SMEM':
        from tenex.kernels.full_smem_surrogate_testing import compute_full_smem_surrogate_test

        def _compute(bin_t, perm_t, eff_bl, n_chunk, sums):
            return compute_full_smem_surrogate_test(
                bin_t, perm_t, obs_t, None,
                b_max=b_max, tau=tau,
                block_length=eff_bl,
                n_surrogates=n_chunk,
                pair_offset=pair_offset,
                n_pairs_local=n_pairs_local,
                sums=sums,
                block_bins=block_bins,
                bounds=bounds,
            )
    elif kernel_name == 'Adaptive-SMEM':
        if n_per_var_cpu is None:
            raise ValueError(
                "Adaptive-SMEM fused path requires ``n_per_var_cpu``"
            )
        from tenex.kernels.adaptive_smem_surrogate_testing import (
            compute_adaptive_smem_surrogate_test,
        )
        n_per_var_t = n_per_var_cpu.to(device).to(torch.int32)

        def _compute(bin_t, perm_t, eff_bl, n_chunk, sums):
            return compute_adaptive_smem_surrogate_test(
                bin_t, n_per_var_t, perm_t, obs_t,
                tau=tau,
                block_length=eff_bl,
                n_surrogates=n_chunk,
                pair_offset=pair_offset,
                n_pairs_local=n_pairs_local,
                sums=sums,
                bounds=bounds,
            )
    else:
        raise ValueError(
            f"fused surrogate dispatch does not support kernel {kernel_name!r}"
        )

    # The two sums are float64 and the kernel continues them from one sub-chunk to the next. Every pair adds its
    # surrogate values one after the other in double precision, in the order of the surrogates, which is the
    # accumulation of the loop path, so that the two paths give the same mean, spread and p-value.
    sum_te_total    = torch.zeros((n_vars, n_vars), dtype=torch.float64, device=device)
    sum_sq_te_total = torch.zeros((n_vars, n_vars), dtype=torch.float64, device=device)
    count_ge_total  = torch.zeros((n_vars, n_vars), dtype=torch.int32,   device=device)

    total = k_end - k_start
    # Batch surrogates into sub-chunks to cap ``block_perm`` memory
    # (n_chunk * n_vars * n_blocks * 4 bytes).
    for sub_start in range(k_start, k_end, perm_batch):
        sub_end = min(sub_start + perm_batch, k_end)
        block_perm, eff_bl, n_blocks = _build_block_perm(
            n_vars, T, L, shuffle_method, block_length,
            sub_start, sub_end, seed, device, shift_offsets,
        )
        n_chunk = sub_end - sub_start

        _, _, count_ge = _compute(bin_tensor, block_perm, eff_bl, n_chunk, (sum_te_total, sum_sq_te_total))
        count_ge_total  += count_ge
        count_upper_total += count_upper

        del block_perm
        if log_stride and (sub_start - k_start + n_chunk) // log_stride > (sub_start - k_start) // log_stride:
            done = sub_start - k_start + n_chunk
            vprint(f"[TENEX] surrogate_test: {log_prefix}{done}/{total}")

    # NOTE: the pair-free kernel never emits the diagonal (i, i); the
    # reference Python loop, by contrast, evaluates ``te_k >= observed_te``
    # over the full matrix and so increments count_ge[i, i] by 1 per
    # iteration (both sides are 0). The diagonal patch is applied by the
    # *caller* after cross-GPU reduction, not here, so multi-GPU fused
    # mode does not overcount by ``n_gpus``.
    sum_np    = sum_te_total.cpu().numpy()
    sum_sq_np = sum_sq_te_total.cpu().numpy()
    count_np  = count_ge_total.cpu().numpy()
    extremes_np = extremes.cpu().numpy()
    return sum_np, sum_sq_np, count_np, count_upper_total.cpu().numpy(), extremes_np[0], extremes_np[1]


def _run_surrogate_chunk(
    bin_cpu: torch.Tensor,
    n_per_var_cpu: torch.Tensor,
    observed_te: np.ndarray,
    device: torch.device,
    kernel,
    n_vars: int,
    b_max: int,
    tau: int,
    shuffle_method: str,
    block_length: int,
    k_start: int,
    k_end: int,
    seed: int,
    log_prefix: str = "",
    log_stride: int = 0,
    kernel_name: str | None = None,
    store_idx: np.ndarray | None = None,
    block_of_fused_kernel: bool = False,
    block_bins: int | None = None,
    shift_offsets: torch.Tensor | None = None,
    upper_te: np.ndarray | None = None,
    band_entries=None,
    series: '_SeriesShuffle | None' = None,
    targets: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Run surrogate iterations ``[k_start, k_end)`` on a single device.

    Each call generates shuffled copies, recomputes TE via the provided
    kernel, and accumulates streaming statistics locally. Returns the
    per-chunk (sum, sum_sq, count_ge) accumulators so callers can reduce
    across multiple device workers, and the stored surrogate TE (or None).

    When ``kernel_name`` is one of ``'Full-SMEM'`` / ``'Adaptive-SMEM'``
    the inner loop bypasses the existing ``.cpu().numpy()`` conversion
    in ``kernel.compute_pairfree`` and keeps entropies / accumulators on
    GPU — saving N D2H transfers and N CPU accumulator passes. For all
    other kernels it falls back to the CPU-accumulator path.

    Parameters
    ----------
    bin_cpu : (n, T, K) int tensor on CPU — transferred to ``device`` here.
    n_per_var_cpu : (n,) int tensor on CPU.
    observed_te : (n, n) values that ``count_ge`` compares each surrogate TE
        with (CPU): the lower threshold of the band of the Monte Carlo count
        (:func:`_count_band`).
    device : target CUDA device (or CPU for debugging).
    kernel : pairwise TE kernel (with ``compute_pairfree`` method).
    k_start, k_end : surrogate index range (half-open).
    seed : seed of the test; for the block and random shuffles surrogate ``k``
        is drawn on the host from ``_surrogate_generator(seed, k)`` (the key of
        surrogate k of the seed).
    shift_offsets : (n_surrogates_used, n) int64 host table of the source
        offsets of the circular and mirror shifts (:func:`_shift_offsets`);
        surrogate ``k`` takes row ``k``.
    log_prefix : optional string to tag progress prints (e.g. ``"gpu0 "``).
    log_stride : print every ``log_stride`` iterations; 0 disables.
    kernel_name : string name of the kernel. If ``'Full-SMEM'`` or
        ``'Adaptive-SMEM'``, the GPU-accumulator fast path is used.
    store_idx : optional (P,) int64 flat indices ``i * n + j`` of the pairs
        whose surrogate TE ``TE(i -> j)`` is kept. The fourth return value
        is then a ``(k_end - k_start, P)`` float32 array, one row for each
        surrogate in order.
    block_of_fused_kernel : the ``Full-SMEM`` kernel runs with the block of
        the fused kernel, which starts at 256 threads. The scaled_chi2 and
        the Monte Carlo test set it, so their surrogate TE values have the
        bits of the fused kernel on every series length. The pooled test
        keeps the block of ``compute()``.
    block_bins : the bin count that sets the ``Full-SMEM`` block (see
        :func:`_full_smem_block_bins`), ``None`` for ``b_max``.
    upper_te : (n, n) upper threshold of the band (:func:`_count_band`);
        the fifth return value counts the surrogate values at or above it
        (default: at or above ``observed_te``). The sixth and the seventh are
        the minimum and the maximum of the surrogate values of every pair.
    band_entries : a list or a :class:`_BandRecord` that receives
        ``(k, flat)`` for every surrogate ``k`` with values in the band, at
        or above ``observed_te`` and below ``upper_te``: ``flat`` holds the
        indices ``i * n + j`` of those pairs (for the exact count of these
        values, :func:`_exact_band_counts`).
    series : a :class:`_SeriesShuffle` for a result of several series:
        ``bin_cpu`` then holds the bins of the lag pairs, and surrogate ``k``
        reads every source from the bins of all samples (``series.samples``)
        at its positions shuffled within each series.
    targets : (t0, t1), the targets whose pairs this call computes (the GPU
        loop of 'Full-SMEM' and 'Adaptive-SMEM' only; None: every target).
        The other entries of the sums and counts are 0, of the minimum inf,
        of the maximum -inf, and the stored values of their pairs are not
        written.
    """
    if targets is not None and not (device.type == 'cuda' and kernel_name in ('Full-SMEM', 'Adaptive-SMEM')):
        raise ValueError("a range of targets needs the GPU loop of 'Full-SMEM' or 'Adaptive-SMEM'")
    # bins of other types become int32 on the host, so that the device holds one copy of the bins
    if bin_cpu.dtype not in (torch.int8, torch.int16, torch.int32):
        bin_cpu = bin_cpu.to(torch.int32)
    n_per_var_t = n_per_var_cpu.to(device).to(torch.int32)

    T = bin_cpu.shape[1]
    shift = shuffle_method in ('circular', 'mirror') and series is None
    if shift and shift_offsets is None:
        shift_offsets = _shift_offsets(seed, n_vars, T, shuffle_method == 'mirror',
                                       _surrogates_used(k_end, T, shuffle_method))
    samples = None
    if series is not None:
        samples = torch.as_tensor(series.samples)
        if samples.dtype not in (torch.int8, torch.int16, torch.int32):
            samples = samples.to(torch.int32)
        samples = samples.to(bin_cpu.dtype).to(device)

    def _draw(k):
        if series is not None:
            return series.draw_into(samples, k, torch.empty_like(bin_tensor))
        if shift:
            return _shift_gather(bin_tensor, shift_offsets[k].to(device), shuffle_method == 'mirror')
        return _shuffle(bin_tensor, shuffle_method, block_length, _surrogate_generator(seed, k))

    stored = None
    store_columns = None
    if store_idx is not None:
        if targets is not None:
            # (a range of targets holds the stored values of the pairs of its targets only: the columns of store_idx
            # whose target is in the range, in their order)
            store_targets = np.asarray(store_idx, dtype=np.int64) % n_vars
            store_columns = np.flatnonzero((store_targets >= int(targets[0])) & (store_targets < int(targets[1])))
            stored = np.empty((k_end - k_start, len(store_columns)), dtype=np.float32)
        else:
            stored = np.empty((k_end - k_start, len(store_idx)), dtype=np.float32)

    # Fast path: keep everything on GPU for supported kernels.
    use_gpu_accum = (
        device.type == 'cuda'
        and kernel_name in ('Full-SMEM', 'Adaptive-SMEM')
    )

    if not use_gpu_accum:
        bin_tensor = bin_cpu.to(device)
    else:
        # One buffer of 2 n rows for the loop: the observed bins, then the bins of the surrogate, which every
        # surrogate overwrites (the rows of the pairs (target, n + source) of source_shift), and one index buffer of
        # the shift. The tensors of the loop keep their sizes from one surrogate to the next.
        pair_bins = torch.empty((2 * n_vars,) + tuple(bin_cpu.shape[1:]), dtype=bin_cpu.dtype, device=device)
        pair_bins[:n_vars].copy_(bin_cpu)
        bin_tensor = pair_bins[:n_vars]
        shifted = pair_bins[n_vars:]
        # the index buffer takes the memory that the accumulators and the values of a surrogate leave
        # (_loop_held_sizes), in the segments of the PyTorch allocator
        from tenex._memory_plan import device_reserved_bytes
        loop_held = device_reserved_bytes(device, *_loop_held_sizes(n_vars, n_per_var_cpu))
        index = (torch.empty((_shift_rows(n_vars, T, bin_cpu.shape[2], None, device, loop_held), T),
                             dtype=torch.int64, device=device)
                 if shift else None)

        def _draw_into(k):
            if series is not None:
                series.draw_into(samples, k, shifted)
            elif shift:
                _shift_gather(bin_tensor, shift_offsets[k].to(device), shuffle_method == 'mirror', out=shifted,
                              index=index)
            else:
                _shuffle_into(bin_tensor, shifted, shuffle_method, block_length, _surrogate_generator(seed, k))

        smallest_block_size = 128
        if block_of_fused_kernel and kernel_name == 'Full-SMEM':
            from tenex.kernels.full_smem_surrogate_testing import SMALLEST_BLOCK_SIZE as smallest_block_size
        call_pairfree = _PairfreeTensorCall(
            kernel_name, bin_tensor, n_per_var_t, b_max, tau, n_vars,
            smallest_block_size=smallest_block_size, block_bins=block_bins,
        )
        block = _loop_target_block(n_vars, kernel_name, b_max, n_per_var_t, store_idx, device)
        if block < n_vars or targets is not None:
            return _run_target_blocks(call_pairfree, pair_bins, _draw_into, observed_te, upper_te, n_vars, block,
                                      k_start, k_end, store_idx, stored, band_entries, device, log_prefix, log_stride,
                                      targets=targets, store_columns=store_columns)
        obs_gpu = torch.as_tensor(
            observed_te, dtype=torch.float32, device=device,
        )
        # float64 accumulators on GPU for numerical stability when
        # n_surrogates is large. Peak memory: 3 * n^2 * 8 bytes.
        sum_gpu    = torch.zeros((n_vars, n_vars), dtype=torch.float64, device=device)
        sum_sq_gpu = torch.zeros((n_vars, n_vars), dtype=torch.float64, device=device)
        count_gpu  = torch.zeros((n_vars, n_vars), dtype=torch.int32,   device=device)
        upper_gpu = torch.as_tensor(observed_te if upper_te is None else upper_te, dtype=torch.float32,
                                    device=device)
        count_upper_gpu = torch.zeros((n_vars, n_vars), dtype=torch.int32, device=device)
        minimum_gpu = torch.full((n_vars, n_vars), float('inf'), dtype=torch.float32, device=device)
        maximum_gpu = torch.full((n_vars, n_vars), float('-inf'), dtype=torch.float32, device=device)
        store_gpu = (torch.as_tensor(store_idx, dtype=torch.int64, device=device)
                     if store_idx is not None else None)

        for k in range(k_start, k_end):
            _draw_into(k)

            ent_gpu = call_pairfree.source_shift(bin_tensor, shifted, pair_bins)
            te_k_gpu = _pairfree_to_matrix_gpu(ent_gpu, n_vars)
            te_k_d = te_k_gpu.to(torch.float64)

            sum_gpu    += te_k_d
            sum_sq_gpu += te_k_d * te_k_d
            count_gpu  += (te_k_gpu >= obs_gpu).to(torch.int32)
            count_upper_gpu += (te_k_gpu >= upper_gpu).to(torch.int32)
            if band_entries is not None:
                inside = torch.nonzero(((te_k_gpu >= obs_gpu) & (te_k_gpu < upper_gpu)).reshape(-1)).reshape(-1)
                if inside.numel():
                    band_entries.append((k, inside.cpu().numpy()))
            torch.minimum(minimum_gpu, te_k_gpu, out=minimum_gpu)
            torch.maximum(maximum_gpu, te_k_gpu, out=maximum_gpu)
            if store_gpu is not None:
                stored[k - k_start] = (te_k_gpu.reshape(-1).index_select(0, store_gpu)
                                       .cpu().numpy())

            if log_stride and (k + 1) % log_stride == 0:
                vprint(f"[TENEX] surrogate_test: {log_prefix}{k + 1}/{k_end}")
            # the values of this surrogate are released before the next one is drawn
            del ent_gpu, te_k_gpu, te_k_d

        return (
            sum_gpu.cpu().numpy(),
            sum_sq_gpu.cpu().numpy(),
            count_gpu.cpu().numpy(),
            stored,
            count_upper_gpu.cpu().numpy(),
            minimum_gpu.cpu().numpy(),
            maximum_gpu.cpu().numpy(),
        )

    # Fallback accumulator path for kernels without a GPU pair-free fast path: the bins of 2 n rows (observed, then
    # shifted) and the TE from each shifted source to its unshifted target, by matrix kernels (GEMM-B2) through
    # compute_matrix of the 2 n rows, and by the other kernels through the pairs (target, n + source). Each branch
    # returns [i, j] = TE(i -> j) to match observed_te.
    _is_matrix    = getattr(kernel, "is_matrix_kernel", False)
    _pair_counts = torch.cat([n_per_var_t, n_per_var_t])

    def _surrogate_te(bin_shuf):
        pair_bins = torch.cat([bin_tensor, bin_shuf], dim=0).contiguous()
        if _is_matrix:
            m = kernel.compute_matrix(pair_bins, 2 * n_vars, tau, device)
            m = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
            te = np.ascontiguousarray(m[:n_vars, n_vars:].T)       # [source, target]
            np.fill_diagonal(te, 0.0)
            return te
        ent = np.empty(n_vars * (n_vars - 1), dtype=np.float32)
        for t0, t1, pairs in _source_shift_pairs(n_vars, pair_bins.device,
                                                 pair_bytes=_kernel_pair_bytes(kernel_name, b_max, T, pair_bins.shape[2],
                                                                               tau)):
            part = kernel.compute_single_gpu(pair_bins, pairs, b_max, _pair_counts, tau, None, device)
            ent[t0 * (n_vars - 1):t1 * (n_vars - 1)] = (part.detach().cpu().numpy() if hasattr(part, "detach")
                                                        else np.asarray(part))
        return _pairfree_to_matrix(ent, n_vars)

    sum_surr    = np.zeros((n_vars, n_vars), dtype=np.float64)
    sum_sq_surr = np.zeros((n_vars, n_vars), dtype=np.float64)
    count_ge    = np.zeros((n_vars, n_vars), dtype=np.int32)
    upper = np.asarray(observed_te if upper_te is None else upper_te, dtype=np.float32)
    count_upper = np.zeros((n_vars, n_vars), dtype=np.int32)
    minimum = np.full((n_vars, n_vars), np.inf, dtype=np.float32)
    maximum = np.full((n_vars, n_vars), -np.inf, dtype=np.float32)

    for k in range(k_start, k_end):
        bin_shuf = _draw(k)

        te_k = _surrogate_te(bin_shuf)

        sum_surr    += te_k
        sum_sq_surr += te_k.astype(np.float64) ** 2
        count_ge    += (te_k >= observed_te).astype(np.int32)
        count_upper += (te_k >= upper).astype(np.int32)
        if band_entries is not None:
            inside = np.flatnonzero((te_k >= observed_te) & (te_k < upper))
            if inside.size:
                band_entries.append((k, inside))
        np.minimum(minimum, te_k, out=minimum)
        np.maximum(maximum, te_k, out=maximum)
        if stored is not None:
            stored[k - k_start] = np.asarray(te_k, dtype=np.float32).reshape(-1)[store_idx]

        if log_stride and (k + 1) % log_stride == 0:
            vprint(f"[TENEX] surrogate_test: {log_prefix}{k + 1}/{k_end}")

    return sum_surr, sum_sq_surr, count_ge, stored, count_upper, minimum, maximum


# The targets of a block of the loop (a test hook; None: planned from the device memory, _loop_target_block).
_LOOP_TARGET_BLOCK = None


def _launch_reserve(device, free=None) -> int:
    """The device memory that the plans of the native backend hold back from the free memory ``free`` of CUDA device
    ``device`` (read now when None): what kernel launches of the native extension may still add to the stack
    reservation of the device (its kernel_stack_growth, the launch reserve of its plans) and the part of the free
    memory that cudaMalloc never takes (unusable_free_bytes); 0 without the native extension. Both follow their own
    rules: a difference of two readings of the free memory would count what another process takes between them."""
    try:
        from tenex.native import _native_extension
        native = _native_extension()
        from tenex._device_calls import hold_pending
        hold_pending()                  # a memory plan takes the pending GPUs of its call
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
        growth = int(native.kernel_stack_growth(int(index)))
        if free is None:
            free = int(torch.cuda.mem_get_info(int(index))[0])
    except DeviceLeaseError:
        raise                               # a request of the GPUs that failed is never hidden
    except (ImportError, OSError, RuntimeError, AttributeError):
        return 0
    from tenex._memory_plan import unusable_free_bytes
    return max(0, growth) + unusable_free_bytes(int(free), int(index))


def _launch_room(device, room: int) -> int:
    """``room`` (bytes that this process can take on CUDA device ``device``, tenex._memory_plan) within the memory that
    the device keeps beside the local memory that kernel launches may still take there (_launch_reserve): the free
    memory and the cached segments of PyTorch that hold no tensor, less that local memory. The local memory comes out
    of the free memory of the device, not out of the memory fraction of the process (which bounds the PyTorch
    allocator only), so a room that the fraction bounds is not reduced by it."""
    with torch.cuda.device(torch.device(device)):
        from tenex._device_calls import hold_pending
        hold_pending()                  # a memory plan takes the pending GPUs of its call
        free = int(torch.cuda.mem_get_info()[0])
    # (one reading of the free memory, which the reserve is taken from)
    reserve = _launch_reserve(device, free)
    if reserve <= 0:
        return int(room)
    from tenex._memory_plan import device_room_parts
    return min(int(room), free + int(device_room_parts(device)[1]) - reserve)


def _loop_held_sizes(n_vars: int, n_per_var: torch.Tensor) -> tuple:
    """The device tensors (bytes) of the GPU loop of _run_surrogate_chunk beside its bins and its shift index: the
    float64 sums and sums of squares, the int32 counts, the float32 extremes and thresholds of every pair (40 n^2
    bytes), the pair-free values, the matrix of a surrogate, its float64 copy and square and the mask of a comparison
    (4 n (n - 1) + 21 n^2 bytes, see _loop_device_bytes), and the int32 target pair counts of the class execution of
    source_shift over the 2 n rows (2 sum of n_per_var^2 cells, the class_cells of _loop_device_bytes)."""
    n = int(n_vars)
    square = n * n
    counts = torch.as_tensor(n_per_var).detach().to('cpu', torch.int64).reshape(-1)
    class_cells = 2 * int((counts * counts).sum())
    return (8 * square, 8 * square, *(4 * square,) * 6, 4 * n * (n - 1), 4 * square, 8 * square, 8 * square, square,
            4 * class_cells)


def _loop_target_block(n_vars: int, kernel_name: str, b_max: int, n_per_var: torch.Tensor, store_idx, device) -> int:
    """The targets of a block of the loop on the device (the bins and the shift index already held): all n when the
    accumulators of every pair and the values of a surrogate fit the memory that the process can take on the device
    (40 n^2 bytes, the larger of the class execution of a surrogate, 4 n^2 + 4 n (n - 1) + 4 bytes for each target pair
    count of the 2 n rows, and of the matrix of its values, 4 n (n - 1) + 21 n^2, and 8 bytes for each stored pair),
    else as many targets as fit, each with its accumulators (40 n), its stored pairs (an index and a value, 12 bytes
    each), the source slots and the diagonal mask of the block and the buffers of a surrogate (34 n: the slots, the
    mask, the matrix row, its float64 copy and square and two masks), the values of a surrogate (4 (n - 1)) and the
    pairs of the pair-based kernel (_SHIFT_PAIR_BYTES, the kernel bytes and 8 bytes of values for each pair), each
    tensor above 1 MiB in whole granules of the allocator, in the memory left by the local memory of the launches. The
    blocks do not change the values (each pair adds its surrogates in order)."""
    if _LOOP_TARGET_BLOCK is not None:
        return max(1, min(n_vars, int(_LOOP_TARGET_BLOCK)))
    from tenex import _memory_plan
    n = int(n_vars)
    square = n * n
    off = n * (n - 1)
    counts = n_per_var.detach().to('cpu', torch.int64)
    class_cells = 2 * int((counts * counts).sum())
    stored_bytes = 8 * (0 if store_idx is None else len(store_idx))
    room = _launch_room(device, _memory_plan.device_room(device))
    # (every pair at once: the accumulators and the stored values beside the larger of the class execution of a
    # surrogate and the matrix of its values, each tensor in the segments of the allocator)
    accumulators = (8 * square, 8 * square) + (4 * square,) * 6 + (stored_bytes,)
    if all(_memory_plan.device_reserved_bytes(device, *accumulators, *step) <= room
           for step in ((4 * square, 4 * off, 4 * class_cells), (4 * off, 4 * square, 8 * square, 8 * square, square))):
        return n
    pair_bytes = _kernel_pair_bytes(kernel_name, b_max)
    stored_per_target = -(-(stored_bytes * 3 // 2) // max(1, n))

    from tenex.kernels import reserved_bytes

    def need(width):
        # the tensors of a block of `width` targets and of the launch of its pairs, in the segments of the allocator
        sizes = ([8 * width * n] * 5 + [4 * width * n] * 8 + [width * n] * 2 +
                 [4 * width * (n - 1), stored_per_target * width] + _shift_piece_sizes(width * (n - 1), pair_bytes))
        return reserved_bytes(*sizes, device=device)

    low, high = 1, n
    while low < high:
        middle = (low + high + 1) // 2
        if need(middle) <= room:
            low = middle
        else:
            high = middle - 1
    return low


def _run_target_blocks(call_pairfree, pair_bins, draw_into, observed_te, upper_te, n_vars, block, k_start, k_end,
                       store_idx, stored, band_entries, device, log_prefix, log_stride, targets=None,
                       store_columns=None):
    """The GPU loop of _run_surrogate_chunk for blocks of ``block`` targets (of the targets [t0, t1) of ``targets``,
    every target when None): for each block, every surrogate in order
    (the draw of all rows, then the TE of the pairs of the block's targets), with the accumulators of the block's pairs
    on the device; the values, sums and counts of every pair are those of the loop over all pairs (each pair adds its
    surrogates in the same order, in float64). The accumulators of a block are (targets, sources): column j of the
    (n, n) outputs is row j - t0 of its block. Returns the outputs of _run_surrogate_chunk."""
    n = n_vars
    sum_host = np.zeros((n, n), dtype=np.float64)
    sum_sq_host = np.zeros((n, n), dtype=np.float64)
    count_host = np.zeros((n, n), dtype=np.int32)
    count_upper_host = np.zeros((n, n), dtype=np.int32)
    minimum_host = np.full((n, n), np.inf, dtype=np.float32)
    maximum_host = np.full((n, n), -np.inf, dtype=np.float32)
    observed = np.asarray(observed_te, dtype=np.float32)
    upper = observed if upper_te is None else np.asarray(upper_te, dtype=np.float32)
    store_sources = store_targets = None
    if store_idx is not None:
        store_sources, store_targets = np.divmod(np.asarray(store_idx, dtype=np.int64), n)
    columns = torch.arange(n, device=device).view(1, n)
    first, last = (0, n) if targets is None else (int(targets[0]), int(targets[1]))
    for t0 in range(first, last, block):
        t1 = min(last, t0 + block)
        width = t1 - t0
        # the source slot of every (target, source) of the block (the gather of _pairfree_to_matrix_gpu) and the
        # diagonal mask, made before the buffers of the surrogates
        rows = torch.arange(t0, t1, device=device).view(width, 1)
        off_diag = (columns != rows).to(torch.float32)
        src_local = (columns - (columns > rows).to(torch.long)).clamp(min=0, max=n - 2).expand(width, n)
        del rows
        obs_gpu = torch.as_tensor(np.ascontiguousarray(observed[:, t0:t1].T), device=device)
        upper_gpu = torch.as_tensor(np.ascontiguousarray(upper[:, t0:t1].T), device=device)
        sum_gpu = torch.zeros((width, n), dtype=torch.float64, device=device)
        sum_sq_gpu = torch.zeros((width, n), dtype=torch.float64, device=device)
        count_gpu = torch.zeros((width, n), dtype=torch.int32, device=device)
        count_upper_gpu = torch.zeros((width, n), dtype=torch.int32, device=device)
        minimum_gpu = torch.full((width, n), float('inf'), dtype=torch.float32, device=device)
        maximum_gpu = torch.full((width, n), float('-inf'), dtype=torch.float32, device=device)
        # the buffers of a surrogate, reused by every surrogate of the block: its values in the pair-free order and as
        # the (targets, sources) matrix, the float64 copy and its square, and two masks (the arithmetic of the loop over
        # all pairs: the matrix times the diagonal mask, then the float64 sums and the counts)
        ent = torch.empty(width * (n - 1), dtype=torch.float32, device=device)
        te_k = torch.empty((width, n), dtype=torch.float32, device=device)
        te_k_d = torch.empty((width, n), dtype=torch.float64, device=device)
        square = torch.empty((width, n), dtype=torch.float64, device=device)
        at_or_above = torch.empty((width, n), dtype=torch.bool, device=device)
        below = torch.empty((width, n), dtype=torch.bool, device=device)
        stored_at = local = None
        if store_idx is not None:
            stored_at = np.flatnonzero((store_targets >= t0) & (store_targets < t1))
            local = torch.as_tensor((store_targets[stored_at] - t0) * n + store_sources[stored_at], device=device)
            # (the columns of ``stored``: those of store_idx, or with store_columns the positions among them)
            columns_of_block = stored_at if store_columns is None else np.searchsorted(store_columns, stored_at)
        for k in range(k_start, k_end):
            draw_into(k)
            call_pairfree.source_shift_targets(pair_bins, t0, t1, out=ent)
            torch.gather(ent.view(width, n - 1), 1, src_local, out=te_k)
            te_k.mul_(off_diag)
            te_k_d.copy_(te_k)
            sum_gpu += te_k_d
            torch.mul(te_k_d, te_k_d, out=square)
            sum_sq_gpu += square
            torch.ge(te_k, obs_gpu, out=at_or_above)
            count_gpu += at_or_above
            if band_entries is not None:
                torch.lt(te_k, upper_gpu, out=below)
                below.logical_and_(at_or_above)
                inside = torch.nonzero(below.reshape(-1)).reshape(-1)
                if inside.numel():
                    target, source = np.divmod(inside.cpu().numpy(), n)
                    band_entries.append((k, np.sort(source * n + target + t0)))
                del inside
            torch.ge(te_k, upper_gpu, out=at_or_above)
            count_upper_gpu += at_or_above
            torch.minimum(minimum_gpu, te_k, out=minimum_gpu)
            torch.maximum(maximum_gpu, te_k, out=maximum_gpu)
            if stored_at is not None and stored_at.size:
                stored[k - k_start, columns_of_block] = te_k.reshape(-1).index_select(0, local).cpu().numpy()
            if log_stride and t1 == last and (k + 1) % log_stride == 0:
                vprint(f"[TENEX] surrogate_test: {log_prefix}{k + 1}/{k_end}")
        sum_host[:, t0:t1] = sum_gpu.T.cpu().numpy()
        sum_sq_host[:, t0:t1] = sum_sq_gpu.T.cpu().numpy()
        count_host[:, t0:t1] = count_gpu.T.cpu().numpy()
        count_upper_host[:, t0:t1] = count_upper_gpu.T.cpu().numpy()
        minimum_host[:, t0:t1] = minimum_gpu.T.cpu().numpy()
        maximum_host[:, t0:t1] = maximum_gpu.T.cpu().numpy()
        del sum_gpu, sum_sq_gpu, count_gpu, count_upper_gpu, minimum_gpu, maximum_gpu, obs_gpu, upper_gpu
        del ent, te_k, te_k_d, square, at_or_above, below, off_diag, src_local, local
    return sum_host, sum_sq_host, count_host, stored, count_upper_host, minimum_host, maximum_host


def _bh_selected(p_values: np.ndarray, fdr: float, device) -> np.ndarray:
    """The tested pairs that Benjamini-Hochberg selects at level ``fdr`` (in (0, 1]): adjusted p-value (bh_fdr_gpu)
    below the level. On the device when its 56 bytes for each p-value fit the memory that the process can take there,
    else on the host from the order of the p-values: with v_k = (p_(k) m) / k in float64 (the arithmetic of
    bh_fdr_gpu), the adjusted value of rank k is below the level exactly when some v_j with j >= k is (NaN never), so
    the selection is the K smallest p-values for the largest such K (tied p-values share their side of K); the v_k
    are computed in chunks that the available host memory holds."""
    from tenex import _memory_plan
    m = int(p_values.size)
    place = torch.device(device)
    if m == 0:
        return np.zeros(0, dtype=bool)
    # (on the device: the p-values and the blocks of bh_fdr_gpu, bh_device_need)
    from tenex.inference import bh_device_need
    if place.type != 'cuda' or _memory_plan.device_reserved_bytes(place, 4 * m) + bh_device_need(m, place) <= \
            _memory_plan.device_room(place):
        return bh_fdr_gpu(torch.from_numpy(p_values).to(place), fdr).cpu().numpy() < fdr
    order = np.argsort(p_values, kind='stable')
    chunk = _memory_plan.items(m, 32, _memory_plan.host_room())
    last = 0
    for a in range(0, m, chunk):
        b = min(m, a + chunk)
        v = (p_values[order[a:b]].astype(np.float64) * float(m)) / np.arange(a + 1, b + 1, dtype=np.float64)
        hit = np.flatnonzero(v < fdr)
        if hit.size:
            last = a + int(hit[-1]) + 1
    selected = np.zeros(m, dtype=bool)
    selected[order[:last]] = True
    return selected


def _bin_sparsity(bin_data: np.ndarray, row_chunk: int | None = None) -> np.ndarray:
    """Fraction of time points outside the most frequent bin of each variable.

    For a zero-inflated gene, the most frequent bin holds the zeros, so this
    is close to its detection rate. Time shifts and permutations leave it
    unchanged, which makes it a valid stratification key for the pooled null.
    The rows are counted in blocks of ``row_chunk`` rows (by default as many
    as the available host memory holds, 16 bytes per value of a row: its
    int64 copy and its flat index; every row when the memory is unknown);
    the counts are integers, so the blocks do not change the values.
    """
    from tenex import _memory_plan
    bins = bin_data[:, :, 0] if bin_data.ndim == 3 else bin_data
    n, T = bins.shape
    n_bins = int(bins.max()) + 1 if bins.size else 1
    if row_chunk is None:
        row_chunk = _memory_plan.items(n, 16 * max(1, T) + 8 * n_bins, _memory_plan.host_room())
    row_chunk = max(1, int(row_chunk))
    out = np.empty(n, dtype=np.float64)
    for a in range(0, n, row_chunk):
        blk = np.asarray(bins[a:a + row_chunk], dtype=np.int64)
        r = blk.shape[0]
        flat = (blk + (np.arange(r, dtype=np.int64) * n_bins)[:, None]).ravel()
        counts = np.bincount(flat, minlength=r * n_bins).reshape(r, n_bins)
        out[a:a + r] = 1.0 - counts.max(axis=1) / T
    return out


def _strata_key(strata_key, bin_data, n_vars: int) -> np.ndarray:
    """The stratification key of every variable: strata_key, or the bin sparsity."""
    if strata_key is None:
        return _bin_sparsity(bin_data)
    key = np.asarray(strata_key, dtype=np.float64)
    if key.shape != (n_vars,):
        raise ValueError(
            f"strata_key must have one value per variable, shape "
            f"({n_vars},), got {key.shape}"
        )
    return key


def _strata_edges(key: np.ndarray, src: np.ndarray, tgt: np.ndarray, n_strata: int) -> np.ndarray:
    """Quantiles of min(key[src], key[tgt]) over the pairs, the edges of the strata."""
    return np.quantile(np.minimum(key[src], key[tgt]), np.linspace(0.0, 1.0, n_strata + 1))


def _strata_edges_of_mask(key: np.ndarray, mask: np.ndarray, n_strata: int) -> np.ndarray:
    """_strata_edges of the pairs (i, j) with mask[i, j], without their indices: min(key[i], key[j]) of the pairs
    filled in blocks of rows, then the quantiles of that array taken in place. The quantiles depend only on the
    values (not on their order), so the edges equal those of _strata_edges."""
    n = mask.shape[0]
    minima = np.empty(int(np.count_nonzero(mask)), dtype=np.float64)
    # rows of a block: the float64 minima of a row and the selected copy (16 n bytes) in the available host memory
    from tenex._memory_plan import items
    rows = items(n, 16 * max(n, 1), _available_host_bytes(), unknown=max(1, (1 << 22) // max(n, 1)))
    at = 0
    for a in range(0, n, rows):
        block = np.minimum(key[a:a + rows, None], key[None, :])[mask[a:a + rows]]
        minima[at:at + len(block)] = block
        at += len(block)
    return np.quantile(minima, np.linspace(0.0, 1.0, n_strata + 1), overwrite_input=True)


def _pair_strata(key: np.ndarray, src: np.ndarray, tgt: np.ndarray,
                 n_strata: int) -> np.ndarray:
    """Stratum label of each pair, from quantiles of min(key[src], key[tgt])."""
    k = np.minimum(key[src], key[tgt])
    edges = _strata_edges(key, src, tgt, n_strata)
    return np.clip(np.searchsorted(edges, k, side='right') - 1, 0, n_strata - 1)


# The extreme tail of the pooled null. A pair whose standardized TE lies above every value of the pool of its stratum
# gets the p-value of an exponential tail fitted to the largest values of that pool, at least _TAIL_EXCEEDANCES of them
# (Knijnenburg et al., Bioinformatics 25:i161, 2009, fit the tail beyond the permutation values to their 250 largest
# values). The pool values from 0 on are counted in cells of width 1 / _TAIL_GRID, a power of two, so that every route
# puts every value in the same cell; values from _TAIL_CELLS / _TAIL_GRID = 256 on share the last cell.
_TAIL_EXCEEDANCES = 250
_TAIL_GRID = 16
_TAIL_CELLS = 4096
# The smallest p-value of the tail: the smallest positive float32 (as for the scaled_chi2 p-value), so that a stored
# p-value is never 0.
_TAIL_SMALLEST = _SMALLEST_P
# The largest n_strata. The native test keeps the tail cells of every stratum (_TAIL_CELLS + 1 counters of 8 bytes,
# 32 KiB) on the device and on the host whether the stratum holds pairs or not, so 1024 strata take 32 MiB on each.
_MAX_STRATA = 1024


def _tail_counts(values: torch.Tensor) -> torch.Tensor:
    """Counts of the pool values from 0 on in the cells of the tail grid (int64, _TAIL_CELLS + 1 cells)."""
    kept = values[values >= 0]
    cells = torch.clamp(torch.floor(kept * _TAIL_GRID), max=_TAIL_CELLS).to(torch.int64)
    return torch.bincount(cells, minlength=_TAIL_CELLS + 1)


def _tail_p_values(z: np.ndarray, counts, n_pool: int) -> np.ndarray:
    """p-values of the statistics ``z``, each above every value of a pool of ``n_pool`` values with tail cell counts
    ``counts``: min(1 / (1 + n_pool), max(m, c / (1 + n_pool) * exp(-(z - u) / e))), with m the smallest positive
    float32. u is the highest grid point with at least _TAIL_EXCEEDANCES pool values at or above it, c their number
    and e their mean excess over u, with every value at the middle of its cell. Without such a point, or with pool
    values from 256 on, the p-values stay 1 / (1 + n_pool). The arithmetic is that of the native routes: the same
    operations in the same order, with the fixed exp of gaussian_te_fixed_math.h (through the binding fixed_math of
    the CPU Gaussian extension), so every route gives the same bits on every host."""
    from tenex import gaussian_te
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    floor_p = 1.0 / (1.0 + float(n_pool))
    at_or_above = np.cumsum(counts[::-1])[::-1]
    if counts[-1] > 0 or at_or_above[0] < _TAIL_EXCEEDANCES:
        return np.full(len(z), floor_p)
    t = int(np.flatnonzero(at_or_above >= _TAIL_EXCEEDANCES)[-1])
    c = int(at_or_above[t])
    rest = int(at_or_above[t + 1:].sum())
    scale = float(c + 2 * rest) / (2.0 * _TAIL_GRID * float(c))
    u = float(t) / _TAIL_GRID
    lead = float(c) / (1.0 + float(n_pool))
    argument = -(np.asarray(z, dtype=np.float64).reshape(-1) - u) / scale
    fitted = lead * gaussian_te._module(False).fixed_math('exp', torch.from_numpy(np.ascontiguousarray(argument))).numpy()
    return np.minimum(floor_p, np.maximum(_TAIL_SMALLEST, fitted))


# The queries of a window of the pooled p-values on the device (a test hook; None: planned, _pooled_query_window).
_POOLED_QUERY_WINDOW = None


def _pooled_query_window(queries: int, n_used: int, device, guarded: bool = False) -> int:
    """The valid queries that the device holds at once in _pooled_p_values (_query_sizes: the float64 observed z,
    their sort, and the counter): all of them when they fit the memory available now beside a step of the pooled
    values of one pair (_rank_phases, which takes the memory left), else as many as fit beside it, at least one, in
    the free blocks of the held segments and the new segments of the room (_placed_device_items). Each window streams
    the pooled values of every pair again, so the windows take the memory before the steps."""
    if _POOLED_QUERY_WINDOW is not None:
        return max(1, int(_POOLED_QUERY_WINDOW))
    queries = max(1, int(queries))
    if torch.device(device).type != 'cuda':
        return queries
    # the queries of a window and every phase of a step of one pair, held at one time, placed in the free blocks of
    # the held segments first (_placed_device_items): the small tensors of both share the segments of the small pool
    return _placed_device_items(queries, lambda window: tuple(_query_sizes(window) + phase for phase in
                                                              _rank_phases(n_used, 1, guarded, window)), device)


def _scaled_chi2_p_values(observed_te, mean_surr, std_surr, n_surrogates: int) -> np.ndarray:
    """(n, n) float32 p-values of p_method='scaled_chi2': the surrogate TE of a pair taken as a scaled chi-square
    variable a * chi2(d), d = 2 m^2 / v from the mean m and the sample variance v (std_surr squared) of its
    surrogates (moment matching), and the p-value the upper tail of the F distribution with (d, d S) degrees of
    freedom at observed / m for S surrogates (the scale a = m / d is estimated from the S surrogates). A pair with
    m <= 0 or v = 0 has no fit and gets 1, an observed TE at or below 0 gets 1, and a p-value below the float32 range
    is the smallest positive float32. The moments are the float32 values of the result (the same on every path), and
    scipy evaluates the F tail in float64."""
    from scipy.special import fdtrc
    mean = np.asarray(mean_surr, dtype=np.float64)
    variance = np.asarray(std_surr, dtype=np.float64) ** 2
    fitted = (mean > 0) & (variance > 0)
    dof = 2.0 * mean[fitted] ** 2 / variance[fitted]
    ratio = np.maximum(np.asarray(observed_te, dtype=np.float64)[fitted], 0.0) / mean[fitted]
    p = np.ones(mean.shape, dtype=np.float64)
    p[fitted] = fdtrc(dof, dof * float(n_surrogates), ratio)
    p[~np.isfinite(p)] = 1.0
    return np.maximum(p, _SMALLEST_P).astype(np.float32)


class _SymmetricGuard:
    """The symmetric guard of the pooled null of a shift of one series.

    Every surrogate of the circular and the mirror shift lies at least g = min(lo, P - hi) from the observed alignment
    on the circle of the offsets (period P: T for the circular shift, 2 T for the mirror; [lo, hi] the offsets of
    _shift_offset_range). The observed TE of a pair is standardized with its N surrogates, all at g or more from it.
    Surrogate k is standardized in the same way: with the alignments at g or more from its own offset s_k, the
    observed one and the other surrogates of the pair. The surrogates within g of s_k (its window W_k, k included)
    are left out. Without this, each surrogate would be standardized with neighbors that lie close to it while the
    observed value never is, and on series whose correlation length is a sizable share of T the observed value would
    look extreme (docs/inference.md, Long correlation lengths).

    Arithmetic of every route (float64, operations in this order): m and q = sum (v_l - m)^2 the moments of the pooled
    null, c_l = v_l - m, E = c_0 + c_1 + ... + c_{N-1} in surrogate order, d = o - m with o the observed TE,
    F = E + d and G = q + d * d (one pair), A_k and B_k the sums of c_l and c_l * c_l over W_k in the order of the
    offsets on the circle (from the first offset of the window), n_k = N - |W_k| + 1, s1 = F - A_k, s2 = G - B_k,
    mean = s1 / n_k, var = max((s2 - s1 * mean) / (n_k - 1), 0), z_k = (c_k - mean) / sqrt(var) when n_k >= 2 and
    var > 0, else 0. The pooled value is the float32 of z_k. A pair above every pooled value of its stratum gets
    p = 1 / (1 + M) (no tail beyond the pool)."""

    def __init__(self, offsets, period: int, guard: int):
        off = np.asarray(offsets.cpu() if isinstance(offsets, torch.Tensor) else offsets, dtype=np.int64)
        self.N = int(off.shape[0])
        self.period = int(period)
        self.guard = int(guard)
        N, P, g = self.N, self.period, self.guard
        o = torch.as_tensor(np.ascontiguousarray(off.T))                         # (n_vars, N)
        order = torch.argsort(o, dim=1, stable=True)
        so = torch.gather(o, 1, order)
        ext = torch.cat([so - P, so, so + P], dim=1).contiguous()                # (n_vars, 3 N), ascending
        first = torch.searchsorted(ext, so - g, right=True)                      # first offset above s - g
        end = torch.searchsorted(ext, so + g, right=False)                       # first offset at s + g or above
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(N, dtype=order.dtype).expand_as(order))
        # by surrogate index: the sorted position of the first offset of its window and the size of the window
        self.order = order.to(torch.int64)
        self.start = torch.gather(torch.remainder(first, N), 1, rank).to(torch.int64)
        self.length = torch.gather(end - first, 1, rank).to(torch.int64)
        # the device copy of the rows of the tables (keep_on): (device, row of each variable, (3, rows, N) int32)
        self._resident = None

    def tables(self) -> torch.Tensor:
        """(3, n_vars, N) int64 CPU tensor: the surrogate at every sorted position, then for every surrogate the
        sorted position of the first offset of its window and the size of the window (the tables of the native
        routes)."""
        return torch.stack([self.order, self.start, self.length]).contiguous()

    def resident_bytes(self, n_rows: int) -> int:
        """The device bytes of keep_on for ``n_rows`` variables: the three tables of their rows as int32 (12 N bytes
        for each row) and the row of every variable (8 bytes each)."""
        return int(sum(self.resident_sizes(n_rows)))

    def resident_sizes(self, n_rows: int) -> tuple:
        """resident_bytes by tensor, in the order of keep_on: the row of every variable, the tables of the rows."""
        return 8 * int(self.order.shape[0]), 12 * int(n_rows) * self.N

    def keep_on(self, device, variables) -> None:
        """Keep the table rows of ``variables`` (variable indices) on ``device`` for the calls of ``values`` there,
        which then gather the rows of their sources on the device instead of copying them from the host (the same
        values; the offsets of a window fit int32, N < 2**31)."""
        device = torch.empty(0, device=device).device                  # the device with its index
        variables = torch.as_tensor(np.unique(np.asarray(variables, dtype=np.int64)))
        self.release()
        row_of = torch.full((int(self.order.shape[0]),), -1, dtype=torch.int64)
        row_of[variables] = torch.arange(len(variables), dtype=torch.int64)
        rows = torch.stack([self.order[variables], self.start[variables], self.length[variables]]).to(torch.int32)
        self._resident = (device, row_of.to(device), rows.to(device))

    def release(self) -> None:
        """Drop the device copy of keep_on."""
        self._resident = None

    def _rows(self, which: int, sources: torch.Tensor, device) -> torch.Tensor:
        """(c, N) rows of table ``which`` (0: order, 1: start, 2: length) for the ``sources`` of c pairs on
        ``device``: gathered from the device copy of keep_on when it is there, else from the host tables. Order and
        start come back as int64 (gather indices), the lengths as int32."""
        if self._resident is not None and self._resident[0] == device:
            _, row_of, rows = self._resident
            out = rows[which][row_of[sources.to(device)]]
        else:
            out = getattr(self, ('order', 'start', 'length')[which])[sources.cpu()].to(device)
        return out.to(torch.int32 if which == 2 else torch.int64)

    def values(self, s: torch.Tensor, mu: torch.Tensor, ss: torch.Tensor, obs: torch.Tensor,
               sources: torch.Tensor) -> torch.Tensor:
        """The float32 pooled values (N, c) of the columns of ``s`` (N surrogates x c pairs, float64) with their
        moments ``mu`` and ``ss``, observed TE ``obs`` (float64) and source indices ``sources`` (int64), as float64.

        The arithmetic of the class docstring, operation by operation, with the temporaries of _rank_phases:
        c = s - mu, its copy in the sorted order of the offsets, the window index, the value of a step, A and B
        (8 N bytes each), the window lengths (4 N) and the mask of a step (N); the later steps work in place."""
        N = self.N
        dev = s.device
        c = s - mu
        E = c[0].clone()
        for i in range(1, N):
            E += c[i]
        # c in the sorted order of the offsets of the source of each column: cs[p, j] = c[order[j, p], j]
        order = self._rows(0, sources, dev)                                      # (c, N)
        cs = torch.gather(c, 0, order.T)
        del order
        # index[k, j]: the sorted position of step t of the window of surrogate k, (start + t) mod N
        index = self._rows(1, sources, dev).T                                    # (N, c)
        length = self._rows(2, sources, dev)                                     # (c, N)
        # the steps of the longest window, from the contiguous rows (the maximum of the transposed view would copy
        # them)
        steps = int(length.max()) if length.numel() else 0
        length = length.T
        A = torch.zeros_like(c)
        B = torch.zeros_like(c)
        value = torch.empty_like(c)
        outside = torch.empty(c.shape, dtype=torch.bool, device=dev)
        for t in range(steps):
            if t:
                index.add_(1).remainder_(N)
            torch.gather(cs, 0, index, out=value)                                 # surrogate at step t of W_k
            torch.le(length, t, out=outside)
            # (a value outside the window adds +0: A and B stay as they are, as with A + where(inside, value, 0))
            value.masked_fill_(outside, 0.0)
            A.add_(value)
            B.add_(value.mul_(value))
        del cs, index, value, outside
        d = obs - mu
        F = E + d
        G = ss + d * d
        n_k = (N + 1 - length).to(c.dtype)
        del length
        s1 = A.neg_().add_(F)                                                    # F - A
        s2 = B.neg_().add_(G)                                                    # G - B
        mean = s1 / n_k
        n_k.sub_(1.0)                                                            # n_k - 1
        # sd = sqrt(max((s2 - s1 * mean) / (n_k - 1), 0))
        sd = s2.sub_(s1.mul_(mean)).div_(n_k).clamp_(min=0.0).sqrt_()
        del s1
        keep = n_k >= 1.0                                                        # n_k >= 2
        positive = sd > 0
        keep &= positive
        sd.masked_fill_(positive.logical_not_(), 1.0)
        c.sub_(mean).div_(sd).masked_fill_(keep.logical_not_(), 0.0)
        del mean, sd, n_k, keep, positive
        return c.copy_(c.to(torch.float32))


def _guard_distance(T: int, shuffle_method: str) -> tuple[int, int]:
    """(period, g) of the symmetric guard of a shift of one series: the circle of the offsets (T for the circular
    shift, 2 T for the mirror) and the least distance of an offset of _shift_offset_range from the observed alignment,
    g = min(lo, period - hi)."""
    mirror = shuffle_method == 'mirror'
    lo, hi = _shift_offset_range(T, mirror)
    period = 2 * T if mirror else T
    return period, max(1, min(lo, period - hi))


def _pooled_p_values(
    observed: np.ndarray,
    surrogates: np.ndarray,
    strata: np.ndarray,
    min_distinct: int = 10,
    pair_chunk: int | None = None,
    device: torch.device | None = None,
    guard: '_SymmetricGuard | None' = None,
    sources: np.ndarray | None = None,
) -> np.ndarray:
    """Pooled empirical p-values (see the module docstring).

    Parameters
    ----------
    observed : (P,) observed TE of the tested pairs.
    surrogates : (N, P) surrogate TE of the same pairs.
    strata : (P,) integer stratum of each pair.
    min_distinct : pairs whose surrogates take fewer distinct values, or
        have zero spread, cannot be standardized and get ``p = 1``.
    pair_chunk : pairs processed at once, to bound the temporaries (None: as
        many as the memory available on ``device`` holds in every phase of a
        chunk of the moments, _moment_phases, and of a step of the pooled
        values, _rank_phases; the p-values do not depend on it).
    device : where the moments and the counts are computed (default: CPU).
    guard, sources : the symmetric guard of a shift of one series (_SymmetricGuard) and the source index of every
        tested pair; the pooled values are then those of _SymmetricGuard.values and a pair above every pooled value
        of its stratum gets 1 / (1 + M). None: each surrogate standardized with the other N - 1 (leave one out).

    Returns
    -------
    (P,) float64 p-values.

    The float64 moments add the surrogates in their order, and the pooled
    counts are exact: each pooled value adds one to the observed values at or
    below it (the observed values sorted once per stratum), so the pool is
    never sorted or held whole. A pair above every pooled value of its
    stratum gets the p-value of the fitted tail (_tail_p_values), at most
    ``1 / (1 + M)``. Every other p-value is ``(1 + #{null >= z}) / (1 + M)``.
    """
    N, P = surrogates.shape
    if N < 3:
        raise ValueError("the pooled null needs at least 3 surrogates")
    dev = torch.device('cpu') if device is None else torch.device(device)
    obs = np.asarray(observed, dtype=np.float64)
    mu = np.empty(P)
    ss = np.empty(P)
    ok = np.empty(P, dtype=bool)

    def chunk64(cols):
        return torch.as_tensor(np.ascontiguousarray(surrogates[:, cols]), device=dev).to(torch.float64)

    requested = pair_chunk

    def planned_chunk():
        if requested is not None:
            return max(1, int(requested))
        from tenex._memory_plan import host_room
        from tenex._memory_plan import items
        from tenex._memory_plan import room
        available = room(dev)
        if dev.type != 'cuda':
            return _host_items(P, lambda c: _moment_phases(N, c), available, _POOLED_PAIR_CHUNK_UNKNOWN)
        # (the tensors of every phase of a chunk in the segments of the PyTorch allocator, placed in the free blocks of
        # the held segments first)
        chunk = _placed_device_items(P, lambda c: _moment_phases(N, c), dev)
        # the float32 host copy of the columns of a chunk
        return min(chunk, items(P, 4 * N, host_room(), unknown=_POOLED_PAIR_CHUNK_UNKNOWN))

    pair_chunk = planned_chunk()
    a = 0
    while a < P:
        b = min(P, a + pair_chunk)
        try:
            m, acc = _pair_moments(chunk64(slice(a, b)), N)
            # distinct values with the tie rule of the pooled null (_tie_distinct): a pair with one such value has no
            # spread. The float32 values are sorted (their float64 copies sort the same way) and the rule is applied
            # in blocks of pairs (_tie_distinct_rows), so the temporaries stay within the chunk of the plan.
            n_distinct = _tie_distinct_rows(torch.sort(
                torch.as_tensor(np.ascontiguousarray(surrogates[:, a:b].T), device=dev), dim=1).values)
            mu[a:b] = m.cpu().numpy()
            ss[a:b] = acc.cpu().numpy()
            ok[a:b] = ((acc > 0) & (n_distinct >= max(min_distinct, 2))).cpu().numpy()
            del acc, m, n_distinct
        except torch.cuda.OutOfMemoryError:
            # the plan took the memory of the device as it was before this chunk: another process or the cache of the
            # allocator can leave less. The chunk is computed again in halves (the values do not depend on the
            # chunks); a chunk of one pair that does not fit raises.
            if b - a <= 1:
                raise
            if dev.type == 'cuda':
                release_cache(dev)
            pair_chunk = max(1, (b - a) // 2)
            continue
        a = b
    sd = np.sqrt(ss / (N - 1))
    z_obs = np.where(ok, (obs - mu) / np.where(ok, sd, 1.0), -np.inf)
    if guard is not None:
        if sources is None or len(sources) != P or guard.N != N:
            raise ValueError("the symmetric guard needs the source of every tested pair and the offsets of the N "
                             "surrogates")
        pair_sources = np.asarray(sources, dtype=np.int64)

    def null_values(s, cols):
        """The pooled values (N, c) of the pairs ``cols`` (indices into the tested pairs) from their float64
        surrogate values ``s``: leave one out, or those of the symmetric guard."""
        mu_s = torch.as_tensor(mu[cols], device=dev)
        ss_s = torch.as_tensor(ss[cols], device=dev)
        if guard is not None:
            return guard.values(s, mu_s, ss_s, torch.as_tensor(obs[cols], device=dev),
                                torch.as_tensor(pair_sources[cols], device=dev))
        c = s - mu_s
        mu_l = mu_s - c / (N - 1)
        sd_l = torch.sqrt(torch.clamp(ss_s - c ** 2 * N / (N - 1), min=0.0) / (N - 2))
        return (s - mu_l) / torch.where(sd_l > 0, sd_l, torch.full_like(sd_l, float('inf')))

    p = np.ones(P)
    strata = np.asarray(strata)
    guarded = guard is not None

    def planned_step(queries=1):
        """The pairs of a step of the pooled values (``pair_chunk`` when given): as many as the memory available now
        holds in every phase of _rank_phases, beside the queries of the batch (at most ``queries`` in a group), at
        least one; on a GPU in the segments of the PyTorch allocator, and also their float32 host copy."""
        if requested is not None:
            return max(1, int(requested))
        from tenex._memory_plan import host_room
        from tenex._memory_plan import items
        from tenex._memory_plan import room
        available = room(dev)
        if dev.type != 'cuda':
            return _host_items(P, lambda c: _rank_phases(N, c, guarded, queries), available,
                               _POOLED_PAIR_CHUNK_UNKNOWN)
        # (the tensors of every phase of a step in the segments of the PyTorch allocator, placed in the free blocks of
        # the segments that hold the queries and the counters of the batch first)
        step = _placed_device_items(P, lambda c: _rank_phases(N, c, guarded, queries), dev)
        # the float32 host copy of the columns of a step
        return min(step, items(P, 4 * N, host_room(), unknown=_POOLED_PAIR_CHUNK_UNKNOWN))

    if dev.type != 'cuda':
        # on the host: one gather of the scattered columns of each stratum
        rank_chunk = planned_step()
        for k in np.unique(strata[ok]):
            idx = np.flatnonzero(ok & (strata == k))
            q_sorted, q_order = torch.sort(torch.as_tensor(z_obs[idx], device=dev))
            hits = torch.zeros(len(idx) + 1, dtype=torch.long, device=dev)
            # (the tail counts of the leave-one-out null; the symmetric guard has no tail beyond the pool)
            tail = torch.zeros(_TAIL_CELLS + 1, dtype=torch.long, device=dev) if guard is None else None
            for a in range(0, len(idx), rank_chunk):
                sel = idx[a:a + rank_chunk]
                vals = null_values(chunk64(sel), sel).reshape(-1)
                # number of observed values at or below each pooled value
                hits += torch.bincount(torch.searchsorted(q_sorted, vals, right=True), minlength=len(idx) + 1)
                if guard is None:
                    tail += _tail_counts(vals)
                del vals
            n_pool = len(idx) * N
            ge_sorted = n_pool - torch.cumsum(hits, 0)[:-1]          # pooled values >= the i-th smallest observed
            ge = torch.empty_like(ge_sorted)
            ge[q_order] = ge_sorted
            ge = ge.cpu().numpy()
            p[idx] = (1.0 + ge) / (1.0 + n_pool)
            beyond = idx[ge == 0]
            if guard is None:
                p[beyond] = _tail_p_values(z_obs[beyond], tail.cpu().numpy(), n_pool)
        return p
    if guarded:
        # The tables of the guard for the sources of the valid pairs stay on the device for all steps when they fit
        # beside a step of one pair; else every column takes its rows from the host tables (the same values).
        from tenex._memory_plan import room
        variables = np.unique(pair_sources[ok])
        available = room(dev)
        if available is not None:
            available = _launch_room(dev, available)
        if len(variables) and _phase_bytes(_rank_phases(N, 1, guarded),
                                           guard.resident_sizes(len(variables)) + _query_sizes(1),
                                           device=dev) <= available:
            try:
                guard.keep_on(dev, variables)
            except torch.cuda.OutOfMemoryError:
                guard.release()
    try:
        _pooled_device_ranks(p, dev, N, P, ok, strata, z_obs, mu, ss, obs, guard,
                             pair_sources if guarded else None, chunk64, planned_step)
    finally:
        if guarded:
            guard.release()
    return p


def _pooled_device_ranks(p, dev, N, P, ok, strata, z_obs, mu, ss, obs, guard, pair_sources, chunk64,
                         planned_step) -> None:
    """The pooled counts and p-values of _pooled_p_values on a CUDA device (into ``p``).

    Per stratum: the observed z sorted once, and a hit counter. The pooled values are then streamed once over
    contiguous steps of pairs (no host gather of scattered columns); each step is split by stratum on the device.
    When the sorted queries of every stratum (24 bytes each: value, order, counter) do not fit beside a step of the
    pooled values, the strata go in batches, and a stratum larger than a batch in windows of consecutive pairs; every
    window counts all pooled values of its stratum (the count of a query does not depend on the other queries of its
    window), and each batch streams the pooled values again. A step takes the pairs that the memory available after
    the counters of its batch holds (planned_step); a step that does not fit at its turn is loaded again in halves,
    and the columns of a stratum of a step whose pooled values do not fit are computed in halves (a column of one
    pair that does not fit raises). Every pooled value is computed from its own column and the counts are integers,
    so the p-values do not depend on the steps or the halves."""
    ks = np.unique(strata[ok])
    members = [np.flatnonzero(ok & (strata == k)) for k in ks]
    queries = sum(len(idx) for idx in members)
    window = _pooled_query_window(queries, N, dev, guard is not None)
    units = []                                  # (stratum position, first and end position in its members)
    for g, idx in enumerate(members):
        for a in range(0, len(idx), window):
            units.append((g, a, min(len(idx), a + window)))
    batches = []
    for unit in units:
        if batches and sum(u[2] - u[1] for u in batches[-1]) + unit[2] - unit[1] <= window:
            batches[-1].append(unit)
        else:
            batches.append([unit])
    # (the tail counts of the leave-one-out null, 32 KiB for each stratum; the symmetric guard has no tail beyond the
    # pool and allocates none)
    tails = [torch.zeros(_TAIL_CELLS + 1, dtype=torch.long, device=dev) if guard is None else None for _ in members]

    def pooled_values(s, cols):
        """The pooled values (flat) of the columns ``cols`` (indices into the tested pairs) from their float64
        surrogate values ``s``: leave one out, or those of the symmetric guard."""
        mu_s = torch.as_tensor(mu[cols], device=dev)
        ss_s = torch.as_tensor(ss[cols], device=dev)
        if guard is not None:
            return guard.values(s, mu_s, ss_s, torch.as_tensor(obs[cols], device=dev),
                                torch.as_tensor(pair_sources[cols], device=dev)).reshape(-1)
        c = s - mu_s
        mu_l = mu_s - c / (N - 1)
        sd_l = torch.sqrt(torch.clamp(ss_s - c ** 2 * N / (N - 1), min=0.0) / (N - 2))
        return ((s - mu_l) / torch.where(sd_l > 0, sd_l, torch.full_like(sd_l, float('inf')))).reshape(-1)

    for batch in batches:
        groups = []
        for g, a, b in batch:
            idx = members[g][a:b]
            q_sorted, q_order = torch.sort(torch.as_tensor(z_obs[idx], device=dev))
            groups.append((g, a, idx, q_sorted, q_order, torch.zeros(len(idx) + 1, dtype=torch.long, device=dev)))
        slot = np.full(P, -1, dtype=np.int64)                # stratum of each tested pair of the batch, -1 else
        for g, _, idx, _, _, _ in groups:
            slot[members[g]] = g
        # a step and the pooled values of its columns stay within the memory available now (after the queries and the
        # counters of the groups)
        step = planned_step(max(len(group[2]) for group in groups))
        columns = step                              # the columns of one computation of pooled values
        a = 0
        while a < P:
            b = min(P, a + step)
            sl = slot[a:b]
            if not (sl >= 0).any():
                a = b
                continue
            short = False
            try:
                s = chunk64(slice(a, b))
            except torch.cuda.OutOfMemoryError:
                # the plan took the memory of the device as it was before this step: another process or the cache of
                # the allocator can leave less. The step is loaded again in halves.
                if b - a <= 1:
                    raise
                short = True
            if short:
                release_cache(dev)
                step = max(1, (b - a) // 2)
                columns = min(columns, step)
                continue
            for g in np.unique(sl[sl >= 0]).tolist():
                cols = np.flatnonzero(sl == g)
                i = 0
                while i < len(cols):
                    j = min(len(cols), i + columns)
                    short = False
                    try:
                        part = s if j - i == b - a else s[:, torch.as_tensor(cols[i:j], device=dev)]
                        vals = pooled_values(part, a + cols[i:j])
                        del part
                        # number of observed values at or below each pooled value (added after every count of the
                        # columns is made, so a computation in halves counts each value once)
                        counts = []
                        for unit_g, first, _, q_sorted, _, hits in groups:
                            if unit_g != g:
                                continue
                            counts.append((hits, torch.bincount(torch.searchsorted(q_sorted, vals, right=True),
                                                                minlength=hits.numel()),
                                           _tail_counts(vals) if first == 0 and guard is None else None))
                        del vals
                    except torch.cuda.OutOfMemoryError:
                        if j - i <= 1:
                            raise
                        short = True
                    if short:
                        part = vals = counts = None
                        release_cache(dev)
                        columns = max(1, (j - i) // 2)
                        continue
                    for hits, count, tail in counts:
                        hits += count
                        if tail is not None:
                            tails[g] += tail
                    del counts
                    i = j
            del s
            a = b
        for g, _, idx, _, q_order, hits in groups:
            n_pool = len(members[g]) * N
            ge_sorted = n_pool - torch.cumsum(hits, 0)[:-1]      # pooled values >= the i-th smallest observed
            ge = torch.empty_like(ge_sorted)
            ge[q_order] = ge_sorted
            ge = ge.cpu().numpy()
            p[idx] = (1.0 + ge) / (1.0 + n_pool)
            beyond = idx[ge == 0]
            if guard is None:
                p[beyond] = _tail_p_values(z_obs[beyond], tails[g].cpu().numpy(), n_pool)
        del groups


# The options of the surrogate test. Another keyword is an error on every route.
SURROGATE_TEST_OPTIONS = frozenset({
    'bin_data', 'n_per_var', 'b_max', 'kernel', 'tau', 'n_surrogates', 'shuffle_method', 'block_length', 'p_method',
    'n_strata', 'min_distinct', 'strata_key', 'fdr', 'seed', 'devices', 'sources', 'bin_max_alg',
    'segments', 'n_samples'})


def check_surrogate_test_options(options, n_variables=None) -> None:
    """The rules for the options of the surrogate test, checked before any computation.

    They are the same on every route: the native test on a GPU, the loop over the surrogates on GPUs or on the
    CPU, and engine.infer_network(method='surrogate_test'). ``options`` holds the keywords of the request (a
    missing one takes its default), and ``n_variables`` the number of variables of the result when it is known.
    """
    unknown = sorted(set(options) - SURROGATE_TEST_OPTIONS)
    if unknown:
        raise TypeError(f"unknown options for surrogate_test: {unknown}; the options are "
                        f"{sorted(SURROGATE_TEST_OPTIONS)}")
    if n_variables is not None and n_variables < 2:
        raise ValueError(f"surrogate_test needs at least two variables (got {n_variables})")
    # The type of each option. A value of another type is an error and is not converted, so 2.9 is not read as 2.
    for name in ('n_surrogates', 'n_strata', 'min_distinct', 'tau', 'block_length'):
        value = options.get(name, 1)
        if name in ('block_length', 'n_surrogates') and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer (got {type(value).__name__})")
        if name in ('tau', 'block_length') and value < 1:
            raise ValueError(f"{name} must be >= 1 (got {value})")
    value = options.get('fdr', 0.01)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"fdr must be a number (got {type(value).__name__})")
    value = options.get('bin_max_alg')
    if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))):
        raise TypeError(f"bin_max_alg must be an integer or None (got {type(value).__name__})")
    value = options.get('devices')
    if value is not None and (not isinstance(value, (list, tuple, range, np.ndarray)) or any(
            isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) for index in value)):
        raise TypeError(f"devices must be a list of GPU indices or None (got {value!r})")
    n_surrogates = options.get('n_surrogates')
    shuffle_method = _shuffle_of(options)
    p_method = options.get('p_method', 'pooled')
    n_strata = int(options.get('n_strata', 10))
    min_distinct = int(options.get('min_distinct', 10))
    fdr = float(options.get('fdr', 0.01))
    seed = options.get('seed', 42)
    if shuffle_method not in ('block', 'random', 'circular', 'mirror'):
        raise ValueError(
            "shuffle_method must be 'block', 'random', 'circular', or 'mirror' "
            f"(got {shuffle_method!r})"
        )
    if n_surrogates is not None and n_surrogates < 2:
        # std_surrogate_te is degenerate with fewer than 2 samples, which
        # makes the fit of the scaled_chi2 p-values NaN / ±inf and leaves MC p-values
        # pinned at 1/(1+N) with no useful resolution. Reject up front.
        raise ValueError(
            f"n_surrogates must be >= 2 (got {n_surrogates}); "
            f"the fit of 'scaled_chi2' needs a non-degenerate variance estimate and "
            f"MC p-values need at least two samples to be informative."
        )
    if p_method not in P_METHODS:
        raise ValueError(
            f"p_method must be 'pooled', 'scaled_chi2', or 'mc' (got {p_method!r})"
        )
    if p_method == 'pooled' and n_surrogates is not None and n_surrogates < 3:
        raise ValueError(
            f"p_method='pooled' needs n_surrogates >= 3 (got {n_surrogates}) "
            f"for the leave-one-out standardization"
        )
    if n_strata < 1:
        raise ValueError(f"n_strata must be >= 1 (got {n_strata})")
    if n_strata > _MAX_STRATA:
        raise ValueError(f"n_strata must be at most {_MAX_STRATA} (got {n_strata}): the pooled test keeps "
                         f"{_TAIL_CELLS + 1} tail counters of 8 bytes for every stratum")
    strata_key = options.get('strata_key')
    if strata_key is not None:
        try:
            key = np.asarray(strata_key, dtype=np.float64)
        except (TypeError, ValueError):
            raise TypeError("strata_key must be an array of numbers, one for each variable") from None
        if key.ndim != 1 or (n_variables is not None and key.shape != (n_variables,)):
            raise ValueError(f"strata_key must have one value per variable, shape "
                             f"({n_variables if n_variables is not None else 'n'},), got {key.shape}")
        if not np.all(np.isfinite(key)):
            raise ValueError("strata_key must hold finite values (NaN or inf found)")
    if min_distinct < 1:
        raise ValueError(f"min_distinct must be >= 1 (got {min_distinct})")
    if not 0.0 < fdr <= 1.0:
        raise ValueError(f"fdr must lie in (0, 1] (got {fdr})")
    # The draws are seeded with the keys of the seed (_surrogate_key), an unsigned 64-bit value.
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer (got {type(seed).__name__})")
    if not 0 <= int(seed) <= 2 ** 64 - 1:
        raise ValueError(f"seed must be a non-negative integer at most 2**64 - 1 (got {seed})")


def check_surrogate_test_bins(bin_data, n_per_var, b_max, bin_max_alg, n_variables) -> None:
    """The bins of the surrogate test and the counts that describe them, checked before any computation.

    ``bin_data`` holds one row of integer bins for each variable ((n, T) or (n, T, K)), the bins of variable ``v``
    lie in ``[0, n_per_var[v])``, ``b_max`` is the largest bin count (``max(n_per_var)``, as compute() sets it) and
    ``bin_max_alg``, the largest count before the bins were merged, is at least ``b_max``. The TE kernels size their
    histograms from these counts, so bins outside them would be read out of bounds: ValueError otherwise.
    """
    bins = np.asarray(bin_data)
    if bins.dtype.kind not in 'biu':
        raise ValueError(f"bin_data must hold integer bins (got dtype {bins.dtype})")
    if bins.ndim not in (2, 3) or bins.shape[0] != n_variables:
        raise ValueError(f"bin_data must have shape (n, T) or (n, T, K) with n = {n_variables} variables "
                         f"(got {bins.shape})")
    counts = np.asarray(n_per_var)
    if counts.dtype.kind not in 'iu' or counts.shape != (n_variables,):
        raise ValueError(f"n_per_var must hold one integer bin count for each of the {n_variables} variables "
                         f"(got dtype {counts.dtype}, shape {counts.shape})")
    if counts.min() < 1:
        raise ValueError(f"n_per_var must be at least 1 (got {int(counts.min())})")
    if int(counts.max()) > _MAX_BIN_COUNT:
        raise ValueError(f"n_per_var must be at most 2**31 - 1, the range of the bin counts of the TE kernels "
                         f"(got {int(counts.max())})")
    if isinstance(b_max, (bool, np.bool_)) or not isinstance(b_max, (int, np.integer)):
        raise TypeError(f"b_max must be an integer (got {type(b_max).__name__})")
    if int(b_max) != int(counts.max()):
        raise ValueError(f"b_max={int(b_max)} is not the largest bin count of the variables "
                         f"(max(n_per_var) = {int(counts.max())})")
    rows = bins.reshape(n_variables, -1)
    if rows.shape[1]:
        low = rows.min(axis=1)
        high = rows.max(axis=1)
        # compared in the type of the bins (an unsigned value from 2**63 on is not wrapped to a negative int64)
        above = (high.astype(np.uint64) >= counts.astype(np.uint64) if bins.dtype.kind == 'u'
                 else high.astype(np.int64) >= counts.astype(np.int64))
        outside = np.flatnonzero((low < 0) | above)
        if outside.size:
            v = int(outside[0])
            raise ValueError(f"the bins of variable {v} lie in [{int(low[v])}, {int(high[v])}], outside "
                             f"[0, n_per_var[{v}]) = [0, {int(counts[v])}) ({outside.size} variables)")
    if bin_max_alg is not None and int(bin_max_alg) < int(b_max):
        raise ValueError(f"bin_max_alg={int(bin_max_alg)} is below b_max={int(b_max)}: it is the largest bin count "
                         f"before the bins were merged")
    if bin_max_alg is not None and int(bin_max_alg) > _MAX_BIN_COUNT:
        raise ValueError(f"bin_max_alg must be at most 2**31 - 1, the range of the bin counts of the TE kernels "
                         f"(got {int(bin_max_alg)})")


def check_surrogate_test_request(options, kernel_name, n_time, device, on_gpu, n_kernels: int = 1) -> None:
    """The rules of a surrogate test request that need the series length ``n_time``, the kernel or the device,
    checked before any computation (NetWeaver checks them before the result is read, restored or released):
    ``T - tau >= 1``, a given ``block_length`` of at most ``T // 2`` with ``shuffle_method='block'``, and a fused
    path forced by the hook surrogate_path (_forced_path) only with a fused kernel (``Full-SMEM``,
    ``Adaptive-SMEM``), on a GPU (``on_gpu``) and without ``p_method='pooled'``. ValueError otherwise.
    ``kernel_name`` is the registered name or None (not known). With ``b_max`` (and ``n_per_var``) in ``options``,
    the kernel and its bins (_check_kernel_of_test) and the shared memory of a forced fused kernel (RuntimeError, as
    the fused path refuses it) are checked too; ``n_kernels`` is K of the bins."""
    tau = int(options.get('tau', 1))
    if n_time - tau < 1:
        raise ValueError(f"T - tau = {n_time - tau} is too short for TE computation")
    block_length = options.get('block_length')
    if (block_length is not None and _shuffle_of(options) == 'block'
            and n_time // int(block_length) < 2):
        raise ValueError(f"block_length must be at most T // 2 = {n_time // 2} with shuffle_method='block' "
                         f"(got {block_length})")
    if _forced_path() is True:
        if kernel_name is not None and kernel_name not in ('Full-SMEM', 'Adaptive-SMEM'):
            raise ValueError(
                f"the fused path is forced but kernel {kernel_name!r} has no "
                f"fused variant (supported: 'Full-SMEM', 'Adaptive-SMEM')"
            )
        if not on_gpu:
            raise ValueError(
                "the forced fused path requires a CUDA device; none resolved from "
                f"kwargs['devices']={options.get('devices')!r} or engine device={device!r}"
            )
        if options.get('p_method', 'pooled') == 'pooled':
            raise ValueError(
                "the forced fused path cannot be combined with p_method='pooled', "
                "which needs every surrogate TE value"
            )
    if kernel_name is not None:
        _check_kernel_of_test(kernel_name, options, n_time, device, on_gpu, n_kernels)
        if _forced_path() is True and on_gpu:
            _check_fused_shared_memory(kernel_name, options, n_time, n_kernels, device)


def _forced_path():
    """The path of the established test forced by the private hook surrogate_path (tenex._hooks; tests of the
    guarantee that both paths give the bits of the automatic choice): True for "fused", False for "loop", None
    (unset) for the automatic choice. Another value raises ValueError."""
    value = _hooks.get('surrogate_path')
    if value is None:
        return None
    if value not in ('fused', 'loop'):
        raise ValueError(f"the hook surrogate_path must be 'fused' or 'loop'; got {value!r}")
    return value == 'fused'


# The largest bin count of a variable: the TE kernels count bins and cells in int32.
_MAX_BIN_COUNT = 2 ** 31 - 1


def _test_device_indices(options, device) -> list:
    """The CUDA devices of a test: ``devices`` when given, else the device (the current one without an index)."""
    devices = options.get('devices')
    if devices is not None and len(devices):
        return [int(index) for index in devices]
    if device is not None and torch.device(device).type == 'cuda' and torch.device(device).index is not None:
        return [torch.device(device).index]
    return [torch.cuda.current_device()]


def _kernel_of_device(kernel_name, on_gpu, device_ids, n_per_var, b_max, bin_max_alg, T, K, tau,
                      source_filter) -> str:
    """The kernel that computes the surrogate TE of a test: ``kernel_name``, or on CUDA devices for the CPU-Kernel
    (which has no CUDA form) the kernel that compute() selects for these bins on those devices: select_kernel with the
    largest bin count before merging (``bin_max_alg``, else ``b_max``), the smallest shared memory of the devices
    (opt-in size lowered by the hook shared_memory_limit) and the size of the Full-SMEM layout."""
    if kernel_name != 'CPU-Kernel' or not on_gpu or not torch.cuda.is_available():
        return kernel_name
    from tenex.kernels import select_kernel
    from tenex.kernels import compute_smem_bytes
    selection = int(bin_max_alg) if bin_max_alg is not None else int(b_max)
    limits = []
    for index in device_ids:
        with torch.cuda.device(index):
            limits.append(_device_shared_limit(
                int(getattr(torch.cuda.get_device_properties(index), 'shared_memory_per_block_optin', 0))))
    return select_kernel(selection, True, min(limits), compute_smem_bytes(selection, int(T), int(K), int(tau)),
                       torch.as_tensor(np.asarray(n_per_var).astype(np.int64)), bool(source_filter)).name


# The bytes of one pair in a launch of the global-memory kernels beyond its workspace (kernels/gmem.py: its offsets,
# bin products and TE value), and of each variable (its two words), counted when pairs run there. The kernels plan
# their launches from the memory available, with no further reserve.
_GLOBAL_PLAN_RESERVE_BYTES = 64
_GLOBAL_PLAN_VARIABLE_BYTES = 16

# The device copies of a result that NetWeaver releases before the established path runs, by CUDA device index, while
# it checks a request (_releasing): their bytes count as room on their device.
_RELEASED_BYTES = contextvars.ContextVar('_RELEASED_BYTES', default=None)


def _device_copy_bytes(result) -> dict:
    """The bytes of the device copies of a result (TE matrix, its pairs, bins, partial correlation, p-values) on each
    CUDA device, every storage once."""
    seen = set()
    held = {}
    for name in ('_matrix', '_bins', '_partial_correlation', '_p_values'):
        output = getattr(result, name, None)
        pairs = getattr(output, 'pairs', None)
        for tensor in (getattr(output, 'device', None), getattr(pairs, 'values', None)):
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                storage = tensor.untyped_storage()
                if storage.data_ptr() not in seen:
                    seen.add(storage.data_ptr())
                    held[tensor.device.index] = held.get(tensor.device.index, 0) + storage.nbytes()
    return held


# While NetWeaver checks the rules of a request before it knows which path runs (_room_deferred), the checks of the
# room of the devices wait for that path: the established path checks them (check_surrogate_loop_memory), counting the
# device copies that it releases, and the native path, which keeps the copies, plans its own memory.
_ROOM_DEFERRED = contextvars.ContextVar('_ROOM_DEFERRED', default=False)


@contextlib.contextmanager
def _room_deferred():
    """While NetWeaver checks a request whose path is not decided yet: no check of the room of a device."""
    token = _ROOM_DEFERRED.set(True)
    try:
        yield
    finally:
        _ROOM_DEFERRED.reset(token)


@contextlib.contextmanager
def _releasing(result):
    """While NetWeaver checks a request that releases the device copies of ``result`` before the test runs."""
    token = _RELEASED_BYTES.set(_device_copy_bytes(result) if result is not None else None)
    try:
        yield
    finally:
        _RELEASED_BYTES.reset(token)


def _device_room(index) -> tuple:
    """(room, free, cached, released): the bytes that this process can take on CUDA device ``index`` at the check, the
    free bytes of the device that the allocator of PyTorch can reserve (cudaMemGetInfo, within the memory fraction of
    the process), the bytes of its cached segments that hold no tensor, and the bytes of the device copies of a result
    released before the test runs (_releasing). The room depends on the other processes on the device, as the test
    does: it decides whether a request runs, never a value of the result."""
    index = int(index)
    from tenex._memory_plan import device_room_parts
    free, cached = device_room_parts(index)
    released = int((_RELEASED_BYTES.get() or {}).get(index, 0))
    return free + cached + released, free, cached, released


def _room_text(index, room, free, cached, released) -> str:
    text = (f"the {room:,} bytes that this process can take on cuda:{index} ({free:,} bytes free on the device and "
            f"{cached:,} bytes held free by the allocator of PyTorch")
    if released:
        text += f", with the {released:,} bytes of the device copies of the result that the test releases"
    return text + ")"


def _room_refusal(index, need, what, room, free, cached, released, prefix=''):
    """The MemoryRefusal of a test whose ``what`` (a description of its ``need`` bytes) exceeds the room of cuda:index,
    in the one wording of the refusals (tenex._memory_plan.refusal), with the parts of the room: the new segments that
    the plans can take (the free memory of the device less the reserves of the plans, within the share of a retry and a
    memory fraction), the cached segments of PyTorch that hold no tensor, and the device copies that the test
    releases."""
    from tenex._memory_plan import refusal
    parts = (f"{free:,} bytes of new segments that the plans can take and {cached:,} bytes held free by the allocator "
             f"of PyTorch")
    if released:
        parts += f", with the {released:,} bytes of the device copies of the result that the test releases"
    return refusal(what, need, room, index, detail=f" ({parts})", prefix=prefix)


def _pair_table_bytes(kernel_name, n_per_var, b_max) -> tuple:
    """The workspace of the largest pair of a test in the global-memory kernels: target bins^2 x source bins int32
    counts and the float32 marginals (bt^2 + bt bs + bt) of the pair of the variable with the most bins as the
    target and the variable with the next most bins as the source (the loop computes every ordered pair). A pair is
    not split: this is the least device memory of the pairs above the shared memory. Full-SMEM runs such pairs with
    every bin count set to b_max. Returns (bytes, target bins, source bins)."""
    if kernel_name == 'Full-SMEM':
        target_bins = source_bins = int(b_max)
    else:
        counts = np.sort(np.asarray(n_per_var).astype(np.int64).reshape(-1))[::-1]
        if counts.size < 2:
            return 0, int(counts[0]) if counts.size else 0, 0
        target_bins, source_bins = int(counts[0]), int(counts[1])
    size = 4 * (target_bins * target_bins * source_bins + target_bins * target_bins + target_bins * source_bins
                + target_bins)
    return size, target_bins, source_bins


def _loop_device_bytes(n_vars: int, n_time: int, n_kernels: int, pooled: bool, bin_bytes: int = 4,
                       shuffle_method: str = 'circular', block_length: int | None = None, n_tested: int | None = None,
                       class_cells: int = 0, global_pairs: bool = False, tau: int = 1,
                       targets: int | None = None, device=None) -> int:
    """The device memory of the loop path of a test with the Full-SMEM or Adaptive-SMEM kernel besides the workspace of
    a pair in global memory (_pair_table_bytes), from the allocations of the loop for n variables, C = n x T x K bins
    of ``bin_bytes`` bytes on the device (1 for int8, 2 for int16, else 4) and P tested pairs (``n_tested``, default
    n (n - 1)). Held for the whole loop: the observed bins and the bins of the surrogate in one buffer (2 C
    bin_bytes), the accumulators of every pair (40 n^2: the two thresholds, the two float64 sums, the two counts and
    the extremes), the index of the stored values of the pooled test (8 P) and, for a circular or mirror shift, its
    gather index (8 bytes for each time point of one variable at least; _shift_rows takes the rows that the memory
    holds). On top, the largest
    of three steps of a surrogate:
    - the draw: a shift 8 T + 8 n (the time points and the offsets), the random shuffle 8 n T + C bin_bytes (the
      permutation and the shuffled bins), the block shuffle of length L (``block_length``, default
      min(max(2, sqrt(T - tau)), T // 2)) 8 n (T // L) bytes of block permutation, the shuffled blocks and, when T is
      not a multiple of L, the joined bins (C bin_bytes);
    - the TE of the surrogate: by classes 4 n^2 + 4 n (n - 1) bytes and the target pair counts of the 2 n rows
      (``class_cells`` int32 cells); with pairs in global memory (``global_pairs``) 4 n (n - 1), the pairs of a block
      of one target at least (52 bytes for each; _source_shift_pairs takes the targets that the memory holds) and the
      arrays of the launch of the global-memory kernels (64 bytes and 16 bytes for each variable);
    - the matrix of these values: 4 n (n - 1) + 21 n^2 (the int64 index of the reorder, the mask and the values).
    With ``targets`` (the loop over blocks of that many targets, _run_target_blocks) the accumulators and the stored
    index of the pairs of a block (40 n and 8 P / n bytes for each target) and, for a surrogate, the values of the
    block's pairs by the pair-based kernel, their pairs, the matrix of the block and its masks (4 (n - 1) + 60 (n - 1) +
    34 n for each target; the workspace of a pair in global memory, _pair_table_bytes, comes on top), and the draw of the block
    and random shuffles for one variable at a time (_shuffle_into)."""
    n, T, K = int(n_vars), int(n_time), int(n_kernels)
    cells = n * T * K
    bb = int(bin_bytes)
    square = n * n
    off = n * (n - 1)
    tested = off if n_tested is None else int(n_tested)
    if targets is not None:
        square = int(targets) * n
        off = int(targets) * (n - 1)
        tested = -(-tested * int(targets) // max(1, n))
    # each counted in the segments of the PyTorch allocator: the bins in one buffer, the accumulators (the two
    # thresholds, the two float64 sums, the two counts and the extremes), the stored index and the gather index
    held = (2 * cells * bb,) + tuple(size * square for size in (4, 4, 8, 8, 4, 4, 8)) + \
        ((8 * tested,) if pooled else ())
    if shuffle_method in ('circular', 'mirror'):
        held += (8 * T,)                # the gather index of one variable at least (_shift_rows plans more)
        draw = (8 * T, 8 * n)
    else:
        length = (min(max(2, int(np.sqrt(T - int(tau)))), T // 2) if block_length is None else int(block_length))
        if shuffle_method != 'block' or length <= 1 or length >= T:
            draw = (8 * n * T, cells * bb)
        else:
            blocks = T // length
            draw = (8 * n * blocks, n * blocks * length * K * bb, cells * bb if T > blocks * length else 0)
        if targets is not None:
            # the draw by blocks of variables (_shuffle_into): one variable at least, its permutation and rows
            width = T // length if shuffle_method == 'block' and 1 < length < T else T
            draw = (8 * width, T * K * bb, T * K * bb)
    if targets is not None:
        # the values of the pairs of the block, their pairs (_SHIFT_PAIR_BYTES and the int64 index of each), the
        # matrix of the block and its masks
        values = (4 * off, _SHIFT_PAIR_BYTES * off, 8 * off, 8 * square, 8 * square, 8 * square, 8 * square,
                  square, square)
    elif global_pairs:
        values = (4 * off, 52 * (n - 1), _GLOBAL_PLAN_RESERVE_BYTES, _GLOBAL_PLAN_VARIABLE_BYTES * n)
    else:
        values = (4 * square, 4 * off, 4 * int(class_cells))
    # the matrix of the values: the values, the int64 index of the reorder, the mask and the values in the order
    matrix = (4 * off, 8 * square, square, 4 * square, 8 * square)
    # (beside the held free blocks of ``device``, device_reserved_bytes; None: from an empty cache)
    return int(max(device_reserved_bytes(device, *held, *step) for step in (draw, values, matrix)))


# The pooled p-values on the device (_pooled_p_values) take, for a chunk of c of the P tested pairs and N surrogates,
# the tensors of _moment_phases (the float64 surrogate values, the moments, the sort of the distinct values and the tie
# rule, whose rows _tie_distinct_rows plans from the room left), each phase counted in the segments of the PyTorch
# allocator. A chunk takes as many pairs as the memory available holds in every phase (at least one;
# _POOLED_PAIR_CHUNK_UNKNOWN pairs where the available host memory is unknown), and a chunk that does not fit the memory
# left at its turn (another process) is computed again in halves. The queries of the pooled counts take as many as
# fit beside a step of one pair (_pooled_query_window), and the steps of the pooled values that follow take as many
# pairs as fit beside them in every phase of _rank_phases (with the symmetric guard the temporaries of
# _SymmetricGuard.values, whose tables stay on the device when they fit); a step or the columns of a stratum of a step
# that do not fit at their turn are computed again in halves. The Benjamini-Hochberg step after it takes the p-values
# and the blocks of bh_device_need on the device (bh_fdr_gpu), or runs on the host when they do not fit
# (_bh_selected).
_POOLED_PAIR_CHUNK_UNKNOWN = 1 << 18


def _tie_row_sizes(rows: int, width: int) -> tuple:
    """The device tensors of a block of ``rows`` rows of ``width`` sorted float32 values in _tie_distinct_rows, held
    at one time: the float64 copy of the block, two float64 temporaries of the threshold (the magnitude times the
    relative tie and the difference, then the difference and its float64 copy), the float32 rounding, the mask of
    the comparison, and the int64 count of each row with that count plus one."""
    r, w = int(rows), int(width)
    return (8 * r * w, 8 * r * w, 8 * r * w, 4 * r * w, r * w, 8 * r, 8 * r)


def _moment_phases(n_used: int, pairs: int) -> tuple:
    """The device tensors of a chunk of ``pairs`` pairs of the moments of _pooled_p_values with N = ``n_used``
    surrogates, in phases whose tensors are held at one time (in the order of their allocation):
    - the load: the float32 columns and their float64 copy;
    - the moments: the float64 values, the sum, the mean and the two temporaries of a square (_pair_moments);
    - the sort of the distinct values: the float64 values, the mean and the sum of squares, the float32 rows and the
      tensors of their sort along the rows (segmented_sort_sizes);
    - the distinct values: the float64 values, the moments, the sorted rows, the count of each pair, one row of the
      tie rule (_tie_row_sizes; the rule plans its rows from the room left) and the masks of the valid pairs."""
    N, c = int(n_used), int(pairs)
    n = N * c
    load = (4 * n, 8 * n)
    moments = (8 * n, 8 * c, 8 * c, 8 * c, 8 * c)
    sort = (8 * n, 8 * c, 8 * c, 4 * n) + segmented_sort_sizes(c, N, 4)
    ties = (8 * n, 8 * c, 8 * c, 4 * n, 8 * c) + _tie_row_sizes(1, N) + (c, c, c)
    return load, moments, sort, ties


def _rank_phases(n_used: int, pairs: int, guarded: bool, queries: int = 1) -> tuple:
    """The device tensors of a step of ``pairs`` pairs of the pooled values of _pooled_p_values with N = ``n_used``
    surrogates (_pooled_device_ranks), beside the queries of its batch (at most ``queries`` in a group), in phases
    whose tensors are held at one time:
    - the load: the float32 columns of the step and their float64 copy;
    - the pooled values: the float64 values, the int64 index of the columns of a stratum and their copy, and
      with the symmetric guard (``guarded``, _SymmetricGuard.values) the moments, observed TE and sources of the
      columns, c, the sum E, the order of the offsets and the copy of c in that order, the window index, the window
      lengths (int32), A, B, the value of a step and its mask (the later steps work in place or in the place of these);
      without it (leave one out) the two moments, c, the leave-one-out mean, the standard deviation (the two
      temporaries of its chain come before the tensors that follow), the difference, the infinite fill, the mask, the
      divisor and the pooled values;
    - the counts: the float64 values, the pooled values, their positions among the queries (int64) and the count of
      a group, and for the leave-one-out null the tail counts (the mask, the kept values, two float64 temporaries and
      their int64 cells, and the 4,097 int64 counts)."""
    N, c, q = int(n_used), int(pairs), int(queries)
    n = N * c
    load = (4 * n, 8 * n)
    part = (8 * n, 8 * c, 8 * n)
    if guarded:
        values = part + (8 * c,) * 4 + (8 * n, 8 * c, 8 * n, 8 * n, 8 * n, 4 * n, 8 * n, 8 * n, 8 * n, n)
        counts = (8 * n, 8 * n, 8 * n, 8 * (q + 1))
        return load, values, counts
    values = part + (8 * c, 8 * c) + (8 * n,) * 5 + (n,) + (8 * n,) * 2
    counts = (8 * n, 8 * n, 8 * n, 8 * (q + 1))
    tail = (8 * n, 8 * n, n, 8 * n, 8 * n, 8 * n, 8 * n, 8 * (_TAIL_CELLS + 1))
    return load, values, counts, tail


def _query_sizes(queries: int) -> tuple:
    """The device tensors of ``queries`` sorted queries of the pooled counts: the float64 observed z, the tensors of
    their sort (stable_sort_sizes; its sorted values and order stay) and the int64 hit counter."""
    w = int(queries)
    return (8 * w,) + stable_sort_sizes(w, 8) + (8 * (w + 1),)


def _largest_phase(phases, device=None) -> tuple:
    """The phase (tuple of tensor bytes) that takes the most segments of the PyTorch allocator (beside the held free
    blocks of ``device``: device_reserved_bytes)."""
    return max(phases, key=lambda phase: device_reserved_bytes(device, *phase))


def _phase_bytes(phases, held=(), device=None) -> int:
    """The segments of the PyTorch allocator of the largest of ``phases``, after the tensors ``held`` (beside the held
    free blocks of ``device``: device_reserved_bytes)."""
    return max(device_reserved_bytes(device, *held, *phase) for phase in phases)


def _placed_device_items(total: int, phases_of, device) -> int:
    """The most items (at least one, at most ``total``) whose tensors fit the memory that the process can take on CUDA
    device ``device`` now in every phase of ``phases_of(items)`` (tuples of tensor bytes held at one time): the free
    blocks of the segments that the process holds with tensors take them first, as the allocator places them
    (held_free_blocks), and the new segments fit the room of the device beside the local memory of the launches
    (placed_items). A plan of new segments alone would leave the free part of the segments of the tensors held before
    (the queries, the moments) unused, and in a room of a few segments take one item where many fit."""
    from tenex._memory_plan import held_free_blocks
    from tenex._memory_plan import placed_items
    from tenex._memory_plan import room
    available = room(device)
    if available is not None:
        available = _launch_room(device, available)    # beside the local memory of the launches
    free_blocks = held_free_blocks(device)
    return placed_items(int(total), lambda count: max(phases_of(count), key=lambda phase: reserved_bytes(
        *phase, free_blocks=free_blocks)), available, free_blocks=free_blocks)


def _host_items(total: int, phases_of, available, unknown: int) -> int:
    """The items of a chunk on the host whose phases (``phases_of(items)``, tuples of bytes that grow linearly with the
    items) fit ``available`` bytes: each phase as its bytes for each item beside its bytes that do not grow with the
    items (the counts of the tail grid, for example), at least one item."""
    from tenex._memory_plan import items
    one, two = phases_of(1), phases_of(2)
    per = max(max(1, sum(b) - sum(a)) for a, b in zip(one, two))
    fixed = max(max(0, 2 * sum(a) - sum(b)) for a, b in zip(one, two))
    return items(total, per, available, held=fixed, unknown=unknown)


def _pooled_device_bytes(n_tested: int, n_used: int, guarded: bool = False) -> int:
    """The device memory that the pooled p-values of P = ``n_tested`` pairs and N = ``n_used`` surrogates need at
    least, in the segments of the PyTorch allocator: the larger of a chunk of the moments of one pair
    (_moment_phases) and a step of the pooled values of one pair beside one query (_rank_phases, _query_sizes; with
    the symmetric guard, ``guarded``, its tables stay on the host when they do not fit beside it)."""
    if int(n_tested) < 1:
        return 0
    return int(max(_phase_bytes(_moment_phases(n_used, 1)),
                   _phase_bytes(_rank_phases(n_used, 1, guarded), _query_sizes(1))))


def _device_bin_bytes(dtype) -> int:
    """The bytes of a bin on the device for bins of ``dtype`` (a NumPy or torch type): int8, int16 and int32 bins keep
    their type, other bins are converted to int32."""
    name = str(dtype).replace('torch.', '')
    return {'int8': 1, 'int16': 2}.get(name, 4)


# The tile of the native pooled test of the CPU on a host whose available memory cannot be read (bytes of surrogate
# values of the pairs of a tile).
_UNKNOWN_HOST_TILE_BYTES = 8 << 30

# The series length (T - tau) from which the default runs the loop instead of the fused kernel.
_FUSED_L_THRESHOLD = 1500


def _fused_device_bytes(n_vars: int, n_time: int, n_kernels: int, bin_bytes: int = 4,
                        shuffle_method: str = 'circular', block_length: int | None = None, n_used: int = 8,
                        tau: int = 1, device=None) -> int:
    """The device memory of the fused path of a test (the fused Full-SMEM or Adaptive-SMEM kernel, whose layout holds
    every pair in shared memory, so no pair workspace in global memory), from the allocations of the path for n
    variables, C = n x T x K bins of ``bin_bytes`` bytes on the device and N = ``n_used`` surrogates: the bins
    (C bin_bytes), 44 bytes for each pair of variables (the thresholds, the two float64 sums, the counts and the
    extremes of every pair), the int32 permutations of a batch of min(8, N) surrogates (4 bytes for each variable and
    block, a block being a time point except for the block shuffle) and the larger of the draw of a permutation (12
    bytes for each variable and block: its int64 index and its int32 copy; for a shift at least the index, the time
    points and the offsets) and the counts of a batch of surrogates (4 n^2), with the counts of the batch before
    (4 n^2) from the second batch on (whose permutations are those of min(8, N - 8) surrogates)."""
    n, T, K = int(n_vars), int(n_time), int(n_kernels)
    cells = n * T * K
    square = n * n
    used = max(1, int(n_used))
    batch = min(8, used)
    length = (min(max(2, int(np.sqrt(T - int(tau)))), T // 2) if block_length is None else int(block_length))
    blocks = T if shuffle_method != 'block' or length <= 1 or length >= T else T // length
    # each counted in the segments of the PyTorch allocator: the bins and the arrays of every pair (the thresholds,
    # observed TE, the two float64 sums, the two counts, the upper end of the tie band and the extremes), then the
    # permutations of a batch with the draw of a permutation or the counts of the batch (and the counts of the batch
    # before from the second batch on)
    held = (int(bin_bytes) * cells,) + tuple(size * square for size in (4, 4, 8, 8, 4, 4, 4, 8))
    draws = [(8 * n * blocks, 4 * n * blocks)]
    if shuffle_method in ('circular', 'mirror'):
        draws.append((8 * n * T, 8 * T, 8 * n))
    # (beside the held free blocks of ``device``, device_reserved_bytes; None: from an empty cache)
    need = max(device_reserved_bytes(device, *held, 4 * batch * n * blocks, *step) for step in draws + [(4 * square,)])
    if used > batch:
        need = max([need] + [device_reserved_bytes(device, *held, 4 * square, 4 * min(8, used - batch) * n * blocks,
                                                   *step)
                             for step in draws + [(4 * square,)]])
    return int(need)


def _fused_path_only(kernel_name, options, n_time, n_kernels, device) -> bool:
    """Whether a test runs the fused path and no loop: the rule of SurrogateTestMethod.infer (forced by the hook
    surrogate_path, or by default on a GPU with T - tau below _FUSED_L_THRESHOLD and p_method 'scaled_chi2'; never
    with p_method='pooled')
    with the layout of the fused kernel in the shared memory of every device of the test and the fused extension
    loaded (else the loop runs), and without p_method='mc' (whose values in the band of the count may need the loop
    after the fused kernel)."""
    p_method = options.get('p_method', 'pooled')
    if kernel_name not in ('Full-SMEM', 'Adaptive-SMEM') or p_method in ('pooled', 'mc'):
        return False
    fused = _forced_path()
    if fused is False or (fused is None and int(n_time) - int(options.get('tau', 1)) >= _FUSED_L_THRESHOLD):
        return False
    try:
        _check_fused_shared_memory(kernel_name, options, n_time, n_kernels, device)
    except DeviceLeaseError:
        raise                               # (the load of the fused kernel takes the pending GPUs of the call)
    except RuntimeError:
        return False
    return True


def _pairs_in_global_memory(kernel_name, options, n_time, n_kernels, index) -> bool:
    """Whether the loop of a test computes its pairs in global memory on CUDA device ``index`` (_PairfreeTensorCall):
    Full-SMEM when its layout of b_max bins with the block of the test is above the shared memory of a block of the
    device (opt-in size lowered by the hook shared_memory_limit), Adaptive-SMEM when the layout of its largest bin count
    is above that or ORDER_SHARED_BYTES (the mixed plan). A property of the GPU model and of the arguments."""
    from tenex.kernels import ORDER_SHARED_BYTES
    from tenex.kernels import _next_pow2
    tau = int(options.get('tau', 1))
    N = (int(n_time) - tau) * int(n_kernels)
    try:
        if kernel_name == 'Full-SMEM':
            from tenex.kernels.full_smem import _block_size
            from tenex.kernels.full_smem import _load_module
            from tenex.kernels.full_smem_surrogate_testing import SMALLEST_BLOCK_SIZE
            b = int(options['b_max'])
            smallest = SMALLEST_BLOCK_SIZE if options.get('p_method', 'pooled') != 'pooled' else 128
            block = max(smallest, _block_size(N, b, _full_smem_block_bins(options.get('bin_max_alg'), int(n_time),
                                                                          int(n_kernels), tau)))
            need = (b ** 3 + 2 * b * b + b + block // 32) * 4
            order = need
        else:
            from tenex.kernels.adaptive_smem import _load_module
            b = int(np.max(np.asarray(options['n_per_var']).astype(np.int64)))
            block = max(128, min(1024, _next_pow2(max(N, 1))))
            need = (b ** 3 + 2 * b * b + b) * 4 + (block // 32) * 4
            order = ORDER_SHARED_BYTES
        module = _load_module()
    except DeviceLeaseError:
        raise                               # (its load takes the pending GPUs of the call)
    except (ImportError, OSError, RuntimeError):
        return False
    with torch.cuda.device(int(index)):
        limit = _device_shared_limit(int(module.get_smem_optin()))
    if limit <= 0:
        limit = torch.cuda.get_device_properties(int(index)).shared_memory_per_block
    return need > min(limit, order)


def _check_loop_device_memory(kernel_name, options, n_vars, n_time, n_kernels, device, bin_bytes) -> None:
    """ValueError before any computation when a test with the Full-SMEM or Adaptive-SMEM kernel does not fit a device
    of the test, from the allocations of the path that runs with these arguments. The loop path: its tensors for one
    target at a time (_loop_device_bytes with targets=1 for the shuffle, the bins of ``bin_bytes`` bytes on the device,
    the block length, the tested pairs and the plan of the device; the loop runs over blocks of targets when every
    pair does not fit, _run_target_blocks) and, when its pairs run in global memory (_pairs_in_global_memory), the
    workspace of its largest pair (_pair_table_bytes). The fused path (fused=True, or _fused_path_only on a device that
    it fits; else the loop runs): its tensors (_fused_device_bytes), also with the forced fused path and p_method='mc', whose loop
    after the fused kernel for the surrogate values in the band of the count runs only for such values (it depends on
    the data, so it is not counted). The device of the test (``device``) then holds the pooled p-values
    (_pooled_device_bytes, p_method='pooled' with at least three surrogates); the Benjamini-Hochberg step runs on the
    host when it does not fit (_bh_selected).
    Each within the bytes that this process can take on the device at the check (_device_room: the free bytes of the
    device, the free bytes in the cache of PyTorch and the device copies of a result that NetWeaver releases for the
    test). The bound is a property of the arguments and of the GPU model; the room depends on the other processes on
    the device, as the run does, and decides whether the request runs, never a value."""
    if kernel_name not in ('Full-SMEM', 'Adaptive-SMEM') or not torch.cuda.is_available() or _ROOM_DEFERRED.get():
        return
    if options.get('n_per_var') is None or options.get('b_max') is None:
        return
    tau = int(options.get('tau', 1))
    shuffle_method = _shuffle_of(options, n_time=n_time)
    p_method = options.get('p_method', 'pooled')
    block_length = options.get('block_length')
    segments = options.get('segments')
    n_used = _surrogates_used(_resolve_surrogates(options.get('n_surrogates'), int(n_time), shuffle_method, segments),
                              int(n_time), shuffle_method, segments)
    sources = options.get('sources')
    n_tested = (int(n_vars) if sources is None else len(np.unique(np.asarray(sources)))) * (int(n_vars) - 1)
    counts = np.asarray(options['n_per_var']).astype(np.int64).reshape(-1)
    fused_only = _fused_path_only(kernel_name, options, n_time, n_kernels, device)
    shape = f"{n_vars} variables and {n_time} x {n_kernels} bins"

    def path_bytes(index):
        fused_bytes = _fused_device_bytes(n_vars, n_time, n_kernels, int(bin_bytes), shuffle_method, block_length,
                                          n_used, tau, device=index)
        # (the default fused path gives way to the loop on a device that it does not fit)
        if _forced_path() is True or (fused_only and fused_bytes <= _device_room(index)[0]):
            return fused_bytes, f"the fused path over {shape}"
        in_global = _pairs_in_global_memory(kernel_name, options, n_time, n_kernels, index)
        # the loop over blocks of targets: one target at a time at least (_run_target_blocks)
        loop = _loop_device_bytes(n_vars, n_time, n_kernels, p_method == 'pooled', int(bin_bytes), shuffle_method,
                                  block_length, n_tested, 2 * int((counts * counts).sum()), in_global, tau, targets=1,
                                  device=index)
        what = f"the loop over {shape} for one target at a time"
        need = loop
        if in_global:
            table, target_bins, source_bins = _pair_table_bytes(kernel_name, options['n_per_var'], options['b_max'])
            # (the int32 counts and the float32 marginals of the pair, in the segments of the PyTorch allocator)
            need += device_reserved_bytes(index, 4 * target_bins * target_bins * source_bins,
                                          table - 4 * target_bins * target_bins * source_bins)
            what = (f"the workspace of the pair of a target with {target_bins} bins and a source with {source_bins} "
                    f"bins ({table:,} bytes of target bins^2 x source bins int32 counts and the marginals; a pair is not "
                    f"split) with {what}")
        return need, what

    # (the Benjamini-Hochberg step runs on the host when it does not fit the device, _bh_selected)
    after, after_what = 0, ''
    if p_method == 'pooled' and n_used >= 3:
        # (the symmetric guard of a shift of one series computes the pooled values of a pair from all its surrogates)
        guarded = shuffle_method in ('circular', 'mirror') and segments is None
        pooled = _pooled_device_bytes(n_tested, n_used, guarded)
        if pooled > after:
            after, after_what = pooled, f"the pooled p-value step of {n_used} surrogates for one tested pair"
    place = torch.device(device)
    main = (place.index if place.index is not None else torch.cuda.current_device()) if place.type == 'cuda' else None
    indices = _test_device_indices(options, device)
    for index in indices + ([main] if main is not None and main not in indices else []):
        need, what = path_bytes(index) if index in indices else (0, '')
        if index == main and after > need:
            need, what = after, after_what
        room = _device_room(index)
        if need > room[0]:
            raise _room_refusal(index, need, what, *room,
                                prefix=f"kernel {kernel_name!r} cannot run this test on cuda:{index}: ")


def _check_kernel_of_test(kernel_name, options, n_time, device, on_gpu, n_kernels: int = 1) -> None:
    """The kernel of a surrogate test and the place where it runs (``on_gpu``: the test runs on CUDA devices),
    checked before any computation: ValueError when the kernel does not run there (a GPU kernel with device='cpu'
    or a CPU device list, the CPU-Kernel being replaced on a GPU by _kernel_of_device), or when it cannot hold the
    declared largest bin count ``b_max`` (when given). The rule of compute() for the kernel (TEKernel.supports:
    CPU-Kernel 1 to 1024 bins, GEMM-B2 two bins, Full-SMEM b_max^3 at most 65,536 cells with its layout within
    ORDER_SHARED_BYTES, which compute() runs through the GMEM kernel on a device with less shared memory), and on the
    GPU the memory of every device of the test: for Adaptive-SMEM (with ``n_per_var``) whose largest pair runs in
    global memory (_pairs_in_global_memory) the workspace of that pair in the global-memory kernels
    (_pair_table_bytes, 4 (b1^2 b2 + b1^2 + b1 b2 + b1) bytes for the two largest bin counts b1 >= b2; a pair is not
    split) and the reserve of these kernels, and for Scatter-Add its tensors of one pair
    (scatter_add._peak_bytes_per_pair), within the bytes that this process can take on the device (_device_room). The tensors of the loop path
    come on top (_check_loop_device_memory, checked by the test before it runs that path)."""
    try:
        kernel = get_kernel(kernel_name)
    except KeyError:
        return
    from tenex.kernels.metal import MetalKernel
    if isinstance(kernel, MetalKernel):
        from tenex.kernels.backends import backends
        if on_gpu:
            raise ValueError("Metal surrogate kernels cannot run on CUDA")
        backends.get('metal').capabilities(())
        b = options.get('b_max')
        if isinstance(b, (int, np.integer)) and not kernel.accepts_bins(int(b)):
            raise ValueError(f"kernel {kernel_name!r} cannot hold b_max={b} bins on Metal")
        return
    if kernel.name == 'CPU-Kernel' and on_gpu:
        # on a GPU the surrogates take the kernel that compute() selects there (_kernel_of_device)
        return
    here = kernel.supports(2, bool(on_gpu), 1 << 30, 0, None, False)
    there = kernel.supports(2, not on_gpu, 1 << 30, 0, None, False)
    if not here and there:
        place = 'on a CUDA device' if not on_gpu else 'on the CPU'
        raise ValueError(f"kernel {kernel_name!r} runs {place}, but the test runs on device={device!r} "
                         f"(devices={options.get('devices')!r}): test a result of that kernel on its device, or a "
                         f"result of the kernel of this device")
    b_max = options.get('b_max')
    if b_max is None or isinstance(b_max, (bool, np.bool_)) or not isinstance(b_max, (int, np.integer)):
        return
    b = int(b_max)
    from tenex.kernels import compute_smem_bytes
    if not kernel.supports(b, bool(on_gpu), 1 << 30,
                           compute_smem_bytes(b, int(n_time), int(n_kernels), int(options.get('tau', 1))),
                           None, False):
        raise ValueError(f"kernel {kernel_name!r} cannot hold b_max={b} bins on "
                         f"{'a CUDA device' if on_gpu else 'the CPU'} (the rule of compute() for the kernel)")
    if not on_gpu:
        if kernel_name == 'Scatter-Add':
            # its tensors of one pair in the host memory available now
            from tenex.kernels.scatter_add import _peak_bytes_per_pair
            need = _peak_bytes_per_pair(b, int(n_time), 1, int(options.get('tau', 1)))
            have = _available_host_bytes()
            if have is not None and need > have:
                from tenex._memory_plan import refusal
                raise refusal("one pair (the tensors of its batch)", need, have, memory='host',
                              prefix=f"kernel 'Scatter-Add' cannot hold b_max={b} bins on the CPU: ")
        return
    if not torch.cuda.is_available() or _ROOM_DEFERRED.get():
        return
    for index in _test_device_indices(options, device):
        if kernel_name in ('Full-SMEM', 'GEMM-B2'):
            # the rule of the kernel bounds b_max to 40 and 2 bins: tables of at most 256 KiB for a pair
            continue
        if kernel_name == 'Scatter-Add':
            # (the tensors of a batch of one pair at each of its steps, in the segments of the PyTorch allocator)
            from tenex.kernels.scatter_add import _batch_reserved_bytes
            need = _batch_reserved_bytes(b, int(n_time), 1, int(options.get('tau', 1)), device=index)
            room = _device_room(index)
            have = room[0]
            what = _room_refusal(index, need, "one pair (the tensors of its batch)", *room,
                                 prefix=f"kernel {kernel_name!r} cannot hold b_max={b} bins on cuda:{index}: ")
        else:
            if options.get('n_per_var') is None:
                continue
            if not _pairs_in_global_memory(kernel_name, dict(options, b_max=b), n_time, n_kernels, index):
                # every pair runs in shared memory: no workspace in global memory
                continue
            table, target_bins, source_bins = _pair_table_bytes(kernel_name, options['n_per_var'], b)
            # (the int32 counts and the marginals of the pair, its arrays and those of each variable in the launch,
            # in the segments of the PyTorch allocator)
            counts_bytes = 4 * target_bins * target_bins * source_bins
            need = device_reserved_bytes(index, counts_bytes, table - counts_bytes, _GLOBAL_PLAN_RESERVE_BYTES,
                                         _GLOBAL_PLAN_VARIABLE_BYTES * len(options['n_per_var']))
            room = _device_room(index)
            have = room[0]
            what = _room_refusal(
                index, need, f"the workspace of the pair of a target with {target_bins} bins and a source with "
                f"{source_bins} bins ({table:,} bytes of target bins^2 x source bins int32 counts and the marginals; a "
                f"pair is not split) and its arrays in the launch of the global-memory kernels "
                f"({_GLOBAL_PLAN_RESERVE_BYTES} bytes for the pair and {_GLOBAL_PLAN_VARIABLE_BYTES} for each "
                f"variable)", *room, prefix=f"kernel {kernel_name!r} cannot hold b_max={b} bins on cuda:{index}: ")
        if need > have:
            raise what


def _check_fused_shared_memory(kernel_name, options, n_time, n_kernels, device) -> None:
    """A forced fused path with a given b_max: the layout of the fused kernel must fit the shared memory of every device of the
    test and ORDER_SHARED_BYTES, as the fused path checks before it runs. RuntimeError ('fused path preflight
    failed') otherwise, before any computation (so NetWeaver refuses the request before it releases the device
    copies)."""
    b_max = options.get('b_max')
    if b_max is None or kernel_name not in ('Full-SMEM', 'Adaptive-SMEM') or not torch.cuda.is_available():
        return
    from tenex.kernels import ORDER_SHARED_BYTES
    tau = int(options.get('tau', 1))
    N = (int(n_time) - tau) * int(n_kernels)
    b = int(b_max)
    if kernel_name == 'Full-SMEM':
        from tenex.kernels.full_smem import _block_size
        from tenex.kernels.full_smem_surrogate_testing import SMALLEST_BLOCK_SIZE
        from tenex.kernels.full_smem_surrogate_testing import _load_module as _load_fused
        block_bins = _full_smem_block_bins(options.get('bin_max_alg'), int(n_time), int(n_kernels), tau)
        block = max(SMALLEST_BLOCK_SIZE, _block_size(N, b, block_bins))
        need = b ** 3 * 4 + b * b * 4 * 2 + b * 4 + (block // 32) * 4
    else:
        from tenex.kernels.adaptive_smem_surrogate_testing import _select_block_size_for_pairfree
        from tenex.kernels.adaptive_smem_surrogate_testing import _smem_bytes_for_pair
        from tenex.kernels.adaptive_smem_surrogate_testing import _load_module as _load_fused
        need = _smem_bytes_for_pair(b, b, _select_block_size_for_pairfree(N) // 32)      # b_max = max(n_per_var)
    try:
        module = _load_fused()
    except DeviceLeaseError:
        raise                               # a request of the GPUs that failed, not a kernel that cannot be loaded
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(f"fused path preflight failed: the fused {kernel_name} kernel cannot be loaded "
                           f"({error})") from error
    have = _fused_shared_limit(module, _test_device_indices(options, device))
    if need > min(have, ORDER_SHARED_BYTES):
        raise RuntimeError(f"fused path preflight failed: {kernel_name} fused path needs {need} B SMEM but device "
                           f"opt-in is {have} B")


def check_surrogate_loop_memory(options, kernel_name, bins, device) -> None:
    """The device memory of the established path of a test on CUDA devices for the bins ``bins`` of the test ((n, T)
    or (n, T, K), an array or a tensor) and the registered ``kernel_name``: the workspace of a pair of the kernel in
    global memory (_check_kernel_of_test) and the tensors of the path (_check_loop_device_memory) within the room of
    each device. ValueError before any computation (NetWeaver: before it releases the device copies of the result,
    which count as room inside _releasing, or makes released copies again)."""
    if bins is not None and not hasattr(bins, 'shape'):
        bins = np.asarray(bins)
    if bins is None or len(tuple(bins.shape)) < 2 or not isinstance(kernel_name, str):
        return
    shape = tuple(bins.shape)
    n_kernels = int(shape[2]) if len(shape) == 3 else 1
    _check_kernel_of_test(kernel_name, options, int(shape[1]), device, True, n_kernels)
    _check_loop_device_memory(kernel_name, options, int(shape[0]), int(shape[1]), n_kernels, device,
                              _device_bin_bytes(bins.dtype))


def check_surrogate_store(options, kernel_name, n_time, device, n_variables) -> None:
    """MemoryError when the pooled test of the established path would store more surrogate values on the host
    (4 bytes for each tested pair and surrogate) than half of the available host memory (_available_host_bytes).
    The native test of the CPU (CPU-Kernel, circular, pooled) keeps no store. Checked before any computation
    (NetWeaver: before the result is released)."""
    if n_time is None or options.get('p_method', 'pooled') != 'pooled':
        return
    shuffle_method = _shuffle_of(options, n_time=n_time)
    segments = options.get('segments')
    n_used = _surrogates_used(_resolve_surrogates(options.get('n_surrogates'), n_time, shuffle_method, segments),
                              n_time, shuffle_method, segments)
    if isinstance(kernel_name, str):
        try:
            kernel_name = get_kernel(kernel_name).name
        except KeyError:
            pass
    on_gpu = bool(options.get('devices')) or torch.device(device).type == 'cuda'
    native_cpu = (not on_gpu and (shuffle_method == 'circular' or (shuffle_method == 'mirror' and segments is None))
                  and n_used >= 3 and kernel_name == 'CPU-Kernel'
                  and _forced_path() is not True
                  and (_hooks.get('surrogate_cpu') or '').strip().lower() != 'python')
    if native_cpu:
        return
    sources = options.get('sources')
    n_tested = (n_variables if sources is None else len(np.unique(np.asarray(sources)))) * (n_variables - 1)
    need = n_tested * n_used * 4
    avail = _available_host_bytes()
    if avail is not None and 2 * need > avail:
        raise MemoryError(
            f"p_method='pooled' stores {n_tested:,} pairs x "
            f"{n_used} surrogates ({need / 2**30:.1f} GiB), but only "
            f"{avail / 2**30:.1f} GiB of host memory is available. Restrict "
            f"the tested pairs with sources=..., use fewer surrogates, or "
            f"use p_method='scaled_chi2'."
        )


def native_forward_reason(result, device, kwargs, sources) -> str | None:
    """Why NetWeaver.infer('surrogate_test') cannot run natively on ``result``, or None when it can.

    Decided before any computation. The native test is the pooled test with
    the mirrored window or the circular shift of one series (the circular shift
    of several series) on the device-resident bins of a native result, on their
    device, for every pair (the established path also reports surrogate
    moments of untested pairs when sources are given), with final bins of at
    most 255 values and a surrogate store that fits in the free device
    memory, or else in the available host memory (the native pipeline then
    streams the store through the host, with the same bits).
    """
    if getattr(result, 'bins_device', None) is None or getattr(result, 'matrix_device', None) is None:
        return 'the result is not device-resident'
    if result.n_bins is None or result.bin_max > 255:
        return 'the bins need more than 255 values'
    if device.type != 'cuda' or device != result.matrix_device.device:
        return 'the request names another device'
    if sources is not None or getattr(result, 'sources', None) is not None:
        return 'sources are given'
    # (either default shift of one series runs natively: the rule of its length and bins is applied by the test)
    shuffle = _shuffle_of(kwargs, getattr(result, 'segments', None))
    if shuffle not in ('mirror', 'circular') or kwargs.get('p_method', 'pooled') != 'pooled':
        return 'the shuffle or p-value method is not mirror or circular / pooled'
    if shuffle == 'mirror' and getattr(result, 'segments', None) is not None:
        return 'the mirrored window of several series runs on the established path'
    for key in ('block_length', 'strata_key'):
        if kwargs.get(key) is not None:
            return f'{key} is given'
    if _forced_path() is not None:
        return 'the path of the established test is forced'
    devices = kwargs.get('devices')
    if devices is not None and list(devices) not in ([], [device.index]):
        return 'several devices are requested' if len(devices) > 1 else 'the request names another device'
    if kwargs.get('kernel') not in (None, result.kernel):
        return 'another kernel is requested'
    for key in ('bin_data', 'n_per_var', 'b_max', 'bin_max_alg'):
        if kwargs.get(key) is not None:
            return f'{key} is given'
    n_surrogates = kwargs.get('n_surrogates')
    if n_surrogates is not None and not 3 <= int(n_surrogates) <= 1024:
        return 'the native test needs 3 to 1024 surrogates'
    # The store of the surrogate values does not limit the request: the native pipeline keeps it in device
    # memory, streams it through a host store in tiles, or recomputes the surrogates of each tile without a
    # store, chosen from the sizes before the computation (same bits in every mode).
    return None


@keeps_current_device(lambda *args, **kwargs: torch.cuda.is_available())
def _native_test_bytes(result, kwargs) -> int:
    """The device memory of the pooled null of the native test of ``result`` in memory (the rule of the native
    pipeline): the larger of the surrogate passes (4 bytes for each null value and each pair, one row of rotated
    sources beside the bins of every gene, 4 bytes for each gene and surrogate and 8 for each gene) and the statistics
    (4 bytes for each null value, 16 and 8 for each value of the largest stratum, taken as the null values of an
    equal share of the strata, and 72 for each pair), with n (n - 1) pairs and the surrogates that the test uses."""
    bins = result.bins_device
    n, n_time = int(bins.shape[0]), int(bins.shape[1])
    segments = getattr(result, 'segments', None)
    shuffle = _shuffle_of(kwargs, segments, n_time, int(result.bin_max))
    used = _surrogates_used(max(3, _resolve_surrogates(kwargs.get('n_surrogates'), n_time, shuffle, segments)),
                            n_time, shuffle, segments)
    pairs = n * (n - 1)
    null = pairs * int(used)
    # the native test takes the bins as uint8, one byte for each value
    passes = 4 * null + 4 * pairs + int(bins.numel()) + 4 * int(used) * n + 8 * n
    return max(passes, 4 * null + 24 * null // max(1, int(kwargs.get('n_strata', 10))) + 72 * pairs)


def native_surrogate_test(result, variable_names, device, kwargs) -> 'NetworkResult':
    """NetWeaver.infer('surrogate_test') on the device-resident bins of a native result.

    One native call: the TE of the observed bins and of every surrogate (the
    mirrored window or the circular shift of the sources, _shuffle_of), the
    float64 moments in surrogate order, the stratified pooled
    null, BH and the edges. The outputs equal those of the established path
    bit for bit (see native_forward_reason for the conditions).
    """
    from tenex.kernels import _check_shared_memory_limit
    from tenex.native import _native_extension
    from tenex.result import _to_host
    # a malformed shared memory limit (the hook shared_memory_limit) is refused before any work, as on the established path
    _check_shared_memory_limit()
    native = _native_extension()
    bins = result.bins_device
    bins = bins.view(torch.uint8) if bins.dtype == torch.int8 else bins.to(torch.uint8)
    n_per_var = torch.as_tensor(np.asarray(result.n_bins, dtype=np.int32), device=bins.device)
    requested = kwargs.get('n_surrogates')
    n_time = int(bins.shape[1])
    # several series (the series starts of the result): every source rotated within each series
    segments = getattr(result, 'segments', None)
    shuffle = _shuffle_of(kwargs, segments, n_time, int(result.bin_max))
    n_surrogates = _resolve_surrogates(requested, n_time, shuffle, segments)
    # A series with fewer than 3 rotations (T <= 3) has R < 3 surrogates by default: the native test takes 3, uses
    # the R rotations (the exact rotation test) and gives every pair p = 1, as the established path does.
    native_count = max(3, n_surrogates)
    fdr = float(kwargs.get('fdr', 0.01))
    # The TE matrix of the run that made the bins, when it is still on their device: the native test reads the
    # observed pair values from it instead of a TE pass over the observed bins (the same values).
    observed = result.matrix_device
    if observed is not None and (observed.device != bins.device or observed.dtype != torch.float32
                                 or tuple(observed.shape) != (bins.shape[0], bins.shape[0])):
        observed = None
    # the device of the bins is current during the call, whatever device the caller has made current
    with torch.cuda.device(bins.device):
        raw = native.run_bins(
            bins.contiguous(), n_per_var, int(result.bin_max_alg), int(result.tau), None, fdr, False, 0.0,
            native_count, int(kwargs.get('seed', 42)), int(kwargs.get('n_strata', 10)),
            int(kwargs.get('min_distinct', 10)), True, True, True,
            observed=None if observed is None else observed.contiguous(),
            **({} if segments is None else {'segments': np.ascontiguousarray(segments, dtype=np.int64)}),
            mirror=shuffle == 'mirror')
    src = np.asarray(raw['edge_sources'], dtype=np.int64)
    tgt = np.asarray(raw['edge_targets'], dtype=np.int64)
    order = np.lexsort((tgt, src))
    pairs = np.stack((src[order], tgt[order]), axis=1)
    grn = make_grn(np.asarray(variable_names), pairs, np.asarray(raw['edge_te'])[order])
    vprint(f"[TENEX] surrogate_test: native, {len(grn)} significant edges (FDR<{fdr})")
    from tenex.inference.result import NetworkResult
    return NetworkResult(
        'surrogate_test', 'histogram', grn, variable_names=np.asarray(variable_names),
        observed_te=_to_host(raw['te_matrix']),
        mean_surrogate_te=_to_host(raw['mean_surrogate_te']),
        std_surrogate_te=_to_host(raw['std_surrogate_te']),
        effective_te=_to_host(raw['effective_te']),
        p_values=_to_host(raw['p_values']),
        n_surrogates=None if requested is None else int(requested),
        n_surrogates_used=_surrogates_used(n_surrogates, n_time, shuffle, segments),
        shuffle_method=shuffle, p_method='pooled', block_length=None, fdr=fdr,
        plan={'device': str(device), 'path': 'native', 'path_reason': None})


# Reasons for the established path that the request did not ask for (announced once per process on CUDA); the
# others are options of the request (another shuffle, p-value method, kernel, device set or surrogate count).
IMPLICIT_ESTABLISHED_REASONS = frozenset({
    'the result is not device-resident', 'the bins need more than 255 values', 'sources are given'})


# The file cache of a cgroup that the kernel reclaims when the cgroup reaches its memory limit: the clean pages of both
# file LRU lists (reclaim under memory.max or memory.limit_in_bytes moves pages of the active list to the inactive
# list and frees the clean ones of either, mm/vmscan.c), without the dirty pages and the pages under writeback, which
# are written before they can be freed. The keys of memory.stat (hierarchical for the cgroup and its children):
# cgroup v2, then cgroup v1. Shared memory (tmpfs) lies on the anonymous lists and is not counted.
_RECLAIMABLE_FILE = {True: (('active_file', 'inactive_file'), ('file_dirty', 'file_writeback')),
                     False: (('total_active_file', 'total_inactive_file'), ('total_dirty', 'total_writeback'))}


# The largest count of a cgroup file: larger values (and sums) saturate here, as in the native pipeline.
_COUNT_LIMIT = (1 << 63) - 1


def _cgroup_count(token: bytes) -> int | None:
    """A count of a cgroup file: a field of ASCII digits only (no sign, no unit), saturated at 2**63 - 1, or None for
    another field (the parse rule of the native pipeline). The lines of memory.stat are split at newlines and their
    fields at ASCII white space, and a line that is not a name and such a count is skipped. A field of any length is
    read: leading zeros do not change the count, and more than 19 significant digits saturate without int()."""
    if not token or not token.isdigit():
        return None
    digits = token.lstrip(b'0')
    if len(digits) > len(str(_COUNT_LIMIT)):
        return _COUNT_LIMIT
    return min(int(digits or b'0'), _COUNT_LIMIT)


# Pages that the kernel charges to a cgroup at once on one CPU and keeps there for the next allocations of the cgroup on
# that CPU (MEMCG_CHARGE_BATCH of the memory controller, include/linux/memcontrol.h): memory.current counts them while
# no page holds them yet, a CPU that runs a task of the cgroup for the first time takes a batch, and the cached batches
# of the other CPUs are given back only after an allocation at the limit failed, which can end in the out-of-memory
# killer first (a cgroup with a few MB to spare ended so, 64 CPUs, measured). The room leaves one batch for each CPU on
# which the process can run (_usable_cpus).
_MEMCG_CHARGE_BATCH = 64


def _cpu_list_count(text: str) -> int | None:
    """The CPUs of a CPU list of the kernel ("0-3,8,10-11"), or None for a text that is not one."""
    count = 0
    for part in text.strip().split(','):
        if not part:
            continue
        bounds = part.split('-')
        if len(bounds) > 2 or not all(b.isdigit() for b in bounds):
            return None
        first, last = int(bounds[0]), int(bounds[-1])
        if last < first:
            return None
        count += last - first + 1
    return count or None


def _cgroup_cpus(proc_cgroup: str = '/proc/self/cgroup', root: str = '/sys/fs/cgroup') -> int | None:
    """The CPUs that the cpuset of the cgroup of this process allows (cgroup v2 cpuset.cpus.effective, cgroup v1
    cpuset.effective_cpus of the cpuset controller), or None where no cpuset file tells."""
    try:
        with open(proc_cgroup) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        if parts[1] == '':
            name = root + ('' if parts[2] == '/' else parts[2]) + '/cpuset.cpus.effective'
        elif 'cpuset' in parts[1].split(','):
            name = root + '/cpuset' + ('' if parts[2] == '/' else parts[2]) + '/cpuset.effective_cpus'
        else:
            continue
        try:
            with open(name) as f:
                count = _cpu_list_count(f.read())
        except OSError:
            continue
        if count is not None:
            return count
    return None


def _usable_cpus() -> int:
    """The CPUs on which the tasks of this process can take charges: the smallest of the configured CPUs, the online
    CPUs, the CPUs of the affinity mask of the process and those of the cpuset of its cgroup (each where the platform
    tells it), at least 1."""
    counts = []
    for name in ('SC_NPROCESSORS_CONF', 'SC_NPROCESSORS_ONLN'):
        try:
            value = int(os.sysconf(name))
        except (ValueError, OSError, AttributeError):
            continue
        if value > 0:
            counts.append(value)
    try:
        counts.append(len(os.sched_getaffinity(os.getpid())))
    except (AttributeError, OSError):
        pass
    cpuset = _cgroup_cpus()
    if cpuset is not None:
        counts.append(cpuset)
    if not counts:
        counts.append(os.cpu_count() or 1)
    return max(1, min(counts))


def _charge_batches() -> int:
    """The bytes of one charge batch (_MEMCG_CHARGE_BATCH pages) for each CPU on which the process can run
    (_usable_cpus)."""
    try:
        page = int(os.sysconf('SC_PAGE_SIZE'))
    except (ValueError, OSError, AttributeError):
        page = 4096
    return _usable_cpus() * _MEMCG_CHARGE_BATCH * max(1, page)


def _cgroup_room_bytes(proc_cgroup: str = '/proc/self/cgroup', root: str = '/sys/fs/cgroup') -> int | None:
    """The memory that the cgroups of this process leave (a container or a batch job): the smallest limit minus usage
    over the cgroup of the process and its parents, or None without a limit (the rule of the native pipeline). The
    usage leaves out the file cache that the kernel reclaims when the cgroup reaches its limit (_RECLAIMABLE_FILE) and
    counts one charge batch for each CPU (_charge_batches): cgroup v2 memory.max - (memory.current - (active_file +
    inactive_file - file_dirty - file_writeback)) - batches, cgroup v1 memory.limit_in_bytes - (memory.usage_in_bytes -
    (total_active_file + total_inactive_file - total_dirty - total_writeback)) - batches, the keys of memory.stat. ``proc_cgroup`` and ``root`` name the files of the process (the v1
    controller lies in ``root``/memory). The files are read as bytes: the lines of ``proc_cgroup`` are split at newlines
    (a trailing carriage return dropped), a cgroup path is taken as it is written, its parent ends at its last '/'
    ('/' for a path with no other '/'), and a path with a NUL byte names no file."""
    def text(path):
        if b'\0' in path:
            raise OSError('a cgroup path with a NUL byte names no file')
        with open(os.fsdecode(path), 'rb') as f:
            data = f.read()
        return data.encode() if isinstance(data, str) else data

    def number(path):
        try:
            fields = text(path).split()
        except OSError:
            return None
        return _cgroup_count(fields[0]) if fields else None

    def reclaimable(path, v2):
        values = {}
        try:
            lines = text(path).split(b'\n')
        except OSError:
            lines = []
        for line in lines:
            fields = line.split()
            value = _cgroup_count(fields[1]) if len(fields) == 2 else None
            if value is not None:
                values[fields[0]] = value
        clean, written = _RECLAIMABLE_FILE[v2]
        return max(0, min(_COUNT_LIMIT, sum(values.get(key.encode(), 0) for key in clean))
                   - min(_COUNT_LIMIT, sum(values.get(key.encode(), 0) for key in written)))
    try:
        lines = [line.rstrip(b'\r\n') for line in text(os.fsencode(proc_cgroup)).split(b'\n')]
    except OSError:
        return None
    root = os.fsencode(root)
    room = None
    for line in lines:
        parts = line.split(b':', 2)
        if len(parts) != 3:
            continue
        v2 = parts[1] == b''
        if not v2 and b'memory' not in parts[1].split(b','):
            continue
        base = root if v2 else root + b'/memory'
        names = (b'/memory.max', b'/memory.current') if v2 else (b'/memory.limit_in_bytes', b'/memory.usage_in_bytes')
        path = parts[2]
        while True:
            folder = base + (b'' if path == b'/' else path)
            limit = number(folder + names[0])
            usage = number(folder + names[1])
            if limit is not None and 0 <= limit < (1 << 60) and usage is not None:
                # the reclaimable file cache of the cgroup is room, not usage; the charges that the CPUs may batch
                # for the cgroup are not (_charge_batches)
                cache = reclaimable(folder + b'/memory.stat', v2)
                left = max(0, limit - max(0, usage - cache) - _charge_batches())
                room = left if room is None else min(room, left)
            if path in (b'', b'/'):
                break
            slash = path.rfind(b'/')
            path = b'/' if slash <= 0 else path[:slash]
    return room


def _available_host_bytes() -> int | None:
    """Available host memory: MemAvailable on Linux, or the room that a cgroup memory limit leaves when that is
    smaller (a container or a batch job, _cgroup_room_bytes; an emulated host of the tests, _emulated_host_room), or
    None if unknown."""
    value = None
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    value = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if value is None:
        try:
            import os
            value = int(os.sysconf('SC_AVPHYS_PAGES')) * int(os.sysconf('SC_PAGE_SIZE'))
        except (ValueError, OSError, AttributeError):
            value = None
    room = _cgroup_room_bytes()
    if room is not None and (value is None or room < value):
        value = room
    emulated = _emulated_host_room()
    if emulated is not None and (value is None or emulated < value):
        value = emulated
    return value


def _release_free_heap() -> None:
    """Give the freed memory that the C library keeps in the heap of the process back to the system (malloc_trim of
    the GNU C library; nothing elsewhere), so that the available host memory counts it: a selection after an estimator
    on the CPU can reuse it, and the check of its plan reads it."""
    import ctypes
    import sys
    if not sys.platform.startswith('linux'):
        return
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):
        return
    trim.argtypes = [ctypes.c_size_t]
    trim(0)


def _resident_bytes() -> int | None:
    """The resident memory of this process: Rss of /proc/self/smaps_rollup, which the kernel counts from the page
    tables (exact), else /proc/self/statm (per-CPU counters that the kernel reports approximately, several MB low on a
    host of many CPUs), or None where it is unknown."""
    import os
    try:
        with open('/proc/self/smaps_rollup') as f:
            for line in f:
                if line.startswith('Rss:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * int(os.sysconf('SC_PAGE_SIZE'))
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _emulated_host_room() -> int | None:
    """The room of an emulated host for the tests (the hook host_capacity of tenex._hooks, "capacity:base": a host of
    capacity bytes whose use is the resident memory of this process above base bytes, as a cgroup limit counts it),
    or None without the hook."""
    from tenex import _hooks
    text = _hooks.get('host_capacity')
    if not text:
        return None
    capacity, base = (int(v) for v in str(text).split(':'))
    resident = _resident_bytes()
    return max(0, capacity - max(0, (resident or base) - base))


def _source_shift_pairs(n_vars: int, device, max_pairs: int | None = None, pair_bytes: int = 0,
                        first_target: int = 0, end_target: int | None = None):
    """Blocks of targets [t0, t1) with their pairs (target, n_vars + source), source != target, in the pair-free
    order (target-major, sources ascending): the pairs of the bins of 2 n_vars rows [observed; shifted] whose TE is
    the surrogate TE from the shifted source to the unshifted target, for the targets [first_target, end_target)
    (all by default). At most max_pairs pairs in a block, or with max_pairs None as many targets as the memory
    available on ``device`` holds: _SHIFT_PAIR_BYTES for each pair (its int64 pair, the temporaries of its
    construction and its float32 value) and ``pair_bytes`` that the kernel of the caller takes for it. The values of
    the pairs do not depend on the blocks."""
    end_target = n_vars if end_target is None else int(end_target)
    if max_pairs is None:
        from tenex._memory_plan import items
        from tenex._memory_plan import room
        from tenex._memory_plan import tensor_items
        unknown = max(1, (1 << 22) // max(1, n_vars - 1))
        if torch.device(device).type == 'cuda':
            # the tensors of the pairs of a target (the int64 target, slot, comparison and source, the stacked pair,
            # the float32 value and what the kernel takes), in the segments of the PyTorch allocator
            per_block = tensor_items(n_vars, tuple(size * max(1, n_vars - 1) for size in
                                                   (8, 8, 8, 8, 16, 4, int(pair_bytes))), room(device),
                                     unknown=unknown, device=device)
        else:
            per_block = items(n_vars, (_SHIFT_PAIR_BYTES + int(pair_bytes)) * max(1, n_vars - 1), room(device),
                              unknown=unknown)
    else:
        per_block = max(1, max_pairs // max(1, n_vars - 1))
    for t0 in range(int(first_target), end_target, per_block):
        t1 = min(end_target, t0 + per_block)
        target = torch.arange(t0, t1, device=device).repeat_interleave(n_vars - 1)
        slot = torch.arange(n_vars - 1, device=device).repeat(t1 - t0)
        source = slot + (slot >= target).to(torch.int64)
        yield t0, t1, torch.stack([target, source + n_vars], dim=1).contiguous()


def _kernel_pair_bytes(kernel_name, b_max, T=1, K=1, tau=1) -> int:
    """The device bytes that the kernel ``kernel_name`` takes for one pair of b_max bins besides the pair list and the
    values: the tensors of a pair of Scatter-Add, the workspace of a pair of GMEM (target bins^2 x source bins int32
    counts and the float32 marginals), nothing for the shared-memory kernels."""
    b = int(b_max)
    if kernel_name == 'Scatter-Add':
        from tenex.kernels.scatter_add import _peak_bytes_per_pair
        return int(_peak_bytes_per_pair(b, int(T), int(K), int(tau)))
    if kernel_name == 'GMEM':
        return 4 * (b * b * b + b * b + b * b + b)
    return 0


# Bytes of one pair of a block of _source_shift_pairs: the int64 target, slot and source, the stacked int64 pair and
# its float32 value.
_SHIFT_PAIR_BYTES = 52


def _shift_piece_sizes(pairs: int, kernel_bytes: int = 0) -> list:
    """The device blocks of one launch of source_shift_targets over ``pairs`` pairs: the int64 targets, slots, cast
    mask and sources, the stacked pairs and a float32 value of _source_shift_pairs (_SHIFT_PAIR_BYTES), the bool mask,
    the ``kernel_bytes`` of a pair (the workspace of GMEM), the values of the kernel and their copy back to the device,
    and the blocks of the launch of a pair list (tenex.kernels.pair_chunk: its list, values and the five int64
    temporaries of its checks)."""
    return ([8 * pairs] * 4 + [16 * pairs, 4 * pairs, pairs, kernel_bytes * pairs, 4 * pairs, 4 * pairs] +
            [16 * pairs, 4 * pairs] + [8 * pairs] * 5)


def _pairfree_to_matrix(entropies: np.ndarray, n_vars: int) -> np.ndarray:
    """Reshape pair-free (n_pairs,) entropies into (n, n) TE matrix.

    Pair ordering used by the kernels:
      ``pair_id = target * (n - 1) + src_local``, with ``src_local``
      skipping the diagonal.

    Returns a matrix indexed as ``result[i, j] = TE(i -> j)``.
    """
    nm1 = n_vars - 1
    matrix = np.zeros((n_vars, n_vars), dtype=np.float32)
    ent2d = entropies.reshape(n_vars, nm1)
    for i in range(n_vars):
        matrix[i, :i] = ent2d[i, :i]
        matrix[i, i + 1:] = ent2d[i, i:]
    return matrix.T  # [i, j] = TE(i -> j)


def _pairfree_to_matrix_gpu(entropies: torch.Tensor, n_vars: int) -> torch.Tensor:
    """GPU version of :func:`_pairfree_to_matrix`.

    ``ent2d[t, src_local]`` is the TE of pair (target=t, source=src_local
    with src_local mapping around the diagonal). We want
    ``M[i, j] = TE(i -> j)`` where ``j != i``:

        result_intermediate[t, j] = ent2d[t, j - (1 if j > t else 0)]
                                   (diagonals zero)
        M = result_intermediate.T

    Fully vectorized; runs in one kernel launch for each elementwise op.
    """
    nm1 = n_vars - 1
    device = entropies.device
    ent2d = entropies.view(n_vars, nm1)
    row_idx = torch.arange(n_vars, device=device).view(n_vars, 1)
    col_idx = torch.arange(n_vars, device=device).view(1, n_vars)
    off_diag = col_idx != row_idx
    # src_local = j - (1 if j > t else 0); clamped for the diagonal column
    # (its value doesn't matter because we mask it out).
    src_local = (col_idx - (col_idx > row_idx).to(torch.long)).clamp(min=0, max=nm1 - 1)
    src_local = src_local.expand(n_vars, n_vars)
    matrix = ent2d.gather(1, src_local)
    matrix = matrix * off_diag.to(matrix.dtype)
    return matrix.T.contiguous()


def _full_smem_block_bins(bin_max_alg, T: int, K: int, tau: int) -> int | None:
    """The bin count that sets the ``Full-SMEM`` block of a result, as in ``compute()`` and the native test:
    ``bin_max_alg`` (the largest bin count before the bins were merged) when that count selects the ``Full-SMEM``
    layout, else None (the block follows ``b_max``)."""
    if bin_max_alg is None:
        return None
    from tenex.kernels import ORDER_SHARED_BYTES
    from tenex.kernels import compute_smem_bytes
    bins = int(bin_max_alg)
    if bins ** 3 <= 65536 and compute_smem_bytes(bins, T, K, tau) <= ORDER_SHARED_BYTES:
        return bins
    return None


class _PairfreeTensorCall:
    """Caches per-(kernel_name, T, K, tau, b_max) launch params so the
    surrogate loop does not re-derive block_size / SMEM layout each call.

    Returns entropies as a GPU ``torch.Tensor`` — the existing
    :func:`kernel.compute_pairfree` wrappers always perform an implicit
    D2H via ``.cpu().numpy()``; for the GPU-accumulator loop we need to
    keep them on the device.
    """

    def __init__(
        self,
        kernel_name: str,
        bin_arrs: torch.Tensor,
        n_per_var: torch.Tensor,
        b_max: int,
        tau: int,
        n_vars: int,
        smallest_block_size: int = 128,
        block_bins: int | None = None,
    ):
        self.kernel_name = kernel_name
        self.n_vars = n_vars
        self.tau = tau
        self.n_pairs_total = n_vars * (n_vars - 1)
        self.T, self.K = bin_arrs.shape[1], bin_arrs.shape[2]
        L = self.T - tau
        N = L * self.K
        self.n_per_var = n_per_var.contiguous()
        self.mixed_plan = False
        self.full_in_global = False
        self.pairs = None

        if kernel_name == 'Full-SMEM':
            from tenex.kernels.full_smem import _load_module, _block_size
            self.mod = _load_module()
            self.b_max = b_max
            self.b2 = b_max * b_max
            self.b3 = self.b2 * b_max
            # The block of compute() (from block_bins when given, the bin count before the bins were merged), at
            # least 128 threads. The fused kernel of the surrogate test starts at 256.
            self.block_size = max(smallest_block_size, _block_size(N, b_max, block_bins))
            # Shared memory of the single launch (te_smem_launch_pairfree); no class execution uses more.
            self.class_bins = b_max
            self.class_shared = (self.b3 + 2 * self.b2 + b_max + self.block_size // 32) * 4
            # The plan of compute() on this device: a layout above the shared memory of a block (the opt-in size,
            # lowered by the hook shared_memory_limit) runs through the GMEM kernel with every bin count set to b_max,
            # which replays the b_max^3 index space and the block of the Full-SMEM kernel (the same values).
            with torch.cuda.device(bin_arrs.device):
                shared_limit = _device_shared_limit(int(self.mod.get_smem_optin()))
            if shared_limit <= 0:
                shared_limit = torch.cuda.get_device_properties(bin_arrs.device).shared_memory_per_block
            self.full_in_global = self.class_shared > shared_limit
        elif kernel_name == 'Adaptive-SMEM':
            from tenex.kernels import ORDER_SHARED_BYTES
            from tenex.kernels.adaptive_smem import _load_module, _next_pow2
            self.mod = _load_module()
            self.block_size = max(128, min(1024, _next_pow2(max(N, 1))))
            warps = max(1, self.block_size // 32)
            n_arr = n_per_var.cpu().numpy()
            b_max_arr = int(n_arr.max())
            self.smem_worst = int(
                (b_max_arr ** 3 + b_max_arr ** 2 * 2 + b_max_arr) * 4
                + warps * 4
            )
            self.class_bins = b_max_arr
            self.class_shared = self.smem_worst
            # A plan whose worst pair is above the shared memory (ORDER_SHARED_BYTES, the order of every GPU, or the
            # limit of this GPU) is the mixed plan of compute(): the pairs within ORDER_SHARED_BYTES replay the
            # Adaptive-SMEM block and the others the block of the global-memory kernel. The single launch below
            # holds every pair in shared memory and is not valid for such a plan.
            with torch.cuda.device(bin_arrs.device):
                shared_limit = _device_shared_limit(int(self.mod.get_smem_optin()))
            if shared_limit <= 0:
                shared_limit = torch.cuda.get_device_properties(bin_arrs.device).shared_memory_per_block
            self.mixed_plan = self.smem_worst > min(shared_limit, ORDER_SHARED_BYTES)
            self.order_shared_bytes = ORDER_SHARED_BYTES
            self.gmem_block_size = max(128, min(1024, _next_pow2(max(N, 2 * b_max_arr * b_max_arr))))
        else:
            raise NotImplementedError(
                f"_PairfreeTensorCall: {kernel_name!r} has no tensor path"
            )
        # Class execution with the dominant source bin skipped: the same TE values as the single launch, bit for
        # bit (te_pairfree_classes_launch in adaptive_smem.cu). It returns an empty tensor when it does not apply,
        # and the single launch then runs.
        from tenex.kernels.adaptive_smem import _load_module as _load_adaptive
        self.classes = getattr(_load_adaptive(), 'te_pairfree_classes_launch', None)
        self.cross_classes = getattr(_load_adaptive(), 'te_pairfree_classes_launch_cross', None)
        self.n_per_var_host = n_per_var.detach().to('cpu', torch.int32).contiguous()

    def _mixed_plan_te(self, bin_c: torch.Tensor) -> torch.Tensor:
        """TE of all ordered pairs of a plan whose worst pair is above the shared memory, with the kernels and the
        values of compute(): the class execution of the mixed plan, or the pair-based kernel with its global-memory
        fallback when the class execution does not apply."""
        launch = getattr(self.mod, 'te_pairfree_mixed_classes_launch', None)
        if launch is not None:
            te = launch(
                bin_c, self.n_per_var, self.n_per_var_host,
                self.T, self.K, self.tau, self.block_size, self.gmem_block_size, self.order_shared_bytes,
            )
            if te.numel() == self.n_pairs_total:
                return te
        from tenex.kernels.adaptive_smem import compute_te_adaptive_smem
        if self.pairs is None:
            # (target, source) of every pair in the pair-free order: pair = target * (n - 1) + source slot.
            target = torch.arange(self.n_vars, device=bin_c.device).repeat_interleave(self.n_vars - 1)
            slot = torch.arange(self.n_vars - 1, device=bin_c.device).repeat(self.n_vars)
            self.pairs = torch.stack([target, slot + (slot >= target).to(torch.int64)], dim=1).contiguous()
        te = compute_te_adaptive_smem(bin_c, self.n_per_var, self.pairs, self.tau)
        return torch.from_numpy(te).to(bin_c.device)

    def source_shift(self, observed: torch.Tensor, shifted: torch.Tensor,
                     pair_bins: torch.Tensor | None = None) -> torch.Tensor:
        """The surrogate TE of every ordered pair in the pair-free order: the TE from the shifted source (a row of
        ``shifted``) to the unshifted target (a row of ``observed``), with the kernels, blocks and values of
        __call__. The bins of 2 n rows (observed, then shifted) are computed by classes over their cross index
        (te_pairfree_classes_launch_cross), else as the pairs (target, n + source) with the pair-based kernel of
        the plan (the same values). ``pair_bins``: these 2 n rows when the caller holds them in one buffer."""
        n = self.n_vars
        if pair_bins is None:
            pair_bins = torch.cat([observed, shifted], dim=0).contiguous()
        pair_counts = torch.cat([self.n_per_var, self.n_per_var]).contiguous()
        if self.full_in_global:
            return self._full_in_global(pair_bins, n)
        if not self.mixed_plan and self.cross_classes is not None and pair_bins.is_cuda:
            te = self.cross_classes(
                pair_bins, pair_counts, torch.cat([self.n_per_var_host, self.n_per_var_host]),
                self.T, self.K, self.tau, self.block_size,
                self.kernel_name == 'Full-SMEM', self.class_bins, self.class_shared, n,
            )
            if te.numel():
                # the off-diagonal values in row-major order, copied without an index: row r of the (n - 1, n + 1)
                # view of te[1:] ends at the diagonal position r + 1
                return te[1:].view(n - 1, n + 1)[:, :n].reshape(-1)
        out = torch.empty(n * (n - 1), dtype=torch.float32, device=observed.device)
        for t0, t1, pairs in _source_shift_pairs(n, observed.device):
            if self.kernel_name == 'Full-SMEM':
                te = self.mod.te_smem_launch(pair_bins, pairs, self.T, self.K, self.tau,
                                             self.b_max, self.b2, self.b3, self.block_size)
            else:
                from tenex.kernels.adaptive_smem import compute_te_adaptive_smem
                te = torch.from_numpy(compute_te_adaptive_smem(pair_bins, pair_counts, pairs, self.tau))
            out[t0 * (n - 1):t1 * (n - 1)] = te.to(out.device)
        return out

    def source_shift_targets(self, pair_bins: torch.Tensor, first_target: int, end_target: int,
                             out: torch.Tensor | None = None) -> torch.Tensor:
        """The values of source_shift for the pairs of the targets [first_target, end_target) only, in the pair-free
        order (into ``out`` when given): the pairs (target, n + source) of the 2 n rows ``pair_bins`` (observed, then
        shifted) with the pair-based kernel of the plan (the values of the class execution, bit for bit), in blocks of
        targets that the memory holds (each pair with the bytes of _source_shift_pairs, the workspace of the kernel and
        the values of the kernel and their copy back to the device, 8 bytes)."""
        from tenex import _memory_plan
        n = self.n_vars
        device = pair_bins.device
        if out is None:
            out = torch.empty((end_target - first_target) * (n - 1), dtype=torch.float32, device=device)
        if self.full_in_global:
            from tenex.kernels.gmem import compute_te_gmem
            counts = torch.full((2 * n,), int(self.b_max), dtype=torch.int32, device=device)
            pair_bytes = _kernel_pair_bytes('GMEM', self.b_max) + 8
        else:
            counts = torch.cat([self.n_per_var, self.n_per_var]).contiguous()
            pair_bytes = 8
        # (the pairs leave the local memory of the launches, _launch_room; the blocks of a piece of pairs,
        # _shift_piece_sizes, in the segments of the allocator, as _loop_target_block counts them; at least the pairs
        # of one target)
        from tenex.kernels import planned_items
        room = _launch_room(device, _memory_plan.device_room(device))
        total = (end_target - first_target) * (n - 1)
        max_pairs = max(n - 1, planned_items(total, lambda pairs: _shift_piece_sizes(pairs, pair_bytes - 8), room, device=device))
        for t0, t1, pairs in _source_shift_pairs(n, device, max_pairs=max_pairs, first_target=first_target,
                                                 end_target=end_target):
            if self.full_in_global:
                te = torch.as_tensor(compute_te_gmem(pair_bins, counts, pairs, tau=self.tau,
                                                     block_size=self.block_size))
            elif self.kernel_name == 'Full-SMEM':
                te = self.mod.te_smem_launch(pair_bins, pairs, self.T, self.K, self.tau,
                                             self.b_max, self.b2, self.b3, self.block_size)
            else:
                from tenex.kernels.adaptive_smem import compute_te_adaptive_smem
                # (the launch blocks of the piece are counted in its plan, _shift_piece_sizes)
                te = torch.from_numpy(compute_te_adaptive_smem(pair_bins, counts, pairs, self.tau,
                                                               batch_size=len(pairs)))
            out[(t0 - first_target) * (n - 1):(t1 - first_target) * (n - 1)] = te.to(device)
        return out

    def _full_in_global(self, bins: torch.Tensor, n_targets: int) -> torch.Tensor:
        """The Full-SMEM values of the pairs (target, source) in the pair-free order on a device whose shared memory
        is below the layout: the GMEM kernel with every bin count set to b_max and the block of this call. ``bins``
        holds the n targets and then their sources (the n observed rows and the n shifted rows for source_shift)."""
        from tenex.kernels.gmem import compute_te_gmem
        n = n_targets
        counts = torch.full((bins.shape[0],), int(self.b_max), dtype=torch.int32, device=bins.device)
        out = torch.empty(n * (n - 1), dtype=torch.float32, device=bins.device)
        offset = n if bins.shape[0] == 2 * n else 0
        for t0, t1, pairs in _source_shift_pairs(n, bins.device, pair_bytes=_kernel_pair_bytes('GMEM', self.b_max)):
            if offset == 0:
                pairs = torch.stack([pairs[:, 0], pairs[:, 1] - n], dim=1).contiguous()
            te = compute_te_gmem(bins, counts, pairs, tau=self.tau, block_size=self.block_size)
            out[t0 * (n - 1):t1 * (n - 1)] = torch.as_tensor(te).to(out.device)
        return out

    def __call__(self, bin_arrs: torch.Tensor) -> torch.Tensor:
        bin_c = bin_arrs.contiguous()
        if self.full_in_global:
            return self._full_in_global(bin_c, self.n_vars)
        if self.mixed_plan:
            return self._mixed_plan_te(bin_c)
        if self.classes is not None and bin_c.is_cuda:
            te = self.classes(
                bin_c, self.n_per_var, self.n_per_var_host,
                self.T, self.K, self.tau, self.block_size,
                self.kernel_name == 'Full-SMEM', self.class_bins, self.class_shared,
            )
            if te.numel():
                return te
        if self.kernel_name == 'Full-SMEM':
            return self.mod.te_smem_launch_pairfree(
                bin_c,
                self.T, self.K, self.tau,
                self.b_max, self.b2, self.b3, self.block_size,
                self.n_vars, 0, self.n_pairs_total,
            )
        # Adaptive-SMEM
        return self.mod.te_adaptive_smem_launch_pairfree(
            bin_c, self.n_per_var,
            self.T, self.K, self.tau,
            self.block_size, self.smem_worst,
            self.n_vars, 0, self.n_pairs_total,
        )


def _fused_shared_limit(mod, device_ids) -> int:
    """The shared memory that the fused kernel of ``mod`` can use on every device of ``device_ids``: the smallest
    opt-in size of the devices, each read for its own device (not the current one) and lowered by
    the hook shared_memory_limit for it, or its shared memory per block when the opt-in size is not reported."""
    limits = []
    for index in device_ids:
        with torch.cuda.device(int(index)):
            limit = _device_shared_limit(int(mod.get_smem_optin(int(index))))
        if limit <= 0:
            limit = torch.cuda.get_device_properties(int(index)).shared_memory_per_block
        limits.append(limit)
    return min(limits)


def _device_guard(device, devices):
    """The CUDA device guard of a surrogate test: the device of the test (the first of ``devices`` when given, else
    ``device``) is the current device while the test runs, so that the kernels of the extensions launch on the device
    of their tensors whatever device the caller has made current (also on the CPU when ``devices`` names GPUs). A
    test without a GPU, or with a device that names no GPU (refused by the checks), runs without a guard."""
    try:
        if devices is not None and len(devices):
            index = devices[0]
        else:
            index = device.index if device.type == 'cuda' else None
    except (TypeError, AttributeError):
        index = None
    if (index is None or isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
            or not torch.cuda.is_available() or not 0 <= int(index) < torch.cuda.device_count()):
        return contextlib.nullcontext()
    return torch.cuda.device(int(index))


def _test_uses_cuda(*args, **kwargs) -> bool:
    """Whether a call SurrogateTestMethod.infer(self, te_matrix, variable_names, device, **kwargs) runs on CUDA
    devices (its device, or the GPUs of ``devices``). Decides from the arguments first: a call on the CPU reads no
    CUDA state (torch.cuda.is_available() initializes the driver, after which a forked child cannot use CUDA)."""
    device = args[3] if len(args) > 3 else kwargs.get('device')
    devices = kwargs.get('devices')
    try:
        uses = devices is not None and len(devices) > 0
    except TypeError:
        uses = False
    if not uses and device is not None:
        try:
            uses = (not isinstance(device, (bool, np.bool_)) and isinstance(device, (int, np.integer))
                    or torch.device(device).type == 'cuda')
        except (TypeError, RuntimeError, ValueError):
            uses = False
    return uses and torch.cuda.is_available()


class SurrogateTestMethod(InferenceMethod):
    """Surrogate-based statistical test with effective-TE bias correction.

    Produces:
      - Effective TE matrix (bias-corrected via surrogate mean subtraction)
      - Monte Carlo p-values (from empirical null distribution)
      - BH-FDR-thresholded :class:`GRN`
    """

    @property
    def name(self) -> str:
        return 'surrogate_test'

    @keeps_current_device(_test_uses_cuda)
    @holding_gpus
    def infer(self, te_matrix, variable_names, device, **kwargs) -> 'NetworkResult':
        """Run surrogate test.

        The bins of the TE result, their counts of each variable, the largest of them and the kernel and tau of its
        TE values come with the result (NetWeaver passes them).

        Additional kwargs
        -----------------
        n_surrogates      : int or None, default None. None is min(R, 1000)
                            for the circular and mirror shifts with R offsets
                            of each source: every offset once (the exact
                            rotation test) when R <= 1000, else 1000 distinct
                            offsets drawn at random; 1000 for the block and
                            random shuffles. With ``"circular"`` and
                            ``"mirror"`` the source offsets of a variable are
                            distinct, so at most R = hi - lo + 1 of them
                            exist. When ``n_surrogates >= R`` the test uses
                            every offset once (the exact rotation test, no
                            randomness), and the result records
                            ``n_surrogates_used = R``.
        shuffle_method    : ``"mirror"`` | ``"circular"`` | ``"block"`` |
                            ``"random"``, or None (default): for one series
                            ``"mirror"`` when ``T >= 250 bin_max`` and
                            ``"circular"`` otherwise (default_shuffle, with
                            ``T`` the columns of the bins and ``bin_max``
                            the largest number of bins of a variable), and
                            ``"circular"`` for several series
                            (``segments``). ``"mirror"`` takes the window of
                            the mirrored source series at an offset in
                            ``[ceil(0.1 T), floor(1.9 T)]``, and
                            ``"circular"`` rotates each source by an offset
                            in ``[g, T - g]`` with
                            ``g = max(1, ceil(0.1 T))`` (see module
                            docstring).
        block_length      : int or None, default None (``sqrt(T - tau)``, at
                            least 2 and at most ``T // 2``). A
                            given value is at least 1, and at most ``T // 2``
                            with ``"block"`` (at least two blocks).
        p_method          : ``"pooled"`` | ``"scaled_chi2"`` | ``"mc"``,
                            default ``"pooled"``. Pooled =
                            stratified pooled empirical null (calibrated,
                            stores the surrogate TE of the tested pairs).
                            Scaled_chi2 = the F tail of a scaled chi-square fit
                            to the surrogates of each pair (calibrated, keeps
                            two moments of a pair). MC = empirical rank with +1 smoothing
                            (p ≥ 1/(N+1), only useful for small N_pairs).
        n_strata          : int, default 10. Strata of the pooled null.
        min_distinct      : int, default 10. Pooled null only. Pairs whose
                            surrogates take fewer distinct values get p = 1.
        strata_key        : optional (n,) array, one value per variable, used
                            instead of the bin sparsity to stratify the pooled
                            null (for example the detection rate of each gene).
                            It must not change under the shuffle.
        fdr               : float, default 0.01.
        seed              : int in [0, 2**64 - 1], default 42. The draws are
                            made on the host from the SplitMix64 stream
                            started at a key of the seed (key ``i`` is the
                            ``i + 1``-th output of a SplitMix64 stream started
                            at ``seed``) and copied to the device. For
                            ``"circular"`` and ``"mirror"`` variable ``v``
                            takes key ``v``: its offsets are the first
                            ``n_surrogates_used`` values of a Fisher-Yates
                            permutation of ``[lo, hi]`` with Lemire's bounded
                            draws, and surrogate ``k`` takes value ``k``. For
                            ``"block"`` and ``"random"`` surrogate ``k`` takes
                            key ``k`` (the stable order of its outputs). One
                            seed gives the same surrogates on every device and
                            number of devices, and the seeds ``s`` and
                            ``s + 1`` share no key.

        segments          : the first sample of each series of a result of
                            several series (NetWeaver passes
                            ``result.segments``), with ``n_samples`` its
                            samples: every source is shuffled within each
                            series and the TE counts the lag pairs within the
                            series (_SeriesShuffle, docs/inference.md), with
                            n_surrogates=None meaning 1000.

        The test runs with its device (the first of ``devices`` when given,
        also with ``device=None``) as the current CUDA device, whatever device
        the caller has made current. ``device`` is read as NetWeaver reads it
        (an index, ``"cuda:N"``, ``"cpu"`` or a torch.device, and
        ``torch.device("cuda")`` without an index is the current device), and
        an index of ``device`` or ``devices`` that names no GPU raises a
        ValueError before any CUDA work. The calling thread gets its CUDA state
        back afterwards (tenex._current_device): its current CUDA context
        (none when none was current) and the current device of PyTorch. The
        call makes no CUDA context on a device that it does not use. A thread
        that had no current context gets none back, and cudaGetDevice of the
        CUDA runtime can then name the device of the test until the next work
        of the runtime, which runs on device 0 as in a thread that has not used
        CUDA.
        """
        # The devices and the device of the test, checked before any CUDA work as NetWeaver checks them: an index
        # that names no GPU raises a ValueError naming devices or device. Without a device the test runs on the
        # first of devices, and a device string or index is read as NetWeaver reads it.
        from tenex.inference.netweaver import _check_devices
        from tenex.inference.netweaver import _requested_device
        devices = kwargs.get('devices')
        _check_devices(devices)
        if device is None:
            if devices is None or len(devices) == 0:
                raise TypeError("device must be the CPU or a CUDA device (an index, 'cuda:N' or a torch.device), or "
                                "None with a list of devices; got None")
            device = torch.device('cuda', int(devices[0]))
        else:
            device = _requested_device(device)
        with _device_guard(device, devices):
            return self._infer(te_matrix, variable_names, device, **kwargs)

    def _infer(self, te_matrix, variable_names, device, **kwargs) -> 'NetworkResult':
        """The test of :meth:`infer`, with the device of the test current."""
        check_surrogate_test_options(kwargs, n_variables=len(variable_names))
        if device.type == 'cuda' or kwargs.get('devices'):
            # a malformed shared memory limit (the hook shared_memory_limit) is refused before any work, as on the native path
            from tenex.kernels import _check_shared_memory_limit
            _check_shared_memory_limit()
        bin_data = kwargs.get('bin_data')
        n_per_var = kwargs.get('n_per_var')
        b_max = kwargs.get('b_max')
        kernel_name = kwargs.get('kernel')
        if (bin_data is None or n_per_var is None or b_max is None or kernel_name is None
                or (isinstance(kernel_name, str) and not kernel_name.strip())):
            raise ValueError(
                "surrogate_test requires bin_data, n_per_var, b_max, and kernel. "
                "Pass a TransferEntropyResult to NetWeaver (these are auto-filled)."
            )
        # The kernel as NetWeaver reads its name (TypeError for a value that is not a str, ValueError for an unknown
        # name), and the bins with their counts, before any computation.
        from tenex.inference.netweaver import _kernel_name
        kernel_name = _kernel_name(kernel_name)
        if np.shape(te_matrix) != (len(variable_names), len(variable_names)):
            raise ValueError(f"the TE matrix must have shape ({len(variable_names)}, {len(variable_names)}) "
                             f"(got {np.shape(te_matrix)})")
        # the call holds its GPUs before any device work (the value checks of CUDA bins included)
        hold_for_call([device] + list(kwargs.get('devices') or ()))
        check_surrogate_test_bins(bin_data, n_per_var, b_max, kwargs.get('bin_max_alg'), len(variable_names))
        if np.shape(te_matrix) != (len(variable_names), len(variable_names)):
            raise ValueError(f"the TE matrix must have shape ({len(variable_names)}, {len(variable_names)}) "
                             f"(got {np.shape(te_matrix)})")

        tau = int(kwargs.get('tau', 1))
        n_surrogates = kwargs.get('n_surrogates')
        # the default shift of one series follows the series length and the bins (_default_mirror)
        shuffle_method = _shuffle_of(kwargs, None, int(np.shape(bin_data)[1]), int(b_max))
        block_length = kwargs.get('block_length')
        p_method = kwargs.get('p_method', 'pooled')
        n_strata = int(kwargs.get('n_strata', 10))
        min_distinct = int(kwargs.get('min_distinct', 10))
        strata_key = kwargs.get('strata_key', None)
        fdr = float(kwargs.get('fdr', 0.01))
        seed = int(kwargs.get('seed', 42))
        devices = kwargs.get('devices', None)  # list[int] of CUDA device ids

        # Normalize bin_data shape to (n, T, K)
        bin_data = np.asarray(bin_data)
        if bin_data.ndim == 2:
            bin_data = bin_data[..., None]
        n_vars, T, K = bin_data.shape
        # Several series (segments, the series starts of a result of several series, with its n_samples): the test
        # takes the bins of the L lag pairs within the series with the lag L, and every source is shuffled within
        # each series (_SeriesShuffle). The checks below see this geometry.
        series = None
        if kwargs.get('segments') is not None:
            if _forced_path() is True:
                raise ValueError("the forced fused path: the fused kernels shift a source along one series; the surrogates of "
                                 "several series run one kernel call for each surrogate")
            series = _SeriesShuffle(kwargs['segments'], int(kwargs.get('n_samples') or T), bin_data.shape, tau,
                                    shuffle_method, block_length, seed)
            series.samples = bin_data
            bin_data = series.pair_bins(bin_data)
            n_vars, T, K = bin_data.shape
            tau = series.L
            kwargs = {key: value for key, value in kwargs.items() if key not in ('segments', 'n_samples',
                                                                                 'block_length')}
            kwargs['tau'] = tau

        # One transition (T - tau = 1) is computed like any other length: every TE value is 0, for the observed
        # series and for every surrogate, so no pair is significant.
        if T - tau < 1:
            raise ValueError(f"T - tau = {T - tau} is too short for TE computation")
        # The CPU-Kernel has no CUDA form: on a GPU the surrogates take the kernel that compute() selects for these
        # bins on the devices of the test, and the observed TE of the CPU-Kernel stays the one given.
        on_gpu = device.type == 'cuda' or bool(devices is not None and len(devices))
        observed_kernel = kernel_name
        kernel_name = _kernel_of_device(kernel_name, on_gpu, _test_device_indices(kwargs, device) if on_gpu else [],
                                        n_per_var, b_max, kwargs.get('bin_max_alg'), T, K, tau,
                                        kwargs.get('sources') is not None)
        # the rules that need the series length, the kernel or the device (for the kernel of the request, as
        # NetWeaver checks them, and the bin counts for the kernel of the surrogates), and the host memory of the
        # stores
        check_surrogate_test_request(kwargs, observed_kernel, T, device, on_gpu, K)
        if kernel_name != observed_kernel:
            _check_kernel_of_test(kernel_name, kwargs, T, device, on_gpu, K)
        check_surrogate_store(kwargs, kernel_name, T, device, n_vars)
        if on_gpu:
            # the workspace of the largest pair and the tensors of the loop on every device of the test
            _check_loop_device_memory(kernel_name, kwargs, n_vars, T, K, device, _device_bin_bytes(bin_data.dtype))

        given_block_length = block_length is not None and series is None
        if series is not None:
            # the block lengths of the series (_SeriesShuffle): the given one, or one for each series
            block_length = series.block_length or 1
        elif block_length is None:
            # sqrt(T - tau), at least 2 and at most T // 2, so that the default leaves at least two blocks (for T = 3
            # blocks of one time point, a random permutation)
            block_length = min(max(2, int(np.sqrt(T - tau))), T // 2)
        block_length = int(block_length)
        # The circular and mirror shifts draw distinct source offsets for each variable. When n_surrogates reaches the
        # number R of offsets, the test uses every offset once (the exact rotation test, without a draw): the
        # surrogates of the test are then R, recorded as n_surrogates_used.
        n_surrogates_requested = None if n_surrogates is None else int(n_surrogates)
        if series is not None:
            # several series: the offsets of every series are drawn for each surrogate, so the test has its
            # n_surrogates (1000 by default) for every shuffle
            n_surrogates = _DEFAULT_SURROGATES if n_surrogates is None else int(n_surrogates)
            shift_offsets = None
        else:
            n_surrogates = _surrogates_used(_resolve_surrogates(n_surrogates, T, shuffle_method), T, shuffle_method)
            shift_offsets = (_shift_offsets(seed, n_vars, T, shuffle_method == 'mirror', n_surrogates)
                             if shuffle_method in ('circular', 'mirror') else None)
        # The pooled null standardizes each surrogate value by the others (leave-one-out): it needs three
        # surrogates, so with fewer (R < 3, T <= 3) no pair can be standardized and every pooled p-value is 1.
        pooled_without_null = p_method == 'pooled' and n_surrogates < 3
        if pooled_without_null:
            min_distinct = 3
        # A given block length leaves at least two blocks to permute (one block and its tail stay in place).
        if given_block_length and shuffle_method == 'block' and T // block_length < 2:
            raise ValueError(f"block_length must be at most T // 2 = {T // 2} with shuffle_method='block' "
                             f"(got {block_length})")

        kernel = get_kernel(kernel_name)
        kernel_name = kernel.name
        # The Full-SMEM block of compute() and of the native test follows bin_max_alg (NetWeaver passes it) when that
        # count selects the Full-SMEM layout; without it the block follows b_max.
        block_bins = _full_smem_block_bins(kwargs.get('bin_max_alg'), T, K, tau)
        observed_te = np.asarray(te_matrix, dtype=np.float32)
        # A pair whose source or target has one bin has TE exactly 0, for the observed series and for every
        # surrogate, while the float arithmetic of the histogram kernels can leave rounding noise there. Such a
        # pair has no spread: its observed and surrogate values are 0, it stays out of the pooled null and it
        # gets p = 1 with every p_method.
        one_bin = np.flatnonzero(np.asarray(n_per_var).reshape(-1) <= 1)
        if one_bin.size:
            observed_te = observed_te.copy()
            observed_te[one_bin, :] = 0.0
            observed_te[:, one_bin] = 0.0

        # CPU-side pinned tensors (one H2D copy per worker in multi-GPU path).
        bin_cpu = torch.as_tensor(bin_data)
        n_per_var_cpu = torch.as_tensor(np.asarray(n_per_var))

        # Resolve devices: kwargs['devices'] > device param
        if devices is None or len(devices) == 0:
            device_ids = [device.index] if device.type == 'cuda' else []
        else:
            device_ids = list(devices)
        n_gpus = len(device_ids)

        # Tested pairs. When a source (TF) filter was used for the observed
        # matrix, only the source -> target pairs were meaningfully computed
        # and the remaining rows are structural zeros. BH and the pooled null
        # are restricted to the tested pairs, which keeps the correction
        # denominator equal to the number of tests instead of n*(n-1).
        sources = kwargs.get('sources')
        if sources is not None:
            pairs_bh = build_pairs(np.asarray(variable_names), sources)
            mask = np.zeros((n_vars, n_vars), dtype=bool)
            mask[pairs_bh[:, 0], pairs_bh[:, 1]] = True
        else:
            mask = ~np.eye(n_vars, dtype=bool)

        # The Monte Carlo count: count_ge counts the surrogate values at or above the lower threshold of the band of
        # a pair and count_upper those at or above the upper one, which lie at twice the bound of the float32 error
        # of a TE value of the pair (_te_error_bounds) below and above the observed value. A value above the band is
        # above the observed TE in exact arithmetic and a value below it is below. The values in the band are
        # recorded on the loop path and decided from their counts (_exact_band_counts).
        if p_method == 'mc':
            band_pairs = mask.copy()
            band_pairs[one_bin, :] = False
            band_pairs[:, one_bin] = False
            b_space = max(int(b_max), int(kwargs.get('bin_max_alg') or b_max))
            bounds = _te_error_bounds(bin_data, np.asarray(n_per_var), tau, kernel_name, b_space)
            observed_bounds = (None if observed_kernel == kernel_name else
                               _te_error_bounds(bin_data, np.asarray(n_per_var), tau, observed_kernel, b_space))
            count_threshold, upper_threshold = _count_band(observed_te, bounds, band_pairs, observed_bounds)
        else:
            count_threshold = upper_threshold = observed_te

        store_idx = None
        # The pooled test with circular shifts of the CPU-Kernel on the CPU runs natively without the store of the
        # surrogate values (te_cpu.surrogate_pooled, the same values); the hook surrogate_cpu='python' selects the loop
        # below, the reference of the native one in the tests. With fewer than three surrogates (every p-value 1) the
        # loop computes the moments.
        native_cpu = (not device_ids and p_method == 'pooled'
                      and (shuffle_method == 'circular' or (shuffle_method == 'mirror' and series is None))
                      and not pooled_without_null
                      and kernel_name == 'CPU-Kernel' and _forced_path() is not True
                      and (_hooks.get('surrogate_cpu') or '').strip().lower() != 'python')
        if p_method == 'pooled' and not native_cpu:
            store_idx = np.flatnonzero(mask).astype(np.int64)

        vprint(f"[TENEX] surrogate_test: {n_surrogates} shuffles "
              f"(method={shuffle_method}, block_length={block_length}, "
              f"kernel={kernel_name}, p={p_method}, "
              f"devices={device_ids or 'cpu'})")

        # Prefer the fused kernel when applicable — it computes all N+1 TE
        # matrices per pair in a single block, keeping sum / sum_sq /
        # count_ge accumulators entirely on the GPU. Both Full-SMEM and
        # Adaptive-SMEM have fused variants; all other kernels fall through
        # to the Python loop path.
        #
        # Heuristic: the fused kernel reuses the target's per-block SMEM but
        # pays per-thread indirect indexing during the permuted source/target
        # reads in Phase 1, plus larger SMEM traffic per surrogate in
        # Phases 2-3. Empirically it wins for short time series but loses on
        # long ones (crossover ~L=1500). Pre-shuffling + a coalesced kernel
        # call (the loop path) wins for long L because the indirection cost
        # dominates the launch / accumulator savings.
        #
        # The private hook surrogate_path (_forced_path) overrides it in tests:
        #   unset            -> auto-select via heuristic above
        #   "fused"          -> force fused (raises if unsupported)
        #   "loop"           -> force loop
        L_eff = T - tau
        FUSED_L_THRESHOLD = _FUSED_L_THRESHOLD  # mESC L=458 wins; Skin L=7489 / Zebrafish L=26021 lose
        fused_supported = kernel_name in ('Full-SMEM', 'Adaptive-SMEM')
        fused_kw = _forced_path()
        force_fused = fused_kw is True
        if fused_kw is None:
            # The Monte Carlo test runs the loop, which records the surrogate values in the band of its count, and
            # so do several series (a source shuffled within each series).
            use_fused = (fused_supported and n_gpus >= 1 and L_eff < FUSED_L_THRESHOLD and p_method != 'mc'
                         and series is None)
            # The fused path holds the accumulators of every pair; where it does not fit a device of the test the
            # loop runs, over blocks of targets when needed (the surrogate values of both have the bits of the fused
            # kernel, block_of_fused_kernel).
            if use_fused:
                fused_of = {int(index): _fused_device_bytes(n_vars, T, K, _device_bin_bytes(bin_data.dtype),
                                                            shuffle_method, block_length, n_surrogates, tau,
                                                            device=int(index)) for index in device_ids}
                fused_bytes = max(fused_of.values()) if fused_of else 0
                if any(fused_of[int(index)] > _device_room(int(index))[0] for index in device_ids):
                    vprint(f"[TENEX] surrogate_test: the fused path needs {fused_bytes:,} bytes on a device; "
                           "running the loop")
                    use_fused = False
        elif force_fused:
            if not fused_supported:
                raise ValueError(
                    f"the fused path is forced but kernel {kernel_name!r} has no "
                    f"fused variant (supported: 'Full-SMEM', 'Adaptive-SMEM')"
                )
            if n_gpus == 0:
                raise ValueError(
                    "the forced fused path requires a CUDA device; none resolved from "
                    f"kwargs['devices']={devices!r} or engine device={device!r}"
                )
            use_fused = True
        else:  # fused_kw is False
            use_fused = False
        if p_method == 'pooled' and use_fused:
            # The fused kernels reduce the surrogates inside the kernel and
            # never expose the individual values that the pooled null needs.
            if force_fused:
                raise ValueError(
                    "the forced fused path cannot be combined with p_method='pooled', "
                    "which needs every surrogate TE value"
                )
            use_fused = False

        def _fused_unavailable(msg: str) -> None:
            """Handle a preflight failure: raise when forced, else warn + fallback."""
            if force_fused:
                raise RuntimeError(f"fused path preflight failed: {msg}")
            vprint(f"[TENEX] surrogate_test: {msg}; falling back to loop")

        if use_fused:
            # The fused kernel is an extension of its own. An extension that cannot be loaded or built is the one
            # reason to continue on the loop path, and the switch is announced. Any other error is raised.
            try:
                if kernel_name == 'Full-SMEM':
                    from tenex.kernels.full_smem_surrogate_testing import _load_module as _load_fused
                else:
                    from tenex.kernels.adaptive_smem_surrogate_testing import _load_module as _load_fused
                mod = _load_fused()
            except DeviceLeaseError:
                raise                       # a request of the GPUs that failed: never the loop path instead
            except (ImportError, OSError, RuntimeError) as error:
                if force_fused:
                    raise
                warn(
                    f"surrogate_test: the fused {kernel_name} kernel cannot be loaded ({error}); the test "
                    "continues with one kernel call for each surrogate (the loop path)",
                    RuntimeWarning)
                use_fused = False
            else:
                if kernel_name == 'Full-SMEM':
                    max_smem = _fused_shared_limit(mod, device_ids)
                    b3 = b_max ** 3
                    b2 = b_max * b_max
                    N = (T - tau) * K
                    from tenex.kernels.full_smem import _block_size
                    from tenex.kernels.full_smem_surrogate_testing import SMALLEST_BLOCK_SIZE
                    bs = max(SMALLEST_BLOCK_SIZE, _block_size(N, b_max, block_bins))
                    warps = bs // 32
                    smem_needed = b3 * 4 + b2 * 4 * 2 + b_max * 4 + warps * 4
                    # the fused kernel needs the layout in shared memory; the order of every GPU is that of
                    # ORDER_SHARED_BYTES (the loop path follows it on any GPU)
                    from tenex.kernels import ORDER_SHARED_BYTES
                    if smem_needed > min(max_smem, ORDER_SHARED_BYTES):
                        _fused_unavailable(
                            f"Full-SMEM fused path needs {smem_needed} B SMEM "
                            f"but device opt-in is {max_smem} B"
                        )
                        use_fused = False
                else:  # Adaptive-SMEM
                    from tenex.kernels.adaptive_smem_surrogate_testing import _select_block_size_for_pairfree
                    from tenex.kernels.adaptive_smem_surrogate_testing import _smem_bytes_for_pair
                    max_smem = _fused_shared_limit(mod, device_ids)
                    # Per-pair SMEM feasibility: worst case across pairs.
                    npv_arr = np.asarray(n_per_var).astype(np.int32)
                    N = (T - tau) * K
                    bs = _select_block_size_for_pairfree(N)
                    warps = bs // 32
                    # Check the global worst-case (max Bt, max Bs) — tight
                    # upper bound for any pair.
                    max_b = int(npv_arr.max())
                    smem_needed = _smem_bytes_for_pair(max_b, max_b, warps)
                    from tenex.kernels import ORDER_SHARED_BYTES
                    if smem_needed > min(max_smem, ORDER_SHARED_BYTES):
                        _fused_unavailable(
                            f"Adaptive-SMEM fused path needs {smem_needed} B "
                            f"SMEM but device opt-in is {max_smem} B"
                        )
                        use_fused = False

        # the surrogate values in the band of the Monte Carlo count, recorded on the loop path and decided in parts
        decide_band = functools.partial(_exact_band_counts, _RecountBins(bin_data), np.asarray(n_per_var).reshape(-1),
                                        tau, shuffle_method, block_length, seed, shift_offsets,
                                        **({} if series is None else {'series': series}))
        band_values = _band_record_values(max(1, n_gpus)) if p_method == 'mc' else _BAND_RECORD_VALUES
        band_entries = _BandRecord(decide_band, band_values) if p_method == 'mc' and not use_fused else None
        if native_cpu:
            key = _strata_key(strata_key, bin_data, n_vars)
            edges = _strata_edges_of_mask(key, mask, n_strata)
            offsets = shift_offsets
            from tenex.kernels.cpu_kernel import _load_module as _cpu_module
            from tenex._cpu_math import cpu_math
            module = _cpu_module()
            if not hasattr(module, 'surrogate_pooled'):
                raise RuntimeError("the installed CPU extension tenex._ext.te_cpu has no surrogate_pooled; rebuild "
                                   "the wheel from the current source tree")
            # A tile of pairs holds all its surrogate values (4 S bytes for each pair, with its int64 pair and its
            # float32 TE 4 S + 20): as many pairs as the available host memory holds after the other arrays of the
            # call (the bins of 2 n rows, the mean, standard deviation and p-value matrices, the float64 z-scores
            # and flags of the tested pairs; _UNKNOWN_HOST_TILE_BYTES of tile where the available memory is unknown),
            # or the bytes of values of the hook surrogate_cpu_tile_bytes (tenex._hooks; tests of the tiles). More
            # than one tile computes the surrogates twice; the values do not depend on the tiles.
            setting = _hooks.get('surrogate_cpu_tile_bytes')
            if setting is not None:
                tile = max(1, int(setting) // (4 * n_surrogates))
            else:
                from tenex._memory_plan import items
                n_pairs_all = n_vars * (n_vars - 1)
                held = (8 * n_vars * int(np.prod(bin_cpu.shape[1:])) + 12 * n_vars * n_vars
                        + 9 * int(np.count_nonzero(mask)))
                tile = items(n_pairs_all, 4 * n_surrogates + 20, _available_host_bytes(), held,
                             unknown=max(1, _UNKNOWN_HOST_TILE_BYTES // (4 * n_surrogates)))
            vprint(f"[TENEX] surrogate_test: native CPU, pooled, {n_surrogates} {shuffle_method} shifts, "
                   f"tile {tile:,} pairs")
            several = {}
            if series is not None:
                # several series: every source rotated within each series (the draws of _SeriesShuffle.offsets)
                offsets = torch.zeros((n_surrogates, n_vars), dtype=torch.int64)
                several = dict(seed=int(seed), series=[
                    torch.as_tensor(np.ascontiguousarray(series.samples)).to(torch.int32)] + [
                    torch.as_tensor(np.ascontiguousarray(values, dtype=np.int64)) for values in (
                        series.first, series.lengths, series.guard, series.lengths > series.tau,
                        series.series_of_pair, series.position)])
            guard_tables = None
            if series is None:
                period, distance = _guard_distance(T, shuffle_method)
                guard_tables = _SymmetricGuard(offsets, period, distance).tables()
            mean_surr, std_surr, p_values = module.surrogate_pooled(
                bin_cpu, n_per_var_cpu.to(torch.int32), tau, cpu_math() != 'fixed', offsets,
                torch.from_numpy(np.ascontiguousarray(observed_te)), torch.from_numpy(mask),
                torch.from_numpy(np.ascontiguousarray(key)), torch.from_numpy(edges), min_distinct, tile, **several,
                mirror=shuffle_method == 'mirror', guard_tables=guard_tables)
            mean_surr, std_surr, p_values = mean_surr.numpy(), std_surr.numpy(), p_values.numpy()
        elif use_fused:
            vprint(f"[TENEX] surrogate_test: fused {kernel_name} path")
            # Adaptive-SMEM needs n_per_var on each worker's device.
            fused_kwargs = dict(kernel_name=kernel_name, block_bins=block_bins, shift_offsets=shift_offsets,
                                upper_te=upper_threshold)
            if kernel_name == 'Adaptive-SMEM':
                fused_kwargs['n_per_var_cpu'] = n_per_var_cpu

            if n_gpus <= 1:
                dev_id = device_ids[0]
                dev = torch.device(f'cuda:{dev_id}')
                sum_surr, sum_sq_surr, count_ge, count_upper, minimum, maximum = _run_surrogate_chunk_fused(
                    bin_cpu, count_threshold, dev,
                    n_vars, b_max, tau, shuffle_method, block_length,
                    0, n_surrogates, seed,
                    log_stride=max(1, n_surrogates // 10),
                    **fused_kwargs,
                )
            else:
                # Multi-GPU fused path: partition pairs (not surrogates) so
                # each GPU owns a non-overlapping (target, source) range and
                # reruns the full N surrogates there.
                n_pairs_total = n_vars * (n_vars - 1)
                boundaries_p = np.linspace(0, n_pairs_total, n_gpus + 1, dtype=int)

                def _worker_fused(rank: int):
                    dev_id = device_ids[rank]
                    torch.cuda.set_device(dev_id)
                    dev = torch.device(f'cuda:{dev_id}')
                    p_beg = int(boundaries_p[rank])
                    p_end = int(boundaries_p[rank + 1])
                    return _run_surrogate_chunk_fused(
                        bin_cpu, count_threshold, dev,
                        n_vars, b_max, tau, shuffle_method, block_length,
                        0, n_surrogates, seed,
                        log_prefix=f"gpu{dev_id} ",
                        log_stride=max(1, n_surrogates // 5),
                        pair_offset=p_beg,
                        n_pairs_local=p_end - p_beg,
                        **fused_kwargs,
                    )

                with ThreadPoolExecutor(max_workers=n_gpus) as pool:
                    chunks = list(pool.map(carried(_worker_fused), range(n_gpus)))

                # Each GPU wrote into a disjoint (i,j) range; sum works
                # because the off-range slots are zero.
                sum_surr = sum(c[0] for c in chunks)
                sum_sq_surr = sum(c[1] for c in chunks)
                count_ge = sum(c[2] for c in chunks)
                count_upper = sum(c[3] for c in chunks)
                minimum = np.minimum.reduce([c[4] for c in chunks])
                maximum = np.maximum.reduce([c[5] for c in chunks])

            # Fused kernels skip the diagonal entirely. The loop/Python
            # reference path evaluates ``te_k >= observed_te`` over the
            # whole matrix and thus increments ``count_ge[i, i]`` by 1 per
            # iteration (both are 0). Apply that same +N boost here, once,
            # after any cross-GPU reduction — if we did it per worker the
            # multi-GPU path would overcount by ``n_gpus``.
            diag = np.arange(n_vars)
            count_ge[diag, diag] += n_surrogates
            count_upper[diag, diag] += n_surrogates
            minimum[diag, diag] = 0.0
            maximum[diag, diag] = 0.0
        elif n_gpus <= 1:
            dev = (torch.device(f'cuda:{device_ids[0]}')
                   if device_ids else torch.device('cpu'))
            sum_surr, sum_sq_surr, count_ge, stored, count_upper, minimum, maximum = _run_surrogate_chunk(
                bin_cpu, n_per_var_cpu, count_threshold, dev, kernel,
                n_vars, b_max, tau, shuffle_method, block_length,
                0, n_surrogates, seed,
                log_stride=max(1, n_surrogates // 10),
                kernel_name=kernel_name,
                store_idx=store_idx,
                block_of_fused_kernel=p_method != 'pooled',
                block_bins=block_bins,
                shift_offsets=shift_offsets,
                upper_te=upper_threshold,
                band_entries=band_entries,
                series=series,
            )
        else:
            worker_entries = [_BandRecord(decide_band, band_values) if band_entries is not None else None
                              for _ in range(n_gpus)]
            by_targets = kernel_name in ('Full-SMEM', 'Adaptive-SMEM')
            if by_targets:
                # The GPU loop of these kernels partitions the targets: each GPU takes a contiguous range of targets
                # and every surrogate in order, so the float64 sums of a pair add its surrogates in the order of one
                # GPU and of the fused path (a partition of the surrogates would add partial sums in another order).
                bounds = np.linspace(0, n_vars, n_gpus + 1, dtype=int)
                spans = [(int(bounds[rank]), int(bounds[rank + 1])) for rank in range(n_gpus)]
                k_ranges = [(0, n_surrogates)] * n_gpus
            else:
                # Partition surrogates across GPUs (contiguous chunks so seeds
                # remain reproducible and non-overlapping).
                boundaries = np.linspace(0, n_surrogates, n_gpus + 1, dtype=int)
                spans = [None] * n_gpus
                k_ranges = [(int(boundaries[rank]), int(boundaries[rank + 1])) for rank in range(n_gpus)]

            def _worker(rank: int):
                dev_id = device_ids[rank]
                torch.cuda.set_device(dev_id)
                dev = torch.device(f'cuda:{dev_id}')
                k_begin, k_stop = k_ranges[rank]
                return _run_surrogate_chunk(
                    bin_cpu, n_per_var_cpu, count_threshold, dev, kernel,
                    n_vars, b_max, tau, shuffle_method, block_length,
                    k_begin, k_stop, seed,
                    log_prefix=f"gpu{dev_id} ",
                    log_stride=max(1, (k_stop - k_begin) // 5),
                    kernel_name=kernel_name,
                    store_idx=store_idx,
                    block_of_fused_kernel=p_method != 'pooled',
                    block_bins=block_bins,
                    shift_offsets=shift_offsets,
                    upper_te=upper_threshold,
                    band_entries=worker_entries[rank],
                    series=series,
                    targets=spans[rank],
                )

            with ThreadPoolExecutor(max_workers=n_gpus) as pool:
                chunks = list(pool.map(carried(_worker), range(n_gpus)))
            if band_entries is not None:
                band_entries.merge(worker_entries)

            sum_surr = sum(c[0] for c in chunks)
            sum_sq_surr = sum(c[1] for c in chunks)
            count_ge = sum(c[2] for c in chunks)
            count_upper = sum(c[4] for c in chunks)
            minimum = np.minimum.reduce([c[5] for c in chunks])
            maximum = np.maximum.reduce([c[6] for c in chunks])
            if store_idx is None:
                stored = None
            elif by_targets:
                # each worker holds the columns of the stored pairs of its targets only (the host holds the stored
                # values twice at most: the parts of the workers and this matrix)
                stored = np.empty((n_surrogates, len(store_idx)), dtype=np.float32)
                store_targets = np.asarray(store_idx, dtype=np.int64) % n_vars
                for (t0, t1), c in zip(spans, chunks):
                    mine = np.flatnonzero((store_targets >= t0) & (store_targets < t1))
                    stored[:, mine] = c[3]
            else:
                # Workers own contiguous surrogate ranges in rank order, so the
                # rows stack in the same order as on a single device.
                stored = np.concatenate([c[3] for c in chunks], axis=0)

        if one_bin.size and not native_cpu:
            for moments in (sum_surr, sum_sq_surr):
                moments[one_bin, :] = 0.0
                moments[:, one_bin] = 0.0
            count_ge[one_bin, :] = n_surrogates
            count_ge[:, one_bin] = n_surrogates
            count_upper[one_bin, :] = n_surrogates
            count_upper[:, one_bin] = n_surrogates
            for extreme in (minimum, maximum):
                extreme[one_bin, :] = 0.0
                extreme[:, one_bin] = 0.0
            if store_idx is not None:
                stored_sources, stored_targets = np.divmod(store_idx, n_vars)
                stored[:, np.isin(stored_sources, one_bin) | np.isin(stored_targets, one_bin)] = 0.0
        if not native_cpu:
            mean_surr = (sum_surr / n_surrogates).astype(np.float32)
            var_surr = sum_sq_surr / n_surrogates - (sum_surr / n_surrogates) ** 2
            # the sample standard deviation (divisor n_surrogates - 1) on every path, the spread of the pooled null
            # (0 for a single surrogate, the exact rotation test of T = 2)
            std_surr = (np.sqrt(np.maximum(var_surr, 0.0) * (n_surrogates / (n_surrogates - 1))).astype(np.float32)
                        if n_surrogates > 1 else np.zeros_like(mean_surr))
            # A pair whose surrogate values are all equal has no spread: its standard deviation is 0 exactly (the
            # accumulators can leave rounding noise for many surrogates), decided from the extremes of its values.
            no_spread = minimum == maximum
            std_surr[no_spread] = 0.0
        effective_te = (observed_te - mean_surr).astype(np.float32)

        if native_cpu:
            pass                                    # p_values from te_cpu.surrogate_pooled
        elif pooled_without_null:
            del stored
            p_values = np.ones((n_vars, n_vars), dtype=np.float32)
        elif p_method == 'pooled':
            key = _strata_key(strata_key, bin_data, n_vars)
            src_i, tgt_j = np.divmod(store_idx, n_vars)
            strata = _pair_strata(key, src_i, tgt_j, n_strata)
            # the symmetric guard of a shift of one series (the circular shift and the mirror; the shuffles and
            # several series keep the leave-one-out pooled null)
            guard = None
            if shuffle_method in ('circular', 'mirror') and series is None:
                period, distance = _guard_distance(T, shuffle_method)
                guard = _SymmetricGuard(shift_offsets, period, distance)
            p_pairs = _pooled_p_values(
                observed_te.reshape(-1)[store_idx], stored, strata,
                min_distinct=min_distinct, device=device, guard=guard,
                sources=src_i if guard is not None else None,
            )
            del stored
            p_values = np.ones((n_vars, n_vars), dtype=np.float32)
            p_values.reshape(-1)[store_idx] = p_pairs.astype(np.float32)
        elif p_method == 'scaled_chi2':
            p_values = _scaled_chi2_p_values(observed_te, mean_surr, std_surr, n_surrogates)
            p_values[no_spread] = 1.0
        else:
            # Monte Carlo p-value with +1 smoothing (Phipson & Smyth 2010): the surrogates at or above the
            # observed TE in exact arithmetic. count_upper counts the values above the band of a pair, which are
            # above the observed TE, and the values in the band (count_ge - count_upper of them) are decided from
            # the counts of their series (_exact_band_counts).
            count = count_upper.astype(np.int64)
            pending = (count_ge != count_upper) & band_pairs
            if band_entries is None and pending.any():
                # The fused kernels count the values in the band without naming them: the loop computes the same
                # values (the Full-SMEM block of the fused kernel) and records them.
                band_entries = _BandRecord(decide_band, band_values)
                count = _run_surrogate_chunk(
                    bin_cpu, n_per_var_cpu, count_threshold, torch.device(f'cuda:{device_ids[0]}'), kernel,
                    n_vars, b_max, tau, shuffle_method, block_length, 0, n_surrogates, seed,
                    kernel_name=kernel_name, block_of_fused_kernel=True, block_bins=block_bins,
                    shift_offsets=shift_offsets, upper_te=upper_threshold, band_entries=band_entries,
                    series=series)[4]
                count = np.where(pending, count, count_upper).astype(np.int64)
            if band_entries is not None:
                band_entries.add_to(count)
            p_values = ((1.0 + count) / (1.0 + n_surrogates)).astype(np.float32)

        np.fill_diagonal(p_values, 1.0)
        # A pair outside the tested pairs (sources) gets p = 1 with every p_method, as the pooled test sets it.
        p_values[~mask] = 1.0
        if one_bin.size:
            p_values[one_bin, :] = 1.0
            p_values[:, one_bin] = 1.0

        # BH-FDR on the tested pairs only (``mask``, see above).
        p_off = p_values[mask]
        sig_off = _bh_selected(p_off, fdr, device)

        # Reconstruct mask and enforce positive effective TE
        sig_full = np.zeros((n_vars, n_vars), dtype=bool)
        sig_full[mask] = sig_off
        sig_full &= (effective_te > 0)

        pairs = np.argwhere(sig_full).astype(np.int64)
        te_values = effective_te[pairs[:, 0], pairs[:, 1]]
        grn = make_grn(np.asarray(variable_names), pairs, te_values)
        vprint(f"[TENEX] surrogate_test: {len(grn)} significant edges (FDR<{fdr})")

        from tenex.inference.result import NetworkResult
        return NetworkResult(
            'surrogate_test', 'histogram', grn, variable_names=np.asarray(variable_names),
            observed_te=observed_te,
            mean_surrogate_te=mean_surr,
            std_surrogate_te=std_surr,
            effective_te=effective_te,
            p_values=p_values,
            n_surrogates=n_surrogates_requested,
            n_surrogates_used=n_surrogates,
            shuffle_method=shuffle_method,
            block_length=(None if shuffle_method != 'block' else
                          series.block_length if series is not None else block_length),
            p_method=p_method,
            fdr=fdr,
            plan={'device': str(device), 'devices': [f'cuda:{index}' for index in device_ids],
                  'path': 'established', 'path_reason': None})
