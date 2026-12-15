"""FastTENET/MATE-compatible NumPy discretizers.

The formulas in this module intentionally follow ``mate/preprocess/discretizer.py``
of MATE (https://github.com/cxinsys/mate, commit e7108d5; BSD-3-Clause, Copyright (c)
2023, Complex Intelligent Systems Lab.; THIRD_PARTY_NOTICES entry 12), applied to the
aligned cell matrix of FastTENET (cited in ``docs/references.md``). This is the semantic
reference for both TENEX's Python preprocessing path and its native CUDA port.
Two parts come from the native code instead, the computation of every route,
whose results do not depend on the host. These are the k-means clusters
(``te_cpu.kmeans_labels``, in place of scikit-learn) and the float64 edges of
``log`` (``te_cpu.log_edges``, in place of ``np.logspace``).
Dense integer relabeling is performed later by :mod:`tenex.preprocess`; it
does not change the partition of observations and therefore does not change
transfer entropy.
"""

from __future__ import annotations

import numpy as np

# NumPy's SIMD log10(float32) can round differently across CPU instruction
# sets at decimal-power boundaries. These are the canonical NumPy 2.x
# transition points also embedded in the native CUDA implementation. Freezing
# them here makes the FastTENET-compatible Python and CUDA partitions identical
# on every supported CPU/GPU combination.
_NUMPY_LOG10_FLOOR_TRANSITIONS = np.asarray(
    [
        0x00000008, 0x00000048, 0x000002CA, 0x00001BE1, 0x000116C3, 0x000AE396, 0x006CE408, 0x02081CEC,
        0x03AA2402, 0x0554ACED, 0x0704EC44, 0x08A62730, 0x0A4FB124, 0x0C01CEAD, 0x0DA24263, 0x0F4AD2E8,
        0x10FD87B4, 0x129E74DC, 0x144611FF, 0x15F79690, 0x179ABE25, 0x19416D9B, 0x1AF1C913, 0x1C971DB6,
        0x1E3CE4FB, 0x1FEC1E66, 0x219392E0, 0x233877A4, 0x24E69598, 0x26901D7F, 0x283424EB, 0x29E12E0F,
        0x2B8CBCD4, 0x2D2FEBFB, 0x2EDBE704, 0x30897059, 0x322BCC7B, 0x33D6BF9B, 0x358637C1, 0x3727C5B1,
        0x38D1B717, 0x3A831271, 0x3C23D70D, 0x3DCCCCCC, 0x3F800000, 0x41200000, 0x42C7FFF9, 0x4479FFF4,
        0x461C3FF9, 0x47C34FEE, 0x497423E9, 0x4B189671, 0x4CBEBC0D, 0x4E6E6B13, 0x501502E1, 0x51BA43A6,
        0x5368D478, 0x551184D5, 0x56B5E5FD, 0x58635F87, 0x5A0E1BAA, 0x5BB1A27A, 0x5D5E0B43, 0x5F0AC6EC,
        0x60AD78B3, 0x6258D6CA, 0x64078648, 0x65A967E6, 0x6753C1CA, 0x69045928, 0x6AA56F7D, 0x6C4ECB48,
        0x6E013F16, 0x6FA18EE7, 0x7149F28D, 0x72FC6F41, 0x749DC567, 0x764536C9, 0x77F68445, 0x799A12E3,
        0x7B409788, 0x7CF0BD36, 0x7E967621,
    ],
    dtype=np.uint32,
)
_NUMPY_LOG10_CEIL_TRANSITIONS = np.asarray(
    [
        0x00000008, 0x00000048, 0x000002CA, 0x00001BE1, 0x000116C3, 0x000AE39C, 0x006CE446, 0x02081D3A,
        0x03AA2464, 0x0554AD67, 0x0704EC90, 0x08A62790, 0x0A4FB17E, 0x0C01CED2, 0x0DA24292, 0x0F4AD322,
        0x10FD87FD, 0x129E7509, 0x14461238, 0x15F796D7, 0x179ABE52, 0x19416DD3, 0x1AF1C958, 0x1C971DE2,
        0x1E3CE531, 0x1FEC1EAA, 0x2193930A, 0x233877DA, 0x24E695CA, 0x26901D93, 0x28342505, 0x29E12E30,
        0x2B8CBCE8, 0x2D2FEC15, 0x2EDBE724, 0x3089706C, 0x322BCC8D, 0x33D6BFAB, 0x358637CB, 0x3727C5BD,
        0x38D1B722, 0x3A831275, 0x3C23D711, 0x3DCCCCCF, 0x3F800001, 0x41200002, 0x42C7FFFE, 0x4479FFFD,
        0x461C4001, 0x47C34FFC, 0x497423FA, 0x4B18967C, 0x4CBEBC22, 0x4E6E6B35, 0x501502F6, 0x51BA43C1,
        0x5368D49A, 0x551184EA, 0x56B5E617, 0x58635FA8, 0x5A0E1BC9, 0x5BB1A2AE, 0x5D5E0B83, 0x5F0AC714,
        0x60AD78E5, 0x6258D708, 0x6407866F, 0x65A96816, 0x6753C207, 0x6904594E, 0x6AA56FAD, 0x6C4ECB83,
        0x6E013F3B, 0x6FA18F15, 0x7149F2C7, 0x72FC6F8A, 0x749DC5AB, 0x7645373B, 0x77F684D3, 0x799A133B,
        0x7B4097F7, 0x7CF0BDC0, 0x7E967678,
    ],
    dtype=np.uint32,
)


def _canonical_log10_floor(value: np.float32) -> int:
    bits = int(np.float32(value).view(np.uint32))
    return -45 + int(
        np.searchsorted(_NUMPY_LOG10_FLOOR_TRANSITIONS, bits, side="right")
    )


def _canonical_log10_ceil(value: np.float32) -> int:
    bits = int(np.float32(value).view(np.uint32))
    return -44 + int(
        np.searchsorted(_NUMPY_LOG10_CEIL_TRANSITIONS, bits, side="right")
    )


def _float32_statistics_trusted(count, means, variances, mins, maxs) -> np.ndarray:
    """Whether the float32 statistics of each row can be trusted.

    The test of ``float32_statistics_trusted`` in ``csrc/numpy_discretizer.h``
    with the same float64 operations: the error bounds of the sequential
    float32 sum and of the sum of squared deviations give an interval for the
    exact variance of a row, and its float32 statistics are kept when the
    float32 standard deviation lies within a quarter of the exact one for
    every value of that interval. A row of one value always is.
    """
    unit = 2.0 ** -24
    tiny = 2.0 ** -149
    tolerance = 0.25
    n = float(count)
    constant = mins == maxs
    if not (n + 5.0) * unit < 0.5:
        return constant
    gamma_sum = ((n + 1.0) * unit) / (1.0 - (n + 1.0) * unit)
    gamma_squares = ((n + 5.0) * unit) / (1.0 - (n + 5.0) * unit)
    flt_max = np.float32(np.finfo(np.float32).max)
    finite = (np.abs(means) <= flt_max) & (np.abs(variances) <= flt_max)
    low = mins.astype(np.float64)
    high = maxs.astype(np.float64)
    with np.errstate(all='ignore'):
        largest = np.maximum(np.abs(low), np.abs(high))
        from_mean = np.abs(means.astype(np.float64)) / (1.0 - gamma_sum)
        size = np.where((low >= 0.0) | (high <= 0.0), np.minimum(from_mean, largest), largest)
        delta = gamma_sum * size + tiny
        total = (n - 1.0) * variances.astype(np.float64)
        underflow = n * (2.0 * tiny)
        lower = (total - underflow) / (1.0 + gamma_squares) - n * delta * delta
        upper = (total + underflow) / (1.0 - gamma_squares)
        above = (1.0 + unit) * (1.0 + unit)
        below = (1.0 - unit) * (1.0 - unit)
        within = ((lower > 0.0)
                  & (total * above <= (1.0 + tolerance) * (1.0 + tolerance) * lower)
                  & (total * below >= (1.0 - tolerance) * (1.0 - tolerance) * upper))
    return constant | (finite & within)


def _float64_standard_deviations(rows: np.ndarray, mins: np.ndarray) -> np.ndarray:
    """``float64_standard_deviation`` of ``csrc/numpy_discretizer.h`` for each row: two float64 passes about the
    minimum of the row with the sums in the order of the row (cumulative sums), rounded to float32."""
    count = rows.shape[1]
    shifted = rows.astype(np.float64) - mins.astype(np.float64)[:, None]
    centers = np.cumsum(shifted, axis=1)[:, -1] / float(count)
    deviations = shifted - centers[:, None]
    squares = np.cumsum(deviations * deviations, axis=1)[:, -1]
    return np.sqrt(squares / float(count - 1)).astype(np.float32)


def _sequential_row_moments(arr: np.ndarray):
    """np.mean(arr, axis=1) and np.var(arr, axis=1, ddof=1) of the F-contiguous matrix of FastTENET: the rows are
    the inner axis of the reduction, so NumPy adds the values of each row one after the other, the order of
    ``row_statistics`` in ``csrc/numpy_discretizer.h``, on every NumPy version. A matrix of another layout is
    reduced in that layout. One row alone is contiguous along the reduction, which NumPy sums pairwise (in blocks
    whose size depends on the NumPy version), so it is reduced as the first of two equal rows."""
    rows = arr.shape[0]
    matrix = np.asfortranarray(np.concatenate((arr, arr)) if rows == 1 else arr)
    means = np.mean(matrix, axis=1)
    variances = np.var(matrix, axis=1, ddof=1)
    return means[:rows], variances[:rows]


def _statistics(arr: np.ndarray, check_width: bool = True):
    """Return the row statistics used by the MATE discretizers.

    The float32 statistics of FastTENET (np.std of the F-contiguous matrix,
    :func:`_sequential_row_moments`) for every row whose float32 statistics
    can be trusted (:func:`_float32_statistics_trusted`), the float64
    standard deviation of :func:`_float64_standard_deviations` for the
    others. With
    ``check_width``, a row of more than one value that no float32 width
    represents raises ``ValueError``. Without it (a fixed bin count), a row
    whose maximum - minimum exceeds the float32 range raises ``ValueError``.
    """
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        means, variances = _sequential_row_moments(arr)
    stds = np.sqrt(variances)
    mins = np.min(arr, axis=1)
    maxs = np.max(arr, axis=1)
    if not check_width:
        # A fixed bin count needs no width, but its edges, quantiles or clusters need the float32 spread.
        with np.errstate(over='ignore'):
            outside = np.flatnonzero(~(maxs - mins <= np.float32(np.finfo(np.float32).max)))
        if outside.size:
            raise ValueError(
                f"the values of the gene in row {int(outside[0])} span more than the float32 range (their maximum "
                "- minimum exceeds the largest float32), which no fixed bin count represents; scale the data"
            )
    untrusted = ~_float32_statistics_trusted(arr.shape[1], means, variances, mins, maxs)
    if untrusted.any():
        rows = np.flatnonzero(untrusted)
        stds[rows] = _float64_standard_deviations(arr[rows], mins[rows])
        with np.errstate(over='ignore'):
            spread = np.abs(maxs[rows] - mins[rows])
        flt_max = np.float32(np.finfo(np.float32).max)
        missing = ~((stds[rows] > 0) & (stds[rows] <= flt_max) & (spread <= flt_max))
        if check_width and missing.any():
            raise ValueError(
                f"no float32 bin width represents the values of the gene in row {int(rows[missing][0])}: their "
                "standard deviation rounds to 0 or to infinity in float32, or their maximum - minimum exceeds the "
                "float32 range; scale the data"
            )
    stds = np.where(stds == 0, 1, stds)
    return stds, mins, maxs


def _constant_rows(mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Rows with the same value in every position. Such a gene has one bin in every method."""
    return mins == maxs


# The largest magnitude of a raw bin: float32 holds every integer up to 2^24, so a floored float32 quotient of at most
# 2^24 in magnitude is the raw bin of its value exactly (and an int32). Above it the quotient no longer resolves
# bins one unit apart, and beyond the int32 range the conversion gives every value one raw bin.
_RAW_BIN_LIMIT = np.float32(2.0 ** 24)


def unrepresentable_bins_message(method: str, row: int, rows: str = "") -> str:
    """The message of the ValueError for a gene whose raw bins are not representable (the same text on the
    NumPy, CUDA and C++ routes; ``rows`` names the rows on a route that bins a selection of rows)."""
    return (f"the {method} bins of the gene in row {row}{rows} are not representable: its shifted bin boundary or a "
            "raw bin index (the floor of (value - boundary) / width in float32) is not finite or exceeds 2^24 in "
            "magnitude (the integers that float32 represents exactly), so distinct values would fall into one bin; "
            "scale the values or change kp")


def _require_representable_bins(method: str, mins, maxs, origins, widths, rows=None) -> None:
    """ValueError for the first gene that has more than one value and whose raw bins floor((x - origin) / width)
    are not representable.

    ``origins`` and ``widths`` are the float32 values of the binning of each gene. The float32 quotient does not
    decrease with x for a positive width, so the floored quotients of the minimum and of the maximum bound those
    of every value of the gene. The raw bins are representable when the origin and the width are finite, the
    width is positive and both floored quotients lie in [-2^24, 2^24]: every value then has the exact integer of
    its float32 quotient. Otherwise an origin or a difference that overflows to infinity, a quotient beyond the
    int32 range (converted to the smallest int32) or a quotient that float32 no longer resolves to one unit gives
    distinct values one raw bin. A gene of one value has one bin in any case. ``rows`` maps the genes to the rows
    named in the message (default: the genes in order)."""
    origins = np.asarray(origins, dtype=np.float32)
    widths = np.asarray(widths, dtype=np.float32)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        lowest = np.floor((mins - origins) / widths)
        highest = np.floor((maxs - origins) / widths)
        representable = (np.isfinite(origins) & np.isfinite(widths) & (widths > 0)
                         & (lowest >= -_RAW_BIN_LIMIT) & (highest <= _RAW_BIN_LIMIT))
    failing = np.flatnonzero(~representable & ~_constant_rows(mins, maxs))
    if failing.size:
        row = int(failing[0]) if rows is None else int(np.asarray(rows)[failing[0]])
        raise ValueError(unrepresentable_bins_message(method, row))


def _formula_bin_count(
    arr: np.ndarray,
    stds: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    *,
    kp: float = 1.0,
) -> np.ndarray:
    return np.ceil((maxs - mins) / (kp * stds)).astype(np.int32)


def _requested_bin_count(
    formula: np.ndarray,
    num_bins: int | None,
) -> np.ndarray:
    if num_bins is None:
        return formula
    return np.full(formula.shape, int(num_bins), dtype=np.int32)


def bin_fsbw(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    del num_bins
    stds, mins, maxs = _statistics(arr)
    n_bins = _formula_bin_count(arr, stds, mins, maxs, kp=kp)
    _require_representable_bins("FSBW", mins, maxs, mins, kp * stds)
    values = np.floor((arr.T - mins) / (kp * stds)).T.astype(np.int32)
    return values[..., None], n_bins


def _occupied_bin_counts(values: np.ndarray, block: int = 1024) -> np.ndarray:
    """Number of distinct raw bins in each row of ``values``.

    A raw bin can be any int32 (the smallest int32 for a quotient that is NaN
    or outside the int32 range, as in the native CPU binning). The bins of a
    block of rows are counted in a table indexed by bin - smallest bin when the
    table is no longer than a row or than 1024 bins, and from the sorted bins
    otherwise. Both give the same counts.
    """
    counts = np.empty(values.shape[0], dtype=np.int32)
    for start in range(0, values.shape[0], block):
        rows = values[start:start + block]
        bottom = int(rows.min())
        span = int(rows.max()) - bottom + 1
        if span <= max(rows.shape[1], 1024):
            occupied = np.zeros((rows.shape[0], span), dtype=bool)
            occupied[np.arange(rows.shape[0])[:, None], rows.astype(np.int64) - bottom] = True
            counts[start:start + block] = occupied.sum(axis=1)
        else:
            ordered = np.sort(rows, axis=1)
            counts[start:start + block] = 1 + np.count_nonzero(np.diff(ordered, axis=1), axis=1)
    return counts


def _fsbw_l_limited_widths(mins, maxs, kp: float, bin_limit: int):
    """Bin widths and largest raw bins of genes binned under a bin limit.

    A gene whose FSBW-L bins occupy more than ``bin_limit`` values receives
    the width ``(max - min) / (bin_limit - 1)`` so that it has at most
    ``bin_limit`` bins without merging bins afterwards.  The float32
    operations match ``fsbw_l_limited_geometry`` in
    ``csrc/numpy_discretizer.h``.
    """
    widths = ((maxs - mins) / np.float32(bin_limit - 1)).astype(np.float32)
    with np.errstate(over='ignore'):                # an infinite quotient lies above the largest raw bin
        max_raw = np.minimum(
            np.floor((maxs - (mins - kp * widths)) / widths),
            np.float32(bin_limit - 1),
        )
    return widths, max_raw.astype(np.int32)


def bin_fsbw_l(
    arr: np.ndarray,
    kp: float = 0.5,
    num_bins: int | None = None,
    bin_limit: int | None = None,
):
    del num_bins
    stds, mins, maxs = _statistics(arr)
    n_bins = _formula_bin_count(arr, stds, mins, maxs)
    _require_representable_bins("FSBW-L", mins, maxs, mins - kp * stds, stds)
    values = np.floor((arr.T - (mins - kp * stds)) / stds).T.astype(np.int32)
    if bin_limit is not None:
        limited = _occupied_bin_counts(values) > bin_limit
        if limited.any():
            widths, max_raw = _fsbw_l_limited_widths(
                mins[limited], maxs[limited], kp, bin_limit
            )
            # The quotients are capped at the largest raw bin before the int32 conversion: a quotient above it
            # (also one beyond the int32 range, or infinite when the difference to the shifted boundary overflows)
            # lies above every bin of the limit and takes the largest raw bin, as on the CUDA and C++ routes.
            with np.errstate(over='ignore'):
                widened = np.floor(
                    (arr[limited].T - (mins[limited] - kp * widths)) / widths
                ).T
            values[limited] = np.minimum(widened, max_raw[:, None]).astype(np.int32)
            n_bins[limited] = np.ceil(
                (maxs[limited] - mins[limited]) / widths
            ).astype(np.int32)
    return values[..., None], n_bins


def bin_fsbw_r(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    del num_bins
    stds, mins, maxs = _statistics(arr)
    n_bins = _formula_bin_count(arr, stds, mins, maxs)
    _require_representable_bins("FSBW-R", mins, maxs, mins + kp * stds, stds)
    values = np.floor((arr.T - (mins + kp * stds)) / stds).T.astype(np.int32)
    return values[..., None], n_bins


def bin_fsbw_b(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    del num_bins
    stds, mins, maxs = _statistics(arr)
    n_bins = _formula_bin_count(arr, stds, mins, maxs)
    components = []
    for component in range(3):
        if component % 2 == 1:
            origin = mins + (component // 2 + component % 2) * kp * stds
        else:
            origin = mins - component // 2 * kp * stds
        _require_representable_bins("FSBW-B", mins, maxs, origin, stds)
        values = np.floor((arr.T - origin) / stds).T.astype(np.int32)
        components.append(values)
    stacked = np.stack(components, axis=2)
    # The three shifted origins alone give a constant gene the raw bins 0, -1 and 0, which are two bins.
    stacked[_constant_rows(mins, maxs)] = 0
    return stacked, n_bins


def bin_fsbw_i(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    del kp, num_bins
    stds, mins, maxs = _statistics(arr)
    n_bins = _formula_bin_count(arr, stds, mins, maxs)
    values = ((arr.T - mins) / stds).T
    midpoints = (values[:, :-1] + values[:, 1:]) / 2
    interleaved = np.zeros(
        (values.shape[0], values.shape[1] + midpoints.shape[1])
    )
    interleaved[:, ::2] = values
    interleaved[:, 1::2] = midpoints
    return interleaved.astype(np.float32)[..., None], n_bins


def bin_fsbw_t(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    del num_bins
    stds, mins, maxs = _statistics(arr)
    n_bins = _formula_bin_count(arr, stds, mins, maxs)
    components = []
    for component in range(3):
        if component % 2 == 1:
            origin = mins + (component // 2 + component % 2) * kp * stds
        else:
            origin = mins - component // 2 * kp * stds
        _require_representable_bins("FSBW-T", mins, maxs, origin, stds)
        values = np.floor((arr.T - origin) / stds).T.astype(np.int32)
        maximum = np.max(values, axis=1)
        coefficient = (component + 1) * 10 ** np.ceil(np.log10(maximum))
        values += coefficient[..., None].astype(np.int32)
        components.append(values)
    stacked = np.stack(components, axis=2)
    # One bin for a constant gene, as in bin_fsbw_b.
    stacked[_constant_rows(mins, maxs)] = 0
    return stacked, n_bins


def bin_fsbn(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    del kp
    stds, mins, maxs = _statistics(arr, check_width=num_bins is None)
    n_bins = _requested_bin_count(
        _formula_bin_count(arr, stds, mins, maxs), num_bins
    )
    binned = []
    for gene, data in enumerate(arr):
        edges = np.linspace(np.min(data), np.max(data), n_bins[gene])
        binned.append(np.digitize(data, edges))
    return np.asarray(binned)[..., None], n_bins


def _quantile_codes(data: np.ndarray, bins: int) -> np.ndarray:
    """The labels of pandas.qcut(data, bins, labels=False, duplicates="drop") under pandas 2.x, computed with NumPy
    only, so that they do not depend on the installed pandas. They are the labels of the native FSBQ kernel.

    pandas 2.x passes the probabilities q = np.linspace(0, 1, bins + 1) to np.percentile as q * 100.0, which
    divides them by 100 again (two roundings), and np.percentile interpolates linearly between the sorted values
    at the position (n - 1) * q, with the difference of the two values in the dtype of the data. A value gets the
    count of the distinct internal edges that lie strictly below it (right-closed intervals, the minimum in the
    first one).
    """
    ordered = np.sort(data)
    step = 1.0 / bins
    quantiles = np.arange(bins + 1, dtype=np.float64) * step
    quantiles[-1] = 1.0
    quantiles = (quantiles * 100.0) / 100.0
    position = (ordered.shape[0] - 1) * quantiles
    lower = np.floor(position).astype(np.int64)
    upper = np.ceil(position).astype(np.int64)
    fraction = position - lower
    difference = (ordered[upper] - ordered[lower]).astype(np.float64)
    edges = np.where(fraction >= 0.5, ordered[upper].astype(np.float64) - difference * (1.0 - fraction),
                     ordered[lower].astype(np.float64) + difference * fraction)
    # The internal edges without repeats. The label of a value counts them up to the first one at or above it.
    internal = edges[1:bins]
    distinct = internal[internal != edges[:bins - 1]]
    return np.searchsorted(np.maximum.accumulate(distinct), data.astype(np.float64), side="left")


def bin_fsbq(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    """Quantile bins: the labels of pandas.qcut(..., duplicates="drop") with the rule of pandas 2.x
    (:func:`_quantile_codes`), the same on every installed pandas version and on the native backend."""
    del kp
    stds, mins, maxs = _statistics(arr, check_width=num_bins is None)
    n_bins = _requested_bin_count(
        _formula_bin_count(arr, stds, mins, maxs), num_bins
    )
    constant = _constant_rows(mins, maxs)
    binned = np.zeros(arr.shape, dtype=np.int64)
    for gene, data in enumerate(arr):
        # A constant gene has one bin (every quantile edge is the same value).
        if not constant[gene]:
            binned[gene] = _quantile_codes(data, int(n_bins[gene]))
    return binned[..., None], n_bins


def bin_kmeans(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    """k-means bins with the FastTENET/MATE cluster counts (scikit-learn KMeans(n_clusters, random_state=0) of
    each gene). The labels come from the native k-means of the CPU extension (``kmeans_labels``), the algorithm
    of the native GPU pipeline with the same operations in the same order, so they do not depend on the BLAS
    library of the host or on any thread count."""
    del kp
    from tenex.kernels.cpu_kernel import _load_module

    stds, mins, maxs = _statistics(arr, check_width=num_bins is None)
    n_bins = _requested_bin_count(
        _formula_bin_count(arr, stds, mins, maxs), num_bins
    )
    # One cluster holds every value of a constant gene, and the formula count of such a gene is 0 clusters.
    binned = np.zeros(arr.shape, dtype=np.int64)
    varying = np.flatnonzero(~_constant_rows(mins, maxs))
    if n_bins.size and int(n_bins.max()) > arr.shape[1]:
        raise ValueError(
            f"k-means takes at most one cluster for each value: {int(n_bins.max())} clusters exceed the "
            f"{arr.shape[1]} values of a gene"
        )
    if varying.size:
        import torch

        rows = torch.from_numpy(np.ascontiguousarray(arr[varying], dtype=np.float32))
        clusters = torch.from_numpy(np.ascontiguousarray(n_bins[varying], dtype=np.int32))
        binned[varying] = _load_module().kmeans_labels(rows, clusters).numpy()
    return binned[..., None], n_bins


def bin_log(arr: np.ndarray, kp: float = 0.5, num_bins: int | None = None):
    del kp
    if (arr <= 0).any():
        # The edges are powers of ten between the smallest and the largest value of a gene.
        raise ValueError("FastTENET log discretization requires positive values")
    stds, mins, maxs = _statistics(arr, check_width=num_bins is None)
    n_bins = _requested_bin_count(
        _formula_bin_count(arr, stds, mins, maxs), num_bins
    )
    binned = []
    # The edges of np.logspace from the native computation (te_cpu.log_edges): float64 powers of ten with the same
    # operations on every host, where np.logspace takes the power function of the host and its instruction set.
    from tenex.kernels.cpu_kernel import _load_module

    log_edges = _load_module().log_edges
    for gene, data in enumerate(arr):
        log_maximum = _canonical_log10_ceil(maxs[gene])
        log_minimum = _canonical_log10_floor(mins[gene])
        edges = log_edges(log_minimum, log_maximum, int(n_bins[gene])).numpy()
        binned.append(np.digitize(data, edges))
    return np.asarray(binned)[..., None], n_bins


BINNING_METHODS = {
    "fsbw": bin_fsbw,
    "fsbw-l": bin_fsbw_l,
    "fsbw-r": bin_fsbw_r,
    "fsbw-b": bin_fsbw_b,
    "fsbw-i": bin_fsbw_i,
    "fsbw-t": bin_fsbw_t,
    "fsbn": bin_fsbn,
    "fsbq": bin_fsbq,
    "k-means": bin_kmeans,
    "log": bin_log,
    "default": bin_fsbw_l,
}


# The discretizers whose bins do not depend on num_bins, and the rule of their bins (kp is the bin-width fraction).
NUM_BINS_IGNORED = {
    "fsbw": "kp standard deviations wide, from the minimum of each gene",
    "fsbw-l": "one standard deviation wide, from kp standard deviations below the minimum of each gene",
    "fsbw-r": "one standard deviation wide, from kp standard deviations above the minimum of each gene",
    "fsbw-b": "one standard deviation wide, on three grids shifted by kp standard deviations",
    "fsbw-t": "one standard deviation wide, on three grids shifted by kp standard deviations (tagged)",
    "fsbw-i": "the standardized values of each gene and their midpoints",
}


def warn_ignored_num_bins(method, num_bins) -> None:
    """A UserWarning at the line of the caller when ``num_bins`` is given to a discretizer that does not use it
    (FSBW and its variants: the default FSBW-L among them). It names the discretizer and the rule of its bins; the
    bins are those without num_bins. Python shows it once for each line that calls the package."""
    if num_bins is None or not isinstance(method, str):
        return
    key = method.lower().replace("_", "-")
    rule = NUM_BINS_IGNORED.get("fsbw-l" if key == "default" else key)
    if rule is None:
        return
    from tenex._warnings import warn
    warn(f"binning_method={method!r} does not use num_bins={num_bins}: its bins are {rule}. num_bins sets the "
         f"bin count of FSBN, FSBQ, k-means and LOG only", UserWarning)


def discretize(
    arr: np.ndarray,
    method: str = "fsbw-l",
    *,
    kp: float = 0.5,
    num_bins: int | None = None,
    bin_limit: int | None = None,
):
    """Apply a discretizer with FastTENET's aligned-matrix reduction order.

    FastTENET selects and reorders cells with column-wise advanced indexing,
    which produces an F-contiguous matrix.  Canonicalizing to that layout here
    makes every Python caller reproduce the source pipeline independently of
    the layout supplied by the caller.

    ``bin_limit`` caps the number of FSBW-L bins of each gene during binning
    (FSBW-L only).  A gene whose bins occupy more than ``bin_limit`` values is
    binned again with the width ``(max - min) / (bin_limit - 1)``.  The other
    genes keep the FastTENET bins.  None keeps the FastTENET bins of every
    gene.
    """
    key = method.lower().replace("_", "-")
    function = BINNING_METHODS.get(key)
    if function is None:
        raise ValueError(
            f"Unknown binning method {method!r}; choose from {list(BINNING_METHODS)}"
        )
    if num_bins is not None and (
        isinstance(num_bins, (bool, np.bool_))
        or not isinstance(num_bins, (int, np.integer))
        or int(num_bins) < 2
    ):
        raise ValueError("num_bins must be an integer of at least 2 or None")
    warn_ignored_num_bins(method, num_bins)
    if bin_limit is not None:
        if (isinstance(bin_limit, (bool, np.bool_))
                or not isinstance(bin_limit, (int, np.integer))
                or not 2 <= int(bin_limit) <= 255):
            raise ValueError("bin_limit must be an integer in [2, 255] or None")
        if function is not bin_fsbw_l:
            raise ValueError("bin_limit is available for FSBW-L only")
        matrix = np.asfortranarray(arr, dtype=np.float32)
        return bin_fsbw_l(matrix, kp=float(kp), bin_limit=int(bin_limit))
    matrix = np.asfortranarray(arr, dtype=np.float32)
    return function(matrix, kp=float(kp), num_bins=num_bins)
