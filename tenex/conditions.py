"""The total counts of each cell as a condition of Gaussian TE.

``conditions="log_total_counts"`` asks TENEX for log(1 + n), n the total counts (UMIs) of each sample over all
genes. The counts are summed in int64 (exact and independent of the order of the sums) and converted to float64
once. log(1 + n) is computed by :func:`log1p_float64` from IEEE basic operations only, so the values are the same
bits on every machine; :func:`log_total_counts` gives the same values for an explicit array. The engine takes the
total counts from the first source that applies (TransferEntropyEngine._sample_total_counts).
"""

from __future__ import annotations

import numpy as np

from tenex._warnings import warn

LOG_TOTAL_COUNTS = 'log_total_counts'
# values of a dict entry 'log_total_counts' that ask for the values from the engine
_REQUESTS = ('auto', LOG_TOTAL_COUNTS)
# elements of a dense block, and stored values of a sparse matrix, converted to int64 at a time: None takes as many
# as the available host memory holds (_BLOCK_VALUE_BYTES for each: the int64 copy, its comparison with the input and
# the sums; 2^22 where the available memory is unknown), an integer sets the number (tests of the blocks). The sums
# are exact integers, so they do not depend on the blocks.
_BLOCK_ELEMENTS = None
_SPARSE_BLOCK = None
_BLOCK_VALUE_BYTES = 24


def _block_values(setting, total):
    """The values of one block of ``total`` values (``setting``: _BLOCK_ELEMENTS or _SPARSE_BLOCK)."""
    if setting is not None:
        return max(1, int(setting))
    from tenex._memory_plan import host_room
    from tenex._memory_plan import items
    return items(total, _BLOCK_VALUE_BYTES, host_room(), unknown=1 << 22)

# log(1 + x) from IEEE basic operations (see log1p_float64): ln 2 = LN2_HIGH + LN2_LOW, LN2_HIGH with 32
# significant bits (k LN2_HIGH is exact for |k| < 2^21); SQRT2 = sqrt(2) rounded to float64; SERIES[i - 1] =
# 2 / (2 i + 1) rounded to float64, the coefficients of 2 atanh(s) / s - 2 in powers of s^2 (i = 1 .. 10).
LN2_HIGH = float.fromhex('0x1.62e42fee00000p-1')
LN2_LOW = float.fromhex('0x1.a39ef35793c76p-33')
SQRT2 = float.fromhex('0x1.6a09e667f3bcdp+0')
SERIES = tuple(float.fromhex(h) for h in (
    '0x1.5555555555555p-1', '0x1.999999999999ap-2', '0x1.2492492492492p-2', '0x1.c71c71c71c71cp-3',
    '0x1.745d1745d1746p-3', '0x1.3b13b13b13b14p-3', '0x1.1111111111111p-3', '0x1.e1e1e1e1e1e1ep-4',
    '0x1.af286bca1af28p-4', '0x1.8618618618618p-4'))
TWO_POW_53 = float(2 ** 53)

PROVIDE = (
    "Give the total counts of each sample over all genes in one of three ways: "
    "(1) TransferEntropyEngine(..., total_counts=counts_of_each_sample), in the sample order of the engine; "
    "(2) data=adata, an AnnData with adata.obs['total_counts'] (scanpy.pp.calculate_qc_metrics) or "
    "adata.obs['nCount_RNA'], or with raw counts in adata.layers['counts'], adata.raw.X or adata.X; "
    "(3) conditions={'log_total_counts': tnx.log_total_counts(raw_counts, axis=1)} with the raw counts of all genes "
    "(cells x genes; axis=0 for genes x cells), in the sample order of the engine.")


def log1p_float64(values) -> np.ndarray:
    """log(1 + x) of non-negative finite float64 values, the same bits on every machine.

    Only IEEE operations that are correctly rounded in float64 (+, -, *, / as separate NumPy operations, so no
    fused multiply-add) and the exact np.frexp are used; np.log1p and the C library are not, because their last
    bits depend on the CPU (SIMD code on AVX-512) and on the library version. For an integer x < 2^53, u = 1 + x is
    exact; otherwise the rounding of u is corrected by c = (1 + x - u) / u. With u = m 2^k, m in [sqrt(2)/2,
    sqrt(2)) and f = m - 1 (exact):

        log(1 + x) = k ln 2 + log(1 + f) + c,   log(1 + f) = 2 atanh(s) = f - (f^2/2 - s (f^2/2 + R)),

    s = f / (2 + f), R = sum_{i=1..10} 2 s^(2i) / (2i + 1) (truncation below 2^-60 of the result as |s| <= 0.1716),
    and ln 2 split in a high part with 32 significant bits (k ln 2 high exact) and a low part. Below sqrt(2) - 1 the
    value x itself is f (k = 0, c = 0); from 2^53 on, u = x. Error against mpmath (160 bits): at most 0.592 ulp
    (at x = 2) over 5.6 million integers (every integer to 2^20; 163,840 integers at the start, end, sqrt(2) and
    1.5 points of every binade and at random in it, 2^20 to 2^40; 1.3 million random integers to 2^53), 98.5 to
    99.5% correctly rounded; at most 0.765 ulp over 262,144 random non-integers from 2^-30 to 2^40."""
    x = np.asarray(values, dtype=np.float64)
    direct = x < (SQRT2 - 1.0)
    large = x >= TWO_POW_53
    u = np.where(large, x, 1.0 + x)
    mantissa, exponent = np.frexp(u)                    # u = mantissa 2^exponent, mantissa in [0.5, 1)
    k = (exponent - 1).astype(np.float64)               # u in [2^k, 2^(k + 1))
    correction = np.where(k > 0.0, 1.0 - (u - x), x - (u - 1.0))
    correction = np.where(large, 0.0, correction) / u
    doubled = mantissa * 2.0                            # u / 2^k in [1, 2), exact
    upper = doubled >= SQRT2
    k = np.where(upper, k + 1.0, k)
    f = np.where(upper, mantissa, doubled) - 1.0        # exact: m in [sqrt(2)/2, sqrt(2))
    f = np.where(direct, x, f)
    k = np.where(direct, 0.0, k)
    correction = np.where(direct, 0.0, correction)
    s = f / (2.0 + f)
    z = s * s
    series = SERIES[-1]
    for coefficient in SERIES[-2::-1]:                  # Horner, one rounding for each operation
        series = coefficient + z * series
    r = z * series
    half_square = (0.5 * f) * f
    low = s * (half_square + r) + (k * LN2_LOW + correction)
    return k * LN2_HIGH - ((half_square - low) - f)


def is_anndata(value) -> bool:
    """True for an AnnData object (the check of tenex.pseudotime, without importing anndata)."""
    if (type(value).__module__ or '').split('.')[0] != 'anndata':
        return False
    from tenex.pseudotime._api import _is_anndata
    return _is_anndata(value)


def _is_sparse(value) -> bool:
    """True for a SciPy sparse matrix or array (checked without importing SciPy)."""
    return hasattr(value, 'tocsr') and hasattr(value, 'nnz') and hasattr(value, 'format')


def is_request(value) -> bool:
    """True when a conditions argument (or one of its parts) asks for the log total counts by name."""
    if isinstance(value, str):
        return True
    if isinstance(value, dict):
        return any(isinstance(v, str) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(isinstance(v, str) for v in value)
    return False


def _integer_values(block: np.ndarray):
    """(the values of a block as int64, None) when they are non-negative integers, else (None, reason)."""
    kind = block.dtype.kind
    if kind in 'iu':
        if block.size and kind == 'i' and int(block.min()) < 0:
            return None, 'it holds negative values'
        if block.size and kind == 'u' and block.dtype.itemsize == 8 and int(block.max()) >= 2 ** 63:
            return None, 'it holds values of 2^63 or more'
        return block.astype(np.int64, copy=False), None
    if kind != 'f':
        return None, f'its type {block.dtype} is not a number type of counts'
    with np.errstate(invalid='ignore'):
        values = block.astype(np.int64)
    # NaN, infinities and values out of the int64 range do not survive the round trip
    if not np.array_equal(values, block):
        return None, 'it holds values that are not integers (for example log-normalized values)'
    if values.size and int(values.min()) < 0:
        return None, 'it holds negative values'
    return values, None


def integer_sums(counts, axis: int):
    """Sums of non-negative integer counts over ``axis`` in int64, or (None, reason) when the stored values are not
    non-negative integers. Dense arrays are read in blocks (_BLOCK_ELEMENTS); a CSR or CSC matrix is read through its stored values
    (never densified), whose integer check is the check of the matrix. Returns (sums, None) or (None, reason)."""
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 or 1 for a 2-D counts matrix; got {axis!r}")
    if _is_sparse(counts):
        return _sparse_sums(counts, axis)
    a = np.asarray(counts)
    if a.ndim != 2:
        raise ValueError(f"counts must be a 2-D matrix; got shape {a.shape}")
    n_rows, n_cols = a.shape
    out = np.zeros(n_rows if axis == 1 else n_cols, dtype=np.int64)
    step = max(1, _block_values(_BLOCK_ELEMENTS, n_rows * n_cols) // max(1, n_cols))
    for r0 in range(0, n_rows, step):
        values, reason = _integer_values(a[r0:r0 + step])
        if values is None:
            return None, reason
        if axis == 1:
            out[r0:r0 + step] = values.sum(axis=1, dtype=np.int64)
        else:
            out += values.sum(axis=0, dtype=np.int64)
    return out, None


def _sparse_sums(counts, axis: int):
    fmt = counts.format
    if fmt not in ('csr', 'csc'):
        counts = counts.tocsr()                 # other formats: one CSR copy
        fmt = 'csr'
    n_rows, n_cols = counts.shape
    data, indices, indptr = counts.data, counts.indices, np.asarray(counts.indptr, dtype=np.int64)
    major = n_rows if fmt == 'csr' else n_cols
    # the axis of the compressed pointers is summed in place; the other one gathers by index
    by_pointer = (fmt == 'csr' and axis == 1) or (fmt == 'csc' and axis == 0)
    out = np.zeros(n_rows if axis == 1 else n_cols, dtype=np.int64)
    first = int(indptr[0])
    end = int(indptr[-1])
    block = _block_values(_SPARSE_BLOCK, end - first)
    if by_pointer:
        # rows (CSR) or columns (CSC) in groups of about _SPARSE_BLOCK stored values; exact int64 prefix sums
        g0 = 0
        while g0 < major:
            g1 = int(np.searchsorted(indptr, int(indptr[g0]) + block, side='right')) - 1
            g1 = min(major, max(g1, g0 + 1))
            lo, hi = int(indptr[g0]), int(indptr[g1])
            values, reason = _integer_values(np.asarray(data[lo:hi]))
            if values is None:
                return None, reason
            prefix = np.zeros(hi - lo + 1, dtype=np.int64)
            np.cumsum(values, out=prefix[1:])
            out[g0:g1] = prefix[indptr[g0 + 1:g1 + 1] - lo] - prefix[indptr[g0:g1] - lo]
            g0 = g1
        return out, None
    for lo in range(first, end, block):
        hi = min(end, lo + block)
        values, reason = _integer_values(np.asarray(data[lo:hi]))
        if values is None:
            return None, reason
        np.add.at(out, np.asarray(indices[lo:hi]), values)
    return out, None


def log_total_counts(counts, *, axis=None) -> np.ndarray:
    """log(1 + n) of the total counts n of each cell, the same bits on every machine.

    Parameters
    ----------
    counts : a raw counts matrix, (cells, genes) or (genes, cells), dense or a SciPy sparse matrix (CSR or CSC;
        other formats are converted to CSR once), whose values must be non-negative integers (for a sparse matrix
        only its stored values are checked); or a 1-D array of the total counts of each cell (finite and
        non-negative), for example adata.obs["total_counts"].
    axis : for a matrix, the axis that is summed over, the genes, as in np.sum: 1 for a cells x genes matrix
        (AnnData), 0 for a genes x cells matrix (the 'variables_first' layout of TENEX). It has no default and is
        not given for a 1-D array.

    Returns
    -------
    (n_cells,) float64 array: log1p_float64 of the int64 sums (or of the given totals) converted to float64, the
    values of conditions='log_total_counts'. np.log1p of the same totals can differ in the last bit on some CPUs.
    """
    if not _is_sparse(counts) and np.ndim(counts) == 1:
        if axis is not None:
            raise ValueError("a 1-D array holds the total counts of each cell; give no axis")
        return log1p_float64(per_sample_values(counts, 'total counts'))
    if axis is None:
        raise TypeError("axis is required for a counts matrix: 1 for cells x genes, 0 for genes x cells (the axis of "
                        "the genes, which is summed over)")
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be 0 or 1 (the axis of the genes, which is summed over)")
    sums, reason = integer_sums(counts, int(axis))
    if sums is None:
        raise ValueError(f"log_total_counts needs raw counts (non-negative integers), but {reason}. "
                         f"Normalized or log-transformed values do not give the total counts.")
    return log1p_float64(sums.astype(np.float64))


def per_sample_values(values, name: str) -> np.ndarray:
    """One total count per sample as float64: finite and non-negative (integer types converted exactly)."""
    a = np.asarray(values)
    if a.dtype.kind not in 'iuf':
        raise ValueError(f"{name} must hold numbers; got type {a.dtype}")
    if a.dtype.kind == 'u' and a.dtype.itemsize == 8 and a.size and int(a.max()) >= 2 ** 53:
        raise ValueError(f"{name} holds values of 2^53 or more")
    if a.dtype.kind == 'i' and a.dtype.itemsize == 8 and a.size and int(np.abs(a).max()) >= 2 ** 53:
        raise ValueError(f"{name} holds values of 2^53 or more")
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} holds NaN or infinite values")
    if a.size and float(a.min()) < 0:
        raise ValueError(f"{name} holds negative values")
    return a


def anndata_total_counts(adata, n_samples: int, n_vars: int, over_given_genes: bool):
    """Total counts of the cells of an AnnData, from the first source that applies: adata.obs['total_counts'],
    adata.obs['nCount_RNA'], then the row sums of adata.layers['counts'], adata.raw.X and adata.X, each only when it
    holds non-negative integers. Returns (float64 values, source) or (None, the reasons of every source)."""
    if adata.n_obs != n_samples:
        raise ValueError(f"the AnnData has {adata.n_obs} cells and the engine {n_samples} samples")
    obs = adata.obs
    for column in ('total_counts', 'nCount_RNA'):
        if column in obs.columns:
            return per_sample_values(obs[column].to_numpy(), f"adata.obs[{column!r}]"), f"adata.obs[{column!r}]"
    reasons = ["adata.obs has neither 'total_counts' nor 'nCount_RNA'"]
    candidates = []
    layers = getattr(adata, 'layers', None)
    if layers is not None and 'counts' in layers:
        candidates.append(("adata.layers['counts']", layers['counts']))
    else:
        reasons.append("adata.layers has no 'counts'")
    if getattr(adata, 'raw', None) is not None:
        candidates.append(('adata.raw.X', adata.raw.X))
    else:
        reasons.append('adata.raw is None')
    if adata.X is not None:
        candidates.append(('adata.X', adata.X))
    for label, matrix in candidates:
        if matrix is None:
            reasons.append(f'{label} is empty')
            continue
        if matrix.shape[0] != n_samples:
            reasons.append(f'{label} has {matrix.shape[0]} rows, not {n_samples}')
            continue
        sums, reason = integer_sums(matrix, 1)
        if sums is None:
            reasons.append(f'{label}: {reason}')
            if label != 'adata.X':
                warn(f"total counts: {label} is not raw counts ({reason}); it is skipped", UserWarning)
            continue
        n_genes = int(matrix.shape[1])
        source = f'row sums of {label} ({n_genes:,} genes)'
        if n_genes <= n_vars and not over_given_genes:
            warn_given_genes(source, n_genes)
        return sums.astype(np.float64), source
    return None, reasons


def warn_given_genes(source: str, n_genes: int) -> None:
    warn(
        f"total counts: the {source} cover only the {n_genes:,} genes given to the engine, not every gene of the "
        f"cell. Pass total_counts_over_given_genes=True when these are all genes, or give the total counts over all "
        f"genes with total_counts=.", UserWarning)
