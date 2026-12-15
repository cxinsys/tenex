"""Native CUDA conditional Gaussian transfer entropy (TNX-mGTE) for segmented count series, and the result class
shared with the conditional histogram TE (TNX-mHTE, tenex.multivariate_histogram)."""

from numbers import Integral, Real
import math

import numpy as np
import torch

from tenex._current_device import cuda_available
from tenex._current_device import keeps_current_device
from tenex._device_calls import hold_for_call
from tenex._device_calls import scoped
from tenex._dtype import host_array
from tenex._dtype import host_indices
from tenex._dtype import output_precision
from tenex._dtype import resolve_dtype
from tenex._row_sample import sample_rows
from tenex.kernels._loader import selected_aot
from tenex.inference.nd import DEFAULT_ND_SCALE
from tenex.inference.nd import _validate_nd_scale
from tenex.native import _cuda_tensor


_OUTPUTS = ("matrix", "partial_correlation", "p_values", "deconvolved_matrix", "clr_matrix")

# Match kVarianceFloor in gaussian_te_common.h so the tests and scores retain the same predictors.
_VARIANCE_FLOOR = 1e-12
# A retained source with a larger coefficient in a dropped column has no unique drop-one effect.
_RELATION_FLOOR = 1e-6
# Use the Bartlett adjustment below max(20, retained columns + 2) cells.
_MIN_CLUSTER_CELLS = 20
# Tests can override the available device memory to exercise smaller plans.
_AVAILABLE_BYTES = None
# Aim for 32 MiB for the largest float64 buffer in a block. Only the input shape and batch_cells
# determine block boundaries, keeping the reduction order independent of available memory.
_BLOCK_ELEMENTS = 1 << 22


class MultivariateTEResult:
    """Result of ``multivariate_gaussian_te`` (TNX-mGTE) and ``multivariate_histogram_te`` (TNX-mHTE): matrices with
    one row for each source (in the order of ``sources``) and one column for each gene.

    Attributes
    ----------
    matrix : numpy.ndarray
        The TE in bits, (sources, genes). A CUDA call leaves its outputs on the device; the NumPy copy is made on
        first access and kept (for a call on the CPU it is a view of the tensor of the call).
    matrix_device : torch.Tensor
        The TE as the tensor of the call on the device it ran on (no copy): a CUDA tensor, or a CPU tensor for
        ``multivariate_histogram_te(..., device="cpu")``.
    partial_correlation, partial_correlation_device
        TNX-mGTE: the signed partial correlation of each pair (NumPy and tensor). None for TNX-mHTE.
    p_values, p_values_device
        TNX-mGTE with ``p_values=True``: the two-sided p-values of the partial correlations (float64 NumPy and
        tensor; cell-cluster sandwich or Bartlett, see ``multivariate_gaussian_te``); None otherwise.
    deconvolved_matrix, deconvolved_matrix_device
        TNX-mGTE with ``deconvolve=True``: the directed network deconvolution scores (float32); None otherwise.
    clr_matrix, clr_matrix_device
        TNX-mHTE with ``clr=True``: the CLR scores of the TE (float32); None otherwise.
    source_indices : tuple[int, ...]
        The gene index of each row.
    variable_names : tuple[str, ...] or None
        The names of the genes when the call received ``variable_names``.
    estimator : str
        "TNX-mGTE", "TNX-mHTE" (``conditioning="summaries"``) or "TNX-HTE" (``multivariate_histogram_te`` with
        ``conditioning="target"``: the pairwise histogram TE of the same rows).
    memory_plan : dict
        The batches, the device or host bytes and the restarts of the call (see the estimator).

    The ``*_device`` tensors are those of the call and share its memory (DLPack: ``__dlpack__`` exports the TE).
    """

    __slots__ = ("estimator", "source_indices", "variable_names", "memory_plan", "_device", "_host")

    def __init__(self, *, estimator, matrix, source_indices, variable_names=None, partial_correlation=None,
                 p_values=None, deconvolved_matrix=None, clr_matrix=None, memory_plan=None):
        self.estimator = estimator
        self.source_indices = tuple(int(i) for i in source_indices)
        self.variable_names = None if variable_names is None else tuple(variable_names)
        self.memory_plan = memory_plan
        self._device = dict(matrix=matrix, partial_correlation=partial_correlation, p_values=p_values,
                            deconvolved_matrix=deconvolved_matrix, clr_matrix=clr_matrix)
        self._host = {}

    def _get_host(self, name):
        if name not in self._host:
            value = self._device[name]
            self._host[name] = None if value is None else host_array(value)
        return self._host[name]

    def _get_device(self, name):
        return self._device[name]

    @property
    def matrix(self):
        """The TE matrix as a NumPy array (copied from the device on first access)."""
        return self._get_host("matrix")

    @property
    def matrix_device(self):
        """The TE matrix as the tensor of the call, on the device the call ran on (no copy)."""
        return self._get_device("matrix")

    @property
    def partial_correlation(self):
        """TNX-mGTE: the signed partial correlations as a NumPy array; None for TNX-mHTE."""
        return self._get_host("partial_correlation")

    @property
    def partial_correlation_device(self):
        """TNX-mGTE: the signed partial correlations as the tensor of the call; None for TNX-mHTE."""
        return self._get_device("partial_correlation")

    @property
    def p_values(self):
        """TNX-mGTE with p_values=True: two-sided p-values as a float64 NumPy array; None otherwise."""
        return self._get_host("p_values")

    @property
    def p_values_device(self):
        """TNX-mGTE with p_values=True: two-sided p-values as a float64 tensor; None otherwise."""
        return self._get_device("p_values")

    @property
    def deconvolved_matrix(self):
        """TNX-mGTE with deconvolve=True: the deconvolution scores as a NumPy array; None otherwise."""
        return self._get_host("deconvolved_matrix")

    @property
    def deconvolved_matrix_device(self):
        """TNX-mGTE with deconvolve=True: the deconvolution scores as the tensor of the call; None otherwise."""
        return self._get_device("deconvolved_matrix")

    @property
    def clr_matrix(self):
        """TNX-mHTE with clr=True: the CLR scores as a NumPy array; None otherwise."""
        return self._get_host("clr_matrix")

    @property
    def clr_matrix_device(self):
        """TNX-mHTE with clr=True: the CLR scores as the tensor of the call; None otherwise."""
        return self._get_device("clr_matrix")

    def __dlpack__(self, *args, **kwargs):
        """DLPack export of the TE matrix (the tensor of the call, no copy)."""
        return self.matrix_device.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        return self.matrix_device.__dlpack_device__()

    def to_numpy(self, *, output_dtype=None, index_dtype=None):
        """The matrices (None where not computed) and the source indices as NumPy arrays: ``output_dtype`` casts the
        scores (float16, float32 or float64; None keeps their dtype), ``index_dtype`` the source indices ("auto" or an
        integer dtype; None keeps int64)."""
        precision = output_precision(output_dtype)
        arrays = {name: (self._get_host(name) if precision is None else host_array(self._device[name], precision))
                  for name in _OUTPUTS}
        arrays["source_indices"] = host_indices(np.asarray(self.source_indices, dtype=np.int64), index_dtype)
        return arrays

    def __repr__(self):
        tensor = self._device["matrix"]
        return (f"MultivariateTEResult(estimator={self.estimator!r}, sources={len(self.source_indices)}, "
                f"genes={tensor.shape[1]}, device='{tensor.device}')")


def _resolve_sources(sources, variable_names, genes):
    """(source indices as an int64 NumPy array, variable_names as a tuple or None) of the ``sources`` argument: distinct
    gene indices, or names of ``variable_names`` (one name for each gene)."""
    names = None
    if variable_names is not None:
        if isinstance(variable_names, (str, bytes)):
            raise TypeError("variable_names must be a sequence of names, one for each gene")
        names = tuple(variable_names)
        if len(names) != genes:
            raise ValueError(f"variable_names must hold one name for each of the {genes} genes; got {len(names)}")
    if isinstance(sources, (str, bytes)) or sources is None:
        raise TypeError("sources must be a sequence of gene indices or of names of variable_names")
    if isinstance(sources, (np.ndarray, torch.Tensor)):
        values = sources.tolist() if sources.ndim == 1 else None
    else:
        values = list(sources)
    if not values:
        raise ValueError("sources must be a non-empty sequence of gene indices or of names of variable_names")
    if all(isinstance(v, str) for v in values):
        if names is None:
            raise ValueError("sources given by name need variable_names (one name for each gene)")
        position = {}
        repeated = set()
        for index, name in enumerate(names):
            if name in position:
                repeated.add(name)
            position.setdefault(name, index)
        missing = [v for v in values if v not in position]
        if missing:
            raise ValueError(f"sources not in variable_names: {missing[:5]}")
        ambiguous = [v for v in values if v in repeated]
        if ambiguous:
            raise ValueError(f"sources name genes that appear more than once in variable_names: {ambiguous[:5]}")
        values = [position[v] for v in values]
    elif not all(isinstance(v, (Integral, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError("sources must be a non-empty sequence of gene indices or of names of variable_names")
    indices = np.asarray([int(v) for v in values], dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= genes) or len(np.unique(indices)) != len(indices):
        raise ValueError("sources must be distinct valid gene indices")
    return indices, names


def _deconvolution_scale(value):
    """The deconvolution_scale argument, checked as the network deconvolution checks its scale."""
    return _validate_nd_scale(value, name="deconvolution_scale")


# The rows of the PCA of a call without pca_sample_indices: all rows up to 50,000, else the 50,000 rows with the
# smallest SplitMix64 keys of their indices (tenex._row_sample, shared with mHTE), sorted. Only the number of rows
# decides them, so they are kept for the next call with the same number (an int64 tensor that no code writes; the
# native code copies the rows of each covariance block from it).
_PCA_ROWS = 50_000


def _default_pca_rows(total_rows):
    """The PCA rows of a call without pca_sample_indices: sample_rows(total_rows, 50,000)."""
    return sample_rows(total_rows, _PCA_ROWS)


def _standardize_(values):
    """Standardize each series of ``values`` (cells, time, series) over its time points in place; a series without
    variation becomes 0."""
    mean = values.mean(dim=1, keepdim=True)
    sd = values.std(dim=1, unbiased=False, keepdim=True)
    varied = sd > 0.0
    values.sub_(mean).div_(torch.where(varied, sd, torch.ones_like(sd))).mul_(varied)
    return values


def _cell_series(chunk_counts, src_idx_t, half_life, dev, sources=True):
    """The standardized log1p series of a block of whole cells in float64 on ``dev``: (u of shape (cells, time,
    genes), s of shape (cells, time, sources), or None when ``sources`` is False). The counts are copied, never
    written. A half-life replaces the source counts by exponentially accumulated counts before log1p and
    standardization, with a fresh filter for each cell."""
    u = torch.empty(tuple(chunk_counts.shape), dtype=torch.float64, device=dev)
    u.copy_(chunk_counts)
    s = None
    if sources and half_life is not None:
        decay = math.exp(-math.log(2.0) / float(half_life))
        s = u.index_select(2, src_idx_t)
        for t in range(1, s.shape[1]):
            s[:, t, :].add_(s[:, t - 1, :], alpha=decay)
        _standardize_(s.log1p_())
    _standardize_(u.log1p_())
    if sources and half_life is None:
        s = u.index_select(2, src_idx_t)
    return u, s


def _factor_drop(a, variance):
    """Batched factorization of the symmetric matrices ``a`` (batch, p, p) with the pivot rule of the native scores
    (gaussian_te_multivariate.cuh, multivariate_scores): columns in order, a pivot (the residual of a column given the
    kept columns before it) at or below _VARIANCE_FLOOR of the variance of the column (its diagonal ``variance``)
    drops the column. Returns (keep (batch, p) bool, P (batch, p, p)): P is the inverse of the kept block, 0 in the
    rows and columns of the dropped columns. ``a`` is overwritten."""
    batch, p, _ = a.shape
    keep = torch.zeros((batch, p), dtype=torch.bool, device=a.device)
    for j in range(p):
        d = a[:, j, j]
        kept = d > _VARIANCE_FLOOR * variance[:, j]
        pivot = torch.where(kept, d.clamp(min=0.0).sqrt(), torch.zeros_like(d))
        keep[:, j] = kept
        if j + 1 < p:
            column = a[:, j + 1:, j] / torch.where(kept, pivot, torch.ones_like(pivot)).unsqueeze(1)
            column.mul_(kept.unsqueeze(1))
            a[:, j + 1:, j] = column
            a[:, j + 1:, j + 1:].sub_(column.unsqueeze(2) * column.unsqueeze(1))
        a[:, j, j] = pivot
    lower = torch.tril(a)
    lower.mul_(keep.unsqueeze(2))
    lower.add_(torch.diag_embed((~keep).to(lower.dtype)))
    inverse = torch.cholesky_inverse(lower)
    inverse.mul_(keep.unsqueeze(2) & keep.unsqueeze(1))
    return keep, inverse


def _target_fits(g_zz, g_zy, g_zn, now_ss, future_now, future_ss, source_of_gene, n_src, n_obs, batch):
    """The fit of every target as the native scores make it. The design of target g is [its own present value
    y_now, the sources except g, the PCs] in this order (unscaled cross products of the cells); ``_factor_drop``
    decides the kept columns. A source is identifiable unless a dropped nonconstant column depends on it (coefficient
    above _RELATION_FLOOR in the regression of that column on the kept ones), and tested when it is kept,
    identifiable and the future of the target varies (mean square above the floor), as in the native scores.

    Returns a dict of tensors over the genes: keep (genes, p) bool, tested (genes, n_src) bool, beta (genes, p) the
    coefficients, coef (genes, m) = -P[1:, 0] (b_n / rn2 of the Frisch-Waugh-Lovell form, 0 when y_now is
    dropped), b_n (genes, m) the regression of y_now on the kept other columns, p_diag (genes, n_src) the diagonal
    of P at the sources and p_act (genes,) the kept columns."""
    m = g_zz.shape[0]
    p = m + 1
    genes = g_zy.shape[1]
    dev = g_zz.device
    out = dict(keep=torch.zeros((genes, p), dtype=torch.bool, device=dev),
               tested=torch.zeros((genes, n_src), dtype=torch.bool, device=dev),
               beta=torch.zeros((genes, p), dtype=torch.float64, device=dev),
               coef=torch.zeros((genes, m), dtype=torch.float64, device=dev),
               b_n=torch.zeros((genes, m), dtype=torch.float64, device=dev),
               p_diag=torch.zeros((genes, n_src), dtype=torch.float64, device=dev))
    for g0 in range(0, genes, batch):
        g1 = min(genes, g0 + batch)
        idx = torch.arange(g0, g1, device=dev)
        b = g1 - g0
        a = torch.empty((b, p, p), dtype=torch.float64, device=dev)
        a[:, 0, 0] = now_ss[g0:g1]
        a[:, 1:, 0] = g_zn[:, g0:g1].T
        a[:, 0, 1:] = g_zn[:, g0:g1].T
        a[:, 1:, 1:] = g_zz
        rhs = torch.empty((b, p), dtype=torch.float64, device=dev)
        rhs[:, 0] = future_now[g0:g1]
        rhs[:, 1:] = g_zy[:, g0:g1].T
        own = source_of_gene[g0:g1]
        is_source = own >= 0
        if bool(is_source.any()):
            rows = idx[is_source] - g0
            cols = own[is_source] + 1
            a[rows, cols, :] = 0.0
            a[rows, :, cols] = 0.0
            rhs[rows, cols] = 0.0
        original = a.clone()
        variance = torch.diagonal(original, dim1=1, dim2=2)
        keep, inverse = _factor_drop(a, variance)
        del a
        beta = torch.bmm(inverse, rhs.unsqueeze(2)).squeeze(2)
        identifiable = torch.ones((b, n_src), dtype=torch.bool, device=dev)
        dependent = (~keep[:, 1:]) & (variance[:, 1:] / float(n_obs) > _VARIANCE_FLOOR)
        if bool(dependent.any()):
            relation = torch.bmm(inverse[:, 1:n_src + 1, :], original[:, :, 1:])
            linked = (relation.abs() > _RELATION_FLOOR) & dependent.unsqueeze(1)
            identifiable = ~linked.any(dim=2)
            del relation, linked
        varied = future_ss[g0:g1] / float(n_obs) > _VARIANCE_FLOOR
        coef = -inverse[:, 1:, 0]
        p_yy = inverse[:, 0, 0]
        out["keep"][g0:g1] = keep
        out["tested"][g0:g1] = keep[:, 1:n_src + 1] & identifiable & varied.unsqueeze(1)
        out["beta"][g0:g1] = beta
        out["coef"][g0:g1] = coef
        out["b_n"][g0:g1] = torch.where(p_yy.unsqueeze(1) > 0.0,
                                        coef / torch.where(p_yy > 0.0, p_yy, torch.ones_like(p_yy)).unsqueeze(1),
                                        torch.zeros_like(coef))
        out["p_diag"][g0:g1] = torch.diagonal(inverse, dim1=1, dim2=2)[:, 1:n_src + 1]
        del original, inverse, keep, beta
    out["p_act"] = out["keep"].sum(dim=1)
    return out


def _design_groups(keep, g_zz, n_src):
    """The targets with the same kept design columns besides y_now, each with the inverse cross products of those
    columns (the Frisch-Waugh-Lovell form shares it). Returns a list of (genes (long tensor), kept columns (long
    tensor), the sources among them (long tensor), the columns of the inverse at those sources (kept x sources))."""
    patterns, inverse_of = torch.unique(keep[:, 1:].to(torch.uint8), dim=0, return_inverse=True)
    groups = []
    for index in range(patterns.shape[0]):
        genes = torch.nonzero(inverse_of == index).flatten()
        columns = torch.nonzero(patterns[index]).flatten()
        sources = columns[columns < n_src]
        if columns.numel() == 0 or sources.numel() == 0:
            groups.append((genes, columns, sources, None))
            continue
        block = g_zz.index_select(0, columns).index_select(1, columns).unsqueeze(0).clone()
        variance = torch.diagonal(block, dim1=1, dim2=2).clone()
        _, inverse = _factor_drop(block, variance)
        at = torch.nonzero(columns < n_src).flatten()
        groups.append((genes, columns, sources, inverse[0].index_select(1, at).contiguous()))
    return groups


def _available_bytes(dev):
    """The bytes that the plan of the p-values may take on ``dev`` (_AVAILABLE_BYTES when set). On a CUDA device: the
    free memory and the cached segments of PyTorch that hold no tensor (the allocator releases them when a request
    does not fit), without the free parts of segments that also hold tensors (a block larger than such a part cannot
    use it). On the CPU: the available host memory."""
    if _AVAILABLE_BYTES is not None:
        return int(_AVAILABLE_BYTES)
    from tenex.gaussian_te_degenerate import memory_available

    return int(memory_available(dev))


def _release_cache(dev):
    """Gives the cached segments of PyTorch that hold no tensor back to a CUDA device ``dev`` between two stages of the
    p-values, so that a stage does not split the free segments of the stage before it into parts that its larger
    buffers cannot use (the plan counts each stage from the segments that it makes itself)."""
    if dev.type == "cuda":
        from tenex.gaussian_te import release_cached_segments

        release_cached_segments(dev)


def _block_shape(*, cells, steps, genes, n_src, n_components, t_eff, freq, fallback, batch_cells):
    """(cells_per_block, targets_per_block, genes_per_block, pairs_per_block): the canonical blocks of the p-values,
    from the shape and ``batch_cells`` only. A block of cells holds whole cells (at most ``batch_cells``) whose largest
    per-cell buffer (the series u, the (sources, genes) and (design, genes) cross products, the design rows) fills at
    most _BLOCK_ELEMENTS values (at least one cell); a block of the fits holds the targets whose (p, p) design
    matrices fill at most _BLOCK_ELEMENTS values (at least one); a block of the Bartlett spectra holds the genes whose
    spectra of one block of cells fill at most _BLOCK_ELEMENTS values (at least one); a block of pairs of the targets
    with a design of their own holds the pairs whose influence columns over one block of cells fill at most
    _BLOCK_ELEMENTS values (at least one)."""
    m = n_src + n_components
    p = m + 1
    cell_values = max(steps * genes, n_src * genes, m * genes, t_eff * (2 * m + n_src), 1)
    cells_per_block = max(1, min(cells, _BLOCK_ELEMENTS // cell_values))
    if batch_cells is not None:
        cells_per_block = max(1, min(cells_per_block, int(batch_cells)))
    targets_per_block = max(1, min(genes, _BLOCK_ELEMENTS // (p * p)))
    genes_per_block = genes
    if fallback:
        gene_values = cells_per_block * ((t_eff + 7 * freq) * n_src + 5 * freq)
        genes_per_block = max(1, min(genes, _BLOCK_ELEMENTS // max(1, gene_values)))
    pairs_per_block = max(1, _BLOCK_ELEMENTS // max(1, cells_per_block * t_eff))
    return int(cells_per_block), int(targets_per_block), int(genes_per_block), int(pairs_per_block)


def _p_value_plan(*, cells, steps, genes, n_src, n_components, t_eff, freq, fallback, rows_per_block, count_bytes,
                  batch_cells, dev):
    """The plan of the p-values: the canonical blocks (_block_shape) and, from the buffers that they allocate (float64,
    8 bytes) and the available memory, how many blocks of cells keep their series between the passes. Each stage is
    counted with every buffer that one block allocates held at once, in the segments that the PyTorch allocator makes
    for them on a CUDA device (tenex._memory_plan.reserved_bytes), beside the buffers that the call holds through the
    passes; the stages release the cached segments of the stage before them (_release_cache). Returns a dict: the
    blocks (``cells_per_block``, ``targets_per_block``, ``genes_per_block``, ``cell_blocks``), the blocks of cells
    whose series stay in memory (``cached_blocks``; ``cached`` when all of them do), the planned peak bytes
    (``planned_bytes``) and the available bytes (``available_bytes``). The free memory changes only
    ``cached_blocks``, so no value. Raises a ValueError before any work when a least unit does not fit: one block of
    cells in a pass (a block cannot be split, as its sums would then change with the memory), the PCA covariance with
    its eigensolver, one block of targets of the fits."""
    from tenex._memory_plan import refusal
    from tenex._memory_plan import reserved_bytes

    g, s, t, k, pcs = genes, steps, t_eff, n_src, n_components
    m = k + pcs
    p = m + 1
    b, targets, gene_block, pair_block = _block_shape(cells=cells, steps=steps, genes=genes, n_src=n_src,
                                                      n_components=n_components, t_eff=t_eff, freq=freq,
                                                      fallback=fallback, batch_cells=batch_cells)
    # the pairs of the targets with a design of their own (at most every pair) in blocks of pair_block
    pair_block = min(pair_block, k * g)
    n_blocks = -(-cells // b)

    def need(*values):
        """The bytes of float64 buffers of ``values`` values allocated in this order and held at once."""
        sizes = tuple(8 * int(v) for v in values if int(v) > 0)
        return int(reserved_bytes(*sizes)) if dev.type == "cuda" else int(sum(sizes))

    # held through the passes: the axes of the PCA; the cross products and moments; the fits of the targets (keep and
    # tested as bytes); the coefficient matrices of the residuals; the inverses of the design groups (the targets that
    # are sources have a design of their own, beside the design shared by the other targets) or, for the groups of a
    # single target, their influence weights side by side with the sources and targets of their pairs; the sums of the
    # cell-cluster and the Bartlett statistics
    held = need(g * pcs, g, pcs, m * m, m * g, m * g, g, g, g, (g * p + g * k + 7) // 8, g * p, g * m, g * m, g * k, g,
                m * g, m * g, g, m * g, (k + 1) * m * k, 3 * (k + 1) * k, g, *([k * g] * 9))
    # the series of one block: the counts on the device, u, and the source series (filtered when a half-life is set)
    # with the statistics of the standardization
    series = (b * s * g * count_bytes // 8 + 1, b * s * g, b * s * k, 3 * b * g, 3 * b * k)
    cache_block = need(b * s * g, b * s * k)
    # one block of the PCA: its sampled rows, their mean, and the scatter of all genes; the eigensolver of the scatter
    pca_stage = need(g * g, g, *series, rows_per_block * g, rows_per_block, rows_per_block, 2 * g) if pcs else 0
    eigh_stage = need(g * g, g, g * g, 2 * g * g, g * pcs, g * pcs) if pcs else 0
    # one block of pass 1: its present values in one matrix for the PC product, the PC columns, the design rows, the
    # products of the design with itself, the future and the present of each cell, their sums, and a product of the
    # series with its sum
    design = (b * t * g, b * t * pcs, b * t * m)
    pass1_stage = need(*series, *design, b * m * m, m * m, b * m * g, m * g, b * m * g, m * g, b * t * g, b * g, g)
    # one block of pass 2: the residuals e and r_n of every target, a product of them with its sums, and for a design
    # group the kept design columns, the influence columns, the copies of the residuals of the genes of the group,
    # the cross products with the influence columns, the cell scores, the weights and their temporaries, and one block
    # of genes of the Bartlett spectra (the source residuals of the pairs, their transforms, powers and products, the
    # spectrum of the residual of each gene; a ninth more for the complex parts)
    spectra = b * ((t + 7 * freq) * k + 5 * freq) * gene_block * 9 // 8 if fallback else 0
    pass2_stage = need(*series, *design, b * t * g, b * t * g, b * t * g, b * g, b * g, b * g, b * t * m, b * t * k,
                       b * t * g, b * t * g, b * k * g, b * k * g, b * k, *([b * k * g] * 5), *([k * g] * 6),
                       spectra, k * g, k * g, *([b * t * pair_block] * 3), *([b * pair_block] * 8),
                       *([pair_block] * 3))
    # one block of targets of the fits (the design matrices, their factor, inverse and products, the right sides and
    # the coefficients)
    fit_stage = need(*([targets * p * p] * 7), targets * p * m, targets * p * m, *([targets * p] * 4))
    # the p-values from the sums, including the drop in RSS and the validity and exact-fit masks
    final_stage = need(*([k * g] * 15), (2 * k * g + 7) // 8)
    available = _available_bytes(dev)
    room = available - held
    where = str(dev)
    memory = "host" if dev.type == "cpu" else "device"

    def refuse(what, stage):
        raise refusal(f"the TNX-mGTE p-values ({what})", stage + held, available, device=dev if dev.type == "cuda"
                      else where, memory=memory)

    if pcs and room < max(pca_stage, eigh_stage):
        refuse(f"the PCA covariance of {g} genes with its eigensolver and one block of {b} cells",
               max(pca_stage, eigh_stage))
    if room < fit_stage:
        refuse(f"the fits of one block of {targets} targets", fit_stage)
    if room < max(pass1_stage, pass2_stage):
        refuse(f"one block of {b} cells" + (f" with {gene_block} genes of the Bartlett spectra" if fallback else ""),
               max(pass1_stage, pass2_stage))
    if room < final_stage:
        refuse("the p-values of the sums", final_stage)
    stage = max(pca_stage, eigh_stage, pass1_stage, pass2_stage, fit_stage)
    cached_blocks = int(min(n_blocks, max(0, room - stage) // max(1, cache_block)))
    peak = held + max(stage + cached_blocks * cache_block, final_stage)
    return dict(cells_per_block=b, genes_per_block=gene_block, targets_per_block=targets, cell_blocks=int(n_blocks),
                cached_blocks=cached_blocks, cached=cached_blocks == n_blocks, planned_bytes=int(peak),
                available_bytes=int(available))


def _multivariate_gaussian_p_values(
    counts,
    source_indices,
    correlation_device,
    *,
    tau: int,
    burn_in: int,
    half_life,
    n_components: int,
    pca_rows: torch.Tensor,
    batch_cells,
    dev: torch.device,
    plan_report=None,
) -> torch.Tensor:
    """Two-sided p-values of the TNX-mGTE partial correlations (float64 tensor of shape ``(n_sources, genes)`` on
    ``dev``), from the same model as the scores: for target g the least-squares fit without an intercept of its
    standardized log1p value at t + tau on [y_now, the sources except g, the PCs] at t over the valid rows of all
    cells, with the columns that the native scores keep (``_target_fits``).

    Target g with p_g kept columns and C cells takes the cell-cluster sandwich test when C >= max(20, p_g + 2): the
    coefficient beta_j of source j against V_j = C / (C - p_g) sum_c u_c^2, u_c = sum_t q_t e_t over the rows of
    cell c (q = X P e_j the influence column of the full design, e the residual), with the t law at
    nu = max(1, (C_eff - 1) (C - p_g) / C), C_eff = (sum_c w_c)^2 / sum_c w_c^2 and w_c = (sum_t q_t^2)(sum_t e_t^2)
    over the rows of cell c (an effective number of clusters). Fewer cells take the Bartlett adjustment of TNX-GTE
    (gaussian_te_bartlett.h) with the conditioning set of the target: the residual e of the target and the residual
    of source j given the other kept columns, F = C sum_c X_c / (sum_c e_c^2 sum_c s_c^2) with
    X_c = sum over all lags of the autocovariance sums of e and s within cell c (cells independent, no product of
    two cells), F = max(F, the largest F of a cell) and nu = the smallest nu of a cell (nu = 2 F^2 / V of the one
    cell when C = 1), nu / tau for tau >= 2, f = max(1, F), df_r = max(1, N / f - p_g), and the t law at
    min(df_r, nu) for t^2 = df_r (RSS_reduced - RSS_full) / RSS_full from the float64 fit.

    Pairs that are not tested (the source is the target, a dropped or not identifiable column, a target without
    variation, r = 0) get 1; a pair whose sandwich variance is at or below _VARIANCE_FLOOR of its independent-row
    variance (rss P_jj / N), so that the cells carry no information on its spread (for example identical cells),
    gets 1. A numerically exact full fit with a nondegenerate reduced fit gets the smallest p-value. We compare
    the two residual norms in float64 because a noisy partial correlation can round to one. Every p-value lies in
    [SMALLEST_P_VALUE, 1] (tenex.gaussian_te, 2^-149, as TNX-GTE).

    Every sum runs over the canonical blocks of ``_block_shape`` (whole cells, targets of the fits, genes of the
    Bartlett spectra), which follow from the shape and ``batch_cells`` only, and adds the sum of each block to the
    total in the order of the blocks; the PCA merges the covariance of the sampled rows of each block in that order.
    The available memory decides only how many blocks of cells keep their series between the passes
    (``_p_value_plan``), so the p-values are the same bits on every plan. ``plan_report`` (a dict) receives the plan
    and the targets of each test."""
    from scipy.special import stdtr

    from tenex.gaussian_te import SMALLEST_P_VALUE

    cells, steps, genes = (int(v) for v in counts.shape)
    n_src = len(source_indices)
    t_eff = steps - tau - burn_in
    n_obs = cells * t_eff
    m = n_src + n_components
    src_idx_t = torch.tensor(source_indices, dtype=torch.long, device=dev)
    source_of_gene = torch.full((genes,), -1, dtype=torch.long, device=dev)
    source_of_gene[src_idx_t] = torch.arange(n_src, device=dev)
    first_now = burn_in
    first_future = burn_in + tau

    rows_np = pca_rows.cpu().numpy() if n_components > 0 else np.zeros(0, dtype=np.int64)
    n_sub = int(rows_np.size)
    cell_of = rows_np // steps
    step_of = rows_np % steps
    # the fallback decides by the kept columns of each target; plan its spectra when any target may take it
    fallback = cells < max(_MIN_CLUSTER_CELLS, m + 1 + 2)
    fft_length = 1 << max(0, 2 * t_eff - 1).bit_length()
    freq = fft_length // 2 + 1
    block, _, _, pair_block = _block_shape(cells=cells, steps=steps, genes=genes, n_src=n_src,
                                           n_components=n_components, t_eff=t_eff, freq=freq, fallback=fallback,
                                           batch_cells=batch_cells)
    rows_per_block = int(np.bincount(cell_of // block).max()) if n_sub else 0
    plan = _p_value_plan(cells=cells, steps=steps, genes=genes, n_src=n_src, n_components=n_components, t_eff=t_eff,
                         freq=freq, fallback=fallback, rows_per_block=rows_per_block,
                         count_bytes=int(counts.element_size()), batch_cells=batch_cells, dev=dev)
    starts = range(0, cells, block)
    # the series of the first plan["cached_blocks"] blocks, each in buffers of its own (the same buffers and values as
    # a block that is computed again)
    cache = [None] * len(starts)

    def series(need_sources=True):
        """(c0, c1, u, s) of the canonical blocks of cells in their order, from the cache for the blocks that the plan
        keeps."""
        for index, c0 in enumerate(starts):
            c1 = min(cells, c0 + block)
            entry = cache[index]
            if entry is None:
                keep = index < plan["cached_blocks"]
                entry = _cell_series(counts[c0:c1], src_idx_t, half_life, dev, sources=need_sources or keep)
                if keep:
                    cache[index] = entry
            yield c0, c1, entry[0], entry[1]
            del entry

    # PCA of the sampled rows: the covariance accumulated over blocks of cells (each block centered on its own mean
    # and merged exactly), then the eigenvectors of the largest eigenvalues (0 for an eigenvalue at or below 0).
    mean_pc = None
    axes = None
    if n_components > 0:
        if n_sub == 0:
            axes = torch.zeros((genes, n_components), device=dev, dtype=torch.float64)
            mean_pc = torch.zeros((genes,), device=dev, dtype=torch.float64)
        else:
            scatter = torch.zeros((genes, genes), device=dev, dtype=torch.float64)
            mean = torch.zeros((genes,), device=dev, dtype=torch.float64)
            taken = 0
            for c0, c1, u, _ in series(need_sources=False):
                lo = int(np.searchsorted(cell_of, c0, side="left"))
                hi = int(np.searchsorted(cell_of, c1, side="left"))
                if hi <= lo:
                    del u
                    continue
                local_cell = torch.from_numpy((cell_of[lo:hi] - c0).astype(np.int64)).to(dev)
                local_step = torch.from_numpy(step_of[lo:hi].astype(np.int64)).to(dev)
                x = u[local_cell, local_step, :]
                count = hi - lo
                block_mean = x.mean(dim=0)
                x.sub_(block_mean)
                scatter.addmm_(x.T, x)
                if taken:
                    delta = block_mean - mean
                    scatter.addr_(delta, delta, alpha=taken * count / (taken + count))
                    mean.add_(delta, alpha=count / (taken + count))
                else:
                    mean.copy_(block_mean)
                taken += count
                del x, u
            scatter.div_(float(n_sub))
            _release_cache(dev)
            if float(scatter.abs().max().item()) > 0.0:
                values, vectors = torch.linalg.eigh(scatter)
                top_values = values[-n_components:].flip(dims=[0])
                top = vectors[:, -n_components:].flip(dims=[1])
                axes = torch.where(top_values.unsqueeze(0) > 0.0, top, torch.zeros_like(top)).contiguous()
                del values, vectors, top
            else:
                axes = torch.zeros((genes, n_components), device=dev, dtype=torch.float64)
            mean_pc = mean
            del scatter
        shift = mean_pc @ axes

    def design(u, s):
        """(future, present, design) of a block: views of u at t + tau and t, and [sources, PCs] at t."""
        future = u[:, first_future:, :]
        now = u[:, first_now:steps - tau, :]
        source_now = s[:, first_now:steps - tau, :]
        if n_components > 0:
            pcs = torch.matmul(now, axes).sub_(shift)
            z = torch.cat((source_now, pcs), dim=2)
            del pcs
        else:
            z = source_now.contiguous()
        return future, now, z

    # Pass 1: the cross products of all cells, block by block in their order.
    _release_cache(dev)
    g_zz = torch.zeros((m, m), device=dev, dtype=torch.float64)
    g_zy = torch.zeros((m, genes), device=dev, dtype=torch.float64)
    g_zn = torch.zeros((m, genes), device=dev, dtype=torch.float64)
    now_ss = torch.zeros((genes,), device=dev, dtype=torch.float64)
    future_now = torch.zeros((genes,), device=dev, dtype=torch.float64)
    future_ss = torch.zeros((genes,), device=dev, dtype=torch.float64)
    for _, _, u, s in series():
        future, now, z = design(u, s)
        zt = z.transpose(1, 2)
        g_zz += torch.bmm(zt, z).sum(dim=0)
        g_zy += torch.bmm(zt, future).sum(dim=0)
        g_zn += torch.bmm(zt, now).sum(dim=0)
        now_ss += (now * now).sum(dim=(0, 1))
        future_now += (future * now).sum(dim=(0, 1))
        future_ss += (future * future).sum(dim=(0, 1))
        del future, now, z, zt, u, s

    _release_cache(dev)
    fits = _target_fits(g_zz, g_zy, g_zn, now_ss, future_now, future_ss, source_of_gene, n_src, n_obs,
                        plan["targets_per_block"])
    p_act = fits["p_act"]
    use_cluster = (cells >= _MIN_CLUSTER_CELLS) & (p_act + 2 <= cells)
    any_cluster = bool(use_cluster.any())
    any_fallback = bool((~use_cluster).any())
    groups = _design_groups(fits["keep"], g_zz, n_src)
    coef_t = fits["coef"].T.contiguous()                      # (m, genes)
    beta_z = fits["beta"][:, 1:].T.contiguous()               # (m, genes)
    beta_now = fits["beta"][:, 0].contiguous()                # (genes,)
    b_now = fits["b_n"].T.contiguous()                        # (m, genes)
    del g_zy, g_zn

    rss = torch.zeros((genes,), device=dev, dtype=torch.float64)
    u2_sum = torch.zeros((n_src, genes), device=dev, dtype=torch.float64)
    w1 = torch.zeros((n_src, genes), device=dev, dtype=torch.float64)
    w2 = torch.zeros((n_src, genes), device=dev, dtype=torch.float64)
    cross_sum = torch.zeros((n_src, genes), device=dev, dtype=torch.float64)
    source_ss = torch.zeros((n_src, genes), device=dev, dtype=torch.float64)
    cell_f = torch.full((n_src, genes), -math.inf, device=dev, dtype=torch.float64)
    cell_nu = torch.full((n_src, genes), math.inf, device=dev, dtype=torch.float64)
    single_v = torch.zeros((n_src, genes), device=dev, dtype=torch.float64)
    weights = torch.full((freq,), 2.0, device=dev, dtype=torch.float64)
    weights[0] = 1.0
    weights[-1] = 1.0
    gene_block = plan["genes_per_block"]

    # Which design groups take the cell-cluster sums and which the Bartlett spectra (read once, not in every block).
    # The groups of a single target (a target that is a source has a design of its own) take the cell-cluster sums of
    # all their pairs in one product: their influence weights side by side (zero at the columns that a group does not
    # keep), in blocks of pair_block pairs. The other groups take their own products.
    flags = []
    single_weights, single_sources, single_genes = [], [], []
    for genes_g, columns, sources_g, inverse_src in groups:
        cluster_g = inverse_src is not None and any_cluster and bool(use_cluster.index_select(0, genes_g).any())
        fallback_g = inverse_src is not None and any_fallback and bool((~use_cluster).index_select(0, genes_g).any())
        single = cluster_g and genes_g.numel() == 1
        if single:
            weights_g = torch.zeros((m, sources_g.numel()), device=dev, dtype=torch.float64)
            weights_g.index_copy_(0, columns, inverse_src)
            single_weights.append(weights_g)
            single_sources.append(sources_g)
            single_genes.append(genes_g.expand(sources_g.numel()))
        flags.append((cluster_g and not single, fallback_g))
    groups = [(genes_g, columns, sources_g, inverse_src if any(flag) else None)
              for (genes_g, columns, sources_g, inverse_src), flag in zip(groups, flags)]
    pair_blocks = []
    if single_weights:
        weights_all = torch.cat(single_weights, dim=1)
        sources_all = torch.cat(single_sources)
        genes_all = torch.cat(single_genes)
        del single_weights
        for lo in range(0, weights_all.shape[1], pair_block):
            pair_sources = sources_all[lo:lo + pair_block]
            pair_genes = genes_all[lo:lo + pair_block]
            pair_blocks.append((weights_all[:, lo:lo + pair_block].contiguous(), pair_sources, pair_genes,
                                coef_t[pair_sources, pair_genes]))
        del weights_all, sources_all, genes_all

    # Pass 2: the residuals of every target, the cell scores and the spectra, block by block in their order.
    _release_cache(dev)
    for _, _, u, s in series():
        future, now, z = design(u, s)
        e = torch.matmul(z, beta_z)
        e.neg_().add_(future).addcmul_(now, beta_now, value=-1.0)
        r_n = torch.matmul(z, b_now)
        r_n.neg_().add_(now)
        del future, now
        e_ss = (e * e).sum(dim=1)                              # (b, genes)
        rss += e_ss.sum(dim=0)
        d = (r_n * e).sum(dim=1)
        rn_ss = (r_n * r_n).sum(dim=1)
        for weights_p, sources_p, genes_p, coef_p in pair_blocks:
            q = torch.matmul(z, weights_p)                                  # (b, t, pairs)
            picked = e.index_select(2, genes_p)
            a = (q * picked).sum(dim=1)                                      # (b, pairs)
            picked = r_n.index_select(2, genes_p)
            qr = (q * picked).sum(dim=1)
            del picked
            q_ss = (q * q).sum(dim=1)
            del q
            score = a.sub_(coef_p * d.index_select(1, genes_p))             # u_c of each pair
            w = q_ss.sub_(2.0 * coef_p * qr).add_(coef_p * coef_p * rn_ss.index_select(1, genes_p))
            w.mul_(e_ss.index_select(1, genes_p))
            u2_sum[sources_p, genes_p] += (score * score).sum(dim=0)
            w1[sources_p, genes_p] += w.sum(dim=0)
            w2[sources_p, genes_p] += (w * w).sum(dim=0)
            del a, qr, score, q_ss, w
        for (genes_g, columns, sources_g, inverse_src), (cluster_g, fallback_g) in zip(groups, flags):
            if inverse_src is None:
                continue
            q = torch.matmul(z.index_select(2, columns), inverse_src)        # (b, t, sources of the group)
            coef_g = coef_t.index_select(0, sources_g).index_select(1, genes_g)   # (sources, group genes)
            if cluster_g:
                many = genes_g.numel() * 2 > genes
                e_g = e if many else e.index_select(2, genes_g)
                rn_g = r_n if many else r_n.index_select(2, genes_g)
                qt = q.transpose(1, 2)
                a = torch.bmm(qt, e_g)
                qr = torch.bmm(qt, rn_g)
                if many:
                    a = a.index_select(2, genes_g)
                    qr = qr.index_select(2, genes_g)
                del e_g, rn_g
                d_g = d.index_select(1, genes_g).unsqueeze(1)
                score = a.sub_(coef_g.unsqueeze(0) * d_g)                     # u_c of each pair
                q_ss = (q * q).sum(dim=1).unsqueeze(2)
                q_ss = q_ss - 2.0 * coef_g.unsqueeze(0) * qr + (coef_g * coef_g).unsqueeze(0) * rn_ss.index_select(
                    1, genes_g).unsqueeze(1)
                w = q_ss.mul_(e_ss.index_select(1, genes_g).unsqueeze(1))
                rows = sources_g.unsqueeze(1)
                cols = genes_g.unsqueeze(0)
                u2_sum[rows, cols] += (score * score).sum(dim=0)
                w1[rows, cols] += w.sum(dim=0)
                w2[rows, cols] += (w * w).sum(dim=0)
                del a, qr, score, q_ss, w
            if fallback_g:
                for lo in range(0, genes_g.numel(), gene_block):
                    part = genes_g[lo:lo + gene_block]
                    coef_p = coef_g[:, lo:lo + gene_block]
                    # the residual of each source given the other kept columns (q*, up to its scale)
                    residual = q.unsqueeze(3) - coef_p.unsqueeze(0).unsqueeze(0) * r_n.index_select(
                        2, part).unsqueeze(2)                                 # (b, t, sources, part)
                    s_ss = (residual * residual).sum(dim=1)                  # (b, sources, part)
                    spectrum = torch.fft.rfft(residual, n=fft_length, dim=1)
                    del residual
                    s_power = spectrum.real.square() + spectrum.imag.square()   # (b, freq, sources, part)
                    del spectrum
                    pe = torch.fft.rfft(e.index_select(2, part), n=fft_length, dim=1)
                    pe = (pe.real.square() + pe.imag.square()).unsqueeze(2)  # (b, freq, 1, part)
                    product = s_power.mul_(pe)
                    x_c = torch.tensordot(product, weights, dims=([1], [0])) / float(fft_length)
                    y_c = torch.tensordot(product.square_(), weights, dims=([1], [0])) / float(fft_length)
                    del product, s_power, pe
                    e_c = e_ss.index_select(1, part).unsqueeze(1)            # (b, 1, part)
                    rows = sources_g.unsqueeze(1)
                    cols = part.unsqueeze(0)
                    cross_sum[rows, cols] += x_c.sum(dim=0)
                    source_ss[rows, cols] += s_ss.sum(dim=0)
                    if t_eff > 1:
                        informative = (e_c > 0.0) & (s_ss > 0.0) & (y_c > 0.0)
                        f_c = torch.where(informative, x_c / torch.where(informative, e_c * s_ss, 1.0), -math.inf)
                        nu_c = torch.where(informative, 2.0 * x_c * x_c * float(t_eff)
                                           / torch.where(informative, y_c, 1.0), math.inf)
                        cell_f[rows, cols] = torch.maximum(cell_f[rows, cols], f_c.amax(dim=0))
                        cell_nu[rows, cols] = torch.minimum(cell_nu[rows, cols], nu_c.amin(dim=0))
                        if cells == 1:
                            single_v[rows, cols] = torch.where(
                                informative[0], y_c[0] / (e_c[0] * e_c[0] * s_ss[0] * s_ss[0] * float(t_eff)),
                                torch.zeros_like(y_c[0]))
                    del x_c, y_c, s_ss
            del q, coef_g
        del e, r_n, d, rn_ss, e_ss, z, u, s

    cache.clear()
    _release_cache(dev)
    r_mat = correlation_device.to(device=dev, dtype=torch.float64)
    p_act_f = p_act.to(torch.float64).unsqueeze(0)            # (1, genes)
    beta_src = fits["beta"][:, 1:n_src + 1].T                 # (n_src, genes)
    # P is the inverse of the unscaled cross products. Dropping j increases RSS by beta_j^2 / P_jj.
    # Use the accumulated residuals to avoid cancellation in 1 - r^2, including for float32 outputs.
    diag = fits["p_diag"].T
    drop_ss = beta_src.square() / torch.where(diag > 0, diag, 1.0)
    reduced_ss = rss.unsqueeze(0) + drop_ss
    valid = (fits["tested"].T & (diag > 0) & torch.isfinite(reduced_ss)
             & (reduced_ss > _VARIANCE_FLOOR * n_obs) & torch.isfinite(r_mat) & (r_mat != 0))
    # Compare norms at relative tolerance 1e-12, hence the square for sums of squares.
    exact_fit = rss.unsqueeze(0) <= (_VARIANCE_FLOOR ** 2) * reduced_ss
    del reduced_ss
    p = torch.ones((n_src, genes), device=dev, dtype=torch.float64)
    cluster_cols = use_cluster.unsqueeze(0).expand(n_src, genes)
    if any_cluster:
        dof_share = (float(cells) - p_act_f) / float(cells)
        var_cr = u2_sum / torch.clamp(dof_share, min=1e-300)
        independent = rss.unsqueeze(0) * diag / float(n_obs)
        informative = torch.isfinite(var_cr) & (var_cr > _VARIANCE_FLOOR * independent) & (var_cr > 0.0)
        c_eff = (w1 * w1) / torch.where(w2 > 0.0, w2, torch.ones_like(w2))
        nu = torch.clamp((c_eff - 1.0) * dof_share, min=1.0)
        t_stat = beta_src.abs() / torch.sqrt(torch.where(informative, var_cr, torch.ones_like(var_cr)))
        p_cluster = torch.from_numpy(2.0 * stdtr(nu.cpu().numpy(), -t_stat.cpu().numpy())).to(dev)
        p_cluster = torch.where(informative, p_cluster, torch.ones_like(p_cluster))
        p = torch.where(cluster_cols, p_cluster, p)
    if any_fallback:
        both = rss.unsqueeze(0) * source_ss
        f_pool = torch.where(both > 0.0, float(cells) * cross_sum / torch.where(both > 0.0, both, 1.0),
                             torch.zeros_like(both))
        if cells == 1:
            f_value = f_pool
            nu_b = torch.where(single_v > 0.0, 2.0 * f_value * f_value / torch.where(single_v > 0.0, single_v, 1.0),
                               torch.full_like(single_v, math.inf))
        else:
            f_value = torch.maximum(f_pool, cell_f)
            nu_b = cell_nu
        if tau >= 2:
            nu_b = nu_b / float(tau)
        f_eff = torch.clamp(f_value, min=1.0)
        df_r = torch.clamp(float(n_obs) / f_eff - p_act_f, min=1.0)
        df_b = torch.clamp(torch.minimum(df_r, nu_b), min=1.0)
        t_b = torch.sqrt(df_r * drop_ss / torch.where(rss > 0.0, rss, 1.0).unsqueeze(0))
        p_fallback = torch.from_numpy(2.0 * stdtr(df_b.cpu().numpy(), -t_b.cpu().numpy())).to(dev)
        p = torch.where(cluster_cols, p, p_fallback)
    p = torch.where(torch.isfinite(p), torch.clamp(p, min=SMALLEST_P_VALUE, max=1.0), torch.ones_like(p))
    p = torch.where(exact_fit, torch.full_like(p, SMALLEST_P_VALUE), p)
    p = torch.where(valid, p, torch.ones_like(p))
    p[torch.arange(n_src, device=dev), src_idx_t] = 1.0
    if plan_report is not None:
        plan_report.update(plan)
        plan_report["cluster_targets"] = int(use_cluster.sum().item())
        plan_report["bartlett_targets"] = int((~use_cluster).sum().item())
        plan_report["design_groups"] = len(groups)
    return p.contiguous()


# The calling thread gets its current CUDA context and the current device of PyTorch back, as from every entry, and the
# call holds its GPU from the checks of the device to its end (one TENEX call at a time on each GPU, tenex._device_calls).
@keeps_current_device(cuda_available)
@scoped
def multivariate_gaussian_te(
    counts, sources, *, variable_names=None, tau=1, half_life=None, n_components=0, burn_in=0,
    deconvolve=False, deconvolution_scale=DEFAULT_ND_SCALE, pca_sample_indices=None, device=None, batch_cells=None,
    output_dtype="float32", gemm_precision="float64", exact_form=False, p_values=False,
) -> MultivariateTEResult:
    """TNX-mGTE: the conditional Gaussian TE of each source to each target given the other candidate sources, in
    C++/CUDA.

    ``counts`` is a contiguous nonnegative array of shape (cells, time, genes).
    Accepts NumPy, CPU or CUDA PyTorch tensors, and CUDA DLPack producers
    such as CuPy. CUDA inputs are read on their device in place.
    ``sources`` are distinct zero-based gene indices, or names of
    ``variable_names`` (one name for each gene), in the order of the output rows.
    Time is in units of the sample interval. Standardized log1p counts at
    t + tau are predicted by the target's own standardized log1p count at t,
    all candidate sources at t except the target itself, and optional PCs at
    t. A half-life replaces source counts by exponentially accumulated counts
    before log1p and standardization. Filtering and standardization use the
    complete cell segment, then burn_in excludes early predictor times.

    PCs use up to 50,000 rows (all rows when there are fewer, else the rows
    with the smallest SplitMix64 keys of their indices, the same on every
    host and NumPy version), or the supplied flattened row indices. Sampled rows without variance (a zero covariance) give zero
    PC columns, so the fit is that without PCs. The native kernel fits the valid rows without an intercept.
    ``batch_cells`` sets the cells of one launch. By default an upload launch
    of the PCA holds a sixteenth of the cells (or more when that many series
    do not fill the device) and the regression all cells, fewer when the
    device memory available at the start of the call does not hold them (a
    regression launch of the default form holds whole segments of its binary32
    products, at least the cells of one). The normalized series stay on the
    device from the PCA to the regression when they fit.

    ``exact_form=False`` (the default form): the standardization of the
    unfiltered series takes its statistics in float32 (the tiled normalization
    kernel, series of up to about 1,500 time points; the filtered source series
    of ``half_life`` and longer series keep float64), and the PCA covariance (one
    float32 cuBLAS product for each block of 4,096 sampled rows) and the cross
    products of the regression (float32 cuBLAS products over blocks of at most
    512 rows) are added in float64. A fit near collinearity or an exact
    prediction (a column of the design, y_now, a source or a PC, whose pivot
    given all the other columns is at or below 2^-3 of its variance, or a target
    residual at or below 2^-6 of the target variance: the gate of the float32
    products) makes the call run again in the exact form. Such a call is
    computed twice (the default form up to its scores, then the exact form), so
    it takes longer than with ``exact_form=True``. The binary32 products run
    over canonical blocks that follow from the shape of the call alone:
    segments of 16,384 lagged rows of the whole call (sub-blocks of 512 rows
    added in float64 in their order), tiles of all columns or, for wide calls,
    of the columns split evenly (at most 2^25 binary32 values staged for a
    tile), and the PCA covariance over the blocks of 4,096 sampled rows in
    tiles of genes chosen the same way. The free memory, the plan and
    ``batch_cells`` decide only how many whole segments one regression launch
    holds, so the values are the same bits on every run, plan and free memory
    of a GPU model. They agree between GPU models and with the exact form
    within 1e-5 of the largest value.

    ``exact_form=True`` gives the same bits on every GPU model and plan: every
    value comes from kernels of the extension with a fixed order of operations
    or from exact integer arithmetic. The PCA covariance, the PC columns of the
    design and the float64 cross products are exact integer products on int8
    tensor cores (63-bit roundings of the standardized values with scales fixed
    by the shape), the moments sums over chunks of whole cells in their order,
    and the eigensolver and LU are kernels of the extension. So those values
    depend neither on the plan, the free memory nor the GPU model. With
    ``gemm_precision="float32"`` it turns the float32 statistics and PCA
    covariance off (the regression products of that precision are float32 in
    both forms).

    The kernels and the cuBLAS handle are loaded before the free memory is
    read, and the regression, the scores and the deconvolution plan again
    within the free memory they find when they start (the unused memory of
    the PyTorch cache given back when it is needed). The plan counts every
    buffer as the segment that the PyTorch caching allocator takes for it, and
    the setup (the kernel modules, a new cuBLAS handle with the default
    workspace of cuBLAS, the first product) as what it took in the call. The
    call returns once its outputs are complete. When an attempt finds less
    device memory than its plan counted on (another process took it), the call
    starts again within half of the memory above the smallest plan that the
    failed plan counted on, and refuses with the error of the last attempt
    when its smallest plan fails. A call whose outputs,
    single cell (in the default form the cells of one segment of 16,384
    lagged rows with the binary32 staging of one tile), cross products of the
    regression (the products of every
    design column with every design and target column, and on the float64
    path their exact integer sums of 24 bytes each), PCA covariance of all
    genes with its eigensolver, single target or deconvolution does not fit in
    the device memory raises a ValueError before any work. The int8 products
    of the float64 path take segments of rows and tiles of columns, fewer
    rows and narrower tiles when the device memory is short; their integer
    sums are exact, so the plan changes no value on that form. ``memory_plan`` of the result
    records the cells of one PCA launch and of one regression launch, the
    device bytes of the smallest plan, the device bytes that the call counted
    on, whether the series stayed on the device, the number of launches in
    flight, the rows of a segment and the columns of a tile of the int8
    products (in the default form those of the canonical binary32 products; 0
    on the float32 path), the restarts, the peak device memory of
    the stages as planned, the targets of a batch of the scores, and whether the
    regression products were the float32 products of the default form
    (``float32_products`` 1) or not (0: the exact form, also when the gate
    tripped, and the float32 products of ``gemm_precision="float32"``).

    Returns a ``MultivariateTEResult`` (estimator "TNX-mGTE") with the Gaussian
    TE in bits (``matrix``) and the signed partial correlation
    (``partial_correlation``). If requested, ``deconvolved_matrix`` holds directed
    network deconvolution scores from the absolute partial correlations with
    spectral scale ``deconvolution_scale`` (default 0.99). The TE and partial
    correlation use ``output_dtype`` (float32 or float64: a name, or a NumPy,
    PyTorch or CuPy dtype). With ``gemm_precision="float32"``, the packed
    design and target values and the regression cross products of each cell
    use float32. The products of the cells are combined in float64, and PCA and the
    regression solves also use float64. Poorly conditioned FP32 fits raise an error.
    ND is float32. All matrices stay on the selected GPU (the ``*_device``
    tensors); the NumPy attributes are copies made on first access. The result
    exposes the TE matrix through DLPack.

    With ``p_values=True``, TENEX fits the retained predictors in float64
    without an intercept. For C cells and p predictors, the test uses
    cluster-robust variance scaled by C / (C - p) when C >= max(20, p + 2).
    Otherwise it applies a Bartlett adjustment within cells. SciPy computes
    two-sided t probabilities on the CPU and TENEX returns the float64
    p-values on the selected GPU. Cells are assumed independent. Inference
    can be unreliable for a single slow trajectory or when one cell accounts
    for most of the variation of a source.

    Self-pairs and unidentifiable effects get p = 1. An exact fit gets
    p = 2^-149 when the reduced model has nondegenerate residuals and the
    full residual norm is at most 1e-12 times the reduced norm. Without
    an exact fit, negligible cluster variation gives p = 1.

    The shape and ``batch_cells`` fix the reduction order. Free memory
    determines how many blocks stay resident between passes. If a single
    block or the PCA workspace cannot fit, the test raises ValueError.
    """
    if isinstance(counts, np.ndarray):
        if not counts.flags.c_contiguous or not counts.dtype.isnative:
            raise ValueError("counts must be C-contiguous and native-endian")
        if counts.dtype.kind not in "iuf" or counts.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError("counts must contain integer, float32 or float64 values")
        counts = torch.from_numpy(counts if counts.flags.writeable else counts.copy())
    elif not isinstance(counts, torch.Tensor):
        counts = _cuda_tensor(counts)
    if counts is None or not counts.is_contiguous() or counts.ndim != 3:
        raise ValueError("counts must be a contiguous NumPy, PyTorch or CUDA DLPack array of shape (cells, time, genes)")
    if counts.dtype not in (torch.uint8, torch.uint16, torch.uint32, torch.int8, torch.int16,
                            torch.int32, torch.int64, torch.float32, torch.float64):
        raise TypeError("counts must have a supported integer, float32 or float64 dtype")
    cells, steps, genes = counts.shape
    indices, names = _resolve_sources(sources, variable_names, genes)
    for name, value in (("tau", tau), ("burn_in", burn_in), ("n_components", n_components),
                        ("batch_cells", batch_cells if batch_cells is not None else 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0 or value > 2**31 - 1:
            raise ValueError(f"{name} must be a nonnegative 32-bit integer")
    if cells == 0 or tau < 1 or tau + burn_in >= steps:
        raise ValueError("tau and burn_in must leave at least one valid lagged row in each cell")
    if not isinstance(deconvolve, (bool, np.bool_)):
        raise TypeError("deconvolve must be a bool")
    if not isinstance(exact_form, (bool, np.bool_)):
        raise TypeError("exact_form must be a bool")
    if not isinstance(p_values, (bool, np.bool_)):
        raise TypeError("p_values must be a bool")
    deconvolve, exact_form, p_values = bool(deconvolve), bool(exact_form), bool(p_values)
    deconvolution_scale = _deconvolution_scale(deconvolution_scale)
    if half_life is not None and (isinstance(half_life, bool) or not isinstance(half_life, Real)
                                  or not math.isfinite(half_life) or half_life <= 0):
        raise ValueError("half_life must be positive and finite")
    if batch_cells == 0:
        raise ValueError("batch_cells must be positive")
    output_dtype = resolve_dtype(output_dtype, name="output_dtype", allowed=("float32", "float64"))
    gemm_precision = resolve_dtype(gemm_precision, name="gemm_precision", allowed=("float32", "float64"))
    total_rows = cells * steps
    rows = torch.empty(0, dtype=torch.int64)
    if n_components:
        if n_components > genes:
            raise ValueError("n_components cannot exceed the number of genes")
        if pca_sample_indices is None:
            # Only indices are formed here. Centering, the fit and projection are
            # all in CUDA.
            rows = _default_pca_rows(total_rows)
        else:
            sample = np.asarray(pca_sample_indices)
            if sample.ndim != 1 or sample.dtype.kind not in "iu" or np.any(sample < 0) or np.any(sample >= total_rows):
                raise ValueError("pca_sample_indices must be a sequence of valid integers")
            rows = torch.from_numpy(np.sort(sample).astype(np.int64))
    elif pca_sample_indices is not None:
        raise ValueError("pca_sample_indices requires n_components > 0")
    if device is None:
        device = counts.device if counts.is_cuda else torch.device("cuda")
    elif isinstance(device, Integral) and not isinstance(device, bool):
        device = torch.device("cuda", int(device))
    else:
        device = torch.device(device)
    if device.type != "cuda" or counts.device.type not in ("cpu", "cuda"):
        raise ValueError("multivariate_gaussian_te requires a CUDA device and CPU or CUDA counts")
    if not torch.cuda.is_available():
        raise RuntimeError("multivariate_gaussian_te requires an available CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    if counts.is_cuda and counts.device.index != index:
        raise ValueError("CUDA counts must be on the requested CUDA device")
    hold_for_call([index])
    module = selected_aot("gaussian_te_cuda", ("multivariate",))
    if module is None:
        raise RuntimeError("multivariate Gaussian TE requires the compiled CUDA extension. Install a rebuilt TENEX wheel.")
    source_indices = tuple(indices.tolist())
    matrix, correlation, corrected, plan = module.multivariate(
        counts, source_indices, int(tau), int(burn_in), 0.0 if half_life is None else float(half_life),
        int(n_components), rows, deconvolve, output_dtype == "float64", gemm_precision == "float32",
        index, 0 if batch_cells is None else int(batch_cells), deconvolution_scale, exact_form,
    )
    memory_plan = dict(zip(("pca_cells_per_launch", "cells_per_launch", "smallest_bytes", "device_bytes",
                            "resident_series", "groups_in_flight", "rows_per_segment", "columns_per_tile",
                            "restarts", "planned_bytes", "targets_per_batch", "float32_products"), plan))
    pvals_dev = None
    if p_values:
        pvals_dev = _multivariate_gaussian_p_values(
            counts,
            source_indices,
            correlation,
            tau=int(tau),
            burn_in=int(burn_in),
            half_life=half_life,
            n_components=int(n_components),
            pca_rows=rows,
            batch_cells=batch_cells,
            dev=matrix.device,
        )
    return MultivariateTEResult(estimator="TNX-mGTE", matrix=matrix, partial_correlation=correlation,
                                p_values=pvals_dev, deconvolved_matrix=corrected, source_indices=source_indices,
                                variable_names=names, memory_plan=memory_plan)
