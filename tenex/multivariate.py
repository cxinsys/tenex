"""Native conditional Gaussian transfer entropy (TNX-mGTE) for segmented count series, and the result class
shared with the conditional histogram TE (TNX-mHTE, tenex.multivariate_histogram)."""

from numbers import Integral, Real
from pathlib import Path
import math

import numpy as np
import torch

from tenex._current_device import keeps_current_device
from tenex._device import apple_group
from tenex._device_calls import scoped
from tenex._dtype import host_array
from tenex._dtype import host_indices
from tenex._dtype import output_precision
from tenex._dtype import resolve_dtype
from tenex._multivariate_devices import gather_columns, parallel_targets, resolve_counts, uses_cuda
from tenex._row_sample import sample_rows
from tenex.kernels._loader import selected_aot
from tenex.inference.nd import DEFAULT_ND_SCALE
from tenex.inference.nd import _validate_nd_scale
from tenex.native import _cuda_tensor


_OUTPUTS = ("matrix", "partial_correlation", "p_values", "deconvolved_matrix", "clr_matrix")

# the count dtypes (torch.uint16 and torch.uint32 exist from PyTorch 2.3)
_COUNT_DTYPES = tuple(dtype for dtype in (getattr(torch, name, None) for name in (
    "uint8", "uint16", "uint32", "int8", "int16", "int32", "int64", "float32", "float64")) if dtype is not None)
# The cell-cluster test from max(20, p_g + 2) cells (kMinClusterCells of gaussian_te_multivariate_p_values.h).
_MIN_CLUSTER_CELLS = 20


class MultivariateTEResult:
    """Result of ``multivariate_gaussian_te`` (TNX-mGTE) and ``multivariate_histogram_te`` (TNX-mHTE): matrices with
    one row for each source (in the order of ``sources``) and one column for each gene.

    Attributes
    ----------
    matrix : numpy.ndarray
        The TE in bits, (sources, genes). A CUDA call leaves its outputs on the device; the NumPy copy is made on
        first access and kept (for a call on the CPU it is a view of the tensor of the call).
    matrix_device : torch.Tensor
        The TE tensor on CPU or the first selected CUDA device.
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


def _p_value_room(dev):
    """The bytes that the plan of the p-values may take on ``dev``: on a CUDA device the free memory and the cached
    segments of PyTorch that hold no tensor, on the CPU the available host memory. The hook
    ``multivariate_p_value_bytes`` (tenex._hooks, tests) gives a smaller amount instead."""
    from tenex import _hooks
    from tenex.gaussian_te_degenerate import memory_available

    available = int(memory_available(dev))
    emulated = _hooks.get("multivariate_p_value_bytes")
    return available if emulated is None else min(available, int(emulated))


def _p_value_module(dev):
    """The native module of the p-values on ``dev`` (histogram_te_cpu on the CPU, gaussian_te_cuda on a GPU)."""
    if dev.type == "cpu":
        from tenex.kernels._loader import load_compiled

        return load_compiled("histogram_te_cpu", ("multivariate_gaussian_p_values",))
    module = selected_aot("gaussian_te_cuda", ("multivariate_p_values", "multivariate_p_values_load"))
    if module is None:
        raise RuntimeError("the TNX-mGTE p-values require the compiled CUDA extension. Install a rebuilt TENEX wheel.")
    return module


def _p_value_plan(*, cells, steps, genes, n_src, n_components, n_sub, tau, burn_in, count_bytes, counts_on_device,
                  batch_cells, dev, held=0, local=0, tests_enabled=True):
    """The plan of the native p-values (gaussian_te_multivariate_p_values.h) on ``dev``: the cells of a launch, the
    targets (genes) of a block of the tests within a launch, the targets of a block of the fits and of the fallback
    fits, and whether one launch of all cells keeps its series and design from the PCA to the tests (``resident``).
    Every sum of the p-values runs over the cells in their order, each cell over its rows in their order, so the plan
    changes no bit: it only bounds the memory. Each stage of the driver (the PCA, pass 1, the factorization of Z'Z, the
    fits, the fallback fits, pass 2, the p-values) is counted with the arrays that exist during it, beside those that
    the call holds (``held`` bytes, the outputs of the scores; ``local`` bytes of thread stacks of the kernels); on a
    CUDA device a buffer counts as the segment that the PyTorch caching allocator takes for it
    (tenex._memory_plan.reserved_bytes). On the CPU the host arrays of the fallback fits and of their design groups
    (at most one kept pattern for each target) are in the same plan; on a CUDA device they are checked against the host
    memory. Raises a ValueError (a memory refusal) before any work when a least unit does not fit: one cell and one
    gene in a launch, the PCA covariance of all genes with its eigensolver, the fit of one target, one fallback target
    (on a CUDA device also when the host memory does not hold the arrays of the fallback fits and of their groups).
    Returns a dict with ``launch_cells``, ``gene_block``, ``target_block``, ``own_block``, ``resident``,
    ``planned_bytes`` (the peak of the largest stage, with fallback blocks of ``own_block`` targets),
    ``planned_with`` (the peak for the fallback block that a call used: the fits know how many targets need the
    fallback), ``least_bytes`` and ``available_bytes``."""
    from tenex._memory_plan import refusal
    from tenex._memory_plan import reserved_bytes

    g, s, k, pcs = int(genes), int(steps), int(n_src), int(n_components)
    m = k + pcs
    p = m + 1
    t = s - int(tau) - int(burn_in)
    kg = k * g
    bartlett = cells < max(_MIN_CLUSTER_CELLS, p + 2)
    length = max(1, 1 << max(0, 2 * t - 1 - 1).bit_length()) if bartlett else 1

    def need(*sizes):
        """The bytes of buffers of ``sizes`` bytes allocated in this order and held at once."""
        sizes = tuple(int(v) for v in sizes if int(v) > 0)
        return int(reserved_bytes(*sizes)) if dev.type == "cuda" else int(sum(sizes))

    d = 8
    # the device copy of host counts, in their own type (the series read the counts in that type: no float64 copy)
    raw = 0 if counts_on_device else int(count_bytes)

    def part(b, per_cell):
        """The values of the buffer of the part sums of a chunk of the b cells of a launch: part_cells of
        gaussian_te_multivariate_p_values.h takes min(b, ceil(2^22 / per_cell)) cells, at most min(b per_cell,
        2^22 + per_cell - 1) values, a bound that grows with per_cell."""
        return min(b * per_cell, (1 << 22) + per_cell - 1)

    # the arrays by the stage from which they exist: the sources and their genes, the PCA mean and axes; the cross
    # products and moments (pass 1 on); the inverse of Z'Z and its kept columns (its factorization on); the fits; the
    # accumulators of the tests, the targets of the tests (one upload) and the twiddles (pass 2 on); the float64
    # correlation and the p-values (the last stage)
    base = need(d * max(k, 1), d * g, d * g, d * g * max(pcs, 1))
    cross = need(d * m * m, d * m * g, d * m * g, d * 3 * g)
    inverse = need(4 * m, d * m * m)
    fits = need(d * p * g, d * m * g, d * kg, d * kg, kg, 4 * g, 4 * g)
    tests = need(d * g, *([d * kg] * 8), d * g + 64, d * length)
    last = need(d * kg, d * kg)
    if not tests_enabled:
        tests, last = need(d * g), 0
    # the host arrays of the fallback fits and of the design groups (the kept columns of each fallback target, its
    # pattern, the map of the patterns with a copy of each and its nodes, the lists of targets) and the sampled rows of
    # the PCA
    host_arrays = g * (p + 2 * m + 64) + 8 * 8 * g + 8 * int(n_sub)

    def series(b):
        """The series of b cells as they are made: the device copy of host counts, the series u and the source
        series s (the copy goes back to the device before the design)."""
        return need(raw * b * s * g, d * b * s * g, d * b * s * max(k, 1))

    def launch_arrays(b):
        """The series and the design of b cells (also those of a resident launch)."""
        return need(d * b * s * g, d * b * s * max(k, 1), d * b * t * m)

    pca = 0
    if pcs and n_sub:
        # the sums, the covariance of all genes, the eigensolver (its values, vectors and work)
        pca = need(d * g, d * g * g, d * pcs, d * pcs * g, d * 7 * g, d * 300, d * pcs * g, d * pcs * 5 * g)

    def uploads(b):
        """The sampled rows of the PCA of b cells: the first row of each cell and the steps."""
        return need(8 * (b + 1), 8 * int(n_sub))

    def pca_stage(b, resident):
        return base + pca + series(int(cells) if resident else b) + uploads(int(cells) if resident else b)

    def pass1_stage(b, resident):
        partial = need(d * part(b, m * (m + 2 * g)), d * part(b, 3 * g))
        if resident:
            return base + cross + max(series(int(cells)), launch_arrays(int(cells)) + partial)
        return base + cross + max(series(b), launch_arrays(b) + partial)

    def factor_stage(resident):
        return (base + cross + (launch_arrays(int(cells)) if resident else 0)
                + need(d * m * m, d * m, d * m * m, d * m * m))

    def fit_stage(tb, resident):
        return (base + cross + inverse + fits + (launch_arrays(int(cells)) if resident else 0)
                + need(d * 4 * max(m, 1) * tb))

    def own_stage(ob, resident):
        return (base + cross + inverse + fits + (launch_arrays(int(cells)) if resident else 0)
                + need(8 * ob, d * ob * p * p, d * ob * p, 4 * ob * p, ob * p, d * ob * p * p, d * ob * p * p))

    def pass2_stage(b, gb, resident):
        r = b * t
        if not tests_enabled:
            block = need(d * r * gb, d * r * gb, d * b * gb)
            return base + cross + inverse + fits + tests + max(series(b), launch_arrays(b) + block)
        spectra = (d * b * length * k, d * b * length * k) if bartlett else ()
        q = need(d * r * k, *spectra)
        group = need(m, d * m * m, d * m, 4 * m, d * m * m, d * m * m, d * r * k, *spectra)
        block = need(d * r * gb, d * r * gb, d * b * gb,
                     *((d * b * length * 2 * gb, d * b * length * 2 * gb) if bartlett else ()),
                     d * part(b, 3 * k * gb))
        held4 = base + cross + inverse + fits + tests
        if resident:
            return held4 + launch_arrays(int(cells)) + q + group + block
        return held4 + max(series(b), launch_arrays(b) + q + group + block)

    def last_stage():
        return base + cross + inverse + fits + tests + last

    def peak(b, gb, tb, ob, resident):
        return max(pca_stage(b, resident), pass1_stage(b, resident), factor_stage(resident), fit_stage(tb, resident),
                   own_stage(ob, resident), pass2_stage(b, gb, resident), last_stage())

    held_bytes = int(held) + int(local) + (host_arrays if dev.type == "cpu" else 0)
    if tests_enabled:
        available = _p_value_room(dev)
    else:
        from tenex.gaussian_te_degenerate import memory_available
        available = int(memory_available(dev))
    room = available - held_bytes
    least = peak(1, 1, 1, 1, False)
    where = dev if dev.type == "cuda" else str(dev)
    memory = "host" if dev.type == "cpu" else "device"
    if room < least:
        kind = "p-values" if tests_enabled else "scores"
        raise refusal(f"the TNX-mGTE {kind} (one cell of {s} time points and {g} genes in a launch"
                      + (" with the tests of one gene" if tests_enabled else "") + (f", the PCA covariance of {g} genes with its eigensolver" if pca else "")
                      + f", the fit of one target of {p} columns, one fallback target)", least + held_bytes, available,
                      device=where, memory=memory)
    if dev.type == "cuda":
        from tenex.inference.surrogate_testing import _available_host_bytes

        host = _available_host_bytes()
        if host is not None and int(host) < host_arrays:
            raise refusal("the TNX-mGTE p-values (the host arrays of the fallback fits and of their design groups)",
                          host_arrays, int(host), device="cpu", memory="host")

    def most(low, high, fits_in):
        while low < high:
            mid = (low + high + 1) // 2
            if fits_in(mid):
                low = mid
            else:
                high = mid - 1
        return low

    top = int(cells) if batch_cells is None else max(1, min(int(cells), int(batch_cells)))
    # all genes in a block when one cell takes them, then the most cells; else one cell and the most genes
    if max(pca_stage(1, False), pass1_stage(1, False), pass2_stage(1, g, False)) <= room:
        gene_block = g
        launch = most(1, top, lambda b: max(pca_stage(b, False), pass1_stage(b, False),
                                            pass2_stage(b, g, False)) <= room)
    else:
        launch = 1
        gene_block = most(1, g, lambda gb: pass2_stage(1, gb, False) <= room)
    resident = (launch == int(cells) and gene_block == g
                and max(pca_stage(launch, True), pass1_stage(launch, True), factor_stage(True), fit_stage(1, True),
                        own_stage(1, True), pass2_stage(launch, g, True)) <= room)
    target_block = most(1, g, lambda tb: fit_stage(tb, resident) <= room)
    own_block = most(1, g, lambda ob: own_stage(ob, resident) <= room)
    others = held_bytes + max(pca_stage(launch, resident), pass1_stage(launch, resident), factor_stage(resident),
                              fit_stage(target_block, resident), pass2_stage(launch, gene_block, resident),
                              last_stage())

    def planned_with(own_used):
        """The planned peak when the fallback fits take blocks of ``own_used`` targets (0: none)."""
        return int(max(others, held_bytes + own_stage(own_used, resident) if own_used > 0 else 0))

    return dict(launch_cells=int(launch), gene_block=int(gene_block), target_block=int(target_block),
                own_block=int(own_block), resident=bool(resident), planned_bytes=planned_with(own_block),
                least_bytes=int(least + held_bytes), available_bytes=int(available), planned_with=planned_with)


def _p_value_shape(counts, n_src, *, tau, burn_in, n_components, pca_rows, batch_cells, dev, held=0, local=0, tests_enabled=True):
    """_p_value_plan for the counts of a call."""
    cells, steps, genes = (int(v) for v in counts.shape)
    return _p_value_plan(cells=cells, steps=steps, genes=genes, n_src=n_src, n_components=n_components,
                         n_sub=int(pca_rows.numel()) if n_components else 0, tau=tau, burn_in=burn_in,
                         count_bytes=int(counts.element_size()), counts_on_device=counts.device.type == dev.type,
                         batch_cells=batch_cells, dev=dev, held=held, local=local, tests_enabled=tests_enabled)


def _p_value_precheck(counts, n_src, *, tau, burn_in, n_components, pca_rows, batch_cells, dev, held, scores_setup):
    """The plan of the p-values of a call before its scores (tenex._memory_plan refusal when a least unit does not fit
    beside the outputs of the scores, ``held`` bytes). The setup that the scores take and keep (their kernels and a
    cuBLAS handle with its workspace in the pool of the device, multivariate_p_values_setup, with the keyword
    arguments ``scores_setup``) and the kernels of the p-values are made first, so the free memory that the plan reads
    is that of the later stage. A handle that this setup made is destroyed again when the plan refuses, so that the
    call leaves the device memory as it found it. Returns (the plan, whether the setup made a handle)."""
    module = _p_value_module(dev)
    made, scores_local = (int(v) for v in module.multivariate_p_values_setup(
        scores_setup["counts"], bool(scores_setup["output_float64"]), bool(scores_setup["gemm_float32"]),
        int(scores_setup["n_pc"]), bool(scores_setup["exact_form"]), int(dev.index)))
    made = bool(made)
    try:
        # the local memory of the kernels of the scores and of the p-values: CUDA reserves the larger stack once
        local = max(int(module.multivariate_p_values_load(dev.index)[1]), scores_local)
        plan = _p_value_shape(counts, n_src, tau=tau, burn_in=burn_in, n_components=n_components, pca_rows=pca_rows,
                              batch_cells=batch_cells, dev=dev, held=held, local=local)
    except BaseException:
        if made:
            module.multivariate_p_values_drop_handle(dev.index)
        raise
    return plan, made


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
    held=0,
) -> torch.Tensor:
    """Two-sided p-values of the TNX-mGTE partial correlations (float64 tensor of shape ``(n_sources, genes)`` on
    ``dev``), from the same model as the scores, in native code (gaussian_te_multivariate_p_values.h; the CPU module
    and the CUDA module run the same element functions in the same order and give the same bits): for target g the
    least-squares fit without an intercept of its standardized log1p value at t + tau on [y_now, the sources except
    g, the PCs] at t over the valid rows of all cells, with the columns that the drop rule of the scores keeps.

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
    min(df_r, nu) for t^2 = df_r (RSS_reduced - RSS_full) / RSS_full from the float64 fit. The t tail is that of
    TNX-GTE (the continued fraction of the incomplete beta of gaussian_te_bartlett.h).

    Pairs that are not tested (the source is the target, a dropped or not identifiable column, a target without
    variation, r = 0) get 1; a pair whose sandwich variance is at or below 1e-12 of its independent-row variance
    (rss P_jj / N), so that the cells carry no information on its spread (for example identical cells), gets 1. A
    numerically exact full fit with a nondegenerate reduced fit gets the smallest p-value. We compare the two
    residual norms in float64 because a noisy partial correlation can round to one. Every p-value lies in
    [SMALLEST_P_VALUE, 1] (tenex.gaussian_te, 2^-149, as TNX-GTE).

    Every sum over the rows runs over the cells in their order, the rows of each cell in their order, and every sum
    over the cells adds the cells in their order. The plan (``_p_value_plan``) only sets the cells of a launch and the
    targets of a block, so the p-values are the same bits on every plan, free memory, number of threads, GPU model and
    on the CPU. ``plan_report`` (a dict) receives the plan, the targets of each test and the tested pairs."""
    cells, steps, genes = (int(v) for v in counts.shape)
    n_src = len(source_indices)
    module = _p_value_module(dev)
    local = 0
    if dev.type == "cuda":
        local = int(module.multivariate_p_values_load(dev.index if dev.index is not None
                                                      else torch.cuda.current_device())[1])
    plan = _p_value_shape(counts, n_src, tau=tau, burn_in=burn_in, n_components=n_components, pca_rows=pca_rows,
                          batch_cells=batch_cells, dev=dev, held=held, local=local)
    rows = pca_rows.to(torch.int64).cpu() if n_components > 0 else torch.empty(0, dtype=torch.int64)
    arguments = (counts, list(source_indices), correlation_device, int(tau), int(burn_in),
                 0.0 if half_life is None else float(half_life), int(n_components), rows, plan["launch_cells"],
                 plan["target_block"], plan["own_block"], plan["resident"], plan["gene_block"])
    if dev.type == "cuda":
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        p, tested, report = module.multivariate_p_values(*arguments, int(index))
    else:
        p, tested, report = module.multivariate_gaussian_p_values(*arguments)
    report = dict(zip(("cells_per_launch", "launches", "cluster_targets", "bartlett_targets", "own_targets",
                       "design_groups", "own_block_used", "genes_per_block"), (int(v) for v in report)))
    if plan_report is not None:
        plan_report.update({key: value for key, value in plan.items() if key != "planned_with"})
        # the planned peak with the fallback block that the call used (it knew its fallback targets after the fits)
        plan_report["planned_bytes"] = plan["planned_with"](report["own_block_used"])
        plan_report.update(report)
        plan_report["tested"] = tested
    return p


# The calling thread gets its current CUDA context and the current device of PyTorch back, as from every entry, and the
# call holds its GPU from the checks of the device to its end (one TENEX call at a time on each GPU, tenex._device_calls).
@keeps_current_device(uses_cuda, host_pool=False)
@scoped
def multivariate_gaussian_te(
    counts, sources, *, variable_names=None, tau=1, half_life=None, n_components=0, burn_in=0,
    deconvolve=False, deconvolution_scale=DEFAULT_ND_SCALE, pca_sample_indices=None, device=None, batch_cells=None,
    output_dtype="float32", gemm_precision="float64", exact_form=False, p_values=False,
) -> MultivariateTEResult:
    """TNX-mGTE: the conditional Gaussian TE of each source to each target given the other candidate sources, in
    native code. The CPU uses the fixed-order regression shared with the
    analytic tests. Analytic p-values always retain float64 precision.
    Multiple CUDA GPUs divide the targets and gather on the first GPU.
    The kernel and memory plan details below describe the CUDA path.

    ``counts`` is a contiguous nonnegative array of shape (cells, time, genes).
    Accepts NumPy arrays, CPU or CUDA PyTorch tensors and CUDA DLPack
    producers such as CuPy. A single CUDA GPU reads its inputs in place.
    Multiple GPUs replicate the input on the other selected devices.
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

    Apple device groups use float64 regression products for both settings of exact_form.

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
    workspace of cuBLAS, the first product) as the most that these parts
    take (not as a change of the free memory, which other processes move). The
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
    without an intercept, in the CUDA extension. For C cells and p
    predictors, the test uses cluster-robust variance scaled by C / (C - p)
    when C >= max(20, p + 2). Otherwise it applies a Bartlett adjustment
    within cells. The two-sided t probabilities are those of the analytic
    p-values of TNX-GTE. TENEX returns the float64 p-values on the selected
    GPU. Cells are assumed independent. Inference can be unreliable for a
    single slow trajectory or when one cell accounts for most of the
    variation of a source.

    Self-pairs and unidentifiable effects get p = 1. An exact fit gets
    p = 2^-149 when the reduced model has nondegenerate residuals and the
    full residual norm is at most 1e-12 times the reduced norm. Without
    an exact fit, negligible cluster variation gives p = 1.

    Every sum of the p-values runs over the cells in their order, and over
    the rows of each cell in their order. So neither ``batch_cells``, the
    free memory nor the GPU model changes a bit of the p-values, and the CPU
    code of the same functions gives the same bits. ``batch_cells`` and the
    free memory bound only the cells of one launch of the p-values
    (``memory_plan["p_value_cells_per_launch"]``) and the targets whose
    residuals and test sums a launch holds at once
    (``memory_plan["p_value_genes_per_block"]``). ``memory_plan`` also
    records ``p_value_planned_bytes``: the planned peak device bytes of the
    p-values, those of their largest stage (with the fallback fits as the
    call ran them), an upper bound of what the stage takes. The call plans
    the memory of the p-values before its scores, after it has loaded the
    kernels of the scores and taken their cuBLAS handle, which the scores
    keep. When one cell with one target, the PCA covariance of all genes with
    its eigensolver, the fit of one target or one fallback target does not
    fit beside the outputs of the scores, or the host memory does not hold
    the arrays of the fallback fits and of their groups, it raises ValueError
    before any work.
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
    if counts.dtype not in _COUNT_DTYPES:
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
            # Centering, the fit and projection run in native code.
            rows = _default_pca_rows(total_rows)
        else:
            sample = np.asarray(pca_sample_indices)
            if sample.ndim != 1 or sample.dtype.kind not in "iu" or np.any(sample < 0) or np.any(sample >= total_rows):
                raise ValueError("pca_sample_indices must be a sequence of valid integers")
            rows = torch.from_numpy(np.sort(sample).astype(np.int64))
    elif pca_sample_indices is not None:
        raise ValueError("pca_sample_indices requires n_components > 0")
    group = apple_group(device)
    resolved = resolve_counts(counts, "cpu" if group else device, "MultivariateGaussianTE")
    if group and gemm_precision != "float64":
        raise ValueError('Apple device groups require gemm_precision="float64"')
    source_indices = tuple(indices.tolist())
    if not resolved.is_cuda:
        return _host_gaussian(counts, source_indices, names, int(tau), int(burn_in), half_life,
                              int(n_components), rows, batch_cells, output_dtype, gemm_precision, p_values,
                              deconvolve, deconvolution_scale, group)
    index = resolved.index
    module = selected_aot("gaussian_te_cuda", ("multivariate",))
    if module is None:
        raise RuntimeError("multivariate Gaussian TE requires the compiled CUDA extension. Install a rebuilt TENEX wheel.")
    p_value_dev = torch.device("cuda", index)
    made_handle = False
    if p_values:
        if counts.is_cuda and counts.device.index != index:
            counts = counts.to(p_value_dev)
        # The plan of the p-values before any work (from the shape; the outputs of the scores and the setup that the
        # scores keep counted as held): a call whose p-values cannot run refuses before the scores.
        # the outputs of the scores as the caching allocator holds them (each its block, in the segments that it takes
        # for them in this order: the TE, the partial correlation and the deconvolution scores)
        from tenex._memory_plan import reserved_bytes

        out_bytes = 8 if output_dtype == "float64" else 4
        output_sizes = [len(source_indices) * genes * out_bytes] * 2
        if deconvolve:
            output_sizes.append(len(source_indices) * genes * 4)
        scores_bytes = int(reserved_bytes(*output_sizes))
        _, made_handle = _p_value_precheck(
            counts, len(source_indices), tau=int(tau), burn_in=int(burn_in), n_components=int(n_components),
            pca_rows=rows, batch_cells=batch_cells, dev=p_value_dev, held=scores_bytes,
            scores_setup=dict(counts=counts, output_float64=output_dtype == "float64",
                              gemm_float32=gemm_precision == "float32", n_pc=int(n_components),
                              exact_form=exact_form))
    def compute(local, gpu, first, end, exact=exact_form):
        return module.multivariate(
            local, source_indices, int(tau), int(burn_in), 0.0 if half_life is None else float(half_life),
            int(n_components), rows, deconvolve and not resolved.is_multi, output_dtype == "float64",
            gemm_precision == "float32", gpu, 0 if batch_cells is None else int(batch_cells),
            deconvolution_scale, exact, first, end,
        )

    try:
        if resolved.is_multi:
            ranges, parts = parallel_targets(counts, resolved.indices, compute)
            # The default precision gate is global. If any target triggered
            # exact products, redo all remaining binary32 shards in exact form.
            if len({part[3][11] for part in parts}) > 1:
                del parts
                ranges, parts = parallel_targets(counts, resolved.indices,
                                                lambda *args: compute(*args, exact=True))
            matrix = gather_columns(parts, ranges, 0)
            correlation = gather_columns(parts, ranges, 1)
            plan = parts[0][3]
            del parts
            corrected = module.multivariate_nd(correlation, source_indices, deconvolution_scale) if deconvolve else None
        else:
            matrix, correlation, corrected, plan = compute(counts, index, 0, genes)
    except BaseException:
        # (the scores refused or failed: the handle that the setup of the p-values made goes, as the scores destroy a
        # handle of their own when they refuse)
        if made_handle:
            module.multivariate_p_values_drop_handle(index)
        raise
    memory_plan = dict(zip(("pca_cells_per_launch", "cells_per_launch", "smallest_bytes", "device_bytes",
                            "resident_series", "groups_in_flight", "rows_per_segment", "columns_per_tile",
                            "restarts", "planned_bytes", "targets_per_batch", "float32_products"), plan))
    if resolved.is_multi:
        memory_plan["target_ranges"] = tuple(ranges)
    pvals_dev = None
    if p_values:
        p_value_report = {}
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
            plan_report=p_value_report,
        )
        memory_plan["p_value_cells_per_launch"] = int(p_value_report["launch_cells"])
        memory_plan["p_value_genes_per_block"] = int(p_value_report["genes_per_block"])
        memory_plan["p_value_planned_bytes"] = int(p_value_report["planned_bytes"])
    return MultivariateTEResult(estimator="TNX-mGTE", matrix=matrix, partial_correlation=correlation,
                                p_values=pvals_dev, deconvolved_matrix=corrected, source_indices=source_indices,
                                variable_names=names, memory_plan=memory_plan)

def _host_gaussian(counts, sources, names, tau, burn, half_life, pcs, rows, batch_cells, output_dtype,
                   precision, tests, nd, scale, group):
    from tenex.kernels._loader import load_compiled
    from tenex.multivariate_histogram import _check_host_counts, _decay

    cells, steps, genes = counts.shape
    if cells * (steps - burn - tau) <= len(sources) + pcs + 1:
        raise ValueError("too few lagged rows for the requested predictors")
    if pcs and (rows.numel() <= pcs or bool((rows[1:] == rows[:-1]).any())):
        raise ValueError("PCA sample rows must be distinct, with more rows than components")
    if half_life is not None and not 0 < _decay(float(half_life)) < 1:
        raise ValueError("the decay of the half-life must lie strictly between zero and one")
    _check_host_counts(counts, sources, half_life)
    module = load_compiled("histogram_te_cpu", ("multivariate_gaussian",))
    mixed = precision == "float32"
    dev = torch.device("cpu")
    held = len(sources) * genes * ((16 if output_dtype == "float64" else 8) + 4 * nd)
    plan = _p_value_shape(counts, len(sources), tau=tau, burn_in=burn, n_components=pcs, pca_rows=rows,
                          batch_cells=batch_cells, dev=dev, held=held, tests_enabled=tests)
    matrix, corr, corrected, p = module.multivariate_gaussian(
        counts, sources, tau, burn, 0.0 if half_life is None else float(half_life), pcs, rows,
        plan["launch_cells"], plan["target_block"], plan["own_block"], plan["resident"], plan["gene_block"],
        output_dtype == "float64", mixed, tests and not mixed, nd, scale,
        str(Path(__file__).resolve().parent) if group else "", group)
    test_plan = plan
    if mixed and tests:
        test_plan = {}
        # The analytic test always uses a float64 fit, including for mixed scores.
        p = _multivariate_gaussian_p_values(counts, sources, corr, tau=tau, burn_in=burn, half_life=half_life,
                                            n_components=pcs, pca_rows=rows, batch_cells=batch_cells, dev=dev,
                                            plan_report=test_plan)
    info = dict(cells_per_launch=plan["launch_cells"], targets_per_batch=plan["target_block"],
                planned_bytes=plan["planned_bytes"], resident_series=int(plan["resident"]),
                float32_products=int(mixed))
    if tests:
        info.update(p_value_cells_per_launch=test_plan["launch_cells"], p_value_genes_per_block=test_plan["gene_block"],
                    p_value_planned_bytes=test_plan["planned_bytes"])
    return MultivariateTEResult(estimator="TNX-mGTE", matrix=matrix,
                                partial_correlation=corr, p_values=p, deconvolved_matrix=corrected,
                                source_indices=sources, variable_names=names, memory_plan=info)
