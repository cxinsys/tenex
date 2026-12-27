"""Composable network selectors and inference modules (FDR, SurrogateTest, TRACE, POINT)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from tenex._device import apple_group, apple_silicon, automatic_device, DeviceSpec, metal_requested, detect_input_device, resolve_device
from tenex._log import verbose_mode
from tenex.inference import make_grn
from tenex.inference.results import NetworkResult, POINTResult, SurrogateResult, TRACEResult
from tenex.io import normalize_input
from tenex.io import series_from_segments
from tenex.te.result import ScoreMatrix


class Selector(ABC):
    """Base class for composable network selectors and link-inference procedures."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short canonical selector identifier."""

    @property
    def requires_data(self) -> bool:
        """Whether this selector operates on raw/binned expression data directly (e.g. POINT)."""
        return False

    @abstractmethod
    def __call__(self, target, **kwargs) -> NetworkResult:
        """Infer a directed network and return a :class:`NetworkResult`."""

    def __or__(self, other):
        from tenex.pipeline import Pipeline

        return Pipeline((self,)).add(other)


def _computed_sources(scores: ScoreMatrix):
    """Return the computed source names, or None for all variables in their original order."""
    if scores.sources is not None:
        return scores.sources
    if scores.source_indices is not None:
        index = np.asarray(scores.source_indices, dtype=np.int64)
        if not np.array_equal(index, np.arange(len(scores.variable_names))):
            return np.asarray(scores.variable_names)[index]
    return None


def _row_genes(scores: ScoreMatrix, rows: int, n: int):
    """Map rows to variable indices. Even a square multivariate matrix can have reordered sources."""
    if scores.source_indices is not None and rows == len(scores.source_indices):
        return np.asarray(scores.source_indices, dtype=np.int64)
    if rows == n:
        return np.arange(n, dtype=np.int64)
    return None


def _row_positions(genes, src_idx, variable_names, what: str) -> np.ndarray:
    """Locate requested sources in the stored rows, reporting any missing variables."""
    position = np.full(len(variable_names), -1, dtype=np.int64)
    position[np.asarray(genes, dtype=np.int64)] = np.arange(len(genes), dtype=np.int64)
    rows = position[np.asarray(src_idx, dtype=np.int64)]
    if np.any(rows < 0):
        missing = [str(variable_names[int(v)]) for v in np.asarray(src_idx)[rows < 0][:5]]
        raise ValueError(f"FDR: sources {missing} have no row in the {what} of this ScoreMatrix")
    return rows


def _row_runs(tensor, positions, torch_dtype, run_rows):
    """(first index, host array) of the rows ``positions`` of the 2-D tensor ``tensor`` in ``torch_dtype``, in runs of
    at most ``run_rows`` rows: one transfer for each run (a slice for consecutive rows, else a gather). On a CUDA device
    a run also holds no more rows than the memory available there takes (the gather and the converted rows; at least
    one row). The values do not depend on the runs."""
    positions = np.asarray(positions, dtype=np.int64)
    count = len(positions)
    width = int(tensor.shape[1]) if tensor.dim() == 2 else 0
    run_rows = max(1, min(int(run_rows), max(1, count)))
    if tensor.device.type == "cuda" and count:
        from tenex._memory_plan import device_items

        out_size = torch.empty((), dtype=torch_dtype).element_size()
        in_size = tensor.element_size()
        run_rows = device_items(run_rows, lambda c: (c * width * in_size, c * width * out_size), tensor.device)
    i0 = 0
    while i0 < count:
        i1 = min(count, i0 + run_rows)
        part = positions[i0:i1]
        if part.size == 1 or bool(np.all(np.diff(part) == 1)):
            rows = tensor[int(part[0]):int(part[0]) + part.size]
        else:
            rows = tensor.index_select(0, torch.as_tensor(part, dtype=torch.long, device=tensor.device))
        rows = rows.to(torch_dtype)
        if rows.device.type != "cpu":
            rows = rows.cpu()
        yield i0, rows.numpy()
        del rows
        i0 = i1


def _host_rows(value, genes, src_idx, variable_names, what: str, dtype, run_rows: int = 1, *, workspace=None):
    """The rows of the sources ``src_idx`` of an output of a ScoreMatrix as a host array of ``dtype`` (s, n): a PairBlock
    (the computed pairs of a run with sources, 0 on the diagonal), the source rows of a Gaussian run
    (_SourceRowsOutput), or a tensor whose rows hold the genes ``genes``. Besides the result the host holds one run of
    at most ``run_rows`` rows (_row_runs: converted to ``dtype`` where they are, any floating dtype)."""
    from tenex import _storage
    from tenex.result import PairBlock
    from tenex.te.result import _SourceRowsOutput

    torch_dtype = torch.float64 if np.dtype(dtype) == np.float64 else torch.float32
    if isinstance(value, PairBlock):
        positions = _row_positions(value.src_idx, src_idx, variable_names, what)
        values = value.values.detach().view(len(value.src_idx), value.n - 1)
        allocate = np.zeros if workspace is None else workspace.array
        rows = allocate((len(src_idx), value.n), dtype=dtype)
        own = np.asarray(src_idx, dtype=np.int64).tolist()
        for i0, run in _row_runs(values, positions, torch_dtype, run_rows):
            for k in range(run.shape[0]):
                g = own[i0 + k]
                rows[i0 + k, :g] = run[k, :g]
                rows[i0 + k, g + 1:] = run[k, g:]
            if workspace is not None:
                rows.flush()
                _storage.drop(rows, i0 * rows.shape[1] * rows.itemsize, (i0 + run.shape[0]) * rows.shape[1] *
                              rows.itemsize)
        return rows
    if isinstance(value, _SourceRowsOutput):
        tensor, genes = value.rows, value.src_idx
    else:
        tensor = value
    positions = _row_positions(genes, src_idx, variable_names, what)
    tensor = tensor.detach()
    if (workspace is not None and tensor.device.type == "cpu" and tensor.dtype == torch_dtype
            and tensor.is_contiguous() and len(positions) == len(tensor)
            and np.array_equal(positions, np.arange(len(positions)))):
        return tensor.numpy()
    if workspace is not None:
        # (each run of rows copied from where it is straight into the file, written back, then out of the memory:
        # the selection reads the rows from the file)
        rows = workspace.array((len(src_idx), tensor.shape[1]), dtype=dtype)
        width = rows.shape[1] * rows.itemsize
        step = max(1, min(int(run_rows), max(1, len(positions))))
        if tensor.device.type == "cuda" and len(positions):
            from tenex._memory_plan import device_items
            # (the gather and the converted rows of a run on the device, as _row_runs)
            step = device_items(step, lambda c: (c * tensor.shape[1] * tensor.element_size(), c * width),
                                tensor.device)
        for i0 in range(0, len(positions), step):
            part = positions[i0:i0 + step]
            run = tensor[int(part[0]):int(part[0]) + len(part)] if len(part) == 1 or bool(np.all(np.diff(part) == 1)) \
                else tensor.index_select(0, torch.as_tensor(part, dtype=torch.long, device=tensor.device))
            torch.from_numpy(rows[i0:i0 + len(part)]).copy_(run.to(torch_dtype))
            del run
            rows.flush()
            _storage.drop(rows, i0 * width, (i0 + len(part)) * width)
        return rows
    rows = np.empty((len(src_idx), tensor.shape[1]), dtype=dtype)
    for i0, run in _row_runs(tensor, positions, torch_dtype, run_rows):
        rows[i0:i0 + run.shape[0]] = run
    return rows


# Host bytes of FDR(use_p_values=True) for each pair of a block of rows (a copy of its p-values, the masks of the block
# and the indices and values of its hits, or a run of rows on their way to the host), for each edge of a
# Benjamini-Hochberg selection once the rows are gone (its index and TE, their order by TE with the negated TE and the
# sort buffer, and the int64 pairs of the GRN), and for each kept edge of a top_k selection (the index, TE and p-value
# of the kept edges, the merge of the candidates of the k-th p-value and the final order with the pairs of the GRN).
_FDR_BLOCK_PAIR_BYTES = 40
_FDR_SELECTED_BYTES = 36
_FDR_TOP_K_BYTES = 72
# Host bytes for each gene and each source row: the vectors of one value for each (the source indices and positions of
# the rows, int64, and their Python lists, about 40 bytes for each item).
_FDR_VECTOR_BYTES = 64
# The DPI trim of the selected edges (dpi_trim=True, tenex.inference.fdr._trim on the CPU) for each edge: the int64
# pairs and float32 TE of the GRN before the trim (20), the float32 copy of the values (4), the keys of the edges (8),
# the sorted keys with their order (16), the rows and columns (16), the edge lists of the native test (24: three
# lists of an int32 end and a float32 value) and its mask (1); then, with every edge kept, the mask, the kept rows and
# columns, their stack and values (2 + 8 + 8 + 16 + 4) beside the first 48: at most 86 bytes. For each gene the
# offsets of the three lists and of their fill (32), and for each thread the sort of the list of one gene (8 a gene).
_FDR_TRIM_EDGE_BYTES = 86
_FDR_TRIM_GENE_BYTES = 32


def _fdr_p_value_plan(n: int, s: int, top_k: int, block_rows: int, dpi_trim: bool = False,
                      selectable: int | None = None) -> int:
    """Host bytes of FDR(use_p_values=True) on ``s`` source rows of ``n`` genes with blocks of ``block_rows`` rows: the
    largest of its stages, each with one block. The stages are (1) the float64 p-values and the float32 TE of the
    rows with the float64 buffer of the m = s (n - 1) tested pairs, (2) for Benjamini-Hochberg the rows with the index
    and TE of each selected edge, then the selected edges alone (_FDR_SELECTED_BYTES each), at their largest number,
    (3) for top_k the rows with min(top_k, m) kept edges (_FDR_TOP_K_BYTES each), and (4) with ``dpi_trim`` the DPI
    trim of the selected edges at their largest number (_FDR_TRIM_EDGE_BYTES each, with _FDR_TRIM_GENE_BYTES and the
    sort of one list for each thread for each gene). The largest number of the edges of Benjamini-Hochberg is m, or
    ``selectable`` when it is given (the tested pairs whose p-value is at most alpha, _count_at_most: the procedure
    selects no other pair). The selection never holds more than this plan, whatever the p-values select. Every
    stage also holds one block of rows and the vectors of one value for each gene and each source row."""
    n, s, block_rows = int(n), int(s), max(1, int(block_rows))
    m = s * max(0, n - 1)
    rows = 12 * s * n
    if top_k > 0:
        edges = min(int(top_k), m)
        stages = [rows + 8 * m, rows + _FDR_TOP_K_BYTES * edges]
    else:
        edges = m if selectable is None else min(m, max(0, int(selectable)))
        stages = [rows + 8 * m, rows + 12 * edges, _FDR_SELECTED_BYTES * edges]
    if dpi_trim:
        stages.append(_FDR_TRIM_EDGE_BYTES * edges + (_FDR_TRIM_GENE_BYTES + 8 * torch.get_num_threads()) * n)
    return max(stages) + _FDR_BLOCK_PAIR_BYTES * block_rows * n + _FDR_VECTOR_BYTES * (n + s)


def _count_at_most(value, genes, src_idx, variable_names, limit: float) -> int:
    """The entries of the rows of the sources ``src_idx`` of a p-value output at most ``limit`` (the self pairs
    included, so that it bounds the tested pairs at most ``limit``), counted where the rows lie, a run of rows at a
    time: on a CUDA device as many rows as the memory available there holds with their comparison (at least one), on
    the host one row (its comparison: one byte for each gene). ``value``: a _SourceRowsOutput, or the 2-D rows whose
    genes are ``genes``."""
    from tenex.te.result import _SourceRowsOutput

    if isinstance(value, _SourceRowsOutput):
        tensor, genes = value.rows, value.src_idx
    else:
        tensor = value
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(np.asarray(tensor))
    tensor = tensor.detach()
    positions = np.asarray(_row_positions(genes, src_idx, variable_names, "p-values"), dtype=np.int64)
    count, width = len(positions), int(tensor.shape[1]) if tensor.dim() == 2 else 0
    run = 1
    if tensor.device.type == "cuda" and count:
        from tenex._memory_plan import device_items

        run = device_items(count, lambda c: (c * width * tensor.element_size(), c * width), tensor.device)
    total, i0 = 0, 0
    while i0 < count:
        part = positions[i0:i0 + max(1, int(run))]
        if part.size == 1 or bool(np.all(np.diff(part) == 1)):
            rows = tensor[int(part[0]):int(part[0]) + part.size]
        else:
            rows = tensor.index_select(0, torch.as_tensor(part, dtype=torch.long, device=tensor.device))
        total += int(torch.count_nonzero(rows <= limit))
        del rows
        i0 += part.size
    return total


def _fdr_block_rows(n: int, s: int, top_k: int, context: str = "FDR(use_p_values=True)", held: int = 0,
                    dpi_trim: bool = False, selectable: int | None = None) -> int:
    """The rows of one block of FDR(use_p_values=True) on ``s`` source rows of ``n`` genes: as many as the host memory
    available (_fdr_host_bytes, read after the runtime of the selection is initialized: _initialize_selection) holds
    beside the other stages of _fdr_p_value_plan (all rows when it is unknown) and ``held`` bytes that are not yet
    allocated (the host outputs of the estimator and the charge batches of the CPUs, when the pipeline checks before
    its estimator works). A MemoryRefusal (a ValueError) when it does not hold the plan with one block of one row, after
    the host caches of the process went back to the system (_release_host_caches); the pipeline checks this before
    its estimator works and the selector checks it again before it copies a row, there with the edges that the
    p-values can select (``selectable``, see _fdr_p_value_plan)."""
    s = int(s)
    _initialize_selection()
    available = _fdr_host_bytes()
    if available is None or s == 0:
        return max(1, s)
    least = _fdr_p_value_plan(n, s, top_k, 1, dpi_trim, selectable) + int(held)
    if int(available) < least:
        # the page-locked pieces that the Gaussian TE on a GPU keeps for its next calls are a cache: given back to the
        # system before a refusal (the selection never needs them)
        _release_host_caches()
        available = _fdr_host_bytes()
    if int(available) < least:
        from tenex._memory_plan import refusal

        m = s * max(0, int(n) - 1)
        edges = (f"min(top_k, m) = {min(int(top_k), m):,}" if top_k > 0 else
                 f"every tested pair (m = {m:,})" if selectable is None else
                 f"the {min(m, int(selectable)):,} tested pairs with a p-value at most alpha")
        extra = f", their DPI trim" if dpi_trim else ""
        outputs = (f", beside the {int(held):,} bytes that the estimator keeps until the selection runs (its host "
                   f"outputs and the charge batches of the CPUs)" if held else "")
        raise refusal(f"{context}: the rows of the p-values and the TE of {s} sources and {n} genes, the tested "
                      f"p-values, the selected edges at their largest number ({edges}){extra} and one block of one "
                      f"row{outputs}", least, int(available), device="cpu", memory="host")
    spare = int(available) - (least - _FDR_BLOCK_PAIR_BYTES * int(n))
    return int(max(1, min(s, spare // max(1, _FDR_BLOCK_PAIR_BYTES * int(n)))))


_SELECTION_READY = False


def _initialize_selection() -> None:
    """The runtime of the selection from p-values in this process, before the first check of its plan reads the
    available host memory: a selection of a few genes (Benjamini-Hochberg and top_k, each with the DPI trim of zero
    and positive TE values) imports what it uses and loads the CPU extension of the trim, so that the host memory
    that a first selection keeps for the process is taken before the check, never after it. Once for each process;
    a small selection that does not fit leaves the selection to its check."""
    global _SELECTION_READY
    if _SELECTION_READY:
        return
    _SELECTION_READY = True
    from tenex._memory_plan import MemoryRefusal
    from tenex.te.result import ScoreMatrix
    from tenex.inference.surrogate_testing import _release_free_heap

    names = np.array([f"g{i}" for i in range(6)])
    te = torch.full((6, 6), 0.25, dtype=torch.float32)
    te[:, 5] = 0.0
    te[1, 2] = 0.5
    p = np.full((6, 6), 1e-6)
    p[:, 5] = 1.0
    np.fill_diagonal(p, 1.0)
    scores = ScoreMatrix(te, names, estimator="gaussian", p_values=torch.from_numpy(p))
    try:
        with verbose_mode(False):
            FDR(alpha=1.0, use_p_values=True, dpi_trim=True)(scores, device="cpu")
            FDR(top_k=12, use_p_values=True, dpi_trim=True)(scores, device="cpu")
    except MemoryRefusal:
        _SELECTION_READY = False
    finally:
        _release_free_heap()


def _release_host_caches() -> None:
    """Gives the host memory that the process keeps as caches back to the system: the page-locked pieces of the
    result writes of the Gaussian TE on a GPU (tenex.gaussian_te.release_host_pieces), the page-locked blocks that
    PyTorch keeps, and the freed heap of the C library. No value depends on them."""
    import sys
    from tenex.inference.surrogate_testing import _release_free_heap

    gaussian = sys.modules.get("tenex.gaussian_te")
    if gaussian is not None:
        gaussian.release_host_pieces()
    _release_free_heap()


def _fdr_host_bytes():
    """The host memory of the selection from p-values: the available host memory (or None when unknown), after the
    freed memory that the C library keeps for the process went back to the system (_release_free_heap); the hook
    ``fdr_host_bytes`` (tenex._hooks, tests) gives a smaller amount instead."""
    from tenex import _hooks
    from tenex.inference.surrogate_testing import _available_host_bytes
    from tenex.inference.surrogate_testing import _release_free_heap

    _release_free_heap()             # the freed memory that the C library keeps for the process counts as available
    available = _available_host_bytes()
    emulated = _hooks.get("fdr_host_bytes")
    if emulated is None:
        return available
    return int(emulated) if available is None else min(int(available), int(emulated))


def _requested_sources(scores: ScoreMatrix, sources, context: str):
    """Default to all computed sources and reject any requests outside that set."""
    computed_sources = _computed_sources(scores)
    if sources is None:
        return computed_sources
    given = np.atleast_1d(np.asarray(sources))
    if computed_sources is not None:
        from tenex.inference import source_names

        names = scores.variable_names
        computed = set(source_names(computed_sources, names).tolist())
        wanted = source_names(given, names)
        outside = [str(x) for x in wanted.tolist() if x not in computed]
        if outside:
            raise ValueError(
                f"{context}: sources {outside[:5]} were not computed in this ScoreMatrix (its rows hold the "
                f"{len(computed)} sources of the estimator); give a subset of scores.sources or recompute the "
                "scores with these sources"
            )
    return given


def _square_scores(scores: ScoreMatrix, sources):
    """The resident TE of ``scores`` as the (n, n) layout that the FDR rule reads. A multivariate ScoreMatrix holds
    the (n_sources, n) rows of its sources (``source_indices``): on a CUDA device their pair values become a
    PairBlock (the pairs of the requested sources in the order of build_pairs, without the (n, n) matrix), on the CPU
    the rows go into an (n, n) float32 matrix whose other rows are 0 and are not tested."""
    from tenex.inference import check_sources
    from tenex.result import PairBlock

    resident = scores._resident_te()
    n = len(scores.variable_names)
    if isinstance(resident, PairBlock) or resident is None:
        return resident
    shape = tuple(resident.shape)
    genes = _row_genes(scores, shape[0], n) if len(shape) == 2 and shape[1] == n else None
    if genes is None:
        raise ValueError(
            f"FDR needs an (n, n) score matrix, or the (n_sources, n) rows of a ScoreMatrix with source_indices; "
            f"got shape {shape} for {n} variables"
        )
    if shape == (n, n) and np.array_equal(genes, np.arange(n)):
        return resident
    if sources is None:
        sources = np.asarray(scores.variable_names)[genes]
    src_idx = check_sources(scores.variable_names, sources)
    order = _row_positions(genes, src_idx, scores.variable_names, "scores")
    rows = resident if isinstance(resident, torch.Tensor) else torch.as_tensor(np.asarray(resident))
    picked = rows[torch.as_tensor(order, dtype=torch.long, device=rows.device)].to(torch.float32)
    if picked.is_cuda:
        keep = torch.ones(picked.shape, dtype=torch.bool, device=picked.device)
        keep[torch.arange(len(src_idx), device=picked.device), torch.as_tensor(src_idx, device=picked.device)] = False
        return PairBlock(picked[keep].contiguous(), src_idx, n)
    full = torch.zeros((n, n), dtype=torch.float32)
    full[torch.as_tensor(src_idx, dtype=torch.long)] = picked
    return full


def _check_trim_threshold(value) -> None:
    """dpi_trim_threshold must be a finite number (the native and the dense evaluation of the DPI trim keep the same
    edges for finite thresholds), as infer_network requires it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"dpi_trim_threshold must be a number; got {value!r}")
    try:
        finite = bool(np.isfinite(float(value)))
    except OverflowError:                       # an integer beyond the float range
        finite = False
    if not finite:
        raise ValueError(f"dpi_trim_threshold must be a finite number; got {value!r}")


@dataclass(frozen=True)
class FDR(Selector):
    """Z-score / Benjamini-Hochberg FDR (or top-k) edge selection with optional DPI trimming.

    Always returns a :class:`~tenex.inference.NetworkResult` with ``.grn``
    (final edges) and ``.pre_trim_grn`` (edges prior to DPI trimming when
    ``dpi_trim=True``).

    With ``use_p_values=True``, apply Benjamini-Hochberg to analytic
    p-values on the host, excluding self-pairs. A positive ``top_k`` skips
    correction and selects the smallest p-values, breaking ties by higher
    TE and then by pair order. Edges keep their TE weights.

    Use this option before any score transform. Missing p-values, transformed
    scores and nonfinite or out-of-range tested p-values raise ValueError.
    """

    alpha: float = 0.01
    top_k: int = 0
    dpi_trim: bool = True
    dpi_trim_threshold: float = 0.0
    use_p_values: bool = False

    def __post_init__(self):
        if isinstance(self.alpha, bool) or not 0.0 < float(self.alpha) <= 1.0:
            raise ValueError(f"alpha must lie in (0, 1]; got {self.alpha!r}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, (int, np.integer)) or self.top_k < 0:
            raise ValueError(f"top_k must be a non-negative integer; got {self.top_k!r}")
        if not isinstance(self.use_p_values, (bool, np.bool_)):
            raise TypeError(f"use_p_values must be True or False; got {self.use_p_values!r}")
        _check_trim_threshold(self.dpi_trim_threshold)

    @property
    def name(self) -> str:
        return "fdr"

    def _check_before_scores(self, estimator, pre_transforms) -> None:
        """The checks of the arguments of use_p_values=True that a pipeline makes before its estimator runs: no score
        transform before the selection and an estimator that gives p-values. The host plan follows
        (_check_plan_before_scores)."""
        if not self.use_p_values:
            return
        from tenex.te.gaussian import GaussianTE
        from tenex.te.multivariate import MultivariateGaussianTE

        if pre_transforms:
            raise ValueError(
                f"FDR(use_p_values=True) follows the score transforms {[t.name for t in pre_transforms]}, and the "
                "p-values describe the scores of the estimator before the transforms, so the selection and the "
                "weights of the edges would not agree. Select with use_p_values=True before the transform (an edge "
                "transform such as NetworkDeconvolution may follow FDR), or use use_p_values=False"
            )
        gives_p = ((isinstance(estimator, MultivariateGaussianTE) and bool(estimator.p_values))
                   or (isinstance(estimator, GaussianTE) and "p_values" in tuple(estimator.outputs)))
        if not gives_p:
            raise ValueError(
                "FDR(use_p_values=True) requires scores.p_values; pass p_values=True to "
                "MultivariateGaussianTE or include 'p_values' in GaussianTE.outputs"
            )

    def _check_plan_before_scores(self, n_genes: int, sources, held: int = 0) -> None:
        """The host plan of use_p_values=True (_fdr_block_rows, with its DPI trim) for ``n_genes`` genes and the rows
        of ``sources`` (every gene when None), beside ``held`` bytes: the host outputs that the estimator will keep
        while the selection runs, and, where a cgroup limit bounds the room, the charge batches that the CPUs on which
        the process runs can take for the cgroup between this check and that of the selection
        (surrogate_testing._charge_batches: the room of each check leaves them once, and the estimator runs on other
        CPUs in between). A pipeline checks it before its estimator works, after the runtime
        of the estimator is initialized, so that the check of the selection cannot fail after the scores."""
        if not self.use_p_values:
            return
        from tenex.inference.surrogate_testing import _charge_batches
        from tenex.inference.surrogate_testing import _cgroup_room_bytes

        n = int(n_genes)
        s = n if sources is None else len(np.atleast_1d(np.asarray(sources)))
        # (the batches count only where a cgroup limit bounds the room of the checks: MemAvailable holds none)
        batches = _charge_batches() if _cgroup_room_bytes() is not None else 0
        _fdr_block_rows(n, s, int(self.top_k), held=int(held) + batches, dpi_trim=bool(self.dpi_trim))

    def __call__(
        self,
        scores: ScoreMatrix,
        *,
        sources=None,
        device: DeviceSpec | None = None,
        keep_scores: bool = False,
        storage: str = "inmem",
        storage_dir=None,
        max_host_memory: int | str | None = None,
        verbose: bool | None = None,
    ) -> NetworkResult:
        """Select edges in memory by default (``storage="inmem"``).

        With analytic p-values, ``storage="mmap"`` enables disk-backed sorting and DPI.
        """
        from tenex._storage import storage_options
        if not isinstance(scores, ScoreMatrix):
            raise TypeError(f"FDR expects a ScoreMatrix; got {type(scores).__name__}")

        resolved = resolve_device(
            device,
            input_device=scores.device,
            allow_multi=False,
            allow_cpu=True,
            allow_cuda=True,
            prefer_input_device=True,
            context="FDR",
        )
        dev = resolved.primary
        eff_sources = _requested_sources(scores, sources, "FDR")

        with storage_options(storage, storage_dir, max_host_memory) as workspace, verbose_mode(verbose):
            if workspace is not None and not self.use_p_values:
                raise ValueError("storage='mmap' requires FDR(use_p_values=True)")
            if self.use_p_values:
                return self._select_from_p_values(
                    scores, eff_sources=eff_sources, dev=dev, keep_scores=keep_scores
                )

            from tenex.inference.fdr import FDRMethod

            resident = _square_scores(scores, eff_sources)
            if isinstance(resident, torch.Tensor):
                resident = resident.contiguous()
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()

            out = FDRMethod().infer(
                resident,
                scores.variable_names,
                dev,
                fdr=float(self.alpha),
                top_k=int(self.top_k),
                sources=eff_sources,
                dpi_trim=bool(self.dpi_trim),
                dpi_trim_threshold=float(self.dpi_trim_threshold),
            )
            if self.dpi_trim:
                pre_trim_grn, grn = out
            else:
                pre_trim_grn, grn = None, out

            # Keep GRN tensors on the compute device so result.device == dev uniformly.
            if dev.type == "cuda":
                grn = grn.to(dev)
                if pre_trim_grn is not None:
                    pre_trim_grn = pre_trim_grn.to(dev)
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()

            return NetworkResult(
                method="fdr",
                grn=grn,
                pre_trim_grn=pre_trim_grn,
                scores=scores if keep_scores else None,
                plan={
                    "device": str(dev),
                    "alpha": float(self.alpha),
                    "top_k": int(self.top_k),
                    "dpi_trim": bool(self.dpi_trim),
                    "use_p_values": False,
                    "storage": "inmem",
                },
                timings=dict(scores.timings) if scores.timings else {},
                backend=scores.backend,
            )

    def _select_from_p_values(
        self,
        scores: ScoreMatrix,
        *,
        eff_sources,
        dev: torch.device,
        keep_scores: bool,
    ) -> NetworkResult:
        """Select edges by exact Benjamini-Hochberg on ``scores.p_values`` (or the ``top_k`` smallest p-values), with
        optional DPI trimming. The p-values are read a block of source rows at a time from their host copy; one
        float64 buffer of the tested pairs holds their sorted values (or their partition for ``top_k``). The selected
        edges go into arrays of their exact number (for Benjamini-Hochberg the sorted p-values up to the cutoff, for
        ``top_k`` k, with the pairs at the k-th p-value merged block by block), and the rows are released before the
        edges are ordered, so the selection holds no more than its plan (_fdr_p_value_plan)."""
        from tenex.inference import check_sources
        from tenex.inference.fdr import _DPI_BATCH_PAIRS, _trim
        from tenex.inference.surrogate_testing import _release_free_heap
        from tenex.result import PairBlock
        from tenex.te.result import _SourceRowsOutput

        if scores.transforms:
            raise ValueError(
                f"FDR(use_p_values=True): this ScoreMatrix holds transformed scores {list(scores.transforms)}, and "
                "its p-values describe the scores of the estimator before the transforms, so the selection and the "
                "weights of the edges would not agree. Select with use_p_values=True before the transform (an edge "
                "transform such as NetworkDeconvolution may follow FDR), or use use_p_values=False"
            )
        raw_p = scores._p_values
        if raw_p is None:
            raise ValueError(
                "FDR(use_p_values=True) requires scores.p_values; pass p_values=True to "
                "MultivariateGaussianTE or include 'p_values' in GaussianTE.outputs"
            )

        names = scores.variable_names
        n = len(names)
        src_idx = (
            np.arange(n, dtype=np.int64)
            if eff_sources is None
            else np.asarray(check_sources(names, eff_sources), dtype=np.int64)
        )

        # The rows of the sources of the p-values and of the TE.
        p_genes = None
        if not isinstance(raw_p, _SourceRowsOutput):
            shape = tuple(raw_p.shape)
            p_genes = _row_genes(scores, shape[0], n) if len(shape) == 2 and shape[1] == n else None
            if p_genes is None:
                raise ValueError(f"unexpected p_values shape {shape} for {n} variables")
        te_value = scores._matrix
        te_genes = None
        if te_value is None:
            te_value = scores._pair_block if scores._pair_block is not None else scores._te_rows
        if te_value is None:
            raise ValueError("FDR(use_p_values=True): this ScoreMatrix holds no TE")
        if not isinstance(te_value, (_SourceRowsOutput, PairBlock)):
            shape = tuple(te_value.shape)
            te_genes = _row_genes(scores, shape[0], n) if len(shape) == 2 and shape[1] == n else None
            if te_genes is None:
                raise ValueError(f"unexpected score matrix shape {shape} for {n} variables")

        from tenex._storage import current
        workspace = current.get()
        if workspace is not None:
            from tenex.inference._mapped_fdr import select
            return select(workspace, self, scores, src_idx, raw_p, p_genes, te_value, te_genes, dev, keep_scores)

        s_count = len(src_idx)
        m = s_count * (n - 1)
        top_k = int(self.top_k)
        # The host plan of every stage (_fdr_p_value_plan), with the selected edges at their largest number; the
        # pipeline made the same check with every tested pair before its estimator ran.
        # Benjamini-Hochberg selects no pair whose p-value exceeds alpha: the plan counts the edges that can pass
        # (_count_at_most, one pass over the rows where they lie), at most the m of the check of the pipeline
        selectable = None if top_k > 0 or m == 0 else _count_at_most(raw_p, p_genes, src_idx, names,
                                                                     float(self.alpha))
        block_rows = _fdr_block_rows(n, s_count, top_k, dpi_trim=bool(self.dpi_trim), selectable=selectable)
        p_host = _host_rows(raw_p, p_genes, src_idx, names, "p-values", np.float64, block_rows)
        te_host = _host_rows(te_value, te_genes, src_idx, names, "scores", np.float32, block_rows)

        def blocks():
            """(first row, last row, the column of the source in each row) of the blocks of rows."""
            for r0 in range(0, s_count, block_rows):
                r1 = min(s_count, r0 + block_rows)
                yield r0, r1, src_idx[r0:r1]

        # The tested pairs (every pair of a source row but the source itself) must hold p-values in [0, 1].
        tested = np.empty(m, dtype=np.float64)
        bad, first_bad = 0, None
        for r0, r1, own in blocks():
            block = p_host[r0:r1].copy()
            local = np.arange(r1 - r0)
            ok = np.isfinite(block) & (block >= 0.0) & (block <= 1.0)
            ok[local, own] = True
            if not ok.all():
                bad += int((~ok).sum())
                if first_bad is None:
                    i, j = (int(v[0]) for v in np.nonzero(~ok))
                    first_bad = (str(names[src_idx[r0 + i]]), str(names[j]), float(block[i, j]))
            block[local, own] = np.inf
            kept = block[np.isfinite(block)]
            start = r0 * (n - 1)
            tested[start:start + kept.size] = kept
            del block, ok, kept
        if bad:
            raise ValueError(
                f"FDR(use_p_values=True): {bad} p-values of tested pairs are NaN or lie outside [0, 1] (first "
                f"{first_bad[0]} -> {first_bad[1]}: {first_bad[2]!r})"
            )

        def hits(r0, r1, own, test, with_p=False):
            """(row-major index r n + c within the source rows, TE[, p-value]) of the tested pairs of the rows
            [r0, r1) whose p-values pass test, in row-major order (a function, so that its temporaries are gone when
            the caller holds the hits)."""
            hit = test(p_host[r0:r1])
            hit[np.arange(r1 - r0), own] = False
            where = np.flatnonzero(hit)
            del hit
            found = (where + r0 * n, te_host[r0:r1].reshape(-1)[where])
            if with_p:
                found += (p_host[r0:r1].reshape(-1)[where],)
            return found

        pairs_cut = np.empty((0, 2), dtype=np.int64)
        te_cut = np.empty(0, dtype=np.float32)
        if m and top_k > 0:
            # The top_k smallest p-values; equal p-values in the order of decreasing TE, then of the pairs. Every pair
            # below the k-th p-value is kept; of the pairs at it, the k - (pairs below) with the highest TE, then the
            # first pairs, from a merge of the kept candidates with those of each block.
            k = min(top_k, m)
            tested.partition(k - 1)
            kth = tested[k - 1]
            del tested
            _release_free_heap()        # (each stage starts from what it holds: the freed heap goes back first)
            flat = np.empty(k, dtype=np.int64)
            te_sel = np.empty(k, dtype=np.float32)
            p_sel = np.empty(k, dtype=np.float64)
            below = 0
            for r0, r1, own in blocks():
                at, te_at, p_at = hits(r0, r1, own, lambda block: block < kth, with_p=True)
                flat[below:below + at.size], te_sel[below:below + at.size], p_sel[below:below + at.size] = at, te_at, p_at
                below += at.size
                del at, te_at, p_at
            need = k - below
            keep_at = np.empty(0, dtype=np.int64)
            keep_te = np.empty(0, dtype=np.float32)
            for r0, r1, own in (blocks() if need else ()):
                at, te_at = hits(r0, r1, own, lambda block: block == kth)
                if not at.size:
                    continue
                keep_at = np.concatenate((keep_at, at))
                keep_te = np.concatenate((keep_te, te_at))
                del at, te_at
                if keep_at.size > need:
                    first = np.argsort(np.negative(keep_te), kind="stable")[:need]
                    first.sort()
                    keep_at, keep_te = keep_at[first], keep_te[first]
                    del first
            flat[below:k], te_sel[below:k], p_sel[below:k] = keep_at, keep_te, kth
            del keep_at, keep_te, p_host, te_host
            _release_free_heap()
            final = np.lexsort((flat, p_sel, np.negative(te_sel)))
            pairs_cut = np.empty((k, 2), dtype=np.int64)
            at = flat[final]
            pairs_cut[:, 0] = src_idx[at // n]
            pairs_cut[:, 1] = at % n
            te_cut = te_sel[final]
            del at, flat, te_sel, p_sel, final
        elif m:
            tested.sort()
            last = -1
            step = max(1, block_rows * n)
            for i0 in range(0, m, step):
                i1 = min(m, i0 + step)
                thresh = (np.arange(i0 + 1, i1 + 1, dtype=np.float64) / float(m)) * float(self.alpha)
                passed = np.nonzero(tested[i0:i1] <= thresh)[0]
                if passed.size:
                    last = i0 + int(passed[-1])
                del thresh, passed
            if last >= 0:
                cutoff = tested[last]
                selected = int(np.searchsorted(tested, cutoff, side="right"))
                del tested
                _release_free_heap()
                flat = np.empty(selected, dtype=np.int64)
                te_sel = np.empty(selected, dtype=np.float32)
                filled = 0
                for r0, r1, own in blocks():
                    at, te_at = hits(r0, r1, own, lambda block: block <= cutoff)
                    flat[filled:filled + at.size], te_sel[filled:filled + at.size] = at, te_at
                    filled += at.size
                    del at, te_at
                del p_host, te_host
                _release_free_heap()
                # the edges in the order of decreasing TE (equal TE in row-major order), the pairs a block at a time;
                # the sorted copies replace the selected arrays before the pairs are made, so that this stage holds
                # at most the indices, the TE, their order and one sorted copy (28 bytes for each edge)
                order = np.argsort(np.negative(te_sel), kind="stable")
                _release_free_heap()
                flat = flat[order]
                te_cut = te_sel[order]
                del te_sel, order
                _release_free_heap()
                pairs_cut = np.empty((selected, 2), dtype=np.int64)
                step = max(1, block_rows * n)
                for c0 in range(0, selected, step):
                    at = flat[c0:c0 + step]
                    pairs_cut[c0:c0 + at.size, 0] = src_idx[at // n]
                    pairs_cut[c0:c0 + at.size, 1] = at % n
                    del at
                del flat
            else:
                del tested

        pre_grn = make_grn(scores.variable_names, pairs_cut, te_cut)
        if self.dpi_trim:
            # the trim starts from the edges alone: the freed rows and buffers that the C library keeps go back to
            # the system first (its plan counts the edges, not the heap of the earlier stages)
            _release_free_heap()
            trimmed = _trim(
                np.empty((n, 0), dtype=np.float32),
                scores.variable_names,
                pairs_cut,
                te_cut,
                device=dev,
                batch_size=_DPI_BATCH_PAIRS,
                dpi_trim_threshold=float(self.dpi_trim_threshold),
            )
            pre_trim_grn, grn = pre_grn, trimmed
        else:
            pre_trim_grn, grn = None, pre_grn

        if dev.type == "cuda":
            grn = grn.to(dev)
            if pre_trim_grn is not None:
                pre_trim_grn = pre_trim_grn.to(dev)

        return NetworkResult(
            method="fdr",
            grn=grn,
            pre_trim_grn=pre_trim_grn,
            scores=scores if keep_scores else None,
            plan={
                "device": str(dev),
                "alpha": float(self.alpha),
                "top_k": int(self.top_k),
                "dpi_trim": bool(self.dpi_trim),
                "use_p_values": True,
                "storage": "inmem",
            },
            timings=dict(scores.timings) if scores.timings else {},
            backend=scores.backend,
        )


# the least surrogate count of SurrogateTest on every route (the pooled null standardizes each surrogate by the
# others; the Gaussian test takes at least 3)
MIN_SURROGATES = 3


@dataclass(frozen=True)
class SurrogateTest(Selector):
    """Surrogate-based statistical significance test and effective TE estimation.

    Supports both histogram TE (mirrored/circular/block/random shifts with
    pooled/parametric/Monte Carlo null) and Gaussian TE (via
    ``Pipeline([GaussianTE(...), SurrogateTest(...)])``).
    """

    n_surrogates: int | None = None
    alpha: float = 0.01
    shuffle: Literal["auto", "mirror", "circular", "block", "random"] = "auto"
    p_method: Literal["auto", "pooled", "scaled_chi2", "parametric", "mc"] = "auto"
    n_strata: int | None = None
    min_distinct: int = 10
    block_length: int | None = None
    strata_key: str | None = None
    shift_targets: bool | None = None
    dpi_trim: bool = False
    dpi_trim_threshold: float = 0.0
    seed: int = 42
    taus: tuple[int, ...] | None = None
    lag_combine: Literal["max", "adaptive_select", "weighted_sum"] = "max"

    def __post_init__(self):
        for name in ("n_surrogates", "n_strata", "block_length"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))):
                raise TypeError(f"{name} must be an integer or None; got {value!r}")
        for name in ("min_distinct", "seed"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer; got {value!r}")
        if self.n_surrogates is not None and self.n_surrogates < MIN_SURROGATES:
            raise ValueError(
                f"n_surrogates must be at least {MIN_SURROGATES} (or None for the default); got {self.n_surrogates!r}"
            )
        if self.min_distinct < 1:
            raise ValueError(f"min_distinct must be >= 1; got {self.min_distinct!r}")
        if self.n_strata is not None and self.n_strata < 1:
            raise ValueError(f"n_strata must be >= 1 or None; got {self.n_strata!r}")
        if self.block_length is not None and self.block_length < 1:
            raise ValueError(f"block_length must be >= 1 or None; got {self.block_length!r}")
        if not isinstance(self.dpi_trim, (bool, np.bool_)):
            raise TypeError(f"dpi_trim must be True or False; got {self.dpi_trim!r}")
        _check_trim_threshold(self.dpi_trim_threshold)
        if isinstance(self.alpha, bool) or not 0.0 < float(self.alpha) <= 1.0:
            raise ValueError(f"alpha must lie in (0, 1]; got {self.alpha!r}")
        if self.shuffle not in ("auto", "mirror", "circular", "block", "random"):
            raise ValueError(
                f"shuffle must be 'auto', 'mirror', 'circular', 'block', or 'random'; got {self.shuffle!r}"
            )
        if self.p_method not in ("auto", "pooled", "scaled_chi2", "parametric", "mc"):
            raise ValueError(
                f"p_method must be 'auto', 'pooled', 'scaled_chi2', or 'mc'; got {self.p_method!r}"
            )
        if self.lag_combine not in ("max", "adaptive_select", "weighted_sum"):
            raise ValueError(
                f"lag_combine must be 'max', 'adaptive_select', or 'weighted_sum'; got {self.lag_combine!r}"
            )
        if self.taus is not None:
            if isinstance(self.taus, (str, bytes)) or not isinstance(self.taus, (Sequence, np.ndarray)):
                raise TypeError(f"taus must be a sequence of integers >= 1 or None; got {self.taus!r}")
            if any(isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer)) for t in self.taus):
                raise TypeError(f"taus must hold integers >= 1; got {self.taus!r}")
            taus = tuple(int(t) for t in self.taus)
            if not taus or any(t < 1 for t in taus):
                raise ValueError(f"taus must be a non-empty sequence of integers >= 1; got {self.taus!r}")
            if len(set(taus)) != len(taus):
                raise ValueError(f"taus must not repeat a lag; got {self.taus!r}")
            object.__setattr__(self, "taus", taus)
        if self.n_surrogates is not None and self.p_method == "pooled":
            self._check_n_surrogates("histogram")

    def _check_n_surrogates(self, estimator: str) -> None:
        """The pooled null gives p = 1 to a pair whose surrogates take fewer than min_distinct distinct values, so a
        requested count below min_distinct could select no pair: ValueError (checked on every route)."""
        if self.n_surrogates is None or self._resolved_p_method(estimator) != "pooled":
            return
        if self.n_surrogates < self.min_distinct:
            raise ValueError(
                f"n_surrogates={self.n_surrogates} is below min_distinct={self.min_distinct}: the pooled null gives "
                f"p = 1 to every pair whose surrogates take fewer than min_distinct distinct values. Give "
                f"n_surrogates >= max({MIN_SURROGATES}, min_distinct), lower min_distinct, or choose "
                "p_method='scaled_chi2' or 'mc'"
            )

    def _surrogates_used(self, n_columns: int, shuffle: str | None, segments=None, bin_max=None) -> int:
        """The surrogates that a test of the histogram TE uses: min(n_surrogates, R) for a shift of one series with
        R source offsets (None: min(R, 1000)), n_surrogates for several series and the other shuffles. ``shuffle``
        None takes the default rule of the series length ``n_columns`` and ``bin_max``, the mirrored window (the
        larger set of offsets) while bin_max is not known."""
        from tenex.inference.surrogate_testing import _resolve_surrogates
        from tenex.inference.surrogate_testing import _shuffle_of
        from tenex.inference.surrogate_testing import _surrogates_used

        shuffle = _shuffle_of({"shuffle_method": shuffle}, segments, int(n_columns), bin_max)
        count = _resolve_surrogates(self.n_surrogates, int(n_columns), shuffle, segments)
        return int(_surrogates_used(count, int(n_columns), shuffle, segments))

    def _check_surrogates_used(self, n_used: int, n_columns: int, estimator: str = "histogram") -> None:
        """The pooled null gives p = 1 to every pair when the surrogates that the test uses (``n_used``, at most the
        R source offsets of a shift of one series of ``n_columns`` time points) are fewer than min_distinct, or
        fewer than 3 (its leave-one-out standardization): ValueError before the p-values are read."""
        if self._resolved_p_method(estimator) != "pooled":
            return
        needed = max(int(self.min_distinct), MIN_SURROGATES)
        if int(n_used) < needed:
            raise ValueError(
                f"the surrogate test uses {int(n_used)} surrogates (min(n_surrogates, R) with R the source offsets "
                f"of a shift of a series of {int(n_columns)} time points), fewer than max({MIN_SURROGATES}, "
                f"min_distinct={self.min_distinct}): the pooled null would give p = 1 to every pair. Give a longer "
                "series, lower min_distinct, or choose p_method='scaled_chi2' or 'mc'"
            )

    @property
    def name(self) -> str:
        return "surrogate_test"

    def _resolved_p_method(self, estimator: str) -> str:
        if self.p_method == "parametric":
            return "scaled_chi2"
        if self.p_method != "auto":
            return self.p_method
        return "scaled_chi2" if estimator == "gaussian" else "pooled"

    def _resolved_shuffle(self, estimator: str) -> str | None:
        if self.shuffle != "auto":
            return self.shuffle
        return "mirror" if estimator == "gaussian" else None

    def _resolved_n_surrogates_for_gaussian(self) -> int:
        return 100 if self.n_surrogates is None else int(self.n_surrogates)

    def _resolved_n_strata(self, estimator: str) -> int:
        if self.n_strata is not None:
            return int(self.n_strata)
        return 1 if estimator == "gaussian" else 10

    def __call__(
        self,
        scores: ScoreMatrix,
        *,
        sources=None,
        device: DeviceSpec | None = None,
        keep_scores: bool = False,
        return_statistics: bool = True,
        verbose: bool | None = None,
    ) -> SurrogateResult:
        """Run histogram surrogate test on a :class:`~tenex.te.ScoreMatrix` carrying bins."""
        if not isinstance(scores, ScoreMatrix):
            raise TypeError(f"SurrogateTest expects a ScoreMatrix (or use inside Pipeline); got {type(scores).__name__}")
        if scores.estimator == "gaussian":
            raise ValueError(
                "SurrogateTest on Gaussian TE shifts the continuous time series and requires the input data; "
                "run Pipeline([GaussianTE(...), SurrogateTest(...)])(data) instead."
            )
        if scores.transforms:
            raise ValueError("SurrogateTest operates directly on raw TE bins/scores, before score transforms")
        if self.taus is not None:
            raise ValueError(
                "Multi-lag SurrogateTest (taus=...) recomputes TE at each lag; "
                "run Pipeline([HistogramTE(...), SurrogateTest(taus=...)])(data) instead."
            )
        self._check_n_surrogates("histogram")

        metal = metal_requested(device)
        kernel = scores.kernel
        if metal:
            from tenex.kernels.backends import backends
            backends.get("metal").capabilities(())
            if kernel not in ("MTL-HTE", "MTL-HTE-B2", "MTL-HTE-EX"):
                kernel = "MTL-HTE-EX"
        elif kernel in ("MTL-HTE", "MTL-HTE-B2", "MTL-HTE-EX") and device is not None:
            kernel = "CPU-Kernel"  # CUDA requests select their device kernel in _kernel_of_device.
        resolved = resolve_device(
            "cpu" if metal else device,
            input_device=scores.device,
            allow_multi=True,
            allow_cpu=True,
            allow_cuda=True,
            prefer_input_device=True,
            context="SurrogateTest",
        )
        dev = resolved.primary
        eff_sources = _requested_sources(scores, sources, "SurrogateTest")
        p_method = self._resolved_p_method("histogram")
        n_strata = self._resolved_n_strata("histogram")
        shuffle_method = self._resolved_shuffle("histogram")
        if scores.bins is not None and scores.bins.ndim >= 2:
            n_columns = int(scores.bins.shape[1])
            self._check_surrogates_used(
                self._surrogates_used(n_columns, shuffle_method, scores.segments, scores.bin_max), n_columns
            )

        with verbose_mode(verbose):
            from tenex.inference.netweaver import NetWeaver
            from tenex.result import TransferEntropyResult

            # Reconstruct lightweight internal TE result wrapper without copying GPU tensors.
            legacy_te = TransferEntropyResult(
                matrix=scores._matrix if scores._matrix is not None else scores.matrix,
                variable_names=scores.variable_names,
                bins=scores.bins,
                n_bins=None if scores.n_per_var is None else scores.n_per_var.detach().cpu().numpy(),
                bin_max=scores.bin_max,
                bin_max_alg=scores.bin_max_alg,
                tau=scores.tau,
                kernel=kernel,
                timings=scores.timings,
                sources=eff_sources,
                backend=scores.backend,
                density="histogram",
                n_samples=scores.n_samples,
                segments=scores.segments,
            )
            nw = NetWeaver(legacy_te, sources=eff_sources, fdr=float(self.alpha))
            infer_kwargs: dict[str, Any] = dict(
                n_surrogates=None if self.n_surrogates is None else int(self.n_surrogates),
                shuffle_method=shuffle_method,
                p_method=p_method,
                n_strata=n_strata,
                min_distinct=int(self.min_distinct),
                seed=int(self.seed),
            )
            if self.block_length is not None:
                infer_kwargs["block_length"] = self.block_length
            if self.strata_key is not None:
                infer_kwargs["strata_key"] = self.strata_key

            nw_devices = resolved.device_ids if resolved.is_cuda else "cpu"
            sur = nw.infer("surrogate_test", devices=nw_devices, verbose=None, **infer_kwargs)
            grn = sur.grn.to(dev) if dev.type == "cuda" else sur.grn
            # with dpi_trim the edges before trimming, also when there is none (as on the native route)
            pre_trim_grn = grn if self.dpi_trim else None
            if self.dpi_trim and len(grn) > 0:
                from tenex.inference.fdr import _trim

                eff_raw = sur.effective_te_device if sur.effective_te_device is not None else sur.effective_te
                eff_mat = torch.as_tensor(eff_raw, device=dev, dtype=torch.float32)
                grn = _trim(
                    eff_mat,
                    scores.variable_names,
                    grn.pairs.detach().cpu().numpy(),
                    grn.edge_scores.detach().cpu().numpy(),
                    device=dev,
                    batch_size=512,
                    dpi_trim_threshold=float(self.dpi_trim_threshold),
                )
                if dev.type == "cuda":
                    grn = grn.to(dev)

            def _keep_stat(dev_val, host_val):
                if not return_statistics:
                    return None
                val = dev_val if dev_val is not None else host_val
                if val is None:
                    return None
                t = torch.as_tensor(val)
                return t.to(dev) if dev.type == "cuda" and not t.is_cuda else t

            n_used = sur.n_surrogates_used if sur.n_surrogates_used is not None else (sur.n_surrogates or 0)
            path_str = str(sur.plan.get("path", "established")) if isinstance(sur.plan, dict) else "established"
            path_reason = sur.plan.get("path_reason") if isinstance(sur.plan, dict) else None

            return SurrogateResult(
                method="surrogate_test",
                grn=grn,
                pre_trim_grn=pre_trim_grn,
                scores=scores if keep_scores else None,
                observed_te=_keep_stat(sur.observed_te_device, sur.observed_te),
                mean_surrogate_te=_keep_stat(sur.mean_surrogate_te_device, sur.mean_surrogate_te),
                std_surrogate_te=_keep_stat(sur.std_surrogate_te_device, sur.std_surrogate_te),
                effective_te=_keep_stat(sur.effective_te_device, sur.effective_te),
                p_values=_keep_stat(sur.p_values_device, sur.p_values),
                n_surrogates=int(n_used),
                shuffle=str(sur.shuffle_method),
                block_length=sur.block_length,
                p_method=str(sur.p_method),
                alpha=float(self.alpha),
                path=path_str,
                path_reason=path_reason,
                plan={"device": str(dev), "path": path_str},
                backend=scores.backend,
            )


@dataclass(frozen=True)
class TRACE(Selector):
    """TRACE marginal key-driver inference (OutTE / InTE aggregation)."""

    n_surrogates: int = 100
    significance: float = 2.0

    def __post_init__(self):
        if isinstance(self.n_surrogates, bool) or not isinstance(self.n_surrogates, (int, np.integer)) or self.n_surrogates < 1:
            raise ValueError(f"n_surrogates must be a positive integer; got {self.n_surrogates!r}")

    @property
    def name(self) -> str:
        return "trace"

    def __call__(
        self,
        scores: ScoreMatrix,
        *,
        device: DeviceSpec | None = None,
        keep_scores: bool = False,
        verbose: bool | None = None,
    ) -> TRACEResult:
        """Run TRACE key-driver analysis on a histogram :class:`~tenex.te.ScoreMatrix`."""
        if not isinstance(scores, ScoreMatrix):
            raise TypeError(f"TRACE expects a ScoreMatrix; got {type(scores).__name__}")
        if scores.estimator != "histogram":
            raise ValueError("TRACE requires a histogram ScoreMatrix with discretized bins")
        if scores.bins is None:
            raise ValueError("TRACE requires discretized bins on the ScoreMatrix")
        from tenex.inference.trace import check_trace_sources

        # TRACE reads the TE of every pair (the rule of the engine route): a ScoreMatrix computed with fewer sources
        check_trace_sources(scores.variable_names, scores.sources)

        resolved = resolve_device(
            device,
            input_device=scores.device,
            allow_multi=True,
            allow_cpu=True,
            allow_cuda=True,
            prefer_input_device=True,
            context="TRACE",
        )
        dev = resolved.primary

        with verbose_mode(verbose):
            from tenex.inference.trace import TRACEMethod

            bins = scores.bins
            if bins.ndim == 3 and bins.shape[2] != 1:
                raise ValueError(
                    f"TRACE requires K=1 bin arrays; got shape {tuple(bins.shape)}. "
                    "Use a K=1 binning method such as FSBW-L."
                )
            tau = scores.tau
            if scores.segments is not None:
                # several series: the bins of the lag pairs within the series and their lag (as the engine route),
                # so that OutTE and InTE count the pairs of the TE of the ScoreMatrix
                bins, tau = _segment_trace_bins(bins, scores, dev)
            matrix = scores.matrix
            trace_kwargs: dict[str, Any] = dict(
                bin_data=bins if not isinstance(bins, torch.Tensor) or bins.device == dev else bins.to(dev),
                tau=tau,
                n_cutoff_draws=int(self.n_surrogates),
                z_threshold=float(self.significance),
            )
            if resolved.is_multi:
                trace_kwargs["devices"] = resolved.device_ids

            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()

            grn_raw, details = TRACEMethod().infer(
                matrix if matrix.device == dev else matrix.to(dev),
                scores.variable_names,
                dev,
                **trace_kwargs,
            )
            grn = grn_raw.to(dev) if dev.type == "cuda" else grn_raw
            out_te = torch.as_tensor(details.out_te, dtype=torch.float32, device=dev)
            in_te = torch.as_tensor(details.in_te, dtype=torch.float32, device=dev)
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()

            return TRACEResult(
                method="trace",
                grn=grn,
                scores=scores if keep_scores else None,
                out_te=out_te,
                in_te=in_te,
                variable_names=scores.variable_names,
                n_surrogates=int(self.n_surrogates),
                significance=float(self.significance),
                plan={"device": str(dev)},
                timings=dict(scores.timings) if scores.timings else {},
                backend=scores.backend,
            )


def _segment_trace_bins(bins: torch.Tensor, scores: ScoreMatrix, dev: torch.device):
    """(bins, lag) of TRACE for a ScoreMatrix of several series (tenex.transferentropy._trace_bins): the gathered
    bins of the lag pairs on the device ``dev`` when they fit there beside the bins, else from a host copy."""
    from tenex.transferentropy import _lag_pair_columns
    from tenex.transferentropy import _trace_bins

    if bins.is_cuda or dev.type == "cuda":
        from tenex._memory_plan import device_room
        from tenex._memory_plan import fits

        home = bins.device if bins.is_cuda else dev
        past = _lag_pair_columns(scores.segments, int(scores.n_samples), int(bins.shape[1]), int(scores.tau))
        gathered = int(bins.shape[0]) * len(past) * int(bins.shape[2] if bins.dim() == 3 else 1) * \
            bins.element_size()
        # held at one time by _trace_bins: the index of the columns, the past bins, the index of t + tau, the
        # future bins and the joined output of both (a device copy of host bins first)
        copy = 0 if bins.is_cuda else bins.numel() * bins.element_size()
        if fits(device_room(home), copy, 8 * len(past), gathered, 8 * len(past), gathered, 2 * gathered,
                device=home):
            return _trace_bins(bins if bins.is_cuda else bins.to(home), scores.segments, scores.tau,
                               scores.n_samples)
    return _trace_bins(bins.detach().cpu().numpy(), scores.segments, scores.tau, scores.n_samples)


@dataclass(frozen=True)
class POINT(Selector):
    """POINT stepwise conditional Transfer Entropy network inference (Lee, 2025).

    Operates directly on expression data (or via ``Pipeline([HistogramTE/GaussianTE, POINT])``).
    Runs on one or more CUDA GPUs or Apple Silicon. With automatic device
    selection, large binary first scans can use Metal and Core ML.
    """

    density: Literal["histogram", "gaussian"] = "histogram"
    tau: int | None = None
    alpha: float = 0.05
    n_surrogates: int = 100
    test: Literal["paper", "maxstat", "max_statistic"] = "paper"
    surrogate: Literal["sample", "segment"] = "sample"
    rng: Literal["bijection", "device", "shared"] = "bijection"
    fdr: bool | float | None = False
    conditions: Any = None
    pruning: bool = True
    final_test: bool = True
    max_steps: int | None = None
    seed: int = 42
    # Histogram discretization options (used when called directly without HistogramTE)
    binning: str = "FSBW-L"
    kp: float = 0.5
    num_bins: int | None = None
    binarization: str | None = None
    binarization_kwargs: dict | None = None
    # Gaussian options (used when called directly without GaussianTE)
    segments: Any = None
    segment_ids: Any = None
    segment_standardize: bool = True

    def __post_init__(self):
        from tenex.inference.point import check_point_options
        from tenex.te.histogram import check_binarization_kwargs

        if self.density not in ("histogram", "gaussian"):
            raise ValueError(f"density must be 'histogram' or 'gaussian'; got {self.density!r}")
        if self.binarization_kwargs is not None:
            object.__setattr__(self, "binarization_kwargs", check_binarization_kwargs(self.binarization_kwargs))
        if not isinstance(self.segment_standardize, (bool, np.bool_)):
            raise TypeError(f"segment_standardize must be True or False; got {self.segment_standardize!r}")
        # the rules of the engine (a value of the wrong type raises, none is converted), before any work
        check_point_options(
            tau=1 if self.tau is None else self.tau,
            alpha=self.alpha,
            n_surrogates=self.n_surrogates,
            seed=self.seed,
            test=self._engine_test(),
            shuffle_method=self.surrogate,
            random_stream=self.rng,
            fdr=self._engine_fdr(),
            final_test=self.final_test,
            max_steps=self.max_steps,
            pruning=self.pruning,
        )

    def _engine_test(self) -> str:
        return "max_statistic" if self.test == "maxstat" else self.test

    def _engine_fdr(self):
        """The level of the Benjamini-Hochberg step of the engine: None without it, 0.05 for True."""
        if self.fdr is False or self.fdr is None:
            return None
        if self.fdr is True:
            return 0.05
        return self.fdr

    @property
    def name(self) -> str:
        return "point"

    @property
    def requires_data(self) -> bool:
        return True

    def _run_on_data(
        self,
        data,
        *,
        variable_names=None,
        sources=None,
        layout=None,
        total_counts=None,
        total_counts_over_given_genes=None,
        device: DeviceSpec = "auto",
        density_override: str | None = None,
        te_options_override: dict | None = None,
        verbose: bool | None = None,
    ) -> POINTResult:
        eff_density = self.density if density_override is None else density_override
        group = apple_group(device)
        if group and eff_density != "histogram":
            raise ValueError("Apple device groups require binary histogram POINT")
        expr = normalize_input(
            data,
            variable_names=variable_names,
            sources=sources,
            layout=layout,
            segments=self.segments,
            segment_ids=self.segment_ids,
            total_counts=total_counts,
            total_counts_over_given_genes=total_counts_over_given_genes,
        )
        if eff_density == "histogram":
            # the histogram route takes several series as a list, so that no lag pair crosses a segment boundary
            expr = series_from_segments(expr, "POINT")
        input_dev = detect_input_device(expr.values)
        resolved = resolve_device(
            "cpu" if group else device,
            input_device=input_dev,
            allow_multi=True,
            allow_cpu=apple_silicon(),
            allow_cuda=True,
            context="POINT",
        )

        with verbose_mode(verbose):
            from tenex.transferentropy import TransferEntropyEngine

            raw_data = expr._anndata if expr._anndata is not None else expr.values
            engine_layout = (
                ("variables_first" if eff_density == "histogram" else "auto")
                if expr._anndata is not None
                else expr.layout
            )
            if isinstance(raw_data, torch.Tensor):
                raw_data = raw_data.detach().cpu().numpy()

            engine = TransferEntropyEngine(
                data=raw_data,
                variable_names=expr.variable_names,
                sources=expr.sources,
                accelerator="auto" if resolved.type == "cpu" and automatic_device(device) else resolved.type,
                devices=resolved.device_ids if resolved.is_cuda else None,
                backend="native",
                layout=engine_layout,
                total_counts=expr.total_counts,
                total_counts_over_given_genes=expr.total_counts_over_given_genes,
            )

            # the options as given: the engine checks them without conversion
            opts: dict[str, Any] = dict(
                alpha=self.alpha,
                n_surrogates=self.n_surrogates,
                seed=self.seed,
                test=self._engine_test(),
                shuffle_method=self.surrogate,
                random_stream=self.rng,
                fdr=self._engine_fdr(),
                conditions=self.conditions,
                pruning=self.pruning,
                final_test=self.final_test,
                max_steps=self.max_steps,
                tau=1 if self.tau is None else self.tau,
            )
            if te_options_override:
                opts.update(te_options_override)
                if eff_density == "gaussian":
                    # the segments of the input when the estimator gives none
                    if "segments" not in opts and "segment_ids" not in opts:
                        if expr.segments is not None:
                            opts["segments"] = expr.segments
                        elif expr.segment_ids is not None:
                            opts["segment_ids"] = expr.segment_ids
            elif eff_density == "histogram":
                opts["binning_method"] = self.binning
                opts["kp"] = self.kp
                if self.num_bins is not None:
                    opts["num_bins"] = self.num_bins
                if self.binarization is not None:
                    opts["binarization"] = self.binarization
                if self.binarization_kwargs is not None and "q" in self.binarization_kwargs:
                    opts["quantile"] = float(self.binarization_kwargs["q"])
            else:
                if expr.segments is not None:
                    opts["segments"] = expr.segments
                if expr.segment_ids is not None:
                    opts["segment_ids"] = expr.segment_ids
                opts["segment_standardize"] = bool(self.segment_standardize)

            engine._apple_group = group
            net = engine.infer_network(
                "point",
                density=eff_density,
                devices=resolved.device_ids if resolved.is_cuda else None,
                verbose=None,
                **opts,
            )
            grn = net.grn.to(resolved.primary)
            pt = net.point
            return POINTResult(
                method="point",
                grn=grn,
                density=eff_density,
                selected_sources=dict(pt.network) if pt is not None else {},
                target_p_values=dict(pt.p_values) if pt is not None else {},
                selection_log=list(pt.steps) if pt is not None else [],
                n_surrogates=int(self.n_surrogates),
                alpha=float(self.alpha),
                plan=dict(net.plan),
                timings=dict(net.timings),
                backend="native",
            )

    def __call__(
        self,
        data,
        *,
        variable_names=None,
        sources=None,
        layout: str | None = None,
        total_counts=None,
        total_counts_over_given_genes: bool | None = None,
        device: DeviceSpec = "auto",
        verbose: bool | None = None,
    ) -> POINTResult:
        """Run POINT directly on expression data."""
        return self._run_on_data(
            data,
            variable_names=variable_names,
            sources=sources,
            layout=layout,
            total_counts=total_counts,
            total_counts_over_given_genes=total_counts_over_given_genes,
            device=device,
            verbose=verbose,
        )
