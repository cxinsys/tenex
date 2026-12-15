"""I/O utilities and universal input data container for TENEX.

Provides :class:`ExpressionData`, :func:`load_scrna`, :func:`log_total_counts`,
:func:`binarize`, and :func:`available_binarizers`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch

from tenex._device import detect_input_device, resolve_device
from tenex.binarize import available_binarizers, binarize
from tenex.conditions import is_anndata, log_total_counts, per_sample_values
from tenex.preprocess import align_data
from tenex.utils import load_exp_data, load_time_data

LayoutName = Literal["auto", "variables_first", "samples_first", "segments_first"]


def _is_sparse(value) -> bool:
    return hasattr(value, "tocsr") and hasattr(value, "nnz") and hasattr(value, "format")


def _as_cuda_tensor(value) -> torch.Tensor | None:
    """Return a CUDA ``torch.Tensor`` view via PyTorch or DLPack without copying."""
    if isinstance(value, torch.Tensor):
        return value if value.is_cuda else None
    if hasattr(value, "__dlpack_device__"):
        try:
            dev_type, _ = value.__dlpack_device__()
            if dev_type in (2, 13):
                return torch.from_dlpack(value)
        except Exception:
            return None
    if hasattr(value, "__cuda_array_interface__"):
        return torch.as_tensor(value, device="cuda")
    return None


@dataclass
class ExpressionData:
    """Domain-neutral container for multivariate time-series or scRNA-seq data.

    Holds continuous or discrete expression values together with variable names,
    optional source (regulator) filters, segmentation metadata, and optional
    per-cell total counts. Values may reside on CPU (NumPy / SciPy sparse /
    CPU tensor) or on CUDA (``torch.Tensor`` / CuPy) with zero host copies.

    Attributes
    ----------
    values : array-like, torch.Tensor, scipy.sparse matrix, or list of 2-D arrays
        Expression or time-series matrix. Default 2-D layout is ``(n_vars, T)``.
    variable_names : (n_vars,) str ndarray or None
        Names for each variable. Generated as ``["v0", "v1", ...]`` if omitted.
    sources : (n_sources,) str/int ndarray or None
        Optional subset of candidate source variables (e.g. transcription factors).
    layout : ``"auto"`` | ``"variables_first"`` | ``"samples_first"`` | ``"segments_first"``
        Axis ordering of ``values``.
    segments : 1-D int array or None
        Start indices of contiguous segments along the time axis.
    segment_ids : 1-D array or None
        Per-sample segment labels (runs of identical consecutive labels).
    total_counts : array-like or None
        Total UMI counts per sample over all genes (for ``conditions="log_total_counts"``).
    total_counts_over_given_genes : bool
        If ``True``, indicates that ``values`` contains all genes so row/column
        sums represent total counts without warning.
    """

    values: Any
    variable_names: Optional[np.ndarray] = None
    sources: Optional[np.ndarray] = None
    layout: LayoutName = "auto"
    segments: Optional[np.ndarray] = None
    segment_ids: Optional[np.ndarray] = None
    total_counts: Optional[np.ndarray] = None
    total_counts_over_given_genes: bool = False
    _anndata: Any = None

    def __post_init__(self):
        cuda_t = _as_cuda_tensor(self.values)
        if cuda_t is not None:
            self.values = cuda_t
        if self.variable_names is not None:
            self.variable_names = np.asarray(self.variable_names)
        if self.sources is not None:
            self.sources = np.atleast_1d(np.asarray(self.sources))

    @property
    def data(self):
        """Alias for ``values``."""
        return self.values

    @property
    def gene_names(self) -> np.ndarray | None:
        """Alias for ``variable_names`` (convenience for scRNA-seq)."""
        return self.variable_names

    @property
    def device(self) -> torch.device:
        dev = detect_input_device(self.values)
        return torch.device("cpu") if dev is None else dev

    @property
    def is_sparse(self) -> bool:
        return _is_sparse(self.values)

    @property
    def shape(self) -> tuple[int, ...]:
        if isinstance(self.values, (list, tuple)):
            total = sum(int(np.asarray(p).shape[0]) for p in self.values)
            n_vars = int(np.asarray(self.values[0]).shape[1]) if self.values else 0
            return (total, n_vars)
        return tuple(int(s) for s in self.values.shape)

    @property
    def n_vars(self) -> int:
        if isinstance(self.values, (list, tuple)):
            return int(np.asarray(self.values[0]).shape[1]) if self.values else 0
        ndim = len(self.shape)
        eff_layout = self.layout
        if eff_layout == "auto":
            eff_layout = "segments_first" if ndim == 3 else "variables_first"
        return self.shape[0] if eff_layout == "variables_first" else self.shape[-1]

    @property
    def n_samples(self) -> int:
        if isinstance(self.values, (list, tuple)):
            return sum(int(np.asarray(p).shape[0]) for p in self.values)
        ndim = len(self.shape)
        eff_layout = self.layout
        if eff_layout == "auto":
            eff_layout = "segments_first" if ndim == 3 else "variables_first"
        if eff_layout == "variables_first":
            return self.shape[1]
        if eff_layout == "samples_first":
            return self.shape[0]
        return self.shape[0] * self.shape[1]

    def to(self, device) -> "ExpressionData":
        """Move ``values`` to the requested CPU or CUDA device (dense arrays/tensors)."""
        resolved = resolve_device(device, allow_multi=False, context="ExpressionData.to")
        if self.is_sparse or isinstance(self.values, (list, tuple)):
            raise TypeError("ExpressionData.to() applies to dense arrays and tensors")
        tensor = (
            self.values
            if isinstance(self.values, torch.Tensor)
            else torch.as_tensor(np.asarray(self.values, dtype=np.float32))
        )
        return replace(self, values=tensor.to(device=resolved.primary))


def normalize_input(
    data,
    *,
    variable_names=None,
    sources=None,
    layout: LayoutName | None = None,
    segments=None,
    segment_ids=None,
    total_counts=None,
    total_counts_over_given_genes: bool | None = None,
) -> ExpressionData:
    """Normalize any supported input into an :class:`ExpressionData` without copying GPU memory."""
    if isinstance(data, ExpressionData):
        return ExpressionData(
            values=data.values,
            variable_names=data.variable_names if variable_names is None else np.asarray(variable_names),
            sources=data.sources if sources is None else np.atleast_1d(np.asarray(sources)),
            layout=data.layout if layout is None else layout,
            segments=data.segments if segments is None else segments,
            segment_ids=data.segment_ids if segment_ids is None else segment_ids,
            total_counts=data.total_counts if total_counts is None else total_counts,
            total_counts_over_given_genes=(
                data.total_counts_over_given_genes
                if total_counts_over_given_genes is None
                else bool(total_counts_over_given_genes)
            ),
            _anndata=data._anndata,
        )

    if is_anndata(data):
        adata = data
        values = adata.X
        if values is None:
            raise ValueError("adata.X is empty")
        names = np.asarray(adata.var_names) if variable_names is None else np.asarray(variable_names)
        eff_layout: LayoutName = "auto" if layout is None else layout
        return ExpressionData(
            values=values,
            variable_names=names,
            sources=None if sources is None else np.atleast_1d(np.asarray(sources)),
            layout=eff_layout,
            segments=segments,
            segment_ids=segment_ids,
            total_counts=total_counts,
            total_counts_over_given_genes=bool(total_counts_over_given_genes or False),
            _anndata=adata,
        )

    eff_layout = "auto" if layout is None else layout
    cuda_t = _as_cuda_tensor(data)
    raw_values = cuda_t if cuda_t is not None else data

    expr = ExpressionData(
        values=raw_values,
        variable_names=None if variable_names is None else np.asarray(variable_names),
        sources=None if sources is None else np.atleast_1d(np.asarray(sources)),
        layout=eff_layout,
        segments=segments,
        segment_ids=segment_ids,
        total_counts=total_counts,
        total_counts_over_given_genes=bool(total_counts_over_given_genes or False),
    )
    if expr.variable_names is None:
        expr.variable_names = np.array([f"v{i}" for i in range(expr.n_vars)])
    return expr


def series_from_segments(expr: ExpressionData, context: str) -> ExpressionData:
    """``expr`` with its ``segments`` or ``segment_ids`` turned into the list of ``(T_i, n_vars)`` series that the
    histogram routes take, so that no lag pair crosses a segment boundary. Without segments, or with one segment,
    ``expr`` is returned without them. The series are views of a 2-D host matrix (NumPy or CPU tensor, either
    layout, or AnnData). A list of series or a 3-D array already defines its series, and a CUDA tensor or a sparse
    matrix is not split: ValueError for these with segments."""
    if expr.segments is None and expr.segment_ids is None:
        return expr
    if expr.segments is not None and expr.segment_ids is not None:
        raise ValueError(f"{context}: give segments or segment_ids, not both")
    values = expr._anndata.X if expr._anndata is not None else expr.values
    if isinstance(values, (list, tuple)) or len(getattr(values, "shape", ())) != 2:
        raise ValueError(
            f"{context}: segments and segment_ids split a 2-D matrix; a list of series or a 3-D array already "
            "gives its series"
        )
    if isinstance(values, torch.Tensor) and values.is_cuda:
        raise ValueError(
            f"{context}: segments of a CUDA tensor are not split on the device; pass the host matrix or a list of "
            "(T_i, n_vars) series"
        )
    if _is_sparse(values):
        raise ValueError(f"{context}: segments of a sparse matrix are not supported; pass a dense matrix or a list "
                         "of (T_i, n_vars) series")
    if isinstance(values, torch.Tensor):
        values = values.detach().numpy()
    arr = np.asarray(values)
    samples_first = expr._anndata is not None or expr.layout == "samples_first"
    by_sample = arr if samples_first else arr.T
    n_time = int(by_sample.shape[0])
    from tenex.gaussian_te import segment_starts
    from tenex.transferentropy import _segments_from_ids

    if expr.segments is not None:
        starts = segment_starts(expr.segments, n_time)
    else:
        starts = _segments_from_ids(expr.segment_ids, n_time)
    plain = replace(expr, segments=None, segment_ids=None)
    if len(starts) < 2:
        return plain
    ends = np.append(starts[1:], n_time)
    series = [by_sample[int(a):int(b)] for a, b in zip(starts, ends)]
    return replace(plain, values=series, layout="auto", _anndata=None)


def _integer_labels(branch) -> np.ndarray:
    """Branch labels as int32: integers, or floats that hold whole numbers (ValueError for a fraction, NaN or
    infinity: a label is never truncated)."""
    labels = np.asarray(branch)
    if labels.dtype.kind == "f":
        if not np.all(np.isfinite(labels)) or np.any(labels != np.round(labels)):
            bad = labels[~np.isfinite(labels) | (labels != np.round(labels))][:5].tolist()
            raise ValueError(f"branch labels must be integers; got {bad}")
    elif labels.dtype.kind not in "biu":
        raise ValueError(f"branch labels must be integers; got dtype {labels.dtype}")
    return labels.astype(np.int32)


def _sources_among_genes(sources: np.ndarray, gene_names: np.ndarray) -> np.ndarray:
    """The sources that are genes of the data, in the given order. Names that are not genes are dropped with a
    UserWarning that gives their count and the first five; ValueError when no source is a gene."""
    genes = set(gene_names.tolist())
    known = np.array([name in genes for name in sources.tolist()], dtype=bool)
    if not known.any():
        raise ValueError(
            f"none of the {len(sources)} sources is among the {len(gene_names)} genes of the data "
            f"(the first five: {sources[:5].tolist()})"
        )
    if not known.all():
        import warnings

        dropped = sources[~known]
        warnings.warn(
            f"load_scrna: {len(dropped)} of the {len(sources)} sources are not among the genes of the data and are "
            f"dropped (the first five: {dropped[:5].tolist()}); {int(known.sum())} sources are kept",
            UserWarning,
            stacklevel=3,
        )
    return sources[known]


def _load_names(path: str) -> np.ndarray:
    """Load variable names from a text file (one per line) or ``.npy`` file without pickle."""
    if path.endswith(".npy"):
        try:
            return np.load(path, allow_pickle=False)
        except ValueError as error:
            raise ValueError(
                f"{path} cannot be loaded without pickle ({error}). Save the names as a text "
                "file with one name per line, or as a string array (np.asarray(names, dtype=str))."
            ) from error
    return np.loadtxt(path, dtype=str)


def load_scrna(
    expression,
    pseudotime,
    branch,
    *,
    gene_names=None,
    branch_id: int = 1,
    sources=None,
    make_binary: bool = False,
    total_counts=None,
) -> ExpressionData:
    """Load scRNA-seq data, filter by branch, sort by pseudotime, and return :class:`ExpressionData`.

    Parameters
    ----------
    expression : str or (n_genes, n_cells) ndarray
        Path to expression CSV, or pre-loaded expression matrix.
    pseudotime : str or (n_cells,) ndarray
        Path to pseudotime file, or pre-loaded pseudotime array.
    branch : str or (n_cells,) ndarray
        Path to branch-label file, or pre-loaded branch labels.
    gene_names : (n_genes,) ndarray, optional
        Gene names. Required when ``expression`` is an array.
        Automatically extracted when ``expression`` is a CSV path.
    branch_id : int
        Which branch to select (default ``1``). Branch labels must be
        integers (an array of floats must hold whole numbers), else
        ``ValueError``.
    sources : str or array-like, optional
        Path to source variable (e.g. TF) name list, or array of names.
        Names that are not among the genes are dropped with a ``UserWarning``
        that gives their count (a list of TFs for a species usually names
        genes that the data do not hold); ``ValueError`` when none is among
        the genes. The kept sources, in their given order, are stored on the
        returned :class:`ExpressionData` and honored by all TENEX estimators
        and pipelines.
    make_binary : bool
        Binarize expression values (``> 0 -> 1``).
    total_counts : str or (n_cells,) array-like, optional
        Total UMI counts per cell over all genes, filtered and sorted in the
        exact same order as the expression columns.

    The selected cells are sorted by pseudotime with a stable sort. A NaN
    pseudotime of a selected cell has no place in that order and raises
    ``ValueError``; cells of other branches may hold NaN. Selected cells with
    an infinite pseudotime (cells that the root of the trajectory does not
    reach) come last with a ``UserWarning``, as in
    :meth:`tenex.pseudotime.PseudotimeResult.order`.
    """
    if isinstance(expression, str):
        names, exp_data = load_exp_data(expression)
        if gene_names is None:
            gene_names = names
        if make_binary:
            exp_data = (exp_data > 0).astype(np.float32)
    else:
        if gene_names is None:
            raise ValueError("gene_names is required when expression is an array")
        if isinstance(expression, np.ndarray) and expression.dtype == np.float32:
            exp_data = np.asarray(expression, dtype=np.float32)
        else:
            from tenex.native import _checked_float32
            exp_data = _checked_float32(expression, gene_names)
        if make_binary:
            exp_data = (exp_data > 0).astype(np.float32)

    if isinstance(pseudotime, str):
        pseudotime = load_time_data(pseudotime, dtype=np.float32)
    else:
        with np.errstate(invalid="ignore"):
            pseudotime = np.asarray(pseudotime, dtype=np.float32)

    if isinstance(branch, str):
        branch = load_time_data(branch, dtype=np.int32)
    else:
        branch = _integer_labels(branch)
    if isinstance(branch_id, (bool, np.bool_)) or not isinstance(branch_id, (int, np.integer)):
        raise TypeError(f"branch_id must be an integer; got {branch_id!r}")

    if isinstance(sources, str):
        sources = _load_names(sources)
    elif sources is not None:
        sources = np.asarray(sources)
    if sources is not None:
        sources = _sources_among_genes(np.atleast_1d(sources), np.asarray(gene_names))

    pseudotime = np.asarray(pseudotime)
    branch = np.asarray(branch)
    if pseudotime.shape == branch.shape and pseudotime.ndim == 1:
        missing = int(np.isnan(pseudotime[branch == branch_id]).sum())
        if missing:
            raise ValueError(
                f"{missing} cells of branch {branch_id} have a NaN pseudotime, which has no place in the pseudotime "
                "order; drop these cells or give them another branch label"
            )
        infinite = int(np.isinf(pseudotime[branch == branch_id]).sum())
        if infinite:
            from tenex._warnings import warn
            warn(f"{infinite} cells of branch {branch_id} have an infinite pseudotime (cells that the root of the "
                 "trajectory does not reach). They come last in the cell order, after the last reachable cell, so the "
                 "time series places them at its end. Drop these cells or give them another branch label to leave "
                 "them out", UserWarning)

    aligned = align_data(exp_data, pseudotime, branch, branch_id=branch_id)

    aligned_counts = None
    if total_counts is not None:
        if isinstance(total_counts, str):
            total_counts = load_time_data(total_counts, dtype=np.float64)
        counts = np.asarray(total_counts)
        if counts.ndim != 1 or counts.shape[0] != exp_data.shape[1]:
            raise ValueError(
                f"total_counts must have one value for each of the {exp_data.shape[1]} cells; "
                f"got shape {counts.shape}"
            )
        values = per_sample_values(counts, "total_counts")
        counts = counts.astype(np.int64) if counts.dtype.kind in "iu" else values
        aligned_counts = align_data(counts[None, :], pseudotime, branch, branch_id=branch_id)[0]

    return ExpressionData(
        values=aligned,
        variable_names=np.asarray(gene_names),
        sources=sources,
        layout="variables_first",
        total_counts=aligned_counts,
    )


__all__ = [
    "ExpressionData",
    "load_scrna",
    "log_total_counts",
    "binarize",
    "available_binarizers",
]
