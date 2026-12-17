"""The first steps of the Monocle 3 pathway from raw counts: the size factors and the reduced matrix of the cells.

:func:`estimate_size_factors` runs Monocle 3 1.4.27 ``estimate_size_factors()`` (as ``new_cell_data_set`` calls it)
and :func:`preprocess_cds` runs ``preprocess_cds(method = "PCA")`` (whose principal components
:func:`tenex.pseudotime.steps.umap_embedding` takes) or ``preprocess_cds(method = "LSI")``. The native C++ stages give
the results of the reference bit for bit (R 4.4.3 with OpenBLAS 0.3.33 at one thread), including the state of the
random-number generator after the step, on the CPU (the default) and on a CUDA device, where the stages over every
stored entry, cell and gene run on the GPU, and each array of the truncated SVD lives on the GPU or on the host with
the operations on it (see the functions).

The counts are a cells x genes matrix (the orientation of AnnData and of every other input of tenex.pseudotime; a
Monocle 3 matrix of genes x cells is passed transposed, for example ``counts(cds).T`` as SciPy CSR without a copy).

The arguments, defaults and model names follow Monocle 3 1.4.27 (R/utils.R: estimate_size_factors; R/preprocess_cds.R:
preprocess_cds, tfidf) (MIT license): MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell (monocle3 DESCRIPTION:
"License: MIT + file LICENSE"). Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The
above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT
OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from itertools import chain
from itertools import repeat

import numpy as np
import torch

from tenex.pseudotime._arguments import LARGEST_INTEGER
from tenex.pseudotime._arguments import choice
from tenex.pseudotime._arguments import device as device_argument
from tenex.pseudotime._arguments import flag
from tenex.pseudotime._arguments import host_array
from tenex.pseudotime._arguments import input_device
from tenex.pseudotime._arguments import integer
from tenex.pseudotime._arguments import is_auto
from tenex.pseudotime._arguments import real
from tenex.pseudotime._arguments import require_strided
from tenex.pseudotime._arguments import type_name
from tenex.pseudotime._ext import ext

_SIZE_FACTOR_METHODS = ("mean-geometric-mean-total", "mean-geometric-mean-log-total")
_NORM_METHODS = ("log", "size_only", "none")
_REDUCTION_METHODS = ("PCA", "LSI")


@dataclass(frozen=True)
class SizeFactors:
    """The result of :func:`estimate_size_factors`.

    Attributes
    ----------
    size_factors : torch.Tensor
        ``(n_cells,)`` float64: ``size_factors(cds)`` (the ``Size_Factor`` column of the cells), on ``device``.
    device : torch.device
    details : dict
        ``cell_totals`` (the totals of the rounded counts of every cell, host tensor) and ``on_device`` (whether
        the stages ran on the GPU).
    """

    size_factors: torch.Tensor
    device: torch.device
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PrincipalComponents:
    """The result of :func:`preprocess_cds`: ``reducedDims(cds)$PCA`` and the model that Monocle 3 keeps with it
    (``cds@reduce_dim_aux$PCA$model``).

    Attributes
    ----------
    pca : torch.Tensor
        ``(n_cells, k)`` float64: the principal-component scores (the left singular vectors times the singular
        values), ``k = min(num_dim, min(n_kept, n_cells) - 1)``, on ``device``.
    svd_v : torch.Tensor
        ``(n_kept, k)``: the right singular vectors (the rotation; not rescaled by ``svd_scale``), on ``device``.
    svd_sdev : torch.Tensor
        ``(k,)``: the singular values divided by ``sqrt(max(1, n_cells - 1))``.
    svd_center, svd_scale : torch.Tensor or None
        ``(n_kept,)``: the mean and standard deviation of every kept gene (``None`` with ``scaling=False``).
    prop_var_expl : torch.Tensor
        ``(k,)``: the share of every component in the variance of the ``k`` components.
    genes_kept : torch.Tensor
        ``(n_kept,)`` int64: the zero-based genes (columns of the counts) of the rows of ``svd_v``, in the order of
        the SVD (that of ``use_genes`` when given, duplicates kept).
    rng_state : torch.Tensor
        ``int32[626]``: the state of the random-number generator after the step (``set.seed(2016)`` advanced by the
        normal draws of the start vector), on the host. The UMAP step of Monocle 3 seeds its own generator, so the
        pathway does not need it; it is the state that R would hand to the next consumer of its stream.
    converged : bool
        Whether the truncated SVD converged within its 1000 restarts (Monocle 3 warns otherwise and keeps the
        results).
    device : torch.device
    details : dict
        ``num_dim``, ``norm_method``, ``pseudo_count`` (as given: ``None`` when not given) and ``use_genes`` (as
        given) of the model; ``singular_values``, ``restarts`` and ``products`` (the restarts and the matrix
        products of the truncated SVD), ``full_svd`` (fewer than 6 cells or kept genes: the full SVD, no random
        draws), ``dense`` (the dense normalization path), ``on_device``; with ``return_details`` also
        ``left_vectors`` (n_cells x k), ``start_vector`` (the n_kept normal draws of the start), ``normalized`` (the
        normalized values: one for each stored entry of the counts on the sparse path, n_genes x n_cells on the
        dense path) and ``size_factors``. Host tensors.
    """

    pca: torch.Tensor
    svd_v: torch.Tensor
    svd_sdev: torch.Tensor
    svd_center: torch.Tensor | None
    svd_scale: torch.Tensor | None
    prop_var_expl: torch.Tensor
    genes_kept: torch.Tensor
    rng_state: torch.Tensor
    converged: bool
    device: torch.device
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class LatentSemanticIndexing:
    """The result of :func:`preprocess_cds` with ``method="LSI"``: ``reducedDims(cds)$LSI`` and the model that
    Monocle 3 keeps with it (``cds@reduce_dim_aux$LSI$model``).

    Attributes
    ----------
    lsi : torch.Tensor
        ``(n_cells, k)`` float64: the scores ``U %*% diag(d)`` of the truncated SVD of the TF-IDF matrix,
        ``k = min(num_dim, min(n_kept, n_cells) - 1)``, on ``device``.
    svd_v : torch.Tensor
        ``(n_kept, k)``: the right singular vectors, on ``device``.
    svd_sdev : torch.Tensor
        ``(k,)``: the singular values divided by ``sqrt(max(1, n_cells - 1))``.
    col_sums : torch.Tensor
        ``(n_cells,)``: the sum of the normalized values of the kept genes of every cell (the divisors of the term
        frequencies).
    row_sums : torch.Tensor
        ``(n_kept,)``: the number of cells with a positive normalized value of every kept gene (the document
        frequencies).
    num_cols : int
        The number of cells.
    scale_factor : float
        100000, the factor of the term frequencies before ``log1p``.
    genes_kept : torch.Tensor
        ``(n_kept,)`` int64: the zero-based genes (columns of the counts) of the rows of ``svd_v``, in the order of
        the SVD (that of ``use_genes`` when given, duplicates kept).
    rng_state : torch.Tensor
        ``int32[626]``: the state of the random-number generator after the step, on the host (as for
        :class:`PrincipalComponents`).
    converged : bool
        Whether the truncated SVD converged within its 1000 restarts.
    device : torch.device
    details : dict
        ``num_dim``, ``norm_method``, ``pseudo_count``, ``use_genes``, ``frequencies`` and ``log_scale_tf`` (both
        ``True``) of the model; ``singular_values``, ``restarts``, ``products``, ``full_svd``, ``dense`` and
        ``on_device`` as for :class:`PrincipalComponents`; with ``return_details`` also ``left_vectors``,
        ``start_vector``, ``normalized`` and ``size_factors``. Host tensors.
    """

    lsi: torch.Tensor
    svd_v: torch.Tensor
    svd_sdev: torch.Tensor
    col_sums: torch.Tensor
    row_sums: torch.Tensor
    num_cols: int
    scale_factor: float
    genes_kept: torch.Tensor
    rng_state: torch.Tensor
    converged: bool
    device: torch.device
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Counts:
    """Counts in compressed rows (cells x genes) on the host: row_ptr int64, col int32, value float64."""

    row_ptr: torch.Tensor
    col: torch.Tensor
    value: torch.Tensor
    n_cells: int
    n_genes: int
    source: object = None   # the argument, for the device rule


def _exact_float64(values: np.ndarray, name: str) -> np.ndarray:
    """Real values as float64; integers above 2**53 in magnitude that float64 does not hold exactly raise
    ``ValueError``."""
    if values.dtype.kind == "c":
        raise TypeError(f"{name} must hold real numbers, not complex values")
    if values.dtype.kind not in "biuf":
        raise TypeError(f"{name} must hold real numbers, got dtype {values.dtype}")
    converted = values.astype(np.float64, copy=False)
    if values.dtype.kind in "iu":
        large = np.abs(converted) >= 2.0**53
        if bool(large.any()) and not np.array_equal(values[large].astype(object),
                                                    converted[large].astype(object)):
            raise ValueError(f"integer values of {name} above 2^53 in magnitude have no exact float64 value")
    return converted


def _from_dense(values: np.ndarray, name: str) -> tuple:
    """The stored entries of a dense cells x genes matrix: its values other than zero, cell by cell in gene order
    (as new_cell_data_set stores a dense matrix)."""
    if values.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional cells x genes matrix")
    values = _exact_float64(values, name)
    rows, cols = np.nonzero(values)
    row_ptr = np.zeros(values.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=values.shape[0]), out=row_ptr[1:])
    return row_ptr, cols.astype(np.int32), np.ascontiguousarray(values[rows, cols], dtype=np.float64), values.shape


def _check_compressed(pointers, indices, count, major: int, minor: int, name: str) -> None:
    """The index arrays of a compressed sparse matrix (CSR, CSC, or the blocks of BSR) before any use of them: major + 1
    pointers from 0, non-decreasing, the last equal to the stored entries (indices and values), and indices within
    [0, minor). A matrix that breaks them raises ``ValueError`` (sorting or converting it would read outside its
    arrays)."""
    pointers = np.asarray(pointers)
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise ValueError(f"{name}: the indices of the stored values must be one-dimensional")
    if pointers.dtype.kind not in "iu" or indices.dtype.kind not in "iu":
        raise ValueError(f"{name}: the index pointers and the indices must be integers")
    if pointers.ndim != 1 or pointers.size != major + 1:
        raise ValueError(f"{name}: the index pointers must hold {major + 1} values")
    if pointers.size and pointers[0] != 0:
        raise ValueError(f"{name}: the index pointers must start at 0")
    if pointers.size > 1 and bool(np.any(np.diff(pointers.astype(np.int64)) < 0)):
        raise ValueError(f"{name}: the index pointers must not decrease")
    if int(pointers[-1]) != indices.size or indices.size != count:
        raise ValueError(f"{name}: the last index pointer must equal the number of stored values")
    if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= minor):
        raise ValueError(f"{name}: an index of a stored value is outside the matrix")


_SCIPY_FORMATS = ("csr", "csc", "coo", "bsr", "dia", "lil", "dok")


def _integer_items(items, count: int):
    """The ``count`` items of the iterable that ``items()`` makes as an int64 array when every item is an integer (not a
    bool) within the int64 range, else None. The types are read once for the distinct types and the values in one
    pass of ``np.fromiter`` (without a loop of Python over the items)."""
    types = set(map(type, items()))
    if not all(issubclass(t, (int, np.integer)) and not issubclass(t, (bool, np.bool_)) for t in types):
        return None
    try:
        return np.fromiter(items(), dtype=np.int64, count=count)
    except OverflowError:
        return None


def _check_scipy_structure(counts, name: str):
    """The arrays of a SciPy sparse matrix or array before SciPy converts it (its conversions read them without checks):
    one-dimensional index and value arrays of matching lengths, pointers from 0 that do not decrease, and integer
    indices within the matrix, for each format. A matrix that breaks them raises ``ValueError``; a format other than
    CSR, CSC, COO, BSR, DIA, LIL and DOK raises ``ValueError`` as well. Returns the matrix to convert: the matrix itself,
    or for DIA the same matrix without its diagonals that lie wholly outside it (they hold no entries; SciPy would cast
    such an offset to a narrower integer type in its conversion and write outside the arrays it sized)."""
    fmt = counts.format
    if fmt not in _SCIPY_FORMATS:
        raise ValueError(f"{name} is a SciPy matrix of format {fmt!r}; pass CSR, CSC, COO, BSR, DIA, LIL or DOK")
    n_rows, n_cols = (int(x) for x in counts.shape)
    if fmt in ("csr", "csc"):
        if np.asarray(counts.data).ndim != 1:
            raise ValueError(f"{name}: the values of a {fmt.upper()} matrix must be one-dimensional")
        major, minor = (n_rows, n_cols) if fmt == "csr" else (n_cols, n_rows)
        _check_compressed(counts.indptr, counts.indices, np.asarray(counts.data).size, major, minor, name)
    elif fmt == "bsr":
        # (block rows: the block pointers and the block columns of the blocks, each block R x C values)
        blocks = np.asarray(counts.data)
        if blocks.ndim != 3:
            raise ValueError(f"{name}: the values of a BSR matrix must be blocks (three dimensions)")
        r, c = (int(x) for x in blocks.shape[1:])
        if r < 1 or c < 1 or n_rows % r or n_cols % c:
            raise ValueError(f"{name}: the blocks of a BSR matrix must be {r} x {c} and tile its shape")
        _check_compressed(counts.indptr, counts.indices, blocks.shape[0], n_rows // r, n_cols // c, name)
    elif fmt == "dia":
        data, offsets = np.asarray(counts.data), np.asarray(counts.offsets)
        if data.ndim != 2 or offsets.ndim != 1 or data.shape[0] != offsets.size or offsets.dtype.kind not in "iu":
            raise ValueError(f"{name}: a DIA matrix must hold one row of values for each of its integer offsets")
        # (the diagonals within the matrix, offsets in (-n_rows, n_cols) compared as Python integers)
        inside = [-n_rows < int(offset) < n_cols for offset in offsets.tolist()]
        if not all(inside):
            keep = np.flatnonzero(inside)
            return type(counts)((data[keep], np.asarray([int(o) for o in offsets[keep].tolist()], dtype=np.int64)),
                                shape=(n_rows, n_cols))
    elif fmt == "coo":
        rows, cols, data = np.asarray(counts.row), np.asarray(counts.col), np.asarray(counts.data)
        if rows.ndim != 1 or cols.ndim != 1 or data.ndim != 1:
            raise ValueError(f"{name}: the coordinates and the values of a COO matrix must be one-dimensional")
        if rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu":
            raise ValueError(f"{name}: the coordinates of a COO matrix must be integers")
        if rows.size != cols.size or rows.size != data.size:
            raise ValueError(f"{name}: the coordinates and the values must have the same length")
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= n_rows or int(cols.min()) < 0
                          or int(cols.max()) >= n_cols):
            raise ValueError(f"{name}: a coordinate of a stored value is outside the matrix")
    elif fmt == "lil":
        # (one list of column indices and one list of values for each row, of the same length)
        rows, data = counts.rows, counts.data
        if (not isinstance(rows, np.ndarray) or not isinstance(data, np.ndarray) or rows.ndim != 1 or data.ndim != 1
                or rows.size != n_rows or data.size != n_rows):
            raise ValueError(f"{name}: a LIL matrix must hold one index list and one value list for each row")
        lengths = None
        if all(map(isinstance, rows, repeat(list))) and all(map(isinstance, data, repeat(list))):
            lengths = np.fromiter(map(len, rows), dtype=np.int64, count=n_rows)
        if lengths is None or not np.array_equal(lengths, np.fromiter(map(len, data), dtype=np.int64, count=n_rows)):
            raise ValueError(f"{name}: the index list and the value list of a row of a LIL matrix must be lists "
                             "of the same length")
        index = _integer_items(lambda: chain.from_iterable(rows), int(lengths.sum()))
        if index is None or (index.size and (int(index.min()) < 0 or int(index.max()) >= n_cols)):
            raise ValueError(f"{name}: an index of a stored value is outside the matrix")
    elif fmt == "dok":
        keys = counts.keys()
        coordinates = None
        if all(map(isinstance, keys, repeat(tuple))) and set(map(len, keys)) <= {2}:
            coordinates = _integer_items(lambda: chain.from_iterable(keys), 2 * len(keys))
        if coordinates is None or (coordinates.size and (
                int(coordinates.min()) < 0 or int(coordinates[0::2].max()) >= n_rows
                or int(coordinates[1::2].max()) >= n_cols)):
            raise ValueError(f"{name}: a coordinate of a stored value is outside the matrix")
    return counts


def counts_of(counts, name: str = "counts") -> _Counts:
    """The counts as compressed rows on the host. Accepted: a SciPy sparse matrix or array (CSR as it is, CSC, COO,
    BSR, DIA, LIL and DOK converted to CSR after a check of their arrays; the stored zeros of CSR, CSC, COO, LIL and
    DOK stay stored, BSR and DIA hold none: the zeros of the blocks of BSR and of the diagonals of DIA are dropped), a
    torch tensor (dense, sparse CSR, CSC or COO; on a GPU it is
    read on the host), a NumPy array, nested sequences or an object with ``to_numpy`` (a data frame); cells x genes.
    The genes of a cell are sorted when they are not. Duplicate entries of COO input (SciPy COO, torch sparse COO) are
    summed in float64, as R sums the repeated triplets of a matrix that becomes a dgCMatrix. Duplicates in the other
    formats raise ``ValueError``: two stored entries of the same gene in a cell of CSR or CSC input, a block column
    repeated in a block row of BSR input, an index repeated in a row of LIL input and an offset repeated in DIA input."""
    # (a SciPy sparse matrix or array, DOK among them, which is a dict)
    scipy_sparse = hasattr(counts, "tocsr") and isinstance(getattr(counts, "format", None), str) and hasattr(counts, "shape")
    if counts is None or (not scipy_sparse and isinstance(counts, (str, bytes, dict, set, frozenset))):
        raise TypeError(f"{name} must be a cells x genes matrix, got {type_name(counts)}")
    source = counts
    # Reject unsupported dimensions before allocating CSR pointers or narrowing the column indices.
    if (scipy_sparse or isinstance(counts, torch.Tensor)) and any(int(d) > 2**31 - 1 for d in counts.shape):
        raise ValueError(f"{name} may hold at most 2**31 - 1 cells and genes")
    if scipy_sparse:
        # (a SciPy sparse matrix or array; the index arrays checked before SciPy reads them)
        if len(counts.shape) != 2:
            raise ValueError(f"{name} must be a two-dimensional cells x genes matrix")
        checked = _check_scipy_structure(counts, name)
        if checked.format == "coo":
            # Conversion to CSR sums duplicate coordinates in the dtype of the stored counts.
            values = _exact_float64(np.asarray(checked.data), name)
            checked = type(checked)((values, (checked.row, checked.col)), shape=checked.shape)
        matrix = checked if checked.format == "csr" else checked.tocsr()
        if matrix is not counts:
            # (the CSR of the conversion checked as well)
            _check_compressed(matrix.indptr, matrix.indices, np.asarray(matrix.data).size, matrix.shape[0],
                              matrix.shape[1], name)
            if counts.format == "bsr":
                # (BSR stores the zeros of its blocks, which are not entries of the counts: dropped, as the
                # conversion of DIA drops the zeros of its diagonals)
                matrix.eliminate_zeros()
        if not matrix.has_sorted_indices:
            matrix = matrix.sorted_indices()
        row_ptr = np.asarray(matrix.indptr, dtype=np.int64)
        col = np.asarray(matrix.indices, dtype=np.int32)
        value = np.ascontiguousarray(_exact_float64(np.asarray(matrix.data), name), dtype=np.float64)
        shape = matrix.shape
    elif isinstance(counts, torch.Tensor):
        tensor = counts.detach()
        if tensor.is_complex():
            raise TypeError(f"{name} must hold real numbers, not complex values")
        if tensor.dim() != 2:
            raise ValueError(f"{name} must be a two-dimensional cells x genes matrix")
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if tensor.layout == torch.strided:
            row_ptr, col, value, shape = _from_dense(host_array(tensor.resolve_neg().resolve_conj()), name)
        else:
            if tensor.layout == torch.sparse_coo:
                if tensor.sparse_dim() != 2:
                    raise ValueError(f"{name} is a hybrid COO tensor ({tensor.sparse_dim()} sparse and "
                                     f"{tensor.dense_dim()} dense dimensions); pass a COO tensor of two sparse "
                                     "dimensions, or a dense, CSR or CSC tensor")
                coordinates = tensor._indices()
                if coordinates.numel() and (int(coordinates.min()) < 0 or int(coordinates[0].max()) >= tensor.shape[0]
                                            or int(coordinates[1].max()) >= tensor.shape[1]):
                    raise ValueError(f"{name}: a coordinate of a stored value is outside the matrix")
                # (coalesced from a tensor without the flag: a tensor marked coalesced whose coordinates are not
                # sorted and unique would otherwise be read as another matrix)
                values = torch.from_numpy(_exact_float64(host_array(tensor._values()), name))
                tensor = torch.sparse_coo_tensor(coordinates, values, tensor.shape).coalesce()
                tensor = tensor.to_sparse_csr()
            elif tensor.layout == torch.sparse_csc:
                _check_compressed(tensor.ccol_indices().numpy(), tensor.row_indices().numpy(), tensor.values().numel(),
                                  tensor.shape[1], tensor.shape[0], name)
                tensor = tensor.to_sparse_csr()
            elif tensor.layout != torch.sparse_csr:
                raise ValueError(f"{name} is a tensor of layout {tensor.layout}; pass a dense, CSR, CSC or COO tensor")
            else:
                _check_compressed(tensor.crow_indices().numpy(), tensor.col_indices().numpy(), tensor.values().numel(),
                                  tensor.shape[0], tensor.shape[1], name)
            row_ptr = tensor.crow_indices().numpy().astype(np.int64)
            col = tensor.col_indices().numpy().astype(np.int64)
            value = _exact_float64(host_array(tensor.values()), name)
            shape = tuple(tensor.shape)
            cells = np.repeat(np.arange(shape[0]), np.diff(row_ptr))
            if col.size > 1 and bool(np.any((np.diff(col) <= 0) & (cells[1:] == cells[:-1]))):
                # (the genes of a cell in increasing order; duplicates stay and are refused by the native check)
                order = np.lexsort((col, cells))
                col, value = col[order], value[order]
            col, value = col.astype(np.int32), np.ascontiguousarray(value, dtype=np.float64)
    else:
        if hasattr(counts, "__cuda_array_interface__"):
            return counts_of(torch.as_tensor(counts), name)
        to_numpy = getattr(counts, "to_numpy", None)
        array = to_numpy() if callable(to_numpy) else np.asarray(counts)
        row_ptr, col, value, shape = _from_dense(array, name)
    n_cells, n_genes = int(shape[0]), int(shape[1])
    if n_cells > 2**31 - 1 or n_genes > 2**31 - 1:
        raise ValueError(f"{name} may hold at most 2**31 - 1 cells and genes")
    return _Counts(torch.from_numpy(np.ascontiguousarray(row_ptr, dtype=np.int64)),
                   torch.from_numpy(np.ascontiguousarray(col, dtype=np.int32)),
                   torch.from_numpy(np.ascontiguousarray(value, dtype=np.float64)), n_cells, n_genes, source)


def _device_index(device: torch.device) -> int:
    if device.type != "cuda":
        return -1
    return device.index if device.index is not None else torch.cuda.current_device()


def _resolve(device, x, name):
    """The device of the call: ``"cpu"`` by default (the exact path); a CUDA device runs the CUDA path. ``None`` and
    ``"auto"`` follow the rule of every pseudotime function. Inputs on a GPU must lie on that GPU and are read on the
    host."""
    if device is None or is_auto(device):
        device = input_device(x, device, name)
    requested = device_argument(device, available=False)
    if requested.type == "cuda":
        requested = device_argument(requested)
        return input_device(x, requested, name)
    return requested


def _to(tensor, target):
    if tensor is None or target.type != "cuda":
        return tensor
    return tensor.to(target)


def estimate_size_factors(
    counts,
    *,
    round_exprs: bool = True,
    method: str = "mean-geometric-mean-total",
    device: str | torch.device = "cpu",
) -> SizeFactors:
    """Monocle 3 1.4.27 ``estimate_size_factors()`` (exact on the CPU and on a CUDA device).

    The size factor of a cell is the total of its counts (each rounded half to even with ``round_exprs``) divided by
    the geometric mean of the totals of all cells: ``t / exp(mean(log t))`` for ``"mean-geometric-mean-total"``, and
    ``log t / exp(mean(log log t))`` for ``"mean-geometric-mean-log-total"``, the mean as R forms it (an extended-
    precision sum and one correction pass), a size factor that is NaN replaced by 1. ``new_cell_data_set`` calls it
    with these defaults.

    Parameters
    ----------
    counts : cells x genes matrix
        Raw counts: a SciPy sparse matrix (CSR, or CSC, COO, BSR, DIA, LIL or DOK converted to CSR; the stored
        zeros of CSR, CSC, COO, LIL and DOK stay stored, as in a ``dgCMatrix``, and BSR and DIA hold none), a torch
        tensor (dense or sparse CSR, CSC or COO; on a GPU read on the host), a NumPy
        array, nested sequences or a data frame. Dense input stores its values other than zero, as
        ``new_cell_data_set`` does. Every value must be finite.
    round_exprs : bool
        Round the counts before the totals (Monocle's default).
    method : str
        ``"mean-geometric-mean-total"`` (default) or ``"mean-geometric-mean-log-total"``.
    device : ``"cpu"`` (default), a CUDA device, ``None`` or ``"auto"``
        As :func:`tenex.pseudotime.steps.umap_embedding`. On a CUDA device the totals and the logarithms of every
        cell run on the GPU (over ranges of cells when the device does not hold all counts at once) and the mean of
        the logarithms on the host: the values of the CPU bit for bit.

    Returns
    -------
    SizeFactors

    Raises
    ------
    ValueError
        For cells without counts: Monocle 3 keeps no size factors then (with a warning) and its ``preprocess_cds``
        stops, so TENEX raises here, naming the cells (remove them first). On a CUDA device ``tenex.pseudotime``
        raises its MemoryRefusalError (a ValueError) before any work when the least unit of the step (one cell with
        its totals) or the copy of the size factors on the device does not fit the device.
    MemoryError
        Before any work, when the host memory that is available does not hold the arrays of the step (40 bytes per
        cell); the message states both (``tenex.pseudotime`` HostMemoryError).
    """
    round_exprs = flag(round_exprs, "round_exprs")
    method = choice(method, "method", _SIZE_FACTOR_METHODS)
    target = _resolve(device, counts, "counts")
    data = counts if isinstance(counts, _Counts) else counts_of(counts)
    return _size_factors(data, round_exprs, method, target)


def _size_factors(data: _Counts, round_exprs: bool, method: str, target: torch.device) -> SizeFactors:
    native = ext(target)
    result = native.monocle3_size_factors_native(data.row_ptr, data.col, data.value, data.n_genes, bool(round_exprs),
                                                 _SIZE_FACTOR_METHODS.index(method), _device_index(target))
    values = result.pop("size_factors")
    return SizeFactors(_to(values, target), target, {"cell_totals": result["cell_totals"],
                                                     "on_device": bool(result["on_device"])})


def _use_genes(use_genes, n_genes: int, gene_names) -> torch.Tensor:
    """use_genes as zero-based gene indices, in its order (duplicates kept)."""
    if isinstance(use_genes, (str, bytes, dict, set, frozenset)) or np.ndim(use_genes) != 1:
        raise TypeError("use_genes must be a sequence of gene names or zero-based gene indices, got "
                        f"{type_name(use_genes)}")
    items = list(use_genes.tolist() if isinstance(use_genes, (np.ndarray, torch.Tensor)) else use_genes)
    if all(isinstance(item, str) for item in items) and items:
        if gene_names is None:
            raise ValueError("use_genes names genes: give gene_names (one name for each column of the counts)")
        names = [str(name) for name in gene_names]
        if len(names) != n_genes:
            raise ValueError("gene_names must contain one name for each gene (column) of the counts")
        position = {}
        for index, name in enumerate(names):
            position.setdefault(name, index)
        missing = [item for item in items if item not in position]
        if missing:
            raise ValueError(f"use_genes names {len(missing)} gene(s) that are not in gene_names, for example "
                             f"{missing[0]!r}")
        indices = [position[item] for item in items]
    elif all(isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)) for item in items):
        indices = [int(item) for item in items]
        if any(not 0 <= index < n_genes for index in indices):
            raise ValueError(f"use_genes must be zero-based gene indices from 0 to {n_genes - 1}")
    else:
        raise TypeError("use_genes must hold gene names (strings) or zero-based gene indices (integers), not both")
    return torch.tensor(indices, dtype=torch.int64)


def preprocess_cds(
    counts,
    *,
    size_factors=None,
    method: str = "PCA",
    num_dim: int = 50,
    norm_method: str = "log",
    use_genes=None,
    pseudo_count: float | None = None,
    scaling: bool = True,
    gene_names=None,
    device: str | torch.device = "cpu",
    return_details: bool = False,
) -> PrincipalComponents | LatentSemanticIndexing:
    """Monocle 3 1.4.27 ``preprocess_cds()`` with ``method = "PCA"`` or ``"LSI"`` (exact on the CPU and on a CUDA
    device).

    The steps of the reference: the generator seeded with ``set.seed(2016)``; the counts normalized (``"log"``:
    ``log2(x / sf + 1)`` of every stored entry; ``"size_only"``: ``x / sf``; ``"none"``: the counts as they are);
    the genes of ``use_genes`` taken in its order; the genes whose normalized values have a finite sum other than 0
    kept. Then, for ``"PCA"``: the mean and standard deviation of every kept gene (with ``scaling``) and the leading
    ``k = min(num_dim, min(n_kept, n_cells) - 1)`` singular triplets of the cells x kept genes matrix, centered and
    scaled implicitly; the scores are ``U d``. For ``"LSI"``: the TF-IDF matrix (the term frequency ``x / s`` of
    every value, ``s`` the sum of the kept values of its cell, as ``log1p(1e5 tf)``, times the inverse document
    frequency ``log(1 + n_cells / n_g)`` of its gene, ``n_g`` the cells with a positive value) and its leading ``k``
    singular triplets (no centering or scaling); the scores are ``U %*% diag(d)``. The truncated SVD is the augmented
    implicitly restarted Lanczos bidiagonalisation of Baglama and Reichel (working dimension ``k + 7``, tolerance
    1e-5, at most 1000 restarts, the random start ``rnorm(n_kept)``; the full SVD for fewer than 6 cells or kept
    genes).

    Parameters
    ----------
    counts : cells x genes matrix
        Raw counts, as for :func:`estimate_size_factors`.
    size_factors : array-like of n_cells floats, SizeFactors or None
        The size factors of the cells (``None``: :func:`estimate_size_factors` with its defaults, as
        ``new_cell_data_set`` computes them, in the same native call and under its memory plan; with
        ``return_details`` they are in ``details["size_factors"]``). A NaN size factor raises ``ValueError``; ``inf``
        is accepted.
    method : str
        ``"PCA"`` (default, the method of the default Monocle 3 pathway) or ``"LSI"`` (latent semantic indexing,
        for chromatin accessibility data; ``scaling`` does not apply).
    num_dim : int
        The number of components (Monocle's default 50).
    norm_method : str
        ``"log"`` (default), ``"size_only"`` or ``"none"``.
    use_genes : sequence of str or int, optional
        The genes to use, in this order (duplicates repeat a gene): names of ``gene_names`` or zero-based column
        indices of the counts.
    pseudo_count : float, optional
        ``None`` (default): 1 for ``"log"`` and 0 for the others. Another value with ``"log"`` (other than 1) or
        ``"size_only"`` (other than 0) makes the normalized matrix dense (``log2(y + p)`` or ``y + p`` in every
        entry, the implicit zeros included), as in Monocle; the PCA of a dense matrix then runs the variant of the
        truncated SVD that Monocle reaches for it (its own products, acceptance and restart rules), and LSI drops the
        TF-IDF values that are 0 again. Both give the bits of the reference. With ``scaling`` a dense PCA matrix that
        has a gene of the same value in every cell (any gene without counts) raises ``ValueError``, where Monocle
        stops with an error. The value must be finite (NaN or infinity raise ``ValueError``; Monocle accepts them and
        its run then ends without kept genes).
    scaling : bool
        PCA: center and scale the genes (Monocle's default ``True``); ``False`` neither centers nor scales.
    gene_names : sequence of str, optional
        The names of the genes (columns of the counts), for names in ``use_genes``.
    device : ``"cpu"`` (default), a CUDA device, ``None`` or ``"auto"``
        As :func:`tenex.pseudotime.steps.umap_embedding`. Every device gives the results of the reference bit for
        bit. ``"cpu"`` runs the native host path on any number of host threads (``torch.get_num_threads()``). A CUDA
        device runs the normalization, the order of the entries by gene and by cell, the gene sums, the column
        statistics (PCA) and the TF-IDF values (LSI) on the GPU, each value in the order of the host path. Each array
        of the truncated SVD (the two compressed forms of the kept matrix and the two bases) lives on the GPU or on
        the host, and the operations on it run there: the Gram-Schmidt passes and the restart products of a basis on
        the GPU run on the GPU, those of a basis on the host as on the host path; a sparse product runs where its
        estimated time, from fixed constants, the shape and the thread setting, is shorter: the products ``A x`` run
        on the GPU for most matrices, and the products ``A^T z`` of a few long genes on the host. When the host memory
        does not hold the arrays that this placement keeps on the host, both compressed forms stay on the GPU as far
        as it holds them (the same bits, only the time changes). The
        norms, inner products and partial sums of the restart products that the reference forms with long
        sequential chains, the small SVD and the control run on the host from copies of the vectors. When the device
        does not hold a stage at once, the stage runs over ranges of cells or of kept genes, and the arrays of the
        SVD that do not fit stay on the host; the same input gives the same bits on every run, on every GPU and for
        every memory plan. The dense normalization path and a matrix of fewer than 6 cells or kept genes run on the
        host (``details["on_device"]`` is then ``False``).
    return_details : bool
        Keep the intermediates in ``details``.

    Returns
    -------
    PrincipalComponents or LatentSemanticIndexing
        By ``method``.

    Raises
    ------
    ValueError
        For an argument outside its range, cells without counts, a size factor that is NaN, fewer than 2 cells or
        kept genes, and kept genes of zero standard deviation with ``scaling`` (PCA; a gene with the same normalized
        value in every cell, for example ``norm_method="none"`` and a constant gene). Monocle 3 does not check the
        last one on its sparse path and returns NaN scores; TENEX names the genes instead. For LSI also where the
        TF-IDF matrix is not finite (a cell whose kept values sum to 0, a kept gene without positive values, negative
        values below the range of ``log1p``), where Monocle returns NaN results, and for ``num_dim=1`` unless the
        singular value lies in [1, 2) (Monocle forms ``diag(d)`` of one value as an identity matrix of size
        ``floor(d)``, and R stops with a dimension error in the matrix product for the other values). Also for a
        ``num_dim`` whose working dimension ``k + 7`` exceeds 17,514 (the workspace of the small SVD of every restart
        is counted in 32-bit integers). A size_factors, use_genes or gene_names given as a sparse tensor (through
        every entry, ``tenex.pseudotime.monocle3`` with ``preprocess_options`` included). On a CUDA device
        ``tenex.pseudotime`` raises its MemoryRefusalError (a ValueError) before any work of the call when the least
        unit of one of its stages that run on the device (one cell or one gene with the vectors of its stage, bounded
        from what is known before the work), or the copies of its results on the device, do not fit the device; a
        call that starts runs to its end.
    MemoryError
        Before any work, when the host memory that is available does not hold the plan of the call (the message states
        both; ``tenex.pseudotime`` HostMemoryError), the largest of its phases with the size factors made in the call:
        on a CUDA device with the arrays that the plans of its stages keep on the host for the room of the device (the
        kept matrix in batches, with smaller batches when the host does not hold the largest one; the forms and the
        bases of the SVD) and the full SVD on the host for fewer than 6 cells or kept genes. Both devices check the
        arguments first, then the host memory, then (on a GPU) the device with the copies of the results, and only then
        make the size factors.
    RuntimeError
        Where Monocle 3 stops with an error in its SVD (the matrix maps the random start vector to numerically zero,
        for example when every cell has the same values).
    """
    # (the array arguments other than the counts are dense: the same refusal through every entry, monocle3 included)
    for value, name in ((size_factors, "size_factors"), (use_genes, "use_genes"), (gene_names, "gene_names")):
        require_strided(value, name)
    method = choice(method, "method", _REDUCTION_METHODS)
    num_dim = integer(num_dim, "num_dim", 1, LARGEST_INTEGER)
    norm_method = choice(norm_method, "norm_method", _NORM_METHODS)
    scaling = flag(scaling, "scaling")
    return_details = flag(return_details, "return_details")
    if pseudo_count is not None:
        pseudo_count = real(pseudo_count, "pseudo_count")
    if gene_names is not None and (isinstance(gene_names, (str, bytes, dict, set, frozenset))
                                   or np.ndim(gene_names) == 0):
        raise TypeError(f"gene_names must be a sequence of names, got {type(gene_names).__name__}")
    target = _resolve(device, counts.source if isinstance(counts, _Counts) else counts, "counts")
    data = counts if isinstance(counts, _Counts) else counts_of(counts)
    genes = None if use_genes is None else _use_genes(use_genes, data.n_genes, gene_names)
    if size_factors is None and data.n_cells > 0:
        # (estimate_size_factors with its defaults runs in the native call, under the plan of the call)
        factors = torch.empty(0, dtype=torch.float64)
    else:
        if size_factors is None:
            factors = np.empty(0)
        elif isinstance(size_factors, SizeFactors):
            factors = size_factors.size_factors
        else:
            factors = size_factors
        if isinstance(factors, torch.Tensor):
            factors = host_array(factors.detach().cpu())
        factors = np.asarray(factors)
        if factors.dtype.kind not in "biuf" or factors.ndim != 1:
            raise TypeError("size_factors must be a one-dimensional array of real numbers (one for each cell)")
        if factors.size != data.n_cells:
            raise ValueError(f"size_factors must contain one value for each of the {data.n_cells} cells")
        factors = torch.from_numpy(np.ascontiguousarray(factors, dtype=np.float64))
    native = ext(target)
    result = native.monocle3_preprocess_native(
        data.row_ptr, data.col, data.value, data.n_genes, factors, _REDUCTION_METHODS.index(method), num_dim,
        _NORM_METHODS.index(norm_method),
        pseudo_count is not None, 0.0 if pseudo_count is None else float(pseudo_count), bool(scaling),
        genes if genes is not None else torch.empty(0, dtype=torch.int64), genes is not None, bool(return_details),
        _device_index(target))
    scores = result.pop("pca")
    svd_v = result.pop("svd_v")
    sdev = result.pop("svd_sdev")
    center = result.pop("svd_center")
    scale = result.pop("svd_scale")
    share = result.pop("prop_var_expl")
    kept = result.pop("genes_kept")
    col_sums = result.pop("col_sums", None)
    row_sums = result.pop("row_sums", None)
    details = {"num_dim": num_dim, "norm_method": norm_method, "pseudo_count": pseudo_count,
               "use_genes": use_genes}
    if method == "LSI":
        details.update({"frequencies": True, "log_scale_tf": True})
    details.update(result)
    details.pop("rng_state", None)
    made = details.pop("size_factors", None)
    if made is not None:
        factors = made
    if return_details:
        # (a copy: the given size factors may share memory with the array of the caller)
        details["size_factors"] = factors if made is not None else factors.clone()
    if method == "LSI":
        return LatentSemanticIndexing(_to(scores, target), _to(svd_v, target), _to(sdev, target),
                                      _to(col_sums, target), _to(row_sums, target), data.n_cells, 100000.0,
                                      _to(kept, target), result["rng_state"], bool(result["converged"]), target,
                                      details)
    return PrincipalComponents(_to(scores, target), _to(svd_v, target), _to(sdev, target), _to(center, target),
                               _to(scale, target), _to(share, target), _to(kept, target), result["rng_state"],
                               bool(result["converged"]), target, details)
