"""Method-independent entry point of ``tenex.pseudotime``.

:func:`run` calls one of the pseudotime functions of this package with an
input taken from NumPy, torch, CuPy (or another DLPack producer) or AnnData
and returns a :class:`PseudotimeResult`. The layer only converts containers,
checks arguments and packages the result: every numerical step runs in the
native call of the selected method, and no value is computed in Python.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
import operator

import numpy as np
import torch

from tenex._dtype import FLOAT_DTYPES
from tenex._dtype import resolve_dtype
from tenex._dtype import output_precision
from tenex.pseudotime._arguments import CellIndexError
from tenex.pseudotime._arguments import choice
from tenex.pseudotime._arguments import device as device_argument
from tenex.pseudotime._arguments import host_array
from tenex.pseudotime._arguments import require_strided
from tenex.pseudotime._arguments import resolved
from tenex._memory_plan import retries_out_of_memory

METHODS = ("dpt", "paga", "slingshot", "monocle3")

# Lineage membership of every method (also stored in PseudotimeResult.details).
_MEMBERSHIP = {
    "dpt": "every cell",
    "paga": "every cell",
    "monocle3": "every cell",
    "slingshot": "cells whose curve weight for the lineage is greater than zero",
    "custom": ("every cell, or the cells whose weight for the lineage is greater than "
               "zero when weights are given"),
}


# ---------------------------------------------------------------------------
# Input adapters
# ---------------------------------------------------------------------------

def _is_anndata(value) -> bool:
    """True for an AnnData object (checked without importing anndata)."""
    module = type(value).__module__ or ""
    return module.split(".")[0] == "anndata" and hasattr(value, "obsm") and hasattr(value, "obs")


def _is_auto(device) -> bool:
    return isinstance(device, str) and device.strip().lower() == "auto"


def _resolve_device(device) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, str) and device.strip().lower() == "auto":
        return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    resolved = device_argument(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def _to_device(tensor: torch.Tensor, device: torch.device | None, name: str, *, dtype=None) -> torch.Tensor:
    """Move once to an explicitly requested device; CUDA-to-CUDA moves are refused."""
    if device is None or tensor.device == device:
        return tensor if dtype is None else tensor.to(dtype=dtype)
    if tensor.device.type == "cuda" and device.type == "cuda":
        raise ValueError(
            f"{name} is on {tensor.device} but device={device} was requested. TENEX does "
            "not copy between GPUs. Move the input to the requested GPU first")
    return tensor.to(device=device, dtype=dtype)


def as_tensor(value, *, device=None, name: str = "data", dtype=None) -> torch.Tensor:
    """A torch tensor that shares the memory of ``value`` where possible.

    NumPy arrays and torch tensors keep their storage (a NumPy array with a
    negative stride is copied once, with the same values), CuPy arrays and other
    DLPack producers are imported without a copy, pandas objects are read
    through ``to_numpy()``. ``device=None`` keeps the device of the input
    (NumPy: CPU); an explicit device moves the input once. The dtype is
    changed only when ``dtype`` (a torch dtype) is given. A torch tensor of a
    sparse or another non-strided layout raises ``ValueError``.
    """
    resolved = _resolve_device(device)
    if isinstance(value, torch.Tensor):
        require_strided(value, name)
        tensor = value
    elif isinstance(value, np.ndarray):
        if value.dtype == object:
            raise TypeError(f"{name} must be numeric, got an object array")
        if any(stride < 0 for stride in value.strides):
            value = np.ascontiguousarray(value)
        tensor = torch.from_numpy(value if value.flags.writeable else value.copy())
    elif hasattr(value, "tocsr") and hasattr(value, "nnz"):
        raise TypeError(f"{name} must be a dense array (sparse matrices are not accepted)")
    elif hasattr(value, "to_numpy") and not hasattr(value, "__dlpack__"):
        return as_tensor(value.to_numpy(), device=device, name=name, dtype=dtype)
    elif hasattr(value, "__dlpack__"):
        tensor = torch.from_dlpack(value)
    elif hasattr(value, "__cuda_array_interface__"):
        tensor = torch.as_tensor(value)  # on the GPU of its memory, without a copy
    else:
        array = np.asarray(value)
        if array.dtype == object:
            raise TypeError(f"{name} must be numeric")
        tensor = torch.from_numpy(array)
    if _is_auto(device) and tensor.device.type == "cuda":
        resolved = tensor.device  # "auto" keeps a CUDA input on its GPU
    return _to_device(tensor, resolved, name, dtype=dtype)


def _clusters(value):
    """Cluster labels in a container the pseudotime functions accept."""
    if value is None or isinstance(value, (np.ndarray, torch.Tensor, list, tuple)):
        return value
    if hasattr(value, "cat") or (hasattr(value, "codes") and hasattr(value, "categories")):
        return value  # pandas Categorical or Series: the methods read the codes
    if hasattr(value, "to_numpy") and not hasattr(value, "__dlpack__"):
        return value
    if hasattr(value, "__dlpack__") or hasattr(value, "__cuda_array_interface__"):
        return as_tensor(value, name="clusters")
    return value


def _root_index(root, n_cells: int, names, method: str) -> int:
    if root is None:
        raise ValueError(f"{method} needs a root cell (root=<cell index or name>)")
    if isinstance(root, (bool, np.bool_)):
        raise TypeError("root must be a cell index or a cell name")
    if isinstance(root, str):
        if names is None:
            raise TypeError("a root cell name needs AnnData input. Pass the cell index")
        location = names.get_loc(root)
        if not isinstance(location, (int, np.integer)):
            raise ValueError(f"cell name {root!r} is not unique")
        return int(location)
    if isinstance(root, torch.Tensor):
        if root.numel() != 1:
            raise ValueError("root must be one cell")
        root = root.item()
    try:
        index = operator.index(root)
    except TypeError as error:
        raise TypeError("root must be a cell index or a cell name") from error
    if not 0 <= index < n_cells:
        raise CellIndexError(f"root {index} is outside the {n_cells} cells")
    return int(index)


def _root_cells(root, n_cells: int, names) -> list[int]:
    if isinstance(root, (str, bool, np.bool_, int, np.integer)) or (
            isinstance(root, torch.Tensor) and root.numel() == 1):
        return [_root_index(root, n_cells, names, "monocle3")]
    if root is None:
        raise ValueError("monocle3 needs root cells (root=<index, name or sequence>)")
    values = root.tolist() if isinstance(root, (np.ndarray, torch.Tensor)) else list(root)
    return [_root_index(value, n_cells, names, "monocle3") for value in values]


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PseudotimeResult:
    """Pseudotime of one method with its lineages.

    Attributes
    ----------
    method : str
        ``"dpt"``, ``"paga"``, ``"slingshot"``, ``"monocle3"`` or
        ``"custom"`` for a result built from given values.
    pseudotime : torch.Tensor
        Shape ``(n_cells,)``, or ``(n_cells, n_lineages)`` for Slingshot
        (``NaN`` outside a lineage). float32 or float64, on ``device``.
    weights : torch.Tensor or None
        Shape ``(n_cells, n_lineages)`` when the method defines lineage
        weights: Slingshot curve weights. ``None`` otherwise.
    lineages : tuple of str
        Lineage names: ``("all",)`` for single-lineage methods,
        ``"Lineage1"``, ... for Slingshot.
    device : torch.device
        Device of ``pseudotime`` and ``weights``.
    details : dict
        Method outputs beyond the pseudotime (see :func:`run`) and
        ``"lineage_membership"``, the rule of :meth:`lineage_mask`.

    Notes
    -----
    Lineage membership is defined for each method:

    - DPT, PAGA, Monocle 3 (single lineage): every cell. Cells with an
      infinite pseudotime (cells that the root does not reach: another
      connected component, or a Monocle 3 partition without a root cell)
      stay in the lineage and come last in :meth:`order`.
    - Slingshot: cells whose curve weight for the lineage is greater than
      zero (the cells with a finite lineage pseudotime).

    The cell order (:meth:`order` and :func:`tenex.trajectory_grn`) follows
    the rule of :func:`tenex.load_scrna`: a cell of the lineage with a NaN
    pseudotime has no place in it and raises ``ValueError``, and cells with an
    infinite pseudotime come last with a ``UserWarning``, since a time series
    in that order puts them after the last reachable cell. To leave them out,
    pass the cells with a finite pseudotime
    (``torch.isfinite(result.lineage_pseudotime())``).
    """

    method: str
    pseudotime: torch.Tensor
    weights: torch.Tensor | None = None
    lineages: tuple[str, ...] = ()
    device: torch.device | None = None
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.method, str):
            raise TypeError(f"method must be a string, got {type(self.method).__name__}")
        if self.method not in METHODS + ("custom",):
            raise ValueError("method must be one of " + ", ".join(
                repr(name) for name in METHODS + ("custom",)) + f", got {self.method!r}")
        if self.details is not None and not isinstance(self.details, Mapping):
            raise TypeError(f"details must be a dict, got {type(self.details).__name__}")
        if isinstance(self.lineages, (str, bytes)):
            raise TypeError("lineages must be a sequence of lineage names, got a string")
        names = tuple(self.lineages)
        if not all(isinstance(name, str) for name in names):
            raise TypeError("lineages must be a sequence of lineage names (strings)")
        object.__setattr__(self, "lineages", names)
        pseudotime = self.pseudotime
        if not isinstance(pseudotime, torch.Tensor):
            if isinstance(pseudotime, (str, bytes, dict)) or np.ndim(pseudotime) == 0:
                raise TypeError("pseudotime must be a tensor or an array, got "
                                f"{type(pseudotime).__name__}")
            pseudotime = as_tensor(pseudotime, name="pseudotime")
            object.__setattr__(self, "pseudotime", pseudotime)
        require_strided(pseudotime, "pseudotime")
        pseudotime = resolved(pseudotime)  # a lazy negated or conjugated view: its values
        object.__setattr__(self, "pseudotime", pseudotime)
        if pseudotime.ndim not in (1, 2):
            raise ValueError("pseudotime must have shape (n_cells,) or (n_cells, n_lineages)")
        if pseudotime.dtype not in (torch.float32, torch.float64):
            raise TypeError("pseudotime must be float32 or float64")
        n_cells = int(pseudotime.shape[0])
        weights = self.weights
        if weights is not None:
            if not isinstance(weights, torch.Tensor):
                weights = as_tensor(weights, name="weights")
                object.__setattr__(self, "weights", weights)
            require_strided(weights, "weights")
            weights = resolved(weights)
            object.__setattr__(self, "weights", weights)
            if weights.ndim != 2 or int(weights.shape[0]) != n_cells:
                raise ValueError("weights must have shape (n_cells, n_lineages)")
            if weights.dtype not in (torch.bool, torch.float32, torch.float64):
                raise TypeError("weights must be boolean, float32 or float64")
            if weights.device != pseudotime.device:
                raise ValueError("weights and pseudotime must be on the same device")
            if pseudotime.ndim == 2 and weights.shape[1] != pseudotime.shape[1]:
                raise ValueError("weights and pseudotime must have the same number of lineages")
        if pseudotime.ndim == 2:
            n_lineages = int(pseudotime.shape[1])
        elif weights is not None:
            n_lineages = int(weights.shape[1])
        else:
            n_lineages = 1
        lineages = tuple(str(name) for name in self.lineages)
        if not lineages and n_lineages:
            lineages = ("all",) if pseudotime.ndim == 1 and weights is None else tuple(
                f"lineage{index + 1}" for index in range(n_lineages))
        if len(lineages) != n_lineages:
            raise ValueError(f"lineages must name {n_lineages} lineages, got {len(lineages)}")
        if len(set(lineages)) != len(lineages):
            raise ValueError("lineage names must be unique")
        object.__setattr__(self, "lineages", lineages)
        if self.device is not None:
            requested = device_argument(self.device, available=False)
            if (requested.type == "cuda" and requested.index is None
                    and pseudotime.device.type == "cuda"):
                # A CUDA device without an index is the current GPU, as in run.
                requested = torch.device("cuda", torch.cuda.current_device())
            if requested.type != pseudotime.device.type or (
                    requested.type == "cuda" and requested.index != pseudotime.device.index):
                raise ValueError(f"device must be the device of pseudotime ({pseudotime.device}), "
                                 f"got {requested}")
        object.__setattr__(self, "device", pseudotime.device)
        details = dict(self.details or {})
        details.setdefault("lineage_membership", _MEMBERSHIP.get(self.method, _MEMBERSHIP["custom"]))
        object.__setattr__(self, "details", details)

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return int(self.pseudotime.shape[0])

    @property
    def n_lineages(self) -> int:
        """Number of lineages (``len(lineages)``)."""
        return len(self.lineages)

    def lineage_index(self, lineage=None) -> int | None:
        """Position of a lineage given by position or name.

        ``None`` selects the only lineage, or no lineage (every cell) for a
        one-dimensional pseudotime. A two-dimensional pseudotime with several
        lineages needs an explicit lineage.
        """
        if lineage is None:
            if self.pseudotime.ndim == 1:
                return None
            if self.n_lineages == 1:
                return 0
            raise ValueError(
                f"this {self.method} result has {self.n_lineages} lineages "
                f"{list(self.lineages)}, so select one with lineage=<position or name>")
        if isinstance(lineage, (bool, np.bool_)):
            raise TypeError("lineage must be a position or a lineage name")
        if isinstance(lineage, str):
            try:
                return self.lineages.index(lineage)
            except ValueError:
                raise KeyError(
                    f"unknown lineage {lineage!r}, the lineages are {list(self.lineages)}") from None
        try:
            index = operator.index(lineage)
        except TypeError as error:
            raise TypeError("lineage must be a position or a lineage name") from error
        if not 0 <= index < self.n_lineages:
            raise IndexError(
                f"lineage {index} is outside the {self.n_lineages} lineages {list(self.lineages)}")
        return int(index)

    def lineage_pseudotime(self, lineage=None) -> torch.Tensor:
        """Pseudotime vector of a lineage (a view, no copy)."""
        index = self.lineage_index(lineage)
        if self.pseudotime.ndim == 1:
            return self.pseudotime
        return self.pseudotime[:, index]

    def _selector(self, lineage=None, *, check_order: bool = True):
        """(pseudotime vector, selector vector or None) of a lineage, both views. With ``check_order``, the rule of
        the cell order of the lineage (order, trajectory_grn): ValueError for a cell of the lineage with a NaN
        pseudotime, a warning for cells with an infinite pseudotime, which come last."""
        index = self.lineage_index(lineage)
        pseudotime = self.pseudotime if self.pseudotime.ndim == 1 else self.pseudotime[:, index]
        selector = None if self.weights is None or index is None else self.weights[:, index]
        if check_order:
            _check_order_cells(self, pseudotime, selector, lineage)
        return pseudotime, selector

    def lineage_mask(self, lineage=None) -> torch.Tensor:
        """Boolean membership of every cell in a lineage, on ``device``.

        The rule depends on the method (see the class notes): weight greater
        than zero for Slingshot, every cell otherwise.
        """
        _, selector = self._selector(lineage, check_order=False)
        if selector is None:
            return torch.ones(self.n_cells, dtype=torch.bool, device=self.pseudotime.device)
        if selector.dtype == torch.bool:
            return selector.clone()
        return selector > 0

    def order(self, lineage=None) -> torch.Tensor:
        """Cell indices of a lineage in pseudotime order (int64, on ``device``).

        The pseudotime is rounded to float32 first. The cells of the lineage
        are then sorted in ascending order with a stable sort: cells with equal
        values keep their cell order (``-0`` equals ``+0``), and infinite
        values come last. This is the order that :func:`tenex.load_scrna`
        produces for the same pseudotime and lineage
        (``numpy.argsort(kind="stable")``). The order is computed by the
        native extension on the device of the result. As in
        :func:`tenex.load_scrna`, a cell of the lineage with a NaN pseudotime
        raises ``ValueError``, and cells with an infinite pseudotime (cells
        that the root does not reach) give a ``UserWarning``: they come last,
        after the last reachable cell.
        """
        pseudotime, selector = self._selector(lineage)
        if pseudotime.device.type == "cpu":
            from tenex.pseudotime._ext import ext
            return ext("cpu").order_cells(pseudotime, selector)
        return _native_pipeline().order_cells(pseudotime, selector)

    def to_torch(self) -> dict[str, torch.Tensor | None]:
        """Zero-copy PyTorch tensor views on ``device``."""
        return {"pseudotime": self.pseudotime, "weights": self.weights}

    def to_cupy(self) -> dict:
        """Zero-copy CuPy views via DLPack (CUDA only)."""
        from tenex._result import tensor_to_cupy

        return {
            "pseudotime": tensor_to_cupy(self.pseudotime),
            "weights": None if self.weights is None else tensor_to_cupy(self.weights),
        }

    def __dlpack__(self, *args, **kwargs):
        return self.pseudotime.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        return self.pseudotime.__dlpack_device__()

    def to(self, device) -> "PseudotimeResult":
        """Return a new :class:`PseudotimeResult` on ``device``."""
        from dataclasses import replace

        target = _resolve_device(device)
        if target is None or target == self.device:
            return self
        return replace(
            self,
            pseudotime=self.pseudotime.detach().to(device=target),
            weights=None if self.weights is None else self.weights.detach().to(device=target),
            device=target,
        )

    def cpu(self) -> "PseudotimeResult":
        """Return a new :class:`PseudotimeResult` on CPU."""
        return self.to("cpu")

    def to_numpy(self, *, dtype=None, output_dtype=None) -> dict:
        """Host copies: ``{"pseudotime", "weights", "lineages"}`` (weights may be None). A tensor
        with the negative or conjugate bit set (a lazy view) gives the values it stands for. ``dtype`` / ``output_dtype``
        ('float16', 'float32' or 'float64', or a NumPy, PyTorch or CuPy dtype; None keeps the dtype) sets the type of
        the floating values; boolean lineage memberships keep their dtype."""
        precision = output_precision(dtype if dtype is not None else output_dtype)

        def export(tensor):
            if tensor is None:
                return None
            values = host_array(tensor.cpu())
            if precision is None or values.dtype.kind != "f":
                return values
            return values.astype(precision, copy=False)

        return {"pseudotime": export(self.pseudotime),
                "weights": export(self.weights),
                "lineages": list(self.lineages)}

    def write_to_anndata(self, adata, key_added: str = "tenex_pseudotime") -> None:
        """Write the result into ``adata`` (in place).

        A one-dimensional pseudotime goes to ``adata.obs[key_added]``, a
        lineage pseudotime to ``adata.obs[f"{key_added}_{lineage}"]`` and the
        lineage weights to ``adata.obs[f"{key_added}_weight_{lineage}"]``.
        ``adata.uns[key_added]`` records the method, the lineages, the column
        names, the device and the lineage membership rule.
        """
        if not hasattr(adata, "obs") or not hasattr(adata, "uns"):
            raise TypeError("adata must be an AnnData object")
        if int(adata.n_obs) != self.n_cells:
            raise ValueError(f"adata has {adata.n_obs} cells, the result {self.n_cells}")
        values = self.to_numpy()
        pseudotime_columns = []
        if values["pseudotime"].ndim == 1:
            adata.obs[key_added] = values["pseudotime"]
            pseudotime_columns.append(key_added)
        else:
            for index, name in enumerate(self.lineages):
                column = f"{key_added}_{name}"
                adata.obs[column] = values["pseudotime"][:, index]
                pseudotime_columns.append(column)
        weight_columns = []
        if values["weights"] is not None:
            for index, name in enumerate(self.lineages):
                column = f"{key_added}_weight_{name}"
                adata.obs[column] = values["weights"][:, index]
                weight_columns.append(column)
        adata.uns[key_added] = {
            "method": self.method,
            "lineages": list(self.lineages),
            "pseudotime_columns": pseudotime_columns,
            "weight_columns": weight_columns,
            "device": str(self.device),
            "lineage_membership": str(self.details["lineage_membership"]),
        }


def _check_order_cells(result, pseudotime: torch.Tensor, selector, lineage) -> None:
    """The rule of a cell order (order, trajectory_grn, as tenex.load_scrna): a cell of the lineage (every cell, or
    those of the selector) with a NaN pseudotime has no place in the order and raises ``ValueError``; cells with an
    infinite pseudotime (cells that the root does not reach) come last, with a ``UserWarning``, since a time series in
    that order places them at its end. The result is not changed."""
    member = None if selector is None else (selector if selector.dtype == torch.bool else selector > 0)
    nan = torch.isnan(pseudotime)
    infinite = torch.isinf(pseudotime)
    if member is not None:
        nan = nan & member
        infinite = infinite & member
    name = lineage if lineage is not None else (result.lineages[0] if result.lineages else "all")
    # Both counts in one tensor: one read from the device of the result.
    missing, count = torch.stack((nan.sum(), infinite.sum())).tolist()
    if missing:
        raise ValueError(f"{missing} cells of lineage {name!r} of this {result.method} result have a NaN pseudotime, "
                         "which has no place in the pseudotime order. Leave these cells out of the lineage (weights) "
                         "or give them a pseudotime")
    if count:
        from tenex._warnings import warn
        warn(f"{count} cells of lineage {name!r} of this {result.method} result have an infinite pseudotime (cells "
             "that the root does not reach: another connected component, or a partition without a root cell). They "
             "come last in the cell order, after the last reachable cell, so a time series in this order places them "
             "at its end. Pass the cells with a finite pseudotime (torch.isfinite(result.lineage_pseudotime())) to "
             "leave them out", UserWarning)


def _native_pipeline():
    from tenex.pseudotime._ext import import_checked
    try:
        native_pipeline = import_checked("native_pipeline")
    except ImportError as error:
        raise RuntimeError(
            "the cell order needs the TENEX native pipeline extension "
            "(tenex._ext.native_pipeline), which this installation lacks. Install "
            "the CUDA wheel or rebuild TENEX from the current source tree") from error
    if not hasattr(native_pipeline, "order_cells"):
        raise RuntimeError(
            "the installed native pipeline extension lacks order_cells. Rebuild TENEX "
            "from the current source tree")
    return native_pipeline


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_RESERVED = {
    "output": "run returns torch tensors (output='torch')",
    "return_result": "run selects the structured Slingshot result itself",
}


@retries_out_of_memory
def run(method: str, data, *, root=None, clusters=None, device=None,
        basis: str | None = None, cluster_key: str | None = None,
        input_dtype=None,
        **options) -> PseudotimeResult:
    """Run a pseudotime method on any supported input.

    Parameters
    ----------
    method : {"dpt", "paga", "slingshot", "monocle3"}
        The method. ``"dpt"`` calls :func:`dpt`, ``"paga"`` :func:`paga`,
        ``"slingshot"`` :func:`slingshot` and ``"monocle3"`` :func:`monocle3`
        (the exact path on the CPU, its main results on a GPU).
    data : array-like or AnnData
        The cell-by-component representation: a NumPy array, a torch tensor
        (CPU or CUDA), a CuPy array or another DLPack producer (imported
        without a copy), or an AnnData object, whose ``obsm[basis]`` is used.
    root : int, str or sequence, optional
        Root cell for DPT and PAGA, root cells for
        Monocle 3. A cell index, or an ``obs_names`` entry for AnnData input.
        Slingshot takes ``start_cluster`` in ``options`` instead.
    clusters : array-like, optional
        Cluster labels for PAGA, Slingshot and Monocle 3. For AnnData input,
        ``cluster_key`` names the ``obs`` column instead. Monocle 3 without
        clusters (and partitions) runs ``cluster_cells`` first, and from
        principal components (more than 2 columns) the UMAP step before it
        (:func:`tenex.pseudotime.monocle3`). Monocle 3 with clusters also
        needs their partitions (``partitions=`` in ``options``, for example
        ``partitions=adata.obs["partition"]``) unless ``use_partition=False``
        is given: clusters alone raise ``ValueError`` before any computation.
    device : str or torch.device, optional
        ``None`` uses the device of the input (CPU for NumPy and AnnData with
        NumPy arrays). An explicit device moves the input once. An input on
        another GPU is rejected. A method that does not support the device
        raises an error; no other device is tried. The device is checked as
        in :func:`dpt` (a CUDA device without an index is the current GPU).
    basis : str, optional
        AnnData only: the ``obsm`` key of the representation. Default
        ``"X_pca"``, and ``"X_umap"`` for Monocle 3, which learns its graph on
        the UMAP coordinates (``"X_pca"`` when the object has no ``"X_umap"``:
        the UMAP step of Monocle 3 then runs first).
    cluster_key : str, optional
        AnnData only: the ``obs`` column with the cluster labels.
    input_dtype : dtype, optional
        Store the representation in float32 or float64 before the method
        runs: a name ("float32", "float64" and their aliases), or a NumPy,
        PyTorch or CuPy dtype. By default the representation keeps its input
        dtype. Each method uses its own precision for reductions and solvers.
        Monocle 3 requires float64 UMAP coordinates, and accepts float32 too
        for principal components, from which its UMAP step runs first (more
        than 2 columns, or ``reduce_dimension=True``). Another value raises
        ``ValueError`` naming the accepted dtypes.
    **options
        Keyword arguments of the method function. For AnnData input,
        ``cell_names`` of Monocle 3 default to ``obs_names``.
        ``return_details=True`` (DPT, PAGA, Monocle 3) stores the detail
        outputs in ``details``.

    Returns
    -------
    PseudotimeResult
        ``details`` holds: DPT and PAGA, ``root`` and the detail outputs when
        requested; Slingshot, the :class:`SlingshotResult` under ``"slingshot"`` and the
        cluster path of every lineage under ``"lineage_clusters"``; Monocle
        3, ``root_cells`` and the detail outputs when requested.

    Examples
    --------
    >>> import tenex as tnx
    >>> result = tnx.pseudotime.run("dpt", pca, root=0, device="cuda")
    >>> order = result.order()                       # cell indices on the GPU
    >>> sling = tnx.pseudotime.run("slingshot", pca[:, :10], clusters=labels,
    ...                            start_cluster=2, device="cuda")
    >>> mask = sling.lineage_mask("Lineage1")
    """
    choice(method, "method", METHODS)
    for name, value in (("basis", basis), ("cluster_key", cluster_key)):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if "output" in options and not isinstance(options["output"], str):
        raise TypeError(f"output must be a string, got {type(options['output']).__name__}")
    for name, reason in _RESERVED.items():
        if name in options and not (name == "output" and options[name] == "torch"):
            raise ValueError(f"{name} is not accepted here: {reason}")
    options.pop("output", None)
    names = None
    if _is_anndata(data):
        adata = data
        # (Monocle 3: the UMAP coordinates, or the principal components when the object has none, from which
        # the UMAP step runs first)
        key = basis or ("X_umap" if method == "monocle3" and "X_umap" in adata.obsm else "X_pca")
        if key not in adata.obsm:
            raise KeyError(f"adata.obsm has no {key!r}. Pass basis=<obsm key>")
        names = adata.obs_names
        representation = adata.obsm[key]
        if cluster_key is not None:
            if clusters is not None:
                raise ValueError("pass clusters or cluster_key, not both")
            if cluster_key not in adata.obs:
                raise KeyError(f"adata.obs has no column {cluster_key!r}")
            clusters = adata.obs[cluster_key]
        if method == "monocle3" and "cell_names" not in options:
            options["cell_names"] = list(map(str, names))
    else:
        if basis is not None or cluster_key is not None:
            raise ValueError("basis and cluster_key apply to AnnData input only")
        representation = data
    if isinstance(clusters, str):
        raise TypeError("clusters must be labels. For AnnData use cluster_key=<obs column>")

    resolved = _resolve_device(device)
    # The data stays where it is: the method moves it to the device after its own argument checks,
    # so a refused call does no device work. A move from one GPU to another is refused here.
    embedding = as_tensor(representation, name="data")
    if input_dtype is not None:
        # (Monocle 3 learns its graph on float64 UMAP coordinates; its UMAP step, which runs first from principal
        # components, takes float32 too)
        reduce = options.get("reduce_dimension") if method == "monocle3" else None
        umap_step = method == "monocle3" and (bool(reduce) if isinstance(reduce, (bool, np.bool_)) else (
            embedding.ndim == 2 and int(embedding.shape[1]) != 2))
        precision = resolve_dtype(
            input_dtype, name="input_dtype",
            allowed=("float64",) if method == "monocle3" and not umap_step else ("float32", "float64"))
        embedding = _to_device(embedding, None, "data", dtype=FLOAT_DTYPES[precision])
    if _is_auto(device) and embedding.device.type == "cuda":
        resolved = embedding.device  # "auto" keeps a CUDA input on its GPU
    if resolved is not None and embedding.device.type == "cuda" and resolved.type == "cuda":
        _to_device(embedding, resolved, "data")
    if embedding.ndim != 2:
        raise ValueError("data must be a two-dimensional cell-by-component matrix")
    target = embedding.device if resolved is None else resolved
    n_cells = int(embedding.shape[0])
    if clusters is not None and method == "dpt":
        raise ValueError(f"{method} does not use clusters")
    clusters = _clusters(clusters)

    from tenex import pseudotime as tp

    if method == "dpt":
        index = _root_index(root, n_cells, names, method)
        value = tp.dpt(embedding, index, device=target, **options)
        pseudotime, details = value if isinstance(value, tuple) else (value, {})
        return PseudotimeResult("dpt", pseudotime, None, ("all",), target,
                                {**details, "root": index})
    if method == "paga":
        if clusters is None:
            raise ValueError("paga needs clusters (clusters= or cluster_key=)")
        index = _root_index(root, n_cells, names, method)
        value = tp.paga(embedding, clusters, index, device=target, **options)
        pseudotime, details = value if isinstance(value, tuple) else (value, {})
        return PseudotimeResult("paga", pseudotime, None, ("all",), target,
                                {**details, "root": index})
    if method == "slingshot":
        if root is not None:
            raise ValueError("slingshot has no root cell. Pass start_cluster=<cluster label>")
        for name in ("return_details",):
            if name in options:
                raise ValueError(f"{name} is not accepted here: run returns the structured result")
        arguments = (embedding,) if clusters is None else (embedding, clusters)
        result = tp.slingshot(*arguments, device=target, return_result=True, **options)
        lineage_names = tuple(f"Lineage{index + 1}" for index in range(len(result.lineages)))
        details = {"slingshot": result, "lineage_clusters": result.lineages}
        return PseudotimeResult("slingshot", result.pseudotime, result.weights, lineage_names,
                                target, details)
    # monocle3 (without clusters, cluster_cells runs first; from principal components, the UMAP step)
    root_cells = _root_cells(root, n_cells, names)
    value = tp.monocle3(embedding, root_cells, clusters=clusters, device=target, **options)
    pseudotime, details = value if isinstance(value, tuple) else (value, {})
    return PseudotimeResult("monocle3", pseudotime, None, ("all",), target,
                            {**details, "root_cells": root_cells})
