"""Native Slingshot trajectory inference.

The Python boundary validates inputs and encodes arbitrary cluster labels. The
minimum spanning tree, lineage construction, simultaneous principal-curve
iterations, projections, and pseudotime calculation execute in one C++ call.
Cell-scale tensors remain on the selected device throughout that call.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import operator
import math
import os
import struct

import numpy as np
import torch

from tenex.pseudotime._arguments import all_finite
from tenex.pseudotime._arguments import choice
from tenex.pseudotime._arguments import default_device
from tenex.pseudotime._arguments import flag
from tenex.pseudotime._arguments import gpu_array
from tenex.pseudotime._arguments import host_array
from tenex.pseudotime._arguments import host_cast
from tenex.pseudotime._arguments import host_coordinates
from tenex.pseudotime._arguments import input_device
from tenex.pseudotime._arguments import label_dtype_error
from tenex.pseudotime._arguments import require_cupy_device
from tenex.pseudotime._arguments import require_label_dtype
from tenex.pseudotime._arguments import require_real_dtype
from tenex.pseudotime._arguments import type_name
from tenex.pseudotime._ext import ext
from tenex.pseudotime._slingshot_messages import curve_messages
from tenex._warnings import warn


class _OmittedClusters:
    def __repr__(self) -> str:
        return "<omitted>"


_OMITTED_CLUSTERS = _OmittedClusters()

# Number of values of a shrinkage profile (the regular grid of the curve stage).
SHRINKAGE_PROFILE_POINTS = 512


def _shrinkage_profile(profile):
    """Survival values of the shrinkage profile for the native call and their record.

    None selects the computed profile (an empty tensor, recorded as ``"computed"``).
    Supplied values: a one-dimensional array-like of 512 real numbers or the path of a
    ``.npy`` file holding them; finite, in [0, 1] and non-increasing. They are converted to
    float64 and recorded as ``"sha256:"`` and the SHA-256 of their little-endian bytes.
    """
    if profile is None:
        return torch.empty(0, dtype=torch.float64), "computed"
    if isinstance(profile, (str, bytes, os.PathLike)):
        path = os.fsdecode(profile)
        if not path.endswith(".npy"):
            raise ValueError("shrinkage_profile path must name a .npy file")
        try:
            values = np.load(path, allow_pickle=False)
        except (ValueError, EOFError) as error:
            raise ValueError(
                f"shrinkage_profile file does not hold one array in the .npy format: {path}"
            ) from error
        if not isinstance(values, np.ndarray):
            close = getattr(values, "close", None)
            if callable(close):
                close()
            raise ValueError(
                f"shrinkage_profile file does not hold one array in the .npy format: {path}")
    elif isinstance(profile, torch.Tensor):
        values = host_array(profile.cpu())
    else:
        values = np.asarray(profile)
    if values.ndim == 0:
        raise TypeError("shrinkage_profile must be None, a sequence of 512 real numbers or the "
                        f"path of a .npy file, got {type(profile).__name__}")
    if values.dtype.kind not in "fiu":
        raise TypeError("shrinkage_profile must hold real numbers")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] != SHRINKAGE_PROFILE_POINTS:
        raise ValueError(
            f"shrinkage_profile must be one-dimensional with {SHRINKAGE_PROFILE_POINTS} values")
    if not np.isfinite(values).all():
        raise ValueError("shrinkage_profile values must be finite")
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError("shrinkage_profile values must lie in [0, 1]")
    if (values[1:] > values[:-1]).any():
        raise ValueError("shrinkage_profile values must not increase")
    values = np.ascontiguousarray(values, dtype="<f8")
    record = "sha256:" + hashlib.sha256(values.tobytes()).hexdigest()
    return torch.from_numpy(values.copy()), record


def _coordinates(data, device) -> torch.Tensor:
    """data as a tensor on the device (``None``: where it is, a NumPy array on the CPU).

    float32 and float64 tensors and arrays keep their dtype, other real types become float64.
    An object with a ``to_numpy`` method (a data frame) is taken through the array that the
    method returns. Nested Python sequences whose numbers NumPy reads as float64 (Python
    floats, alone or mixed with integers) become float64, so their values are the ones a
    float64 array of the same numbers has.
    """
    if not isinstance(data, (torch.Tensor, np.ndarray)):
        to_numpy = getattr(data, "to_numpy", None)
        if callable(to_numpy):
            data = to_numpy()
        elif not isinstance(data, (list, tuple)) and not any(
                hasattr(data, name) for name in ("__array__", "__dlpack__",
                                              "__cuda_array_interface__")):
            raise TypeError("data must be a tensor, an array, nested sequences of numbers or a data "
                            f"frame, got {type(data).__name__}")
        elif isinstance(data, (list, tuple)):
            try:
                values = np.asarray(data)
            except (TypeError, ValueError, RuntimeError):
                values = None
            if isinstance(values, np.ndarray) and values.dtype == np.float64:
                data = values
    if isinstance(data, np.ndarray) and data.dtype.kind not in "biufc":
        raise TypeError(
            f"data must hold real numbers, got an array of dtype {data.dtype}")
    x = torch.as_tensor(_without_negative_strides(data))
    require_real_dtype(x, "data")
    # Integer, boolean and float16 coordinates become float64, which holds every such value
    # exactly up to 2^53 in magnitude, so they give the bits of a float64 array of the same
    # values.
    if not torch.is_complex(x) and x.device.type == "cpu" and x.layout == torch.strided:
        # Converted and made contiguous by NumPy on the calling thread (no thread pool of the host).
        x = host_coordinates(
            x, "integer coordinates above 2^53 in magnitude have no exact float64 value. "
               "Pass float64 coordinates")
        return x if device is None else x.to(device)
    if not torch.is_complex(x) and x.dtype not in {torch.float32, torch.float64}:
        values = x.to(torch.float64)
        if not torch.is_floating_point(x) and x.dtype != torch.bool:
            large = values.abs() >= 2.0**53
            if bool(large.any()) and [int(v) for v in x[large].tolist()] != [
                    int(v) for v in values[large].tolist()]:
                raise ValueError(
                    "integer coordinates above 2^53 in magnitude have no exact float64 value. "
                    "Pass float64 coordinates")
        x = values
    if not torch.is_complex(x):
        x = x.resolve_neg()  # a tensor on a GPU with the negative bit set (a lazy view): its values
    return x if device is None else x.to(device)


def _without_negative_strides(values):
    """A NumPy array with a negative stride as a contiguous copy (the same values), which a
    tensor can share. Every other object is returned as it is."""
    if isinstance(values, np.ndarray) and any(stride < 0 for stride in values.strides):
        return np.ascontiguousarray(values)
    return values


def _real_number(value, message: str) -> float:
    """A float from a real number. Text and booleans are not numbers here, also when text spells
    one. An integer beyond the binary64 range gives an infinity of its sign, which the range
    checks of the callers refuse with ``ValueError``."""
    if isinstance(value, (str, bytes, bytearray, bool, np.bool_)) or (
            isinstance(value, (np.ndarray, torch.Tensor)) and value.ndim != 0):
        raise TypeError(message)
    try:
        return float(value)
    except OverflowError as error:
        # (an integer beyond the binary64 range: infinite, so the range check of the caller raises ValueError)
        try:
            return math.inf if value > 0 else -math.inf
        except TypeError:
            raise TypeError(message) from error
    except (TypeError, ValueError) as error:
        raise TypeError(message) from error


# The integer options of the native call are 64-bit signed integers.
_LARGEST_NATIVE_INTEGER = 2**63 - 1


@dataclass(frozen=True)
class SlingshotCurveResult:
    """One fitted lineage curve (curve points s, cell order and values of each cell)."""

    s: object
    order: object
    pseudotime: object
    weight: object
    squared_distance: object


@dataclass(frozen=True)
class SlingshotMSTResult:
    """Cluster minimum spanning tree and edge-confidence metadata."""

    edges: object
    weights: object
    gains: object
    component_ids: object


@dataclass(frozen=True)
class SlingshotResult:
    """Structured native Slingshot result and reference-style accessors."""

    pseudotime: object
    weights: object
    raw_pseudotime: object
    averaged_pseudotime: object
    probability_weights: object
    cluster_membership: object
    lineages: tuple[tuple[object, ...], ...]
    cluster_names: tuple[object, ...]
    topology_centers: object
    mst: SlingshotMSTResult
    curves: tuple[SlingshotCurveResult, ...]
    messages: tuple[str, ...]
    warnings: tuple[str, ...]
    reference_params: dict[str, object]
    run_options: dict[str, object]

    def pseudotime_values(self, *, mask_unassigned: bool = True):
        return self.pseudotime if mask_unassigned else self.raw_pseudotime

    def curve_weights(self, *, probabilities: bool = False):
        if not probabilities:
            return self.weights
        return self.probability_weights

    def average_pseudotime(self):
        return self.averaged_pseudotime


# NA: a NaN whose low 32 bits are 1954. Any other NaN label is the value NaN,
# which forms a cluster named "NaN".
_NA_LOW_WORD = 1954
_NAN_LABEL_WARNING = (
    "NaN cluster labels form a cluster named 'NaN', as in the reference. "
    "Drop or relabel those cells to exclude them"
)


def _is_na_float(value) -> bool:
    bits = struct.unpack("<Q", struct.pack("<d", float(value)))[0]
    return math.isnan(float(value)) and (bits & 0xFFFFFFFF) == _NA_LOW_WORD


def _is_nan_label(value) -> bool:
    """A float NaN label that is not NA (in a numeric label vector it becomes the
    cluster "NaN"; in a string label vector it marks a missing label, as NA does)."""
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value)) and not _is_na_float(value)
    return False


def _is_missing_label(value, nan_is_missing: bool = False) -> bool:
    if value is None or value is np.ma.masked:
        return True
    if type(value).__name__ in {"NAType", "NaTType"}:
        return True
    if isinstance(value, (float, np.floating)):
        return _is_na_float(value) or (nan_is_missing and math.isnan(float(value)))
    if isinstance(value, (complex, np.complexfloating)):
        return bool(np.isnan(value))
    try:
        unequal = value != value
    except Exception:
        return False
    return isinstance(unequal, (bool, np.bool_)) and bool(unequal)


def _is_unclustered_label(value, nan_is_missing: bool = False) -> bool:
    """Match Slingshot's character conversion and reserved ``"-1"`` label."""

    if _is_missing_label(value, nan_is_missing):
        return True
    if isinstance(value, bytes):
        return value == b"-1"
    if isinstance(value, str):
        return value == "-1"
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        equal = value == -1
    except Exception:
        return False
    return isinstance(equal, (bool, np.bool_)) and bool(equal)


def _label_keys(values) -> list[str]:
    """Convert input label metadata to the character form of the reference.

    Numeric coordinates and curve intermediates never enter this conversion.
    Torch inputs here contain the distinct input labels, not cell coordinates.
    Keep original typed labels for public result metadata.
    """
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    elif isinstance(values, np.ndarray):
        values = values.tolist()
    values = [value.item() if isinstance(value, np.generic) else value for value in values]
    return ext().slingshot_character_labels(values)


def _merge_character_labels(codes, labels):
    remap, first = ext().slingshot_encode_label_names(_label_keys(labels))
    if not first:
        raise ValueError("clusters must contain at least one observed cluster label")
    if first == list(range(len(remap))):
        return codes, labels
    # Input preparation only. Existing unclustered codes must not index -1. Codes on the CPU are
    # mapped by NumPy on the calling thread, which starts no thread pool of the host.
    if codes.device.type == "cpu":
        host = codes.numpy()
        mapping = np.asarray(remap, dtype=np.int64)
        remapped = torch.from_numpy(np.where(host >= 0, mapping[np.maximum(host, 0)], -1))
    else:
        mapping = torch.as_tensor(remap, dtype=torch.int64, device=codes.device)
        remapped = torch.where(codes >= 0, mapping.index_select(0, codes.clamp_min(0)), -1)
    if isinstance(labels, torch.Tensor) and labels.device.type == "cpu":
        labels = _host_take(labels, np.asarray(first, dtype=np.int64))
    elif isinstance(labels, torch.Tensor):
        indices = torch.as_tensor(first, dtype=torch.int64, device=labels.device)
        labels = labels[indices]
    else:
        labels = labels[first]
    return remapped, labels


def _require_cluster_sizes(codes, cluster_labels, dist_method: str, singular_policy: str,
                           n_cells: int):
    """Cluster sizes that the method cannot run on raise ``ValueError`` before any computation.

    The curves need the first principal component of at least two cells with a cluster label.
    The covariance-scaled distances (every ``dist_method`` but ``"simple"``) with
    ``singular_policy="reference"`` need two cells in every cluster: the covariance of one
    cell is not defined, as in the reference. Missing and ``-1`` labels leave a cell
    unclustered, and a floating ``NaN`` label forms a cluster, so such labels can leave a
    cluster of one cell. A lineage of one weighted cell, or of weighted cells that all have the
    same coordinates, is refused by the native call after the lineages are built and before the
    curves are fitted.
    """
    # The codes are shifted by one so that the unclustered code -1 is counted in bin 0. Codes on
    # the CPU are counted by NumPy on the calling thread, which starts no thread pool of the host
    # (also before a call on CUDA). Codes on a device are counted there.
    bins = int(cluster_labels.shape[0]) + 1
    if codes.device.type == "cpu":
        sizes = torch.from_numpy(np.bincount(codes.numpy() + 1, minlength=bins)[1:])
    else:
        sizes = torch.bincount(codes + 1, minlength=bins)[1:].cpu()
    if int(sizes.sum()) < 2:
        raise ValueError(
            "clusters give a cluster label to one cell only (the other cells are unclustered), "
            "and the curve needs the first principal component of at least two cells with a "
            "cluster label")
    single = torch.nonzero(sizes == 1).reshape(-1).tolist()
    if single and len(sizes) > 1 and dist_method != "simple" and singular_policy == "reference":
        first = single[:10]
        selected = (cluster_labels[torch.as_tensor(first, device=cluster_labels.device)]
                    if isinstance(cluster_labels, torch.Tensor) else cluster_labels[first])
        names = ", ".join(repr(name) for name in _label_keys(selected))
        more = f" and {len(single) - 10} more" if len(single) > 10 else ""
        raise ValueError(
            f"cluster{'s' if len(single) > 1 else ''} {names}{more} hold"
            f"{'' if len(single) > 1 else 's'} one cell. The covariance-scaled distances of "
            f"dist_method={dist_method!r} with singular_policy='reference' need at least two "
            "cells in every cluster (the covariance of one cell is not defined, as in the "
            "reference). Merge such a cluster with another one or mark its cell unclustered "
            "(-1 or a missing label), or use dist_method='simple' or "
            "singular_policy='regularized'")


def _host_take(values: torch.Tensor, positions: np.ndarray) -> torch.Tensor:
    """The values of a CPU tensor at ``positions``, taken by NumPy on the calling thread (also of a
    tensor with the negative bit set)."""
    if values.dtype == torch.bfloat16:
        # The exact float32 values of bfloat16 hold its bits in their upper 16 bits.
        bits = (host_array(values)[positions].view(np.uint32) >> 16).astype(np.uint16)
        return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(host_array(values)[positions]))


def _host_tensor_codes(clusters: torch.Tensor):
    """The coding of the tensor branch of :func:`_cluster_codes` for labels in a CPU tensor, made
    by NumPy on the calling thread, which starts no thread pool of the host: the same codes (the
    order of first appearance), the same missing labels and the labels in the dtype of the
    tensor, each label with the value of its first cell."""
    values = host_array(clusters)
    if values.dtype.kind == "f":
        nan = np.isnan(values)
        bits = values.astype(np.float64).view(np.int64)
        missing = nan & ((bits & 0xFFFFFFFF) == _NA_LOW_WORD)
        if bool((nan & ~missing).any()):
            warn(_NAN_LABEL_WARNING, UserWarning)
    elif values.dtype.kind == "c":
        missing = np.isnan(values)
    else:
        missing = np.zeros(values.shape, dtype=bool)
    if values.dtype.kind in "bu":
        # (an unsigned label is never -1: every value, the largest of the type too, is a label, as for
        # NumPy arrays and sequences)
        unclustered = np.zeros(values.shape, dtype=bool)
    else:
        unclustered = values == np.array(-1).astype(values.dtype)
    missing |= unclustered
    present = np.flatnonzero(~missing)
    if present.size == 0:
        raise ValueError("clusters must contain at least one observed cluster label")
    _, first, sorted_codes = np.unique(
        values[present], return_index=True, return_inverse=True, equal_nan=False)
    order = np.argsort(first, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(order.size)
    codes = np.full(values.shape, -1, dtype=np.int64)
    codes[present] = remap[sorted_codes.reshape(-1)]
    return torch.from_numpy(codes), _host_take(clusters, present[first[order]])


def _require_kept_columns(membership: torch.Tensor, excluded: torch.Tensor, labels, start_positions,
                          endpoints) -> None:
    """The requested clusters of a membership matrix, before any computation: a column whose values are all zero or
    that is named ``"-1"`` holds no cluster, and Slingshot drops it (getLineages). An end cluster in such a column
    raises ``ValueError`` (the reference stops at its end constraint), and a start cluster in one warns: it is not
    used, and the root is selected as without it, as in the reference. Columns on the CPU are read by NumPy on the
    calling thread."""
    def holds_no_cluster(position: int) -> bool:
        if bool(excluded[position]):
            return True
        column = membership[:, position]
        if column.device.type == "cpu":
            return not bool(np.any(host_array(column) != 0))
        return not bool((column != 0).any())

    empty = [position for position in endpoints if holds_no_cluster(position)]
    if empty:
        names = ", ".join(repr(_label_value(labels, position)) for position in empty)
        raise ValueError(
            f"end_cluster {names} names a membership column that holds no cluster (its values are all zero, or it "
            "is named '-1'), which Slingshot drops, so it cannot be an end cluster")
    empty = [position for position in start_positions if holds_no_cluster(position)]
    if empty:
        names = ", ".join(repr(_label_value(labels, position)) for position in empty)
        warn(f"start_cluster {names} names a membership column that holds no cluster (its values are all zero, or it "
             "is named '-1'), which Slingshot drops: the root cluster is selected as without start_cluster",
             UserWarning)


def _require_coordinate_room(x: torch.Tensor, cells: torch.Tensor, device) -> None:
    """ValueError before any device work when a CUDA device cannot hold the part of a call that does not split:
    the coordinates on the device, their float64 copy in the native call (for float32 coordinates) and the cluster
    codes (or the membership matrix), in the segments of the PyTorch allocator (tenex.kernels.reserved_bytes: a
    block of 1 to 10 MiB takes a segment of 20 MiB) within the memory that the process can take there
    (tenex._memory_plan.device_room). Every stage holds them; the stages after them split their work or are refused
    by their own checks."""
    device = torch.device(device)
    if device.type != "cuda":
        return
    from tenex._memory_plan import device_room
    from tenex._memory_plan import refusal
    from tenex.kernels import reserved_bytes
    index = device.index if device.index is not None else torch.cuda.current_device()
    here = torch.device("cuda", index)

    def copy_bytes(t):
        return 0 if t.device == here else t.numel() * t.element_size()

    n, d = int(x.shape[0]), int(x.shape[1])
    blocks = (copy_bytes(x), 0 if x.dtype == torch.float64 else 8 * n * d, copy_bytes(cells),
              8 * n if cells.dtype != torch.int64 and cells.dim() == 1 else 0, n)
    need = reserved_bytes(*blocks, device=here)
    room = device_room(here)
    if need > room:
        raise refusal(f"the copy of the coordinates of {n} cells x {d} dimensions (with their float64 copy) and of the "
                      f"cluster codes", need, room, here, detail=f" ({need / 2 ** 30:.6g} GiB)", prefix="Slingshot: ",
                      suffix=". Use a device with more memory or device='cpu'")


def _cluster_codes(clusters, device: torch.device):
    if isinstance(clusters, torch.Tensor):
        if clusters.ndim != 1:
            raise ValueError("clusters must be one-dimensional")
        require_label_dtype(clusters)
        if clusters.device.type == "cpu" and clusters.layout == torch.strided:
            codes, labels = _host_tensor_codes(clusters)
            return _merge_character_labels(codes.to(device=device), labels)
        clusters = clusters.resolve_neg()
        # Labels on a device. Unsigned labels wider than 8 bits are coded through the signed view of
        # the same width, which the device kernels support: the same equal values. An unsigned label
        # is never -1 (every value, the largest of the type too, is a label, as for NumPy arrays).
        # (torch.uint16, uint32 and uint64 exist from PyTorch 2.3)
        signed_of = {getattr(torch, name): getattr(torch, "int" + name[4:])
                     for name in ("uint16", "uint32", "uint64") if hasattr(torch, name)}
        unsigned = clusters.dtype == torch.uint8 or clusters.dtype in signed_of
        signed = signed_of.get(clusters.dtype)
        values = clusters if signed is None else clusters.view(signed)
        if torch.is_floating_point(values):
            nan = torch.isnan(values)
            bits = values.to(torch.float64).view(torch.int64)
            missing = nan & ((bits & 0xFFFFFFFF) == _NA_LOW_WORD)
            if bool((nan & ~missing).any()):
                warn(_NAN_LABEL_WARNING, UserWarning)
        elif torch.is_complex(values):
            missing = torch.isnan(values)
        else:
            missing = torch.zeros_like(values, dtype=torch.bool)
        if not unsigned:
            missing |= values == -1
        valid_values = values.masked_select(~missing)
        if valid_values.numel() == 0:
            raise ValueError("clusters must contain at least one observed cluster label")
        labels, sorted_codes = torch.unique(
            valid_values, sorted=True, return_inverse=True
        )
        positions = torch.arange(
            valid_values.numel(), device=values.device, dtype=torch.int64
        )
        first = torch.full(
            (labels.numel(),), valid_values.numel(), device=values.device,
            dtype=torch.int64)
        first.scatter_reduce_(0, sorted_codes, positions, reduce="amin", include_self=True)
        order = torch.argsort(first, stable=True)
        remap = torch.empty_like(order)
        remap[order] = torch.arange(order.numel(), device=order.device)
        codes = torch.full(
            (values.numel(),), -1, dtype=torch.int64, device=values.device
        )
        # The code of the k-th labeled cell sits at position k of remap[sorted_codes].
        position = (torch.cumsum((~missing).to(torch.int64), 0) - 1).clamp_min(0)
        codes = torch.where(
            missing, codes, remap.index_select(0, sorted_codes).index_select(0, position))
        # Each label keeps the value of its first cell (the sign of a zero, the payload of a NaN).
        labels = valid_values.index_select(0, first.index_select(0, order))
        return _merge_character_labels(
            codes.to(device=device, dtype=torch.int64).contiguous(),
            labels if signed is None else labels.view(clusters.dtype)
        )
    if isinstance(clusters, (list, tuple)):
        masked_values = np.ma.asarray(clusters, dtype=object)
    else:
        masked_values = np.ma.asarray(clusters)
    values = np.asarray(np.ma.getdata(masked_values))
    masked = np.ma.getmaskarray(masked_values)
    if values.ndim != 1:
        raise ValueError("clusters must be one-dimensional")
    if values.dtype.kind == "c" or (values.dtype == object and any(
            isinstance(value, (complex, np.complexfloating)) for value in values.tolist())):
        raise label_dtype_error(values.dtype if values.dtype.kind == "c" else "complex")
    visible = [value for value, hidden in zip(values.tolist(), masked) if not hidden]
    # A NaN among string labels is a missing label; in a numeric
    # label vector it is the value NaN, which forms the cluster "NaN" as in the reference.
    string_labels = any(isinstance(value, (str, bytes)) for value in visible)
    missing = np.fromiter(
        (_is_unclustered_label(value, string_labels) for value in values),
        dtype=bool,
        count=values.size,
    )
    missing |= masked
    if not string_labels and any(_is_nan_label(value) for value in visible):
        warn(_NAN_LABEL_WARNING, UserWarning)
    valid_values = values[~missing]
    if valid_values.size == 0:
        raise ValueError("clusters must contain at least one observed cluster label")
    try:
        labels, first, sorted_codes = np.unique(
            valid_values, return_index=True, return_inverse=True)
    except TypeError as error:
        raise TypeError(
            "cluster labels must have one comparable scalar type"
        ) from error
    order = np.argsort(first, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    labels = labels[order]
    codes = np.full(values.shape, -1, dtype=np.int64)
    codes[~missing] = remap[sorted_codes]
    return _merge_character_labels(
        torch.as_tensor(codes, dtype=torch.int64, device=device), labels
    )


def _label_position(labels, start_cluster) -> int:
    if start_cluster is None:
        return -1
    return _label_positions(labels, start_cluster, "start_cluster")[0]


def _label_positions(
    labels, requested, parameter: str, *, missing_ok: bool = False
) -> list[int]:
    if requested is None:
        return []
    if isinstance(requested, torch.Tensor):
        values = [requested.item()] if requested.ndim == 0 else requested.cpu().tolist()
    elif isinstance(requested, (str, bytes)) or np.isscalar(requested):
        values = [requested]
    elif isinstance(requested, (dict, set, frozenset)):
        raise TypeError(f"{parameter} must be a cluster label or a sequence of cluster labels, "
                        f"got {type(requested).__name__}")
    else:
        try:
            values = list(requested)
        except TypeError:
            values = [requested]
    positions = []
    names = _label_keys(labels)
    for value in _label_keys(values):
        match = [index for index, name in enumerate(names) if name == value]
        if len(match) != 1:
            if missing_ok and len(match) == 0:
                continue
            raise ValueError(f"{parameter} is not present in clusters")
        if match[0] not in positions:
            positions.append(int(match[0]))
    return positions


def _label_value(labels, index: int):
    value = labels[index]
    return value.item() if isinstance(value, torch.Tensor) else value


def _decode_lineages(paths, lengths, labels) -> tuple[tuple[object, ...], ...]:
    host_paths = paths.detach().cpu().numpy()
    host_lengths = lengths.detach().cpu().numpy()
    return tuple(
        tuple(_label_value(labels, int(code)) for code in path[: int(length)])
        for path, length in zip(host_paths, host_lengths, strict=True)
    )


def _curve_groups(group_members, group_lineages) -> list[dict]:
    """The group list of the native curve stage as mappings with the keys
    ``lineage_set`` and ``members``: group_members holds one row (group, kind, index) per
    member (kind 0 = lineage, 1 = average of an earlier group), group_lineages one row
    (group, lineage) per lineage of each group's set, both group by group."""
    members = group_members.detach().cpu().reshape(-1, 3).tolist()
    lineages = group_lineages.detach().cpu().reshape(-1, 2).tolist()
    count = 1 + max([row[0] for row in members] + [row[0] for row in lineages] + [-1])
    groups = [{"lineage_set": [], "members": []} for _ in range(count)]
    for group, kind, index in members:
        groups[group]["members"].append({"is_average": bool(kind), "index": int(index)})
    for group, lineage in lineages:
        groups[group]["lineage_set"].append(int(lineage))
    return groups


def _slingshot_call(function):
    """The public Slingshot on a CUDA device inside the code of one call, with its first uses declared before any
    step (tenex._kernel_code.declare_first_use): the code of the pseudotime extension and the stack of the curve
    projection and of the pair distances of the clusters, which its later stages reserve; it runs no library routine."""
    import functools

    @functools.wraps(function)
    def run(*args, **kwargs):
        # (the device of the call by the rule of every pseudotime function, input_device: None the device of the
        # inputs, "auto" that GPU or the current one; a value that names no device or no visible GPU, or inputs on two
        # GPUs, leave the call to raise its own TypeError or ValueError, not an error of torch.device or of the
        # device query of declare_first_use)
        data = args[0] if args else kwargs.get("data")
        clusters = args[1] if len(args) > 1 else kwargs.get("clusters")
        try:
            device = input_device(data, kwargs.get("device"), others=((clusters, "clusters"),))
        except (TypeError, ValueError):
            return function(*args, **kwargs)
        if device.type != "cuda":
            return function(*args, **kwargs)
        from tenex._kernel_code import call_code_window
        from tenex._kernel_code import declare_first_use

        def body():
            declare_first_use([torch.device(device)], ("pseudotime",),
                              stack=("pseudotime", ("curve_projection", "slingshot_geometry")))
            return function(*args, **kwargs)
        return call_code_window(body)()
    return run


@_slingshot_call
def slingshot(
    data,
    clusters=_OMITTED_CLUSTERS,
    *,
    start_cluster=None,
    end_cluster=None,
    cluster_names=None,
    approx_points: int | None = None,
    shrink: bool | float = True,
    extend: str = "y",
    reweight: bool = True,
    reassign: bool = True,
    max_iterations: int = 15,
    threshold: float = 0.001,
    stretch: float = 2.0,
    smoother: str = "smoothing_spline",
    df: float = 5.0,
    tol: float = 1.0e-4,
    shrink_method: str = "cosine",
    shrinkage_profile=None,
    allow_breaks: bool = True,
    dist_method: str = "slingshot",
    use_median: bool = False,
    omega: bool | float = False,
    omega_scale: float = 1.5,
    singular_policy: str = "reference",
    device: str | torch.device | None = None,
    output: str = "torch",
    return_details: bool = False,
    return_result: bool = False,
):
    """Infer lineage-specific pseudotime with native simultaneous curves.

    Parameters
    ----------
    data : array-like, shape (n_cells, n_dimensions)
        A low-dimensional representation, normally PCA or UMAP coordinates:
        a tensor, a NumPy array, nested sequences of numbers or a data frame
        (an object with ``to_numpy``, taken through its values). float32 and
        float64 coordinates keep their dtype. Integer, boolean and float16
        coordinates and nested sequences of numbers are converted to float64,
        so they give the results of a float64 array of the same values. An
        integer above 2^53 in magnitude that float64 does not hold exactly
        raises ``ValueError``, and complex coordinates raise ``TypeError``.
        NumPy arrays of any strides are accepted. Coordinates that are not
        finite or all equal raise ``ValueError``.
        The outputs are float64 for every type.
    clusters : array-like, shape (n_cells,) or (n_cells, n_clusters), optional
        Hard cluster labels or a dense non-negative membership matrix. When
        omitted, all cells form one cluster. Explicit ``None`` is invalid,
        matching the distinction between a missing argument and an explicit null.
        Distinct integer labels are distinct clusters at every width. The
        label ``-1`` of a signed integer or floating type (and the string
        ``"-1"``) leaves a cell unclustered, while every value of an unsigned
        type, its largest one too, is a cluster label. Floating
        labels are compared through their text with at most 15 significant
        digits, so floating labels that agree in 15 significant digits form one
        cluster. A two-dimensional array is a membership matrix. With one
        column it has to hold floating values (one weighted cluster): a
        one-column array of another type, such as a column of labels, raises
        ``ValueError``, so flatten a column of labels first. A membership
        matrix with a negative or non-finite value raises ``ValueError``.
    cluster_names : sequence, optional
        Column names for a dense membership matrix. When omitted, columns are
        named from one through the number of clusters. The names must be
        distinct: names that read the same raise ``ValueError``. Cluster labels
        carry their names, so ``cluster_names`` with labels raises
        ``ValueError``, and a string, a dict, a set or a scalar raises
        ``TypeError``.
    start_cluster : cluster label, optional
        Root cluster. When omitted, the leaf with the largest mean tree-path
        length to the other leaves is selected, following Slingshot. A
        requested label must be present.
    end_cluster : cluster label or sequence of labels, optional
        Clusters constrained to be leaves of the cluster MST, corresponding to
        Slingshot's ``end.clus``. Every requested label must be present.
        A label of ``start_cluster`` or ``end_cluster`` that is not among the
        clusters raises ``ValueError``. Only when all cells form one cluster
        is an absent label ignored. A membership column whose values are all
        zero (or named ``"-1"``) holds no cluster, as in Slingshot, which drops
        it: ``end_cluster`` naming such a column raises ``ValueError``, and
        ``start_cluster`` naming one warns (``UserWarning``) and is not used,
        as Slingshot then selects the root itself.
    approx_points : int, optional
        Number of points retained for each simultaneous principal curve. When
        omitted, trajectories with at most 150 cells keep the unresampled
        cell projections and larger trajectories retain 150 points, matching
        ``approx_points=NULL`` in Slingshot. ``False`` or ``0`` explicitly
        disables approximation.
    shrink : bool or float
        Amount of simultaneous-curve shrinkage, between zero and one.
    extend : ``"y"`` or ``"n"``
        Whether the initial lineage segments extend through their endpoint
        clusters. Slingshot's ``"pc1"`` mode is rejected until its native
        implementation passes the reference fixtures.
    reweight, reassign : bool
        Independently enable Slingshot's iterative lineage-weight updates and
        lineage reassignment rules.
    max_iterations : int
        Maximum number of projection and smoothing iterations.
    threshold : float
        Relative curve-loss convergence threshold.
    stretch : float
        Non-negative endpoint extrapolation factor used during projection.
    smoother : str
        Only the reference ``"smoothing_spline"`` path is currently accepted.
        The other reference names, ``"smooth.spline"`` and ``"loess"``, raise
        ``NotImplementedError``, and any other string raises ``ValueError``.
    df : float
        Target degrees of freedom for the smoothing spline. The reference-tested
        production path currently accepts the Slingshot default, ``5``.
    tol : float
        Positive pseudotime pooling tolerance for the smoothing spline. The
        tolerance is absolute: pseudotimes with the same rounded quotient
        ``(pseudotime - mean) / tol`` count as one value, and a curve needs
        at least four distinct values. Coordinates on a small scale (a whole
        curve shorter than a few ``tol``), or cells at a few places of a curve
        whose pseudotimes differ by less than ``tol``, therefore need a smaller
        ``tol``. The ``RuntimeError`` that names it gives the number of
        distinct pseudotimes and a smaller ``tol`` with which the spline has a
        fit. When the spline has no fit also with a tolerance that keeps the
        pseudotimes apart, or with fewer than four distinct pseudotimes also
        without pooling, the call raises ``NotImplementedError`` instead.
    shrink_method : str
        Only the validated ``"cosine"`` shrinkage profile is accepted.
    shrinkage_profile : None, array-like or path, optional
        The 512 survival values of the cosine shrinkage profile on the regular grid
        of the curve stage. ``None`` (default) uses the computed profile: the share of
        the cosine kernel density of one point at 0 (unit standard deviation, linear
        binning on 512 points over [-7, 7], exact convolution, linear interpolation at
        512 points over [-3, 3]) that lies beyond each grid point. Otherwise a
        one-dimensional array-like of 512 real numbers or the path of a ``.npy`` file
        holding them; the values must be finite, in [0, 1] and non-increasing. The CPU
        and CUDA paths use the same values. A supplied stored reference profile
        reproduces the stored reference results. The choice is recorded as
        ``details["shrinkage_profile"]`` (``"computed"`` or ``"sha256:"`` and the
        SHA-256 of the float64 values).
    allow_breaks : bool
        Stop forcing an incompatible shared initial segment when true.
    dist_method : str
        Cluster-graph distance. ``"slingshot"``, ``"simple"``,
        ``"scaled.full"``, and ``"scaled.diag"`` are native. ``"mnn"``
        remains fail-closed pending its reference fixture.
    use_median : bool
        Use coordinate-wise median cluster centers for topology construction.
        This option is reference-tested with ``dist_method=\"simple\"``;
        lineage curves continue to use the reference mean centers.
    omega : bool or float
        ``False`` constructs one minimum spanning tree. ``True`` uses the
        median MST edge weight multiplied by ``omega_scale`` as the automatic
        outgroup distance. A non-negative number uses that distance directly.
    omega_scale : float
        Multiplier used only for automatic ``omega=True``.
    singular_policy : ``"reference"`` or ``"regularized"``
        ``"reference"`` follows Slingshot 2.20.0
        without altering singular covariance matrices. It raises a clear
        error when the reference LAPACK solve is singular. ``"regularized"``
        is an explicit TENEX extension that applies a small ridge only when
        the cluster covariance solve is numerically rank deficient.
    device : ``None`` (default), ``"auto"``, ``"cpu"`` or a CUDA device
        Selected and checked as in :func:`dpt`, for ``data`` and ``clusters``
        (labels or a membership matrix): inputs on a GPU must lie on one GPU.
        ``None`` runs on the device of the inputs (that GPU, without a copy,
        else the CPU), and ``"auto"`` keeps inputs on their GPU and runs
        inputs on the CPU on the current GPU when CUDA is available, else on
        the CPU. A given ``"cuda"`` without an index is the current GPU, and
        an input on another GPU than a given CUDA device raises
        ``ValueError`` (no copy between GPUs).
    output : ``"torch"`` or ``"cupy"``
        ``"cupy"`` needs a call on a CUDA device: on the CPU it raises
        ``ValueError`` before any computation.
    return_details : bool
        Return lineages, weights, fitted curves, and the cluster MST.
    return_result : bool
        Return a :class:`SlingshotResult` with reference-style curve and
        accessor fields.

    The string options (``extend``, ``smoother``, ``shrink_method``,
    ``dist_method``, ``singular_policy`` and ``output``) raise ``TypeError``
    for another type and ``ValueError`` for a name that the reference does
    not have. A name of the reference that this path does not implement
    raises ``NotImplementedError``. The flags (``reweight``, ``reassign``,
    ``allow_breaks``, ``use_median``, ``return_details`` and
    ``return_result``) are booleans (``bool`` or ``numpy.bool_``), and the
    real numbers (``threshold``, ``stretch``, ``df``, ``tol`` and
    ``omega_scale``) raise ``TypeError`` for a boolean, a string or another
    type. ``data`` of another type than an array, a tensor, nested sequences or
    a data frame, and ``clusters`` given as a string, a dict or a scalar,
    raise ``TypeError``.

    Returns
    -------
    pseudotime : tensor, shape (n_cells, n_lineages)
        Arc-length pseudotime for every lineage. Cells outside a lineage have
        ``NaN``, as in ``slingPseudotime(na=TRUE)`` of Slingshot.

    Notes
    -----
    The supported hard-label graph and curve paths are checked against
    Slingshot 2.20.0. CPU uses x87 binary80 accumulation where
    the reference results need it, and CUDA uses a deterministic software-binary80
    implementation. Exact finite values and missingness masks are verified for
    the frozen compatibility fixtures covered by the test suite. Final missing
    pseudotime values preserve the NA payload
    ``0x7ff00000000007a2`` across Torch CPU and CUDA tensors, NumPy arrays,
    and CuPy arrays. Python displays those payloads as ``NaN``.
    """
    device = input_device(data, device, others=((clusters, "clusters"),))
    omitted_clusters = clusters is _OMITTED_CLUSTERS
    if clusters is None:
        raise ValueError(
            "clusters=None is invalid (omit the clusters argument to use one cluster)"
        )
    if not omitted_clusters:
        clusters = gpu_array(clusters, "clusters")
    if not omitted_clusters and (
            isinstance(clusters, (str, bytes, dict, set, frozenset)) or (
                clusters.ndim == 0 if isinstance(clusters, (np.ndarray, torch.Tensor))
                else np.ndim(clusters) == 0)):
        raise TypeError("clusters must be a sequence of labels or a membership matrix, got "
                        f"{type_name(clusters)}")
    if cluster_names is not None and (
            isinstance(cluster_names, (str, bytes, dict, set, frozenset)) or (
                cluster_names.ndim == 0 if isinstance(cluster_names, (np.ndarray, torch.Tensor))
                else np.ndim(cluster_names) == 0)):
        raise TypeError("cluster_names must be a sequence of column names, got "
                        f"{type_name(cluster_names)}")
    choice(output, "output", ("torch", "cupy"))
    require_cupy_device(output, device)
    return_details = flag(return_details, "return_details")
    return_result = flag(return_result, "return_result")
    # The names of the reference: those that this path does not implement raise
    # NotImplementedError below, another string ValueError and another type TypeError.
    choice(singular_policy, "singular_policy", ("reference", "regularized"))
    choice(smoother, "smoother", ("smoothing_spline", "smooth.spline", "loess"))
    choice(shrink_method, "shrink_method", ("cosine", "tricube", "density", "gaussian",
                                            "epanechnikov", "rectangular", "triangular",
                                            "biweight", "optcosine"))
    choice(dist_method, "dist_method", ("slingshot", "simple", "scaled.full", "scaled.diag",
                                        "mnn"))
    choice(extend, "extend", ("y", "n", "pc1"))
    if return_details and return_result:
        raise ValueError("return_details and return_result are mutually exclusive")
    if return_result and output != "torch":
        raise NotImplementedError(
            "structured Slingshot results currently require output='torch'"
        )
    if singular_policy not in {"reference", "regularized"}:
        raise ValueError(
            "singular_policy must be 'reference' or 'regularized'"
        )
    if smoother != "smoothing_spline":
        raise NotImplementedError(
            "only smoother='smoothing_spline' has passed native reference tests"
        )
    if shrink_method != "cosine":
        raise NotImplementedError(
            "only shrink_method='cosine' has passed native reference tests"
        )
    shrinkage_survival, shrinkage_record = _shrinkage_profile(shrinkage_profile)
    distance_methods = {
        "slingshot": 0,
        "simple": 1,
        "scaled.full": 2,
        "scaled.diag": 3,
    }
    if dist_method == "mnn":
        raise NotImplementedError(
            "dist_method='mnn' is not supported by the native Slingshot path"
        )
    if dist_method not in distance_methods:
        raise ValueError(
            "dist_method must be 'slingshot', 'simple', 'scaled.full', "
            "'scaled.diag', or 'mnn'"
        )
    if not isinstance(use_median, (bool, np.bool_)):
        raise TypeError("use_median must be boolean")
    if use_median and dist_method != "simple":
        raise NotImplementedError(
            "use_median=True is currently available only with "
            "dist_method='simple'"
        )
    distance_method_code = distance_methods[dist_method]
    if isinstance(omega, (bool, np.bool_)):
        omega_mode = 2 if bool(omega) else 0
        resolved_omega = 0.0
    else:
        resolved_omega = _real_number(omega, "omega must be True, False or a number")
        if not math.isfinite(resolved_omega) or resolved_omega < 0.0:
            raise ValueError("a numeric omega must be finite and at least 0")
        omega_mode = 1
    resolved_omega_scale = _real_number(omega_scale, "omega_scale must be numeric")
    if not math.isfinite(resolved_omega_scale) or resolved_omega_scale < 0.0:
        raise ValueError("omega_scale must be finite and non-negative")
    if extend == "pc1":
        raise NotImplementedError(
            "extend='pc1' is not supported by the native Slingshot path"
        )
    if extend not in {"y", "n"}:
        raise ValueError("extend must be 'y', 'n', or 'pc1'")
    extend_code = 0 if extend == "y" else 1
    for name, value in {
        "reweight": reweight,
        "reassign": reassign,
        "allow_breaks": allow_breaks,
    }.items():
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be boolean")
    if isinstance(shrink, (bool, np.bool_)):
        resolved_shrink = float(bool(shrink))
    else:
        resolved_shrink = _real_number(shrink, "shrink must be boolean or numeric")
        if not math.isfinite(resolved_shrink) or not 0.0 <= resolved_shrink <= 1.0:
            raise ValueError("shrink must be between zero and one")
    not_numeric = "stretch, df, tol, and threshold must be numeric"
    resolved_stretch = _real_number(stretch, not_numeric)
    resolved_df = _real_number(df, not_numeric)
    resolved_tol = _real_number(tol, not_numeric)
    resolved_threshold = _real_number(threshold, not_numeric)
    if not math.isfinite(resolved_stretch) or resolved_stretch < 0.0:
        raise ValueError("stretch must be finite and non-negative")
    if not math.isfinite(resolved_df) or resolved_df <= 1.0:
        raise ValueError("df must be finite and greater than one")
    if resolved_df != 5.0:
        raise NotImplementedError(
            "only df=5 has passed the end-to-end Slingshot reference tests"
        )
    if not math.isfinite(resolved_tol) or resolved_tol <= 0.0:
        raise ValueError("tol must be finite and positive")
    if not math.isfinite(resolved_threshold) or resolved_threshold <= 0.0:
        raise ValueError("threshold must be finite and positive")
    if isinstance(max_iterations, (bool, np.bool_)):
        raise TypeError("max_iterations must be an integer")
    try:
        resolved_max_iterations = operator.index(max_iterations)
    except TypeError as error:
        raise TypeError("max_iterations must be an integer") from error
    if resolved_max_iterations < 0:
        raise ValueError("max_iterations must be non-negative")
    if resolved_max_iterations > _LARGEST_NATIVE_INTEGER:
        raise ValueError("max_iterations must be less than 2**63")
    singular_policy_code = 0 if singular_policy == "reference" else 1
    # The inputs stay where they are (a NumPy array on the CPU) until every argument check has
    # run, so a refused call does no device work.
    x = _coordinates(data, None)
    if torch.is_complex(x):
        raise TypeError("data must contain real-valued coordinates")
    if x.ndim != 2:
        raise ValueError("data must be a two-dimensional array")
    if x.shape[0] < 2:
        raise ValueError("at least two cells are required")
    if x.shape[1] < 1:
        raise ValueError("data must contain at least one coordinate")
    if x.dtype not in {torch.float32, torch.float64}:
        x = x.to(torch.float32)
    x = x.contiguous()
    soft_membership = False
    membership = None
    if omitted_clusters:
        codes = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
        cluster_labels = np.asarray(["1"], dtype=object)
    else:
        cluster_ndim = (
            clusters.ndim
            if isinstance(clusters, torch.Tensor)
            else np.ma.asarray(clusters).ndim
        )
        if cluster_ndim == 2:
            column_dtype = (
                clusters.dtype if isinstance(clusters, torch.Tensor) else np.asarray(clusters).dtype
            )
            floating = (
                torch.is_floating_point(clusters) if isinstance(clusters, torch.Tensor)
                else column_dtype.kind == "f"
            )
            if int(np.shape(clusters)[1]) == 1 and not floating:
                raise ValueError(
                    f"clusters has shape (n_cells, 1) with values of dtype {column_dtype}: pass "
                    "cluster labels as a one-dimensional array (for example clusters.ravel()), "
                    "or a one-column membership matrix as floating values")
            soft_membership = True
            membership = _without_negative_strides(clusters)
            if isinstance(membership, torch.Tensor):
                require_real_dtype(membership, "clusters")
            if isinstance(membership, np.ndarray) and membership.dtype.kind in "biuf":
                membership = torch.from_numpy(membership)
            if (isinstance(membership, torch.Tensor) and membership.device.type == "cpu"
                    and membership.layout == torch.strided
                    and not torch.is_complex(membership)):
                # Converted by NumPy on the calling thread (no thread pool of the host).
                membership = host_cast(membership, x.dtype)
            else:
                membership = torch.as_tensor(membership, dtype=x.dtype).resolve_neg().contiguous()
            if membership.shape[0] != x.shape[0] or membership.shape[1] < 1:
                raise ValueError(
                    "membership must have shape (n_cells, n_clusters)"
                )
            if cluster_names is None:
                cluster_labels = np.arange(
                    1, int(membership.shape[1]) + 1, dtype=np.int64
                )
            else:
                cluster_labels = np.asarray(cluster_names, dtype=object)
                if cluster_labels.ndim != 1 or len(cluster_labels) != membership.shape[1]:
                    raise ValueError(
                        "cluster_names must contain one label per membership column"
                    )
                # (the names as the reference reads them, as characters: two that read the same name one cluster
                # ambiguously)
                keys = _label_keys(cluster_labels)
                if len(set(keys)) != len(keys):
                    repeated = sorted({key for key in keys if keys.count(key) > 1})
                    raise ValueError("cluster_names must be distinct, got "
                                     + ", ".join(repr(key) for key in repeated[:10])
                                     + (" and more" if len(repeated) > 10 else "") + " more than once")
            excluded_clusters = torch.as_tensor(
                [value == "-1" for value in _label_keys(cluster_labels)],
                dtype=torch.bool,
            )
            codes = None
        elif cluster_ndim == 1:
            if cluster_names is not None:
                raise ValueError("cluster_names names the columns of a membership matrix. Cluster "
                                 "labels carry their names")
            codes, cluster_labels = _cluster_codes(clusters, None)
        else:
            raise ValueError(
                "clusters must be a label vector or dense membership matrix"
            )
    if not soft_membership and codes.numel() != x.shape[0]:
        raise ValueError("clusters must contain one label per cell")
    if approx_points is None:
        resolved_approx_points = 0 if int(x.shape[0]) <= 150 else 150
    elif isinstance(approx_points, (bool, np.bool_)):
        if bool(approx_points):
            raise TypeError("approx_points=True is ambiguous. Use an integer")
        resolved_approx_points = 0
    else:
        try:
            resolved_approx_points = operator.index(approx_points)
        except TypeError as error:
            raise TypeError(
                "approx_points must be an integer, False, or None"
            ) from error
        if resolved_approx_points < 0 or resolved_approx_points == 1:
            raise ValueError("approx_points must be 0 or at least 2")
        if resolved_approx_points > _LARGEST_NATIVE_INTEGER:
            raise ValueError("approx_points must be less than 2**63")
    n_clusters = int(cluster_labels.shape[0])
    if soft_membership and singular_policy != "reference":
        raise NotImplementedError(
            "a membership matrix currently requires singular_policy='reference'")
    # Coordinates that are not finite raise the ValueError of the native call (which checks the
    # same), here before any device work and before the cluster sizes, on the calling thread.
    if not all_finite(x):
        raise ValueError("data must contain only finite coordinates")
    if not soft_membership:
        _require_cluster_sizes(codes, cluster_labels, dist_method, singular_policy,
                               int(x.shape[0]))
    if n_clusters == 1:
        root = 0
        start_positions = _label_positions(
            cluster_labels, start_cluster, "start_cluster", missing_ok=True
        )
        endpoints = _label_positions(
            cluster_labels, end_cluster, "end_cluster", missing_ok=True
        )
    else:
        start_positions = _label_positions(
            cluster_labels, start_cluster, "start_cluster"
        )
        root = start_positions[0] if start_positions else -1
        endpoints = _label_positions(
            cluster_labels, end_cluster, "end_cluster"
        )
        if soft_membership:
            _require_kept_columns(membership, excluded_clusters, cluster_labels, start_positions, endpoints)
    _require_coordinate_room(x, membership if soft_membership else codes, device)
    cuda_call = torch.device(device).type == "cuda"
    if cuda_call:
        # (the call begins here on its device: a refusal in the middle of the call states the memory that it holds
        # since then with its unit, pseudotime_memory.h call_held_bytes)
        cuda_device = torch.device(device)
        ext("cuda").begin_call_memory(cuda_device.index if cuda_device.index is not None
                                      else torch.cuda.current_device())
    try:
        x = x.to(device)
        if soft_membership:
            membership = membership.to(device)
            excluded_clusters = excluded_clusters.to(device)
        else:
            codes = codes.to(device)
        start_codes = torch.as_tensor(
            start_positions, dtype=torch.int64, device=device
        )
        processed_membership = None
        if soft_membership:
            endpoint_codes = torch.as_tensor(
                endpoints, dtype=torch.int64, device=device
            )
            result = ext().slingshot_native_membership_options(
                x,
                membership,
                excluded_clusters,
                n_clusters,
                root,
                endpoint_codes,
                resolved_approx_points,
                resolved_max_iterations,
                resolved_threshold,
                singular_policy_code,
                bool(reweight),
                bool(reassign),
                bool(allow_breaks),
                resolved_stretch,
                resolved_shrink,
                resolved_df,
                resolved_tol,
                extend_code,
                distance_method_code,
                bool(use_median),
                start_codes,
                omega_mode,
                resolved_omega,
                resolved_omega_scale,
                shrinkage_survival,
            )
            processed_membership = result[-2]
            kept_indices = result[-1].detach().cpu().numpy()
            result = result[:-2]
            remap = {
                int(original): mapped
                for mapped, original in enumerate(kept_indices.tolist())
            }
            start_positions = [
                remap[value] for value in start_positions if value in remap
            ]
            endpoints = [remap[value] for value in endpoints if value in remap]
            cluster_labels = cluster_labels[kept_indices]
            n_clusters = int(cluster_labels.shape[0])
        elif endpoints:
            endpoint_codes = torch.as_tensor(
                endpoints, dtype=torch.int64, device=device
            )
            result = ext().slingshot_native_endpoints_options(
                x,
                codes,
                n_clusters,
                root,
                endpoint_codes,
                resolved_approx_points,
                resolved_max_iterations,
                resolved_threshold,
                singular_policy_code,
                bool(reweight),
                bool(reassign),
                bool(allow_breaks),
                resolved_stretch,
                resolved_shrink,
                resolved_df,
                resolved_tol,
                extend_code,
                distance_method_code,
                bool(use_median),
                start_codes,
                omega_mode,
                resolved_omega,
                resolved_omega_scale,
                shrinkage_survival,
            )
        else:
            result = ext().slingshot_native_options(
                x,
                codes,
                n_clusters,
                root,
                resolved_approx_points,
                resolved_max_iterations,
                resolved_threshold,
                singular_policy_code,
                bool(reweight),
                bool(reassign),
                bool(allow_breaks),
                resolved_stretch,
                resolved_shrink,
                resolved_df,
                resolved_tol,
                extend_code,
                distance_method_code,
                bool(use_median),
                start_codes,
                omega_mode,
                resolved_omega,
                resolved_omega_scale,
                shrinkage_survival,
            )
    finally:
        if cuda_call:
            # (the call memory ends with the call, also when a copy or the call fails before its native code ends it)
            ext("cuda").end_call_memory()
    (
        pseudotime,
        weights,
        paths,
        path_lengths,
        mst_edges,
        curves,
        distances,
        iterations,
        cluster_centers,
        cluster_counts,
        raw_cluster_distances,
        cluster_distances,
        reciprocal_condition_numbers,
        regularized_cluster_pairs,
        covariance_rule_code,
        raw_pseudotime,
        curve_orders,
        topology_distances,
        mst_gains,
        break_event_ids,
        component_ids,
        averaged_pseudotime,
        probability_weights,
        group_members,
        group_lineages,
    ) = result
    covariance_rules = {
        -1: "not_applicable",
        0: "diagonal",
        1: "full",
        2: "direct_two_cell_regularized",
    }
    covariance_rule = covariance_rules[int(covariance_rule_code.cpu())]
    uses_reference_solver = (
        singular_policy == "reference" and covariance_rule in {"diagonal", "full"}
    )
    if uses_reference_solver:
        covariance_solver = "lapack_dgesv_dlange_dgecon_dgemm"
    elif covariance_rule == "direct_two_cell_regularized":
        covariance_solver = "direct_two_cell_euclidean"
    elif (
        singular_policy == "regularized"
        and covariance_rule != "not_applicable"
    ):
        covariance_solver = "lapack_dgesv_dgemm_with_conditional_ridge"
    else:
        covariance_solver = "not_applicable"
    details = {
        "weights": weights,
        "lineage_cluster_codes": paths,
        "lineage_lengths": path_lengths,
        "cluster_labels": cluster_labels,
        "mst_edges": mst_edges,
        "curves": curves,
        "curve_orders": curve_orders,
        "raw_pseudotime": raw_pseudotime,
        "averaged_pseudotime": averaged_pseudotime,
        "probability_weights": probability_weights,
        "squared_projection_distances": distances,
        "n_iterations": int(iterations.cpu()),
        "approx_points": approx_points,
        "shrink": resolved_shrink,
        "extend": extend,
        "reweight": bool(reweight),
        "reassign": bool(reassign),
        "stretch": resolved_stretch,
        "smoother": smoother,
        "df": resolved_df,
        "tol": resolved_tol,
        "shrink_method": shrink_method,
        "shrinkage_profile": shrinkage_record,
        "allow_breaks": bool(allow_breaks),
        "dist_method": dist_method,
        "use_median": bool(use_median),
        "omega": omega,
        "omega_scale": resolved_omega_scale,
        "singular_policy": singular_policy,
        "covariance_rule": covariance_rule,
        "cluster_centers": cluster_centers,
        "cluster_counts": cluster_counts,
        "raw_cluster_distances": raw_cluster_distances,
        "cluster_distances": cluster_distances,
        "topology_distances": topology_distances,
        "mst_gains": mst_gains,
        "break_event_ids": break_event_ids,
        "reciprocal_condition_numbers": reciprocal_condition_numbers,
        "regularized_cluster_pairs": regularized_cluster_pairs,
        "covariance_solver": covariance_solver,
        "covariance_accumulation": (
            "host_binary80_lexicographic"
            if device.type == "cpu"
            else "cuda_software_binary80_lexicographic"
        ),
        "covariance_reference_contract": "source_level_reference",
        "covariance_boundary_policy": "strict_rcond_below_dbl_epsilon",
        "lapack_provider": (
            ext().slingshot_reference_lapack_provider_native()
            if uses_reference_solver or n_clusters == 1
            else None
        ),
    }
    if return_result:
        if soft_membership:
            membership_result = processed_membership
        else:
            membership_result = torch.zeros(
                (x.shape[0], n_clusters), dtype=x.dtype, device=x.device
            )
            # One 1.0 for each labeled cell in the column of its cluster (the scatter writes
            # 0.0 into the first column of an unclustered cell, which holds 0.0 already).
            membership_result.scatter_(
                1, codes.clamp_min(0).unsqueeze(1), (codes >= 0).to(x.dtype).unsqueeze(1))
        lineages = _decode_lineages(paths, path_lengths, cluster_labels)
        curve_results = tuple(
            SlingshotCurveResult(
                s=curves[index],
                order=curve_orders[index],
                pseudotime=raw_pseudotime[:, index],
                weight=weights[:, index],
                squared_distance=distances[:, index],
            )
            for index in range(curves.shape[0])
        )
        edge_weights = (
            topology_distances[mst_edges[:, 0], mst_edges[:, 1]]
            if mst_edges.numel()
            else torch.empty(0, dtype=x.dtype, device=x.device)
        )
        messages = tuple(curve_messages(
            _curve_groups(group_members, group_lineages),
            [{"group": int(group)} for group in break_event_ids.detach().cpu().tolist()],
            labels_omitted=omitted_clusters,
        ))
        effective_root_codes = []
        for index in range(paths.shape[0]):
            code = int(paths[index, 0].item())
            if code not in effective_root_codes:
                effective_root_codes.append(code)
        effective_start = [
            _label_value(cluster_labels, code)
            for code in effective_root_codes
        ]
        effective_end = tuple(lineage[-1] for lineage in lineages)
        structured = SlingshotResult(
            pseudotime=pseudotime,
            weights=weights,
            raw_pseudotime=raw_pseudotime,
            averaged_pseudotime=averaged_pseudotime,
            probability_weights=probability_weights,
            cluster_membership=membership_result,
            lineages=lineages,
            cluster_names=tuple(
                _label_value(cluster_labels, index)
                for index in range(n_clusters)
            ),
            topology_centers=cluster_centers,
            mst=SlingshotMSTResult(
                edges=mst_edges,
                weights=edge_weights,
                gains=mst_gains,
                component_ids=component_ids,
            ),
            curves=curve_results,
            messages=messages,
            warnings=(),
            reference_params={
                "start_cluster": effective_start,
                "end_cluster": list(effective_end),
                "start_given": [
                    code in start_positions for code in effective_root_codes
                ],
                "end_given": [
                    int(paths[index, int(path_lengths[index].item()) - 1].item())
                    in endpoints
                    for index in range(paths.shape[0])
                ],
                "omega": omega,
                "omega_scale": resolved_omega_scale,
            },
            run_options={
                "dist_method": dist_method,
                "use_median": bool(use_median),
                "omega": omega,
                "omega_scale": resolved_omega_scale,
                "covariance_rule": covariance_rule,
                "approx_points": approx_points,
                "allow_breaks": bool(allow_breaks),
                "shrinkage_profile": shrinkage_record,
            },
        )
        return structured
    if output == "cupy":
        from tenex.pseudotime.steps import to_cupy

        pseudotime = to_cupy(pseudotime)
        details = to_cupy(details)
    return (pseudotime, details) if return_details else pseudotime
