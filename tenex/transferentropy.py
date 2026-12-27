"""
TENEX — a high-performance Transfer Entropy computation engine.

Design goals
------------
1. Replace the 4x torch.unique bottleneck with scatter_add (O(N) vs O(N log N)).
2. Move discretization to the GPU (PyTorch) instead of CPU (NumPy).
3. Multiple optimized kernel backends via Strategy Pattern (auto-selected).
4. Multi-GPU support via Python threads — no multiprocessing spawn overhead.

Kernel selection (auto mode — adaptive based on data and hardware):
  1. GEMM-B2       — 3 GEMMs + compiled TE kernel (~950 M pairs/s, EXACT)
  2. Full-SMEM     — cnt3 in shared memory, no global-memory traffic  (~45 M pairs/s)
  3. Adaptive-SMEM — per-gene asymmetric SMEM, any b_max
  4. scatter_add   — pure PyTorch fallback (~3.7 M pairs/s)
"""


import contextvars
import functools
import inspect
import time
from typing import Optional
from typing import Union

import numpy as np
import torch

from tenex.kernels import _next_pow2
from tenex.kernels import compute_smem_bytes
from tenex.kernels.adaptive_smem import compute_smem_bin_limit
from tenex.kernels import query_smem_optin
from tenex.kernels import _check_shared_memory_limit
from tenex.native import check_kp
from tenex.preprocess import discretize
from tenex.binarize import binarize as _binarize_fn
from tenex import conditions as _conditions
from tenex._dtype import FLOAT_DTYPES
from tenex._dtype import resolve_dtype
from tenex.result import TransferEntropyResult, PairBlock, _PairRows
from tenex._device import apple_silicon
from tenex.utils import get_device_list
from tenex._log import is_verbose
from tenex._log import set_verbose
from tenex._log import vprint
from tenex._current_device import cuda_available
from tenex._current_device import kept_current_device
from tenex._current_device import keeps_current_device
from tenex._host_arithmetic import default_host_arithmetic
from tenex._device_calls import call_scope
from tenex._device_calls import defer_for_call
from tenex._device_calls import hold_for_call
from tenex._device_calls import hold_pending
from tenex._device_calls import scoped
from tenex import _memory_plan
from tenex._memory_plan import release_cache
from tenex._memory_plan import refusal
from tenex._memory_plan import retries_out_of_memory
from tenex._device_calls import carried


def _report_throughput(n_pairs, start, decimals=2):
    elapsed = time.perf_counter() - start
    rate = f"  ({n_pairs / elapsed:,.0f} pairs/s)" if elapsed > 0 else ""
    vprint(f"[TENEX] done -- {elapsed:.{decimals}f}s{rate}")


def _release_cached_device_memory(device) -> None:
    """Return the blocks that PyTorch caches but does not use to the device.

    The native backend allocates with the CUDA runtime and plans its memory
    from the free device memory, so the blocks cached by PyTorch for earlier
    work would otherwise be unavailable to it. Called before every native
    entry; nothing else is changed.
    """
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        release_cache(int(device), None)


def _caller_device_kept(method):
    """compute() on CUDA devices gives the calling thread its current CUDA context and the current device of PyTorch
    back afterwards, also after an error (tenex._current_device). Its backend="torch" path makes the first device the current one only after the
    checks of the arguments. A call on the CPU touches no CUDA state."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        try:
            arguments = signature.bind(self, *args, **kwargs).arguments
            accelerator = arguments.get('accelerator')
            devices = arguments.get('devices')
            device_ids = self._resolve_accelerator_and_devices(
                self._accelerator if accelerator is None else accelerator,
                self._devices if devices is None else devices)
        except Exception:
            device_ids = []                     # the call raises the error itself
        # a call scope: the call holds its GPUs from its checks to its end (tenex._device_calls)
        with kept_current_device(bool(device_ids)), call_scope():
            return method(self, *args, **kwargs)
    return call


def _restores_verbosity(method):
    """verbose=None of a public call keeps the global setting of tenex.set_verbose; True or False applies to the
    call only, and the setting before the call is restored at its end (also after an error)."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def call(*args, **kwargs):
        try:
            verbose = signature.bind(*args, **kwargs).arguments.get('verbose')
        except TypeError:
            verbose = None                      # the call raises its own error
        if verbose is None:
            return method(*args, **kwargs)
        if not isinstance(verbose, (bool, np.bool_)):
            raise TypeError(f"verbose must be True, False or None; got {verbose!r}")
        before = is_verbose()
        set_verbose(bool(verbose))
        try:
            return method(*args, **kwargs)
        finally:
            set_verbose(before)
    return call


def _network_uses_cuda(self, *args, devices=None, **kwargs) -> bool:
    """Whether a call of infer_network() uses a CUDA device, from its arguments (no CUDA state is read): every call
    except one that it refuses, devices that name no GPU or no devices on an engine of accelerator='cpu'."""
    if devices is None:
        return getattr(self, '_accelerator', None) not in ('cpu', 'metal', 'mps')
    try:
        _check_network_devices(devices)
    except (TypeError, ValueError):             # a value that infer_network refuses before reading CUDA state
        return False
    return cuda_available(devices=devices)


def _check_network_devices(devices) -> None:
    """The type and value rules of infer_network(devices=...) that need no CUDA state (the rules of compute() except
    the GPUs of the host): 'auto', a GPU index or a list (tuple) of distinct GPU indices >= 0. A wrong type is a
    TypeError and a wrong value a ValueError, both naming devices."""
    if isinstance(devices, str):
        if devices == 'auto':
            return
        raise TypeError(f"devices must be 'auto', a GPU index or a list of GPU indices; got {devices!r}")
    if isinstance(devices, (int, np.integer)) and not isinstance(devices, (bool, np.bool_)):
        devices = [devices]
    if not isinstance(devices, (list, tuple)):
        raise TypeError(f"devices must be 'auto', a GPU index or a list of GPU indices; got {type(devices).__name__}")
    for index in devices:
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"devices must hold GPU indices (integers); got {index!r}")
    if not devices:
        raise ValueError("devices must name at least one GPU")
    if any(int(index) < 0 for index in devices):
        raise ValueError(f"devices must hold GPU indices >= 0; got {list(devices)!r}")
    if len({int(index) for index in devices}) != len(devices):
        raise ValueError(f"devices must not repeat a GPU; got {[int(index) for index in devices]!r}")


# Set while infer_network(method='trace') computes its TE (_trace_network): one-byte native bins stay uint8 (TRACE
# reads them in place), and the type of the 'torch' backend is given to the result afterwards when it is returned.
_ONE_BYTE_BINS = contextvars.ContextVar('tenex_one_byte_bins', default=False)


def _device_bins(bins: torch.Tensor, b_max: int) -> torch.Tensor:
    """The native bins on the device in the type of the 'torch' backend.

    The native backend returns uint8, uint16 or int32 bins. Like the host
    path, bins with b_max <= 127 become int8 and bins with b_max <= 32767
    int16; a type of the same width is a view of the same memory. While
    _ONE_BYTE_BINS is set, uint8 bins stay uint8 (no int16 copy).
    """
    if b_max <= 127:
        target = torch.int8
    elif b_max <= 32767:
        if _ONE_BYTE_BINS.get() and bins.dtype == torch.uint8:
            return bins
        target = torch.int16
    else:
        return bins
    if bins.element_size() == torch.tensor([], dtype=target).element_size():
        return bins.view(target)
    return bins.to(target)


def _is_default_quantile(value) -> bool:
    """Whether quantile= of compute() is its default 0.5 (a real number equal to 0.5)."""
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
            and value == 0.5)


def _check_max_gpu_memory(value) -> int:
    """max_gpu_memory= of compute(density='gaussian') as bytes: a positive integer, or a string of a number with an
    optional unit K, M, G or T (powers of 1024; '8G', '512 MiB'). TypeError for another type, ValueError for a value
    that is not positive or not readable."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, str)):
        raise TypeError(f"max_gpu_memory must be None, a number of bytes or a string such as '8G'; got {value!r}")
    from tenex.gaussian_te import _parse_bytes
    try:
        size = _parse_bytes(value)
    except (ValueError, OverflowError):
        size = None
    if size is None or size <= 0:
        raise ValueError(f"max_gpu_memory must be a positive number of bytes or a string such as '8G'; got {value!r}")
    return size


def _gemm_precision_level(value) -> str:
    """The level name ('float64', 'float32' or 'float16') of gemm_precision of the pairwise Gaussian GEMM."""
    from tenex.gaussian_te_paths import PRECISIONS
    return resolve_dtype(value, name='gemm_precision', allowed=PRECISIONS)


def _all_finite(data: np.ndarray) -> bool:
    """True when every value of a float32 array is finite. A finite sum (multithreaded) proves it, because any NaN
    or infinity makes the sum NaN or infinite; a non-finite sum (a real NaN or infinity, or an overflow of large
    finite values) is settled by the exact elementwise test."""
    if data.flags.writeable and np.isfinite(torch.from_numpy(data).sum().item()):
        return True
    return bool(np.isfinite(data).all())


# float32 holds every integer up to 2^24 in magnitude, and float32 values below 2^-126 in magnitude lose relative
# precision. A finite value from 2^128 - 2^103 on rounds to an infinite float32.
_FLOAT32_INTEGER_LIMIT = 2.0 ** 24
_FLOAT32_SMALLEST_NORMAL = 2.0 ** -126
_FLOAT32_OVERFLOW = 2.0 ** 128 - 2.0 ** 103


def _gene_label(index, variable_names) -> str:
    names = None if variable_names is None else np.asarray(variable_names)
    if names is not None and names.ndim == 1 and 0 <= index < names.shape[0]:
        return f"gene {str(names[index])!r}"
    return f"the gene in row {index}"


def _merged_values(values: np.ndarray, integers: bool, converted=None):
    """The first two distinct values of one gene that the float32 conversion makes one value, or None. A gene of
    integers counts every such pair, any other gene the pairs with a value below the smallest normal float32.
    ``values`` of an object array (exact Python numbers of series of several types) come with ``converted``, the
    float32 value of each."""
    if converted is None:
        distinct = np.unique(values)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            converted = distinct.astype(np.float32)
    else:
        distinct, first = np.unique(values, return_index=True)
        converted = np.asarray(converted)[first]
    same = np.flatnonzero(converted[1:] == converted[:-1])
    if not integers:
        small = np.asarray(np.abs(distinct) < _FLOAT32_SMALLEST_NORMAL, dtype=bool)
        same = same[small[same] | small[same + 1]]
    return None if same.size == 0 else (distinct[same[0]], distinct[same[0] + 1])


def _check_float32_gene(values: np.ndarray, label: str, integer_type: bool, large: bool, small: bool,
                        converted=None) -> None:
    """ValueError when the float32 conversion makes two distinct values of one gene one value: integers of a gene of
    integers (above 2^24, at every magnitude), or values below the smallest normal float32. With ``converted``
    (see :func:`_merged_values`), ``integer_type`` states whether every value is an integer."""
    integers = integer_type or (converted is None and bool(np.all(np.floor(values) == values)))
    if large and integers:
        pair = _merged_values(values, True, converted)
        if pair is not None:
            raise ValueError(
                f"{label}: the float32 conversion merges its distinct integer values {int(pair[0])} and "
                f"{int(pair[1])} (float32 holds every integer only up to 2^24 = 16777216); pass float32 data to "
                "accept the rounding, or scale the values")
    if small:
        pair = _merged_values(values, False, converted)
        if pair is not None:
            raise ValueError(
                f"{label}: the float32 conversion merges its distinct values {float(pair[0])!r} and "
                f"{float(pair[1])!r}, which lie below the smallest normal float32 (1.1754944e-38); scale the values")


def _overflow_error(label: str, value) -> ValueError:
    return ValueError(f"{label}: the value {float(value)!r} lies outside the float32 range (largest float32 "
                      "3.4028235e+38); scale the values")


@default_host_arithmetic()
def _float32_values(data, variable_axis: int = 0, variable_names=None, check_genes: bool = True) -> np.ndarray:
    """The C-contiguous float32 values of dense data whose variables (genes) lie along ``variable_axis``.

    float32 data are used as they are, without a check. Other numbers are converted, and before any NumPy warning
    and any device work the conversion is refused with ValueError naming the gene when a finite value lies outside
    the float32 range, when it would make two distinct values of a gene of integers one value (float32 holds
    every integer only up to 2^24), or when it would make two distinct values one value of which lies below
    the smallest normal float32. Other values are rounded to the nearest float32. NaN and infinite values pass
    unchanged (the engine rejects them). ``check_genes=False`` leaves the two checks of distinct values to the
    caller (a list of series checks each gene over all its series)."""
    values = np.asarray(data)
    if values.dtype == np.float32 or values.dtype.kind not in 'fiu' or values.dtype.itemsize <= 2 \
            or values.ndim < 1 or values.size == 0:
        return np.ascontiguousarray(values, dtype=np.float32)
    converted = np.empty(values.shape, dtype=np.float32)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        np.copyto(converted, values, casting='unsafe')
    integer_type = values.dtype.kind in 'iu'
    genes = np.moveaxis(values, variable_axis, 0)
    genes_converted = np.moveaxis(converted, variable_axis, 0)
    step = max(1, (1 << 22) // max(1, values.size // max(1, genes.shape[0])))
    for start in range(0, genes.shape[0], step):
        part = genes_converted[start:start + step]
        axes = tuple(range(1, part.ndim))
        if not integer_type:
            infinite = ~np.isfinite(part)
            if infinite.any():
                original = genes[start:start + step]
                outside = infinite & np.isfinite(original)
                if outside.any():
                    where = np.argwhere(outside)[0]
                    raise _overflow_error(_gene_label(start + int(where[0]), variable_names),
                                          original[tuple(where)])
        if not check_genes:
            continue
        magnitude = np.abs(part)
        large = np.any(magnitude >= _FLOAT32_INTEGER_LIMIT, axis=axes) if axes else magnitude >= _FLOAT32_INTEGER_LIMIT
        if integer_type:
            small = np.zeros(large.shape, dtype=bool)
        else:
            # A value below the smallest normal float32 converts to at most it in magnitude (also when it rounds
            # up to it). The check of the gene compares the values themselves.
            tiny = (magnitude <= _FLOAT32_SMALLEST_NORMAL) & (genes[start:start + step] != 0)
            small = np.any(tiny, axis=axes) if axes else tiny
        for gene in np.flatnonzero(large | small):
            row = np.asarray(genes[start + gene]).ravel()
            row = row[np.isfinite(row)] if not integer_type else row
            _check_float32_gene(row, _gene_label(start + int(gene), variable_names), integer_type,
                                bool(large[gene]), bool(small[gene]))
    return converted


@default_host_arithmetic()
def _float32_sparse_values(indptr, values, n_columns: int, variable_names=None) -> np.ndarray:
    """The float32 entries of compressed sparse rows (genes) with the checks of :func:`_float32_values`; the cells
    without an entry hold 0."""
    values = np.asarray(values)
    if values.dtype == np.float32 or values.dtype.kind not in 'fiu' or values.dtype.itemsize <= 2 \
            or values.size == 0:
        return np.ascontiguousarray(values, dtype=np.float32)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        converted = np.ascontiguousarray(values, dtype=np.float32)
    indptr = np.asarray(indptr, dtype=np.int64)
    first = int(indptr[0])

    def row_of(entries):
        return np.searchsorted(indptr, np.asarray(entries) + first, side='right') - 1

    integer_type = values.dtype.kind in 'iu'
    if not integer_type:
        outside = ~np.isfinite(converted) & np.isfinite(values)
        if outside.any():
            entry = int(np.flatnonzero(outside)[0])
            raise _overflow_error(_gene_label(int(row_of(entry)), variable_names), values[entry])
    magnitude = np.abs(converted)
    large = set(row_of(np.flatnonzero(magnitude >= _FLOAT32_INTEGER_LIMIT)).tolist())
    small = set() if integer_type else set(
        row_of(np.flatnonzero((magnitude <= _FLOAT32_SMALLEST_NORMAL) & (values != 0))).tolist())
    for gene in sorted(large | small):
        begin, end = int(indptr[gene]) - first, int(indptr[gene + 1]) - first
        row = values[begin:end]
        row = row[np.isfinite(row)] if not integer_type else row
        if end - begin < n_columns:
            row = np.append(row, row.dtype.type(0))
        _check_float32_gene(row, _gene_label(gene, variable_names), integer_type, gene in large, gene in small)
    return converted


def _join_segments(pieces, variable_names=None) -> tuple[np.ndarray, np.ndarray, float]:
    """A list of (n_steps_i, n_vars) series as one (T, n_vars) float32 array, the start of each series in it, and
    the seconds spent copying. Series that lie back to back in one C-contiguous float32 array (for example the
    pieces of np.split) are read in place; other series are joined into a new array (one copy of the data)."""
    arrays = [np.asarray(p) for p in pieces]
    if not arrays:
        raise ValueError("a list of series must not be empty")
    if any(a.ndim != 2 for a in arrays):
        raise ValueError("every series of a list must be a 2-D (n_steps, n_vars) array")
    n_vars = arrays[0].shape[1]
    if any(a.shape[1] != n_vars or a.shape[0] < 1 for a in arrays):
        raise ValueError("the series of a list must share n_vars and have at least one step each")
    lengths = np.array([a.shape[0] for a in arrays], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    view = _back_to_back(arrays)
    if view is not None:
        return view, starts, 0.0
    t0 = time.perf_counter()
    converted = [_float32_values(a, -1, variable_names, check_genes=False) for a in arrays]
    _check_float32_series(arrays, converted, variable_names)
    joined = np.concatenate(converted, axis=0)
    return joined, starts, time.perf_counter() - t0


def _check_float32_series(arrays, converted, variable_names=None) -> None:
    """The checks of :func:`_float32_values` for each gene over all the series of a list (``converted``: the float32
    values of each series). A gene whose converted values reach 2^24 in magnitude or reach the smallest normal
    float32 in some series takes the check of its values in every series together, as the values of one array
    (booleans count as the integers 0 and 1)."""
    numeric = [a.dtype.kind in 'biuf' for a in arrays]
    checked = [a.dtype.kind in 'fiu' and a.dtype != np.float32 and a.dtype.itemsize > 2 for a in arrays]
    if not any(checked):
        return
    n_vars = arrays[0].shape[1]
    large = np.zeros(n_vars, dtype=bool)
    small = np.zeros(n_vars, dtype=bool)
    for a, c, k in zip(arrays, converted, checked):
        if k:
            magnitude = np.abs(c)
            large |= np.any(magnitude >= _FLOAT32_INTEGER_LIMIT, axis=0)
            if a.dtype.kind == 'f':
                small |= np.any((magnitude <= _FLOAT32_SMALLEST_NORMAL) & (a != 0), axis=0)
    parts = [(a, c) for a, c, k in zip(arrays, converted, numeric) if k]
    one_type = len({a.dtype for a, _ in parts}) == 1
    for gene in np.flatnonzero(large | small):
        label = _gene_label(int(gene), variable_names)
        values, values_converted = [], []
        integers = True
        for a, c in parts:
            v, f = a[:, gene], c[:, gene]
            if a.dtype.kind == 'f':
                finite = np.isfinite(v)
                v, f = v[finite], f[finite]
                integers = integers and bool(np.all(np.floor(v) == v))
            values.append(v)
            values_converted.append(f)
        if one_type:
            _check_float32_gene(np.concatenate(values), label, parts[0][0].dtype.kind in 'iu',
                                bool(large[gene]), bool(small[gene]))
            continue
        # Series of several types: the values as exact Python numbers (int, float, Fraction), so that distinct
        # values of different types are compared exactly, with the float32 value of each.
        from fractions import Fraction
        exact = [np.array([Fraction(*x.as_integer_ratio()) for x in v], dtype=object)
                 if v.dtype.kind == 'f' and v.dtype.itemsize > 8 else v.astype(object) for v in values]
        _check_float32_gene(np.concatenate(exact), label, integers, bool(large[gene]), bool(small[gene]),
                            np.concatenate(values_converted))


def _back_to_back(arrays) -> Optional[np.ndarray]:
    """One view over float32 C-contiguous arrays that follow each other in the memory of one base array, else None."""
    def root(a):
        while isinstance(a.base, np.ndarray):
            a = a.base
        return a
    base = root(arrays[0])
    if not base.flags.c_contiguous:
        return None
    address = arrays[0].__array_interface__['data'][0]
    end = address
    for a in arrays:
        if a.dtype != np.float32 or not a.flags.c_contiguous or root(a) is not base \
                or a.__array_interface__['data'][0] != end:
            return None
        end += a.nbytes
    offset = address - base.__array_interface__['data'][0]
    if offset < 0 or offset + (end - address) > base.nbytes:
        return None
    return np.ndarray((int(sum(a.shape[0] for a in arrays)), arrays[0].shape[1]), dtype=np.float32, buffer=base,
                      offset=offset)


def _segments_from_ids(segment_ids, n_time: int) -> np.ndarray:
    """Segment starts from one label per sample: each run of equal consecutive labels is one segment. A label that
    appears again after another label is an error (the samples of a segment must be consecutive; sort them stably by
    label first)."""
    ids = np.asarray(segment_ids)
    if ids.ndim != 1 or ids.shape[0] != n_time:
        raise ValueError(f"segment_ids must be a 1-D array with one label per sample ({n_time}); got shape {ids.shape}")
    change = np.ones(n_time, dtype=bool)
    change[1:] = ids[1:] != ids[:-1]
    starts = np.flatnonzero(change).astype(np.int64)
    labels = ids[starts]
    unique, counts = np.unique(labels, return_counts=True)
    if np.any(counts > 1):
        again = unique[counts > 1][:3].tolist()
        raise ValueError(f"segment_ids: the samples of a segment must be consecutive; labels {again} appear in more "
                         f"than one run (sort the samples stably by segment label first)")
    return starts


def _series_columns(starts, n_time: int, work_time: int) -> tuple[np.ndarray, np.ndarray]:
    """(first column, end column) of each series on the time axis of the bins. starts holds the first sample of each
    series in the sample order. The bins have one column for each sample (work_time = n_time), or for FSBW-I the
    samples and the midpoints between consecutive samples (work_time = 2 n_time - 1): a series of n samples then
    spans 2 n - 1 columns, and the midpoint between the last sample of a series and the first of the next lies in
    no series."""
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.append(starts[1:], np.int64(n_time))
    if work_time == n_time:
        return starts, ends
    if work_time == 2 * n_time - 1:
        return 2 * starts, 2 * ends - 1
    raise ValueError(f"bins of {work_time} time points do not match the {n_time} samples of the series")


def _lag_pair_columns(starts, n_time: int, work_time: int, tau: int) -> np.ndarray:
    """The column t of every lag pair (t, t + tau) of the bins that lies within one series, in the order of the
    series and of time (int64). A series of at most tau columns gives no pair."""
    first, end = _series_columns(starts, n_time, work_time)
    parts = [np.arange(s, e - tau, dtype=np.int64) for s, e in zip(first.tolist(), end.tolist()) if e - s > tau]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def _lag_pair_bins(bins: torch.Tensor, past: np.ndarray, tau: int) -> torch.Tensor:
    """The bins of the lag pairs of segmented data, (n_vars, 2 L, K) for the L columns ``past``: the values at t in
    the columns 0 to L - 1 and at t + tau in the columns L to 2 L - 1, so that a TE over the lag L of these bins
    counts exactly the pairs within the series. Made on the device of the bins when it has room for them (the index
    of the columns, the bins at t, the index of t + tau, the bins at t + tau and the joined output, held at one time,
    in the segments of the PyTorch allocator), else on the host (the same values)."""
    half = int(bins.shape[0]) * len(past) * int(bins.shape[2]) * bins.element_size()
    if bins.is_cuda:
        from tenex._memory_plan import fits
        from tenex.kernels import available_device_bytes
        if not fits(available_device_bytes(bins.device), 8 * len(past), half, 8 * len(past), half, 2 * half,
                    device=bins.device):
            bins = bins.cpu()
    index = torch.as_tensor(past, dtype=torch.int64, device=bins.device)
    return torch.cat((bins.index_select(1, index), bins.index_select(1, index + int(tau))), dim=1).contiguous()


def _series_info(segments, n_samples: int) -> dict:
    """The keys of the run information that a result of several series takes (segments, n_samples), else none."""
    if segments is None:
        return {}
    return {'segments': np.array(segments, dtype=np.int64), 'n_samples': int(n_samples)}


def _point_segments(starts, n_samples: int, work_time: int, n_components: int) -> Optional[list]:
    """The segment starts of the rows of POINT (run_point): rows of K components one after the other in blocks of
    work_time columns, each series of each component one segment, and for FSBW-I the midpoint between two series
    one segment of one column, which enters no lag pair (tau >= 1). None for one series of one component."""
    if starts is None and n_components == 1:
        return None
    first, end = _series_columns(np.zeros(1, dtype=np.int64) if starts is None else starts, n_samples, work_time)
    if work_time != n_samples:
        first = np.sort(np.concatenate((first, end[:-1])))
    return [int(c * work_time + s) for c in range(n_components) for s in first.tolist()]


def _trace_bins(bins, segments, tau: int, n_samples: int):
    """(bins, lag) that TRACE takes for the TE of a result: for a result of several series (segments, the first
    sample of each series, with n_samples samples) the bins of its lag pairs within the series, the values at t
    followed by the values at t + tau, and their lag L, so that TRACE counts exactly those pairs. Else the bins and
    tau as they are. bins is a host array or a tensor ((n, T) or (n, T, K))."""
    if segments is None:
        return bins, tau
    past = _lag_pair_columns(segments, int(n_samples), int(bins.shape[1]), int(tau))
    if past.size == 0:
        raise ValueError(f"tau={tau} leaves no lag pair: a lag pair lies within one series, and no series of the "
                         f"result is longer than tau")
    if isinstance(bins, torch.Tensor):
        index = torch.as_tensor(past, dtype=torch.int64, device=bins.device)
        return torch.cat((bins.index_select(1, index), bins.index_select(1, index + int(tau))), dim=1), len(past)
    bins = np.asarray(bins)
    return np.concatenate((bins[:, past], bins[:, past + int(tau)]), axis=1), len(past)


def _condition_rows(conditions, n_time: int, segment_shape=None, piece_lengths=None, total_counts=None):
    """Conditions as (m, T) float64 rows, their names (None without names) and the sources of the conditions given
    by name (None without them). Accepted: an array of shape (T,), (T, m) or (m, T); (n_segments, n_steps) or
    (n_segments, n_steps, m) for 3-D data; a list with one (n_steps_i,) or (n_steps_i, m) array per series for a
    list of series; or a dict {name: one condition in any of these forms}. A shape that matches several forms with
    different values is an error. The name 'log_total_counts' (the string alone, the dict entry
    {'log_total_counts': 'auto'} or an item of a list of conditions) is log(1 + n) (conditions.log1p_float64, the
    same bits on every machine) of the float64 total counts n of each sample from total_counts(), a callable that
    returns them in the sample order with their source."""
    if _conditions.is_request(conditions):
        return _named_condition_rows(conditions, n_time, segment_shape, piece_lengths, total_counts)
    if isinstance(conditions, dict):
        if not conditions:
            raise ValueError("conditions must not be an empty dict")
        rows, names = [], []
        for name, value in conditions.items():
            if not isinstance(name, str):
                raise ValueError(f"condition names must be strings; got {name!r}")
            r, _, _ = _condition_rows(value, n_time, segment_shape, piece_lengths)
            if r.shape[0] != 1:
                raise ValueError(f"condition {name!r} must be one series; got {r.shape[0]}")
            rows.append(r)
            names.append(name)
        return np.ascontiguousarray(np.vstack(rows)), names, None
    forms = ['(T,)', '(T, m)', '(m, T)']
    if segment_shape is not None:
        forms += ['(n_segments, n_steps)', '(n_segments, n_steps, m)']
    if piece_lengths is not None:
        forms += ['a list of (n_steps_i,) or (n_steps_i, m) arrays, one per series']
    if isinstance(conditions, (list, tuple)) and piece_lengths is not None \
            and len(conditions) == len(piece_lengths) and all(np.ndim(c) >= 1 for c in conditions):
        parts = []
        for c, n_i in zip(conditions, piece_lengths):
            a = np.asarray(c, dtype=np.float64)
            if a.ndim == 1 and a.shape[0] == n_i:
                a = a[:, None]
            if a.ndim != 2 or a.shape[0] != n_i:
                raise ValueError(f"conditions of a series of {n_i} steps must be ({n_i},) or ({n_i}, m); got {a.shape}")
            parts.append(a)
        if len({a.shape[1] for a in parts}) != 1:
            raise ValueError("the conditions of every series must have the same number of conditions")
        return np.ascontiguousarray(np.concatenate(parts, axis=0).T), None, None
    a = np.asarray(conditions, dtype=np.float64)
    found = []
    if a.ndim == 1 and a.shape[0] == n_time:
        found.append(a[None, :])
    if a.ndim == 2:
        if a.shape[1] == n_time:
            found.append(a)
        if a.shape[0] == n_time:
            found.append(a.T)
        if segment_shape is not None and a.shape == tuple(segment_shape):
            found.append(a.reshape(1, n_time))
    if a.ndim == 3 and segment_shape is not None and a.shape[:2] == tuple(segment_shape):
        found.append(a.reshape(n_time, a.shape[2]).T)
    if not found:
        raise ValueError(f"conditions of shape {a.shape} match none of the forms {', '.join(forms)} for {n_time} "
                         f"samples")
    if any(x.shape != found[0].shape or not np.array_equal(x, found[0]) for x in found[1:]):
        raise ValueError(f"conditions of shape {a.shape} are ambiguous: they fit more than one of the forms "
                         f"{', '.join(forms)}; give them as (m, T) rows or as a dict of single conditions")
    return np.ascontiguousarray(found[0]), None, None


def _named_condition_rows(conditions, n_time: int, segment_shape, piece_lengths, total_counts):
    """_condition_rows of conditions that name 'log_total_counts': the string alone, a dict with the entry
    {'log_total_counts': 'auto'} (or 'log_total_counts') besides single conditions, or a list of conditions with the
    string as an item. The rows of the other items of a list are named 'condition_<k>', k their row."""
    name = _conditions.LOG_TOTAL_COUNTS
    if isinstance(conditions, str):
        items, kind = [(name, conditions)], 'str'
    elif isinstance(conditions, dict):
        items, kind = list(conditions.items()), 'dict'
    else:
        items, kind = [(None, c) for c in conditions], 'list'
    rows, names, sources = [], [], {}
    for key, value in items:
        if isinstance(value, str):
            if kind == 'dict' and (key != name or value not in _conditions._REQUESTS):
                raise ValueError(f"conditions: the strings 'auto' and {name!r} are values of the entry {name!r} "
                                 f"only; got {{{key!r}: {value!r}}}")
            if kind != 'dict' and value != name:
                raise ValueError(f"conditions: unknown condition name {value!r}; the name TENEX computes is {name!r}")
            if name in sources:
                raise ValueError(f"conditions: {name!r} is given more than once")
            if total_counts is None:
                raise ValueError(f"conditions {name!r} needs the total counts of the engine")
            values, source = total_counts()
            vprint(f"[TENEX] condition {name!r}: log(1 + total counts) from {source}")
            rows.append(_conditions.log1p_float64(values)[None, :])
            names.append(name)
            sources[name] = source
            continue
        r, _, _ = _condition_rows(value, n_time, segment_shape, piece_lengths)
        if kind == 'dict':
            if not isinstance(key, str):
                raise ValueError(f"condition names must be strings; got {key!r}")
            if r.shape[0] != 1:
                raise ValueError(f"condition {key!r} must be one series; got {r.shape[0]}")
            names.append(key)
        else:
            first = len(names)
            names.extend(f'condition_{first + j}' for j in range(r.shape[0]))
        rows.append(r)
    if len(set(names)) != len(names):
        raise ValueError(f"conditions: the names {names} are not unique")
    return np.ascontiguousarray(np.vstack(rows)), names, sources


def _te_output_flags(te_outputs) -> tuple:
    """(te, partial correlation, p-value) flags of the te_outputs option of infer_network: a name or a collection of
    names of gaussian_te.OUTPUTS that includes 'te'. Another type (None, a number, bytes) or an item that is not a
    str raises a TypeError, and another name or a collection without 'te' a ValueError, both naming te_outputs."""
    from tenex.gaussian_te import OUTPUTS
    from tenex.gaussian_te import output_flags
    if isinstance(te_outputs, str):
        names = (te_outputs,)
    elif isinstance(te_outputs, (bytes, bytearray)) or not hasattr(te_outputs, '__iter__'):
        names = None
    else:
        names = tuple(te_outputs)
    if names is None or not all(isinstance(name, str) for name in names):
        raise TypeError(f"te_outputs must be a name or a collection of names of {OUTPUTS} that includes 'te'; "
                        f"got {te_outputs!r}")
    if any(name not in OUTPUTS for name in names) or 'te' not in names:
        raise ValueError(f"te_outputs must be a subset of {OUTPUTS} that includes 'te'; got {te_outputs!r}")
    return output_flags(names)


def _transposed(matrix: np.ndarray, block: int = 1024) -> np.ndarray:
    """np.ascontiguousarray(matrix.T) of a square C-ordered matrix: a transposed copy when a second matrix fits the
    host memory available (or that memory is unknown), else the matrix transposed in its own memory (tiles of block
    x block values swapped through one temporary tile; the tile size sets the speed only). The values are the
    same."""
    from tenex._memory_plan import host_room
    available = host_room()
    if available is None or matrix.nbytes <= available or not matrix.flags.writeable:
        return np.ascontiguousarray(matrix.T)
    n = matrix.shape[0]
    for i0 in range(0, n, block):
        i1 = min(i0 + block, n)
        diagonal = matrix[i0:i1, i0:i1]
        diagonal[...] = diagonal.T.copy()
        for j0 in range(i1, n, block):
            j1 = min(j0 + block, n)
            upper = matrix[i0:i1, j0:j1].copy()
            matrix[i0:i1, j0:j1] = matrix[j0:j1, i0:i1].T
            matrix[j0:j1, i0:i1] = upper.T
    return matrix


class _DenseRows:
    """The (n_vars, T) dense float32 rows of compressed sparse rows (tenex.native.SparseRows), made one slice of
    rows at a time: ``rows[start:stop]`` holds the values of ``toarray()[start:stop]``. The binning of the 'torch'
    backend reads its chunks of genes from it, so the whole dense matrix is never made on the host."""

    def __init__(self, sparse_rows):
        self._sparse = sparse_rows
        self.shape = tuple(sparse_rows.shape)
        self.ndim = 2
        self.dtype = np.dtype(np.float32)

    def __getitem__(self, index):
        if not isinstance(index, slice):
            raise TypeError("rows of compressed sparse data are read as a slice")
        start, stop, step = index.indices(self.shape[0])
        if step != 1:
            raise ValueError("rows of compressed sparse data are read as a slice of consecutive rows")
        stop = max(start, stop)
        indptr = self._sparse.indptr
        lo, hi = int(indptr[start]), int(indptr[stop])
        dense = np.zeros((stop - start, self.shape[1]), dtype=np.float32)
        rows = np.repeat(np.arange(stop - start), np.diff(indptr[start:stop + 1]))
        dense[rows, self._sparse.indices[lo:hi]] = self._sparse.values[lo:hi]
        return dense



# The arguments of gaussian_te.compute in path_choice['pinned'] under the names of compute(density='gaussian'), so that
# compute(**result.path_choice['pinned']) gives the same bits again.
_PINNED_NAMES = {'sparse': 'sparse_sources', 'target_tile': 'batch_targets'}

# Keep the legacy signature while distinguishing an explicit native request.
class _DefaultBackend(str):
    pass


_DEFAULT_BACKEND = _DefaultBackend("native")


class TransferEntropyEngine:
    """
    High-performance Transfer Entropy computation engine.

    Computes pairwise TE for all variable pairs in a multivariate time series.
    Kernel selection is automatic based on data characteristics and hardware.

    Parameters
    ----------
    data           : (n_vars, T) float32 ndarray — multivariate time series,
                     ordered along the time axis (column index = time step).
                     With density='gaussian' it may also be sample-major
                     (see ``layout``), which the GPU path reads in place.
    variable_names : (n_vars,) str ndarray — name for each variable.
    sources        : (optional) str ndarray — subset of variable_names to
                     use as TE sources. If None, all pairs are computed. The
                     items have the type of variable_names and are checked by
                     tenex.inference.source_names (one rule for every entry).
    accelerator    : 'auto' (default), 'cuda', 'cpu', 'metal', or 'mps'. Default device of
                     ``compute()``.
    devices        : 'auto' (default, all GPUs), int (one GPU index), or
                     list[int] (GPU indices). Default GPUs of ``compute()``.
    backend        : 'native' (default) or 'torch'. Default implementation
                     of ``compute()``; see ``compute()``.
    layout         : 'auto' (default): (n_vars, T) for 2-D data and
                     (n_segments, n_steps, n_vars) for 3-D data, for
                     example cells x time points x genes, each segment a
                     series of n_steps (the segments are then implied);
                     'variables_first' (n_vars, T); 'samples_first'
                     (T, n_vars), for example a cells x genes matrix;
                     'segments_first' the 3-D form. data may also be a
                     list of (n_steps_i, n_vars) series of any lengths, one
                     for each segment (the segments are then implied).
                     density='gaussian' reads the sample-major forms in
                     place, without a transpose on the host.
                     'samples_first' applies to density='gaussian' only.
                     With density='histogram' the series of the 3-D form
                     or of a list are joined into (n_vars, T) rows on the
                     host (one copy), the bins are computed from all their
                     samples, and every lag pair lies within one series
                     (see compute()).

                     data may also be a SciPy sparse matrix (CSR, CSC or
                     another format; the native histogram TE on the GPU
                     transfers only its entries, and the default FSBW-L bins
                     are computed from them; other paths make it dense on
                     first use) or an AnnData: its X
                     (cells x genes; a sparse X stays sparse) in the order
                     of its cells,
                     with layout 'auto' read as 'samples_first' and
                     'variables_first' transposed once (for
                     density='histogram'); variable_names default to
                     its var_names.
    total_counts   : optional total counts (UMIs) of each sample over all
                     genes, in the sample order of the engine: (T,), or
                     (n_segments, n_steps) for 3-D data, or a list with
                     one (n_steps_i,) array per series for a list of
                     series. conditions='log_total_counts' of
                     compute(density='gaussian') uses log(1 + n) of these
                     values in float64. Without them the counts come from
                     the AnnData given as data (adata.obs['total_counts'],
                     adata.obs['nCount_RNA'], then the row sums of
                     adata.layers['counts'], adata.raw.X or adata.X that
                     hold non-negative integers), or else from the engine
                     data itself when it holds non-negative integer
                     counts; otherwise the request raises an error.
    total_counts_over_given_genes : True states that the variables given
                     to the engine are all genes of the cells, so their
                     sums are the total counts; without it a sum over the
                     given genes only (the engine data, or adata.X or
                     adata.layers['counts'] of an AnnData) issues a
                     warning. Default False.
    """

    def __init__(
        self,
        data: np.ndarray,
        variable_names: Optional[np.ndarray] = None,
        sources: Optional[np.ndarray] = None,
        *,
        accelerator: str = "auto",
        devices: Union[int, list, str, None] = "auto",
        backend: str = _DEFAULT_BACKEND,
        layout: str = "auto",
        total_counts=None,
        total_counts_over_given_genes: bool = False,
    ):
        # An AnnData: X (cells x genes) in the order of the cells; its total counts are found on request.
        self._anndata = None
        if _conditions.is_anndata(data):
            data, variable_names, layout = self._anndata_input(data, variable_names, layout)
        if data is None or variable_names is None:
            raise ValueError(
                "data and variable_names are required.\n"
                "For scRNA-seq data, use tenex.io.load_scrna() to construct "
                "a TransferEntropyEngine from expression / pseudotime / branch."
            )
        if not isinstance(total_counts_over_given_genes, (bool, np.bool_)):
            raise TypeError("total_counts_over_given_genes must be True or False")
        self._total_counts_over_given_genes = bool(total_counts_over_given_genes)
        # A list of series (n_steps_i, n_vars), one per segment: sample-major data with the segments implied.
        self._piece_starts = None
        self._join_seconds = 0.0
        if isinstance(data, (list, tuple)):
            if layout not in ('auto', 'samples_first'):
                raise ValueError("a list of series takes layout 'auto'; each series is (n_steps, n_vars)")
            data, self._piece_starts, self._join_seconds = _join_segments(data, variable_names)
            layout = 'samples_first'
        # Store one canonical float32 representation for transfer and caching.
        # Discretization separately reproduces FastTENET's F-contiguous aligned
        # matrix reduction order, so bins do not depend on the caller's layout.
        # A SciPy sparse matrix is kept as compressed gene rows (SparseRows); the dense values are made on first
        # use by a path that needs them (the native histogram TE on the GPU reads the entries).
        self._dense = None
        self._sparse_rows = None
        if _conditions._is_sparse(data):
            from tenex.native import SparseRows
            self._layout = self._check_layout(layout, 2)
            rows = data if self._layout == 'variables_first' else data.T
            if rows.dtype != np.float32:
                rows = rows.tocsr()
                if not rows.has_canonical_format:
                    # Repeated entries of a cell are summed in the type of the data before the conversion.
                    rows = rows.copy()
                    rows.sum_duplicates()
                rows = type(rows)((_float32_sparse_values(rows.indptr, rows.data, rows.shape[1], variable_names),
                                   rows.indices, rows.indptr), shape=rows.shape)
            self._sparse_rows = SparseRows.from_scipy(rows)
            shape = tuple(int(n) for n in data.shape)
            if 0 in shape:
                raise ValueError(f"data must be non-empty; got shape {shape}")
            if not _all_finite(self._sparse_rows.values):
                raise ValueError("data contains NaN or infinite values")
        else:
            values = np.asarray(data)
            self._layout = self._check_layout(layout, values.ndim)
            self._dense = _float32_values(values, 0 if self._layout == 'variables_first' else -1, variable_names)
            shape = self._dense.shape
            if self._dense.size == 0:
                raise ValueError(f"data must be non-empty; got shape {shape}")
            if not _all_finite(self._dense):
                raise ValueError("data contains NaN or infinite values")
        self._data_shape = shape
        self._variable_names = np.asarray(variable_names)
        if self._variable_names.ndim != 1:
            raise ValueError(
                f"variable_names must be 1-D; got shape {self._variable_names.shape}"
            )
        n_vars = shape[0] if self._layout == 'variables_first' else shape[-1]
        self._n_vars = n_vars
        if self._variable_names.shape[0] != n_vars:
            raise ValueError(
                f"variable_names length ({self._variable_names.shape[0]}) must match "
                f"the number of variables ({n_vars})"
            )
        if len(np.unique(self._variable_names)) != n_vars:
            raise ValueError("variable_names must be unique")
        if sources is not None:
            from tenex.inference import source_names
            _src = source_names(sources, self._variable_names)    # the checks of every entry
            # Copy so later mutation of the caller's array cannot change which
            # rows downstream inference treats as computed.
            self._sources = _src.copy()
        else:
            self._sources = None
        self._apple_group = ()
        self._accelerator = self._check_accelerator(accelerator)
        self._devices = devices
        self._backend = self._check_backend(backend)
        self._default_backend = backend is _DEFAULT_BACKEND
        self._result_matrix = None
        # The last result of the native backend when it is device-resident:
        # the engine refers to it instead of holding the device arrays.
        self._last_result = None
        self._bin_arrs_cache: dict = {}
        self._pairs_cache: dict = {}
        self._last_run_info: Optional[dict] = None
        # total counts of each sample (float64, sample order) and their source, found once on request
        self._total_counts = None
        if total_counts is not None:
            self._total_counts = (self._given_total_counts(total_counts), 'total_counts= of the engine')

    def _anndata_input(self, adata, variable_names, layout):
        """(data, variable names, layout) of an AnnData given as data: X (cells x genes) as 'samples_first', or
        transposed once for 'variables_first'."""
        values = adata.X
        if values is None:
            raise ValueError("adata.X is empty")
        if not _conditions._is_sparse(values):     # a sparse X stays sparse (the engine keeps its entries)
            values = np.asarray(values)
        if len(values.shape) != 2:
            raise ValueError("adata.X must be two-dimensional")
        if layout in ('auto', 'samples_first'):
            layout = 'samples_first'
        elif layout == 'variables_first':
            values = values.T
        else:
            raise ValueError(f"an AnnData takes layout 'auto' ('samples_first', cells x genes) or "
                             f"'variables_first'; got {layout!r}")
        if variable_names is None:
            variable_names = np.asarray(adata.var_names)
        self._anndata = adata
        return values, variable_names, layout

    def _sample_shape(self):
        """(number of samples T, (n_segments, n_steps) of 3-D data or None, the lengths of the series of a list or
        None): the forms of a value per sample."""
        shape = self._data_shape
        if self._layout == 'variables_first':
            n_time = shape[1]
        elif self._layout == 'samples_first':
            n_time = shape[0]
        else:
            n_time = shape[0] * shape[1]
        segment_shape = tuple(shape[:2]) if self._layout == 'segments_first' else None
        piece_lengths = None if self._piece_starts is None else np.diff(np.append(self._piece_starts, n_time))
        return n_time, segment_shape, piece_lengths

    def _given_total_counts(self, total_counts) -> np.ndarray:
        """total_counts= of the engine as float64 values in the sample order (a form of one condition)."""
        if isinstance(total_counts, (str, dict)):
            raise TypeError("total_counts must be an array of one value per sample")
        if not isinstance(total_counts, (list, tuple)):
            total_counts = _conditions.per_sample_values(total_counts, 'total_counts')
        n_time, segment_shape, piece_lengths = self._sample_shape()
        rows, _, _ = _condition_rows(total_counts, n_time, segment_shape, piece_lengths)
        if rows.shape[0] != 1:
            raise ValueError(f"total_counts must be one value per sample; got {rows.shape[0]} rows")
        return _conditions.per_sample_values(rows[0], 'total_counts')

    def _sample_total_counts(self):
        """(float64 total counts of each sample in the sample order, their source), from the first source that
        applies: total_counts= of the engine; the AnnData given as data; the engine data when it holds non-negative
        integer counts. Found once and kept; an error when no source applies."""
        if self._total_counts is not None:
            return self._total_counts
        n_time = self._sample_shape()[0]
        if self._anndata is not None:
            values, found = _conditions.anndata_total_counts(self._anndata, n_time, self._n_vars,
                                                             self._total_counts_over_given_genes)
            reasons = None if values is not None else found
        elif self._dense is None:
            # sparse input: the sums over the genes of each sample through the stored values (gene rows)
            import scipy.sparse
            rows = self._sparse_rows
            matrix = scipy.sparse.csr_matrix((rows.values, rows.indices, rows.indptr), shape=rows.shape)
            sums, reason = _conditions.integer_sums(matrix, 0)
        else:
            data = self._data if self._layout != 'segments_first' else self._data.reshape(n_time, self._n_vars)
            sums, reason = _conditions.integer_sums(data, 0 if self._layout == 'variables_first' else 1)
        if self._anndata is None:
            values = None if sums is None else sums.astype(np.float64)
            found = f'sums over the {self._n_vars:,} variables of the engine data'
            reasons = None if sums is not None else [f'the engine data: {reason}']
            if values is not None and not self._total_counts_over_given_genes:
                _conditions.warn_given_genes(found, self._n_vars)
        if values is None:
            raise ValueError(
                f"conditions {_conditions.LOG_TOTAL_COUNTS!r} needs the total counts of each sample over all genes, "
                f"from raw counts, and no source applies ({'; '.join(reasons)}). {_conditions.PROVIDE}")
        self._total_counts = (values, found)
        self._anndata = None                    # the values are kept; the AnnData is no longer referenced
        return self._total_counts

    @staticmethod
    def _check_layout(layout, ndim: int) -> str:
        layouts = ('auto', 'variables_first', 'samples_first', 'segments_first')
        if layout not in layouts:
            raise ValueError(f"layout must be one of {layouts}; got {layout!r}")
        if layout == 'auto':
            layout = 'segments_first' if ndim == 3 else 'variables_first'
        need = 3 if layout == 'segments_first' else 2
        if ndim != need:
            form = {'variables_first': '(n_vars, T)', 'samples_first': '(T, n_vars)',
                    'segments_first': '(n_segments, n_steps, n_vars)'}[layout]
            raise ValueError(f"layout {layout!r} needs a {need}-D array {form}; got {ndim}-D data")
        return layout

    @property
    def variable_names(self) -> np.ndarray:
        """Variable names array, shape (n_vars,)."""
        return self._variable_names

    # ── Cache management ───────────────────────────────────────────────────────

    def clear_cache(self):
        """Drop the cached bins and pair arrays of the engine and give the blocks of the PyTorch allocator that hold
        no tensor back to the device. The engine keeps its last result (the TE result of the last call, with its
        device copies); a result that the caller holds keeps its device copies too."""
        self._bin_arrs_cache.clear()
        self._pairs_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Device resolution (PyTorch Lightning–style) ─────────────────────────

    @staticmethod
    def _check_accelerator(accelerator) -> str:
        if not isinstance(accelerator, str):
            raise TypeError("accelerator must be 'auto', 'cuda', 'metal', 'mps', or 'cpu'")
        accel = accelerator.strip().lower()
        if accel == 'gpu':
            return 'cuda'
        if accel not in ("auto", "cuda", "cpu", "metal", "mps"):
            raise ValueError(
                f"Unknown accelerator '{accelerator}'. "
                f"Choose from: 'auto', 'cuda', 'cpu', 'metal', 'mps'"
            )
        return accel

    @staticmethod
    def _check_backend(backend) -> str:
        if not isinstance(backend, str):
            raise TypeError("backend must be 'native' or 'torch'")
        value = backend.strip().lower()
        if value not in ("native", "torch"):
            raise ValueError(f"Unknown backend '{backend}'. Choose from: 'native', 'torch'")
        return value

    @staticmethod
    def _resolve_accelerator_and_devices(
        accelerator: str = "auto",
        devices: Union[int, list, str, None] = "auto",
    ) -> list[int]:
        """Resolve ``accelerator`` + ``devices`` to a list of CUDA device indices.

        An empty list means no CUDA devices. Metal uses host binning.

        Parameters
        ----------
        accelerator : "auto" | "cuda" | "cpu" | "metal" | "mps"
            "auto" — GPU if available, else CPU.
            "cpu"  — force CPU (``devices`` is ignored).
            "cuda" — require CUDA; raises if unavailable.
        devices : "auto" | int | list[int] | None
            "auto"/None — all available GPUs (when accelerator="cuda"/"auto").
            int         — one GPU index, e.g. 1 for GPU 1.
            list[int]   — specific GPU indices, e.g. [0, 2].
        """
        accel = TransferEntropyEngine._check_accelerator(accelerator)
        if accel == "mps":
            if devices is not None and not (isinstance(devices, str) and devices == "auto"):
                raise ValueError("accelerator='mps' does not accept CUDA device indices")
            return []

        # ── CPU path ─────────────────────────────────────────────────────
        if accel == "metal":
            from tenex.kernels.backends import backends
            if devices is not None and not (isinstance(devices, str) and devices == "auto"):
                raise ValueError("Metal uses one MPS device, omit devices")
            backends.get('metal').capabilities(())
            return []  # CUDA IDs only. Metal stages bins and returns scores on the host.
        if accel == "cpu":
            return []

        # ── Auto path ────────────────────────────────────────────────────
        if accel == "auto":
            if not torch.cuda.is_available():
                return []
            # fall through to GPU logic with devices
        elif not torch.cuda.is_available():
            raise RuntimeError(
                "accelerator='cuda' but no CUDA device is available"
            )

        # ── GPU path: resolve devices ────────────────────────────────────
        all_gpus = get_device_list()

        if devices is None or (isinstance(devices, str) and devices == "auto"):
            return all_gpus

        # An integer is a GPU index, never a GPU count.
        given = devices
        if isinstance(devices, (int, np.integer)) and not isinstance(devices, bool):
            devices = [int(devices)]

        if isinstance(devices, (list, tuple)):
            ids = []
            for d in devices:
                if (not isinstance(d, (int, np.integer))
                        or isinstance(d, bool)):
                    raise TypeError(
                        f"GPU indices must be integers (got {d!r})")
                if int(d) not in all_gpus:
                    raise ValueError(
                        (f"devices={given!r} names no GPU of this host " if given is not devices else
                         f"devices={given!r} holds {d!r}, which names no GPU of this host ")
                        + f"(GPU indices of this host: {all_gpus})"
                    )
                ids.append(int(d))
            if not ids:
                raise ValueError("devices must name at least one GPU")
            if len(set(ids)) != len(ids):
                raise ValueError(f"devices must not repeat a GPU (got {ids})")
            return ids

        raise TypeError(
            f"devices must be 'auto', int, list[int], or None "
            f"(got {type(devices).__name__})"
        )

    @staticmethod
    def _primary_device(device_ids: list[int]) -> torch.device:
        if not device_ids:
            return torch.device('cpu')
        return torch.device(f'cuda:{device_ids[0]}')

    # ── Data access ────────────────────────────────────────────────────────

    @property
    def _data(self) -> np.ndarray:
        """The dense float32 data in the layout of the engine (made from sparse input on first use)."""
        if self._dense is None:
            dense = self._sparse_rows.toarray()
            self._dense = dense if self._layout == 'variables_first' else np.ascontiguousarray(dense.T)
        return self._dense

    def _series_starts(self) -> Optional[np.ndarray]:
        """The first sample of each series of a list of series or of the 3-D layout in the sample order (one entry
        for one series), else None."""
        if self._piece_starts is not None:
            return self._piece_starts
        if self._layout == 'segments_first':
            n_segments, n_steps = (int(n) for n in self._data_shape[:2])
            return np.arange(0, n_segments * n_steps, n_steps, dtype=np.int64)
        return None

    def _segment_starts(self) -> Optional[np.ndarray]:
        """The series starts of data of several series, whose lag pairs lie within each series, else None (one
        series is the (n_vars, T) matrix of its samples)."""
        starts = self._series_starts()
        return None if starts is None or len(starts) < 2 else starts

    def _get_aligned_data(self) -> np.ndarray:
        if self._layout != 'variables_first':
            if self._series_starts() is None:
                raise ValueError(f"the {self._layout!r} layout applies only to density='gaussian'")
            # the series of a list or of the 3-D layout joined into (n_vars, T) rows (one host copy)
            return np.ascontiguousarray(self._data.reshape(-1, self._n_vars).T)
        return self._data

    def _get_aligned_rows(self):
        """The (n_vars, T) rows for the native GPU backend: the compressed rows of sparse input (only their entries
        are transferred), else the dense data."""
        if self._layout != 'variables_first':
            if self._series_starts() is not None:
                return self._get_aligned_data()
            raise ValueError(f"the {self._layout!r} layout applies only to density='gaussian'")
        if self._sparse_rows is not None and self._dense is None:
            return self._sparse_rows
        return self._data

    def _binning_rows(self):
        """The (n_vars, T) rows for the FSBW-L binning of backend='torch' on the GPU, which reads chunks of genes:
        the dense rows of sparse input one chunk at a time (_DenseRows), else the rows of _get_aligned_data (also
        the joined rows of several series)."""
        if self._layout != 'variables_first':
            return self._get_aligned_data()
        if self._sparse_rows is not None and self._dense is None:
            return _DenseRows(self._sparse_rows)
        return self._data

    @staticmethod
    def _merge_fits(bin_arrs, device) -> bool:
        """Whether a merge of the bins on ``device`` (coarsen_bins of a copy) fits the memory available there:
        the copy, and for bins wider than int8 the narrower copy of the result and the temporaries of one row
        (int8 bins are merged in place)."""
        from tenex.kernels import available_device_bytes
        from tenex.kernels import reserved_bytes
        width = bin_arrs.element_size()
        blocks = [bin_arrs.nelement() * width]
        if width > 1:
            row = bin_arrs[0].nelement()
            blocks += [bin_arrs.nelement(), row * width, row * 4, row * 4, row * 4, row * width]
        return reserved_bytes(*blocks, device=device) <= available_device_bytes(device)

    # ── Discretization (cached per-device) ──────────────────────────────────

    def _drop_device_bins(self, device) -> None:
        """Remove the device copies of the bin cache on ``device`` (their host copies stay): the memory of the bins
        goes back to the plans of the call."""
        name = str(device)
        for key in [key for key in self._bin_arrs_cache if key[-1] == name]:
            del self._bin_arrs_cache[key]

    @staticmethod
    def _host_entry(bin_arrs, n_bins, b_max, n_per_var):
        """The host entry of the bin cache: host copies of device tensors; a host tensor itself (no second copy:
        the routes copy the bins before they change them)."""
        def host(value):
            return value.cpu() if isinstance(value, torch.Tensor) else value
        return host(bin_arrs), host(n_bins), b_max, host(n_per_var)

    def _cached_bins(self, base_key, device, make):
        """The bins of one binning setting (base_key) for ``device``, from the cache of the engine: on ``device``
        when they fit the memory available there, else on the host (the caller then moves rows of them). The host
        copy is kept for every setting, the device copy only for the setting of the last call on that device.
        ``make(host_when_short)`` computes the bins."""
        dev_key = (*base_key, str(device))
        if dev_key in self._bin_arrs_cache:
            return self._bin_arrs_cache[dev_key]
        if device.type == 'cuda':
            self._drop_device_bins(device)
        cpu_key = (*base_key, 'cpu')
        if cpu_key in self._bin_arrs_cache:
            bin_cpu, n_bins_cpu, b_max, npg_cpu = self._bin_arrs_cache[cpu_key]
            if device.type != 'cuda':
                return bin_cpu, n_bins_cpu, b_max, npg_cpu
            from tenex.preprocess import _fits_device
            if not _fits_device(bin_cpu.nelement() * bin_cpu.element_size(), device):
                return bin_cpu, n_bins_cpu, b_max, npg_cpu
            bin_arrs = bin_cpu.to(device)
            n_bins = n_bins_cpu.to(device) if isinstance(n_bins_cpu, torch.Tensor) else n_bins_cpu
            n_per_var = npg_cpu.to(device)
        else:
            bin_arrs, n_bins, b_max, n_per_var = make(device.type == 'cuda')
            if device.type == 'cuda' and not bin_arrs.is_cuda:
                # the bins do not fit the device: only the host copy
                entry = self._host_entry(bin_arrs, n_bins, b_max, n_per_var)
                self._bin_arrs_cache[cpu_key] = entry
                return entry
            # Cache CPU copy for potential multi-GPU use
            self._bin_arrs_cache[cpu_key] = (
                bin_arrs.cpu() if bin_arrs.is_cuda else bin_arrs.clone(),
                n_bins.cpu() if isinstance(n_bins, torch.Tensor) and n_bins.is_cuda
                else (n_bins.clone() if isinstance(n_bins, torch.Tensor) else n_bins),
                b_max,
                n_per_var.cpu() if n_per_var.is_cuda else n_per_var.clone(),
            )

        # Cache device-specific tensors (avoid re-transfer on next compute())
        self._bin_arrs_cache[dev_key] = (bin_arrs, n_bins, b_max, n_per_var)
        return bin_arrs, n_bins, b_max, n_per_var

    def _discretize(
        self, arr, binning_method, kp, device, *, binning_backend, num_bins,
        bin_limit=None,
    ):
        # Include all semantic inputs in the cache key. Backends are expected to
        # reproduce the same partition, but separate entries keep provenance
        # explicit and prevent stale results across rebuilt CUDA extensions.
        base_key = (binning_method.upper(), kp, num_bins, bin_limit,
                    binning_backend)

        def make(host_when_short):
            # NumPy matches the discretization of the original FastTENET. The
            # dedicated CUDA backend avoids host-side discretization.
            # Note: OOM here is a bug, not a fallback condition — discretize()
            # is responsible for adaptive chunking that fits available VRAM.
            return discretize(
                arr, method=binning_method, kp=kp, device=device,
                binning_backend=binning_backend, num_bins=num_bins,
                bin_limit=bin_limit, host_when_short=host_when_short,
            )
        return self._cached_bins(base_key, torch.device(device), make)

    def _binarize(self, arr, method, device, *, backend, quantile):
        """Binarize the aligned data to {0, 1} (b_max=2), cached per device.

        Returns the same 4-tuple as :meth:`_discretize` so the binarization and
        multi-bin paths are interchangeable downstream. ``backend`` selects the
        binarize backend ('numpy', 'torch', 'cupy', 'cuda'); ``quantile`` is the
        q of 'quantile'.
        """
        base_key = ('BIN:' + method.upper(), backend.lower(), quantile)

        def make(host_when_short):
            from tenex.binarize import _binarize_host_when_short
            bin_arrs, n_bins, b_max, n_per_var = _binarize_host_when_short(
                arr, method=method, device=device, backend=backend, quantile=quantile,
                host_when_short=host_when_short,
            )
            # The TE kernels read bins below n_per_var (dense ranks, as the native pipeline): a variable that is 1 in
            # every sample (nonzero in every cell for 'detection') has one state, bin 0. The bins are a new array of
            # the call, changed in place.
            low = bin_arrs.reshape(bin_arrs.shape[0], -1).amin(1)
            if bool((low != 0).any()):
                bin_arrs.sub_(low.view(-1, 1, 1).to(bin_arrs.dtype))
            return bin_arrs, n_bins, b_max, n_per_var
        return self._cached_bins(base_key, torch.device(device), make)

    # ── Auto-scaling ──────────────────────────────────────────────────────────

    @staticmethod
    def _auto_scale_gpus(device_ids, kernel_obj, n_vars, b_max, T, tau):
        """Reduce GPU count if multi-GPU overhead exceeds compute benefit.

        Uses a bandwidth-based overhead model measured on PCIe Gen5 x16:
        the dominant cost of adding GPUs is the host-to-device (H2D) transfer
        of bin_arrs via pinned memory.  With TENEX's pipelined dispatch,
        GPU 0 computes immediately while non-primary GPUs receive data in
        parallel, so the overhead equals a single H2D transfer time:

            overhead ≈ data_bytes / bandwidth

        Measured bandwidth: ~57 GB/s on RTX PRO 6000 Blackwell (PCIe Gen5).
        A conservative 50 GB/s is used to account for system variance.

        Returns a (possibly shorter) device_ids list.
        """
        if len(device_ids) <= 1:
            return device_ids

        n_pairs = n_vars * (n_vars - 1)

        # Conservative single-GPU pair throughput estimates (pairs/sec)
        _rates = {
            "GEMM-B2":       500_000_000,
            "Full-SMEM":      40_000_000,
            "Adaptive-SMEM":   5_000_000,
            "Scatter-Add":     3_000_000,
        }
        rate = _rates.get(kernel_obj.name, 3_000_000)
        est_compute_sec = n_pairs / rate

        # Bandwidth-based H2D overhead (measured: ~57 GB/s, conservative: 50 GB/s)
        data_bytes = n_vars * T * 4  # bin_arrs: int32
        h2d_bandwidth = 50e9  # bytes/sec (conservative PCIe Gen5 estimate)
        overhead_sec = data_bytes / h2d_bandwidth + 0.001  # +1 ms for thread + sync

        n_gpus = len(device_ids)
        compute_saving = est_compute_sec * (1 - 1.0 / n_gpus)

        if compute_saving < overhead_sec:
            return device_ids[:1]
        return device_ids

    # ── Pipelined multi-GPU pair-free ─────────────────────────────────────────

    @staticmethod
    def _compute_pairfree_pipelined(kernel_obj, bin_arrs, n_per_var,
                                     n_vars, b_max, tau, device_ids):
        """Pipeline: GPU 0 computes immediately while others receive data.

        bin_arrs and n_per_var reside on device_ids[0].  GPU 0 starts
        computing its pair range with zero transfer overhead.  Other GPUs
        receive data via CPU-staged pinned-memory transfer (D2D is broken
        on some multi-GPU systems), then compute their own pair ranges.

        Results are written directly into a pre-allocated output array
        to avoid costly np.concatenate on large result vectors.
        """
        import math
        from tenex._worker_pool import ThreadPoolExecutor

        n_gpus = len(device_ids)
        n_pairs = n_vars * (n_vars - 1)
        chunk = math.ceil(n_pairs / n_gpus)

        # Pre-allocate output: each GPU writes to its own slice
        output = np.empty(n_pairs, dtype=np.float32)

        # Stage data to pinned CPU memory once (for non-primary GPUs)
        from tenex.kernels import _try_pin

        # one pinned host copy of the bins (no second, pageable copy)
        try:
            bin_cpu = (torch.empty(bin_arrs.shape, dtype=bin_arrs.dtype, pin_memory=True).copy_(bin_arrs)
                       if bin_arrs.is_cuda else _try_pin(bin_arrs))
        except RuntimeError:                    # no pinned memory: a pageable copy
            bin_cpu = bin_arrs.cpu()
        npg_cpu = (_try_pin(n_per_var.cpu())
                   if isinstance(n_per_var, torch.Tensor) else n_per_var)

        def _run_chunked_pairfree(bin_d, npg_d, dev, offset, n_local, out_slice):
            """Run pair-free with per-GPU VRAM-aware chunking, write to out_slice."""
            output_bytes = n_local * 4
            release_cache(dev)
            from tenex.kernels import available_device_bytes
            available = available_device_bytes(dev)   # free memory and the unused allocator cache

            if output_bytes <= available:
                ents = kernel_obj.compute_pairfree(
                    bin_d, n_vars, b_max, npg_d,
                    tau, dev, pair_offset=offset, n_pairs_local=n_local,
                )
                out_slice[:] = ents
                return
            # Chunk within this GPU (4 bytes per output float, in the segments of the PyTorch allocator)
            from tenex.kernels import planned_items
            max_pp = planned_items(n_local, lambda pairs: (4 * pairs,), available, device=dev)
            cur = offset
            written = 0
            remaining = n_local
            while remaining > 0:
                sz = min(max_pp, remaining)
                ent = kernel_obj.compute_pairfree(
                    bin_d, n_vars, b_max, npg_d,
                    tau, dev, pair_offset=cur, n_pairs_local=sz,
                )
                out_slice[written:written + sz] = ent
                cur += sz
                written += sz
                remaining -= sz

        def _run(rank):
            dev_id = device_ids[rank]
            torch.cuda.set_device(dev_id)
            dev = torch.device(f'cuda:{dev_id}')
            offset = rank * chunk
            n_local = min(chunk, n_pairs - offset)
            if n_local <= 0:
                return

            out_slice = output[offset:offset + n_local]

            if rank == 0:
                # GPU 0: data already present, compute immediately
                _run_chunked_pairfree(
                    bin_arrs, n_per_var, dev, offset, n_local, out_slice,
                )
            else:
                # Other GPUs: CPU-staged transfer (D2D broken on some systems)
                bin_d = bin_cpu.to(dev, non_blocking=True)
                npg_d = (npg_cpu.to(dev, non_blocking=True)
                         if isinstance(npg_cpu, torch.Tensor) else npg_cpu)
                torch.cuda.synchronize(dev)
                _run_chunked_pairfree(
                    bin_d, npg_d, dev, offset, n_local, out_slice,
                )

        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futures = [pool.submit(carried(_run), i) for i in range(n_gpus)]
            for fut in futures:
                fut.result()

        return output

    # ── Pair construction (cached) ────────────────────────────────────────────

    def _source_indices(self) -> Optional[np.ndarray]:
        """The rows of the sources in the order of the pair list (that of np.intersect1d, by name), or None without
        a source filter."""
        if self._sources is None:
            return None
        _, inds_source, _ = np.intersect1d(
            self._variable_names, self._sources, return_indices=True
        )
        if len(inds_source) == 0:
            raise ValueError(
                "No source names found in variable_names. "
                "Check that sources and variable_names share common entries."
            )
        return inds_source.astype(np.int64)

    def _pair_count(self, n_vars: int) -> int:
        """The number of rows of the pair list: n_vars (n_vars - 1), or n_vars x sources less the pairs of a
        source with itself."""
        sources = self._source_indices()
        if sources is None:
            return n_vars * (n_vars - 1)
        return n_vars * len(sources) - int(np.count_nonzero(sources < n_vars))

    def _pair_chunk(self, n_vars: int, start: int, stop: int) -> np.ndarray:
        """Rows start:stop of the pair list, (target, source) int64: the targets ascending and for each target the
        other variables ascending, or the sources in their order without the target itself. A chunk is made when
        it is launched, so that the list of all pairs is never held."""
        stop = max(start, stop)
        sources = self._source_indices()
        if sources is None:
            ids = np.arange(start, stop, dtype=np.int64)
            target = ids // (n_vars - 1)
            local = ids - target * (n_vars - 1)
            return np.stack([target, local + (local >= target)], axis=1)
        is_source = np.zeros(n_vars, dtype=bool)
        is_source[sources] = True
        starts = np.concatenate([[0], np.cumsum(len(sources) - is_source.astype(np.int64))])
        out = np.empty((stop - start, 2), dtype=np.int64)
        target = int(np.searchsorted(starts, start, side='right')) - 1
        done = 0
        while done < stop - start:
            valid = sources[sources != target]
            first = start + done - int(starts[target])
            last = min(len(valid), stop - int(starts[target]))
            if last > first:
                out[done:done + last - first, 0] = target
                out[done:done + last - first, 1] = valid[first:last]
                done += last - first
            target += 1
        return out

    def _build_pairs(self, n_vars: int) -> np.ndarray:
        """The whole pair list (target, source) int64 in its order (target-major); see _pair_chunk."""
        return self._pair_chunk(n_vars, 0, self._pair_count(n_vars))

    @staticmethod
    def _write_pairs(matrix: np.ndarray, pairs: np.ndarray, entropies) -> None:
        """The TE values of pairs (target, source) into the result [source, target] = TE(source -> target)."""
        if len(pairs):
            matrix[pairs[:, 1], pairs[:, 0]] = entropies

    def _check_pair_workspace(self, n_per_var, device_ids) -> None:
        """ValueError, before any TE work, when the counts of one gene pair (target bins^2 x source bins int32 counts
        and the float32 marginals, the workspace of the global-memory kernels) need more than the memory of a GPU of
        the call. The test of the native backend: a property of the GPU model, not of its load."""
        counts = [int(c) for c in np.asarray(n_per_var.cpu() if torch.is_tensor(n_per_var) else n_per_var).ravel()]
        if len(counts) < 2 or not device_ids:
            return
        if self._sources is not None:
            _, sources, _ = np.intersect1d(self._variable_names, self._sources, return_indices=True)
            sources = [int(s) for s in sources]
        else:
            sources = range(len(counts))
        first = max(range(len(counts)), key=lambda g: (counts[g], -g))
        second = max(c for g, c in enumerate(counts) if g != first)
        largest, target_bins, source_bins = 0, 0, 0
        for source in sources:
            bt = second if source == first else counts[first]     # the most bins of a target other than the source
            bs = counts[source]
            size = (bt * bt * bs + bt * bt + bt * bs + bt) * 4
            if size > largest:
                largest, target_bins, source_bins = size, bt, bs
        hold_pending()                  # a memory plan takes the pending GPUs of its call
        total = min(int(torch.cuda.mem_get_info(int(d))[1]) for d in device_ids)
        if largest > total:
            def gigabytes(size):
                tenths = int(size / 1e9 * 10.0 + 0.5)
                return f"{tenths // 10}.{tenths % 10}"
            raise ValueError(
                f"the pair of a target gene with {target_bins} bins and a source gene with {source_bins} bins needs "
                f"{gigabytes(largest)} GB of workspace (target bins^2 x source bins x 4 bytes and its marginals), more "
                f"than the {gigabytes(total)} GB of the device. coarsening=True (the default) or bin_max_fix "
                f"bound the bins of every gene (FSBW-I without them gives a gene up to 2 T - 1 bins).")

    # ── Profiling helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _collect_timings(events, t0, mode):
        """Collect phase timings from CUDA events. Cost: one synchronize (already done)."""
        # Events layout (pair-free / pair-based):
        #   0: start              1: after data_align     2: after discretize
        #   3: after kernel_select  4: after prepare      5: before TE kernel
        #   6: after TE kernel    7: after assemble
        # Events layout (matrix):
        #   0-3: same              4: before matrix kernel  5: after matrix kernel
        def ms(a, b):
            try:
                return events[a].elapsed_time(events[b]) / 1000.0
            except (RuntimeError, ValueError, IndexError):
                # torch >= 2.10 raises ValueError ("Both events must be
                # recorded ...") for an unrecorded event; older raised
                # RuntimeError. Treat a missing phase as 0 s either way.
                return 0.0

        timings = {
            'total': time.perf_counter() - t0,
            'data_align': ms(0, 1),
            'discretize': ms(1, 2),
            'kernel_select': ms(2, 3),
        }
        if mode == 'matrix':
            timings['prepare'] = ms(3, 4)
            timings['compute'] = ms(4, 5)
        else:
            timings['prepare'] = ms(3, 4)
            timings['compute'] = ms(5, 6)
            timings['assemble'] = ms(6, 7)
        return timings

    # ── Main entry point ──────────────────────────────────────────────────────

    @_restores_verbosity
    @_caller_device_kept
    @retries_out_of_memory
    def compute(
        self,
        *,
        # device / parallelism (PyTorch Lightning–style); None uses the
        # setting of the engine
        accelerator: Optional[str] = None,
        devices: Union[int, list, str, None] = None,
        # implementation; None uses the setting of the engine
        backend: Optional[str] = None,
        # discretization
        binning_method: str = 'FSBW-L',
        binarization: Optional[str] = None,
        binarization_backend: Optional[str] = None,
        quantile: float = 0.5,
        kp: float = 0.5,
        num_bins: Optional[int] = None,
        tau: int = 1,
        # kernel selection (auto by default)
        kernel: Optional[str] = None,
        # kernel options
        coarsening: bool = True,
        bin_max_fix: Optional[int] = None,
        # binning options
        binning_backend: str = "auto",
        # profiling
        profile: bool = False,
        # logging
        verbose: Optional[bool] = None,
        # how the probability distributions behind TE are estimated
        density: Optional[str] = None,
        history: int = 1,
        conditions: Union[np.ndarray, str, dict, list, None] = None,
        segments: Optional[np.ndarray] = None,
        segment_standardize: bool = True,
        gemm_path: str = 'auto',
        batch_targets: Optional[int] = None,
        segment_ids: Optional[np.ndarray] = None,
        history_step: int = 1,
        source_lags=None,
        gemm_precision: Union[str, np.dtype, type, torch.dtype] = 'float64',
        outputs=('te', 'partial_correlation', 'p_values'),
        sparse_sources: Union[str, bool] = 'auto',
        output_dtype: Union[str, np.dtype, type, torch.dtype, None] = None,
        max_gpu_memory: Union[int, str, None] = None,
    ) -> TransferEntropyResult:
        """
        Compute pairwise Transfer Entropy (TNX-HTE with density='histogram', TNX-GTE with density='gaussian').

        Every option is a keyword argument.

        Parameters
        ----------
        accelerator     : None (the setting of the engine, 'auto' by default),
                          'auto', 'cuda' (alias 'gpu'), 'cpu', 'metal' or 'mps'.
                          'auto' uses CUDA if available, else the CPU. 'metal' uses
                          the staged torch backend and returns host scores. 'mps'
                          keeps histogram scores on the Apple GPU. Native MPS supports
                          FSBW-L, detection, median and quantile with default binning
                          backends. Use backend='torch' for other MPS settings.
        devices         : None (the setting of the engine, 'auto' by default),
                          'auto' (all GPUs), int (one GPU index), or
                          list[int] (GPU indices).
                          Ignored when accelerator='cpu'.
        backend         : None (the setting of the engine, 'native' by default),
                          'native', or 'torch'.
                          'native' runs discretization, dense remapping,
                          coarsening, the TE computation, and assembly in one
                          C++/CUDA call. On the CPU it runs FSBW-L binning
                          (without binarization), the dense remapping, the
                          merge to bin_max_fix, the TE and the assembly in one
                          C++ call, with the values of 'torch'.
                          'torch' runs these stages one by one from Python with
                          PyTorch tensors between them; it is required for
                          explicit kernels other than MTL-HTE-MPS, binning_backend='numpy',
                          binarization_backend, and on the CPU for
                          binarization and binning methods other than
                          FSBW-L. Such a setting without backend='torch'
                          raises a ValueError that names it, before any work.
                          A failure of the selected backend raises an error
                          and is never retried on the other backend.
        binning_method  : 'FSBW-L' (default), 'FSBW', 'FSBW-R', 'FSBW-B',
                          'FSBW-I', 'FSBW-T', 'FSBN', 'FSBQ', 'k-means', or
                          'log'. 'default' is an alias of 'FSBW-L'.
        binarization    : None (default) or a binarization method name (e.g.
                          'detection', 1[x > 0]). When set, the data is binarized to
                          {0, 1} (b_max=2) instead of multi-bin discretized.
                          On CUDA without a source filter, the 'torch' backend
                          then selects the GEMM-B2 kernel (on the CPU the
                          CPU-Kernel, as 'native' does), and the 'native'
                          backend computes with its histogram kernels and the
                          result names 'Full-SMEM' (the same bits).
                          See tenex.binarize.available_binarizers().
        binarization_backend : None (follow binning_backend) or 'numpy' /
                          'torch' / 'cupy' / 'cuda'. Selects the backend that
                          computes the binarization. 'cupy' needs the optional
                          cupy package and a CUDA device, and 'cuda' (the CUDA
                          binarization kernel of TENEX) a CUDA device.
        quantile        : the quantile q of binarization='quantile',
                          1[x > Q_g(q)], a real number in [0, 1] (default
                          0.5), checked for every binarization method. The
                          binarization runs on the devices of the call.
        kp              : bin-width fraction (0.5 recommended). A finite
                          real number that is not negative, on every backend
                          and device. A value that is not a real number (a
                          string, a bool, None, a complex number, or an array
                          or tensor of bools, strings, bytes, objects or
                          complex numbers or with dimensions) raises a
                          TypeError, and a negative or
                          non-finite number a ValueError, before anything is
                          computed. FSBW takes kp standard deviations as the
                          bin width and needs kp > 0.
        num_bins        : optional fixed count for FSBN, FSBQ, k-means, and
                          log, corresponding to FastTENET ``binning_opt``.
                          None uses the original per-gene formula. FSBW and
                          its variants do not use it (a given num_bins gives
                          a UserWarning; the bins keep their width).
        tau              : time-lag for TE (default 1), a Python or NumPy
                          integer of any width
        kernel          : backend='torch' only. Kernel name or None for
                          auto-selection. Valid: "GEMM-B2", "Full-SMEM",
                          "Adaptive-SMEM", "CPU-Kernel", "Scatter-Add"
        coarsening      : True (default), TNX-HTE-C: coarsen genes
                          whose bin count exceeds the device limit bin_max_dev,
                          the largest bin count whose pair histograms fit the
                          opt-in shared memory of one block of the GPU (24 bins
                          for 64 KB, 28 for 99 KB, 38 for 228 KB). The limit
                          follows the GPU model, so GPUs of different shared
                          memory give different bins and TE when a gene has
                          more bins than the smaller limit. It never follows
                          the load. A fixed bin_max_fix, or coarsening=False,
                          gives the same bits on every GPU model.
                          False, TNX-HTE-NC: no coarsening. Pairs that do not
                          fit in shared memory use the global-memory fallback.
                          Exactness is independent of the discretization backend.
        bin_max_fix       : optional integer in [2, 255], the largest number of
                          bins of a gene fixed by the user (b_max^fix of the
                          manuscript), applied identically on
                          every device. With coarsening=True, genes
                          with more bins are coarsened to this count before
                          kernel selection (TNX-HTE-CB24 for 24), and no
                          device-dependent coarsening follows: the bits are
                          the same on every GPU model. With
                          coarsening=False, FSBW-L gives a gene whose bins
                          occupy more values a wider bin width of
                          (max - min) / (bin_max_fix - 1), so the limit holds
                          during binning and no bins are merged (TNX-HTE-NCB24
                          for 24).
        binning_backend : 'auto' (default), 'numpy', or 'cuda'. For FSBW-L,
                          'auto' uses the compiled TENEX CUDA backend on a GPU
                          and NumPy otherwise. 'numpy' computes every method
                          with the NumPy implementation of the FastTENET/MATE
                          discretizers, with the k-means clusters and the
                          float64 edges of 'log' from the native code (the
                          computation of every route).
        profile         : when True, result.timings holds the durations of
                          the phases in seconds, on a GPU for both backends
                          and on the CPU for the native backend ('binning'
                          and 'te'). backend='torch' on the CPU leaves
                          result.timings None.
        verbose         : None (default) keeps the setting of
                          tenex.set_verbose; True or False prints (or not)
                          the [TENEX] status messages of this call, and the
                          setting before the call holds again after it.
        density         : how the probability distributions behind TE are
                          estimated. None or 'histogram' (default): from
                          histogram counts, the FSBW-L histogram TE of
                          FastTENET. 'gaussian': from a linear Gaussian
                          model (Granger causality / (2 ln 2), in bits)
                          computed from continuous values:
                          TE(y -> x) = -0.5 log2(1 - r^2), r the partial
                          correlation of x(t + tau) and y(t) given the own
                          lags of x and the conditions. The histogram options
                          (binning_method, binarization, binarization_backend,
                          quantile, kp, num_bins, kernel, coarsening=False,
                          bin_max_fix, binning_backend, backend='torch')
                          do not apply and raise an error when set.
                          With density='histogram' a list of series or the
                          3-D layout is binned as its series joined into one
                          (n_vars, T) matrix (the bins of all samples, FSBW-I
                          interpolating within each series), and the TE
                          counts only the lag pairs (t, t + tau) within one
                          series: the TE over the lag L of the bins of these
                          L pairs, the values at t followed by the values at
                          t + tau, on every backend (native and 'torch' give
                          the same bits). The result holds the bins of the
                          samples, tau and the series starts
                          (result.segments). At least one series must be
                          longer than tau.
        history         : density='gaussian' only. Number of own lags of
                          the target in the conditioning set (1 to 32;
                          history + 2 x conditions at most 72).
        history_step    : density='gaussian' only. Steps between the own
                          lags: x(t), x(t - d), ..., x(t - (history - 1) d)
                          for history_step d (default 1).
        source_lags     : density='gaussian' only. Lags of the source, in
                          steps before the present t, entered jointly as one
                          block (default (0,): y(t) alone). With l lags the TE
                          is -0.5 log2(1 - R^2) of the block regression, the
                          partial correlation output holds R (0 to 1) and the
                          p-value has l degrees of freedom.
        conditions      : density='gaussian' only. Optional variables
                          conditioned on at the future and the present time
                          of each sample, for example the log total counts
                          of the cell: an array of shape (T,), (T, m) or (m, T);
                          for 3-D data also (n_segments, n_steps) or
                          (n_segments, n_steps, m); for a list of series also
                          a list with one (n_steps_i,) or (n_steps_i, m)
                          array per series; or a dict {name: one condition}
                          (the names go to result.condition_names). A shape
                          that fits several of these forms with different
                          values (for example T x T) is an error.
                          The string 'log_total_counts' asks TENEX for
                          log(1 + n) of the total counts n of each sample
                          over all genes: alone, as the dict entry
                          {'log_total_counts': 'auto'} next to other named
                          conditions, or as an item of a list of conditions
                          (the other rows of a list are named condition_<k>).
                          The counts are summed in int64, converted to
                          float64 and passed to a logarithm made of IEEE
                          basic operations, so the values are the same bits
                          on every machine and equal
                          tnx.log_total_counts(...) of the same counts.
                          They come from total_counts= of the engine,
                          else from the AnnData given as data
                          (adata.obs['total_counts'], adata.obs['nCount_RNA'],
                          then the row sums of adata.layers['counts'],
                          adata.raw.X or adata.X that hold non-negative
                          integers), else from the engine data when it holds
                          non-negative integer counts (with a warning unless
                          total_counts_over_given_genes=True); otherwise an
                          error. result.condition_sources records the source.
        segments        : density='gaussian' only. Optional 1-D array of
                          the start index of each segment of the time axis
                          (for example the time series of individual cells,
                          joined end to end); the first start is 0. Lag pairs
                          never cross a segment boundary. Implied by the
                          layout 'segments_first' (not given then).
        segment_ids     : density='gaussian' only. One label per sample
                          (for example the cell of each sample), instead of
                          segments: each run of equal consecutive labels is
                          one segment. The samples of a segment must be
                          consecutive (a label that appears again after
                          another label is an error; sort the samples
                          stably by label first).
        segment_standardize : density='gaussian' only. Standardize every
                          variable and condition within each segment
                          (default True).
        gemm_path       : density='gaussian' on the GPU only. The path
                          of the source x target products, case-insensitive:
                          'int8' (int8 tensor-core GEMMs of the residues of
                          rounded integers modulo coprime moduli, rebuilt
                          exactly by the Chinese remainder theorem; 16 moduli
                          at the float64 level, 8 at float32), 'int8_slices'
                          (int8 GEMMs of exact 7-bit slices; 9 slices at
                          float64, 4 at float32), 'fp64' (cuBLAS float64),
                          'fp64_emulated' (the FP64 emulation of cuBLAS 13),
                          'fp32' (cuBLAS float32 without TF32; float32 and
                          float16 levels) or 'fp16' (half-precision tensor
                          cores with float32 sums; float16 level).
                          'auto' (default) takes 'int8' wherever int8
                          tensor cores exist (every GPU from Turing on):
                          exact integer sums, so the same bits on every GPU
                          model, GPU count and load. The rule reads only the
                          precision level and the GPU model (its
                          architecture and an accuracy probe), never a
                          measured rate or the load; without int8 tensor
                          cores it takes 'fp64' ('fp32' or 'fp16' below the
                          float64 level). The other paths run only on
                          request, and their last bits can differ between
                          GPU models. result.path_choice shows the path, the
                          reason and, under 'pinned', the arguments that give
                          the same bits again. With several GPUs the
                          count used is chosen from a measured time model
                          (calibrated once and cached); the results do not
                          depend on the GPU count or on the device memory
                          (max_gpu_memory bounds the memory a call uses on
                          each GPU).
        gemm_precision  : density='gaussian' on the GPU only. 'float64'
                          (default), 'float32' or 'float16': the accuracy
                          level of the source x target products; z-scores
                          and every other moment stay float64. 'float32'
                          runs 'int8' with 8 moduli (about 2e-8 of the
                          correctly rounded products) and 'float16' with 7
                          moduli (about 1e-6), both bit-identical on every
                          GPU with int8 tensor cores. gemm_path 'auto' never
                          lowers the level. The level is
                          recorded in result.kernel and result.path_choice.
                          Below float64, a call of at least 1e13 source rows
                          x variables x samples first
                          checks the chosen path on a fixed sample of its own
                          data (64 sources x 256 targets over every sample
                          of the call, against float64) and raises an error when
                          the partial correlation differs by more than 1e-4
                          (float32) or 1e-2 (float16); the measured error is
                          in result.path_choice['data_check']. A pair whose
                          target future or source keeps too small a share of
                          its variance given the conditioning set for the
                          path (gaussian_te.LEVEL_SHARES), a pair whose
                          1 - r^2 is below the coupling share of the path
                          (gaussian_te.LEVEL_COUPLINGS), and with
                          segment_standardize=False levels between segments,
                          take the call to float64 with a UserWarning:
                          result.gemm_precision is then 'float64' and
                          result.path_choice holds 'requested_precision' and
                          'precision_note'.
                          Each level also accepts the NumPy names
                          'half', 'single' and 'double' (case-insensitive,
                          spaces stripped), the NumPy and torch float types
                          and the Python type float: float64: 'double',
                          np.float64,
                          np.dtype('float64'), torch.float64, torch.double,
                          float; float32: 'single',
                          np.float32, np.dtype('float32'), torch.float32,
                          torch.float; float16: 'half',
                          np.float16, np.dtype('float16'), torch.float16,
                          torch.half. The value is resolved to the level
                          name once, here; result.kernel and
                          result.path_choice['precision'] hold that name.
                          The string 'float' (float32 in torch, float64 in
                          NumPy), bfloat16 and other types raise an error.
                          gemm_precision='float64' sets the accuracy level,
                          whereas gemm_path='fp64' selects the cuBLAS float64
                          path.
        outputs         : density='gaussian' only. The outputs to return,
                          a subset of ('te', 'partial_correlation',
                          'p_values') that includes 'te' (default all). The
                          others are None on the result and are never copied
                          to the host, which saves 8 bytes per pair each
                          (about 4 GB each for all pairs of 22,000 genes).
        batch_targets   : density='gaussian' on the GPU only. Targets of
                          a batch of targets, a multiple of 64 (default: from the
                          number of variables, at least 16 tiles when they
                          allow, at most 256). The Ozaki path gives the same
                          bits for any tile; on the DGEMM and emulated paths
                          another tile changes the GEMM shapes and can change
                          the last bits.
        output_dtype    : density='gaussian' only. Set the storage dtype of
                          TE and partial correlation to float32 or float64.
                          None keeps float32 TE and float64 partial correlation.
                          P-values use float64 independently.
        sparse_sources  : density='gaussian' on the GPU only. 'auto'
                          (default), True or False, whatever gemm_path is.
                          With 'auto' a source whose products touch few
                          nonzero samples (a rule of the data and
                          gemm_precision only) is summed over its nonzero
                          samples instead of the GEMM path, which changes the
                          float64 summation order (the same bits on every
                          GPU); True sums every source so, False none. The
                          choice is in result.path_choice['sparse'] and
                          ['pinned'].
        max_gpu_memory  : density='gaussian' on the GPU only. None (default:
                          no bound beyond the free memory of each GPU), or the
                          bytes a call may use on each GPU, an integer or a
                          string with a unit ('8G', '512M'). The results do not
                          depend on it.

        Returns
        -------
        result : TransferEntropyResult
                 Wraps the (n_vars, n_vars) float32 TE matrix
                 (``result.matrix[i, j] = TE(var_i -> var_j)``) together with
                 the variable names, bin arrays, and kernel metadata.

        Raises
        ------
        tenex._memory_plan.MemoryRefusal
                 (a ValueError) before any work of a stage whose least unit
                 does not fit the memory that its plans can take, in the one
                 wording "<what> needs N bytes of device memory (<the unit>),
                 and M bytes are available on GPU d".
        tenex._memory_plan.MemoryRetryRefusal
                 a MemoryRefusal and a torch.OutOfMemoryError (code that
                 catches torch.OutOfMemoryError catches it), when the retries
                 of a stage ran out: an allocation failed, after another
                 process took memory of the device or where the plans counted
                 less than the stage took, and no smaller share of the room is
                 left to try. It carries the device (``device``), the least
                 unit and its need (``need``) and the room of the device at
                 the last attempt (``available``), in the same wording, and
                 holds no other error as its context.
        """
        t0 = time.perf_counter()
        # A new computation replaces the last result; a result the caller
        # still holds keeps its own copies.
        self._last_result = None
        self._segment_run = None

        if density is None:
            density = 'histogram'
        if density not in ('histogram', 'gaussian'):
            raise ValueError(f"density must be 'histogram' or 'gaussian'; got {density!r}")
        # one level name from here on ('float64', 'float32' or 'float16'), before the check of the histogram options
        gemm_precision = _gemm_precision_level(gemm_precision)
        if output_dtype is not None:
            if density != 'gaussian':
                raise ValueError("output_dtype in compute applies to density='gaussian'; "
                                 "use result.to_numpy(output_dtype=...) for histogram TE")
            output_dtype = resolve_dtype(output_dtype, name='output_dtype', allowed=('float32', 'float64'))
        if max_gpu_memory is not None:
            if density != 'gaussian':
                raise ValueError("max_gpu_memory applies to density='gaussian'; the native histogram backend plans "
                                 "its memory from the free memory of each device")
            max_gpu_memory = _check_max_gpu_memory(max_gpu_memory)
        if density == 'gaussian':
            histogram_options = (
                ('backend', backend not in (None, 'native')), ('binning_method', binning_method != 'FSBW-L'),
                ('binarization', binarization is not None), ('binarization_backend', binarization_backend is not None),
                ('quantile', not _is_default_quantile(quantile)), ('kp', kp != 0.5),
                ('num_bins', num_bins is not None), ('kernel', kernel is not None),
                ('coarsening', coarsening is not True), ('bin_max_fix', bin_max_fix is not None),
                ('binning_backend', binning_backend != 'auto'))
            if sparse_sources is None or not (isinstance(sparse_sources, (bool, np.bool_))
                                              or str(sparse_sources).strip().lower() == 'auto'):
                raise ValueError(f"sparse_sources must be 'auto', True or False; got {sparse_sources!r}")
            given = [name for name, changed in histogram_options if changed]
            if given:
                raise ValueError(f"options of density='histogram' do not apply to density='gaussian': {given}")
            return self._compute_gaussian(accelerator, devices, tau, history, conditions, segments,
                                          segment_standardize, gemm_path, batch_targets, profile, t0,
                                          segment_ids=segment_ids, history_step=history_step,
                                          source_lags=source_lags, gemm_precision=gemm_precision, outputs=outputs,
                                          sparse=sparse_sources, output_dtype=output_dtype,
                                          max_gpu_memory=max_gpu_memory)
        # the series of a list or of the 3-D layout, whose lag pairs lie within each series (None for one series)
        segment_starts = self._segment_starts()
        if self._layout != 'variables_first' and self._series_starts() is None:
            raise ValueError(f"the {self._layout!r} layout applies only to density='gaussian'; give "
                             f"density='histogram' (n_vars, T) data")
        if (history != 1 or conditions is not None or segments is not None or segment_standardize is not True
                or str(gemm_path).strip().lower() != 'auto' or batch_targets is not None or segment_ids is not None
                or history_step != 1 or source_lags is not None or gemm_precision != 'float64'
                or not (isinstance(sparse_sources, str) and sparse_sources.strip().lower() == 'auto')
                or tuple([outputs] if isinstance(outputs, str) else outputs)
                != ('te', 'partial_correlation', 'p_values')):
            raise ValueError("history, history_step, source_lags, conditions, segments, segment_ids, "
                             "segment_standardize, gemm_path, gemm_precision, outputs, sparse_sources and "
                             "batch_targets apply only to density='gaussian'")

        # Checks of the arguments alone, before any work: a wrong type is a TypeError, a wrong value a ValueError.
        if len(self._variable_names) < 2:
            raise ValueError(f"a TE matrix needs at least two variables; the engine holds "
                             f"{len(self._variable_names)}")
        from tenex.kernels import get_kernel
        requested_kernel = None
        if kernel is not None:
            from tenex.kernels import registered_kernels
            if not isinstance(kernel, str):
                raise TypeError(f"kernel must be a kernel name (str) or None; got {kernel!r}")
            try:
                requested_kernel = get_kernel(kernel).name
            except KeyError:
                raise ValueError(
                    f"kernel={kernel!r} is not a kernel of backend='torch'. Available: "
                    f"{[k.name for k in registered_kernels()]}. kernel=None selects one automatically."
                ) from None
        if not isinstance(coarsening, (bool, np.bool_)):
            raise TypeError(f"coarsening must be True or False; got {coarsening!r}")
        coarsening = coarsening_given = bool(coarsening)
        if num_bins is not None:
            if (isinstance(num_bins, (bool, np.bool_))
                    or not isinstance(num_bins, (int, np.integer))):
                raise TypeError("num_bins must be an integer or None")
            num_bins = int(num_bins)
            if num_bins < 2:
                raise ValueError("num_bins must be at least 2 when specified")
        # one rule of kp for every backend and device, before any kernel runs. The float it returns is used from here
        # on (also as a key of the bin cache).
        kp = check_kp(kp, None if binarization is not None else binning_method)
        # the names and the parameters of the binning and the binarization, with the errors of their stages, before
        # any device work
        if binarization is None:
            from tenex.fasttenet_discretizer import BINNING_METHODS
            if not isinstance(binning_method, str):
                raise TypeError(f"binning_method must be the name of a binning method (str); got {binning_method!r}")
            if binning_method.lower().replace("_", "-") not in BINNING_METHODS:
                raise ValueError(f"Unknown binning method {binning_method!r}; choose from {list(BINNING_METHODS)}")
            from tenex.fasttenet_discretizer import warn_ignored_num_bins
            warn_ignored_num_bins(binning_method, num_bins)
        else:
            from tenex.binarize import available_binarizers
            if not isinstance(binarization, str):
                raise TypeError(f"binarization must be the name of a binarization method (str) or None; "
                                f"got {binarization!r}")
            if binarization.lower() not in available_binarizers():
                raise ValueError(f"unknown binarization '{binarization}'. available: {available_binarizers()}")
        if binarization_backend is not None and not isinstance(binarization_backend, str):
            raise TypeError(f"binarization_backend must be 'numpy', 'torch', 'cupy', 'cuda' or None; "
                            f"got {binarization_backend!r}")
        if binarization_backend is not None and binarization_backend.lower() not in ('numpy', 'torch', 'cupy',
                                                                                      'cuda'):
            raise ValueError(f"unknown backend '{binarization_backend}'. available: "
                             f"{['numpy', 'torch', 'cupy', 'cuda']}")
        from tenex.binarize import _check_quantile
        quantile = _check_quantile(quantile)        # for every binarization method, before any work
        if isinstance(tau, bool) or not isinstance(tau, (int, np.integer)):
            raise TypeError(f"tau must be an integer >= 1; got {tau!r}")
        # a Python int from here on: the arithmetic of a NumPy integer of a narrow type stays in that type
        tau = int(tau)
        if tau < 1:
            raise ValueError(f"tau must be an integer >= 1; got {tau!r}")

        if bin_max_fix is not None:
            if (isinstance(bin_max_fix, (bool, np.bool_))
                    or not isinstance(bin_max_fix, (int, np.integer))):
                raise TypeError("bin_max_fix must be an integer or None")
            bin_max_fix = int(bin_max_fix)
            if not 2 <= bin_max_fix < 256:
                raise ValueError(
                    "bin_max_fix must satisfy 2 <= bin_max_fix < 256; "
                    f"got {bin_max_fix}"
                )
            if coarsening is False and (
                    binarization is not None
                    or binning_method.strip().lower().replace("_", "-")
                    not in ("fsbw-l", "default")):
                raise ValueError(
                    "bin_max_fix with coarsening=False limits the FSBW-L "
                    "bins during binning; it requires binning_method='FSBW-L' "
                    "without binarization"
                )
        # bin_max_fix without coarsening caps the bins during binning, and
        # no bins are merged afterwards.
        bin_limit = (bin_max_fix
                     if bin_max_fix is not None and coarsening is False
                     else None)

        # ── Profiling setup ───────────────────────────────────────────────────
        _timings = {}  # phase -> seconds (populated only when profile=True)

        # ── 1. Resolve devices (Lightning-style) ─────────────────────────────
        if accelerator is None:
            accelerator = self._accelerator
        if devices is None:
            devices = self._devices
        device_ids = self._resolve_accelerator_and_devices(accelerator, devices)
        on_mps = accelerator.strip().lower() == 'mps'
        # recorded in the result: inference on it runs where it was computed unless a device is requested
        metal = accelerator.strip().lower() == 'metal'
        self._last_accelerator = 'cuda' if device_ids else 'metal' if metal else 'mps' if on_mps else 'cpu'
        primary_device = self._primary_device(device_ids)
        dev_str = f"gpu:{device_ids}" if device_ids else self._last_accelerator
        vprint(f"[TENEX] accelerator: {dev_str}")

        on_cuda_early = primary_device.type == 'cuda'

        requested_backend = (self._backend if backend is None
                             else self._check_backend(backend))
        if on_mps:
            from tenex.kernels.mps import require_mps, supports_native
            if requested_backend == "native" and not supports_native(
                    binning_method, binarization, binning_backend, binarization_backend):
                raise ValueError("Native Metal supports FSBW-L, detection, median and quantile with default "
                                 "binning backends. Use backend='torch' for other settings.")
            if requested_kernel not in (None, "MTL-HTE-MPS"):
                raise ValueError("device='mps' requires kernel='MTL-HTE-MPS' or kernel=None")
            if binarization_backend is not None and binarization_backend.lower() in ('cuda', 'cupy'):
                raise ValueError("Metal uses host binarization. Choose 'numpy' or 'torch'.")
            require_mps()
        elif requested_kernel == "MTL-HTE-MPS":
            raise ValueError("kernel='MTL-HTE-MPS' requires device='mps'")

        if metal:
            if backend is None and self._default_backend:
                requested_backend = 'torch'
            if requested_backend != 'torch':
                raise ValueError("Metal requires backend='torch' or the default backend")
        if not isinstance(binning_backend, str):
            raise TypeError(
                "binning_backend must be one of 'auto', 'numpy', or 'cuda'"
            )
        requested_binning_backend = binning_backend.strip().lower()
        if requested_binning_backend not in {'auto', 'numpy', 'cuda'}:
            raise ValueError(
                "binning_backend must be one of 'auto', 'numpy', or 'cuda'; "
                f"got {binning_backend!r}"
            )
        resolved_binning_backend = requested_binning_backend
        if resolved_binning_backend == 'auto':
            if (on_cuda_early and binarization is None
                    and binning_method.strip().lower() in {'fsbw-l', 'default'}):
                resolved_binning_backend = 'cuda'
            else:
                resolved_binning_backend = 'numpy'
        # Binarization runs in PyTorch on a GPU unless NumPy is requested.
        use_numpy_binarization = (requested_binning_backend == 'numpy'
                                  or not on_cuda_early)
        if requested_binning_backend == 'cuda' and binarization is not None:
            raise ValueError(
                "binning_backend='cuda' applies to FSBW-L discretization and "
                "cannot be used with binarization"
            )
        if requested_binning_backend == 'cuda' and not device_ids:
            # no backend runs it: the CUDA binning needs a CUDA device of the call
            raise ValueError("binning_backend='cuda' requires a CUDA device")

        torch_only = [] if on_mps else self._torch_only_settings(
            device_ids, binning_method, binarization, binarization_backend, kernel, requested_binning_backend)
        if segment_starts is not None:
            # several series: every route takes the TE of the lag pairs within the series (at least one pair)
            n_samples = self._sample_shape()[0]
            interpolated = (binarization is None
                            and binning_method.strip().lower().replace("_", "-") == "fsbw-i")
            lengths = np.diff(np.append(segment_starts, n_samples))
            if (not interpolated and lengths.max() <= tau) or (
                    interpolated and _lag_pair_columns(segment_starts, n_samples, 2 * n_samples - 1, tau).size == 0):
                raise ValueError(f"tau={tau} leaves no lag pair: a lag pair lies within one series, and the longest "
                                 f"of the {len(lengths)} series has {int(lengths.max())} samples")
        apple_auto = not device_ids and accelerator.strip().lower() == "auto" and apple_silicon()
        apple_staged = apple_auto and self._default_backend and backend is None and bool(torch_only)
        if apple_staged:
            requested_backend = "torch"
        if requested_backend == "native" and torch_only:
            raise ValueError(
                "the native backend (the default) cannot run: " + "; ".join(torch_only)
                + ". Give backend='torch' for these settings."
            )
        use_native = requested_backend == "native"
        vprint(f"[TENEX] backend: {'native' if use_native else 'torch'}")
        if device_ids:
            # A malformed value of the test hook shared_memory_limit (tenex._hooks) is refused before any binning and
            # any device transfer, at the same point on both backends.
            _check_shared_memory_limit()
        # Why the 'torch' backend runs (result.backend_reason): the settings of the call that need it.
        backend_reason = None if use_native else "backend='torch' was requested"

        if apple_staged:
            backend_reason = "Apple host preprocessing: " + "; ".join(torch_only)

        if segment_starts is None and self._sample_shape()[0] <= tau:     # the series length, before device work
            raise ValueError(f"Time series length T={self._sample_shape()[0]} must be greater than tau={tau}")
        # the GPUs of the call are held from here, after the checks, to its end (one TENEX call at a time on each GPU)
        hold_for_call(list(device_ids or ()))
        if not use_native and device_ids:
            # The stages of backend='torch' run with the first device as the current device (code that reads the
            # current device), from here on: after the checks of the arguments. The caller gets its device back
            # (_caller_device_kept).
            torch.cuda.set_device(device_ids[0])

        if profile and on_cuda_early and not use_native:
            _ev = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
            _ev[0].record(torch.cuda.current_stream(primary_device))

        # ── 2. Data alignment ─────────────────────────────────────────────────
        if use_native and device_ids:
            arr = self._get_aligned_rows()
        elif not use_native and resolved_binning_backend == 'cuda' and binarization is None:
            arr = self._binning_rows()
        else:
            arr = self._get_aligned_data()
        n_vars, T = arr.shape
        vprint(f"[TENEX] data: {n_vars} variables x {T} time-points")
        if use_native and not device_ids:
            return self._compute_native_host(
                arr, kp=kp, tau=tau, coarsening=coarsening, bin_max_fix=bin_max_fix, profile=profile, t0=t0,
                segments=segment_starts, metal=on_mps, binarization=binarization, quantile=quantile)
        if use_native:
            return self._compute_native(
                arr, device_ids,
                binning_method=binning_method, binarization=binarization, quantile=quantile, kp=kp,
                num_bins=num_bins, tau=tau, coarsening=coarsening,
                bin_max_fix=bin_max_fix, profile=profile, t0=t0, segments=segment_starts,
            )
        if profile and on_cuda_early:
            _ev[1].record(torch.cuda.current_stream(primary_device))
        # The prepared bins of the last call are no longer referenced (their device memory goes to this call).
        self._last_bin_arrs = None
        self._last_n_per_var = None

        # ── 3. Discretization (or binarization) ───────────────────────────────
        if binarization is not None:
            be = binarization_backend or ('numpy' if use_numpy_binarization else 'torch')
            bin_arrs, n_bins, b_max, n_per_var = self._binarize(arr, binarization, primary_device, backend=be,
                                                                quantile=quantile)
            disc_label = f"binarization={binarization} (backend={be})"
        else:
            bin_arrs, n_bins, b_max, n_per_var = self._discretize(
                arr, binning_method, kp, primary_device,
                binning_backend=resolved_binning_backend, num_bins=num_bins,
                bin_limit=bin_limit,
            )
            disc_label = (f"binning={binning_method}, kp={kp}, "
                          f"num_bins={num_bins}, bin_limit={bin_limit}, "
                          f"backend={resolved_binning_backend}")
        if segment_starts is not None:
            # Several series: the stages below take the bins of the L lag pairs within the series, (n_vars, 2 L, K),
            # with the lag L, so that every kernel counts exactly these pairs. The result gets the bins of the
            # samples, tau and the series starts (_wrap_result).
            past = _lag_pair_columns(segment_starts, T, int(bin_arrs.shape[1]), tau)
            self._segment_run = dict(starts=np.array(segment_starts, dtype=np.int64), lag=tau, bins=bin_arrs,
                                     n_per_var=n_per_var, bin_max=b_max, n_samples=T)
            bin_arrs = _lag_pair_bins(bin_arrs, past, tau)
            tau = len(past)
        K = bin_arrs.shape[2]
        # Histogram counts are accumulated in int32 (SMEM/scatter kernels), and the
        # binary GEMM-B2 path counts exactly in int32 (int8 GEMMs) or in float32
        # pieces of at most 2^24 samples summed in int64. Guard the sample count
        # N = l_eff * K against int32 counter overflow before dispatching a kernel.
        _n_samples = (bin_arrs.shape[1] - tau) * K
        if _n_samples >= 2**31:
            raise ValueError(
                f"sample count l_eff*K={_n_samples} exceeds the int32 histogram "
                f"limit (2^31); counts would overflow"
            )
        on_cuda = primary_device.type == 'cuda'
        if on_cuda:
            torch.cuda.synchronize(primary_device)
        vprint(f"[TENEX] {disc_label}, K={K}, bin_max={b_max}")
        if profile and on_cuda:
            _ev[2].record(torch.cuda.current_stream(primary_device))

        # ── 5. Kernel selection via registry ──────────────────────────────────
        # bin_max_alg is the largest number of bins of a gene set by the binning
        # algorithm without a limit. The bins above were limited when bin_limit
        # is set, so bin_max_alg then comes from one more binning without the
        # limit. From here on the local b_max is the bin count of the TE
        # computation.
        b_binned = b_max
        bin_max_alg = b_max
        if bin_limit is not None:
            from tenex.preprocess import discretize_bin_max
            bin_max_alg = discretize_bin_max(
                arr, method=binning_method, kp=kp, device=primary_device,
                binning_backend=resolved_binning_backend, num_bins=num_bins,
            )

        # An explicit maximum bin count applies one uniform merge on every
        # device before kernel selection, so the bins do not depend on GPU
        # shared-memory capacity. Device-dependent coarsening is then disabled;
        # pairs that still exceed device shared memory use the global-memory
        # fallback. Without coarsening, the limit was applied during binning.
        if bin_max_fix is not None:
            if bin_limit is None and b_max > bin_max_fix:
                from tenex.preprocess import coarsen_bins
                if on_cuda and bin_arrs.is_cuda and not self._merge_fits(bin_arrs, primary_device):
                    # The copy and the merge do not fit beside the cached bins: the bins are merged on the host
                    # (the same integers) and the device copy of the cache is released.
                    bin_arrs, n_per_var = bin_arrs.cpu(), n_per_var.cpu()
                    self._drop_device_bins(primary_device)
                    release_cache(primary_device)
                    bin_arrs, n_per_var, b_max = coarsen_bins(bin_arrs, n_per_var, bin_max_fix)
                else:
                    # coarsen_bins works in place; clone so cached bins stay intact.
                    bin_arrs, n_per_var, b_max = coarsen_bins(
                        bin_arrs.clone(), n_per_var.clone(), bin_max_fix)
                vprint(
                    f"[TENEX] maximum bin count: "
                    f"bin_max={b_binned}->{b_max}"
                )
            coarsening = False
        if on_mps:
            # Take the very same dense host bins as the torch CPU route,
            # including segment boundaries and any explicit fixed bin limit.
            from tenex.inference import check_sources
            metal = get_kernel('MTL-HTE-MPS')
            if not metal.supports(b_max, False, 0, 0, n_per_var, self._sources is not None):
                raise ValueError(f"Metal supports 1 to 255 bins per variable, got {b_max}. Set bin_max_fix.")
            te_start = time.perf_counter()
            self._result_matrix = metal.compute_matrix(
                bin_arrs, n_vars, tau, torch.device('mps'), n_per_var=n_per_var,
                source_indices=check_sources(self._variable_names, self._sources))
            timings = None
            if profile:
                torch.mps.synchronize()
                timings = {'binning': te_start - t0, 'te': time.perf_counter() - te_start}
            self._last_pairs = None
            self._last_bin_arrs = bin_arrs.clone()
            self._last_n_per_var = n_per_var.clone()
            self._last_run_info = dict(backend='torch', backend_reason="device='mps' was requested",
                                       kernel=metal.name, bin_max=b_max,
                                       bin_max_alg=bin_max_alg, bin_max_fix=bin_max_fix, tau=tau,
                                       coarsening=coarsening_given, timings=timings)
            return self._wrap_result()
        smem_bytes = compute_smem_bytes(b_max, bin_arrs.shape[1], K, tau)
        # Use the minimum SMEM opt-in across selected GPUs so heterogeneous
        # multi-GPU runs plan for the weakest device.
        from tenex.kernels.backends import HistogramProblem, backends
        execution = backends.get(self._last_accelerator)
        caps = execution.capabilities(device_ids)
        smem_optin = caps.shared_bytes
        source_filter = self._sources is not None
        # bin_max_dev, recorded in every mode: the largest number of
        # bins for which every gene pair fits in shared memory, with the block of the plan of bin_max_alg (the
        # Full-SMEM block when bin_max_alg selects that layout, the Adaptive-SMEM block otherwise).
        from tenex.kernels import ORDER_SHARED_BYTES
        _plan_samples = max((bin_arrs.shape[1] - tau) * K, 1)
        _plan_full_smem = (bin_max_alg ** 3 <= 65536 and compute_smem_bytes(
            bin_max_alg, bin_arrs.shape[1], K, tau) <= ORDER_SHARED_BYTES)
        bin_max_dev = (compute_smem_bin_limit(
            smem_optin,
            warps=max(128, min(1024, _next_pow2(max(
                _plan_samples, 2 * bin_max_alg * bin_max_alg if _plan_full_smem else 1)))) // 32)
            if smem_optin else None)
        if (kernel is not None and on_cuda and coarsening is not False and bin_max_dev is not None
                and b_max > bin_max_dev):
            # a requested kernel with coarsening (the default, TNX-HTE-C): the bins are merged to bin_max_dev before
            # the kernel is checked, as the automatic selection merges them, so every kernel computes the same bins
            from tenex.preprocess import coarsen_bins
            b_binned = b_max
            # coarsen_bins works in place; clone so cached bins stay intact.
            bin_arrs, n_per_var, b_max = coarsen_bins(bin_arrs.clone(), n_per_var.clone(), bin_max_dev)
            smem_bytes = compute_smem_bytes(b_max, bin_arrs.shape[1], K, tau)
            vprint(f"[TENEX] bin coarsening for kernel={kernel!r}: bin_max={b_binned}->{b_max}")

        # Automatic selection on a GPU uses bin_max_alg in every mode, so a bin limit or
        # coarsening does not change the kernel. A requested kernel, and the CPU-Kernel (the
        # only kernel on the CPU, whose limit of 1024 bins applies to the bins it computes), are
        # checked against the bins of the computation.
        b_select = b_max if (kernel is not None or not on_cuda) else bin_max_alg
        problem = HistogramProblem(b_select, K, n_per_var, source_filter,
                                   compute_smem_bytes(b_select, bin_arrs.shape[1], K, tau))
        kernel_obj = execution.select(kernel, caps, problem, self._select_kernel)
        if kernel_obj.name == "Full-SMEM" and _plan_full_smem:
            # The block and the device-safe bin count of the Full-SMEM plan follow bin_max_alg, also when the bins
            # were merged to fewer (bin_max_fix, coarsening), as in the native backend.
            kernel_obj = kernel_obj.with_block_bins(bin_max_alg)

        # Every kernel of this backend counts exactly below the 2^31 limit checked above: the joint histograms in
        # int32, the GEMM-B2 products in int32 (int8 GEMMs) or in exact float32 pieces summed in int64, and the
        # marginal counts as integer sums. Each count is then rounded once to float32 in the TE formula.

        # Build run info dict (updated as compute progresses)
        _run_info = {
            'n_vars': n_vars, 'T': T, 'K': K, 'tau': tau,
            'n_pairs': n_vars * (n_vars - 1),
            'device_ids': list(device_ids),
            'n_gpus': len(device_ids),
            'binning_method': binning_method if binarization is None else binarization,
            'binarization': binarization,
            'kp': kp,
            'binning_backend': resolved_binning_backend,
            'bin_max_alg': bin_max_alg,
            'bin_max_fix': bin_max_fix,
            'bin_max_dev': bin_max_dev,
            'coarsening': coarsening_given,
            'bin_max': b_max,
            'kernel': kernel_obj.name,
            'smem_optin': smem_optin,
            'smem_bytes': smem_bytes,
            'source_filter': source_filter,
            'bin_dtype': str(bin_arrs.dtype),
            'bin_bytes': bin_arrs.nelement() * bin_arrs.element_size(),
            'backend_reason': backend_reason,
        }

        # ── 6. Auto-scale: reduce GPUs if compute is too fast ────────────────
        if len(device_ids) > 1:
            scaled_ids = self._auto_scale_gpus(
                device_ids, kernel_obj, n_vars, b_max,
                bin_arrs.shape[1], tau,
            )
            if len(scaled_ids) < len(device_ids):
                released = [d for d in device_ids if d not in scaled_ids]
                for dev_id in released:
                    # the cache of the released device, without a change of the current device
                    release_cache(dev_id)
                vprint(f"[TENEX] auto-scale: {len(scaled_ids)}/{len(device_ids)} GPUs "
                      f"(compute too fast for multi-GPU overhead)")
                device_ids = scaled_ids
                primary_device = self._primary_device(device_ids)
        _run_info['device_ids_used'] = list(device_ids)
        _run_info['n_gpus_used'] = len(device_ids)

        if profile and on_cuda:
            _ev[3].record(torch.cuda.current_stream(primary_device))

        if self._apple_group and (not kernel_obj.supports_pairfree or source_filter or b_max > 2 or K != 1
                                  or segment_starts is not None or kernel_obj.name != "CPU-Kernel"):
            raise ValueError("Apple groups require binary HistogramTE on one series with all sources")

        # ── 7. Matrix kernel path (GEMM-B2) ──────────────────────────────────
        if kernel_obj.is_matrix_kernel:
            if on_cuda and bin_arrs.is_cuda and len(device_ids) <= 1:
                from tenex.kernels import available_device_bytes
                from tenex.kernels.gemm_b2 import unsplit_bytes
                if unsplit_bytes(bin_arrs, tau, primary_device, resident=True) > available_device_bytes(
                        primary_device):
                    # The rows of all genes do not fit beside the bins: the bins go to the host and the products
                    # run over slabs of samples read from there (the same integer counts).
                    bin_arrs, n_per_var = bin_arrs.cpu(), n_per_var.cpu()
                    self._drop_device_bins(primary_device)
                    release_cache(primary_device)
            _run_info.update(mode='matrix', pair_free=False, coarsened=False)
            _memory_plan.record_route("hte_torch.matrix")
            self._last_run_info = _run_info
            # host bins of the cache are copied for the result, so that a change of the result leaves the cache
            self._last_bin_arrs = bin_arrs if bin_arrs.is_cuda else bin_arrs.clone()
            self._last_n_per_var = n_per_var
            if profile and on_cuda:
                _ev[4].record(torch.cuda.current_stream(primary_device))
            result = self._run_matrix_kernel(
                kernel_obj, bin_arrs, n_vars, tau, device_ids, t0,
            )
            if profile and on_cuda:
                _ev[5].record(torch.cuda.current_stream(primary_device))
                torch.cuda.synchronize(primary_device)
                _timings.update(self._collect_timings(_ev, t0, 'matrix'))
                self._last_run_info['timings'] = _timings
                # The result was built before the events were read: it gets the same timings.
                result.timings = _timings
            return result

        # ── 8. Memory check: can we clone + prepare on GPU? ─────────────────
        #   prepare() clones bin_arrs. coarsen_bins() uses a zero-memory
        #   CUDA kernel (in-place, no temporaries). However, the pair-free
        #   TE kernel has a known issue with CUDA async errors when both
        #   bin_arrs and large output tensors coexist on GPU after
        #   in-process discretize. Offload prepare to CPU when memory is
        #   tight to ensure the fast pair-free path has maximum VRAM headroom.
        # The uint8 copy of int16 or int32 bins that the global-memory kernel makes (Adaptive-SMEM without
        # coarsening, whose pairs above the shared memory run that kernel): one byte for each bin.
        def gmem_copy_bytes(bins):
            if kernel_obj.name == "Adaptive-SMEM" and coarsening is False and bins.element_size() > 1:
                return bins.nelement()
            return 0

        def least_te_bytes(bins, device=None):
            # The device bytes of the least unit of the TE stage beside the bins, in the segments of the allocator
            # (the stage plans its chunks from the memory left): one pair (its row of a pair list, its TE value and
            # the temporaries of a launch, tenex.kernels.pair_chunk) with a small segment for the small tensors, and
            # a kernel batch of one pair (beside the held free blocks of ``device``).
            from tenex.kernels import _SMALL_SEGMENT
            from tenex.kernels import PAIR_LIST_BYTES
            from tenex.kernels import reserved_bytes
            return (reserved_bytes(PAIR_LIST_BYTES, 4, *(8,) * 5, device=device) + _SMALL_SEGMENT
                    + kernel_obj.peak_batch_bytes(b_max, bins.shape[1], bins.shape[2], 1, tau,
                                                  item_bytes=bins.element_size(), device=device))

        if on_cuda:
            bin_bytes = bin_arrs.element_size() * bin_arrs.nelement()
            from tenex.kernels import available_device_bytes
            free_mem = available_device_bytes(primary_device)   # free memory and the unused allocator cache
            n_pairs = self._pair_count(n_vars)
            output_bytes = n_pairs * 4  # float32
            # Need: the copy of bin_arrs made by prepare(), for bins wider than int8 that prepare() merges the
            # narrower copy and the temporaries of one row (coarsen_bins), the uint8 copy of the global-memory
            # kernel, the output and a kernel batch of one pair
            prepare_extra = ()
            if bin_arrs.element_size() > 1 and coarsening is not False:
                prepare_extra = (bin_arrs.nelement(), bin_arrs[0].nelement() * (2 * bin_arrs.element_size() + 12))
            one_pair_batch = kernel_obj.peak_batch_bytes(b_max, bin_arrs.shape[1], bin_arrs.shape[2], 1, tau,
                                                         item_bytes=bin_arrs.element_size(), device=primary_device)
            # (each a tensor in the segments of the PyTorch allocator, and the segments of the kernel batch, which
            # peak_batch_bytes counts, beside them)
            from tenex.kernels import reserved_bytes
            total_needed = reserved_bytes(bin_bytes, *prepare_extra, gmem_copy_bytes(bin_arrs), output_bytes,
                                          device=primary_device) + one_pair_batch
            # Bins kept on the host (they did not fit the device, also the bins of the lag pairs of several series)
            # are prepared there; with several GPUs every GPU holds the whole bins and the least unit of the TE stage.
            needs_offload = (not bin_arrs.is_cuda or total_needed > free_mem
                             or any(reserved_bytes(bin_bytes, device=d) + least_te_bytes(bin_arrs, d)
                                    > available_device_bytes(d) for d in device_ids[1:]))
        else:
            needs_offload = False
        prepared = False                 # the bins were prepared on the host and moved back to the GPU

        if needs_offload:
            # ── 8a. Offloaded prepare: coarsening on CPU to avoid peak VRAM ──
            vprint(f"[TENEX] bin_arrs={bin_bytes / 2**30:.2f} GB, "
                  f"free={free_mem / 2**30:.2f} GB → offloading prepare to CPU")
            bins_were_on_host = not bin_arrs.is_cuda
            bin_arrs_cpu = bin_arrs.cpu()
            npg_cpu = n_per_var.cpu()
            del bin_arrs, n_per_var
            # the device copy of the cache: its memory goes to the plans below
            self._drop_device_bins(primary_device)
            release_cache(primary_device)

            npg_pre = npg_cpu.clone()  # per-var bin counts before coarsening
            # prepare() changes the bins in place: host bins of the cache are copied, a copy from the device is not
            bin_arrs_cpu, npg_cpu, b_max = kernel_obj.prepare(
                bin_arrs_cpu.clone() if bins_were_on_host else bin_arrs_cpu, npg_cpu.clone(), b_max,
                use_coarsening=coarsening, on_cuda=on_cuda,
                n_vars=n_vars, tau=tau, smem_optin=smem_optin,
            )
            self._check_pair_workspace(npg_cpu, device_ids)
            vprint(f"[TENEX] kernel: {kernel_obj.log_description(b_max=b_max)}")

            # After prepare, try to move back to GPU for fast pair-free path.
            # prepared bin_arrs is same size or smaller (coarsening is in-place).
            prepared_bytes = (bin_arrs_cpu.nelement()
                              * bin_arrs_cpu.element_size())
            release_cache(primary_device)
            # every GPU of the run holds the whole bins
            free_after = min(available_device_bytes(d) for d in device_ids)
            # Need: bin_arrs + n_per_var + the uint8 copy of the global-memory kernel + the least unit of the TE
            # stage (one pair and a kernel batch of one pair; the stage chunks its pairs in the memory left)
            from tenex.kernels import reserved_bytes
            fits_on_gpu = all(reserved_bytes(prepared_bytes, npg_cpu.nelement() * npg_cpu.element_size(),
                                             gmem_copy_bytes(bin_arrs_cpu), device=d)
                              + least_te_bytes(bin_arrs_cpu, d) <= available_device_bytes(d) for d in device_ids)

            if fits_on_gpu:
                # Move back to GPU and use normal pair-free path
                bin_arrs = bin_arrs_cpu.to(primary_device)
                n_per_var = npg_cpu.to(primary_device)
                del bin_arrs_cpu, npg_cpu
                vprint(f"[TENEX] prepared bin_arrs fits on GPU "
                      f"({prepared_bytes / 2**30:.2f} GB < "
                      f"{free_after / 2**30:.2f} GB free)")
                prepared = True
                # Fall through to normal pair-free/pair-based path below
            else:
                # Truly doesn't fit: use gene-blocked compute
                vprint(f"[TENEX] prepared bin_arrs too large for GPU "
                      f"({prepared_bytes / 2**30:.2f} GB > "
                      f"{free_after / 2**30:.2f} GB free), "
                      f"using gene-blocked")
                _coarsened_gb = (b_max != b_binned)
                _run_info.update(
                    mode='gene-blocked', pair_free=True, bin_max=b_max,
                    coarsened=_coarsened_gb,
                    # Count only variables whose bin count actually changed
                    # during coarsening (pre/post comparison), not every
                    # variable that happens to sit at the final b_max.
                    n_coarsened_vars=int((npg_cpu != npg_pre).sum().item()),
                    bin_dtype=str(bin_arrs_cpu.dtype),
                    bin_bytes=bin_arrs_cpu.nelement() * bin_arrs_cpu.element_size(),
                )
                self._last_run_info = _run_info
                self._last_bin_arrs = bin_arrs_cpu
                self._last_n_per_var = npg_cpu
                if profile:
                    _ev[4].record(torch.cuda.current_stream(primary_device))
                    _ev[5].record(torch.cuda.current_stream(primary_device))
                self._compute_gene_blocked(
                    kernel_obj, bin_arrs_cpu, npg_cpu,
                    n_vars, b_max, tau, None,
                    device_ids, t0,
                    coarsening=coarsening, smem_optin=smem_optin,
                )
                if profile:
                    _ev[6].record(torch.cuda.current_stream(primary_device))
                result = self._torch_result()
                if profile:
                    _ev[7].record(torch.cuda.current_stream(primary_device))
                    torch.cuda.synchronize(primary_device)
                    _timings.update(self._collect_timings(_ev, t0, 'pair-free'))
                    self._last_run_info['timings'] = _timings
                    result.timings = _timings
                return result

        # ── 8b. Normal path: clone + prepare on GPU ──────────────────────────
        # (bins prepared on the host and moved back are not prepared again: they are the bins of the run already,
        # and no copy of them beside them on the GPU is made)
        if not prepared:
            ba_clone = bin_arrs.clone()
            npg_clone = n_per_var.clone()
            # Free original tensors before prepare to maximize VRAM
            del bin_arrs, n_per_var
            if on_cuda:
                release_cache(primary_device)
            bin_arrs, n_per_var, b_max = kernel_obj.prepare(
                ba_clone, npg_clone, b_max,
                use_coarsening=coarsening, on_cuda=on_cuda,
                n_vars=n_vars, tau=tau, smem_optin=smem_optin,
            )
            if on_cuda:
                self._check_pair_workspace(n_per_var, device_ids)

        # Store bin_arrs and n_per_var for TransferEntropyResult
        self._last_bin_arrs = bin_arrs
        self._last_n_per_var = n_per_var

        # ── 9. Update run_info after prepare ─────────────────────────────────
        _coarsened = (b_max != b_binned)
        _n_coarsened = 0
        if _coarsened:
            _n_coarsened = int((n_per_var == b_max).sum().item()) if _coarsened else 0
        _run_info.update(
            bin_max=b_max, coarsened=_coarsened,
            n_coarsened_vars=_n_coarsened,
            bin_dtype=str(bin_arrs.dtype),
            bin_bytes=bin_arrs.nelement() * bin_arrs.element_size(),
        )

        if metal and profile:
            _run_info['timings'] = {}
            te_started = time.perf_counter()

        # ── 10. Pair-free fast path ───────────────────────────────────────────
        use_pairfree = (kernel_obj.supports_pairfree and not source_filter)
        # Adaptive-SMEM pair-free can't fall back to gmem per-pair: when
        # coarsening is disabled and the worst-case SMEM still exceeds the
        # budget, the pair-free kernel raises.  In that case downgrade to
        # the pair-based path which has a per-pair gmem fallback.
        if (use_pairfree and on_cuda
                and kernel_obj.name == "Adaptive-SMEM" and coarsening is False):
            # Every pair replays the Adaptive-SMEM block only when the worst pair fits ORDER_SHARED_BYTES (the order of
            # every GPU) and the shared memory of this GPU.
            from tenex.kernels import ORDER_SHARED_BYTES
            _post_smem = compute_smem_bytes(b_max, bin_arrs.shape[1], K, tau)
            if _post_smem > min(smem_optin, ORDER_SHARED_BYTES):
                use_pairfree = False
                vprint(
                    f"[TENEX] coarsening disabled and smem_worst={_post_smem} "
                    f"> smem_optin={smem_optin}: using pair-based path so "
                    f"per-pair gmem fallback can handle overflow"
                )
        n_pairs = n_vars * (n_vars - 1)

        if profile and on_cuda:
            _ev[4].record(torch.cuda.current_stream(primary_device))

        # A mixed Adaptive-SMEM plan (some pairs above the shared memory) on one GPU runs by classes in one pair-free
        # call when the class execution applies: the pairs keep the block geometry of their kernel in the pair-based
        # path (Adaptive-SMEM, or the GMEM fallback), so the values are the same.
        mixed_entropies = None
        if (not use_pairfree and on_cuda and len(device_ids) <= 1 and not source_filter
                and kernel_obj.name == "Adaptive-SMEM" and coarsening is False):
            from tenex.kernels.adaptive_smem import compute_te_adaptive_smem_mixed_classes
            if profile:
                _ev[5].record(torch.cuda.current_stream(primary_device))
            mixed_entropies = compute_te_adaptive_smem_mixed_classes(bin_arrs, n_per_var, tau)
        if mixed_entropies is not None:
            _run_info['mode'] = 'pair-free'
            _run_info['pair_free'] = True
            _run_info['mixed_classes'] = True
            _memory_plan.record_route("hte_torch.mixed_classes")
            _memory_plan.record_unit("hte_torch.mixed_classes_call")
            vprint(f"[TENEX] pairs: {n_pairs:,} (pair-free, mixed plan by classes)")
            if profile and on_cuda:
                _ev[6].record(torch.cuda.current_stream(primary_device))
            self._last_run_info = _run_info
            result = self._assemble_result_pairfree(mixed_entropies, n_vars, t0)
            if profile and on_cuda:
                _ev[7].record(torch.cuda.current_stream(primary_device))
                torch.cuda.synchronize(primary_device)
                _timings.update(self._collect_timings(_ev, t0, 'pair-free'))
                self._last_run_info['timings'] = _timings
                # The result was built before the events were read: it gets the same timings.
                result.timings = _timings
            return result

        if use_pairfree:
            _run_info['mode'] = 'pair-free'
            _run_info['pair_free'] = True
            _memory_plan.record_route("hte_torch.pair_free")
            vprint(f"[TENEX] pairs: {n_pairs:,} (pair-free)")
            vprint(f"[TENEX] kernel: {kernel_obj.log_description(b_max=b_max)}")

            if profile and on_cuda:
                _ev[5].record(torch.cuda.current_stream(primary_device))

            apple_scores = None
            dense_metal = None
            if (metal and not self._apple_group and 128 <= n_vars <= 46341
                    and bin_arrs.device.type == "cpu" and bin_arrs.dtype in (torch.int8, torch.uint8)
                    and apple_silicon()):
                if kernel_obj.name == "MTL-HTE-B2" and K == 1:
                    from tenex.kernels.cpu_kernel import packed_metal_scores
                    dense_metal = packed_metal_scores(bin_arrs[:, :, 0], tau)
                elif kernel_obj.name == "MTL-HTE":
                    from tenex.kernels.metal import shared_histogram
                    dense_metal = shared_histogram(bin_arrs, int(b_max), tau)
            if self._apple_group:
                from tenex.kernels.cpu_kernel import grouped_binary_scores
                apple_scores = grouped_binary_scores(bin_arrs, tau, self._apple_group)
            elif (apple_auto and kernel is None
                    and kernel_obj.name == "CPU-Kernel" and b_max == 2 and K == 1
                    and segment_starts is None and 2 <= n_vars <= 46341 and bin_arrs.numel() <= 2**31 - 1):
                from tenex.kernels.cpu_kernel import automatic_binary_scores
                apple_scores = automatic_binary_scores(bin_arrs, tau)
            if dense_metal is not None:
                _run_info["backend_reason"] = ("Metal packed binary TE with shared matrix"
                                               if kernel_obj.name == "MTL-HTE-B2" else
                                               "Metal histogram TE with shared matrix")
            elif apple_scores is not None:
                entropies, reason = apple_scores
                _run_info["backend_reason"] = reason
                vprint(f"[TENEX] {reason}")
            elif len(device_ids) <= 1:
                entropies = self._compute_pairfree_chunked(
                    kernel_obj, bin_arrs, n_per_var,
                    n_vars, b_max, tau, primary_device,
                )
            else:
                entropies = self._compute_pairfree_pipelined(
                    kernel_obj, bin_arrs, n_per_var,
                    n_vars, b_max, tau, device_ids,
                )

            if profile and on_cuda:
                _ev[6].record(torch.cuda.current_stream(primary_device))

            if metal and profile:
                _run_info['timings']['te'] = time.perf_counter() - te_started
            self._last_run_info = _run_info
            if dense_metal is not None:
                self._result_matrix = dense_metal
                _report_throughput(n_pairs, t0)
                return self._torch_result()
            result = self._assemble_result_pairfree(entropies, n_vars, t0)

            if profile and on_cuda:
                _ev[7].record(torch.cuda.current_stream(primary_device))
                torch.cuda.synchronize(primary_device)
                _timings.update(self._collect_timings(_ev, t0, 'pair-free'))
                self._last_run_info['timings'] = _timings
                # The result was built before the events were read: it gets the same timings.
                result.timings = _timings
            return result

        # ── 11. Standard pair-based path ─────────────────────────────────────
        _run_info['mode'] = 'pair-based'
        _memory_plan.record_route("hte_torch.pair_based")
        _run_info['pair_free'] = False
        n_pairs = self._pair_count(n_vars)
        vprint(f"[TENEX] pairs: {n_pairs:,}")
        vprint(f"[TENEX] kernel: {kernel_obj.log_description(b_max=b_max)}")

        # the kernel batch of the pairs on a GPU (an L2-based heuristic: no cost, deterministic)
        batch_size = None
        if on_cuda:
            batch_size = kernel_obj.heuristic_batch_size(
                bin_arrs, b_max, tau,
            )
            peak_pp = kernel_obj.peak_bytes_per_pair(b_max, bin_arrs.shape[1],
                                                      bin_arrs.shape[2], tau)
            vprint(f"[TENEX] batch_size={batch_size:,} "
                  f"({batch_size * peak_pp / 2**20:.0f} MB working set, "
                  f"{peak_pp} B/pair)")

        # The result [source, target], filled chunk by chunk of the pair list (no list of all pairs is kept).
        result_matrix = np.zeros((n_vars, n_vars), dtype=np.float32)
        if n_pairs == 0:
            # Edge case: TF filter produced no valid pairs
            self._last_run_info = _run_info
            return self._assemble_result(
                np.empty(0, dtype=np.float32), np.empty((0, 2), dtype=np.int64), n_vars, t0,
                matrix=result_matrix,
            )

        if len(device_ids) <= 1:
            # Transfer pairs in chunks to avoid OOM on small-VRAM GPUs.
            # The chunk and the kernel batch are planned together from one
            # reading of the memory available: the pairs of a chunk, their TE
            # values and the temporaries of a launch, beside the peak of a
            # kernel batch of at most the pairs of the chunk.
            from tenex.kernels import pair_chunk
            if on_cuda:
                release_cache(primary_device)
                from tenex.kernels import available_device_bytes
                free_mem = available_device_bytes(primary_device)   # free memory and the unused allocator cache
                batch = batch_size or 4096
                T_dim, K_dim, item_bytes = bin_arrs.shape[1], bin_arrs.shape[2], bin_arrs.element_size()
                max_pairs_per_chunk = pair_chunk(
                    n_pairs, free_mem,
                    batch_bytes=lambda pairs: kernel_obj.peak_batch_bytes(b_max, T_dim, K_dim, min(batch, pairs), tau,
                                                                          item_bytes=item_bytes,
                                                                          device=primary_device), device=primary_device)
            else:
                # CPU path: no VRAM constraint; run in one shot.
                free_mem = 0
                max_pairs_per_chunk = n_pairs
            _memory_plan.record_pieces("hte_torch.pair_chunks", n_pairs, max_pairs_per_chunk)
            if batch_size:
                _memory_plan.record_pieces("hte_torch.kernel_batches", min(n_pairs, max_pairs_per_chunk), batch_size)
            if max_pairs_per_chunk >= n_pairs:
                # Fits in one shot
                pairs_np = self._pair_chunk(n_vars, 0, n_pairs)
                pairs_t = torch.from_numpy(pairs_np).to(primary_device)
                entropies = kernel_obj.compute_single_gpu(
                    bin_arrs, pairs_t, b_max, n_per_var,
                    tau, batch_size, primary_device,
                )
                del pairs_t
                self._write_pairs(result_matrix, pairs_np, entropies)
            else:
                # Chunked transfer: compute in batches, the pairs of a chunk made on the host when it runs
                n_chunks = (n_pairs + max_pairs_per_chunk - 1) // max_pairs_per_chunk
                vprint(f"[TENEX] pairs chunked: {n_chunks} chunks "
                      f"({max_pairs_per_chunk:,} pairs/chunk, "
                      f"free={free_mem / 2**30:.1f} GB)")
                for ci in range(n_chunks):
                    beg = ci * max_pairs_per_chunk
                    end = min(beg + max_pairs_per_chunk, n_pairs)
                    pairs_np = self._pair_chunk(n_vars, beg, end)
                    p_chunk = torch.from_numpy(pairs_np).to(primary_device)
                    ent_chunk = kernel_obj.compute_single_gpu(
                        bin_arrs, p_chunk, b_max, n_per_var,
                        tau, batch_size, primary_device,
                    )
                    del p_chunk
                    self._write_pairs(result_matrix, pairs_np, ent_chunk)
        else:
            # Use post-prepare data (kernel_obj.prepare may modify bin_arrs,
            # e.g. Adaptive-SMEM bin coarsening — CPU cache is pre-prepare)
            from tenex.kernels import MULTI_GPU_HOST_BYTES_PER_PAIR
            from tenex.kernels import _try_pin
            from tenex._memory_plan import host_room
            from tenex._memory_plan import items
            bin_cpu = _try_pin(bin_arrs.cpu() if bin_arrs.is_cuda else bin_arrs)
            npg_cpu = n_per_var.cpu() if n_per_var.is_cuda else n_per_var
            # groups of pairs whose host arrays of the dispatch fit the host memory available (one group when
            # all fit); a pair has the same value in any group
            group = items(n_pairs, MULTI_GPU_HOST_BYTES_PER_PAIR, host_room())
            for beg in range(0, n_pairs, group):
                pairs_np = self._pair_chunk(n_vars, beg, min(beg + group, n_pairs))
                entropies = kernel_obj.compute_multi_gpu(
                    bin_cpu, pairs_np, b_max, npg_cpu,
                    tau, batch_size, device_ids, smem_optin=smem_optin,
                )
                self._write_pairs(result_matrix, pairs_np, entropies)
            del bin_cpu
        entropies = np.empty(0, dtype=np.float32)
        pairs_np = np.empty((0, 2), dtype=np.int64)

        # ── 12. Assemble result ───────────────────────────────────────────────
        if profile and on_cuda:
            _ev[6].record(torch.cuda.current_stream(primary_device))

        if metal and profile:
            _run_info['timings']['te'] = time.perf_counter() - te_started
        self._last_run_info = _run_info
        result = self._assemble_result(entropies, pairs_np, n_vars, t0, matrix=result_matrix)

        if profile and on_cuda:
            _ev[7].record(torch.cuda.current_stream(primary_device))
            torch.cuda.synchronize(primary_device)
            _timings.update(self._collect_timings(_ev, t0, 'pair-based'))
            self._last_run_info['timings'] = _timings
            result.timings = _timings
        return result

    # ── Private: variable-blocked computation (memory-constrained GPUs) ──

    def _compute_gene_blocked(self, kernel_obj, bin_arrs_cpu, n_per_var_cpu,
                              n_vars, b_max, tau, batch_size,
                              device_ids, t0, coarsening=None, smem_optin=None):
        """Compute TE via 2D variable blocks for memory-constrained GPUs.

        bin_arrs stays on CPU.  For each (target_block, source_block),
        only the required variable rows are transferred to GPU, TE is
        computed, and the GPU memory is freed before the next block.
        """
        from tenex._worker_pool import ThreadPoolExecutor

        # Determine block size from the smallest GPU's free memory.
        # Budget must cover: bin_arrs subset + output tensor.
        # Cross pair-free eliminates the pairs tensor (16B/pair savings).
        #   bin_arrs: 2 * B * bytes_per_var   (worst case: disjoint target/source)
        #   output:   B * B * 4                (float32 per pair)
        # Total per-pair: 4 bytes (output only, no pairs tensor)
        # The largest B whose rows and pair tensors fit the budget in segments (_gene_block_size)
        # Fallback: if kernel has no cross pair-free, use 60*B² (the pair list, the TE values and the temporaries of
        # a launch with a pair list)
        use_cross_pairfree = (hasattr(kernel_obj, 'compute_pairfree_cross')
                              and self._sources is None)
        if (use_cross_pairfree and coarsening is False
                and kernel_obj.name == "Adaptive-SMEM"):
            # Same rule as the path with the bins on the GPU: without coarsening the pair-free Adaptive-SMEM
            # kernels take only pairs within the shared memory, so a worst pair above it selects the pair-based
            # blocks, whose pairs above the shared memory run the global-memory kernel.
            from tenex.kernels import ORDER_SHARED_BYTES
            _worst_smem = compute_smem_bytes(
                b_max, bin_arrs_cpu.shape[1], bin_arrs_cpu.shape[2], tau)
            _shared_limit = smem_optin if smem_optin else query_smem_optin(device_ids)
            if _worst_smem > min(_shared_limit, ORDER_SHARED_BYTES):
                use_cross_pairfree = False
        for _d in device_ids:
            release_cache(_d)
        from tenex.kernels import PAIR_LAUNCH_BYTES
        from tenex.kernels import PAIR_LIST_BYTES
        from tenex.kernels import available_device_bytes
        min_free = min(available_device_bytes(d) for d in device_ids)   # free memory and the unused cache
        bytes_per_var = (bin_arrs_cpu[0].nelement()
                          * bin_arrs_cpu.element_size())
        if (not use_cross_pairfree and kernel_obj.name == "Adaptive-SMEM" and coarsening is False
                and bin_arrs_cpu.element_size() > 1):
            # the uint8 copy of the rows of a block that the global-memory kernel makes for its pairs
            bytes_per_var += bin_arrs_cpu[0].nelement()
        budget = max(0, min_free)
        # beside the tensors of a block, the kernel batch of one pair at least: a block plans its chunks of pairs
        # together with the kernel batch and its rows from the memory before its rows (_process_block), so its launches
        # take what the block leaves, and the block counts only the least of them
        launch = 0
        plan_device = None          # (the device of the least room, whose held free blocks the plans count)
        if not use_cross_pairfree:
            from tenex._memory_plan import device_room
            from tenex.kernels import _SMALL_SEGMENT
            from tenex.kernels import reserved_bytes
            T_dim, K_dim, item = bin_arrs_cpu.shape[1], bin_arrs_cpu.shape[2], bin_arrs_cpu.element_size()
            # (the device of the call with the least room: the refusal names it, so a retry charges that device;
            # its held free blocks count in the plans of the blocks)
            rooms = {d: device_room(torch.device(f'cuda:{d}')) for d in device_ids}
            smallest = min(rooms, key=rooms.get)
            room = rooms[smallest]
            plan_device = torch.device(f'cuda:{smallest}')
            launch = kernel_obj.peak_batch_bytes(b_max, T_dim, K_dim, 1, tau, item_bytes=item, device=plan_device)
            # The least unit of a block, refused before any block runs when a GPU of the run cannot hold it: the
            # rows of one target and one source (whose segments the batch shares), the pair, its value and the
            # temporaries of its launch, and the kernel batch of the pair.
            least = (reserved_bytes(PAIR_LIST_BYTES, 4, *(8,) * 5, device=plan_device) + _SMALL_SEGMENT
                     + kernel_obj.peak_batch_bytes(b_max, T_dim, K_dim, 1, tau, item_bytes=item,
                                                   held=(2 * bytes_per_var, 2 * 4), device=plan_device))
            if least > room:
                raise refusal(f"one gene pair of the {kernel_obj.name} kernel", least, room, int(smallest),
                              detail=" with the rows of its two genes",
                              suffix="; coarsening=True (the default) or bin_max_fix bound the bins")
        # the tensors of the pairs of a block, each its own (bytes for each pair): the output only, vs the pair list,
        # the output and the five int64 temporaries of the checks of the list of a launch (PAIR_LAUNCH_BYTES)
        pair_tensors = (4,) if use_cross_pairfree else (PAIR_LIST_BYTES, 4) + (8,) * ((PAIR_LAUNCH_BYTES - 4) // 8)
        launch_of = None
        if not use_cross_pairfree:
            # (the kernel batch of every pair of a block, so that the pairs of a block run in one chunk of
            # _process_block, which plans them in the same model: the blocks of pairs then do not grow with the
            # capacity as the blocks of genes do)
            def launch_of(pairs):
                return kernel_obj.peak_batch_bytes(b_max, T_dim, K_dim, max(1, min(batch_size or pairs, pairs)), tau,
                                                   item_bytes=item, device=plan_device)
        block_size = self._gene_block_size(budget, bytes_per_var, pair_tensors, n_vars, launch=launch,
                                           launch_of=launch_of, device=plan_device)
        _memory_plan.record_route("hte_torch.gene_blocked")
        _memory_plan.record_pieces("hte_torch.gene_blocks", n_vars, block_size)

        # Multi-GPU: ensure enough blocks for GPU distribution.
        # Total jobs = n_blocks^2. We need n_blocks^2 >= n_gpus for any
        # distribution at all. For decent load balance with round-robin,
        # n_blocks >= n_gpus is sufficient (n_blocks^2 >= n_gpus^2 jobs).
        # Larger n_blocks = more overhead (data transfers), so keep it minimal.
        n_gpus = len(device_ids)
        if n_gpus > 1:
            min_blocks = n_gpus
            max_block_for_dist = max(1, n_vars // min_blocks)
            block_size = min(block_size, max_block_for_dist)

        n_blocks = (n_vars + block_size - 1) // block_size
        n_pairs_total = n_vars * (n_vars - 1)

        # Source filter: valid source variable indices
        source_idx_arr = self._source_indices()

        _mode = "cross pair-free" if use_cross_pairfree else "pair-based"
        vprint(f"[TENEX] var-blocked ({_mode}): {block_size} vars/block, "
              f"{n_blocks}x{n_blocks}={n_blocks ** 2} blocks "
              f"(capacity={budget / 2**30:.1f} GB, "
              f"bin/var={bytes_per_var / 1024:.0f} KB)")
        vprint(f"[TENEX] pairs: {n_pairs_total:,}")

        # The result [source, target] = TE(source -> target), written by each block into its own cells (no
        # transposed copy, no list of the values of all blocks).
        result_matrix = np.zeros((n_vars, n_vars), dtype=np.float32)

        # Build block jobs: (t_start, t_end, s_start, s_end)
        jobs = []
        for tb in range(n_blocks):
            t_s = tb * block_size
            t_e = min(t_s + block_size, n_vars)
            for sb in range(n_blocks):
                s_s = sb * block_size
                s_e = min(s_s + block_size, n_vars)
                jobs.append((t_s, t_e, s_s, s_e))

        def _process_block(t_start, t_end, s_start, s_end, device):
            """Process one (target, source) variable block on device; its values go to result_matrix."""
            targets = np.arange(t_start, t_end, dtype=np.int64)
            sources = np.arange(s_start, s_end, dtype=np.int64)
            is_diagonal = (t_start == s_start and t_end == s_end)

            if use_cross_pairfree and not is_diagonal:
                # ── Cross pair-free: no pairs tensor needed ──
                # bin_sub layout: [tgt_rows | src_rows]
                var_indices = np.concatenate([targets, sources])
                bin_sub = bin_arrs_cpu[var_indices].to(device)
                npg_sub = n_per_var_cpu[var_indices].to(device)

                n_tgt = len(targets)
                n_src = len(sources)
                ents = kernel_obj.compute_pairfree_cross(
                    bin_sub, npg_sub, n_tgt, n_src, tau, device,
                )
                del bin_sub, npg_sub

                # pair (target t, source s) -> [s, t]
                result_matrix[s_start:s_end, t_start:t_end] = ents.reshape(n_tgt, n_src).T
                return

            elif use_cross_pairfree and is_diagonal:
                # ── Diagonal block: standard pair-free (self-pairs excluded) ──
                if len(targets) < 2:
                    # A block of one variable has no ordered pair: nothing to launch.
                    return
                bin_sub = bin_arrs_cpu[targets].to(device)
                npg_sub = n_per_var_cpu[targets].to(device)

                n_local = len(targets)
                ents = kernel_obj.compute_pairfree(
                    bin_sub, n_local, b_max, npg_sub, tau, device,
                )
                del bin_sub, npg_sub

                # local target i: sources [0..i-1, i+1..n_local-1] of the block (self-pairs excluded)
                ent_2d = ents.reshape(n_local, n_local - 1)
                for i in range(n_local):
                    column = t_start + i
                    result_matrix[t_start:column, column] = ent_2d[i, :i]
                    result_matrix[column + 1:t_end, column] = ent_2d[i, i:]
                return

            # ── Fallback: pair-based (TF filter or no cross support) ──
            tt, ss = np.meshgrid(targets, sources, indexing='ij')
            pairs_all = np.column_stack([tt.ravel(), ss.ravel()])
            del tt, ss

            # Remove self-pairs
            mask = pairs_all[:, 0] != pairs_all[:, 1]

            # Apply TF filter if present
            if source_idx_arr is not None:
                mask &= np.isin(pairs_all[:, 1], source_idx_arr)
            pairs_global = pairs_all[mask]
            del pairs_all, mask

            if len(pairs_global) == 0:
                return

            # Unique variables = target_range ∪ source_range
            unique_vars = np.union1d(targets, sources)

            # Global → local index mapping
            inv_map = np.empty(n_vars, dtype=np.int64)
            inv_map[unique_vars] = np.arange(len(unique_vars), dtype=np.int64)
            local_pairs = inv_map[pairs_global]

            # VRAM-aware: chunk pairs to avoid OOM from the pairs tensor, the output and the launch temporaries,
            # planned together with the kernel batch (the batch of the call, else the pairs of the chunk) and the
            # rows of the block, whose segments the batch shares, from one reading of the memory before the rows
            n_block_pairs = len(local_pairs)
            release_cache(device)
            from tenex.kernels import available_device_bytes
            _avail = available_device_bytes(device)   # free memory and the unused allocator cache

            # Transfer variable subset to GPU
            bin_sub = bin_arrs_cpu[unique_vars].to(device)
            npg_sub = n_per_var_cpu[unique_vars].to(device)

            from tenex._memory_plan import fitting_items
            from tenex.kernels import _SMALL_SEGMENT
            rows = (bin_sub.nelement() * bin_sub.element_size(), npg_sub.nelement() * npg_sub.element_size())
            # (the shape of the rows, read before the del of bin_sub below, for the plan of the kernel batch)
            sub_time, sub_width, sub_item = bin_sub.shape[1], bin_sub.shape[2], bin_sub.element_size()
            # (the model of _gene_block_size: the rows and the pair tensors of a chunk in the segments of the
            # allocator, which the pair tensors share with the rows, beside one small segment and the kernel batch of
            # the chunk; a block that _gene_block_size planned runs its pairs in one chunk)
            max_pairs_chunk = fitting_items(
                n_block_pairs, lambda pairs: rows + tuple(size * pairs for size in pair_tensors),
                _avail - _SMALL_SEGMENT,
                held_of=lambda pairs: kernel_obj.peak_batch_bytes(
                    b_max, sub_time, sub_width, max(1, min(batch_size or pairs, pairs)), tau,
                    item_bytes=sub_item, device=device), device=device)

            _memory_plan.record_pieces("hte_torch.block_pair_chunks", n_block_pairs, max_pairs_chunk)
            for ci in range(0, n_block_pairs, max_pairs_chunk):
                ce = min(ci + max_pairs_chunk, n_block_pairs)
                p_chunk = torch.from_numpy(local_pairs[ci:ce]).to(device)
                ec = kernel_obj.compute_single_gpu(
                    bin_sub, p_chunk, b_max, npg_sub,
                    tau, batch_size or max_pairs_chunk, device,
                )
                del p_chunk
                self._write_pairs(result_matrix, pairs_global[ci:ce], ec)

            del bin_sub, npg_sub

        if len(device_ids) <= 1:
            dev = self._primary_device(device_ids)
            for (t_s, t_e, s_s, s_e) in jobs:
                _process_block(t_s, t_e, s_s, s_e, dev)
        else:
            # Multi-GPU: each GPU gets its own worker thread; the blocks write disjoint cells of the result
            n_gpus = len(device_ids)
            jobs_per_gpu = [[] for _ in range(n_gpus)]
            for ji, job in enumerate(jobs):
                jobs_per_gpu[ji % n_gpus].append(job)

            def _gpu_worker(rank):
                dev_id = device_ids[rank]
                torch.cuda.set_device(dev_id)
                dev = torch.device(f'cuda:{dev_id}')
                for (t_s, t_e, s_s, s_e) in jobs_per_gpu[rank]:
                    _process_block(t_s, t_e, s_s, s_e, dev)

            with ThreadPoolExecutor(max_workers=n_gpus) as pool:
                futures = [pool.submit(carried(_gpu_worker), r) for r in range(n_gpus)]
                for fut in futures:
                    fut.result()

        self._result_matrix = result_matrix  # [i,j] = TE(i→j), C order as on the native backend

        _report_throughput(n_pairs_total, t0)
        return self._result_matrix

    @staticmethod
    def _gene_block_size(room: int, bytes_per_var: int, bytes_per_pair, n_vars: int, launch: int = 0,
                         launch_of=None, device=None) -> int:
        """Variables of a block of the gene-blocked mode: the largest B whose tensors fit ``room``: the rows of a
        target and a source block (bytes_per_var each), their int32 bin counts and, for the B² pairs of the block,
        one tensor for each entry of ``bytes_per_pair`` (the bytes of each pair in that tensor; an integer is one
        tensor), in the segments of the PyTorch allocator (fitting_items), beside one segment of its small pool for
        the small tensors of a launch and ``launch``, the bytes of the kernel batch of one pair (the least launch).
        A block plans the chunks of its pairs, and so the workspace of its launches, from the memory that it leaves
        (_process_block), so the plan of the block keeps no fixed workspace beside it: under a small room the block
        takes the room and its launches take smaller chunks, instead of blocks of one variable each. With
        ``launch_of`` (the bytes of the kernel batch of a count of pairs) the block holds the kernel batch of its B²
        pairs instead (beside the rows and pair tensors, the model of _process_block), so its pairs run in one chunk
        and the chunks of a block do not grow with the capacity. At least 1, at most n_vars."""
        from tenex._memory_plan import fitting_items
        from tenex.kernels import _SMALL_SEGMENT
        per_pair = (int(bytes_per_pair),) if isinstance(bytes_per_pair, (int, np.integer)) else \
            tuple(int(size) for size in bytes_per_pair)
        held_of = None if launch_of is None else (lambda size: int(launch_of(size * size)))
        return fitting_items(max(1, int(n_vars)),
                             lambda size: (2 * size * bytes_per_var, 2 * size * 4) + tuple(p * size * size
                                                                                         for p in per_pair),
                             int(room) - _SMALL_SEGMENT - (0 if launch_of is not None else int(launch)),
                             held_of=held_of, device=device)

    # ── Private: VRAM-aware pair-free computation ──────────────────────────────

    @staticmethod
    def _compute_pairfree_chunked(kernel_obj, bin_arrs, n_per_var,
                                   n_vars, b_max, tau, device):
        """Pair-free with VRAM-aware chunking.

        The output tensor for pair-free is n_pairs * 4 bytes.  For large
        datasets (e.g. CeNGEN: 504M pairs = 1.88 GB) this can exceed
        available VRAM on small GPUs (e.g. 2080 Ti 11 GB).

        This method queries free VRAM, computes how many pairs fit in one
        chunk (output + kernel overhead), and calls compute_pairfree in
        chunks, concatenating the results on CPU.
        """
        n_pairs = n_vars * (n_vars - 1)
        output_bytes = n_pairs * 4  # float32 output

        if device.type == 'cuda':
            release_cache(device)
            from tenex.kernels import available_device_bytes
            available = available_device_bytes(device)   # free memory and the unused allocator cache
        else:
            available = output_bytes  # CPU: no limit

        if output_bytes <= available:
            # All pairs fit in one shot
            return kernel_obj.compute_pairfree(
                bin_arrs, n_vars, b_max, n_per_var,
                tau, device,
            )

        # Chunk: each chunk output = chunk_pairs * 4 bytes (in the segments of the PyTorch allocator)
        from tenex.kernels import planned_items
        max_pairs_per_chunk = planned_items(n_pairs, lambda pairs: (4 * pairs,), available, device=device)
        _memory_plan.record_pieces("hte_torch.pairfree_chunks", n_pairs, max_pairs_per_chunk)
        n_chunks = (n_pairs + max_pairs_per_chunk - 1) // max_pairs_per_chunk
        vprint(f"[TENEX] pair-free chunked: {n_chunks} chunks "
              f"({max_pairs_per_chunk:,} pairs/chunk, "
              f"available={available / 2**30:.1f} GB, "
              f"output={output_bytes / 2**30:.1f} GB)")

        # Pre-allocate output to avoid np.concatenate
        output = np.empty(n_pairs, dtype=np.float32)
        offset = 0
        for _ in range(n_chunks):
            n_local = min(max_pairs_per_chunk, n_pairs - offset)
            if n_local <= 0:
                break
            ent_chunk = kernel_obj.compute_pairfree(
                bin_arrs, n_vars, b_max, n_per_var,
                tau, device, pair_offset=offset, n_pairs_local=n_local,
            )
            output[offset:offset + n_local] = ent_chunk
            offset += n_local

        return output

    # ── Private: kernel selection ─────────────────────────────────────────────

    # ── Backend selection and the native path ─────────────────────────────

    _NATIVE_BINNING = frozenset({
        "fsbw-l", "default", "fsbw", "fsbw-r", "fsbn", "log", "fsbq",
        "k-means", "fsbw-b", "fsbw-i", "fsbw-t",
    })
    _NATIVE_BINARIZATION = frozenset({"detection", "mean", "median", "quantile"})
    _NATIVE_CPU_BINNING = frozenset({"fsbw-l", "default"})

    _NETWORK_METHODS = ('fdr', 'surrogate_test', 'trace', 'point')
    _TE_OPTIONS = ('binning_method', 'binarization', 'quantile', 'kp', 'num_bins', 'tau', 'coarsening', 'bin_max_fix')
    _NETWORK_OPTIONS = {
        'fdr': {'fdr': 0.01, 'top_k': 0, 'dpi_trim': True, 'dpi_trim_threshold': 0.0},
        'surrogate_test': {'fdr': 0.01, 'n_surrogates': None, 'seed': 42, 'n_strata': 10, 'min_distinct': 10,
                           'shuffle_method': None, 'dpi_trim': False, 'dpi_trim_threshold': 0.0},
        'trace': {'n_cutoff_draws': 100, 'z_threshold': 2.0},
        'point': {'test': 'paper', 'n_surrogates': 100, 'seed': 42, 'alpha': 0.05, 'shuffle_method': 'sample',
                  'random_stream': 'bijection', 'fdr': None, 'conditions': None, 'pruning': True, 'final_test': True,
                  'max_steps': None},
    }
    # density='gaussian' (tenex.inference.gaussian_surrogate): shift surrogates ('mirror' or 'circular') of every
    # variable without conditions and of the source only with them (shift_targets None; False: the source only);
    # p-values of gaussian_surrogate.P_METHODS; strata of the pooled null from the fraction of samples outside the most
    # frequent value of each variable or none. The defaults follow the calibration on synthetic null data recorded
    # in docs/compute.md.
    _GAUSSIAN_SURROGATE_OPTIONS = {'fdr': 0.01, 'n_surrogates': 100, 'seed': 42, 'n_strata': 1, 'min_distinct': 10,
                                   'shuffle_method': 'mirror', 'p_method': 'scaled_chi2', 'shift_targets': None}
    _NETWORK_OUTPUTS = {'edges', 'te', 'bins', 'statistics'}

    @classmethod
    def available_methods(cls) -> list[str]:
        """Return the methods supported by infer_network()."""
        return list(cls._NETWORK_METHODS)

    @_restores_verbosity
    @keeps_current_device(_network_uses_cuda)
    @scoped
    @retries_out_of_memory
    def infer_network(
        self,
        method: str = 'fdr',
        *,
        density: Optional[str] = None,
        devices: Union[int, list, str, None] = None,
        outputs=('edges',),
        deconvolve=False,
        verbose: Optional[bool] = None,
        **options,
    ):
        """
        Infer the network from the data in one device-resident run (the workflow layer: TE and edge selection in
        one call, with the bits of composing compute() and NetWeaver by hand).

        Parameters
        ----------
        method   : the inference procedure.
                   'fdr' — the FDR rule: z-score of the TE values,
                   Benjamini-Hochberg FDR and DPI trimming. The edges are
                   those of NetWeaver(engine.compute()).infer('fdr'), bit for
                   bit: the TE matrix is computed by the native backend and
                   thresholded on the device with the arithmetic of that
                   path. With density='gaussian' only the TE is computed,
                   also for the 'te' output. te_outputs (the outputs of
                   compute(density='gaussian'), default ('te',)) adds the
                   partial correlation and the p-values to that result.
                   'bins' (density='gaussian') and 'statistics' raise a
                   ValueError, accelerator as an option a TypeError.
                   'surrogate_test' — the pooled surrogate test with source
                   shifts in the native backend: the surrogate TE values,
                   their moments, the stratified pooled null, BH and the edges
                   are computed on the device in one C++/CUDA call. Every
                   source is shifted by the default shift of the series
                   (shuffle_method below), and the pooled null takes the
                   symmetric guard.
                   With data of several series (a list of series or the 3-D
                   layout) every source is rotated within each series
                   (docs/inference.md, Several series).
                   'trace' — TRACE (Julian Lee, 2025; marginal TE cutoff,
                   causal network, OutTE and InTE) on the device-resident TE
                   matrix and bins of the native backend; the same results as
                   NetWeaver(engine.compute()).infer('trace'). For data of
                   several series OutTE and InTE count the lag pairs within
                   the series, as the TE does. NetworkResult.trace holds the
                   TRACEDetails.
                   'point' — POINT (Julian Lee, 2025): for every target,
                   forward selection of sources by conditional mutual
                   information with a surrogate test, backward elimination
                   and a final joint test. With density='histogram' it runs on
                   the bins of the engine before coarsening (exact integer
                   entropies; the same network on any GPU, number of GPUs and
                   number of workers); with density='gaussian' Gaussian POINT
                   uses linear conditional scores on the continuous values.
                   Targets run in parallel over the devices. A lag pair lies
                   within one series of data of several series (the bins of
                   all samples, as for the series joined into one matrix) and
                   within one component of the bins of FSBW-B and FSBW-T.
                   NetworkResult.point holds the POINTDetails.
        density  : 'histogram' (default, TNX-HTE) or 'gaussian' (TNX-GTE:
                   'fdr' on the TE matrix of compute(density='gaussian'), and
                   'surrogate_test': the Gaussian TE of shift surrogates, with
                   every variable shifted without conditions and the source
                   only with them; see tenex.inference.gaussian_surrogate).
                   'point' supports both densities. 'trace' takes 'histogram'.
        devices  : the GPUs of the run, as compute() takes them ('auto' for
                   every GPU, an index or a list of indices); default None:
                   the first GPU of the engine setting for 'fdr', 'trace' and
                   'surrogate_test' with density='histogram', every GPU of the
                   engine setting for 'point' and 'surrogate_test' with
                   density='gaussian'. 'fdr' and 'trace' compute the TE with
                   compute(devices=...) and select the network on the first
                   GPU ('trace': OutTE and InTE there too), with the edges of
                   one GPU bit for bit. With
                   density='gaussian' compute() chooses how many of these GPUs
                   (the first ones) compute the TE, as in docs/compute.md
                   (Memory and GPUs), which changes no bit.
                   net.plan['devices'] names the GPUs that computed it. 'point'
                   and 'surrogate_test' with density='gaussian' run over them;
                   'surrogate_test' with density='histogram' runs on one GPU
                   and takes one. The type and value of devices are checked
                   without reading CUDA state (TypeError, ValueError naming
                   devices), then the GPUs of the host (ValueError). The
                   calling thread gets its current CUDA context (none when
                   none was current) and the current device of PyTorch back,
                   also after an error, as for compute() (docs/compute.md).
        outputs  : what to return besides the edges: 'te' (the TE matrix, a
                   device-resident TransferEntropyResult), 'bins' (the bins
                   with it), 'statistics' ('surrogate_test' only: mean and std of
                   the surrogates, effective TE and p-values). The outputs
                   stay on the device until a NumPy copy is requested.
        deconvolve : False (default), True, or a NetworkDeconvolution.
                   Apply directed ND to the selected edges and return their
                   new weights in NetworkResult.deconvolved_grn. The weights
                   in grn and the original test statistics retain their
                   values. True uses the default ND configuration (scale 0.99).
        verbose  : None (default) keeps the setting of tenex.set_verbose;
                   True or False applies to this call only.
        **options: options of the method, overriding its defaults:
                   'fdr': fdr=0.01, top_k=0, dpi_trim=True,
                   dpi_trim_threshold=0.0, and with density='gaussian'
                   te_outputs=('te',) (also an option of the Gaussian
                   'surrogate_test', which reads the TE only).
                   'surrogate_test': fdr=0.01, n_surrogates=None
                   (min(R, 1000) for R offsets of a source: every offset
                   once when R <= 1000, else 1000 distinct offsets drawn at
                   random; an integer from 3 to 1024 is kept), seed=42,
                   n_strata=10, min_distinct=10, shuffle_method=None
                   ('mirror': the windows of the mirrored series at the
                   offsets ceil(0.1 T) to floor(1.9 T); 'circular': the
                   rotations at the guard max(1, ceil(T / 10)) or more; None:
                   for one series 'mirror' when T >= 250 bin_max for the
                   largest number of bins of a variable after binning
                   (bin_max of the TE result, b_max of the manuscript),
                   else 'circular' (plan['shuffle_method'] holds the choice),
                   'circular' for several series; other shuffles, p-values
                   and more surrogates: NetWeaver),
                   dpi_trim=False and dpi_trim_threshold=0.0 (dpi_trim=True:
                   DPI trimming of the edges with the rule of 'fdr', and
                   pre_trim_grn then holds the edges before it). With
                   density='gaussian' n_surrogates=100 and also
                   shuffle_method='mirror' ('circular'),
                   p_method='scaled_chi2' (or another of
                   gaussian_surrogate.P_METHODS), n_strata=1 ('pooled': above
                   1, the strata of the fraction of nonzero samples) and
                   shift_targets=None (every variable shifted without
                   conditions, the source only with them; True with
                   conditions: the target and its conditions as one block),
                   on the devices of the engine unless devices is given
                   (docs/compute.md; net.plan records what ran).
                   'trace': n_cutoff_draws=100 (the off-diagonal TE entries
                   drawn for the mean and the std of the cutoff),
                   z_threshold=2.0 (the cutoff mean + z_threshold x std).
                   'trace' has no Benjamini-Hochberg step and takes no fdr
                   (NetworkResult.fdr is None).
                   'point': alpha=0.05 (the level of each selection and
                   elimination test), fdr=None (no Benjamini-Hochberg step;
                   a level in (0, 1]: BH over the final joint-test p-values
                   of the targets), n_surrogates=100, seed=42,
                   test='paper' (the test of Julian Lee, 2025;
                   'max_statistic': the winner against the maximum over the
                   remaining candidates, every surrogate counted),
                   shuffle_method='sample' ('segment': whole segments of
                   equal length permuted), random_stream='bijection'
                   (permutations without sorting, the same bits on every GPU
                   model and number of GPUs; 'device': sorted random keys;
                   'shared': one stream over the targets in order, the
                   reference stream of the paper code), conditions=None
                   ((m, n_samples) values held at t + tau and t, binned with
                   the histogram density; 'log_total_counts' as in compute(),
                   alone or in a list), pruning=True, final_test=True,
                   max_steps=None.
                   The TE options of compute() (binning_method, binarization,
                   quantile, kp, num_bins, tau, coarsening, bin_max_fix) apply
                   as there ('point' takes the bins before coarsening and
                   refuses coarsening and bin_max_fix); with
                   density='gaussian' every option of compute() does except
                   accelerator (and profile on 'surrogate_test'), and its
                   outputs is te_outputs. Gaussian POINT takes tau, segments,
                   segment_ids and segment_standardize=True, as in Gaussian
                   compute().

        Returns
        -------
        NetworkResult

        Raises
        ------
        tenex._memory_plan.MemoryRefusal, tenex._memory_plan.MemoryRetryRefusal
                 as for :meth:`compute`.
        """
        from tenex.inference.nd import _resolve_deconvolution
        from tenex.inference.result import NetworkResult
        if method not in self._NETWORK_METHODS:
            raise ValueError(f"method must be one of {list(self._NETWORK_METHODS)}; got {method!r}")
        nd = _resolve_deconvolution(deconvolve)
        density = 'histogram' if density is None else density
        if density not in ('histogram', 'gaussian'):
            raise ValueError(f"density must be 'histogram' or 'gaussian'; got {density!r}")
        requested = set(outputs)
        unknown_outputs = requested - self._NETWORK_OUTPUTS
        if unknown_outputs:
            raise ValueError(f"unknown outputs {sorted(unknown_outputs)}; choose from "
                             f"{sorted(self._NETWORK_OUTPUTS)}")
        if 'statistics' in requested and method in ('fdr', 'trace'):
            # the statistics of the surrogates exist on method='surrogate_test' only
            raise ValueError(f"outputs 'statistics' applies to method='surrogate_test'; method={method!r} returns "
                             f"'edges', 'te' and 'bins'")
        if method == 'fdr' and density == 'gaussian' and 'bins' in requested:
            raise ValueError("density='gaussian' has no bins; choose outputs from 'edges' and 'te'")
        if density == 'gaussian' and method == 'surrogate_test':
            defaults = self._GAUSSIAN_SURROGATE_OPTIONS
            # DPI trimming of the edges of the test, with the rule of 'fdr' (applied below)
            trimming = {key: options.pop(key, value) for key, value in (('dpi_trim', False),
                                                                        ('dpi_trim_threshold', 0.0))}
        else:
            defaults = self._NETWORK_OPTIONS[method]
        settings = {key: options.pop(key, value) for key, value in defaults.items()}
        if 'tau' in options and (isinstance(options['tau'], (bool, np.bool_))
                                 or not isinstance(options['tau'], (int, np.integer))):
            # an integer option of every method is an integer (a float such as 2.0 is not)
            raise TypeError(f"tau must be an integer >= 1; got {options['tau']!r}")
        if 'tau' in options:
            options['tau'] = int(options['tau'])        # a NumPy integer of any width as a Python int
        for name in ('num_bins', 'bin_max_fix'):
            # the integer TE options of compute(), with its error type on every method (also 'point')
            value = options.get(name)
            if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))):
                raise TypeError(f"{name} must be an integer or None")
            if value is not None:
                options[name] = int(value)
        trim_options = trimming if density == 'gaussian' and method == 'surrogate_test' else settings
        if 'dpi_trim' in trim_options:
            # the switch and the threshold of the DPI trimming of 'fdr' and 'surrogate_test'
            if not isinstance(trim_options['dpi_trim'], (bool, np.bool_)):
                raise TypeError(f"dpi_trim must be True or False; got {trim_options['dpi_trim']!r}")
            threshold = trim_options['dpi_trim_threshold']
            if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, float, np.integer,
                                                                                     np.floating)):
                raise TypeError(f"dpi_trim_threshold must be a number; got {threshold!r}")
            try:
                finite = bool(np.isfinite(float(threshold)))
            except OverflowError:                       # an integer beyond the float range
                finite = False
            if not finite:
                raise ValueError(f"dpi_trim_threshold must be a finite number; got {threshold!r}")
        if density == 'gaussian' and method == 'trace':
            raise ValueError("method='trace' requires density='histogram'")
        if density == 'histogram':
            unknown = set(options) - set(self._TE_OPTIONS)
            if unknown:
                raise TypeError(f"unknown options for infer_network(method={method!r}): {sorted(unknown)}")
            if 'kp' in options:
                options['kp'] = check_kp(options['kp'], None if options.get('binarization') is not None
                                         else options.get('binning_method', 'FSBW-L'))
            if 'quantile' in options:
                # the rule of compute() for every method ('point' binarizes without compute()): a real number in
                # [0, 1] whatever the binarization
                from tenex.binarize import _check_quantile
                options['quantile'] = _check_quantile(options['quantile'])
        te_options = options
        if density == 'gaussian':
            # the options of the Gaussian routes that need no GPU, before the devices and the GPUs of the host
            for key in ('accelerator',) + (('profile',) if method == 'surrogate_test' else ()):
                if key in te_options:
                    raise TypeError(f"infer_network runs on CUDA devices; {key!r} is not an option of it")
            if any(_te_output_flags(te_options.get('te_outputs', ('te',)))[1:]) and 'te' not in requested:
                raise ValueError("te_outputs with 'partial_correlation' or 'p_values' needs outputs holding 'te'")
        host = (devices is None and apple_silicon() and
                (self._accelerator in ("cpu", "metal") or (self._accelerator == "auto" and
                 self._devices in (None, "auto") and not torch.cuda.is_available())))
        if host:
            dev = torch.device("cpu")
            if method == "point":
                if self._accelerator == "metal":
                    raise ValueError("Use an Apple device group for binary POINT")
                network = self._point_network(settings, te_options, requested, [], density=density)
            elif method == "surrogate_test" and density == "gaussian":
                network = self._gaussian_surrogate_network(settings, te_options, requested, host=True)
            else:
                from tenex.inference.netweaver import NetWeaver
                if density == "gaussian":
                    te_options["outputs"] = te_options.pop("te_outputs", ("te",))
                result = self.compute(density=density, **te_options)
                if method == "surrogate_test":
                    trimming = {key: settings.pop(key) for key in ("dpi_trim", "dpi_trim_threshold")}
                    if settings["shuffle_method"] is None:
                        settings.pop("shuffle_method")
                network = NetWeaver(result).infer(method, devices="cpu", **settings)
                network.te_result = result if requested & {"te", "bins"} else None
                network.plan.update(device="cpu", devices=["cpu"])
            if method == "surrogate_test":
                if trimming["dpi_trim"]:
                    from tenex.inference.fdr import _trim
                    network.pre_trim_grn = network.grn
                    network.grn = _trim(np.empty((self._n_vars, 0), dtype=np.float32),
                                        np.asarray(self._variable_names), network.grn.pairs,
                                        np.asarray(network.grn.edge_scores), dev, 512,
                                        float(trimming["dpi_trim_threshold"]))
            if nd is not None:
                network.deconvolved_grn = nd.transform_grn(network.grn, device=dev)
                network.plan["edge_deconvolution"] = dict(stage="selected_edges", device="cpu",
                                                           spectral_norm=nd.spectral_norm, solve=nd.solve, scale=nd.scale)
            return network
        if devices is None and self._accelerator in ("mps", "metal"):
            raise ValueError("Metal supports histogram scores only. Use FDR on scores.cpu() for network selection.")
        if devices is None and self._accelerator == 'cpu':
            # The remaining network methods require CUDA.
            raise ValueError("infer_network runs on CUDA devices, and this engine was built with accelerator='cpu'; "
                             "give devices (a GPU index or a list of them) or build the engine with "
                             "accelerator='cuda' (NetWeaver infers on the CPU from engine.compute())")
        if devices is not None:
            # the GPUs of the run with the rules of compute(devices=...), before any work. The network is selected
            # on the first one. The type and value rules come first and read no CUDA state, then the GPUs of the host
            _check_network_devices(devices)
            if not torch.cuda.is_available():
                raise ValueError(f"infer_network runs on CUDA devices: devices={devices!r} names no GPU of this host "
                                 f"(no CUDA device is available)")
            ids = [int(d) for d in self._resolve_accelerator_and_devices('cuda', devices)]
            if method == 'surrogate_test' and density == 'histogram' and len(ids) > 1:
                raise ValueError(f"infer_network(method='surrogate_test', density='histogram') runs on one GPU; "
                                 f"give one device (got devices={ids})")
            index = ids[0]
        else:
            index = self._network_device()
            ids = [index]
        dev = torch.device('cuda', index)
        # the GPUs of the call are held from its first device work, after the checks of the method and its options, to
        # its end (tenex._device_calls): those of devices; without them the GPU of the method ('fdr', 'trace' and the
        # histogram 'surrogate_test' run on it), or every GPU of the engine setting for 'point' and the Gaussian
        # 'surrogate_test', which run on them
        over_engine = method == 'point' or (method == 'surrogate_test' and density == 'gaussian')
        defer_for_call(ids if devices is not None or not over_engine else
                       [int(d) for d in self._resolve_accelerator_and_devices('cuda', self._devices)])

        if method == 'fdr':
            from tenex.inference.fdr import FDRMethod
            from tenex.inference.fdr import check_fdr_options
            check_fdr_options(settings['fdr'], settings['top_k'])      # before the TE is computed
            if density == 'gaussian':
                # the rule reads the TE only: the partial correlation and the p-values are computed only when
                # te_outputs asks for them (with outputs holding 'te')
                from tenex.gaussian_te import OUTPUTS as gaussian_outputs
                flags = _te_output_flags(te_options.pop('te_outputs', ('te',)))
                te_options = dict(te_options, outputs=tuple(name for name, flag in zip(gaussian_outputs, flags)
                                                            if flag))
            result = self.compute(accelerator='cuda', devices=ids, density=density, **te_options)
            # the device-resident TE as it is held: the (n, n) matrix, or the values of the computed pairs of a
            # run with sources, which the FDR method reads in place
            resident = result._resident_te()
            matrix = resident if resident is not None else result.matrix
            plan = {'device': str(dev), 'devices': [f'cuda:{d}' for d in self._devices_that_ran(result, ids)],
                    'te_backend': result.backend, 'te_device_resident': resident is not None}
            if getattr(result, 'condition_sources', None):
                plan['condition_sources'] = dict(result.condition_sources)
            # the device bins of the run are released before the selection when they are not an output (their
            # memory goes to the selection)
            if 'bins' not in requested and result.bins_device is not None:
                result.bins = None
            networks = FDRMethod().infer(
                matrix, self._variable_names, dev, fdr=settings['fdr'], top_k=settings['top_k'], sources=self._sources,
                dpi_trim=bool(settings['dpi_trim']), dpi_trim_threshold=settings['dpi_trim_threshold'])
            if settings['dpi_trim']:
                pre_trim_grn, grn = networks
            else:
                pre_trim_grn, grn = None, networks
            self._last_result = None
            network = NetworkResult(
                'fdr', density, grn, pre_trim_grn=pre_trim_grn,
                te_result=result if requested & {'te', 'bins'} else None,
                fdr=settings['fdr'], plan=plan, timings=result.timings or {})
        elif method == 'surrogate_test' and density == 'gaussian':
            if devices is not None:
                te_options = dict(te_options, devices=ids)
            network = self._gaussian_surrogate_network(settings, te_options, requested)
            if trimming['dpi_trim']:
                # grn holds the trimmed edges and pre_trim_grn the edges of the test, as for density='histogram'
                from tenex.inference.fdr import _trim
                network.pre_trim_grn = network.grn
                network.grn = _trim(np.empty((len(self._variable_names), 0), dtype=np.float32),
                                    np.asarray(self._variable_names), network.pre_trim_grn.pairs,
                                    np.asarray(network.pre_trim_grn.edge_scores), dev, 512,
                                    float(trimming['dpi_trim_threshold']))
        elif method == 'trace':
            network = self._trace_network(dev, settings, te_options, requested, ids)
        elif method == 'point':
            network = self._point_network(settings, te_options, requested, None if devices is None else ids,
                                          density=density)
        else:
            network = self._surrogate_network(dev, index, settings, te_options, requested)

        if nd is not None:
            # directed network deconvolution of the selected edges: new weights in deconvolved_grn, grn keeps its own
            network.deconvolved_grn = nd.transform_grn(network.grn, device=dev)
            network.plan['edge_deconvolution'] = {
                'stage': 'selected_edges', 'device': str(dev), 'spectral_norm': nd.spectral_norm, 'solve': nd.solve,
                'scale': nd.scale,
            }
        return network

    def _point_network(self, settings, te_options, requested, devices=None, *, density='histogram'):
        """infer_network(method='point'): with density='histogram' the bins of the engine on the device, then the
        native POINT engine; with density='gaussian' the linear conditional scores of Gaussian POINT on the
        continuous values (tenex.inference.point_gaussian). ``devices``: the GPUs given to infer_network, or None
        for every GPU of the engine setting."""
        from tenex.inference.point import check_point_conditions
        from tenex.inference.point import check_point_options
        from tenex.inference.point import point_grn
        from tenex.inference.point import run_point
        from tenex.inference.result import NetworkResult
        if density == 'histogram' and requested - {'edges', 'bins'}:
            raise ValueError("method='point' returns the edges (and 'bins'); the TE matrix is not computed")
        if density == 'gaussian' and requested - {'edges'}:
            raise ValueError("method='point' with density='gaussian' returns the edges only; the TE matrix and bins "
                             "are not computed")
        # the options of POINT as given (no conversion that would cut a fraction off), checked on the host before
        # the bins are made
        checked = check_point_options(
            tau=te_options.get('tau', 1), alpha=settings['alpha'], n_surrogates=settings['n_surrogates'],
            seed=settings['seed'], test=settings['test'], shuffle_method=settings['shuffle_method'],
            random_stream=settings['random_stream'], fdr=settings['fdr'], final_test=settings['final_test'],
            max_steps=settings['max_steps'], pruning=settings['pruning'])
        if devices is not None:
            ids = list(devices)
        else:
            ids = [int(d) for d in self._resolve_accelerator_and_devices('cuda', self._devices)]
        if not ids and not apple_silicon():
            raise RuntimeError("infer_network(method='point') needs a CUDA device")
        names = self._variable_names
        scan_plan = {}
        fdr = settings['fdr']
        if density == 'gaussian':
            from tenex.inference.point_gaussian import run_gaussian_point
            unknown = set(te_options) - {'tau', 'segments', 'segment_ids', 'segment_standardize'}
            if unknown:
                raise TypeError(f"unknown options for Gaussian POINT: {sorted(unknown)}")
            if self._sparse_rows is not None and self._dense is None:
                raise ValueError("Gaussian POINT reads dense expression; give the engine dense data for "
                                 "infer_network(method='point', density='gaussian')")
            inputs = self._resolve_gaussian_inputs(settings['conditions'], te_options.get('segments'),
                                                   te_options.get('segment_ids'))
            condition_sources = inputs['condition_sources']
            point_options = {key: value for key, value in settings.items() if key != 'conditions'}
            details = run_gaussian_point(inputs, devices=ids, tau=checked['tau'],
                                     segment_standardize=te_options.get('segment_standardize', True), **point_options)
        else:
            tau = checked['tau']
            n_samples = self._sample_shape()[0]
            conditions, condition_sources = settings['conditions'], None
            if conditions is not None and _conditions.is_request(conditions):
                # 'log_total_counts' among the conditions: its values from the total counts of the engine, then
                # binned
                conditions, _, condition_sources = _condition_rows(conditions, n_samples,
                                                                   total_counts=self._sample_total_counts)
            conditions = check_point_conditions(conditions, n_samples)
            method_key = te_options.get('binning_method', 'FSBW-L')
            method_key = method_key.strip().lower().replace('_', '-') if isinstance(method_key, str) else None
            if (settings['shuffle_method'] == 'segment' and te_options.get('binarization') is None
                    and method_key in ('fsbw-b', 'fsbw-t')):
                # the three components of a time point are not series that a segment permutation may exchange
                raise ValueError(f"shuffle_method='segment' permutes whole series, and binning_method="
                                 f"{te_options['binning_method']!r} gives three components for each sample. Choose "
                                 f"shuffle_method='sample' or a binning method with one component")
            bins, conditions, segments = self._point_bins(ids[0] if ids else None, te_options, conditions)
            pos = {name: i for i, name in enumerate(names)}
            sources = None if self._sources is None else [pos[s] for s in self._sources]
            if bins.is_cuda:
                # the work of an engine (and the gathered past and future samples of segments, 2 bytes for each
                # variable and lag pair) beside the bins on the device; when it does not fit, the device copy of the
                # bins is released and run_point takes them from host memory (to the device, or read in pinned host
                # memory)
                from tenex._memory_plan import device_reserved_bytes
                from tenex._memory_plan import device_room
                from tenex.inference.point import engine_sizes
                from tenex.inference.point import native_module
                starts = [0] if segments is None else segments
                ends = starts[1:] + [int(bins.shape[1])]
                pairs = sum(max(0, e - s - int(tau)) for s, e in zip(starts, ends))
                values = int(bins.max()) + 1 if conditions is None else max(int(bins.max()), int(conditions.max())) + 1
                # (the gathered past and future samples of segments and the work of the engine, in the segments of
                # the PyTorch allocator)
                rows = () if starts == [0] else (int(bins.shape[0]) * pairs, int(bins.shape[0]) * pairs)
                need = device_reserved_bytes(bins.device, *rows,
                                             *engine_sizes(native_module(), pairs, values, int(bins.device.index)))
                if need > device_room(bins.device):
                    bins = bins.cpu()
            details = run_point(bins, tau=tau, segments=segments, sources=sources, devices=ids,
                                alpha=checked['alpha'], n_surrogates=checked['n_surrogates'],
                                seed=checked['seed'], test=settings['test'], shuffle_method=settings['shuffle_method'],
                                random_stream=settings['random_stream'], fdr=fdr, pruning=checked['pruning'],
                                final_test=checked['final_test'], max_steps=settings['max_steps'],
                                conditions=conditions,
                                _scan_plan=scan_plan if not ids and (self._apple_group or self._accelerator == "auto") else None,
                                _group=self._apple_group)
        # edge weight: the conditional mutual information (bits) of the source at its selection step
        return NetworkResult('point', density, point_grn(details, names), n_surrogates=checked['n_surrogates'],
                             fdr=checked['fdr'],
                             plan={'devices': [f'cuda:{d}' for d in ids] or ["cpu"], 'test': settings['test'], **scan_plan,
                                   'random_stream': settings['random_stream'],
                                   'shuffle_method': settings['shuffle_method'],
                                   **({} if condition_sources is None else {'condition_sources': condition_sources})},
                             point=details)

    def _point_bins(self, index, te_options, conditions):
        """(bins, bins of the conditions, segment starts) for POINT: the discretization of compute() with the same
        options, without the coarsening of the TE kernels (POINT takes up to 256 bins of a variable), as one uint8
        tensor on the device (in pinned host memory when the device cannot hold it). The rows hold the K components
        of the bins one after the other (component-major), and the segment starts of run_point keep every lag pair
        within one component of one series (_point_segments). The bins of a gene do not depend on the other genes,
        so the genes are binned in blocks of as many genes as the device holds beside the bins (all of them when
        they fit), from the rows of the engine (sparse rows are made dense one block at a time)."""
        from tenex.inference.point import as_rows
        rows = self._get_aligned_rows()
        dev = torch.device('cpu') if index is None else torch.device('cuda', index)
        binarization = te_options.get('binarization')
        if 'coarsening' in te_options or 'bin_max_fix' in te_options:
            raise ValueError("coarsening and bin_max_fix are options of the TE kernels; POINT uses the bins "
                             "before coarsening")

        def binned(a):
            if binarization is not None:
                b, _, _, _ = _binarize_fn(a, binarization, device=dev, backend='numpy',
                                          quantile=te_options.get('quantile', 0.5))
                return b
            method = te_options.get('binning_method', 'FSBW-L')
            backend = 'cuda' if index is not None and method.strip().lower() in {'fsbw-l', 'default'} else 'numpy'
            b, _, _, _ = discretize(a, method=method, kp=float(te_options.get('kp', 0.5)), device=dev,
                                    binning_backend=backend, num_bins=te_options.get('num_bins'), bin_limit=None)
            return b

        def dense(a, i, j):                    # rows i .. j - 1 of the data as a dense float32 block
            block = a[i:j]
            return block.toarray() if hasattr(block, 'toarray') else block

        n_vars, n_samples = rows.shape
        if binarization is not None or index is None:
            # the binarization methods take the whole data (their thresholds may read every gene)
            raw = binned(self._get_aligned_data())
            width, components = int(raw.shape[1]), int(raw.shape[2])
            bins = as_rows(raw)
            del raw
        else:
            # genes of a block: the binning (16 bytes for each value of its time axis and components, as discretize
            # plans it) and the narrowing to one byte (2 bytes), all of them when they fit; else blocks written into
            # the (n, K W) uint8 bins
            from tenex._memory_plan import device_room
            from tenex._memory_plan import fits
            from tenex._memory_plan import tensor_items
            method_key = str(te_options.get('binning_method', 'FSBW-L')).strip().lower().replace('_', '-')
            values = n_samples * (2 if method_key == 'fsbw-i' else 1) * (3 if method_key in ('fsbw-b', 'fsbw-t') else 1)
            # (a tensor each: the 16 bytes of the binning as four arrays of 4 bytes, and the two bytes of the
            # narrowing as two arrays of 1 byte)
            per_gene = (4 * values,) * 4 + (values,) * 2
            block = tensor_items(n_vars, per_gene, device_room(dev), device=dev)
            raw = binned(dense(rows, 0, min(block, n_vars)))
            width, components = int(raw.shape[1]), int(raw.shape[2])
            if block >= n_vars:
                bins = as_rows(raw)
                del raw
            else:
                # the bins on the device when they fit there, else in pinned host memory (read there by POINT)
                if fits(device_room(dev), n_vars * width * components, device=dev):
                    bins = torch.empty((n_vars, components * width), dtype=torch.uint8, device=dev)
                else:
                    bins = torch.empty((n_vars, components * width), dtype=torch.uint8, pin_memory=True)
                start = int(raw.shape[0])
                bins[:start].copy_(as_rows(raw))
                del raw
                while start < n_vars:
                    block = tensor_items(n_vars - start, per_gene, device_room(dev), device=dev)
                    stop = min(n_vars, start + block)
                    bins[start:stop].copy_(as_rows(binned(dense(rows, start, stop))))
                    start = stop
        segments = _point_segments(self._segment_starts(), n_samples, width, components)
        cond = None
        if conditions is not None:
            c = np.ascontiguousarray(np.atleast_2d(np.asarray(conditions, dtype=np.float32)))
            if c.shape[1] != n_samples:
                raise ValueError(f"conditions must have {n_samples} samples; got {c.shape[1]}")
            cond = as_rows(binned(c)).cpu().numpy()
        return bins, cond, segments

    def _trace_network(self, dev, settings, te_options, requested, ids):
        """infer_network(method='trace'): the native TE result on the GPUs ``ids``, then TRACE on its device copies on
        the first of them."""
        from tenex.inference.trace import TRACEMethod
        from tenex.inference.trace import check_cutoff_draws
        from tenex.inference.trace import check_trace_inputs
        from tenex.inference.trace import check_trace_sources
        from tenex.inference.trace import check_z_threshold
        from tenex.inference.result import NetworkResult
        # the checks of TRACE that need no TE matrix, before the bins and the matrix are computed
        n_variables = len(self._variable_names)
        check_trace_sources(self._variable_names, self._sources)
        check_trace_inputs((n_variables, n_variables), (n_variables, self._sample_shape()[0]),
                           te_options.get('tau', 1))
        n_cutoff_draws = check_cutoff_draws(settings['n_cutoff_draws'])
        z_threshold = check_z_threshold(settings['z_threshold'])
        # one-byte native bins stay uint8 for TRACE (no int16 copy of bins with more than 127 values)
        token = _ONE_BYTE_BINS.set(True)
        try:
            result = self.compute(accelerator='cuda', devices=ids, density='histogram', **te_options)
        finally:
            _ONE_BYTE_BINS.reset(token)
        resident = result.matrix_device is not None and result.bins_device is not None
        # each output is read where it is: on the device, or in host memory
        matrix = result.matrix_device if result.matrix_device is not None else result.matrix
        bins = result.bins_device if result.bins_device is not None else result.bins
        if result.segments is not None and isinstance(bins, torch.Tensor):
            # several series: the gathered bins of the lag pairs (twice the pairs of every variable) are made from
            # the host copy when the device cannot hold them beside the bins
            from tenex._memory_plan import device_room
            from tenex._memory_plan import fits
            past = _lag_pair_columns(result.segments, int(result.n_samples), int(bins.shape[1]), int(result.tau))
            gathered = int(bins.shape[0]) * len(past) * int(bins.shape[2] if bins.dim() == 3 else 1) * \
                bins.element_size()
            # (held at one time by _trace_bins: the index of the columns, the past bins, the index of t + tau, the
            # future bins and the joined output of both, each a tensor in the segments of the PyTorch allocator)
            if not fits(device_room(bins.device), 8 * len(past), gathered, 8 * len(past), gathered, 2 * gathered,
                        device=bins.device):
                bins = result.bins
        # several series: the bins of the lag pairs within the series and their lag
        bins, lag = _trace_bins(bins, result.segments, result.tau, result.n_samples)
        grn, details = TRACEMethod().infer(
            matrix, self._variable_names, dev, bin_data=bins, tau=lag,
            n_cutoff_draws=n_cutoff_draws, z_threshold=z_threshold)
        del matrix, bins
        self._last_result = None
        if requested & {'te', 'bins'}:
            self._widen_trace_bins(result)
        return NetworkResult(
            'trace', 'histogram', grn, trace=details,
            te_result=result if requested & {'te', 'bins'} else None,
            n_surrogates=None, fdr=None,
            plan={'device': str(dev), 'devices': [f'cuda:{d}' for d in self._devices_that_ran(result, ids)],
                  'te_backend': result.backend, 'te_device_resident': resident},
            timings=result.timings or {})

    @staticmethod
    def _widen_trace_bins(result):
        """The bins of a TE result of infer_network(method='trace') in the type of the 'torch' backend (int16 for
        uint8 bins of more than 127 values): on the device when the copy fits there, else in host memory."""
        bins = result.bins_device
        if bins is None or bins.dtype != torch.uint8 or not 127 < int(result.bin_max) <= 32767:
            return
        from tenex._memory_plan import device_room
        from tenex._memory_plan import fits
        if fits(device_room(bins.device), 2 * bins.numel(), device=bins.device):
            result.bins = bins.to(torch.int16)
        else:
            host = result.bins
            result.bins = host.astype(np.int16)

    def _devices_that_ran(self, result, ids) -> list:
        """The GPUs of ``ids`` that computed the TE of ``result`` (the last compute() of the engine): compute() takes
        the first of them in the GPU count it chooses. With density='gaussian' that count comes from its calibration
        (the larger of the dense and the sparse route), with density='histogram' it is every GPU on the native
        backend."""
        if result.density == 'gaussian':
            choice = result.path_choice or {}
            count = max(int(choice.get('gpus') or 1), int((choice.get('sparse') or {}).get('n_gpus') or 0))
            return list(ids[:count])
        info = self._last_run_info or {}
        used = info.get('device_ids_used', info.get('devices'))
        return [int(d) for d in used] if used else list(ids)

    def _network_device(self) -> int:
        """The CUDA device index of infer_network without devices: the first GPU of the engine setting."""
        if not torch.cuda.is_available():
            raise ValueError("infer_network runs on CUDA devices: devices=None names no GPU of this host (no CUDA "
                             "device is available)")
        ids = self._resolve_accelerator_and_devices('cuda', self._devices)
        if not ids:
            raise RuntimeError("infer_network needs a CUDA device")
        return int(ids[0])

    def _gaussian_surrogate_network(self, settings, te_options, requested, host=False):
        """infer_network(method='surrogate_test', density='gaussian'): the observed TE of compute(), then the
        surrogate TE, the statistics and the edges of tenex.inference.gaussian_surrogate on the same devices."""
        from tenex.inference import gaussian_surrogate
        from tenex.inference import make_grn
        from tenex.inference.result import NetworkResult
        if 'bins' in requested:
            raise ValueError("density='gaussian' has no bins; choose outputs from 'edges', 'te' and 'statistics'")
        if settings['shuffle_method'] not in gaussian_surrogate.SHUFFLE_METHODS:
            raise ValueError(f"density='gaussian' takes shuffle_method in {tuple(gaussian_surrogate.SHUFFLE_METHODS)}"
                             f"; got {settings['shuffle_method']!r}")
        if settings['p_method'] not in gaussian_surrogate.P_METHODS:
            raise ValueError(f"p_method must be one of {gaussian_surrogate.P_METHODS}; got {settings['p_method']!r}")
        gaussian_surrogate.check_settings(settings)
        if isinstance(settings['n_strata'], bool) or not isinstance(settings['n_strata'], (int, np.integer)) or \
                settings['n_strata'] < 1:
            raise ValueError(f"n_strata must be a positive integer; got {settings['n_strata']!r}")
        if not 3 <= int(settings['n_surrogates']) <= 1024:
            raise ValueError(f"n_surrogates must be in [3, 1024]; got {settings['n_surrogates']}")
        if settings['shift_targets'] not in (None, True, False):
            raise ValueError(f"shift_targets must be None, True or False; got {settings['shift_targets']!r}")
        te_options = dict(te_options)
        for key in ('accelerator', 'profile'):
            if key in te_options:
                raise TypeError(f"infer_network runs on CUDA devices; {key!r} is not an option of it")
        # the test reads the TE only: the partial correlation and the p-values of the observed TE are computed only
        # when te_outputs asks for them (with outputs holding 'te')
        from tenex.gaussian_te import OUTPUTS as gaussian_outputs
        flags = _te_output_flags(te_options.pop('te_outputs', ('te',)))
        if any(flags[1:]) and 'te' not in requested:
            raise ValueError("te_outputs with 'partial_correlation' or 'p_values' needs outputs holding 'te'")
        te_outputs = tuple(name for name, flag in zip(gaussian_outputs, flags) if flag)
        devices = te_options.pop('devices', None)
        ids = [] if host else [int(d) for d in self._resolve_accelerator_and_devices('cuda', self._devices if devices is None
                                                                      else devices)]
        if not host and not ids:
            raise RuntimeError("infer_network needs a CUDA device")
        # the host arrays of the test before any work: the statistics of every (source, target) pair, the observed
        # rows and, with outputs holding 'statistics', the four (n, n) float32 statistics
        n_src = self._n_vars if self._sources is None else len(self._sources)
        gaussian_surrogate.check_host(n_src, self._n_vars, settings['p_method'],
                                      extra=4 * n_src * self._n_vars + (16 * self._n_vars ** 2 if 'statistics' in
                                                                        requested else 0),
                                      what="infer_network(method='surrogate_test', density='gaussian')")
        outputs = te_outputs
        from tenex import gaussian_te
        # the observed TE leaves its sparse route for the surrogates (path_choice['sparse']['mask'] and, through the
        # handoff, its CSR), so the surrogates of a source take the route of its observed TE (sparse=)
        if host:
            result = self.compute(density="gaussian", outputs=outputs, **te_options)
        else:
            with gaussian_te.sparse_handoff() as handoff:
                result = self.compute(accelerator='cuda', devices=ids, density='gaussian', outputs=outputs, **te_options)
            path = (result.path_choice or {}).get('path')
            if path is None:
                raise RuntimeError("the observed Gaussian TE did not run on a GPU path")
            observed_ids = self._devices_that_ran(result, ids)
        # the inputs as compute() resolved them (the same method with the same arguments; nothing is kept)
        resolved = self._resolve_gaussian_inputs(te_options.get('conditions'), te_options.get('segments'),
                                                 te_options.get('segment_ids'))
        signature = inspect.signature(type(self).compute).parameters
        lag = {key: te_options.get(key, signature[key].default)
               for key in ('tau', 'history', 'history_step', 'source_lags', 'segment_standardize')}
        inputs = dict(data=resolved['data'], sample_major=resolved['sample_major'], src_idx=resolved['src_idx'],
                      segments=resolved['segments'], conditions=resolved['conditions'], **lag)
        src = np.asarray(inputs['src_idx'], dtype=np.int64)
        observed = gaussian_te.te_source_rows(result, src)
        sparse_choice = (result.path_choice or {}).get('sparse') or {}
        host_observed = result.matrix if host and 'statistics' in requested else None
        if 'te' not in requested:
            result = None            # not an output and read no further: its device (or host) arrays are freed now
        self._last_result = None
        if host:
            from tenex.inference import gaussian_host
            out = gaussian_host.run(inputs, settings, observed, self._apple_group, self._accelerator == "metal")
        else:
            out = gaussian_surrogate.run(inputs, settings, path, ids, observed,
                                     sparse=dict(handoff, mask=sparse_choice.get('mask')))
        n = len(self._variable_names)
        rows, cols = np.nonzero(out['significant'])
        src_var, tgt = src[rows], cols.astype(np.int64)
        order = np.lexsort((tgt, src_var))
        pairs = np.stack((src_var[order], tgt[order]), axis=1)
        grn = make_grn(np.asarray(self._variable_names), pairs, out['effective'][rows, cols][order])
        stats = {}
        if 'statistics' in requested:
            for name, fill in (('mean', 0.0), ('std', 0.0), ('effective', 0.0), ('p', 1.0)):
                full = np.full((n, n), fill, dtype=np.float32)
                full[src] = out.pop(name)                       # the rows are not kept beside the (n, n) array
                stats[name] = full
        return NetworkResult(
            'surrogate_test', 'gaussian', grn, te_result=result if 'te' in requested else None,
            mean_surrogate_te=stats.get('mean'), std_surrogate_te=stats.get('std'),
            effective_te=stats.get('effective'), p_values=stats.get('p'),
            n_surrogates=int(settings['n_surrogates']), fdr=settings['fdr'],
            # the GPUs that computed: those of the observed TE and of the surrogates (the first ones of ids for each)
            observed_te=host_observed,
            shuffle_method=settings["shuffle_method"], p_method=settings["p_method"],
            plan=out["plan"] if host else dict(out['plan'], devices=[f'cuda:{d}' for d in ids[:max(len(observed_ids),
                                                                          len(out['plan']['devices']))]]),
            timings=out['timings'], n_surrogates_used=int(settings['n_surrogates']))

    def _surrogate_network(self, dev, index, settings, te_options, requested):
        """infer_network(method='surrogate_test') in the native backend."""
        from tenex.native import _run_native_pipeline
        from tenex.inference.result import NetworkResult
        from tenex.inference import make_grn
        from tenex.inference.surrogate_testing import check_surrogate_test_options
        # the option rules of NetWeaver.infer('surrogate_test'), then the range of the native test (dpi_trim and
        # dpi_trim_threshold are the trimming options of 'fdr')
        from tenex.inference.surrogate_testing import _resolve_surrogates
        from tenex.inference.surrogate_testing import _surrogates_used
        check_surrogate_test_options({key: value for key, value in settings.items()
                                      if key not in ('dpi_trim', 'dpi_trim_threshold')},
                                     n_variables=len(self._variable_names))
        asked = settings['n_surrogates']
        if asked is not None and not 3 <= int(asked) <= 1024:
            raise ValueError(f"n_surrogates must be in [3, 1024]; got {asked}")
        native_options = {key: te_options[key] for key in
                          ('binning_method', 'binarization', 'quantile', 'kp', 'num_bins', 'tau', 'coarsening',
                           'bin_max_fix') if key in te_options}
        arr = self._get_aligned_rows()
        # the default (None) resolved from the series length: every offset once when R <= 1000. Several series
        # rotate every source within each series, with 1000 surrogates by default. The length of a series is that
        # of its bins (FSBW-I: 2 n - 1 columns for n samples), along which the pipeline shifts the sources, as
        # NetWeaver.infer('surrogate_test') reads it from the bins of the result.
        from tenex.native import _bin_columns
        n_time = int(arr.shape[1])
        n_columns = _bin_columns(n_time, te_options.get('binning_method', 'FSBW-L'),
                                 -1 if te_options.get('binarization') is None else 0)
        segments = self._segment_starts()
        from tenex.inference.surrogate_testing import _shuffle_of
        # The default of one series (shuffle_method=None) is chosen by the native pipeline after binning, from the
        # series length and the bins (surrogate_testing.default_shuffle); 'mirror' (the larger set of offsets) stands
        # for it until then: the pipeline caps the surrogates at the offsets of the shift that it takes.
        auto = settings.get('shuffle_method') is None and segments is None
        shuffle = _shuffle_of(settings, segments)
        if shuffle not in ('mirror', 'circular'):
            raise ValueError(f"infer_network(method='surrogate_test') shifts the sources with shuffle_method 'mirror' "
                             f"or 'circular' (got {shuffle!r}); other shuffles run through NetWeaver")
        if shuffle == 'mirror' and segments is not None:
            raise ValueError("shuffle_method='mirror' of several series runs through NetWeaver; infer_network "
                             "rotates the sources of several series (shuffle_method='circular')")
        n_surrogates = _resolve_surrogates(settings['n_surrogates'], n_columns, shuffle, segments)
        # The native backend returns the statistics and the bins together with the TE matrix.
        keep_te = bool(requested & {'te', 'statistics', 'bins'})
        hold_pending()          # the plan of the test is the first device work of the call: it takes the deferred GPUs
        _release_cached_device_memory(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        n_vars = len(self._variable_names)
        n_tested = (n_vars if self._sources is None else len(self._sources)) * (n_vars - 1)
        # The pooled null keeps every surrogate TE value of every tested pair on the device.
        store_bytes = n_tested * _surrogates_used(n_surrogates, n_columns, shuffle, segments) * 4
        plan = {'device': str(dev), 'te_backend': 'native', 'shuffle_method': shuffle,
                'device_free_bytes': int(free_bytes),
                'device_total_bytes': int(total_bytes), 'tested_pairs': int(n_tested),
                'surrogate_store_bytes': int(store_bytes), 'outputs_on_device': sorted(requested - {'edges'})}
        # A store larger than the free device memory is streamed through the host in tiles, or not kept
        # at all (the surrogates of each tile recomputed); the native pipeline chooses from the sizes.
        # A series with fewer than 3 rotations (T <= 3) has R < 3 surrogates by default: the native test takes 3,
        # uses the R rotations (the exact rotation test) and gives every pair p = 1, as the established path does.
        # The bins come back with the TE result, for the kernel that it records (dropped below unless requested).
        native = _run_native_pipeline(
            arr, self._variable_names, self._sources, device=index,
            fdr=settings['fdr'], dpi=False, n_surrogates=max(3, n_surrogates),
            seed=int(settings['seed']), n_strata=int(settings['n_strata']),
            min_distinct=int(settings['min_distinct']), return_te=keep_te,
            return_bins=bool(requested & {'te', 'bins'}), infer_network=True, device_outputs=True,
            segments=segments, mirror=None if auto else shuffle == 'mirror', **native_options)
        if auto:
            shuffle = 'mirror' if native.timings.get('pooled_mirror', 1.0) == 1.0 else 'circular'
            plan['shuffle_method'] = shuffle
            plan['surrogate_store_bytes'] = int(n_tested * _surrogates_used(n_surrogates, n_columns, shuffle,
                                                                            segments) * 4)
        # The edges in the row-major order of NetWeaver's surrogate_test.
        src = np.asarray(native.edge_sources, dtype=np.int64)
        tgt = np.asarray(native.edge_targets, dtype=np.int64)
        order = np.lexsort((tgt, src))
        pairs = np.stack((src[order], tgt[order]), axis=1)
        grn = make_grn(np.asarray(self._variable_names), pairs, np.asarray(native.edge_scores)[order])
        pre_trim_grn = None
        if settings['dpi_trim']:
            # DPI trimming of the edges with the rule and the evaluation of 'fdr' (tenex.inference.fdr): grn holds
            # the trimmed edges and pre_trim_grn the edges of the test (only the number of rows of the placeholder
            # matrix is read)
            from tenex.inference.fdr import _trim
            pre_trim_grn = grn
            grn = _trim(np.empty((n_vars, 0), dtype=np.float32), np.asarray(self._variable_names), pre_trim_grn.pairs,
                        np.asarray(pre_trim_grn.edge_scores), dev, 512, float(settings['dpi_trim_threshold']))
        te = None
        if requested & {'te', 'bins'}:
            bins = native.bin_arrs
            if (isinstance(bins, torch.Tensor) and bins.element_size() == 1 and 127 < int(native.bin_max) <= 32767
                    and bins.is_cuda):
                # Bins of 128 to 255 values become int16 (_device_bins): when the int16 copy does not fit beside
                # the uint8 bins on the device, the uint8 bins go to the host first and come back as int16 in blocks
                # of rows (the same values; the device holds the int16 bins only).
                from tenex import _memory_plan
                if not _memory_plan.fits(_memory_plan.device_room(bins.device), 2 * bins.numel(), device=bins.device):
                    host = bins.cpu()
                    # (the result of the native call is frozen; its device bins are dropped here)
                    object.__setattr__(native, 'bin_arrs', None)
                    place = bins.device
                    del bins
                    release_cache(place)
                    bins = torch.empty(tuple(host.shape), dtype=torch.int16, device=place)
                    row = max(1, host[0].numel())
                    step = _memory_plan.items(host.shape[0], 2 * row, _memory_plan.host_room())
                    for a in range(0, host.shape[0], step):
                        bins[a:a + step].copy_(host[a:a + step].to(torch.int16))
                    del host
            if isinstance(bins, torch.Tensor):
                bins = _device_bins(bins, int(native.bin_max))
            n_per_var = None if native.n_per_var is None else native.n_per_var.cpu().numpy()
            # The kernel that compute() records for the same run (the rule of _compute_native), so that the
            # established requests of NetWeaver on this result use the kernel of its TE values.
            b_select = int(native.bin_max_alg)
            smem_optin = query_smem_optin([index])
            # the TE geometry: for several series the 2 L columns of the L lag pairs with lag L
            te_time, te_tau = int(bins.shape[1]), int(te_options.get('tau', 1))
            if segments is not None:
                te_tau = len(_lag_pair_columns(segments, n_time, te_time, te_tau))
                te_time = 2 * te_tau
            smem_bytes = compute_smem_bytes(b_select, te_time, int(bins.shape[2]), te_tau)
            kernel_obj = self._select_kernel(None, b_select, True, smem_optin, smem_bytes, n_per_var,
                                             self._sources is not None, n_components=int(bins.shape[2]))
            if kernel_obj.is_matrix_kernel:
                from tenex.kernels import component_exclusions
                from tenex.kernels import select_kernel
                kernel_obj = select_kernel(b_select, True, smem_optin, smem_bytes, n_per_var,
                                         self._sources is not None,
                                         exclude=component_exclusions(int(bins.shape[2]), {kernel_obj.name}))
            te = TransferEntropyResult(
                matrix=native.matrix,
                variable_names=self._variable_names, bins=bins if 'bins' in requested else None,
                n_bins=n_per_var,
                bin_max=int(native.bin_max), bin_max_alg=int(native.bin_max_alg),
                bin_max_dev=int(native.bin_max_dev), bin_max_fix=te_options.get('bin_max_fix'),
                coarsening=bool(te_options.get('coarsening', True)),
                tau=int(te_options.get('tau', 1)), kernel=kernel_obj.name, sources=self._sources,
                backend='native', density='histogram', accelerator='cuda', segments=segments,
                n_samples=0 if segments is None else n_time)
            del bins
        stats = 'statistics' in requested
        return NetworkResult(
            'surrogate_test', 'histogram', grn, pre_trim_grn=pre_trim_grn, te_result=te,
            mean_surrogate_te=native.mean_surrogate_te if stats else None,
            std_surrogate_te=native.std_surrogate_te if stats else None,
            effective_te=native.effective_te if stats else None,
            p_values=native.p_values if stats else None,
            n_surrogates=None if settings['n_surrogates'] is None else int(settings['n_surrogates']),
            fdr=settings['fdr'], plan=plan, timings=dict(native.timings), shuffle_method=shuffle,
            n_surrogates_used=_surrogates_used(n_surrogates, n_columns, shuffle, segments))

    @classmethod
    def _torch_only_settings(
        cls, device_ids, binning_method, binarization, binarization_backend, kernel, binning_backend,
    ) -> list[str]:
        """Return the requested settings that only the 'torch' backend supports."""
        reasons = []
        if not device_ids:
            # The native CPU pipeline bins with FSBW-L (the default) on the host.
            if binarization is not None:
                reasons.append(f"binarization={binarization!r} on the CPU")
            elif binning_method.strip().lower().replace("_", "-") not in cls._NATIVE_CPU_BINNING:
                reasons.append(f"binning_method={binning_method!r} on the CPU")
        if kernel is not None:
            reasons.append(f"kernel={kernel!r}")
        if binning_backend not in ("auto", "cuda"):
            reasons.append(f"binning_backend={binning_backend!r}")
        if binarization_backend is not None:
            reasons.append(f"binarization_backend={binarization_backend!r}")
        if binarization is None:
            key = binning_method.strip().lower().replace("_", "-")
            if key not in cls._NATIVE_BINNING:
                reasons.append(f"binning_method={binning_method!r}")
        else:
            key = binarization.strip().lower().replace("_", "-")
            if key not in cls._NATIVE_BINARIZATION:
                reasons.append(f"binarization={binarization!r}")
        # Automatic coarsening on GPUs of different shared memory needs no reason: the native backend
        # (_run_native_te_multi) merges the bins on every GPU to the limit of the smallest one, as 'torch' does.
        return reasons

    def _compute_native_host(self, arr, *, kp, tau, coarsening, bin_max_fix, profile, t0,
                             segments=None, metal=False, binarization=None, quantile=0.5) -> TransferEntropyResult:
        """One compiled call from input rows to the final CPU or MPS matrix."""
        if metal:
            from tenex.kernels._loader import load_compiled
            module = load_compiled("te_cpu")
            if not hasattr(module, "te_matrix_metal"):
                raise RuntimeError("Native Metal requires an Apple silicon wheel built with "
                                   "TENEX_CPU_ONLY=1 TENEX_METAL=1. Select backend='torch' for staged Metal.")
        else:
            from tenex.kernels.cpu_kernel import _load_module
            from tenex._cpu_math import cpu_math
            module = _load_module()
            if not hasattr(module, 'te_matrix'):
                raise RuntimeError("the installed CPU extension tenex._ext.te_cpu has no te_matrix. "
                                   "Rebuild the wheel from the current source tree.")
        n_vars, T = arr.shape
        if (T - tau) >= 2**31:
            raise ValueError(
                f"sample count l_eff*K={T - tau} exceeds the int32 histogram "
                f"limit (2^31); counts would overflow"
            )
        # bin_max_fix without coarsening limits the bins during binning; with coarsening it merges them.
        bin_limit = bin_max_fix if bin_max_fix is not None and coarsening is False else 0
        merge_to = bin_max_fix if bin_max_fix is not None and coarsening is not False else 0
        sources = None
        if self._sources is not None:
            # the source rows of _build_pairs, in its order
            _, inds_source, _ = np.intersect1d(self._variable_names, self._sources, return_indices=True)
            if len(inds_source) == 0:
                raise ValueError(
                    "No source names found in variable_names. "
                    "Check that sources and variable_names share common entries."
                )
            sources = torch.from_numpy(inds_source.astype(np.int64))
        series = None if segments is None else torch.from_numpy(np.asarray(segments, dtype=np.int64))
        args = (torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), float(kp), int(tau),
                int(bin_limit), int(merge_to), sources)
        if metal:
            result = module.te_matrix_metal(*args, series, (binarization or "").lower(), float(quantile))
        else:
            kwargs = {} if series is None else {"segments": series}
            result = module.te_matrix(*args, libm_log2=cpu_math() != 'fixed', **kwargs)
        matrix, bins, n_per_var, bin_max_alg, bin_max, binning_seconds, te_seconds = result
        self._result_matrix = matrix if metal else matrix.numpy()
        self._last_pairs = None
        self._last_bin_arrs = bins.numpy()
        self._last_n_per_var = n_per_var.numpy()
        self._last_run_info = {
            'backend': 'native',
            'kernel': 'MTL-HTE-MPS' if metal else 'CPU-Kernel',
            'binning_backend': 'native',
            'bin_max_alg': int(bin_max_alg),
            'bin_max_fix': bin_max_fix,
            'bin_max_dev': None,
            'coarsening': coarsening,
            'bin_max': int(bin_max),
            'tau': tau,
            'devices': [],
            'timings': ({'binning': binning_seconds, 'te': te_seconds} if profile else None),
            **_series_info(segments, T),
        }
        vprint(f"[TENEX] native ({'Metal' if metal else 'CPU'}): bin_max_alg={bin_max_alg}, bin_max={bin_max}, {time.perf_counter() - t0:.2f} s")
        return self._wrap_result()

    def _compute_native(
        self, arr, device_ids, *, binning_method, binarization,
        quantile, kp, num_bins, tau, coarsening, bin_max_fix,
        profile, t0, segments=None,
    ) -> TransferEntropyResult:
        """Run the TE matrix in one native C++/CUDA call and wrap the result.

        On one device the TE matrix and the bins stay in device memory: the
        result holds them as CUDA tensors and copies them to NumPy on first
        access (same values, types and layout as a host computation). A run
        whose binning or TE stage does not fit the device memory bins the
        genes in blocks and computes the TE in tiles of genes from the final
        bins in host memory; the result then holds NumPy arrays (the same
        values).
        """
        from tenex.native import _run_native_pipeline, _run_native_te_multi

        options = dict(
            binning_method=binning_method, binarization=binarization,
            num_bins=num_bins, quantile=quantile, kp=kp, tau=tau,
            coarsening=coarsening, bin_max_fix=bin_max_fix,
        )
        pairs = None
        if len(device_ids) == 1:
            _release_cached_device_memory(device_ids[0])
            src_idx = None
            if self._sources is not None and len(getattr(arr, 'shape', ())) == 2:
                from tenex.inference import _source_index
                src_idx = _source_index(self._variable_names, self._sources)
                if src_idx is not None and len(src_idx) >= arr.shape[0]:
                    src_idx = None
            if src_idx is not None:
                # With fewer sources than variables the result keeps the values of the computed pairs
                # (4 s (n - 1) bytes) instead of the (n, n) matrix; the sources go in the pair order of the
                # inference methods.
                native = _run_native_pipeline(
                    arr, self._variable_names, self._variable_names[src_idx],
                    device=device_ids[0], return_te=False, return_pair_te=True, return_bins=True,
                    infer_network=False, device_outputs=True, segments=segments, **options,
                )
                te_pairs = native.te_pairs
                if isinstance(te_pairs, np.ndarray):
                    # host pair values (a run computed in tiles): a CPU tensor of the same memory
                    te_pairs = torch.from_numpy(te_pairs)
                pairs = PairBlock(te_pairs, src_idx, arr.shape[0])
            else:
                native = _run_native_pipeline(
                    arr, self._variable_names, self._sources,
                    device=device_ids[0], return_te=True, return_bins=True,
                    infer_network=False, device_outputs=True, segments=segments, **options,
                )
        else:
            native = _run_native_te_multi(
                arr, self._variable_names, self._sources,
                devices=device_ids, return_bins=True, device_outputs=True, segments=segments,
                **options,
            )

        b_max = int(native.bin_max)
        if isinstance(native.bin_arrs, torch.Tensor):
            bins = _device_bins(native.bin_arrs, b_max)
            # The number of bins of every gene, from the native backend.
            n_per_var = native.n_per_var.cpu().numpy()
        else:
            bins = np.asarray(native.bin_arrs)
            # Same bin dtype as the 'torch' backend (values below 128 or 32768 have the same bits in the signed
            # type: a view of uint8 or uint16 bins, no copy).
            if b_max <= 127:
                bins = bins.view(np.int8) if bins.dtype == np.uint8 else bins.astype(np.int8)
            elif b_max <= 32767:
                bins = bins.view(np.int16) if bins.dtype == np.uint16 else bins.astype(np.int16)
            if native.n_per_var is not None:
                # the bin counts of a run whose bins are in host memory (blocks of genes or tiles of the TE)
                n_per_var = np.asarray(native.n_per_var, dtype=np.int32)
            else:
                # The bins of each gene are dense, 0 to n_per_var - 1.
                n_per_var = (bins.max(axis=(1, 2)).astype(np.int32) + 1
                             if bins.size else np.zeros(bins.shape[0], np.int32))

        # Report the kernel that the 'torch' backend selects for the same data,
        # from bin_max_alg as in compute(), so that downstream inference uses the
        # matching surrogate kernel. The native pipeline has no matrix
        # multiplication route: it computes binary data with its histogram
        # kernels, so the result names the histogram kernel that has its values
        # (Full-SMEM) where the 'torch' backend selects GEMM-B2.
        b_select = int(native.bin_max_alg)
        smem_optin = query_smem_optin(device_ids)
        # the TE geometry: the bins and the lag, or for several series the 2 L columns of the L lag pairs with lag L
        te_time, te_tau = int(bins.shape[1]), tau
        if segments is not None:
            te_tau = len(_lag_pair_columns(segments, arr.shape[1], te_time, tau))
            te_time = 2 * te_tau
        smem_bytes = compute_smem_bytes(b_select, te_time, int(bins.shape[2]), te_tau)
        kernel_obj = self._select_kernel(
            None, b_select, True, smem_optin, smem_bytes,
            n_per_var, self._sources is not None, n_components=int(bins.shape[2]),
        )
        if kernel_obj.is_matrix_kernel:
            from tenex.kernels import component_exclusions
            from tenex.kernels import select_kernel
            kernel_obj = select_kernel(b_select, True, smem_optin, smem_bytes, n_per_var,
                                     self._sources is not None,
                                     exclude=component_exclusions(int(bins.shape[2]), {kernel_obj.name}))

        self._result_matrix = native.matrix
        self._last_pairs = pairs
        self._last_bin_arrs = bins
        self._last_n_per_var = n_per_var
        device_resident = pairs is not None or isinstance(native.matrix, torch.Tensor)
        self._last_run_info = {
            'backend': 'native',
            'kernel': kernel_obj.name,
            'bin_max_alg': int(native.bin_max_alg),
            'bin_max_fix': bin_max_fix,
            'bin_max_dev': int(native.bin_max_dev),
            'coarsening': coarsening,
            'bin_max': b_max,
            'shared_memory_pairs': int(native.shared_memory_pairs),
            'global_memory_pairs': int(native.global_memory_pairs),
            'tau': tau,
            'devices': list(device_ids),
            'timings': dict(native.timings) if profile else None,
            **_series_info(segments, arr.shape[1]),
        }
        vprint(
            f"[TENEX] native: bin_max_alg={native.bin_max_alg}, bin_max={b_max}, "
            f"{time.perf_counter() - t0:.2f} s"
        )
        result = self._wrap_result()
        if device_resident:
            # The engine keeps the result, not its device arrays, so that the
            # device memory is held only while a caller holds the result.
            self._last_result = result
            self._result_matrix = None
            self._last_bin_arrs = None
        return result

    @staticmethod
    def _select_kernel(kernel_name, b_max, on_cuda, smem_optin,
                       smem_bytes, n_per_var, source_filter, n_components=1):
        """Select kernel: explicit name or select_kernel().

        b_max is bin_max_alg for automatic selection and the number of bins
        that a requested kernel computes (bin_max) otherwise. n_components is
        the number of components K of each sample of the bins (n_vars, T, K):
        automatic selection skips a kernel that does not take them (GEMM-B2
        for K > 1), and a requested one raises ValueError.

        When a kernel is explicitly requested, its supports() method is
        checked against the current data configuration.  If the kernel
        is incompatible, a ValueError is raised instead of silently
        producing incorrect results.
        """
        from tenex.kernels import component_exclusions
        from tenex.kernels import select_kernel, get_kernel as _get

        if kernel_name is not None:
            k = _get(kernel_name)
            # Hard constraint specific to GEMM-B2 (better error than supports()):
            if k.name == "GEMM-B2" and b_max != 2:
                raise ValueError(
                    f"kernel='GEMM-B2' requires binary data (bin_max=2), "
                    f"but this data has bin_max={b_max}. "
                    f"Use kernel=None for auto-selection."
                )
            if not k.supports_components(n_components):
                raise ValueError(
                    f"kernel={kernel_name!r} takes one component for each sample (K=1), "
                    f"but these bins have K={int(n_components)} components "
                    f"(binning_method FSBW-B and FSBW-T bin each sample on three grids). "
                    f"Use kernel=None for auto-selection."
                )
            # Generic supports() check: same predicate select_kernel() uses.
            if not k.supports(b_max, on_cuda, smem_optin, smem_bytes,
                              n_per_var, source_filter):
                raise ValueError(
                    f"kernel={kernel_name!r} does not support this configuration "
                    f"(bin_max={b_max}, on_cuda={on_cuda}, "
                    f"source_filter={source_filter}). "
                    f"Use kernel=None for auto-selection."
                )
            return k
        return select_kernel(b_max, on_cuda, smem_optin, smem_bytes,
                           n_per_var, source_filter, exclude=component_exclusions(n_components))

    # ── Private: matrix kernel path ───────────────────────────────────────────

    def _run_matrix_kernel(self, kernel, data, n_vars, tau, device_ids, t0,
                           **kwargs):
        """Execute a matrix kernel (GEMM-B2) and return result."""
        n_pairs = n_vars * (n_vars - 1)
        vprint(f"[TENEX] pairs: {n_pairs:,}")
        vprint(f"[TENEX] kernel: {kernel.log_description(tau=tau, **kwargs)}")

        if len(device_ids) <= 1:
            primary = self._primary_device(device_ids)
            te_matrix = kernel.compute_matrix(data, n_vars, tau, primary, **kwargs)
        else:
            te_matrix = kernel.compute_matrix_multi_gpu(
                data, n_vars, tau, device_ids, **kwargs
            )

        # [i,j] = TE(i→j), C order as on the native backend (transposed in its own memory when the host is short)
        self._result_matrix = _transposed(te_matrix)
        _report_throughput(n_pairs, t0, decimals=3)
        return self._torch_result()

    # ── Private: pair-based result assembly ───────────────────────────────────

    def _torch_result(self):
        """_wrap_result() of backend='torch': the result holds host copies of the bins, which the engine refers to
        instead of the prepared bins on the device, so that their device memory is free after the call."""
        result = self._wrap_result()
        if isinstance(getattr(self, '_last_bin_arrs', None), torch.Tensor) and self._last_bin_arrs.is_cuda:
            self._last_bin_arrs = result.bins
        if isinstance(getattr(self, '_last_n_per_var', None), torch.Tensor) and self._last_n_per_var.is_cuda:
            self._last_n_per_var = result.n_bins
        return result

    def _assemble_result(self, entropies, pairs_np, n_vars, t0, matrix=None):
        """Assemble per-pair entropies into the (n_vars, n_vars) result matrix [i, j] = TE(i -> j): the pair
        (target, source) goes to [source, target], with no transposed copy. ``matrix`` holds the pairs written
        already (the chunks of the pair list); ``entropies`` and ``pairs_np`` are written into it as well."""
        if matrix is None:
            matrix = np.zeros((n_vars, n_vars), dtype=np.float32)
        self._write_pairs(matrix, pairs_np, entropies)
        self._result_matrix = matrix  # [i,j] = TE(i→j), C order as on the native backend
        n_pairs = self._pair_count(n_vars)

        _report_throughput(n_pairs, t0)
        return self._torch_result()

    def _assemble_result_pairfree(self, entropies, n_vars, t0):
        """Assemble pair-free entropies (linear order) into (n_vars, n_vars) matrix.

        Linear pair ordering: pair_id = tgt * (n_vars-1) + src_local
        where src = src_local + (1 if src_local >= tgt else 0).
        """
        n_pairs = n_vars * (n_vars - 1)
        nm1 = n_vars - 1
        result_matrix = np.zeros((n_vars, n_vars), dtype=np.float32)
        ent_2d = entropies.reshape(n_vars, nm1)

        # For target variable i: sources are [0..i-1, i+1..n-1]
        for i in range(n_vars):
            result_matrix[i, :i] = ent_2d[i, :i]       # src_local 0..i-1 -> src 0..i-1
            result_matrix[i, i+1:] = ent_2d[i, i:]     # src_local i..nm1-1 -> src i+1..n-1
        del ent_2d, entropies

        # [i,j] = TE(i→j), C order as on the native backend (transposed in its own memory when the host is short)
        self._result_matrix = _transposed(result_matrix)

        _report_throughput(n_pairs, t0)
        return self._torch_result()

    def _resolve_gaussian_inputs(self, conditions, segments, segment_ids) -> dict:
        """The inputs of a Gaussian run as compute(density='gaussian') uses them, without side effects: the data (a
        view; (T, n_vars) for the sample-major layouts; for compressed input the engine's SparseRows of gene rows, not
        sample-major), whether it is sample-major, the segment starts (or None), the (m, T) float64 conditions with
        their names and sources, and the source indices."""
        n_vars = self._n_vars
        if self._sparse_rows is not None and self._dense is None:
            # compressed input: its gene rows as they are (the Gaussian modules read them without a dense copy)
            data, sample_major = self._sparse_rows, False
            n_time = data.shape[1]
        else:
            data, sample_major = self._data, self._layout != 'variables_first'
            n_time = data.shape[0] if self._layout == 'samples_first' else (
                data.shape[0] * data.shape[1] if self._layout == 'segments_first' else data.shape[1])
        given = [name for name, value in (('segments', segments), ('segment_ids', segment_ids)) if value is not None]
        if len(given) > 1:
            raise ValueError("give segments or segment_ids, not both")
        segment_shape = piece_lengths = None
        if self._layout == 'segments_first' or self._piece_starts is not None:
            if given:
                form = 'list of series' if self._piece_starts is not None else '(n_segments, n_steps, n_vars) layout'
                raise ValueError(f"segments are implied by the {form}; do not pass {given[0]}")
            if self._piece_starts is not None:
                segments = self._piece_starts
                piece_lengths = np.diff(np.append(segments, n_time))
            else:
                n_seg, n_steps = data.shape[:2]
                segment_shape = (n_seg, n_steps)
                segments = np.arange(0, n_seg * n_steps, n_steps, dtype=np.int64)
                data = data.reshape(n_seg * n_steps, n_vars)             # a view: segments of samples, in order
        elif segment_ids is not None:
            segments = _segments_from_ids(segment_ids, n_time)
        condition_names = condition_sources = None
        if conditions is not None:
            conditions, condition_names, condition_sources = _condition_rows(
                conditions, n_time, segment_shape, piece_lengths, total_counts=self._sample_total_counts)
        if self._sources is None:
            src_idx = np.arange(n_vars, dtype=np.int64)
        else:
            index = {name: i for i, name in enumerate(self._variable_names)}
            src_idx = np.array([index[name] for name in self._sources], dtype=np.int64)
        return dict(data=data, sample_major=sample_major, n_time=n_time, segments=segments, conditions=conditions,
                    condition_names=condition_names, condition_sources=condition_sources, src_idx=src_idx)

    def _compute_gaussian(self, accelerator, devices, tau, history, conditions, segments, segment_standardize,
                          gemm_path, batch_targets, profile, t0, *, segment_ids=None, history_step=1,
                          source_lags=None, gemm_precision='float64',
                          outputs=('te', 'partial_correlation', 'p_values'), sparse='auto',
                          output_dtype=None, max_gpu_memory=None) -> TransferEntropyResult:
        """Gaussian TE in native code (C++ on the CPU, C++/CUDA on the selected GPUs)."""
        from tenex import gaussian_te
        from tenex._storage import current
        workspace = current.get()
        gemm_precision = _gemm_precision_level(gemm_precision)     # a level name (compute() has resolved it)
        accel = self._accelerator if accelerator is None else accelerator
        metal = self._check_accelerator(accel) == 'metal'
        if self._check_accelerator(accel) == "mps":
            raise ValueError("Gaussian TE does not support device='mps'")
        devs = self._devices if devices is None else devices
        device_ids = self._resolve_accelerator_and_devices(accel, devs)
        n_vars = self._n_vars
        resolved = self._resolve_gaussian_inputs(conditions, segments, segment_ids)
        data, sample_major, segments = resolved['data'], resolved['sample_major'], resolved['segments']
        conditions, src_idx = resolved['conditions'], resolved['src_idx']
        condition_names, condition_sources = resolved['condition_names'], resolved['condition_sources']
        # every check of the arguments before any device work, so a refused call makes no CUDA context
        args = gaussian_te.check_arguments(np.shape(data), src_idx, tau=tau, history=history, conditions=conditions,
                                           segments=segments, segment_standardize=segment_standardize,
                                           gemm_path=gemm_path, target_tile=batch_targets, sample_major=sample_major,
                                           history_step=history_step, source_lags=source_lags,
                                           gemm_precision=gemm_precision, outputs=outputs, sparse=sparse,
                                           gpu=bool(device_ids), host_checks=False)
        if metal or self._apple_group:
            if not segment_standardize or args['mode'] == 'on':
                raise ValueError("Metal GaussianTE requires segment_standardize=True and sparse='auto' or False")
            if args['requested_path'] not in ('auto', 'dgemm'):
                raise ValueError("Metal supports Gaussian gemm_path='auto' or 'dgemm'")
            if batch_targets is not None and (isinstance(batch_targets, (bool, np.bool_)) or
                                              not isinstance(batch_targets, (int, np.integer)) or batch_targets < 1):
                raise ValueError("Metal batch_targets must be a positive integer")
        # the runtime of the route (its imports, extensions and device kernels) before any check reads the available
        # memory, so that the checks count the memory that the runtime keeps (gaussian_te.initialize_route)
        # (the host bytes of a runtime that a failed small input left uninitialized, which the plans of the call count)
        uninitialized = gaussian_te.initialize_route(
            device_ids, data=data, src=src_idx, tau=args['tau'], history=args['history'],
            history_step=args['history_step'], lags=args['lags'], n_conditions=args['n_conditions'],
            starts=args['starts'], segment_standardize=segment_standardize, gemm_path=gemm_path,
            gemm_precision=gemm_precision, outputs=outputs,
            te_dtype='float64' if (output_dtype or 'float32') == 'float64' else 'float32', sparse=sparse,
            sample_major=sample_major) or 0
        # the GPUs of the call are held from here, after the checks, to its end (one TENEX call at a time on each GPU)
        hold_for_call(device_ids)
        # one result buffer for each requested output: the blocks write every column of the source rows as they
        # finish, so only the other rows are initialized (no TE, no partial correlation, p-value 1). With sources
        # (fewer than the variables) the buffers hold the rows of the sources only, and the (n, n) arrays (the other
        # rows 0, 0 and 1) are made on first access (gaussian_te.source_rows_output)
        _, want_pc, want_pv = gaussian_te.output_flags(outputs)
        others = np.setdiff1d(np.arange(n_vars), src_idx)
        # The TE is written in its storage dtype. The partial correlation is computed in float64 whatever its storage
        # dtype, because the analytic p-values are computed from it; a float32 output is rounded once at the end.
        te_dtype, pc_dtype = output_dtype or 'float32', 'float64'
        pc_storage = output_dtype or 'float64'
        te_bytes, pc_bytes = np.dtype(te_dtype).itemsize, np.dtype(pc_dtype).itemsize
        source_rows = len(src_idx) < n_vars
        n_rows, out_rows = (len(src_idx), np.arange(len(src_idx))) if source_rows else (n_vars, src_idx)
        resident = workspace is None and bool(device_ids) and gaussian_te.results_on_device(
            device_ids[0], n_vars, want_pc, want_pv, max_gpu_memory, n_time=int(np.shape(data)[0 if sample_major else 1]),
            n_sources=len(src_idx), itemsize=int(np.dtype(data.dtype).itemsize), history=history,
            n_conditions=gaussian_te.condition_count(conditions, int(np.shape(data)[0 if sample_major else 1])),
            source_lags=source_lags, sample_major=sample_major, segments=segments, tau=tau, history_step=history_step,
            gemm_precision=gemm_precision, te_bytes=te_bytes, pc_bytes=pc_bytes)
        # the kernels that the call may still load: those that cuBLAS picks for the shapes of its products on a GPU,
        # and the runtime of a route that its initialization left uninitialized
        kernels = int(uninitialized) + (gaussian_te.shape_kernel_bytes(device_ids, gemm_path, gemm_precision)
                                        if device_ids else 0)
        # the check of a pipeline before its estimator works (gaussian_te.before_work), with those kernels
        gaussian_te.run_before_work(resident, kernels)
        if device_ids:
            from tenex.native import SparseRows
            # the host plan of the GPU route before any work: the outputs on the host (when they do not stay on the
            # device) and the least parts of its steps (gaussian_te.gpu_host_plan)
            host_outputs = 0 if resident else gaussian_te.output_rows_bytes(n_vars, len(src_idx), want_pc, want_pv,
                                                                             te_bytes=te_bytes, pc_bytes=pc_bytes)[0]
            gaussian_te.check_gpu_host(
                gaussian_te.gpu_host_plan(
                    np.shape(data), getattr(data, 'dtype', np.float64), sample_major=sample_major,
                    sparse_rows=isinstance(data, SparseRows),
                    contiguous=isinstance(data, SparseRows) or bool(np.asarray(data).flags.c_contiguous),
                    n_sources=len(src_idx), n_conditions=args['n_conditions'], starts=args['starts'],
                    tau=args['tau'], lead=args['lead'], lags=args['lags'], want=args['want'],
                    outputs=host_outputs if workspace is None else 0,
                    host_writes=host_outputs > gaussian_te.RESULT_INLINE_BYTES or len(device_ids) > 1,
                    n_devices=len(device_ids), kernels=kernels),
                f"the Gaussian TE on a GPU ({n_vars:,} variables, {len(src_idx):,} sources)")
        if workspace is not None:
            shape = (n_rows, n_vars)
            # On the CPU the native routine writes all three float64 arrays.
            # It reuses the final arrays when rows and dtypes already match.
            width = te_bytes + 8 * (int(want_pc or want_pv) + int(want_pv))
            if not device_ids:
                reuse = width - (te_bytes if te_bytes != 8 else 0)
                width += 24 - (reuse if np.array_equal(out_rows, np.arange(n_rows)) else 0)
            workspace.check_disk(n_rows * n_vars * (width + 4 * (want_pc and pc_storage != pc_dtype)))
            matrix = workspace.array(shape, te_dtype)
            partial = workspace.array(shape, pc_dtype) if want_pc or want_pv else None
            p_values = workspace.array(shape, np.float64) if want_pv else None
        elif resident:
            # device-resident outputs on the first device; host copies are made on first access
            dev = torch.device('cuda', int(device_ids[0]))
            with torch.cuda.device(dev):
                matrix = torch.zeros((n_rows, n_vars), dtype=FLOAT_DTYPES[te_dtype], device=dev)
                partial = torch.zeros((n_rows, n_vars), dtype=FLOAT_DTYPES[pc_dtype], device=dev) if want_pc else None
                p_values = torch.empty((n_rows, n_vars), dtype=torch.float64, device=dev) if want_pv else None
                if len(others) and p_values is not None and not source_rows:
                    p_values[torch.as_tensor(others, device=dev)] = 1.0
        else:
            matrix = np.zeros((n_rows, n_vars), dtype=te_dtype)
            partial = np.zeros((n_rows, n_vars), dtype=pc_dtype) if want_pc else None
            p_values = np.empty((n_rows, n_vars), dtype=np.float64) if want_pv else None
            if len(others) and p_values is not None and not source_rows:
                p_values[others] = 1.0
        if device_ids:
            self._gaussian_gpu_calls = getattr(self, '_gaussian_gpu_calls', 0) + 1
            gaussian_te.pin_input(self, data, self._gaussian_gpu_calls, len(device_ids))
        out = gaussian_te.compute(data, src_idx, device_ids, tau=tau, history=history, conditions=conditions,
                                  segments=segments, segment_standardize=segment_standardize, gemm_path=gemm_path,
                                  target_tile=batch_targets, max_gpu_memory=max_gpu_memory,
                                  out=(matrix, partial, p_values), out_rows=out_rows,
                                  profile=profile, sample_major=sample_major, history_step=history_step,
                                  source_lags=source_lags, gemm_precision=gemm_precision, outputs=outputs,
                                  sparse=sparse, check_values=False, runtime=int(uninitialized),
                                  **({'apple_group': self._apple_group} if self._apple_group else {'metal': True} if metal else {}),
                                  materialized=(n_vars * n_vars * (te_bytes + pc_bytes * bool(want_pc) + 8 * bool(want_pv))
                                                if source_rows and not device_ids and workspace is None else 0))
        if workspace is not None and not want_pc:
            partial = None
        self._result_matrix = None if source_rows else matrix
        choice = out.get('path_choice')
        path_choice = None if choice is None else dict(
            path=choice['path'], prior=choice['prior'], reason=choice['reason'], gpus=out['n_gpus'],
            precision=choice.get('precision', 'float64'),
            split=out['split'], predicted_s=dict(choice['predicted_s']), predictions=dict(choice['predictions']),
            data_check=choice.get('data_check'), sparse=choice.get('sparse'),
            pinned=None if choice.get('pinned') is None else {_PINNED_NAMES.get(key, key): value
                                                              for key, value in choice['pinned'].items()},
            rates=choice.get('rates'), predicted_call_s=choice.get('predicted_call_s'),
            calibration=choice.get('calibration'), probes_not_run=choice.get('probes_not_run'))
        if path_choice is not None:
            # the float64 level taken for an input that the requested level cannot hold: the requested level and why;
            # the predictions of the dense sources when some sources took the sparse route
            path_choice.update({key: choice[key] for key in ('requested_precision', 'precision_note',
                                                             'predictions_dense', 'product_tile') if key in choice})
            sparse = path_choice['sparse']
            if sparse is not None and sparse.get('mask') is not None:
                # every key of the sparse rule in every case: None where the rule did not reach it (no reason when
                # some source took the sparse route), the source counts from the mask and no GPU without sparse sources
                mask = np.asarray(sparse['mask'], dtype=bool)
                every = dict.fromkeys(('rho', 'sampled_density', 'work_limit', 'nonzeros', 'reason'))
                every.update(n_sparse=int(mask.sum()), n_dense=int(mask.size - mask.sum()), n_gpus=0)
                path_choice['sparse'] = {**every, **sparse}
        timings = None
        if profile:
            timings = {'total_s': time.perf_counter() - t0}
            if 'stages' in out:
                timings['stages'] = out['stages']
            if path_choice is not None:
                timings['path_choice'] = path_choice
        if workspace is not None and partial is not None and pc_storage != pc_dtype:
            converted = workspace.array(partial.shape, pc_storage)
            workspace.copy(converted, partial)
            partial = converted
        elif partial is not None and pc_storage != pc_dtype:
            partial = partial.to(FLOAT_DTYPES[pc_storage]) if torch.is_tensor(partial) else partial.astype(pc_storage)
        result = TransferEntropyResult(
            matrix=None if source_rows else matrix, variable_names=self._variable_names, tau=int(tau),
            kernel=out['kernel'], timings=timings,
            sources=self._sources, backend='native', density='gaussian', history=int(history),
            partial_correlation=None if source_rows else partial, p_values=None if source_rows else p_values,
            n_samples=out['n_samples'], path_choice=path_choice,
            condition_names=condition_names, history_step=int(history_step), source_lags=out.get('source_lags'),
            condition_sources=condition_sources, accelerator='metal' if metal else ('cuda' if device_ids else 'cpu'),
            pairs_above_bound=out.get('pairs_above_bound'))
        if source_rows:
            # the rows of the sources; the TE rows of a device-resident call become the values of its pairs
            result._matrix = gaussian_te.source_rows_output(matrix, src_idx, n_vars, 0.0)
            del matrix
            for name, rows, fill in (('_partial_correlation', partial, 0.0), ('_p_values', p_values, 1.0)):
                if rows is not None:
                    setattr(result, name, gaussian_te.SourceRows(rows, src_idx, n_vars, fill))
            del partial, p_values
            self._last_result = result
        if resident:
            # The engine keeps the result, not its device arrays (as the native histogram path).
            self._last_result = result
            self._result_matrix = None
        return result

    def _wrap_result(self) -> TransferEntropyResult:
        """Wrap the result matrix with metadata into TransferEntropyResult."""
        info = getattr(self, '_last_run_info', {})
        bin_arrs = getattr(self, '_last_bin_arrs', None)
        n_per_var = getattr(self, '_last_n_per_var', None)
        tau, segments, n_samples = info.get('tau', 1), info.get('segments'), info.get('n_samples', 0)
        run = getattr(self, '_segment_run', None)
        if run is not None:
            # Several series: the TE ran on the bins of the lag pairs. The result holds the bins of the samples with
            # the merge of the computation (each bin b of a variable with n > m bins becomes b m // n,
            # coarsen_bins), tau and the series starts.
            self._segment_run = None
            bin_arrs, tau, segments, n_samples = run['bins'], run['lag'], run['starts'], run['n_samples']
            merged = int(info.get('bin_max', run['bin_max']))
            if merged < int(run['bin_max']):
                from tenex.preprocess import coarsen_bins
                bin_arrs, _, _ = coarsen_bins(bin_arrs.clone(), run['n_per_var'].clone(), merged)
        if (bin_arrs is not None and isinstance(bin_arrs, torch.Tensor)
                and info.get('backend') != 'native'):
            bin_arrs = bin_arrs.cpu().numpy()
        if n_per_var is not None and isinstance(n_per_var, torch.Tensor):
            n_per_var = n_per_var.cpu().numpy()

        # The TE of a pair whose source or target has one bin is exactly 0, while the float arithmetic of the
        # histogram kernels can leave rounding noise there. Host matrices are set here (rows and columns of the
        # one-bin genes); the native CUDA pipeline sets its results on the device.
        matrix = self._result_matrix
        if isinstance(matrix, np.ndarray) and matrix.ndim == 2 and n_per_var is not None:
            one_bin = np.flatnonzero(np.asarray(n_per_var).reshape(-1) <= 1)
            if one_bin.size and matrix.shape == (len(n_per_var), len(n_per_var)):
                if not matrix.flags.writeable:
                    matrix = self._result_matrix = matrix.copy()
                matrix[one_bin, :] = 0.0
                matrix[:, one_bin] = 0.0

        result = TransferEntropyResult(
            matrix=self._result_matrix,
            variable_names=self._variable_names,
            bins=bin_arrs,
            n_bins=n_per_var,
            bin_max=info.get('bin_max', 0),
            bin_max_alg=info.get('bin_max_alg', info.get('bin_max', 0)),
            bin_max_dev=info.get('bin_max_dev'),
            bin_max_fix=info.get('bin_max_fix'),
            coarsening=info.get('coarsening'),
            tau=tau,
            kernel=info.get('kernel', ''),
            timings=info.get('timings', None),
            sources=self._sources,
            backend=info.get('backend', 'torch'),
            backend_reason=info.get('backend_reason'),
            accelerator=getattr(self, '_last_accelerator', None),
            segments=segments,
            n_samples=n_samples,
        )
        pairs = getattr(self, '_last_pairs', None)
        if pairs is not None and info.get('backend') == 'native':
            result._matrix = _PairRows(pairs)
            self._last_pairs = None
        return result
