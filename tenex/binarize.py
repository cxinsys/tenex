"""Binarization algorithms for TENEX preprocessing.

A binarizer maps a continuous ``(n, T)`` expression matrix to a binary ``{0, 1}``
bin matrix (``b_max = 2``), which routes the compute to the GEMM-B2 kernel. This
is a two-state special case of discretization, exposed as a separate
``binarization=`` preprocessing option on the engine and the pipeline so a run
can opt into the binary approximation without hand-preparing the data.

Only GPU-vectorizable methods are provided. Each is a per-variable threshold
computed as a reduction over the time axis, so it runs entirely as elementwise
and reduction ops with no per-gene distribution fitting. The slower fitting-based
binarizers of scBoolSeq (bimodal Gaussian mixture, dip-test classifier) are not
included.

Each algorithm ships four interchangeable backends:

- ``numpy`` : CPU reference.
- ``torch`` : GPU via PyTorch (default when the device is CUDA).
- ``cupy``  : GPU via CuPy (optional dependency ``cupy-cuda1Xx``). The result is
  handed back to PyTorch through DLPack with no host round-trip or device copy.
- ``cuda``  : native CUDA kernels (tenex.kernels.binarize_kernel), fused and
  streaming so they never hit the sort-memory limit of torch.quantile, and with
  a single/multi-GPU row-split. Returns a torch tensor.

The dispatcher always returns the same 4-tuple as
:func:`tenex.preprocess.discretize` with a ``torch.Tensor`` bin matrix, so the
binarization path is interchangeable with the multi-bin binning path everywhere
downstream (kernel selection, dispatch, result assembly) regardless of backend.

Available methods
-----------------
detection
    Active where the gene is detected, ``1[x > 0]``. The zero-inflated binarizer
    of scBoolSeq (Magana-Lopez et al., PLOS Comput Biol 2024).
mean
    Active above the per-variable mean, ``1[x > mean_g]``, with the exact mean
    (the exact sum of the values of the gene divided by their number).
median
    Active above the per-variable median, ``1[x > median_g]``.
quantile
    Active above a per-variable quantile, ``1[x > Q_g(q)]`` (argument
    ``quantile``, the q, default 0.5). ``Q_g(q) = a + w (b - a)`` is the linear interpolation
    between the order statistics ``a <= b`` of the gene at the position
    ``q (T - 1)`` (``w`` its fractional part), as ``np.quantile``. The median is
    ``Q_g(0.5)``.

Every backend decides ``x > mean_g`` and ``x > Q_g(q)`` exactly, without a
rounding of the threshold.

The data are converted to float32. Every method and backend refuses data with
a NaN or an infinite value with the ValueError of TransferEntropyEngine ("data
contains NaN or infinite values"), and a finite value that the float32
conversion makes infinite with its ValueError that names the gene (row).
"""
import math
import numbers
import re

import numpy as np
import torch

from tenex._current_device import keeps_current_device
from tenex._device_calls import holding_gpus
from tenex._memory_plan import retries_out_of_memory
from tenex._device_copy import to_device


# ── Algorithms, one implementation per backend ────────────────────────────────
# Each takes a (n, T) array and returns a (n, T) int8 {0, 1} array on the same
# backend. Per-variable thresholds reduce over the time axis (axis/dim = 1).

def _check_devices(devices, name: str = "devices"):
    """The GPU indices of ``devices`` (a GPU index, a list or tuple of them, or None) as a tuple of Python ints, or
    None, with one rule on every route that takes them (binarize(), binarize_cuda): a value that is not an
    integer raises TypeError, and an empty list, an index that names no GPU of this host or a repeated index raise
    ValueError naming ``name``, before any work."""
    if devices is None:
        return None
    ids = devices
    if isinstance(ids, (int, np.integer)) and not isinstance(ids, (bool, np.bool_)):
        ids = [ids]
    if isinstance(ids, (str, bytes)) or not hasattr(ids, '__iter__'):
        raise TypeError(f"{name} must be a GPU index or a list of GPU indices; got {devices!r}")
    ids = list(ids)
    for index in ids:
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"{name} must hold GPU indices (integers); got {index!r}")
    if not ids:
        raise ValueError(f"{name} is empty; give at least one GPU index or None")
    count = torch.cuda.device_count()
    for index in ids:
        if not 0 <= int(index) < count:
            raise ValueError(f"{name} holds {index!r}, which names no GPU of this host (GPU indices of this host: "
                             f"{list(range(count))})")
    if len({int(index) for index in ids}) != len(ids):
        raise ValueError(f"{name} names a GPU more than once: {[int(index) for index in ids]}")
    return tuple(int(index) for index in ids)


def _check_device(device: torch.device, given=None) -> None:
    """ValueError, before any work, for a torch.device that names neither the CPU nor a CUDA device of this host (an
    index beyond the GPUs of the host, or any CUDA device on a host without a GPU), with the rule of devices."""
    if device.type not in ('cpu', 'cuda'):
        raise ValueError(f"device must name the CPU or a CUDA device; got {device if given is None else given!r}")
    if device.type == 'cuda':
        count = torch.cuda.device_count()
        if count == 0 or (device.index is not None and not 0 <= device.index < count):
            raise ValueError(f"device {device if given is None else given!r} names no GPU of this host (GPU "
                             f"indices of this host: {list(range(count))})")


def _parse_device(device):
    """The torch.device of a ``device`` argument of binarize() or binarize_cuda (a torch.device, a device string or
    a CUDA index, or None): TypeError for another type, ValueError for a string or an index that torch.device does
    not read, before any work."""
    if device is None or isinstance(device, torch.device):
        return device
    if isinstance(device, (bool, np.bool_)) or not isinstance(device, (str, int, np.integer)):
        raise TypeError(f"device must be a torch.device, a device string or a CUDA index; got {device!r}")
    try:
        parsed = torch.device(device if isinstance(device, str) else int(device))
    except (RuntimeError, ValueError):
        raise ValueError(f"device must name the CPU or a CUDA device; got {device!r}") from None
    # torch.device keeps an index in 8 bits ('cuda:255' reads as 'cuda', 'cuda:999' as 'cuda:-25'): an index that it
    # does not keep names no GPU of this host
    written = re.fullmatch(r'\s*\w+\s*:\s*(\d+)\s*', device) if isinstance(device, str) else None
    index = int(device) if not isinstance(device, str) else int(written.group(1)) if written else None
    if index is not None and parsed.index != index:
        raise ValueError(f"device {device!r} names no GPU of this host (GPU indices of this host: "
                         f"{list(range(torch.cuda.device_count()))})")
    return parsed


def _check_matrix(arr) -> None:
    """ValueError for data that is not an (n, T) matrix (for example a 1-D series or a single number, also a Python
    number), and for an (n, T) matrix without a value (no gene or no time point)."""
    if isinstance(arr, torch.Tensor):
        shape = tuple(arr.shape)
    elif isinstance(arr, (numbers.Number, np.bool_)):
        shape = ()
    else:
        shape = getattr(arr, 'shape', None)
        if shape is None:
            return
        shape = tuple(shape)
    if len(shape) != 2:
        raise ValueError(f"the data to binarize must be an (n, T) matrix (genes x time points); got data of shape "
                         f"{shape}")
    if 0 in shape:
        raise ValueError(f"the data to binarize must hold at least one gene and one time point; got data of shape "
                         f"{shape}")


def _host_values(arr) -> np.ndarray:
    """The values of host data to binarize (a NumPy array, a list or a tuple) as a NumPy array of a real number type,
    with one rule on every backend, before any device work. Booleans, integers and floats are used as they are. The
    numbers of an object array (for example an integer beyond int64) become float64 values that hold their nearest
    float32 value (every real value, also an integer of any size, a fraction or a longdouble value, is rounded once,
    to float32, and a NumPy boolean is a boolean), and one whose
    nearest float32 value is infinite raises the ValueError that names its gene (row) and its value, as a float64
    value beyond float32 does later. Strings, bytes, complex numbers and other values raise TypeError naming the
    row."""
    a = np.asarray(arr)
    if a.dtype.kind == 'f' and a.dtype.itemsize > 8:
        # longdouble data: rounded to float32 once (on every backend), and a finite value outside the float32 range
        # raises the ValueError that names its gene (row) with its value
        from tenex.transferentropy import _FLOAT32_OVERFLOW
        with np.errstate(invalid='ignore'):
            outside = np.isfinite(a) & (np.abs(a) >= np.longdouble(_FLOAT32_OVERFLOW))
        if outside.any():
            where = tuple(np.argwhere(outside)[0])
            raise _outside_float32(where[0] if where else 0, a[where])
        with np.errstate(over='ignore'):
            return a.astype(np.float32)
    if a.dtype.kind in 'biuf':
        return a
    from tenex.transferentropy import _gene_label
    if isinstance(arr, (list, tuple)):
        a = np.asarray(arr, dtype=object)       # the values as given, so that the row of the first other one is named
    if a.dtype.kind != 'O':
        first = a.flat[0] if a.size else None
        raise TypeError(f"the values to binarize must be real numbers; {_gene_label(0, None)} holds {first!r} "
                        f"(data of type {a.dtype})")
    values = np.empty(a.shape, dtype=np.float64)
    for index, value in np.ndenumerate(a):
        row = index[0] if index else 0
        if isinstance(value, np.bool_):
            values[index] = float(bool(value))      # as a Python bool
            continue
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, numbers.Real):
            raise TypeError(f"the values to binarize must be real numbers; {_gene_label(row, None)} holds {value!r}")
        if isinstance(value, numbers.Rational) and not isinstance(value, (bool, np.bool_)) and (
                value.denominator != 1 or abs(int(value)) > 2 ** 53):
            # an integer that float64 does not hold, or a fraction: rounded once, to the nearest float32
            nearest = _nearest_float32(int(value.numerator), int(value.denominator))
            if math.isinf(nearest):
                try:
                    text = repr(float(value))
                except OverflowError:
                    digits = str(abs(int(value)))
                    text = f"{'-' if value < 0 else ''}{digits[0]}.{digits[1:7]}e+{len(digits) - 1}"
                raise ValueError(f"{_gene_label(row, None)}: the value {text} lies outside the float32 range (largest "
                                 f"float32 3.4028235e+38); scale the values")
            values[index] = nearest
            continue
        if not isinstance(value, (float, np.float64, np.float32, np.float16, numbers.Rational)) \
                and hasattr(value, 'as_integer_ratio'):
            # a real value that float64 may not hold (a longdouble value): rounded once, to the nearest float32
            try:
                numerator, denominator = value.as_integer_ratio()
            except (OverflowError, ValueError):
                pass                                # an infinite value or a NaN: refused later as such
            else:
                nearest = _nearest_float32(int(numerator), int(denominator))
                if math.isinf(nearest):
                    raise _outside_float32(row, value)
                values[index] = nearest
                continue
        try:
            values[index] = float(value)
        except OverflowError:
            digits = str(abs(int(value)))
            raise ValueError(f"{_gene_label(row, None)}: the value {'-' if value < 0 else ''}{digits[0]}."
                             f"{digits[1:7]}e+{len(digits) - 1} lies outside the float32 range (largest float32 "
                             f"3.4028235e+38); scale the values") from None
        if math.isinf(values[index]) and isinstance(value, np.floating) and np.isfinite(value):
            raise _outside_float32(row, value)      # a longdouble value beyond the float64 range
    return values


def _nearest_float32(numerator: int, denominator: int) -> float:
    """The float32 value nearest to numerator / denominator (denominator > 0, ties to even), as a Python float, or
    an infinite value when it rounds beyond the float32 range."""
    if numerator == 0:
        return 0.0
    sign = -1.0 if numerator < 0 else 1.0
    numerator = abs(numerator)
    # the exponent e of the last significant bit: 2^23 <= value / 2^e < 2^24, at least that of the subnormals
    exponent = max(numerator.bit_length() - denominator.bit_length() - 24, -149)
    while True:
        scaled_numerator = numerator << -exponent if exponent < 0 else numerator
        scaled_denominator = denominator << exponent if exponent > 0 else denominator
        quotient, remainder = divmod(scaled_numerator, scaled_denominator)
        if quotient < 1 << 24:
            break
        exponent += 1
    if 2 * remainder > scaled_denominator or (2 * remainder == scaled_denominator and quotient & 1):
        quotient += 1
    if exponent + quotient.bit_length() > 128:          # 2^128 or more
        return sign * math.inf
    return sign * math.ldexp(float(quotient), exponent)


def _outside_float32(row, value) -> ValueError:
    """The ValueError of a finite value (also a longdouble one beyond the float64 range) outside the float32 range,
    naming its gene (row) and its value."""
    from tenex.transferentropy import _gene_label
    with np.errstate(over='ignore'):
        text = repr(float(value)) if np.isfinite(np.float64(value)) else \
            np.format_float_scientific(value, precision=7, trim='-')
    return ValueError(f"{_gene_label(int(row), None)}: the value {text} lies outside the float32 range (largest "
                      f"float32 3.4028235e+38); scale the values")


def _refuse_complex(arr) -> None:
    """TypeError for a complex tensor: the float32 conversion would drop the imaginary part."""
    if isinstance(arr, torch.Tensor) and arr.dtype.is_complex:
        raise TypeError(f"the values to binarize must be real numbers; got a tensor of type {arr.dtype}")


def _storage_order(values: torch.Tensor) -> torch.Tensor:
    """``values`` with its dimensions in the order of their strides (largest first): a contiguous view of the same
    memory for a tensor whose dimensions are permuted, else ``values`` itself. For reductions over every value."""
    if values.is_contiguous() or values.dim() < 2:
        return values
    view = values.permute(sorted(range(values.dim()), key=lambda d: -values.stride(d)))
    return view if view.is_contiguous() else values


def _refuse_nonfinite(values, original) -> None:
    """ValueError when the float32 values to binarize (a NumPy array, a tensor or a CuPy array) hold a NaN or an
    infinite value, with the error of the engine. A finite value of ``original`` (the data before the float32
    conversion) that the conversion makes infinite raises the error of the engine that names its gene (row).

    The check is a reduction (the smallest and the largest value, a NaN propagates to both), so it needs no
    temporary array of the size of the data: a tensor whose dimensions are permuted (a transposed matrix) is reduced
    through the contiguous view of its memory, which torch.aminmax would otherwise copy."""
    if isinstance(values, torch.Tensor):
        if values.numel() == 0:
            return
        low, high = torch.aminmax(_storage_order(values))
        finite = bool(torch.isfinite(low) & torch.isfinite(high))
    elif isinstance(values, np.ndarray):
        if values.size == 0:
            return
        with np.errstate(invalid='ignore'):
            finite = bool(np.isfinite(values.min()) and np.isfinite(values.max()))
    else:
        import cupy as cp
        if values.size == 0:
            return
        finite = bool(cp.isfinite(values.min()) & cp.isfinite(values.max()))
    if finite:
        return
    from tenex.transferentropy import _FLOAT32_OVERFLOW
    from tenex.transferentropy import _gene_label
    from tenex.transferentropy import _overflow_error
    if isinstance(original, torch.Tensor):
        host = original.detach().cpu()
        host = host.numpy() if host.dtype == torch.float64 else None
    elif type(original).__module__.split('.')[0] == 'cupy':
        import cupy as cp
        host = cp.asnumpy(original)
    else:
        host = np.asarray(original)
    if host is not None and host.dtype.kind == 'f' and host.dtype.itemsize > 4:
        with np.errstate(invalid='ignore'):
            outside = np.isfinite(host) & (np.abs(host) >= _FLOAT32_OVERFLOW)
        if outside.any():
            where = np.argwhere(outside)[0]
            raise _overflow_error(_gene_label(int(where[0]), None), host[tuple(where)])
    raise ValueError("data contains NaN or infinite values")


def _detection_numpy(arr, **_):
    return (arr > 0).astype(np.int8)


def _detection_torch(arr, **_):
    return (arr > 0).to(torch.int8)


def _cupy_rows(arr, fn, params):
    """The (n, T) int8 states of a CuPy array as a CuPy array: the planned blocks of the torch backend (_torch_rows with
    the torch function ``fn`` of the method) on the same device memory (DLPack, no copy). The thresholds and the
    comparisons are exact on every backend, so the states are those of the other backends."""
    import cupy as cp
    values = torch.from_dlpack(cp.ascontiguousarray(arr))
    return cp.from_dlpack(_torch_rows(values, fn, values.device, params, False))


def _detection_cupy(arr, **params):
    return _cupy_rows(arr, _detection_torch, params)


# The thresholds of 'mean', 'median' and 'quantile' are float64 values compared with the float32 data in float64 on
# every backend and in the native backend. Each is chosen so that the comparison gives the exact rule: a float32 value
# exceeds the threshold exactly when it exceeds the exact mean or the exact interpolated quantile of its gene.
#
# 'mean' is 1[x > S / T] with the exact sum S of the T values of a gene, whatever the order of a summation. A finite
# float32 value is an integer multiple of 2^-149 below 2^128 in magnitude, so K = S 2^149 is an integer. The values
# are summed as integers in limbs of 16 bits (limb k counts multiples of 2^(16 k)): a value adds three pieces below
# 2^16 to three neighboring limbs, so the limb sums are exact in int64 and in float64. The threshold is the largest
# float32 value v at most S / T: a float32 value exceeds S / T exactly when it exceeds v.
_MEAN_LIMBS = 18
# The values of the rows read in one pass (it bounds the temporary arrays): None takes as many rows as the memory
# available where the values are holds (_MEAN_VALUE_BYTES for each value: the int64 bits, exponent, significand,
# shift, limb and piece arrays, 73 bytes measured with NumPy; 2^22 values where the available host memory is
# unknown), an integer sets the number (tests of the passes). The thresholds are exact, so they do not depend on it.
_MEAN_CHUNK = None
_MEAN_VALUE_BYTES = 96


def _floor_float32(total: int, count: int) -> float:
    """The largest float32 value at most total 2^-149 / count (a Python float)."""
    quotient = total // count
    if quotient >= 0:
        length = quotient.bit_length()
        if length > 24:
            quotient = (quotient >> (length - 24)) << (length - 24)
        return math.ldexp(float(quotient), -149)
    # The magnitude rounds up: to a multiple of 2^-149, then to 24 significant bits.
    magnitude = -quotient
    length = magnitude.bit_length()
    if length > 24:
        magnitude = -((-magnitude) >> (length - 24)) << (length - 24)
    return -math.ldexp(float(magnitude), -149)


def _mean_thresholds_from_limbs(limbs, count: int) -> np.ndarray:
    """float64 (n,) thresholds of 'mean' from the (n, 18) limb sums of the exact sums of the rows."""
    out = np.empty(len(limbs), dtype=np.float64)
    for row, sums in enumerate(np.asarray(limbs).tolist()):
        out[row] = _floor_float32(sum(int(value) << (16 * k) for k, value in enumerate(sums)), count)
    return out


def _mean_limbs_array(xp, values):
    """(n, 18) float64 limb sums of the exact sums of the rows of a C-contiguous float32 NumPy (xp = numpy) or CuPy
    (xp = cupy) array, read from the bits of the values (the sums are integers below 2^53)."""
    n = values.shape[0]
    bits = values.view(xp.uint32).astype(xp.int64)
    exponent = (bits >> 23) & 0xFF
    significand = bits & 0x7FFFFF
    significand = xp.where(exponent > 0, significand | 0x800000, significand)
    shift = xp.maximum(exponent - 1, 0)                 # the value is +-significand 2^(shift - 149)
    scaled = significand << (shift & 15)
    limb = (shift >> 4) + (xp.arange(n, dtype=xp.int64) * _MEAN_LIMBS)[:, None]
    negative = bits >= (1 << 31)
    sums = xp.zeros(n * _MEAN_LIMBS, dtype=xp.float64)
    for piece in range(3):
        part = ((scaled >> (16 * piece)) & 0xFFFF).astype(xp.float64)
        part = xp.where(negative, -part, part)
        sums += xp.bincount((limb + piece).ravel(), weights=part.ravel(), minlength=n * _MEAN_LIMBS)
    return sums.reshape(n, _MEAN_LIMBS)


def _mean_limbs_torch(values):
    """(n, 18) int64 limb sums of the exact sums of the rows of a float32 tensor (as :func:`_mean_limbs_array`)."""
    bits = values.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exponent = (bits >> 23) & 0xFF
    significand = bits & 0x7FFFFF
    significand = torch.where(exponent > 0, significand | 0x800000, significand)
    shift = (exponent - 1).clamp_min(0)
    scaled = significand << (shift & 15)
    limb = shift >> 4
    negative = bits >= (1 << 31)
    sums = torch.zeros((values.shape[0], _MEAN_LIMBS), dtype=torch.int64, device=values.device)
    for piece in range(3):
        part = (scaled >> (16 * piece)) & 0xFFFF
        sums.scatter_add_(1, limb + piece, torch.where(negative, -part, part))
    return sums


def _mean_thresholds(values, limbs_of, to_host) -> np.ndarray:
    """float64 (n,) thresholds of 'mean' of the rows of ``values``, in blocks of rows of at most _MEAN_CHUNK values."""
    n, count = values.shape
    out = np.empty(n, dtype=np.float64)
    if _MEAN_CHUNK is not None:
        rows = max(1, _MEAN_CHUNK // max(1, count))
    else:
        from tenex._memory_plan import items
        if isinstance(values, torch.Tensor) and values.is_cuda:
            # the int64 arrays of a block of rows held at one time (the bits, exponent, significand, shift, scaled
            # values, limbs, the piece, its signed copy and its limb, the limb sums and two more for the temporaries
            # of the operations) and the sign mask, and after them the comparison of every row (_mean_torch: the
            # float64 thresholds, the mask and the int8 states), as the allocator places them in its cache
            from tenex._memory_plan import device_items
            # (and the contiguous copy that _mean_limbs_torch makes of a block of other strides)
            copy = 0 if values.is_contiguous() else 4
            rows = device_items(n, lambda r: (copy * r * count,) + _mean_block_sizes(r, count)
                                + (8 * n, n * count, n * count), values.device)
        else:
            rows = items(n, _MEAN_VALUE_BYTES * max(1, count), _values_room(values),
                         unknown=max(1, (1 << 22) // max(1, count)))
    from tenex._memory_plan import record_pieces
    record_pieces("binarize.mean_blocks", n, rows)
    for start in range(0, n, rows):
        out[start:start + rows] = _mean_thresholds_from_limbs(to_host(limbs_of(values[start:start + rows])), count)
    return out


def _mean_numpy(arr, **_):
    values = np.ascontiguousarray(arr, dtype=np.float32)
    if values.shape[1] == 0:
        return np.zeros(values.shape, dtype=np.int8)
    thresholds = _mean_thresholds(values, lambda block: _mean_limbs_array(np, block), lambda limbs: limbs)
    return (values > thresholds[:, None]).astype(np.int8)


def _mean_torch(arr, **_):
    if arr.shape[1] == 0:
        return torch.zeros(arr.shape, dtype=torch.int8, device=arr.device)
    thresholds = _mean_thresholds(arr, _mean_limbs_torch, lambda limbs: limbs.cpu().numpy())
    return (arr > torch.from_numpy(thresholds).to(arr.device)[:, None]).to(torch.int8)


def _mean_cupy(arr, **params):
    return _cupy_rows(arr, _mean_torch, params)


def _check_quantile(quantile):
    """``quantile`` (the q of 'quantile') as a float: a real number (the type rule of ``kp``, TypeError for another
    type) in [0, 1] (ValueError)."""
    from tenex.native import _real_number
    value = _real_number(quantile, "quantile")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"quantile must be in [0, 1] (got {quantile})")
    return value


def _values_room(values):
    """The memory available where ``values`` are (a NumPy array or a torch tensor), None when unknown."""
    from tenex._memory_plan import device_room
    from tenex._memory_plan import host_room
    if isinstance(values, torch.Tensor) and values.is_cuda:
        return device_room(values.device)
    return host_room()


def _quantile_position(q, T):
    """The two order statistics (0-based) and the weight of the upper one of the linear-interpolation quantile q of
    T values, as the native backend computes them: the position q (T - 1) in float64, its floor and its ceiling."""
    position = float(q) * float(T - 1)
    lower = math.floor(position)
    return lower, math.ceil(position), position - lower


# 'median' and 'quantile' are 1[x > Q] with Q = a + w (b - a), the linear interpolation between the order statistics
# a <= b of a gene at its position q (T - 1) (w is the fractional part of the position). Every value of the gene lies
# at or below a or at or above b. When a == b or w == 0, Q is a and a value is active when it exceeds a. Otherwise Q
# lies strictly between a and b, and a value is active when it is at least b, which for a float32 value is when it
# exceeds the largest float64 value below b. The threshold is a or that value, so no rounding of Q decides a state.

def _quantile_thresholds_numpy(arr, q):
    """float64 (n, 1) thresholds of 1[x > Q] (see above) from the order statistics of each row."""
    lower, upper, _ = _quantile_position(q, arr.shape[1])
    part = np.partition(arr, (lower, upper), axis=1)
    low = part[:, lower:lower + 1].astype(np.float64)
    high = part[:, upper:upper + 1].astype(np.float64)
    return np.where(low < high, np.nextafter(high, -np.inf), low)


def _quantile_thresholds_torch(arr, q):
    """float64 (n, 1) thresholds of a torch tensor with the rule of :func:`_quantile_thresholds_numpy`."""
    lower, upper, _ = _quantile_position(q, arr.shape[1])
    low = torch.kthvalue(arr, lower + 1, dim=1, keepdim=True).values.to(torch.float64)
    if upper == lower:
        return low
    high = torch.kthvalue(arr, upper + 1, dim=1, keepdim=True).values.to(torch.float64)
    return torch.where(low < high, torch.nextafter(high, torch.full_like(high, -math.inf)), low)


def _selection_sizes(rows):
    """The device tensors of _quantile_thresholds_torch on a contiguous float32 block of ``rows`` rows (torch.kthvalue
    selects in place): for each of the two order statistics its float32 values and int64 indices and their float64
    copy, then the comparison of the two (bool), the bound, the value below the upper one and the thresholds
    (float64), all counted as held at one time."""
    r = int(rows)
    return (4 * r, 8 * r, 8 * r, 4 * r, 8 * r, 8 * r, r, 8 * r, 8 * r, 8 * r)


def _mean_block_sizes(rows, count):
    """The device tensors of the limb sums of 'mean' (_mean_limbs_torch) of a block of ``rows`` rows of ``count``
    values held at one time: the int64 arrays of the bits, exponent, significand, shift, scaled values, limbs, the
    piece, its signed copy and its limb and two temporaries of the operations, the sign mask, and the limb sums."""
    return (8 * rows * count,) * 11 + (rows * count, 8 * rows * _MEAN_LIMBS)


def _quantile_binarize_torch(arr, q):
    """Per-variable quantile threshold on the GPU, chunked over variables.

    Bounds the selection memory so large time-point counts (e.g. 10^5 cells)
    do not exhaust device memory.
    """
    n, T = arr.shape
    if arr.is_cuda:
        # every row at once when the selection (_selection_sizes: torch.kthvalue selects in place) and the comparison
        # (bool) with its int8 result fit, else blocks of rows beside the int8 output, each counted in the segments of
        # the PyTorch allocator
        from tenex._memory_plan import device_fits
        from tenex._memory_plan import device_items
        # (the room read after the contiguous copy of the rows, which a plan before it would leave out; the tensors
        # placed as the allocator places them in its cache)
        arr = arr.contiguous()
        chunk = n if device_fits(_selection_sizes(n) + (n * T, n * T), arr.device) else \
            device_items(n, lambda r: (n * T,) + _selection_sizes(r) + (r * T, r * T), arr.device)
    else:
        chunk = n
    from tenex._memory_plan import record_pieces
    record_pieces("binarize.selection_chunks", n, chunk)
    if chunk >= n:
        return (arr > _quantile_thresholds_torch(arr, q)).to(torch.int8)
    out = torch.empty((n, T), dtype=torch.int8, device=arr.device)
    for i in range(0, n, chunk):
        blk = arr[i:i + chunk]
        out[i:i + chunk] = (blk > _quantile_thresholds_torch(blk, q)).to(torch.int8)
    return out


def _median_numpy(arr, **_):
    return (arr > _quantile_thresholds_numpy(arr, 0.5)).astype(np.int8)


def _median_torch(arr, **_):
    return _quantile_binarize_torch(arr, 0.5)      # linear-interp median


def _median_cupy(arr, **params):
    return _cupy_rows(arr, _median_torch, params)


def _quantile_numpy(arr, q=0.5, **_):
    q = _check_quantile(q)
    return (arr > _quantile_thresholds_numpy(arr, q)).astype(np.int8)


def _quantile_torch(arr, q=0.5, **_):
    return _quantile_binarize_torch(arr, _check_quantile(q))


def _quantile_cupy(arr, q=0.5, **params):
    return _cupy_rows(arr, _quantile_torch, dict(params, q=q))


# name -> {backend: impl, ..., 'doc': str}
_BINARIZERS = {
    'detection': {
        'numpy': _detection_numpy, 'torch': _detection_torch,
        'cupy': _detection_cupy,
        'doc': 'active where detected (x > 0); scBoolSeq zero-inflated rule',
    },
    'mean': {
        'numpy': _mean_numpy, 'torch': _mean_torch, 'cupy': _mean_cupy,
        'doc': 'active above the per-variable mean (x > mean_g)',
    },
    'median': {
        'numpy': _median_numpy, 'torch': _median_torch, 'cupy': _median_cupy,
        'doc': 'active above the per-variable median (x > median_g)',
    },
    'quantile': {
        'numpy': _quantile_numpy, 'torch': _quantile_torch,
        'cupy': _quantile_cupy,
        'doc': 'active above a per-variable quantile (x > Q_g(q), q default 0.5)',
    },
}

_BACKENDS = ('numpy', 'torch', 'cupy', 'cuda')


def available_binarizers() -> list:
    """Return the sorted list of registered binarization method names."""
    return sorted(_BINARIZERS)


def binarizer_doc(method: str) -> str:
    """Return the one-line description of a binarization method."""
    return _BINARIZERS[method.lower()]['doc']


def cupy_available() -> bool:
    """Return True when the CuPy backend can be imported."""
    try:
        import cupy  # noqa: F401
        return True
    except Exception:
        return False


# ── Backend helpers ───────────────────────────────────────────────────────────

def _fits_device(sizes, device: torch.device) -> bool:
    """Whether tensors of ``sizes`` bytes (one size or a tuple, allocated in this order and held at one time) fit the
    memory available on CUDA device ``device`` now, in the segments of the PyTorch allocator (reserved_bytes)."""
    from tenex._memory_plan import device_fits
    sizes = (sizes,) if isinstance(sizes, (int, np.integer)) else tuple(sizes)
    # (as the allocator places them in its cache: the plans read the room without emptying it)
    return device_fits(sizes, device)


def _torch_rows(a: torch.Tensor, fn, device: torch.device, params: dict, host_when_short: bool) -> torch.Tensor:
    """The (n, T) int8 states of the 'torch' backend: all rows at once when their float32 values on ``device`` and
    the work of the comparison (a mask and the int8 states, two bytes a value; the thresholds of 'mean', 'median'
    and 'quantile' plan their own work from the memory left) fit the memory available there, else blocks of rows
    that fit, written into one int8 result (on the host when host_when_short and the result does not fit the
    device). The states of a row depend on its values only, so the blocks give the same states."""
    n, T = a.shape
    resident = a.is_cuda and a.device == device and a.dtype == torch.float32

    # (the check of the values of a block (torch.aminmax) and the selection of 'median' and 'quantile' read a
    # contiguous block: the rows of a block of a matrix whose rows are not contiguous, a transposed matrix for example,
    # are copied once more on the device, one copy at a time)
    reordered = not a.is_contiguous()

    def blocks(rows):
        values = rows * T
        copied = () if resident else (values * a.element_size(),) + (() if a.dtype == torch.float32 else (4 * values,))
        return copied + ((4 * values,) if reordered else ()) + (values, values)

    # a block holds its values on the device (and their float32 copy), the mask and the states, and the work of the
    # threshold: the limb sums of every row of the block for 'mean' (_mean_block_sizes: one block of limbs for each
    # block of rows, so that the blocks of limbs do not grow with the capacity as the blocks of rows shrink) with the
    # float64 thresholds of the block, the selection of at least one row (_selection_sizes) and the states of the
    # block for 'median' and 'quantile'
    def work(rows):
        if fn is _mean_torch:
            return _mean_block_sizes(rows, T)
        return _selection_sizes(1) if fn in (_median_torch, _quantile_torch) else ()

    def thresholds(rows):
        return (8 * rows,) if fn is _mean_torch else ()

    def block(rows):
        if fn is _mean_torch:
            # (in the order of _mean_thresholds, which plans its blocks of limbs in the cache with the values of the
            # block held: the contiguous copy of a block of other strides, the limbs, then the comparison)
            values = rows * T
            copied = () if resident else (values * a.element_size(),) + (() if a.dtype == torch.float32
                                                                         else (4 * values,))
            return copied + ((4 * values,) if reordered else ()) + work(rows) + (8 * rows, values, values)
        return blocks(rows) + thresholds(rows) + work(rows) + ((rows * T,) if fn in (_median_torch, _quantile_torch)
                                                               else ())

    # (all rows at once when every tensor of the block of all rows fits, also for values already on the device: their
    # mask and states and the work of the threshold, as the allocator places them in its cache)
    from tenex._memory_plan import device_fits
    from tenex._memory_plan import record_pieces
    if device.type != 'cuda' or device_fits(block(n), device):
        record_pieces("binarize.row_blocks", n, n)
        values = to_device(a, device).float()           # (from another GPU through the host)
        _refuse_nonfinite(values, a)
        return fn(values, **params)
    from tenex._memory_plan import device_items
    from tenex._memory_plan import require_room
    on_device = not host_when_short or device_fits((n * T,) + block(1), device)
    from tenex._memory_plan import record_route
    record_route("binarize.result_on_device" if on_device else "binarize.result_on_host")
    # the least unit: the int8 states of all rows when they stay on the device, and the work of one row beside them
    require_room(f"the binarization of {n:,} rows of {T:,} values", [((n * T,) if on_device else ()) + block(1)],
                 device, detail=(" (the int8 states of every row on the device and the work of one row)"
                                 if on_device else " (the work of one row)"))
    out = torch.empty((n, T), dtype=torch.int8, device=device if on_device else 'cpu')
    # (the blocks beside the small tensors of a step: the smallest and the largest value of the block)
    rows = device_items(n, lambda r: (512, 512) + block(r), device)
    record_pieces("binarize.row_blocks", n, rows)
    from tenex._memory_plan import release_cache
    for start in range(0, n, rows):
        if start:
            # (the blocks were planned on the cache before the first one: the segments that the earlier blocks left
            # are released when a tensor of this block would split one of them and the rest would not fit)
            release_cache(device, sizes=(512, 512) + block(min(rows, n - start)))
        values = to_device(a[start:start + rows], device).float()
        low, high = torch.aminmax(_storage_order(values))
        if not bool(torch.isfinite(low) & torch.isfinite(high)):
            _refuse_nonfinite(values, a)        # the error of the whole data (it names the row of a)
        out[start:start + rows].copy_(fn(values, **params))
        del values
    return out


def _check_backend(backend) -> str:
    """The backend of binarize() in lower case: 'numpy', 'torch', 'cupy' or 'cuda' (TypeError for a value that is not
    a string, ValueError for another name)."""
    if not isinstance(backend, str):
        raise TypeError(f"backend must be 'numpy', 'torch', 'cupy' or 'cuda'; got {backend!r}")
    value = backend.lower()
    if value not in _BACKENDS:
        raise ValueError(f"unknown backend '{backend}'. available: {list(_BACKENDS)}")
    return value


# ── Dispatcher ────────────────────────────────────────────────────────────────

def _numpy_backend(backend) -> bool:
    return isinstance(backend, str) and backend.lower() == 'numpy'


def _torch_on_host(arr=None, method='detection', *, device=None, backend='numpy', **options) -> bool:
    """Whether a call of :func:`binarize` on the host runs on the intra-op pool of PyTorch: the torch backend (the numpy
    backend, the default on the host, does not)."""
    return isinstance(backend, str) and backend.lower() == 'torch'


def _on_cuda(arr=None, method='detection', *, device=None, backend='numpy', **options) -> bool:
    """Whether a call of :func:`binarize` uses a CUDA device, from its arguments (no CUDA state is read): a CUDA
    ``device``, or no device and a backend other than 'numpy' (the current CUDA device when a GPU is present)."""
    if device is None:
        return not _numpy_backend(backend)
    if isinstance(device, (bool, np.bool_)):
        return False                # the call raises its own error
    try:
        return torch.device(int(device) if isinstance(device, np.integer) else device).type == 'cuda'
    except (TypeError, ValueError, RuntimeError):
        return False                # the call raises its own error


@keeps_current_device(_on_cuda, host_pool=_torch_on_host)
@holding_gpus
@retries_out_of_memory
def binarize(arr, method: str = 'detection', *, device: torch.device = None, backend: str = 'numpy',
             quantile: float = 0.5, devices=None) -> tuple:
    """Binarize a continuous ``(n, T)`` matrix into a ``{0, 1}`` bin array.

    Parameters
    ----------
    arr       : (n, T) array of real numbers (NumPy, torch, CuPy, or a list),
                already aligned. Data of another shape (a 1-D series, a single
                number, also a Python number) or without a value (no gene or
                no time point) raises ValueError on every backend. A NaN or an infinite
                value raises ValueError ("data contains NaN or infinite values",
                as TransferEntropyEngine), and a finite value outside the
                float32 range (its nearest float32 is infinite; also a
                longdouble value beyond the float64 range) raises ValueError
                naming its row and its value. An integer or a fraction of a
                list is rounded once to its nearest float32 whatever its size
                (2**70 is binarized, 10**39 raises that ValueError). longdouble data, also
                longdouble values in a list, are rounded to float32 once, on every backend. A string, bytes or a complex
                number raises TypeError on every backend.
    method    : binarization algorithm name (see :func:`available_binarizers`).
    device    : target torch device, a device string ('cpu', 'cuda:1') or
                a CUDA index (default: the CPU for backend='numpy', else the
                current CUDA device when a GPU is present, else the CPU). A
                device that is neither the CPU nor a CUDA device ('meta'), a
                CUDA index that names no GPU of this host, or a CUDA device on
                a host without a GPU raises ValueError before any work, as for
                ``devices``.
    backend   : 'numpy' (default, on the host; the bins are then moved to
                ``device``), 'torch', 'cupy' or 'cuda'. 'cupy' needs the
                optional ``cupy`` package and a CUDA device, and 'cuda' (the
                CUDA binarization kernel of TENEX) a CUDA device.
    quantile  : the q of 'quantile' (default 0.5), a real number in [0, 1]
                with the type rule of ``kp``, checked for every method before
                any work.
    devices   : backend 'cuda' only: the GPUs that binarize blocks of rows when
                the result does not fit one GPU (GPU indices of this host,
                TypeError for another type, ValueError for an index that names
                no GPU or a repeated one). None: ``device`` alone.

    Returns
    -------
    bin_arr   : (n, T, 1) int8 torch.Tensor on ``device``, values in {0, 1}
                (backend 'cuda': on the host when the result does not fit the
                memory available on the device, see
                :func:`tenex.kernels.binarize_kernel.binarize_cuda`). The
                'torch' backend binarizes blocks of rows when the float32
                values of all rows and the work of the comparison do not fit
                the device; the states of a row depend on its values only.
    n_bins    : (n,) int32 torch.Tensor, the distinct states of each variable
                (1 or 2).
    bin_max   : int, the largest number of states of a variable (2 unless
                every variable is constant across all time points).
    n_bins_used : (n,) int32 torch.Tensor, the bins that each variable uses,
                the values of ``n_bins`` for binary data (the fourth output of
                the discretizers).

    Raises
    ------
    tenex._memory_plan.MemoryRefusal
                (a ValueError) before any work when the least unit of the call
                (the int8 states of every row on the device and the work of one
                row) does not fit the device, in the one wording "<what> needs
                N bytes of device memory (<the unit>), and M bytes are
                available on GPU d".
    tenex._memory_plan.MemoryRetryRefusal
                a MemoryRefusal and a torch.OutOfMemoryError (code that catches
                torch.OutOfMemoryError catches it), when the retries of the call
                ran out: an allocation failed, after another process took memory
                of the device or where the plans counted less than the call
                took, and no smaller share of the room is left to try. It
                carries the device (``device``), the least unit and its need
                (``need``) and the room of the device at the last attempt
                (``available``), in the same wording, and holds no other error
                as its context.
    """
    return _binarize(arr, method, device, backend, quantile, devices, False)


@keeps_current_device(_on_cuda, host_pool=_torch_on_host)
@holding_gpus
def _binarize_host_when_short(arr, method: str = 'detection', *, device: torch.device = None, backend: str = 'numpy',
                              quantile: float = 0.5, devices=None, host_when_short: bool = False) -> tuple:
    """:func:`binarize` whose result stays in host memory when it does not fit the memory available on a CUDA
    ``device`` (host_when_short=True; the TE engine then moves rows of it). The values are those of binarize."""
    return _binarize(arr, method, device, backend, quantile, devices, host_when_short)


def _binarize(arr, method, device, backend, quantile, devices, host_when_short) -> tuple:
    """The body of :func:`binarize` (see there); host_when_short as in :func:`_binarize_host_when_short`."""
    if not isinstance(method, str):
        raise TypeError(f"method must be the name of a binarization method (str); got {method!r}")
    key = method.lower()
    if key not in _BINARIZERS:
        raise ValueError(
            f"unknown binarization '{method}'. "
            f"available: {available_binarizers()}")
    given = device
    # a device string ('cpu', 'cuda', 'cuda:1') or a CUDA index, as torch.device reads it
    device = _parse_device(device)
    if device is not None:
        _check_device(device, given)
    resolved = _check_backend(backend)
    devices = _check_devices(devices)
    params = {'q': _check_quantile(quantile)}       # for every method, before any work
    _refuse_complex(arr)
    if isinstance(arr, (list, tuple, np.ndarray)):
        arr = _host_values(arr)
    _check_matrix(arr)
    if device is None:
        # the CPU for the numpy backend (no CUDA state is read), else the current CUDA device when a GPU is present
        cuda = resolved != 'numpy' and torch.cuda.is_available()
        device = torch.device('cuda' if cuda else 'cpu')

    if resolved in ('cupy', 'cuda') and device.type != 'cuda':
        raise ValueError(f"the {resolved} backend requires a CUDA device")
    from tenex._device_calls import hold_for_call
    # the call holds its GPUs before any device work: its device and, on the 'cuda' backend, the GPUs of devices
    # (its blocks run there), in one request
    gpus = [device] + list(devices or ()) if resolved == 'cuda' else [device]
    hold_for_call(gpus if device.type == 'cuda' else [])

    if resolved == 'cuda':
        from tenex.kernels.binarize_kernel import binarize_cuda
        bin2d = binarize_cuda(arr, method=key, device=device, devices=devices,
                              quantile=params['q'])       # (n, T) int8 torch
    elif resolved == 'numpy':
        fn = _BINARIZERS[key][resolved]
        a = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) \
            else np.asarray(arr)
        with np.errstate(over='ignore', invalid='ignore'):
            values = np.ascontiguousarray(a, dtype=np.float32)
        _refuse_nonfinite(values, a)
        bin2d = torch.from_numpy(np.ascontiguousarray(fn(values, **params)))
        if device.type != 'cuda' or not host_when_short or _fits_device(bin2d.nelement(), device):
            bin2d = bin2d.to(device)
    elif resolved == 'torch':
        fn = _BINARIZERS[key][resolved]
        # a list or tuple came through NumPy (float64 for Python floats, so a value outside the float32 range names
        # its row)
        a = arr if isinstance(arr, torch.Tensor) else torch.as_tensor(arr)
        bin2d = _torch_rows(a, fn, device, params, host_when_short)    # (n, T) int8
    else:  # cupy: the planned blocks of the torch backend on the memory of the array (no copy of an array of the GPU)
        import cupy as cp
        idx = device.index if device.index is not None else torch.cuda.current_device()
        # CuPy computes on the current device: the target device during the call, the device of the caller
        # afterwards.
        with torch.cuda.device(idx):
            if isinstance(arr, torch.Tensor):
                a = arr.detach()
            else:
                pointer = (arr.__cuda_array_interface__['data'][0]
                           if hasattr(arr, '__cuda_array_interface__') else 0)
                # the GPU of the memory of the array, from the attributes of its pointer (any object of the CUDA
                # array interface); an array of another GPU comes through the host
                if pointer and cp.cuda.runtime.pointerGetAttributes(pointer).device != idx:
                    arr = cp.asnumpy(cp.asarray(arr))
                a = torch.from_numpy(arr) if isinstance(arr, np.ndarray) else torch.as_tensor(arr)
            # the blocks of rows of the torch backend: planned in the segments of the PyTorch allocator, with the
            # refusal of the least unit before any work (the values of a block go to the device as float32 there)
            bin2d = _torch_rows(a, _BINARIZERS[key]['torch'], device, params, host_when_short)

    bin_arr = bin2d.unsqueeze(2)                              # (n, T, 1)

    # Distinct states per variable without a dense remap (GEMM-B2 reads the raw
    # {0, 1} indicators): for binary data this is 1 if constant, else 2.
    flat = bin_arr.reshape(bin_arr.shape[0], -1)
    n_bins_used = (flat.amax(1) - flat.amin(1) + 1).to(torch.int32)
    bin_max = int(n_bins_used.max().item())
    return bin_arr, n_bins_used.clone(), bin_max, n_bins_used
