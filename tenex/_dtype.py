"""Precision selection shared by the Python interfaces."""

import numpy as np
import torch


FLOAT_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_ALIASES = {
    "float16": "float16", "half": "float16",
    "float32": "float32", "single": "float32",
    "float64": "float64", "double": "float64",
}
INDEX_DTYPES = ("auto", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
_KINDS = {"float": "f", "int": "iu"}


def resolve_dtype(value, *, name, allowed, kind="float"):
    """The canonical name ("float32", "int16", ..., or "auto") of the dtype argument ``name``, checked against
    ``allowed`` (canonical names). Every dtype-taking argument of the package resolves through this function.

    Accepted forms of ``value``
      - a string: a canonical name; for kind="float" also the NumPy names half, single and double; for
        kind="int" also any NumPy name of an integer type ("i4", "long"); "auto" when allowed.
        Case and surrounding spaces are ignored. "float" is refused as ambiguous (torch.float is float32, the NumPy
        float is float64);
      - a NumPy dtype or scalar type (np.dtype("float32"), np.float32), which includes the CuPy dtypes
        (cupy.float32 is numpy.float32: CuPy is never imported);
      - a PyTorch dtype (torch.float32, torch.double, torch.int16);
      - the Python type float (float64) or, for kind="int", int (int64).
    kind is "float" or "int"; a bool dtype is refused for both.

    Raises ValueError("{name} must be one of {allowed}; got {value!r} ...") for any other value or a dtype outside
    ``allowed``."""
    if kind not in _KINDS:
        raise ValueError(f"kind must be 'float' or 'int'; got {kind!r}")
    allowed = tuple(allowed)
    if isinstance(value, str) and kind == "float" and value.strip().lower() == "float":
        raise ValueError(f"{name}='float' is ambiguous (torch.float is float32, the NumPy float is float64); use "
                         "'float64' or 'float32'")
    level = _canonical(value, kind)
    if level is None or level not in allowed:
        found = "" if level is None or level == value else f" ({level})"
        raise ValueError(f"{name} must be one of {', '.join(allowed)}; got {value!r}{found}. Give a name such as "
                         f"{allowed[-1]!r}, or a NumPy, PyTorch or CuPy dtype.")
    return level


def _canonical(value, kind):
    """The canonical name of ``value`` for ``kind``, or None when it names no dtype of that kind."""
    if isinstance(value, str):
        key = value.strip().lower()
        if key == "auto":
            return "auto"
        if kind == "float":
            return _ALIASES.get(key)
        try:
            dtype = np.dtype(key)
        except (TypeError, ValueError, SyntaxError):
            return None
    elif isinstance(value, torch.dtype):
        try:
            dtype = np.dtype(str(value).removeprefix("torch."))
        except TypeError:                   # (bfloat16, the float8 and quantized types: no NumPy name)
            return None
    elif value is float or value is int or isinstance(value, np.dtype) or (
            isinstance(value, type) and issubclass(value, np.generic)):
        dtype = np.dtype(value)
    else:
        return None                         # (None included: np.dtype(None) would be float64)
    return dtype.name if dtype.kind in _KINDS[kind] else None


def output_precision(value):
    """The output_dtype argument of to_numpy: None (keep each array as stored) or a float dtype (resolve_dtype)."""
    return None if value is None else resolve_dtype(value, name="output_dtype", allowed=tuple(FLOAT_DTYPES))


def host_array(value, precision=None):
    """Export arrays without changing their original storage or casting exact values."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach()
        if precision is not None and value.is_floating_point():
            if value.device.type == "mps" and precision == "float64":
                value = value.cpu()
            value = value.to(dtype=FLOAT_DTYPES[precision])
        return value.cpu().numpy()
    value = np.asarray(value)
    if precision is not None and value.dtype.kind == "f":
        return value.astype(precision, copy=False)
    return value


def host_indices(value, dtype):
    """Export existing integer indices with a checked conversion."""
    value = host_array(value)
    if value is None or dtype is None:
        return value
    if value.dtype.kind not in "iu":
        raise TypeError("indices must be an integer array")
    low, high = (int(value.min()), int(value.max())) if value.size else (0, 0)
    level = resolve_dtype(dtype, name="index_dtype", allowed=INDEX_DTYPES, kind="int")
    if level == "auto":
        candidates = (np.uint8, np.uint16, np.uint32, np.uint64) if low >= 0 else (
            np.int8, np.int16, np.int32, np.int64)
        for candidate in candidates:
            info = np.iinfo(candidate)
            if info.min <= low and high <= info.max:
                return value.astype(candidate, copy=False)
        level = "int64"
    target = np.dtype(level)
    info = np.iinfo(target)
    if low < info.min or high > info.max:
        raise ValueError(f"index_dtype {target} cannot hold values in [{low}, {high}]")
    return value.astype(target, copy=False)
