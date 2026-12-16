"""Shared device-native result helpers for zero-copy GPU interoperability."""

from __future__ import annotations

import numpy as np
import torch

from tenex._dtype import FLOAT_DTYPES, host_array, host_indices, output_precision


def tensor_to_cupy(tensor: torch.Tensor):
    """Zero-copy CuPy view of a CUDA torch tensor via DLPack."""
    if not tensor.is_cuda:
        raise ValueError("to_cupy() requires a CUDA-resident tensor; this result is on CPU")
    import cupy

    if tensor.layout == torch.sparse_csr:
        from cupyx.scipy.sparse import csr_matrix

        return csr_matrix(
            (
                cupy.from_dlpack(tensor.values()),
                cupy.from_dlpack(tensor.col_indices()),
                cupy.from_dlpack(tensor.crow_indices()),
            ),
            shape=tuple(tensor.shape),
        )
    return cupy.from_dlpack(tensor.detach().contiguous())


def ensure_tensor(value, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    """Wrap an array or tensor as a ``torch.Tensor`` without unnecessary copies."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        out = value.detach()
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype=dtype)
        if device is not None and out.device != device:
            out = out.to(device=device)
        return out
    arr = np.asarray(value)
    if not arr.flags.writeable:
        arr = arr.copy()
    if arr.dtype == np.uint16:
        # torch.uint16 exists from PyTorch 2.3; older versions take the values as int32
        uint16 = getattr(torch, "uint16", None)
        t = (torch.from_numpy(arr.view(np.int16)).view(uint16) if uint16 is not None
             else torch.from_numpy(arr.astype(np.int32)))
    else:
        t = torch.from_numpy(arr)
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    if device is not None and t.device != device:
        t = t.to(device=device)
    return t


def export_tensor(value, *, dtype=None, index_dtype=None):
    """Export a tensor or array to NumPy with optional precision / index-width casting."""
    if value is None:
        return None
    if index_dtype is not None:
        return host_indices(value, index_dtype)
    return host_array(value, output_precision(dtype))


def cast_tensor(tensor: torch.Tensor | None, dtype) -> torch.Tensor | None:
    if tensor is None or dtype is None:
        return tensor
    precision = output_precision(dtype)
    return tensor.to(dtype=FLOAT_DTYPES[precision]) if tensor.is_floating_point() else tensor
