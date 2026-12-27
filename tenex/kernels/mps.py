"""Apple silicon HTE dispatch and the staged PyTorch implementation."""

from functools import lru_cache
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from tenex.kernels import TEKernel


_THREADS = 128
_BIN_TYPES = {torch.int8: "char", torch.uint8: "uchar", torch.int16: "short", torch.int32: "int"}


def supports_native(binning, binary, binning_backend, binarization_backend):
    if binning_backend != "auto" or binarization_backend is not None:
        return False
    if binary is not None:
        return isinstance(binary, str) and binary.lower() in {"detection", "median", "quantile"}
    return isinstance(binning, str) and binning.lower().replace("_", "-") in {"fsbw-l", "default"}


def require_mps():
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        raise RuntimeError("device='mps' requires Apple silicon and a native arm64 Python on macOS")
    if not torch.backends.mps.is_available():
        raise RuntimeError("device='mps' requires an available Metal GPU")


def _terms(observations):
    """f(n) = n log2(n) / N in units of 2^-57 bits. f(0) = f(1) = 0.

    For N < 2^31 each of the four partition sums is at most log2(N) < 31.
    Any partial sum has at most two positive and two negative partitions,
    so its magnitude is below 62 * 2^57, within signed 64 bits. Chunk the
    float64 construction to bound temporary space independently of N.
    """
    if not 0 < observations < 2**31:
        raise ValueError("Metal histograms require 1 to 2^31 - 1 lag pairs")
    table = np.zeros(observations + 1, dtype=np.int64)
    for first in range(2, observations + 1, 1 << 18):
        end = min(first + (1 << 18), observations + 1)
        n = np.arange(first, end, dtype=np.float64)
        table[first:end] = np.rint(n * np.log2(n) * ((1 << 57) / observations))
    return torch.from_numpy(table)


def _buckets(counts, indices):
    """Bound scratch by the local maximum. Constant rows always have zero TE."""
    selected = indices[counts[indices] > 1]
    sizes = counts[selected]
    low = 1
    while low < 255:
        high = min(2 * low, 255)
        rows = selected[(sizes > low) & (sizes <= high)]
        if rows.size:
            yield int(counts[rows].max()), torch.from_numpy(rows.astype(np.int32))
        low = high


def _plan(cells, pairs, room):
    # Threadgroup tables use at most 16 KiB plus a 1 KiB reduction buffer.
    # Beyond that the very same arithmetic runs in bounded device scratch.
    local = 512 if cells <= 512 else 4096 if cells <= 4096 else 0
    batch = min(pairs, (2**31 - 1) // _THREADS)
    if not local:
        if room < 4 * cells:
            raise ValueError(f"Metal needs {4 * cells} bytes of scratch for one pair, budget is {room}")
        batch = min(batch, room // (4 * cells))
    return local, batch


@lru_cache(maxsize=None)
def _shader(dtype, local):
    if not callable(getattr(torch.mps, "compile_shader", None)):
        raise RuntimeError("backend='torch' on Metal requires torch.mps.compile_shader")
    path = Path(__file__).resolve().parents[1] / "csrc" / "histogram_te.metal"
    defines = (f"#define TNX_BIN {_BIN_TYPES[dtype]}\n#define TNX_THREADS {_THREADS}\n"
               f"#define TNX_LOCAL {local}\n")
    return torch.mps.compile_shader(defines + path.read_text(encoding="utf-8"))


class MPSKernel(TEKernel):
    """Host-prepared bins, fused counting and scoring on the Apple GPU."""

    name = "MTL-HTE-MPS"
    auto_selectable = False
    is_matrix_kernel = True

    def supports(self, b_max, on_cuda, smem_optin, smem_bytes, n_per_var, source_filter):
        return not on_cuda and 1 <= b_max <= 255

    def compute_matrix(self, data, n_vars, tau, device, *, n_per_var, source_indices=None):
        """Return an MPS tensor in public [source, target] order."""
        if torch.device(device).type != "mps":
            raise ValueError("Metal requires device='mps'")
        require_mps()
        if (data.device.type != "cpu" or data.dtype not in _BIN_TYPES or data.ndim != 3
                or data.shape[0] != n_vars or not 1 <= tau < data.shape[1] or not data.shape[2]):
            raise ValueError("Metal needs integer host bins (variables, time, components) and 1 <= tau < time")
        counts = n_per_var.numpy()
        if (counts.shape != (n_vars,) or counts.dtype.kind not in "iu"
                or np.any(counts < 1) or np.any(counts > 255)):
            raise ValueError("Metal supports 1 to 255 bins per variable. Set bin_max_fix to limit the bins.")
        values = data.numpy()
        if np.any(values.min(axis=(1, 2)) < 0) or np.any(values.max(axis=(1, 2)) >= counts):
            raise ValueError("Metal bin value is outside its declared range")
        rows = np.arange(n_vars)
        src = rows if source_indices is None else np.asarray(source_indices)
        if (src.ndim != 1 or src.dtype.kind not in "iu" or np.any(src < 0) or np.any(src >= n_vars)
                or len(np.unique(src)) != len(src)):
            raise ValueError("Metal requires distinct source indices in range")
        samples = data.shape[1] * data.shape[2]
        lag = tau * data.shape[2]
        terms = _terms(samples - lag).to(device)
        bins = data.contiguous().to(device)
        sizes = n_per_var.contiguous().to(device=device, dtype=torch.int32)
        scores = torch.zeros((n_vars, n_vars), dtype=torch.float32, device=device)
        targets = [(b, idx.to(device)) for b, idx in _buckets(counts, rows)]
        sources = targets if source_indices is None else [(b, idx.to(device)) for b, idx in _buckets(counts, src)]
        room = torch.mps.recommended_max_memory() // 32
        scratch = torch.empty(1, dtype=torch.int32, device=device)
        for bs, source in sources:
            for bt, target in targets:
                pairs = len(source) * len(target)
                cells = bt * bt * bs
                local, batch = _plan(cells, pairs, room)
                if not local and scratch.numel() < batch * cells:
                    scratch = torch.empty(batch * cells, dtype=torch.int32, device=device)
                lib = _shader(bins.dtype, local)
                for offset in range(0, pairs, batch):
                    groups = min(batch, pairs - offset)
                    lib.tenex_hte(scores, bins, sizes, source, target, terms, scratch,
                                  n_vars, samples, lag, len(target), offset, cells,
                                  threads=groups * _THREADS, group_size=_THREADS)
        return scores

    def compute_single_gpu(self, bin_arrs, pairs, b_max, n_per_var, tau, batch_size, device, **kwargs):
        raise NotImplementedError("Metal computes a score matrix. Use HistogramTE with device='mps'.")
