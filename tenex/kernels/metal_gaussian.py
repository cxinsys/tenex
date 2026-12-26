"""Source-by-target moments for the native Gaussian estimator on Apple Silicon."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=1)
def _program():
    return torch.mps.compile_shader((Path(__file__).resolve().parents[1] / "csrc/moments.metal").read_text())


class MetalMoments:
    """Synchronous callback. All host views are borrowed for one call only."""

    def __init__(self, max_bytes=None):
        self.max_bytes = max_bytes

    def __call__(self, x, y, out):
        rows, n = x.shape
        cols = len(y)
        room = torch.mps.recommended_max_memory() - torch.mps.current_allocated_memory()
        if self.max_bytes is not None:
            room = min(room, self.max_bytes)
        # Keep the operands and product within the budget and uint32 indexing.
        # Limit the number of pair-samples in a dispatch to avoid long command buffers.
        if n >= 2**31 or room < 8 * (2 * n + 1):
            raise ValueError("Metal Gaussian moments need room for two rows and their product")
        nr, nc = rows, cols
        while (8 * ((nr + nc) * n + nr * nc) > room or
               nr * nc * n > max(n, 1 << 27)):
            if nr >= nc:
                nr = (nr + 1) // 2
            else:
                nc = (nc + 1) // 2
        for j in range(0, cols, nc):
            # Adjacent SIMD lanes consume adjacent targets at each sample.
            b = y[j:j+nc].view(torch.int64).T.contiguous().to("mps")
            for i in range(0, rows, nr):
                a = x[i:i+nr].view(torch.int64).to("mps")
                c = torch.empty((len(a), b.shape[1]), device="mps", dtype=torch.int64)
                _program().moments(a, b, c, n, b.shape[1], threads=c.numel())
                dest = out[i:i+nr, j:j+nc].numpy()
                np.divide(c.cpu().numpy().view(np.float64), n, out=dest)
                del a, c
            del b
