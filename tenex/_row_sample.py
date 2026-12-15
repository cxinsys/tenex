"""Deterministic samples of rows: the rows with the smallest SplitMix64 keys of their indices.

The keys are integer arithmetic of the row index alone (modulo 2^64), so a sample depends on the number of rows and the
size of the sample only: not on the version of NumPy, the host or the order of the calls. The rows of the multivariate
histogram TE (bin cuts, summaries, PCA) and of the multivariate Gaussian TE (PCA) are drawn this way.
"""

from functools import lru_cache

import numpy as np
import torch

# rows whose keys are taken at a time (the memory of a sample stays O(chunk + size))
SAMPLE_CHUNK = 1 << 20


def row_keys(start, stop):
    """SplitMix64 of the row indices [start, stop): (index + 1) times the golden-ratio odd constant 0x9E3779B97F4A7C15,
    then the mixing function of SplitMix64, all modulo 2^64 (numpy.uint64). Both steps are bijections of the 64-bit
    integers, so distinct rows have distinct keys. In place on one array and one scratch array."""
    z = np.arange(start + 1, stop + 1, dtype=np.uint64)
    t = np.empty_like(z)
    with np.errstate(over="ignore"):
        z *= np.uint64(0x9E3779B97F4A7C15)
        np.right_shift(z, np.uint64(30), out=t)
        z ^= t
        z *= np.uint64(0xBF58476D1CE4E5B9)
        np.right_shift(z, np.uint64(27), out=t)
        z ^= t
        z *= np.uint64(0x94D049BB133111EB)
        np.right_shift(z, np.uint64(31), out=t)
        z ^= t
    return z


@lru_cache(maxsize=16)
def sample_rows(total_rows, size):
    """The sorted rows of a sample of at most `size` of the rows 0 .. total_rows - 1 (CPU int64 tensor, shared by the
    calls with the same arguments; not to be modified): all rows when there are at most `size`, else the `size` rows
    with the smallest keys (row_keys). The keys are taken in chunks of SAMPLE_CHUNK rows; once `size` keys are held,
    a chunk keeps only its keys below the largest of them (the keys are distinct, so no other key can enter the sample)
    and a bounded selection (argpartition) takes the `size` smallest of those and the held ones: O(total_rows) time and
    O(SAMPLE_CHUNK + size) memory."""
    total_rows, size = int(total_rows), int(size)
    if total_rows < 0 or size < 1:
        raise ValueError("a sample takes a nonnegative number of rows and a positive size")
    if total_rows <= size:
        # NumPy on the calling thread: the CPU kernels of PyTorch run on the OpenMP threads of ATen, which a child of
        # os.fork() cannot use after its parent ran a parallel region
        return torch.from_numpy(np.arange(total_rows, dtype=np.int64))
    best_keys = np.empty(0, dtype=np.uint64)
    best_rows = np.empty(0, dtype=np.int64)
    limit = None                        # the largest held key once `size` keys are held
    for start in range(0, total_rows, SAMPLE_CHUNK):
        stop = min(total_rows, start + SAMPLE_CHUNK)
        keys = row_keys(start, stop)
        if limit is None:
            rows = np.arange(start, stop, dtype=np.int64)
        else:
            rows = np.flatnonzero(keys < limit)
            keys = keys[rows]
            rows += start
        if len(rows) == 0:
            continue
        keys = np.concatenate([best_keys, keys])
        rows = np.concatenate([best_rows, rows])
        if len(keys) > size:
            keep = np.argpartition(keys, size - 1)[:size]
            keys, rows = keys[keep], rows[keep]
        best_keys, best_rows = keys, rows
        if len(best_keys) == size:
            limit = best_keys.max()
    return torch.from_numpy(np.sort(best_rows))
