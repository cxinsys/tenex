"""
Data loading utilities for TENEX.
Drop-in replacement for fasttenet.utils / mate.utils. load_exp_data, load_time_data and get_device_list follow
fasttenet.utils of FastTENET (BSD-3-Clause, Copyright (c) 2024, Complex Intelligent Systems Lab.;
THIRD_PARTY_NOTICES entry 13).
"""


import hashlib
import os
import os.path as osp
import threading
import time

import numpy as np
import torch

from tenex import _hooks

# A parsed text file is kept in a cache file, so that a later load skips the parsing. A cache file holds
# arrays written one after another with numpy.save: the record of the source file (_source_record), then the
# parsed arrays. No array needs pickle.
_CACHE_SUFFIX = '.tenex_cache'
_CACHE_LAYOUT = 1
# FAT stores modification times in steps of 2 s, the coarsest step of the common file systems. A cache file
# is written only for a source file whose time stamps were older than this step when the load began, so that
# every later change of the source file gets a time stamp that differs from the recorded one.
_TIME_STAMP_STEP_NS = 2_000_000_000
_clock_ns = time.time_ns


def _source_record(path) -> np.ndarray:
    """Cache layout, size in bytes, modification time and status change time (ns) of a source file."""
    status = os.stat(path)
    return np.array([_CACHE_LAYOUT, status.st_size, status.st_mtime_ns, status.st_ctime_ns], dtype=np.int64)


def cache_root() -> str:
    """The cache folder of TENEX: ``$XDG_CACHE_HOME/tenex``, or ``~/.cache/tenex`` when XDG_CACHE_HOME is unset or not
    an absolute path (the XDG base directory rule). The parse cache of load_scrna and the GEMM-path cache of the
    Gaussian TE (its gaussian_te folder) sit there. The private hook ``cache_dir`` (tenex._hooks) names another
    folder for the tests."""
    root = _hooks.get('cache_dir')
    if root:
        return root
    base = os.environ.get('XDG_CACHE_HOME', '')
    if not osp.isabs(base):
        base = osp.join(osp.expanduser('~'), '.cache')
    return osp.join(base, 'tenex')


def _cache_paths(path, kind: str):
    """The cache file beside a source file and the one in the cache folder of the user.

    The second one serves a source file whose folder cannot be written. Its name comes from the resolved
    absolute path of the source file, so that equal relative names in two folders never share a cache file.
    """
    source = osp.realpath(path)
    root = cache_root()
    key = hashlib.md5(os.fsencode(source), usedforsecurity=False).hexdigest()
    return f'{source}.{kind}{_CACHE_SUFFIX}', osp.join(root, f'{key}.{kind}{_CACHE_SUFFIX}')


def _read_cache(cache_path: str, record: np.ndarray, count: int):
    """The arrays of a cache file, or None when the file is absent, cannot be read or does not carry the
    record of the source file as it is now."""
    try:
        with open(cache_path, 'rb') as handle:
            stored = np.load(handle, allow_pickle=False)
            if not (isinstance(stored, np.ndarray) and stored.dtype == record.dtype
                    and np.array_equal(stored, record)):
                return None
            return tuple(np.load(handle, allow_pickle=False) for _ in range(count))
    except Exception:
        # whatever makes a cache file unreadable, the source file is parsed again
        return None


def _write_cache(cache_path: str, record: np.ndarray, arrays) -> bool:
    """Write a cache file through a temporary file in its folder. A failure leaves no cache file."""
    temporary = f'{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp'
    try:
        os.makedirs(osp.dirname(cache_path), exist_ok=True)
        with open(temporary, 'wb') as handle:
            for array in (record, *arrays):
                np.save(handle, array, allow_pickle=False)
        os.replace(temporary, cache_path)
        return True
    except (OSError, ValueError):
        try:
            os.remove(temporary)
        except OSError:
            pass
        return False


def _load_through_cache(path, kind: str, parse, count: int):
    """The ``count`` arrays that ``parse()`` reads from a source file, from a cache file when one belongs to
    the file.

    A cache file is used only when it records the size, the modification time and the status change time
    that the source file has now. Otherwise the source file is parsed, and the cache file is written again
    when the source file did not change during the parsing and its time stamps are older than
    ``_TIME_STAMP_STEP_NS``. The cache file sits beside the source file, or in the cache folder of the user
    (``cache_root``: ``$XDG_CACHE_HOME/tenex`` or ``~/.cache/tenex``) when that folder cannot be written. A cache file that cannot be written is skipped.
    """
    started = _clock_ns()
    record = _source_record(path)
    beside, fallback = _cache_paths(path, kind)
    for cache_path in (beside, fallback):
        arrays = _read_cache(cache_path, record, count)
        if arrays is not None:
            return arrays
    arrays = tuple(parse())
    settled = started - int(record[2:].max()) > _TIME_STAMP_STEP_NS
    if settled and np.array_equal(_source_record(path), record):
        if not (os.access(osp.dirname(beside), os.W_OK) and _write_cache(beside, record, arrays)):
            _write_cache(fallback, record, arrays)
    return arrays


def load_exp_data(dpath: str):
    """
    Load raw expression matrix (NOT pseudotime-aligned).

    The parsed CSV is kept in a cache file beside it (``<file name>.expression.tenex_cache``), or in the cache
    folder of the user (``cache_root``) when the folder of the CSV cannot be written. A later call loads the cache file only when the size, the
    modification time and the status change time of the CSV equal the recorded ones. A CSV that was
    rewritten is parsed again.

    The returned array is **raw** (not sorted by pseudotime). Pass it to
    ``TransferEntropyEngine(exp_data=..., trajectory=..., branch=...)`` which handles
    alignment internally, or call ``align_data()`` explicitly.

    Returns
    -------
    node_name : (n_genes,) str array
    exp_data  : (n_genes, n_cells) float32 array  (raw, unaligned)
    """
    def parse():
        raw       = np.loadtxt(dpath, delimiter=',', dtype=str)
        node_name = raw[0, 1:].copy()                  # a copy, so that the text of the whole file is freed
        exp_data  = raw[1:, 1:].T.astype(np.float32)   # (n_genes, n_cells)
        return node_name, exp_data

    node_name, exp_data = _load_through_cache(dpath, 'expression', parse, 2)
    return node_name, exp_data


def load_time_data(dpath: str, dtype=np.float32) -> np.ndarray:
    """Load a text file with one value for each cell (pseudotime, branch labels, total counts).

    The parsed values are kept in a cache file with the rules of ``load_exp_data``. Its name carries the
    dtype (``<file name>.float32.tenex_cache``), so the same file can be loaded with two dtypes.
    """
    return _load_with_npy_cache(dpath, dtype)


def _load_with_npy_cache(dpath: str, dtype=np.float32) -> np.ndarray:
    """Load a 1-D text file through a cache file whose name carries the dtype."""
    return _load_through_cache(dpath, np.dtype(dtype).name, lambda: (np.loadtxt(dpath, dtype=dtype),), 1)[0]


def get_device_list() -> list[int]:
    return list(range(torch.cuda.device_count()))
