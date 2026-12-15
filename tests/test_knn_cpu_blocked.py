"""The blocked CPU k-nearest-neighbor scan against the row scan it replaced.

``knn`` on the CPU (below 8,192 points, or with the test hook knn_search = scan)
evaluates the pairs of a block of queries and a block of points
with vector kernels (AVX-512, AVX2 or scalar, chosen at run time; the test hook ``knn_isa``
requests one), one pair per lane with the operations of the row scan, and evaluates
the pairs that scikit-learn's chunk layout accumulates in another order (small-matrix
kernel, split accumulators at the end of a large last chunk) with the row-scan
formula. The diagnostic binding ``knn_cpu_rowwise`` keeps the row scan (every row
against every point). Both must agree bit for bit for every shape, reference setting,
thread count and instruction set.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import child_hooks

tp = pytest.importorskip("tenex.pseudotime")


@pytest.fixture(scope="module")
def native():
    from tenex.pseudotime._ext import ext

    return ext()


def _data(n, d, dtype, seed, duplicates=True):
    rng = np.random.default_rng(seed)
    n_base = n - n // 10 if duplicates else n
    s = np.sort(rng.uniform(0, 1, n_base))
    base = np.stack([s, np.sin(6 * s), s ** 2, np.cos(3 * s)], 1) @ rng.normal(size=(4, d))
    base = base + rng.normal(scale=0.05, size=(n_base, d))
    x = np.concatenate([base, base[rng.choice(n_base, n - n_base)]]) if duplicates else base
    return torch.from_numpy(np.ascontiguousarray(x[rng.permutation(n)].astype(dtype)))


def _args(x, kernel=0, metric=0, chunk=256, on_y=False, threads=1, k=16):
    k = min(k, x.shape[0])
    return (x, k, min(k, 15), k + 17, kernel, on_y, threads, chunk, 1, metric)


def _assert_same(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.numpy().tobytes() == b.numpy().tobytes()


# Shapes around the chunk tails (last chunk above 192 rows with 4/2/1-row tails), the
# small-matrix kernel (tiny chunks), several K panels (d > 384) and tiny inputs.
SHAPES = [(30, 50), (40, 2), (455, 50), (515, 50), (771, 33), (1000, 16), (1300, 400),
          (900, 800), (300, 1), (2000, 10)]


@pytest.mark.parametrize("n,d", SHAPES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("chunk", [256, 30, 1000])
def test_blocked_scan_equals_row_scan(native, n, d, dtype, chunk):
    x = _data(n, d, dtype, seed=n + d + chunk)
    for kernel in (0, 1):                       # SkylakeX and Haswell ddot families
        args = _args(x, kernel=kernel, chunk=chunk)
        _assert_same(native.knn(*args), native.knn_cpu_rowwise(*args))
    args = _args(x, metric=1, chunk=chunk)      # tree distance
    _assert_same(native.knn(*args), native.knn_cpu_rowwise(*args))
    if chunk == 256:
        for on_y, threads in ((True, 1), (True, 3), (False, 3)):
            args = _args(x, chunk=chunk, on_y=on_y, threads=threads)
            _assert_same(native.knn(*args), native.knn_cpu_rowwise(*args))


def test_rows_without_ties(native):
    x = _data(1100, 24, np.float64, seed=5, duplicates=False)
    args = _args(x)
    out = native.knn(*args)
    assert int(out[3][1]) == 0
    _assert_same(out, native.knn_cpu_rowwise(*args))


def test_thread_count_does_not_change_neighbors(native):
    x = _data(2600, 50, np.float32, seed=11)
    previous = torch.get_num_threads()
    results = []
    try:
        for threads in (1, 2, 3, 4):
            torch.set_num_threads(threads)
            results.append(native.knn(*_args(x)))
    finally:
        torch.set_num_threads(previous)
    for other in results[1:]:
        _assert_same(results[0], other)


_ISA_SCRIPT = r"""
import hashlib, json, sys
import numpy as np, torch
from tenex.pseudotime._ext import ext
m = ext()
rng = np.random.default_rng(3)
h = hashlib.sha256()
for n, d, dtype, chunk in ((515, 50, np.float64, 256), (455, 33, np.float32, 256),
                           (700, 400, np.float64, 100), (60, 40, np.float64, 30)):
    x = rng.normal(size=(n, d)).astype(dtype)
    x[n // 2:] = x[: n - n // 2]
    for kernel, metric in ((0, 0), (1, 0), (0, 1)):
        k = 16
        out = m.knn(torch.from_numpy(x), k, 15, k + 17, kernel, False, 1, chunk, 1, metric)
        for t in out:
            h.update(t.numpy().tobytes())
print(json.dumps({"isa": m.knn_cpu_isa(), "digest": h.hexdigest()}))
"""


def test_instruction_sets_agree():
    digests = {}
    for isa in ("scalar", "avx2", "avx512"):
        run = child_hooks.run(_ISA_SCRIPT, hooks=dict(knn_isa=isa), timeout=900)
        if run.returncode != 0:
            # an instruction set this CPU or build does not have is refused, not replaced
            assert "knn_isa" in run.stderr, run.stderr
            continue
        record = json.loads(run.stdout.strip().splitlines()[-1])
        assert record["isa"] == isa
        digests[isa] = record["digest"]
    assert "scalar" in digests
    assert len(set(digests.values())) == 1, digests


# ---- certified search ---------------------------------------------------------------------
# From 8,192 points on, the CPU kNN scores only the points that a box bound of a k-d tree
# and a binary32 pre-score bound do not rule out, and scans every point only for rows that
# the bounds never certify (pseudotime.cpp, knn_cpu_certified_impl). The test hook
# knn_search = scan | certified forces a path (it changes no output); both must agree
# bit for bit, ties and the replayed heaps of tied rows included, for every thread count.
CERTIFIED = [(3000, 50, np.float32, 0, 0, 256, False, 16, True),
             (2500, 20, np.float64, 1, 0, 256, False, 16, True),
             (4000, 2, np.float32, 0, 1, 256, False, 16, True),
             (1500, 400, np.float32, 0, 0, 100, False, 16, False),
             (3000, 50, np.float32, 0, 0, 64, True, 31, False),
             (2048, 8, np.float64, 0, 2, 1000, False, 5, True)]


@pytest.mark.parametrize("n,d,dtype,metric,kernel,chunk,on_y,k,duplicates", CERTIFIED)
def test_certified_search_equals_scan(native, hooks, n, d, dtype, metric, kernel, chunk, on_y, k,
                                      duplicates):
    x = _data(n, d, dtype, seed=n + d + k, duplicates=duplicates)
    args = _args(x, kernel=kernel, metric=metric, chunk=chunk, on_y=on_y, threads=3 if on_y else 1, k=k)
    hooks(knn_search="scan")
    full = native.knn(*args)
    hooks(knn_search="certified")
    previous = torch.get_num_threads()
    try:
        for threads in (1, 3):
            torch.set_num_threads(threads)
            _assert_same(full, native.knn(*args))
    finally:
        torch.set_num_threads(previous)


# The certified search pre-scores pairs in binary32 and forms the exact value only where
# a rigorous bound of the binary32 rounding cannot rule the pair out. Large coordinates
# with cancellation, float64 coordinates beyond the binary32 range, subnormal binary32
# values and flush-to-zero (both paths on one thread under the same mode) must not change
# a bit.
BINARY32_CASES = [(np.float32, 1e6, 1e-2), (np.float64, 1e6, 1e-2), (np.float32, 1e3, 1.0),
                  (np.float32, 0.0, 1e15), (np.float64, 1e30, 1e20), (np.float64, 0.0, 1e40),
                  (np.float32, 0.0, 1e-19), (np.float32, 0.0, 1e-40), (np.float64, 0.0, 1e-160)]


@pytest.mark.slow
@pytest.mark.parametrize("dtype,offset,scale", BINARY32_CASES)
@pytest.mark.parametrize("flush", [False, True])
def test_certified_search_binary32_extremes(native, hooks, dtype, offset, scale, flush):
    base = _data(2500, 30, np.float64, seed=7).numpy()
    x = torch.from_numpy(np.ascontiguousarray((offset + scale * base).astype(dtype)))
    args = _args(x)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.set_flush_denormal(flush)
        hooks(knn_search="scan")
        full = native.knn(*args)
        hooks(knn_search="certified")
        _assert_same(full, native.knn(*args))
    finally:
        torch.set_flush_denormal(False)
        torch.set_num_threads(previous)


_CERTIFIED_ISA_SCRIPT = r"""
import hashlib, json
import numpy as np, torch
from tenex.pseudotime._ext import ext
m = ext()
rng = np.random.default_rng(5)
h = hashlib.sha256()
for n, d, dtype, metric in ((3000, 50, np.float32, 0), (2500, 20, np.float64, 1), (2000, 9, np.float32, 0)):
    s = np.sort(rng.uniform(0, 1, n))
    x = (np.stack([s, np.sin(6 * s), s ** 2], 1) @ rng.normal(size=(3, d)) + rng.normal(scale=0.05, size=(n, d)))
    x[n // 2:] = x[: n - n // 2]
    out = m.knn(torch.from_numpy(np.ascontiguousarray(x.astype(dtype))), 16, 15, 33, 0, False, 1, 256, 1, metric)
    for t in out:
        h.update(t.numpy().tobytes())
print(json.dumps({"isa": m.knn_cpu_isa(), "digest": h.hexdigest()}))
"""


def test_certified_instruction_sets_agree():
    digests = {}
    for isa in ("scalar", "avx2", "avx512"):
        run = child_hooks.run(_CERTIFIED_ISA_SCRIPT, hooks=dict(knn_isa=isa, knn_search="certified"), timeout=900)
        if run.returncode != 0:
            assert "knn_isa" in run.stderr, run.stderr
            continue
        digests[isa] = json.loads(run.stdout.strip().splitlines()[-1])["digest"]
    assert "scalar" in digests
    assert len(set(digests.values())) == 1, digests


def test_invalid_knn_search_request_is_an_error(native, hooks):
    hooks(knn_search="fast")
    with pytest.raises(RuntimeError, match="the hook knn_search must be auto, scan or certified"):
        native.knn(*_args(_data(100, 4, np.float32, seed=1)))
