"""The cluster minimum spanning tree on dense weights.

minimum_spanning_tree (trajectory/cluster_tree) first grows the tree by an O(K^2) scan of the
dense weights and runs the heap version of Prim's algorithm only when equal weights make the
result depend on the order of equal keys in the heap. The digest below was computed with the
heap version alone on the same seeded matrices: distinct weights, many equal weights, missing
edges, squared distances of points, asymmetric matrices (pair weight max(W[i, j], W[j, i])),
and K up to 1,000.
"""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
import torch

_HEAP_DIGEST = "d3ffa0c5ac25c550fe2fcc59c775fdb8ffec17d1b122a20a79fe9d24c972f0b2"


def _symmetric_matrices():
    rng = np.random.default_rng(20261113)
    for trial in range(400):
        k = int(rng.integers(2, 41)) if trial < 380 else int(rng.choice([300, 1000]))
        kind = trial % 5
        if kind == 0:
            w = rng.uniform(0.1, 10.0, (k, k))
        elif kind == 1:
            w = rng.integers(1, 4, (k, k)).astype(np.float64)
        elif kind == 2:
            w = rng.uniform(0.1, 10.0, (k, k))
            w[rng.random((k, k)) < 0.4] = 0.0
        elif kind == 3:
            p = rng.standard_normal((k, 2))
            w = ((p[:, None, :] - p[None, :, :]) ** 2).sum(2)
        else:
            w = rng.integers(1, 3, (k, k)).astype(np.float64)
            w[rng.random((k, k)) < 0.3] = 0.0
        w = np.triu(w, 1)
        yield w + w.T


def _asymmetric_matrices():
    rng = np.random.default_rng(20261114)
    for trial in range(100):
        k = int(rng.integers(2, 41)) if trial < 95 else 300
        if trial % 2 == 0:
            w = rng.uniform(0.1, 10.0, (k, k))
        else:
            w = rng.integers(1, 4, (k, k)).astype(np.float64)
        w[rng.random((k, k)) < 0.2] = 0.0
        np.fill_diagonal(w, 0.0)
        yield w


def test_cluster_mst_matches_the_heap_trees():
    from tenex.pseudotime._ext import ext as load

    ext = load("cpu")
    digest = hashlib.sha256()
    for w in (*_symmetric_matrices(), *_asymmetric_matrices()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                edges, acceptance = ext.slingshot_mst_compat_native(
                    torch.from_numpy(w), torch.zeros(0, dtype=torch.int64))
            except RuntimeError as error:
                digest.update(str(error).encode())
                continue
        digest.update(np.ascontiguousarray(edges.cpu().numpy()).tobytes())
        digest.update(np.ascontiguousarray(acceptance.cpu().numpy()).tobytes())
    assert digest.hexdigest() == _HEAP_DIGEST
