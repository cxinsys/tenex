"""Focused reference checks of the Slingshot cluster MST stage."""

from __future__ import annotations

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def ext():
    from tenex.pseudotime._ext import ext as load

    return load()
def _complete(k: int) -> np.ndarray:
    distances = np.ones((k, k), dtype=np.float64)
    np.fill_diagonal(distances, 0.0)
    return distances


def _structured(k: int) -> np.ndarray:
    distances = _complete(k)
    for first in range(k - 1):
        for second in range(first + 1, k):
            weight = 1.0 + ((3 * first + 2 * second) % 3)
            distances[first, second] = distances[second, first] = weight
    return distances


def _mst(ext, distances: np.ndarray, endpoints=()):
    edges, acceptance = ext.slingshot_mst_compat_native(
        torch.from_numpy(distances),
        torch.tensor(endpoints, dtype=torch.int64),
    )
    return edges.cpu(), acceptance.cpu()


@pytest.mark.parametrize(
    ("last_edge_weight", "expected_edges", "expected_acceptance"),
    [
        (
            1.0,
            [[0, 3], [1, 2], [2, 3]],
            [2, 5, 3],
        ),
        (
            np.nextafter(np.float64(1.0), np.float64(np.inf)),
            [[0, 2], [1, 3], [2, 3]],
            [1, 5, 4],
        ),
        (
            np.float64(1.0 + 1.0e-11),
            [[0, 2], [1, 3], [2, 3]],
            [1, 5, 4],
        ),
    ],
    ids=["equal", "one_ulp", "delta_1e_11"],
)
def test_complete_k4_tie_order_for_equal_and_nearly_equal_weights(
    ext, last_edge_weight, expected_edges, expected_acceptance
):
    distances = _complete(4)
    distances[0, 3] = distances[3, 0] = last_edge_weight
    edges, acceptance = _mst(ext, distances)
    assert torch.equal(edges, torch.tensor(expected_edges, dtype=torch.int64))
    assert torch.equal(
        acceptance, torch.tensor(expected_acceptance, dtype=torch.int64)
    )


def test_structured_k6_tree_edges_and_acceptance_order(ext):
    edges, acceptance = _mst(ext, _structured(6))
    assert torch.equal(
        edges,
        torch.tensor(
            [[0, 3], [1, 3], [1, 5], [2, 3], [4, 5]],
            dtype=torch.int64,
        ),
    )
    assert torch.equal(
        acceptance, torch.tensor([2, 9, 6, 8, 14], dtype=torch.int64)
    )


def test_endpoint_k6_constraint_applied_before_edge_numbering(ext):
    edges, acceptance = _mst(ext, _structured(6), endpoints=(0, 5))
    assert torch.equal(
        edges,
        torch.tensor(
            [[0, 3], [1, 3], [1, 5], [2, 3], [2, 4]],
            dtype=torch.int64,
        ),
    )
    assert torch.equal(
        acceptance, torch.tensor([0, 5, 2, 4, 6], dtype=torch.int64)
    )
