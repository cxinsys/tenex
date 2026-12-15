"""On the CPU the lineages of each curve iteration, and the members of each shrinkage group,
run on the threads of the caller; every lineage is computed with the arithmetic of the
sequential loop, so the outputs do not depend on the thread count.

These loops run on several threads only when there are at least two lineages and the tensor
arguments of the call hold more than 32,768 values (at::internal::GRAIN_SIZE: a smaller call
computes on the calling thread, SlingshotArithmetic in tenex/csrc/trajectory_bridge.h). The
input below is the smallest of its shape above that size: six clusters of 1,093 cells in four
coordinates, 6,558 x (4 + 1) + 1 = 32,791 values with the cluster labels and the one value of
the shrinkage profile."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import tenex.pseudotime as tp


# Values of the tensor arguments of a call above which its lineages run on the worker threads.
PARALLEL_FROM = 32768


def _branching(seed=3, per_cluster=1093):
    """A trunk along the first axis and three branches along the other three axes of 4
    dimensions, the first branch two clusters long: six clusters, three lineages."""
    rng = np.random.default_rng(seed)
    axis = np.eye(4)
    fork = 8 * axis[0]
    ends = {0: (0 * axis[0], 4 * axis[0]), 1: (4 * axis[0], fork), 2: (fork, fork + 6 * axis[1]),
            3: (fork, fork + 6 * axis[2]), 4: (fork + 6 * axis[1], fork + 12 * axis[1]),
            5: (fork, fork + 6 * axis[3])}
    rows, labels = [], []
    for cluster, (a, b) in ends.items():
        t = rng.random(per_cluster)[:, None]
        rows.append(a + t * (b - a) + 0.2 * rng.standard_normal((per_cluster, 4)))
        labels.append(np.full(per_cluster, cluster))
    return np.vstack(rows), np.concatenate(labels)


def _run(x, labels, threads):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        pseudotime, details = tp.slingshot(x, labels, start_cluster=0, device="cpu", output="torch",
                                           return_details=True)
    finally:
        torch.set_num_threads(previous)
    return pseudotime, details


def _bits(value):
    value = value.detach().cpu()
    return value.contiguous().view(torch.int64) if value.dtype == torch.float64 else value


@pytest.mark.parametrize("threads", [2, 3, 4])
def test_cpu_slingshot_does_not_depend_on_thread_count(threads):
    x, labels = _branching()
    # the coordinates, the cluster labels and the one value of the shrinkage profile
    assert x.size + labels.size + 1 > PARALLEL_FROM
    reference = _run(x, labels, 1)
    assert reference[1]["lineage_cluster_codes"].shape[0] >= 2
    other = _run(x, labels, threads)
    assert torch.equal(_bits(reference[0]), _bits(other[0]))
    assert reference[1]["n_iterations"] == other[1]["n_iterations"]
    for key, value in reference[1].items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(_bits(value), _bits(other[1][key])), key
