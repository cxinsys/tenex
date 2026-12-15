"""CUDA Slingshot steps against the CPU path, bit for bit.

The CUDA curve stage runs its long ordered chains on one CPU core (the order of tied
projection keys, the arc-length and squared-distance sums of the projection, the binary80
cumulative and plain sums, and the ordered sums and band factorizations of the smoothing
spline), runs the rest of the smoothing spline in grid kernels, and evaluates in the
projection kernel only the segments that a binary32 estimate with a proven error bound (and,
on long curves, a binary64 block bound) does not exclude. These tests check that every output
keeps the bits of the CPU path, including tied keys on which the host library sort reaches
its depth limit, points on segment ends (ties between neighboring segments), degenerate
segments, dense nearly collinear polylines, coordinates too large for the bounds, and the
GCV branch of the spline.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import tenex.pseudotime as tp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")

# Ranks on which the library sort (std::sort of the index sequence by key) reaches its depth
# limit; ranks 16 and 34 occur twice (found with tests/native/worst_case_keys.h by merging
# ranks of an adversarial array).
_DEPTH_LIMIT_RANKS = [
    3, 20, 5, 37, 7, 36, 9, 34, 11, 34, 13, 28, 15, 26, 16, 24, 19, 22, 29,
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 33, 27, 32, 25, 31, 23, 30, 21, 1,
]


@pytest.fixture(scope="module")
def ext():
    from tenex.pseudotime._ext import ext as load

    return load()


def _bits(value):
    value = value.detach().cpu()
    if value.dtype == torch.float64:
        return value.contiguous().view(torch.int64)
    return value


def _assert_identical(cpu, cuda):
    assert len(cpu) == len(cuda)
    for a, b in zip(cpu, cuda):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(_bits(a), _bits(b))


def _project_both(ext, x, curve, stretch):
    cpu = ext.slingshot_project_native(torch.from_numpy(x), torch.from_numpy(curve), stretch)
    cuda = ext.slingshot_project_native(torch.from_numpy(x).cuda(), torch.from_numpy(curve).cuda(), stretch)
    return cpu, cuda


def test_cuda_projection_order_equals_cpu_on_depth_limit_ties(ext):
    # One segment per rank; every point projects to the middle of its segment, so the keys
    # (rank + 0.1) + 0.45 order like the ranks, with the same ties.
    ranks = np.asarray(_DEPTH_LIMIT_RANKS, dtype=np.float64)
    x = np.column_stack([ranks + 0.5, np.zeros_like(ranks)])
    curve = np.column_stack([np.arange(39, dtype=np.float64), np.zeros(39)])
    cpu, cuda = _project_both(ext, x, curve, 0.0)
    _assert_identical(cpu, cuda)


def _curve_and_points(rng, m, d, scale=1.0):
    curve = np.cumsum(rng.standard_normal((m, d)), axis=0)
    curve[m // 3] = curve[m // 3 - 1]            # a zero-length segment
    count = 2000
    t = rng.integers(0, m - 1, count)
    f = rng.random(count)
    near = curve[t] + f[:, None] * (curve[t + 1] - curve[t]) + 0.05 * rng.standard_normal((count, d))
    on_vertices = curve[rng.integers(0, m, 200)]   # equal distances to neighboring segments
    before = curve[0] + 40.0 * (curve[0] - curve[1]) + rng.standard_normal((150, d))
    after = curve[-1] + 40.0 * (curve[-1] - curve[-2]) + rng.standard_normal((150, d))
    far = 300.0 * rng.standard_normal((100, d))
    x = np.vstack([near, on_vertices, before, after, far, near[:64]])
    return scale * curve, scale * x


@pytest.mark.parametrize("d", [1, 2, 3, 10, 16, 17])
@pytest.mark.parametrize("stretch", [0.0, 2.0])
def test_cuda_projection_with_segment_culling_equals_cpu(ext, d, stretch):
    rng = np.random.default_rng(1000 + d)
    curve, x = _curve_and_points(rng, 150, d)
    cpu, cuda = _project_both(ext, x, curve, stretch)
    _assert_identical(cpu, cuda)


def test_cuda_projection_on_long_curves_equals_cpu(ext):
    # 3,999 segments: blocks of 63 segments.
    rng = np.random.default_rng(7)
    curve, x = _curve_and_points(rng, 4000, 5)
    cpu, cuda = _project_both(ext, x, curve, 2.0)
    _assert_identical(cpu, cuda)


def test_cuda_projection_on_dense_polyline_equals_cpu(ext):
    # The first curve of a lineage: the members projected onto the cluster-center polyline,
    # in projection order (dense, nearly collinear segments, repeated points), then every
    # cell projected onto it.
    rng = np.random.default_rng(13)
    centers = np.cumsum(rng.standard_normal((6, 10)), axis=0)
    cells = centers[rng.integers(0, 6, 6000)] + 0.4 * rng.standard_normal((6000, 10))
    first = ext.slingshot_project_native(torch.from_numpy(cells), torch.from_numpy(centers), 9999.0)
    polyline = first[0].index_select(0, first[1]).numpy()
    cpu, cuda = _project_both(ext, cells, polyline, 0.0)
    _assert_identical(cpu, cuda)


def test_cuda_projection_on_long_curves_with_large_coordinates_equals_cpu(ext):
    # Coordinates above 2^50: long curves use the binary64 block bound only.
    rng = np.random.default_rng(17)
    curve, x = _curve_and_points(rng, 3000, 3, scale=1.0e20)
    cpu, cuda = _project_both(ext, x, curve, 2.0)
    _assert_identical(cpu, cuda)


def test_cuda_projection_without_culling_bound_equals_cpu(ext):
    # Coordinates above 1e100: every segment is scanned.
    rng = np.random.default_rng(11)
    curve, x = _curve_and_points(rng, 150, 4, scale=1.0e110)
    cpu, cuda = _project_both(ext, x, curve, 2.0)
    _assert_identical(cpu, cuda)


def _spline_inputs(rng, n, d, tied):
    spline_lambda = np.sort(rng.random(n) * 30.0)
    spline_lambda[: n // 10] = 0.0                      # cells at the start share one value
    spline_lambda[n // 2: n // 2 + n // 20] += 2.0e-5 * rng.random(n // 20)  # pooled values
    if tied:
        spline_lambda = np.round(spline_lambda, 2)
    rng.shuffle(spline_lambda)
    response = np.column_stack([np.sin(0.3 * spline_lambda + c) + 0.1 * rng.standard_normal(n) for c in range(d)])
    weights = rng.random(n)
    weights[rng.random(n) < 0.3] = 0.0
    return spline_lambda, response, weights


@pytest.mark.parametrize("tied", [False, True])
def test_cuda_spline_equals_cpu(ext, tied):
    rng = np.random.default_rng(5 if tied else 6)
    spline_lambda, response, weights = _spline_inputs(rng, 20000, 4, tied)
    arguments = [torch.from_numpy(v) for v in (spline_lambda, response, weights)]
    cpu = ext.slingshot_smoothing_spline_native(*arguments)
    cuda = ext.slingshot_smoothing_spline_native(*[v.cuda() for v in arguments])
    _assert_identical([cpu], [cuda])


def test_cuda_spline_gcv_branch_equals_cpu(ext):
    # Four distinct values after pooling: fewer than the 5 degrees of freedom, so the
    # smoothing parameter of each column is chosen by GCV (one warning per column).
    rng = np.random.default_rng(9)
    spline_lambda = np.repeat([0.0, 1.0, 2.5, 4.0], 6) + 1.0e-6 * rng.random(24)
    response = np.column_stack([np.cos(spline_lambda), spline_lambda ** 2 + rng.standard_normal(24)])
    weights = 0.5 + rng.random(24)
    arguments = [torch.from_numpy(v) for v in (spline_lambda, response, weights)]
    with pytest.warns(UserWarning, match="generalized cross-validation"):
        cpu = ext.slingshot_smoothing_spline_native(*arguments)
    with pytest.warns(UserWarning, match="generalized cross-validation"):
        cuda = ext.slingshot_smoothing_spline_native(*[v.cuda() for v in arguments])
    _assert_identical([cpu], [cuda])


def _branching(n, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    branch = np.where(np.arange(n) % 2, 1.0, -1.0)
    x = np.c_[3 * t, branch * np.maximum(t - 0.45, 0) * 2, np.sin(3 * t), 0.5 * t ** 2]
    x += rng.normal(scale=0.05, size=x.shape)
    clusters = np.minimum((t * 6).astype(np.int64), 5)
    clusters[(t > 0.65) & (branch < 0)] = 6
    return x, clusters


@pytest.mark.parametrize("approx_points", [150, False])
def test_cuda_slingshot_equals_cpu(approx_points):
    x, clusters = _branching(3000, 23)
    results = []
    for device in ("cpu", "cuda"):
        pseudotime, details = tp.slingshot(x, clusters, start_cluster=0, device=device, output="torch",
                                           return_details=True, approx_points=approx_points)
        arrays = {"pseudotime": pseudotime}
        arrays.update({k: v for k, v in details.items() if isinstance(v, torch.Tensor)})
        results.append(arrays)
    cpu, cuda = results
    assert sorted(cpu) == sorted(cuda)
    for name in cpu:
        assert torch.equal(_bits(cpu[name]), _bits(cuda[name])), name
