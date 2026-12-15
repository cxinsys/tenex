"""The host projection onto a polygonal curve (Slingshot) skips the groups of segments that a
binary64 distance bound excludes. These tests check that the projected points and squared
distances equal those of the scan of every segment, computed here with the same separately
rounded operations, on long random walks, on the dense first curve of a lineage, with large
coordinates (the bound applies up to 1e100) and above 1e100 (every segment is scanned), for
every form of the leaf candidates (scalar, AVX2, AVX-512)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tenex.pseudotime._ext import ext as load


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


def _full_scan(x, curve, stretch):
    """Projection step 3 by the scan of every segment in segment order, with the arithmetic of
    the native code (separately rounded binary64 operations in the same order): the projected
    points and squared distances, and the chosen segments."""
    s = curve.copy()
    if stretch > 0.0:
        s[0] = curve[0] + stretch * (curve[0] - curve[1])
        s[-1] = curve[-1] + stretch * (curve[-1] - curve[-2])
    delta = s[1:] - s[:-1]
    length = np.zeros(len(delta))
    for c in range(s.shape[1]):
        length = length + delta[:, c] * delta[:, c]
    usable = length > 0.0
    best = np.full(len(x), np.inf)
    segment = np.full(len(x), -1)
    fraction_best = np.zeros(len(x))
    for k in np.flatnonzero(usable):
        numerator = np.zeros(len(x))
        for c in range(s.shape[1]):
            numerator = numerator + delta[k, c] * (x[:, c] - s[k, c])
        fraction = np.clip(numerator / length[k], 0.0, 1.0)
        distance = np.zeros(len(x))
        for c in range(s.shape[1]):
            diff = (s[k, c] + fraction * delta[k, c]) - x[:, c]
            distance = distance + diff * diff
        better = distance < best
        best[better] = distance[better]
        segment[better] = k
        fraction_best[better] = fraction[better]
    projected = s[segment] + fraction_best[:, None] * delta[segment]
    return projected, best, segment


def _forms(hooks):
    """The forms of the leaf candidates this CPU and build support (the test hook curve_isa)."""
    forms = []
    rng = np.random.default_rng(5)
    for isa in ("scalar", "avx2", "avx512"):
        hooks(curve_isa=isa)
        try:
            load("cpu").slingshot_project_native(torch.from_numpy(rng.random((40, 2))),
                                                 torch.from_numpy(rng.random((60, 2))), 0.0)
        except RuntimeError as error:
            # A form that this CPU or build lacks: its own status, naming the form and the
            # instruction set.
            message = str(error)
            assert "instruction set unavailable" in message
            assert ("AVX-512F" if isa == "avx512" else "AVX2") in message
            continue
        forms.append(isa)
    hooks(curve_isa=None)
    return forms


def test_unknown_leaf_form_is_rejected(hooks):
    hooks(curve_isa="sse9")
    with pytest.raises(RuntimeError, match="must be scalar, avx2 or avx512"):
        load("cpu").slingshot_project_native(torch.rand(40, 2, dtype=torch.float64),
                                             torch.rand(60, 2, dtype=torch.float64), 0.0)


@pytest.mark.parametrize("case", ["random_walk", "dense", "large", "no_bound"])
def test_leaf_forms_equal_full_scan(hooks, case):
    """The scalar, AVX2 and AVX-512 leaf candidates give the result of the full scan."""
    forms = _forms(hooks)
    assert forms[0] == "scalar"
    for isa in forms:
        hooks(curve_isa=isa)
        test_host_projection_with_culling_equals_full_scan(case)


@pytest.mark.parametrize("case", ["random_walk", "dense", "large", "no_bound"])
def test_host_projection_with_culling_equals_full_scan(case):
    """The host projection skips the segment groups that the culling bound excludes; the
    projected points and squared distances equal those of the scan of every segment."""
    cpu = load("cpu")
    rng = np.random.default_rng(23)
    stretch = 2.0
    if case == "random_walk":     # 3,999 segments
        curve, x = _curve_and_points(rng, 4000, 5)
    elif case == "dense":         # the first curve of a lineage, then every cell onto it
        centers = np.cumsum(rng.standard_normal((6, 10)), axis=0)
        x = centers[rng.integers(0, 6, 3000)] + 0.4 * rng.standard_normal((3000, 10))
        first = cpu.slingshot_project_native(torch.from_numpy(x), torch.from_numpy(centers), 9999.0)
        curve = first[0].index_select(0, first[1]).numpy()
        stretch = 0.0
    elif case == "large":         # coordinates near 1e20: the bound still applies
        curve, x = _curve_and_points(rng, 2000, 3, scale=1.0e20)
    else:                         # coordinates above 1e100: every segment is scanned
        curve, x = _curve_and_points(rng, 300, 4, scale=1.0e110)
    out = cpu.slingshot_project_native(torch.from_numpy(x), torch.from_numpy(curve), stretch)
    projected, distance, _ = _full_scan(x, curve, stretch)
    assert np.array_equal(out[0].numpy().view(np.int64), projected.view(np.int64))
    assert np.array_equal(out[3].numpy().view(np.int64), distance.view(np.int64))
