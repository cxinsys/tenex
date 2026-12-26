"""The tiled path of the approximate SimplePPT core (monocle3_simpleppt_approximate).

path="tiled" (the default) keeps memory linear in the cells and nodes. Its sums have a fixed order (chunks
of 256 cells) and its arithmetic is shared by the host and the device, so its bits do not
depend on the device, the GPU model or tile_cells. The frozen digests below were computed on
the CPU; the same values on every GPU show that the GPU model does not change the bits.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

import tenex.pseudotime as tp
from tenex.pseudotime._ext import ext as load

CUDA = torch.cuda.is_available()


def _embedding(n_cells, dims=2, seed=7, duplicates=0):
    """Three branches with noise, plus exact copies of some cells."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 1.0, n_cells)
    branch = rng.integers(0, 3, n_cells)
    angle = np.array([0.0, 2.1, 4.2])[branch]
    x = np.zeros((n_cells, dims))
    x[:, 0] = 8.0 * t * np.cos(angle)
    x[:, 1] = 8.0 * t * np.sin(angle)
    if dims > 2:
        from ._trajectory_inputs import vector
        frozen = (n_cells, seed) in {(1200, 7), (2500, 7), (5000, 31)}
        heights = vector(f"branch_{n_cells}") if frozen else np.sin(3.0 * t)
        x[:, 2:] = 0.5 * heights[:, None]
    x += rng.normal(0.0, 0.3, x.shape)
    if duplicates:
        x[-duplicates:] = x[:duplicates]
    return torch.from_numpy(x)


def _run(x, device, n_nodes, **options):
    pseudotime, details = tp.monocle3_simpleppt_approximate(
        x, 0, n_nodes=n_nodes, device=device, return_details=True, path="tiled", **options)
    return pseudotime, details


def _digest(pseudotime, details):
    h = hashlib.sha256()
    for value in (pseudotime, details["principal_points"], details["principal_graph_edges"],
                  details["closest_graph_edge"], details["projection_fraction"],
                  details["squared_projection_distance"], details["objective_values"]):
        h.update(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes())
    h.update(str(details["n_iterations"]).encode())
    return h.hexdigest()


# (cells, dims, nodes, duplicates) -> digest of the CPU run with the default options.
_FROZEN = {
    (3000, 2, 120, 0): "5edf9200efc30367456931ee96f8696cc2495726f0e4a403df8bbb949b84935e",
    (2500, 3, 90, 40): "5ec6839f85b24f4a1c61c1f045f60fec4b7ee33c02dee4791091ed6670c44301",
    (1200, 5, 60, 0): "b5e6d4758c82fe3c351acd8ffa4f48ead5456d760519491f2b4f6456794243db",
}


@pytest.mark.parametrize("case", sorted(_FROZEN))
def test_cpu_matches_frozen_digest(case):
    cells, dims, nodes, duplicates = case
    x = _embedding(cells, dims, duplicates=duplicates)
    assert _digest(*_run(x, "cpu", nodes)) == _FROZEN[case]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("case", sorted(_FROZEN))
@pytest.mark.parametrize("tile_cells", [None, 256, 768, 2048])
def test_cuda_matches_frozen_digest_for_every_tile(case, tile_cells):
    cells, dims, nodes, duplicates = case
    x = _embedding(cells, dims, duplicates=duplicates)
    assert _digest(*_run(x, "cuda", nodes, tile_cells=tile_cells)) == _FROZEN[case]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_float32_input_and_device_tensor():
    x = _embedding(1500, 2, seed=3).float()
    a = _run(x, "cpu", 70)
    b = _run(x.cuda(), "cuda", 70, tile_cells=512)
    assert _digest(*a) == _digest(*b)
    assert b[0].device.type == "cuda" and b[1]["principal_points"].device.type == "cuda"


def _pair_weights(points):
    """Weights of all pairs (low < high), with the operations of the native scan."""
    k = len(points)
    low, high = np.triu_indices(k, 1)
    w = np.zeros(len(low))
    for t in range(points.shape[1]):
        difference = points[high, t] - points[low, t]
        w = w + difference * difference
    return low, high, w


class _Components:
    def __init__(self, k):
        self.parent = list(range(k))

    def find(self, u):
        while self.parent[u] != u:
            self.parent[u] = self.parent[self.parent[u]]
            u = self.parent[u]
        return u

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        self.parent[max(a, b)] = min(a, b)
        return True


def _kruskal_tree(points):
    """Reference of the tiled spanning tree: Kruskal's algorithm on the pairs in the order of
    (weight, smaller index, larger index), zero weights being no edge. Returns the edges
    (increasing pairs, sorted), their weights and the number of pairs that joined two
    components when their weight was reached but were rejected because an earlier pair of
    the same weight joined them (equal weights that the order decides)."""
    low, high, w = _pair_weights(points)
    keep = w != 0.0
    low, high, w = low[keep], high[keep], w[keep]
    order = np.lexsort((high, low, w))
    components = _Components(len(points))
    edges = []
    decided = 0
    i = 0
    # Two distinct positions make the graph connected, so the tree has K - 1 edges then.
    while i < len(order) and len(edges) < len(points) - 1:
        j = i
        while j < len(order) and w[order[j]] == w[order[i]]:
            j += 1
        group = order[i:j]
        crossing = [components.find(int(low[e])) != components.find(int(high[e])) for e in group]
        for e, crosses in zip(group, crossing):
            if components.union(int(low[e]), int(high[e])):
                edges.append((int(low[e]), int(high[e]), float(w[e])))
            elif crosses:
                decided += 1
        i = j
    edges.sort()
    return [(a, b) for a, b, _ in edges], [x for _, _, x in edges], decided


def _key_tree(points, start, rng=None):
    """Prim's algorithm under the same order from the vertex start; when a component is
    complete it restarts from the smallest remaining vertex (or a random one with rng)."""
    k = len(points)
    low, high, w = _pair_weights(points)
    weights = np.zeros((k, k))
    weights[low, high] = w
    weights[high, low] = w
    in_tree = np.zeros(k, bool)
    best = [None] * k
    edges = []
    root = start
    while root is not None:
        in_tree[root] = True
        frontier = [root]
        while frontier:
            v = frontier.pop()
            for u in np.flatnonzero(~in_tree & (weights[v] != 0.0)):
                key = (weights[v, u], min(v, int(u)), max(v, int(u)))
                if best[u] is None or key < best[u]:
                    best[u] = key
            pending = [u for u in np.flatnonzero(~in_tree) if best[u] is not None]
            if not pending:
                break
            u = min(pending, key=lambda u: best[u])
            edges.append((best[u][1], best[u][2], best[u][0]))
            in_tree[u] = True
            frontier.append(int(u))
        rest = np.flatnonzero(~in_tree)
        root = None if len(rest) == 0 else int(rest[0] if rng is None else rng.choice(rest))
    edges.sort()
    return [(a, b) for a, b, _ in edges], [x for _, _, x in edges]


def _boruvka_tree(points):
    """Boruvka's algorithm under the same order: each component adds its smallest edge."""
    k = len(points)
    low, high, w = _pair_weights(points)
    keep = w != 0.0
    pairs = list(zip(w[keep].tolist(), low[keep].tolist(), high[keep].tolist()))
    components = _Components(k)
    edges = []
    while True:
        smallest = {}
        for key in pairs:
            a, b = components.find(key[1]), components.find(key[2])
            if a == b:
                continue
            for c in (a, b):
                if c not in smallest or key < smallest[c]:
                    smallest[c] = key
        if not smallest:
            break
        for x, a, b in smallest.values():
            if components.union(a, b):
                edges.append((a, b, x))
    edges.sort()
    return [(a, b) for a, b, _ in edges], [x for _, _, x in edges]


def _tree_cases():
    """90 small point sets: integer lattices (equal weights and duplicate points), equal
    spacings along a line, and normal draws."""
    rng = np.random.default_rng(11)
    for trial in range(90):
        k = int(rng.integers(2, 60))
        dims = int(rng.integers(1, 4))
        kind = trial % 3
        if kind == 0:   # integer lattice: equal weights and duplicate points
            p = rng.integers(0, 4, (k, dims)).astype(np.float64)
        elif kind == 1:   # equal spacings along a line
            p = np.zeros((k, dims))
            p[:, 0] = 0.5 * rng.permutation(k)
        else:
            p = rng.normal(0.0, 1.0, (k, dims))
        yield p


def _large_tree_case(kind):
    """Larger point sets with equal weights, over many buckets of the device search."""
    rng = np.random.default_rng(53)
    if kind == "lattice":   # 50 x 50 lattice, 300 points twice, shuffled
        g = np.stack(np.meshgrid(np.arange(50.0), np.arange(50.0)), -1).reshape(-1, 2) * 0.5
        p = np.concatenate([g, g[rng.choice(len(g), 300, replace=False)]])
    elif kind == "cube":   # 14 x 14 x 14 lattice
        p = np.stack(np.meshgrid(*[np.arange(14.0)] * 3), -1).reshape(-1, 3)
    elif kind == "line":   # 3,000 points at multiples of 0.25, some twice
        p = np.zeros((3000, 2))
        p[:, 0] = 0.25 * rng.integers(0, 2600, 3000)
    else:   # five dimensions, coordinates 0 to 3
        p = rng.integers(0, 4, (1500, 5)).astype(np.float64)
    return p[rng.permutation(len(p))]


def test_points_tree_is_the_ordered_minimum_tree():
    """The spanning tree of the tiled path is the one minimum spanning tree (forest) under the
    order of the edges by (weight, smaller index, larger index): it equals Kruskal's tree in
    that order, and Prim's algorithm from other start vertices and Boruvka's algorithm give
    the same edges, so the tree does not depend on the algorithm. Without equal weights it is
    the cluster tree of the weight matrix, and in every case its sorted weights are those of
    the cluster tree (minimum total weight)."""
    ext = load("cpu")
    rng = np.random.default_rng(12)
    decided_cases = 0
    for p in _tree_cases():
        k = len(p)
        w = np.zeros((k, k))
        for t in range(p.shape[1]):
            difference = p[:, None, t] - p[None, :, t]
            w = w + difference * difference
        expected_edges, expected_weights, decided = _kruskal_tree(p)
        try:
            heap_edges, _ = ext.slingshot_mst_compat_native(torch.from_numpy(w),
                                                            torch.zeros(0, dtype=torch.int64))
        except RuntimeError as error:
            for use_engine in (False, True):
                with pytest.raises(RuntimeError):
                    ext.principal_points_tree_native(torch.from_numpy(p), use_engine)
            assert "edge" in str(error) and not expected_edges
            continue
        # The dense scan and the Boruvka rounds of the CPU engine.
        for use_engine in (False, True):
            edges, weights = ext.principal_points_tree_native(torch.from_numpy(p), use_engine)
            assert edges.tolist() == [list(e) for e in expected_edges]
            assert weights.tolist() == expected_weights
        for start in sorted({0, k - 1, *rng.integers(0, k, 3).tolist()}):
            assert _key_tree(p, start, rng) == (expected_edges, expected_weights)
        assert _boruvka_tree(p) == (expected_edges, expected_weights)
        heap = heap_edges.to(torch.int64).cpu()
        heap_weights = w[heap[:, 0].numpy(), heap[:, 1].numpy()]
        assert sorted(weights.tolist()) == sorted(heap_weights.tolist())
        if len(np.unique(w[np.triu_indices(k, 1)])) == k * (k - 1) // 2:   # no equal weights
            assert torch.equal(edges, heap)
        decided_cases += decided > 0
    assert decided_cases >= 25   # 27 of the 90 cases


@pytest.mark.parametrize("kind", ["lattice", "cube", "line", "five_dims"])
def test_large_points_tree_is_kruskal(kind):
    p = _large_tree_case(kind)
    expected_edges, expected_weights, decided = _kruskal_tree(p)
    assert decided > 0
    for use_engine in (False, True):
        edges, weights = load("cpu").principal_points_tree_native(torch.from_numpy(p), use_engine)
        assert edges.tolist() == [list(e) for e in expected_edges]
        assert weights.tolist() == expected_weights


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_points_tree_cuda_is_the_same_tree():
    """The Boruvka rounds of the CUDA engine give the tree of the CPU (the same order)."""
    cpu, cuda = load("cpu"), load("cuda")
    cases = list(_tree_cases()) + [_large_tree_case(kind)
                                   for kind in ("lattice", "cube", "line", "five_dims")]
    for p in cases:
        try:
            expected = cpu.principal_points_tree_native(torch.from_numpy(p), False)
        except (RuntimeError, ValueError) as error:
            with pytest.raises(type(error)):
                cuda.principal_points_tree_native(torch.from_numpy(p).cuda(), True)
            continue
        for _ in range(2):   # the shared bounds of the search do not change the tree
            edges, weights = cuda.principal_points_tree_native(torch.from_numpy(p).cuda(), True)
            assert torch.equal(edges, expected[0]) and torch.equal(weights, expected[1])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_points_tree_needs_finite_squared_distances(device):
    """Finite points whose squared distances are not finite raise on both paths (the dense scan
    and the engine) of every device. Overflowed squared distances are all equal, so a tree
    taken from them is not the minimum spanning tree: for these points it would hold the edge
    0-2 of length 3e200 where the edge 1-2 has length 2e200."""
    far = np.array([[0.0, 0.0], [1e200, 0.0], [3e200, 0.0], [1.0, 0.0], [0.0, 2e200]])
    for use_engine in (False, True):
        with pytest.raises(ValueError, match="bounding box of the points is above 1.8e"):
            load(device).principal_points_tree_native(torch.from_numpy(far).to(device), use_engine)


def _tie_input(kind):
    """Inputs whose principal points meet equal weights: more nodes than distinct cell
    positions, so that nodes coincide or sit at equal spacings."""
    rng = np.random.default_rng(37)
    if kind == "duplicates":   # 150 cells, each 20 times
        x = np.repeat(_embedding(150, 2, seed=41).numpy(), 20, axis=0)
        return torch.from_numpy(x), 400, {}
    if kind == "lattice":   # 3,000 cells on a 12 x 12 lattice
        x = rng.integers(0, 12, (3000, 2)).astype(np.float64) * 0.5
        return torch.from_numpy(x), 400, {}
    # equal spacings: cells on a line at multiples of 0.25
    rng = np.random.default_rng(43)
    x = np.zeros((4000, 2))
    x[:, 0] = 0.25 * rng.integers(0, 400, 4000)
    return torch.from_numpy(x), 900, {}


# kind -> digest of the CPU run.
_TIES = {
    "duplicates": "5b686bc7c5530fe3e8cf2fc8f436d6e4f9f4fddc2985142e3c5a211707149264",
    "equal_spacings": "d8e1718847753756af7e30cf38227bb39e7561f3761c1a1c6990751ffd090dc9",
    "lattice": "c8b288a4071f150db172a67e3c4008c7da3117166b469bfaa1f44035d0b0625f",
}


def _check_ordered_tree(details):
    """The final tree is Kruskal's tree of its principal points in the order of the edges."""
    points = details["principal_points"].cpu().numpy()
    edges, _, _ = _kruskal_tree(points)
    assert details["principal_graph_edges"].cpu().tolist() == [list(e) for e in edges]


@pytest.mark.parametrize("kind", sorted(_TIES))
def test_tie_inputs_cpu_threads(kind):
    x, nodes, options = _tie_input(kind)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = _digest(*_run(x, "cpu", nodes, **options))
        torch.set_num_threads(4)
        four = _digest(*_run(x, "cpu", nodes, **options))
    finally:
        torch.set_num_threads(previous)
    assert one == four == _TIES[kind]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("kind", sorted(_TIES))
@pytest.mark.parametrize("tile_cells", [None, 256, 1024])
def test_tie_inputs_cuda(kind, tile_cells):
    x, nodes, options = _tie_input(kind)
    pseudotime, details = _run(x, "cuda", nodes, tile_cells=tile_cells, **options)
    assert _digest(pseudotime, details) == _TIES[kind]
    _check_ordered_tree(details)


def test_tiled_is_close_to_dense():
    x = _embedding(3000, 2)
    dense, dense_details = tp.monocle3_simpleppt_approximate(
        x, 0, n_nodes=120, device="cpu", return_details=True, path="dense")
    tiled, tiled_details = _run(x, "cpu", 120)
    assert dense_details["path"] == "dense" and tiled_details["path"] == "tiled"
    correlation = np.corrcoef(dense.numpy(), tiled.numpy())[0, 1]
    assert correlation > 0.999
    assert torch.allclose(dense_details["principal_points"], tiled_details["principal_points"],
                          atol=1e-6, rtol=0.0)


def test_auto_runs_the_tiled_path():
    x = _embedding(600, 2)
    auto = tp.monocle3_simpleppt_approximate(x, 0, n_nodes=40, device="cpu", return_details=True)
    tiled = _run(x, "cpu", 40)
    assert auto[1]["path"] == "tiled" and _digest(*auto) == _digest(*tiled)
    dense = tp.monocle3_simpleppt_approximate(x, 0, n_nodes=40, device="cpu", return_details=True,
                                              path="dense")
    assert dense[1]["path"] == "dense"


def test_option_errors():
    x = _embedding(600, 2)
    with pytest.raises(ValueError, match="path"):
        tp.monocle3_simpleppt_approximate(x, 0, n_nodes=40, device="cpu", path="matrix")
    with pytest.raises(ValueError, match="multiple of 256"):
        tp.monocle3_simpleppt_approximate(x, 0, n_nodes=40, device="cpu", path="tiled",
                                          tile_cells=300)
    with pytest.raises(ValueError, match="tile_cells"):
        tp.monocle3_simpleppt_approximate(x, 0, n_nodes=40, device="cpu", path="dense",
                                          tile_cells=512)
    bad = x.clone()
    bad[3, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        tp.monocle3_simpleppt_approximate(bad, 0, n_nodes=40, device="cpu", path="tiled")


def _pruning_input(kind):
    """Inputs for the pruned searches of the CUDA engine: exact distance ties on a lattice,
    distant clusters (most soft weights underflow), and a wide sigma (none do)."""
    rng = np.random.default_rng(23)
    if kind == "lattice":
        x = rng.integers(0, 40, (6000, 2)).astype(np.float64) * 0.25
        x[-300:] = x[:300]
        return torch.from_numpy(x), 500, {}
    if kind == "clusters":
        centers = np.array([[0.0, 0.0], [1e3, 0.0], [0.0, 1e3], [1e3, 1e3]])
        x = centers[rng.integers(0, 4, 8000)] + rng.normal(0.0, 2.0, (8000, 2))
        return torch.from_numpy(x), 800, {}
    if kind == "wide_sigma":
        return _embedding(4000, 2, seed=29), 300, {"sigma": 50.0}
    x = _embedding(5000, 3, seed=31)
    return x, 400, {}


# kind -> digest of the CPU run.
_PRUNING = {
    "lattice": "86b6f84529dfa99c19386c18c5a610c4cbc57d442aa1a7fc034cbf29cb0fbe22",
    "clusters": "63698c641a4cb50c9b7cdcfa98286f39959e30af8430bf5270886199af1ccd56",
    "wide_sigma": "a564d745bf6d50bdce462cf539a4b12d7a003b807f27019335539341b48ff86c",
    "three_dims": "f12d714e6e5643c7f448514dc5e951f18100cc1a53fe7725f1ac15f3831a08d5",
}


@pytest.mark.parametrize("kind", sorted(_PRUNING))
def test_pruning_inputs_cpu_threads(kind):
    """The pruned searches of the CPU engine give the same bits for every thread count."""
    x, nodes, options = _pruning_input(kind)
    previous = torch.get_num_threads()
    try:
        digests = []
        for threads in (1, 3):
            torch.set_num_threads(threads)
            digests.append(_digest(*_run(x, "cpu", nodes, **options)))
    finally:
        torch.set_num_threads(previous)
    assert digests == [_PRUNING[kind]] * 2


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("kind", sorted(_PRUNING))
@pytest.mark.parametrize("tile_cells", [None, 512])
def test_pruning_inputs_cuda(kind, tile_cells):
    """The bounds of the CUDA searches skip only centers that cannot be the nearest and soft
    weights that are exactly zero, so the bits equal those of the CPU run."""
    x, nodes, options = _pruning_input(kind)
    assert _digest(*_run(x, "cuda", nodes, tile_cells=tile_cells, **options)) == _PRUNING[kind]


def _isa_forms(hooks):
    """The forms of the CPU soft passes this CPU and build support (the test hook tiled_isa)."""
    forms = []
    x = _embedding(300, 2, seed=5)
    for isa in ("scalar", "avx2", "avx512"):
        hooks(tiled_isa=isa)
        try:
            _run(x, "cpu", 20)
        except RuntimeError as error:
            assert "instruction set" in str(error)
            continue
        forms.append(isa)
    hooks(tiled_isa=None)
    return forms


def test_isa_switch_rejects_unknown_form(hooks):
    hooks(tiled_isa="sse9")
    with pytest.raises((RuntimeError, ValueError)):
        _run(_embedding(300, 2, seed=5), "cpu", 20)


def test_vector_soft_passes_match_scalar(hooks):
    """The AVX2 and AVX-512 forms of the CPU soft passes give the bits of the scalar form: the
    frozen digests, and inputs whose soft weights span the whole exp range (z = 0, the main
    range, 512 <= |z| <= 746 with subnormal weights) for several sigma."""
    forms = _isa_forms(hooks)
    assert forms[0] == "scalar"
    cases = [(_pruning_input(kind)) for kind in sorted(_PRUNING)] + [_tie_input("lattice")]
    expected = [_PRUNING[kind] for kind in sorted(_PRUNING)] + [_TIES["lattice"]]
    rng = np.random.default_rng(71)
    for sigma in (0.003, 0.05, 2.0):
        x = torch.from_numpy(rng.normal(0.0, 1.0, (2500, 3)))
        cases.append((x, 150, {"sigma": sigma}))
        expected.append(None)
    for (x, nodes, options), digest in zip(cases, expected):
        results = []
        for isa in forms:
            hooks(tiled_isa=isa)
            results.append(_digest(*_run(x, "cpu", nodes, **options)))
        assert len(set(results)) == 1, dict(zip(forms, results))
        if digest is not None:
            assert results[0] == digest
