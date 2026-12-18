"""Monocle 3: the CUDA path of tenex.pseudotime.monocle3 (device="cuda").

The CUDA path runs the steps of the exact path with the same arguments and random stream; its
arithmetic differs, so it gives the main results of the exact path, not its bits. These tests check
that agreement on small inputs (the fixture of the exact path and a synthetic tree whose SimplePPT
runs on the device), the determinism of the path, the independence of its results from the memory
plan, and its argument errors, for the default path and for its opt-ins neighbor_search="exact" (the
exact nearest cells in place of the Annoy index) and louvain_draws=False.
"""

import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

import child_hooks
from tenex.pseudotime import _monocle3

# Cached CUDA allocations can leave too little memory for a concurrent worker.
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"), pytest.mark.exclusive_gpu]

FIXTURE = Path(__file__).resolve().parent / "data" / "monocle3_synthetic_tiny_partition.json"


def _fixture():
    from test_monocle3_release import _fixture as load
    return load()


def _tree(cells=3000, seed=0):
    """Cells along three arms of a tree in two dimensions (three clusters, one partition)."""
    rng = np.random.RandomState(seed)
    arm = rng.randint(0, 3, cells)
    t = rng.uniform(0.0, 1.0, cells)
    directions = np.array([[1.0, 0.0], [-0.5, 0.8660254], [-0.5, -0.8660254]])
    X = t[:, None] * 6.0 * directions[arm] + rng.normal(0.0, 0.08, (cells, 2))
    order = np.argsort(t)                    # the root: the cell nearest to the center
    return X, arm.astype(np.int64) + 1, np.ones(cells, np.int64), int(order[0])


_OPT_INS = [dict(neighbor_search="annoy"), dict(neighbor_search="exact"), dict(louvain_draws=False),
            dict(neighbor_search="exact", louvain_draws=False)]


# (120 principal points: K^2 >= 10,000, so SimplePPT of the tree runs on the device, host_simpleppt)
_DEVICE_K = 120


@pytest.fixture(autouse=True)
def _no_outer_switches(hooks):
    # (the test hooks, the plan bound and share and the emulated device size unset, and the thread-start failure
    # disarmed, unless a test sets them: the tests expect the default plans, kernels, forms and threads)
    hooks(monocle3_cuda_batch=None, monocle3_cuda_warp_heap=None, monocle3_cuda_annoy_heap=None,
          monocle3_cuda_dense_trees=None, monocle3_cuda_exact_decides=None, native_plan_bytes=None, plan_share=None,
          native_device_bytes=None)
    # (the thread-start failure is read once in each extension: cleared in the two pseudotime extensions too, which
    # the tests of this file use)
    from tenex.pseudotime._ext import ext
    for device in ("cpu", "cuda"):
        ext(device).fail_thread_start_at(0)


def _run(X, root, clusters, partitions, device, **kwargs):
    kwargs.setdefault("ncenter", _DEVICE_K)
    if str(device) != "cpu":
        # (the faithful path of these tests: the Annoy index, named although it is the default;
        # test_the_default_of_the_cuda_path_is_the_annoy_index checks the default)
        kwargs.setdefault("neighbor_search", "annoy")
    return _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions,
                              device=device, return_details=True, **kwargs)


def _edges(details):
    return sorted(tuple(sorted(edge)) for edge in details["principal_graph_edges"])


def test_cuda_path_agrees_with_the_exact_path_on_the_fixture():
    data = _fixture()
    args = (data["embedding"], data["roots"].astype(np.int64), data["clusters"].astype(np.int64),
            data["partitions"].astype(np.int64))
    state = torch.from_numpy(data["rng_before"])
    cpu_pt, cpu = _run(*args, "cpu", rng_state=state, ncenter=None)
    gpu_pt, gpu = _run(*args, "cuda", rng_state=state, ncenter=None)
    assert gpu_pt.device.type == "cuda"
    assert gpu["principal_points"].device.type == "cuda"
    # Both partitions run SimplePPT with the host arithmetic, and the device steps (the Annoy search, the
    # k-means assignment, the spanning trees, the nearest points) give the values of the exact path.
    assert gpu_pt.cpu().numpy().tobytes() == cpu_pt.numpy().tobytes()
    assert torch.equal(gpu["principal_points"].cpu(), cpu["principal_points"])
    assert _edges(gpu) == _edges(cpu)
    assert torch.equal(gpu["closest_vertex"].cpu(), cpu["closest_vertex"])
    # the state after learn_graph (returned with the details) is that of the exact path
    assert torch.equal(gpu["rng_state_after"].cpu(), cpu["rng_state_after"])


def test_reference_preserves_the_graph_and_cell_order_above_the_small_partition_limit():
    from tenex.pseudotime._ext import ext

    # Separated clouds produce close distances and make the order sensitive to
    # rounding. K=160 exercises a partition that normally runs SimplePPT on CUDA.
    rng = np.random.RandomState(54)
    centers = rng.normal(0, 8, (6, 2))
    x = centers[rng.randint(0, 6, 400)] + rng.normal(0, 1.2, (400, 2))
    args = dict(clusters=np.ones(len(x), np.int64), use_partition=False, ncenter=160)
    cpu_pt, cpu = _monocle3.monocle3(x, [0], device="cpu", return_details=True, **args)
    gpu_pt, gpu = _monocle3.monocle3(x, [0], device="cuda", reference=True, return_details=True, **args)
    plan = ext("cuda").last_monocle3_plan()
    assert plan["annoy_search_pieces"] > 0 and plan["nearest_points_pieces"] > 0
    assert plan["soft_assign_pieces"] == 0
    assert gpu_pt.is_cuda
    assert gpu_pt.cpu().numpy().tobytes() == cpu_pt.numpy().tobytes()
    assert gpu["principal_graph_edges"] == cpu["principal_graph_edges"]
    for key in ("principal_points", "projection", "closest_vertex", "rng_state_after"):
        assert torch.equal(gpu[key].cpu(), cpu[key]), key
    plain = _monocle3.monocle3(x, [0], device="cuda", reference=True, **args)
    assert torch.equal(plain, gpu_pt)
    _monocle3.monocle3(x, [0], device="cuda", **args)
    assert ext("cuda").last_monocle3_plan()["soft_assign_pieces"] > 0


@pytest.mark.parametrize("options", _OPT_INS)
def test_cuda_path_agrees_with_the_exact_path_on_a_tree(options):
    X, clusters, partitions, root = _tree()
    cpu_pt, cpu = _run(X, root, clusters, partitions, "cpu")
    gpu_pt, gpu = _run(X, root, clusters, partitions, "cuda", **options)
    cpu_pt, gpu_pt = cpu_pt.numpy(), gpu_pt.cpu().numpy()
    assert np.isfinite(cpu_pt).all() and np.isfinite(gpu_pt).all()
    # the least agreement of R Monocle 3 with 16 against 1 OpenBLAS thread on 12 data sets (the pseudotime, the
    # closest vertices)
    assert stats.spearmanr(cpu_pt, gpu_pt).statistic >= 0.99989
    assert np.max(np.abs(cpu_pt - gpu_pt)) <= 0.0435 * np.ptp(cpu_pt)
    assert len(gpu["principal_point_names"]) == len(cpu["principal_point_names"])
    assert _edges(gpu) == _edges(cpu)
    assert np.mean(gpu["closest_vertex"].cpu().numpy() == cpu["closest_vertex"].numpy()) >= 0.9869


@pytest.mark.parametrize("options", _OPT_INS)
def test_cuda_path_is_deterministic(options):
    X, clusters, partitions, root = _tree(seed=1)
    first_pt, first = _run(X, root, clusters, partitions, "cuda", **options)
    second_pt, second = _run(X, root, clusters, partitions, "cuda", **options)
    assert torch.equal(first_pt, second_pt)
    assert torch.equal(first["principal_points"], second["principal_points"])
    assert torch.equal(first["projection"], second["projection"])
    assert _edges(first) == _edges(second)


_PLAN_SCRIPT = """
import sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _tree
from tenex.pseudotime import _monocle3
X, clusters, partitions, root = _tree(cells=int(sys.argv[3]), seed=3)
pt, details = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions,
                                 device="cuda", return_details=True, neighbor_search=sys.argv[2], ncenter=120)
import hashlib
digest = hashlib.sha256()
for part in (pt, details["principal_points"], details["closest_vertex"], details["projection"]):
    digest.update(part.cpu().numpy().tobytes())
digest.update(repr(sorted(tuple(sorted(edge)) for edge in details["principal_graph_edges"])).encode())
print(digest.hexdigest())
from tenex.pseudotime._ext import ext
plan = dict(ext("cuda").last_monocle3_plan())
print(plan["annoy_search_pieces"], plan["exact_search_pieces"], plan["soft_assign_pieces"],
      plan["tree_blocks_beside_soft"])
"""


def _plan_run(search, cells, **switches):
    root = str(Path(__file__).resolve().parents[1])
    result = child_hooks.run(_PLAN_SCRIPT, root, search, cells, hooks=switches)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.slow
@pytest.mark.parametrize("search", ["annoy", "exact"])
@pytest.mark.parametrize("switches", [{"monocle3_cuda_batch": 37}, {"monocle3_cuda_batch": 1000},
                                      {"native_plan_bytes": 12000000}])
def test_results_do_not_depend_on_the_memory_plan(switches, search):
    # (20,000 cells for the exact search under the bound: their neighbors take more than the 1 MiB of a block of
    # the small pool, so a bound of 12 MB, below the 20 MiB segment of such a block, splits the search)
    cells = 20000 if search == "exact" and "native_plan_bytes" in switches else 3000
    split, free = _plan_run(search, cells, **switches).split("\n"), _plan_run(search, cells).split("\n")
    assert split[0] == free[0]
    pieces, free_pieces = ([int(value) for value in run[1].split()] for run in (split, free))
    # (the free run takes one piece of each step that ran: the Annoy search or the exact search, and the soft
    # assignment; the spanning-tree steps of SimplePPT use the bytes that the soft assignment holds for them)
    assert free_pieces == ([0, 1, 1, 0] if search == "exact" else [1, 0, 1, 0])
    assert pieces[3] == 0, split
    # (the bounded runs split the search; the bound of the batches splits the soft assignment too)
    assert pieces[1 if search == "exact" else 0] > 1, split
    if "monocle3_cuda_batch" in switches:
        assert pieces[2] > 1, split


@pytest.mark.parametrize("search", ["annoy", "exact"])
def test_a_device_without_room_for_a_unit_refuses_before_the_unit(search):
    script = """
import sys
import torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _tree
from tenex.pseudotime import _monocle3
X, clusters, partitions, root = _tree(seed=4)
try:
    _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda",
                       neighbor_search=sys.argv[2])
except ValueError as error:
    print("refused", type(error).__name__, error)
"""
    root = str(Path(__file__).resolve().parents[1])
    result = child_hooks.run(script, root, search, hooks=dict(native_device_bytes=1000))
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("refused MemoryRefusalError")
    assert "bytes of device memory" in result.stdout


def test_cuda_argument_errors(hooks):
    X, clusters, partitions, root = _tree(cells=200, seed=5)
    embedding = torch.from_numpy(X)
    with pytest.raises(ValueError, match="does not exist"):
        _monocle3.monocle3(embedding, root, clusters=clusters, partitions=partitions,
                           device=f"cuda:{torch.cuda.device_count()}")
    with pytest.raises(TypeError, match="float64"):
        _monocle3.monocle3(embedding.float(), root, clusters=clusters, partitions=partitions, device="cuda")
    with pytest.raises(TypeError):
        _monocle3.monocle3(embedding, root, clusters=clusters, partitions=partitions, device=1.5)
    with pytest.raises(TypeError, match="neighbor_search"):
        _monocle3.monocle3(embedding, root, clusters=clusters, partitions=partitions, device="cuda",
                           neighbor_search=1)
    with pytest.raises(ValueError, match="neighbor_search"):
        _monocle3.monocle3(embedding, root, clusters=clusters, partitions=partitions, device="cuda",
                           neighbor_search="kd")
    with pytest.raises(TypeError, match="louvain_draws"):
        _monocle3.monocle3(embedding, root, clusters=clusters, partitions=partitions, device="cuda",
                           louvain_draws="no")
    # (options of the CUDA path: the exact path keeps the Annoy index and the draws of Monocle 3)
    for options in _OPT_INS[1:]:
        with pytest.raises(ValueError, match="options of the CUDA path"):
            _monocle3.monocle3(embedding, root, clusters=clusters, partitions=partitions, device="cpu", **options)
    hooks(monocle3_cuda_batch=0)
    with pytest.raises(ValueError, match="monocle3_cuda_batch"):
        _monocle3.monocle3(embedding, root, clusters=clusters, partitions=partitions, device="cuda")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_inputs_on_another_gpu_are_refused():
    X, clusters, partitions, root = _tree(cells=200, seed=6)
    with pytest.raises(ValueError, match="does not copy"):
        _monocle3.monocle3(torch.from_numpy(X).to("cuda:1"), root, clusters=clusters, partitions=partitions,
                           device="cuda:0")


def test_inputs_on_the_gpu_give_the_results_of_inputs_on_the_host():
    X, clusters, partitions, root = _tree(cells=500, seed=7)
    host = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda")
    on_gpu = _monocle3.monocle3(torch.from_numpy(X).cuda(), root, clusters=torch.from_numpy(clusters).cuda(),
                                partitions=partitions, device="cuda")
    assert torch.equal(host, on_gpu)


@pytest.mark.parametrize("options", _OPT_INS[1:])
def test_opt_ins_give_the_bits_of_the_default_path_on_the_fixture(options):
    # (on small inputs the replaced stages give the bits of the default ones: the exact nearest cells of the two
    # partitions are those that the Annoy index finds, and the k-means of the second partition does not depend on the
    # jitter that the skipped Louvain draws leave)
    data = _fixture()
    args = (data["embedding"], data["roots"].astype(np.int64), data["clusters"].astype(np.int64),
            data["partitions"].astype(np.int64))
    state = torch.from_numpy(data["rng_before"])
    default_pt, default = _run(*args, "cuda", rng_state=state, ncenter=None)
    pt, details = _run(*args, "cuda", rng_state=state, ncenter=None, **options)
    assert torch.equal(pt, default_pt)
    assert torch.equal(details["principal_points"], default["principal_points"])
    assert _edges(details) == _edges(default)
    assert torch.equal(details["closest_vertex"], default["closest_vertex"])
    if options.get("louvain_draws", True):
        assert torch.equal(details["rng_state_after"], default["rng_state_after"])
    else:
        # (the state after learn_graph is not that of Monocle 3 without the draws)
        assert details["rng_state_after"] is None



# ---- the steps of the CUDA path against those of the exact path (monocle3_cuda_step_check) ----

def _step(op, tensors, **options):
    from tenex.pseudotime._ext import ext
    return ext("cuda").monocle3_cuda_step_check(op, [torch.as_tensor(t) for t in tensors], options, 0)


def _lattice(side, step=1.0):
    return np.array([[step * (i % side), step * (i // side)] for i in range(side * side)], dtype=np.float64)


def _tail(K):
    # (the rows of C^T C (K x 2 times 2 x K) after the FMA-chain rows of the level-3 driver of OpenBLAS 0.3.33
    # (row blocks of 192, the last two halved to multiples of 16): (first, count) of the last (height mod 8) rows
    # of the first block whose height is not a multiple of 8, (K, 0) without; none below the driver, 2 K^2 <= 1e6)
    if 2 * K * K <= 10 ** 6:
        return K, 0

    def block(rest):
        return 192 if rest >= 384 else (rest // 2 + 15) // 16 * 16 if rest > 192 else rest

    start = block(K)
    while start < K:
        height = block(K - start)
        if height & 7:
            return start + (height & ~7), height & 7
        start += height
    return K, 0


def _tail_rows(K):
    # (the rows of the 4-row tile of that tail, which sums the two products apart for the columns below n12, the
    # columns of the 12-column tiles; one column block of the driver, K at most its 32,240 columns)
    first, count = _tail(K)
    return (list(range(first, first + 4)) if count & 4 else []), K // 12 * 12


def _fma(a, b, c):
    # (a b + c with one rounding, for finite values: math.fma from Python 3.13 on)
    return float(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def _fused_differs(C, r, c):
    # (whether the FMA chain for a point product differs from the two separate products)
    chain = _fma(C[r, 1], C[c, 1], C[r, 0] * C[c, 0])
    return chain != (C[r, 0] * C[c, 0]) + (C[r, 1] * C[c, 1])


@pytest.mark.parametrize("case", ["random", "lattice", "duplicates", "line", "random 708", "random 1000",
                                  "random 1004", "random 3000", "lattice 1024", "duplicates 1004", "few values 2000"])
def test_device_spanning_trees_are_those_of_the_exact_path(case):
    # (a unique tree from the engine; equal weights from the heap of the exact path; from about 708 points on the
    # exact path forms C^T C with the level-3 driver of its BLAS, below with its small-matrix kernel; with 708 and
    # 1004 points the last 4 rows of the driver sum the two products apart, and edges at those points weigh what
    # the exact path gives them)
    rng = np.random.default_rng(12)
    C = {"random": rng.normal(size=(300, 2)), "lattice": _lattice(15),
         "duplicates": np.repeat(rng.normal(size=(60, 2)), 3, axis=0),
         "line": np.c_[np.arange(80, dtype=np.float64), np.zeros(80)],
         "random 1000": rng.normal(size=(1000, 2)), "random 3000": rng.normal(scale=4.0, size=(3000, 2)),
         "lattice 1024": _lattice(32),
         "random 708": np.random.default_rng(708).normal(loc=3.0, size=(708, 2)),
         "random 1004": np.random.default_rng(1004).normal(loc=10.0, size=(1004, 2)),
         "duplicates 1004": np.random.default_rng(1005).normal(size=(1004, 2))[np.random.default_rng(1006).integers(
             0, 700, 1004)],
         "few values 2000": 0.25 * np.random.default_rng(2000).integers(-20, 21, size=(2000, 2)).astype(np.float64)}[case]
    out = _step("spanning_tree", [C])
    assert out["status_a"] == out["status_b"]
    assert torch.equal(out["a"], out["b"])
    assert out["message_a"] == out["message_b"]
    # (the engine finds the only minimal forest of random points and of points on a line, whose equal weights
    # leave one minimal path; the equal weights of a lattice, of repeated points and of few values leave several:
    # the heap of the exact path's tree on the costs (0), not its dense matrix (3))
    assert out["x"][0].item() == (0.0 if case.startswith(("lattice", "duplicates", "few values")) else 1.0)
    assert out["y"][0].item() == (1.0 if len(C) >= 708 else 0.0)
    assert out["x"][1:].numpy().tobytes() == out["y"][1:].numpy().tobytes()
    rows, n12 = _tail_rows(len(C))
    if case in ("random 708", "random 1004"):
        # (edges of the forest at the last 4 points whose two forms differ: the check reaches those rows)
        edges = out["a"].numpy().reshape(-1, 2)
        assert sum(_fused_differs(C, hi, lo) for lo, hi in edges if hi in rows and lo < n12) > 0


@pytest.mark.parametrize("case", ["random", "lattice", "duplicates", "tiny", "subnormal", "far", "line"])
def test_device_exact_search_is_that_of_all_pairs(case):
    # (the opt-in exact nearest cells against all pairs on the host, in the binary32 distances of the index: equal
    # distances of a lattice and of repeated cells, cells whose distances are all +0 (1e-30) or partly below the
    # normal binary32 range (2^-68), cells near 2^62)
    rng = np.random.default_rng(14)
    X = {"random": rng.normal(size=(2500, 2)), "lattice": _lattice(40),
         "duplicates": np.repeat(rng.normal(size=(400, 2)), 4, axis=0),
         "tiny": 1e-30 * rng.normal(size=(700, 2)), "subnormal": 2.0 ** -68 * rng.normal(size=(1500, 2)),
         "far": 2.0 ** 61 + 2.0 ** 50 * rng.normal(size=(1500, 2)),
         "line": np.c_[np.arange(900, dtype=np.float64), np.zeros(900)]}[case]
    out = _step("exact_search", [X], k=26)
    assert torch.equal(out["a"], out["b"])
    assert out["x"].numpy().tobytes() == out["y"].numpy().tobytes()


_ANNOY_SCRIPT = """
import sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _lattice, _step
rng = np.random.default_rng(13)
cells = [rng.normal(size=(2500, 2)), np.repeat(rng.normal(size=(400, 2)), 4, axis=0), _lattice(40),
         rng.normal(size=(9, 2)), 1e-30 * rng.normal(size=(700, 2))]
out = _step("annoy_search", cells, k=26)
assert out["status_a"] == 0 and out["status_b"] == 0, out
print(int(torch.equal(out["a"], out["b"])), int(out["x"].numpy().tobytes() == out["y"].numpy().tobytes()))
"""


@pytest.mark.parametrize("switches", [{}, {"monocle3_cuda_annoy_heap": 64}, {"monocle3_cuda_warp_heap": 64},
                                      {"monocle3_cuda_batch": 301}])
def test_device_annoy_search_is_that_of_the_exact_path(switches):
    # (several partitions in one search; heaps in shared memory, and in device memory from the start, that
    # overflow and run again; batches)
    root = str(Path(__file__).resolve().parents[1])
    result = child_hooks.run(_ANNOY_SCRIPT, root, hooks=switches)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["1", "1"]


def _random_tree(K, rng):
    parents = [int(rng.integers(0, i)) for i in range(1, K)]
    return np.array([[p, i] for i, p in enumerate(parents, start=1)], dtype=np.int64)


@pytest.mark.parametrize("shape", ["tree", "forest"])
def test_tree_solve_agrees_with_the_dense_update(shape):
    rng = np.random.default_rng(14)
    for K in (2, 7, 60, 400):
        edges = _random_tree(K, rng)
        if shape == "forest" and K > 2:
            edges = edges[rng.random(len(edges)) < 0.7]     # (components that each hold cells: col_p > 0)
        col_p = rng.uniform(0.1, 50.0, K)
        B = rng.normal(size=(K, 2))
        out = _step("tree_solve", [edges, col_p, B], gamma=0.5)
        assert out["status_a"] == 0 and out["status_b"] == 0 and out["a"].tolist() == [0]
        np.testing.assert_allclose(out["x"].numpy(), out["y"].numpy(), rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("case", ["condition", "non-finite B"])
def test_delicate_center_updates_are_left_to_the_exact_path(case):
    rng = np.random.default_rng(22)
    K = 40
    edges = _random_tree(K, rng)
    col_p = rng.uniform(0.1, 5.0, K)
    B = rng.normal(size=(K, 2))
    if case == "condition":
        col_p[:] = 1e-14             # (Q nearly singular: a reciprocal condition number below 2^-40)
    else:
        B[3, 1] = np.inf
    out = _step("tree_solve", [edges, col_p, B], gamma=0.5)
    assert out["status_a"] == 0 and out["a"].tolist() == [1]


def test_a_singular_center_update_is_rejected_as_on_the_exact_path():
    # (a component of the forest without any assignment: Q is singular there; the exact inverse decides, with
    # its status and its message)
    rng = np.random.default_rng(15)
    K = 30
    edges = _random_tree(K, rng)
    edges = edges[edges[:, 1] != 20]          # vertex 20 and its subtree leave the tree of vertex 0
    subtree, grown = {20}, True
    while grown:
        grown = False
        for parent, child in edges:
            if parent in subtree and child not in subtree:
                subtree.add(int(child))
                grown = True
    col_p = rng.uniform(0.1, 5.0, K)
    col_p[sorted(subtree)] = 0.0
    out = _step("tree_solve", [edges, col_p, rng.normal(size=(K, 2))], gamma=0.5)
    # (the elimination meets the zero pivot and leaves the update to the exact path, which rejects it)
    assert out["status_a"] == 0 and out["a"].tolist() == [1]
    assert out["status_b"] != 0 and "cannot invert" in out["message_b"]


@pytest.mark.parametrize("qval", [0.05, 0.5, 0.7])
def test_sparse_tip_connections_are_those_of_the_dense_form(qval):
    rng = np.random.default_rng(16)
    for modules, vertices in ((4, 400), (9, 900), (12, 600)):
        membership = rng.integers(1, modules + 1, vertices).astype(np.int32)
        membership[:modules] = np.arange(1, modules + 1)
        # mostly edges inside a module, some between modules; module `modules` has no link
        edges = []
        for v in range(vertices):
            for _ in range(5):
                same = rng.random() < 0.85 or membership[v] == modules
                pool = np.flatnonzero((membership == membership[v]) if same else
                                      ((membership != membership[v]) & (membership != modules)))
                edges.append((v + 1, int(rng.choice(pool)) + 1))
        tip = (rng.random(modules) < 0.5).astype(np.int8)
        out = _step("tip_connections", [np.array(edges, np.int32), membership, tip],
                    vertex_count=vertices, qval=qval)
        assert out["status_b"] == 0
        if qval > 0.5:
            assert out["status_a"] != 0        # (the sparse form does not apply; the dense one runs)
            continue
        assert out["status_a"] == 0
        assert torch.equal(out["a"], out["b"])


@pytest.mark.parametrize("case", ["clusters", "lattice", "duplicates"])
@pytest.mark.parametrize("k", [5, 60, 400])
def test_kmeans_of_the_cuda_path_is_that_of_the_exact_path(k, case):
    # (the initial assignment on the engine and the pruned scan against the host assignment and the full scan;
    # a lattice and repeated points give equal distances)
    rng = np.random.default_rng(17)
    if case == "clusters":
        centers = rng.normal(scale=8.0, size=(30, 2))
        X = centers[rng.integers(0, 30, 6000)] + rng.normal(size=(6000, 2))
    elif case == "lattice":
        X = _lattice(80, 0.5)
    else:
        X = np.repeat(rng.normal(size=(1500, 2)), 4, axis=0)
    out = _step("kmeans_scan", [X], k=k, seed=5)
    assert out["status_a"] == out["status_b"] == 0
    assert torch.equal(out["a"], out["b"])
    assert out["x"].numpy().tobytes() == out["y"].numpy().tobytes()


def test_several_partitions_with_simpleppt_on_the_device_agree_with_the_exact_path():
    # (two partitions of 4,000 cells with 120 principal points each: K^2 >= 10,000, SimplePPT on the device)
    X1, clusters1, _, root = _tree(cells=4000, seed=18)
    X2, clusters2, _, _ = _tree(cells=4000, seed=19)
    X = np.r_[X1, X2 + np.array([40.0, 0.0])]
    clusters = np.r_[clusters1, clusters2 + 3]
    partitions = np.r_[np.ones(4000, np.int64), np.full(4000, 2, np.int64)]
    cpu_pt, cpu = _run(X, root, clusters, partitions, "cpu")
    gpu_pt, gpu = _run(X, root, clusters, partitions, "cuda")
    cpu_pt, gpu_pt = cpu_pt.numpy(), gpu_pt.cpu().numpy()
    finite = np.isfinite(cpu_pt)
    assert np.array_equal(finite, np.isfinite(gpu_pt)) and finite.sum() == 4000
    assert stats.spearmanr(cpu_pt[finite], gpu_pt[finite]).statistic >= 0.99989
    assert np.max(np.abs(cpu_pt[finite] - gpu_pt[finite])) <= 0.0435 * np.ptp(cpu_pt[finite])
    assert _edges(gpu) == _edges(cpu)
    assert torch.equal(gpu["rng_state_after"].cpu(), cpu["rng_state_after"])


@pytest.mark.parametrize("options", _OPT_INS)
def test_the_details_do_not_change_the_pseudotime(options):
    # (without the details the Louvain draws of the last partition are skipped)
    X, clusters, partitions, root = _tree(cells=2000, seed=20)
    partitions = np.where(np.arange(2000) % 2 == 0, 1, 2).astype(np.int64)
    plain = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda",
                               ncenter=_DEVICE_K, **options)
    detailed, _ = _run(X, root, clusters, partitions, "cuda", **options)
    assert torch.equal(plain, detailed)


_CAPPED_SCRIPT = """
import json, os, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from tenex.pseudotime import _monocle3
from tenex.pseudotime._ext import ext
source = sys.argv[2]
if source:
    # (the zebrafish input of the bench: X.f64 cells x 2, clusters.i32, partitions.i32, roots.i64)
    X = np.fromfile(os.path.join(source, "X.f64")).reshape(-1, 2)
    clusters = np.fromfile(os.path.join(source, "clusters.i32"), dtype=np.int32).astype(np.int64)
    partitions = np.fromfile(os.path.join(source, "partitions.i32"), dtype=np.int32).astype(np.int64)
    root = int(np.fromfile(os.path.join(source, "roots.i64"), dtype=np.int64)[0])
else:
    # (the shape of that input: 26,022 cells in 14 partitions of its sizes, with its counts of clusters)
    rng = np.random.default_rng(21)
    sizes = [10430, 4429, 4411, 3441, 1685, 675, 312, 180, 146, 114, 65, 48, 44, 42]
    counts = [7, 4, 2, 3] + [1] * 10
    X, clusters, partitions, first = [], [], [], 1
    for p, (size, count) in enumerate(zip(sizes, counts)):
        arm = rng.integers(0, count, size)
        t = rng.uniform(0, 1, size)
        angle = 2 * np.pi * arm / max(count, 1)
        X.append(np.c_[t * 5 * np.cos(angle) + 20 * p, t * 5 * np.sin(angle)] + rng.normal(0, 0.05, (size, 2)))
        clusters.append(first + arm)
        partitions.append(np.full(size, p + 1))
        first += count
    X, clusters, partitions = np.concatenate(X), np.concatenate(clusters), np.concatenate(partitions)
    root = 0
_monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda",
                   neighbor_search="annoy")
print(json.dumps(dict(ext("cuda").last_monocle3_plan())))
"""


def test_a_capped_plan_keeps_the_soft_assignment_in_one_piece(request):
    # (the hook native_plan_bytes of 30 MB splits the Annoy search, whose block then stays in the cache of the
    # allocator; the soft assignments after it hold far less than the cap and keep every cell in one piece; the
    # option --monocle3-zebrafish names a folder with the zebrafish input of the bench, else an input of its shape)
    root = str(Path(__file__).resolve().parents[1])
    source = request.config.getoption("monocle3_zebrafish", default=None) or ""
    result = child_hooks.run(_CAPPED_SCRIPT, root, source, hooks=dict(native_plan_bytes=30000000), timeout=600)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout.strip().splitlines()[-1])
    assert plan["annoy_search_pieces"] > 1, plan          # (the cap splits the search)
    assert plan["soft_assign_pieces"] == 1, plan
    assert plan["kmeans_assign_pieces"] == 1 and plan["nearest_points_pieces"] == 1, plan


@pytest.mark.slow
@pytest.mark.parametrize("search", ["annoy", "exact"])
def test_every_capacity_runs_or_refuses_with_the_typed_refusal(search):
    # (the hook native_device_bytes from the least unit of the first step up to the whole call: each call gives the
    # bits of the free device or refuses a unit of a later step with MemoryRefusalError, never another error)
    script = """
import sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _tree
from tenex.pseudotime import _monocle3
X, clusters, partitions, root = _tree(seed=4)
import hashlib
try:
    pt, details = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions,
                                     device="cuda", neighbor_search=sys.argv[2], ncenter=120, return_details=True)
    digest = hashlib.sha256(pt.cpu().numpy().tobytes())
    digest.update(details["principal_points"].cpu().numpy().tobytes())
    digest.update(details["closest_vertex"].cpu().numpy().tobytes())
    print("ran", digest.hexdigest())
except Exception as error:
    print("refused", type(error).__name__)
"""
    root = str(Path(__file__).resolve().parents[1])
    outcomes = []
    for capacity in [2 ** e for e in range(20, 31)]:
        result = child_hooks.run(script, root, search, hooks=dict(native_device_bytes=capacity))
        assert result.returncode == 0, result.stderr
        outcomes.append(result.stdout.split())
    free = child_hooks.run(script, root, search)
    reference = free.stdout.split()
    assert reference[0] == "ran", free.stderr
    for outcome in outcomes:
        assert outcome == reference or outcome == ["refused", "MemoryRefusalError"], outcomes
    assert outcomes[-1] == reference and outcomes[0] == ["refused", "MemoryRefusalError"], outcomes
    # (a capacity that runs the call is followed by larger ones that run it too)
    first = next(i for i, outcome in enumerate(outcomes) if outcome == reference)
    assert all(outcome == reference for outcome in outcomes[first:]), outcomes


def test_a_partition_beyond_the_device_search_runs_beside_the_others():
    # (the cells of one partition between 0.8 and 1.2 times 2^63, beyond 2^62 in magnitude, whose binary32 squared
    # distances stay finite: its Annoy search runs on the host, as the exact path; the other partition on the
    # device; a root in each partition; the results agree with the exact path)
    X1, clusters1, _, root1 = _tree(cells=1500, seed=23)
    X2, clusters2, _, root2 = _tree(cells=1500, seed=24)
    far = X2 * 2.0 ** 58 + 2.0 ** 63
    assert np.abs(far.astype(np.float32)).min() > 2.0 ** 62
    X = np.r_[X1, far]
    clusters = np.r_[clusters1, clusters2 + 3]
    partitions = np.r_[np.ones(1500, np.int64), np.full(1500, 2, np.int64)]
    roots = np.array([root1, 1500 + root2])
    cpu_pt, cpu = _run(X, roots, clusters, partitions, "cpu", ncenter=None)
    gpu_pt, gpu = _run(X, roots, clusters, partitions, "cuda", ncenter=None)
    from tenex.pseudotime._ext import ext
    plan = dict(ext("cuda").last_monocle3_plan())
    assert (plan["host_searches"], plan["annoy_searches"], plan["annoy_search_most_indices"]) == (1, 1, 1), plan
    cpu_pt, gpu_pt = cpu_pt.numpy(), gpu_pt.cpu().numpy()
    cpu_edges, gpu_edges = _edges(cpu), _edges(gpu)
    finite = np.isfinite(cpu_pt)
    assert finite[1500:].all()
    assert np.array_equal(finite, np.isfinite(gpu_pt))
    assert stats.spearmanr(cpu_pt[finite], gpu_pt[finite]).statistic >= 0.99989
    assert gpu_edges == cpu_edges


# ---- host threads of the call ----

_THREADS_SCRIPT = """
import hashlib, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _tree
from tenex.pseudotime import _monocle3
parts = [_tree(cells=1500, seed=30 + p) for p in range(4)]
X = np.concatenate([x + np.array([30.0 * p, 0.0]) for p, (x, _, _, _) in enumerate(parts)])
clusters = np.concatenate([c + 3 * p for p, (_, c, _, _) in enumerate(parts)])
partitions = np.repeat(np.arange(1, 5), 1500)
torch.set_num_threads(int(sys.argv[3]))
pt, details = _monocle3.monocle3(torch.from_numpy(X), parts[0][3], clusters=clusters, partitions=partitions,
                                 device=sys.argv[2], return_details=True)
digest = hashlib.sha256(pt.cpu().numpy().tobytes())
digest.update(details["principal_points"].cpu().numpy().tobytes())
print(torch.get_num_threads(), digest.hexdigest())
"""


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_results_do_not_depend_on_the_host_threads(device):
    # (the Annoy indices of the partitions built on 1, 4 or 16 threads on the CUDA path; the steps over the cells
    # of the exact path on as many threads: torch.set_num_threads in the child, the setting that the paths follow,
    # whatever OMP_NUM_THREADS and MKL_NUM_THREADS of the environment make its default)
    root = str(Path(__file__).resolve().parents[1])
    digests = set()
    for threads in ("1", "4", "16"):
        result = subprocess.run([sys.executable, "-c", _THREADS_SCRIPT, root, device, threads],
                                env=child_hooks.environment(dict(OMP_NUM_THREADS=threads)), capture_output=True,
                                text=True)
        assert result.returncode == 0, result.stderr
        count, digest = result.stdout.split()
        assert count == threads
        digests.add(digest)
    assert len(digests) == 1


_FORK_SCRIPT = """
import os, signal, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _tree
from tenex.pseudotime import _monocle3
torch.set_num_threads(4)
X, clusters, partitions, root = _tree(cells=3000, seed=31)
first = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions,
                           device=sys.argv[2]).cpu()
pid = os.fork()
if pid == 0:
    signal.alarm(120)          # (a hang ends the child with SIGALRM)
    try:
        again = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions,
                                   device=sys.argv[3]).cpu()
        os._exit(0 if torch.equal(again, first) or sys.argv[3] != sys.argv[2] else 3)
    except Exception as error:
        print(type(error).__name__, str(error)[:200], flush=True)
        os._exit(4)
_, status = os.waitpid(pid, 0)
print("child", os.WIFEXITED(status), os.WEXITSTATUS(status) if os.WIFEXITED(status) else os.WTERMSIG(status))
"""


def _fork_run(parent, child):
    root = str(Path(__file__).resolve().parents[1])
    result = subprocess.run([sys.executable, "-c", _FORK_SCRIPT, root, parent, child], capture_output=True,
                            text=True, timeout=300, env=child_hooks.environment())
    assert result.returncode == 0, result.stderr
    return result.stdout.split("\n")


@pytest.mark.parametrize("parent", ["cuda", "cpu"])
def test_a_forked_child_runs_the_exact_path(parent):
    # (after the CUDA path, which starts its threads with tenex_threads::start and joins them: no thread pool of the
    # host is left for the child, and a child cannot use CUDA after its parent did; after the exact path, whose
    # threads in the parent leave a thread pool of the host steps that must not hang in the child)
    assert _fork_run(parent, "cpu")[-2] == "child True 0"


_INTERRUPT_SCRIPT = """
import signal, sys
import numpy as np, torch
signal.signal(signal.SIGINT, signal.default_int_handler)   # (a child of a background job starts with SIGINT ignored)
from tenex.pseudotime import _monocle3
torch.set_num_threads(8)
rng = np.random.default_rng(32)
cells = 250_000
X = np.concatenate([rng.normal(size=(cells, 2)) + np.array([50.0 * p, 0.0]) for p in range(4)])
clusters = np.repeat(np.arange(1, 5), cells)
partitions = np.repeat(np.arange(1, 5), cells)
torch.zeros(1, device="cuda")
print("start", flush=True)
_monocle3.monocle3(torch.from_numpy(X), 0, clusters=clusters, partitions=partitions, device="cuda")
print("finished", flush=True)
"""


@pytest.mark.parametrize("switches", [{}, {"fail_thread_start": 1}])
def test_an_interrupt_ends_the_call_after_the_indices_being_built(switches):
    # (four partitions of 250,000 cells, their Annoy indices built at once on the worker threads, a few seconds
    # each, or one after another on the calling thread when no worker starts: an interrupt one second into the
    # builds ends the call with KeyboardInterrupt once the indices being built are built)
    import signal
    import time
    child = child_hooks.popen(_INTERRUPT_SCRIPT, hooks=switches, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True)
    try:
        assert child.stdout.readline().strip() == "start"
        time.sleep(1.0)
        child.send_signal(signal.SIGINT)
        sent = time.monotonic()
        out, err = child.communicate(timeout=120)
        elapsed = time.monotonic() - sent
    finally:
        if child.poll() is None:
            child.kill()
    assert "KeyboardInterrupt" in err and "finished" not in out, (out, err)
    # (a loose bound, beside the load of the host: the builds of the four partitions take a few seconds)
    assert elapsed < 60.0, elapsed


def test_soft_assignment_on_the_device_agrees_with_binary64_sums():
    rng = np.random.default_rng(33)
    X = np.concatenate([rng.normal(scale=2.0, size=(4000, 2)), rng.normal(loc=8.0, size=(1000, 2))])
    C = X[rng.choice(len(X), 150, replace=False)] + rng.normal(scale=0.01, size=(150, 2))
    for sigma in (0.01, 1.0):
        out = _step("soft_assign", [X, C], sigma=sigma)
        assert out["a"].tolist() == [1, 1] and out["b"].tolist() == [1, 1]
        np.testing.assert_allclose(out["x"].numpy(), out["y"].numpy(), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("case", ["random", "ties"])
def test_nearest_points_on_the_device_are_those_of_the_exact_path(case):
    # (two groups of points; cells inside and far outside the boxes of their groups; with ties, points on a
    # lattice and cells at equal distances from several of them)
    rng = np.random.default_rng(34)
    if case == "random":
        Y = rng.normal(size=(300, 2))
        cells = rng.normal(scale=3.0, size=(5000, 2))
    else:
        Y = _lattice(12)
        cells = np.concatenate([_lattice(23, 0.5), np.array([[100.0, 100.0], [-50.0, 5.5]])])
    point_group = (np.arange(len(Y)) % 2).astype(np.int64)
    cell_group = (np.arange(len(cells)) % 2).astype(np.int64)
    out = _step("nearest_points", [cells, Y, point_group, cell_group])
    assert torch.equal(out["a"], out["b"])


@pytest.mark.parametrize("case", ["random", "coincident"])
def test_largest_tree_edge_is_that_of_the_exact_path(case):
    rng = np.random.default_rng(35)
    C = rng.normal(size=(400, 2))
    if case == "coincident":
        C = np.repeat(C[:100], 4, axis=0)       # (zero distances: no edge)
    out = _step("largest_edge", [C])
    assert out["x"].numpy().tobytes() == out["y"].numpy().tobytes()


_PARTITIONS_SCRIPT = """
import hashlib, json, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _tree
from tenex.pseudotime import _monocle3
from tenex.pseudotime._ext import ext
torch.set_num_threads(4)
parts = [_tree(cells=1200 + 400 * p, seed=40 + p) for p in range(3)]
X = np.concatenate([x + np.array([30.0 * p, 0.0]) for p, (x, _, _, _) in enumerate(parts)])
clusters = np.concatenate([c + 3 * p for p, (_, c, _, _) in enumerate(parts)])
partitions = np.concatenate([np.full(len(x), p + 1) for p, (x, _, _, _) in enumerate(parts)])
pt = _monocle3.monocle3(torch.from_numpy(X), parts[0][3], clusters=clusters, partitions=partitions,
                        device="cuda", neighbor_search=sys.argv[2])
print(hashlib.sha256(pt.cpu().numpy().tobytes()).hexdigest())
print(json.dumps(dict(ext("cuda").last_monocle3_plan())))
"""


@pytest.mark.slow
@pytest.mark.parametrize("search", ["annoy", "exact"])
@pytest.mark.parametrize("switches", [{}, {"native_plan_bytes": 40000000},
                                      {"native_plan_bytes": 40000000, "monocle3_cuda_annoy_heap": 4096},
                                      {"fail_thread_start": 1}, {"fail_thread_start": 2}])
def test_several_partitions_keep_their_bits_in_every_plan(switches, search):
    # (three partitions of fewer than 2^15 cells: one search for all of them, in one launch when its queries
    # fit, also in a room of 40 MB with the heaps in shared memory; with heaps of 4,096 places in device memory,
    # one partition after another in batches in that room; the Annoy builds on two workers, on the calling thread
    # when the first worker cannot start, and on the one worker that started when the second cannot)
    root = str(Path(__file__).resolve().parents[1])
    runs = []
    for extra in ({}, switches):
        result = child_hooks.run(_PARTITIONS_SCRIPT, root, search, hooks=extra)
        assert result.returncode == 0, result.stderr
        digest, plan = result.stdout.strip().splitlines()[-2:]
        runs.append((digest, json.loads(plan)))
    assert runs[1][0] == runs[0][0]
    # (no index to build with the exact search; two workers of the four host threads beside the calling thread and
    # the helper)
    workers = 0 if search == "exact" else {1: 0, 2: 1}.get(switches.get("fail_thread_start"), 2)
    assert runs[0][1]["annoy_build_workers"] == (0 if search == "exact" else 2), runs
    assert runs[1][1]["annoy_build_workers"] == workers, runs
    if search == "annoy":
        assert runs[0][1]["annoy_groups_pieces"] == 1 and runs[0][1]["annoy_search_pieces"] == 1
        for run in runs:
            assert (run[1]["annoy_searches"], run[1]["annoy_search_most_indices"]) == (1, 3), run[1]
        bounded = "monocle3_cuda_annoy_heap" in switches
        assert runs[1][1]["annoy_groups_pieces"] == (3 if bounded else 1), runs[1][1]
        assert (runs[1][1]["annoy_search_pieces"] > 1) == bounded, runs[1][1]


_DECIDES_SCRIPT = """
import hashlib, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _edges, _run, _tree
X, clusters, partitions, root = _tree(seed=50)
pt, details = _run(X, root, clusters, partitions, sys.argv[2])
digest = hashlib.sha256(pt.cpu().numpy().tobytes())
digest.update(details["principal_points"].cpu().numpy().tobytes())
digest.update(details["closest_vertex"].cpu().numpy().tobytes())
digest.update(repr(_edges(details)).encode())
print(digest.hexdigest())
"""


@pytest.mark.parametrize("iteration", ["1", "2"])
def test_a_partition_that_the_exact_path_decides_gets_its_values(iteration):
    # (the hook monocle3_cuda_exact_decides: SimplePPT of the tree, on the device until that iteration, then again from
    # the start with the exact host arithmetic, as at a zero pivot; the other steps give the values of the exact
    # path, so the call gives its bits; without the switch the device arithmetic of SimplePPT does not)
    root = str(Path(__file__).resolve().parents[1])

    def run(device, **switches):
        result = child_hooks.run(_DECIDES_SCRIPT, root, device, hooks=switches)
        assert result.returncode == 0, result.stderr
        return result.stdout.split()[-1]

    cpu = run("cpu")
    assert run("cuda", monocle3_cuda_exact_decides=iteration) == cpu
    assert run("cuda") != cpu


@pytest.mark.parametrize("switch, value", [("monocle3_cuda_exact_decides", "0"),
                                           ("monocle3_cuda_exact_decides", "x"),
                                           ("monocle3_cuda_annoy_heap", "12"),
                                           ("monocle3_cuda_annoy_heap", "8192"),
                                           ("monocle3_cuda_warp_heap", "4096"),
                                           ("monocle3_cuda_batch", ""),
                                           ("monocle3_cuda_dense_trees", "0"),
                                           ("monocle3_cuda_dense_trees", "")])
def test_the_test_switches_are_checked_before_the_call(hooks, switch, value):
    X, clusters, partitions, root = _tree(cells=200, seed=51)
    hooks(**{switch: value})
    with pytest.raises(ValueError, match=switch):
        _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda")


def _modules_graph(sizes, links, rng):
    """Cells of consecutive modules (one-based, `sizes` cells each), a chain of edges inside each module and
    `links[(a, b)]` random edges between the modules a and b (one-based cells)."""
    starts = np.cumsum([0] + list(sizes))
    cluster = np.concatenate([np.full(size, module + 1, np.int32) for module, size in enumerate(sizes)])
    edges = [(starts[module] + i + 1, starts[module] + i + 2) for module, size in enumerate(sizes)
             for i in range(size - 1)]
    for (a, b), count in links.items():
        edges += [(starts[a - 1] + 1 + int(rng.integers(sizes[a - 1])), starts[b - 1] + 1 + int(rng.integers(sizes[b - 1])))
                  for _ in range(count)]
    return cluster, np.array(edges, dtype=np.int32)


_PATH5 = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
_STAR = np.array([[0, 1], [1, 2], [0, 3], [3, 4], [0, 5], [5, 6]])


@pytest.mark.parametrize("case", ["pairs", "no pair", "single module", "labels with a gap"])
def test_device_loop_closure_is_that_of_the_exact_path(case):
    # (connect_tips: the loop tree, the status and the message of the CUDA path and of the exact path for a star of
    # three arms whose tips share many connection edges, a path of five principal points without such edges, one
    # k-means module, and modules 1, 2 and 4 only. The stop of Monocle 3
    # on exactly one pair of tips is not reached: the q matrix is symmetric, and the one pair of a tip with itself
    # needs a module without links, whose pairs with every other tip qualify too)
    rng = np.random.default_rng(15)
    ratio = 10.0
    if case == "pairs":
        tree = _STAR
        C = np.array([[0, 0], [1, 0], [2, 0], [-0.5, 0.87], [-1, 1.73], [-0.5, -0.87], [-1, -1.73]])
        links = {(1, 2): 5, (2, 3): 5, (1, 4): 5, (4, 5): 5, (1, 6): 5, (6, 7): 5, (3, 5): 2000, (5, 7): 2000,
                 (3, 7): 2000}
        cluster, edges = _modules_graph([60] * 7, links, rng)
    elif case == "no pair":
        tree, C = _PATH5, np.c_[np.arange(5.0), np.zeros(5)]
        cluster, edges = _modules_graph([60] * 5, {(1, 2): 5, (2, 3): 5, (3, 4): 5, (4, 5): 5}, rng)
    elif case == "single module":
        tree, C = _PATH5[:2], np.c_[np.arange(3.0), np.zeros(3)]
        cluster, edges = _modules_graph([150], {}, rng)
    else:
        tree, C = _PATH5[:3], np.c_[np.arange(4.0), np.zeros(4)]
        cluster, edges = _modules_graph([60] * 4, {(1, 2): 5, (2, 4): 5}, rng)
        cluster[cluster == 3] = 4
    out = _step("connect_tips", [C, tree, cluster, edges], qval=0.05, euclidean_distance_ratio=ratio,
                geodesic_distance_ratio=1.0 / 3.0)
    assert (out["status_a"], out["message_a"]) == (out["status_b"], out["message_b"])
    assert out["x"].numpy().tobytes() == out["y"].numpy().tobytes()
    if case == "labels with a gap":
        assert "not consecutive" in out["message_a"], out["message_a"]
    elif case == "single module":
        assert out["status_a"] != 0
    else:
        assert out["status_a"] == 0
        loops = int((out["x"].numpy() != 0).sum() // 2) - len(tree)
        assert loops == (3 if case == "pairs" else 0), loops


@pytest.mark.parametrize("case", ["tree", "zero lengths"])
def test_device_projection_is_that_of_the_exact_path(case):
    # (the projection and ordering of the CUDA path against the exact path: a tree of principal points and its
    # cells, and a second partition of two principal points at one place with every cell on them, so that no edge
    # of its projected graph has a positive length (a warning))
    rng = np.random.default_rng(16)
    Y = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.5], [2.0, -0.5]])
    edges = np.array([[0, 1], [1, 2], [1, 3]])
    cells = Y[rng.integers(0, 4, 400)] + rng.normal(scale=0.2, size=(400, 2))
    partition = np.ones(400, np.int32)
    roots = np.array([int(np.argmin(np.abs(cells).sum(axis=1)))])
    if case == "zero lengths":
        Y = np.r_[Y, [[40.0, 40.0], [40.0, 40.0]]]
        edges = np.r_[edges, [[4, 5]]]
        cells = np.r_[cells, np.full((30, 2), 40.0)]
        partition = np.r_[partition, np.full(30, 2, np.int32)]
        roots = np.r_[roots, 400]
    out = _step("projection", [Y, edges, cells, partition, roots])
    assert (out["status_a"], out["message_a"]) == (out["status_b"], out["message_b"])
    assert out["status_a"] == 0
    assert torch.equal(out["a"], out["b"])
    assert out["x"].numpy().tobytes() == out["y"].numpy().tobytes()
    assert ("no edge of this component has a positive length" in out["message_a"]) == (case == "zero lengths")


@pytest.mark.parametrize("order", ["small first", "large first"])
def test_the_largest_partition_is_searched_alone_after_smaller_ones(order):
    # (a partition of 2^15 cells or more that is not the first is searched alone, so that the partitions before
    # it run while its index is built; else one search for every partition; the results agree with the exact
    # path)
    from tenex.pseudotime._ext import ext
    small, large = _tree(cells=2000, seed=60), _tree(cells=34000, seed=61)
    parts = [small, large] if order == "small first" else [large, small]
    X = np.concatenate([x + np.array([30.0 * p, 0.0]) for p, (x, _, _, _) in enumerate(parts)])
    clusters = np.concatenate([c + 3 * p for p, (_, c, _, _) in enumerate(parts)])
    partitions = np.concatenate([np.full(len(x), p + 1) for p, (x, _, _, _) in enumerate(parts)])
    pt, _ = _run(X, parts[0][3], clusters, partitions, "cuda", ncenter=None)
    plan = dict(ext("cuda").last_monocle3_plan())
    expected = (2, 1) if order == "small first" else (1, 2)
    assert (plan["annoy_searches"], plan["annoy_search_most_indices"]) == expected, plan
    cpu_pt, _ = _run(X, parts[0][3], clusters, partitions, "cpu", ncenter=None)
    finite = np.isfinite(cpu_pt.numpy())
    assert np.array_equal(finite, np.isfinite(pt.cpu().numpy()))
    assert stats.spearmanr(cpu_pt.numpy()[finite], pt.cpu().numpy()[finite]).statistic >= 0.99989


_HELPER_SCRIPT = """
import hashlib, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + "/tests")      # (the helpers of this file; tenex is that of the test session)
from test_monocle3_cuda import _tree
from tenex.pseudotime import _monocle3
torch.set_num_threads(int(sys.argv[2]))
parts = [_tree(cells=1200 + 400 * p, seed=70 + p) for p in range(3)]
X = np.concatenate([x + np.array([30.0 * p, 0.0]) for p, (x, _, _, _) in enumerate(parts)])
clusters = np.concatenate([c + 3 * p for p, (_, c, _, _) in enumerate(parts)])
partitions = np.concatenate([np.full(len(x), p + 1) for p, (x, _, _, _) in enumerate(parts)])
pt, details = _monocle3.monocle3(torch.from_numpy(X), parts[0][3], clusters=clusters, partitions=partitions,
                                 device="cuda", return_details=True)
digest = hashlib.sha256(pt.cpu().numpy().tobytes())
digest.update(details["rng_state_after"].cpu().numpy().tobytes())
from tenex.pseudotime._ext import ext
plan = dict(ext("cuda").last_monocle3_plan())
print(plan["helper_draws"], plan["helper_kmeans_ahead"], plan["helper_threads"])
print(digest.hexdigest())
"""


@pytest.mark.slow
@pytest.mark.parametrize("threads, switches", [("1", {}), ("2", {"fail_thread_start": 1}), ("2", {}), ("8", {})])
def test_the_louvain_draws_and_the_next_k_means_give_the_same_bits_on_every_thread(threads, switches):
    # (the Louvain draws of a partition and the k-means of the next one on the calling thread with one host thread
    # or when the helper cannot start (two host threads: the helper is the first thread started), else on the
    # helper beside SimplePPT; the pseudotime and the state after learn_graph the same bits)
    root = str(Path(__file__).resolve().parents[1])
    runs = {}
    for key, (count, extra) in {"one": ("1", {}), "this": (threads, switches)}.items():
        result = child_hooks.run(_HELPER_SCRIPT, root, count, hooks=extra)
        assert result.returncode == 0, result.stderr
        tasks, digest = result.stdout.strip().splitlines()[-2:]
        runs[key] = (tuple(int(v) for v in tasks.split()), digest)
    assert runs["this"][1] == runs["one"][1]
    # (the draws of each of the three partitions were scheduled before its own SimplePPT, and the k-means of the
    # second and the third before the SimplePPT of the partition before them; on helper threads with two host
    # threads or more when they start: all but the first when it cannot)
    draws, ahead, helpers = runs["this"][0]
    assert (draws, ahead) == (3, 2) and runs["one"][0] == (3, 2, 0), runs
    assert helpers == (0 if threads == "1" else 2 if switches else 3), runs


def test_an_error_of_the_k_means_run_ahead_is_that_of_the_exact_path():
    # (the second partition repeats two points, fewer distinct points than its centers: its k-means, run ahead
    # on the helper beside the first partition, fails with the error of the exact path when the loop reaches it)
    X1, clusters1, _, root = _tree(cells=1500, seed=80)
    X2 = np.repeat(np.array([[40.0, 0.0], [41.0, 0.5]]), 300, axis=0)
    X = np.r_[X1, X2]
    clusters = np.r_[clusters1, np.full(600, 9)]
    partitions = np.r_[np.ones(1500, np.int64), np.full(600, 2, np.int64)]
    from tenex.pseudotime._ext import ext
    errors = []
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for device in ("cpu", "cuda"):
            with pytest.raises(Exception) as caught:
                _run(X, root, clusters, partitions, device, ncenter=None)
            errors.append((type(caught.value), str(caught.value)))
        plan = dict(ext("cuda").last_monocle3_plan())
    finally:
        torch.set_num_threads(threads)
    assert errors[1] == errors[0], errors
    assert "fewer distinct data points" in errors[0][1]
    assert plan["helper_kmeans_ahead"] == 1 and plan["helper_threads"] == 1, plan


@pytest.mark.parametrize("case", ["norms overflow", "twice a norm overflows", "a cost overflows", "large costs",
                                  "not a number", "a cost overflows in the last rows", "large costs in the last rows"])
def test_device_spanning_trees_refuse_as_the_exact_path(case):
    # (coordinates whose squared norms overflow; a norm whose double overflows; norms whose doubles are finite with
    # the cost of two opposite points not; large points in one direction, whose costs are all finite; a NaN
    # coordinate; and the last two cases among 708 points with the large points in rows 706 and 707, where the
    # exact path forms C^T C with the level-3 driver and its last 4 rows (704 to 707) apart: the CUDA path refuses
    # as the exact path, which written out apart in the check forms the other side, or both give the same forest)
    rng = np.random.default_rng(17)
    C = rng.normal(size=(708 if "last rows" in case else 50, 2))
    if case == "norms overflow":
        C[3] = [1e155, 1e155]
    elif case == "twice a norm overflows":
        C[3] = [7.1e153, 7.1e153]
    elif case.startswith("a cost overflows"):
        C[-2 if "last rows" in case else 3] = [5e153, 5e153]
        C[-1 if "last rows" in case else 7] = [-5e153, -5e153]
    elif case.startswith("large costs"):
        C[-2 if "last rows" in case else 3] = [5e153, 5e153]
        C[-1 if "last rows" in case else 7] = [5.000001e153, 5.000001e153]
    else:
        C[3, 1] = np.nan
    out = _step("spanning_tree", [C])
    assert out["status_a"] == out["status_b"], out
    assert out["y"][0].item() == (1.0 if "last rows" in case else 0.0)
    if case.startswith("large costs"):
        assert out["status_a"] == 0 and torch.equal(out["a"], out["b"]), out
        assert out["x"][1:].numpy().tobytes() == out["y"][1:].numpy().tobytes()
        # (the cost matrix of the exact path decides, norms near the overflow)
        assert out["x"][0].item() == 2.0
    else:
        assert out["status_a"] != 0, out


@pytest.mark.parametrize("scale", ["normal", "far", "lattice"])
def test_device_costs_are_those_of_the_exact_path(scale):
    # (every entry of the lower triangle of the cost matrix of SimplePPT, the diagonal included, bit for bit: the
    # weights of the engine on the device and the costs of the host form against the cost matrix of the exact path,
    # for numbers of points below and above the level-3 driver of its BLAS (708 points), with tails of 1 to 7 rows
    # and without: the 4-row tile of a tail (number of points mod 8 in 4..7 in the last row block) sums the two
    # products apart, where the FMA chain alone differs from the exact path; its 1- and 2-row tiles (tails of 1
    # to 3 rows) are the chain, which the CUDA path reads from the tail all the same; of a lattice too)
    rng = np.random.default_rng(23)
    sizes = (1, 2, 7, 12, 50, 300, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 719, 900, 1000, 1001, 1002, 1003,
             1004, 1015, 2000, 3004, 5540)
    tiles = []
    for K in sizes:
        if scale == "lattice":
            C = _lattice(int(np.ceil(np.sqrt(K))), 0.37)[:K]
        else:
            C = rng.normal(loc=0.0 if scale == "normal" else 1e3, size=(K, 2))
        out = _step("costs", [C])
        assert out["status_a"] == out["status_b"] == 0, out
        assert out["x"][:3].tolist() == [K * (K + 1) / 2, 0.0, 0.0], (K, out["a"][:20], out["b"][:20])
        assert (out["x"][4].item() > 0) == (_tail(K)[1] > 0), (K, out["x"])   # (data that tell the forms apart)
        assert out["y"].tolist() == [1.0 if 2 * K * K > 10 ** 6 else 0.0, *_tail(K)], (K, out["y"])
        # (the costs of the FMA chain alone, without the tail, against those of the exact path)
        if _tail_rows(K)[0]:
            tiles.append(out["x"][3].item())
        else:
            assert out["x"][3].item() == 0.0, (K, out["x"])
    # (11 sizes with a 4-row tile: 708 to 711, 716, 719, 900, 1004, 1015, 3004, 5540; 6 with tails of 1 to 3 rows,
    # whose chain the checks above compare: 713 to 715, 1001 to 1003)
    assert len(tiles) == 11 and all(t > 0 for t in tiles), tiles
    assert sum(1 for K in sizes if 0 < _tail(K)[1] < 4) == 6


@pytest.mark.parametrize("case", ["plain", "scaled", "cells within a factor 2", "a far point", "the switch",
                                  "equal points", "a single point", "cells at the origin", "sigma 0", "gamma 0",
                                  "gamma -0.5", "sigma 0 and scaled cells"])
def test_simpleppt_on_the_device_and_the_cases_left_to_the_exact_path(case):
    # (cells of a tree and 120 points among them: SimplePPT on the device; the same scaled until four times the
    # largest squared norm overflows, sigma scaled with the squares, and scaled until only eight times it does: left
    # to the exact path before the first step (ExactReason 2); the plain cells with one point that far: at the
    # start of the first iteration (3); with the test switch at the second iteration (5); equal points, whose
    # spanning tree on C0 is the reference error of the exact path, and a single point, whose reference error
    # follows the first objective: the statuses and messages of the exact path from the device; cells at the
    # origin, whose first center update puts every point there: the reference error of the trees of the second
    # iteration left to the exact path (4); sigma 0, which the engine does not take, and gamma 0 or below (6), the
    # first reason when the cells are scaled too)
    X, _, _, _ = _tree()
    C0 = X[np.random.default_rng(5).choice(len(X), _DEVICE_K, replace=False)]
    scale = {"scaled": 7.2e153, "cells within a factor 2": 5.5e153, "sigma 0 and scaled cells": 7.2e153}.get(case)
    s = scale / np.abs(X).max() if scale is not None else 1.0
    X, C0 = X * s, C0 * s
    if case == "a far point":
        C0[7] = [7.2e153, 0.0]
    elif case == "equal points":
        C0[:] = 0.0   # (at the origin: every cost, the diagonal too, is +0)
    elif case == "a single point":
        C0 = C0[:1]
    elif case == "cells at the origin":
        X = np.zeros_like(X)
    with np.errstate(over="ignore"):
        norms = np.concatenate([(X ** 2).sum(axis=1), (C0 ** 2).sum(axis=1)])
        assert np.isfinite(2 * norms.max())
        far = ("scaled", "a far point", "sigma 0 and scaled cells")
        assert np.isfinite(4 * norms.max() * (1 + 2.0 ** -50)) == (case not in far)
        assert np.isfinite(8 * norms.max() * (1 + 2.0 ** -50)) == (case not in far + ("cells within a factor 2",))
    options = dict(maxiter=10, eps=1e-5, gamma={"gamma 0": 0.0, "gamma -0.5": -0.5}.get(case, 0.5),
                   sigma=0.0 if case.startswith("sigma 0") else 0.01 * s * s)
    if case != "plain":   # (the switch unset when the option is not given)
        options["decide_at"] = 2 if case == "the switch" else 0
    out = _step("simpleppt", [X, C0], **options)
    expected = {"scaled": [1, 2], "cells within a factor 2": [1, 2], "a far point": [1, 3], "the switch": [1, 5],
                "cells at the origin": [1, 4], "sigma 0": [1, 6], "gamma 0": [1, 6], "gamma -0.5": [1, 6],
                "sigma 0 and scaled cells": [1, 6]}.get(case, [0, 0])
    assert out["a"].tolist() == expected, out
    if case in ("equal points", "a single point"):
        assert out["status_a"] == out["status_b"] == 4 and out["message_a"] == out["message_b"] != "", out
    elif case == "cells at the origin":
        assert out["status_a"] == 0 and out["status_b"] == 4, out
    elif case in ("sigma 0", "gamma 0", "gamma -0.5", "sigma 0 and scaled cells"):
        assert out["status_a"] == 0 and out["message_a"] == "", out
    else:
        assert out["status_a"] == 0 and out["status_b"] == 0, out
    if case == "plain":
        np.testing.assert_allclose(out["x"].numpy(), out["y"].numpy(), rtol=0, atol=1e-9)


@pytest.mark.parametrize("sigma", [1e-310, 5e-303])
def test_soft_assignment_sums_infinite_terms_as_the_exact_path(sigma):
    # (cells far from the points with a subnormal sigma, every term of the objective -inf, and with a small one,
    # finite terms near -1e306 whose sum leaves the binary64 range: the sum of the engine is -inf, as the binary80
    # sum of the exact path (the reference of the check) gives it, where a double-double sum gives NaN)
    rng = np.random.default_rng(36)
    X = rng.normal(size=(3000, 2))
    C = rng.normal(loc=50.0, size=(150, 2))
    out = _step("soft_assign", [X, C], sigma=sigma)
    assert out["x"][-1].item() == -np.inf and out["y"][-1].item() == -np.inf, (out["x"][-1], out["y"][-1])


def test_spanning_trees_on_equal_weights_from_the_dense_matrix(hooks):
    # (the test switch of the dense cost matrix on equal weights: the same forest and weights as the exact path, from
    # its tnx_traj::mst on the matrix (form 3) instead of its heap on the costs (form 0))
    C = 0.25 * np.random.default_rng(2000).integers(-20, 21, size=(2000, 2)).astype(np.float64)
    forms = {}
    for switch in ("", "1"):
        if switch:
            hooks(monocle3_cuda_dense_trees=switch)
        out = _step("spanning_tree", [C])
        assert out["status_a"] == out["status_b"] == 0 and torch.equal(out["a"], out["b"]), out
        assert out["x"][1:].numpy().tobytes() == out["y"][1:].numpy().tobytes()
        forms[switch] = (out["x"][0].item(), out["a"])
    assert forms[""][0] == 0.0 and forms["1"][0] == 3.0 and torch.equal(forms[""][1], forms["1"][1])
    # (a unique tree stays that of the engine with the switch)
    hooks(monocle3_cuda_dense_trees="1")
    unique = _step("spanning_tree", [np.random.default_rng(12).normal(size=(300, 2))])
    assert unique["x"][0].item() == 1.0 and torch.equal(unique["a"], unique["b"]), unique
    hooks(monocle3_cuda_dense_trees="2")
    with pytest.raises(ValueError, match="monocle3_cuda_dense_trees"):
        _step("spanning_tree", [C])


def test_the_cuda_path_takes_eps_zero():
    # (eps 0: SimplePPT on the device runs maxiter iterations, where a large eps stops at the second)
    X, clusters, partitions, root = _tree()
    counts = {}
    for eps in (0, 1.0):
        _, details = _run(X, root, clusters, partitions, "cuda", eps=eps, maxiter=6)
        counts[eps] = [len(p["objectives"]) for p in details["partitions"]]
    assert counts[0] == [6] and counts[1.0] == [2], counts


def test_the_default_of_the_cuda_path_is_the_annoy_index():
    """neighbor_search=None is the Annoy index on every device, as learn_graph of Monocle 3 1.4.27 (nn.method
    "annoy" by default): on a GPU the bits of neighbor_search="annoy" (the index built and searched), and
    neighbor_search="exact" an explicit option (no index built or searched); on the CPU the exact path."""
    from tenex.pseudotime._ext import ext
    X, clusters, partitions, root = _tree(cells=800, seed=71)
    default = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda")
    plan = dict(ext("cuda").last_monocle3_plan())
    assert plan["annoy_searches"] >= 1, plan
    annoy = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda",
                               neighbor_search="annoy")
    assert torch.equal(default, annoy)
    _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions, device="cuda",
                       neighbor_search="exact")
    plan = dict(ext("cuda").last_monocle3_plan())
    assert plan["annoy_searches"] == 0, plan
    cpu_default = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions)
    cpu_annoy = _monocle3.monocle3(torch.from_numpy(X), root, clusters=clusters, partitions=partitions,
                                   neighbor_search="annoy")
    assert torch.equal(cpu_default, cpu_annoy)
