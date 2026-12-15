"""Input rules of tenex.pseudotime: the one device rule of every function, the checks that run before any
computation, and the refusals and warnings of inputs that the methods cannot use.

- The device rule (tenex.pseudotime._arguments.input_device): device=None runs on the device of the inputs (the CPU
  for NumPy input), device="auto" keeps inputs on their GPU and runs CPU inputs on the current GPU when CUDA is
  available. Every function accepts both values (the Monocle 3 functions keep "cpu" as their default), and a call on
  a GPU holds that GPU for the whole call (call_scope).
- output="cupy" with a call on the CPU raises ValueError before any computation (dpt, paga, simpleppt).
- DPT and PAGA with eigensolver "native" or "arpack" need four cells (three cells make the Krylov subspace of eigsh
  invariant, and SciPy restarts it from an unseeded random vector); "lanczos" takes three.
- steps.transitions_sym and steps.diffusion_map refuse a CSR matrix that is not square; steps.diffusion_map takes a
  CSR transition matrix.
- monocle3 checks the arguments that the input decides before its UMAP and cluster_cells steps.
- run("monocle3", input_dtype="float32") takes principal components, from which the UMAP step runs.
- Slingshot: unsigned labels are labels at every value, a membership column without cells cannot be an end cluster
  (a start cluster there warns), cluster_names are distinct, and the message of non-finite data names data.
- monocle3_simpleppt_approximate refuses on both paths a sigma for which every soft weight rounds to 1.
- The cell order (PseudotimeResult.order, trajectory_grn) refuses NaN pseudotime in the lineage and warns about
  infinite pseudotime, as tenex.load_scrna does.
- PAGA on the CPU gives the cluster connectivities of the CUDA path for many clusters.
"""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.pseudotime import steps

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA is not available")


def _pcs(n=200, d=10, seed=0):
    return np.random.RandomState(seed).randn(n, d).astype(np.float32)


@contextlib.contextmanager
def _recorded_scopes():
    """The GPUs that each call takes (the pending list of call_scope)."""
    import tenex.pseudotime._calls as calls
    original = calls.call_scope
    log = []

    @contextlib.contextmanager
    def recording(pending=()):
        log.append(list(pending))
        with original(pending=pending):
            yield

    calls.call_scope = recording
    try:
        yield log
    finally:
        calls.call_scope = original


# ----------------------------------------------------------------------------------------------- the device rule

def test_none_runs_on_the_device_of_numpy_input():
    x = _pcs()
    assert tnx.pseudotime.dpt(x, 0).device.type == "cpu"
    assert tnx.pseudotime.paga(x, np.arange(200) % 3, 0).device.type == "cpu"
    assert steps.knn(x, 5)[0].device.type == "cpu"
    assert steps.scanpy_neighbors(x, 15)[0].device.type == "cpu"
    assert tnx.pseudotime.slingshot(x[:, :3], np.arange(200) % 3).device.type == "cpu"


@needs_cuda
def test_auto_runs_on_the_current_gpu_and_holds_it():
    x = _pcs()
    for call in (lambda: tnx.pseudotime.dpt(x, 0, device="auto"),
                 lambda: tnx.pseudotime.paga(x, np.arange(200) % 3, 0, device="auto"),
                 lambda: steps.knn(x, 5, device="auto")[0],
                 lambda: tnx.pseudotime.slingshot(x[:, :3], np.arange(200) % 3, device="auto"),
                 lambda: tnx.pseudotime.monocle3_simpleppt_approximate(x[:, :2].astype(np.float64), 0, n_nodes=10,
                                                                       device="auto")):
        with _recorded_scopes() as log:
            value = call()
        assert value.device == torch.device("cuda", torch.cuda.current_device())
        assert log[0] == [torch.cuda.current_device()]


@needs_cuda
def test_none_keeps_a_cuda_input_on_its_gpu_and_holds_it():
    x = torch.as_tensor(_pcs()).cuda()
    with _recorded_scopes() as log:
        value = tnx.pseudotime.dpt(x, 0)
    assert value.device == x.device
    assert log[0] == [x.device.index]
    with _recorded_scopes() as log:
        assert tnx.pseudotime.dpt(_pcs(), 0)[0].device.type == "cpu"
    assert log[0] == []                     # a call on the CPU holds no GPU


def test_dpt_bits_do_not_depend_on_the_device_rule():
    x = _pcs()
    on_cpu = tnx.pseudotime.dpt(x, 0)
    assert torch.equal(on_cpu, tnx.pseudotime.dpt(x, 0, device="cpu"))
    if CUDA:
        assert torch.equal(on_cpu, tnx.pseudotime.dpt(x, 0, device="auto").cpu())


@needs_cuda
def test_slingshot_auto_and_none_with_cuda_input():
    x = _pcs()[:, :3]
    labels = np.arange(200) % 3
    on_cpu = tnx.pseudotime.slingshot(x, labels, device="cpu")
    assert torch.equal(on_cpu, tnx.pseudotime.slingshot(x, labels, device="auto").cpu())
    on_gpu = tnx.pseudotime.slingshot(torch.as_tensor(x).cuda(), labels)
    assert on_gpu.is_cuda
    assert torch.equal(on_cpu, on_gpu.cpu())


def test_monocle3_functions_accept_none_and_auto():
    rng = np.random.RandomState(0)
    pcs = rng.randn(120, 6)
    for device in (None, "auto", "cpu"):
        if device == "auto" and CUDA:
            continue            # (the CUDA path: the main results, tested in test_monocle3_cuda)
        embedding = steps.umap_embedding(pcs, device=device)
        assert embedding.device.type == "cpu"
        clusters = steps.cluster_cells(embedding.embedding, device=device)
        assert clusters.device.type == "cpu"


def test_cupy_output_on_the_cpu_is_refused_before_computation(monkeypatch):
    import tenex.pseudotime._ext as pext
    import tenex.pseudotime._slingshot as slingshot_module
    x = _pcs()
    monkeypatch.setattr(pext, "ext", lambda *a, **k: pytest.fail("native work before the refusal"))
    monkeypatch.setattr(slingshot_module, "ext", lambda *a, **k: pytest.fail("native work before the refusal"))
    for call in (lambda: tnx.pseudotime.dpt(x, 0, device="cpu", output="cupy"),
                 lambda: tnx.pseudotime.paga(x, np.arange(200) % 3, 0, device="cpu", output="cupy"),
                 lambda: tnx.pseudotime.slingshot(x, np.arange(200) % 3, device="cpu", output="cupy"),
                 lambda: tnx.pseudotime.slingshot(x, np.arange(200) % 3, output="cupy"),
                 lambda: tnx.pseudotime.monocle3_simpleppt_approximate(x[:, :2], 0, n_nodes=5, device="cpu",
                                                                       output="cupy")):
        with pytest.raises(ValueError, match="output='cupy'"):
            call()


# ------------------------------------------------------------------------------------------- DPT and its steps

def test_three_cells_need_the_lanczos_solver():
    x = np.random.RandomState(1).randn(3, 5).astype(np.float32)
    with pytest.raises(ValueError, match="at least four cells"):
        tnx.pseudotime.dpt(x, 0, n_comps=3, n_dcs=2, device="cpu")
    with pytest.raises(ValueError, match="at least four cells"):
        tnx.pseudotime.paga(x, np.array([0, 1, 1]), 0, n_comps=3, n_dcs=2, device="cpu")
    pt = tnx.pseudotime.dpt(x, 0, n_comps=3, n_dcs=2, device="cpu", eigensolver="lanczos")
    assert pt.shape == (3,) and float(pt[0]) == 0.0
    four = np.random.RandomState(1).randn(4, 5).astype(np.float32)
    assert tnx.pseudotime.dpt(four, 0, n_comps=3, n_dcs=2, device="cpu").shape == (4,)


def test_non_square_csr_is_refused():
    crow = torch.tensor([0, 1, 2] + [2] * 198, dtype=torch.int64)
    matrix = torch.sparse_csr_tensor(crow, torch.tensor([1, 0]), torch.tensor([1.0, 1.0]), size=(200, 300))
    with pytest.raises(ValueError, match="square"):
        steps.transitions_sym(matrix)
    with pytest.raises(ValueError, match="square"):
        steps.diffusion_map(matrix, 5)


def test_diffusion_map_takes_a_csr_transition_matrix():
    x = _pcs()
    idx, dist = steps.scanpy_neighbors(x, 15, device="cpu")
    conn = steps.umap_connectivities(idx, dist)
    evals, evecs = steps.diffusion_map(steps.transitions_sym(conn), 15)
    pt = steps.dpt_from_diffmap(evals, evecs, 0, 10, conn)
    assert torch.equal(pt, tnx.pseudotime.dpt(x, 0, device="cpu"))


# ---------------------------------------------------------------------------------------------------- Monocle 3

@pytest.mark.parametrize("arguments", [
    dict(root_cells=10**6),
    dict(root_cells=0, ncenter=1),
    dict(root_cells=0, random_seed="x"),
    dict(root_cells=0, random_seed=1, rng_state=np.zeros(626, np.int32)),
    dict(root_cells=0, cell_names=["a"]),
    dict(root_cells=0, partitions=np.ones(400, np.int64)),
    dict(root_cells=0, clusters=np.ones(400, np.int64)),
    dict(root_cells=0, maxiter=0),
])
def test_monocle3_checks_before_the_umap_step(monkeypatch, arguments):
    import tenex.pseudotime._monocle3_cells as cells
    monkeypatch.setattr(cells, "umap_embedding", lambda *a, **k: pytest.fail("the UMAP step ran"))
    monkeypatch.setattr(cells, "cluster_cells", lambda *a, **k: pytest.fail("cluster_cells ran"))
    pcs = np.random.RandomState(0).randn(400, 10)
    root = arguments.pop("root_cells")
    with pytest.raises((TypeError, ValueError)):
        tnx.pseudotime.monocle3(pcs, root, **arguments)


def test_run_monocle3_with_clusters_only_is_refused_before_computation(monkeypatch):
    import tenex.pseudotime._monocle3_cells as cells
    monkeypatch.setattr(cells, "umap_embedding", lambda *a, **k: pytest.fail("the UMAP step ran"))
    pcs = np.random.RandomState(0).randn(300, 10)
    with pytest.raises(ValueError, match="partitions are required"):
        tnx.pseudotime.run("monocle3", pcs, root=0, clusters=np.ones(300, np.int64))


def test_run_monocle3_takes_float32_principal_components(monkeypatch):
    import tenex.pseudotime._monocle3 as m3
    seen = {}

    def fake(embedding, root_cells, **kwargs):
        seen["dtype"] = embedding.dtype
        return torch.zeros(int(embedding.shape[0]), dtype=torch.float64)

    monkeypatch.setattr(tnx.pseudotime, "monocle3", fake)
    pcs = np.random.RandomState(0).randn(300, 10)
    tnx.pseudotime.run("monocle3", pcs, root=0, input_dtype="float32")
    assert seen["dtype"] == torch.float32
    with pytest.raises(ValueError, match="float64"):
        tnx.pseudotime.run("monocle3", pcs[:, :2], root=0, input_dtype="float32")
    assert m3 is not None


# ----------------------------------------------------------------------------------------------------- Slingshot

def _branches(n=40, seed=0):
    rng = np.random.RandomState(seed)
    centers = np.array([[0.0, 0.0], [3.0, 0.0], [6.0, 2.0], [6.0, -2.0]])
    return np.concatenate([c + 0.3 * rng.randn(n, 2) for c in centers])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_slingshot_unsigned_labels_are_labels_at_every_value(dtype):
    x = _branches()
    top = np.iinfo(dtype).max
    labels = np.repeat(np.array([top, 1, 2, 3], dtype=dtype), 40)
    reference = tnx.pseudotime.slingshot(x, labels, start_cluster=int(top), device="cpu")
    tensor = torch.from_numpy(labels)
    same = tnx.pseudotime.slingshot(x, tensor, start_cluster=int(top), device="cpu")
    assert torch.allclose(reference, same, rtol=0, atol=0, equal_nan=True)
    assert reference.shape[1] == 2
    assert not bool(torch.isnan(reference).all(1).any())
    if CUDA:
        on_gpu = tnx.pseudotime.slingshot(x, tensor.cuda(), start_cluster=int(top), device="cuda")
        assert torch.allclose(reference, on_gpu.cpu(), rtol=0, atol=0, equal_nan=True)


def test_slingshot_membership_columns_without_cells():
    x = _branches()
    membership = np.zeros((160, 5))
    membership[np.arange(160), np.repeat(np.arange(4), 40)] = 1.0
    with pytest.raises(ValueError, match="end_cluster"):
        tnx.pseudotime.slingshot(x, membership, start_cluster=1, end_cluster=[5], device="cpu")
    with pytest.warns(UserWarning, match="start_cluster"):
        tnx.pseudotime.slingshot(x, membership, start_cluster=5, device="cpu")


def test_slingshot_cluster_names_must_be_distinct():
    x = _branches()
    membership = np.zeros((160, 4))
    membership[np.arange(160), np.repeat(np.arange(4), 40)] = 1.0
    with pytest.raises(ValueError, match="distinct"):
        tnx.pseudotime.slingshot(x, membership, cluster_names=["a", "a", "b", "c"], start_cluster="a",
                                 device="cpu")


def test_slingshot_names_data_in_its_finite_message():
    x = _branches()
    x[3, 0] = np.nan
    with pytest.raises(ValueError, match="^data must contain only finite coordinates"):
        tnx.pseudotime.slingshot(x, np.repeat(np.arange(4), 40), device="cpu")


def test_slingshot_overflow_message_names_both_causes():
    with pytest.raises(RuntimeError, match="overflows"):
        tnx.pseudotime.slingshot(_branches() * 1e300, np.repeat(np.arange(4), 40), device="cpu")


# --------------------------------------------------------------------------------------------- approximate SimplePPT

@pytest.mark.parametrize("path", ["tiled", "dense"])
def test_simpleppt_refuses_a_sigma_without_information(path):
    x = np.random.RandomState(0).randn(300, 2)
    devices = ["cpu"] + (["cuda"] if CUDA else [])
    for device in devices:
        with pytest.raises(ValueError, match="sigma is so large"):
            tnx.pseudotime.monocle3_simpleppt_approximate(x, 0, n_nodes=10, sigma=1e300, path=path, device=device)
        pt = tnx.pseudotime.monocle3_simpleppt_approximate(x, 0, n_nodes=10, path=path, device=device)
        assert float(pt.max()) > 1.0


# ---------------------------------------------------------------------------------------------------- cell order

def test_order_refuses_nan_and_warns_about_infinite_pseudotime():
    pt = torch.tensor([0.3, 0.1, float("inf"), 0.2])
    result = tnx.pseudotime.PseudotimeResult("custom", pt)
    with pytest.warns(UserWarning, match="infinite pseudotime"):
        order = result.order()
    assert order.tolist() == [1, 3, 0, 2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result.lineage_mask()                       # the mask has no order: no warning
        tnx.pseudotime.PseudotimeResult("custom", torch.tensor([0.3, 0.1])).order()
    with pytest.raises(ValueError, match="NaN pseudotime"):
        tnx.pseudotime.PseudotimeResult("custom", torch.tensor([0.3, float("nan")])).order()
    # cells outside a lineage of a weighted result take no part
    weighted = tnx.pseudotime.PseudotimeResult("custom", torch.tensor([[0.3], [float("nan")], [0.1]]),
                                               torch.tensor([[1.0], [0.0], [1.0]]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert weighted.order(0).tolist() == [2, 0]


def test_dpt_with_two_components_warns_in_the_order():
    rng = np.random.RandomState(0)
    x = np.concatenate([rng.randn(100, 5), 1000.0 + rng.randn(100, 5)]).astype(np.float32)
    result = tnx.pseudotime.run("dpt", x, root=0, device="cpu")
    assert bool(torch.isinf(result.pseudotime).any())
    with pytest.warns(UserWarning, match="infinite pseudotime"):
        result.order()


# ------------------------------------------------------------------------------------------------------------ PAGA

@needs_cuda
def test_paga_cpu_connectivities_of_many_clusters_equal_cuda():
    x = _pcs(n=1200)
    clusters = np.arange(1200) % 400
    _, cpu = tnx.pseudotime.paga(x, clusters, 0, device="cpu", return_details=True)
    _, gpu = tnx.pseudotime.paga(x, clusters, 0, device="cuda", return_details=True)
    for key in ("cluster_connectivities", "cluster_connectivities_tree"):
        a, b = cpu[key], gpu[key]
        a = a.to_dense() if a.layout != torch.strided else a
        b = b.to_dense() if b.layout != torch.strided else b
        assert torch.equal(a, b.cpu())
