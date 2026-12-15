"""tenex.pseudotime.run and PseudotimeResult: adapters, lineages, cell order, errors."""

import importlib.util
import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.pseudotime import PseudotimeResult
from tenex.pseudotime._api import as_tensor

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
NATIVE_ORDER = importlib.util.find_spec("tenex._ext.native_pipeline") is not None
needs_order = pytest.mark.skipif(not NATIVE_ORDER, reason="the native pipeline extension is not installed")


def _branching(n=300, seed=17):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    branch = np.where(np.arange(n) % 2, 1.0, -1.0)
    X = np.c_[3 * t, branch * np.maximum(t - 0.45, 0) * 2, np.sin(3 * t)]
    X += rng.normal(scale=0.03, size=X.shape)
    clusters = np.minimum((t * 6).astype(np.int64), 5)
    clusters[(t > 0.65) & (branch < 0)] = 6
    pca = np.ascontiguousarray(X @ rng.normal(size=(3, 12)) + rng.normal(scale=0.02, size=(n, 12)))
    return pca.astype(np.float32), X.astype(np.float64), clusters


def _bits(tensor):
    array = np.ascontiguousarray(tensor.detach().cpu().numpy())
    return array.view(np.uint8)


def _expected_order(pseudotime, mask=None):
    values = np.asarray(pseudotime).astype(np.float32)
    cells = np.arange(len(values)) if mask is None else np.nonzero(mask)[0]
    return cells[np.argsort(values[cells], kind="stable")]


# ---------------------------------------------------------------------------
# run() against the method functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_run_dpt_equals_dpt(device):
    pca, _, _ = _branching()
    result = tnx.pseudotime.run("dpt", pca, root=3, device=device)
    direct = tnx.pseudotime.dpt(pca, 3, device=device)
    assert isinstance(result, PseudotimeResult)
    assert result.method == "dpt"
    assert result.device.type == device
    assert result.lineages == ("all",)
    assert result.weights is None
    assert result.details["root"] == 3
    assert np.array_equal(_bits(result.pseudotime), _bits(direct))
    assert bool(result.lineage_mask().all())


def test_run_device_auto_and_explicit():
    pca, _, _ = _branching()
    assert tnx.pseudotime.run("dpt", pca, root=0, device="cpu").device == torch.device("cpu")
    tensor = torch.from_numpy(pca)
    assert tnx.pseudotime.run("dpt", tensor, root=0, device="cpu").device == torch.device("cpu")
    if torch.cuda.is_available():
        auto_res = tnx.pseudotime.run("dpt", pca, root=0, device="auto")
        assert auto_res.device.type == "cuda"
        host_default = tnx.pseudotime.run("dpt", pca, root=0)
        assert host_default.device == torch.device("cpu")
        on_gpu = tnx.pseudotime.run("dpt", tensor.cuda(), root=0)
        assert on_gpu.device.type == "cuda"
        assert torch.equal(on_gpu.pseudotime, auto_res.pseudotime)
        assert on_gpu.cpu().device == torch.device("cpu")
        assert on_gpu.to_torch()["pseudotime"].data_ptr() == on_gpu.pseudotime.data_ptr()


@pytest.mark.parametrize("device", DEVICES)
def test_run_paga_equals_paga(device):
    pca, _, clusters = _branching()
    result = tnx.pseudotime.run("paga", pca, root=0, clusters=clusters, device=device,
                                return_details=True)
    direct = tnx.pseudotime.paga(pca, clusters, 0, device=device)
    assert np.array_equal(_bits(result.pseudotime), _bits(direct))
    assert "cluster_connectivities" in result.details


@pytest.mark.parametrize("device", DEVICES)
def test_run_slingshot_lineages_and_masks(device):
    _, trajectory, clusters = _branching()
    result = tnx.pseudotime.run("slingshot", trajectory, clusters=clusters, start_cluster=0,
                                device=device)
    direct = tnx.pseudotime.slingshot(trajectory, clusters, start_cluster=0, device=device)
    assert np.array_equal(_bits(result.pseudotime), _bits(direct))
    assert result.pseudotime.ndim == 2
    assert result.n_lineages == result.pseudotime.shape[1] >= 2
    assert result.lineages == tuple(f"Lineage{i + 1}" for i in range(result.n_lineages))
    assert len(result.details["lineage_clusters"]) == result.n_lineages
    for index, name in enumerate(result.lineages):
        mask = result.lineage_mask(name)
        assert mask.device == result.device
        assert torch.equal(mask, result.weights[:, index] > 0)
        # Slingshot leaves NaN exactly outside the lineage.
        assert torch.equal(mask, ~torch.isnan(result.pseudotime[:, index]))
        assert torch.equal(result.lineage_mask(index), mask)
    with pytest.raises(ValueError, match="select one with lineage"):
        result.lineage_mask()
    with pytest.raises(KeyError, match="unknown lineage"):
        result.lineage_index("Lineage99")
    with pytest.raises(IndexError):
        result.lineage_index(result.n_lineages)
    with pytest.raises(TypeError):
        result.lineage_index(True)


def test_run_monocle3_cpu_and_no_cuda_fallback():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 60)
    embedding = np.c_[t * 4, np.sin(3 * t)] + rng.normal(scale=0.02, size=(60, 2))
    clusters = np.minimum((t * 3).astype(np.int64), 2) + 1
    result = tnx.pseudotime.run("monocle3", embedding, root=0, clusters=clusters,
                                use_partition=False)
    direct = tnx.pseudotime.monocle3(embedding, [0], clusters=clusters, use_partition=False)
    assert np.array_equal(_bits(result.pseudotime), _bits(direct))
    assert result.details["root_cells"] == [0]
    if torch.cuda.is_available():
        gpu_res = tnx.pseudotime.run("monocle3", embedding, root=0, clusters=clusters,
                                     use_partition=False, device="cuda")
        assert gpu_res.device.type == "cuda"
        assert gpu_res.pseudotime.shape == result.pseudotime.shape
        np.testing.assert_allclose(gpu_res.pseudotime.cpu().numpy(), result.pseudotime.numpy(), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------

def test_as_tensor_shares_memory():
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    tensor = as_tensor(array)
    assert tensor.data_ptr() == array.ctypes.data
    assert as_tensor(tensor) is tensor
    sparse = pytest.importorskip("scipy.sparse")
    with pytest.raises(TypeError, match="dense"):
        as_tensor(sparse.csr_matrix(array))


@pytest.mark.cuda
def test_cupy_and_dlpack_inputs_are_zero_copy():
    cupy = pytest.importorskip("cupy")
    pca, _, _ = _branching()
    array = cupy.asarray(pca)
    tensor = as_tensor(array)
    assert tensor.is_cuda and tensor.data_ptr() == array.data.ptr
    from_cupy = tnx.pseudotime.run("dpt", array, root=0)
    from_torch = tnx.pseudotime.run("dpt", torch.from_numpy(pca).cuda(), root=0)
    assert from_cupy.device.type == "cuda"
    assert torch.equal(from_cupy.pseudotime, from_torch.pseudotime)


@pytest.mark.cuda
def test_input_on_another_gpu_is_rejected():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    tensor = torch.zeros((10, 3), device="cuda:1")
    with pytest.raises(ValueError, match="does not copy between GPUs"):
        as_tensor(tensor, device="cuda:0")


def test_anndata_input_and_output():
    anndata = pytest.importorskip("anndata")
    pandas = pytest.importorskip("pandas")
    pca, trajectory, clusters = _branching()
    names = [f"c{i}" for i in range(len(pca))]
    adata = anndata.AnnData(
        X=np.zeros((len(pca), 2), dtype=np.float32),
        obs=pandas.DataFrame({"cl": pandas.Categorical(clusters.astype(str))}, index=names))
    adata.obsm["X_pca"] = pca
    adata.obsm["X_traj"] = trajectory
    by_name = tnx.pseudotime.run("dpt", adata, root="c5")
    by_index = tnx.pseudotime.run("dpt", pca, root=5)
    assert torch.equal(by_name.pseudotime, by_index.pseudotime)
    paga = tnx.pseudotime.run("paga", adata, root=0, cluster_key="cl", device="cpu")
    direct = tnx.pseudotime.paga(pca, adata.obs["cl"], 0, device="cpu")
    assert torch.equal(paga.pseudotime, direct)

    by_name.write_to_anndata(adata)
    assert np.array_equal(adata.obs["tenex_pseudotime"].to_numpy(), by_name.pseudotime.cpu().numpy())
    assert adata.uns["tenex_pseudotime"]["method"] == "dpt"
    assert adata.uns["tenex_pseudotime"]["lineages"] == ["all"]

    sling = tnx.pseudotime.run("slingshot", adata, basis="X_traj", cluster_key="cl",
                               start_cluster="0")
    sling.write_to_anndata(adata, key_added="sling")
    uns = adata.uns["sling"]
    assert uns["pseudotime_columns"] == [f"sling_{name}" for name in sling.lineages]
    assert uns["weight_columns"] == [f"sling_weight_{name}" for name in sling.lineages]
    first = adata.obs["sling_Lineage1"].to_numpy()
    assert np.array_equal(np.isnan(first), np.isnan(sling.pseudotime[:, 0].cpu().numpy()))
    with pytest.raises(KeyError, match="obsm"):
        tnx.pseudotime.run("dpt", adata, root=0, basis="X_missing")
    with pytest.raises(TypeError, match="cluster_key"):
        tnx.pseudotime.run("paga", adata, root=0, clusters="cl")


def test_to_numpy():
    pseudotime = torch.tensor([[0.1, 0.2], [0.3, float("nan")]], dtype=torch.float64)
    weights = torch.tensor([[1.0, 0.5], [0.2, 0.0]], dtype=torch.float64)
    result = PseudotimeResult("custom", pseudotime, weights)
    host = result.to_numpy()
    assert host["lineages"] == ["lineage1", "lineage2"]
    assert host["pseudotime"].dtype == np.float64 and host["weights"].shape == (2, 2)
    mask = weights > 0
    compact = PseudotimeResult("custom", pseudotime, mask).to_numpy(output_dtype="float16")
    assert compact["pseudotime"].dtype == np.float16
    assert compact["weights"].dtype == np.bool_
    np.testing.assert_array_equal(compact["weights"], mask.numpy())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["dpt", "paga", "slingshot", "monocle3"])
def test_explicit_pseudotime_input_dtype(method, device):
    if method == "monocle3" and device == "cuda":
        pytest.skip("Monocle 3 runs on CPU")
    if method == "monocle3":
        t = np.linspace(0, 1, 60)
        embedding = np.c_[t * 4, np.sin(3 * t)] + np.random.default_rng(3).normal(scale=0.02, size=(60, 2))
        source, dtype = embedding.astype(np.float32), np.float64
        options = dict(root=[0], clusters=np.minimum((t * 3).astype(np.int64), 2) + 1, use_partition=False)
    else:
        pca, _, labels = _branching()
        source, dtype = pca.astype(np.float64), np.float32
        options = {"start_cluster": 0} if method == "slingshot" else {"root": 0}
        if method != "dpt":
            options["clusters"] = labels
    expected = tnx.pseudotime.run(method, source.astype(dtype), device=device, **options)
    got = tnx.pseudotime.run(method, source, device=device, input_dtype=dtype, **options)
    np.testing.assert_array_equal(_bits(got.pseudotime), _bits(expected.pseudotime))


# ---------------------------------------------------------------------------
# Cell order
# ---------------------------------------------------------------------------

def _awkward_pseudotime(n=500, seed=5, nan=False):
    """Pseudotime with equal values (also equal only in float32), infinities and signed zeros; with ``nan`` also
    NaN values, which the cell order refuses (as load_scrna does)."""
    rng = np.random.default_rng(seed)
    values = rng.random(n)
    values[::9] = values[4]                    # equal values
    values[10:20] = 0.5 + np.arange(10) * 1e-12  # distinct in float64, equal in float32
    values[26] = np.inf
    values[27] = -np.inf
    values[28] = -0.0
    values[29] = 0.0
    values[31] = np.inf
    if nan:
        values[25] = np.nan
        values[30] = np.nan
    return values


@needs_order
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_order_is_the_stable_float32_order(device, dtype):
    values = _awkward_pseudotime().astype(dtype)
    result = PseudotimeResult("custom", torch.as_tensor(values, device=device))
    with pytest.warns(UserWarning, match="infinite pseudotime"):
        order = result.order()
    assert order.device.type == device and order.dtype == torch.int64
    assert np.array_equal(order.cpu().numpy(), _expected_order(values))
    # a NaN pseudotime has no place in the order (the rule of load_scrna)
    with pytest.raises(ValueError, match="NaN pseudotime"):
        PseudotimeResult("custom", torch.as_tensor(_awkward_pseudotime(nan=True).astype(dtype),
                                                   device=device)).order()


@needs_order
@pytest.mark.parametrize("device", DEVICES)
def test_order_selects_lineage_cells(device):
    values = _awkward_pseudotime()
    rng = np.random.default_rng(9)
    weights = np.where(rng.random((len(values), 2)) < 0.6, rng.random((len(values), 2)), 0.0)
    pseudotime = np.where(weights > 0, values[:, None], np.nan)
    result = PseudotimeResult("custom", torch.as_tensor(pseudotime, device=device),
                              torch.as_tensor(weights, device=device), ("a", "b"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # (the infinite pseudotime of some cells)
        for index, name in enumerate(result.lineages):
            expected = _expected_order(pseudotime[:, index], weights[:, index] > 0)
            assert np.array_equal(result.order(name).cpu().numpy(), expected)
        shared = PseudotimeResult("custom", torch.as_tensor(values, device=device),
                                  torch.as_tensor(weights > 0, device=device))
        assert np.array_equal(shared.order(1).cpu().numpy(), _expected_order(values, weights[:, 1] > 0))
        assert np.array_equal(shared.order().cpu().numpy(), _expected_order(values))


@needs_order
def test_order_matches_load_scrna():
    values = _awkward_pseudotime(n=200)
    branch = (np.arange(200) % 3 != 0).astype(np.int32)
    expression = np.arange(4 * 200, dtype=np.float32).reshape(4, 200)
    names = [f"g{index}" for index in range(4)]
    # the stable pseudotime order of load_scrna: infinite values last with a warning, and a NaN pseudotime of a
    # selected cell refused, by both
    with pytest.warns(UserWarning, match="infinite pseudotime"):
        aligned = tnx.io.load_scrna(expression, values, branch, gene_names=names).values
    result = PseudotimeResult("custom", torch.as_tensor(values),
                              torch.as_tensor(branch.astype(bool))[:, None], ("branch",))
    with pytest.warns(UserWarning, match="infinite pseudotime"):
        order = result.order("branch")
    assert np.array_equal(expression[:, order.numpy()], np.asarray(aligned))
    values = _awkward_pseudotime(n=200, nan=True)
    with pytest.raises(ValueError, match="NaN pseudotime"):
        tnx.io.load_scrna(expression, values, branch, gene_names=names)
    with pytest.raises(ValueError, match="NaN pseudotime"):
        PseudotimeResult("custom", torch.as_tensor(values), torch.as_tensor(branch.astype(bool))[:, None],
                         ("branch",)).order("branch")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

def test_argument_errors():
    pca, trajectory, clusters = _branching(n=60)
    with pytest.raises(ValueError, match="method must be one of"):
        tnx.pseudotime.run("tscan", pca, root=0)
    with pytest.raises(ValueError, match="needs a root cell"):
        tnx.pseudotime.run("dpt", pca)
    with pytest.raises(IndexError):
        tnx.pseudotime.run("dpt", pca, root=60)
    with pytest.raises(TypeError, match="root"):
        tnx.pseudotime.run("dpt", pca, root=True)
    with pytest.raises(TypeError, match="AnnData"):
        tnx.pseudotime.run("dpt", pca, root="c0")
    with pytest.raises(ValueError, match="does not use clusters"):
        tnx.pseudotime.run("dpt", pca, root=0, clusters=clusters)
    with pytest.raises(ValueError, match="start_cluster"):
        tnx.pseudotime.run("slingshot", trajectory, root=0, clusters=clusters)
    with pytest.raises(ValueError, match="needs clusters"):
        tnx.pseudotime.run("paga", pca, root=0)
    with pytest.raises(ValueError, match="output"):
        tnx.pseudotime.run("dpt", pca, root=0, output="cupy")
    with pytest.raises(ValueError, match="AnnData input only"):
        tnx.pseudotime.run("dpt", pca, root=0, basis="X_pca")
    with pytest.raises(ValueError, match="CPU or CUDA"):
        tnx.pseudotime.run("dpt", pca, root=0, device="meta")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA is not available"):
            tnx.pseudotime.run("dpt", pca, root=0, device="cuda")


def test_result_validation():
    with pytest.raises(ValueError, match="shape"):
        PseudotimeResult("custom", torch.zeros(2, 2, 2))
    with pytest.raises(TypeError, match="float32 or float64"):
        PseudotimeResult("custom", torch.zeros(4, dtype=torch.int64))
    with pytest.raises(ValueError, match="weights must have shape"):
        PseudotimeResult("custom", torch.zeros(4), torch.zeros(3, 2))
    with pytest.raises(ValueError, match="same number of lineages"):
        PseudotimeResult("custom", torch.zeros(4, 2), torch.zeros(4, 3))
    with pytest.raises(ValueError, match="must name 2 lineages"):
        PseudotimeResult("custom", torch.zeros(4, 2), lineages=("a",))
    with pytest.raises(ValueError, match="unique"):
        PseudotimeResult("custom", torch.zeros(4, 2), lineages=("a", "a"))
    single = PseudotimeResult("custom", np.zeros(4))
    assert single.lineages == ("all",) and single.lineage_index() is None
    assert single.lineage_index(0) == 0
