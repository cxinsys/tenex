"""tenex.trajectory_grn modular 0.2.0 contract tests.

The device path (selection, pseudotime order, column gather, binning, TE, and
edge selection in the native CUDA pipeline) must reproduce the host path
``load_scrna`` + native pipeline bit for bit, and must not copy cell expression
data back through the host before TE.
"""

import importlib.util
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tenex as tnx  # noqa: E402
from tenex.native import _run_native_pipeline  # noqa: E402
from tenex.pseudotime import PseudotimeResult  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("tenex._ext.native_pipeline") is None,
    reason="the native CUDA extension is not installed",
)


def _expression(n_genes=16, n_cells=420, seed=7):
    rng = np.random.default_rng(seed)
    data = rng.lognormal(0.0, 0.8, size=(n_genes, n_cells)).astype(np.float32)
    data[rng.random(data.shape) < 0.5] = 0.0
    for target in range(1, 6):
        data[target, 1:] = 0.7 * data[target - 1, :-1] + 0.3 * data[target, 1:]
    return np.ascontiguousarray(data)


def _branching(n=420, seed=17):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    branch = np.where(np.arange(n) % 2, 1.0, -1.0)
    X = np.c_[3 * t, branch * np.maximum(t - 0.45, 0) * 2, np.sin(3 * t)]
    X += rng.normal(scale=0.03, size=X.shape)
    clusters = np.minimum((t * 6).astype(np.int64), 5)
    clusters[(t > 0.65) & (branch < 0)] = 6
    return X.astype(np.float64), clusters


def _host_path(expression, pseudotime, mask, names, *, sources=None, **options):
    branch = np.ones(expression.shape[1], np.int32) if mask is None else mask.astype(np.int32)
    # load_scrna orders the cells as the device path does (stable, infinite values last with a UserWarning, which
    # the device path gives as well; a NaN pseudotime is refused by both)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*infinite pseudotime", category=UserWarning)
        aligned = tnx.load_scrna(expression, pseudotime, branch, gene_names=names, branch_id=1)
    return _run_native_pipeline(aligned.data, names, sources, device=0, **options)


def _assert_matches_host(traj: tnx.TrajectoryResult, host, *, check_stats: bool = False):
    pairs_dev = traj.grn.pairs.detach().cpu().numpy()
    scores_dev = traj.grn.edge_scores.detach().cpu().numpy()
    pairs_host = np.stack((host.edge_sources, host.edge_targets), axis=1).astype(np.int64)
    scores_host = np.asarray(host.edge_scores, dtype=np.float32)
    np.testing.assert_array_equal(pairs_dev, pairs_host)
    np.testing.assert_array_equal(scores_dev.view(np.uint32), scores_host.view(np.uint32))
    if traj.scores is not None:
        np.testing.assert_array_equal(
            traj.scores.matrix_numpy().view(np.uint32),
            np.asarray(host.matrix, dtype=np.float32).view(np.uint32),
        )
    if check_stats:
        for attr in ("mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values"):
            a = getattr(traj, attr).detach().cpu().numpy()
            b = np.asarray(getattr(host, attr), dtype=np.float32)
            np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


def _awkward(n, seed=3):
    rng = np.random.default_rng(seed)
    values = rng.random(n)
    values[::7] = values[2]
    values[20:30] = 0.25 + np.arange(10) * 1e-13
    values[40] = np.inf
    values[41] = np.inf
    values[42] = -0.0
    values[43] = 0.0
    return values


def test_nan_pseudotime_is_refused_before_the_pipeline():
    expression = _expression()
    names = np.array([f"g{i}" for i in range(expression.shape[0])])
    values = _awkward(expression.shape[1])
    values[40] = np.nan
    result = PseudotimeResult("custom", torch.as_tensor(values, device="cuda"))
    with pytest.raises(ValueError, match="NaN pseudotime"):
        tnx.trajectory_grn(torch.as_tensor(expression, device="cuda"), result, variable_names=names)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_custom_pseudotime_matches_host_path(dtype):
    expression = _expression()
    names = np.array([f"g{i}" for i in range(expression.shape[0])])
    values = _awkward(expression.shape[1]).astype(dtype)
    result = PseudotimeResult("custom", torch.as_tensor(values, device="cuda"))
    with pytest.warns(UserWarning, match="infinite pseudotime"):
        traj = tnx.trajectory_grn(
            torch.as_tensor(expression, device="cuda"),
            result,
            variable_names=names,
            keep_scores=True,
        )
    host = _host_path(expression, values, None, names, return_te=True, return_bins=True)
    _assert_matches_host(traj, host)
    expected = np.argsort(values.astype(np.float32), kind="stable")
    assert traj.cell_order.is_cuda and traj.cell_order.dtype == torch.int64
    assert np.array_equal(traj.cell_order.cpu().numpy(), expected)
    assert traj.lineage is None
    arrays = traj.to_numpy(dtype="float16", index_dtype="auto")
    np.testing.assert_array_equal(arrays["scores"]["matrix"], traj.scores.matrix_numpy().astype(np.float16))
    np.testing.assert_array_equal(arrays["cell_order"], expected)
    assert arrays["cell_order"].dtype.itemsize < expected.dtype.itemsize


def test_dpt_and_slingshot_match_host_path():
    expression = _expression()
    names = np.array([f"g{i}" for i in range(expression.shape[0])])
    coordinates, clusters = _branching(expression.shape[1])
    gpu = torch.as_tensor(expression, device="cuda")

    dpt = tnx.pseudotime.run("dpt", coordinates, root=0, device="cuda")
    traj = tnx.trajectory_grn(gpu, dpt, variable_names=names, keep_scores=True)
    host = _host_path(expression, dpt.pseudotime.cpu().numpy(), None, names, return_te=True, return_bins=True)
    _assert_matches_host(traj, host)

    sling = tnx.pseudotime.run("slingshot", coordinates, clusters=clusters, start_cluster=0, device="cuda")
    assert sling.n_lineages >= 2
    for index, name in enumerate(sling.lineages):
        mask = (sling.weights[:, index] > 0).cpu().numpy()
        traj = tnx.trajectory_grn(
            gpu, sling, lineage=name, variable_names=names, sources=names[:4], keep_scores=True
        )
        host = _host_path(
            expression, sling.pseudotime[:, index].cpu().numpy(), mask, names,
            sources=names[:4], return_te=True, return_bins=True,
        )
        _assert_matches_host(traj, host)
        assert traj.lineage == name
        assert torch.equal(traj.cell_order, sling.order(index))
    with pytest.raises(ValueError, match="select one with lineage"):
        tnx.trajectory_grn(gpu, sling, variable_names=names)


def test_method_settings_run_the_method_first():
    expression = _expression()
    names = np.array([f"g{i}" for i in range(expression.shape[0])])
    coordinates, clusters = _branching(expression.shape[1])
    gpu = torch.as_tensor(expression, device="cuda")
    reference = tnx.trajectory_grn(
        gpu,
        tnx.pseudotime.run("slingshot", coordinates, clusters=clusters, start_cluster=0, device="cuda"),
        lineage=1,
        variable_names=names,
        keep_scores=True,
    )
    direct = tnx.trajectory_grn(
        gpu,
        ("slingshot", {"data": coordinates, "clusters": clusters, "start_cluster": 0}),
        lineage=1,
        variable_names=names,
        keep_scores=True,
    )
    assert direct.grn == reference.grn
    torch.testing.assert_close(direct.scores.matrix, reference.scores.matrix, rtol=0, atol=0)


def test_anndata_expression_and_method_name():
    anndata = pytest.importorskip("anndata")
    expression = _expression()
    names = np.array([f"g{i}" for i in range(expression.shape[0])])
    coordinates, _ = _branching(expression.shape[1])
    adata = anndata.AnnData(expression.T)
    adata.var_names = names
    adata.obsm["X_pca"] = coordinates
    traj = tnx.trajectory_grn(adata, ("dpt", {"root": 0}), device="cuda:0", keep_scores=True)
    host = _host_path(expression, traj.trajectory.pseudotime.cpu().numpy(), None, names, return_te=True)
    _assert_matches_host(traj, host)


def test_surrogate_statistics_match_host_path():
    expression = _expression()
    names = np.array([f"g{i}" for i in range(expression.shape[0])])
    coordinates, _ = _branching(expression.shape[1])
    dpt = tnx.pseudotime.run("dpt", coordinates, root=0, device="cuda")
    pipe = tnx.HistogramTE(tau=1) | tnx.SurrogateTest(n_surrogates=16, alpha=0.2, shuffle="mirror")
    traj = tnx.trajectory_grn(
        torch.as_tensor(expression, device="cuda"),
        dpt,
        pipeline=pipe,
        variable_names=names,
        keep_scores=True,
        keep_statistics=True,
    )
    host = _host_path(
        expression, dpt.pseudotime.cpu().numpy(), None, names,
        fdr=0.2, n_surrogates=16, dpi=False, mirror=True, return_te=True,
    )
    _assert_matches_host(traj, host, check_stats=True)


def test_device_errors_and_no_fallback():
    expression = _expression()
    names = np.array([f"g{i}" for i in range(expression.shape[0])])
    values = _awkward(expression.shape[1])
    on_cpu = PseudotimeResult("custom", torch.as_tensor(values))
    gpu = torch.as_tensor(expression, device="cuda")
    with pytest.raises(ValueError, match="pass device="):
        tnx.trajectory_grn(expression, on_cpu)
    with pytest.raises(ValueError, match="CPU execution is not supported"):
        tnx.trajectory_grn(gpu, on_cpu, device="cpu")
    with pytest.raises(ValueError, match="pass device="):
        tnx.trajectory_grn(gpu, on_cpu)
