"""Numerical and reference checks for ``tenex.pseudotime``.

The comparisons with scikit-learn, umap-learn and Scanpy run only when those
packages are installed.
"""
import hashlib

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _curve(n=400, d=20, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    s = np.sort(rng.uniform(0, 1, n))
    B = rng.normal(size=(3, d))
    X = np.stack([s, np.sin(5 * s), s ** 2], 1) @ B + rng.normal(scale=0.05, size=(n, d))
    return X.astype(dtype)


def _branching(n=600, seed=17):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    branch = np.where(np.arange(n) % 2, 1.0, -1.0)
    X = np.c_[3 * t, branch * np.maximum(t - 0.45, 0) * 2, np.sin(3 * t)]
    X += rng.normal(scale=0.03, size=X.shape)
    clusters = np.minimum((t * 6).astype(np.int64), 5)
    clusters[(t > 0.65) & (branch < 0)] = 6
    return X.astype(np.float32), clusters


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint64)


@pytest.fixture(scope="module")
def ext():
    try:
        from tenex.pseudotime._ext import ext as load
        return load()
    except Exception as e:  # noqa: BLE001 - no compiler or no prebuilt module
        pytest.skip(f"pseudotime extension unavailable: {e}")


def test_expf_fused_value(ext):
    # the one input in [-103, 0] where the FMA and non-FMA builds of the Arm
    # Optimized Routines expf (the expf of glibc 2.28 and later) differ
    x = torch.tensor([float.fromhex("-0x1.f8cbb2p+5")], dtype=torch.float32)
    assert ext.expf(x, True).item() == float.fromhex("0x1.f45326p-92")
    assert ext.expf(x, False).item() == float.fromhex("0x1.f45324p-92")


@pytest.mark.parametrize("device", DEVICES)
def test_knn_matches_reference_brute_force(ext, device):
    """kNN against scikit-learn brute-force neighbors, including tied distances."""
    sk = pytest.importorskip("sklearn.neighbors")
    X = _curve()
    X[-30:] = X[:30]                       # duplicated cells: tied distances
    d_ref, i_ref = sk.NearestNeighbors(n_neighbors=16, algorithm="brute").fit(X).kneighbors(X)
    # the OpenMP threads scikit-learn used in this process (torch changes the default)
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    # the ddot order of the SciPy BLAS that scikit-learn calls on this CPU
    from tenex.pseudotime._blas import blas_profile
    from tenex.pseudotime._knn import _DDOT_KERNELS
    kernel = {code: name for name, code in _DDOT_KERNELS.items()}[blas_profile('scipy')[0]]
    # the final sort of the installed scikit-learn, which orders the tied distances: the introsort of
    # scikit-learn >= 1.9 (sort_variant 1, the default of tp.steps.knn) or the quicksort of earlier versions (0)
    import re

    import sklearn
    major, minor = (int(part) for part in re.match(r"(\d+)\.(\d+)", sklearn.__version__).groups())
    sort_variant = 1 if (major, minor) >= (1, 9) else 0
    idx, dist = tp.steps.knn(X, 16, device=device, n_threads=_openmp_effective_n_threads(),
                       ddot_kernel=kernel, sort_variant=sort_variant)
    assert np.array_equal(idx.cpu().numpy(), i_ref)
    assert np.array_equal(_bits(dist.cpu().numpy()), _bits(d_ref.astype(np.float32)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_and_cuda_identical(ext):
    X = _curve(600, 12, seed=3)
    a = tp.dpt(X, 0, device="cpu").numpy()
    b = tp.dpt(X, 0, device="cuda").cpu().numpy()
    assert np.array_equal(_bits(a), _bits(b))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_slingshot_cpu_cuda_parity(ext):
    X, clusters = _branching()
    a, ad = tp.slingshot(
        X, clusters, start_cluster=0, device="cpu", return_details=True,
        approx_points=48, max_iterations=5)
    b, bd = tp.slingshot(
        X, clusters, start_cluster=0, device="cuda", return_details=True,
        approx_points=48, max_iterations=5)
    assert torch.equal(ad["lineage_cluster_codes"].cpu(), bd["lineage_cluster_codes"].cpu())
    assert torch.allclose(a.cpu(), b.cpu(), atol=3e-4, rtol=1e-4, equal_nan=True)
    aw, bw = ad["weights"].cpu().numpy(), bd["weights"].cpu().numpy()
    assert np.mean(np.abs(aw - bw)) < 2e-3
    assert np.corrcoef(aw.ravel(), bw.ravel())[0, 1] > 0.999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_slingshot_bspline_closed_right_endpoint_cpu_cuda(ext):
    near_one = np.nextafter(np.float64(1.0), np.float64(0.0))
    x = torch.tensor([0.0, 0.25, 0.75, near_one, 1.0], dtype=torch.float64)
    knots = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
        dtype=torch.float64,
    )
    cpu = ext.slingshot_bspline_basis_native(x, knots, 3)
    cuda = ext.slingshot_bspline_basis_native(x.cuda(), knots.cuda(), 3).cpu()
    expected = torch.zeros(5, dtype=torch.float64)
    expected[-1] = 1.0
    assert torch.equal(cpu[-2], expected)
    assert torch.equal(cpu[-1], expected)
    assert torch.equal(cuda[-2], expected)
    assert torch.equal(cuda[-1], expected)


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_spline_knot_rows_use_truncated_grid(ext, device):
    # Knot rows are 1 + trunc(i * delta) with delta = (nx - 1) / (nknots - 1)
    # in binary64 (knot_subscript). For nx = 217 and nknots = 100 the 56th knot
    # is one-based row 120, because 1 + 55 * delta is one ULP below 121. The
    # product form i * (nx - 1) / (nknots - 1) gives row 121 and changes every
    # fitted value of this fixture (stored reference values).
    n = 217
    row = np.arange(n, dtype=np.float64)
    spline_lambda = -1.75 + row * (5.0 / 216.0)
    response = np.column_stack(
        (
            0.001 * row * row - 0.3 * spline_lambda,
            spline_lambda * spline_lambda + 0.002 * row,
            0.04 * spline_lambda * spline_lambda * spline_lambda
            - 0.3 * spline_lambda
            + 0.0001 * row * row,
        )
    )
    weights = 0.2 + (row % 17) / 11.0
    fitted = ext.slingshot_smoothing_spline_native(
        torch.from_numpy(spline_lambda).to(device),
        torch.from_numpy(np.ascontiguousarray(response)).to(device),
        torch.from_numpy(weights).to(device),
    ).cpu().numpy()
    assert hashlib.sha256(
        fitted.astype("<f8", copy=False).tobytes(order="C")
    ).hexdigest() == "c47262eaeee44f6a41e96b5054bf4d8bed5130fe0b931ad36093ff56ebadc99e"


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_average_pseudotime_uses_binary80_row_sums(ext, device):
    """Average pseudotime with binary80 row sums; stored Slingshot 2.20.0 reference bits."""
    weights = torch.tensor(
        [
            [1.0, 2.0 ** -53, 2.0 ** -53],
            [1.0, 1.0, 1.0],
            [2.0 ** 500, 2.0 ** -500, 2.0 ** 500],
            [0.0, 0.0, 0.0],
            [0.25, 0.5, 0.25],
        ],
        dtype=torch.float64,
        device=device,
    )
    raw_pseudotime = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [1.0, 2.0 ** -53, 2.0 ** -53],
            [2.0 ** -500, 2.0 ** 500, 1.0],
            [1.0, 2.0, 3.0],
            [-1.0, 2.0, 4.0],
        ],
        dtype=torch.float64,
        device=device,
    )
    actual = ext.slingshot_average_pseudotime_native(
        raw_pseudotime, weights
    ).cpu()
    probabilities = ext.slingshot_probability_weights_native(
        raw_pseudotime, weights
    ).cpu()
    expected = torch.tensor(
        [
            float.fromhex("0x1.0000000000002p+0"),
            float.fromhex("0x1.5555555555556p-2"),
            float.fromhex("0x1p-1"),
            float("nan"),
            float.fromhex("0x1.cp+0"),
        ],
        dtype=torch.float64,
    )
    assert torch.equal(actual[:3].view(torch.int64), expected[:3].view(torch.int64))
    assert torch.isnan(actual[3])
    assert actual[4].view(torch.int64).item() == expected[4].view(torch.int64).item()
    expected_probabilities = torch.tensor(
        [
            [
                float.fromhex("0x1.ffffffffffffep-1"),
                float.fromhex("0x1.ffffffffffffep-54"),
                float.fromhex("0x1.ffffffffffffep-54"),
            ],
            [float.fromhex("0x1.5555555555555p-2")] * 3,
            [0.5, float.fromhex("0x1p-1001"), 0.5],
            [float("nan")] * 3,
            [0.25, 0.5, 0.25],
        ],
        dtype=torch.float64,
    )
    finite = torch.isfinite(expected_probabilities)
    assert torch.equal(
        probabilities[finite].view(torch.int64),
        expected_probabilities[finite].view(torch.int64),
    )
    assert torch.equal(torch.isnan(probabilities), torch.isnan(expected_probabilities))


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_projection_rejects_all_degenerate_segments(ext, device):
    x = torch.tensor(
        [[0.0, 1.0], [2.0, -3.0], [4.0, 5.0]],
        dtype=torch.float64,
        device=device,
    )
    curve = torch.tensor(
        [[1.5, -0.25], [1.5, -0.25], [1.5, -0.25]],
        dtype=torch.float64,
        device=device,
    )
    with pytest.raises(
        RuntimeError,
        match="at least one finite positive-length segment",
    ):
        ext.slingshot_project_native(x, curve, 0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_projection_rejects_cells_without_finite_candidate(ext, device):
    maximum = torch.finfo(torch.float64).max
    x = torch.tensor(
        [[maximum, 0.0], [-maximum, 0.0], [0.5, 0.0]],
        dtype=torch.float64,
        device=device,
    )
    curve = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, device=device
    )
    with pytest.raises(
        RuntimeError,
        match="every cell requires at least one finite projection candidate",
    ):
        ext.slingshot_project_native(x, curve, 0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_two_point_stretch_uses_original_endpoints(ext, device):
    x = torch.tensor(
        [[-4.0, 0.0], [0.0, 0.0], [12.0, 0.0]],
        dtype=torch.float64,
        device=device,
    )
    curve = torch.tensor(
        [[0.0, 0.0], [3.0, 0.0]], dtype=torch.float64, device=device
    )
    projected, _, _, _ = ext.slingshot_project_native(x, curve, 2.0)
    expected = torch.tensor(
        [[-4.0, 0.0], [0.0, 0.0], [9.0, 0.0]],
        dtype=torch.float64,
        device=device,
    )
    torch.testing.assert_close(projected, expected, rtol=0.0, atol=0.0)
    selected, margins = ext.slingshot_project_diagnostics_native(
        x, curve, 2.0
    )
    assert torch.equal(selected, torch.zeros_like(selected))
    assert torch.isinf(margins).all()


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_corrected_tie_means_near_overflow(
    ext, device
):
    """Tie means of the linear interpolation near DBL_MAX; stored reference bits."""
    maximum = np.finfo(np.float64).max
    x = torch.tensor(
        [1, 0, 2, 0, 1, 0, 2, 1, 0, 1],
        dtype=torch.float64,
        device=device,
    )
    y = torch.tensor(
        [
            [1.0e308, -1.0e308],
            [maximum, maximum],
            [3.0, 7.0],
            [maximum, maximum],
            [1.0, 1.0],
            [-maximum / 2.0, maximum],
            [5.0, 9.0],
            [-1.0e308, 1.0e308],
            [maximum / 4.0, maximum],
            [3.0, 3.0],
        ],
        dtype=torch.float64,
        device=device,
    )
    xout = torch.tensor(
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        dtype=torch.float64,
        device=device,
    )
    expected = torch.tensor(
        [
            [float.fromhex("0x1.bffffffffffffp+1022"), maximum],
            [float.fromhex("0x1.4ffffffffffffp+1022"),
             float.fromhex("0x1.7ffffffffffffp+1023")],
            [float.fromhex("0x1.bffffffffffffp+1021"),
             float.fromhex("0x1.fffffffffffffp+1022")],
            [float.fromhex("0x1.c000000000000p+1020"),
             float.fromhex("0x1.0000000000000p+1022")],
            [1.3125, 1.3125],
            [2.65625, 4.65625],
            [4.0, 8.0],
        ],
        dtype=torch.float64,
        device=device,
    )
    actual = ext.slingshot_interpolate_tie_means_native(x, y, xout)
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_tie_means_constant_ends_and_untied_ordinates(ext, device):
    """Linear interpolation with tie means: queries outside the abscissae return
    the first or the last ordinate bit for bit, a query at an abscissa returns its
    ordinate, and without tied abscissae the ordinates are used as given (-0 stays -0)."""
    x = torch.tensor([2.0, 0.0, 1.0], dtype=torch.float64, device=device)
    y = torch.tensor(
        [[0.1, -0.0], [-0.0, 0.3], [0.7, 1.0e308]],
        dtype=torch.float64,
        device=device,
    )
    xout = torch.tensor([-5.0, 0.0, 2.0, 7.5], dtype=torch.float64, device=device)
    expected = torch.tensor(
        [[-0.0, 0.3], [-0.0, 0.3], [0.1, -0.0], [0.1, -0.0]],
        dtype=torch.float64,
        device=device,
    )
    actual = ext.slingshot_interpolate_tie_means_native(x, y, xout)
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_iteration_trace_rejects_zero_iterations_explicitly(ext, device):
    x, clusters = _branching()
    xt = torch.as_tensor(x, dtype=torch.float64, device=device)
    labels = torch.as_tensor(clusters, dtype=torch.int64, device=device)
    with pytest.raises(
        RuntimeError,
        match="the iteration trace requires max_iterations greater than zero",
    ):
        ext.slingshot_trace_native(xt, labels, 7, 0, 32, 0, 0.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_slingshot_projection_matches_reference_order_for_colliding_keys(ext):
    fraction_a = float.fromhex("0x1.0000000000002p-1")
    fraction_b = float.fromhex("0x1.0000000000003p-1")
    x = torch.tensor(
        [[fraction_a if row % 2 == 0 else fraction_b, 0.0]
         for row in range(64)],
        dtype=torch.float64,
    )
    curve = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    expected_order = torch.tensor(
        [
            48, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
            46, 47, 32, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
            60, 61, 62, 63, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
            12, 13, 14, 15, 0, 17, 18, 19, 20, 21, 22, 23, 24, 25,
            26, 27, 28, 29, 30, 31,
        ],
        dtype=torch.int64,
    )

    cpu = ext.slingshot_project_native(x, curve, 0.0)
    cuda = tuple(
        value.cpu()
        for value in ext.slingshot_project_native(x.cuda(), curve.cuda(), 0.0)
    )
    assert torch.equal(cpu[1], expected_order)
    assert cpu[2].max().item() == float.fromhex("0x1.f800000000000p-48")
    for cpu_value, cuda_value in zip(cpu, cuda, strict=True):
        assert torch.equal(cpu_value, cuda_value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_monocle3_cpu_cuda_parity(ext):
    X, clusters = _branching()
    a, ad = tp.monocle3_simpleppt_approximate(
        X[:, :2], 0, clusters=clusters, n_nodes=20, device="cpu",
        return_details=True, kmeans_iterations=20, max_iterations=5)
    b, bd = tp.monocle3_simpleppt_approximate(
        X[:, :2], 0, clusters=clusters, n_nodes=20, device="cuda",
        return_details=True, kmeans_iterations=20, max_iterations=5)
    assert torch.equal(ad["principal_graph_edges"].cpu(), bd["principal_graph_edges"].cpu())
    assert torch.allclose(a.cpu(), b.cpu(), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("device", DEVICES)
def test_dpt_matches_reference(ext, device):
    """DPT against Scanpy."""
    sc = pytest.importorskip("scanpy")
    anndata = pytest.importorskip("anndata")
    pytest.importorskip("umap")
    X = _curve(500, 15, seed=5)
    ad = anndata.AnnData(np.zeros((X.shape[0], 1), np.float32))
    ad.obsm["X_rep"] = X
    sc.pp.neighbors(ad, n_neighbors=15, use_rep="X_rep")
    sc.tl.diffmap(ad, n_comps=15)
    ad.uns["iroot"] = 0
    sc.tl.dpt(ad, n_dcs=10)
    ref = ad.obs["dpt_pseudotime"].to_numpy()
    pt = tp.dpt(X, 0, device=device, eigensolver="arpack").cpu().numpy()
    assert np.array_equal(_bits(pt), _bits(ref))


def test_returns_torch(ext):
    X = _curve(200, 8)
    pt, det = tp.dpt(X, 0, device="cpu", return_details=True)
    assert isinstance(pt, torch.Tensor) and pt.dtype == torch.float32
    assert det["connectivities"].layout == torch.sparse_csr
    assert float(pt.max()) == 1.0 and float(pt[0]) == 0.0


def test_paga_defaults_to_cpu_without_cuda(ext, monkeypatch):
    X = _curve(120, 8, seed=29)
    clusters = np.arange(len(X), dtype=np.int64) % 4
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = tp.paga(X, clusters, 0)
    assert result.device.type == "cpu"


@pytest.mark.parametrize("device", DEVICES)
def test_paga_matches_reference_with_zero_distance_duplicates_and_tied_tree(ext, device):
    """PAGA against Scanpy with zero-distance duplicates and a tied tree."""
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    sc = pytest.importorskip("scanpy")
    scipy_sparse = pytest.importorskip("scipy.sparse")
    from scanpy.neighbors import _get_sparse_matrix_from_indices_distances

    rng = np.random.default_rng(0)
    n_cells, n_neighbors, n_clusters = 80, 10, 8
    labels = np.repeat(np.arange(n_clusters), n_cells // n_clusters)
    rng.shuffle(labels)
    indices = np.empty((n_cells, n_neighbors), dtype=np.int64)
    distances = np.ones((n_cells, n_neighbors), dtype=np.float32)
    for cell in range(n_cells):
        choices = np.delete(np.arange(n_cells), cell)
        indices[cell, 0] = cell
        indices[cell, 1:] = rng.choice(choices, n_neighbors - 1, replace=False)
        distances[cell, 0] = 0.0
    # Scanpy keeps explicitly stored zero distances between distinct cells.
    distances[0, 1] = 0.0
    distances[1, 1] = 0.0

    tensor_indices = torch.as_tensor(indices, device=device)
    tensor_distances = torch.as_tensor(distances, device=device)
    tensor_labels = torch.as_tensor(labels, device=device)
    connectivity, tree, sizes = ext.paga_connectivities_native(
        tensor_indices, tensor_distances, tensor_labels, n_clusters
    )

    obs = pd.DataFrame(
        {"cluster": pd.Categorical(labels, categories=np.arange(n_clusters))},
        index=[str(i) for i in range(n_cells)],
    )
    adata = anndata.AnnData(np.zeros((n_cells, 1), dtype=np.float32), obs=obs)
    adata.obsp["distances"] = _get_sparse_matrix_from_indices_distances(
        indices, distances, keep_self=False
    )
    adata.obsp["connectivities"] = scipy_sparse.csr_matrix(
        (n_cells, n_cells), dtype=np.float32
    )
    adata.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {
            "n_neighbors": n_neighbors,
            "method": "umap",
            "metric": "euclidean",
        },
    }
    try:
        sc.tl.paga(adata, groups="cluster", model="v1.2")
    except ImportError:
        pytest.skip("an optional dependency of the reference PAGA is not installed")
    assert np.array_equal(
        connectivity.cpu().numpy(), adata.uns["paga"]["connectivities"].toarray()
    )
    assert np.array_equal(
        tree.cpu().numpy(), adata.uns["paga"]["connectivities_tree"].toarray()
    )
    assert np.array_equal(sizes.cpu().numpy(), adata.uns["cluster_sizes"])


def test_numpy_random_ports(ext):
    for seed in (0, 1, 20, 2353, 2 ** 40 + 7):
        assert np.array_equal(ext.pcg64_random(seed, 100).numpy(), np.random.default_rng(seed).random(100))
        g = np.random.default_rng(seed)
        ref = [g.integers(1000) for _ in range(50)]
        assert np.array_equal(ext.pcg64_integers(seed, 1000, 50).numpy(), ref)


@pytest.mark.parametrize("container", ["numpy", "torch"])
def test_slingshot_cluster_codes_preserve_first_occurrence(container):
    from tenex.pseudotime._slingshot import _cluster_codes

    values = np.asarray(["z", "a", "z", "m", "a"])
    if container == "torch":
        values = torch.tensor([9, 2, 9, 5, 2])
        expected_labels = [9, 2, 5]
    else:
        expected_labels = ["z", "a", "m"]
    codes, labels = _cluster_codes(values, torch.device("cpu"))
    assert codes.tolist() == [0, 1, 0, 2, 1]
    assert labels.tolist() == expected_labels


def test_slingshot_hard_labels_use_full_covariance_mst(ext):
    scipy_graph = pytest.importorskip("scipy.sparse.csgraph")
    rng = np.random.default_rng(1)
    sizes = (3, 7, 8, 9)  # first cluster size equals the embedding dimension
    parts = []
    labels = []
    for cluster, size in enumerate(sizes):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        scale = np.diag(np.exp(rng.normal(size=3)))
        covariance = rotation @ scale @ scale @ rotation.T
        center = rng.normal(0, 3, size=3)
        parts.append(rng.multivariate_normal(center, covariance, size))
        labels.extend([cluster] * size)
    x = np.vstack(parts)
    labels = np.asarray(labels, dtype=np.int64)

    centers = np.stack([x[labels == c].mean(0) for c in range(len(sizes))])
    covariances = [
        np.cov(x[labels == c], rowvar=False) for c in range(len(sizes))
    ]

    def reference_edges(full):
        distances = np.zeros((len(sizes), len(sizes)), dtype=np.float64)
        for left in range(len(sizes)):
            for right in range(left):
                covariance = covariances[left] + covariances[right]
                if not full:
                    covariance = np.diag(np.diag(covariance))
                delta = centers[left] - centers[right]
                value = np.sqrt(delta @ np.linalg.solve(covariance, delta))
                distances[left, right] = distances[right, left] = value
        tree = scipy_graph.minimum_spanning_tree(distances).tocoo()
        return {
            tuple(sorted((int(left), int(right))))
            for left, right in zip(tree.row, tree.col)
        }

    full_edges = reference_edges(True)
    diagonal_edges = reference_edges(False)
    assert full_edges != diagonal_edges  # fixture detects the covariance rule
    _, details = tp.slingshot(
        x, labels, start_cluster=0, approx_points=16, max_iterations=1,
        device="cpu", return_details=True,
    )
    native_edges = {
        tuple(sorted(map(int, edge))) for edge in details["mst_edges"].cpu().tolist()
    }
    assert native_edges == full_edges


def _slingshot_singular_geometry_case(case):
    rng = np.random.default_rng(714293)
    if case == "singular_covariance":
        t = np.linspace(-0.5, 0.5, 10)
        direction = np.array([1.0, 2.0, -1.0, 0.5])
        x = np.vstack([
            np.array([-4.0, 0.0, 0.0, 0.0]) + t[:, None] * direction,
            np.array([0.0, 0.4, 0.0, 0.0]) + t[:, None] * direction,
            np.array([4.0, 0.0, 0.4, 0.0]) + t[:, None] * direction,
        ])
        labels = np.repeat(np.arange(3, dtype=np.int64), 10)
        return x, labels
    if case == "tiny_clusters_high_dimension":
        parts = []
        labels = []
        for cluster, size in enumerate((3, 4, 5)):
            center = np.zeros(8)
            center[0] = 4.0 * cluster
            noise = rng.normal(0.0, 0.35, size=(size, 8))
            noise -= noise.mean(axis=0, keepdims=True)
            parts.append(center + noise)
            labels.extend([cluster] * size)
        return np.vstack(parts), np.asarray(labels, dtype=np.int64)
    raise AssertionError(f"unknown case: {case}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "case", ["singular_covariance", "tiny_clusters_high_dimension"]
)
def test_slingshot_singular_geometry_has_common_cpu_cuda_topology(ext, case):
    x, labels = _slingshot_singular_geometry_case(case)
    _, cpu = tp.slingshot(
        x, labels, start_cluster=0, approx_points=16, max_iterations=1,
        singular_policy="regularized", device="cpu", return_details=True,
    )
    _, cuda = tp.slingshot(
        x, labels, start_cluster=0, approx_points=16, max_iterations=1,
        singular_policy="regularized", device="cuda", return_details=True,
    )
    assert cpu["singular_policy"] == "regularized"
    assert cuda["singular_policy"] == "regularized"
    assert cpu["regularized_cluster_pairs"].any()
    assert cuda["regularized_cluster_pairs"].any()
    assert torch.equal(cpu["mst_edges"].cpu(), cuda["mst_edges"].cpu())
    assert torch.equal(
        cpu["lineage_cluster_codes"].cpu(),
        cuda["lineage_cluster_codes"].cpu(),
    )
    assert torch.equal(
        cpu["lineage_lengths"].cpu(), cuda["lineage_lengths"].cpu()
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("x", "message", "error_type"),
    [
        (
            np.array([[0.0, 0.0], [np.nan, 1.0], [2.0, 0.0]]),
            "finite", ValueError,
        ),
        (
            np.array([[0.0, 0.0], [np.inf, 1.0], [2.0, 0.0]]),
            "finite", ValueError,
        ),
        (np.empty((3, 0)), "at least one coordinate", ValueError),
        (np.zeros((6, 2)), "constant embedding", ValueError),
    ],
)
def test_slingshot_rejects_invalid_embedding_at_boundary(
        ext, device, x, message, error_type):
    labels = np.arange(len(x), dtype=np.int64) % 2
    with pytest.raises(error_type, match=message):
        tp.slingshot(x, labels, start_cluster=0, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_treats_missing_cluster_label_as_unclustered(ext, device):
    x = np.column_stack(
        [
            np.arange(6, dtype=np.float64),
            np.asarray([0.0, 0.3, -0.2, 0.1, -0.4, 0.5]),
        ]
    )
    labels = np.asarray(["A", "A", np.nan, "B", "B", "B"], dtype=object)
    pseudotime, details = tp.slingshot(
        x,
        labels,
        start_cluster="A",
        approx_points=8,
        max_iterations=1,
        device=device,
        return_details=True,
    )
    assert torch.equal(
        details["weights"][2].cpu(),
        torch.zeros(details["weights"].shape[1], dtype=torch.float64),
    )
    assert torch.isnan(pseudotime[2]).all()


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_two_cell_direct_lineage(ext, device):
    x = np.array([[-1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    pseudotime, details = tp.slingshot(
        x, np.array(["A", "B"]), start_cluster="A", approx_points=8,
        singular_policy="regularized", device=device, return_details=True,
    )
    assert torch.equal(
        details["lineage_cluster_codes"].cpu(),
        torch.tensor([[0, 1]], dtype=torch.int64),
    )
    assert torch.equal(
        details["mst_edges"].cpu(), torch.tensor([[0, 1]], dtype=torch.int64)
    )
    assert torch.equal(
        pseudotime.cpu(), torch.tensor([[0.0], [3.0]], dtype=torch.float64)
    )
    assert torch.equal(details["weights"].cpu(), torch.ones((2, 1), dtype=torch.float64))
    assert torch.isfinite(details["curves"]).all()
    assert details["covariance_rule"] == "direct_two_cell_regularized"


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_reference_rejects_two_singleton_clusters(ext, device):
    x = np.array([[-1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="hold one cell"):
        tp.slingshot(
            x,
            np.array(["A", "B"]),
            start_cluster="A",
            approx_points=8,
            singular_policy="reference",
            device=device,
        )


def _slingshot_endpoint_fixture():
    offsets = np.array([
        [-0.12, -0.05], [-0.06, 0.08], [0.0, -0.09],
        [0.04, 0.10], [0.08, -0.04], [0.12, 0.02],
    ])
    centers = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]])
    x = np.vstack([center + offsets for center in centers])
    labels = np.repeat(np.array(["A", "B", "C"]), len(offsets))
    return x, labels


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_end_cluster_is_forced_to_mst_leaf(ext, device):
    x, labels = _slingshot_endpoint_fixture()
    pseudotime, details = tp.slingshot(
        x, labels, start_cluster="A", end_cluster="C", approx_points=16,
        max_iterations=1, device=device, return_details=True,
    )
    assert torch.equal(
        details["mst_edges"].cpu(),
        torch.tensor([[0, 1], [1, 2]], dtype=torch.int64),
    )
    assert torch.equal(
        details["lineage_cluster_codes"].cpu(),
        torch.tensor([[0, 1, 2]], dtype=torch.int64),
    )
    assert torch.equal(
        details["lineage_lengths"].cpu(), torch.tensor([3], dtype=torch.int64)
    )
    assert torch.isfinite(pseudotime).all()
    assert torch.all(details["weights"] > 0)


@pytest.mark.parametrize("device", DEVICES)
def test_slingshot_rejects_absent_end_cluster(ext, device):
    x, labels = _slingshot_endpoint_fixture()
    with pytest.raises(ValueError, match="end_cluster is not present"):
        tp.slingshot(
            x, labels, start_cluster="A", end_cluster="ABSENT", device=device
        )


@pytest.mark.parametrize("device", DEVICES)
def test_knn_rejects_nonfinite_input_before_native_kernel(ext, device):
    data = torch.tensor([[0.0, 1.0], [float("nan"), 2.0], [3.0, 4.0]],
                        dtype=torch.float64, device=device)
    with pytest.raises(ValueError, match="only finite"):
        ext.knn(data, 2, 2, 4, 0, False, 1, 256, 1, 0)


def test_blas_and_sqrt_ports(ext):
    from tenex.pseudotime._blas import blas_profile
    code, threads, table = blas_profile('numpy')
    rng = np.random.default_rng(0)
    for n in (3, 17, 50, 129, 10001, 30000):
        x, y = rng.standard_normal(n), rng.standard_normal(n)
        assert ext.blas_ddot(torch.from_numpy(x), torch.from_numpy(y), code, threads, table) == np.dot(x, y)
    x = np.abs(rng.standard_normal(100000)) * 10.0 ** rng.integers(-200, 200, 100000)
    assert np.array_equal(ext.dsqrt(torch.from_numpy(x)).numpy(), np.sqrt(x))
    for n in (1, 7, 8, 128, 129, 5000):
        v = rng.standard_normal(n)
        assert ext.npy_sum(torch.from_numpy(v)) == np.add.reduce(v)


def test_pearson_normalized_dot(ext):
    stats = pytest.importorskip("scipy.stats")
    from tenex.pseudotime._blas import blas_profile

    def normalized(v):
        # A single pairwise reduction matches npy_pairwise_sum. Splitting a
        # 20,000-element vector across NumPy buffers changes the last bit.
        previous = np.setbufsize(32768)
        try:
            centered = v - v.mean()
            scale = np.max(np.abs(centered))
            return centered / (scale * np.sqrt(np.sum((centered / scale) ** 2)))
        finally:
            np.setbufsize(previous)

    code, threads, table = blas_profile('numpy')
    rng = np.random.default_rng(1)
    for n in (10, 1000, 20000):
        x = np.cumsum(rng.standard_normal(n))
        y = x + rng.standard_normal(n)
        got = ext.pearson_normalized_dot(torch.from_numpy(x), torch.from_numpy(y), code, threads, table)
        # Match the BLAS reduction exactly. SciPy 1.18.1 sums the products with vecdot, in a different order.
        assert got == np.dot(normalized(x), normalized(y))
        np.testing.assert_allclose(got, stats.pearsonr(x, y)[0], rtol=0, atol=4 * np.finfo(float).eps)
