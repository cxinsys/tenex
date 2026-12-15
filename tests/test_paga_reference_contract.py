"""sc.tl.paga contract of ``tenex.pseudotime.paga``.

Covers the cluster label coding (Categorical codes, anndata natsorted
strings, pandas-ordered numbers), Scanpy's self-column removal for duplicated
cells, the failure modes Scanpy has, and the stage outputs of the single
native call against Scanpy when Scanpy is installed.
"""
import hashlib

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")
from tenex.pseudotime._ext import ext as _ext  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def ext():
    return _ext()


def _curve(n, d, seed, dtype=np.float32):
    rng = np.random.default_rng(seed)
    s = np.sort(rng.uniform(0, 1, n))
    basis = rng.normal(size=(3, d))
    x = np.stack([s, np.sin(5 * s), s ** 2], 1) @ basis + rng.normal(scale=0.05, size=(n, d))
    return x.astype(dtype)


def _codes(ext, clusters, device):
    from tenex.pseudotime import _paga as pg

    kind, values, strings, _ = pg._cluster_input(clusters, torch.device(device))
    codes, n_clusters, numeric, names = ext.paga_cluster_codes(
        kind, values, strings, torch.empty(0, device=device))
    return codes.cpu().tolist(), int(n_clusters), numeric, list(names)


@pytest.mark.parametrize("device", DEVICES)
def test_string_labels_follow_categorical_natural_sort(ext, device):
    """String labels: Categorical code-point order, then natural sort (as anndata does)."""
    labels = ["a1", "a01", "a001", "b", "", "10", "9", "a10b2", "a10b10", "A", "_x", "a 1", "a1 "]
    clusters = np.array(labels + labels[:3], dtype=object)
    codes, n_clusters, _, names = _codes(ext, clusters, device)
    # pd.Categorical code-point order, then natsorted (stable for equal keys)
    assert names == ["", "9", "10", "A", "_x", "a001", "a01", "a1", "a1 ", "a10b2", "a10b10", "a 1", "b"]
    assert n_clusters == len(names)
    assert codes == [names.index(v) for v in clusters]
    codes, _, _, names = _codes(ext, np.array([f"cluster{i % 12}" for i in range(40)]), device)
    assert names == [f"cluster{i}" for i in range(12)]


def test_string_labels_match_natsort_library(ext):
    natsort = pytest.importorskip("natsort")
    rng = np.random.default_rng(3)
    alphabet = list("ab0129Z_ .-")
    for _ in range(200):
        distinct = sorted({"".join(rng.choice(alphabet, rng.integers(0, 6))) for _ in range(rng.integers(1, 25))})
        clusters = np.array(distinct + distinct[:1], dtype=object)
        _, _, _, names = _codes(ext, clusters, "cpu")
        assert names == natsort.natsorted(distinct)


@pytest.mark.parametrize("device", DEVICES)
def test_categorical_codes_are_used_as_given(ext, device):
    pd = pytest.importorskip("pandas")
    values = np.array([3, 1, 3, 2, 1, 1])
    cat = pd.Categorical(values, categories=[3, 99, 1, 2, 77])
    codes, n_clusters, _, _ = _codes(ext, cat, device)
    assert codes == cat.codes.tolist()
    # the PAGA matrix of Scanpy has max(code) + 1 rows: interior unused
    # category 99 keeps an empty row, trailing unused category 77 is dropped
    assert n_clusters == 4
    codes_series, _, _, _ = _codes(ext, pd.Series(cat), device)
    assert codes_series == codes


@pytest.mark.parametrize("device", DEVICES)
def test_numeric_labels_follow_pandas_categorical(ext, device):
    pd = pytest.importorskip("pandas")
    for values in (np.array([5, -3, 5, 0, 12, -3], dtype=np.int64),
                   np.array([0.5, -0.0, 0.0, 2.0, 0.5], dtype=np.float64),
                   np.array([True, False, True]),
                   np.array([200, 3, 7, 3], dtype=np.uint8)):
        codes, n_clusters, numeric, _ = _codes(ext, values, device)
        ref = pd.Categorical(values)
        assert codes == ref.codes.tolist()
        assert n_clusters == len(ref.categories)
        assert np.array_equal(numeric.cpu().numpy(), np.asarray(ref.categories, dtype=values.dtype))
    tensor_codes, _, _, _ = _codes(ext, torch.tensor([4, 2, 4, 9]), device)
    assert tensor_codes == [1, 0, 1, 2]


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_labels_fail_closed(ext, device):
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError):
        _codes(ext, np.array([1.0, np.nan, 2.0]), device)
    with pytest.raises(ValueError):
        _codes(ext, pd.Categorical(["a", None, "b", "a"]), device)
    with pytest.raises(ValueError):
        _codes(ext, np.array(["café", "cafe", "cafe"], dtype=object), device)
    with pytest.raises(ValueError):
        _codes(ext, np.array(["a", "b", "c"], dtype=object), device)  # all distinct
    # A missing label is a value outside the categories (ValueError), bytes a wrong type.
    with pytest.raises(ValueError, match="missing values"):
        _codes(ext, np.array(["a", None, "a"], dtype=object), device)
    with pytest.raises(TypeError):
        _codes(ext, np.array([b"a", b"a"], dtype=object), device)


def _scanpy_paga(indices, labels, n_neighbors):
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    sc = pytest.importorskip("scanpy")
    sparse = pytest.importorskip("scipy.sparse")
    from scanpy.neighbors import _get_sparse_matrix_from_indices_distances

    n = len(labels)
    adata = anndata.AnnData(np.zeros((n, 1), dtype=np.float32),
                            obs=pd.DataFrame({"cluster": pd.Categorical(labels)},
                                             index=[str(i) for i in range(n)]))
    adata.obsp["distances"] = _get_sparse_matrix_from_indices_distances(
        indices, np.ones(indices.shape, dtype=np.float32), keep_self=False)
    adata.obsp["connectivities"] = sparse.csr_matrix((n, n), dtype=np.float32)
    adata.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                              "params": {"n_neighbors": n_neighbors, "method": "umap"}}
    try:
        sc.tl.paga(adata, groups="cluster", model="v1.2")
    except ImportError:
        pytest.skip("an optional dependency of the reference PAGA is not installed")
    return (adata.uns["paga"]["connectivities"].toarray(),
            adata.uns["paga"]["connectivities_tree"].toarray(), np.asarray(adata.uns["cluster_sizes"]))


@pytest.mark.parametrize("device", DEVICES)
def test_first_column_is_removed_even_when_a_duplicate_precedes_self(ext, device):
    rng = np.random.default_rng(5)
    n, k, nc = 60, 6, 5
    labels = rng.integers(0, nc, n)
    labels[:nc] = np.arange(nc)
    indices = np.empty((n, k), dtype=np.int64)
    for cell in range(n):
        others = rng.choice(np.delete(np.arange(n), cell), k - 1, replace=False)
        indices[cell] = np.concatenate([[cell], others])
    # rows 3 and 7: a duplicated cell sorts before the cell itself
    for row, dup in ((3, 10), (7, 20)):
        indices[row, 0], indices[row, 1] = dup, row
    conn, tree, sizes = ext.paga_connectivities_native(
        torch.as_tensor(indices, device=device), torch.ones((n, k), device=device),
        torch.as_tensor(labels, device=device), nc)
    ref_conn, ref_tree, ref_sizes = _scanpy_paga(indices, labels, k)
    assert np.array_equal(conn.cpu().numpy(), ref_conn)
    assert np.array_equal(tree.cpu().numpy(), ref_tree)
    assert np.array_equal(sizes.cpu().numpy(), ref_sizes)
    # Scanpy requires one row that starts with the cell itself
    shifted = np.roll(np.arange(n), 1)[:, None] * np.ones((1, k), dtype=np.int64)
    with pytest.raises(ValueError, match="first neighbor"):
        ext.paga_connectivities_native(
            torch.as_tensor(shifted, device=device), torch.ones((n, k), device=device),
            torch.as_tensor(labels, device=device), nc)


@pytest.mark.parametrize("device", DEVICES)
def test_partition_without_inter_cluster_edges_fails(ext, device):
    """A partition without edges between clusters raises, as Scanpy does."""
    n = 30
    indices = np.stack([np.arange(n), (np.arange(n) + 1) % n], 1)
    with pytest.raises(ValueError, match="different clusters"):
        ext.paga_connectivities_native(
            torch.as_tensor(indices, device=device), torch.ones((n, 2), device=device),
            torch.zeros(n, dtype=torch.int64, device=device), 1)


@pytest.mark.parametrize("device", DEVICES)
def test_details_come_from_the_single_native_call(ext, device):
    X = _curve(240, 12, 7)
    clusters = np.array([f"c{i % 11}" for i in range(len(X))], dtype=object)
    public = tp.paga(X, clusters, 0, device=device)
    pt, details = tp.paga(X, clusters, 0, device=device, return_details=True)
    assert torch.equal(public.cpu(), pt.cpu())
    assert list(details["cluster_labels"]) == [f"c{i}" for i in range(11)]
    assert details["cluster_connectivities"].shape == (11, 11)
    assert details["knn_distances64"].dtype == torch.float64
    assert details["connectivities"].layout == torch.sparse_csr
    arpack_pt, arpack = tp.paga(X, clusters, 0, device=device, return_details=True, eigensolver="arpack")
    for key in ("cluster_connectivities", "cluster_connectivities_tree", "cluster_sizes", "knn_indices"):
        assert torch.equal(details[key].cpu(), arpack[key].cpu())


def test_cpu_and_cuda_graph_outputs_are_identical():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    X = _curve(300, 10, 11)
    clusters = np.arange(len(X)) % 7
    _, cpu = tp.paga(X, clusters, 0, device="cpu", return_details=True)
    _, gpu = tp.paga(X, clusters, 0, device="cuda", return_details=True)
    for key in ("cluster_connectivities", "cluster_connectivities_tree", "cluster_sizes", "cluster_codes",
                "knn_indices", "knn_distances", "knn_distances64"):
        assert torch.equal(cpu[key], gpu[key].cpu()), key
    assert torch.equal(cpu["connectivities"].values(), gpu["connectivities"].values().cpu())


# SHA-256 of the kNN of the duplicated-cells input below as scikit-learn computes it through Scanpy on hosts with
# AVX-512 (Zen 5, Cascade Lake Xeon). TENEX gives these on every host and device. On an AVX2 host (Zen 3) the
# Scanpy distances differ in 6 of 3,600 entries by one float32 ulp, because the vector code of the reference depends
# on the CPU.
_DUPLICATED_KNN = {
    "knn_indices": "int64 (240, 15) 11af57c75aa1c50fcf674008bbad4cf567fa46f6c23d53b7f89c6138e1c0a1cf",
    "knn_distances": "float32 (240, 15) 1accac838d586852461a0f5ade1a1fa573a573562f0a0ffc53fb89da90d4784f",
    "knn_distances64": "float64 (240, 15) 76c19922595e5d6386e692e184e45097de3a7418f24371b0feb5fe86156d8ed3",
}


def _digest(array):
    array = np.ascontiguousarray(array)
    return f"{array.dtype} {array.shape} {hashlib.sha256(array.tobytes()).hexdigest()}"


@pytest.mark.parametrize("device", DEVICES)
def test_matches_reference_from_pca_with_duplicated_cells(device):
    """Stage outputs against Scanpy from PCA input with duplicated cells.

    The kNN of TENEX equals the stored digests of the reference on every host. The stage outputs are compared with
    the reference computed on this host where its kNN reproduces those digests."""
    # 240 = 15 * 16 cells in one scikit-learn chunk; every state appears twice
    base = _curve(120, 16, 13)
    rng = np.random.default_rng(17)
    X = np.concatenate([base, base])[rng.permutation(240)]
    clusters = np.array([f"g{int(c)}" for c in rng.integers(0, 12, 240)], dtype=object)
    _, d = tp.paga(X, clusters, 0, device=device, return_details=True)
    for key, expected in _DUPLICATED_KNN.items():
        assert _digest(d[key].cpu().numpy()) == expected, key

    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    sc = pytest.importorskip("scanpy")
    from scanpy.neighbors import Neighbors
    if not hasattr(Neighbors, "_compute_connectivites"):
        pytest.skip("Scanpy before 1.12 has no Neighbors._compute_connectivites to capture the kNN")

    captured = {}
    original = Neighbors._compute_connectivites

    def capture(self, method, knn_ind_dist=None):
        captured["knn"] = (np.array(knn_ind_dist[0]), np.array(knn_ind_dist[1]))
        return original(self, method, knn_ind_dist)

    adata = anndata.AnnData(np.zeros((240, 1), dtype=np.float32), obs=pd.DataFrame({"g": clusters}, index=[str(i) for i in range(240)]))
    adata.obsm["X_pca"] = X
    try:
        Neighbors._compute_connectivites = capture
        sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_pca", random_state=0, transformer="sklearn")
    finally:
        Neighbors._compute_connectivites = original
    if (_digest(captured["knn"][0]) != _DUPLICATED_KNN["knn_indices"]
            or _digest(captured["knn"][1]) != _DUPLICATED_KNN["knn_distances64"]):
        pytest.skip("the scikit-learn kNN of the reference on this host differs from the stored digests of an AVX-512 "
                    "host (its vector code depends on the CPU); the TENEX kNN equals the stored digests")
    try:
        sc.tl.paga(adata, groups="g", model="v1.2")
    except ImportError:
        pytest.skip("an optional dependency of the reference PAGA is not installed")
    assert np.array_equal(d["knn_indices"].cpu().numpy(), captured["knn"][0])
    assert np.array_equal(d["knn_distances64"].cpu().numpy(), captured["knn"][1])
    conn = adata.obsp["connectivities"].tocsr()
    assert np.array_equal(d["connectivities"].crow_indices().cpu().numpy(), conn.indptr)
    assert np.array_equal(d["connectivities"].col_indices().cpu().numpy(), conn.indices)
    assert np.array_equal(d["connectivities"].values().cpu().numpy(), conn.data)
    assert list(d["cluster_labels"]) == list(adata.obs["g"].cat.categories)
    assert np.array_equal(d["cluster_connectivities"].cpu().numpy(), adata.uns["paga"]["connectivities"].toarray())
    assert np.array_equal(d["cluster_connectivities_tree"].cpu().numpy(),
                          adata.uns["paga"]["connectivities_tree"].toarray())
    assert np.array_equal(d["cluster_sizes"].cpu().numpy(), adata.uns["g_sizes"])
