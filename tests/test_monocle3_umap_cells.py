"""The UMAP step (reduce_dimension) and cluster_cells of the Monocle 3 pathway.

CPU: the exact path against Monocle 3 1.4.27 in R (single-threaded): the stored UMAP coordinates, the generator state
after the step, the intermediates (neighbors, sigma, rho, initial coordinates), the cluster graph, the Leiden
communities, the partitions, and learn_graph + order_cells started from them (pseudotime and principal points), bit
for bit, on every host thread count and in two processes.

Fixture tests/data/monocle3_umap_cells_reference.npz: data only, the inputs (500 x 50 binary32 principal components)
and the outputs of the R reference for two synthetic sets: a connected branching tree (spectral start, one cluster)
and two orthogonal groups (a disconnected neighbor graph: the principal-component start, two clusters). The larger
reference sets (mESC, skin, 10,000 Tabula Sapiens cells) are read from --monocle3-umap-reference when given (the folder with
inputs/ and r_out/), else those tests skip.

CUDA: the agreement of the CUDA path with the exact path within the variation of R across its seeds (embedding
quality, clusters, partitions), its determinism for every memory plan, and the neighbor lists against the exact
path.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import child_hooks
import tenex as tnx
from tenex.pseudotime import ops
from tenex.pseudotime._ext import ext

FIXTURE = Path(__file__).resolve().parent / "data" / "monocle3_umap_cells_reference.npz"
SETS = ("synthetic_tree500", "synthetic_split500")


def _fixture(name):
    z = np.load(FIXTURE)
    return {key.split("__", 1)[1]: z[key] for key in z.files if key.startswith(name + "__")}


def _reference_folder(request):
    folder = request.config.getoption("--monocle3-umap-reference")
    if folder is None or not Path(folder, "r_out").is_dir():
        pytest.skip("needs --monocle3-umap-reference (the folder of the R reference runs)")
    return Path(folder)


def _reference_set(folder, name):
    z = np.load(folder / "r_out" / name / "ref" / "reference.npz")
    data = {key: z[key] for key in z.files}
    data["meta"] = json.loads(str(z["meta_json"]))
    data["pcs"] = np.load(folder / "inputs" / f"{name}_pcs.npy")
    return data


def _check_exact(ref, umap, clusters):
    np.testing.assert_array_equal(umap.embedding.numpy(), ref["umap"])
    np.testing.assert_array_equal(umap.rng_state.numpy(), ref["rng_after_reduce_dimension"])
    d = umap.details
    np.testing.assert_array_equal(d["knn_index"].numpy(), ref["knn_umap_idx"])
    np.testing.assert_array_equal(d["sigma"].numpy(), ref["smooth_sigma"])
    np.testing.assert_array_equal(d["rho"].numpy(), ref["smooth_rho"])
    np.testing.assert_array_equal(d["initial_coordinates"].numpy(), ref["umap_init"])
    np.testing.assert_array_equal(clusters.clusters.numpy(), ref["clusters"])
    np.testing.assert_array_equal(clusters.partitions.numpy(), ref["partitions"])
    np.testing.assert_array_equal(clusters.details["edge_to"].numpy(), ref["cluster_edge_to"])


@pytest.mark.parametrize("name", SETS)
def test_exact_path_equals_the_reference(name):
    ref = _fixture(name)
    umap = ops.umap_embedding(ref["pcs"], return_details=True)
    assert umap.start == ("pca" if name == "synthetic_split500" else "spectral")
    clusters = ops.cluster_cells(umap.embedding, return_details=True)
    _check_exact(ref, umap, clusters)
    assert clusters.modularity == float(ref["leiden_modularity"][0])
    assert clusters.details["quality"] == float(ref["leiden_quality"][0])


@pytest.mark.parametrize("name", SETS)
def test_monocle3_from_principal_components_equals_the_reference(name):
    ref = _fixture(name)
    pseudotime, details = tnx.pseudotime.monocle3(ref["pcs"], ref["roots"].astype(np.int64), return_details=True)
    np.testing.assert_array_equal(pseudotime.numpy(), ref["pseudotime"])
    np.testing.assert_array_equal(details["principal_points"].numpy().ravel(order="F"), ref["principal_points"].ravel())
    np.testing.assert_array_equal(details["reduce_dimension"].embedding.numpy(), ref["umap"])
    # run(): the same from the principal components, roots by index
    result = tnx.pseudotime.run("monocle3", ref["pcs"], root=(ref["roots"].astype(np.int64)).tolist())
    np.testing.assert_array_equal(result.pseudotime.numpy(), ref["pseudotime"])


def test_existing_inputs_keep_working():
    ref = _fixture("synthetic_tree500")
    umap = ops.umap_embedding(ref["pcs"])
    clusters = ops.cluster_cells(umap.embedding)
    roots = ref["roots"].astype(np.int64)
    given = tnx.pseudotime.monocle3(umap.embedding, roots, clusters=clusters.clusters, partitions=clusters.partitions,
                        rng_state=umap.rng_state)
    np.testing.assert_array_equal(given.numpy(), ref["pseudotime"])
    # the UMAP given without clusters: cluster_cells runs first
    computed = tnx.pseudotime.monocle3(umap.embedding, roots, rng_state=umap.rng_state)
    np.testing.assert_array_equal(computed.numpy(), ref["pseudotime"])
    with pytest.raises(ValueError, match="without clusters"):
        tnx.pseudotime.monocle3(umap.embedding, roots, partitions=clusters.partitions)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("seed, n_clusters, expected", [
    (42, 6, "34cf8f805e593e97b18fe6a73347d3346f264c476dfcb656cca8b2da741d8bd3"),
    (17, 4, "fee934d34b6ed69dfc1d9a14f78ea07c4f41013725109467a65f2c191a3337a5"),
])
def test_leiden_seed_is_independent_of_graph_seed(device, seed, n_clusters, expected):
    # SHA-256 of little-endian int32 cluster labels from Monocle 3 1.4.27
    # cluster_cells(cds, k=10, resolution=0.01, random_seed=seed) on these coordinates.
    embedding = np.random.Generator(np.random.PCG64(2016)).normal(size=(500, 2))
    _, details = tnx.pseudotime.monocle3(
        embedding, [0], reference=True, device=device, use_partition=False, return_details=True,
        random_seed=0, cluster_options={"k": 10, "resolution": 0.01, "random_seed": seed})
    grouped = details["cluster_cells"]
    assert grouped.n_clusters == n_clusters
    assert hashlib.sha256(grouped.clusters.cpu().numpy().astype("<i4").tobytes()).hexdigest() == expected


@pytest.mark.parametrize("options, message", [
    ({"cluster_options": {"random_seed": 0}}, "random_seed"),
    ({"cluster_options": {"random_seed": 2**31}}, "random_seed"),
    ({"cluster_options": {"neighbor_search": "exact"}}, "cluster_options"),
    ({"umap_options": {"neighbor_search": "exact"}}, "umap_options"),
    ({"umap_options": {"layout": "parallel"}}, "layout"),
    ({"neighbor_search": "exact"}, "neighbor_search"),
    ({"louvain_draws": False}, "louvain_draws"),
])
def test_reference_settings_checked_before_umap(options, message):
    # Too few cells for the default UMAP neighborhood if validation runs late.
    with pytest.raises(ValueError, match=message):
        tnx.pseudotime.monocle3(np.ones((5, 3)), [0], reference=True, **options)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("name", SETS)
def test_reference_from_pcs_matches_r_on_cuda(name):
    ref = _fixture(name)
    umap_options = {"layout": None}
    cluster_options = {"random_seed": 42}
    pt, details = tnx.pseudotime.monocle3(
        ref["pcs"], ref["roots"].astype(np.int64), device="cuda", reference=True,
        umap_options=umap_options, cluster_options=cluster_options, return_details=True)
    assert umap_options == {"layout": None}
    assert cluster_options == {"random_seed": 42}
    assert pt.is_cuda
    np.testing.assert_array_equal(details["reduce_dimension"].embedding.cpu().numpy(), ref["umap"])
    np.testing.assert_array_equal(details["cluster_cells"].clusters.cpu().numpy(), ref["clusters"])
    np.testing.assert_array_equal(details["cluster_cells"].partitions.cpu().numpy(), ref["partitions"])
    np.testing.assert_array_equal(pt.cpu().numpy(), ref["pseudotime"])


def test_thread_counts_and_processes_give_the_same_bits():
    ref = _fixture("synthetic_tree500")
    threads = torch.get_num_threads()
    results = []
    try:
        for count in (1, 2, 7):
            torch.set_num_threads(count)
            umap = ops.umap_embedding(ref["pcs"])
            results.append((umap.embedding.numpy().tobytes(), ops.cluster_cells(umap.embedding).clusters.numpy().tobytes()))
    finally:
        torch.set_num_threads(threads)
    assert len(set(results)) == 1
    script = ("import sys, numpy as np\nfrom tenex.pseudotime import ops\n"
              "z = np.load(sys.argv[1])\nu = ops.umap_embedding(z['synthetic_tree500__pcs'])\n"
              "sys.stdout.write(u.embedding.numpy().tobytes().hex())\n")
    child = subprocess.run([sys.executable, "-c", script, str(FIXTURE)], capture_output=True, text=True, check=True,
                           env=child_hooks.environment())
    assert bytes.fromhex(child.stdout) == results[0][0]


def test_argument_rules():
    pcs = _fixture("synthetic_tree500")["pcs"]
    with pytest.raises(ValueError, match="smaller than the number of cells"):
        ops.umap_embedding(pcs[:15])
    with pytest.raises(ValueError, match="n_neighbors"):
        ops.umap_embedding(pcs, n_neighbors=1)
    with pytest.raises(ValueError, match="finite"):
        bad = pcs.copy()
        bad[3, 2] = np.nan
        ops.umap_embedding(bad)
    with pytest.raises(ValueError, match="dtype"):
        ops.umap_embedding(pcs, dtype="int32")
    with pytest.raises(ValueError, match="2 UMAP"):
        ops.cluster_cells(pcs)
    with pytest.raises(ValueError, match="at least 3"):
        ops.cluster_cells(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="must not set"):
        tnx.pseudotime.monocle3(pcs, 0, umap_options={"device": "cpu"})
    as_float32 = ops.umap_embedding(pcs, dtype="float32")
    assert as_float32.embedding.dtype == torch.float32


def test_edge_cases_of_the_clusters():
    # duplicated cells (the self of a cell may come second in its neighbor list), one cluster (one partition)
    rng = np.random.default_rng(3)
    points = rng.normal(size=(60, 2))
    points = np.concatenate([points, points[:10]])
    result = ops.cluster_cells(points, return_details=True)
    assert result.n_partitions >= 1 and result.clusters.min() == 1
    assert not bool((result.details["edge_from"] == result.details["edge_to"]).any())
    one = ops.cluster_cells(np.random.default_rng(0).normal(size=(30, 2)), resolution=1e-9, return_details=True)
    assert one.n_clusters == 1 and bool((one.partitions == 1).all()) and one.details["partition_num_links"] is None
    # k above n - 2: k = n - 2 with a warning
    with pytest.warns(UserWarning, match="k is larger"):
        small = ops.cluster_cells(np.random.default_rng(1).normal(size=(10, 2)))
    assert small.details["k"] == 8
    # two groups without links between them: every link statistic is 0, each cluster its own partition
    far = np.concatenate([np.random.default_rng(5).normal(size=(40, 2)),
                          np.random.default_rng(6).normal(size=(40, 2)) + 1000.0])
    split = ops.cluster_cells(far, k=5, return_details=True)
    assert split.n_clusters == 2 and split.n_partitions == 2
    assert not bool(split.details["partition_num_links"].any()) and not bool(split.details["partition_qvalues"].any())


@pytest.mark.parametrize("name", ("mesc", "skin", "ts2_10k"))
def test_exact_path_equals_the_larger_reference_sets(request, name):
    folder = _reference_folder(request)
    ref = _reference_set(folder, name)
    umap = ops.umap_embedding(ref["pcs"], return_details=True)
    clusters = ops.cluster_cells(umap.embedding, return_details=True)
    _check_exact(ref, umap, clusters)
    pseudotime, details = tnx.pseudotime.monocle3(umap.embedding, ref["roots"].astype(np.int64), clusters=clusters.clusters,
                                      partitions=clusters.partitions, rng_state=umap.rng_state, return_details=True)
    np.testing.assert_array_equal(pseudotime.numpy(), ref["pseudotime"])
    np.testing.assert_array_equal(details["principal_points"].numpy().ravel(order="F"), ref["principal_points"].ravel())


# ---------------------------------------------------------------- CUDA path

def _quality(pcs, embedding, reference_lists, k=14):
    """kNN preservation (the reference cosine lists without the cell, among its 14 nearest in the embedding) and
    trustworthiness (14 neighbors, cosine input, at most 5,000 cells), as the R variation was measured."""
    from sklearn.manifold import trustworthiness
    from sklearn.neighbors import NearestNeighbors

    n = embedding.shape[0]
    idx = NearestNeighbors(n_neighbors=k + 1).fit(embedding).kneighbors(embedding, return_distance=False)
    preserved = np.mean([len(set(r[r != i][:k]) & set([j for j in h if j != i][:k])) / k
                         for i, (r, h) in enumerate(zip(idx, reference_lists))])
    subset = np.sort(np.random.default_rng(0).choice(n, min(n, 5000), replace=False))
    trust = trustworthiness(pcs[subset].astype(np.float64), embedding[subset], n_neighbors=k, metric="cosine")
    return preserved, trust


# The thresholds: the least value of R over its seeds (kNN preservation - 0.005, trustworthiness - 0.002, ARI).
THRESHOLDS = {
    "synthetic_tree500": dict(knn=0.267, trust=0.816, ari_clusters=1.0, ari_partitions=1.0),
    "synthetic_split500": dict(knn=0.154, trust=0.812, ari_clusters=1.0, ari_partitions=1.0),
}


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("name", SETS)
def test_cuda_path_agrees_with_the_exact_path(name):
    from sklearn.metrics import adjusted_rand_score

    ref = _fixture(name)
    # the default up to 200,000 cells: the serial layout of the exact path, so its bits
    serial = ops.umap_embedding(ref["pcs"], device="cuda")
    assert serial.embedding.is_cuda and serial.details["layout_kind"] == "serial"
    np.testing.assert_array_equal(serial.embedding.cpu().numpy(), ref["umap"])
    umap = ops.umap_embedding(ref["pcs"], device="cuda", layout="parallel")
    assert umap.details["layout_kind"] == "parallel"
    np.testing.assert_array_equal(umap.rng_state.numpy(), ref["rng_after_reduce_dimension"])
    embedding = umap.embedding.cpu().numpy()
    preserved, trust = _quality(ref["pcs"], embedding, ref["knn_umap_idx"])
    limits = THRESHOLDS[name]
    assert preserved >= limits["knn"] - 0.005
    assert trust >= limits["trust"] - 0.002
    clusters = ops.cluster_cells(umap.embedding, device="cuda")
    assert adjusted_rand_score(ref["clusters"], clusters.clusters.cpu().numpy()) >= limits["ari_clusters"]
    assert adjusted_rand_score(ref["partitions"], clusters.partitions.cpu().numpy()) >= limits["ari_partitions"]
    # cluster_cells on a GPU: the graph and the communities of the exact path for the same coordinates
    exact = ops.cluster_cells(embedding, return_details=True)
    np.testing.assert_array_equal(clusters.clusters.cpu().numpy(), exact.clusters.numpy())
    np.testing.assert_array_equal(clusters.partitions.cpu().numpy(), exact.partitions.numpy())
    # the exact nearest cells: every list holds the cell and 20 cells at least as near as those of the index
    nearest = ops.cluster_cells(umap.embedding, device="cuda", neighbor_search="exact", return_details=True)
    assert adjusted_rand_score(exact.clusters.numpy(), nearest.clusters.cpu().numpy()) >= limits["ari_clusters"] - 0.2
    assert bool((nearest.details["knn_distance"] <= exact.details["knn_distance"].max(dim=1, keepdim=True).values).all())
    with pytest.raises(ValueError, match="CUDA path"):
        ops.cluster_cells(embedding, neighbor_search="exact")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("name", SETS)
def test_cuda_neighbors(name):
    ref = _fixture(name)
    cpu = ops.umap_embedding(ref["pcs"], return_details=True)
    # the Annoy index of the exact path searched on the GPU: its lists and distances
    gpu = ops.umap_embedding(ref["pcs"], device="cuda", return_details=True)
    np.testing.assert_array_equal(gpu.details["knn_index"].numpy(), ref["knn_umap_idx"])
    np.testing.assert_array_equal(gpu.details["knn_distance"].numpy(), cpu.details["knn_distance"].numpy())
    np.testing.assert_array_equal(gpu.details["sigma"].numpy(), ref["smooth_sigma"])
    np.testing.assert_array_equal(gpu.details["graph_weight"].numpy(), cpu.details["graph_weight"].numpy())
    # the exact nearest cells: where the lists hold the same cells, the distances of the index
    exact = ops.umap_embedding(ref["pcs"], device="cuda", neighbor_search="exact", return_details=True)
    got, want = exact.details["knn_index"].numpy(), cpu.details["knn_index"].numpy()
    assert np.mean([len(set(a) & set(b)) / a.size for a, b in zip(got, want)]) >= 0.98
    same = np.array([set(a) == set(b) for a, b in zip(got, want)])
    np.testing.assert_array_equal(np.sort(exact.details["knn_distance"].numpy()[same], axis=1),
                                  np.sort(cpu.details["knn_distance"].numpy()[same], axis=1))
    with pytest.raises(ValueError, match="CUDA path"):
        ops.umap_embedding(ref["pcs"], neighbor_search="exact")
    with pytest.raises(ValueError, match="CUDA path"):
        ops.umap_embedding(ref["pcs"], layout="parallel")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("search", ("annoy", "exact"))
def test_cuda_path_is_deterministic_for_every_plan(hooks, search):
    ref = _fixture("synthetic_tree500")
    first = ops.umap_embedding(ref["pcs"], device="cuda", neighbor_search=search, layout="parallel").embedding.cpu()
    again = ops.umap_embedding(ref["pcs"], device="cuda", neighbor_search=search, layout="parallel").embedding.cpu()
    assert torch.equal(first, again)
    native = ext("cuda")
    assert native.last_umap_plan()["spectral_on_device"]
    # every stage in batches of at most 37 rows, the spectral start on the host: the same bits
    hooks(umap_cuda_batch=37, umap_cuda_spectral="host")
    batched = ops.umap_embedding(ref["pcs"], device="cuda", neighbor_search=search, layout="parallel").embedding.cpu()
    plan = native.last_umap_plan()
    assert plan["layout_node_batches"] > 1 and plan["placement_batches"] > 1 and not plan["spectral_on_device"]
    if search == "exact":
        assert plan["knn_query_batches"] > 1 and plan["knn_candidate_chunks"] > 1
    else:
        assert plan["index_query_batches"] > 1
    assert torch.equal(first, batched)
    # a bounded plan of the device memory: the same bits
    hooks(umap_cuda_batch=None, umap_cuda_spectral=None, native_plan_bytes=64 << 20)
    bounded = ops.umap_embedding(ref["pcs"], device="cuda", neighbor_search=search, layout="parallel").embedding.cpu()
    assert torch.equal(first, bounded)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_path_refuses_a_device_without_room_for_its_least_unit(hooks):
    ref = _fixture("synthetic_tree500")
    hooks(native_device_bytes=1 << 16)
    with pytest.raises(ValueError, match="needs .* bytes of device memory"):
        ops.umap_embedding(ref["pcs"], device="cuda")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_monocle3_from_principal_components():
    ref = _fixture("synthetic_tree500")
    roots = (ref["roots"].astype(np.int64)).tolist()
    result = tnx.pseudotime.run("monocle3", ref["pcs"], root=roots, device="cuda")
    assert result.pseudotime.is_cuda and int(result.pseudotime.shape[0]) == 500
    assert bool(torch.isfinite(result.pseudotime).any())
