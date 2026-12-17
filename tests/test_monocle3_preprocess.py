"""The size factors and preprocess_cds (methods "PCA" and "LSI") of the Monocle 3 pathway, and the pathway from raw
counts.

CPU: against Monocle 3 1.4.27 in R 4.4.3 (OpenBLAS 0.3.33 at one thread), bit for bit: the size factors (both methods,
with and without rounding), the normalized values, the kept genes, the column statistics, the start vector, the
singular values and vectors, the scores, the rotation, sdev, the proportions of the variance, the restarts and
products of the truncated SVD and the generator state after the step (the sparse and the dense normalization paths,
working dimensions above 128); LSI (its column and row sums, scores, rotation, sdev and generator state, also on the
dense path, the tiny branch and with use_genes) and its errors; the pathway from counts to the pseudotime with PCA and
with LSI; the same bits on every host thread count and for every input format.

Fixture tests/data/monocle3_preprocess_reference.npz and .json: synthetic counts (ours) and, for every reference run,
the SHA-256 of each output of R (its float64 or int32/int64 bytes in C order) with the restarts and products of the
run and its warnings and errors as codes (see "source" of the .json; the size factors and a few singular values are
stored as values). The R calls of the runs:
    M <- new("dgCMatrix", i = indices, p = indptr, x = data, Dim = c(G, C), Dimnames = list(genes, cells))
    cds <- new_cell_data_set(M, gene_metadata = data.frame(gene_short_name = genes, row.names = genes))
    cds <- preprocess_cds(cds, <arguments of the run>)
    cds <- reduce_dimension(cds); cds <- cluster_cells(cds); cds <- learn_graph(cds)
    cds <- order_cells(cds, root_cells = cells[root_cells + 1])          (the full-pathway runs)
with reduce_dimension(cds, preprocess_method = "LSI") for the pathway runs of LSI ("lsi_pathways"). The runs of
"extra_runs" record their R call and the keyword arguments of steps.preprocess_cds. The larger reference sets (pbmc1k,
liveseq, syn_large) are read from --monocle3-preprocess-reference when given (the folder of the reference runs, with
the runs of LSI and the other options in the folder ref_extra next to it), else those tests skip.

CUDA: every output of the CPU path bit for bit (PCA and LSI), with the sparse products of the SVD on the GPU and on the
host, the host form of the CUDA path, determinism, the plans of the device memory (batches down to the least unit of
each stage, the arrays of the SVD on the GPU or on the host, the same bits), the host plan, and the pathway.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import child_hooks
import tenex as tnx
from tenex import _hooks
from tenex.pseudotime import steps

DATA = Path(__file__).resolve().parent / "data"
FIXTURE = DATA / "monocle3_preprocess_reference.npz"
META = DATA / "monocle3_preprocess_reference.json"

# run -> keyword arguments of preprocess_cds
RUNS = {
    "default": {},
    "size_only": {"norm_method": "size_only"},
    "none": {"norm_method": "none"},
    "noscale": {"scaling": False},
    "size_only_noscale": {"norm_method": "size_only", "scaling": False},
    "dim10": {"num_dim": 10},
    "pc1": {"pseudo_count": 1},
    "usegenes": {},
    "dense_log_pc0": {"pseudo_count": 0},
    "dense_log_pc2": {"pseudo_count": 2},
    "dense_size_only_pc1": {"norm_method": "size_only", "pseudo_count": 1},
    "dense_log_pc2_noscale": {"pseudo_count": 2, "scaling": False},
}

EXACT_RUNS = [("syn_basic", run) for run in ("default", "size_only", "none", "noscale", "size_only_noscale", "dim10",
                                             "pc1", "usegenes", "dense_log_pc0")] + [
    (case, "default") for case in ("syn_traj", "syn_dense", "syn_wide", "syn_narrow7", "syn_tiny5", "syn_explicit0",
                                   "syn_nonint", "syn_constgene")]
DENSE_RUNS = [("syn_basic", "dense_log_pc2_noscale"), ("syn_dense", "dense_log_pc2"),
              ("syn_dense", "dense_size_only_pc1")]

# the runs of "extra_runs" with results (the others end with an error or NaN results in R)
EXTRA_RUNS = [(case, tag) for case, runs in json.loads(META.read_text())["extra_runs"].items()
              for tag, entry in sorted(runs.items()) if entry["error"] is None and not entry["nan_results"]]


def _sha(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array)).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def reference():
    z = np.load(FIXTURE)
    return {key: z[key] for key in z.files}, json.loads(META.read_text())


def _counts(ref, case):
    """The counts of a case as a cells x genes SciPy CSR matrix (the genes x cells dgCMatrix transposed)."""
    import scipy.sparse as sp
    arrays = ref[0]
    genes, cells = arrays[f"{case}__genes"], arrays[f"{case}__cells"]
    m = sp.csc_matrix((arrays[f"{case}__data"], arrays[f"{case}__indices"], arrays[f"{case}__indptr"]),
                      shape=(len(genes), len(cells)))
    return m.T.tocsr(), [str(g) for g in genes], [str(c) for c in cells]


def _run_options(ref, case, run, genes):
    options = dict(RUNS[run])
    if run == "usegenes":
        options["use_genes"] = [str(g) for g in ref[0][f"{case}__{run}__use_genes"]]
        options["gene_names"] = genes
    return options


def _outputs(result):
    """The outputs of a preprocess_cds result under the names of the reference files."""
    d = result.details
    out = {"pca": result.pca, "svd_v": result.svd_v, "svd_sdev": result.svd_sdev,
           "prop_var_expl": result.prop_var_expl, "genes_kept": result.genes_kept.to(torch.int32),
           "singular_values": d["singular_values"], "left_vectors": d["left_vectors"],
           "rng_after_preprocess": result.rng_state}
    if result.svd_center is not None:
        out["svd_center"], out["svd_scale"] = result.svd_center, result.svd_scale
    if not d["dense"]:
        out["normalized_data"] = d["normalized"]
    else:
        out["normalized_dense"] = d["normalized"]
    if not d["full_svd"]:
        out["start_vector"] = d["start_vector"]
    return {key: value.cpu().numpy() for key, value in out.items()}


def _extra_outputs(result):
    """The outputs of a preprocess_cds result (PCA or LSI) under the names of "extra_runs"."""
    lsi = hasattr(result, "lsi")
    out = {"scores": result.lsi if lsi else result.pca, "svd_v": result.svd_v, "svd_sdev": result.svd_sdev,
           "genes_kept": result.genes_kept, "rng_after": result.rng_state}
    if lsi:
        out["col_sums"], out["row_sums"] = result.col_sums, result.row_sums
    else:
        out["prop_var_expl"] = result.prop_var_expl
        if result.svd_center is not None:
            out["svd_center"], out["svd_scale"] = result.svd_center, result.svd_scale
    return {key: value.cpu().numpy() for key, value in out.items()}


def _check_extra(reference, case, tag, result):
    entry = reference[1]["extra_runs"][case][tag]
    outputs = _extra_outputs(result)
    assert set(entry["hashes"]) == set(outputs), f"{case}/{tag}"
    for name, value in outputs.items():
        assert _sha(value) == entry["hashes"][name], f"{case}/{tag}: {name}"


def test_size_factors_equal_the_reference(reference):
    arrays, meta = reference
    for case, runs in meta["cases"].items():
        counts, _, _ = _counts(reference, case)
        if case == "syn_zerocell":
            with pytest.raises(ValueError, match="no counts"):
                steps.estimate_size_factors(counts)
            continue
        sf = steps.estimate_size_factors(counts)
        assert _sha(sf.size_factors.numpy()) == runs["default"]["hashes"]["size_factors"], case
        if "size_factors_log_total" in runs["default"]["hashes"]:
            hashes = runs["default"]["hashes"]
            log_total = steps.estimate_size_factors(counts, method="mean-geometric-mean-log-total")
            plain = steps.estimate_size_factors(counts, round_exprs=False)
            assert _sha(log_total.size_factors.numpy()) == hashes["size_factors_log_total"], case
            assert _sha(plain.size_factors.numpy()) == hashes["size_factors_no_round"], case
            assert _sha(sf.details["cell_totals"].numpy()) == hashes["cell_totals_rounded"], case


@pytest.mark.parametrize("case,run", EXACT_RUNS)
def test_preprocess_equals_the_reference(reference, case, run):
    counts, genes, _ = _counts(reference, case)
    entry = reference[1]["cases"][case][run]
    result = steps.preprocess_cds(counts, return_details=True, **_run_options(reference, case, run, genes))
    outputs = _outputs(result)
    compared = [name for name in outputs if name in entry["hashes"]]
    assert {"pca", "svd_v", "svd_sdev", "prop_var_expl", "rng_after_preprocess"} <= set(compared)
    for name in compared:
        assert _sha(outputs[name]) == entry["hashes"][name], f"{case}/{run}: {name}"
    assert result.details["restarts"] == entry["restarts"]
    assert result.details["products"] == entry["products"]
    assert result.converged == (case != "syn_narrow7")
    assert result.details["full_svd"] == (case == "syn_tiny5" or run == "dense_log_pc0")


def test_rng_state_after_the_step(reference):
    """The state after preprocess_cds is set.seed(2016) advanced by the 2 G' uniforms of rnorm(G') (none on the tiny
    branch), and the UMAP step starts from its own seed, so the pathway needs no hand-over."""
    counts, _, _ = _counts(reference, "syn_basic")
    result = steps.preprocess_cds(counts)
    words = result.rng_state.numpy()
    assert words[0] == 10403 and len(words) == 626
    tiny, _, _ = _counts(reference, "syn_tiny5")
    seeded = steps.preprocess_cds(tiny).rng_state.numpy()
    assert seeded[1] == 624   # the state of set.seed(2016) itself
    assert _sha(seeded) == reference[1]["cases"]["syn_tiny5"]["default"]["hashes"]["rng_after_preprocess"]
    # the UMAP step reseeds: the same coordinates after another state
    umap = steps.umap_embedding(result.pca)
    assert _sha(umap.embedding.numpy()) == reference[1]["cases"]["syn_basic"]["default"]["hashes"]["umap"]
    assert _sha(umap.rng_state.numpy()) == reference[1]["cases"]["syn_basic"]["default"]["hashes"][
        "rng_after_reduce_dimension"]


@pytest.mark.parametrize("case", ["syn_basic", "syn_traj"])
def test_pathway_from_counts_equals_the_reference(reference, case):
    counts, _, cells = _counts(reference, case)
    entry = reference[1]["cases"][case]["default"]
    roots = reference[0][f"{case}__default__root_cells"].astype(np.int64)
    pseudotime, details = tnx.pseudotime.monocle3(counts=counts, root_cells=roots, cell_names=cells,
                                                  return_details=True)
    assert _sha(pseudotime.numpy()) == entry["hashes"]["pseudotime"]
    assert _sha(details["preprocess_cds"].pca.numpy()) == entry["hashes"]["pca"]
    assert _sha(details["reduce_dimension"].embedding.numpy()) == entry["hashes"]["umap"]
    assert _sha(details["cluster_cells"].clusters.numpy().astype(np.int32)) == entry["hashes"]["clusters"]
    assert _sha(details["principal_points"].numpy().ravel(order="F")) == entry["hashes"]["principal_points"]
    # the same pathway in steps
    pcs = steps.preprocess_cds(counts)
    again = tnx.pseudotime.monocle3(pcs.pca, roots, reduce_dimension=True, cell_names=cells)
    assert torch.equal(again, pseudotime)


def test_thread_counts_and_input_formats_give_the_same_bits(reference):
    import scipy.sparse as sp
    counts, _, _ = _counts(reference, "syn_explicit0")
    expected = reference[1]["cases"]["syn_explicit0"]["default"]["hashes"]["pca"]
    threads = torch.get_num_threads()
    try:
        for count in (1, 2, 7):
            torch.set_num_threads(count)
            assert _sha(steps.preprocess_cds(counts).pca.numpy()) == expected
    finally:
        torch.set_num_threads(threads)
    # a CSC matrix, a COO tensor and a CSR tensor hold the same stored entries (stored zeros included)
    assert _sha(steps.preprocess_cds(sp.csc_matrix(counts)).pca.numpy()) == expected
    csr = torch.sparse_csr_tensor(torch.from_numpy(counts.indptr.astype(np.int64)),
                                  torch.from_numpy(counts.indices.astype(np.int64)), torch.from_numpy(counts.data),
                                  size=counts.shape)
    assert _sha(steps.preprocess_cds(csr).pca.numpy()) == expected
    # dense input stores its values other than zero (no stored zeros): the bits of the same counts without them
    plain, _, _ = _counts(reference, "syn_basic")
    expected_plain = reference[1]["cases"]["syn_basic"]["default"]["hashes"]["pca"]
    dense = plain.toarray()
    assert _sha(steps.preprocess_cds(dense).pca.numpy()) == expected_plain
    assert _sha(steps.preprocess_cds(torch.from_numpy(dense.astype(np.int32))).pca.numpy()) == expected_plain
    # the genes of every cell in decreasing order: sorted before the step
    indices, values = plain.indices.copy(), plain.data.copy()
    for row in range(plain.shape[0]):
        lo, hi = plain.indptr[row], plain.indptr[row + 1]
        indices[lo:hi], values[lo:hi] = plain.indices[lo:hi][::-1], plain.data[lo:hi][::-1]
    unsorted = sp.csr_matrix((values, indices, plain.indptr.copy()), shape=plain.shape)
    assert _sha(steps.preprocess_cds(unsorted).pca.numpy()) == expected_plain


def test_children_of_the_tests_import_the_session_tenex(tmp_path, monkeypatch):
    """A child Python process of a test imports the tenex of the test session, also when the working folder holds
    another tenex package: through PYTHONSAFEPATH (Python 3.11 and later) and, as on Python 3.10, which does not read
    it, through the working folder of the child (the folder of the tests)."""
    import os
    import subprocess
    import sys
    import conftest
    import child_hooks
    session = str(Path(tnx.__file__).resolve())
    other = tmp_path / "tenex"
    other.mkdir()
    (other / "__init__.py").write_text("raise ImportError('the tenex of the working folder')\n")
    monkeypatch.chdir(tmp_path)
    code = "import tenex, pathlib; print(pathlib.Path(tenex.__file__).resolve())"
    result = child_hooks.run(code)
    assert result.returncode == 0 and result.stdout.strip() == session, result.stderr[-2000:]
    # the mechanism of Python 3.10: no PYTHONSAFEPATH, the child started in the folder of the tests
    env = dict(os.environ)
    env.pop("PYTHONSAFEPATH", None)
    original = subprocess.Popen.__init__
    try:
        conftest._children_start_in_the_tests_folder()
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    finally:
        subprocess.Popen.__init__ = original
    assert result.returncode == 0 and result.stdout.strip() == session, result.stderr[-2000:]
    # Set cwd explicitly so the session hook on Python 3.10 also leaves this child in the shadow checkout.
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert result.returncode != 0 and "the tenex of the working folder" in result.stderr


def _synthetic_counts(cells=3000, genes=400, seed=7):
    """Counts above the thresholds at which the host path splits its products over threads (Gram-Schmidt blocks of
    at least 2**17 elements, sparse products of more than 4096 entries per thread)."""
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    rate = rng.gamma(0.6, 1.0, size=genes) * rng.gamma(4.0, 0.25, size=(cells, 1))
    dense = rng.poisson(rate).astype(np.float64)
    dense[:, rng.choice(genes, size=10, replace=False)] = 0.0
    return sp.csr_matrix(dense)


@pytest.mark.parametrize("method", ["PCA", "LSI"])
@pytest.mark.parametrize("cells,genes", [(3000, 400), (9000, 200)])
def test_thread_counts_above_the_split_thresholds_give_the_same_bits(method, cells, genes):
    """3,000 x 400: the column split of the Gram-Schmidt products and the split of the sparse products; 9,000 cells:
    also the row split of its DGEMV "N" half (ranges of 4,096 rows)."""
    counts = _synthetic_counts(cells, genes)
    threads = torch.get_num_threads()
    results = []
    try:
        for count in (1, 2, 5, 16):
            torch.set_num_threads(count)
            result = steps.preprocess_cds(counts, method=method, return_details=True)
            results.append(result)
    finally:
        torch.set_num_threads(threads)
    first = results[0]
    assert first.details["restarts"] > 1
    for other in results[1:]:
        for name in ("svd_v", "svd_sdev", "genes_kept", "rng_state"):
            assert torch.equal(getattr(other, name), getattr(first, name)), name
        assert torch.equal(other.lsi if method == "LSI" else other.pca, first.lsi if method == "LSI" else first.pca)


def test_duplicates_of_coo_input_are_summed_and_of_csr_or_csc_input_refused(reference):
    import scipy.sparse as sp
    counts, _, _ = _counts(reference, "syn_basic")
    coo = counts.tocoo()
    # every stored entry split in two halves at the same position
    halves = sp.coo_matrix((np.concatenate([coo.data / 2, coo.data / 2]),
                            (np.concatenate([coo.row, coo.row]), np.concatenate([coo.col, coo.col]))),
                           shape=counts.shape)
    expected = steps.preprocess_cds(counts).pca
    assert torch.equal(steps.preprocess_cds(halves).pca, expected)
    torch_coo = torch.sparse_coo_tensor(np.vstack([halves.row, halves.col]), halves.data, size=halves.shape)
    assert torch.equal(steps.preprocess_cds(torch_coo).pca, expected)
    twice = sp.csc_matrix((np.array([1.0, 2.0, 3.0]), np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))
    with pytest.raises(ValueError, match="strictly increasing"):
        steps.estimate_size_factors(twice.T)
    with pytest.raises(ValueError, match="strictly increasing"):
        steps.estimate_size_factors(sp.csc_matrix((np.array([1.0, 2.0, 3.0]), np.array([0, 0, 1]),
                                                   np.array([0, 2, 3])), shape=(2, 2)))


@pytest.mark.parametrize("dtype, first, second", [(np.uint8, 200, 200), (np.float32, 2**24, 1)])
def test_coo_duplicates_are_added_in_float64(dtype, first, second):
    import scipy.sparse as sp

    indices = np.array([[0, 0, 1], [0, 0, 1]])
    values = np.array([first, second, 1], dtype=dtype)
    dense = np.diag([first + second, 1]).astype(np.float64)
    expected = steps.estimate_size_factors(dense)
    for counts in (sp.coo_matrix((values, tuple(indices)), shape=dense.shape),
                   torch.sparse_coo_tensor(indices, values, size=dense.shape)):
        result = steps.estimate_size_factors(counts)
        assert result.details["cell_totals"].tolist() == [first + second, 1]
        assert torch.equal(result.size_factors, expected.size_factors)


def test_large_coo_integers_are_checked_before_conversion():
    import scipy.sparse as sp

    def factors(count):
        data = np.array([count, 1], dtype=np.uint64)
        return steps.estimate_size_factors(sp.coo_matrix((data, ([0, 1], [0, 1])), shape=(2, 2)))

    assert factors(2**63).details["cell_totals"].tolist() == [2**63, 1]
    with pytest.raises(ValueError, match="no exact float64"):
        factors(2**63 + 1)
    too_tall = sp.coo_matrix((2**31, 2))
    with pytest.raises(ValueError, match="at most"):
        steps.estimate_size_factors(too_tall)


def test_host_memory_plan_refuses_before_work(reference):
    counts, _, _ = _counts(reference, "syn_basic")
    sf = steps.estimate_size_factors(counts)
    for method in ("PCA", "LSI"):
        with _hooks.override(native_plan_bytes="100000"):
            with pytest.raises(MemoryError, match="on the CPU needs .* bytes of host memory, and 100,000 bytes are available"):
                steps.preprocess_cds(counts, size_factors=sf, method=method)
    assert torch.equal(steps.preprocess_cds(counts, size_factors=sf).pca, steps.preprocess_cds(counts).pca)


@pytest.mark.parametrize("case,run", DENSE_RUNS)
def test_dense_normalization_path_equals_the_reference(reference, case, run):
    """The variant of the truncated SVD for a dense matrix: every output bit for bit, with the restarts and products."""
    counts, genes, _ = _counts(reference, case)
    entry = reference[1]["cases"][case][run]
    result = steps.preprocess_cds(counts, return_details=True, **_run_options(reference, case, run, genes))
    assert result.details["dense"] and not result.details["full_svd"]
    outputs = _outputs(result)
    compared = [name for name in outputs if name in entry["hashes"]]
    assert {"pca", "svd_v", "svd_sdev", "prop_var_expl", "singular_values", "left_vectors", "start_vector",
            "normalized_dense", "rng_after_preprocess"} <= set(compared)
    for name in compared:
        assert _sha(outputs[name]) == entry["hashes"][name], f"{case}/{run}: {name}"
    assert result.details["restarts"] == entry["restarts"]
    assert result.details["products"] == entry["products"]


@pytest.mark.parametrize("case,tag", EXTRA_RUNS)
def test_extra_runs_equal_the_reference(reference, case, tag):
    """LSI (sparse and dense normalization, the tiny branch, use_genes), further dense PCA runs and working dimensions
    above 128."""
    counts, _, _ = _counts(reference, case)
    result = steps.preprocess_cds(counts, **reference[1]["extra_runs"][case][tag]["options"])
    _check_extra(reference, case, tag, result)
    if tag.startswith("lsi"):
        assert result.num_cols == counts.shape[0] and result.scale_factor == 100000.0
        assert result.details["frequencies"] and result.details["log_scale_tf"]
        assert torch.equal(result.svd_sdev, result.details["singular_values"] / np.sqrt(counts.shape[0] - 1))


def test_lsi_errors_where_monocle_stops_or_returns_nan(reference):
    basic, _, _ = _counts(reference, "syn_basic")
    extra = reference[1]["extra_runs"]["syn_basic"]
    # one component: diag(d) of a single value d is an identity matrix of size floor(d)
    assert extra["lsi_dim1"]["error"] == "dim_mismatch"
    with pytest.raises(ValueError, match="dimension error in the matrix product"):
        steps.preprocess_cds(basic, method="LSI", num_dim=1)
    # negative normalized values (pseudo count 0.5): R returns NaN results with a warning
    assert extra["lsi_pc05"]["nan_results"]
    with pytest.raises(ValueError, match="no positive normalized value"):
        steps.preprocess_cds(basic, method="LSI", pseudo_count=0.5)
    # a cell whose kept values sum to 0: its term frequencies are 0/0 in R
    cells = basic.toarray()
    cells[0, :] = 0.0
    cells[0, 0] = 5.0
    with pytest.raises(ValueError, match=r"sum to 0 \(or to NaN; zero-based cell 0\)"):
        steps.preprocess_cds(cells, method="LSI", use_genes=list(range(1, 300)))
    # scaling does not apply to LSI
    assert torch.equal(steps.preprocess_cds(basic, method="LSI", scaling=False).lsi,
                       steps.preprocess_cds(basic, method="LSI").lsi)


@pytest.mark.parametrize("case", ["syn_basic", "syn_traj"])
def test_lsi_pathway_from_counts_equals_the_reference(reference, case):
    counts, _, cells = _counts(reference, case)
    entry = reference[1]["lsi_pathways"][case]
    roots = np.asarray(entry["root_cells"], dtype=np.int64)
    pseudotime, details = tnx.pseudotime.monocle3(counts=counts, root_cells=roots, cell_names=cells,
                                                  preprocess_options={"method": "LSI"}, return_details=True)
    assert _sha(pseudotime.numpy()) == entry["hashes"]["pseudotime"]
    assert _sha(details["reduce_dimension"].embedding.numpy()) == entry["hashes"]["umap"]
    assert _sha(details["cluster_cells"].clusters.numpy().astype(np.int32)) == entry["hashes"]["clusters"]
    _check_extra(reference, case, "lsi", details["preprocess_cds"])


def test_edge_cases(reference):
    import scipy.sparse as sp
    # a cell without counts: Monocle keeps no size factors and preprocess_cds stops
    zero, _, _ = _counts(reference, "syn_zerocell")
    with pytest.raises(ValueError, match=r"no counts \(zero-based cells 6\)"):
        steps.preprocess_cds(zero)
    with pytest.raises(ValueError, match="no counts"):
        tnx.pseudotime.monocle3(counts=zero, root_cells=0)
    # a gene of zero variance with scaling: NaN results in Monocle (sparse path), an error naming the gene here
    const, _, _ = _counts(reference, "syn_constgene")
    with pytest.raises(ValueError, match=r"zero standard deviation; zero-based genes 2\)"):
        steps.preprocess_cds(const, norm_method="none")
    assert steps.preprocess_cds(const, norm_method="none", scaling=False).pca.shape == (100, 50)
    # the dense path with genes without counts and scaling: Monocle stops (its start vector maps to zero)
    basic, genes, cells = _counts(reference, "syn_basic")
    for options in ({"pseudo_count": 2}, {"norm_method": "size_only", "pseudo_count": 1}):
        with pytest.raises(ValueError, match=r"zero-based genes 9, 49, 119, 199, 298"):
            steps.preprocess_cds(basic, **options)
    # size factors
    with pytest.raises(ValueError, match="NaN"):
        steps.preprocess_cds(basic, size_factors=np.full(len(cells), np.nan))
    with pytest.raises(ValueError, match="one value for each"):
        steps.preprocess_cds(basic, size_factors=np.ones(3))
    given = steps.estimate_size_factors(basic)
    assert torch.equal(steps.preprocess_cds(basic, size_factors=given).pca, steps.preprocess_cds(basic).pca)
    # fewer than two kept genes
    with pytest.raises(ValueError, match="at least 2 cells and 2 kept genes"):
        steps.preprocess_cds(basic, use_genes=[0])
    with pytest.raises(ValueError, match="at least 2 cells and 2 kept genes"):
        steps.preprocess_cds(basic, use_genes=[9, 49])   # genes without counts
    # use_genes: names, indices, duplicates
    by_name = steps.preprocess_cds(basic, use_genes=[genes[3], genes[1], genes[3], genes[7], genes[2], genes[5],
                                                     genes[8]], gene_names=genes)
    by_index = steps.preprocess_cds(basic, use_genes=[3, 1, 3, 7, 2, 5, 8])
    assert torch.equal(by_name.pca, by_index.pca)
    assert by_index.genes_kept.tolist() == [3, 1, 3, 7, 2, 5, 8]
    with pytest.raises(ValueError, match="gene_names"):
        steps.preprocess_cds(basic, use_genes=[genes[3]])
    with pytest.raises(ValueError, match="not in gene_names"):
        steps.preprocess_cds(basic, use_genes=["nope"], gene_names=genes)
    with pytest.raises(ValueError, match="zero-based gene indices"):
        steps.preprocess_cds(basic, use_genes=[300])
    with pytest.raises(TypeError, match="not both"):
        steps.preprocess_cds(basic, use_genes=[genes[0], 1], gene_names=genes)
    # arguments
    with pytest.raises(ValueError, match="method"):
        steps.preprocess_cds(basic, method="ICA")
    with pytest.raises(ValueError, match="norm_method"):
        steps.preprocess_cds(basic, norm_method="logs")
    with pytest.raises(TypeError, match="num_dim"):
        steps.preprocess_cds(basic, num_dim=2.0)
    with pytest.raises(ValueError, match="num_dim"):
        steps.preprocess_cds(basic, num_dim=0)
    with pytest.raises(ValueError, match="pseudo_count"):
        steps.preprocess_cds(basic, pseudo_count=float("inf"))
    with pytest.raises(ValueError, match="method"):
        steps.estimate_size_factors(basic, method="median")
    # counts
    with pytest.raises(ValueError, match="finite"):
        steps.estimate_size_factors(np.array([[1.0, np.nan], [2.0, 3.0]]))
    duplicate = sp.csr_matrix((np.array([1.0, 2.0, 3.0]), np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))
    with pytest.raises(ValueError, match="strictly increasing"):
        steps.estimate_size_factors(duplicate)
    with pytest.raises(TypeError):
        steps.estimate_size_factors("counts")
    # negative counts follow the rules of Monocle: NaN size factors become 1
    signed = np.array([[-3.0, 1.0, 0.0], [2.0, -5.0, 1.0], [1.0, 1.0, 1.0]])
    assert steps.estimate_size_factors(signed).size_factors.tolist() == [1.0, 1.0, 1.0]
    # monocle3 arguments
    with pytest.raises(ValueError, match="mutually exclusive"):
        tnx.pseudotime.monocle3(np.zeros((400, 2)), [0], counts=basic)
    with pytest.raises(TypeError, match="embedding .* or counts"):
        tnx.pseudotime.monocle3(root_cells=[0])
    with pytest.raises(TypeError, match="root_cells"):
        tnx.pseudotime.monocle3(counts=basic)
    with pytest.raises(ValueError, match="reduce_dimension=False"):
        tnx.pseudotime.monocle3(counts=basic, root_cells=[0], reduce_dimension=False)
    with pytest.raises(ValueError, match="preprocess_options"):
        tnx.pseudotime.monocle3(np.zeros((400, 2)), [0], preprocess_options={"num_dim": 10})
    with pytest.raises(ValueError, match="must not set 'device'"):
        tnx.pseudotime.monocle3(counts=basic, root_cells=[0], preprocess_options={"device": "cpu"})


def test_pathway_options_reach_preprocess(reference):
    counts, _, cells = _counts(reference, "syn_basic")
    roots = reference[0]["syn_basic__default__root_cells"].astype(np.int64)
    _, details = tnx.pseudotime.monocle3(counts=counts, root_cells=roots, cell_names=cells, return_details=True,
                                         preprocess_options={"num_dim": 10})
    assert details["preprocess_cds"].pca.shape == (400, 10)
    assert _sha(details["preprocess_cds"].pca.numpy()) == reference[1]["cases"]["syn_basic"]["dim10"]["hashes"]["pca"]


# ---------------------------------------------------------------- the larger reference sets


def _reference_folder(request):
    folder = request.config.getoption("--monocle3-preprocess-reference")
    if folder is None or not Path(folder, "pbmc1k").is_dir():
        pytest.skip("needs --monocle3-preprocess-reference (the folder of the R reference runs)")
    return Path(folder)


def _reference_counts(folder, case):
    import scipy.sparse as sp
    d = folder / case / "input"
    genes = [g for g in (d / "genes.txt").read_text().split("\n") if g]
    cells = [c for c in (d / "cells.txt").read_text().split("\n") if c]
    m = sp.csc_matrix((np.load(d / "counts_data.npy"), np.load(d / "counts_indices.npy"),
                       np.load(d / "counts_indptr.npy")), shape=(len(genes), len(cells)))
    return m.T.tocsr(), genes, cells


@pytest.mark.slow
@pytest.mark.parametrize("case", ["pbmc1k", "liveseq", "syn_large"])
def test_large_sets_equal_the_reference(request, case):
    folder = _reference_folder(request)
    counts, _, cells = _reference_counts(folder, case)
    run = folder / case / "default"
    roots = np.load(run / "root_cells.npy").astype(np.int64)
    pseudotime, details = tnx.pseudotime.monocle3(counts=counts, root_cells=roots, cell_names=cells,
                                                  return_details=True)
    outputs = _outputs(details["preprocess_cds"])
    for name in ("pca", "svd_v", "svd_center", "svd_scale", "singular_values", "left_vectors", "start_vector",
                 "rng_after_preprocess", "normalized_data", "genes_kept"):
        np.testing.assert_array_equal(outputs[name], np.load(run / f"{name}.npy"), err_msg=name)
    np.testing.assert_array_equal(pseudotime.numpy(), np.load(run / "pseudotime.npy"))


# (run of the folder ref_extra -> keyword arguments of preprocess_cds)
LARGE_EXTRA_RUNS = [("pbmc1k", "lsi", {"method": "LSI"}), ("liveseq", "lsi", {"method": "LSI"}),
                    ("syn_large", "lsi", {"method": "LSI"}), ("pbmc1k", "lsi_dim150", {"method": "LSI", "num_dim": 150}),
                    ("pbmc1k", "dim150", {"num_dim": 150}), ("pbmc1k", "dense_pc2", {"pseudo_count": 2})]


def _extra_folder(request):
    folder = _reference_folder(request).parent / "ref_extra"
    if not folder.is_dir():
        pytest.skip("needs the folder ref_extra next to the reference folder")
    return folder


def _r_matrix(path, name):
    values = np.fromfile(path / f"{name}.bin")
    dims = [int(x) for x in (path / f"{name}_dim.txt").read_text().split()]
    return np.ascontiguousarray(values.reshape(dims[::-1]).T) if len(dims) == 2 else values


@pytest.mark.slow
@pytest.mark.parametrize("case,tag,options", LARGE_EXTRA_RUNS)
def test_large_sets_extra_runs_equal_the_reference(request, case, tag, options):
    folder = _reference_folder(request)
    run = _extra_folder(request) / case / tag
    counts, genes, _ = _reference_counts(folder, case)
    result = steps.preprocess_cds(counts, **options)
    lsi = options.get("method") == "LSI"
    np.testing.assert_array_equal((result.lsi if lsi else result.pca).numpy(), _r_matrix(run, "embedding"))
    np.testing.assert_array_equal(result.svd_v.numpy(), _r_matrix(run, "svd_v"))
    names = ("svd_sdev", "col_sums", "row_sums") if lsi else ("svd_sdev", "prop_var_expl", "svd_center", "svd_scale")
    for name in names:
        np.testing.assert_array_equal(getattr(result, name).numpy(), _r_matrix(run, name), err_msg=name)
    kept = [g for g in (run / "kept_genes.txt").read_text().split("\n") if g]
    assert [genes[i] for i in result.genes_kept.tolist()] == kept
    np.testing.assert_array_equal(result.rng_state.numpy(), np.fromfile(run / "rng_after.bin", dtype=np.int32))


@pytest.mark.slow
@pytest.mark.parametrize("case", ["pbmc1k", "liveseq"])
def test_large_sets_lsi_pathway_equals_the_reference(request, case):
    folder = _reference_folder(request)
    run = _extra_folder(request) / case / "pathway_lsi"
    counts, _, cells = _reference_counts(folder, case)
    roots = np.fromfile(run / "root_cells.bin", dtype=np.int32).astype(np.int64)
    pseudotime = tnx.pseudotime.monocle3(counts=counts, root_cells=roots, cell_names=cells,
                                         preprocess_options={"method": "LSI"})
    np.testing.assert_array_equal(pseudotime.numpy(), np.fromfile(run / "pseudotime.bin"))


# ---------------------------------------------------------------- CUDA


def _spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a), np.asarray(b)
    finite = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[finite], b[finite]).correlation


@pytest.mark.cuda
@pytest.mark.parametrize("case", ["syn_basic", "syn_traj", "syn_explicit0", "syn_nonint", "syn_wide", "syn_narrow7",
                                  "syn_constgene"])
def test_cuda_path_equals_the_reference(reference, case):
    counts, _, _ = _counts(reference, case)
    entry = reference[1]["cases"][case]["default"]
    sf = steps.estimate_size_factors(counts, device="cuda")
    assert sf.size_factors.is_cuda
    assert _sha(sf.size_factors.cpu().numpy()) == entry["hashes"]["size_factors"]
    gpu = steps.preprocess_cds(counts, device="cuda", return_details=True)
    assert gpu.pca.is_cuda and gpu.details["on_device"]
    outputs = _outputs(gpu)
    compared = [name for name in outputs if name in entry["hashes"]]
    assert {"pca", "svd_v", "svd_sdev", "prop_var_expl", "rng_after_preprocess"} <= set(compared)
    for name in compared:
        assert _sha(outputs[name]) == entry["hashes"][name], f"{case}: {name}"
    assert gpu.details["restarts"] == entry["restarts"] and gpu.details["products"] == entry["products"]
    # the sparse products of the SVD on the GPU and on the host (the plan chooses by their estimated times)
    for side in ("device", "host"):
        with _hooks.override(preprocess_svd_products=side):
            placed = steps.preprocess_cds(counts, device="cuda", return_details=True)
        assert placed.details["on_device"]
        assert torch.equal(placed.pca, gpu.pca) and torch.equal(placed.svd_v, gpu.svd_v), side
    # determinism, and the host form of the CUDA path (when the device cannot hold the step) gives the same bits
    again = steps.preprocess_cds(counts, device="cuda")
    assert torch.equal(again.pca, gpu.pca)
    with _hooks.override(preprocess_cuda_form="host"):
        host = steps.preprocess_cds(counts, device="cuda", return_details=True)
    assert not host.details["on_device"]
    assert torch.equal(host.pca, gpu.pca) and torch.equal(host.svd_v, gpu.svd_v)


@pytest.mark.cuda
@pytest.mark.parametrize("case,tag", [(case, tag) for case, tag in EXTRA_RUNS
                                      if case not in ("syn_tiny5",) and "dense" not in tag and tag != "lsi_pc2"
                                      and tag != "lsi_size_only_pc1"])
def test_cuda_extra_runs_equal_the_reference(reference, case, tag):
    counts, _, _ = _counts(reference, case)
    result = steps.preprocess_cds(counts, device="cuda", return_details=True,
                                  **reference[1]["extra_runs"][case][tag]["options"])
    assert result.details["on_device"]
    _check_extra(reference, case, tag, result)


@pytest.mark.cuda
@pytest.mark.parametrize("case", ["syn_basic", "syn_traj"])
def test_cuda_pathway_from_counts(reference, case):
    counts, _, cells = _counts(reference, case)
    roots = reference[0][f"{case}__default__root_cells"].astype(np.int64)
    exact, exact_details = tnx.pseudotime.monocle3(counts=counts, root_cells=roots, cell_names=cells,
                                                   return_details=True)
    gpu, details = tnx.pseudotime.monocle3(counts=counts, root_cells=roots, cell_names=cells, device="cuda",
                                           return_details=True)
    assert gpu.is_cuda and details["preprocess_cds"].pca.is_cuda and details["preprocess_cds"].details["on_device"]
    assert torch.equal(details["preprocess_cds"].pca.cpu(), exact_details["preprocess_cds"].pca)
    assert _spearman(gpu.cpu().numpy(), exact.numpy()) > 0.9999


@pytest.mark.cuda
@pytest.mark.parametrize("side", ["device", "host"])
@pytest.mark.parametrize("method", ["PCA", "LSI"])
def test_cuda_memory_plans_give_the_same_bits(method, side):
    """The device bounded from the whole step down to the least unit (the hook native_device_bytes): the stages run in
    batches and the arrays of the SVD that do not fit stay on the host, with the bits of the CPU; below the least unit
    the call is refused before any work. 3,001 cells: the last rows of the bases after the last multiple of 4 (the
    tails of the DGEMV kernels) in the windows of the restart products."""
    from tenex.pseudotime._ext import ext
    counts = _synthetic_counts(3001)
    cpu = steps.preprocess_cds(counts, method=method)
    expected = cpu.lsi if method == "LSI" else cpu.pca
    native = ext("cuda")
    plans = []
    for size in (None, 60_000_000, 12_000_000, 4_000_000, 2_200_000):
        hooks = {"preprocess_svd_products": side}
        if size is not None:
            hooks["native_device_bytes"] = str(size)
        with _hooks.override(**hooks):
            gpu = steps.preprocess_cds(counts, method=method, device="cuda", return_details=True)
            plan = native.last_preprocess_plan()
        assert gpu.details["on_device"] and plan["on_device"]
        assert torch.equal((gpu.lsi if method == "LSI" else gpu.pca).cpu(), expected), size
        assert torch.equal(gpu.svd_v.cpu(), cpu.svd_v) and torch.equal(gpu.rng_state, cpu.rng_state)
        plans.append(plan)
    assert plans[0]["batches"] == 1
    assert plans[-1]["batches"] > 1 and plans[-1]["streamed"]
    # (the whole device: the products on the side asked for; at the least room every array of the SVD on the host)
    assert plans[0]["svd_on_device"][:2] == ((side == "device",) * 2)
    assert plans[-1]["svd_on_device"] == (False, False, False, False)
    with _hooks.override(native_device_bytes="1000000"):
        with pytest.raises(ValueError, match=r"preprocess_cds \(the least unit of .*\) needs .* bytes of device memory"):
            steps.preprocess_cds(counts, method=method, device="cuda")
        # (refused when the call starts: no stage ran)
        assert native.last_preprocess_plan()["batches"] == 0


@pytest.mark.cuda
@pytest.mark.parametrize("hook", ["native_plan_bytes", "native_device_bytes"])
def test_cuda_call_is_refused_before_any_work_or_runs_to_its_end(hook):
    """Bounded host and device memory (native_plan_bytes bounds both plans, native_device_bytes the device): every call
    either is refused before any stage ran (no batch) or returns the bits of the CPU."""
    from tenex.pseudotime._ext import ext
    counts = _synthetic_counts(3001)
    sf = steps.estimate_size_factors(counts)
    expected = steps.preprocess_cds(counts, size_factors=sf).pca
    native = ext("cuda")
    outcomes = set()
    for size in (1_000_000, 4_000_000, 12_000_000, 25_000_000, 40_000_000, 80_000_000, 300_000_000):
        with _hooks.override(**{hook: str(size)}):
            try:
                gpu = steps.preprocess_cds(counts, size_factors=sf, device="cuda")
            except (MemoryError, ValueError) as error:
                assert "memory" in str(error)
                assert native.last_preprocess_plan()["batches"] == 0, size
                outcomes.add(type(error).__name__)
                continue
        assert gpu.details["on_device"] and torch.equal(gpu.pca.cpu(), expected), size
        outcomes.add("ran")
    assert "ran" in outcomes and len(outcomes) > 1


_FRACTION_SCRIPT = r"""
import json, sys
import numpy as np, scipy.sparse as sp, torch
sys.path.insert(0, sys.argv[1])
from test_monocle3_preprocess import _synthetic_counts
from tenex.pseudotime import steps
from tenex.pseudotime._ext import ext
from tenex.pseudotime._monocle3_preprocess import counts_of
counts = _synthetic_counts(20000, 300)
data = counts_of(counts)
sf = steps.estimate_size_factors(counts).size_factors
expected = steps.preprocess_cds(counts, size_factors=sf).pca
native = ext("cuda")
torch.zeros(1, device="cuda")
steps.preprocess_cds(_synthetic_counts(3001, 400), device="cuda")
torch.cuda.empty_cache()
total = torch.cuda.get_device_properties(0).total_memory
out = []
for size in [int(x) for x in sys.argv[2].split(",")]:
    torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + size) / total)
    try:
        result = native.monocle3_preprocess_native(data.row_ptr, data.col, data.value, data.n_genes, sf, 0, 50, 0,
                                                   False, 0.0, True, torch.empty(0, dtype=torch.int64), False,
                                                   False, 0)
        out.append([size, "ran", bool(torch.equal(result["pca"], expected)), native.last_preprocess_plan()["batches"]])
    except torch.OutOfMemoryError as error:
        out.append([size, "out of memory", str(error)[:200], 0])
    except ValueError as error:
        out.append([size, "refused", str(error)[:200], native.last_preprocess_plan()["batches"]])
    torch.cuda.empty_cache()
print(json.dumps(out))
"""


@pytest.mark.cuda
def test_cuda_plans_hold_under_a_real_memory_fraction():
    """A real per-process memory fraction (no hook): the plans of the device count the blocks of the allocator as
    they are made (the sorts included), so every call runs with the bits of the CPU or is refused before any work,
    never out of memory in the middle."""
    import json
    tests = str(Path(__file__).resolve().parent)
    result = child_hooks.run(_FRACTION_SCRIPT, tests, "20000000,40000000,80000000,150000000,400000000",
                             timeout=1200)
    assert result.returncode == 0, result.stderr[-3000:]
    outcomes = json.loads(result.stdout.strip().splitlines()[-1])
    for size, kind, detail, batches in outcomes:
        assert kind != "out of memory", (size, detail)
        if kind == "ran":
            assert detail is True, size
        else:
            assert batches == 0, (size, detail)
    assert any(kind == "ran" and batches > 1 for _, kind, _, batches in outcomes)


_HOST_PEAK_SCRIPT = r"""
import ctypes, json, re, sys
import torch
sys.path.insert(0, sys.argv[1])
from test_monocle3_preprocess import _synthetic_counts
from tenex import _hooks
from tenex.pseudotime import steps
from tenex.pseudotime._ext import ext
from tenex.pseudotime._monocle3_preprocess import counts_of
def status(name):
    return int(re.search(name + r":\s+(\d+) kB", open("/proc/self/status").read()).group(1)) * 1024
counts = _synthetic_counts(int(sys.argv[2]), int(sys.argv[3]))
data = counts_of(counts)
sf = steps.estimate_size_factors(counts).size_factors
native = ext("cuda")
torch.zeros(1, device="cuda")
with _hooks.override(native_device_bytes="2200000"):
    steps.preprocess_cds(_synthetic_counts(3001, 400), device="cuda")
out = []
trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
for room in sys.argv[4].split(","):
    if trim is not None:
        trim(0)
    base = status("VmRSS")
    open("/proc/self/clear_refs", "w").write("5")
    with _hooks.override(native_device_bytes=room):
        native.monocle3_preprocess_native(data.row_ptr, data.col, data.value, data.n_genes, sf, 0, 50, 0, False, 0.0,
                                          True, torch.empty(0, dtype=torch.int64), False, False, 0)
    plan = native.last_preprocess_plan()
    out.append([int(room), status("VmHWM") - base, plan["host_bytes"], plan["batches"]])
print(json.dumps(out))
"""


@pytest.mark.cuda
def test_cuda_host_memory_stays_within_its_plan():
    """The growth of the peak resident memory (VmHWM) of a call that keeps the kept matrix on the host (a small device
    room) is at most the host plan that the call checked when it started."""
    import json
    if not Path("/proc/self/clear_refs").exists():
        pytest.skip("needs /proc/self/clear_refs (Linux)")
    tests = str(Path(__file__).resolve().parent)
    result = child_hooks.run(_HOST_PEAK_SCRIPT, tests, 20000, 3000, "300000000,500000000", timeout=1200)
    assert result.returncode == 0, result.stderr[-3000:]
    for room, peak, plan, batches in json.loads(result.stdout.strip().splitlines()[-1]):
        assert batches > 1, room
        assert peak <= plan, (room, peak, plan)


@pytest.mark.cuda
def test_cuda_tiny_branch_is_planned_before_any_work():
    """use_genes of 5 genes: the tiny branch runs on the host from the kept genes of pass 1; the host plan of the
    call counts it, so the call is refused before any work or runs to its end with the bits of the CPU."""
    from tenex.pseudotime._ext import ext
    counts = _synthetic_counts(9000, 200)
    genes = [int(g) for g in np.flatnonzero(np.asarray(counts.sum(axis=0)).ravel() > 0)[:5]]
    sf = steps.estimate_size_factors(counts)
    expected = steps.preprocess_cds(counts, size_factors=sf, use_genes=genes)
    assert expected.details["full_svd"]
    native = ext("cuda")
    outcomes = set()
    for size in (1_000, 1_000_000, 10_000_000, 30_000_000, 300_000_000):
        with _hooks.override(native_plan_bytes=str(size)):
            try:
                gpu = steps.preprocess_cds(counts, size_factors=sf, use_genes=genes, device="cuda")
            except (MemoryError, ValueError) as error:
                assert "memory" in str(error)
                assert native.last_preprocess_plan()["batches"] == 0, size
                outcomes.add("refused")
                continue
        assert torch.equal(gpu.pca.cpu(), expected.pca), size
        outcomes.add("ran")
    assert outcomes == {"ran", "refused"}
    # Only the size factors and pass 1 run on the device when the tiny branch is certain (5 rows): a device that holds
    # one cell of them runs the call in batches (the units of the kept matrix, the statistics and the SVD, which never
    # run on the device here, are not required).
    for size in (8_000_000, 15_000_000):
        with _hooks.override(native_device_bytes=str(size)):
            gpu = steps.preprocess_cds(counts, use_genes=genes, device="cuda")
            assert native.last_preprocess_plan()["batches"] > 1, size
        assert torch.equal(gpu.pca.cpu(), steps.preprocess_cds(counts, use_genes=genes).pca), size


@pytest.mark.cuda
@pytest.mark.parametrize("method", ["PCA", "LSI"])
def test_cuda_sorts_of_a_batch_stay_within_the_key_limit(method):
    """The stable sorts of a batch take at most 2**31 - 1 keys (at::sort refuses more): with the limit lowered (the
    hook preprocess_sort_keys) the normalization and the kept matrix run in batches on a device that holds them whole,
    with the bits of the CPU (use_genes with every gene twice: more kept entries than stored entries)."""
    from tenex.pseudotime._ext import ext
    counts = _synthetic_counts(3001)
    use = list(range(counts.shape[1])) * 2
    native = ext("cuda")
    for genes in (None, use):
        cpu = steps.preprocess_cds(counts, method=method, use_genes=genes)
        with _hooks.override(preprocess_sort_keys="20000"):
            gpu = steps.preprocess_cds(counts, method=method, use_genes=genes, device="cuda")
            assert native.last_preprocess_plan()["batches"] > 1
        assert gpu.details["on_device"]
        assert torch.equal((gpu.lsi if method == "LSI" else gpu.pca).cpu(), cpu.lsi if method == "LSI" else cpu.pca)


_STAGE_CACHE_SCRIPT = r"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from test_monocle3_preprocess import _synthetic_counts
from tenex.pseudotime import steps
from tenex.pseudotime._ext import ext
from tenex.pseudotime._monocle3_preprocess import counts_of
counts = _synthetic_counts(20000, 3000)
data = counts_of(counts)
use = torch.tensor(list(range(3000)) * 2, dtype=torch.int64)
expected = steps.preprocess_cds(counts, use_genes=use.tolist()).pca
native = ext("cuda")
torch.zeros(1, device="cuda")
steps.preprocess_cds(_synthetic_counts(3001, 400), device="cuda")
torch.cuda.synchronize()
total = torch.cuda.get_device_properties(0).total_memory
out = []
for size in [int(x) for x in sys.argv[2].split(",")]:
    torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + size) / total)
    try:
        result = native.monocle3_preprocess_native(data.row_ptr, data.col, data.value, data.n_genes,
                                                   torch.empty(0, dtype=torch.float64), 0, 50, 0, False, 0.0, True,
                                                   use, True, True, 0)
        out.append([size, "ran", bool(torch.equal(result["pca"], expected)), native.last_preprocess_plan()["batches"]])
    except torch.OutOfMemoryError as error:
        out.append([size, "out of memory", str(error)[:200], 0])
    except ValueError as error:
        out.append([size, "refused", str(error)[:200], native.last_preprocess_plan()["batches"]])
print(json.dumps(out))
"""


@pytest.mark.cuda
def test_cuda_stages_take_no_block_of_a_cached_segment_that_the_plan_cannot_place():
    """A real memory fraction a little above the need of the call (20,000 x 3,000, use_genes with every gene twice,
    the size factors made in the call, return_details): the cache that the earlier stages leave holds segments without
    a tensor, which the plans count as room; a stage releases them before it allocates when its blocks do not fit the
    free memory without them, so no allocation fails in the middle of the call."""
    import json
    tests = str(Path(__file__).resolve().parent)
    result = child_hooks.run(_STAGE_CACHE_SCRIPT, tests, "30000000,30500000,35000000", timeout=1800)
    assert result.returncode == 0, result.stderr[-3000:]
    outcomes = json.loads(result.stdout.strip().splitlines()[-1])
    for size, kind, detail, batches in outcomes:
        assert kind != "out of memory", (size, detail)
        if kind == "ran":
            assert detail is True, size
        else:
            assert batches == 0, (size, detail)
    assert any(kind == "ran" and batches > 1 for _, kind, _, batches in outcomes)


_ORDER_SCRIPT = r"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from test_monocle3_preprocess import _synthetic_counts
from tenex import _hooks
from tenex.pseudotime import steps
counts = _synthetic_counts(3001, 400)
nan = np.ones(3001)
nan[5] = np.nan
torch.zeros(1, device="cuda")
steps.preprocess_cds(_synthetic_counts(3001, 400), device="cuda")
torch.cuda.synchronize()
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 200000) / total)
out = {}
for device in ("cpu", "cuda"):
    for case in ("host", "nan"):
        try:
            if case == "host":
                with _hooks.override(native_plan_bytes="1"):
                    steps.preprocess_cds(counts, device=device)
            else:
                steps.preprocess_cds(counts, size_factors=nan, device=device)
            out[device + "/" + case] = ["ran", ""]
        except BaseException as error:
            out[device + "/" + case] = [type(error).__mro__[1].__name__ if type(error).__name__ in
                                        ("HostMemoryError", "MemoryRefusalError") else type(error).__name__,
                                        str(error)[:300]]
print(json.dumps(out))
"""


@pytest.mark.cuda
def test_cpu_and_cuda_refuse_in_the_same_order_under_a_real_memory_fraction():
    """A device that holds nothing of the call (a real memory fraction 200,000 bytes above the reserved memory): the
    checks of the arguments and of the host memory come first on both devices, so the CPU and the CUDA call raise the
    same type of exception."""
    import json
    tests = str(Path(__file__).resolve().parent)
    result = child_hooks.run(_ORDER_SCRIPT, tests, timeout=1200)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["cpu/host"][0] == out["cuda/host"][0] == "MemoryError", out
    assert "bytes of host memory" in out["cpu/host"][1] and "bytes of host memory" in out["cuda/host"][1]
    assert out["cpu/nan"][0] == out["cuda/nan"][0] == "ValueError", out
    assert "size factor of NaN" in out["cpu/nan"][1] and "size factor of NaN" in out["cuda/nan"][1]


@pytest.mark.cuda
@pytest.mark.two_gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_second_gpu_gives_the_bits_of_the_cpu():
    """The step on the second visible GPU (cuda:1), with the whole device and with a small one (the hook
    native_device_bytes): the size factors, PCA, LSI with repeated use_genes and the pseudotime of the pathway from
    counts are those of the CPU."""
    counts = _synthetic_counts(3001)
    use = list(range(counts.shape[1])) * 2
    sf = steps.estimate_size_factors(counts)
    pca = steps.preprocess_cds(counts)
    lsi = steps.preprocess_cds(counts, method="LSI", use_genes=use)
    pseudotime = tnx.pseudotime.monocle3(counts=counts, root_cells=[0])
    for hooks in ({}, {"native_device_bytes": "6000000"}):
        with _hooks.override(**hooks):
            gpu_sf = steps.estimate_size_factors(counts, device="cuda:1")
            gpu_pca = steps.preprocess_cds(counts, device="cuda:1")
            gpu_lsi = steps.preprocess_cds(counts, method="LSI", use_genes=use, device="cuda:1")
        assert gpu_sf.size_factors.device == torch.device("cuda:1") and gpu_pca.details["on_device"]
        assert torch.equal(gpu_sf.size_factors.cpu(), sf.size_factors)
        assert torch.equal(gpu_pca.pca.cpu(), pca.pca) and torch.equal(gpu_pca.svd_v.cpu(), pca.svd_v)
        assert torch.equal(gpu_lsi.lsi.cpu(), lsi.lsi) and torch.equal(gpu_lsi.svd_v.cpu(), lsi.svd_v)
    gpu_pseudotime = tnx.pseudotime.monocle3(counts=counts, root_cells=[0], device="cuda:1")
    assert gpu_pseudotime.device == torch.device("cuda:1")
    assert _spearman(gpu_pseudotime.cpu().numpy(), pseudotime.numpy()) > 0.9999


_HOST_ROOM_SCRIPT = r"""
import ctypes, json, re, sys
import torch
sys.path.insert(0, sys.argv[1])
from test_monocle3_preprocess import _synthetic_counts
from tenex import _hooks
from tenex.pseudotime import steps
from tenex.pseudotime._ext import ext
from tenex.pseudotime._monocle3_preprocess import counts_of
def status(name):
    return int(re.search(name + r":\s+(\d+) kB", open("/proc/self/status").read()).group(1)) * 1024
counts = _synthetic_counts(int(sys.argv[2]), 400)
data = counts_of(counts)
sf = steps.estimate_size_factors(counts).size_factors
native = ext("cuda")
default_threads = torch.get_num_threads()
# (the band at no more than 32 threads: the plan counts the stack and the arena of every host thread at its first
# start, which this warmed process holds already, so that allowance outweighs the band on hosts with many threads)
torch.set_num_threads(min(32, default_threads))
with _hooks.override(native_device_bytes="2200000"):
    steps.preprocess_cds(_synthetic_counts(3001, 400), device="cuda")
def call():
    return native.monocle3_preprocess_native(data.row_ptr, data.col, data.value, data.n_genes, sf, 0, 50, 0, False,
                                             0.0, True, torch.empty(0, dtype=torch.int64), False, False, 0)
# (the heap that the earlier steps of this process freed goes back to the system first, so that the growth of the peak
# is the memory of the call, not less by the freed blocks that it reuses)
trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
if trim is not None:
    trim(0)
base = status("VmRSS")
open("/proc/self/clear_refs", "w").write("5")
with _hooks.override(native_device_bytes="6000000"):
    expected = call()["pca"]
peak = status("VmHWM") - base
plan = native.last_preprocess_plan()["host_bytes"]
out = {"peak": peak, "plan": plan}
for label, room in (("planned", plan), ("half", peak // 2)):
    with _hooks.override(native_device_bytes="6000000", native_host_bytes=str(room)):
        try:
            out[label] = ["ran", bool(torch.equal(call()["pca"], expected))]
        except MemoryError as error:
            out[label] = ["refused", str(error)[:200]]
# (at the default thread count of the host: the plan is still an upper bound)
torch.set_num_threads(default_threads)
if trim is not None:
    trim(0)
base = status("VmRSS")
open("/proc/self/clear_refs", "w").write("5")
with _hooks.override(native_device_bytes="6000000"):
    call()
out["default"] = [default_threads, status("VmHWM") - base, native.last_preprocess_plan()["host_bytes"]]
print(json.dumps(out))
"""


@pytest.mark.cuda
@pytest.mark.parametrize("cells", [20000, 40000])
def test_cuda_host_plan_follows_the_arrays_that_its_plan_keeps_on_the_host(cells):
    """With 6 MB of device memory, the host holds the kept matrix and the left basis. The exact planned
    allowance must suffice and half the observed peak must be refused. Measure relative overhead on the larger
    matrix because the fixed reserve for thread stacks and allocator arenas can already be resident after warmup.
    """
    import json
    if not Path("/proc/self/clear_refs").exists():
        pytest.skip("needs /proc/self/clear_refs (Linux)")
    tests = str(Path(__file__).resolve().parent)
    result = child_hooks.run(_HOST_ROOM_SCRIPT, tests, cells, timeout=1200)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert 0 < out["peak"] <= out["plan"], out
    if cells == 40000:
        assert out["plan"] <= 1.25 * out["peak"], out
    assert out["planned"] == ["ran", True], out
    assert out["half"][0] == "refused" and "bytes of host memory" in out["half"][1], out
    assert out["default"][1] <= out["default"][2], out


def test_malformed_index_pointers_are_refused_before_their_entries_are_read():
    """Row pointers that decrease (or a SciPy matrix with such index pointers, which SciPy accepts, in any of its
    formats) raise ValueError before any entry is read: the native check reads every pointer first, counts_of checks
    the index arrays before it sorts or converts them; a hybrid COO tensor raises ValueError as well."""
    import scipy.sparse as sp
    from tenex.pseudotime._ext import ext
    native = ext("cpu")
    row_ptr = torch.tensor([0, 50_000_000, 3], dtype=torch.int64)
    col = torch.tensor([0, 1, 2], dtype=torch.int32)
    value = torch.ones(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="row pointers of the counts must not decrease"):
        native.monocle3_preprocess_native(row_ptr, col, value, 3, torch.empty(0, dtype=torch.float64), 0, 10, 0,
                                          False, 0.0, True, torch.empty(0, dtype=torch.int64), False, False, -1)
    code = r"""
import numpy as np, scipy.sparse as sp
from tenex.pseudotime import steps
m = sp.csr_matrix((np.ones(3), np.array([0, 1, 2]), np.array([0, 50000000, 3])), shape=(2, 3))
try:
    steps.preprocess_cds(m)
except ValueError as error:
    print("ValueError:", error)
"""
    result = child_hooks.run(code, timeout=600)
    assert result.returncode == 0 and "index pointers must not decrease" in result.stdout, result.stderr[-2000:]
    for layout in ("csr", "csc"):
        bad = sp.csr_matrix(np.ones((3, 3))) if layout == "csr" else sp.csc_matrix(np.ones((3, 3)))
        bad.indptr = bad.indptr.copy()
        bad.indptr[1] = 9
        with pytest.raises(ValueError, match="index pointers must not decrease"):
            steps.preprocess_cds(bad)
    # every other SciPy format before its conversion (BSR: block pointers; DIA: its diagonals), and after it (LIL)
    code = r"""
import numpy as np, scipy.sparse as sp
import tenex as tnx
from tenex.pseudotime import steps
bsr = sp.bsr_matrix((np.ones((3, 2, 2)), np.array([0, 1, 0]), np.array([0, 50000000, 3])), shape=(4, 4))
for entry in (steps.estimate_size_factors, steps.preprocess_cds,
              lambda m: tnx.pseudotime.monocle3(counts=m, root_cells=[0])):
    try:
        entry(bsr)
    except ValueError as error:
        print("ValueError:", error)
"""
    result = child_hooks.run(code, timeout=600)
    assert result.returncode == 0 and result.stdout.count("index pointers must not decrease") == 3, \
        (result.returncode, result.stdout, result.stderr[-2000:])
    bsr = sp.bsr_matrix(np.ones((4, 4)), blocksize=(2, 2))
    bsr.indptr = bsr.indptr.copy()
    bsr.indptr[-1] = 40
    with pytest.raises(ValueError, match="last index pointer must equal the number of stored values"):
        steps.preprocess_cds(bsr)
    bsr = sp.bsr_matrix(np.ones((4, 4)), blocksize=(2, 2))
    bsr.indices = bsr.indices.copy()
    bsr.indices[0] = 1000
    with pytest.raises(ValueError, match="an index of a stored value is outside the matrix"):
        steps.preprocess_cds(bsr)
    dia = sp.dia_matrix((np.ones((2, 5)), np.array([0, 1])), shape=(5, 5))
    dia.offsets = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="one row of values for each of its integer offsets"):
        steps.preprocess_cds(dia)
    lil = sp.lil_matrix(np.ones((3, 3)))
    lil.rows[0] = [0, 99999]
    lil.data[0] = [1.0, 1.0]
    with pytest.raises(ValueError, match="an index of a stored value is outside the matrix"):
        steps.preprocess_cds(lil)
    # (a hybrid COO tensor: one sparse and one dense dimension)
    hybrid = torch.sparse_coo_tensor(torch.tensor([[0, 1]]), torch.ones(2, 3, dtype=torch.float64), (2, 3))
    for entry in (steps.estimate_size_factors, steps.preprocess_cds):
        with pytest.raises(ValueError, match="hybrid COO tensor"):
            entry(hybrid)
    with pytest.raises(ValueError, match="hybrid COO tensor"):
        tnx.pseudotime.monocle3(counts=hybrid, root_cells=[0])
    # (counts without stored zeros give the bits of their CSR in every format: BSR drops the zeros of its blocks)
    counts = _synthetic_counts(200, 60)
    expected = steps.preprocess_cds(counts).pca
    for other in (counts.tobsr(blocksize=(2, 2)), counts.tobsr(blocksize=(4, 3)), counts.todia(), counts.tolil(),
                  counts.todok(), counts.tocoo(), counts.tocsc()):
        assert torch.equal(steps.preprocess_cds(other).pca, expected), other.format
    # (arrays of the wrong rank)
    flat = sp.csr_matrix(np.ones((3, 3)))
    flat.data = flat.data.reshape(-1, 1)
    with pytest.raises(ValueError, match="values of a CSR matrix must be one-dimensional"):
        steps.preprocess_cds(flat)
    blocky = sp.bsr_matrix(np.ones((4, 4)), blocksize=(2, 2))
    blocky.data = blocky.data.reshape(-1)
    with pytest.raises(ValueError, match="values of a BSR matrix must be blocks"):
        steps.preprocess_cds(blocky)
    # LIL: every row an index list and a value list of one length, the indices within the genes, checked before SciPy
    # converts it (its conversion trusts the lengths: a crash, a corrupted heap or values read from uninitialized
    # memory otherwise), each case in a child process
    code = r"""
import numpy as np, scipy.sparse as sp
from tenex.pseudotime import steps
def case(name):
    m = sp.lil_matrix(np.ones((3, 3)))
    if name == "long_values":
        m.data[0] = list(np.ones(2000000))
    elif name == "more_values":
        m.data[0] = [1.0, 2.0, 3.0, 4.0]
    elif name == "fewer_values":
        m.rows[0] = [0, 1, 2]
        m.data[0] = []
    elif name == "long_arrays":
        m.rows = np.empty(300000, dtype=object)
        m.data = np.empty(300000, dtype=object)
        for i in range(300000):
            m.rows[i] = [0]
            m.data[i] = [1.0]
    elif name == "float_index":
        m.rows[1] = [0.0, 1.0, 2.0]
    elif name == "outside":
        m.rows[2] = [0, 1, 7]
    return m
for name in ("long_values", "more_values", "fewer_values", "long_arrays", "float_index", "outside"):
    try:
        steps.preprocess_cds(case(name))
        print(name, "ran")
    except ValueError as error:
        print(name, "ValueError", error)
"""
    result = child_hooks.run(code, timeout=600)
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr[-2000:])
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 6 and all(" ValueError " in line for line in lines), result.stdout
    # LIL and DOK: indices that are not integers (floats, bools, strings), negative, beyond the genes (also as
    # NumPy integers, which a conversion to 32 bits would wrap) or beyond 64 bits raise ValueError; the same counts
    # with NumPy integer indices give the bits of their CSR
    def lil_with(index):
        m = sp.lil_matrix(np.ones((3, 3)))
        m.rows[1] = list(index)
        m.data[1] = [1.0] * len(index)
        return m

    for index in ([0, 1.0], [0, True], [0, "1"], [0, -1], [0, 3], [0, np.int64(2**32 + 1)], [0, np.uint64(2**63)],
                  [0, 2**70]):
        with pytest.raises(ValueError, match="an index of a stored value is outside the matrix"):
            steps.preprocess_cds(lil_with(index))
    for rows, values in (((0, 1), [1.0, 1.0]), ([0, 1], (1.0, 1.0)), ([0, 1], [1.0])):
        bad = lil_with([0])
        bad.rows[1], bad.data[1] = rows, values
        with pytest.raises(ValueError, match="must be lists of the same length"):
            steps.preprocess_cds(bad)
    from tenex.pseudotime._monocle3_preprocess import counts_of
    numpy_index = lil_with([np.int32(0), np.int64(1), np.uint8(2)])
    numpy_index.data[1] = [2.0, 5.0, 7.0]
    read, expected_read = counts_of(numpy_index), counts_of(numpy_index.tocsr())
    assert all(np.array_equal(getattr(read, part), getattr(expected_read, part)) for part in ("row_ptr", "col", "value"))

    def dok_with(key):
        m = sp.dok_matrix((3, 3))
        m[2, 2] = 1.0
        # (stored without the checks of item assignment, as a dict entry; no stored key equals it)
        dict.__setitem__(getattr(m, "_dict", m), key, 1.0)
        return m

    for key in ((0, 1.5), (0.0, 1), (0, True), (-1, 0), (3, 0), (0, 3), (np.int64(2**32), 0), (np.uint64(2**63), 0),
                (2**70, 0), (0, 1, 2), (0,), "ab"):
        with pytest.raises(ValueError, match="a coordinate of a stored value is outside the matrix"):
            steps.preprocess_cds(dok_with(key))
    # DIA: the diagonals that lie wholly outside the matrix hold no entries and are dropped before the conversion
    # (SciPy would cast an offset beyond 32 bits and write outside its arrays), each case in a child process
    code = r"""
import numpy as np, scipy.sparse as sp
from tenex.pseudotime import steps
counts = sp.random(40, 30, density=0.3, format="csr", random_state=np.random.default_rng(5)) * 10
counts.data = np.ceil(counts.data)
expected = steps.preprocess_cds(counts, num_dim=5).pca
for offsets in ([2**32, -2**32], [2**62, -2**62], [-2**40], [2**32 + 1], [40, -40]):
    for repeat in range(3):
        dia = counts.todia()
        extra = len(offsets)
        dia.data = np.vstack([dia.data, np.ones((extra, dia.data.shape[1]))])
        dia.offsets = np.concatenate([np.asarray(dia.offsets, dtype=np.int64), np.asarray(offsets, dtype=np.int64)])
        same = bool(steps.preprocess_cds(dia, num_dim=5).pca.equal(expected))
    print(offsets, "same" if same else "different")
"""
    result = child_hooks.run(code, timeout=600)
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr[-2000:])
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 5 and all(line.endswith("same") for line in lines), result.stdout
    # COO coordinates that are not integers
    coo = sp.coo_matrix(np.ones((3, 3)))
    coo.coords = (coo.row.astype(np.float64) + 0.5, coo.col)
    with pytest.raises(ValueError, match="coordinates of a COO matrix must be integers"):
        steps.preprocess_cds(coo)
    # a torch COO tensor marked coalesced whose coordinates are not sorted: read as the matrix it holds
    dense = np.array([[0, 4, 0, 8], [6, 0, 0, 0], [1, 0, 2, 0]], dtype=np.float64)
    rows, cols = np.nonzero(dense)
    order = np.array([3, 0, 4, 1, 2])
    marked = torch.sparse_coo_tensor(torch.tensor(np.vstack([rows[order], cols[order]])),
                                     torch.tensor(dense[rows[order], cols[order]]), dense.shape, is_coalesced=True)
    from tenex.pseudotime._monocle3_preprocess import counts_of
    read = counts_of(marked)
    plain = counts_of(sp.csr_matrix(dense))
    assert torch.equal(read.row_ptr, plain.row_ptr) and torch.equal(read.col, plain.col)
    assert torch.equal(read.value, plain.value)


def test_array_arguments_are_checked_alike_through_every_entry():
    """size_factors as a sparse tensor raises the same ValueError through steps.preprocess_cds and through
    monocle3(preprocess_options=...); the size factors in the details are a copy of the given ones; a refusal of the
    host memory names the step once."""
    counts = _synthetic_counts(200, 60)
    sparse = torch.ones(200, dtype=torch.float64).to_sparse()
    with pytest.raises(ValueError, match="size_factors is a tensor of layout torch.sparse_coo") as first:
        steps.preprocess_cds(counts, size_factors=sparse)
    with pytest.raises(ValueError, match="size_factors is a tensor of layout torch.sparse_coo") as second:
        tnx.pseudotime.monocle3(counts=counts, root_cells=[0], preprocess_options={"size_factors": sparse})
    assert str(first.value) == str(second.value)
    given = np.ascontiguousarray(steps.estimate_size_factors(counts).size_factors.numpy().copy())
    result = steps.preprocess_cds(counts, size_factors=given, return_details=True)
    kept = result.details["size_factors"].clone()
    given[0] = 99.0
    assert torch.equal(result.details["size_factors"], kept) and float(kept[0]) != 99.0
    with _hooks.override(native_plan_bytes="1"):
        with pytest.raises(MemoryError) as refused:
            steps.preprocess_cds(counts)
    assert str(refused.value).count("preprocess_cds") == 1, str(refused.value)


_TINY_PEAK_SCRIPT = r"""
import ctypes, json, re, sys
import numpy as np, scipy.sparse as sp, torch
sys.path.insert(0, sys.argv[1])
from test_monocle3_preprocess import _synthetic_counts
from tenex.pseudotime import steps
from tenex.pseudotime._ext import ext
from tenex.pseudotime._monocle3_preprocess import counts_of
def status(name):
    return int(re.search(name + r":\s+(\d+) kB", open("/proc/self/status").read()).group(1)) * 1024
counts = _synthetic_counts(1000000, 30)
empty = np.flatnonzero(np.diff(counts.indptr) == 0)
kept = np.flatnonzero(np.asarray(counts.sum(axis=0)).ravel() > 0)
counts = (counts + sp.csr_matrix((np.ones(empty.size), (empty, kept[empty % kept.size])), shape=counts.shape)).tocsr()
data = counts_of(counts)
use = torch.tensor(kept[:5], dtype=torch.int64)
native = ext("cuda")
torch.set_num_threads(1)
steps.preprocess_cds(_synthetic_counts(3001, 400), device="cuda")
trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
if trim is not None:
    trim(0)
base = status("VmRSS")
open("/proc/self/clear_refs", "w").write("5")
result = native.monocle3_preprocess_native(data.row_ptr, data.col, data.value, data.n_genes,
                                           torch.empty(0, dtype=torch.float64), 0, 50, 0, False, 0.0, True, use, True,
                                           False, 0)
print(json.dumps({"peak": status("VmHWM") - base, "plan": native.last_preprocess_plan()["host_bytes"],
                  "tiny": bool(result["full_svd"])}))
"""


@pytest.mark.cuda
def test_cuda_tiny_branch_host_plan_bounds_its_peak():
    """1,000,000 cells with 5 rows of use_genes (the tiny branch: the full SVD on the host), the size factors made in
    the call, one host thread: the host plan counts every block of the host path, the outputs of the full SVD (U of
    8 x cells x k bytes) among them, so the growth of the peak resident memory stays within it."""
    import json
    if not Path("/proc/self/clear_refs").exists():
        pytest.skip("needs /proc/self/clear_refs (Linux)")
    tests = str(Path(__file__).resolve().parent)
    result = child_hooks.run(_TINY_PEAK_SCRIPT, tests, timeout=1800)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["tiny"] and out["peak"] <= out["plan"], out


@pytest.mark.cuda
def test_cuda_host_memory_keeps_the_forms_on_the_device_when_the_host_is_short():
    """The placement of the estimated times keeps the column form on the host (A^T z over a few long genes); a host
    room below that plan but above the plan with both forms on the device runs the call with both forms on the
    device, with the bits of the CPU."""
    from tenex.pseudotime._ext import ext
    counts = _synthetic_counts(50000, 400)
    sf = steps.estimate_size_factors(counts)
    expected = steps.preprocess_cds(counts, size_factors=sf).pca
    native = ext("cuda")
    steps.preprocess_cds(counts, size_factors=sf, device="cuda")
    timed = native.last_preprocess_plan()
    with _hooks.override(preprocess_svd_products="device"):
        steps.preprocess_cds(counts, size_factors=sf, device="cuda")
        held = native.last_preprocess_plan()
    assert timed["svd_on_device"][1] is False and held["svd_on_device"][:2] == (True, True)
    assert held["host_bytes"] < timed["host_bytes"]
    room = (held["host_bytes"] + timed["host_bytes"]) // 2
    with _hooks.override(native_host_bytes=str(room)):
        gpu = steps.preprocess_cds(counts, size_factors=sf, device="cuda")
        plan = native.last_preprocess_plan()
    assert plan["svd_on_device"][:2] == (True, True) and plan["host_bytes"] <= room
    assert torch.equal(gpu.pca.cpu(), expected)


@pytest.mark.cuda
def test_cuda_svd_keeps_its_placement_when_smaller_batches_of_pass_2_fit_the_host():
    """The kept matrix in batches with both forms on the host (the sort-key limit of the hook preprocess_sort_keys at
    half the stored entries) and both SVD products on the host (the hook preprocess_svd_products): the batches of pass
    2 are the largest host term of the plan. A host room just below that plan, which smaller batches of pass 2 fit,
    runs the call with smaller batches and the same placement of the SVD (both forms stay on the host), with the bits
    of the CPU; only a room that the host arrays of the SVD themselves exceed moves the forms to the device."""
    from tenex.pseudotime._ext import ext
    counts = _synthetic_counts(50000, 400)
    sf = steps.estimate_size_factors(counts)
    expected = steps.preprocess_cds(counts, size_factors=sf).pca
    native = ext("cuda")
    with _hooks.override(preprocess_svd_products="host", preprocess_sort_keys=str(counts.nnz // 2)):
        steps.preprocess_cds(counts, size_factors=sf, device="cuda")
        first = native.last_preprocess_plan()
        room = first["host_bytes"] - 1
        with _hooks.override(native_host_bytes=str(room)):
            gpu = steps.preprocess_cds(counts, size_factors=sf, device="cuda")
            plan = native.last_preprocess_plan()
    assert first["svd_on_device"][:2] == (False, False) and first["batches"] > 1, first
    assert plan["svd_on_device"][:2] == (False, False) and plan["host_bytes"] <= room, plan
    assert torch.equal(gpu.pca.cpu(), expected)


_WIDE_ROOM_SCRIPT = r"""
import ctypes, json, re, sys
import numpy as np, scipy.sparse as sp, torch
from tenex import _hooks
from tenex.pseudotime import steps
from tenex.pseudotime._ext import ext
from tenex.pseudotime._monocle3_preprocess import counts_of
def status(name):
    return int(re.search(name + r":\s+(\d+) kB", open("/proc/self/status").read()).group(1)) * 1024
rng = np.random.default_rng(3)
counts = sp.random(5, 1000000, density=0.02, format="csr", random_state=rng) * 10
counts.data = np.ceil(counts.data)
data = counts_of(counts)
native = ext("cuda")
steps.preprocess_cds(sp.random(50, 200, density=0.3, format="csr", random_state=rng) * 10 + sp.eye(50, 200),
                     device="cuda")
# (a freed block of 32 MiB raises the mmap threshold of glibc, so that the blocks of the plan come from its heap)
big = np.ones(4 << 20)
del big
trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
if trim is not None:
    trim(0)
base = status("VmRSS")
with _hooks.override(native_host_bytes="1"):
    try:
        native.monocle3_preprocess_native(data.row_ptr, data.col, data.value, data.n_genes,
                                          torch.empty(0, dtype=torch.float64), 0, 50, 0, False, 0.0, True,
                                          torch.empty(0, dtype=torch.int64), False, False, 0)
    except MemoryError:
        pass
print(json.dumps({"held": status("VmRSS") - base}))
"""


@pytest.mark.cuda
def test_cuda_host_check_reads_the_room_after_the_plan_gave_its_vectors_back():
    """5 cells x 1,000,000 genes: the bounds of the plan take vectors of the genes (about 17 bytes for each), which
    the C library would keep after the plan frees them; the call gives them back before it reads the host memory that
    is available, so a call refused there holds almost no memory of the plan."""
    import json
    if not Path("/proc/self/status").exists():
        pytest.skip("needs /proc/self/status (Linux)")
    tests = str(Path(__file__).resolve().parent)
    result = child_hooks.run(_WIDE_ROOM_SCRIPT, tests, timeout=1200)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["held"] < 4_000_000, out


@pytest.mark.cuda
def test_cpu_and_cuda_refuse_in_the_same_order(reference):
    """The arguments, then the host memory, then the device, then the size factors: the same exception on both."""
    zero, _, _ = _counts(reference, "syn_zerocell")
    for device in ("cpu", "cuda"):
        with pytest.raises(ValueError, match="no counts"):
            steps.preprocess_cds(zero, device=device)
        with _hooks.override(native_plan_bytes="1"):
            with pytest.raises(MemoryError, match="bytes of host memory"):
                steps.preprocess_cds(zero, device=device)
            with pytest.raises(MemoryError, match="bytes of host memory"):
                steps.estimate_size_factors(zero, device=device)
        # (an argument outside its range comes before the host memory)
        with _hooks.override(native_plan_bytes="1"):
            with pytest.raises(ValueError, match="use_genes names a gene outside the counts"):
                _bad_use_genes(zero, device)


def _bad_use_genes(counts, device):
    """A use_genes index outside the genes, which the native call checks before the host memory (the Python check
    takes indices; this passes one through the native binding)."""
    from tenex.pseudotime._ext import ext
    from tenex.pseudotime._monocle3_preprocess import counts_of
    data = counts_of(counts)
    native = ext(device)
    index = -1 if device == "cpu" else torch.cuda.current_device()
    native.monocle3_preprocess_native(data.row_ptr, data.col, data.value, data.n_genes,
                                      torch.empty(0, dtype=torch.float64), 0, 10, 0, False, 0.0, True,
                                      torch.tensor([data.n_genes + 5], dtype=torch.int64), True, False, index)


@pytest.mark.cuda
def test_cuda_small_and_dense_inputs_run_on_the_host_form(reference):
    tiny, _, _ = _counts(reference, "syn_tiny5")
    result = steps.preprocess_cds(tiny, device="cuda")
    assert _sha(result.pca.cpu().numpy()) == reference[1]["cases"]["syn_tiny5"]["default"]["hashes"]["pca"]
    _check_extra(reference, "syn_tiny5", "lsi", steps.preprocess_cds(tiny, device="cuda", method="LSI"))
    dense, _, _ = _counts(reference, "syn_basic")
    result = steps.preprocess_cds(dense, device="cuda", pseudo_count=0)
    assert _sha(result.pca.cpu().numpy()) == reference[1]["cases"]["syn_basic"]["dense_log_pc0"]["hashes"]["pca"]
    for case, tag in (("syn_dense", "lsi_pc2"), ("syn_dense", "dense_pc05")):
        counts, _, _ = _counts(reference, case)
        result = steps.preprocess_cds(counts, device="cuda", **reference[1]["extra_runs"][case][tag]["options"])
        assert result.svd_v.is_cuda
        _check_extra(reference, case, tag, result)
    zero, _, _ = _counts(reference, "syn_zerocell")
    with pytest.raises(ValueError, match="no counts"):
        steps.preprocess_cds(zero, device="cuda")
    basic, _, _ = _counts(reference, "syn_basic")
    with pytest.raises(ValueError, match="dimension error in the matrix product"):
        steps.preprocess_cds(basic, method="LSI", num_dim=1, device="cuda")
