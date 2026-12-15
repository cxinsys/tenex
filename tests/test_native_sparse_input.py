from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Sparse input of the native backend: compressed gene rows (SciPy sparse or SparseRows) give the bins, the TE and
the network of the same values as a dense array bit for bit; only the entries are transferred, and the FSBW-L
discretizer reads them directly (the serial float32 statistics replayed with the zeros in their places)."""
import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sp = pytest.importorskip("scipy.sparse")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("tenex._ext.native_pipeline") is None,
    reason="the native CUDA extension is not installed",
)


def _counts(seed=3, n=60, t=700, zeros=0.8):
    """Sparse counts with the corner cases of the serial sums: an all-zero gene, a gene without zeros, negative
    values, a gene with one entry, zeros only at the start or the end of a row."""
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.5, 2.0, size=(n, t)).astype(np.float32)
    x[rng.random((n, t)) < zeros] = 0.0
    x[0] = 0.0
    x[1] = rng.gamma(2.0, 1.0, size=t).astype(np.float32) + 0.5
    x[2] -= 1.5                                             # negative entries next to the zeros
    x[3] = 0.0
    x[3, t // 2] = 4.0
    x[4, : t // 3] = 0.0
    x[5, -(t // 4):] = 0.0
    x[6, ::2] = 0.0
    return np.ascontiguousarray(x)


def _names(n):
    return np.array([f"g{i}" for i in range(n)])


def _run(data, **kw):
    from tenex.native import _run_native_pipeline

    return _run_native_pipeline(data, _names(data.shape[0]), None, device=0, return_te=True, return_bins=True,
                                infer_network=False, **kw)


def _assert_same(a, b):
    x = np.asarray(a.matrix, dtype=np.float32)
    y = np.asarray(b.matrix, dtype=np.float32)
    assert np.array_equal(x.view(np.uint32), y.view(np.uint32))
    np.testing.assert_array_equal(np.asarray(a.bin_arrs), np.asarray(b.bin_arrs))
    assert (a.bin_max_alg, a.bin_max) == (b.bin_max_alg, b.bin_max)


def _dense_ranks(raw):
    """Dense ranks of the occupied raw bins of every gene (the remapping of the native backend)."""
    out = np.empty(raw.shape, dtype=np.int64)
    for g in range(raw.shape[0]):
        _, out[g] = np.unique(raw[g], return_inverse=True)
    return out


@pytest.mark.parametrize("form", ["csr", "csc", "coo"])
def test_fsbw_l_from_sparse_rows_equals_dense(form):
    x = _counts()
    _assert_same(_run(x), _run(getattr(sp, f"{form}_matrix")(x)))


def test_fsbw_l_sparse_bins_equal_the_fasttenet_reference():
    from tenex.fasttenet_discretizer import discretize

    x = _counts(seed=5)
    raw, _ = discretize(x, "fsbw-l")
    bins = np.asarray(_run(sp.csr_matrix(x), coarsening=False).bin_arrs)[..., 0].astype(np.int64)
    np.testing.assert_array_equal(bins, _dense_ranks(raw[..., 0]))


def _windows(seed=13, t=4100):
    """Rows whose entries fill windows of 256 cells in sparse genes, cross chunks of 256 entries, or start with a
    run of entries before the first cell without one."""
    rng = np.random.default_rng(seed)
    x = np.zeros((16, t), dtype=np.float32)
    x[0, 1000:1301] = rng.gamma(0.7, 3.0, 301)
    x[1, 1024:1280] = rng.normal(0.0, 2.0, 256)
    x[2, t - 40:] = rng.gamma(0.7, 3.0, 40)
    x[3, ::8] = rng.normal(0.0, 1e4, len(range(0, t, 8)))
    x[4, ::9] = rng.normal(0.0, 1e4, len(range(0, t, 9)))
    x[5, 0] = 7.0
    x[6, t - 1] = -7.0
    for g, lead in zip(range(7, 13), (255, 256, 257, 511, 512, t)):
        x[g, :lead] = rng.gamma(0.7, 3.0, lead) + 0.01
        x[g, lead + 1::3] = rng.normal(0.0, 5.0, len(range(lead + 1, t, 3)))
    x[13] = np.where(rng.random(t) < 0.5, 1e30, -1e30)
    x[13, rng.random(t) < 0.3] = 0.0
    x[14, ::2] = 1.0
    x[15, 1::2] = 1.0
    return np.ascontiguousarray(x)


def test_fsbw_l_dense_windows_and_chunks_of_sparse_rows():
    from tenex.fasttenet_discretizer import discretize

    x = _windows()
    _assert_same(_run(x), _run(sp.csr_matrix(x)))
    with np.errstate(over="ignore", invalid="ignore"):     # the +-1e30 row overflows the float32 squares
        raw, _ = discretize(x, "fsbw-l")
    bins = np.asarray(_run(sp.csr_matrix(x), coarsening=False).bin_arrs)[..., 0].astype(np.int64)
    np.testing.assert_array_equal(bins, _dense_ranks(raw[..., 0]))


def test_explicit_zeros_negative_zeros_and_repeated_entries():
    from tenex.native import SparseRows

    x = _counts(seed=7, n=20, t=300)
    rows = sp.csr_matrix(x)
    # every zero of gene 6 stored explicitly, and -0.0 stored in gene 0 (an all-zero gene)
    dense6 = x[6].copy()
    indptr, indices, values = [0], [], []
    for g in range(x.shape[0]):
        cells = np.arange(x.shape[1]) if g == 6 else np.flatnonzero(x[g])
        vals = dense6[cells] if g == 6 else x[g, cells]
        if g == 0:
            cells, vals = np.array([3, 9]), np.array([-0.0, -0.0], dtype=np.float32)
        indices.extend(cells.tolist())
        values.extend(np.asarray(vals, dtype=np.float32).tolist())
        indptr.append(len(indices))
    explicit = SparseRows(np.array(indptr), np.array(indices), np.array(values, dtype=np.float32), x.shape)
    reference = x.copy()
    reference[0, [3, 9]] = -0.0
    _assert_same(_run(reference), _run(explicit))
    # repeated entries of a COO matrix are summed (as by toarray())
    coo = rows.tocoo()
    doubled = sp.coo_matrix((np.concatenate([coo.data / 2, coo.data / 2]),
                             (np.concatenate([coo.row, coo.row]), np.concatenate([coo.col, coo.col]))),
                            shape=x.shape)
    _assert_same(_run(doubled.toarray()), _run(doubled))


@pytest.mark.parametrize("options", [
    {"coarsening": False},
    {"bin_max_fix": 6, "coarsening": False},                # the binning limit assigns the bins again
    {"bin_max_fix": 8},
    {"tau": 2},
    {"binning_method": "FSBW"},
    {"binning_method": "FSBN", "num_bins": 9},
    {"binning_method": "FSBW-B"},
    {"binning_method": "FSBW-I"},
    {"binning_method": "FSBQ"},
    {"binning_method": "k-means"},
    {"binarization": "detection"},
    {"binarization": "mean"},
    {"binarization": "median"},
])
def test_other_options_from_sparse_rows(options):
    x = _counts(seed=11, n=40, t=400)
    _assert_same(_run(x, **options), _run(sp.csr_matrix(x), **options))


def test_many_genes_use_the_block_statistics_of_the_dense_input():
    x = _counts(seed=13, n=8300, t=40, zeros=0.6)            # above the 8,192 genes of the block form
    _assert_same(_run(x), _run(sp.csr_matrix(x)))


def test_invalid_sparse_rows():
    from tenex.native import SparseRows

    x = _counts(seed=17, n=10, t=50)
    rows = sp.csr_matrix(x)
    shuffled = SparseRows(rows.indptr, rows.indices.copy(), rows.data, rows.shape)
    r = slice(rows.indptr[1], rows.indptr[2])
    shuffled.indices[r] = shuffled.indices[r][::-1]
    with pytest.raises(ValueError, match="increasing cell indices"):
        _run(shuffled)
    bad = sp.csr_matrix(x)
    bad.data[3] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        _run(bad)
    with pytest.raises(ValueError, match="positive values"):
        _run(sp.csr_matrix(x), binning_method="log")


def test_pooled_surrogate_test_from_sparse_rows():
    from tenex.native import _run_native_pipeline

    x = _counts(seed=19, n=30, t=500)
    names = _names(x.shape[0])
    out = [_run_native_pipeline(d, names, None, device=0, return_te=True, infer_network=True, n_surrogates=8,
                                fdr=0.5, n_strata=3, min_distinct=3) for d in (x, sp.csr_matrix(x))]
    for key in ("matrix", "mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values"):
        a, b = (np.asarray(getattr(r, key), dtype=np.float32) for r in out)
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), key
    for key in ("edge_sources", "edge_targets", "edge_scores"):
        np.testing.assert_array_equal(getattr(out[0], key), getattr(out[1], key))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_multi_gpu_from_sparse_rows():
    from tenex.native import _run_native_te_multi

    x = _counts(seed=23, n=50, t=600)
    a, b = (_run_native_te_multi(d, _names(x.shape[0]), None, devices=[0, 1], return_bins=True)
            for d in (x, sp.csr_matrix(x)))
    _assert_same(a, b)


def test_engine_keeps_sparse_input_sparse():
    import tenex as tnx

    x = _counts(seed=29, n=40, t=600)
    names = _names(x.shape[0])
    dense = _TransferEntropyEngine(x, names).compute(accelerator="cuda", devices=0)
    engine = _TransferEntropyEngine(sp.csr_matrix(x), names)
    sparse = engine.compute(accelerator="cuda", devices=0)
    assert engine._dense is None                            # only the entries went to the device
    a = np.asarray(dense.matrix, dtype=np.float32)
    b = np.asarray(sparse.matrix, dtype=np.float32)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    # a path that needs the dense values makes them once (same values)
    torch_result = engine.compute(accelerator="cuda", devices=0, backend="torch")
    np.testing.assert_array_equal(engine._data, x)
    assert torch_result.matrix.shape == a.shape


def test_engine_sparse_anndata_variables_first():
    anndata = pytest.importorskip("anndata")
    import tenex as tnx

    x = _counts(seed=31, n=30, t=400)
    adata = anndata.AnnData(X=sp.csr_matrix(x.T))           # cells x genes
    adata.var_names = list(_names(x.shape[0]))
    engine = _TransferEntropyEngine(adata, layout="variables_first")
    sparse = engine.compute(accelerator="cuda", devices=0)
    assert engine._dense is None
    dense = _TransferEntropyEngine(x, _names(x.shape[0])).compute(accelerator="cuda", devices=0)
    a = np.asarray(dense.matrix, dtype=np.float32)
    b = np.asarray(sparse.matrix, dtype=np.float32)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_total_counts_of_sparse_input_from_the_stored_values():
    """The total counts of each sample from sparse engine data are summed through the stored values (the engine
    stays sparse) and equal those of the dense data."""
    import tenex as tnx

    rng = np.random.default_rng(4)
    x = rng.poisson(0.4, size=(30, 200)).astype(np.float32)
    names = _names(30)
    reference = _TransferEntropyEngine(x, names, total_counts_over_given_genes=True)._sample_total_counts()[0]
    for data, layout in ((sp.csr_matrix(x), "variables_first"), (sp.csc_matrix(x.T), "samples_first")):
        engine = _TransferEntropyEngine(data, names, layout=layout, total_counts_over_given_genes=True)
        np.testing.assert_array_equal(engine._sample_total_counts()[0], reference)
        assert engine._dense is None
