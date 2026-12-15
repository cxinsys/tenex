from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""conditions='log_total_counts': log(1 + n) of the total counts n of each sample, found by TENEX."""
import hashlib
import math
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import tenex as tnx
from tenex import conditions as tc_module
from tenex.conditions import log1p_float64

CUDA = torch.cuda.is_available()
ACCELERATORS = ['cpu'] + (['cuda'] if CUDA else [])
NAME = 'log_total_counts'


def counts_matrix(seed=0, n_cells=240, n_genes=40, steps=None):
    """Raw counts (cells x genes, int64) with a time structure, all-zero cells and a gene shared by every cell."""
    rng = np.random.default_rng(seed)
    rate = rng.gamma(1.0, 1.0, size=(n_cells, n_genes))
    t = np.arange(n_cells)
    rate[:, 1] += 2.0 * np.sin(t / 7.0) ** 2
    rate[1:, 2] += 1.5 * rate[:-1, 1]
    counts = rng.poisson(rate).astype(np.int64)
    counts[5] = 0                                   # a cell without counts: log1p(0) = 0
    return counts


def normalized(counts):
    """log1p of counts per 10,000: values that are not counts."""
    total = counts.sum(1, keepdims=True)
    return np.log1p(counts / np.where(total > 0, total, 1) * 1e4).astype(np.float32)


def names_of(n):
    return np.array([f'g{i}' for i in range(n)])


def explicit(total):
    """The explicit array of the same values: tnx.log_total_counts of the totals."""
    return tnx.log_total_counts(np.asarray(total))


def outputs(res):
    return [np.asarray(res.matrix).tobytes(), np.asarray(res.partial_correlation).tobytes(),
            np.asarray(res.p_values).tobytes()]


# ------------------------------------------------------------------ tnx.log_total_counts
@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.uint16, np.float32, np.float64])
def test_helper_dense_both_axes(dtype):
    counts = counts_matrix().astype(dtype)
    want = log1p_float64(counts.astype(np.int64).sum(1).astype(np.float64))
    assert tnx.log_total_counts(counts, axis=1).tobytes() == want.tobytes()
    assert tnx.log_total_counts(np.asfortranarray(counts.T), axis=0).tobytes() == want.tobytes()
    assert tnx.log_total_counts(counts.T.copy(), axis=0).tobytes() == want.tobytes()


@pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo'])
@pytest.mark.parametrize('dtype', [np.float32, np.int32])
def test_helper_sparse_without_densifying(fmt, dtype, monkeypatch):
    counts = counts_matrix(n_cells=300, n_genes=50)
    m = sp.csr_matrix(counts.astype(dtype))
    m.data[:3] = 0                                  # explicit zeros are stored values like any other
    m = m.asformat(fmt)
    dense = m.toarray().astype(np.int64)
    want_cells = log1p_float64(dense.sum(1).astype(np.float64))
    want_genes = log1p_float64(dense.sum(0).astype(np.float64))

    def refuse(*args, **kwargs):
        raise AssertionError('densified')
    monkeypatch.setattr(type(m), 'toarray', refuse)
    monkeypatch.setattr(type(m), 'todense', refuse)
    monkeypatch.setattr(tc_module, '_SPARSE_BLOCK', 97)        # several blocks of stored values
    assert tnx.log_total_counts(m, axis=1).tobytes() == want_cells.tobytes()
    assert tnx.log_total_counts(m, axis=0).tobytes() == want_genes.tobytes()


def test_helper_sparse_arrays_and_blocks(monkeypatch):
    counts = counts_matrix(n_cells=500, n_genes=33)
    counts[100:140] = 0                                         # a run of empty rows
    want = log1p_float64(counts.sum(1).astype(np.float64))
    monkeypatch.setattr(tc_module, '_BLOCK_ELEMENTS', 64)
    monkeypatch.setattr(tc_module, '_SPARSE_BLOCK', 5)
    assert tnx.log_total_counts(counts.astype(np.float32), axis=1).tobytes() == want.tobytes()
    for m in (sp.csr_array(counts), sp.csc_array(counts.astype(np.float32))):
        assert tnx.log_total_counts(m, axis=1).tobytes() == want.tobytes()


def test_helper_sum_is_exact_in_int64():
    """Counts whose float32 or float64 sums lose their last units: the int64 sum keeps them."""
    big = np.full((2, 3), 2 ** 24 + 1, dtype=np.int64)
    big[1, 0] = 2 ** 52
    want = log1p_float64(np.array([3 * (2 ** 24 + 1), 2 ** 52 + 2 * (2 ** 24 + 1)], dtype=np.int64).astype(np.float64))
    assert tnx.log_total_counts(big, axis=1).tobytes() == want.tobytes()


@pytest.mark.parametrize('bad, match', [
    (np.array([[0.5, 1.0], [2.0, 3.0]]), 'not integers'),
    (np.array([[1, -1], [2, 3]]), 'negative'),
    (np.array([[1.0, np.nan], [2.0, 3.0]]), 'not integers'),
    (np.array([[1.0, np.inf], [2.0, 3.0]]), 'not integers'),
    (np.array([[True, False]]), 'not a number type'),
    (sp.csr_matrix(np.array([[0.0, 1.5], [0.0, 0.0]])), 'not integers'),
])
def test_helper_rejects_values_that_are_not_counts(bad, match):
    with pytest.raises(ValueError, match=match):
        tnx.log_total_counts(bad, axis=1)


def test_helper_axis_is_required():
    with pytest.raises(TypeError, match='axis is required'):
        tnx.log_total_counts(np.ones((2, 2)))
    with pytest.raises(ValueError, match='axis'):
        tnx.log_total_counts(np.ones((2, 2)), axis=2)
    with pytest.raises(TypeError, match='axis'):
        tnx.log_total_counts(np.ones((2, 2)), axis=True)
    with pytest.raises(ValueError, match='give no axis'):
        tnx.log_total_counts(np.ones(4), axis=0)
    with pytest.raises(ValueError, match='2-D'):
        tnx.log_total_counts(np.ones((2, 2, 2)), axis=1)


def test_helper_totals_of_each_cell():
    total = counts_matrix().sum(1)
    want = tnx.log_total_counts(counts_matrix(), axis=1)
    for given in (total, total.astype(np.float32), total.astype(np.uint32), total.tolist()):
        assert tnx.log_total_counts(given).tobytes() == want.tobytes()
    with pytest.raises(ValueError, match='negative'):
        tnx.log_total_counts(np.array([1.0, -2.0]))
    with pytest.raises(ValueError, match='NaN'):
        tnx.log_total_counts(np.array([1.0, np.nan]))


# ------------------------------------------------------------------ log(1 + x) from IEEE basic operations
def portable_inputs():
    """Inputs built from integers only (the same values on every machine)."""
    ints = [np.arange(0, 70000, dtype=np.int64)]
    for b in range(17, 54):
        lo = 2 ** b
        ints += [np.arange(lo - 40, lo + 40), np.arange(int(math.sqrt(2) * lo) - 40, int(math.sqrt(2) * lo) + 40)]
    state, values = 88172645463325252, []
    for _ in range(20000):                          # xorshift64: integers below 2^53 in every binade
        state ^= (state << 13) & (2 ** 64 - 1)
        state ^= state >> 7
        state ^= (state << 17) & (2 ** 64 - 1)
        values.append(state >> (11 + state % 53))
    ints.append(np.array(values, dtype=np.int64))
    x = np.concatenate(ints)
    x = x[(x >= 0) & (x < 2 ** 53)].astype(np.float64)
    fractions = np.ldexp(np.arange(2 ** 52, 2 ** 52 + 4000 * 999_999_937, 999_999_937, dtype=np.int64).astype(
        np.float64), np.tile(np.arange(-83, -13), 58)[:4000])
    return np.concatenate([x, fractions, [0.0, 2.0 ** 53, 1e300, 5e-324, 0.41421356237309503, 0.4142135623730951]])


def test_log1p_float64_bits_are_fixed():
    """The output bits of a fixed set of inputs, identical on every machine (recorded on an AVX-512 host with
    NumPy 2.5 and an AVX2 host with NumPy 2.3)."""
    x = portable_inputs()
    assert hashlib.sha256(x.tobytes()).hexdigest()[:16] == INPUT_DIGEST
    assert hashlib.sha256(log1p_float64(x).tobytes()).hexdigest()[:16] == OUTPUT_DIGEST


INPUT_DIGEST = '2ae239c6619c9530'
OUTPUT_DIGEST = '44ab670500c24188'


def test_log1p_float64_within_one_ulp():
    mp = pytest.importorskip('mpmath')
    mp.mp.prec = 160
    x = portable_inputs()[::7]
    y = log1p_float64(x)
    worst = 0.0
    for xi, yi in zip(x.tolist(), y.tolist()):
        r = mp.log1p(mp.mpf(xi))
        if r == 0:
            assert yi == 0.0
            continue
        worst = max(worst, abs(float((mp.mpf(yi) - r) * mp.mpf(2) ** (53 - math.frexp(float(r))[1]))))
    assert worst < 0.8, worst


def test_log1p_float64_edges():
    x = np.array([0.0, 1.0, 2.0 ** 53 - 1, 2.0 ** 53, 1e300])
    y = log1p_float64(x)
    assert y[0] == 0.0 and not np.signbit(y[0])
    assert y[1] == float.fromhex('0x1.62e42fefa39efp-1')            # ln 2, correctly rounded
    assert np.all(np.diff(y) >= 0) and y[2] == y[3]           # log(2^53) = log(2^53 + 1) in float64
    assert log1p_float64(np.float64(3.0)).shape == ()


# ------------------------------------------------------------------ (a) total_counts= of the engine
@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_explicit_total_counts_bit_identical_to_the_array(accelerator):
    counts = counts_matrix()
    total = counts.sum(1)
    x = normalized(counts)
    names = names_of(x.shape[1])
    kw = dict(accelerator=accelerator, density='gaussian', tau=2, history=2)
    for given in (total, total.astype(np.float32), total.tolist(), total.astype(np.uint32)):
        engine = _TransferEntropyEngine(x, names, sources=names[::4], layout='samples_first', total_counts=given)
        ref = engine.compute(conditions={NAME: explicit(total)}, **kw)
        for form in (NAME, {NAME: 'auto'}, {NAME: NAME}, [NAME]):
            res = engine.compute(conditions=form, **kw)
            assert res.condition_names == [NAME] and res.condition_sources == {NAME: 'total_counts= of the engine'}
            assert outputs(res) == outputs(ref)
        assert ref.condition_sources is None


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_combined_with_other_conditions(accelerator):
    counts = counts_matrix(seed=1)
    total = counts.sum(1)
    x = normalized(counts)
    names = names_of(x.shape[1])
    cycle = np.random.default_rng(3).normal(size=(2, x.shape[0]))
    engine = _TransferEntropyEngine(x, names, sources=names[::3], layout='samples_first', total_counts=total)
    kw = dict(accelerator=accelerator, density='gaussian', tau=1, history=2)
    ref = engine.compute(conditions={NAME: explicit(total), 'cycle': cycle[0]}, **kw)
    res = engine.compute(conditions={NAME: 'auto', 'cycle': cycle[0]}, **kw)
    assert res.condition_names == [NAME, 'cycle'] and outputs(res) == outputs(ref)
    rows = np.vstack([explicit(total), cycle])
    ref2 = engine.compute(conditions=rows, **kw)
    res2 = engine.compute(conditions=[NAME, cycle], **kw)               # (m, T) rows as one item
    assert res2.condition_names == [NAME, 'condition_1', 'condition_2'] and outputs(res2) == outputs(ref2)
    res3 = engine.compute(conditions=[NAME, cycle[0], cycle[1].reshape(-1, 1)], **kw)
    assert outputs(res3) == outputs(ref2)
    res4 = engine.compute(conditions=(cycle[0], NAME), **kw)
    ref4 = engine.compute(conditions=np.vstack([cycle[0], explicit(total)]), **kw)
    assert res4.condition_names == ['condition_0', NAME] and outputs(res4) == outputs(ref4)


def test_explicit_total_counts_forms_and_errors():
    counts = counts_matrix(n_cells=120)
    total = counts.sum(1)
    x = normalized(counts)
    names = names_of(x.shape[1])
    cube = x.reshape(6, 20, -1)
    engine = _TransferEntropyEngine(cube, names, total_counts=total.reshape(6, 20))
    assert np.array_equal(engine._sample_total_counts()[0], total.astype(np.float64))
    engine = _TransferEntropyEngine(cube, names, total_counts=total)
    assert np.array_equal(engine._sample_total_counts()[0], total.astype(np.float64))
    pieces = [x[:50], x[50:90], x[90:]]
    engine = _TransferEntropyEngine(pieces, names, total_counts=[total[:50], total[50:90], total[90:]])
    assert np.array_equal(engine._sample_total_counts()[0], total.astype(np.float64))
    with pytest.raises(ValueError, match='match none'):
        _TransferEntropyEngine(x, names, layout='samples_first', total_counts=total[:-1])
    with pytest.raises(ValueError, match='negative'):
        _TransferEntropyEngine(x, names, layout='samples_first', total_counts=-np.ones(120))
    with pytest.raises(ValueError, match='NaN'):
        _TransferEntropyEngine(x, names, layout='samples_first', total_counts=np.full(120, np.nan))
    with pytest.raises(ValueError, match='one value per sample'):
        _TransferEntropyEngine(x, names, layout='samples_first', total_counts=np.ones((2, 120)))
    with pytest.raises(TypeError, match='one value per sample'):
        _TransferEntropyEngine(x, names, layout='samples_first', total_counts='auto')
    with pytest.raises(TypeError, match='True or False'):
        _TransferEntropyEngine(x, names, layout='samples_first', total_counts_over_given_genes='yes')


# ------------------------------------------------------------------ (c) the engine data, (d) errors
LAYOUTS = ['variables_first', 'samples_first', 'segments_first', 'list']


def layout_data(counts, layout):
    """The engine data of a layout and the sample order of its total counts (the rows of counts, cells x genes)."""
    if layout == 'variables_first':
        return np.ascontiguousarray(counts.T), dict(layout=layout)
    if layout == 'samples_first':
        return counts, dict(layout=layout)
    if layout == 'segments_first':
        return counts.reshape(8, -1, counts.shape[1]), dict(layout='auto')
    return [counts[:70], counts[70:150], counts[150:]], dict()


@pytest.mark.parametrize('layout', LAYOUTS)
def test_engine_counts_with_a_warning_unless_flagged(layout):
    counts = counts_matrix()
    names = names_of(counts.shape[1])
    data, kw = layout_data(counts.astype(np.float32), layout)
    ref_engine = _TransferEntropyEngine(data, names, **kw)
    ref = ref_engine.compute(accelerator='cpu', density='gaussian', conditions={NAME: explicit(counts.sum(1))})
    engine = _TransferEntropyEngine(data, names, **kw)
    with pytest.warns(UserWarning, match='cover only the 40 genes given to the engine'):
        res = engine.compute(accelerator='cpu', density='gaussian', conditions=NAME)
    assert outputs(res) == outputs(ref)
    assert res.condition_sources == {NAME: 'sums over the 40 variables of the engine data'}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        engine = _TransferEntropyEngine(data, names, total_counts_over_given_genes=True, **kw)
        res = engine.compute(accelerator='cpu', density='gaussian', conditions=NAME)
        res = engine.compute(accelerator='cpu', density='gaussian', conditions=NAME)    # found once, kept
    assert outputs(res) == outputs(ref)


@pytest.mark.parametrize('layout', LAYOUTS)
def test_normalized_data_without_counts_raises(layout):
    counts = counts_matrix()
    data, kw = layout_data(normalized(counts), layout)
    engine = _TransferEntropyEngine(data, names_of(counts.shape[1]), **kw)
    with pytest.raises(ValueError) as error:
        engine.compute(accelerator='cpu', density='gaussian', conditions=NAME)
    message = str(error.value)
    for part in ('raw counts', 'not integers', 'total_counts=', "adata.obs['total_counts']", 'nCount_RNA',
                 "adata.layers['counts']", 'tnx.log_total_counts(raw_counts, axis=1)'):
        assert part in message, part


def test_name_errors():
    counts = counts_matrix()
    engine = _TransferEntropyEngine(counts.astype(np.float32), names_of(40), layout='samples_first',
                                       total_counts=counts.sum(1))
    kw = dict(accelerator='cpu', density='gaussian')
    with pytest.raises(ValueError, match='unknown condition name'):
        engine.compute(conditions='total_counts', **kw)
    with pytest.raises(ValueError, match='unknown condition name'):
        engine.compute(conditions=[NAME, 'cycle'], **kw)
    with pytest.raises(ValueError, match="values of the entry 'log_total_counts' only"):
        engine.compute(conditions={'depth': 'auto'}, **kw)
    with pytest.raises(ValueError, match="values of the entry 'log_total_counts' only"):
        engine.compute(conditions={NAME: 'yes'}, **kw)
    with pytest.raises(ValueError, match='more than once'):
        engine.compute(conditions=[NAME, NAME], **kw)
    by_genes = _TransferEntropyEngine(counts.T.astype(np.float32), names_of(40), total_counts=counts.sum(1))
    with pytest.raises(ValueError, match="apply only to density='gaussian'"):
        by_genes.compute(accelerator='cpu', conditions=NAME)


# ------------------------------------------------------------------ (b) AnnData
def make_adata(counts, *, obs=(), layer=False, raw=None, x='normalized'):
    anndata = pytest.importorskip('anndata')
    import pandas as pd
    X = normalized(counts) if x == 'normalized' else counts.astype(np.float32)
    adata = anndata.AnnData(X=X, obs=pd.DataFrame(index=[f'c{i}' for i in range(counts.shape[0])]),
                            var=pd.DataFrame(index=names_of(counts.shape[1])))
    total = counts.sum(1)
    if 'total_counts' in obs:
        adata.obs['total_counts'] = total.astype(np.float32)
    if 'nCount_RNA' in obs:
        adata.obs['nCount_RNA'] = total.astype(np.float64)
    if layer:
        adata.layers['counts'] = sp.csr_matrix(counts.astype(np.float32))
    if raw is not None:
        adata.raw = raw
    return adata


def raw_with_more_genes(counts, extra):
    anndata = pytest.importorskip('anndata')
    import pandas as pd
    full = np.hstack([counts, extra])
    return anndata.AnnData(X=sp.csr_matrix(full.astype(np.float32)),
                           obs=pd.DataFrame(index=[f'c{i}' for i in range(counts.shape[0])]),
                           var=pd.DataFrame(index=names_of(full.shape[1])))


def test_anndata_source_order():
    counts = counts_matrix(n_cells=150)
    extra = np.random.default_rng(9).poisson(1.0, size=(150, 25))
    total = counts.sum(1)
    full = total + extra.sum(1)
    kw = dict(accelerator='cpu', density='gaussian')
    cases = [
        (dict(obs=('total_counts', 'nCount_RNA'), layer=True), total.astype(np.float32), "adata.obs['total_counts']"),
        (dict(obs=('nCount_RNA',), layer=True), total, "adata.obs['nCount_RNA']"),
        (dict(layer=True, raw=raw_with_more_genes(counts, extra)), total,
         "row sums of adata.layers['counts'] (40 genes)"),
        (dict(raw=raw_with_more_genes(counts, extra)), full, "row sums of adata.raw.X (65 genes)"),
        (dict(x='counts'), total, 'row sums of adata.X (40 genes)'),
    ]
    for options, values, source in cases:
        adata = make_adata(counts, **options)
        engine = _TransferEntropyEngine(adata, total_counts_over_given_genes=True)
        assert engine._layout == 'samples_first' and list(engine.variable_names) == list(adata.var_names)
        ref = engine.compute(conditions={NAME: explicit(values)}, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            res = engine.compute(conditions=NAME, **kw)
        assert res.condition_sources == {NAME: source}, source
        assert outputs(res) == outputs(ref), source
        assert engine._anndata is None                  # the values are kept, the AnnData is released


def test_anndata_warnings_skips_and_errors():
    counts = counts_matrix(n_cells=150)
    kw = dict(accelerator='cpu', density='gaussian', conditions=NAME)
    with pytest.warns(UserWarning, match="row sums of adata.layers\\['counts'\\] \\(40 genes\\) cover only"):
        _TransferEntropyEngine(make_adata(counts, layer=True)).compute(**kw)
    with warnings.catch_warnings():                 # raw.X with more genes than the engine: no warning
        warnings.simplefilter('error')
        extra = np.ones((150, 3), dtype=np.int64)
        _TransferEntropyEngine(make_adata(counts, raw=raw_with_more_genes(counts, extra))).compute(**kw)
    adata = make_adata(counts, raw=raw_with_more_genes(counts, np.ones((150, 3), dtype=np.int64)))
    adata.layers['counts'] = normalized(counts)     # not counts: skipped with a warning, raw.X is used
    with pytest.warns(UserWarning, match="adata.layers\\['counts'\\] is not raw counts"):
        res = _TransferEntropyEngine(adata).compute(**kw)
    assert res.condition_sources == {NAME: 'row sums of adata.raw.X (43 genes)'}
    with pytest.raises(ValueError) as error:
        _TransferEntropyEngine(make_adata(counts)).compute(**kw)
    message = str(error.value)
    assert "neither 'total_counts' nor 'nCount_RNA'" in message and 'adata.raw is None' in message
    assert 'adata.X: it holds values that are not integers' in message and 'total_counts=' in message
    bad = make_adata(counts, obs=('total_counts',))
    bad.obs['total_counts'] = -1.0
    with pytest.raises(ValueError, match="adata.obs\\['total_counts'\\] holds negative values"):
        _TransferEntropyEngine(bad).compute(**kw)
    # total_counts= of the engine comes first
    res = _TransferEntropyEngine(make_adata(counts, obs=('total_counts',)), total_counts=np.ones(150)).compute(**kw)
    assert res.condition_sources == {NAME: 'total_counts= of the engine'}


def test_anndata_input_forms():
    counts = counts_matrix(n_cells=150)
    adata = make_adata(counts, obs=('total_counts',))
    dense = _TransferEntropyEngine(adata)
    adata_sparse = make_adata(counts, obs=('total_counts',))
    adata_sparse.X = sp.csr_matrix(adata_sparse.X)
    sparse = _TransferEntropyEngine(adata_sparse)
    kw = dict(accelerator='cpu', density='gaussian', conditions=NAME)
    assert outputs(dense.compute(**kw)) == outputs(sparse.compute(**kw))
    by_genes = _TransferEntropyEngine(adata, layout='variables_first')
    assert by_genes._layout == 'variables_first' and by_genes._data.shape == (40, 150)
    assert outputs(by_genes.compute(**kw)) == outputs(dense.compute(**kw))
    assert by_genes.compute(accelerator='cpu').matrix.shape == (40, 40)        # histogram TE on the genes
    named = _TransferEntropyEngine(adata, names_of(40)[::-1].copy())
    assert named.variable_names[0] == 'g39'
    with pytest.raises(ValueError, match="an AnnData takes layout"):
        _TransferEntropyEngine(adata, layout='segments_first')


# ------------------------------------------------------------------ alignment
def test_load_scrna_aligns_total_counts_with_the_cells():
    """Cells given in a shuffled order, two branches and tied pseudotimes: the total counts follow the columns."""
    rng = np.random.default_rng(4)
    counts = counts_matrix(seed=4, n_cells=400, n_genes=30)        # cells in time order
    pseudotime = np.sort(rng.uniform(0, 1, size=400)).astype(np.float32)
    pseudotime[100:110] = pseudotime[100]                           # ties keep the input order (stable sort)
    branch = rng.integers(1, 3, size=400)
    total = counts.sum(1)
    shuffle = rng.permutation(400)
    names = names_of(30)
    scrna = tnx.load_scrna(np.ascontiguousarray(counts.T[:, shuffle]).astype(np.float32), pseudotime[shuffle],
                           branch[shuffle], gene_names=names, total_counts=total[shuffle])
    assert scrna.total_counts.dtype == np.int64
    # every column keeps its own total: the counts of all genes here are the rows of the expression
    assert np.array_equal(scrna.data.astype(np.int64).sum(0), scrna.total_counts)
    keep = branch[shuffle] == 1
    order = np.argsort(pseudotime[shuffle][keep], kind='stable')
    assert np.array_equal(scrna.total_counts, total[shuffle][keep][order])
    # the engine on the aligned data gives the bits of the explicit array in the same order
    x = normalized(counts.T[:, shuffle][:, keep][:, order].T.copy()).T.copy()
    engine = _TransferEntropyEngine(x, names, total_counts=scrna.total_counts)
    ref = engine.compute(accelerator='cpu', density='gaussian', conditions=explicit(total[shuffle][keep][order]))
    res = engine.compute(accelerator='cpu', density='gaussian', conditions=NAME)
    assert outputs(res) == outputs(ref)
    floats = tnx.load_scrna(counts.T[:, shuffle].astype(np.float32), pseudotime[shuffle], branch[shuffle],
                            gene_names=names, total_counts=total[shuffle].astype(np.float32))
    assert floats.total_counts.dtype == np.float64 and np.array_equal(floats.total_counts, scrna.total_counts)
    assert tnx.load_scrna(counts.T.astype(np.float32), pseudotime, branch, gene_names=names).total_counts is None
    with pytest.raises(ValueError, match='one value for each of the 400 cells'):
        tnx.load_scrna(counts.T.astype(np.float32), pseudotime, branch, gene_names=names, total_counts=total[:-1])


def test_load_scrna_total_counts_from_a_file(tmp_path):
    counts = counts_matrix(seed=2, n_cells=50, n_genes=10)
    pseudotime = np.linspace(1, 0, 50).astype(np.float32)          # reversed order
    branch = np.ones(50, dtype=np.int32)
    path = tmp_path / 'total_counts.txt'
    np.savetxt(path, counts.sum(1), fmt='%d')
    scrna = tnx.load_scrna(counts.T.astype(np.float32), pseudotime, branch, gene_names=names_of(10),
                           total_counts=str(path))
    assert np.array_equal(scrna.total_counts, counts.sum(1)[::-1])


def test_anndata_sorted_by_pseudotime_keeps_obs_aligned():
    counts = counts_matrix(seed=6, n_cells=200)
    rng = np.random.default_rng(6)
    shuffle = rng.permutation(200)
    adata = make_adata(counts[shuffle], obs=('total_counts',))
    time = shuffle                                                # the time of each shuffled cell
    ordered = adata[np.argsort(time, kind='stable')].copy()
    res = _TransferEntropyEngine(ordered).compute(accelerator='cpu', density='gaussian', conditions=NAME,
                                                     tau=2)
    ref = _TransferEntropyEngine(normalized(counts), names_of(40), layout='samples_first').compute(
        accelerator='cpu', density='gaussian', conditions=explicit(counts.sum(1).astype(np.float32)), tau=2)
    assert outputs(res) == outputs(ref)


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_segment_layouts_follow_the_sample_order(accelerator):
    counts = counts_matrix(seed=7, n_cells=12 * 30)
    total = counts.sum(1)
    x = normalized(counts)
    names = names_of(40)
    kw = dict(accelerator=accelerator, density='gaussian', tau=2, history=2)
    ids = np.repeat([f'cell{i}' for i in range(12)], 30)
    ref = _TransferEntropyEngine(x, names, sources=names[::2], layout='samples_first').compute(
        segment_ids=ids, conditions=explicit(total), **kw)
    forms = [
        (_TransferEntropyEngine(x, names, sources=names[::2], layout='samples_first', total_counts=total),
         dict(segment_ids=ids)),
        (_TransferEntropyEngine(np.ascontiguousarray(x.T), names, sources=names[::2], total_counts=total),
         dict(segments=np.arange(0, 360, 30))),
        (_TransferEntropyEngine(x.reshape(12, 30, 40), names, sources=names[::2],
                                   total_counts=total.reshape(12, 30)), {}),
        (_TransferEntropyEngine(np.split(x, 12), names, sources=names[::2],
                                   total_counts=np.split(total, 12)), {}),
    ]
    for engine, extra in forms:
        res = engine.compute(conditions=NAME, **extra, **kw)
        assert outputs(res) == outputs(ref)
    # the segments of the list layout combined with per-series conditions
    cycle = np.random.default_rng(1).normal(size=360)
    ref2 = _TransferEntropyEngine(x, names, sources=names[::2], layout='samples_first').compute(
        segment_ids=ids, conditions=np.vstack([explicit(total), cycle]), **kw)
    res2 = forms[3][0].compute(conditions=[NAME, np.split(cycle, 12)], **kw)
    assert outputs(res2) == outputs(ref2)


# ------------------------------------------------------------------ infer_network and POINT
@pytest.mark.cuda
def test_infer_network_gaussian_with_log_total_counts():
    counts = counts_matrix(seed=8, n_cells=600, n_genes=48)
    total = counts.sum(1)
    x = np.ascontiguousarray(normalized(counts).T)
    engine = _TransferEntropyEngine(x, names_of(48), total_counts=total)
    ref = engine.infer_network('fdr', density='gaussian', devices=0, outputs=('edges', 'te'),
                               conditions=explicit(total))
    net = engine.infer_network('fdr', density='gaussian', devices=0, outputs=('edges', 'te'), conditions=NAME)
    assert net.plan['condition_sources'] == {NAME: 'total_counts= of the engine'}
    assert outputs(net.te_result) == outputs(ref.te_result)
    assert np.array_equal(net.grn.pairs, ref.grn.pairs) and np.asarray(net.grn.edge_scores).tobytes() == np.asarray(ref.grn.edge_scores).tobytes()


@pytest.mark.cuda
def test_point_conditions_with_log_total_counts():
    counts = counts_matrix(seed=9, n_cells=400, n_genes=12)
    total = counts.sum(1)
    x = np.ascontiguousarray(normalized(counts).T)
    engine = _TransferEntropyEngine(x, names_of(12), total_counts=total)
    kw = dict(devices=0, n_surrogates=20, seed=1)
    ref = engine.infer_network('point', conditions=explicit(total)[None, :], **kw)
    res = engine.infer_network('point', conditions=NAME, **kw)
    assert res.plan['condition_sources'] == {NAME: 'total_counts= of the engine'}
    assert res.point.network == ref.point.network and res.point.steps == ref.point.steps
