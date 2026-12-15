"""The floating-point sums of TENEX do not depend on the installed NumPy version.

np.add.reduce of a contiguous float32 or float64 vector of more than 8,192 values adds blocks of 8,192 values one
after the other on NumPy 2.2 and earlier, and sums the whole vector as one pairwise tree on NumPy 2.3 and later
(tests/pairwise_reference.py writes both orders out with elementwise operations only). TENEX sums in the order of the
whole tree on every version (tenex._pairwise_sum), the order of its native code. The tests below run on every NumPy
version and give the same bits there. The comparisons with np.add.reduce, values.mean() and values.std() themselves
run on NumPy 2.3 and later only (numpy_whole), those with the blocked order of NumPy 2.2 and earlier only
(numpy_blocked)."""
import numpy as np
import pytest
import torch

from pairwise_reference import reference_blocked_sum
from pairwise_reference import reference_moments
from pairwise_reference import reference_pairwise_sum

import tenex.inference as inference
import tenex.inference.fdr as fdr_module
from tenex import fasttenet_discretizer
from tenex._pairwise_sum import PAIRWISE_BLOCK
from tenex._pairwise_sum import pairwise_moments
from tenex._pairwise_sum import pairwise_sum
from tenex._pairwise_sum import row_pairwise_sums
from tenex.inference import surrogate_testing
from tenex.inference import trace as trace_module
from tenex.inference.fdr import FDRMethod

_NUMPY = tuple(int(part) for part in np.__version__.split(".")[:2])
numpy_whole = pytest.mark.skipif(_NUMPY < (2, 3), reason="np.add.reduce sums a vector of more than 8,192 values "
                                 "as one pairwise tree from NumPy 2.3 on")
numpy_blocked = pytest.mark.skipif(_NUMPY >= (2, 3), reason="np.add.reduce sums blocks of 8,192 values one after "
                                   "the other up to NumPy 2.2")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

COUNTS = [0, 1, 7, 8, 127, 128, 129, 1000, 8192, 8193, 16391, 100_003, 1_000_003]
DTYPES = [np.float32, np.float64]


def _values(count, dtype):
    rng = np.random.default_rng(count)
    return (rng.standard_normal(count) * 10.0 ** rng.integers(-2, 8, count) + 0.25).astype(dtype)


def _bits(value):
    return np.asarray(value).tobytes()


def _square(part):
    return part * part


def test_the_two_orders_differ_on_the_inputs():
    """The vectors of more than 8,192 values below give other bits in the blocked order of NumPy 2.2, so the tests
    of the whole order tell the two apart."""
    for dtype in DTYPES:
        v = _values(1_000_003, dtype)
        assert _bits(reference_pairwise_sum(v)) != _bits(reference_blocked_sum(v))
        assert any(_bits(m) != _bits(b) for m, b in zip(reference_moments(v),
                                                         reference_moments(v, reference_blocked_sum)))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("count", COUNTS)
def test_pairwise_sum_is_the_whole_tree(count, dtype):
    v = _values(count, dtype)
    total = pairwise_sum(v)
    assert total.dtype == dtype
    assert _bits(total) == _bits(reference_pairwise_sum(v))
    assert _bits(pairwise_sum(v, _square)) == _bits(reference_pairwise_sum(v * v))
    assert _bits(pairwise_sum(v[::3])) == _bits(reference_pairwise_sum(v[::3]))
    if count:
        mean, std = pairwise_moments(v)
        assert mean.dtype == std.dtype == dtype
        assert _bits((mean, std)) == _bits(reference_moments(v))


def test_row_pairwise_sums_sum_each_row():
    rng = np.random.default_rng(5)
    for dtype in DTYPES:
        m = (rng.standard_normal((5, 3 * PAIRWISE_BLOCK + 17)) + 0.5).astype(dtype)
        got = row_pairwise_sums(m)
        assert got.dtype == dtype and got.shape == (5,)
        assert _bits(got) == _bits(np.array([reference_pairwise_sum(row) for row in m], dtype=dtype))


@numpy_whole
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("count", COUNTS[1:])
def test_pairwise_sum_is_numpy_add_reduce(count, dtype):
    """From NumPy 2.3 on, np.add.reduce, mean() and std() of a contiguous vector are the definition."""
    v = _values(count, dtype)
    assert _bits(pairwise_sum(v)) == _bits(np.add.reduce(v))
    assert _bits(pairwise_moments(v)) == _bits((v.mean(), v.std()))
    m = v[:count - count % 4].reshape(4, -1)
    assert _bits(row_pairwise_sums(m)) == _bits(np.add.reduce(m, axis=1))


@numpy_blocked
@pytest.mark.parametrize("dtype", DTYPES)
def test_numpy_before_2_3_sums_blocks_of_8192_values(dtype):
    """Up to NumPy 2.2, np.add.reduce adds blocks of 8,192 values one after the other: other bits than pairwise_sum
    on these inputs."""
    v = _values(1_000_003, dtype)
    assert _bits(np.add.reduce(v)) == _bits(reference_blocked_sum(v))
    assert _bits(pairwise_sum(v)) != _bits(np.add.reduce(v))


def _matrix(n=300, seed=3):
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 0.05, size=(n, n)).astype(np.float32)


def _moments_seen(monkeypatch, module):
    """The (count, mean, standard deviation) that the FDR rule of ``module`` tests with _float32_moments_trusted."""
    seen = []
    trusted = inference._float32_moments_trusted

    def spy(count, mean, std):
        seen.append((count, mean, std))
        return trusted(count, mean, std)
    monkeypatch.setattr(module, "_float32_moments_trusted", spy)
    return seen


def test_fdr_select_cpu_takes_the_pairwise_moments(monkeypatch):
    """fdr_select_cpu standardizes with the moments of the whole tree (other bits than the blocked order here) and
    selects the pairs of the native CPU route."""
    m = _matrix()
    v = inference.pair_values(m, None)
    mean, std = reference_moments(v)
    assert _bits((mean, std)) != _bits(reference_moments(v, reference_blocked_sum))
    assert inference._float32_moments_trusted(len(v), mean, std)
    seen = _moments_seen(monkeypatch, inference)
    for fdr in (0.01, 0.2):
        got = inference.fdr_select_cpu(v, fdr)
        assert _bits(seen[-1][1:]) == _bits((mean, std))
        np.testing.assert_array_equal(got, inference._zscore_select((v - mean) / std, len(v), fdr))
        np.testing.assert_array_equal(got, inference.fdr_select_native_cpu(m, None, fdr))


def test_float64_block_sums_are_pairwise():
    """The float64 moments (float32 moments not trusted) sum each block of 2^20 values as one pairwise tree."""
    rng = np.random.default_rng(11)
    count = inference._FLOAT64_BLOCK + 50_001
    v = (np.float32(5000.0) + (rng.standard_normal(count) * 10.0 ** rng.integers(-3, 3, count)).astype(np.float32))
    v = v.astype(np.float32)
    pivot, center = float(v[0]), 0.123456789
    for squared in (False, True):
        sums = list(inference._host_block_sums(lambda a, b: v[a:b], count)(pivot, center, squared))
        blocks = []
        for a in range(0, count, inference._FLOAT64_BLOCK):
            d = v[a:a + inference._FLOAT64_BLOCK].astype(np.float64) - pivot
            blocks.append((d - center) * (d - center) if squared else d)
        if squared:
            assert _bits(reference_pairwise_sum(blocks[0])) != _bits(reference_blocked_sum(blocks[0]))
        assert _bits(sums) == _bits([reference_pairwise_sum(b) for b in blocks])


@pytest.mark.parametrize("step", [128, 1000, 8192, 50_000, 1 << 30])
def test_host_pairwise_sum_reads_in_parts(step):
    """_host_pairwise_sum gives the whole tree for every part size it reads (the chunked host route of the FDR rule
    with +inf values)."""
    v = _values(300_007, np.float32)
    got = fdr_module._host_pairwise_sum(lambda a, b: v[a:b], v.size, step)
    assert _bits(got) == _bits(reference_pairwise_sum(v))
    got = fdr_module._host_pairwise_sum(lambda a, b: v[a:b], v.size, step, _square)
    assert _bits(got) == _bits(reference_pairwise_sum(v * v))


def _infinite_case():
    m = _matrix(200, 5)
    m[0, 1] = np.inf
    m[7, 3] = np.inf
    return m, np.array([f"g{i}" for i in range(m.shape[0])])


def _fdr_edges(matrix, names, device):
    r = FDRMethod().infer(matrix, names, device, fdr=0.05, dpi_trim=False)
    return np.asarray(r.pairs), np.asarray(r.edge_scores)


def test_fdr_with_infinite_values_takes_the_pairwise_moments(monkeypatch):
    """The FDR rule over the finite values (pairs with +inf): the whole host arrays and the chunked host route take
    the moments of the whole tree (other bits than the blocked order here) and select the same edges."""
    m, names = _infinite_case()
    finite = inference.pair_values(m, None)
    finite = finite[np.isfinite(finite)]
    expected = reference_moments(finite)
    assert _bits(expected) != _bits(reference_moments(finite, reference_blocked_sum))
    cpu = torch.device("cpu")
    seen = _moments_seen(monkeypatch, fdr_module)
    whole = _fdr_edges(m, names, cpu)
    assert _bits(seen[-1][1:]) == _bits(expected)
    with monkeypatch.context() as patch:
        patch.setattr(fdr_module, "_infinite_host_fits", lambda count: False)
        chunks = _fdr_edges(m, names, cpu)
    assert _bits(seen[-1][1:]) == _bits(expected)
    for a, b in zip(whole, chunks):
        assert _bits(a) == _bits(b)


@cuda
def test_fdr_with_infinite_values_on_the_gpu_selects_the_host_edges():
    m, names = _infinite_case()
    host = _fdr_edges(m, names, torch.device("cpu"))
    gpu = _fdr_edges(torch.from_numpy(m).cuda(), names, torch.device("cuda:0"))
    for a, b in zip(host, gpu):
        assert _bits(a) == _bits(b)


def test_trace_cutoff_takes_the_pairwise_moments():
    """mean + z std of the drawn TE values (another cutoff in the blocked order here)."""
    drawn = np.random.default_rng(3).gamma(2.0, 0.05, size=50_000).astype(np.float32)
    mean, std = reference_moments(drawn)
    blocked_mean, blocked_std = reference_moments(drawn, reference_blocked_sum)
    assert float(mean + 2.0 * std) != float(blocked_mean + 2.0 * blocked_std)
    assert trace_module._cutoff(drawn, 2.0) == float(mean + 2.0 * std)


def test_trace_entropy_of_many_states_is_pairwise():
    """-(sum of p log2 p) over more than 8,192 distinct states: the terms summed as one pairwise tree."""
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 150, size=(2, 30_000))
    keys = a.astype(np.int64) * 150 + b
    counts = np.unique(keys, return_counts=True)[1]
    assert counts.size > PAIRWISE_BLOCK
    p = counts / keys.size
    terms = p * np.log2(p)
    assert _bits(reference_pairwise_sum(terms)) != _bits(reference_blocked_sum(terms))
    assert trace_module._entropy_of_keys(keys, [a, b]) == -float(reference_pairwise_sum(terms))


def test_trace_python_and_native_cpu_agree_on_many_states(hooks):
    """compute_out_te_cpu / compute_in_te_cpu and the native CPU TRACE (float64 values before the float32 rounding)
    on more than 8,192 distinct states, with the entropy terms of NumPy's log2 (hook cpu_math="numpy")."""
    hooks(cpu_math="numpy")
    rng = np.random.default_rng(8)
    n, T, tau = 6, 30_000, 1
    bins = rng.integers(0, 60, size=(n, T)).astype(np.int32)
    te = (rng.random((n, n)) ** 3).astype(np.float32)
    cutoff = 0.0
    src, tgt, _, out_te, in_te = trace_module._cpu_trace_module().trace_cpu(
        torch.from_numpy(te), torch.from_numpy(bins), cutoff, tau,
        torch.from_numpy(trace_module._entropy_terms(T - tau)))
    src, tgt = src.numpy(), tgt.numpy()
    with np.errstate(over="ignore"):
        for i in range(n):
            targets = np.sort(tgt[src == i])
            sources = src[tgt == i]
            assert len(targets) >= 2
            assert _bits(np.float64(trace_module.compute_out_te_cpu(bins, i, targets, tau=tau))) == \
                _bits(out_te[i].numpy())
            assert _bits(np.float64(trace_module.compute_in_te_cpu(bins, i, sources, tau=tau))) == \
                _bits(in_te[i].numpy())


def _sequential_moments(rows):
    """float32 mean and variance (ddof 1) of each row with the values added one after the other."""
    count = rows.shape[1]
    means = (np.cumsum(rows, axis=1)[:, -1].astype(np.float64) / count).astype(np.float32)
    deviations = rows - means[:, None]
    squares = np.cumsum(deviations * deviations, axis=1)[:, -1]
    return means, (squares.astype(np.float64) / (count - 1)).astype(np.float32)


def test_discretizer_statistics_of_one_gene_are_sequential():
    """The row statistics of the MATE discretizers add the values of a row one after the other (the F-contiguous
    matrix of FastTENET, csrc/numpy_discretizer.h), for one gene as for several."""
    rng = np.random.default_rng(6)
    rows = np.asfortranarray(rng.lognormal(0.0, 1.0, size=(3, 50_001)).astype(np.float32))
    means, variances = fasttenet_discretizer._sequential_row_moments(rows)
    expected = _sequential_moments(np.ascontiguousarray(rows))
    assert _bits((means, variances)) == _bits(expected)
    for g in range(3):
        one = np.asfortranarray(rows[g:g + 1])
        got = fasttenet_discretizer._sequential_row_moments(one)
        assert _bits(got) == _bits((means[g:g + 1], variances[g:g + 1]))
        assert _bits(fasttenet_discretizer._statistics(one)) == \
            _bits(tuple(s[g:g + 1] for s in fasttenet_discretizer._statistics(rows)))
        for method in ("fsbw-l", "fsbw", "fsbn", "fsbq"):
            alone = fasttenet_discretizer.discretize(one, method)
            together = fasttenet_discretizer.discretize(rows, method)
            assert np.array_equal(alone[0][0], together[0][g]) and np.array_equal(alone[1][0], together[1][g])


def test_surrogate_error_bound_entropies_are_pairwise(monkeypatch):
    """The entropies of the TE error bound of the surrogate test (more than 8,192 occupied cells) are the sums of the
    whole tree."""
    rng = np.random.default_rng(9)
    bins = rng.integers(0, 200, size=(3, 40_000, 1)).astype(np.int32)
    got = surrogate_testing._te_error_bounds(bins, np.full(3, 200), 1, "CPU-Kernel", 200)
    monkeypatch.setattr(surrogate_testing, "pairwise_sum", reference_pairwise_sum)
    assert _bits(got) == _bits(surrogate_testing._te_error_bounds(bins, np.full(3, 200), 1, "CPU-Kernel", 200))


@cuda
def test_gaussian_path_probe_scale_is_pairwise(monkeypatch):
    """The error scale of the probe of the Gaussian GEMM paths (rows of 16,384 squares) takes the row sums of the
    whole tree."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths
    module = gaussian_te._module(True)
    paths = ["dgemm", "sgemm"]
    got = gaussian_te_paths.probe_paths(module, 0, paths)
    monkeypatch.setattr(gaussian_te_paths, "row_pairwise_sums",
                        lambda m: np.array([reference_pairwise_sum(row) for row in m]))
    again = gaussian_te_paths.probe_paths(module, 0, paths)
    assert all("error" in got[p] for p in paths)
    assert [got[p]["error"] for p in paths] == [again[p]["error"] for p in paths]
