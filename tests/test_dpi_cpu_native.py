"""DPI of the FDR method on the CPU in the native CPU extension: the edges of the PyTorch evaluation."""
import numpy as np
import pytest
import torch

from tenex import _hooks
from tenex.inference import fdr as fdr_module


def _edges(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 70))
    mask = rng.random((n, n)) < float(rng.choice([0.02, 0.1, 0.3, 0.8]))
    np.fill_diagonal(mask, False)
    src, tgt = np.nonzero(mask)
    order = rng.permutation(len(src))
    pairs = np.stack([src, tgt], 1)[order].astype(np.int64)
    values = (rng.random(len(src)) ** 2 + 1e-6).astype(np.float32)
    if seed % 3 == 0:                                        # ties
        values = (np.round(values * 8) / 8 + np.float32(1 / 64)).astype(np.float32)
    return n, pairs, values, np.array([f"g{i}" for i in range(n)])


def _key(grn):
    return (np.asarray(grn.source).tolist(), np.asarray(grn.target).tolist(),
            np.asarray(grn.edge_scores, np.float32).tobytes())


def _trim(path, n, names, pairs, values, batch_size, threshold):
    """_trim_sparse on the CPU through the native extension or, with the test hook fdr_dpi='torch', PyTorch."""
    with _hooks.override(fdr_dpi='torch' if path == 'torch' else None):
        return fdr_module._trim_sparse(n, names, pairs, values, torch.device('cpu'), batch_size, threshold)


def _rule(n, pairs, values, threshold):
    """The rule of _trim evaluated directly: keep i -> j when v >= fl(max(0, max_k min(TE(i -> k), TE(k -> j))) +
    t), the edges in row-major order."""
    M = np.zeros((n, n), np.float32)
    M[pairs[:, 0], pairs[:, 1]] = values
    kept = []
    for (i, j), v in sorted(zip(map(tuple, pairs.tolist()), values.tolist())):
        best = np.float32(max([0.0] + [min(M[i, k], M[k, j]) for k in range(n) if M[i, k] > 0 and M[k].any()]))
        bound = np.float32(best + np.float32(threshold)) if threshold != 0.0 else best
        if np.float32(v) >= bound:
            kept.append((i, j))
    return kept


@pytest.mark.parametrize('seed', range(40))
@pytest.mark.parametrize('threshold', [0.0, -0.05, 0.05, 0.3])
def test_native_cpu_dpi_equals_torch(seed, threshold):
    n, pairs, values, names = _edges(seed)                 # a seed without edges checks the empty edge list
    native = _key(_trim('native', n, names, pairs, values, 512, threshold))
    for batch_size in (512, 7):
        assert _key(_trim('torch', n, names, pairs, values, batch_size, threshold)) == native


@pytest.mark.parametrize('seed', range(12))
@pytest.mark.parametrize('threshold', [0.0, 0.05, 0.3])
def test_native_cpu_dpi_follows_the_rule(seed, threshold):
    n, pairs, values, names = _edges(seed)                 # a seed without edges checks the empty edge list
    grn = _trim('native', n, names, pairs, values, 512, threshold)
    index = {name: i for i, name in enumerate(names)}
    got = [(index[s], index[t]) for s, t in zip(grn.source, grn.target)]
    assert got == _rule(n, pairs, values, threshold)


def test_batches_without_mediators_apply_the_threshold():
    """A batch whose targets have no outgoing edge has no mediator: its edges are kept when v >= fl(0 + t)."""
    n = 4
    names = np.array(['a', 'b', 'c', 'd'])
    pairs = np.array([[0, 1], [0, 2], [3, 1]], dtype=np.int64)
    values = np.array([0.2, 0.05, 0.5], dtype=np.float32)
    for path in ('torch', 'native'):
        grn = _trim(path, n, names, pairs, values, 512, 0.1)
        assert list(zip(grn.source, grn.target)) == [('a', 'b'), ('d', 'b')]
        grn = _trim(path, n, names, pairs, values, 512, 0.0)
        assert len(grn) == 3


def test_netweaver_fdr_on_cpu_same_grns(hooks):
    from tenex.transferentropy import TransferEntropyEngine
    from tenex.inference import NetWeaver
    rng = np.random.default_rng(3)
    data = rng.gamma(2.0, 1.0, size=(40, 300)).astype(np.float32)
    for k in range(10):
        data[k + 1, 1:] = 0.7 * data[k, :-1] + 0.3 * data[k + 1, 1:]
    names = np.array([f"g{i}" for i in range(40)])
    result = TransferEntropyEngine(data, variable_names=names, accelerator='cpu').compute()
    out = {}
    for path in ('torch', 'native'):
        hooks(fdr_dpi='torch' if path == 'torch' else None)
        network = NetWeaver(result, fdr=0.1).infer('fdr', devices='cpu')
        grn, trimmed = network.pre_trim_grn, network.grn
        out[path] = (_key(grn), _key(trimmed), len(trimmed))
    assert out['torch'] == out['native']
    assert out['native'][2] > 0


def _special_edges(seed):
    """Edges whose values are not all positive: zero and negative values, NaN, +inf and -inf (in some rows together),
    with repeated values."""
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(2, 45))
    mask = rng.random((n, n)) < float(rng.choice([0.1, 0.3, 0.8]))
    np.fill_diagonal(mask, False)
    src, tgt = np.nonzero(mask)
    order = rng.permutation(len(src))
    pairs = np.stack([src, tgt], 1)[order].astype(np.int64)
    values = rng.choice([0.0, 0.1, 0.2, 0.3, 0.5, -0.1], size=len(src)).astype(np.float32)
    kind = seed % 5
    if kind >= 1:
        values[rng.random(len(src)) < 0.1] = np.nan
    if kind >= 2:
        values[rng.random(len(src)) < 0.05] = np.inf
    if kind >= 3:
        values[rng.random(len(src)) < 0.05] = -np.inf
    if kind == 4:
        values = np.abs(values)                            # zeros and positive values
    return n, pairs, values, np.array([f"g{i}" for i in range(n)])


def _special_cases():
    return [(seed, threshold) for seed in range(60) for threshold in (0.0, 0.05, -0.05)]


@pytest.mark.parametrize('seed,threshold', _special_cases())
def test_the_cpu_trim_of_any_values_keeps_the_edges_of_the_dense_evaluation(seed, threshold):
    """_trim on the CPU sends edges whose values are not all positive (zero, negative, NaN, +inf and -inf values) to
    the native existence test (_trim_native_any), with host arrays of the order of the edges instead of the n x n
    matrix of the dense evaluation: it keeps the edges of the dense evaluation, with their values, in its order (the
    reference _trim_dense_reference, which builds that matrix)."""
    n, pairs, values, names = _special_edges(seed)
    device = torch.device('cpu')
    want = _key(fdr_module._trim_dense_reference(n, names, pairs, values, device, 7, threshold))

    def dense(*args, **kwargs):
        raise AssertionError('the CPU trim made the n x n matrix of the dense evaluation')

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fdr_module, '_trim_dense', dense)
        got = fdr_module._trim(np.empty((n, 0), np.float32), names, pairs, values, device, 7, threshold)
    assert _key(got) == want
    assert got.pairs.dtype == torch.int64 and got.edge_scores.dtype == torch.float32


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('seed,threshold', _special_cases()[::3])
def test_the_cuda_trim_of_any_values_keeps_the_edges_of_the_dense_evaluation(seed, threshold, monkeypatch):
    """On a CUDA device whose memory does not hold the dense matrix (_DEVICE_EDGE_LIMIT 0), edges whose values are
    not all positive (NaN and infinite values included) go to the planned native evaluation (_trim_native_any): the
    edges of the dense evaluation on the device, with their values, in its order."""
    n, pairs, values, names = _special_edges(seed)
    device = torch.device('cuda', torch.cuda.current_device())
    want = _key(fdr_module._trim_dense_reference(n, names, pairs, values, device, 7, threshold))

    def dense(*args, **kwargs):
        raise AssertionError('the trim made the dense matrix on a device that does not hold it')

    monkeypatch.setattr(fdr_module, '_DEVICE_EDGE_LIMIT', 0)
    monkeypatch.setattr(fdr_module, '_trim_dense', dense)
    assert _key(fdr_module._trim(np.empty((n, 0), np.float32), names, pairs, values, device, 7, threshold)) == want


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), 1e400])
def test_the_selectors_refuse_a_threshold_that_is_not_finite(value):
    """dpi_trim_threshold must be a finite number (the native and the dense evaluations of the trim keep the same
    edges for such thresholds), as infer_network requires: FDR and SurrogateTest raise when they are made."""
    from tenex.inference.selectors import FDR
    from tenex.inference.selectors import SurrogateTest
    with pytest.raises(ValueError, match='dpi_trim_threshold must be a finite number'):
        FDR(dpi_trim_threshold=value)
    with pytest.raises(ValueError, match='dpi_trim_threshold must be a finite number'):
        SurrogateTest(dpi_trim_threshold=value)
    with pytest.raises(TypeError, match='dpi_trim_threshold must be a number'):
        FDR(dpi_trim_threshold='0.1')
