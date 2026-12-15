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
