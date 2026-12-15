from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""A native run with sources (s < n) keeps the values of its computed pairs instead of the (n, n) TE matrix;
the matrix, the device matrix, pickling and the FDR networks equal those of the assembled matrix."""
import pickle

import numpy as np
import pytest
import torch

import tenex as tnx

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _data(n=40, t=301, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0.0, 0.8, size=(n, t)).astype(np.float32)
    for s, d in ((1, 2), (3, 7), (5, 11), (1, 13)):
        x[d, 1:] = 0.8 * x[s, :-1] + 0.2 * x[d, 1:]
    return x, np.asarray([f"g{i:02d}" for i in range(n)])


SOURCES = ["g13", "g01", "g05", "g03", "g30"]          # not in name order


def _results():
    x, names = _data()
    pairs = _TransferEntropyEngine(x, names, sources=np.asarray(SOURCES), devices=[0]).compute(backend='native')
    full = _TransferEntropyEngine(x, names, devices=[0]).compute(backend='native')
    return x, names, pairs, full


def test_pair_values_give_the_matrix_of_the_assembled_run():
    from tenex.result import PairBlock, _PairRows
    x, names, pairs, full = _results()
    assert isinstance(pairs._matrix, _PairRows) and isinstance(pairs._resident_te(), PairBlock)
    block = pairs._resident_te()
    assert block.values.numel() == len(SOURCES) * (len(names) - 1)
    assert pairs.shape == (len(names), len(names)) and pairs.dtype == np.float32
    rows = [int(np.flatnonzero(names == s)[0]) for s in SOURCES]
    expected = np.zeros_like(full.matrix)
    expected[rows] = full.matrix[rows]
    np.testing.assert_array_equal(pairs.matrix.view(np.uint32), expected.view(np.uint32))
    assert torch.equal(pairs.matrix_device.cpu().view(torch.int32), torch.from_numpy(expected).view(torch.int32))
    clone = pickle.loads(pickle.dumps(pairs))
    np.testing.assert_array_equal(clone.matrix, expected)


@pytest.mark.parametrize("options", [dict(fdr=0.01, dpi_trim=True), dict(fdr=0.2, dpi_trim=False),
                                     dict(top_k=30, dpi_trim=True)])
@pytest.mark.parametrize("gpu_limit", [None, 0])
def test_fdr_on_pair_values_equals_the_matrix(monkeypatch, options, gpu_limit):
    from tenex.inference import fdr as fdr_module
    if gpu_limit is not None:
        monkeypatch.setattr(fdr_module, "GPU_PAIR_LIMIT", gpu_limit)
    x, names, pairs, _ = _results()
    device = pairs.device
    block = pairs._resident_te()
    matrix = block.to_device()
    kw = dict(options, sources=np.asarray(SOURCES))
    kw.setdefault('fdr', 0.01)
    kw.setdefault('top_k', 0)
    a = fdr_module.FDRMethod().infer(block, names, device, **kw)
    b = fdr_module.FDRMethod().infer(matrix, names, device, **kw)
    a = a if isinstance(a, tuple) else (a,)
    b = b if isinstance(b, tuple) else (b,)
    for ga, gb in zip(a, b):
        assert ga.source.tolist() == gb.source.tolist() and ga.target.tolist() == gb.target.tolist()
        np.testing.assert_array_equal(np.asarray(ga.edge_scores), np.asarray(gb.edge_scores))


def test_infer_network_and_netweaver_fdr_read_the_pair_values():
    from tenex.inference import fdr as fdr_module
    from tenex.result import PairBlock
    x, names = _data()
    engine = _TransferEntropyEngine(x, names, sources=np.asarray(SOURCES), devices=[0])
    net = engine.infer_network(method='fdr', outputs=('te',))
    block = net.te_result._resident_te()
    assert isinstance(block, PairBlock)
    found = _NetWeaver(net.te_result).infer('fdr')
    assert net.te_result._matrix.device is None                    # no (n, n) device matrix was made
    expected = fdr_module.FDRMethod().infer(block.to_device(), names, block.device, sources=np.asarray(SOURCES),
                                            fdr=0.01, top_k=0)
    found = (found.pre_trim_grn, found.grn)               # NetWeaver: a NetworkResult (dpi_trim=True)
    expected = expected if isinstance(expected, tuple) else (expected,)
    for ga, gb in zip(found, expected):
        assert ga.source.tolist() == gb.source.tolist() and ga.target.tolist() == gb.target.tolist()
        np.testing.assert_array_equal(np.asarray(ga.edge_scores), np.asarray(gb.edge_scores))
