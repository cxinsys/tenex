from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Options of POINT and TRACE that only schedule or select an implementation: POINT takes only its statistical
options, and the TRACE test hooks give the same outputs."""
import numpy as np
import pytest
import torch

import tenex as tnx
from tenex import _hooks

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _chain(n=8, t=600, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, t)).astype(np.float32)
    for (s, d) in ((1, 2), (2, 3), (0, 4)):
        x[d, 1:] = 0.9 * x[s, :-1] + 0.3 * rng.normal(size=t - 1)
    return x, np.asarray([f"g{i}" for i in range(n)])


def test_point_scheduling_options_are_not_options():
    """workers (scheduling only) and prerank_k (not available) are not options of method='point'."""
    x, names = _chain()
    engine = _TransferEntropyEngine(x, names, devices=[0])
    for kwargs in (dict(workers=2), dict(prerank_k=None), dict(prerank_k=5)):
        with pytest.raises(TypeError, match="unknown options"):
            engine.infer_network(method='point', n_surrogates=30, **kwargs)


def _trace_module():
    from tenex.inference.trace import _get_trace_sort_module
    module = _get_trace_sort_module()
    if not hasattr(module, "trace_run"):
        pytest.skip("trace_run not available")
    return module


def _trace(module, te, bins, cutoff, **values):
    unset = dict(trace_hash=None, trace_entropy=None, trace_sort=None, trace_window=None)
    with _hooks.override(**{**unset, **values}):
        return [t.cpu() for t in module.trace_run(te, bins, cutoff, 1)]


@pytest.mark.parametrize("length", [700, 3000])
def test_trace_sort_and_window_hooks_give_the_same_outputs(length):
    """The hooks trace_sort="radix" (segmented radix sort instead of the merge sort of the full-sort entropies) and
    trace_window (time steps of the window-major hash kernels) give the same bits."""
    module = _trace_module()
    rng = np.random.default_rng(length)
    n = 60
    values = rng.integers(0, 9, size=(n, length))
    values = np.where(rng.random((n, length)) < rng.uniform(0.3, 0.95, size=(n, 1)), 0, values)
    bins = torch.from_numpy(values.astype(np.uint8)).cuda()
    te = torch.from_numpy(rng.random((n, n)).astype(np.float32)).cuda()
    ref = _trace(module, te, bins, 0.8)
    variants = [dict(trace_entropy="sort"), dict(trace_entropy="sort", trace_sort="radix"),
                dict(trace_hash="window")]
    variants += [dict(trace_hash="window", trace_window=str(w)) for w in (1, 7, 256, 4096)]
    for values in variants:
        out = _trace(module, te, bins, 0.8, **values)
        for a, b in zip(ref, out):
            assert a.dtype == b.dtype and torch.equal(a, b), values
