"""TRACE on the CPU in one native call: the values of the NumPy path bit for bit."""
import numpy as np
import pytest
import torch

from tenex.inference import trace as trace_module
from tenex.inference.trace import TRACEMethod
from tenex.inference.trace import compute_in_te_cpu
from tenex.inference.trace import compute_out_te_cpu

DTYPES = (np.int8, np.uint8, np.int16, np.int32, np.int64, np.float32, np.uint16)


def _case(seed, n, T, dtype, levels):
    rng = np.random.default_rng(seed)
    bins = rng.integers(0, levels, size=(n, T))
    for _ in range(n // 4):
        a, b = rng.integers(0, n, 2)
        bins[b, 1:] = np.where(rng.random(T - 1) < 0.7, bins[a, :-1], bins[b, 1:])
    te = (rng.random((n, n)) ** 3).astype(np.float32)
    te[rng.random((n, n)) < 0.05] = 0.0                  # finite values (TRACE refuses NaN and infinite ones)
    return te, bins.astype(dtype), np.array([f"g{i}" for i in range(n)])


@pytest.fixture(autouse=True)
def _numpy_log2(hooks):
    """The comparisons with the NumPy implementation use its log2 for the entropy terms (hook cpu_math="numpy");
    test_cpu_log2.py covers the default, correctly rounded terms."""
    hooks(cpu_math='numpy')


def _infer(hooks, path, te, bins, names, tau, z_threshold=2.0, n_cutoff_draws=100):
    """(GRN, TRACEDetails) of TRACE on the CPU: the NumPy path (hook trace_cpu="numpy") or the native call."""
    hooks(trace_cpu='numpy' if path == 'numpy' else None)
    with np.errstate(over='ignore'):
        return TRACEMethod().infer(te, names, torch.device('cpu'), bin_data=bins, tau=tau,
                                   n_cutoff_draws=n_cutoff_draws, z_threshold=z_threshold)


def _same(a, b):
    (a_grn, a), (b_grn, b) = a, b
    assert a.out_te.dtype == b.out_te.dtype == np.float32
    assert np.array_equal(a.out_te.view(np.uint32), b.out_te.view(np.uint32))
    assert np.array_equal(a.in_te.view(np.uint32), b.in_te.view(np.uint32))
    assert a.cutoff == b.cutoff or (a.cutoff != a.cutoff and b.cutoff != b.cutoff)
    assert set(a.causal_network) == set(b.causal_network)
    for k in a.causal_network:
        x, y = a.causal_network[k], b.causal_network[k]
        assert type(x) is type(y) and np.array_equal(np.asarray(x), np.asarray(y))
        assert np.asarray(x).dtype == np.asarray(y).dtype
    for x, y in zip(a.causal_network.csr, b.causal_network.csr):
        assert np.array_equal(x, y) and x.dtype == y.dtype
    assert np.array_equal(a_grn.source, b_grn.source) and np.array_equal(a_grn.target, b_grn.target)
    assert np.array_equal(np.asarray(a_grn.edge_scores, np.float32).view(np.uint32),
                          np.asarray(b_grn.edge_scores, np.float32).view(np.uint32))


@pytest.mark.parametrize('seed', range(12))
def test_native_cpu_trace_equals_numpy_path(hooks, seed):
    rng = np.random.default_rng(100 + seed)
    n, T = int(rng.integers(2, 50)), int(rng.integers(3, 300))
    tau = int(rng.integers(1, 4))
    te, bins, names = _case(seed, n, T, DTYPES[seed % len(DTYPES)], int(rng.integers(1, 12)))
    z_threshold = float(rng.choice([-1.0, 0.0, 1.0, 2.0]))
    reference = _infer(hooks, 'numpy', te, bins, names, tau, z_threshold)
    assert sum(len(sources) for sources in reference[1].causal_network.values()) > 0     # edges are compared
    _same(reference, _infer(hooks, 'native', te, bins, names, tau, z_threshold))


def test_native_cpu_trace_float64_values():
    """The float64 OutTE and InTE of compute_out_te_cpu / compute_in_te_cpu, before the float32 rounding: many
    distinct states (pairwise sums over more than 128 terms) and hub variables."""
    te, bins, names = _case(7, 40, 2000, np.int16, 40)
    tau = 2
    cutoff = trace_module._host_cutoff(te, 100, 0.0, 42)
    src, tgt, _, out_te, in_te = trace_module._cpu_trace_module().trace_cpu(
        torch.from_numpy(te), torch.from_numpy(bins), cutoff, tau,
        torch.from_numpy(trace_module._entropy_terms(bins.shape[1] - tau)))
    src, tgt = src.numpy(), tgt.numpy()
    with np.errstate(over='ignore'):
        for i in range(len(names)):
            out_targets = np.sort(tgt[src == i])
            in_sources = src[tgt == i]
            assert np.float64(compute_out_te_cpu(bins, i, out_targets, tau=tau)).tobytes() == \
                out_te[i].numpy().tobytes()
            assert np.float64(compute_in_te_cpu(bins, i, in_sources, tau=tau)).tobytes() == in_te[i].numpy().tobytes()


def test_native_cpu_trace_thread_count_independent(hooks):
    te, bins, names = _case(3, 60, 400, np.int8, 6)
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = _infer(hooks, 'native', te, bins, names, 1)
        torch.set_num_threads(max(2, min(4, original)))
        many = _infer(hooks, 'native', te, bins, names, 1)
    finally:
        torch.set_num_threads(original)
    assert sum(len(sources) for sources in one[1].causal_network.values()) > 0           # edges are compared
    assert (one[1].out_te > 0).any() and (one[1].in_te > 0).any()
    _same(one, many)


def test_native_cpu_trace_degenerate_inputs(hooks):
    rng = np.random.default_rng(5)
    names = np.array(['a', 'b', 'c'])
    te = np.zeros((3, 3), np.float32)                     # no edge above the cutoff
    bins = rng.integers(0, 3, size=(3, 20)).astype(np.int8)
    _same(_infer(hooks, 'numpy', te, bins, names, 1), _infer(hooks, 'native', te, bins, names, 1))
    te = np.ones((3, 3), np.float32)
    constant = np.zeros((3, 20), np.int8)                  # every entropy is -0.0
    _same(_infer(hooks, 'numpy', te, constant, names, 1, -5.0),
          _infer(hooks, 'native', te, constant, names, 1, -5.0))
    with pytest.raises(ValueError):
        _infer(hooks, 'native', te, constant, names, 21, -5.0)


def test_netweaver_trace_on_cpu_uses_the_native_call(hooks, monkeypatch):
    from tenex.transferentropy import TransferEntropyEngine
    from tenex.inference import NetWeaver
    rng = np.random.default_rng(11)
    data = rng.gamma(2.0, 1.0, size=(25, 200)).astype(np.float32)
    names = np.array([f"g{i}" for i in range(25)])
    result = TransferEntropyEngine(data, variable_names=names, accelerator='cpu').compute()
    calls = []
    module = trace_module._cpu_trace_module()

    class Spy:
        def __getattr__(self, name):
            return getattr(module, name)

        def trace_cpu(self, *args):
            calls.append(1)
            return module.trace_cpu(*args)

    monkeypatch.setattr(trace_module, '_cpu_trace_module', lambda: Spy())
    native = NetWeaver(result).infer('trace', devices='cpu')
    assert calls == [1]
    hooks(trace_cpu='numpy')
    with np.errstate(over='ignore'):
        reference = NetWeaver(result).infer('trace', devices='cpu')
    assert calls == [1]
    _same((reference.grn, reference.trace), (native.grn, native.trace))
