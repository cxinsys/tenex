from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""The correctly rounded log2 of the CPU TE and TRACE (the default; the hook cpu_math "fixed") and the C library /
NumPy references (the hook cpu_math "libm" / "numpy")."""
from decimal import Decimal, getcontext

import numpy as np
import pytest
import tenex as tnx
from tenex.kernels.cpu_kernel import _load_module


def _log2_exact(x: float) -> float:
    """log2 of a float64 rounded once to float64 (60 significant digits, then the correctly rounded conversion)."""
    getcontext().prec = 60
    return float(Decimal(x).ln() / Decimal(2).ln())


@pytest.mark.parametrize('L', [1, 2, 3, 7, 458, 2000])
def test_entropy_terms_use_the_correctly_rounded_log2(L):
    terms = _load_module().entropy_terms(L).numpy()
    for c in range(1, L + 1):
        p = c / L
        assert terms[c - 1] == p * _log2_exact(p), (L, c)
    legacy = _load_module().entropy_terms(L, libm_log2=True).numpy()
    np.testing.assert_allclose(legacy, terms, rtol=1e-15, atol=0)


def _data(seed=0, n=24, T=300):
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.8, 2.0, size=(n, T))
    x[rng.random((n, T)) < 0.5] = 0
    for k in range(n // 3):
        x[k + 1, 1:] = 0.6 * x[k, :-1] + 0.4 * x[k + 1, 1:]
    return x.astype(np.float32), np.array([f"g{i}" for i in range(n)])


def test_cpu_te_with_both_log2_settings(hooks):
    x, names = _data()
    hooks(cpu_math=None)
    rounded = _TransferEntropyEngine(x, names, accelerator='cpu').compute()
    reference = _TransferEntropyEngine(x, names, accelerator='cpu').compute(backend='torch')
    assert np.array_equal(np.asarray(rounded.matrix).view(np.uint32), np.asarray(reference.matrix).view(np.uint32))
    hooks(cpu_math='libm')
    legacy = _TransferEntropyEngine(x, names, accelerator='cpu').compute()
    np.testing.assert_allclose(np.asarray(legacy.matrix), np.asarray(rounded.matrix), rtol=1e-6, atol=1e-7)


def test_cpu_trace_numpy_setting_reproduces_the_numpy_path(hooks):
    from tenex.inference import NetWeaver
    x, names = _data(2)
    result = _TransferEntropyEngine(x, names, accelerator='cpu').compute()
    hooks(cpu_math='numpy')
    native = NetWeaver(result).infer('trace', devices='cpu')
    hooks(trace_cpu='numpy')
    with np.errstate(over='ignore'):
        reference = NetWeaver(result).infer('trace', devices='cpu')
    assert np.array_equal(native.trace.out_te.view(np.uint32), reference.trace.out_te.view(np.uint32))
    assert np.array_equal(native.trace.in_te.view(np.uint32), reference.trace.in_te.view(np.uint32))
    hooks(trace_cpu=None, cpu_math=None)
    rounded = NetWeaver(result).infer('trace', devices='cpu')
    np.testing.assert_allclose(rounded.trace.out_te, reference.trace.out_te, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(rounded.trace.in_te, reference.trace.in_te, rtol=1e-6, atol=1e-7)
    assert np.array_equal(rounded.grn.source, reference.grn.source)
