from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Paths that TENEX selects instead of the requested or default one announce themselves (RuntimeWarning once per
process) and are recorded on the result; the numbers are those of the path that runs."""
import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex import _log
from tenex.inference import NetWeaver
from tenex.inference import fdr as fdr_module
from tenex.transferentropy import TransferEntropyEngine

CUDA = torch.cuda.is_available()


@pytest.fixture(autouse=True)
def _fresh_warnings():
    _log._warned.clear()
    yield
    _log._warned.clear()


def _runtime_warnings(record):
    return [str(w.message) for w in record if issubclass(w.category, RuntimeWarning)]


def test_warn_once_per_key():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        for _ in range(3):
            _log.warn_once('a', 'first')
            _log.warn_once('b', 'second')
    assert _runtime_warnings(record) == ['first', 'second']


def test_cuda_dpi_other_errors_are_raised(monkeypatch, hooks):
    def broken():
        raise RuntimeError('CUDA error: an illegal memory access was encountered')
    monkeypatch.setattr(fdr_module, '_native_pipeline', broken)
    hooks(fdr_dpi=None)
    with pytest.raises(RuntimeError, match='illegal memory access'):
        fdr_module._native_dpi(torch.device('cuda', 0))


def _data(n=12, T=150, seed=0):
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 1.0, size=(n, T)).astype(np.float32), np.array([f'g{i}' for i in range(n)])


def test_backend_reason_records_the_settings_without_warning():
    x, names = _data()
    engine = _TransferEntropyEngine(x, names, accelerator='cpu')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        native = engine.compute()
        fsbq = engine.compute(binning_method='FSBQ', backend='torch')
        torch_requested = engine.compute(backend='torch')
    assert _runtime_warnings(record) == []
    assert native.backend == 'native' and native.backend_reason is None
    assert fsbq.backend == 'torch' and fsbq.backend_reason == "backend='torch' was requested"
    assert torch_requested.backend_reason == "backend='torch' was requested"
    # a setting that only the torch backend runs is refused without backend='torch', naming it
    with pytest.raises(ValueError, match="backend='torch'"):
        engine.compute(binning_method='FSBQ')


def test_surrogate_test_records_the_established_path_on_the_cpu():
    x, names = _data(n=8, T=120)
    result = _TransferEntropyEngine(x, names, accelerator='cpu').compute()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        sur = NetWeaver(result).infer('surrogate_test', devices='cpu', n_surrogates=5)
    assert sur.plan['path'] == 'established' and sur.plan['path_reason'] == 'the result is not device-resident'
    assert [m for m in _runtime_warnings(record) if 'surrogate_test' in m] == []


@pytest.mark.skipif(not CUDA, reason='needs CUDA')
def test_surrogate_test_paths_on_cuda():
    x, names = _data(n=10, T=200)
    native = NetWeaver(_TransferEntropyEngine(x, names, accelerator='cuda', devices=[0]).compute()).infer(
        'surrogate_test', n_surrogates=5)
    assert native.plan['path'] == 'native' and native.plan['path_reason'] is None
    sources = names[:3]
    result = _TransferEntropyEngine(x, names, sources=sources, accelerator='cuda', devices=[0]).compute()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        first = NetWeaver(result).infer('surrogate_test', n_surrogates=5)
        NetWeaver(result).infer('surrogate_test', n_surrogates=5)
    messages = [m for m in _runtime_warnings(record) if 'surrogate_test on CUDA' in m]
    assert len(messages) == 1 and 'sources are given' in messages[0]
    assert first.plan['path'] == 'established' and first.plan['path_reason'] == 'sources are given'
