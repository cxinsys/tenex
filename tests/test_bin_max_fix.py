from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Tests for the explicit ``bin_max_fix`` setting."""

import numpy as np
import pytest
import torch

import tenex as tnx

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def _heavy_tailed(n=24, T=100_000, seed=0):
    """Expression whose bin count exceeds the device shared-memory limit."""
    rng = np.random.default_rng(seed)
    frac = np.linspace(0.001, 0.005, n)[:, None]
    X = np.abs(rng.normal(0, 0.01, (n, T)))
    spread = rng.random((n, T)) < frac
    X[spread] = rng.uniform(0, 10, spread.sum())
    return X.astype(np.float32), np.array([f'g{i}' for i in range(n)])


def _run(X, names, **kw):
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    res = eng.compute(accelerator='cuda', devices=0, backend='torch',
                      binning_backend='numpy', **kw)
    return np.asarray(res.matrix), dict(eng._last_run_info)


@cuda
def test_bin_max_fix_limits_bins():
    X, names = _heavy_tailed()
    _, info = _run(X, names, bin_max_fix=8)
    assert info['bin_max_fix'] == 8
    assert info['bin_max_alg'] > 8
    assert info['bin_max'] <= 8


@cuda
def test_bin_max_fix_at_or_above_bmax_equals_exact():
    X, names = _heavy_tailed()
    exact, info = _run(X, names, coarsening=False)
    limited, _ = _run(X, names, bin_max_fix=int(info['bin_max_alg']) + 5)
    np.testing.assert_array_equal(exact, limited)


@cuda
def test_bin_max_fix_equal_to_device_limit_matches_auto():
    X, names = _heavy_tailed()
    auto, info = _run(X, names)
    if info['bin_max'] == info['bin_max_alg']:
        pytest.skip('no coarsening on this device for this input')
    limited, _ = _run(X, names, bin_max_fix=int(info['bin_max']))
    np.testing.assert_array_equal(auto, limited)


@cuda
def test_bin_max_fix_above_shared_memory_limit_runs():
    X, names = _heavy_tailed()
    _, info = _run(X, names)
    if info['bin_max_alg'] <= info['bin_max'] + 2:
        pytest.skip('input does not exceed the device bin limit')
    count = min(info['bin_max_alg'] - 1, 120)
    matrix, limited_info = _run(X, names, bin_max_fix=count)
    assert limited_info['bin_max'] <= count
    assert limited_info['bin_max'] > info['bin_max']
    assert np.isfinite(matrix).all()


@cuda
def test_bin_max_fix_does_not_corrupt_cached_bins():
    X, names = _heavy_tailed()
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    first = np.asarray(eng.compute(
        accelerator='cuda', devices=0, backend='torch', binning_backend='numpy',
        coarsening=False,
    ).matrix)
    eng.compute(
        accelerator='cuda', devices=0, backend='torch', binning_backend='numpy',
        bin_max_fix=4,
    )
    again = np.asarray(eng.compute(
        accelerator='cuda', devices=0, backend='torch', binning_backend='numpy',
        coarsening=False,
    ).matrix)
    np.testing.assert_array_equal(first, again)


@pytest.mark.parametrize('count, error', [(1, ValueError), (256, ValueError), (1000, ValueError),
                                          (True, TypeError), (2.5, TypeError), ('24', TypeError)])
def test_bin_max_fix_rejects_invalid_values(count, error):
    X = np.arange(40, dtype=np.float32).reshape(4, 10)
    names = np.array([f'g{i}' for i in range(4)])
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    with pytest.raises(error, match='bin_max_fix'):
        eng.compute(accelerator='cpu', bin_max_fix=count)


@pytest.mark.parametrize('kw, mode', [({}, (True, None)), ({'bin_max_fix': 6}, (True, 6)),
                                      ({'coarsening': False}, (False, None)),
                                      ({'coarsening': False, 'bin_max_fix': 6}, (False, 6))])
def test_the_result_records_the_mode(kw, mode):
    """TNX-HTE-C, -CB<k>, -NC and -NCB<k> read back from coarsening and bin_max_fix of the result."""
    X, names = _heavy_tailed(n=6, T=4000)
    result = _TransferEntropyEngine(data=X, variable_names=names).compute(accelerator='cpu', **kw)
    assert (result.coarsening, result.bin_max_fix) == mode
    assert result.bin_max_dev is None                   # no shared-memory limit on the CPU


def test_bin_max_fix_without_coarsening_requires_fsbw_l():
    X = np.arange(40, dtype=np.float32).reshape(4, 10)
    names = np.array([f'g{i}' for i in range(4)])
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    with pytest.raises(ValueError, match='FSBW-L'):
        eng.compute(accelerator='cpu', binning_method='FSBN',
                    coarsening=False, bin_max_fix=24)


@pytest.mark.parametrize('value', [24, None, 'auto'])
def test_coarsening_rejects_what_is_not_a_bool(value):
    X = np.arange(40, dtype=np.float32).reshape(4, 10)
    names = np.array([f'g{i}' for i in range(4)])
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    with pytest.raises(TypeError, match='coarsening'):
        eng.compute(accelerator='cpu', coarsening=value)
