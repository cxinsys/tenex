from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""The TE matrix on the CPU in one native call: the values, bins and bin counts of backend='torch'."""
import numpy as np
import pytest
import torch

import tenex as tnx


def _data(seed):
    rng = np.random.default_rng(seed)
    n, T = int(rng.integers(2, 30)), int(rng.integers(3, 300))
    kind = seed % 5
    if kind == 0:
        x = rng.normal(size=(n, T))
    elif kind == 1:                                   # zero-inflated counts
        x = rng.gamma(0.7, 2.0, size=(n, T))
        x[rng.random((n, T)) < 0.6] = 0
    elif kind == 2:                                   # ties and a constant gene
        x = rng.integers(0, 5, size=(n, T)).astype(float)
        x[0] = 3.0
    elif kind == 3:                                   # scales from 1e-6 to 1e5
        x = rng.normal(size=(n, T)) * 10.0 ** rng.integers(-6, 6, size=(n, 1))
    else:                                             # outliers: many bins
        x = rng.normal(size=(n, T))
        x[:, rng.random(T) < 0.05] += 40.0
    return x.astype(np.float32), np.array([f"g{i:03d}" for i in range(n)]), rng


def _same(native, reference):
    assert native.backend == 'native' and reference.backend == 'torch'
    assert native.kernel == reference.kernel == 'CPU-Kernel'
    a, b = np.asarray(native.matrix), np.asarray(reference.matrix)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    a, b = np.asarray(native.bins), np.asarray(reference.bins)
    assert a.dtype == b.dtype and np.array_equal(a, b)
    assert np.array_equal(native.n_bins, reference.n_bins)
    assert native.n_bins.dtype == np.asarray(reference.n_bins).dtype
    assert (native.bin_max, native.bin_max_alg, native.tau) == (reference.bin_max, reference.bin_max_alg,
                                                                 reference.tau)


OPTIONS = [dict(), dict(coarsening=False), dict(bin_max_fix=6), dict(coarsening=True, bin_max_fix=2),
           dict(coarsening=False, bin_max_fix=6), dict(coarsening=False, bin_max_fix=24)]


@pytest.mark.parametrize('seed', range(15))
@pytest.mark.parametrize('options', OPTIONS, ids=lambda o: ','.join(f'{k}={v}' for k, v in o.items()) or 'default')
def test_native_cpu_te_equals_torch_backend(seed, options):
    x, names, rng = _data(seed)
    tau = int(rng.integers(1, min(3, x.shape[1] - 1) + 1))
    kp = float(rng.choice([0.5, 0.25, 1.0]))
    sources = None if seed % 3 else rng.choice(names, size=int(rng.integers(1, len(names) + 1)), replace=False)
    native = _TransferEntropyEngine(x, names, sources=sources, accelerator='cpu').compute(tau=tau, kp=kp,
                                                                                            **options)
    reference = _TransferEntropyEngine(x, names, sources=sources, accelerator='cpu').compute(
        backend='torch', tau=tau, kp=kp, **options)
    _same(native, reference)


def test_native_cpu_te_thread_count_independent():
    x, names, _ = _data(4)
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = _TransferEntropyEngine(x, names, accelerator='cpu').compute()
        torch.set_num_threads(max(2, min(4, original)))
        many = _TransferEntropyEngine(x, names, accelerator='cpu').compute()
    finally:
        torch.set_num_threads(original)
    assert np.array_equal(np.asarray(one.matrix).view(np.uint32), np.asarray(many.matrix).view(np.uint32))
    assert np.array_equal(one.bins, many.bins)


def test_cpu_backend_selection():
    x, names, _ = _data(1)
    engine = _TransferEntropyEngine(x, names, accelerator='cpu')
    result = engine.compute(profile=True)
    assert result.backend == 'native' and set(result.timings) == {'binning', 'te'}
    for options, named in ((dict(binning_method='FSBQ'), "binning_method='FSBQ' on the CPU"),
                           (dict(binarization='detection'), "binarization='detection' on the CPU"),
                           (dict(binning_backend='numpy'), "binning_backend='numpy'")):
        for backend in ({}, dict(backend='native')):
            with pytest.raises(ValueError, match="backend='torch'") as error:
                engine.compute(**options, **backend)
            assert named in str(error.value)
        assert engine.compute(backend='torch', **options).backend == 'torch'
    with pytest.raises(ValueError, match='requires a CUDA device'):
        engine.compute(binning_backend='cuda')


def test_native_cpu_te_feeds_the_inference_methods():
    from tenex.inference import NetWeaver
    x, names, _ = _data(10)
    native = _TransferEntropyEngine(x, names, accelerator='cpu').compute()
    reference = _TransferEntropyEngine(x, names, accelerator='cpu').compute(backend='torch')
    for method in ('fdr', 'trace'):
        a = NetWeaver(native, fdr=0.2).infer(method, devices='cpu')
        b = NetWeaver(reference, fdr=0.2).infer(method, devices='cpu')
        a = a[1] if isinstance(a, tuple) else a.grn
        b = b[1] if isinstance(b, tuple) else b.grn
        assert np.array_equal(a.source, b.source) and np.array_equal(a.target, b.target)
        assert np.array_equal(np.asarray(a.edge_scores), np.asarray(b.edge_scores))
