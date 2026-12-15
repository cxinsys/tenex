"""The CPU-Kernel counts only the samples off the dominant values (two-sided counts) and evaluates the correctly
rounded log2 of the occupied cells as a batch: the TE of every pair equals the count over every sample in the
order of the bin loops, bit for bit."""
import math
from decimal import Decimal, getcontext

import numpy as np
import pytest
import torch

from tenex.kernels.cpu_kernel import _load_module


def _reference(x, sizes, target, source, tau):
    """TE(source -> target) over every sample, the terms in the order of the bin loops, log2 of the C library."""
    T, K = x.shape[1], x.shape[2]
    tx, sy = x[target].reshape(-1), x[source].reshape(-1)
    obs = (T - tau) * K
    a, b, c = tx[tau * K:tau * K + obs], tx[:obs], sy[:obs]
    bt, bs = int(sizes[target]), int(sizes[source])
    joint = np.zeros((bt, bt, bs), dtype=np.int64)
    np.add.at(joint, (a, b, c), 1)
    fp, ps, past = joint.sum(axis=2), joint.sum(axis=0), joint.sum(axis=(0, 2))
    total = 0.0
    for i in range(bt):
        for j in range(bt):
            for k in range(bs):
                n = int(joint[i, j, k])
                if n:
                    total += float(n) * math.log2((float(n) * float(past[j])) / (float(fp[i, j]) * float(ps[j, k])))
    return np.float32(max(0.0, total) / obs)


def _bins(seed, n, T, K):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n):
        size = int(rng.integers(2, 9))
        kind = g % 4
        if kind == 0:                                  # sparse, dominant value 0
            v = np.where(rng.random((T, K)) < 0.85, 0, rng.integers(0, size, (T, K)))
        elif kind == 1:                                # dominant value other than 0
            v = np.where(rng.random((T, K)) < 0.7, size - 1, rng.integers(0, size, (T, K)))
        elif kind == 2:                                # dense, ties possible
            v = rng.integers(0, size, (T, K))
        else:                                          # two values of equal frequency
            v = np.tile(np.arange(2), (T * K + 1) // 2)[:T * K].reshape(T, K)
        rows.append(v)
    x = np.stack(rows).astype(np.int16)
    sizes = (x.reshape(n, -1).max(axis=1) + 1).astype(np.int32)
    return x, sizes


@pytest.mark.parametrize('seed,n,T,K,tau', [(0, 8, 160, 1, 1), (1, 6, 90, 3, 2), (2, 9, 300, 1, 3)])
def test_two_sided_counts_equal_the_full_count(monkeypatch, seed, n, T, K, tau):
    module = _load_module()
    x, sizes = _bins(seed, n, T, K)
    values = module.compute_pairfree(torch.from_numpy(x), torch.from_numpy(sizes), tau, 0, -1, libm_log2=True).numpy()
    p = 0
    for target in range(n):
        for source in range(n):
            if source == target:
                continue
            assert values[p].tobytes() == _reference(x, sizes, target, source, tau).tobytes(), (target, source)
            p += 1


def test_batch_log2_is_correctly_rounded():
    getcontext().prec = 60
    rng = np.random.default_rng(4)
    x = np.concatenate([np.exp(rng.uniform(-30, 30, 400)), 1 + rng.uniform(-2**-7, 2**-7, 200),
                        rng.integers(1, 9000, 200) / rng.integers(1, 9000, 200), [1.0, 2.0, 0.5, 0.25, 1024.0]])
    got = _load_module().log2_correctly_rounded(torch.from_numpy(x)).numpy()
    for v, g in zip(x.tolist(), got.tolist()):
        assert g == float(Decimal(v).ln() / Decimal(2).ln()), v


@pytest.mark.parametrize('seed,n,T,K,tau', [(3, 24, 400, 1, 1), (4, 16, 250, 3, 2)])
def test_batches_over_several_pairs_change_no_value(seed, n, T, K, tau):
    """The log2 of the occupied cells of consecutive pairs is one batch: every pair alone, every range of pairs
    and the pairs in another order give the same bits."""
    module = _load_module()
    x, sizes = _bins(seed, n, T, K)
    bins, counts = torch.from_numpy(x), torch.from_numpy(sizes)
    full = module.compute_pairfree(bins, counts, tau, 0, -1, libm_log2=False).numpy()
    pairs = np.array([(t, s) for t in range(n) for s in range(n) if s != t], dtype=np.int64)
    alone = np.concatenate([module.compute(bins, torch.from_numpy(pairs[p:p + 1]), counts, tau, libm_log2=False).numpy()
                            for p in range(len(pairs))])
    assert full.tobytes() == alone.tobytes()
    ranges = np.concatenate([module.compute_pairfree(bins, counts, tau, start, min(37, len(pairs) - start),
                                                     libm_log2=False).numpy() for start in range(0, len(pairs), 37)])
    assert full.tobytes() == ranges.tobytes()
    order = np.random.default_rng(seed).permutation(len(pairs))
    shuffled = module.compute(bins, torch.from_numpy(pairs[order]), counts, tau, libm_log2=False).numpy()
    assert full[order].tobytes() == shuffled.tobytes()


@pytest.mark.parametrize("form", ["scalar", "avx2", "avx512"])
def test_batch_log2_forms_equal_the_scalar_function(form):
    """Every batch form the CPU has gives the values of the scalar function, also for the last group of fewer
    lanes (every length up to 17 and every start modulo 8) and for inputs that are not positive normal numbers."""
    module = _load_module()
    if not module.log2_batch_supported(form):
        pytest.skip(f"this CPU does not have the {form} form")
    assert module.log2_batch_supported(module.log2_batch_form())
    rng = np.random.default_rng(5)
    k = np.arange(1, 20001, dtype=np.float64)
    x = np.concatenate([np.exp(rng.uniform(np.log(1e-300), np.log(1e300), 20000)),
                        1 + rng.uniform(-2**-6, 2**-6, 20000),
                        rng.integers(1, 9000, 20000) / rng.integers(1, 9000, 20000),
                        k, np.nextafter(k, 0), np.nextafter(k, np.inf), 2.0 ** np.arange(-1074, 1024),
                        [0.0, -0.0, -1.0, np.inf, -np.inf, np.nan, 5e-324, 1e-310, 1 + 2**-7, 1 - 2**-7,
                         np.nextafter(1 + 2**-7, 0), np.nextafter(1 - 2**-7, 2), np.finfo(np.float64).max]])
    x = x[rng.permutation(len(x))]
    def bits(values, which):
        return module.log2_correctly_rounded(torch.from_numpy(np.ascontiguousarray(values)), which).numpy().view(np.uint64)
    assert np.array_equal(bits(x, form), bits(x, "scalar"))
    for start in range(8):
        for length in range(18):
            part = x[start:start + length]
            assert np.array_equal(bits(part, form), bits(part, "scalar")), (start, length)
    assert np.array_equal(bits(x, "auto"), bits(x, "scalar"))
