from tenex.multivariate_histogram import multivariate_histogram_te as _multivariate_histogram_te
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest
import torch

from tenex import _hooks
from tenex.multivariate_histogram import multivariate_histogram_te

# These tests deliberately consume nearly all available device memory.
pytestmark = pytest.mark.exclusive_gpu


def cuda(test):
    return pytest.mark.cuda(pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")(test))


def _decay(half_life):
    """The decay of the accumulation as the native code takes it (the host-independent exp of the package)."""
    from tenex.kernels._loader import load_compiled
    module = load_compiled("gaussian_te_cpu", ("fixed_math",))
    return float(module.fixed_math("exp", torch.tensor([-float.fromhex("0x1.62e42fefa39efp-1") / half_life], dtype=torch.float64))[0])


def _log1p(v):
    """log(1 + v) to 50 significant digits for a finite v >= 0 of any magnitude (the series of log1p below 1e-8)."""
    v = Decimal(float(v))
    if v == 0:
        return Decimal(0)
    if v >= Decimal("1e-8"):
        return (Decimal(1) + v).ln()
    total, power, j = Decimal(0), v, 1
    while power / j > total.copy_abs() * Decimal("1e-60") or j == 1:
        total += power / j if j % 2 else -power / j
        power *= v
        j += 1
    return total


def _exact_series(x, tau):
    """z and the change of one series as the doubles nearest to their exact values: 50-digit logarithms, and the exact
    zeros of the deviations (prod (1 + x_j) == (1 + x_t)^n on exact rationals) and of the changes (equal values)."""
    getcontext().prec = 50
    n = len(x)
    logs = {v: _log1p(v) for v in set(x)}
    L = [logs[v] for v in x]
    if len(set(x)) == 1:
        return np.zeros(n), np.zeros(n)
    mean = sum(L) / n
    sd = (sum((l - mean) ** 2 for l in L) / n).sqrt()
    product = Fraction(1)
    for v in x:
        product *= 1 + Fraction(float(v))
    z = np.empty(n)
    for t in range(n):
        z[t] = 0.0 if (1 + Fraction(float(x[t]))) ** n == product else float((L[t] - mean) / sd)
    F = np.zeros(n)
    for t in range(n - tau):
        F[t] = 0.0 if x[t + tau] == x[t] else float((L[t + tau] - L[t]) / sd)
    return z, F


def _series(counts, sources, half_life, tau):
    """Exact z of every gene, its change, and the exact z of the sources (accumulated counts with a half-life)."""
    cells, steps, genes = counts.shape
    y = np.empty((cells, steps, genes))
    change = np.empty((cells, steps, genes))
    for c in range(cells):
        for g in range(genes):
            y[c, :, g], change[c, :, g] = _exact_series(counts[c, :, g].astype(float).tolist(), tau)
    if half_life is None:
        return y, y[:, :, sources], change
    decay = _decay(half_life)
    s = np.empty((cells, steps, len(sources)))
    for c in range(cells):
        for j, source in enumerate(sources):
            a, values = 0.0, []
            for t in range(steps):
                a = decay * a + float(counts[c, t, source])
                values.append(a)
            s[c, :, j], _ = _exact_series(values, tau)
    return y, s, change


def _cuts(values, nb):
    return np.quantile(values, [level / nb for level in range(1, nb)], axis=0)


def _bins(values, cuts):
    return (values[..., None] > cuts).sum(-1)


def _information(future, source, condition, nb, n_conditions):
    """CMI in bits of integer codes: sum of n log(n n_c / (n_cy n_cx)) / n."""
    table = np.zeros((n_conditions, nb, nb))
    np.add.at(table, (condition, future, source), 1)
    total = 0.0
    for c in range(n_conditions):
        t = table[c]
        cz, yc, xc = t.sum(), t.sum(1), t.sum(0)
        for y in range(nb):
            for x in range(nb):
                if t[y, x]:
                    total += t[y, x] * np.log2(t[y, x] * cz / (yc[y] * xc[x]))
    return max(total / len(future), 0.0)


def _predictions(z, values):
    """The least-squares predictions of `values` from the rows of z, computed once for each distinct row (rows with the
    same conditioning row get the same prediction, as in the estimator)."""
    unique, inverse = np.unique(z, axis=0, return_inverse=True)
    coefficients = np.linalg.lstsq(z, values, rcond=None)[0]
    return (unique @ coefficients)[inverse.reshape(-1)]


def _reference(counts, sources, tau, burn, half_life, n_pc, nb, change, summaries):
    """Every pair from its own least-squares fits (float64 NumPy), every cut over all rows. yhat and xhat are the
    predictions of F and x_i from the conditioning row."""
    cells, steps, genes = counts.shape
    y, s, change_series = _series(counts, sources, half_life, tau)
    now = slice(burn, steps - tau)
    later = slice(burn + tau, steps)
    y_now = y[:, now].reshape(-1, genes)
    y_later = y[:, later].reshape(-1, genes)
    x = s[:, now].reshape(-1, len(sources))
    n = len(x)
    pcs = np.empty((n, 0))
    if n_pc:
        flat = y.reshape(-1, genes)
        center = flat.mean(0)
        _, _, vt = np.linalg.svd(flat - center, full_matrices=False)
        pcs = (y_now - center) @ vt[:n_pc].T
    source_cuts = _cuts(s.reshape(-1, len(sources)), nb)
    own_cuts = _cuts(y.reshape(-1, genes), nb)
    future = change_series[:, now].reshape(-1, genes) if change else y_later
    future_cuts = _cuts(future, nb) if change else own_cuts
    out = np.zeros((len(sources), genes))
    for g in range(genes):
        bf = _bins(future[:, g], future_cuts[:, g])
        for i, source in enumerate(sources):
            if source == g:
                continue
            bs = _bins(x[:, i], source_cuts[:, i])
            if not summaries:
                condition = _bins(y_now[:, g], own_cuts[:, g])
                out[i, g] = _information(bf, bs, condition, nb, nb)
                continue
            others = [j for j, other in enumerate(sources) if j != i and other != g]
            z = np.column_stack((y_now[:, g], x[:, others], pcs, np.ones(n)))
            xhat = _predictions(z, x[:, i])
            yhat = _predictions(z, future[:, g])
            condition = _bins(yhat, _cuts(yhat, nb)) * nb + _bins(xhat, _cuts(xhat, nb))
            out[i, g] = _information(bf, bs, condition, nb, nb * nb)
    return out


def _counts(seed, shape, coupled=True):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rng.uniform(1, 14, shape)).astype(np.int32)
    if coupled:
        counts[:, 3:, 5] += counts[:, :-3, 1] // 2
        counts[:, 2:, 7] += counts[:, :-2, 4] // 3
    return counts


def _devices():
    return ["cpu", pytest.param(0, marks=[pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(),
                                                                         reason="CUDA required")])]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("options", [
    dict(tau=3, burn=4, half_life=12.0, n_pc=3, nb=2, change=True),
    dict(tau=2, burn=0, half_life=None, n_pc=0, nb=2, change=False),
    dict(tau=1, burn=2, half_life=None, n_pc=2, nb=3, change=True),
])
def test_summaries_match_least_squares_reference(device, options):
    """Six cells of 40 time points: every sample holds all rows (an even number of lagged rows for the summaries)."""
    counts = _counts(31, (6, 40, 9))
    sources = [1, 4, 6, 8]
    o = options
    expected = _reference(counts, sources, o["tau"], o["burn"], o["half_life"], o["n_pc"], o["nb"], o["change"], True)
    fit = multivariate_histogram_te(counts, sources, tau=o["tau"], burn_in=o["burn"], half_life=o["half_life"],
                                    n_components=o["n_pc"], num_bins=o["nb"],
                                    target_form="change" if o["change"] else "level", device=device,
                                    output_dtype="float64")
    assert fit.source_indices == tuple(sources)
    assert fit.matrix_device.dtype == torch.float64 and fit.clr_matrix_device is None
    np.testing.assert_allclose(fit.matrix, expected, rtol=1e-9, atol=1e-12)
    assert (fit.matrix[[0, 1], [1, 4]] == 0).all()


@pytest.mark.parametrize("device", _devices())
def test_target_conditioning_is_the_pairwise_histogram_te(device):
    counts = _counts(77, (5, 36, 8))
    sources = [0, 1, 4]
    for change in (True, False):
        expected = _reference(counts, sources, 3, 5, 24.0, 0, 2, change, False)
        fit = multivariate_histogram_te(counts, sources, tau=3, burn_in=5, half_life=24.0, conditioning="target",
                                        target_form="change" if change else "level", device=device,
                                        output_dtype="float64")
        np.testing.assert_allclose(fit.matrix, expected, rtol=1e-9, atol=1e-12)


def _sparse_counts(seed, cells=30, steps=40, genes=8):
    """Sparse genes: every cell of genes 0 .. 3 has one nonzero point (heights 1 .. 9), genes 4 and 5 take the values
    0, 1 and 3 (or 0, 3 and 15) with as many zeros as threes (the value 1 or 3 standardizes to exactly 0), the other
    genes are Poisson counts."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((cells, steps, genes), dtype=np.int32)
    for c in range(cells):
        for g in range(4):
            counts[c, rng.integers(steps), g] = rng.integers(1, 10)
        for g, (low, middle, high) in ((4, (0, 1, 3)), (5, (0, 3, 15))):
            values = [low] * 10 + [middle] * (steps - 20) + [high] * 10
            counts[c, :, g] = rng.permutation(values)
    counts[:, :, 6:] = rng.poisson(3.0, (cells, steps, genes - 6))
    return counts


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("options", [
    dict(half_life=None, target_form="change", conditioning="target"),
    dict(half_life=None, target_form="level", conditioning="target"),
    dict(half_life=24.0, target_form="change", conditioning="summaries", n_components=2),
    dict(half_life=None, target_form="level", conditioning="summaries", n_components=2),
])
def test_values_equal_in_exact_arithmetic_share_their_bins(device, options):
    """One-spike genes: the zeros of every cell standardize to -1/sqrt(steps - 1) whatever the height of the spike, the
    genes of values (0, 1, 3) and (0, 3, 15) give equal standardized values and changes in every cell. The scores equal
    those of the exact reference (ties are never split by a cut)."""
    counts = _sparse_counts(3)
    sources = [0, 2, 4, 6]
    o = dict(options)
    n_pc = o.pop("n_components", 0)
    summaries = o["conditioning"] == "summaries"
    change = o["target_form"] == "change"
    expected = _reference(counts, sources, 2, 3, o["half_life"], n_pc, 2, change, summaries)
    fit = multivariate_histogram_te(counts, sources, tau=2, burn_in=3, n_components=n_pc, device=device,
                                    output_dtype="float64", **o)
    np.testing.assert_allclose(fit.matrix, expected, rtol=1e-9, atol=1e-12)


def test_exact_standardization_of_tied_series():
    z, _ = _exact_series([0.0] * 39 + [5.0], 1)
    z7, _ = _exact_series([0.0] * 39 + [7.0], 1)
    assert z[0] == z7[0] == float(-1 / Decimal(39).sqrt())
    a, fa = _exact_series([0.0] * 10 + [1.0] * 20 + [3.0] * 10, 1)
    b, fb = _exact_series([0.0] * 10 + [3.0] * 20 + [15.0] * 10, 1)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(fa, fb)
    assert a[15] == 0.0


@cuda
@pytest.mark.parametrize("shape, sources, opts", [
    ((12, 50, 14), [1, 2, 4, 9, 13], dict(tau=4, burn_in=6, half_life=24.0, n_components=4)),
    ((7, 33, 9), [0, 3, 8], dict(tau=1, burn_in=0, half_life=None, n_components=0, target_form="level")),
    ((20, 61, 25), list(range(0, 25, 2)), dict(tau=3, burn_in=5, half_life=12.0, n_components=6, num_bins=3)),
    ((9, 45, 11), [2, 5, 7], dict(tau=2, burn_in=4, conditioning="target")),
    ((90, 70, 24), [1, 4, 6, 11, 17, 23], dict(tau=4, burn_in=8, half_life=24.0, n_components=5)),
])
def test_cpu_and_cuda_give_the_same_bits(shape, sources, opts):
    counts = _counts(5, shape)
    gpu = multivariate_histogram_te(counts, sources, device=0, output_dtype="float64", **opts).matrix_device.cpu()
    cpu = multivariate_histogram_te(counts, sources, device="cpu", output_dtype="float64", **opts).matrix_device
    _same_bits(gpu, cpu)
    sparse = _sparse_counts(7, cells=shape[0], steps=shape[1], genes=max(8, shape[2] // 2))
    keep = [s for s in sources if s < sparse.shape[2]] or [0, 1]
    gpu = multivariate_histogram_te(sparse, keep, device=0, output_dtype="float64", **opts).matrix_device.cpu()
    cpu = multivariate_histogram_te(sparse, keep, device="cpu", output_dtype="float64", **opts).matrix_device
    _same_bits(gpu, cpu)


def _same_bits(a, b):
    assert a.dtype == b.dtype
    view = torch.int64 if a.dtype == torch.float64 else torch.int32
    assert torch.equal(a.cpu().contiguous().view(view), b.cpu().contiguous().view(view))


def _plan_counts():
    # 30 cells x 60 time points: more lagged rows than the summary sample (5,000) and several cut and PCA blocks
    return _counts(2024, (90, 70, 24))


@cuda
def test_cells_targets_and_memory_do_not_change_the_cuda_bits(hooks):
    counts = _plan_counts()
    sources = [1, 4, 6, 11, 17, 23]
    opts = dict(tau=4, burn_in=8, half_life=24.0, n_components=5, device=0, output_dtype="float64")
    whole = multivariate_histogram_te(counts, sources, **opts)
    assert whole.memory_plan["resident_series"] == 1
    assert whole.memory_plan["cells_per_launch"] == 90 and whole.memory_plan["targets_per_block"] == 24
    for batch_cells, batch_targets in ((1, 24), (7, 5), (89, 1)):
        split = multivariate_histogram_te(counts, sources, batch_cells=batch_cells, batch_targets=batch_targets, **opts)
        assert split.memory_plan["cells_per_launch"] == batch_cells
        assert split.memory_plan["targets_per_block"] == batch_targets
        _same_bits(whole.matrix_device, split.matrix_device)
    _same_bits(whole.matrix_device, multivariate_histogram_te(torch.from_numpy(counts).cuda(0), sources, **opts).matrix_device)
    smallest = whole.memory_plan["smallest_bytes"]
    hooks(multivariate_device_bytes=smallest)
    small = multivariate_histogram_te(counts, sources, **opts)
    plan = small.memory_plan
    assert plan["available_bytes"] == smallest
    # every buffer counts whole allocator segments, so batches of a few units can take the room of one
    batches = ("cells_per_launch", "columns_per_selection", "targets_per_block")
    assert all(plan[name] <= whole.memory_plan[name] for name in batches)
    assert any(plan[name] < whole.memory_plan[name] for name in batches)
    _same_bits(whole.matrix_device, small.matrix_device)
    # a device below the smallest plan: the call runs on the host through the CPU path (the same bits), and refuses
    # only when the host cannot hold its own smallest plan either
    hooks(multivariate_device_bytes="1")
    hosted = multivariate_histogram_te(counts, sources, **opts)
    assert hosted.memory_plan["cells_on_host"] == counts.shape[0] and hosted.matrix_device.is_cuda
    _same_bits(whole.matrix_device, hosted.matrix_device)
    hooks(multivariate_host_bytes="1")
    with pytest.raises(ValueError, match="bytes of device memory for the parts that do not split.*so the call runs on "
                                         "the host.*bytes of host memory for the parts that do not split"):
        multivariate_histogram_te(counts, sources, **opts)


def _leave_free(device, free_bytes):
    """A ballast tensor that leaves about free_bytes of the device free (a real device without room)."""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info(device)[0]
    return torch.empty(max(0, free - free_bytes), dtype=torch.uint8, device=f"cuda:{device}")


@cuda
def test_a_real_device_without_room_hands_the_call_to_the_host():
    """A device with 100 MiB free (no emulation) cannot take the local memory of the kernels with the exact sums (a
    stack of several KB for every thread the device holds) nor the smallest plan: the call runs on the host through
    the CPU path with the same bits, into a result buffer that the device takes first, and memory_plan holds the plan
    of the CPU path with every cell on the host."""
    counts = np.random.default_rng(41).poisson(2.0, (12, 20, 60)).astype(np.int32)
    sources = list(range(0, 24, 2))
    opts = dict(tau=1, output_dtype="float64")
    reference = multivariate_histogram_te(counts, sources, device="cpu", **opts)
    for cuda_counts in (False, True):
        data = torch.from_numpy(counts).cuda(0) if cuda_counts else counts
        ballast = _leave_free(0, 100 << 20)
        try:
            hosted = multivariate_histogram_te(data, sources, device=0, **opts)
        finally:
            del ballast
            torch.cuda.empty_cache()
        assert hosted.memory_plan["cells_on_host"] == counts.shape[0]
        assert hosted.memory_plan["local_bytes"] == 0 and hosted.memory_plan["restarts"] == 0
        assert hosted.matrix_device.device == torch.device("cuda", 0)
        _same_bits(reference.matrix_device, hosted.matrix_device)


@cuda
def test_a_device_without_room_for_the_result_refuses_before_the_host_work():
    """After a handoff the host result needs its buffer on the device: when the device cannot take it even with the
    cached blocks of the process released, the call raises a ValueError that names the result and the free memory
    before any host work (a real device with 8 MiB free and a result of 35 MB)."""
    import time
    counts = np.random.default_rng(43).poisson(1.0, (200, 7, 4000)).astype(np.uint8)
    sources = list(range(1100))
    ballast = _leave_free(0, 8 << 20)
    try:
        start = time.perf_counter()
        with pytest.raises(ValueError, match=r"so the call runs on the host, but the device cannot take the result "
                                             r"of 35200000 bytes \(\d+ bytes free on cuda:0\)"):
            multivariate_histogram_te(counts, sources, tau=1, device=0, output_dtype="float64")
        assert time.perf_counter() - start < 30.0
    finally:
        del ballast
        torch.cuda.empty_cache()


@cuda
def test_the_call_takes_no_local_memory_and_keeps_the_stack_limit():
    """The kernels keep their exact sums within the default stack of a CUDA thread (the wide sums in a pool that the
    call plans and frees), so a call takes no local memory (local_bytes 0), never sets the stack limit, and leaves the
    free memory as it found it. Below a limit that the process lowered under the stack of the kernels, CUDA raises it
    at the first launch: the plan counts that memory, and the scores keep their bits."""
    from tenex.kernels._loader import load_compiled
    module = load_compiled("gaussian_te_cuda", ("multivariate_histogram_stack",))
    counts = np.random.default_rng(45).poisson(2.0, (10, 16, 50)).astype(np.int32)
    opts = dict(tau=1, device=0, output_dtype="float64")
    first = multivariate_histogram_te(counts, list(range(10)), **opts)     # the kernels loaded once
    base = module.multivariate_histogram_stack(0, 1024)
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    before = torch.cuda.mem_get_info(0)[0]
    fit = multivariate_histogram_te(counts, list(range(10)), **opts)
    assert fit.memory_plan["local_bytes"] == 0
    _same_bits(first.matrix_device, fit.matrix_device)
    del fit
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    assert module.multivariate_histogram_stack(0, 0) == base == 1024
    assert torch.cuda.mem_get_info(0)[0] >= before - (4 << 20)
    try:
        module.multivariate_histogram_stack(0, 256)
        low = multivariate_histogram_te(counts, list(range(10)), **opts)
        assert low.memory_plan["local_bytes"] > 0 and low.memory_plan["local_bytes"] % (2 << 20) == 0
        _same_bits(first.matrix_device, low.matrix_device)
    finally:
        module.multivariate_histogram_stack(0, 1024)


@cuda
def test_concurrent_calls_keep_their_bits_and_the_stack_limit():
    """Calls on several threads of one process on the same device give the bits of each call alone; the stack limit
    of the context is neither raised nor reset by them, also when another thread sets it while they run."""
    import threading
    from tenex.kernels._loader import load_compiled
    module = load_compiled("gaussian_te_cuda", ("multivariate_histogram_stack",))
    rng = np.random.default_rng(49)
    cases = [(rng.poisson(2.0, (16, 30, 90)).astype(np.int32), list(range(0, 36, 2))),
             (rng.poisson(1.5, (24, 25, 120)).astype(np.int32), list(range(25))),
             (rng.poisson(3.0, (40, 12, 60)).astype(np.int32), list(range(12)))]
    opts = dict(tau=1, device=0, output_dtype="float64", half_life=4.0)
    alone = [multivariate_histogram_te(c, s, **opts).matrix_device.cpu() for c, s in cases]
    module.multivariate_histogram_stack(0, 1024)
    results, errors = {}, []

    def run(i):
        try:
            results[i] = multivariate_histogram_te(cases[i % 3][0], cases[i % 3][1], **opts).matrix_device.cpu()
        except Exception as error:    # noqa: BLE001
            errors.append(error)

    try:
        threads = [threading.Thread(target=run, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        module.multivariate_histogram_stack(0, 2048)          # another thread of the process sets it meanwhile
        for t in threads:
            t.join()
        assert not errors, errors
        for i in range(6):
            _same_bits(alone[i % 3], results[i])
        assert module.multivariate_histogram_stack(0, 0) == 2048
    finally:
        module.multivariate_histogram_stack(0, 1024)


@pytest.mark.slow
@cuda
def test_cuda_counts_on_the_host_are_read_a_pass_at_a_time(hooks):
    """CUDA counts that run on the host (device="cpu" or a handoff) stay on their device: the CPU path copies the
    cells of one pass at a time, and its host plan counts that copy. A host that holds the smallest plan of the CPU
    path but not a copy of all counts gives the same bits; one byte less raises a ValueError before any work."""
    counts = np.random.default_rng(47).poisson(2.0, (6000, 12, 30)).astype(np.int64)
    sources = list(range(0, 12, 2))
    opts = dict(tau=1, output_dtype="float64")
    reference = multivariate_histogram_te(counts, sources, device="cpu", **opts)
    cuda_counts = torch.from_numpy(counts).cuda(0)
    planned = multivariate_histogram_te(cuda_counts, sources, device="cpu", **opts)
    _same_bits(reference.matrix_device, planned.matrix_device)
    smallest = planned.memory_plan["smallest_bytes"]
    assert smallest < counts.nbytes, (smallest, counts.shape, counts.nbytes, planned.memory_plan)
    hooks(multivariate_host_bytes=smallest)
    on_cpu = multivariate_histogram_te(cuda_counts, sources, device="cpu", **opts)
    assert on_cpu.memory_plan["cells_per_launch"] < counts.shape[0], (smallest, on_cpu.memory_plan)
    _same_bits(reference.matrix_device, on_cpu.matrix_device)
    hooks(multivariate_device_bytes="1")
    hosted = multivariate_histogram_te(cuda_counts, sources, device=0, **opts)
    assert hosted.memory_plan["cells_on_host"] == counts.shape[0] and hosted.matrix_device.is_cuda, hosted.memory_plan
    _same_bits(reference.matrix_device, hosted.matrix_device)
    hooks(multivariate_host_bytes=smallest - 1)
    with pytest.raises(ValueError, match="so the call runs on the host, and there: .*bytes of host memory"):
        multivariate_histogram_te(cuda_counts, sources, device=0, **opts)


# The first lines of every child script that relies on SIGINT: the default Python handler for SIGINT. A runner that
# ignores SIGINT (a background job, nohup, a CI step without job control) passes the ignored disposition to its
# children, and Python then installs no handler (no KeyboardInterrupt, and no handler for a library to chain to).
_DEFAULT_SIGINT = "import signal as _signal\n_signal.signal(_signal.SIGINT, _signal.default_int_handler)\n"


_CLR_ROOM_SCRIPT = """
import ctypes
import glob
import hashlib
import json
import os
import sys

import numpy as np
import torch

from tenex.multivariate_histogram import multivariate_histogram_te

leave = int(sys.argv[1])
counts = np.random.default_rng(5).poisson(3.0, (10, 40, 300)).astype(np.int32)
sources = list(range(0, 300, 3))
held = torch.empty(1 << 20, dtype=torch.uint8, device="cuda:0")
torch.cuda.synchronize(0)
blocks = []
if leave >= 0:
    # a ballast outside the PyTorch cache that leaves `leave` bytes free
    runtime = ctypes.CDLL(sorted(glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "*", "lib",
                                                         "libcudart.so*")))[0])
    block = ctypes.c_void_p()
    if runtime.cudaMalloc(ctypes.byref(block), ctypes.c_size_t(max(0, torch.cuda.mem_get_info(0)[0] - leave
                                                                       - (64 << 20)))) == 0:
        blocks.append(block)
    while torch.cuda.mem_get_info(0)[0] >= leave + (2 << 20):
        block = ctypes.c_void_p()
        if runtime.cudaMalloc(ctypes.byref(block), ctypes.c_size_t(2 << 20)) != 0:
            break
        blocks.append(block)
free = torch.cuda.mem_get_info(0)[0]
try:
    fit = multivariate_histogram_te(counts, sources, device=0, tau=1, n_components=4, output_dtype="float32", clr=True)
    scores = fit.clr_matrix
    out = {"outcome": "ran", "scores": hashlib.sha256(scores.tobytes()).hexdigest()[:16],
           "smallest": fit.memory_plan["smallest_bytes"], "host": fit.memory_plan["cells_on_host"]}
except (ValueError, torch.OutOfMemoryError) as error:
    out = {"outcome": "refused", "type": type(error).__name__, "text": str(error)[:200]}
except Exception as error:      # noqa: BLE001
    out = {"outcome": "failed", "type": type(error).__name__, "text": str(error)[:300]}
out["free"] = free
print(json.dumps(out), flush=True)
"""


@cuda
def test_clr_on_a_device_without_room_for_its_first_use_runs_or_refuses_before_any_work():
    """Check that first-use CLR kernel memory is included in the plan.

    Each fresh process must reproduce the unrestricted scores or report insufficient
    memory with ValueError or torch.OutOfMemoryError."""
    import ctypes  # noqa: F401
    import glob
    import json
    import os
    import subprocess
    import sys
    if not glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "*", "lib", "libcudart.so*")):
        pytest.skip("the CUDA runtime of the PyTorch wheel is not found")
    env = dict(os.environ)
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)

    def run(leave):
        done = subprocess.run([sys.executable, "-c", _CLR_ROOM_SCRIPT, str(leave)], capture_output=True, text=True,
                              timeout=600, env=env)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout.strip().splitlines()[-1])

    roomy = run(-1)
    assert roomy["outcome"] == "ran", roomy
    mib = 1 << 20
    for leave in (6 * mib, 12 * mib, 24 * mib, 48 * mib, 96 * mib, 144 * mib, roomy["smallest"],
                  roomy["smallest"] + 4 * mib):
        out = run(leave)
        assert out["outcome"] == "refused" or (out["outcome"] == "ran" and out["scores"] == roomy["scores"]), \
            (leave, roomy, out)


def _long_host_call_script(route, interrupt):
    """A long mHTE call on the host (device="cpu", or the host work of a handoff: CUDA counts, a device of 1 byte
    emulated by the hook multivariate_device_bytes) that prints 'start' before the call and then 'interrupted' or
    'finished' with the seconds from the start of the call; with `interrupt`, a thread of the child calls
    _thread.interrupt_main() 3 s after 'start'."""
    call = ("multivariate_histogram_te(counts, list(range(150)), tau=1, n_components=4, device='cpu')"
            if route == "cpu" else
            "multivariate_histogram_te(torch.from_numpy(counts).cuda(0), list(range(150)), tau=1, n_components=4, "
            "device=0)")
    handoff = "_hooks.apply({'multivariate_device_bytes': '1'})\n" if route == "handoff" else ""
    timer = ("import _thread, threading\n"
             "threading.Timer(3.0, _thread.interrupt_main).start()\n") if interrupt else ""
    return (_DEFAULT_SIGINT +
            "import time\n"
            "import numpy as np, torch\n"
            "from tenex import _hooks\n"
            "from tenex.multivariate_histogram import multivariate_histogram_te\n"
            + handoff +
            "counts = np.random.default_rng(3).poisson(2.0, (3000, 40, 400)).astype(np.int32)\n"
            "print('start', flush=True)\n"
            + timer +
            "began = time.perf_counter()\n"
            "try:\n"
            f"    {call}\n"
            "    print('finished', round(time.perf_counter() - began, 3), flush=True)\n"
            "except KeyboardInterrupt:\n"
            "    print('interrupted', round(time.perf_counter() - began, 3), flush=True)\n")


@pytest.mark.parametrize("how", ["sigint", "interrupt_main"])
@pytest.mark.parametrize("route", ["cpu", "handoff"])
def test_an_interrupt_ends_the_host_work_within_a_pass(tmp_path, route, how):
    """Both SIGINT and interrupt_main must stop CPU work within a pass, including a CUDA handoff."""
    import signal
    import subprocess
    import sys
    import time
    if route == "handoff" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if how == "sigint" and sys.platform == "win32":
        pytest.skip("SIGINT to a child process is POSIX")
    script = tmp_path / "long_call.py"
    script.write_text(_long_host_call_script(route, interrupt=how == "interrupt_main"))
    if how == "interrupt_main":
        done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600)
        words = done.stdout.split()
        detail = dict(rc=done.returncode, out=done.stdout, err=done.stderr[-2000:])
        assert words[:2] == ["start", "interrupted"], detail
        _assert_cut_short(tmp_path, route, float(words[2]) - 3.0, 3.0, 5.0, detail)
        return
    process = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True)
    assert process.stdout.readline().strip() == "start"
    started = time.perf_counter()
    time.sleep(3.0)
    sent = time.perf_counter()
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=300)
    waited = time.perf_counter() - sent
    words = out.split()
    detail = dict(rc=process.returncode, out=out, sent_after=round(sent - started, 3), waited=round(waited, 3),
                  err=err[-2000:])
    assert words[:1] == ["interrupted"], detail
    _assert_cut_short(tmp_path, route, waited, sent - started, 8.0, detail)


def _assert_cut_short(tmp_path, route, waited, sent_at, bound, detail):
    """The interrupt ended the call within its current parallel loop, not at its end: it took less than `bound` seconds
    from the interrupt to the end of the call, or, on a host so loaded that it did not (the loops of the call then take
    longer too), less than half of the rest of the same call without an interrupt, measured in a new process right
    after (an interrupt seen only at the end of the call takes all of that rest)."""
    import subprocess
    import sys
    if waited < bound:
        return
    script = tmp_path / "long_call_baseline.py"
    script.write_text(_long_host_call_script(route, interrupt=False))
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=1200)
    words = done.stdout.split()
    assert words[:2] == ["start", "finished"], (done.stdout, done.stderr[-2000:])
    rest = float(words[2]) - sent_at
    assert waited < 0.5 * rest, dict(detail, uninterrupted=float(words[2]))


@cuda
def test_passes_without_resident_series_reuse_the_host_cache(hooks):
    """Without resident series the first pass keeps the standardized series in pinned host memory and the later passes
    copy them back instead of standardizing the counts again: the bits of the whole plan, of the cache in pageable
    memory when the pinning fails, and of the plan without host room for the cache next to the other host memory of
    the call (every pass standardizes its cells, the exact values of undecided series from the first pass), and a
    ValueError when the host has no room for the zero test of one target. Gene 2 is constant up to one value an ulp
    lower in every cell (exact values on the host)."""
    counts = _counts(5, (60, 200, 30)).astype(np.float64)
    counts[:, :, 2] = 5.0
    counts[np.arange(60), np.random.default_rng(1).integers(1, 199, 60), 2] = np.nextafter(5.0, 0.0)
    sources = [1, 2, 4, 6, 11, 17, 23]
    opts = dict(tau=4, burn_in=8, half_life=24.0, n_components=5, device=0, output_dtype="float64")
    whole = multivariate_histogram_te(counts, sources, **opts)
    hooks(multivariate_device_bytes=whole.memory_plan["smallest_bytes"])
    cached = multivariate_histogram_te(counts, sources, **opts)
    assert cached.memory_plan["resident_series"] == 0 and cached.memory_plan["cached_series"] == 1
    assert cached.memory_plan["passes"] > 3
    _same_bits(whole.matrix_device, cached.matrix_device)
    hooks(multivariate_pinned_bytes="1")
    pageable = multivariate_histogram_te(counts, sources, **opts)
    assert pageable.memory_plan["cached_series"] == 2
    _same_bits(whole.matrix_device, pageable.matrix_device)
    hooks(multivariate_pinned_bytes=None)
    # a host room of half the cache (standardized series, accumulated counts and changes of all cells): no cache, while
    # the zero test of the coefficients (a few hundred KB here) still fits
    cells, steps, genes = counts.shape
    hooks(multivariate_host_bytes=cells * steps * (2 * genes + len(sources)) * 8 // 2)
    again = multivariate_histogram_te(counts, sources, **opts)
    assert again.memory_plan["cached_series"] == 0
    _same_bits(whole.matrix_device, again.matrix_device)
    # and a host room below the zero test of one target: a ValueError before any work (with the device room of the
    # whole plan: at the smallest device room the PCA covariance would need the host, which has no room either)
    hooks(multivariate_device_bytes=None)
    hooks(multivariate_host_bytes="1")
    with pytest.raises(ValueError, match="bytes of host memory for the output and the exact sums of the zero test"):
        multivariate_histogram_te(counts, sources, **opts)


@cuda
def test_a_nearly_full_device_runs_in_small_batches():
    """A tensor of another user of the device leaves only the smallest plan free: the call runs (cached blocks of its
    stages are released between them) with the bits of the whole plan."""
    counts = _plan_counts()
    sources = [1, 4, 6, 11, 17, 23]
    opts = dict(tau=4, burn_in=8, half_life=24.0, n_components=5, device=0, output_dtype="float64", clr=True)
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(0)
    whole = multivariate_histogram_te(counts, sources, **opts)
    reserve = max(0, free - whole.memory_plan["available_bytes"])
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(0)
    filler = torch.empty(max(0, free - whole.memory_plan["smallest_bytes"] - reserve - (64 << 20)), dtype=torch.uint8,
                         device="cuda:0")
    try:
        tight = multivariate_histogram_te(counts, sources, **opts)
    finally:
        del filler
        torch.cuda.empty_cache()
    assert tight.memory_plan["available_bytes"] < whole.memory_plan["available_bytes"]
    _same_bits(whole.matrix_device, tight.matrix_device)
    _same_bits(whole.clr_matrix_device, tight.clr_matrix_device)


@cuda
def test_memory_taken_during_a_call_restarts_it_with_smaller_plans(hooks):
    """A call whose stage finds the planned memory taken (the hook multivariate_hte_taken emulates another process at the
    first stage of the first attempts) starts again with a smaller plan and gives the bits of an undisturbed call.
    When every attempt loses its memory, the plans shrink until the smallest one no longer fits the device, after
    finitely many restarts, and the call then runs on the host through the CPU path with the same bits."""
    counts = _plan_counts()
    sources = [1, 4, 6, 11, 17, 23]
    opts = dict(tau=4, burn_in=8, half_life=24.0, n_components=5, device=0, output_dtype="float64", clr=True)
    whole = multivariate_histogram_te(counts, sources, **opts)
    assert whole.memory_plan["restarts"] == 0
    previous = whole.memory_plan["available_bytes"]
    # each restart plans within half of the memory above the smallest plan that the failed plan counted on, so the
    # attempts reach the smallest plan within about log2 of that span in pages; when it fails too, the host takes over
    bound = max(1, (previous - whole.memory_plan["smallest_bytes"]) // (2 << 20)).bit_length() + 1
    attempts = 0
    while True:
        attempts += 1
        assert attempts <= bound, (attempts, bound)
        hooks(multivariate_hte_taken=attempts)
        restarted = multivariate_histogram_te(counts, sources, **opts)
        _same_bits(whole.matrix_device, restarted.matrix_device)
        _same_bits(whole.clr_matrix_device, restarted.clr_matrix_device)
        if restarted.memory_plan["cells_on_host"]:
            break
        assert restarted.memory_plan["restarts"] == attempts
        # every restart plans with less memory than the plan before it counted on
        assert restarted.memory_plan["available_bytes"] < previous
        previous = restarted.memory_plan["available_bytes"]
    assert attempts > 1
    hooks(multivariate_hte_taken=10 ** 9)
    hosted = multivariate_histogram_te(counts, sources, **opts)
    assert hosted.memory_plan["cells_on_host"] == counts.shape[0]
    _same_bits(whole.matrix_device, hosted.matrix_device)
    _same_bits(whole.clr_matrix_device, hosted.clr_matrix_device)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="usleep of the C library with the GIL held (ctypes.PyDLL)")
@pytest.mark.parametrize("caller", ["main", "other"])
def test_a_thread_that_holds_the_gil_does_not_pace_the_cpu_path(caller):
    """The CPU path takes no GIL while it computes: it polls the signals of Python through a flag that a C handler sets
    (only on the main thread, and it takes the GIL only once the flag is set) and reads the host memory in native code.
    A thread that holds the GIL for 0.5 s at a time (usleep of the C library called with the GIL held, no CPU used) then
    costs a call only the few times its Python wrapper needs the GIL, each at most 0.5 s, on the main thread or on
    another thread (the build that polled with the GIL every 50 ms, or that read the host memory in Python, waited for
    the GIL every 50 ms or at every file read)."""
    import ctypes
    import threading
    import time
    libc = ctypes.PyDLL(None)
    hold = 0.5
    counts = np.random.default_rng(29).poisson(2.0, (300, 40, 300)).astype(np.int32)
    opts = dict(tau=1, n_components=4, device="cpu")
    multivariate_histogram_te(counts, list(range(100)), **opts)
    start = time.perf_counter()
    quiet = multivariate_histogram_te(counts, list(range(100)), **opts)
    quiet_seconds = time.perf_counter() - start
    stop = threading.Event()

    def hold_the_gil():
        while not stop.is_set():
            libc.usleep(int(hold * 1e6))

    result = {}

    def call():
        begin = time.perf_counter()
        result["fit"] = multivariate_histogram_te(counts, list(range(100)), **opts)
        result["seconds"] = time.perf_counter() - begin

    if caller == "main":
        thread = threading.Thread(target=hold_the_gil)
        thread.start()
        try:
            time.sleep(0.2)
            call()
        finally:
            stop.set()
            thread.join()
    else:
        thread = threading.Thread(target=call)
        thread.start()
        while thread.is_alive():
            libc.usleep(int(hold * 1e6))
        thread.join()
    _same_bits(quiet.matrix_device, result["fit"].matrix_device)
    assert result["seconds"] < quiet_seconds * 1.25 + 12 * hold, (quiet_seconds, result["seconds"])


@cuda
def test_the_handoff_message_names_the_smallest_device_plan():
    """When the device cannot take even the result after a handoff, the ValueError names the smallest need of the
    device path (smallest_bytes of the call, the setup included), not only a part of it."""
    counts = np.random.default_rng(37).poisson(2.0, (30, 40, 2000)).astype(np.int32)
    sources = list(range(0, 2000, 4))
    opts = dict(tau=1, n_components=4, device=0, output_dtype="float64")    # a result of 8,000,000 bytes
    multivariate_histogram_te(counts, sources, **opts)
    smallest = multivariate_histogram_te(counts, sources, **opts).memory_plan["smallest_bytes"]
    ballast = _leave_free(0, 4 << 20)
    try:
        with pytest.raises(ValueError, match=f"needs {smallest} bytes of device memory.*cannot take the result"):
            multivariate_histogram_te(counts, sources, **opts)
    finally:
        del ballast
        torch.cuda.empty_cache()


_EDGE_SCRIPT = """
import ctypes
import sys

import numpy as np
import torch

from tenex.kernels._loader import selected_aot

module = selected_aot("gaussian_te_cuda", ("multivariate_int8_covariance_at",))
torch.zeros(1, device="cuda:0")
cuda = ctypes.CDLL("libcuda.so.1")


class Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class Flags(ctypes.Structure):
    _fields_ = [("compression", ctypes.c_ubyte), ("rdma", ctypes.c_ubyte), ("usage", ctypes.c_ushort),
                ("reserved", ctypes.c_ubyte * 4)]


class Prop(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("handles", ctypes.c_int), ("location", Location), ("meta", ctypes.c_void_p),
                ("flags", Flags)]


class Access(ctypes.Structure):
    _fields_ = [("location", Location), ("flags", ctypes.c_int)]


def check(rc, what):
    assert rc == 0, (what, rc)


prop = Prop()
prop.type = 1
prop.location.type = 1
prop.location.id = torch.cuda.current_device()
granularity = ctypes.c_size_t()
check(cuda.cuMemGetAllocationGranularity(ctypes.byref(granularity), ctypes.byref(prop), 0), "granularity")
page = granularity.value


def at_end(data):
    # device memory that holds `data` and ends at the end of a mapped range, with unmapped address space after it
    mapped = (data.nbytes + page - 1) // page * page
    base = ctypes.c_uint64()
    check(cuda.cuMemAddressReserve(ctypes.byref(base), ctypes.c_size_t(mapped + 4 * page), ctypes.c_size_t(0),
                                   ctypes.c_uint64(0), ctypes.c_uint64(0)), "reserve")
    handle = ctypes.c_uint64()
    check(cuda.cuMemCreate(ctypes.byref(handle), ctypes.c_size_t(mapped), ctypes.byref(prop), ctypes.c_uint64(0)),
          "create")
    check(cuda.cuMemMap(base, ctypes.c_size_t(mapped), ctypes.c_size_t(0), handle, ctypes.c_uint64(0)), "map")
    access = Access()
    access.location = prop.location
    access.flags = 3
    check(cuda.cuMemSetAccess(base, ctypes.c_size_t(mapped), ctypes.byref(access), ctypes.c_size_t(1)), "access")
    address = base.value + mapped - data.nbytes
    check(cuda.cuMemcpyHtoD_v2(ctypes.c_uint64(address), data.ctypes.data_as(ctypes.c_void_p),
                               ctypes.c_size_t(data.nbytes)), "copy")
    return address


rng = np.random.default_rng(41)
for genes, rows, width in ((16, 320, 16), (32, 320, 32), (48, 640, 16), (144, 1024, 144), (256, 4096, 64)):
    digits = rng.integers(-64, 65, (9 * genes, rows), dtype=np.int8)
    b0 = genes - width
    reference = [(digits.astype(np.int64) @ digits[i * genes + b0:i * genes + b0 + width].astype(np.int64).T)
                 for i in range(9)]
    a = at_end(digits)
    for name, sums_place in (("digits at the end", "normal"), ("sums at the end", "end")):
        if sums_place == "end":
            sums_address = at_end(np.zeros(9 * 9 * genes * width, dtype=np.int32))
            keep = None
        else:
            keep = torch.zeros(9 * 9 * genes * width, dtype=torch.int32, device="cuda:0")
            sums_address = keep.data_ptr()
        module.multivariate_int8_covariance_at(a, sums_address, genes, rows, b0, width, 0)
        out = np.empty(9 * 9 * genes * width, dtype=np.int32)
        check(cuda.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(sums_address),
                                   ctypes.c_size_t(out.nbytes)), "copy back")
        blocks = out.reshape(9, width, 9 * genes)
        assert all(np.array_equal(blocks[i].T, reference[i]) for i in range(9)), (genes, rows, width, name)
    print("ok", genes, rows, width, flush=True)
print("done")
"""


@cuda
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the virtual memory API through libcuda.so.1")
def test_the_int8_covariance_reads_nothing_past_its_digits():
    """The int8 products of the PCA covariance (mHTE and mGTE) read only their digits and write only their sums: with
    the digits, or the sums, ending exactly at the end of a mapped range of the CUDA virtual memory API (unmapped
    address space after it, as a block at the end of a segment of the caching allocator), every product finishes with
    the integer sums of a host reference, for the 16-gene design of the lock review (144 x 320 digits) and larger
    ones. One strided batched GEMM with the same A for every batch, as before, read past the digits on the RTX PRO
    6000 (they ended 11,776 bytes before the end of a segment in the lock review sweep that faulted) and lost the
    context there. A new process runs the products (a fault ends its context)."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _EDGE_SCRIPT], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0 and done.stdout.strip().endswith("done"), (done.stdout[-1000:], done.stderr[-2000:])


_SIGNAL_SCRIPT = _DEFAULT_SIGINT + """
import os
import signal
import sys
import threading
import time

import numpy as np

import tenex as tnx, tenex.multivariate_histogram
from tenex.kernels._loader import load_compiled

module = load_compiled("histogram_te_cpu", ("install_test_signal_handler",))
small = np.random.default_rng(3).poisson(2.0, (40, 20, 60)).astype(np.int32)
large = np.random.default_rng(3).poisson(2.0, (3000, 40, 400)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu")
if sys.argv[1] == "between":
    __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(small, list(range(10)), **kw)
    module.install_test_signal_handler("chain_plain")
    __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(small, list(range(10)), **kw)
    try:
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(5)
        print("sleep finished", flush=True)
    except KeyboardInterrupt:
        print("sleep KeyboardInterrupt", module.test_signal_handler_runs(), flush=True)
elif sys.argv[1] == "before":
    module.install_test_signal_handler("chain_info")
if sys.argv[1] != "none":
    threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
start = time.time()
try:
    __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(large, list(range(150)), **kw)
    print("call finished", round(time.time() - start, 2), flush=True)
except KeyboardInterrupt:
    print("call KeyboardInterrupt", round(time.time() - start - 1.0, 2), flush=True)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="sigaction (POSIX)")
@pytest.mark.parametrize("when", ["between", "before"])
def test_ctrl_c_ends_a_call_beside_the_sigint_handler_of_another_library(when):
    """A library installs its own SIGINT handler: one that chains (a plain handler) between two calls, which saves the
    handler of the package as the action before it, or one that chains with SA_SIGINFO before the first call. Ctrl-C
    still raises KeyboardInterrupt in time.sleep (each handler runs once: the build that chained its handler in front
    of the library's again at the next call looped between the two with SIGINT blocked) and ends a long call within
    its current parallel loop (the build that did not chain in front of an SA_SIGINFO handler saw it only at the end of
    the call). A new process runs it (a loop would hang it)."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _SIGNAL_SCRIPT, when], capture_output=True, text=True, timeout=600)
    lines = done.stdout.split("\n")
    if when == "between":
        assert "sleep KeyboardInterrupt 1" in lines, (done.stdout, done.stderr[-2000:])
    call = [line for line in lines if line.startswith("call ")]
    assert call and call[0].startswith("call KeyboardInterrupt"), (done.stdout, done.stderr[-2000:])
    waited = float(call[0].split()[-1])
    if waited >= 10.0:
        # a loaded host: the interrupt must still have cut the call short (less than half of the rest of the same
        # call without an interrupt, measured in a new process right after; an interrupt seen only at the end of the
        # call takes all of it)
        whole = subprocess.run([sys.executable, "-c", _SIGNAL_SCRIPT, "none"], capture_output=True, text=True,
                               timeout=1200)
        finished = [line for line in whole.stdout.split("\n") if line.startswith("call finished")]
        assert finished, (whole.stdout, whole.stderr[-2000:])
        assert waited < 0.5 * (float(finished[0].split()[-1]) - 1.0), (done.stdout, whole.stdout)


def test_the_count_check_of_host_counts_matches_the_reductions_of_pytorch():
    """The count check of host counts runs one native pass on the host threads of the package (count_range): its
    smallest and largest count and its NaN flag match torch.aminmax and torch.isnan for every count type, over pieces
    of the counts and their ends, with infinities, signed zeros and subnormal values; invalid counts still raise."""
    from tenex.kernels._loader import load_compiled
    module = load_compiled("histogram_te_cpu", ("count_range",))
    rng = np.random.default_rng(71)
    for dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float32, torch.float64):
        for n in (1, 7, (1 << 18) - 1, 1 << 18, (1 << 18) + 3, 3 * (1 << 18) + 5):
            if dtype.is_floating_point:
                values = torch.from_numpy(rng.normal(0.0, 3.0, n)).to(dtype)
            else:
                info = torch.iinfo(dtype)
                values = torch.from_numpy(rng.integers(max(info.min, -1000), min(info.max, 1000), n)).to(dtype)
            low, high, nan = module.count_range(values)
            expected = torch.aminmax(values)
            assert (low, high, nan) == (float(expected[0]), float(expected[1]), False), (dtype, n)
            if dtype.is_floating_point and n > 2:
                for special in (float("nan"), float("inf"), -float("inf"), -0.0, 4e-320 if dtype == torch.float64 else 1e-40):
                    changed = values.clone()
                    changed[n - 1] = special
                    low, high, nan = module.count_range(changed)
                    finite = changed[~torch.isnan(changed)]
                    assert nan == bool(torch.isnan(changed).any()), (dtype, n, special)
                    assert (low, high) == (float(finite.min()), float(finite.max())), (dtype, n, special)
    for bad in (np.array([[[1.0, np.nan]]]), np.array([[[1.0, -1e-320]]]), np.array([[[2, -1]]], dtype=np.int64),
                np.array([[[np.inf, 1.0]]])):
        counts = np.repeat(bad, 12, axis=1)
        with pytest.raises(ValueError, match="finite and nonnegative"):
            multivariate_histogram_te(counts, [0], tau=1, device="cpu")


_FAULTHANDLER_SCRIPT = _DEFAULT_SIGINT + """
import faulthandler
import os
import signal
import time

import numpy as np

import tenex as tnx, tenex.multivariate_histogram
from tenex import multivariate_histogram as mh
from tenex.kernels._loader import load_compiled

module = load_compiled("histogram_te_cpu", ("signal_handler_address",))
python_handler, _ = mh._python_signals(module)
print("python handler", python_handler != 0 and python_handler == module.signal_handler_address(signal.SIGINT),
      flush=True)
runs = []
signal.signal(signal.SIGUSR1, lambda signum, frame: runs.append(signum))
small = np.random.default_rng(3).poisson(2.0, (40, 20, 60)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu")
__import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(small, list(range(10)), **kw)
faulthandler.register(signal.SIGUSR1, chain=True, all_threads=False)
__import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(small, list(range(10)), **kw)
for _ in range(2):
    os.kill(os.getpid(), signal.SIGUSR1)
    time.sleep(0.5)
print("runs", len(runs), flush=True)
"""


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGUSR1"), reason="SIGUSR1 (POSIX)")
def test_a_python_handler_runs_after_faulthandler_chains_to_the_handler_of_the_package():
    """faulthandler.register(chain=True) after a call saves the handler of the package as the action before its own.
    The next call leaves that handler in front (it chains only in front of the C handler of Python itself, which the
    call finds by its address, or on a signal it never chained): each SIGUSR1 then dumps once and runs the Python
    handler once. The build that chained in front of every handler in the module of Python put its handler in front of
    faulthandler's: the Python handler never ran, and the second signal looped until the process crashed."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _FAULTHANDLER_SCRIPT], capture_output=True, text=True, timeout=300)
    lines = done.stdout.split("\n")
    assert done.returncode == 0, (done.returncode, done.stdout, done.stderr[-2000:])
    assert "python handler True" in lines and "runs 2" in lines, (done.stdout, done.stderr[-2000:])
    assert done.stderr.count("most recent call first") == 2, done.stderr[-2000:]


_FAULTHANDLER_BEFORE_SCRIPT = """
import faulthandler
import os
import signal
import threading
import time

import numpy as np

import tenex as tnx, tenex.multivariate_histogram

runs = []
signal.signal(signal.SIGUSR1, lambda signum, frame: runs.append(time.time()))
faulthandler.register(signal.SIGUSR1, chain=True, all_threads=False)
small = np.random.default_rng(3).poisson(2.0, (40, 20, 60)).astype(np.int32)
large = np.random.default_rng(3).poisson(2.0, (3000, 40, 400)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu")
__import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(small, list(range(10)), **kw)
os.kill(os.getpid(), signal.SIGUSR1)
time.sleep(0.5)
print("between calls", len(runs), flush=True)
sent = []
ended = threading.Event()


def fire():
    # the first signal 1 s into the call; the second 0.5 s after the handler of the first ran, so that the two
    # signals cannot merge on a loaded host (none is sent after the call ended)
    time.sleep(1.0)
    for _ in range(2):
        if ended.is_set():
            return
        sent.append(time.time())
        os.kill(os.getpid(), signal.SIGUSR1)
        while len(runs) - before < len(sent) and not ended.is_set():
            time.sleep(0.01)
        time.sleep(0.5)


helper = threading.Thread(target=fire)
before = len(runs)
helper.start()
start = time.time()
__import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(large, list(range(150)), **kw)
end = time.time()
ended.set()
helper.join()
during = [t for t in runs[before:] if t < end]
print("call", round(end - start, 2), "sent", len([t for t in sent if t < end]), "ran during the call", len(during),
      "latencies", [round(r - s, 2) for r, s in zip(during, sent)], flush=True)
"""


@pytest.mark.slow
@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGUSR1"), reason="SIGUSR1 (POSIX)")
def test_each_signal_runs_its_python_handler_during_a_call_behind_faulthandler():
    """faulthandler.register(chain=True) before the first call: the call chains in front of it once, and faulthandler
    installs itself again after the first signal, so its handler, not ours, sits in front at the next call. That call
    then takes the GIL at every poll: two SIGUSR1 during a long call each run the Python handler within a poll of the
    call. The build that polled only the flag of its own handler ran the handler once, after the call (the two
    signals merged)."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _FAULTHANDLER_BEFORE_SCRIPT], capture_output=True, text=True,
                          timeout=600)
    lines = done.stdout.split("\n")
    assert done.returncode == 0 and "between calls 1" in lines, (done.stdout, done.stderr[-2000:])
    call = [line for line in lines if line.startswith("call ")]
    assert call, (done.stdout, done.stderr[-2000:])
    words = call[0].split()
    # every signal sent during the call ran its handler during the call, each within a poll of the call: less than
    # 1 s, or on a loaded host (whose loops take longer, and so the call) less than a fifth of the call
    assert words[8] == words[3], call[0]
    if float(words[1]) > 4.0:                     # a call long enough for both signals on an idle host
        assert words[3] == "2", call[0]
    latencies = [float(x.strip("[],")) for x in words[10:] if x.strip("[],")]
    assert all(x < max(1.0, 0.2 * float(words[1])) for x in latencies), call[0]


_SIGNAL_MIX_SCRIPT = _DEFAULT_SIGINT + """
import os
import signal
import threading
import time

import numpy as np

import tenex as tnx, tenex.multivariate_histogram
from tenex.kernels._loader import load_compiled

module = load_compiled("histogram_te_cpu", ("install_test_signal_handler",))
runs = []
signal.signal(signal.SIGUSR1, lambda signum, frame: runs.append(signum))
module.install_test_signal_handler("chain_plain_slow")
small = np.random.default_rng(3).poisson(2.0, (40, 20, 60)).astype(np.int32)
large = np.random.default_rng(3).poisson(2.0, (3000, 40, 400)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu")
__import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(small, list(range(10)), **kw)
main = threading.main_thread().ident


def fire():
    time.sleep(1.0)
    signal.pthread_kill(main, signal.SIGINT)
    time.sleep(0.05)
    signal.pthread_kill(main, signal.SIGUSR1)


helper = threading.Thread(target=fire)
helper.start()
try:
    __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(large, list(range(150)), **kw)
    print("call finished", flush=True)
except KeyboardInterrupt:
    print("call KeyboardInterrupt", flush=True)
helper.join()
for _ in range(10):
    time.sleep(0.1)
print("library", module.test_signal_handler_runs(), "usr1", len(runs), flush=True)
"""


@pytest.mark.skipif(not hasattr(__import__("signal"), "pthread_kill"), reason="pthread_kill (POSIX)")
def test_a_signal_during_the_handler_of_another_signal_still_runs_its_python_handler():
    """A library SIGINT handler that runs 300 ms before it chains to Python's, installed before the first call; 50 ms
    into it SIGUSR1 (with a Python handler) arrives on the same thread. The handler of the package returns at once only
    when the same signal re-enters it, so SIGUSR1 runs its Python handler, and SIGINT still ends the call. The build
    with one re-entry flag for all signals dropped SIGUSR1."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _SIGNAL_MIX_SCRIPT], capture_output=True, text=True, timeout=600)
    lines = done.stdout.split("\n")
    assert "call KeyboardInterrupt" in lines and "library 1 usr1 1" in lines, (done.stdout, done.stderr[-2000:])


_LATE_FORK_SCRIPT = """
import hashlib
import os
import sys
import time

import numpy as np
import torch

torch.mm(torch.ones(1000, 1000), torch.ones(1000, 1000))        # the OpenMP threads of the parent
counts = np.random.default_rng(5).poisson(2.0, (300, 40, 200)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu", clr=True)


def digest(tnx):
    fit = __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(counts, list(range(60)), **kw)
    return hashlib.sha256(np.asarray(fit.matrix_device).tobytes() + np.asarray(fit.clr_matrix_device).tobytes()).hexdigest()


read, write = os.pipe()
pid = os.fork()
if pid == 0:
    try:
        import tenex as tnx, tenex.multivariate_histogram
        os.write(write, digest(tnx).encode())
        os._exit(0)
    except BaseException:
        os._exit(4)
deadline = time.time() + 300
while True:
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:
        break
    if time.time() > deadline:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        print("child hung", flush=True)
        sys.exit(0)
    time.sleep(0.2)
os.close(write)
child = os.read(read, 256).decode()
import tenex as tnx, tenex.multivariate_histogram
print("child exit", os.waitstatus_to_exitcode(status), "same", child == digest(tnx), flush=True)
"""


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="os.fork")
def test_a_child_that_imports_the_package_after_the_fork_finishes_with_the_bits_of_the_parent():
    """The parent runs a parallel PyTorch op (its OpenMP threads start) and forks before it imports the package; the
    child imports it and runs a CPU call with CLR scores. The loops run on the host threads of the package, which the
    child makes again, and the checks, the row sample and the CLR scores do not use the OpenMP threads of the forking
    thread, so the call ends with the bits of the parent. The build that marked a child only through the at-fork hook
    of an imported package hung there."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _LATE_FORK_SCRIPT], capture_output=True, text=True, timeout=900)
    assert "child exit 0 same True" in done.stdout, (done.stdout, done.stderr[-2000:])


_FORK_THREADS_SCRIPT = """
import hashlib
import os
import time

import numpy as np
import torch

import tenex as tnx, tenex.multivariate_histogram
from tenex.kernels._loader import load_compiled

module = load_compiled("histogram_te_cpu", ("host_pool_threads",))
counts = np.random.default_rng(5).poisson(2.0, (300, 40, 200)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu")


def digest():
    return hashlib.sha256(__import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(counts, list(range(60)), **kw).matrix.tobytes()).hexdigest()


reference = digest()                       # the parent starts its threads before the fork
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    try:
        child = digest()
        os.write(write, f"{child} {module.host_pool_threads()} {torch.get_num_threads()}".encode())
        os._exit(0)
    except BaseException:
        os._exit(4)
os.close(write)
deadline = time.time() + 300
while True:
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:
        break
    if time.time() > deadline:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        print("child hung", flush=True)
        raise SystemExit(0)
    time.sleep(0.2)
child, threads, torch_threads = os.read(read, 256).decode().split()
print("child exit", os.waitstatus_to_exitcode(status), "same", child == reference, "threads", threads, torch_threads,
      flush=True)
"""


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="os.fork")
def test_a_call_in_a_forked_child_runs_on_the_threads_of_the_child():
    """After a CPU call in the parent (its threads started), a CPU call in a child of os.fork() finishes with the bits of
    the parent, on a pool of host threads of its own, as many as torch.get_num_threads() there (more than one when the
    host has more cores). A parallel region of libgomp in the child waited for the threads of the parent, which the
    child does not have (a hang); the build that marked every child ran its calls on one thread (7.2 times slower)."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _FORK_THREADS_SCRIPT], capture_output=True, text=True, timeout=900)
    words = done.stdout.split()
    assert words[:5] == ["child", "exit", "0", "same", "True"], (done.stdout, done.stderr[-2000:])
    assert 1 <= int(words[6]) <= max(int(words[7]), 1), done.stdout
    if (__import__("os").cpu_count() or 1) > 1 and int(words[7]) > 1:
        assert int(words[6]) > 1, done.stdout


_POOL_STARTS_SCRIPT = """
import hashlib
import sys

import numpy as np
import torch

import tenex as tnx, tenex.multivariate_histogram
from tenex.kernels._loader import load_compiled

torch.set_num_threads(8)
module = load_compiled("histogram_te_cpu", ("host_pool_threads",))
module.host_pool_fail_start_at(int(sys.argv[1]))
counts = np.random.default_rng(5).poisson(2.0, (120, 30, 120)).astype(np.int32)
fit = __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(counts, list(range(40)), tau=1, n_components=3, output_dtype="float64", device="cpu")
print(hashlib.sha256(np.asarray(fit.matrix_device).tobytes()).hexdigest(), module.host_pool_threads(), flush=True)
"""


@pytest.mark.parametrize("starts", ["2", "0"])
def test_a_pool_thread_that_cannot_start_leaves_the_call_on_the_threads_that_did(starts):
    """Worker startup failure must leave a smaller, usable pool with identical results."""
    import os
    import subprocess
    runs = {}
    for name, fail_at in (("all", 0), ("limited", int(starts) + 1)):
        env = dict(os.environ, OMP_NUM_THREADS="8")
        done = subprocess.run([sys.executable, "-c", _POOL_STARTS_SCRIPT, str(fail_at)], capture_output=True,
                              text=True, timeout=300, env=env)
        assert done.returncode == 0, (name, done.stderr[-2000:])
        runs[name] = done.stdout.split()
    assert runs["limited"][0] == runs["all"][0], runs
    assert int(runs["limited"][1]) == 1 + int(starts), runs


def test_two_calls_at_once_run_their_loops_side_by_side():
    """Concurrent calls must share the worker pool and reproduce serial results."""
    import threading
    from tenex.kernels._loader import load_compiled
    module = load_compiled("histogram_te_cpu", ("host_pool_peak_jobs",))
    counts = np.random.default_rng(13).poisson(2.0, (200, 40, 200)).astype(np.int32)
    kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu")
    alone = multivariate_histogram_te(counts, list(range(60)), **kw).matrix_device
    threads_before = torch.get_num_threads()
    torch.set_num_threads(max(2, min(4, threads_before)))
    try:
        module.host_pool_peak_jobs(True)
        out = {}

        def other():
            torch.set_num_threads(max(2, min(4, threads_before)))
            out["other"] = multivariate_histogram_te(counts, list(range(60)), **kw).matrix_device

        thread = threading.Thread(target=other)
        thread.start()
        out["main"] = multivariate_histogram_te(counts, list(range(60)), **kw).matrix_device
        thread.join()
        peak = module.host_pool_peak_jobs(False)
    finally:
        torch.set_num_threads(threads_before)
    _same_bits(alone, out["main"])
    _same_bits(alone, out["other"])
    assert peak >= 2, peak


_POOL_GROWTH_SCRIPT = """
import os

import numpy as np
import torch

import tenex as tnx, tenex.multivariate_histogram
from tenex.kernels._loader import load_compiled

module = load_compiled("histogram_te_cpu", ("host_pool_threads",))
counts = np.random.default_rng(5).poisson(2.0, (120, 30, 120)).astype(np.int32)
base = len(os.listdir("/proc/self/task"))
most = []
for threads in (2, 4, 6, 8, 3, 8, 12):
    torch.set_num_threads(threads)
    __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(counts, list(range(40)), tau=1, n_components=3, device="cpu")
    most.append(len(os.listdir("/proc/self/task")) - base)
print(module.host_pool_threads(), max(most), flush=True)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/task")
def test_the_host_pool_keeps_one_set_of_threads_as_the_thread_count_grows():
    """Growing the host pool must reuse existing workers and respect the largest requested thread count."""
    import os
    import subprocess
    done = subprocess.run([sys.executable, "-c", _POOL_GROWTH_SCRIPT], capture_output=True, text=True, timeout=600,
                          env=dict(os.environ, OMP_NUM_THREADS="2"))
    assert done.returncode == 0, done.stderr[-2000:]
    pool, most = (int(x) for x in done.stdout.split())
    cores = os.cpu_count() or 1
    assert pool <= max(12, 1), done.stdout
    assert most <= min(12, cores) + 1, done.stdout


_CLR_STOP_SCRIPT = _DEFAULT_SIGINT + """
import os
import signal
import threading
import time

import numpy as np
import torch

from tenex import multivariate_histogram as mh

genes = 9000
matrix = torch.from_numpy(np.random.default_rng(3).random((150, genes)).astype(np.float32))
sources = list(range(0, genes, 60))
start = time.time()
mh._clr_rows(matrix, sources, genes)
alone = time.time() - start
threading.Timer(alone / 3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
try:
    mh._clr_rows(matrix, sources, genes)
    print("finished", flush=True)
except KeyboardInterrupt:
    alive = [t for t in threading.enumerate() if t.name == "tenex-host-work"]
    print("interrupted alive", len(alive), "alone", round(alone, 2), flush=True)
"""


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGINT"), reason="SIGINT")
def test_ctrl_c_during_the_cpu_clr_leaves_no_work_running():
    """Ctrl-C during the CLR scores on the CPU (which run on a new thread) stops that thread within one stage of the
    work and joins it before the KeyboardInterrupt goes on: no thread of the call is left. The build before joined
    once and let the thread work to its end (10.4 s for a 200 x 14,000 matrix)."""
    import subprocess
    done = subprocess.run([sys.executable, "-c", _CLR_STOP_SCRIPT], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    words = done.stdout.split()
    if words[0] == "interrupted":
        assert words[2] == "0", done.stdout


_GIL_FRONT_SCRIPT = """
import faulthandler
import os
import signal
import threading
import time

import numpy as np

import tenex as tnx, tenex.multivariate_histogram

signal.signal(signal.SIGUSR1, lambda signum, frame: None)
small = np.random.default_rng(3).poisson(2.0, (40, 20, 60)).astype(np.int32)
counts = np.random.default_rng(3).poisson(2.0, (300, 40, 400)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64", device="cpu")
__import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(small, list(range(10)), **kw)
faulthandler.register(signal.SIGUSR1, chain=True, all_threads=False)
start = time.time()
quiet = __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(counts, list(range(150)), **kw).matrix_device
quiet_seconds = time.time() - start
values = np.random.default_rng(1).random(3_000_000).tolist()
stop = []


def sorter():
    while not stop:
        sorted(values)


thread = threading.Thread(target=sorter, daemon=True)
thread.start()
time.sleep(0.5)
start = time.time()
busy = __import__("tenex.multivariate_histogram", fromlist=["multivariate_histogram_te"]).multivariate_histogram_te(counts, list(range(150)), **kw).matrix_device
busy_seconds = time.time() - start
stop.append(1)
print(round(busy_seconds / quiet_seconds, 2), bool(np.array_equal(np.asarray(quiet), np.asarray(busy))), flush=True)
"""


@pytest.mark.slow
@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGUSR1"), reason="SIGUSR1 (POSIX)")
def test_a_python_thread_that_holds_the_gil_does_not_set_the_pace_of_a_call_that_polls_with_it():
    """Bound the cost of GIL contention during signal polling and check bitwise agreement."""
    import os
    import subprocess
    done = subprocess.run([sys.executable, "-c", _GIL_FRONT_SCRIPT], capture_output=True, text=True, timeout=1200,
                          env=dict(os.environ, OMP_NUM_THREADS="8"))
    assert done.returncode == 0, done.stderr[-2000:]
    ratio, same = done.stdout.split()
    assert same == "True" and float(ratio) < 2.0, done.stdout




_HTE_RESTART_SCRIPT = """
import json
import os
import sys

import numpy as np
import torch

from tenex import _hooks
from tenex.multivariate_histogram import multivariate_histogram_te
from tenex.kernels._loader import load_compiled
from tenex.kernels._loader import selected_aot

_hooks.apply(json.loads(sys.argv[1]))

cuda_module = selected_aot("gaussian_te_cuda", ("multivariate_handles_made",))
counts = np.random.default_rng(43).poisson(2.0, (60, 40, 300)).astype(np.int32)
kw = dict(tau=1, n_components=4, output_dtype="float64")
torch.set_num_threads(8)


def pool_threads():
    names = []
    for task in os.listdir("/proc/self/task"):
        try:
            names.append(open(f"/proc/self/task/{task}/comm").read().strip())
        except OSError:
            pass
    return names.count("tenex-host")


multivariate_histogram_te(counts, list(range(50)), device="cpu", **kw)
before = pool_threads()
plan = multivariate_histogram_te(counts, list(range(50)), device=0, **kw).memory_plan
print(plan["restarts"], plan["smallest_bytes"], cuda_module.multivariate_handles_made(), pool_threads() - before,
      flush=True)
"""


@cuda
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/task")
def test_an_mhte_restart_keeps_its_handle_and_the_cuda_path_shares_the_host_pool():
    """A retry must reuse the cuBLAS handle, and CPU and CUDA calls must share one host worker pool."""
    import json
    import os
    import subprocess

    def run(extra):
        env = dict(os.environ, OMP_NUM_THREADS="8")
        done = subprocess.run([sys.executable, "-c", _HTE_RESTART_SCRIPT, json.dumps(extra)], capture_output=True,
                              text=True, timeout=600, env=env)
        assert done.returncode == 0, done.stderr[-2000:]
        return [int(x) for x in done.stdout.split()]

    plain = run({})
    restarted = run({"multivariate_hte_taken": "1"})
    assert plain[0] == 0 and restarted[0] == 1, (plain, restarted)
    assert plain[2] == 1 and restarted[2] == 1, (plain, restarted)
    assert restarted[1] == plain[1], (plain, restarted)
    assert plain[3] <= 0, plain


@cuda
def test_the_cuda_path_returns_with_its_result_complete():
    """The call returns once its result is complete, as the pairwise entries do: no work of the call is left on the
    stream."""
    counts = np.random.default_rng(43).poisson(2.0, (200, 40, 600)).astype(np.int32)
    fit = multivariate_histogram_te(counts, list(range(0, 600, 3)), tau=1, n_components=10, device=0)
    assert torch.cuda.current_stream(0).query()
    assert fit.matrix_device.is_cuda


def _jitter_counts(steps, cells=40, genes=6, seed=5):
    """Float counts: gene 0 of every cell holds steps - 1 equal values and one value an ulp lower (a series constant up
    to rounding; its lone value standardizes to -sqrt(steps - 1) exactly), gene 1 is high one step before that value and
    gene 2 one step after it (Poisson counts with a spike of 9), the other genes Poisson counts."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(3.0, (cells, steps, genes)).astype(np.float64)
    for c in range(cells):
        at = int(rng.integers(1, steps - 1))
        counts[c, :, 0] = 5.0
        counts[c, at, 0] = np.nextafter(5.0, 0.0)
        counts[c, at - 1, 1] += 9.0
        counts[c, at + 1, 2] += 9.0
    return counts


@pytest.mark.parametrize("steps", [4, 16, 64])
def test_series_constant_up_to_rounding_keep_their_lone_value(steps):
    """A series of equal values and one value an ulp lower: the exact z of the lone value is -sqrt(steps - 1), within
    the scale of the integer digits of the PCA, the PC columns and the products (steps - 1 = 3, 15, 63: below a power of
    two). CPU and CUDA give the least-squares reference of the exact values, and the same bits."""
    counts = _jitter_counts(steps)
    sources = [1, 2, 0]
    expected = _reference(counts, sources, 1, 0, None, 2, 2, True, True)
    fits = []
    for device in ["cpu"] + ([0] if torch.cuda.is_available() else []):
        fit = multivariate_histogram_te(counts, sources, tau=1, n_components=2, device=device, output_dtype="float64")
        np.testing.assert_allclose(fit.matrix, expected, rtol=1e-9, atol=1e-12)
        fits.append(fit)
    if len(fits) == 2:
        _same_bits(fits[0].matrix_device, fits[1].matrix_device)


@pytest.mark.parametrize("device", _devices())
def test_a_zero_pca_covariance_gives_zero_pc_columns(device):
    """PCA sample rows of a constant cell only: the covariance is exactly zero, there are no axes, and the PC columns are
    zero (dropped by every fit): the scores of the call without PCs, on both paths."""
    counts = _counts(13, (6, 20, 10))
    counts[0] = 4
    sources = [1, 3, 5]
    opts = dict(tau=1, device=device, output_dtype="float64")
    without = multivariate_histogram_te(counts, sources, n_components=0, **opts)
    zero = multivariate_histogram_te(counts, sources, n_components=2, pca_sample_indices=np.arange(20), **opts)
    assert torch.isfinite(zero.matrix_device).all()
    np.testing.assert_allclose(zero.matrix, without.matrix, rtol=1e-12, atol=1e-15)
    if device != "cpu":
        cpu = multivariate_histogram_te(counts, sources, n_components=2, pca_sample_indices=np.arange(20),
                                        tau=1, device="cpu", output_dtype="float64")
        _same_bits(cpu.matrix_device, zero.matrix_device)


@cuda
def test_concurrent_calls_with_other_pc_counts_keep_their_bits():
    """Calls on two threads of one device with 64 and 8 PCs (other shared-memory sizes of the PC projection) all run
    and give the bits of a call alone."""
    import threading
    counts = _counts(3, (12, 30, 70))
    sources = [0, 5, 9]
    opts = dict(tau=1, device=0, output_dtype="float64")
    expected = {n: multivariate_histogram_te(counts, sources, n_components=n, **opts).matrix_device.cpu() for n in (64, 8)}
    errors = []

    def run(n):
        try:
            for _ in range(30):
                _same_bits(expected[n], multivariate_histogram_te(counts, sources, n_components=n, **opts).matrix_device.cpu())
        except Exception as error:      # noqa: BLE001 - reported below
            errors.append(error)

    threads = [threading.Thread(target=run, args=(n,)) for n in (64, 8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors


@pytest.mark.parametrize("device", _devices())
def test_the_regression_products_split_over_columns_and_targets(device, hooks):
    """A small memory splits the products into blocks of columns (one pass over the cells each) and chunks of targets
    (the products of a chunk at a time): the bits of the unsplit plan. Only a host memory below the smallest unit
    raises; a device below it hands the call to the host.
    100 TFs among 1,000 genes: 2,101 product columns of 101 design columns."""
    genes = 1000
    counts, sources = _counts(17, (12, 40, genes), coupled=False), list(range(0, genes, 10))
    opts = dict(tau=1, device=device, output_dtype="float64")
    variable = "multivariate_host_bytes" if device == "cpu" else "multivariate_device_bytes"
    whole = multivariate_histogram_te(counts, sources, **opts)
    columns = len(sources) + 1 + 2 * genes
    assert whole.memory_plan["product_columns"] == columns and whole.memory_plan["product_targets"] == genes
    smallest = whole.memory_plan["smallest_bytes"]
    # rooms of a fraction of the products of all columns at once (about 15 MB on the CPU, 110 MB on the device)
    for extra in ((4 << 20, 1 << 20) if device == "cpu" else (32 << 20, 8 << 20)):
        room = smallest + extra
        hooks(**{variable: room})
        small = multivariate_histogram_te(counts, sources, **opts)
        plan = small.memory_plan
        assert plan["product_columns"] < columns, (extra, plan)
        assert plan["product_targets"] < genes or plan["targets_per_block"] < genes
        _same_bits(whole.matrix_device, small.matrix_device)
    if device == "cpu":
        hooks(**{variable: smallest - 1})
        with pytest.raises(ValueError, match="parts that do not split"):
            multivariate_histogram_te(counts, sources, **opts)
    else:                                  # below the smallest device plan: the host, with the same bits
        hooks(**{variable: "1"})
        hosted = multivariate_histogram_te(counts, sources, **opts)
        assert hosted.memory_plan["cells_on_host"] == counts.shape[0]
        _same_bits(whole.matrix_device, hosted.matrix_device)


def test_threads_cells_and_memory_do_not_change_the_cpu_bits(hooks):
    counts = _plan_counts()
    sources = [1, 4, 6, 11, 17, 23]
    opts = dict(tau=4, burn_in=8, half_life=24.0, n_components=5, device="cpu", output_dtype="float64")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        single = multivariate_histogram_te(counts, sources, **opts)
        torch.set_num_threads(max(2, threads))
        many = multivariate_histogram_te(counts, sources, **opts)
    finally:
        torch.set_num_threads(threads)
    _same_bits(single.matrix_device, many.matrix_device)
    # batch_cells sets the cells of one pass (a chunk of the target moments continues across passes)
    for batch_cells, batch_targets in ((1, 5), (7, 3), (89, 24)):
        split = multivariate_histogram_te(counts, sources, batch_cells=batch_cells, batch_targets=batch_targets, **opts)
        assert split.memory_plan["cells_per_launch"] == batch_cells
        assert split.memory_plan["targets_per_block"] == batch_targets
        _same_bits(single.matrix_device, split.matrix_device)
    # the smallest plan counts the temporaries of every thread: the one of the calls below
    smallest = multivariate_histogram_te(counts, sources, **opts).memory_plan["smallest_bytes"]
    hooks(multivariate_host_bytes=smallest)
    small = multivariate_histogram_te(counts, sources, **opts)
    assert small.memory_plan["resident_series"] == 0
    _same_bits(single.matrix_device, small.matrix_device)
    hooks(multivariate_host_bytes=smallest - 1)
    with pytest.raises(ValueError, match="bytes of host memory for the parts that do not split"):
        multivariate_histogram_te(counts, sources, **opts)


@pytest.mark.parametrize("extra", [dict(half_life=24.0, n_components=5), dict(n_components=0),
                                   dict(target_form="level", n_components=2), dict(conditioning="target")])
def test_passes_without_resident_series_standardize_only_what_they_read(extra, hooks):
    """Without resident series the CPU path keeps the design rows of all cells when they fit next to the smallest
    plan, and the passes after the first standardize only the genes they read (the targets of a block, the columns of
    a selection of cuts); at the smallest plan the passes that build the design standardize every gene. The bits of the
    whole plan in both, with and without PCs and accumulated counts, for both target forms and both conditionings."""
    counts = _plan_counts()
    cells, steps, _ = counts.shape
    sources = [1, 4, 6, 11, 17, 23]
    opts = dict(tau=4, burn_in=8, device="cpu", output_dtype="float64", **extra)
    whole = multivariate_histogram_te(counts, sources, **opts)
    smallest = whole.memory_plan["smallest_bytes"]
    columns = len(sources) + extra.get("n_components", 0) + 1
    design = cells * (steps - 4 - 8) * columns * 8
    hooks(multivariate_host_bytes=smallest)
    small = multivariate_histogram_te(counts, sources, **opts)
    assert small.memory_plan["resident_series"] == 0 and small.memory_plan["cached_design"] == 0
    _same_bits(whole.matrix_device, small.matrix_device)
    hooks(multivariate_host_bytes=smallest + design)
    cached = multivariate_histogram_te(counts, sources, **opts)
    assert cached.memory_plan["resident_series"] == 0 and cached.memory_plan["cached_design"] == 1
    _same_bits(whole.matrix_device, cached.matrix_device)


def _exact_two_point_scores(counts, sources, change):
    """The scores of two time points in exact rational arithmetic (tau 1, two bins, no PCs): every standardized value
    is -1, 0 or 1, yhat and xhat are the exact least-squares predictions of F and x_i on [y_g(t), other TFs, 1] over
    their independent columns, the cuts are the exact linear-interpolation quantiles of all rows."""
    import math
    cells, _, genes = counts.shape
    z = np.sign(counts[:, 1, :].astype(np.int64) - counts[:, 0, :].astype(np.int64))   # z(t + 1) = -z(t) = sign
    now = [[Fraction(int(-z[c, g])) for g in range(genes)] for c in range(cells)]
    later = [[Fraction(int(z[c, g])) for g in range(genes)] for c in range(cells)]

    def solve(A, b):
        n = len(A)
        M = [row[:] + [b[i]] for i, row in enumerate(A)]
        for c in range(n):
            pivot = next((r for r in range(c, n) if M[r][c] != 0), None)
            if pivot is None:
                return None
            M[c], M[pivot] = M[pivot], M[c]
            M[c] = [v / M[c][c] for v in M[c]]
            for r in range(n):
                if r != c and M[r][c] != 0:
                    M[r] = [a - M[r][c] * b2 for a, b2 in zip(M[r], M[c])]
        return [M[i][n] for i in range(n)]

    def predict(Z, y):
        columns = []
        for c in range(len(Z[0])):
            trial = columns + [c]
            G = [[sum(r[a] * r[b] for r in Z) for b in trial] for a in trial]
            if solve(G, [Fraction(0)] * len(trial)) is not None:
                columns = trial
        G = [[sum(r[a] * r[b] for r in Z) for b in columns] for a in columns]
        beta = solve(G, [sum(r[a] * v for r, v in zip(Z, y)) for a in columns])
        return [sum(r[a] * w for a, w in zip(columns, beta)) for r in Z]

    def cut(values):
        ordered, m = sorted(values), len(values)
        position = Fraction(m - 1, 2)
        low = math.floor(position)
        return ordered[low] if low >= m - 1 else ordered[low] + (ordered[low + 1] - ordered[low]) * (position - low)

    def cmi(condition, future, source):
        n, total = len(condition), 0.0
        joint = {}
        for key in zip(condition, future, source):
            joint[key] = joint.get(key, 0) + 1
        for (c, f, x), count in joint.items():
            n_c = sum(1 for v in condition if v == c)
            n_cf = sum(1 for a, b in zip(condition, future) if (a, b) == (c, f))
            n_cx = sum(1 for a, b in zip(condition, source) if (a, b) == (c, x))
            total += count / n * math.log2(count * n_c / (n_cf * n_cx))
        return max(total, 0.0)

    scores = np.zeros((len(sources), genes))
    for g in range(genes):
        y = [now[c][g] for c in range(cells)]
        future = [later[c][g] - now[c][g] if change else later[c][g] for c in range(cells)]
        level = [now[c][g] for c in range(cells)] + [later[c][g] for c in range(cells)]
        future_cut = cut(future) if change else cut(level)
        for i, source in enumerate(sources):
            if source == g:
                continue
            x = [now[c][source] for c in range(cells)]
            others = [j for j, o in enumerate(sources) if j != i and o != g]
            Z = [[y[c]] + [now[c][sources[j]] for j in others] + [Fraction(1)] for c in range(cells)]
            xhat, yhat = predict(Z, x), predict(Z, future)
            if xhat == x:
                continue
            source_cut = cut([now[c][source] for c in range(cells)] + [later[c][source] for c in range(cells)])
            cy, cx = cut(yhat), cut(xhat)
            condition = [int(a > cy) * 2 + int(b > cx) for a, b in zip(yhat, xhat)]
            scores[i, g] = cmi(condition, [int(v > future_cut) for v in future], [int(v > source_cut) for v in x])
    return scores


@pytest.mark.parametrize("target_form", ["change", "level"])
def test_two_time_points_give_the_exact_scores(target_form):
    """Two time points: z(t + 1) = -z(t) exactly, so the exact coefficients of yhat on the other TFs and the constant
    are 0. The float factorization leaves residues of about 1e-17 there, and on rows with y_g(t) = 0 they alone decided
    the bin; the exact zero test of the coefficients (modular elimination on the exact integer Gram matrix) sets them
    to 0. Every score equals the exact rational score, on the CPU and the CUDA path with the same bits."""
    counts = np.random.default_rng(9).poisson(4.0, (30, 2, 6)).astype(np.int32)
    sources = [0, 2, 4]
    exact = _exact_two_point_scores(counts, sources, target_form == "change")
    fit = multivariate_histogram_te(counts, sources, tau=1, target_form=target_form, device="cpu",
                                    output_dtype="float64")
    assert np.abs(fit.matrix_device.numpy() - exact).max() <= 1e-9
    if torch.cuda.is_available():
        _same_bits(fit.matrix_device, multivariate_histogram_te(counts, sources, tau=1, target_form=target_form, device=0,
                                                         output_dtype="float64").matrix_device)


def _exact_scores(counts, sources, tau=1, change=True, nb=2, burn=0, half_life=None):
    """The scores in exact rational arithmetic from the correctly rounded standardized values and changes (the exact
    standardization of the CPU module), for inputs small enough that every sample is all rows and without PCs: xhat
    and yhat are the exact least-squares predictions of x_i and of the future level on [y_g(t), other TFs, 1] over
    their independent columns (yhat less y_g(t) in the change form, the definition of the estimator), and the cuts
    are the exact linear-interpolation quantiles."""
    import math
    from tenex.kernels._loader import load_compiled
    module = load_compiled("histogram_te_cpu", ("multivariate_histogram",))
    cells, steps, genes = counts.shape
    z = np.zeros((cells, steps, genes))
    f = np.zeros((cells, steps - tau, genes))
    for c in range(cells):
        for g in range(genes):
            zz, ff = module.canonical_standardize_exact(torch.tensor(counts[c, :, g], dtype=torch.float64), tau)
            z[c, :, g], f[c, :, g] = zz.numpy(), ff.numpy()
    # the source columns: the standardized counts of the TFs, or of their accumulated counts with a half-life
    s = {}
    if half_life:
        decay = module.multivariate_decay(float(half_life))
        for i, source in enumerate(sources):
            s[source] = np.zeros((cells, steps))
            for c in range(cells):
                a, acc = 0.0, np.zeros(steps)
                for t in range(steps):
                    a = decay * a + float(counts[c, t, source])
                    acc[t] = a
                s[source][c] = module.canonical_standardize_exact(torch.tensor(acc), tau)[0].numpy()
    else:
        for source in sources:
            s[source] = z[:, :, source]
    rows = [(c, t) for c in range(cells) for t in range(burn, steps - tau)]
    F_ = Fraction

    def solve(A, b):
        n = len(A)
        M = [row[:] + [b[i]] for i, row in enumerate(A)]
        for c in range(n):
            pivot = next((r for r in range(c, n) if M[r][c] != 0), None)
            if pivot is None:
                return None
            M[c], M[pivot] = M[pivot], M[c]
            M[c] = [v / M[c][c] for v in M[c]]
            for r in range(n):
                if r != c and M[r][c] != 0:
                    M[r] = [a - M[r][c] * b2 for a, b2 in zip(M[r], M[c])]
        return [M[i][n] for i in range(n)]

    def predict(Z, y):
        columns = []
        for c in range(len(Z[0])):
            trial = columns + [c]
            G = [[sum(r[a] * r[b] for r in Z) for b in trial] for a in trial]
            if solve(G, [F_(0)] * len(trial)) is not None:
                columns = trial
        G = [[sum(r[a] * r[b] for r in Z) for b in columns] for a in columns]
        beta = solve(G, [sum(r[a] * v for r, v in zip(Z, y)) for a in columns])
        return [sum(r[a] * w for a, w in zip(columns, beta)) for r in Z]

    def cuts(values):
        ordered, m = sorted(values), len(values)
        out = []
        for level in range(1, nb):
            position = F_(m - 1) * F_(level, nb)
            low = math.floor(position)
            out.append(ordered[low] if low >= m - 1 else ordered[low] + (ordered[low + 1] - ordered[low]) * (position - low))
        return out

    def bins(values, cut):
        return [sum(1 for c in cut if v > c) for v in values]

    def cmi(condition, future, source):
        n, total, joint = len(condition), 0.0, {}
        for key in zip(condition, future, source):
            joint[key] = joint.get(key, 0) + 1
        for (c, fb, x), count in joint.items():
            n_c = sum(1 for v in condition if v == c)
            n_cf = sum(1 for a, b in zip(condition, future) if (a, b) == (c, fb))
            n_cx = sum(1 for a, b in zip(condition, source) if (a, b) == (c, x))
            total += count / n * math.log2(count * n_c / (n_cf * n_cx))
        return max(total, 0.0)

    level = lambda g: [F_(float(z[c, t, g])) for c in range(cells) for t in range(steps)]
    scores = np.zeros((len(sources), genes))
    for g in range(genes):
        now = [F_(float(z[c, t, g])) for c, t in rows]
        later = [F_(float(z[c, t + tau, g])) for c, t in rows]
        future = [F_(float(f[c, t, g])) for c, t in rows] if change else later
        bin_future = bins(future, cuts(future) if change else cuts(level(g)))
        for i, source in enumerate(sources):
            if source == g:
                continue
            x = [F_(float(s[source][c, t])) for c, t in rows]
            others = [sources[j] for j in range(len(sources)) if j != i and sources[j] != g]
            Z = [[now[r]] + [F_(float(s[o][c, t])) for o in others] + [F_(1)] for r, (c, t) in enumerate(rows)]
            xhat = predict(Z, x)
            if xhat == x:
                continue
            yhat = predict(Z, later)
            if change:
                yhat = [a - b for a, b in zip(yhat, now)]
            condition = [by * nb + bx for by, bx in zip(bins(yhat, cuts(yhat)), bins(xhat, cuts(xhat)))]
            source_level = [F_(float(s[source][c, t])) for c in range(cells) for t in range(steps)]
            scores[i, g] = cmi(condition, bin_future, bins(x, cuts(source_level)))
    return scores


def _degenerate_designs():
    poisson = lambda seed, shape: np.random.default_rng(seed).poisson(4.0, shape).astype(np.int32)
    copy = poisson(5, (12, 20, 7))
    copy[:, :, 6] = np.roll(copy[:, :, 1], 1, axis=1)               # the future of gene 6 copies TF 1
    yield "future copies a TF", copy, [0, 1, 3], dict(change=True, nb=2)
    yield "future copies a TF, 3 bins", copy, [0, 1, 3], dict(change=True, nb=3)
    twins = poisson(7, (12, 20, 7))
    twins[:, :, 2] = twins[:, :, 1]
    twins[:, :, 6] = np.roll(twins[:, :, 1], 1, axis=1)
    yield "identical TFs, a future that copies one", twins, [1, 2, 4], dict(change=True, nb=2)
    flat = poisson(6, (10, 24, 6))
    flat[:, 4:, 5] = 2
    yield "a target constant after burn-in", flat, [0, 2, 3], dict(change=True, nb=2, burn=4)
    same = poisson(8, (12, 20, 6))
    same[:, :, 5] = same[:, :, 0]
    yield "a target equal to a TF", same, [0, 2, 3], dict(change=True, nb=2)
    sparse = ((np.random.default_rng(10).random((40, 3, 7)) < 0.3) * 3).astype(np.int32)
    yield "three time points, sparse", sparse, [0, 2, 4], dict(change=True, nb=2)


@pytest.mark.parametrize("seed, form", [(1, "change"), (1, "level"), (2, "change"), (2, "level")])
def test_tf_targets_take_their_own_relations(seed, form):
    """With a half-life two TFs with the same counts have equal accumulated counts but not y_g(t), so the design
    [TFs, PCs, 1] drops one of them and flags the other unidentifiable, while the conditioning set of a target that is
    one of these TFs leaves its own column out: there the other TF is identifiable and stays in the conditioning set.
    Such targets take their own factor of the design without their own column (its drops and flags). Every score
    equals the exact rational score, on the CPU and the CUDA path with the same bits."""
    counts = np.random.default_rng(seed).poisson(4.0, (10, 16, 7)).astype(np.float64)
    counts[:, :, 4] = counts[:, :, 1]
    sources = [0, 1, 3, 4]
    exact = _exact_scores(counts, sources, tau=1, change=form == "change", nb=2, half_life=2.0)
    opts = dict(tau=1, half_life=2.0, target_form=form, output_dtype="float64")
    fit = multivariate_histogram_te(counts, sources, device="cpu", **opts)
    assert np.abs(fit.matrix_device.numpy() - exact).max() <= 1e-9
    if torch.cuda.is_available():
        _same_bits(fit.matrix_device, multivariate_histogram_te(counts, sources, device=0, **opts).matrix_device)


@pytest.mark.parametrize("seed", range(6))
def test_half_life_designs_with_relations_give_the_exact_scores(seed):
    """A sweep of half-life designs where TFs repeat the counts of other TFs or their sum, so that relations of the
    design run through the own columns of TF targets: every score equals the exact rational score."""
    rng = np.random.default_rng(100 + seed)
    counts = rng.poisson(3.0, (8, 14, 7)).astype(np.float64)
    sources = [0, 1, 2, 3, 5]
    a, b = rng.choice(sources, 2, replace=False)
    counts[:, :, b] = counts[:, :, a]
    if seed % 2:
        others = [x for x in sources if x not in (a, b)]
        counts[:, :, others[0]] = counts[:, :, a] + counts[:, :, others[1]]
    exact = _exact_scores(counts, sources, tau=1, change=True, nb=2, half_life=1.5 + seed)
    fit = multivariate_histogram_te(counts, sources, tau=1, half_life=1.5 + seed, device="cpu", output_dtype="float64")
    assert np.abs(fit.matrix_device.numpy() - exact).max() <= 1e-9


def test_scores_do_not_depend_on_flush_to_zero_or_threads():
    """The host computations take IEEE round to nearest without flush to zero on the calling thread and on every
    thread of their parallel regions, whatever torch.set_flush_denormal or the worker threads hold: subnormal counts
    give the same bits with and without flush to zero, at 1 and 8 threads, on the CPU and the CUDA path."""
    counts = np.random.default_rng(12).poisson(4.0, (12, 24, 8)).astype(np.float64)
    counts[:, :, 2] *= 2.0 ** -1070
    counts[:, :, 5] *= 2.0 ** -1000
    sources = [0, 2, 3, 5, 6]
    opts = dict(tau=1, half_life=3.0, output_dtype="float64")
    devices = ["cpu"] + ([0] if torch.cuda.is_available() else [])
    threads = torch.get_num_threads()
    reference = multivariate_histogram_te(counts, sources, device="cpu", **opts).matrix_device
    try:
        for flush in (False, True):
            torch.set_flush_denormal(flush)
            for n in (1, 8):
                torch.set_num_threads(n)
                for device in devices:
                    _same_bits(reference, multivariate_histogram_te(counts, sources, device=device, **opts).matrix_device)
    finally:
        torch.set_flush_denormal(False)
        torch.set_num_threads(threads)


@cuda
def test_the_cuda_path_runs_when_the_host_memory_is_unknown(hooks):
    """Where the available host memory cannot be queried (no MemAvailable; emulated here), the host parts of a call
    have no limit, as on the CPU path: the call runs with the bits of a known room."""
    counts = _counts(5, (20, 40, 30))
    sources = [1, 2, 4, 6, 11]
    known = multivariate_histogram_te(counts, sources, tau=2, n_components=2, device=0, output_dtype="float64")
    hooks(multivariate_host_query="unknown")
    unknown = multivariate_histogram_te(counts, sources, tau=2, n_components=2, device=0, output_dtype="float64")
    _same_bits(known.matrix_device, unknown.matrix_device)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_host_threads_open_no_context_on_another_device():
    """The host worker threads of a call on cuda:1 (the exact values of undecided series of counts on that device)
    copy from the device of the counts: the process holds no context on cuda:0."""
    import subprocess
    import sys
    script = """
import os, subprocess, numpy as np, torch
from tenex.multivariate_histogram import multivariate_histogram_te
torch.set_num_threads(8)
counts = np.full((6, 30, 12), 5.0)
counts[:, ::7, :] = np.nextafter(5.0, 0.0)          # values an ulp apart: the host path of every series
counts = torch.tensor(counts, device="cuda:1")
multivariate_histogram_te(counts, [0, 3, 5], tau=1, device=1)
torch.cuda.synchronize(1)
uuid0 = subprocess.run(["nvidia-smi", "-i", str(int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])),
                        "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout
print("CONTEXT_ON_0" if any(line.split(",")[0].strip() == str(os.getpid()) and line.split(",")[1].strip() == uuid0
                            for line in apps.splitlines() if "," in line) else "NO_CONTEXT_ON_0")
"""
    import os
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",")[:2] if visible else ["0", "1"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices))
    try:
        result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=600)
    except FileNotFoundError:
        pytest.skip("no nvidia-smi")
    assert "NO_CONTEXT_ON_0" in result.stdout, result.stdout + result.stderr


@pytest.mark.parametrize("name", [name for name, *_ in _degenerate_designs()])
def test_designs_with_exact_relations_give_the_exact_scores(name):
    """Designs whose future, target or TFs are exact linear functions of other columns: exact zero coefficients, and
    exact coefficients such as 1 that the float solve gives as 1.0000000000000002 (rows with the same exact yhat would
    split). The certificates of the zero test (the exact solution on the support of the float coefficients, checked
    against every normal equation) give the exact zeros and the exact short dyadic values, and a target that the design
    determines flags the TFs that predict their own pair exactly. Every score equals the exact rational score of the
    estimator's definition, on the CPU and the CUDA path with the same bits."""
    _, counts, sources, kw = next(item for item in _degenerate_designs() if item[0] == name)
    burn = kw.get("burn", 0)
    exact = _exact_scores(counts, sources, tau=1, change=kw["change"], nb=kw["nb"], burn=burn)
    opts = dict(tau=1, num_bins=kw["nb"], burn_in=burn, target_form="change" if kw["change"] else "level",
                output_dtype="float64")
    fit = multivariate_histogram_te(counts, sources, device="cpu", **opts)
    assert np.abs(fit.matrix_device.numpy() - exact).max() <= 1e-9
    if torch.cuda.is_available():
        _same_bits(fit.matrix_device, multivariate_histogram_te(counts, sources, device=0, **opts).matrix_device)


@pytest.mark.parametrize("eps", [7e-6, 6.5e-6])
@pytest.mark.parametrize("kind", ["a TF repeats another", "a target copies a TF"])
def test_relations_next_to_nearly_collinear_tfs_give_the_exact_scores(kind, eps):
    """TF 3 = TF 2 + eps noise keeps a relative pivot just above the floor (1.5e-12 and 1.8e-12 here), so the float
    coefficients of a relation elsewhere in the design carry errors near 1e-4 in TFs 2 and 3. The relation itself is
    exact (TF 4 has the counts of TF 0, so the design drops one of them; or gene 5 copies TF 0, so the design
    determines its y_g(t)), and its coefficient of TFs 2 and 3 is exactly 0: the zero test decides it on the exact
    Gram matrix, and TFs 2 and 3 stay identifiable for every target. An absolute bound of 1e-6 on the float
    coefficients flagged them (8 of 28 pairs, or 2 of 21, 0 where the exact score is positive). Every score equals
    the exact rational score, on the CPU and the CUDA path with the same bits."""
    rng = np.random.default_rng(3)
    counts = rng.poisson(4.0, (10, 16, 7)).astype(np.float64)
    counts[:, :, 3] = counts[:, :, 2] + eps * rng.random((10, 16))
    if kind == "a TF repeats another":
        counts[:, :, 4] = counts[:, :, 0]
        sources = [0, 2, 3, 4]
    else:
        counts[:, :, 5] = counts[:, :, 0]
        sources = [0, 2, 3]
    exact = _exact_scores(counts, sources, tau=1, change=True, nb=2)
    opts = dict(tau=1, output_dtype="float64")
    fit = multivariate_histogram_te(counts, sources, device="cpu", **opts)
    assert np.abs(fit.matrix_device.numpy() - exact).max() <= 1e-9
    if torch.cuda.is_available():
        _same_bits(fit.matrix_device, multivariate_histogram_te(counts, sources, device=0, **opts).matrix_device)


def test_two_time_points_with_many_tfs_are_fast():
    """Every target of two time points has exact zero coefficients: the certificates decide them in a few modular
    eliminations of the support (one column here) instead of a Hadamard bound of the whole Gram matrix (about 4.4 n
    eliminations of n kept columns for every target: 101 s here before, at 8 threads)."""
    import time
    counts = np.random.default_rng(3).poisson(4.0, (320, 2, 220)).astype(np.int32)
    start = time.perf_counter()
    fit = multivariate_histogram_te(counts, list(range(120)), tau=1, device="cpu", output_dtype="float64")
    assert time.perf_counter() - start < 30.0
    assert np.isfinite(fit.matrix_device.numpy()).all()


@pytest.mark.parametrize("device", _devices())
def test_clr_scores_of_the_padded_matrix(device):
    from tenex.inference.clr import clr_scores
    counts = _counts(9, (6, 30, 10))
    sources = [5, 1, 7]
    fit = multivariate_histogram_te(counts, sources, tau=2, n_components=2, clr=True, device=device)
    padded = torch.zeros((10, 10), dtype=torch.float32)
    padded[sources] = fit.matrix_device.cpu()
    expected = clr_scores(padded)[sources]
    assert fit.clr_matrix_device.dtype == torch.float32 and fit.clr_matrix_device.device == fit.matrix_device.device
    _same_bits(fit.clr_matrix_device, expected)
    arrays = fit.to_numpy()
    assert fit.source_indices == tuple(sources) and fit.estimator == "TNX-mHTE"
    assert arrays["source_indices"].tolist() == sources and arrays["partial_correlation"] is None
    assert arrays["deconvolved_matrix"] is None
    np.testing.assert_array_equal(arrays["clr_matrix"], expected.numpy())
    np.testing.assert_array_equal(fit.clr_matrix, expected.numpy())


def test_the_cpu_clr_of_the_source_rows_equals_the_rows_of_the_whole_matrix():
    """The CLR scores on the CPU (in stages, for the source rows only) are the bits of clr_scores of the whole padded
    matrix at those rows, with zeros, equal values and columns of one value."""
    from tenex import multivariate_histogram as mh
    from tenex.inference.clr import clr_scores
    rng = np.random.default_rng(29)
    genes = 1500
    sources = sorted(rng.choice(genes, 60, replace=False).tolist())
    matrix = torch.from_numpy(rng.random((60, genes)).astype(np.float32))
    matrix[matrix < 0.2] = 0.0
    matrix[:, 7] = 0.5
    matrix[3, :] = matrix[2, :]
    padded = torch.zeros((genes, genes), dtype=torch.float32)
    padded[sources] = matrix
    _same_bits(mh._clr_rows(matrix, sources, genes), clr_scores(padded)[sources])


def test_invalid_arguments_are_rejected():
    counts = np.ones((2, 12, 5), dtype=np.int32)
    with pytest.raises(ValueError, match="valid lagged row"):
        multivariate_histogram_te(counts, [0, 1], tau=12, device="cpu")
    with pytest.raises(ValueError, match="num_bins"):
        multivariate_histogram_te(counts, [0, 1], num_bins=5, device="cpu")
    with pytest.raises(ValueError, match="target_form"):
        multivariate_histogram_te(counts, [0, 1], target_form="difference", device="cpu")
    with pytest.raises(ValueError, match="no principal components"):
        multivariate_histogram_te(counts, [0, 1], conditioning="target", n_components=2, device="cpu")
    with pytest.raises(ValueError, match="distinct valid gene indices"):
        multivariate_histogram_te(counts, [0, 0], device="cpu")


def test_constant_and_duplicate_sources_score_zero():
    rng = np.random.default_rng(123)
    counts = rng.poisson(4.0, (4, 41, 7)).astype(np.int32)
    counts[:, :, 1] = counts[:, :, 0]
    counts[:, :, 3] = 7
    for device in ["cpu"] + ([0] if torch.cuda.is_available() else []):
        fit = multivariate_histogram_te(counts, [1, 0, 3, 4], device=device, output_dtype="float64")
        te = fit.matrix
        assert np.isfinite(te).all()
        np.testing.assert_array_equal(te[:2, 2], 0.0)      # x_1 = x_0: no unique residual
        np.testing.assert_array_equal(te[2], 0.0)          # constant source
        np.testing.assert_array_equal(te[np.arange(4), [1, 0, 3, 4]], 0.0)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("case", ["sparse_change", "sparse_level", "all_tfs"])
def test_rows_with_one_conditioning_row_share_their_summary_bins(device, case):
    """Sparse genes without PCs, and five genes that are all TFs: many lagged rows share their conditioning row (the
    current target, the other TFs and the constant). yhat and xhat are sums over that row alone, so such rows have
    equal summaries and no cut separates them: the scores of the reference with one prediction for each distinct
    conditioning row (before, the summaries carried the rounding of the future and of the source of each row, and
    cuts split such groups)."""
    if case == "all_tfs":
        counts, sources, tau, burn, change = _counts(2, (6, 30, 5), coupled=False), [0, 1, 2, 3, 4], 1, 3, True
    else:
        counts, sources, tau, burn = _sparse_counts(11, cells=10, steps=30), [0, 2, 4, 6], 2, 0
        change = case == "sparse_change"
    expected = _reference(counts, sources, tau, burn, None, 0, 2, change, True)
    fit = multivariate_histogram_te(counts, sources, tau=tau, burn_in=burn, target_form="change" if change else "level",
                                    device=device, output_dtype="float64")
    np.testing.assert_allclose(fit.matrix, expected, rtol=1e-9, atol=1e-12)


def _extreme_counts():
    """Poisson counts with one gene scaled far below 1 (2^-65, 2^-161, and subnormal multiples of 2^-1074), a gene whose
    values lie a few ulp apart (a standard deviation of the logs near 2^-52), and a gene [A, B, C, B] repeated with
    (1 + B)^2 close to (1 + A)(1 + C) (a deviation near 0), with A, B, C below and above 2^64."""
    base = np.random.default_rng(1).poisson(4.0, (6, 24, 5)).astype(np.float64)
    cases = []
    for scale in (2.0 ** -65, 2.0 ** -161, 2.0 ** -1074):
        counts = base.copy()
        counts[:, :, 2] *= scale
        cases.append(counts)
    counts = base.copy()
    counts[:, :, 1] = 5.0 + np.random.default_rng(2).integers(0, 4, (6, 24)) * 2.0 ** -50
    cases.append(counts)
    for a, b, c in ((1e5, 1e6, 1e7), (1e20, 1e21, 1e22)):
        counts = base.copy()
        counts[:, :, 3] = np.tile([a, b, c, b], 6)[None, :]
        cases.append(counts)
    return cases


@pytest.mark.parametrize("device", _devices())
def test_tiny_huge_and_ulp_apart_values_are_standardized_exactly(device):
    """Series that the double-double bound cannot round reach the exact standardization of the host: any magnitude of
    the values, any standard deviation. The scores of the reference, no error, and the bits of the CPU path."""
    sources = [0, 2, 4]
    for counts in _extreme_counts():
        expected = _reference(counts, sources, 1, 0, None, 0, 2, True, True)
        fit = multivariate_histogram_te(counts, sources, tau=1, device=device, output_dtype="float64")
        np.testing.assert_allclose(fit.matrix, expected, rtol=1e-9, atol=1e-12)
        if device != "cpu":
            _same_bits(fit.matrix_device, multivariate_histogram_te(counts, sources, tau=1, device="cpu",
                                                             output_dtype="float64").matrix_device)


@pytest.mark.parametrize("device", _devices())
def test_invalid_counts_raise_before_any_work(device, monkeypatch):
    """NaN, inf and negative counts, and accumulated counts beyond float64, raise a ValueError before the native call
    (which the test makes fail); the native count range of host counts is the check itself."""
    import tenex.multivariate_histogram as module
    real = module.load_compiled

    def guarded(name, *args, **kwargs):
        if name == "histogram_te_cpu" and tuple(args[0] if args else kwargs.get("required", ())) == ("count_range",):
            return real(name, *args, **kwargs)
        assert name not in ("histogram_te_cpu", "gaussian_te_cuda"), "the native call was reached"
        return real(name, *args, **kwargs)

    def no_native(*args, **kwargs):
        raise AssertionError("the native call was reached")

    monkeypatch.setattr(module, "load_compiled", guarded)
    monkeypatch.setattr(module, "selected_aot", no_native)
    base = np.random.default_rng(4).poisson(3.0, (3, 12, 5))
    bad = []
    for value in (np.nan, np.inf, -1.0):
        counts = base.astype(np.float32)
        counts[1, 4, 2] = value
        bad.append(counts)
    for dtype in (np.int8, np.int32):
        counts = base.astype(dtype)
        counts[2, 7, 0] = -3
        bad.append(counts)
    for counts in bad:
        if device != "cpu":
            counts = torch.from_numpy(counts).cuda(device)
        with pytest.raises(ValueError, match="counts must be finite and nonnegative"):
            multivariate_histogram_te(counts, [0, 1], device=device)
    huge = np.full((2, 12, 4), 1e308)
    with pytest.raises(ValueError, match="exceed float64 range"):
        multivariate_histogram_te(huge, [0, 1], half_life=1e6, device=device)


def test_sampled_rows_follow_splitmix64_keys(monkeypatch):
    """The sampled rows are the rows with the smallest SplitMix64 keys of their indices, whatever the chunk of the
    selection, without a NumPy random generator (whose streams may change between NumPy versions)."""
    import tenex._row_sample as module
    mask = (1 << 64) - 1

    def key(index):
        z = ((index + 1) * 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    total, limit = 3000, 257
    expected = sorted(sorted(range(total), key=key)[:limit])

    def no_generator(*args, **kwargs):
        raise AssertionError("a NumPy random generator was used")

    monkeypatch.setattr(np.random, "default_rng", no_generator)
    try:
        for chunk in (module.SAMPLE_CHUNK, 100, 1):
            monkeypatch.setattr(module, "SAMPLE_CHUNK", chunk)
            module.sample_rows.cache_clear()
            assert module.sample_rows(total, limit).tolist() == expected
        module.sample_rows.cache_clear()
        assert module.sample_rows(200, limit).tolist() == list(range(200))
    finally:
        module.sample_rows.cache_clear()


def test_the_host_code_of_the_cuda_module_is_not_contracted():
    """The host code of the CUDA module (the log table and the exact values of undecided series) is compiled as the CPU
    path, without the contraction of a * b + c into fused multiply-adds."""
    from pathlib import Path
    setup = Path(__file__).resolve().parents[1] / "setup.py"
    if not setup.exists():
        pytest.skip("setup.py is not in this tree")
    text = setup.read_text()
    block = text[text.index('name="tenex._ext.gaussian_te_cuda"'):]
    block = block[:block.index("CUDAExtension(")]
    assert '"cxx": ["-O3", "-ffp-contract=off"]' in block
    assert '"nvcc": ["-O3", "--fmad=false", "-Xcompiler", "-ffp-contract=off"]' in block


@pytest.mark.parametrize("device", _devices())
def test_the_tfs_of_a_target_split_into_tiles(device, hooks):
    """A memory below one target with all of its TFs splits the TFs of each target into tiles (one count pass each)
    with the bits of the whole plan: 64 TFs among 70 genes, 3,160 sampled rows of the summaries."""
    counts = _counts(41, (40, 80, 70), coupled=False)
    sources = list(range(64))
    opts = dict(tau=1, device=device, output_dtype="float64")
    variable = "multivariate_host_bytes" if device == "cpu" else "multivariate_device_bytes"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)        # the temporaries of each thread count in the plan of the CPU path
        whole = multivariate_histogram_te(counts, sources, **opts)
        assert whole.memory_plan["sources_per_block"] == len(sources)
        # about half of the per-pair buffers of one target above the smallest plan
        hooks(**{variable: whole.memory_plan["smallest_bytes"] + ((7 if device == "cpu" else 8) << 20)})
        small = multivariate_histogram_te(counts, sources, **opts)
    finally:
        torch.set_num_threads(threads)
    plan = small.memory_plan
    assert plan["targets_per_block"] == 1 and 1 < plan["sources_per_block"] < len(sources), plan
    _same_bits(whole.matrix_device, small.matrix_device)


_PEAK_SCRIPT = """
import os, sys
import numpy as np
from tenex import _hooks
from tenex.multivariate_histogram import multivariate_histogram_te

def status(name):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(name):
                return int(line.split()[1]) * 1024

counts = np.random.default_rng(3).poisson(4.0, (30, 120, 300)).astype(np.int32)
sources = list(range(0, 300, 10))
multivariate_histogram_te(np.ascontiguousarray(counts[:2, :20, :40]), [0, 1], tau=1, device="cpu")  # load
if sys.argv[1] != "whole":
    _hooks.apply({"multivariate_host_bytes": sys.argv[1]})
before = status("VmRSS:")
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
fit = multivariate_histogram_te(counts, sources, tau=1, n_components=3, device="cpu")
print(status("VmHWM:") - before, fit.memory_plan["smallest_bytes"], fit.memory_plan["available_bytes"],
      fit.memory_plan["product_columns"], fit.memory_plan["targets_per_block"])
"""


def test_the_cpu_path_stays_within_its_host_memory():
    """The stages of the CPU path hold their buffers one at a time (the regression of a chunk of targets is released
    before the buffers of its target blocks), so the peak resident memory of a call grows by at most the memory it
    plans with (a fresh process; the peak reset before the call)."""
    import os
    import subprocess
    import sys
    if not os.path.exists("/proc/self/clear_refs"):
        pytest.skip("needs the peak resident memory of Linux")

    # a fixed mmap threshold of glibc: blocks of 64 KiB and more are mapped and given back when freed, so the peak
    # counts the blocks alive together (not the freed blocks that the heap keeps for later calls)
    env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="65536")

    def run(room):
        out = subprocess.run([sys.executable, "-c", _PEAK_SCRIPT, room], capture_output=True, text=True, check=True,
                             env=env)
        return [int(v) for v in out.stdout.split()]

    _, smallest, _, _, targets = run("whole")
    room = max(smallest + (64 << 20), 96 << 20)
    growth, _, available, _, room_targets = run(str(room))
    assert available == room and room_targets < targets
    assert growth <= room + (4 << 20), (growth, room)


@pytest.mark.parametrize("device", _devices())
def test_one_pass_selects_the_cuts_of_all_columns(device):
    """The cut columns of the sources, the current targets and the changes form one selection when they fit: the whole
    plan passes over the cells once for the cuts and once for the counts (the pairwise TE), and once more for the PCA,
    the regression products and the summary sample (mHTE)."""
    counts = _counts(8, (10, 40, 12))
    sources = [1, 4, 7]
    pairwise = multivariate_histogram_te(counts, sources, tau=2, conditioning="target", device=device)
    assert pairwise.memory_plan["columns_per_selection"] == len(sources) + 2 * 12
    assert pairwise.memory_plan["passes"] == 2
    summaries = multivariate_histogram_te(counts, sources, tau=2, n_components=2, device=device)
    assert summaries.memory_plan["passes"] == 5


@cuda
@pytest.mark.parametrize("scale", [2.0 ** -1000, 1.0, 2.0 ** 1000])
def test_the_host_eigensolver_matches_the_device_at_every_scale(scale):
    """The host copy of the eigensolver (the PCA of the CPU path) gives the bits of the device eigensolver of mGTE,
    also for matrices far from the unit range (scaled by an even power of two before the reduction on both)."""
    from tenex.kernels._loader import load_compiled, selected_aot
    host = load_compiled("histogram_te_cpu", ("multivariate_histogram",))
    device = selected_aot("gaussian_te_cuda", ("multivariate_histogram",))
    rng = np.random.default_rng(11)
    x = rng.normal(size=(40, 12))
    matrix = torch.from_numpy(x.T @ x * scale)
    values_h, vectors_h = host.multivariate_eigen_host(matrix, 5)
    values_d, vectors_d = device.multivariate_eigen(matrix.cuda(0), 5)
    _same_bits(values_h, values_d.cpu())
    _same_bits(vectors_h, vectors_d.cpu())


def test_values_below_half_the_smallest_subnormal_are_decided_at_once():
    """A z or change whose exact value lies below 2^-1075 in magnitude rounds to 0: the host balls decide it at the
    first precision (the series [1e300, 5e-324, 0] repeated took about 1 s each before), and no series of the fit needs
    balls of more than 16,384 bits."""
    import time
    from tenex.kernels._loader import load_compiled
    module = load_compiled("histogram_te_cpu", ("multivariate_histogram",))
    before = module.canonical_deep_series()
    rng = np.random.default_rng(3)
    counts = rng.poisson(3.0, (8, 39, 6)).astype(np.float64)
    counts[:, :, 2] = np.tile([1e300, 5e-324, 0.0], 13)[None, :]
    counts[:, :, 4] = np.tile([5e-324, 0.0, 0.0], 13)[None, :]
    start = time.perf_counter()
    fit = multivariate_histogram_te(counts, [0, 1, 3], tau=1, device="cpu", output_dtype="float64")
    assert time.perf_counter() - start < 30.0
    assert np.isfinite(fit.matrix_device.numpy()).all()
    assert module.canonical_deep_series() == before
    if torch.cuda.is_available():
        _same_bits(fit.matrix_device, multivariate_histogram_te(counts, [0, 1, 3], tau=1, device=0,
                                                         output_dtype="float64").matrix_device)


def test_the_exact_standardization_rounds_correctly_without_a_precision_cap():
    """The ball path returns the double nearest the exact value of every z and change, or stops with an error; it
    never takes a value from an undecided ball. Exact rounding boundaries cannot occur for series whose ratios
    (1 + x_t) / (1 + x_s) generate a group of rank 1 or 2 (proof at standardize_exact, histogram_te_canonical.h):
    such series (powers of 2 minus 1, products of powers of 2 and 3 minus 1, two values, values far below the
    subnormals or above 1e300) and random series match a 1,300-digit decimal reference (1 + 2^-1074 exactly), all
    within 16,384 bits."""
    from decimal import Decimal, localcontext
    from tenex.kernels._loader import load_compiled
    module = load_compiled("histogram_te_cpu", ("multivariate_histogram",))

    def reference(x, tau):
        with localcontext() as context:
            context.prec = 1300
            logs = [(Decimal(1) + Decimal(v)).ln() for v in x]
            mean = sum(logs) / len(logs)
            sd = (sum((v - mean) ** 2 for v in logs) / len(logs)).sqrt()
            z = [float((v - mean) / sd) for v in logs]
            change = [float((logs[t + tau] - logs[t]) / sd) for t in range(len(x) - tau)]
        return z, change

    rng = np.random.default_rng(11)
    series = [
        [2.0 ** k - 1 for k in rng.integers(0, 40, 24)],
        [2.0 ** a * 3.0 ** b - 1 for a, b in zip(rng.integers(0, 20, 30), rng.integers(0, 12, 30))],
        [0.0, 1.0] * 9 + [1.0],
        [7.0] * 5 + [0.0] * 11,
        [1e300, 5e-324, 0.0] * 7,
        [5e-324, 1e-310, 2.5e-308, 0.0, 1e-300] * 4,
        list(rng.poisson(2.0, 50).astype(np.float64)),
        list(rng.gamma(0.5, 3.0, 40)),
    ]
    before = module.canonical_deep_series()
    for x in series:
        for tau in (1, 2):
            z, change = module.canonical_standardize_exact(torch.tensor(x, dtype=torch.float64), tau)
            z_ref, change_ref = reference(x, tau)
            assert z.tolist() == z_ref
            assert change.tolist() == change_ref
    assert module.canonical_deep_series() == before


def _exact_summary_cases(seed):
    """Rows and coefficients of every magnitude (subnormal products, values near the largest double, cancellations to
    exactly 0 and to one ulp), with and without decided coefficients of v."""
    rng = np.random.default_rng(seed)
    n, q = 64, 7
    p = q + 1
    scale = 2.0 ** rng.integers(-540, 300, size=(n, q + 1)).astype(np.float64)
    rows = rng.standard_normal((n, q)) * scale[:, 1:]
    rows[: n // 4] = np.round(rows[: n // 4] * 4) / 4          # short dyadic values: exact cancellations
    own = rng.standard_normal(n) * scale[:, 0]
    u = rng.standard_normal(p) * 2.0 ** rng.integers(-300, 200, size=p)
    beta = rng.standard_normal(p) * 2.0 ** rng.integers(-300, 200, size=p)
    if seed % 3 == 0:                                           # a term of yhat that cancels exactly
        beta[2] = -beta[3] if seed % 2 else beta[2]
        u[:] = np.round(u)
        beta[:] = np.round(beta * 8) / 8
    v = rng.standard_normal(p)
    decided = np.zeros(p, dtype=np.uint8)
    if seed % 2:
        decided[rng.choice(p, 3, replace=False)] = 1
        v[decided == 1] = rng.choice([0.0, 1.0, -2.0, 0.5], int(decided.sum()))
    at = int(rng.integers(1, p))
    u[at] = 0.0
    return own, rows, u, v, decided, beta, at


def _exact_summary_reference(own, rows, u, v, decided, beta, at, change):
    out = []
    b = Fraction(beta[at])
    for j in range(len(own)):
        d = [Fraction(own[j])] + [Fraction(x) for x in rows[j]]
        x = sum(Fraction(u[c]) * d[c] for c in range(len(d)) if c != at)
        y = Fraction(0)
        for c in range(len(d)):
            if c == at:
                continue
            if decided[c]:
                y += Fraction(v[c]) * d[c]
            else:
                y += (Fraction(beta[c]) + b * Fraction(u[c])) * d[c]
        if change and not decided[0]:
            y -= d[0]
        out.append((float(x), float(y)))
    return np.array(out)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("change", [True, False])
def test_exact_summaries_are_the_nearest_doubles(seed, change):
    """xhat and yhat are the doubles nearest to the exact sums of the exact products (ties to even, +0 for 0) at any
    magnitude, with the decided coefficients of v in place of beta_c + b u_c: the same bits on the CPU and the CUDA
    path."""
    from tenex.kernels._loader import load_compiled
    own, rows, u, v, decided, beta, at = _exact_summary_cases(seed)
    expected = _exact_summary_reference(own, rows, u, v, decided, beta, at, change)
    args = [torch.from_numpy(x) for x in (own, rows, u, v, decided, beta)]
    module = load_compiled("histogram_te_cpu", ("multivariate_histogram_exact_summaries",))
    host = module.multivariate_histogram_exact_summaries(*args, at, change).numpy()
    assert host.tobytes() == expected.tobytes()
    if torch.cuda.is_available():
        # on the device the sums sit in a ring of limbs on the stack, and the sums wider than it (these terms span up
        # to 2^1000) in the pool of full accumulators: with the slots of a call and with one slot for all threads
        device = load_compiled("gaussian_te_cuda", ("multivariate_histogram_exact_summaries",))
        for slots in (0, 1):
            cuda = device.multivariate_histogram_exact_summaries(*[a.cuda() for a in args], at, change,
                                                                 slots).cpu().numpy()
            assert cuda.tobytes() == expected.tobytes()


def test_the_filter_gives_the_bins_of_the_exact_summaries():
    """The float filter decides the bin of a row only when its error bound does; every other row takes the exact sums:
    the scores equal those with the exact sums on every row (the hook multivariate_hte_exact_all), on the CPU and the CUDA
    path with the same bits, also with exact zero coefficients (two time points) and with PCs."""
    rng = np.random.default_rng(21)
    cases = [(rng.poisson(3.0, (40, 18, 12)).astype(np.int32), list(range(6)), dict(tau=2, n_components=2)),
             (rng.poisson(3.0, (200, 2, 30)).astype(np.int32), list(range(10)), dict(tau=1)),
             (rng.poisson(2.0, (30, 20, 10)).astype(np.int32), [0, 2, 4, 6], dict(tau=1, half_life=3.0, num_bins=3))]
    for counts, sources, kw in cases:
        fits = {}
        for exact_all in ("0", "1"):
            with _hooks.override(multivariate_hte_exact_all=exact_all):
                fits[exact_all, "cpu"] = multivariate_histogram_te(counts, sources, device="cpu",
                                                                   output_dtype="float64", **kw).matrix_device
                if torch.cuda.is_available():
                    fits[exact_all, "cuda"] = multivariate_histogram_te(counts, sources, device=0,
                                                                        output_dtype="float64", **kw).matrix_device
        for key, value in fits.items():
            _same_bits(fits["1", "cpu"], value)


@cuda
def test_the_count_pass_reads_the_filter_values_of_the_sample():
    """When the summary sample holds every lagged row, the first count pass of a launch reads the filter values of the
    sample instead of forming its chains again (the hook multivariate_hte_sample_reuse=0 forms them): the same bits, also
    over several launches, with the rows that wait for their exact cuts (the hook multivariate_hte_exact_all) and when
    the sample is a part of the rows."""
    rng = np.random.default_rng(23)
    cases = [(rng.poisson(3.0, (40, 18, 12)).astype(np.int32), list(range(6)), dict(tau=2, n_components=2)),
             (rng.poisson(2.0, (300, 3, 14)).astype(np.int32), list(range(8)), dict(tau=1, batch_cells=70)),
             (rng.poisson(2.0, (30, 20, 10)).astype(np.int32), [0, 2, 4, 6], dict(tau=1, half_life=3.0, num_bins=3)),
             (rng.poisson(2.0, (700, 9, 9)).astype(np.int32), list(range(5)), dict(tau=1))]
    for counts, sources, kw in cases:
        fits = {}
        for reuse in ("1", "0"):
            for exact_all in ("0", "1"):
                with _hooks.override(multivariate_hte_sample_reuse=reuse, multivariate_hte_exact_all=exact_all):
                    fits[reuse, exact_all] = multivariate_histogram_te(counts, sources, device=0,
                                                                       output_dtype="float64", **kw).matrix_device
        cpu = multivariate_histogram_te(counts, sources, device="cpu", output_dtype="float64", **kw).matrix_device
        for value in fits.values():
            _same_bits(cpu, value)


@cuda
def test_the_pca_covariance_on_the_host_gives_the_same_bits():
    """When the device has no room for the PCA covariance of all genes, the call gathers the sampled rows on the device
    and forms the covariance and its eigensolver on the host (the code of the CPU path): the same bits as the
    covariance on the device and as the CPU path."""
    counts = np.random.default_rng(31).poisson(2.0, (12, 30, 700)).astype(np.int32)
    sources = list(range(0, 40, 2))
    opts = dict(tau=2, n_components=3, output_dtype="float64")
    default = multivariate_histogram_te(counts, sources, device=0, **opts)
    assert default.memory_plan["pca_on_host"] == 0
    with _hooks.override(multivariate_device_bytes=default.memory_plan["smallest_bytes"]):
        small = multivariate_histogram_te(counts, sources, device=0, **opts)
    assert small.memory_plan["pca_on_host"] == 1
    _same_bits(default.matrix_device, small.matrix_device)
    _same_bits(default.matrix_device, multivariate_histogram_te(counts, sources, device="cpu", **opts).matrix_device)


@pytest.mark.parametrize("device", _devices())
def test_a_pair_with_coefficients_that_are_not_finite_is_unidentifiable(device, hooks):
    """A pair whose coefficients are not finite has no summaries: it scores 0 as unidentifiable on both paths, before
    any filter or exact sum (the hook multivariate_hte_nonfinite emulates it for one source); every other pair keeps its
    score, and the CPU and CUDA paths give the same bits."""
    counts = np.random.default_rng(51).poisson(3.0, (30, 20, 12)).astype(np.int32)
    sources = [0, 2, 4, 6, 8]
    opts = dict(tau=1, device=device, output_dtype="float64")
    default = multivariate_histogram_te(counts, sources, **opts).matrix
    hooks(multivariate_hte_nonfinite="2")
    hooked = multivariate_histogram_te(counts, sources, **opts).matrix
    assert (hooked[2] == 0).all() and (default[2] > 0).any()
    keep = [0, 1, 3, 4]
    assert hooked[keep].tobytes() == default[keep].tobytes()
    if device != "cpu":
        hooks(multivariate_hte_nonfinite="2")
        host = multivariate_histogram_te(counts, sources, tau=1, device="cpu", output_dtype="float64").matrix_device.numpy()
        assert host.tobytes() == hooked.tobytes()


# Reference bit-exact outputs stored in tests/data/multivariate_bits_fast3.npz (identical across
# GPUs and CPU) covering default, level, target-only, batched, and time-series benchmark cases.
_FAST3 = __import__("os").path.join(__import__("os").path.dirname(__file__), "data", "multivariate_bits_fast3.npz")
_FAST3_SOURCES = {"a": [0, 3, 5, 7, 11, 20], "b": list(range(8))}
_MHTE_PICK = dict(tau=8, half_life=24.0, n_components=13, burn_in=48, num_bins=2, target_form="change",
                  conditioning="summaries", clr=True, output_dtype="float64")
_FAST3_CASES = [
    ("h_default_cuda", "a", dict(device="cuda:0")),
    ("h_default_cpu", "a", dict(device="cpu")),
    ("h_level", "a", dict(device="cuda:0", target_form="level", n_components=3, num_bins=3, half_life=5.0, clr=True)),
    ("h_target", "a", dict(device="cuda:0", conditioning="target", num_bins=4, clr=True, output_dtype="float64")),
    ("h_batches", "a", dict(device="cpu", n_components=2, batch_cells=5, batch_targets=7)),
    ("s_mhte", "b", _MHTE_PICK | dict(device="cuda:0")),
    ("s_mhte_cpu", "b", _MHTE_PICK | dict(device="cpu")),
    ("s_hte", "b", dict(device="cuda:0", tau=11, half_life=33.8, n_components=0, burn_in=48, num_bins=2,
                        target_form="change", conditioning="target", clr=True, output_dtype="float64")),
]


@pytest.mark.parametrize("name, key, opts", _FAST3_CASES, ids=[c[0] for c in _FAST3_CASES])
def test_the_outputs_keep_the_bits_of_the_release_before_the_api_change(name, key, opts):
    """Verify TE and CLR scores match the stored bit-exact reference outputs."""
    if opts["device"] != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    stored = np.load(_FAST3)
    fit = multivariate_histogram_te(stored[f"input__{key}"], _FAST3_SOURCES[key], **opts)
    assert fit.estimator == ("TNX-HTE" if opts.get("conditioning") == "target" else "TNX-mHTE")
    assert fit.partial_correlation is None and fit.deconvolved_matrix is None
    for field, attribute in (("matrix", "matrix"), ("clr", "clr_matrix")):
        value = getattr(fit, attribute)
        if f"{name}__default__{field}" not in stored.files:
            assert value is None, (name, field)
            continue
        expected = stored[f"{name}__default__{field}"]
        assert value.dtype == expected.dtype and value.shape == expected.shape, (name, field)
        assert value.tobytes() == expected.tobytes(), (name, field)


@pytest.mark.parametrize("device", _devices())
def test_sources_by_name_and_the_tensors_of_the_result(device):
    """sources= by names of variable_names gives the bits of the indices; the *_device attributes are the tensors of the
    call on its device (a CPU tensor for device="cpu", whose NumPy attributes are views of it), and output_dtype takes
    NumPy and PyTorch dtypes."""
    stored = np.load(_FAST3)
    counts = stored["input__a"]
    names = [f"gene{g}" for g in range(counts.shape[2])]
    sources = [20, 5, 0]
    opts = dict(device=device, n_components=2, clr=True)
    by_index = multivariate_histogram_te(counts, sources, **opts)
    by_name = multivariate_histogram_te(counts, [names[g] for g in sources], variable_names=names, **opts)
    _same_bits(by_index.matrix_device, by_name.matrix_device)
    _same_bits(by_index.clr_matrix_device, by_name.clr_matrix_device)
    assert by_name.variable_names == tuple(names) and by_name.source_indices == tuple(sources)
    tensor = by_index.matrix_device
    assert tensor.device.type == ("cpu" if device == "cpu" else "cuda") and by_index.matrix_device is tensor
    assert torch.from_dlpack(by_index).data_ptr() == tensor.data_ptr()
    np.testing.assert_array_equal(by_index.matrix, tensor.cpu().numpy())
    if device == "cpu":
        assert np.shares_memory(by_index.matrix, tensor.numpy())
    wide = multivariate_histogram_te(counts, sources, device=device, n_components=2, output_dtype=torch.float64)
    for output_dtype in ("double", np.float64):
        same = multivariate_histogram_te(counts, sources, device=device, n_components=2, output_dtype=output_dtype)
        assert same.matrix.tobytes() == wide.matrix.tobytes()
    with pytest.raises(ValueError, match="output_dtype must be one of float32, float64"):
        multivariate_histogram_te(counts, sources, device=device, output_dtype=np.float16)
    with pytest.raises(ValueError, match="not in variable_names"):
        multivariate_histogram_te(counts, ["gene0", "x"], variable_names=names, device=device)
