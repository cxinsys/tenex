from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Gaussian transfer entropy estimator (density='gaussian')."""
import textwrap
import subprocess
import sys

import numpy as np
import pytest
import torch

import tenex as tnx

CUDA = torch.cuda.is_available()
ACCELERATORS = ['cpu'] + (['cuda'] if CUDA else [])


def standardize(a, starts, n_time):
    out = a.astype(np.float64).copy()
    bounds = list(starts) + [n_time]
    for i in range(len(starts)):
        seg = out[:, bounds[i]:bounds[i + 1]]
        mean, sd = seg.mean(1, keepdims=True), seg.std(1, keepdims=True)
        out[:, bounds[i]:bounds[i + 1]] = np.where(sd > 0, (seg - mean) / np.where(sd > 0, sd, 1), 0.0)
    return out


def ordinary_least_squares_te(x, c, starts, sources, tau, history):
    """TE = -0.5 log2(RSS_full / RSS_restricted) of the two regressions (Granger), from explicit design matrices."""
    n, n_time = x.shape
    xs, cs = standardize(x, starts, n_time), standardize(c, starts, n_time)
    bounds = list(starts) + [n_time]
    ts = np.concatenate([np.arange(bounds[i] + history - 1, bounds[i + 1] - tau) for i in range(len(starts))])
    out = np.zeros((len(sources), n))
    for g in range(n):
        y = xs[g, ts + tau]
        z = np.column_stack([np.ones(len(ts))] + [xs[g, ts - j] for j in range(history)]
                            + [cs[r, ts + tau] for r in range(c.shape[0])] + [cs[r, ts] for r in range(c.shape[0])])

        def rss(design):
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
            e = y - design @ beta
            return e @ e
        restricted = rss(z)
        for i, s in enumerate(sources):
            if s != g and restricted > 1e-12 * len(ts):
                out[i, g] = -0.5 * np.log2(rss(np.column_stack([z, xs[s, ts]])) / restricted)
    return out, len(ts)


def make_data(seed=0, n=10, n_time=800):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, n_time))
    x[1, 1:] += 0.8 * x[0, :-1]             # x0 -> x1 at lag 1
    x[4] = 2.0                              # a variable without variation
    c = rng.normal(size=(2, n_time))
    x[3] += 0.5 * c[0]
    return x, c


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_matches_ordinary_least_squares_granger(accelerator):
    x, c = make_data()
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    starts = np.array([0, 250, 530])
    sources = np.array([0, 1, 2, 4, 6])
    engine = _TransferEntropyEngine(data=x, variable_names=names, sources=names[sources])
    res = engine.compute(accelerator=accelerator, density='gaussian', tau=2, history=2, conditions=c,
                         segments=starts)
    ref, n_samples = ordinary_least_squares_te(x.astype(np.float32), c, starts, sources, 2, 2)
    assert res.density == 'gaussian' and res.n_samples == n_samples
    np.testing.assert_allclose(res.matrix[sources], ref, rtol=1e-5, atol=1e-7)
    others = np.setdiff1d(np.arange(x.shape[0]), sources)
    assert np.all(res.matrix[others] == 0)
    assert np.all(res.matrix[:, 4] == 0) and np.all(res.matrix[4] == 0)      # no variation: no information
    assert np.all(np.diag(res.matrix) == 0)


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_direction_and_p_value(accelerator):
    x, _ = make_data(seed=1)
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    res = _TransferEntropyEngine(data=x, variable_names=names).compute(accelerator=accelerator,
                                                                           density='gaussian')
    assert res.matrix[0, 1] > 50 * res.matrix[1, 0]
    assert res.p_values[0, 1] < 1e-10 and res.partial_correlation[0, 1] > 0


def test_conditioning_removes_a_shared_driver():
    rng = np.random.default_rng(2)
    n_time = 3000
    c = np.zeros(n_time)
    for t in range(1, n_time):                              # an autocorrelated factor shared by both genes
        c[t] = 0.9 * c[t - 1] + rng.normal()
    x = np.vstack([c + 0.5 * rng.normal(size=n_time), c + 0.5 * rng.normal(size=n_time)])
    names = np.array(['y', 'x'])
    engine = _TransferEntropyEngine(data=x, variable_names=names)
    plain = engine.compute(accelerator='cpu', density='gaussian')
    conditioned = engine.compute(accelerator='cpu', density='gaussian', conditions=c[None, :])
    assert plain.p_values[0, 1] < 1e-6                       # the shared factor alone makes y look causal
    assert conditioned.p_values[0, 1] > 1e-3 and conditioned.matrix[0, 1] < 0.1 * plain.matrix[0, 1]


def test_segments_keep_pairs_inside():
    x, _ = make_data(n_time=600)
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    engine = _TransferEntropyEngine(data=x, variable_names=names)
    res = engine.compute(accelerator='cpu', density='gaussian', segments=np.array([0, 200, 400]), tau=1, history=3)
    assert res.n_samples == 3 * (200 - 3)


def test_options_are_not_mixed():
    x, c = make_data()
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    engine = _TransferEntropyEngine(data=x, variable_names=names)
    with pytest.raises(ValueError, match='do not apply'):
        engine.compute(accelerator='cpu', density='gaussian', kernel='CPU-Kernel')
    with pytest.raises(ValueError, match="only to density='gaussian'"):
        engine.compute(accelerator='cpu', conditions=c)
    with pytest.raises(ValueError, match='density must be'):
        engine.compute(accelerator='cpu', density='linear')
    with pytest.raises(ValueError, match='segments must'):
        engine.compute(accelerator='cpu', density='gaussian', segments=np.array([5, 10]))


# ---------------------------------------------------------------- GPU paths
GPU = pytest.mark.skipif(not CUDA, reason='needs a CUDA device')
MULTI = pytest.mark.skipif(not CUDA or torch.cuda.device_count() < 2, reason='needs two GPUs')


def series(seed=3, n=150, cells=40, steps=60):
    """Cells x time points joined end to end (segments = cells), float32 as the engine stores data."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, cells * steps)).astype(np.float32)
    for t in range(1, steps):
        x[:, t::steps] += 0.5 * x[:, t - 1::steps]
    x[1:20] += 0.4 * np.roll(x[0:19], 3, axis=1)
    log_total_counts = np.log1p(np.abs(x).sum(0))[None, :]
    c2 = np.vstack([log_total_counts, rng.normal(size=(1, cells * steps))])
    return x, log_total_counts, c2, np.arange(0, cells * steps, steps)


def gpu_te(x, src, devices, **kw):
    from tenex import gaussian_te
    return gaussian_te.compute(x, src, devices, **kw)


def allowed_paths(precision='float64'):
    """Paths that pass their probe on GPU 0 and meet the precision level ('crt8', 'ozaki4' and 'sgemm' meet float32
    and float16, 'fp16' float16 only)."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths
    allowed = gaussian_te_paths.device_profile(gaussian_te._module(True), 0)['allowed']
    return [p for p in allowed if p in gaussian_te_paths.LEVEL_PATHS[precision]]


def same_bits(a, b):
    return all(np.array_equal(a[key], b[key]) for key in ('te_bits', 'partial_correlation', 'p_value'))


@GPU
@pytest.mark.parametrize('conditions', ['none', 'one', 'two'])
@pytest.mark.parametrize('history', [1, 3])
def test_gemm_paths_agree_with_dgemm_and_cpu(conditions, history):
    x, log_total_counts, c2, seg = series()
    c = {'none': None, 'one': log_total_counts, 'two': c2}[conditions]
    src = np.arange(0, 150, 7)
    kw = dict(tau=4, history=history, conditions=c, segments=seg)
    cpu = gpu_te(x, src, [], **kw)
    ref = gpu_te(x, src, [0], gemm_path='dgemm', **kw)
    np.testing.assert_allclose(ref['te_bits'], cpu['te_bits'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ref['partial_correlation'], cpu['partial_correlation'], rtol=0, atol=1e-12)
    assert ref['n_samples'] == cpu['n_samples']
    for path in allowed_paths():
        r = gpu_te(x, src, [0], gemm_path=path, **kw)
        assert r['path_choice']['path'] == path
        np.testing.assert_allclose(r['te_bits'], ref['te_bits'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(r['partial_correlation'], ref['partial_correlation'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(r['p_value'], ref['p_value'], rtol=1e-9, atol=1e-14)


@MULTI
@pytest.mark.parametrize('split', ['blocks', 'samples'])
def test_gpu_count_and_split_give_the_same_bits(monkeypatch, split):
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', 700)                 # several chunks for the sample split
    x, log_total_counts, c2, seg = series(n=200)
    src = np.arange(0, 200, 3)
    for c in (log_total_counts, c2):
        for path in allowed_paths():
            kw = dict(tau=2, history=2, conditions=c, segments=seg, gemm_path=path)
            one = gpu_te(x, src, [0], **kw)
            assert one['chunks'] > 3
            for g in range(2, torch.cuda.device_count() + 1):
                many = gpu_te(x, src, list(range(g)), n_gpus=g, split=split, **kw)
                assert many['n_gpus'] == g and many['split'] == split
                assert same_bits(one, many), (path, g, split)


@GPU
def test_memory_bound_gives_the_same_bits():
    from tenex import gaussian_te
    x, log_total_counts, _, seg = series(n=700)
    src = np.arange(0, 700, 2)                                           # 350 sources: two source tiles
    for path in allowed_paths():
        kw = dict(tau=3, history=2, conditions=log_total_counts, segments=seg, gemm_path=path)
        whole = gpu_te(x, src, [0], **kw)
        plan = gaussian_te.sample_plan(seg, x.shape[1], 2, 3)
        small = gaussian_te.call_bytes(gaussian_te._module(True), 256, 128, plan, path, 2, 1, 4, plan.n_chunks)
        allocated = torch.cuda.memory_stats(0).get('allocated_bytes.all.current', 0)
        bounded = gpu_te(x, src, [0], max_gpu_memory=small + allocated + gaussian_te.blas_handle_bytes(0) + 2 ** 20,
                         **kw)
        # the chunk buffers of a 256 x 128 block in the segments of the PyTorch allocator (call_bytes): the bounded
        # block, of any shape of the search (target blocks included, block_sizes), takes call bytes of at most those
        # of the 256 x 128 block
        sb, tb, step = bounded['block']
        assert gaussian_te.call_bytes(gaussian_te._module(True), sb, tb, plan, path, 2, 1, 4, plan.n_chunks,
                                      step=step if step < tb else None) <= small
        assert bounded['items'] * -(-bounded['block'][1] // bounded['block'][2]) > 1          # (split)
        assert same_bits(whole, bounded), path
    with pytest.raises(ValueError, match=r'the Gaussian TE needs [\d,]+ bytes of device memory .* smallest block .*, '
                                         r'and [\d,]+ bytes are available'):
        gpu_te(x, src, [0], max_gpu_memory='1M', tau=3, history=2, segments=seg)


@GPU
@pytest.mark.parametrize('shape', ['h2_cond1_segments', 'h1_cond3', 'lags_sample_major', 'h10'])
def test_target_steps_keep_the_bits(monkeypatch, shape):
    """A call takes its targets through each chunk in steps (the sources of a chunk once, in the first step): any
    step, block and chunk length gives the same bits on every path, for one or several conditions, own lags, source
    lags, segments and sample-major input."""
    from tenex import gaussian_te
    x, log_total_counts, c2, seg = series(n=300)
    c3 = np.vstack([c2, np.cos(np.arange(x.shape[1]) / 7.0)])
    kw = {'h2_cond1_segments': dict(tau=2, history=2, conditions=log_total_counts, segments=seg),
          'h1_cond3': dict(tau=1, history=1, conditions=c3),
          'lags_sample_major': dict(tau=3, history=2, history_step=2, source_lags=(0, 2), conditions=c2),
          'h10': dict(tau=1, history=10)}[shape]
    sample_major = shape == 'lags_sample_major'
    data = np.ascontiguousarray(x.T) if sample_major else x
    src = np.array([7, 3, 299, 150, 151, 0] + list(range(20, 140, 3)), dtype=np.int64)
    n_lags = len(kw.get('source_lags', (0,)))
    module = gaussian_te._module(True)
    for chunk in (None, 700):
        if chunk:
            monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', chunk)
        for path in allowed_paths() + [p for p in allowed_paths('float16') if p in ('sgemm', 'fp16')]:
            if path == 'fp16' and shape == 'h10':
                continue
            ref = gaussian_te.run_devices(module, data, src, [0], gemm_path=path, sample_major=sample_major,
                                          block=(256 * n_lags, 128), **kw)
            assert ref['block'][2] == 128 and ref['items'] == 3
            for block in ((1024 * n_lags, 300, 64), (256 * n_lags, 300, 128), (1024 * n_lags, 192, 64)):
                r = gaussian_te.run_devices(module, data, src, [0], gemm_path=path, sample_major=sample_major,
                                            block=block, **kw)
                assert r['block'][2] == block[2]
                assert same_bits(ref, r), (shape, chunk, path, block)


def _pieces(sb, tb, step, ns, n):
    """The pieces of a block plan: source blocks x target blocks x target steps of a target block."""
    return -(-ns // sb) * -(-n // tb) * -(-tb // step)


def _target_blocks(n, tile):
    """Every target, then halved in whole tiles down to one tile (the target blocks that block_sizes tries)."""
    out = [n]
    while out[-1] > min(n, tile):
        out.append(max(min(n, tile), -(-(-(-out[-1] // 2)) // tile) * tile))
    return out


def _best_shapes(module, gaussian_te, ns, n, plan, path, bound, tile):
    """(pieces, target blocks, source blocks, -tb, sb, tb, step) of every shape that fits: every target block, every
    count of equal source blocks of whole tiles, each with its largest step that fits."""
    out = []
    cap = gaussian_te.TARGET_STEP_MAX or n
    for tb in _target_blocks(n, tile):
        for blocks in range(1, -(-ns // 256) + 1):
            sb = min(ns, -(-(-(-ns // blocks)) // 256) * 256)
            h = min(tb, tile)
            if gaussian_te.call_bytes(module, sb, tb, plan, path, 1, 0, 4, plan.n_chunks, tile, step=h) > bound:
                continue
            while h < min(tb, cap) and gaussian_te.call_bytes(
                    module, sb, tb, plan, path, 1, 0, 4, plan.n_chunks, tile, step=min(tb, 2 * h)) <= bound:
                h = min(tb, 2 * h)
            out.append((_pieces(sb, tb, h, ns, n), -(-n // tb), -(-ns // sb), -tb, sb, tb, h))
    return out


@GPU
def test_block_sizes_take_the_fewest_pieces():
    """block_sizes takes, of the shapes that fit (target blocks of every target, then halved in whole tiles; source
    blocks of equal size, whole tiles; each with its largest step of whole tiles, at most TARGET_STEP_MAX), the one with
    the fewest pieces (source blocks x target blocks x target steps), and of equal pieces the fewest target blocks
    (every target first), then the fewest source blocks; a smaller bound never takes fewer pieces."""
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    n, n_time, tile = 3000, 30000, 128
    plan = gaussian_te.sample_plan(np.array([0]), n_time, 1, 1)
    for path in ('crt', 'dgemm'):
        pieces = []
        for bound_gib in (64, 4, 1.5, 0.6):
            bound = int(bound_gib * 2 ** 30)
            sb, tb, step = gaussian_te.block_sizes(module, 2100, n, plan, path, 1, 0, 4, bound, tile)
            assert step % tile == 0 and 0 < step <= gaussian_te.TARGET_STEP_MAX
            assert gaussian_te.call_bytes(module, sb, tb, plan, path, 1, 0, 4, plan.n_chunks, tile, step=step) <= bound
            best = min(_best_shapes(module, gaussian_te, 2100, n, plan, path, bound, tile))
            assert (sb, tb, step) == best[4:], (bound_gib, (sb, tb, step), best)
            pieces.append(_pieces(sb, tb, step, 2100, n))
        assert pieces[0] == -(-n // gaussian_te.TARGET_STEP_MAX)               # (one source block, the largest step)
        assert pieces == sorted(pieces)                                         # tighter: never fewer pieces
        # the chunk buffers grow with the step, not with the targets of the call
        a = gaussian_te.call_bytes(module, 512, 1024, plan, path, 1, 0, 4, plan.n_chunks, tile, step=256)
        b = gaussian_te.call_bytes(module, 512, 3000, plan, path, 1, 0, 4, plan.n_chunks, tile, step=256)
        c = gaussian_te.call_bytes(module, 512, 3000, plan, path, 1, 0, 4, plan.n_chunks, tile)
        assert b - a < 512 * 2000 * 40 and c > b


@GPU
@pytest.mark.parametrize('path', ['crt', 'dgemm'])
def test_a_larger_bound_never_takes_more_pieces(path):
    """Over bounds a page apart, from the smallest that fits one target tile to one that holds the whole call, the
    pieces of the plan (source blocks x target blocks x target steps) never grow with the bound: 2,000 sources and
    targets of 5,000 samples (the plan took the largest source block that fit with one tile and gave the steps what was
    left, so 4 x 8 pieces at one bound became 2 x 32 at a larger one)."""
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    n = 2000
    tile = gaussian_te.default_tile(n)
    plan = gaussian_te.sample_plan(np.array([0]), 5000, 1, 1)
    whole = gaussian_te.call_bytes(module, n, n, plan, path, 1, 0, 4, plan.n_chunks, tile)
    least = gaussian_te.call_bytes(module, 256, tile, plan, path, 1, 0, 4, plan.n_chunks, tile, step=tile)
    previous = None
    for bound in range(least, whole + (2 << 20), 2 << 20):
        sb, tb, step = gaussian_te.block_sizes(module, n, n, plan, path, 1, 0, 4, bound, tile)
        pieces = _pieces(sb, tb, step, n, n)
        if previous is not None:
            assert pieces <= previous[0], (previous, (pieces, bound, sb, tb, step))
        previous = (pieces, bound, sb, tb, step)
    assert previous[0] == 1


@GPU
@pytest.mark.parametrize('path', ['crt', 'dgemm'])
def test_the_pieces_never_rise_where_the_targets_go_in_blocks(path):
    """Verify that planned piece counts stay monotonic as the device memory bound increases,
    including across the transition between all-target and target-block plans."""
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    ns, n = 4000, 8000
    tile = gaussian_te.default_tile(n)
    plan = gaussian_te.sample_plan(np.array([0]), 60, 1, 1)
    whole = gaussian_te.call_bytes(module, ns, n, plan, path, 1, 0, 4, plan.n_chunks, tile)
    least = gaussian_te.call_bytes(module, 256, tile, plan, path, 1, 0, 4, plan.n_chunks, tile, step=tile)
    previous, kinds = None, set()
    for bound in list(range(least, whole, max(2 << 20, (whole - least) // 400))) + [whole]:
        sb, tb, step = gaussian_te.block_sizes(module, ns, n, plan, path, 1, 0, 4, bound, tile)
        pieces = _pieces(sb, tb, step, ns, n)
        kinds.add(tb == n)
        if previous is not None:
            assert pieces <= previous[0], (previous, (pieces, bound, sb, tb, step))
        previous = (pieces, bound, sb, tb, step)
    assert previous[0] == -(-n // gaussian_te.TARGET_STEP_MAX) and kinds == {True, False}, (previous, kinds)


def sparse_with_dense_rows(seed=5, n=240, n_time=6000, dense=10):
    """Counts-like data: most rows sparse (the sparse route), `dense` rows dense (the dense route)."""
    rng = np.random.default_rng(seed)
    rate = rng.gamma(0.3, 1.0, size=n)[:, None] * (rng.random((n, n_time)) < 0.01)
    x = np.log1p(rng.poisson(rate * 5.0)).astype(np.float32)
    x[:dense] = rng.normal(size=(dense, n_time)).astype(np.float32) * 0.5 + 1.0
    x[dense:dense + 5, ::7] += 0.25
    return x


@GPU
@pytest.mark.parametrize('shape', ['h1', 'h3_cond1_chunks', 'lags_sample_major', 'raw_segments', 'two_conditions'])
def test_dense_rows_from_the_device_csr(monkeypatch, shape):
    """With sparse rows, the dense rows of a call come from the CSR that the sparse route keeps on the device
    (DENSE_ROWS_FROM_DEVICE, the default) instead of the staged input (host): the same bits for every shape,
    several chunks and sample-major input; data with several standardized segments, NaN or -0.0 stage from the host."""
    from tenex import gaussian_te
    x = sparse_with_dense_rows()
    n, n_time = x.shape
    rng = np.random.default_rng(2)
    c2 = np.vstack([np.log1p(np.abs(x).sum(0)), rng.normal(size=n_time)])
    seg = np.array([0, 900, 2500, 4100])
    kw = {'h1': dict(),
          'h3_cond1_chunks': dict(history=3, history_step=2, conditions=c2[:1]),
          'lags_sample_major': dict(source_lags=(0, 2), tau=2),
          'raw_segments': dict(segments=seg, segment_standardize=False, history=2),
          'two_conditions': dict(conditions=c2)}[shape]
    sample_major = shape == 'lags_sample_major'
    data = np.ascontiguousarray(x.T) if sample_major else x
    if shape == 'h3_cond1_chunks':
        monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', 1700)
    src = np.arange(n)
    res = {}
    for mode in ('host', 'device'):
        monkeypatch.setattr(gaussian_te, 'DENSE_ROWS_FROM_DEVICE', mode == 'device')
        res[mode] = gpu_te(data, src, [0], sample_major=sample_major, **kw)
        sparse = res[mode]['path_choice']['sparse']
        assert 0 < sparse['n_sparse'] < n and sparse['dense_rows'] == ('device CSR' if mode == 'device' else 'host')
    assert same_bits(res['host'], res['device']), shape
    # several standardized segments (values scaled on the device), NaN and -0.0: rows staged from the host
    monkeypatch.setattr(gaussian_te, 'DENSE_ROWS_FROM_DEVICE', True)
    corrected = gpu_te(x, src, [0], segments=seg)
    assert corrected['path_choice']['sparse']['dense_rows'] == 'host'
    for special in (-0.0, np.nan):
        y = x.copy()
        y[100, 7] = special
        r = gpu_te(y, src, [0], check_values=False)              # compute() itself refuses NaN data
        assert r['path_choice']['sparse']['dense_rows'] == 'host'


@GPU
def test_split_segment_moments_overlap_the_sparse_rows(monkeypatch):
    """With sparse rows, the host pass of the split-segment moments of the dense rows runs in a thread while the GPU
    works on the sparse rows; the dense rows get the same moments as when run_devices makes them itself."""
    from tenex import gaussian_te
    x = sparse_with_dense_rows()
    monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', 1700)              # one segment split over chunks
    threads = []
    split_moments = gaussian_te.split_moments
    monkeypatch.setattr(gaussian_te, 'split_moments',
                        lambda *a, **k: threads.append(__import__('threading').current_thread().name)
                        or split_moments(*a, **k))
    overlapped = gpu_te(x, np.arange(x.shape[0]), [0], history=2)
    assert 0 < overlapped['path_choice']['sparse']['n_sparse'] < x.shape[0]
    assert len(threads) == 1 and threads[0].startswith('tenex-split')
    run_devices = gaussian_te.run_devices
    monkeypatch.setattr(gaussian_te, 'run_devices', lambda *a, **k: run_devices(*a, **dict(k, split_stats=None)))
    inline = gpu_te(x, np.arange(x.shape[0]), [0], history=2)
    assert len(threads) == 3 and not threads[2].startswith('tenex-split')
    assert same_bits(overlapped, inline)


@GPU
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_split_segment_moments_are_the_sums_in_column_order(dtype):
    """The host pass of the split-segment moments (several rows of a thread at once) gives for every row the sums of
    one row at a time in column order: mean = sum / length, sd = sqrt(sum of (x - mean)^2 / length)."""
    import math
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    rng = np.random.default_rng(11)
    x = (rng.normal(size=(11, 600)) * (rng.random((11, 600)) < 0.4)).astype(dtype)    # 11 rows: a remainder of 3
    bounds = np.array([[0, 250], [250, 600], [37, 451]], dtype=np.int64)
    for sample_major in (False, True):
        data = np.ascontiguousarray(x.T) if sample_major else x
        for threads in (1, 3, 16):
            mean, sd = module.segment_moments(torch.from_numpy(data), torch.from_numpy(bounds[:, 0]),
                                              torch.from_numpy(bounds[:, 1]), threads, sample_major)
            for r in range(x.shape[0]):
                for j, (a, b) in enumerate(bounds):
                    s = 0.0
                    for t in range(a, b):
                        s += float(x[r, t])
                    mu = s / float(b - a)
                    q = 0.0
                    for t in range(a, b):
                        q += (float(x[r, t]) - mu) * (float(x[r, t]) - mu)
                    assert mean[r, j].item() == mu and sd[r, j].item() == math.sqrt(q / float(b - a))


@GPU
def test_chunks_and_split_segments(monkeypatch):
    """Chunk length changes only the summation order; one long segment split over chunks takes its mean and sd from
    the whole segment."""
    from tenex import gaussian_te
    x, log_total_counts, _, seg = series()
    src = np.arange(0, 150, 5)
    for segments in (seg, None):
        cpu = gpu_te(x, src, [], tau=3, history=2, conditions=log_total_counts, segments=segments)
        whole = gpu_te(x, src, [0], tau=3, history=2, conditions=log_total_counts, segments=segments, gemm_path='dgemm')
        monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', 500)
        for path in allowed_paths():
            r = gpu_te(x, src, [0], tau=3, history=2, conditions=log_total_counts, segments=segments, gemm_path=path)
            assert r['chunks'] > 4
            np.testing.assert_allclose(r['te_bits'], whole['te_bits'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(r['te_bits'], cpu['te_bits'], rtol=0, atol=1e-12)
        monkeypatch.undo()


@GPU
def test_target_tile_option():
    x, log_total_counts, _, seg = series(n=300)
    src = np.arange(0, 300, 4)
    for path in allowed_paths():
        base = gpu_te(x, src, [0], tau=2, history=2, conditions=log_total_counts, segments=seg, gemm_path=path,
                      target_tile=64)
        for tile in (128, 256):
            r = gpu_te(x, src, [0], tau=2, history=2, conditions=log_total_counts, segments=seg, gemm_path=path,
                       target_tile=tile)
            assert r['kernel'].endswith(f'/tile-{tile}/float64')
            if path in ('ozaki', 'crt'):                             # exact integer sums: any tile, same bits
                assert same_bits(base, r)
            np.testing.assert_allclose(r['te_bits'], base['te_bits'], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match='multiple of 64'):
        gpu_te(x, src, [0], segments=seg, target_tile=100)


@GPU
def test_automatic_path_choice_and_override():
    from tenex import gaussian_te
    from tenex import gaussian_te_paths
    prof = gaussian_te_paths.device_profile(gaussian_te._module(True), 0)
    assert 'dgemm' in prof['allowed'] and prof['probes']['dgemm']['ok']
    x, log_total_counts, _, seg = series(n=40)
    names = np.array([f'g{i}' for i in range(40)])
    engine = _TransferEntropyEngine(data=x, variable_names=names)
    res = engine.compute(accelerator='cuda', devices=[0], density='gaussian', segments=seg)
    assert res.kernel.startswith('Gaussian-CUDA/') and '/1gpu/' in res.kernel
    choice = res.path_choice
    assert res.kernel.startswith(f"Gaussian-CUDA/{gaussian_te_paths.PATH_LABEL[choice['path']]}/")
    # the rule of the GPU model and the level: the CRT int8 route wherever int8 tensor cores pass their probe
    assert choice['path'] == choice['prior'] == gaussian_te_paths.table_path(prof) and choice['path'] in prof['allowed']
    if prof['arch']['int8'] and 'crt' in prof['allowed']:
        assert choice['path'] == 'crt' and 'CRT' in choice['reason']
    assert choice['pinned'] == dict(gemm_path=gaussian_te.PINNED_PATH_NAME[choice['path']], gemm_precision='float64',
                                    sparse_sources='auto', batch_targets=64)
    again = engine.compute(accelerator='cuda', devices=[0], density='gaussian', segments=seg)
    assert again.kernel == res.kernel and np.array_equal(again.matrix, res.matrix)    # same choice, same bits
    pinned = engine.compute(accelerator='cuda', devices=[0], density='gaussian', segments=seg, **choice['pinned'])
    assert pinned.kernel == res.kernel and np.array_equal(pinned.matrix, res.matrix)
    assert engine.compute(accelerator='cuda', devices=[0], density='gaussian', segments=seg,
                          gemm_path='dgemm').kernel.startswith('Gaussian-CUDA/dgemm/1gpu/')
    with pytest.raises(ValueError, match='gemm_path must be'):
        engine.compute(accelerator='cuda', devices=[0], density='gaussian', gemm_path='fp8')
    with pytest.raises(ValueError, match='does not meet'):
        engine.compute(accelerator='cuda', devices=[0], density='gaussian', gemm_path='fp16')
    with pytest.raises(ValueError, match='batch_targets apply only'):
        engine.compute(accelerator='cpu', gemm_path='dgemm')


def layouts(x, log_total_counts, steps):
    """The same series as (n_vars, T), (T, n_vars) and (n_segments, n_steps, n_vars), with matching conditions."""
    n, T = x.shape
    cells = T // steps
    sm = np.ascontiguousarray(x.T)
    return {'variables_first': (x, log_total_counts), 'samples_first': (sm, log_total_counts[0]),
            'segments_first': (sm.reshape(cells, steps, n), log_total_counts[0].reshape(cells, steps))}


def engine_result(data, names, layout, **kw):
    engine = _TransferEntropyEngine(data=data, variable_names=names, sources=names[::3], layout=layout)
    return engine.compute(density='gaussian', **kw)


def same_result(a, b):
    return (np.array_equal(a.matrix, b.matrix) and np.array_equal(a.partial_correlation, b.partial_correlation)
            and np.array_equal(a.p_values, b.p_values))


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_sample_major_layouts_give_the_same_bits(accelerator):
    steps = 60
    x, log_total_counts, _, seg = series(n=90, cells=40, steps=steps)
    names = np.array([f'g{i}' for i in range(90)])
    forms = layouts(x, log_total_counts, steps)
    paths = allowed_paths() if accelerator == 'cuda' else ['auto']
    for path in paths:
        kw = dict(accelerator=accelerator, tau=2, history=2)
        if accelerator == 'cuda':
            kw.update(devices=[0], gemm_path=path)
        ref = engine_result(forms['variables_first'][0], names, 'variables_first', conditions=log_total_counts,
                            segments=seg, **kw)
        for layout in ('samples_first', 'segments_first'):
            data, cond = forms[layout]
            extra = dict(segments=seg) if layout == 'samples_first' else {}
            r = engine_result(data, names, layout, conditions=cond, **extra, **kw)
            assert same_result(ref, r), (path, layout)
        # (m, T) conditions are accepted with a sample-major layout as well
        r = engine_result(forms['samples_first'][0], names, 'samples_first', conditions=log_total_counts,
                          segments=seg, **kw)
        assert same_result(ref, r)


@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('split', ['blocks', 'samples'])
def test_sample_major_chunks_split_segments_and_gpus(monkeypatch, split):
    """Several chunks, a segment longer than a chunk (its mean and sd from the host statistics) and several GPUs:
    the sample-major input gives the bits of the variable-major input."""
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', 700)
    x, log_total_counts, c2, seg = series(n=130)
    src = np.arange(0, 130, 4)
    sm = np.ascontiguousarray(x.T)
    for segments in (seg, None):
        for path in allowed_paths():
            kw = dict(tau=3, history=2, conditions=c2, segments=segments, gemm_path=path)
            ref = gpu_te(x, src, [0], **kw)
            assert ref['chunks'] > 3
            for g in range(1, torch.cuda.device_count() + 1):
                r = gpu_te(sm, src, list(range(g)), n_gpus=g, split=split, sample_major=True, **kw)
                assert same_bits(ref, r), (path, g, split, segments is None)


def test_layout_errors():
    x, log_total_counts, _, seg = series(n=30, cells=10, steps=40)
    names = np.array([f'g{i}' for i in range(30)])
    sm = np.ascontiguousarray(x.T)
    with pytest.raises(ValueError, match='layout must be one of'):
        _TransferEntropyEngine(data=x, variable_names=names, layout='columns')
    with pytest.raises(ValueError, match="needs a 3-D array"):
        _TransferEntropyEngine(data=x, variable_names=names, layout='segments_first')
    with pytest.raises(ValueError, match='variable_names length'):
        _TransferEntropyEngine(data=x, variable_names=names, layout='samples_first')
    engine = _TransferEntropyEngine(data=sm, variable_names=names, layout='samples_first')
    with pytest.raises(ValueError, match="applies only to density='gaussian'"):
        engine.compute(accelerator='cpu')
    with pytest.raises(ValueError, match='match none'):
        engine.compute(accelerator='cpu', density='gaussian', conditions=np.ones((5, 7)))
    cube = _TransferEntropyEngine(data=sm.reshape(10, 40, 30), variable_names=names)
    with pytest.raises(ValueError, match='implied'):
        cube.compute(accelerator='cpu', density='gaussian', segments=seg)


@pytest.mark.two_gpu
@GPU
def test_hoisted_division_matches_the_compiler_division():
    """The z-scores divide by the segment sd with the divisor part of the compiler's float64 division hoisted; the
    quotient must equal x / d bit for bit (a new toolkit or architecture can change the division sequence)."""
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    for device in range(torch.cuda.device_count()):
        for lo, hi in ((1, 2046), (1003, 1043), (0, 64), (1980, 2046), (0, 2046)):
            bad, example = module.division_check(20_000_000, 7 + lo, lo, hi, device)
            assert bad == 0, (device, lo, hi, example)


def test_gemm_path_aliases():
    from tenex import gaussian_te
    for name, canonical in (('int8', 'crt'), ('INT8', 'crt'), ('int8_slices', 'ozaki'), ('Int8-Slices', 'ozaki'),
                            ('fp64', 'dgemm'), ('FP64', 'dgemm'), ('fp64_emulated', 'emulated'),
                            ('FP64-Emulated', 'emulated'), ('fp32', 'sgemm'), ('FP16', 'fp16'), ('Ozaki', 'ozaki'),
                            ('CRT', 'crt'), ('DGEMM', 'dgemm'), ('auto', 'auto'), (' Auto ', 'auto')):
        assert gaussian_te.gemm_path_name(name) == canonical
    for bad in ('fp8', 'int4', '', None, 64):
        with pytest.raises(ValueError, match='gemm_path must be'):
            gaussian_te.gemm_path_name(bad)


@GPU
def test_gemm_path_aliases_select_the_paths():
    x, log_total_counts, _, seg = series(n=40)
    names = np.array([f'g{i}' for i in range(40)])
    engine = _TransferEntropyEngine(data=x, variable_names=names)
    allowed = allowed_paths()
    for alias, label in (('fp64', 'dgemm'), ('INT8', 'crt-int8-'), ('int8_slices', 'ozaki-int8-'),
                         ('fp64_emulated', 'emulated-fp64')):
        canonical = {'fp64': 'dgemm', 'INT8': 'crt', 'int8_slices': 'ozaki', 'fp64_emulated': 'emulated'}[alias]
        if canonical not in allowed:
            continue
        res = engine.compute(accelerator='cuda', devices=[0], density='gaussian', segments=seg, gemm_path=alias)
        ref = engine.compute(accelerator='cuda', devices=[0], density='gaussian', segments=seg, gemm_path=canonical)
        assert res.kernel.startswith(f'Gaussian-CUDA/{label}') and np.array_equal(res.matrix, ref.matrix)


def test_architecture_table():
    from tenex import gaussian_te_paths as gp
    info = dict(major=7, minor=5)
    assert gp.arch_row(info)['path'] == 'crt' and not gp.arch_row(info)['emulation']
    for key in ((8, 0), (9, 0), (10, 0), (10, 3)):                             # the CRT int8 route on every int8 part
        assert gp.arch_row(dict(major=key[0], minor=key[1]))['path'] == 'crt'
    assert gp.arch_row(dict(major=7, minor=0))['path'] == 'dgemm'              # no int8 tensor cores
    assert gp.arch_row(dict(major=12, minor=0))['path'] == 'crt'
    unknown = gp.arch_row(dict(major=12, minor=7))
    assert not unknown['known'] and unknown['path'] == 'crt'                   # nearest lower entry of the major
    assert gp.arch_row(dict(major=15, minor=0))['path'] == 'crt'
    every = list(gp.PATH_LIMIT)
    int8 = dict(arch=dict(path='crt'), allowed=every)
    assert [gp.table_path(int8, lv) for lv in gp.PRECISIONS] == ['crt', 'crt8', 'crt7']
    no_int8 = dict(arch=dict(path='dgemm'), allowed=['dgemm', 'emulated', 'sgemm', 'fp16'])
    assert [gp.table_path(no_int8, lv) for lv in gp.PRECISIONS] == ['dgemm', 'sgemm', 'fp16']
    assert gp.table_path(dict(arch=dict(path='crt'), allowed=['dgemm', 'ozaki'])) == 'dgemm'   # CRT failed its probe
    # the moduli of the CRT route at each level, for 'auto' and gemm_path='int8'
    assert [gp.resolve_path('crt', lv) for lv in gp.PRECISIONS] == ['crt', 'crt8', 'crt7']
    assert [gp.PATH_MODULI[gp.CRT_PATH[lv]] for lv in gp.PRECISIONS] == [16, 8, 7]


@pytest.mark.two_gpu
@GPU
def test_unwritable_cache_does_not_fail(monkeypatch, hooks, tmp_path):
    from tenex import gaussian_te_paths
    blocker = tmp_path / 'not_a_directory'
    blocker.write_text('x')
    hooks(cache_dir=str(blocker))
    monkeypatch.setattr(gaussian_te_paths, '_profiles', {})
    monkeypatch.setattr(gaussian_te_paths, '_calibrations', {})
    monkeypatch.setattr(gaussian_te_paths, '_path_rates', {})
    x, log_total_counts, _, seg = series(n=70)
    r = gpu_te(x, np.arange(10), list(range(min(torch.cuda.device_count(), 2))), tau=1, history=1, segments=seg)
    assert r['kernel'].startswith('Gaussian-CUDA/') and np.isfinite(r['te_bits']).all()
    # without a disk cache the rates are measured once in the process: the next call reuses them
    first = dict(gaussian_te_paths._path_rates)
    r2 = gpu_te(x, np.arange(10), [0], tau=1, history=1, segments=seg)
    assert dict(gaussian_te_paths._path_rates) == first and r2['path_choice']['path'] == gpu_te(
        x, np.arange(10), [0], tau=1, history=1, segments=seg)['path_choice']['path']


# ---------------------------------------------------------------- simpler input forms
@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_segment_ids_lists_and_condition_forms_give_the_same_bits(accelerator):
    x, log_total_counts, _, seg = series(n=20, cells=12, steps=50)
    n, T = x.shape
    steps = 50
    names = np.array([f'g{i}' for i in range(n)])
    kw = dict(accelerator=accelerator, tau=3, history=2)
    ref = engine_result(x, names, 'variables_first', segments=seg, conditions=log_total_counts, **kw)
    sm = np.ascontiguousarray(x.T)
    ids = np.repeat([f'cell{i}' for i in range(T // steps)], steps)
    assert same_result(ref, engine_result(x, names, 'variables_first', segment_ids=ids,
                                          conditions=log_total_counts[0], **kw))
    assert same_result(ref, engine_result(sm, names, 'samples_first', segment_ids=ids,
                                          conditions=log_total_counts.T, **kw))
    pieces = np.split(sm, T // steps)                       # back to back in one array: read in place
    engine = _TransferEntropyEngine(data=pieces, variable_names=names, sources=names[::3])
    assert engine._join_seconds == 0.0
    per_piece = np.split(log_total_counts[0], T // steps)
    assert same_result(ref, engine.compute(density='gaussian', conditions=per_piece, **kw))
    copies = [p.copy() for p in pieces]                     # separate arrays: joined once
    engine = _TransferEntropyEngine(data=copies, variable_names=names, sources=names[::3])
    assert same_result(ref, engine.compute(density='gaussian', conditions=[c[:, None] for c in per_piece], **kw))
    cube = sm.reshape(T // steps, steps, n)
    named = engine_result(cube, names, 'auto',
                          conditions={'log_total_counts': log_total_counts[0].reshape(T // steps, steps)}, **kw)
    assert same_result(ref, named) and named.condition_names == ['log_total_counts']


def test_input_form_errors():
    x, log_total_counts, _, seg = series(n=20, cells=12, steps=50)
    n, T = x.shape
    names = np.array([f'g{i}' for i in range(n)])
    sm = np.ascontiguousarray(x.T)
    with pytest.raises(ValueError, match='consecutive'):
        engine_result(sm, names, 'samples_first', accelerator='cpu', segment_ids=np.tile(np.arange(12), 50))
    with pytest.raises(ValueError, match='not both'):
        engine_result(x, names, 'variables_first', accelerator='cpu', segments=seg,
                      segment_ids=np.repeat(np.arange(12), 50))
    with pytest.raises(ValueError, match='implied'):
        engine_result(sm.reshape(12, 50, n), names, 'auto', accelerator='cpu', segments=seg)
    square = np.random.default_rng(1).normal(size=(6, 40)).astype(np.float32)
    with pytest.raises(ValueError, match='ambiguous'):
        engine_result(square, names[:6], 'variables_first', accelerator='cpu',
                      conditions=np.random.default_rng(2).normal(size=(40, 40)))
    with pytest.raises(ValueError, match='match none'):
        engine_result(x, names, 'variables_first', accelerator='cpu', conditions=np.ones(7))
    with pytest.raises(ValueError, match='apply only'):
        _TransferEntropyEngine(data=x, variable_names=names).compute(segment_ids=np.zeros(T))


# ---------------------------------------------------------------- generalized lags
def lagged_least_squares(x, c, starts, sources, tau, history, step, lags):
    """TE (bits) and R of each source block from explicit regressions with an intercept."""
    n, T = x.shape
    z = standardize(x.astype(np.float64), starts, T)
    cz = standardize(c, starts, T) if c is not None else np.zeros((0, T))
    lead = max((history - 1) * step, max(lags))
    ends = list(starts[1:]) + [T]
    ts = np.concatenate([np.arange(a + lead, b - tau) for a, b in zip(starts, ends)])

    def rss(y, regressors):
        design = np.column_stack([np.ones(len(ts))] + regressors)
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        return float(np.sum((y - design @ beta) ** 2))
    te, r = np.zeros((len(sources), n)), np.zeros((len(sources), n))
    for g in range(n):
        f = z[g, ts + tau]
        base = [z[g, ts - j * step] for j in range(history)] + [cz[i, ts + tau] for i in range(len(cz))] + \
               [cz[i, ts] for i in range(len(cz))]
        r0 = rss(f, base)
        for i, s in enumerate(sources):
            if s == g:
                continue
            r2 = max(0.0, 1.0 - rss(f, base + [z[s, ts - lag] for lag in lags]) / r0)
            te[i, g], r[i, g] = -0.5 * np.log2(1.0 - r2), np.sqrt(r2)
    return te, r


LAG_CASES = [dict(history=3, history_step=3), dict(source_lags=(5,)), dict(history=2, history_step=2,
             source_lags=(0, 2, 5)), dict(source_lags=(0, 1, 3, 6)), dict(n_conditions=12, history=2),
             dict(n_conditions=12, history=2, source_lags=(0, 4)),
             dict(history=12), dict(history=20, history_step=2, source_lags=(0, 3))]


@pytest.mark.parametrize('case', range(len(LAG_CASES)))
@pytest.mark.parametrize('path', ['cpu', 'dgemm', 'ozaki', 'crt', 'emulated'])
def test_generalized_lags_match_least_squares(case, path):
    if path != 'cpu' and (not CUDA or path not in allowed_paths()):
        pytest.skip('path not available')
    opts = dict(LAG_CASES[case])
    x, log_total_counts, _, seg = series(seed=5, n=24, cells=8, steps=80)
    m = opts.pop('n_conditions', 1)
    c = np.vstack([log_total_counts] + [np.random.default_rng(10 + i).normal(size=log_total_counts.shape)
                                        for i in range(m - 1)])
    src = np.arange(0, 24, 3)
    te_ref, r_ref = lagged_least_squares(x, c, seg, src, 2, opts.get('history', 1), opts.get('history_step', 1),
                                         opts.get('source_lags', (0,)))
    device = torch.device('cpu') if path == 'cpu' else [0]
    kw = {} if path == 'cpu' else dict(gemm_path=path)
    out = gpu_te(x, src, device, tau=2, conditions=c, segments=seg, **opts, **kw)
    assert np.abs(out['te_bits'] - te_ref).max() < 1e-10
    assert np.abs(np.abs(out['partial_correlation']) - r_ref).max() < 1e-10
    assert np.all((out['p_value'] >= 0) & (out['p_value'] <= 1))


@MULTI
@pytest.mark.parametrize('path', ['ozaki', 'crt', 'dgemm'])
def test_generalized_lags_same_bits_on_gpu_counts_and_bounds(path):
    if path not in allowed_paths():
        pytest.skip('path not available')
    x, log_total_counts, c2, seg = series(n=300, cells=60, steps=120)
    src = np.arange(0, 300, 7)
    for opts in (dict(history=3, history_step=4, source_lags=(0, 5, 10), conditions=log_total_counts),
                 dict(history=2, source_lags=(0, 3), conditions=c2)):
        kw = dict(tau=10, segments=seg, gemm_path=path, **opts)
        one = gpu_te(x, src, [0], **kw)
        assert same_bits(one, gpu_te(x, src, list(range(torch.cuda.device_count())), **kw))
        assert same_bits(one, gpu_te(x, src, [0], max_gpu_memory='800M', **kw))


def test_lag_option_errors():
    x, log_total_counts, _, seg = series(n=24, cells=8, steps=40)
    with pytest.raises(ValueError, match='source_lags'):
        gpu_te(x, np.arange(8), torch.device('cpu'), segments=seg, source_lags=(0, 1, 2, 3, 4))
    with pytest.raises(ValueError, match='source_lags'):
        gpu_te(x, np.arange(8), torch.device('cpu'), segments=seg, source_lags=(1, 1))
    with pytest.raises(ValueError, match='history_step'):
        gpu_te(x, np.arange(8), torch.device('cpu'), segments=seg, history_step=0)


# ---------------------------------------------------------------- precision levels
@GPU
def test_float32_level_accuracy_and_choice():
    if 'crt8' not in allowed_paths('float32'):
        pytest.skip('no int8 tensor cores')
    x, log_total_counts, _, seg = series(n=150, cells=40, steps=60)
    src = np.arange(0, 150, 2)
    kw = dict(tau=3, history=2, conditions=log_total_counts, segments=seg)
    f64 = gpu_te(x, src, [0], gemm_path='dgemm', **kw)
    f32 = gpu_te(x, src, [0], gemm_precision='float32', **kw)
    assert f32['path_choice']['path'] in ('crt8', 'ozaki4', 'sgemm') and f32['kernel'].endswith('/float32')
    assert f32['path_choice']['precision'] == 'float32'
    big = np.abs(f64['te_bits']) >= 1e-6
    assert np.max(np.abs(f32['te_bits'] - f64['te_bits'])[big] / np.abs(f64['te_bits'])[big]) <= 1e-4
    assert np.max(np.abs(f32['partial_correlation'] - f64['partial_correlation'])) <= 1e-6
    # explicit paths at the level: int8 runs its float32 moduli, int8_slices its float32 slices, fp64 stays float64
    for path, label in (('int8', 'crt-int8-8'), ('int8_slices', 'ozaki-int8-4'), ('fp32', 'sgemm-fp32')):
        r = gpu_te(x, src, [0], gemm_precision='float32', gemm_path=path, **kw)
        assert r['kernel'].startswith(f'Gaussian-CUDA/{label}/')
        assert np.max(np.abs(r['partial_correlation'] - f64['partial_correlation'])) <= 1e-6
    assert same_bits(f64, gpu_te(x, src, [0], gemm_precision='float32', gemm_path='fp64', **kw))
    with pytest.raises(ValueError, match='gemm_precision'):
        gpu_te(x, src, [0], gemm_precision='float8', **kw)
    with pytest.raises(ValueError, match='does not meet'):
        gpu_te(x, src, [0], gemm_precision='float64', gemm_path='fp32', **kw)


@MULTI
def test_float32_level_same_bits_on_gpu_counts_and_bounds():
    if 'crt8' not in allowed_paths('float32'):
        pytest.skip('no int8 tensor cores')
    x, log_total_counts, c2, seg = series(n=300, cells=60, steps=120)
    src = np.arange(0, 300, 5)
    kw = dict(tau=5, history=3, conditions=c2, segments=seg, gemm_precision='float32', gemm_path='int8')
    one = gpu_te(x, src, [0], **kw)
    assert same_bits(one, gpu_te(x, src, list(range(torch.cuda.device_count())), **kw))
    assert same_bits(one, gpu_te(x, src, [0], max_gpu_memory='800M', **kw))


@GPU
def test_float16_level_accuracy():
    if 'fp16' not in allowed_paths('float16'):
        pytest.skip('no half-precision tensor cores')
    x, log_total_counts, _, seg = series(n=150, cells=40, steps=60)
    src = np.arange(0, 150, 2)
    kw = dict(tau=3, history=2, conditions=log_total_counts, segments=seg)
    f64 = gpu_te(x, src, [0], gemm_path='dgemm', **kw)
    f16 = gpu_te(x, src, [0], gemm_precision='float16', gemm_path='fp16', **kw)
    assert f16['kernel'].startswith('Gaussian-CUDA/tensor-fp16/') and f16['kernel'].endswith('/float16')
    assert np.max(np.abs(f16['partial_correlation'] - f64['partial_correlation'])) <= 1e-4
    auto = gpu_te(x, src, [0], gemm_precision='float16', **kw)
    assert auto['path_choice']['path'] in [p for p in allowed_paths('float16')]


@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('path', ['sgemm', 'fp16'])
def test_low_precision_same_bits_on_gpu_counts_and_bounds(path):
    precision = 'float16' if path == 'fp16' else 'float32'
    if path not in allowed_paths(precision):
        pytest.skip('path not available')
    x, log_total_counts, c2, seg = series(n=300, cells=60, steps=120)
    src = np.arange(0, 300, 5)
    for c in (log_total_counts, c2):
        kw = dict(tau=5, history=3, conditions=c, segments=seg, gemm_precision=precision, gemm_path=path)
        one = gpu_te(x, src, [0], **kw)
        if torch.cuda.device_count() > 1:                    # the target blocks on two GPUs
            two = gpu_te(x, src, [0, 1], n_gpus=2, split='blocks', **kw)
            assert two['n_gpus'] == 2 and two['split'] == 'blocks'
            assert same_bits(one, two)
        # blocks of fewer targets: half the bytes of the block of the call above for the blocks, beyond what the
        # process holds on GPU 0 and the cuBLAS handle of the call (the cap counts the memory that PyTorch holds
        # there, such as the cuBLAS workspaces of earlier calls of the process)
        from tenex import gaussian_te
        plan = gaussian_te.sample_plan(seg, x.shape[1], 3, 5)
        sb, tb, step = one['block']
        whole = gaussian_te.call_bytes(gaussian_te._module(True), sb, tb, plan, path, 3, c.shape[0], 4, plan.n_chunks,
                                       step=step if step < tb else None)
        held = torch.cuda.memory_allocated(0)
        bounded = gpu_te(x, src, [0], max_gpu_memory=whole // 2 + gaussian_te.blas_handle_bytes(0) + held, **kw)
        assert bounded['block'][2] < one['block'][2]
        assert same_bits(one, bounded)


@GPU
def test_crt_rebuild_is_exact_and_meets_the_dgemm_error():
    """The CRT path rebuilds the exact integer products of the rounded rows (checked against Python integers), its
    range covers every chunk (M > 2 K 2^(2 bits) + 1 with the largest bits), and at the float64 level its error
    against the correctly rounded products stays at or below that of DGEMM."""
    import math
    from tenex import gaussian_te, gaussian_te_paths
    module = gaussian_te._module(True)
    moduli = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 167]
    for n_mod in (2, 8, 9, 15, 16, 20):
        for K in (100, 4096, 65536, 131071):
            b = module.crt_bits(n_mod, K)
            M = math.prod(moduli[:n_mod])
            assert b == 53 or M <= 2 * K * 2 ** (2 * (b + 1)) + 1           # the largest bits
            if b >= 1:
                assert M > 2 * K * 2 ** (2 * b) + 1
    g = torch.Generator(device='cuda:0').manual_seed(1)
    S = torch.randn(5, 4096, device='cuda:0', dtype=torch.float64, generator=g)
    T = torch.randn(7, 4096, device='cuda:0', dtype=torch.float64, generator=g) * 3
    Sh, Th = S.cpu().numpy(), T.cpu().numpy()
    es, et = np.frexp(np.abs(Sh).max(1))[1], np.frexp(np.abs(Th).max(1))[1]
    for n_mod in (4, 8, 16):
        b = module.crt_bits(n_mod, 4096)
        G = module.crt_cross_product(S, T, n_mod, 0).cpu().numpy()
        Xs = [[int(v) for v in np.rint(np.ldexp(Sh[i], b - es[i]))] for i in range(5)]
        Xt = [[int(v) for v in np.rint(np.ldexp(Th[r], b - et[r]))] for r in range(7)]
        for i in range(5):
            for r in range(7):
                C = sum(p * q for p, q in zip(Xs[i], Xt[r]))
                assert G[i, r] == math.ldexp(float(C), int(es[i] + et[r] - 2 * b)), (n_mod, i, r)
    probes = gaussian_te_paths.probe_paths(module, 0)
    if probes['crt']['ok']:
        assert probes['crt']['error'] <= max(probes['dgemm']['error'], 1e-17)
        assert probes['crt8']['error'] <= gaussian_te_paths.PATH_ERROR_LIMIT_FLOAT32



def window_reference(Z, offsets, series, delta, cols0, nc, method):
    """The rows of crt_cross_windows by definition: TP row a tb + j is series series[a] (j when < 0) at the samples
    cols0 + delta[a] + i, shifted by the offset of target j within the mirrored (or circular) series."""
    n_mod, _, T = Z.shape
    tb = len(offsets)
    rows = []
    for a, (s, d) in enumerate(zip(series, delta)):
        for j in range(tb):
            p = cols0 + d + np.arange(nc) + int(offsets[j])
            if method == 0:
                p = p % (2 * T)
                p = np.where(p < T, p, 2 * T - 1 - p)
            else:
                p = p % T
            rows.append(Z[:, j if s < 0 else s, p])
    ncp = -(-nc // 16) * 16
    out = np.zeros((n_mod, -(-max(len(rows), 1) // 16) * 16, ncp), np.int8)
    out[:, :len(rows), :nc] = np.stack(rows, 1)
    return out


@GPU
@pytest.mark.parametrize('T,tb,ns,kv,m,tau,step,method,n_mod,first', [
    (61, 1, 1, 2, 0, 1, 1, 0, 6, 0), (300, 37, 70, 2, 0, 1, 1, 1, 16, 0), (459, 64, 188, 3, 0, 1, 2, 0, 16, 0),
    (500, 45, 33, 3, 2, 2, 1, 0, 8, 0), (520, 23, 400, 2, 1, 1, 1, 1, 16, 37), (777, 31, 640, 4, 0, 3, 2, 0, 2, 5),
    (1200, 200, 129, 2, 0, 1, 1, 0, 20, 300)])
def test_crt_window_products_equal_the_gathered_rows(T, tb, ns, kv, m, tau, step, method, n_mod, first):
    """crt_cross_windows (TP rows read from the window planes at the offset of their target) equals
    crt_cross_residues on the rows gathered by definition, bit for bit: both tile shapes (fewer and more than 384
    sources; on sm_75 the gathered route from 512 sources), mirror and circular windows (planes of one period and
    its continuation), condition rows, several block rows, a later chunk (first > 0) and the
    extreme offsets."""
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    rng = np.random.default_rng(T + tb + ns)
    dev = torch.device('cuda', 0)
    lead = (kv - 2) * step
    cols0, nc = lead + first, T - lead - tau - first
    bits = int(module.crt_bits(n_mod, nc))
    Z = rng.integers(-128, 128, size=(n_mod, tb + m, T)).astype(np.int8)
    W = torch.zeros((n_mod, tb + m, int(module.crt_window_length(T, method))), dtype=torch.int8, device=dev)
    W[:, :, :T] = torch.from_numpy(Z).to(dev)
    module.crt_window_fill(W, T, method)
    Wh = W.cpu().numpy()
    t = np.arange(Wh.shape[2]) % (2 * T if method == 0 else T)       # the periodic sequence of the method
    assert np.array_equal(Wh, Z[:, :, np.where(t < T, t, 2 * T - 1 - t)])
    lo, hi = (max(1, int(np.ceil(0.1 * T))), min(int(np.floor(1.9 * T)), 2 * T - 1)) if method == 0 else \
        (max(1, int(np.ceil(0.1 * T))), min(int(np.floor(0.9 * T)), T - 1))
    off = rng.integers(lo, hi + 1, size=tb).astype(np.int32)
    off[0], off[-1] = lo, hi
    series = [-1] * kv + [tb + (c if c < m else c - m) for c in range(2 * m)]
    delta = [tau] + [-(a - 1) * step for a in range(1, kv)] + [tau if c < m else 0 for c in range(2 * m)]
    expo_series = rng.integers(-4, 5, size=tb + m).astype(np.int32)
    tp_expo = np.concatenate([expo_series[np.arange(tb) if s < 0 else np.full(tb, s)] for s in series])
    ncp, nsp = -(-nc // 16) * 16, -(-ns // 16) * 16
    S = np.zeros((n_mod, nsp, ncp), np.int8)
    S[:, :ns, :nc] = rng.integers(-128, 128, size=(n_mod, ns, nc))
    s_expo = torch.from_numpy(rng.integers(-4, 5, size=ns).astype(np.int32)).to(dev)
    S = torch.from_numpy(S).to(dev)
    TP = torch.from_numpy(window_reference(Z, off, series, delta, cols0, nc, method)).to(dev)
    tp_expo = torch.from_numpy(tp_expo).to(dev)
    ref = module.crt_cross_residues(S, s_expo, TP, tp_expo, n_mod, bits, nc)
    off = torch.from_numpy(off).to(dev)
    got = module.crt_cross_windows(S, s_expo, W, off, series, delta, cols0, T, method, tp_expo, n_mod, bits, nc)
    assert torch.equal(got.view(torch.int64), ref.view(torch.int64))
    with pytest.raises(RuntimeError, match='within the series'):
        module.crt_cross_windows(S, s_expo, W, off, series, delta, cols0 + T, T, method, tp_expo, n_mod, bits, nc)


def reference_plan(starts, n_time, lead, tau, chunk_samples):
    """Chunks, local columns and local segments of every sample, one segment and one sample at a time."""
    a = list(starts)
    b = a[1:] + [n_time]
    n_seg = [max(0, b[j] - a[j] - lead - tau) for j in range(len(a))]
    chunks, first, filled = [], -1, 0
    for j, nj in enumerate(n_seg):
        if nj > chunk_samples:
            if first >= 0:
                chunks.append(('w', first, j))
                first, filled = -1, 0
            q = -(-nj // chunk_samples)
            edges = [round(i * nj / q) for i in range(q + 1)]
            chunks += [('p', j, edges[i], edges[i + 1]) for i in range(q)]
        elif first < 0:
            first, filled = j, nj
        elif filled + nj > chunk_samples:
            chunks.append(('w', first, j))
            first, filled = j, nj
        else:
            filled += nj
    if first >= 0:
        chunks.append(('w', first, len(n_seg)))
    ts, sg = [], []
    for c in chunks:
        if c[0] == 'w':
            col0 = a[c[1]]
            for j in range(c[1], c[2]):
                for p in range(n_seg[j]):
                    ts.append(a[j] + lead + p - col0)
                    sg.append(j - c[1])
        else:
            _, j, p0, p1 = c
            col0 = a[j] + lead + p0 - lead
            for p in range(p0, p1):
                ts.append(a[j] + lead + p - col0)
                sg.append(0)
    return len(chunks), np.array(ts, dtype=np.int32), np.array(sg, dtype=np.int32)


def test_sample_plan_matches_a_sample_by_sample_reference():
    from tenex import gaussian_te
    rng = np.random.default_rng(5)
    for trial in range(60):
        lens = rng.integers(0, 400, int(rng.integers(1, 60)))
        if trial % 3 == 0:
            lens[rng.integers(0, len(lens), 2)] = rng.integers(900, 3000, 2)
        if trial % 4 == 0:
            lens[rng.integers(0, len(lens), 3)] = 0
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
        n_time = int(lens.sum())
        if n_time == 0:
            continue
        lead, tau, chunk = int(rng.integers(0, 4)), int(rng.integers(1, 9)), int(rng.choice([64, 300, 1000]))
        plan = gaussian_te.sample_plan(starts, n_time, lead + 1, tau, chunk_samples=chunk, lead=lead)
        n_chunks, ts, sg = reference_plan(starts, n_time, lead, tau, chunk)
        assert plan.n_chunks == n_chunks
        assert np.array_equal(plan.columns(), ts) and plan.ts.numel() == 0     # no per-sample arrays on the host


@pytest.mark.two_gpu
@GPU
def test_staging_pieces_give_the_same_bits(monkeypatch):
    from tenex import gaussian_te
    x, log_total_counts, c2, seg = series(n=300, cells=60, steps=120)
    src = np.arange(0, 300, 4)
    devices = list(range(torch.cuda.device_count()))
    # one path for every GPU count ('auto' may choose another path with several GPUs, and paths differ in the bits)
    path = 'crt' if 'crt' in allowed_paths() else 'dgemm'
    kw = dict(tau=5, history=3, conditions=c2, segments=seg, gemm_path=path)
    whole = gpu_te(x, src, [0], **kw)
    monkeypatch.setattr(gaussian_te, 'STAGING_PIECE_BYTES', 4096)        # many pieces in every chunk
    assert same_bits(whole, gpu_te(x, src, [0], **kw))
    assert same_bits(whole, gpu_te(np.ascontiguousarray(x.T), src, devices, sample_major=True, **kw))
    assert same_bits(whole, gpu_te(x, src, devices, **kw))


@pytest.mark.parametrize('accelerator', ACCELERATORS)
def test_outputs_option(accelerator):
    x, log_total_counts, _, seg = series(n=60, cells=20, steps=50)
    names = np.array([f'g{i}' for i in range(60)])
    eng = _TransferEntropyEngine(data=x, variable_names=names, sources=names[::3])
    kw = dict(accelerator=accelerator, density='gaussian', tau=2, conditions=log_total_counts, segments=seg)
    full = eng.compute(**kw)
    te_only = eng.compute(**kw, outputs=('te',))
    assert np.array_equal(np.asarray(te_only.matrix), np.asarray(full.matrix))
    assert te_only.partial_correlation is None and te_only.p_values is None
    pv = eng.compute(**kw, outputs=('te', 'p_values'))
    assert pv.partial_correlation is None and np.array_equal(pv.p_values, full.p_values)
    for bad in (('partial_correlation',), ('te', 'pvalue'), 'p_value'):
        with pytest.raises(ValueError, match='outputs'):
            eng.compute(**kw, outputs=bad)
    with pytest.raises(ValueError, match='outputs'):
        eng.compute(accelerator=accelerator, outputs=('te',))


@GPU
def test_lower_precision_data_check(monkeypatch):
    """Sparse rows of rare large values (as in scRNA-seq counts): the slices of the float32 level exceed its limit on
    such data, the CRT path does not; the check never switches paths."""
    from tenex import gaussian_te
    if not {'crt8', 'ozaki4'} <= set(allowed_paths('float32')):
        pytest.skip('no int8 tensor cores')
    monkeypatch.setattr(gaussian_te, 'DATA_CHECK_MIN_WORK', 0)
    rng = np.random.default_rng(11)
    n, n_time = 300, 60000
    x = np.zeros((n, n_time), dtype=np.float32)
    for g in range(n):
        hit = rng.random(n_time) < 10 ** rng.uniform(-3.5, -0.5)
        x[g, hit] = rng.gamma(1.0, 1.0, hit.sum()) * (1 + 20 * (rng.random(hit.sum()) < 0.02))
    x[1:50, 1:] += 0.3 * x[0:49, :-1]
    src = np.arange(0, n, 3)
    ok = gpu_te(x, src, [0], gemm_precision='float32', gemm_path='int8')
    check = ok['path_choice']['data_check']
    assert check['max_partial_correlation_error'] <= check['limit'] == 1e-4 and check['sources'] == 64
    # the rows of rare large values reach many sd: the slices take the float64 level (LEVEL_PEAKS), and without
    # that rule the data check refuses them
    with pytest.warns(UserWarning, match='standard deviations'):
        slices = gpu_te(x, src, [0], gemm_precision='float32', gemm_path='int8_slices')
    assert slices['gemm_precision'] == 'float64'
    with monkeypatch.context() as patch:
        patch.setattr(gaussian_te, 'LEVEL_PEAKS', {})
        with pytest.raises(ValueError, match='partial-correlation error'):
            gpu_te(x, src, [0], gemm_precision='float32', gemm_path='int8_slices')
    assert 'data_check' not in gpu_te(x, src, [0], gemm_path='int8')['path_choice']   # float64: no check
    monkeypatch.setattr(gaussian_te, 'DATA_CHECK_MIN_WORK', 10 ** 30)
    monkeypatch.setattr(gaussian_te, 'LEVEL_PEAKS', {})
    skipped = gpu_te(x, src, [0], gemm_precision='float32', gemm_path='int8_slices')
    assert skipped['path_choice']['data_check']['skipped'] == 'short call'


@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('layout', ['variables_first', 'samples_first', 'segments_first'])
def test_page_locked_input_gives_the_same_bits(monkeypatch, hooks, layout):
    """With the hook gaussian_pin_input an engine page-locks its input (opt-in), and the chunks are then copied straight
    from it; the results equal those of the staged copy, for every layout and for sources that need several runs of
    variables, and the registration ends with the engine."""
    from tenex import gaussian_te
    import gc
    monkeypatch.setattr(gaussian_te, 'PIN_MIN_BYTES', 0)
    x, log_total_counts, c2, seg = series(n=120, cells=30, steps=80)
    names = np.array([f'g{i}' for i in range(120)])
    sources = names[[0, 1, 2, 9, 10, 40, 77, 78, 119]]           # several runs of consecutive variables
    if layout == 'variables_first':
        data, kw = x, dict(segments=seg, conditions=c2)
    elif layout == 'samples_first':
        data, kw = np.ascontiguousarray(x.T), dict(segments=seg, conditions=np.ascontiguousarray(c2.T))
    else:
        data = np.ascontiguousarray(x.T.reshape(30, 80, 120))
        kw = dict(conditions=np.ascontiguousarray(c2.T.reshape(30, 80, 2)))
    devices = list(range(torch.cuda.device_count()))
    results = {}
    for pin in ('0', '1'):
        hooks(gaussian_pin_input=pin)
        eng = _TransferEntropyEngine(data=data, variable_names=names, sources=sources, layout=layout)
        for d in (devices[:1], devices):                   # one path: 'auto' may choose another path for a GPU count
            res = eng.compute(accelerator='cuda', devices=d, density='gaussian', tau=3, history=2, gemm_path='fp64',
                              **kw)
            results[(pin, len(d))] = (np.asarray(res.matrix), res.partial_correlation, res.p_values)
        assert (getattr(eng, '_pinned_input', None) is not None) == (pin == '1')
        handle = getattr(eng, '_pinned_input', None)
        del eng, res
        gc.collect()
        assert handle is None or not handle.alive                  # unregistered with the engine
    ref = results[('0', 1)]
    for key, val in results.items():
        assert all(np.array_equal(a, b) for a, b in zip(ref, val)), key
    hooks(gaussian_pin_input='sometimes')
    with pytest.raises(ValueError, match='gaussian_pin_input'):
        _TransferEntropyEngine(data=x, variable_names=names).compute(accelerator='cuda', devices=devices[:1],
                                                                       density='gaussian', segments=seg)


# ---------------------------------------------------------------- sparse products
def sparse_counts(n=400, n_time=6000, density=0.02, seed=5, mixed=True):
    """log1p counts with most values zero (snapshot-like); mixed: also five dense variables, two all-zero variables
    and one constant nonzero variable (the dense ones take the dense path)."""
    rng = np.random.default_rng(seed)
    rate = rng.gamma(0.3, 1.0, size=n)[:, None] * (rng.random((n, n_time)) < density)
    x = np.log1p(rng.poisson(rate * 5.0)).astype(np.float32)
    if mixed:
        x[:5] = np.log1p(rng.poisson(3.0, size=(5, n_time))).astype(np.float32)
        x[5:7] = 0.0
        x[7] = 1.5
    return x


@GPU
def test_sparse_path_matches_the_dense_path(monkeypatch):
    x = sparse_counts()
    src = np.arange(x.shape[0])
    dense = gpu_te(x, src, [0], sparse=False)
    sparse = gpu_te(x, src, [0])
    info = sparse['path_choice']['sparse']
    assert '/sparse-' in sparse['kernel'] and info['n_sparse'] > 0.9 * len(src) and info['n_dense'] >= 5
    assert np.nanmax(np.abs(sparse['partial_correlation'] - dense['partial_correlation'])) < 1e-12
    assert np.nanmax(np.abs(sparse['te_bits'] - dense['te_bits'])) < 1e-12
    seg = np.arange(0, x.shape[1], 1500)            # several segments, raw and standardized
    for standardize in (False, True):
        dense = gpu_te(x, src, [0], segments=seg, segment_standardize=standardize, sparse=False)
        sparse = gpu_te(x, src, [0], segments=seg, segment_standardize=standardize)
        assert '/sparse-' in sparse['kernel']
        assert np.nanmax(np.abs(sparse['partial_correlation'] - dense['partial_correlation'])) < 1e-12


@GPU
@pytest.mark.parametrize('kw', [dict(), dict(history=3, history_step=2), dict(source_lags=(0, 2), tau=2)])
def test_sparse_target_slices_keep_the_bits(monkeypatch, kw):
    """The sparse products split each source row over target slices (more blocks where few rows fit the L2 cache):
    every output keeps its chain, so any slice count, launch size and block size gives the same bits."""
    from tenex import gaussian_te
    x = sparse_counts(n=700)
    src = np.arange(x.shape[0])
    ref = gpu_te(x, src, [0], **kw)
    assert ref['path_choice']['sparse']['n_sparse'] > 0.9 * len(src)
    assert ref['path_choice']['sparse']['shared']
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED', False)            # the outputs in global memory
    for sub, slices, threads in ((16, 1, 256), (16, 3, 128), (16, 8, 64), (7, 16, 128), (None, None, 128)):
        monkeypatch.setattr(gaussian_te, 'SPARSE_SUB', sub)
        monkeypatch.setattr(gaussian_te, 'SPARSE_TARGET_SLICES', slices)
        monkeypatch.setattr(gaussian_te, 'SPARSE_SLICE_THREADS', threads)
        r = gpu_te(x, src, [0], **kw)
        if slices:
            assert r['path_choice']['sparse']['n_slices'] == slices
        assert not r['path_choice']['sparse']['shared']
        assert same_bits(ref, r), (sub, slices, threads)
    # the outputs of each block in shared memory: any slices, block size and group
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED', None)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SUB', None)
    monkeypatch.setattr(gaussian_te, 'SPARSE_TARGET_SLICES', None)
    for slices, threads, group in ((1, 128, 256), (3, 256, 256), (64, 128, 5), (700, 128, 256), (None, 256, 33)):
        monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_SLICES', slices)
        monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_THREADS', threads)
        monkeypatch.setattr(gaussian_te, 'SPARSE_GROUP', group)
        monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_GROUP', group)
        r = gpu_te(x, src, [0], **kw)
        if slices:                          # without a count, the rule may keep the other kernel (shared memory)
            assert r['path_choice']['sparse']['shared'] and r['path_choice']['sparse']['n_slices'] == slices
        assert same_bits(ref, r), (slices, threads, group)
    # the rule: slices of at least SPARSE_SHARED_MIN_WIDTH targets within the shared memory of a block, else none
    module = gaussian_te._module(True)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_SLICES', None)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_THREADS', 128)
    assert gaussian_te.sparse_shared_slices(module, [0], 22469, 2) >= 3
    assert gaussian_te.sparse_shared_slices(module, [0], 100, 2) == 1
    assert gaussian_te.sparse_shared_slices(module, [0], 22469, 4096) == 0
    # the slice bounds: entry k of a column is the first target >= k ceil(n / S)
    tptr = torch.tensor([0, 3, 3, 7], dtype=torch.int64, device='cuda')
    tidx = torch.tensor([0, 4, 9, 1, 2, 5, 8], dtype=torch.int32, device='cuda')
    cs = module.sparse_column_slices(tptr, tidx, 10, 3).view(3, 4).cpu().numpy()     # slices of 4 targets
    assert cs.tolist() == [[0, 1, 2, 3], [3, 3, 3, 3], [3, 5, 6, 7]]


@pytest.mark.two_gpu
@GPU
def test_sparse_path_bits_do_not_depend_on_grouping_bound_layout_or_gpus(monkeypatch):
    from tenex import gaussian_te
    x = sparse_counts(n=300, n_time=4000, mixed=False)     # every source sparse: no automatic dense path choice
    src = np.arange(x.shape[0])
    ref = gpu_te(x, src, [0])
    assert f'/sparse-{len(src)}of{len(src)}' in ref['kernel']
    for group, sub in ((7, 3), (64, 1), (512, 512), (1, None)):
        monkeypatch.setattr(gaussian_te, 'SPARSE_GROUP', group)
        monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_GROUP', group)
        monkeypatch.setattr(gaussian_te, 'SPARSE_SUB', sub)
        assert same_bits(ref, gpu_te(x, src, [0]))
    monkeypatch.setattr(gaussian_te, 'SPARSE_GROUP', 256)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_GROUP', 4096)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SUB', None)
    monkeypatch.setattr(gaussian_te, 'SPARSE_ORDER_BY_WORK', False)       # the given source order
    assert same_bits(ref, gpu_te(x, src, [0]))
    assert same_bits(ref, gpu_te(x, src, [0], max_gpu_memory='600M'))
    monkeypatch.setattr(gaussian_te, 'SPARSE_ORDER_BY_WORK', True)
    assert same_bits(ref, gpu_te(x, src, [0], max_gpu_memory='600M'))
    assert same_bits(ref, gpu_te(np.ascontiguousarray(x.T), src, [0], sample_major=True))
    if torch.cuda.device_count() > 1:
        assert same_bits(ref, gpu_te(x, src, list(range(torch.cuda.device_count())), n_gpus=2))


@MULTI
def test_default_rule_gives_the_same_bits_on_one_and_several_gpus():
    x = sparse_counts(n=400, n_time=6000)                  # sparse sources and a dense remainder on the automatic path
    src = np.arange(x.shape[0])
    one = gpu_te(x, src, [0])
    info = one['path_choice']['sparse']
    assert '/sparse-' in one['kernel'] and info['n_sparse'] > 0 and info['n_dense'] >= 5
    devices = list(range(torch.cuda.device_count()))
    for kw in (dict(), dict(n_gpus=len(devices)), dict(n_gpus=len(devices), split='samples')):
        several = gpu_te(x, src, devices, **kw)
        assert several['path_choice']['path'] == one['path_choice']['path']
        assert several['path_choice']['sparse']['n_sparse'] == info['n_sparse'] and same_bits(one, several)


@GPU
def test_sparse_rule_reads_the_precision_level(monkeypatch):
    from tenex import gaussian_te
    x = sparse_counts(n=200, n_time=4000)
    src = np.arange(x.shape[0])
    for level in ('float64', 'float32', 'float16'):
        r = gpu_te(x, src, [0], gemm_precision=level)
        assert r['path_choice']['sparse']['rho'] == gaussian_te.SPARSE_RHO[level]
    monkeypatch.setitem(gaussian_te.SPARSE_RHO, 'float16', 0.0)
    half = gpu_te(x, src, [0], gemm_precision='float16')
    assert '/sparse-' not in half['kernel'] and 'float16 level' in half['path_choice']['sparse']['reason']
    monkeypatch.setitem(gaussian_te.SPARSE_RHO, 'float32', 0.01)
    single = gpu_te(x, src, [0], gemm_precision='float32')
    assert '/sparse-' in single['kernel'] and single['path_choice']['sparse']['rho'] == 0.01


@GPU
def test_sparse_products_equal_a_sequential_reference():
    from tenex import gaussian_te
    x = sparse_counts(n=120, n_time=3000)
    n, n_time = x.shape
    shape = gaussian_te.sparse_shape(2, 1, 1, (0,), np.array([0]), n_time, True, None)
    module = gaussian_te._module(True)
    csr = gaussian_te._sparse_device(gaussian_te._sparse_host(module, x, False, shape), 0)
    valid = torch.from_numpy(shape.valid()).to('cuda:0')
    sel = [8, 9, 30, 31, 77]
    out_t = torch.zeros((len(sel), n), dtype=torch.float64, device='cuda:0')
    out_f = torch.zeros_like(out_t)
    module.sparse_rows(csr['gptr'], csr['gidx'], csr['gval'], csr['tptr'], csr['tidx'], csr['tval'], valid,
                       torch.tensor(sel, device='cuda:0'), 2, out_t, out_f, 256)
    xd = x.astype(np.float64)
    ref_t, ref_f = np.zeros((len(sel), n)), np.zeros((len(sel), n))
    for k, s in enumerate(sel):                      # float32 products are exact in float64: same chains
        for t in np.flatnonzero(xd[s, :n_time - 2]):
            ref_t[k] += xd[s, t] * xd[:, t]
            ref_f[k] += xd[s, t] * xd[:, t + 2]
    assert np.array_equal(out_t.cpu().numpy(), ref_t) and np.array_equal(out_f.cpu().numpy(), ref_f)


def reference_csr(x):
    """CSR of x by row (columns increasing) and by column (rows increasing) by NumPy, with the nonzero rule of the
    native build (values that do not compare equal to 0)."""
    nz = x != 0
    r, c = np.nonzero(nz)                                   # row-major order
    ptr = np.concatenate([[0], np.cumsum(nz.sum(1))])
    order = np.argsort(c, kind='stable')
    cptr = np.concatenate([[0], np.cumsum(nz.sum(0))])
    return ptr, c, x[r, c].astype(np.float64), cptr, r[order], x[r[order], c[order]].astype(np.float64)


@GPU
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sample_major', [False, True])
def test_host_csr_and_device_copies_equal_a_numpy_reference(dtype, sample_major):
    from tenex import gaussian_te
    x = sparse_counts(n=90, n_time=1700, density=0.05).astype(dtype)
    x[3, 5], x[4, 7], x[6, 11] = -0.0, np.nan, -2.5            # -0 is a zero, NaN and negative values are entries
    n, n_time = x.shape
    starts = np.array([0, 400, 1000])
    data = np.ascontiguousarray(x.T) if sample_major else x
    module = gaussian_te._module(True)
    nz = x != 0
    per_sample = nz.sum(0)
    for tau, history, step, lags, standardize in ((3, 1, 1, (0,), False), (2, 3, 2, (1, 3), True)):
        shape = gaussian_te.sparse_shape(tau, history, step, lags, starts, n_time, standardize, None)
        valid = shape.valid()
        for threads in (1, 7, 64):
            gaussian_te.SPARSE_HOST_THREADS, keep = threads, gaussian_te.SPARSE_HOST_THREADS
            try:
                h = gaussian_te._sparse_host(module, data, sample_major, shape)
            finally:
                gaussian_te.SPARSE_HOST_THREADS = keep
            ref = reference_csr(data)
            assert np.array_equal(h['ptr'].numpy(), ref[0]) and np.array_equal(h['idx'].numpy(), ref[1])
            assert np.array_equal(h['val'].numpy(), ref[2], equal_nan=True)
            assert np.array_equal(h['other_ptr'].numpy(), ref[3])
            # work of the rule: for each lag L and nonzero sample p with p + L valid, the nonzeros of the samples
            # p + L + alpha over the target shifts; plus 2 kv l x (variables active in each segment where v is)
            per_p = np.zeros(n_time, dtype=np.int64)
            for L in lags:
                for p in range(n_time - L):
                    if valid[p + L]:
                        per_p[p] += sum(per_sample[p + L + a] for a in shape.shifts)
            work = nz.astype(np.int64) @ per_p
            if shape.corrected:
                bounds = shape.bounds()
                active = np.stack([nz[:, a:b].any(1) for a, b in zip(bounds[:-1], bounds[1:])], 1)   # n x segments
                work = work + 2 * shape.kv * len(lags) * (active.astype(np.int64) @ active.sum(0))
            assert np.array_equal(h['work'], work)
        d = gaussian_te._sparse_device(h, 0)
        by_var, by_col = reference_csr(x), reference_csr(np.ascontiguousarray(x.T))
        for key, want in (('gptr', by_var[0]), ('gidx', by_var[1]), ('gval', by_var[2]),
                          ('tptr', by_col[0]), ('tidx', by_col[1]), ('tval', by_col[2])):
            assert np.array_equal(d[key].cpu().numpy(), want, equal_nan=True), key


@GPU
def test_segment_scaling_and_variable_sums_equal_a_numpy_reference():
    """Several standardized segments: values x / sd of their segment, and the sums of z over the valid samples (sums,
    products of shifts, products with the conditions) against NumPy on the dense standardized data."""
    from tenex import gaussian_te
    x = sparse_counts(n=60, n_time=2400, density=0.08)
    x[9, 600:1500] = 2.0                                       # constant nonzero over one segment
    x[10, 1500:2400] = 0.0                                     # zero over one segment
    n, n_time = x.shape
    starts = np.array([0, 600, 1500])
    rng = np.random.default_rng(3)
    cond = rng.normal(size=(1, n_time))
    shape = gaussian_te.sparse_shape(2, 3, 2, (0, 3), starts, n_time, True, cond)
    module = gaussian_te._module(True)
    h = gaussian_te._sparse_host(module, x, False, shape)
    st = gaussian_te._sparse_setup(module, h, 0, shape)
    z = standardize(x, starts, n_time)
    xd = x.astype(np.float64)
    bounds = shape.bounds()
    sd = np.zeros_like(xd)
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = xd[:, a:b]
        s = seg.std(1, keepdims=True)
        sd[:, a:b] = np.where(s > 0, s, 0.0)
    u = np.where(sd > 0, xd / np.where(sd > 0, sd, 1.0), 0.0)
    assert np.allclose(st['csr']['gval'].cpu().numpy(), u[x != 0], rtol=1e-14, atol=0)
    t = np.flatnonzero(shape.valid())
    cb = shape.condition_values()
    q = shape.quantities()
    got = np.concatenate([st['tq'].cpu().numpy(), st['sq'].cpu().numpy(), st['lg'].cpu().numpy()], 1)
    # the sparse sums run over u = z + m_s and subtract the segment terms: their rounding is bounded by
    # n_samples x eps x the sum of the magnitudes of the u terms (m_s at most M)
    big = np.abs(z) + np.max(np.abs(u - z))
    for k, (kind, s1, s2, b) in enumerate(q):
        if kind == 0:
            want, scale = z[:, t + s1].sum(1), big[:, t + s1].sum(1)
        elif kind == 1:
            want, scale = (z[:, t + s1] * z[:, t + s2]).sum(1), (big[:, t + s1] * big[:, t + s2]).sum(1)
        else:
            want, scale = (z[:, t + s1] * cb[b, t]).sum(1), (big[:, t + s1] * np.abs(cb[b, t])).sum(1)
        assert np.all(np.abs(got[:, k] - want) <= len(t) * 2.3e-16 * scale + 1e-300), (kind, s1, s2, b)
        assert np.max(np.abs(got[:, k] - want)) < 1e-6


@GPU
@pytest.mark.parametrize('kw', [dict(history=3), dict(history=2, history_step=3, tau=2), dict(conditions='one'),
                                dict(conditions='two', history=2), dict(source_lags=(1, 3)),
                                dict(source_lags=(0, 2), history=2, conditions='one'), dict(segments='std'),
                                dict(segments='std', history=3, conditions='two'),
                                dict(segments='std', source_lags=(0, 1, 4), history=2),
                                dict(segments='raw', history=2, conditions='one')],
                         ids=lambda kw: '-'.join(f'{k}{v}' for k, v in kw.items()))
def test_sparse_path_covers_every_shape(monkeypatch, kw):
    x = sparse_counts(n=300, n_time=5000)
    x[9, 700:1900] = 2.0                                     # constant nonzero over a segment
    x[10, 1900:3100] = 0.0                                   # zero over a segment
    n, n_time = x.shape
    rng = np.random.default_rng(1)
    log_total_counts = np.log1p(x.sum(0))[None, :]
    kw = dict(kw)
    if 'conditions' in kw:
        kw['conditions'] = log_total_counts if kw['conditions'] == 'one' else \
            np.vstack([log_total_counts, rng.normal(size=(1, n_time))])
    if 'segments' in kw:
        kw['segment_standardize'] = kw['segments'] == 'std'
        kw['segments'] = np.array([0, 700, 1900, 3100, 4000])
    src = np.arange(n)
    dense = gpu_te(x, src, [0], **kw, sparse=False)
    sparse = gpu_te(x, src, [0], **kw)
    assert '/sparse-' in sparse['kernel'] and sparse['path_choice']['sparse']['n_sparse'] >= 50
    assert np.nanmax(np.abs(sparse['partial_correlation'] - dense['partial_correlation'])) < 1e-12
    assert np.nanmax(np.abs(sparse['te_bits'] - dense['te_bits'])) < 1e-12
    for v in (5, 6, 7):                                      # no variation: no information on either path
        assert np.all(sparse['p_value'][v] == 1.0) and np.all(sparse['p_value'][:, v] == 1.0)
        assert np.all(dense['p_value'][v] == 1.0) and np.all(dense['p_value'][:, v] == 1.0)
    assert same_bits(sparse, gpu_te(np.ascontiguousarray(x.T), src, [0], sample_major=True, **kw))


@GPU
def test_sparse_launches_take_the_sources_in_work_order(monkeypatch):
    """The sparse products take the sources in decreasing order of their work (stable), in launches of the source
    rows whose outputs fit the L2 cache (a small L2 cache, emulated: 3 rows) or, with the outputs in shared memory, of
    the rows of a group; the bits stay those of the given order."""
    from tenex import gaussian_te
    x = sparse_counts(n=300, n_time=4000, mixed=False)
    src = np.arange(x.shape[0])
    module = gaussian_te._module(True)
    launches, works = [], []
    sparse_cross, sparse_host = module.sparse_cross, gaussian_te._sparse_host
    sparse_shared = module.sparse_cross_shared
    properties = torch.cuda.get_device_properties

    def spy_cross(*args):
        launches.append(args[7].cpu().numpy().copy())         # the source variable of each row of the launch
        return sparse_cross(*args)

    def spy_shared(*args):
        launches.append(args[7].cpu().numpy().copy())
        return sparse_shared(*args)

    def spy_host(*args, **kwargs):
        h = sparse_host(*args, **kwargs)
        works.append(np.asarray(h['work']).copy())
        return h

    class SmallL2:                                            # outputs of 3 source rows fill the L2 cache (kv = 2)
        def __init__(self, p):
            self.p = p

        def __getattr__(self, name):
            return 3 * 2 * 8 * x.shape[0] if name == 'L2_cache_size' else getattr(self.p, name)

    monkeypatch.setattr(module, 'sparse_cross', spy_cross)
    monkeypatch.setattr(module, 'sparse_cross_shared', spy_shared)
    monkeypatch.setattr(gaussian_te, '_sparse_host', spy_host)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED', False)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda *a, **k: SmallL2(properties(*a, **k)))
    monkeypatch.setattr(gaussian_te, 'SPARSE_GROUP', 64)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_GROUP', 64)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SUB', None)
    ref = gpu_te(x, src, [0])
    assert f'/sparse-{len(src)}of{len(src)}' in ref['kernel'] and len(works) == 1
    assert max(len(s) for s in launches) == 3
    assert np.array_equal(np.concatenate(launches), np.argsort(-works[0][src], kind='stable'))
    assert not np.array_equal(np.concatenate(launches), src)
    launches.clear()
    monkeypatch.setattr(gaussian_te, 'SPARSE_ORDER_BY_WORK', False)
    assert same_bits(ref, gpu_te(x, src, [0]))
    assert np.array_equal(np.concatenate(launches), src)
    launches.clear()
    monkeypatch.setattr(gaussian_te, 'SPARSE_ORDER_BY_WORK', True)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED', None)
    assert same_bits(ref, gpu_te(x, src, [0]))
    assert [len(s) for s in launches] == [64, 64, 64, 64, 44]
    assert np.array_equal(np.concatenate(launches), np.argsort(-works[0][src], kind='stable'))


@pytest.mark.two_gpu
@GPU
def test_general_sparse_bits_do_not_depend_on_grouping_bound_or_gpus(monkeypatch):
    from tenex import gaussian_te
    x = sparse_counts(n=200, n_time=4000, mixed=False)
    rng = np.random.default_rng(2)
    kw = dict(history=2, conditions=np.vstack([np.log1p(x.sum(0)), rng.normal(size=x.shape[1])]),
              segments=np.array([0, 1000, 2500]), source_lags=(0, 2))
    src = np.arange(x.shape[0])
    monkeypatch.setitem(gaussian_te.SPARSE_RHO, 'float64', 0.05)   # every source sparse despite the segment work
    ref = gpu_te(x, src, [0], **kw)
    assert f'/sparse-{len(src)}of{len(src)}' in ref['kernel']
    for group, sub in ((7, 3), (64, 1), (512, 512)):
        monkeypatch.setattr(gaussian_te, 'SPARSE_GROUP', group)
        monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_GROUP', group)
        monkeypatch.setattr(gaussian_te, 'SPARSE_SUB', sub)
        assert same_bits(ref, gpu_te(x, src, [0], **kw))
    monkeypatch.setattr(gaussian_te, 'SPARSE_GROUP', 256)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SHARED_GROUP', 4096)
    monkeypatch.setattr(gaussian_te, 'SPARSE_SUB', None)
    monkeypatch.setattr(gaussian_te, 'SPARSE_ORDER_BY_WORK', False)       # the given source order
    assert same_bits(ref, gpu_te(x, src, [0], **kw))
    monkeypatch.setattr(gaussian_te, 'SPARSE_ORDER_BY_WORK', True)
    assert same_bits(ref, gpu_te(x, src, [0], max_gpu_memory='600M', **kw))
    if torch.cuda.device_count() > 1:
        assert same_bits(ref, gpu_te(x, src, list(range(torch.cuda.device_count())), **kw))


@GPU
def test_result_writer_places_every_block():
    from tenex import gaussian_te
    rng = np.random.default_rng(4)
    n_rows, cols = 37, 1000
    blocks = [torch.from_numpy(rng.standard_normal((n_rows, 300))).to('cuda:0') for _ in range(3)]
    rows = rng.permutation(80)[:n_rows]
    for piece_bytes, threads, inline in ((1 << 20, 1, 0), (5000, 4, 0), (100, 8, 0), (1 << 20, None, None)):
        # several rows, one row, part of a row, and blocks small enough to be written by the calling thread
        out = (np.zeros((80, cols), dtype=np.float32), np.zeros((80, cols)), None)
        w = gaussian_te.ResultWriter(out, n_threads=threads, piece_bytes=piece_bytes, n_pieces=3, inline_bytes=inline)
        w.write(rows, 200, 500, blocks)
        w.write(slice(0, n_rows), 600, 900, blocks)
        w.close()
        want_te, want_pc = np.zeros((80, cols), dtype=np.float32), np.zeros((80, cols))
        for want, blk in ((want_te, blocks[0]), (want_pc, blocks[1])):
            want[rows, 200:500] = blk.cpu().numpy()
            want[0:n_rows, 600:900] = blk.cpu().numpy()
        assert np.array_equal(out[0], want_te) and np.array_equal(out[1], want_pc)
    bad = (np.zeros((10, 10)), None, None)
    w = gaussian_te.ResultWriter(bad, n_threads=2, inline_bytes=0)
    w.write(slice(0, 5), 0, 20, (torch.zeros((5, 20), dtype=torch.float64, device='cuda:0'), None, None))
    with pytest.raises(ValueError):
        w.close()


@GPU
def test_dense_data_stays_on_the_dense_path():
    x, log_total_counts, _, seg = series()
    r = gpu_te(x, np.arange(0, 150, 7), [0])
    assert '/sparse-' not in r['kernel'] and 'sampled density' in r['path_choice']['sparse']['reason']


@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('kw', [dict(), dict(history=3, conditions='two'), dict(source_lags=(0, 2), history=2),
                                dict(segments='std', history=2, conditions='one'), dict(segments='raw')],
                         ids=lambda kw: '-'.join(f'{k}{v}' for k, v in kw.items()) or 'default')
def test_streamed_csr_gives_the_bits_of_the_resident_csr(monkeypatch, kw):
    """CSR copies above SPARSE_RESIDENT_SHARE of the memory bound go to the devices piece by piece (blocks of
    targets, groups of sources): more time, the same bits."""
    from tenex import gaussian_te
    x = sparse_counts(n=300, n_time=5000)
    x[9, 700:1900] = 2.0
    n, n_time = x.shape
    rng = np.random.default_rng(1)
    log_total_counts = np.log1p(x.sum(0))[None, :]
    kw = dict(kw)
    if 'conditions' in kw:
        kw['conditions'] = log_total_counts if kw['conditions'] == 'one' else \
            np.vstack([log_total_counts, rng.normal(size=(1, n_time))])
    if 'segments' in kw:
        kw['segment_standardize'] = kw['segments'] == 'std'
        kw['segments'] = np.array([0, 700, 1900, 3100, 4000])
    monkeypatch.setitem(gaussian_te.SPARSE_RHO, 'float64', 0.01)
    src = np.arange(n)
    ref = gpu_te(x, src, [0], **kw)
    assert not ref['path_choice']['sparse']['streamed'] and '/sparse-' in ref['kernel']
    monkeypatch.setattr(gaussian_te, 'SPARSE_RESIDENT_SHARE', 0.0)
    devices = list(range(torch.cuda.device_count()))
    for share, sample_major, devs in ((1e-7, False, [0]), (1e-6, True, [0]), (1e-7, False, devices)):
        monkeypatch.setattr(gaussian_te, 'SPARSE_STREAM_SHARE', share)
        data = np.ascontiguousarray(x.T) if sample_major else x
        r = gpu_te(data, src, devs, sample_major=sample_major, **kw)
        info = r['path_choice']['sparse']
        assert info['streamed'] and info['target_blocks'] > 1 and info['n_sparse'] == \
            ref['path_choice']['sparse']['n_sparse']
        assert same_bits(ref, r)


@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('data', ['series', 'sparse'])
def test_engine_keeps_gaussian_outputs_on_the_device(hooks, data):
    """On a GPU the engine leaves the TE, partial correlation and p-value on the first device (host copies on first
    access), with the bits of host outputs, on one or several GPUs, for all sources or a subset."""
    if data == 'series':
        x, log_total_counts, _, seg = series()
        kw = dict(tau=2, history=2, conditions=log_total_counts[0], segments=seg)
    else:
        x = sparse_counts(n=300, n_time=4000)
        kw = dict()
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    devices = list(range(torch.cuda.device_count()))
    for sources in (None, names[[3, 40, 7, 99, 140]]):
        engine = _TransferEntropyEngine(data=x, variable_names=names, sources=sources)
        hooks(gaussian_results='host')
        host = engine.compute(accelerator='cuda', devices=[0], density='gaussian', **kw)
        assert host.matrix_device is None
        hooks(gaussian_results='auto')
        for devs in ([0], devices):
            res = engine.compute(accelerator='cuda', devices=devs, density='gaussian', **kw)
            assert res.matrix_device is not None and res.matrix_device.device == torch.device('cuda', devs[0])
            assert res.matrix_device.dtype == torch.float32
            for name in ('matrix', 'partial_correlation', 'p_values'):
                a, b = getattr(res, name), getattr(host, name)
                assert isinstance(a, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), (name, devs)
            res.release_device()
            assert res.matrix_device is None and np.array_equal(res.matrix, host.matrix)
    hooks(gaussian_results='sometimes')
    with pytest.raises(ValueError, match='gaussian_results'):
        engine.compute(accelerator='cuda', devices=[0], density='gaussian', **kw)


@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('kw', [dict(), dict(history=3, conditions='one'), dict(source_lags=(0, 2)),
                                dict(sparse=True)], ids=['h1', 'h3c1', 'lags', 'sparse'])
def test_output_subsets_and_float32_te_keep_the_bits(kw):
    """The TE alone in float32 (4 bytes a pair) or any subset of the outputs gives the bits of the full float64 call
    (the TE rounded once to float32), on one and several GPUs."""
    kw = dict(kw)
    if kw.pop('sparse', False):
        x = sparse_counts(n=200, n_time=4000)
    else:
        x, log_total_counts, _, seg = series()
        kw['segments'] = seg
        if kw.get('conditions') == 'one':
            kw['conditions'] = log_total_counts
    src = np.arange(0, x.shape[0], 3)
    devices = list(range(torch.cuda.device_count()))
    ref = gpu_te(x, src, [0], **kw)
    for devs in ([0], devices):
        te32 = gpu_te(x, src, devs, outputs=('te',), te_dtype='float32', **kw)
        assert te32['te_bits'].dtype == np.float32 and te32['partial_correlation'] is None and te32['p_value'] is None
        assert np.array_equal(te32['te_bits'], ref['te_bits'].astype(np.float32))
        some = gpu_te(x, src, devs, outputs=('te', 'p_values'), **kw)
        assert some['partial_correlation'] is None
        assert np.array_equal(some['te_bits'], ref['te_bits']) and np.array_equal(some['p_value'], ref['p_value'])


@GPU
def test_te_only_float32_needs_less_device_memory():
    """Device bytes of the outputs of a block: 4 a pair for the TE alone in float32 against 24 for three float64
    outputs, with no source x target buffer besides the raw moments (the allocator peak is that of the larger of
    the chunk phase and the finish phase, so it drops by less than the 20 bytes of the outputs)."""
    x = np.random.default_rng(6).standard_normal((800, 300)).astype(np.float32)   # many pairs, few samples
    src = np.arange(x.shape[0])
    peaks = {}
    for name, extra in (('all', dict()), ('te32', dict(outputs=('te',), te_dtype='float32'))):
        gpu_te(x, src, [0], gemm_path='dgemm', **extra)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        gpu_te(x, src, [0], gemm_path='dgemm', **extra)
        peaks[name] = torch.cuda.max_memory_allocated(0)
    pairs = len(src) * x.shape[0]
    assert peaks['all'] - peaks['te32'] >= 4 * pairs


@pytest.mark.slow
@pytest.mark.two_gpu
@GPU
def test_calibration_is_stored_and_meets_the_copy_problem(monkeypatch, hooks, tmp_path):
    """A calibration is stored under its cache key (in memory and on disk), so later calls of any process take it
    without measuring; one measured while other processes used the GPUs (or on contended path rates) is kept for this
    process only and not stored; and with the fitted copy factor of each layout, split and GPU count the model meets
    the measured total of the copy problem (except where the factor sits at a bound of its fit)."""
    from tenex import gaussian_te, gaussian_te_paths as gp
    hooks(cache_dir=str(tmp_path))
    for name, empty in (('_calibrations', {}), ('_path_rates', {}), ('_discarded', {}), ('_warned', set())):
        monkeypatch.setattr(gp, name, empty)
    devices = list(range(min(torch.cuda.device_count(), 2)))
    module = gaussian_te._module(True)
    cal = gp.calibrate(module, devices, force=True)
    assert cal['kappa_version'] == gp.KAPPA_VERSION and isinstance(cal['shared_devices'], list)
    assert 'kappa_fixed' not in cal
    key = gp._cache_key(gp.device_profile(module, devices[0])['info'], 'calibration')
    stored = tmp_path / 'gaussian_te' / f'{key}.json'
    if cal.get('contended'):
        assert gp._discarded[key]['value'] is cal and not stored.exists() and key not in gp._calibrations
    else:
        assert gp._calibrations.get(key) is cal and stored.is_file() and not cal['shared_devices']
        monkeypatch.setattr(gp, '_calibrations', {})
        run_devices = gaussian_te.run_devices
        monkeypatch.setattr(gaussian_te, 'run_devices', lambda *a, **k: pytest.fail('measured again'))
        assert gp.calibrate(module, devices)['measured'] == cal['measured']
        monkeypatch.setattr(gaussian_te, 'run_devices', run_devices)
    # another process on the GPUs (injected): kept for this process only, not stored, warned once
    stored.unlink(missing_ok=True)
    monkeypatch.setattr(gp, '_calibrations', {})
    monkeypatch.setattr(gp, '_warned', set())                 # the first calibration may have warned already
    monkeypatch.setattr(gp, 'other_processes', lambda devs: {d: 1 for d in devs})
    with pytest.warns(RuntimeWarning, match='under contention'):
        shared = gp.calibrate(module, devices, force=True)
    assert shared['contended'] and shared['shared_devices'] == devices and not stored.exists()
    assert gp.calibrate(module, devices) is shared                     # this process, until the waiting time ends
    others = gp.other_processes(devices)
    assert others is None or (set(others) == set(devices) and all(isinstance(v, int) for v in others.values()))
    seg = np.arange(0, gp.COPY_SAMPLES, 200)
    plan = gaussian_te.sample_plan(seg, gp.COPY_SAMPLES, 3, 20)
    shape = dict(gp.problem_shape((500, gp.COPY_SAMPLES), np.arange(8), 3, 20, 0, plan), block=(8, 500),
                 tile=gaussian_te.TILE)
    for config, total in cal['calibration_totals'].items():
        if config.count('/') != 2 or not 0.051 < cal['kappa'][config] < 15.9:
            continue
        layout, split, g = config.split('/')
        pred = gp.predict(cal, dict(shape, sample_major=layout == 'sm'), cal['calibration_path'], int(g), split)
        assert abs(pred - total) <= 0.02 * total + 1e-4, (config, pred, total)


@GPU
def test_dense_call_in_sparse_scope_standardizes_conditions_once(monkeypatch):
    """A call in the scope of the sparse path whose sources all stay dense (the sparse rule reads only the data)
    standardizes its conditions once, on the dense path, and gives the bits of a call outside that scope."""
    from tenex import gaussian_te
    x, log_total_counts, _, seg = series()
    kw = dict(history=3, conditions=log_total_counts, segments=seg)
    src = np.arange(0, x.shape[0], 4)
    calls = []
    standardize = gaussian_te._standardize_rows
    monkeypatch.setattr(gaussian_te, '_standardize_rows', lambda *a: calls.append(1) or standardize(*a))
    r = gpu_te(x, src, [0], **kw)
    assert len(calls) == 1 and 'sparse' not in r['kernel']
    ref = gpu_te(x, src, [0], **kw, sparse=False)
    for key in ('te_bits', 'partial_correlation', 'p_value'):
        assert np.array_equal(r[key], ref[key])


@GPU
@pytest.mark.parametrize('path', ['crt', 'ozaki'])
def test_product_tiles_keep_the_bits(monkeypatch, path):
    """The int8 paths make the integer products of the sources of a block in tiles of PRODUCT_TILE_SOURCES sources
    (every source at once in a smaller block), else in the largest tile of whole groups of 16 sources that fits the
    memory bound, with the same bits as one tile; the device memory of the tiled products grows with the targets of a
    block, not with its pairs."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths
    if path not in allowed_paths():
        pytest.skip(f'{path} does not pass its probe on this GPU')
    monkeypatch.setattr(gaussian_te_paths, 'TILE_MEASURE_MIN_S', float('inf'))   # no measured tile: the default
    monkeypatch.setattr(gaussian_te_paths, 'tile_seconds', lambda *a, **k: (None, 'not measured (test)'))
    tile = gaussian_te.PRODUCT_TILE_SOURCES
    rng = np.random.default_rng(11)
    x = rng.standard_normal((tile + 300, 600)).astype(np.float32)
    src = np.arange(x.shape[0])
    knee = gpu_te(x, src, [0], gemm_path=path)
    assert knee['product_tile'] == tile                      # tiles of the speed knee, though one tile fits
    monkeypatch.setattr(gaussian_te, 'PRODUCT_TILE_SOURCES', 1 << 20)
    whole = gpu_te(x, src, [0], gemm_path=path)
    monkeypatch.setattr(gaussian_te, 'PRODUCT_TILE_SOURCES', tile)
    assert whole['product_tile'] == 0                        # a block below the knee: every source in one tile
    assert same_bits(whole, knee)
    call_bytes = gaussian_te.call_bytes
    limit = tile // 2 + 16                                   # the products of more sources do not fit
    # Intercept only tile_fits checks inside run_devices so the block planner stays unchanged.
    def in_tile_fits():
        return 'tile_fits' in (sys._getframe(2).f_code.co_name, sys._getframe(3).f_code.co_name)

    monkeypatch.setattr(gaussian_te, 'call_bytes',
                        lambda *a, **k: (1 << 60) if in_tile_fits() and (k.get('product_tile') is None or
                                                                         k['product_tile'] > limit)
                        else call_bytes(*a, **k))
    tiled = gpu_te(x, src, [0], gemm_path=path)
    monkeypatch.setattr(gaussian_te, 'call_bytes', call_bytes)
    assert tiled['product_tile'] == limit
    for key in ('te_bits', 'partial_correlation', 'p_value'):
        assert np.array_equal(whole[key], tiled[key])
    # device bytes of each added pair (3 more tiles of sources): the raw moments, the outputs and the residues of the
    # sources, but no integer products (those alone took 128 bytes a pair on the CRT path, 216 on the Ozaki path)
    n = x.shape[0]
    plan = gaussian_te.sample_plan(np.array([0]), x.shape[1], 1, 1)
    module = gaussian_te._module(True)
    one = gaussian_te.call_bytes(module, tile, n, plan, path, 1, 0, 4, 1)
    four = gaussian_te.call_bytes(module, 4 * tile, n, plan, path, 1, 0, 4, 1)
    assert (four - one) / (3 * tile * n) < 100


# ---------------------------------------------------------------- CPU elementary functions
FIXED_MATH_REFERENCES = {   # x: correctly rounded value (mpmath, 200 bits)
    'log1p': [
        ('-0x0.0p+0', '0x0.0p+0'),
        ('-0x1.0000000000000p-1000', '-0x1.0000000000000p-1000'),
        ('-0x1.8000000000000p-54', '-0x1.8000000000000p-54'),
        ('-0x1.999999999999ap-4', '-0x1.af8e8210a415ep-4'),
        ('-0x1.2bec333018866p-2', '-0x1.62e42fefa39eep-2'),
        ('-0x1.3333333333333p-2', '-0x1.6d3c324e13f4ep-2'),
        ('-0x1.0000000000000p-1', '-0x1.62e42fefa39efp-1'),
        ('-0x1.8000000000000p-1', '-0x1.62e42fefa39efp+0'),
        ('-0x1.ffffef39085f5p-1', '-0x1.d046ec9805827p+3'),
        ('0x1.b7cdfd9d7bdbbp-34', '0x1.b7cdfd9d1d693p-34'),
        ('0x1.0000000000000p-1', '0x1.9f323ecbf984cp-2'),
        ('0x1.8000000000000p+1', '0x1.62e42fefa39efp+0'),
        ('0x1.2a05f20000000p+33', '0x1.7069e2aa3184ep+4'),
    ],
    'exp': [
        ('0x0.0p+0', '0x1.0000000000000p+0'),
        ('-0x1.79ca10c924223p-67', '0x1.0000000000000p+0'),
        ('-0x1.0000000000000p-1', '0x1.368b2fc6f960ap-1'),
        ('-0x1.0000000000000p+0', '0x1.78b56362cef38p-2'),
        ('-0x1.5000000000000p+3', '0x1.cdfc263f6a0bap-16'),
        ('-0x1.5e00000000000p+9', '0x1.14f2b0fb9307fp-1010'),
        ('-0x1.62a0000000000p+9', '0x0.6d06ec76d3d0ep-1022'),
        ('-0x1.7200000000000p+9', '0x0.0000000000055p-1022'),
        ('0x1.0000000000000p+0', '0x1.5bf0a8b145769p+1'),
        ('0x1.5e00000000000p+9', '0x1.d945df4f8ec8ep+1009'),
    ],
    'expm1': [
        ('-0x0.0p+0', '0x0.0p+0'),
        ('0x1.0000000000000p-60', '0x1.0000000000000p-60'),
        ('-0x1.0000000000000p-60', '-0x1.0000000000000p-60'),
        ('0x1.b7cdfd9d7bdbbp-34', '0x1.b7cdfd9dda4e3p-34'),
        ('-0x1.01b2b29a4692bp-25', '-0x1.01b2b2596c80ep-25'),
        ('0x1.0624dd2f1a9fcp-10', '0x1.06466dfb8cf3ap-10'),
        ('-0x1.0624dd2f1a9fcp-8', '-0x1.059ed3367cb0ep-8'),
        ('0x1.62e42fefa39eep-2', '0x1.a827999fcef31p-2'),
        ('0x1.62e42fefa39efp-2', '0x1.a827999fcef32p-2'),
        ('0x1.62e42fefa39f0p-2', '0x1.a827999fcef33p-2'),
        ('-0x1.62e42fefa39eep-2', '-0x1.2bec333018866p-2'),
        ('-0x1.62e42fefa39efp-2', '-0x1.2bec333018867p-2'),
        ('-0x1.62e42fefa39f0p-2', '-0x1.2bec333018867p-2'),
        ('0x1.0000000000000p-1', '0x1.4c2531c3c0d38p-1'),
        ('-0x1.0000000000000p-1', '-0x1.92e9a0720d3ecp-2'),
        ('-0x1.62e42fefa39efp-1', '-0x1.0000000000000p-1'),
        ('-0x1.62e42fefa39f0p-1', '-0x1.0000000000000p-1'),
        ('0x1.0000000000000p+0', '0x1.b7e151628aed3p+0'),
        ('-0x1.0000000000000p+0', '-0x1.43a54e4e98864p-1'),
        ('0x1.4000000000000p+1', '0x1.65d6fd931e0bbp+3'),
        ('-0x1.4000000000000p+1', '-0x1.d5f8f47ed617bp-1'),
        ('-0x1.4000000000000p+3', '-0x1.fffa0ca192a6ep-1'),
        ('-0x1.2c00000000000p+5', '-0x1.0000000000000p+0'),
        ('0x1.2f33333333333p+5', '0x1.999eb2c75f6f5p+54'),
        ('0x1.3000000000000p+5', '0x1.c4b334617cc67p+54'),
        ('0x1.3000000000001p+5', '0x1.c4b334617cc9fp+54'),
        ('0x1.9000000000000p+6', '0x1.3494a9b171bf5p+144'),
        ('-0x1.5e00000000000p+9', '-0x1.0000000000000p+0'),
        ('0x1.62d999999999ap+9', '0x1.d75ae7a50ee14p+1023'),
        ('-0x1.56e1fc2f8f359p-997', '-0x1.56e1fc2f8f359p-997'),
        # (53 ln 2, 38] and above, where 2^m high >= 2^53
        ('0x1.2a88e65f63b66p+5', '0x1.c93f176a37d41p+53'),
        ('0x1.25e4f7b2737fap+5', '0x1.ffffffffffff9p+52'),
        ('0x1.25e4f7b2737fbp+5', '0x1.000000000001cp+53'),
        ('0x1.2800000000000p+5', '0x1.4d13fbb1a0019p+53'),
        ('0x1.2c00000000000p+5', '0x1.1293919c201e5p+54'),
        ('0x1.5e00000000000p+9', '0x1.d945df4f8ec8ep+1009'),
        ('0x1.6280000000000p+9', '0x1.d422d2be5dc9bp+1022'),
        # (53 ln 2, 38], where (e - 1) + l, rounded twice, is one step from these values
        ('0x1.25f011378f330p+5', '0x1.0164277d8af3cp+53'),
        ('0x1.27801a1a12404p+5', '0x1.38e9d86136057p+53'),
        ('0x1.290cafd53ed21p+5', '0x1.7bc5af879e626p+53'),
        ('0x1.2a9ae52625b54p+5', '0x1.cd48279eed5d5p+53'),
        ('0x1.2ce27f3941281p+5', '0x1.32af938542119p+54'),
        ('0x1.2ffff2c3cc74dp+5', '0x1.c4b047720e699p+54'),
    ],
}
# The references of expm1 where its value is not the correctly rounded one, with the exact value (mpmath, 256 bits,
# 40 digits): there it lies within 0.76 ulp of the exact value (the largest measured error, gaussian_te_fixed_math.h).
# At the other references of expm1 its value is the correctly rounded one.
EXPM1_NOT_CORRECTLY_ROUNDED = {
    '0x1.62e42fefa39eep-2': '4.142135623730949538989285104231923735232e-1',
}


def ulp_distance(a, b):
    """Units in the last place between two finite float64 values of the same sign (0 between -0 and +0)."""
    if a == b:
        return 0
    ia, ib = np.array([a, b], dtype=np.float64).view(np.int64)
    return abs(int(ia) - int(ib))


def ulp_error(value, exact):
    """|value - exact| in units in the last place of the finite nonzero float64 ``value`` (``exact`` a decimal
    string), in exact rational arithmetic."""
    from decimal import Decimal
    from fractions import Fraction
    return abs(Fraction(float(value)) - Fraction(Decimal(exact))) / Fraction(float(np.spacing(abs(float(value)))))


def test_cpu_fixed_math_is_within_one_ulp_of_the_exact_values():
    """The host-independent log1p (the pair values and the analytic p-values) and exp (the analytic p-values) stay
    within 1 ulp of the correctly rounded values (largest measured errors 0.78 and 0.73 ulp, gaussian_te_fixed_math.h).
    expm1 (the R^2 of the Gaussian surrogate test, also at the bounds of its series and of its forms, and where 2^m
    high reaches 2^53) gives the correctly rounded value at its references, and at the one where it does not
    (EXPM1_NOT_CORRECTLY_ROUNDED) lies within 0.76 ulp of the exact value. All keep the sign of zero (log1p, expm1)
    and give the limits at the ends of their ranges. The binding has no other name (erfc is not part of the
    package)."""
    from tenex import gaussian_te
    module = gaussian_te._module(False)
    for name, pairs in FIXED_MATH_REFERENCES.items():
        x = torch.tensor([float.fromhex(a) for a, _ in pairs], dtype=torch.float64)
        got = module.fixed_math(name, x).numpy()
        for (a, want), g in zip(pairs, got):
            if name != 'expm1':
                assert ulp_distance(g, float.fromhex(want)) <= 1, (name, a, g.hex(), want)
            elif a in EXPM1_NOT_CORRECTLY_ROUNDED:
                assert ulp_error(g, EXPM1_NOT_CORRECTLY_ROUNDED[a]) <= 0.76, (name, a, g.hex())
            else:
                assert g == float.fromhex(want), (name, a, g.hex(), want)
    assert set(EXPM1_NOT_CORRECTLY_ROUNDED) <= {a for a, _ in FIXED_MATH_REFERENCES['expm1']}
    f = lambda name, v: module.fixed_math(name, torch.tensor(v, dtype=torch.float64)).numpy()
    assert np.signbit(f('log1p', [-0.0])[0]) and not np.signbit(f('log1p', [0.0])[0])
    assert np.array_equal(f('log1p', [-1.0, np.inf]), [-np.inf, np.inf]) and np.isnan(f('log1p', [-2.0, np.nan])).all()
    assert np.array_equal(f('exp', [-np.inf, -746.0, 710.0, np.inf]), [0.0, 0.0, np.inf, np.inf])
    assert np.isnan(f('exp', [np.nan])[0])
    assert np.signbit(f('expm1', [-0.0])[0]) and not np.signbit(f('expm1', [0.0])[0])
    assert np.array_equal(f('expm1', [-np.inf, -746.0, 710.0, np.inf]), [-1.0, -1.0, np.inf, np.inf])
    assert np.isnan(f('expm1', [np.nan])[0])
    for name in ('log', 'erfc'):
        with pytest.raises(RuntimeError, match='name must be'):
            f(name, [1.0])


def test_cpu_pair_values_use_the_fixed_functions_or_the_c_library(hooks):
    """The CPU TE follows from the partial correlation r by the fixed log1p (default), or by that of the C library
    with the hook cpu_math="libm": TE = -0.5 log1p(-r^2) / ln 2, the same float64 operations. The analytic p-values take
    the fixed functions in both modes (the bits of the CUDA code)."""
    import math
    from tenex import gaussian_te
    module = gaussian_te._module(False)
    x, log_total_counts, _, seg = series()
    src = np.arange(0, 150, 7)
    kw = dict(tau=4, history=2, conditions=log_total_counts, segments=seg)
    results = {}
    for mode in ('fixed', 'libm'):
        hooks(cpu_math=mode)
        results[mode] = gpu_te(x, src, [], **kw)
    hooks(cpu_math='2')
    with pytest.raises(ValueError, match='cpu_math'):
        gpu_te(x, src, [], **kw)
    fixed, library = results['fixed'], results['libm']
    assert np.array_equal(fixed['partial_correlation'], library['partial_correlation'])
    n = fixed['n_samples']
    r = fixed['partial_correlation']
    use = np.isfinite(r) & (np.abs(r) < 1.0) & (fixed['te_bits'] != 0.0)
    assert use.sum() > 1000
    rr = r[use]
    log_fixed = module.fixed_math('log1p', torch.from_numpy(-(rr * rr))).numpy()
    assert np.array_equal(fixed['te_bits'][use], -0.5 * log_fixed / 0.69314718055994530942)
    assert np.array_equal(fixed['p_value'], library['p_value']) and n > 0
    log_library = np.array([math.log1p(-(v * v)) for v in rr])
    assert np.array_equal(library['te_bits'][use], -0.5 * log_library / 0.69314718055994530942)
    # both within about one unit in the last place of the exact TE
    te_f, te_l = fixed['te_bits'][use], library['te_bits'][use]
    assert max(ulp_distance(a, b) for a, b in zip(te_f, te_l)) <= 4


# ---------------------------------------------------------------- contended rate measurements
@pytest.mark.slow
@GPU
@pytest.mark.parametrize('injected', ['other_process', 'scattered_runs', 'rate_ratio'])
def test_contended_path_rates_are_not_cached(monkeypatch, hooks, tmp_path, injected):
    """Path rates measured under contention (injected: another process on the GPU, timed runs that scatter, or rate
    ratios of a path family outside their bounds) are not cached: kept for this process only, warned once, measured
    again once the waiting time has passed. The path of gemm_path 'auto' never reads them: a call on one GPU measures
    no rate, and the same input takes the same path and gives the same bits under contended and clean rates."""
    import warnings
    from tenex import gaussian_te, gaussian_te_paths as gp
    hooks(cache_dir=str(tmp_path))
    for name, empty in (('_calibrations', {}), ('_path_rates', {}), ('_discarded', {}), ('_warned', set())):
        monkeypatch.setattr(gp, name, empty)
    module = gaussian_te._module(True)
    prof = gp.device_profile(module, 0)
    if len([p for p in gp.LEVEL_PATHS['float32'] if p in prof['allowed']]) < 2:
        pytest.skip('a single path at the float32 level')
    x, log_total_counts, _, seg = series(n=150, cells=40, steps=60)
    src = np.arange(0, 150, 2)
    kw = dict(tau=3, history=2, conditions=log_total_counts, segments=seg, gemm_precision='float32')
    key = gp._cache_key(prof['info'], 'path_rates')
    stored = tmp_path / 'gaussian_te' / f'{key}.json'
    before = gpu_te(x, src, [0], **kw)                              # no rate measured, none cached
    assert key not in gp._path_rates and not stored.exists() and before['path_choice']['path'] == gp.table_path(
        prof, 'float32')
    run_devices, bounds = gaussian_te.run_devices, gp.RATE_RATIO_BOUNDS
    monkeypatch.setattr(gp, 'other_processes', lambda devs: {d: 0 for d in devs})
    if injected == 'other_process':
        monkeypatch.setattr(gp, 'other_processes', lambda devs: {d: 1 for d in devs})
    elif injected == 'scattered_runs':
        calls = [0]

        def scattered(*args, **kwargs):
            out = run_devices(*args, **kwargs)
            if kwargs.get('profile'):
                calls[0] += 1
                if calls[0] % (1 + gp.RATE_RUNS) == 0:       # the last timed run of each path and block, 3x slower
                    for st in out['stages'].values():
                        st['gemm_sources_targets'] *= 3.0
            return out
        monkeypatch.setattr(gaussian_te, 'run_devices', scattered)
    else:
        monkeypatch.setattr(gp, 'RATE_RATIO_BOUNDS', {pair: {w: (100 * lo, 100 * hi) for w, (lo, hi) in by.items()}
                                                       for pair, by in bounds.items()})
    with pytest.warns(RuntimeWarning, match='were discarded'):
        contended = gp.path_rates(module, 0)
    assert contended['contended'] and not stored.exists() and key not in gp._path_rates
    assert gp._discarded[key]['value']['contended']
    with warnings.catch_warnings():
        warnings.simplefilter('error')                              # warned once; no measurement before the wait
        assert gp.path_rates(module, 0)['contended']
        during = gpu_te(x, src, [0], **kw)
    assert during['path_choice']['path'] == before['path_choice']['path'] and same_bits(during, before)
    # contention over: once the waiting time has passed, a measurement is clean and cached
    monkeypatch.setattr(gp, 'other_processes', lambda devs: {d: 0 for d in devs})
    monkeypatch.setattr(gaussian_te, 'run_devices', run_devices)
    monkeypatch.setattr(gp, 'RATE_RATIO_BOUNDS', bounds)
    monkeypatch.setattr(gp, 'rate_contention', lambda *args: None)   # clean, whatever else runs on the GPU now
    gp._discarded[key]['retry_at'] = 0.0
    clean = gp.path_rates(module, 0)
    assert not clean.get('contended')
    assert stored.is_file() and key not in gp._discarded
    after = gpu_te(x, src, [0], **kw)                               # clean rates cached: still the same path and bits
    assert after['path_choice']['path'] == before['path_choice']['path'] and same_bits(after, before)
    assert after['path_choice']['rates']['status'].startswith('cached') and after['path_choice']['predicted_s']


@GPU
@pytest.mark.parametrize('precision', ['float64', 'float32', 'float16'])
def test_auto_path_is_a_rule_of_the_gpu_model_and_level(monkeypatch, precision):
    """gemm_path 'auto' takes table_path (the CRT int8 route of the level on int8 GPUs): no rate is measured on one GPU,
    and contended or clean rates and calibrations, cached or not, change neither the path nor the bits."""
    from tenex import gaussian_te, gaussian_te_paths as gp
    module = gaussian_te._module(True)
    prof = gp.device_profile(module, 0)
    x, log_total_counts, c2, seg = series(n=120, cells=40, steps=60)
    src = np.arange(0, 120, 3)
    kw = dict(tau=2, history=2, conditions=c2, segments=seg, gemm_precision=precision)
    path_rates = gp.path_rates
    monkeypatch.setattr(gp, 'path_rates', lambda *a, **k: pytest.fail('path rates measured for a one-GPU call'))
    ref = gpu_te(x, src, [0], **kw)
    assert ref['path_choice']['path'] == gp.table_path(prof, precision)
    if prof['arch']['int8'] and gp.CRT_PATH[precision] in prof['allowed']:
        assert ref['path_choice']['path'] == gp.CRT_PATH[precision]
    for status in ('contended', 'clean'):
        fake = dict(rates={p: dict(thin=1e15 if p != ref['path_choice']['path'] else 1e9, wide=1e15)
                           for p in prof['allowed']},
                    pass_s_per_value={p: dict(thin=0.0, wide=0.0) for p in prof['allowed']}, measured='now')
        if status == 'contended':
            fake['contended'] = 'injected'
        monkeypatch.setattr(gp, 'cached_path_rates', lambda *a, **k: None if status == 'contended' else fake)
        monkeypatch.setattr(gp, 'path_rates', lambda *a, **k: fake)
        r = gpu_te(x, src, [0], **kw)
        assert r['path_choice']['path'] == ref['path_choice']['path'] and same_bits(r, ref), status
    monkeypatch.setattr(gp, 'path_rates', path_rates)


@GPU
def test_auto_path_and_bits_are_the_same_in_another_process(tmp_path):
    """A new process (empty in-memory caches, its own probes) takes the same path and gives the same bits."""
    import subprocess
    import sys
    from tenex import gaussian_te
    x, log_total_counts, _, seg = series(n=80, cells=30, steps=50)
    np.save(tmp_path / 'x.npy', x)
    np.save(tmp_path / 'c.npy', log_total_counts)
    code = ("import sys, numpy as np, hashlib; from tenex import gaussian_te as g; d = sys.argv[1]; "
            "from tenex import _hooks; _hooks.apply({'cache_dir': sys.argv[2]}); "
            "x = np.load(d + '/x.npy'); c = np.load(d + '/c.npy'); out = []\n"
            "for lv in ('float64', 'float32', 'float16'):\n"
            "    r = g.compute(x, np.arange(0, 80, 2), [0], tau=2, history=2, conditions=c, "
            "segments=np.arange(0, 1500, 50), gemm_precision=lv)\n"
            "    out.append(r['path_choice']['path'] + ':' + hashlib.sha256(b''.join("
            "np.ascontiguousarray(r[k]).tobytes() for k in ('te_bits', 'partial_correlation', 'p_value'))).hexdigest())\n"
            "print(' '.join(out))")
    other = subprocess.run([sys.executable, '-c', code, str(tmp_path), str(tmp_path / 'cache')], capture_output=True,
                           text=True, check=True, timeout=900).stdout.split()
    import hashlib
    mine = []
    for lv in ('float64', 'float32', 'float16'):
        r = gaussian_te.compute(x, np.arange(0, 80, 2), [0], tau=2, history=2, conditions=log_total_counts,
                                segments=np.arange(0, 1500, 50), gemm_precision=lv)
        mine.append(r['path_choice']['path'] + ':' + hashlib.sha256(b''.join(
            np.ascontiguousarray(r[k]).tobytes() for k in ('te_bits', 'partial_correlation', 'p_value'))).hexdigest())
    assert other == mine


@GPU
def test_float16_level_crt_route():
    """At the float16 level the int8 route takes 7 moduli (the fewest that meet the level): within 1e-4 of float64 in
    partial correlation; FP16 tensor cores run on request."""
    from tenex import gaussian_te_paths as gp
    if 'crt7' not in allowed_paths('float16'):
        pytest.skip('no int8 tensor cores')
    assert gp.CRT_MODULI_FLOAT16 == 7 and gp.PATH_MODULI['crt7'] == 7
    x, log_total_counts, _, seg = series(n=150, cells=40, steps=60)
    src = np.arange(0, 150, 2)
    kw = dict(tau=3, history=2, conditions=log_total_counts, segments=seg)
    f64 = gpu_te(x, src, [0], gemm_path='int8', **kw)
    auto = gpu_te(x, src, [0], gemm_precision='float16', **kw)
    named = gpu_te(x, src, [0], gemm_precision='float16', gemm_path='int8', **kw)
    assert auto['kernel'].startswith('Gaussian-CUDA/crt-int8-7/') and same_bits(auto, named)
    assert np.max(np.abs(auto['partial_correlation'] - f64['partial_correlation'])) <= 1e-4
    if 'fp16' in allowed_paths('float16'):
        assert gpu_te(x, src, [0], gemm_precision='float16', gemm_path='fp16', **kw)['kernel'].startswith(
            'Gaussian-CUDA/tensor-fp16/')


@pytest.mark.slow
@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('shape', ['h1', 'cond2_segments', 'lags_sample_major'])
def test_pinned_exact_configuration_gives_the_same_bits(monkeypatch, shape):
    """gemm_path='int8' (exact integer sums) with each setting of the sparse route (the rule, every source, none): the
    same bits for every target tile, product tile, memory bound and GPU count (and, by the exact sums, on every GPU
    model); the default call is the pinned call with sparse='auto'."""
    from tenex import gaussian_te
    x = sparse_counts()
    n, n_time = x.shape
    rng = np.random.default_rng(3)
    c2 = np.vstack([np.log1p(np.abs(x).sum(0)), rng.normal(size=n_time)])
    kw = {'h1': dict(), 'cond2_segments': dict(conditions=c2, segments=np.array([0, 700, 1900, 3100, 4000]), history=2),
          'lags_sample_major': dict(source_lags=(0, 2), tau=2)}[shape]
    sample_major = shape == 'lags_sample_major'
    data = np.ascontiguousarray(x.T) if sample_major else x
    src = np.arange(n)
    for sparse in ('auto', True, False):
        pin = dict(gemm_path='int8', gemm_precision='float64', sparse=sparse, sample_major=sample_major, **kw)
        ref = gpu_te(data, src, [0], **pin)
        assert ref['path_choice']['pinned']['sparse'] is sparse
        for tile in (64, 128, 256):
            assert same_bits(ref, gpu_te(data, src, [0], target_tile=tile, **pin)), (sparse, tile)
        call_bytes = gaussian_te.call_bytes
        monkeypatch.setattr(gaussian_te, 'call_bytes', lambda *a, **k: (1 << 60) if k.get('product_tile', 1) is None
                            else call_bytes(*a, **k))                      # integer products in tiles
        assert same_bits(ref, gpu_te(data, src, [0], **pin))
        monkeypatch.setattr(gaussian_te, 'call_bytes', call_bytes)
        assert same_bits(ref, gpu_te(data, src, [0], max_gpu_memory='600M', **pin))
        if torch.cuda.device_count() > 1:
            assert same_bits(ref, gpu_te(data, src, [0, 1], n_gpus=2, **pin))
        if sparse == 'auto':             # the default call is this configuration
            assert same_bits(ref, gpu_te(data, src, [0], sample_major=sample_major, **kw))
        if sparse is True:
            assert ref['path_choice']['sparse']['n_sparse'] == n


@GPU
def test_sparse_argument_selects_the_sparse_sources():
    """sparse=False sums no source over its nonzero samples, 'auto' (the default) the sources of the rule, True every
    source; other values are refused. The sparse choice does not depend on gemm_path."""
    x = sparse_counts()
    src = np.arange(x.shape[0])
    off = gpu_te(x, src, [0], sparse=False)
    on = gpu_te(x, src, [0])
    assert 'sparse' not in off['kernel'] and '/sparse-' in on['kernel']
    assert same_bits(on, gpu_te(x, src, [0], sparse='auto'))
    with pytest.raises(ValueError, match='sparse must be'):
        gpu_te(x, src, [0], sparse='sometimes')
    # the sparse choice does not depend on gemm_path: the int8 path named, the rule as with 'auto'
    named = gpu_te(x, src, [0], gemm_path='int8')
    assert named['path_choice']['sparse']['n_sparse'] == on['path_choice']['sparse']['n_sparse'] and same_bits(named, on)
    every = gpu_te(x, src, [0], sparse=True)
    assert every['path_choice']['sparse']['n_sparse'] == x.shape[0] and every['path_choice']['pinned']['sparse'] is True
    mask = on['path_choice']['sparse']['mask']                     # the sources that took the sparse route
    assert mask.dtype == bool and mask.shape == src.shape and mask.sum() == on['path_choice']['sparse']['n_sparse']
    assert every['path_choice']['sparse']['mask'].all() and not off['path_choice']['sparse']['mask'].any()


def test_rate_contention_rules():
    """The checks of a rate measurement: other processes, the spread of the timed runs, the ratios of a path family."""
    from tenex import gaussian_te_paths as gp
    runs = {'ozaki': {'thin': [1.0, 1.01, 1.02], 'wide': [2.0, 2.0, 2.01]},
            'ozaki4': {'thin': [0.33, 0.34, 0.335], 'wide': [0.45, 0.45, 0.452]}}
    rates = {'ozaki': {'thin': 1.0, 'wide': 1.0}, 'ozaki4': {'thin': 3.0, 'wide': 4.4}}
    assert gp.rate_contention(runs, rates, [{0: 0}, None]) is None
    assert 'other process' in gp.rate_contention(runs, rates, [{0: 0}, {0: 2}])
    scattered = dict(runs, ozaki={'thin': [1.0, 1.0, 1.6], 'wide': runs['ozaki']['wide']})
    assert 'scatter 1.60x' in gp.rate_contention(scattered, rates, [None])
    assert 'ozaki4/ozaki wide rate ratio 2.70' in gp.rate_contention(runs, dict(rates, ozaki4={'thin': 3.0, 'wide': 2.7}),
                                                                      [None])


# ---------------------------------------------------------------- units of the input
def count_data(seed=11, n=60, n_time=3000):
    """Counts with most values zero as float32: a coupled pair, one variable all zero and one constant."""
    rng = np.random.default_rng(seed)
    x = rng.poisson(0.05 + 0.3 * rng.random((n, 1)), size=(n, n_time)).astype(np.float32)
    x[1, 1:] += x[0, :-1]
    x[5] = 0.0
    x[6] = 3.0
    return x


def unit_factors(n, seed=12):
    """One positive factor for each variable: powers of two (every product scales without rounding), one small
    factor for all, and factors over 24 decades."""
    rng = np.random.default_rng(seed)
    return {'powers_of_two': np.ldexp(1.0, rng.integers(-40, 41, size=n)), 'small': np.full(n, 1e-7),
            'decades': 10.0 ** rng.uniform(-12, 12, size=n)}


def in_units(x, factor):
    return (x.astype(np.float64) * factor[:, None]).astype(np.float32)


def same_up_to_rounding(ref, out):
    """No pair lost or gained, the values equal up to the rounding of the scaled float32 data."""
    np.testing.assert_allclose(out['partial_correlation'], ref['partial_correlation'], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out['te_bits'], ref['te_bits'], rtol=0, atol=1e-6)
    return True


UNIT_ROUTES = [dict(), dict(segment_standardize=False), dict(sparse=True), dict(sparse=False),
               dict(sparse=True, history=2, conditions=True), dict(sparse=False, segment_standardize=False),
               dict(sparse=True, source_lags=(0, 2)), dict(segment_standardize=False, source_lags=(0, 2), history=2),
               dict(segments=True, segment_standardize=False, conditions=True)]


def unit_case(route, x, factor=None):
    """The data in the given units and the options of one route (the condition is a variable, in its units)."""
    route = dict(route)
    factor = np.ones(x.shape[0]) if factor is None else factor
    data = in_units(x, factor)
    if route.pop('conditions', False):
        route['conditions'] = data[2:3].astype(np.float64)
    if route.pop('segments', False):
        route['segments'] = np.arange(0, x.shape[1], 750)
    return data, route


@pytest.mark.parametrize('route', [r for r in UNIT_ROUTES if 'sparse' not in r])
def test_cpu_result_does_not_depend_on_the_units(route):
    """A positive factor on a variable changes no value: the bits for a power of two, rounding otherwise. Variables
    without variation give 0 in every unit."""
    x = count_data()
    src = np.arange(x.shape[0])
    data, kw = unit_case(route, x)
    ref = gpu_te(data, src, [], **kw)
    assert np.count_nonzero(ref['te_bits']) > 3000                   # 58 variables with variation
    assert not ref['te_bits'][5:7].any() and not ref['te_bits'][:, 5:7].any()
    for name, factor in unit_factors(x.shape[0]).items():
        data, kw = unit_case(route, x, factor)
        out = gpu_te(data, src, [], **kw)
        assert same_bits(ref, out) if name == 'powers_of_two' else same_up_to_rounding(ref, out), name


@GPU
@pytest.mark.parametrize('route', UNIT_ROUTES)
def test_gpu_result_does_not_depend_on_the_units(route):
    """The same on every GPU route: the automatic rule, the sparse route, the GEMM route, values taken as given."""
    x = count_data()
    src = np.arange(x.shape[0])
    data, kw = unit_case(route, x)
    ref = gpu_te(data, src, [0], **kw)
    cpu = gpu_te(data, src, [], **{k: v for k, v in kw.items() if k != 'sparse'})
    assert np.nanmax(np.abs(ref['partial_correlation'] - cpu['partial_correlation'])) < 1e-9
    assert not ref['te_bits'][5:7].any() and not ref['te_bits'][:, 5:7].any()
    for name, factor in unit_factors(x.shape[0]).items():
        data, kw = unit_case(route, x, factor)
        out = gpu_te(data, src, [0], **kw)
        assert out['kernel'] == ref['kernel']
        assert same_bits(ref, out) if name == 'powers_of_two' else same_up_to_rounding(ref, out), name


@pytest.mark.two_gpu
@GPU
def test_default_rule_result_does_not_depend_on_the_units():
    """The sparse sources of the automatic rule and its dense remainder: the same choice and bits in other units."""
    x = sparse_counts(n=200, n_time=6000)
    src = np.arange(x.shape[0])
    ref = gpu_te(x, src, [0])
    info = ref['path_choice']['sparse']
    assert info['n_sparse'] > 0 and info['n_dense'] >= 5
    assert np.nanmax(np.abs(ref['partial_correlation'] - gpu_te(x, src, [])['partial_correlation'])) < 1e-9
    factors = unit_factors(x.shape[0])
    devices = [[0]] + ([[0, 1]] if torch.cuda.device_count() > 1 else [])
    for device in devices:
        out = gpu_te(in_units(x, factors['powers_of_two']), src, device, n_gpus=len(device))
        assert out['path_choice']['sparse']['n_sparse'] == info['n_sparse'] and same_bits(ref, out)
    for name in ('small', 'decades'):
        out = gpu_te(in_units(x, factors[name]), src, [0])
        assert out['path_choice']['sparse']['n_sparse'] == info['n_sparse'] and same_up_to_rounding(ref, out)


@pytest.mark.slow
@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('standardize', [True, False])
@pytest.mark.parametrize('path', ['sgemm', 'fp16'])
def test_float32_and_float16_paths_do_not_depend_on_the_units(monkeypatch, path, standardize):
    """The rows are rounded to float32 or float16 in the unit of their largest value, so units far outside the range
    of float16 (65504) or of a float32 product keep the result within the limit of the level, on any number of GPUs
    and under a memory bound."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths
    precision = 'float16' if path == 'fp16' else 'float32'
    if path not in allowed_paths(precision):
        pytest.skip('path not available')
    rng = np.random.default_rng(31)
    n = gaussian_te.SOURCE_TILE + 24                                       # two source tiles, so two source blocks
    x = rng.normal(size=(n, 1500)).astype(np.float32)
    x[1:20, 1:] += 0.5 * x[0:19, :-1]
    src = np.arange(n)
    kw = dict(sparse=False, segment_standardize=standardize, gemm_precision=precision, gemm_path=path)
    limit = gaussian_te_paths.PATH_LIMIT[path]
    ref = gpu_te(x, src, [0], **kw)
    factors = {'one': np.ones(n), 'small': np.full(n, 1e-25), 'large': np.full(n, 1e25), 'above_half': np.full(n, 1e5),
               'below_half': np.full(n, 1e-5), 'powers_of_two': np.ldexp(1.0, rng.integers(-80, 81, size=n))}
    for name, factor in factors.items():
        data = in_units(x, factor)
        exact = gpu_te(data, src, [], segment_standardize=standardize)
        out = gpu_te(data, src, [0], **kw)
        assert out['kernel'] == ref['kernel'] and np.count_nonzero(out['te_bits']) == n * (n - 1), name
        assert np.abs(out['partial_correlation'] - exact['partial_correlation']).max() <= limit, name
        assert np.abs(out['partial_correlation'] - ref['partial_correlation']).max() <= limit, name
        if name == 'powers_of_two' and path == 'sgemm':
            assert same_bits(ref, out)                                     # a power of two changes no float32 digit
    assert same_bits(out, gpu_te(data, src, [0], max_gpu_memory='800M', **kw))
    if torch.cuda.device_count() > 1:                                      # one source block of whole tiles for each GPU
        monkeypatch.setattr(gaussian_te, 'block_sizes', lambda *a, **k: (gaussian_te.SOURCE_TILE, n, n))
        two = gpu_te(data, src, [0, 1], n_gpus=2, split='blocks', max_gpu_memory='800M', **kw)
        assert two['n_gpus'] == 2 and same_bits(out, two)


@MULTI
@pytest.mark.parametrize('split', ['blocks', 'samples'])
@pytest.mark.parametrize('route', [dict(), dict(sparse=True), dict(sparse=False),
                                   dict(sparse=False, segment_standardize=False)])
def test_units_do_not_change_the_bits_on_two_gpus(monkeypatch, route, split):
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', 700)                 # several chunks for the sample split
    x = count_data()
    src = np.arange(x.shape[0])
    one = gpu_te(x, src, [0], **route)
    if split == 'blocks':                                                  # several source blocks for the block split
        monkeypatch.setattr(gaussian_te, 'block_sizes', lambda *a, **k: (24, x.shape[0], x.shape[0]))
    data = in_units(x, unit_factors(x.shape[0])['powers_of_two'])
    two = gpu_te(data, src, [0, 1], n_gpus=2, split=split, **route)
    assert two['n_gpus'] == 2 and same_bits(one, two)


@GPU
@pytest.mark.parametrize('source_lags', [None, (0, 1, 2, 3)])
def test_source_block_of_more_than_65535_rows(monkeypatch, source_lags):
    """A grid holds at most 65,535 blocks in the direction that counts the rows. A source block with more source rows
    is gathered in several launches, and every source keeps its bits."""
    from tenex import gaussian_te
    rng = np.random.default_rng(3)
    n = 96
    x = rng.normal(size=(n, 60)).astype(np.float32)
    x[1:, 1:] += 0.5 * x[:-1, :-1]
    n_lags = 1 if source_lags is None else len(source_lags)
    src = np.arange(65600 // n_lags) % n                                   # each variable many times as a source
    kw = dict(sparse=False, source_lags=source_lags)
    monkeypatch.setattr(gaussian_te, 'HEAVY_TAIL_BOUND', float('inf'))  # the bound follows the tested pairs: fixed here
    ref = gpu_te(x, np.arange(n), [0], **kw)
    monkeypatch.setattr(gaussian_te, 'block_sizes', lambda module, ns, n_targets, *a, **k: (ns, n_targets, n_targets))
    out = gpu_te(x, src, [0], **kw)                                        # 65,600 source rows in one block
    assert np.count_nonzero(ref['te_bits']) == n * (n - 1)
    assert all(np.array_equal(ref[key][src], out[key]) for key in ('te_bits', 'partial_correlation', 'p_value'))


@GPU
@pytest.mark.parametrize('history', [1, 9])
def test_target_step_of_more_than_65535_targets(monkeypatch, history):
    """The same for the targets of one step (the block planner stops at TARGET_STEP_MAX targets, the kernels do not
    rely on it)."""
    from tenex import gaussian_te
    rng = np.random.default_rng(1)
    n = 65600
    x = rng.normal(size=(n, 48)).astype(np.float32)
    x[1:, 1:] += 0.5 * x[:-1, :-1]
    src = np.array([0, 5, 65000, n - 1])
    kw = dict(sparse=False, source_lags=(0, 1), history=history, outputs=('te',))
    ref = gpu_te(x, src, [0], **kw)
    monkeypatch.setattr(gaussian_te, 'block_sizes', lambda module, ns, n_targets, *a, **k: (ns, n_targets, n_targets))
    out = gpu_te(x, src, [0], **kw)
    assert np.count_nonzero(out['te_bits']) == len(src) * (n - 1) and np.array_equal(ref['te_bits'], out['te_bits'])


@pytest.mark.two_gpu
@GPU
@pytest.mark.parametrize('kw', [dict(), dict(source_lags=(0, 1), history=3, conditions='one'),
                                dict(source_lags=(0, 1, 2), history=9, sample_major=True),
                                dict(source_lags=(0, 2, 3, 5), conditions='three', sample_major=True),
                                dict(history=9, conditions='one', gemm_path='int8_slices'),
                                dict(source_lags=(0, 1), gemm_path='fp32', gemm_precision='float32'),
                                dict(source_lags=(0, 1, 2), gemm_path='fp16', gemm_precision='float16',
                                     segment_standardize=False)])
def test_launches_in_pieces_of_rows_keep_the_bits(monkeypatch, kw):
    """The launches that take a row from the grid run in pieces of at most launch_rows_limit rows. Small pieces on a
    small problem give the bits of one launch, on one GPU and on two."""
    import math
    from tenex import gaussian_te
    kw = dict(kw)
    precision = kw.get('gemm_precision', 'float64')
    if gaussian_te.gemm_path_name(kw.get('gemm_path', 'int8')) not in allowed_paths(precision):
        pytest.skip('path not available')
    module = gaussian_te._module(True)
    rng = np.random.default_rng(5)
    n, n_time = 300, 420
    x = rng.poisson(np.exp(rng.normal(size=(n, 1)) + 0.3 * rng.normal(size=(n, n_time)))).astype(np.float32)
    x[:, 1:] += 0.4 * x[:, :-1]
    n_conditions = {'one': 1, 'three': 3}.get(kw.pop('conditions', None), 0)
    if n_conditions:
        kw['conditions'] = rng.normal(size=(n_conditions, n_time))
    data = np.ascontiguousarray(x.T) if kw.get('sample_major') else x
    src = np.arange(n)
    kw.update(sparse=False, segments=[0, 200])
    unit = math.lcm(gaussian_te.SOURCE_TILE, len(kw.get('source_lags') or (0,)))
    monkeypatch.setattr(gaussian_te, 'block_sizes', lambda *a, **k: (unit, n, 128))    # several blocks and steps
    assert module.launch_rows_limit() == 65535
    ref = gpu_te(data, src, [0], **kw)
    try:
        for rows in (5, 149):
            assert module.launch_rows_limit(rows) == rows
            assert same_bits(ref, gpu_te(data, src, [0], **kw)), rows
            if torch.cuda.device_count() > 1:
                two = gpu_te(data, src, [0, 1], n_gpus=2, split='blocks', **kw)
                assert two['n_gpus'] == 2 and same_bits(ref, two), rows
    finally:
        module.launch_rows_limit(65535)
    assert module.launch_rows_limit() == 65535


def fresh_path_state(monkeypatch, hooks, tmp_path):
    """An empty cache folder and empty in-memory caches of the path module, as in a new process."""
    from tenex import gaussian_te_paths as gp
    hooks(cache_dir=str(tmp_path))
    for name in ('_profiles', '_calibrations', '_path_rates', '_discarded'):
        monkeypatch.setattr(gp, name, {})


def stored_probes(tmp_path, info):
    import json
    from tenex import gaussian_te_paths as gp
    return json.loads((tmp_path / 'gaussian_te' / (gp._cache_key(info, 'probes') + '.json')).read_text())


def stop_int8_probes(monkeypatch, message):
    """The probes of the CRT int8 paths raise message; returns the real function."""
    from tenex import gaussian_te_paths as gp
    real = gp._cross_product

    def stopped(module, S, T, path):
        if path in gp.PATH_MODULI:
            raise RuntimeError(message)
        return real(module, S, T, path)
    monkeypatch.setattr(gp, '_cross_product', stopped)
    return real


@GPU
def test_probe_that_did_not_run_is_not_cached_and_moves_no_call(monkeypatch, hooks, tmp_path):
    """An error that stops the accuracy probe of a path (out of memory on a GPU that other processes fill) is no
    result of the device. It is not written to the cache, gemm_path 'auto' raises instead of taking another path, and
    the next call probes again and takes the path of the rule."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths as gp
    module = gaussian_te._module(True)
    info = module.device_info(0)
    if gp.arch_row(info)['path'] != 'crt':
        pytest.skip('the rule of this GPU does not take the int8 path')
    fresh_path_state(monkeypatch, hooks, tmp_path)
    x, _, _, seg = series(n=40)
    src = np.arange(10)
    real = stop_int8_probes(monkeypatch, 'CUDA out of memory. Tried to allocate 2.00 MiB')
    with pytest.raises(RuntimeError, match='accuracy probe of the GEMM path crt-int8-16 did not run on GPU 0'):
        gpu_te(x, src, [0], segments=seg)
    prof = gp.device_profile(module, 0)
    assert set(prof['not_run']) == set(gp.PATH_MODULI) and not set(prof['allowed']) & set(gp.PATH_MODULI)
    stored = stored_probes(tmp_path, info)                                 # the results of the other paths only
    assert stored['format'] == gp.PROBE_CACHE_FORMAT and set(stored['probes']) == set(gp.PATH_LIMIT) - set(gp.PATH_MODULI)
    named = gpu_te(x, src, [0], segments=seg, gemm_path='fp64')            # a named path runs
    assert named['path_choice']['path'] == 'dgemm'
    assert set(named['path_choice']['probes_not_run']) == set(gp.PATH_MODULI)
    assert not set(stored_probes(tmp_path, info)['probes']) & set(gp.PATH_MODULI)
    monkeypatch.setattr(gp, '_cross_product', real)                        # the device is free again
    out = gpu_te(x, src, [0], segments=seg)
    assert out['path_choice']['path'] == 'crt' and out['path_choice']['probes_not_run'] == {}
    stored = stored_probes(tmp_path, info)
    assert set(stored['probes']) == set(gp.PATH_LIMIT) and stored['probes']['crt']['ok']
    monkeypatch.setattr(gp, '_profiles', {})                               # a later process reads the results
    monkeypatch.setattr(gp, 'probe_paths', lambda *a, **k: pytest.fail('probed again'))
    assert gp.device_profile(module, 0)['allowed'] == gp.device_profile(module, 0, retry=True)['allowed']
    assert gpu_te(x, src, [0], segments=seg)['path_choice']['path'] == 'crt'


@GPU
def test_probe_file_of_the_earlier_format_is_measured_again(monkeypatch, hooks, tmp_path):
    """A probe file without the format number can hold a probe that did not run as a failed path. It is not read."""
    import json
    from tenex import gaussian_te
    from tenex import gaussian_te_paths as gp
    module = gaussian_te._module(True)
    info = module.device_info(0)
    if gp.arch_row(info)['path'] != 'crt' or 'crt' not in allowed_paths():
        pytest.skip('the rule of this GPU does not take the int8 path')
    fresh_path_state(monkeypatch, hooks, tmp_path)
    probes = {p: (dict(ok=False, error=None, reason='CUDA out of memory. Tried to allocate 2.00 MiB')
                  if p in gp.PATH_MODULI else dict(ok=True, error=1e-17)) for p in gp.PATH_LIMIT}
    folder = tmp_path / 'gaussian_te'
    folder.mkdir()
    (folder / (gp._cache_key(info, 'probes') + '.json')).write_text(
        json.dumps(dict(info=info, probes=probes, measured='2026-01-01 00:00:00')))
    x, _, _, seg = series(n=40)
    out = gpu_te(x, np.arange(10), [0], segments=seg)
    assert out['path_choice']['path'] == 'crt'
    stored = stored_probes(tmp_path, info)
    assert stored['format'] == gp.PROBE_CACHE_FORMAT and stored['probes']['crt']['ok']


@GPU
def test_path_that_the_library_does_not_run_is_a_cached_result(monkeypatch, hooks, tmp_path):
    """cuBLAS saying that it does not run a path on the device (status 15, not supported) is a property of the GPU
    model, the driver and cuBLAS: the result is cached, and 'auto' takes the next path of its rule and says why."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths as gp
    module = gaussian_te._module(True)
    info = module.device_info(0)
    if gp.arch_row(info)['path'] != 'crt':
        pytest.skip('the rule of this GPU does not take the int8 path')
    fresh_path_state(monkeypatch, hooks, tmp_path)
    stop_int8_probes(monkeypatch, 'cuBLAS error 15 in cublasGemmEx')
    x, _, _, seg = series(n=40)
    out = gpu_te(x, np.arange(10), [0], segments=seg)
    choice = out['path_choice']
    assert choice['path'] == 'dgemm' and choice['probes_not_run'] == {}
    assert 'crt-int8-16 did not pass its probe on this device (cuBLAS error 15' in choice['reason']
    stored = stored_probes(tmp_path, info)['probes']
    assert set(stored) == set(gp.PATH_LIMIT)
    assert stored['crt'] == dict(ok=False, error=None, reason='cuBLAS error 15 in cublasGemmEx', available=False)
    monkeypatch.setattr(gp, '_profiles', {})                               # a later process reads the result
    monkeypatch.setattr(gp, 'probe_paths', lambda *a, **k: pytest.fail('probed again'))
    assert gpu_te(x, np.arange(10), [0], segments=seg)['path_choice']['path'] == 'dgemm'


ROUTES = dict(cpu=([], {}), gpu=([0], dict(sparse=False)), sparse=([0], dict(sparse=True)))


def limit_error(route, x, src, **kw):
    """The ValueError text of a call on a route: 'cpu', 'gpu' (GEMM paths) or 'sparse' (every source summed over its
    nonzero samples)."""
    devices, options = ROUTES[route]
    with pytest.raises(ValueError) as caught:
        gpu_te(x, src, devices, **dict(options, **kw))
    return str(caught.value)


def test_limits_raise_the_same_error_on_every_route():
    """A call outside the limits of the problem raises ValueError with one message on the CPU, on the GPU and on the
    sparse route: no source, a source index outside the variables, tau, history, the conditions, and too few samples
    for the regressors (history + 2 x conditions + source lags)."""
    routes = ['cpu'] + (['gpu', 'sparse'] if CUDA else [])
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 80))
    src = np.arange(3)
    cases = [
        (dict(src=np.zeros(0, dtype=np.int64)), 'sources must be a non-empty 1-D array of variable indices'),
        (dict(src=np.array([0, 3])), 'source index out of range: the indices must lie in [0, 3)'),
        (dict(tau=0), 'tau must be >= 1; got 0'),
        (dict(history=0), 'history must be in [1, 32]; got 0'),
        (dict(history=33), 'history must be in [1, 32]; got 33'),
        (dict(conditions=rng.normal(size=(40, 80))), 'at most 32 conditions are supported; got 40'),
        (dict(history=9, conditions=rng.normal(size=(32, 80))),
         'the conditioning set is too large: history + 2 x conditions must be at most 72; got 73'),
        (dict(x=x[:, :60], conditions=rng.normal(size=(30, 60))),
         'too few samples for the conditioning set: 59 samples, 62 regressors'),
        (dict(x=x[:, :4]), 'too few samples for the conditioning set: 3 samples, 2 regressors'),
        (dict(x=x[:, :3]), 'too few samples for the conditioning set: 2 samples, 2 regressors'),
        (dict(x=x[:, :6], source_lags=[0, 1]), 'too few samples for the conditioning set: 4 samples, 3 regressors'),
        (dict(x=x[:, :9], source_lags=[0, 1, 2, 3], history=2),
         'too few samples for the conditioning set: 5 samples, 6 regressors'),
    ]
    for case, text in cases:
        case = dict(case)
        data, sources = case.pop('x', x), case.pop('src', src)
        messages = {route: limit_error(route, data, sources, **case) for route in routes}
        assert set(messages.values()) == {text}, messages
    # the smallest sample counts that leave one degree of freedom run on every route
    for kw, n_time, n_samples in ((dict(), 5, 4), (dict(source_lags=[0, 1]), 7, 5)):
        for route in routes:
            devices, options = ROUTES[route]
            out = gpu_te(x[:, :n_time], src, devices, **dict(options, **kw))
            assert out['n_samples'] == n_samples and np.isfinite(out['te_bits']).all(), (route, kw)


def _ar_rows(seed, n, T, rho=0.7):
    rng = np.random.default_rng(seed)
    x = np.empty((n, T))
    e = rng.normal(size=(n, T))
    x[:, 0] = e[:, 0]
    for t in range(1, T):
        x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho * rho) * e[:, t]
    return x


def test_the_level_shift_rule_reads_the_scaled_values():
    """segment_standardize=False with levels between segments: the rule counts the same rows for x and x 2^k at every
    scale that float64 carries (it reads the values scaled by read_values, whose squares stay in range)."""
    from tenex import gaussian_te
    x = _ar_rows(7, 12, 1500)
    pattern = np.concatenate([np.full(500, 1.0), np.full(500, -1.0), np.full(500, 0.5)])
    starts = np.array([0, 500, 1000])
    none = np.zeros((0, 1500))
    shifted = x + 1e4 * pattern[None]
    assert gaussian_te.segment_level_shifts(shifted, none, starts, False) == 12
    assert gaussian_te.segment_level_shifts(x, none, starts, False) == 0
    for k in (-1000, -600, -560, 300, 512, 600, 1000):
        assert gaussian_te.segment_level_shifts(shifted * 2.0 ** k, none, starts, False) == 12, k
        assert gaussian_te.segment_level_shifts(x * 2.0 ** k, none, starts, False) == 0, k
        assert gaussian_te.segment_level_shifts(np.ascontiguousarray((shifted * 2.0 ** k).T), none, starts,
                                                True) == 12, k
    assert gaussian_te.segment_level_shifts(x, shifted[:1] * 2.0 ** 600, starts, False) == 1


@GPU
@pytest.mark.parametrize('precision', ['float32', 'float16'])
def test_a_residual_that_the_level_does_not_resolve_takes_the_float64_level(precision):
    """A step or a trend inside one segment that every variable shares (also with segment_standardize=True), and
    near copies of variables: the products of the lower levels do not resolve the residuals, so the call takes the
    float64 level with a UserWarning and its records, and returns the bits of the float64 call (at the level these
    inputs give partial-correlation errors up to 0.7). AR data without such rows keep the level."""
    import warnings
    from tenex import gaussian_te
    n, T = 24, 1500
    base = _ar_rows(7, n, T)
    sd = base.std(1, keepdims=True)
    t = np.arange(T)
    copies = base.copy()
    copies[1::2] = copies[0::2] + 1e-5 * np.random.default_rng(3).normal(size=(n // 2, T))
    cases = [(base + 1e4 * sd * (t >= T // 2)[None], dict()),
             (base + 1e5 * sd * np.linspace(0, 1, T)[None], dict()),
             (base + 1e5 * sd * np.linspace(0, 1, T)[None], dict(segment_standardize=False)),
             (copies, dict())]
    src = np.arange(n)
    for x, kw in cases:
        ref = gaussian_te.compute(x, src, [0], **kw)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            low = gaussian_te.compute(x, src, [0], gemm_precision=precision, **kw)
        assert low['gemm_precision'] == 'float64' and low['path_choice']['requested_precision'] == precision
        assert 'keeps less than' in low['path_choice']['precision_note']
        assert any('float64 level is taken' in str(w.message) for w in caught)
        assert same_bits(low, ref) and low['pairs_above_bound'] == ref['pairs_above_bound']
        # a path of the lower levels only refuses the input, with the name the caller gave
        path = 'FP16' if precision == 'float16' else 'fp32'
        with pytest.raises(ValueError, match=f"gemm_path='{path}'"):
            gaussian_te.compute(x, src, [0], gemm_precision=precision, gemm_path=path, **kw)
    kept = gaussian_te.compute(base, src, [0], gemm_precision=precision)
    assert kept['gemm_precision'] == precision and 'requested_precision' not in kept['path_choice']


@GPU
def test_the_data_check_leaves_out_the_pairs_below_the_residual_share(monkeypatch):
    """With the data check on a short call, a trend that the level does not resolve takes the float64 level: the
    marked pairs are not compared, so the check does not raise."""
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, 'DATA_CHECK_MIN_WORK', 0)
    base = _ar_rows(3, 16, 1500)
    x = base + 1e5 * base.std(1, keepdims=True) * np.linspace(0, 1, 1500)[None]
    with pytest.warns(UserWarning, match='float64 level is taken'):
        low = gaussian_te.compute(x, np.arange(16), [0], gemm_precision='float32', outputs=('te',))
    assert low['gemm_precision'] == 'float64'


@GPU
def test_the_engine_result_holds_the_level_records():
    """The engine result of a call that takes the float64 level: result.gemm_precision and the requested level and
    the reason in result.path_choice, as gaussian_te.compute returns them."""
    import warnings
    names = np.array([f'g{i}' for i in range(20)])
    x = np.random.default_rng(2).normal(size=(20, 900)).astype(np.float32)
    x[:, 300:600] += 50.0
    engine = _TransferEntropyEngine(data=x, variable_names=names, devices=[0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = engine.compute(density='gaussian', gemm_precision='float32', segment_standardize=False,
                             segments=np.array([0, 300, 600]))
    assert res.gemm_precision == 'float64'
    assert res.path_choice['requested_precision'] == 'float32' and 'float64 level' in res.path_choice['precision_note']
    plain = engine.compute(density='gaussian', gemm_precision='float32')
    assert plain.gemm_precision == 'float32' and 'requested_precision' not in plain.path_choice
    assert engine.compute(density='gaussian', accelerator='cpu').gemm_precision == 'float64'
    assert engine.compute().gemm_precision is None


_REFUSED_GAUSSIAN = textwrap.dedent("""
    import sys, warnings
    import numpy as np, torch, tenex as tnx
    warnings.simplefilter("ignore")
    x = np.random.default_rng(1).lognormal(0, 1, (6, 300)).astype(np.float32)
    names = [f"g{i}" for i in range(6)]
    refused = [dict(history=0), dict(history=33), dict(history=2.0), dict(history_step=0), dict(target_tile=2),
               dict(gemm_path="nosuch"), dict(source_lags=[1, 2, 3, 4, 5]), dict(segments=np.zeros(5)),
               dict(tau=0), dict(tau=400), dict(segment_standardize="x"), dict(gemm_path="fp16"),
               dict(conditions=np.full((1, 300), np.nan)), dict(conditions=np.full((1, 300), np.inf)),
               dict(source_lags=[1.7]), dict(source_lags=[True])]
    kinds = []
    for options in refused:
        for call in ("compute", "infer_network"):
            import tenex.transferentropy
            engine = tenex.transferentropy.TransferEntropyEngine(x, names)
            try:
                if call == "compute":
                    engine.compute(accelerator="cuda", devices=[0], density="gaussian", **options)
                else:
                    engine.infer_network("fdr", density="gaussian", devices=0, **options)
                kinds.append("accepted")
            except (TypeError, ValueError) as error:
                kinds.append(type(error).__name__)
    contexts = [bool(torch._C._cuda_hasPrimaryContext(i)) for i in range(torch.cuda.device_count())]
    print("REFUSED", ",".join(kinds), "CONTEXTS", contexts)
""")


@pytest.mark.two_gpu
@GPU
def test_a_refused_gaussian_call_makes_no_context():
    """The engine checks every argument of density='gaussian' before any device work (gaussian_te.check_arguments):
    a refused compute() or infer_network('fdr') call in a fresh process makes no CUDA context (history,
    history_step, target_tile, gemm_path, source_lags, segments, tau, segment_standardize and the values of the
    conditions)."""
    import subprocess
    import sys
    if not hasattr(torch._C, "_cuda_hasPrimaryContext"):
        pytest.skip("this PyTorch does not report primary contexts")
    out = subprocess.run([sys.executable, "-c", _REFUSED_GAUSSIAN], capture_output=True, text=True, timeout=600)
    line = [row for row in out.stdout.splitlines() if row.startswith("REFUSED")]
    assert line, out.stderr[-2000:]
    assert "accepted" not in line[0].split()[1], line[0]
    assert "True" not in line[0].split("CONTEXTS")[1], line[0]


@GPU
@pytest.mark.parametrize('precision, d', [('float32', 1e-4), ('float32', 1e-5), ('float16', 1e-4)])
def test_a_target_that_the_source_nearly_reproduces_takes_the_float64_level(precision, d):
    """x1(t + 1) = x0(t) + d e(t): both shares near 1, but the TE rests on 1 - r^2 = d^2, which the lower levels do
    not resolve (TE 538 bits at the level instead of 13 to 17): the pair is marked through its target given the
    conditioning set and the source, and the call returns the float64 bits."""
    import warnings
    from tenex import gaussian_te
    rng = np.random.default_rng(1)
    w = rng.normal(size=(24, 1500))
    w[1::2, 1:] = w[0::2, :-1] + d * rng.normal(size=(12, 1499))
    src = np.arange(24)
    ref = gaussian_te.compute(w, src, [0])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        low = gaussian_te.compute(w, src, [0], gemm_precision=precision)
    assert low['gemm_precision'] == 'float64' and same_bits(low, ref)
    assert 10 < ref['te_bits'][0, 1] < 20


@GPU
def test_the_sgemm_share_follows_the_samples_and_smooth_source_lags_are_marked():
    """The SGEMM path sums in float32 within a chunk: its share grows with the samples (LEVEL_SHARES), so a step of
    30 sd at T 10,000 (shares about 3e-3) is refused by gemm_path='fp32' at float32 (it kept errors above 1e-4).
    Several lags of a smooth source that nearly reproduce each other are marked through the pivots of the lags."""
    from tenex import gaussian_te
    assert gaussian_te.level_share_code('sgemm', 'float32', 10000) == 20
    assert gaussian_te.level_share_code('sgemm', 'float32', 70000) == 15
    assert gaussian_te.level_share_code('crt', 'float64', 10 ** 6) == 0
    assert gaussian_te.level_share_code('crt8', 'float32', 10 ** 6) == 35
    x = _ar_rows(10000, 16, 10000)
    x = x + 30 * x.std(1, keepdims=True) * (np.arange(10000) >= 5000)[None]
    with pytest.raises(ValueError, match="gemm_path='fp32'"):
        gaussian_te.compute(x, np.arange(16), [0], gemm_precision='float32', gemm_path='fp32')
    rng = np.random.default_rng(4)
    y = _ar_rows(5, 8, 10000, rho=0.999)
    step = np.diff(y, axis=1, prepend=y[:, :1])
    x = rng.normal(size=(16, 10000))
    x[1::2, 1:] = 0.5 * (step / step.std(1, keepdims=True))[:, :-1] + rng.normal(size=(8, 9999))
    x[0::2] = y
    with pytest.raises(ValueError, match="gemm_path='fp32'"):
        gaussian_te.compute(x, np.arange(16), [0], gemm_precision='float32', gemm_path='fp32', source_lags=(0, 1))


@pytest.mark.parametrize('lags', [[1.7], [0.5, 2.9], [True], np.array([1.0])])
def test_source_lags_that_are_not_integers_are_refused(lags):
    """As history and tau: no silent truncation of the lags."""
    from tenex import gaussian_te
    x = _ar_rows(1, 6, 300)
    with pytest.raises(TypeError, match='source_lags must hold integers'):
        gaussian_te.compute(x, np.arange(6), [], source_lags=lags)
    with pytest.raises(TypeError, match='source_lags must hold integers'):
        _TransferEntropyEngine(x.astype(np.float32), [f'g{i}' for i in range(6)]).compute(
            density='gaussian', accelerator='cpu', source_lags=lags)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_gaussian_te_compute_refuses_data_that_are_not_finite(bad):
    """gaussian_te.compute refuses NaN and infinite data before any work, as the engine does."""
    from tenex import gaussian_te
    x = _ar_rows(2, 6, 300)
    x[2, 100] = bad
    for devices in ([], [0]) if CUDA else ([],):
        for data in (x, x.astype(np.float32), np.ascontiguousarray(x.T)):
            with pytest.raises(ValueError, match='NaN or infinite'):
                gaussian_te.compute(data, np.arange(6), devices, sample_major=data.shape[0] == 300)
    assert gaussian_te._all_finite(np.full((3, 4), 1e308)) and not gaussian_te._all_finite(x)


@GPU
def test_a_spike_takes_the_float64_level_on_the_int8_slices_and_fp16():
    """A row with a spike of 1e4 sd: the int8 slices at float32 and FP16 keep few bits for its other values whatever
    the shares (LEVEL_PEAKS): the int8 slices take the float64 level, gemm_path='fp16' raises a ValueError. The
    default int8 path keeps the level, and so do the int8 slices without the spike."""
    import warnings
    from tenex import gaussian_te
    if 'ozaki4' not in allowed_paths('float32') or 'fp16' not in allowed_paths('float16'):
        pytest.skip('path not available')
    x = _ar_rows(30000, 16, 30000)
    spiked = x.copy()
    spiked[:, 15000] += 1e4 * x.std(1)
    src = np.arange(16)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        slices = gaussian_te.compute(spiked, src, [0], gemm_precision='float32', gemm_path='int8_slices',
                                     outputs=('te', 'partial_correlation'))
    assert slices['gemm_precision'] == 'float64' and 'standard deviations' in slices['path_choice']['precision_note']
    with pytest.raises(ValueError, match="gemm_path='fp16'"):
        gaussian_te.compute(spiked, src, [0], gemm_precision='float16', gemm_path='fp16')
    assert gaussian_te.compute(spiked, src, [0], gemm_precision='float32')['gemm_precision'] == 'float32'
    plain = gaussian_te.compute(x, src, [0], gemm_precision='float32', gemm_path='int8_slices')
    assert plain['gemm_precision'] == 'float32'
    assert gaussian_te.largest_deviation(spiked, np.zeros(1, dtype=np.int64), True, False) > 100


def test_the_share_codes_follow_their_tables():
    """level_share_code and level_coupling_code read LEVEL_SHARES and LEVEL_COUPLINGS at the boundaries of the
    samples: the paths of the float64 level mark no pair, a path of a higher level than the call takes the shares of
    its own level (CRT 8 moduli at float16 still marks), and a path without shares raises."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths
    share, coupling = gaussian_te.level_share_code, gaussian_te.level_coupling_code
    for path in gaussian_te_paths.LEVEL_PATHS['float64']:
        for level in ('float64', 'float32', 'float16'):
            assert share(path, level, 1000) == 0 and coupling(path, level, 1000) == 0
    expected = {('crt8', 'float32'): (35, 25), ('crt7', 'float16'): (50, 30), ('ozaki4', 'float32'): (25, 15),
                ('ozaki4', 'float16'): (40, 15), ('sgemm', 'float16'): (35, 0)}
    for (path, level), (v, w) in expected.items():
        for n_samples in (2, 999, 1000, 15000, 15001, 10 ** 6):
            assert share(path, level, n_samples) == v and coupling(path, level, n_samples) == w
    assert [share('sgemm', 'float32', n) for n in (15000, 15001)] == [20, 15]
    assert [share('fp16', 'float16', n) for n in (999, 1000)] == [20, 30]
    assert [coupling('fp16', 'float16', n) for n in (999, 1000)] == [10, 15]
    assert share('crt8', 'float16', 1000) == 35 and coupling('crt8', 'float16', 1000) == 25
    for name in ('crt_unknown', 'int8', ''):
        with pytest.raises(ValueError, match='no residual share'):
            share(name, 'float32', 1000)
        with pytest.raises(ValueError, match='no coupling share'):
            coupling(name, 'float32', 1000)


@GPU
@pytest.mark.parametrize('level,path,noise', [('float16', 'int8_slices', 0.03), ('float16', 'int8', 0.03),
                                              ('float16', 'fp16', 0.03), ('float32', 'int8', 0.06),
                                              ('float32', 'int8_slices', 0.15)])
def test_a_heavy_tailed_copy_one_step_later_takes_the_float64_level(level, path, noise):
    """Student t 3 sources and a target that copies them one step later with a small noise (1 - r^2 from about 3e-4
    to 7e-3, a TE of 3.5 to 6 bits): the partial correlation of the lower levels stays within their limit, but the TE
    amplifies its error by r / ((1 - r^2) ln 2) (0.14 bits on the int8 slices at float16 without the mark). The
    coupling share marks these pairs, so the call takes the float64 level and returns its bits."""
    import warnings
    from tenex import gaussian_te
    rng = np.random.default_rng(11)
    T = 1500
    h = rng.standard_t(3, size=(8, T))
    x = h.copy()
    x[1::2, 1:] = x[0::2, :-1] + noise * rng.normal(size=(4, T - 1))
    src = np.arange(8)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        try:
            low = gaussian_te.compute(x, src, [0], gemm_precision=level, gemm_path=path)
        except ValueError as e:                              # a path of the lower levels only refuses the input
            assert path == 'fp16' and "gemm_path='fp16'" in str(e) and '1 - r^2 below' in str(e)
            return
    ref = gaussian_te.compute(x, src, [0], gemm_path=path)        # the float64 level of the same path
    assert low['gemm_precision'] == 'float64' and low['path_choice']['requested_precision'] == level
    assert same_bits(low, ref)


@pytest.mark.two_gpu
@GPU
def test_a_short_call_runs_on_one_gpu_without_the_calibration(monkeypatch, hooks, tmp_path):
    """20 variables of one chunk on two GPUs: one block of sources and one tile of targets give no work to a second
    GPU, and 200 variables of 1,000 samples need GEMMs below 10 ms at the slowest rate of the CRT route, so these
    calls stay on one GPU without the multi-GPU calibration (up to 2.7 GiB on each device) and give the bits of one
    GPU."""
    from tenex import gaussian_te, gaussian_te_paths as gp
    if torch.cuda.device_count() < 2:
        pytest.skip('needs two CUDA devices')
    hooks(cache_dir=str(tmp_path))
    for name, empty in (('_calibrations', {}), ('_path_rates', {}), ('_discarded', {}), ('_warned', set())):
        monkeypatch.setattr(gp, name, empty)
    x = _ar_rows(5, 20, 458)
    one = gaussian_te.compute(x, np.arange(20), [0])
    monkeypatch.setattr(gp, 'calibrate', lambda *a, **k: pytest.fail('calibrated'))
    two = gaussian_te.compute(x, np.arange(20), [0, 1])
    assert two['n_gpus'] == 1 and 'one GPU (one block)' in two['path_choice']['reason']
    assert same_bits(two, one)
    # 200 variables (four tiles): GEMMs of 0.16 Gflop, short on any GPU
    x = _ar_rows(6, 200, 1000)
    two = gaussian_te.compute(x, np.arange(200), [0, 1])
    assert two['n_gpus'] == 1 and 'one GPU (short call)' in two['path_choice']['reason']
    assert same_bits(two, gaussian_te.compute(x, np.arange(200), [0]))


@pytest.mark.two_gpu
@GPU
def test_the_calibration_runs_within_the_device_bound_of_the_call(monkeypatch, hooks, tmp_path):
    """The path rates and the calibration of several GPUs run their problems with the device bound of the call
    (max_gpu_memory), and so do the buffers of the copy rates: the first call of a GPU model keeps the bound it was
    given (small problems here; the copy buffers alone take 1.25 GiB without a bound)."""
    from tenex import gaussian_te, gaussian_te_paths as gp
    hooks(cache_dir=str(tmp_path))
    for name, empty in (('_calibrations', {}), ('_path_rates', {}), ('_discarded', {}), ('_warned', set())):
        monkeypatch.setattr(gp, name, empty)
    monkeypatch.setattr(gp, 'COPY_SAMPLES', 20_000)
    monkeypatch.setattr(gp, 'RATE_SAMPLES', 4096)
    monkeypatch.setattr(gp, 'RATE_ROWS', 128)
    devices = list(range(min(torch.cuda.device_count(), 2)))
    bounds = []
    inner = gaussian_te.run_devices

    def recorded(*args, **options):
        bounds.append(options.get('max_gpu_memory'))
        return inner(*args, **options)
    monkeypatch.setattr(gaussian_te, 'run_devices', recorded)
    for d in devices:
        torch.cuda.synchronize(d)
        torch.cuda.reset_peak_memory_stats(d)
    start = {d: torch.cuda.memory_allocated(d) for d in devices}
    gp.calibrate(gaussian_te._module(True), devices, force=True, max_gpu_memory='600M')
    assert bounds and set(bounds) == {'600M'}
    for d in devices:
        assert torch.cuda.max_memory_allocated(d) - start[d] <= 600 << 20



@GPU
def test_the_page_locked_pieces_of_the_result_writes_are_kept_for_the_next_call(monkeypatch):
    """The writes of a block larger than RESULT_INLINE_BYTES take page-locked pieces: a writer takes those of the block
    before its copies start (from the process, else new ones) and gives them back when it closes, so the next call of
    the same shapes allocates no page-locked memory, and the values reach the outputs unchanged."""
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, '_free_pieces', [], raising=False)
    block = torch.arange(1500 * 1200, dtype=torch.float64, device='cuda').reshape(1500, 1200) / 7.0
    made = []
    empty = torch.empty

    def counted(*args, **options):
        if options.get('pin_memory'):
            made.append(1)
        return empty(*args, **options)
    monkeypatch.setattr(torch, 'empty', counted)
    counts = []
    for _ in range(3):
        out = np.zeros((1500, 1200))
        writer = gaussian_te.ResultWriter((out, None, None))
        writer.write(slice(0, 1500), 0, 1200, (block, None, None))
        writer.close()
        counts.append(len(made))
        assert np.array_equal(out, block.cpu().numpy())
    pieces = -(-1500 // ((gaussian_te.RESULT_COPY_BYTES // 2 // 8) // 1200))
    assert counts == [pieces, pieces, pieces]


@GPU
@pytest.mark.parametrize("outputs", [('te', 'partial_correlation', 'p_values'), ('te',), ('te', 'p_values')])
def test_repeated_calls_allocate_no_page_locked_piece_for_any_outputs(monkeypatch, outputs):
    """The pieces of every output of a block are taken together before its copies start, so with any set of outputs
    (the default te, partial correlation and p-value included) only the first call of a process allocates
    page-locked pieces and the later calls of the same shapes allocate none; the values of every call are the same."""
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, '_free_pieces', [], raising=False)
    made = []
    empty = torch.empty

    def counted(*args, **options):
        if options.get('pin_memory'):
            made.append(1)
        return empty(*args, **options)
    monkeypatch.setattr(torch, 'empty', counted)
    x = np.random.default_rng(3).standard_normal((1500, 300)).astype(np.float32)
    per_call, first = [], None
    for _ in range(4):
        before = len(made)
        result = gaussian_te.compute(x, np.arange(1500), [0], outputs=outputs)
        per_call.append(len(made) - before)
        values = [result[k] for k in ('te_bits', 'partial_correlation', 'p_value') if result[k] is not None]
        if first is None:
            first = values
        else:
            assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(first, values))
    assert per_call[0] > 0 and per_call[1:] == [0, 0, 0], per_call


@GPU
def test_the_data_check_names_the_marked_pairs(monkeypatch):
    """path_choice['data_check'] counts the pairs that the chosen path marks (below its residual share or its coupling
    share) as 'pairs_marked'."""
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, 'DATA_CHECK_MIN_WORK', 0)
    x = _ar_rows(3, 16, 1500)
    check = gaussian_te.compute(x, np.arange(16), [0], gemm_precision='float32')['path_choice']['data_check']
    assert check['pairs_marked'] == 0 and 'pairs_below_share' not in check


@GPU
def test_a_calibration_that_does_not_fit_is_not_repeated_in_the_process(monkeypatch):
    """A multi-GPU choice whose calibration does not fit the memory cap of the call is not measured again by the later
    calls of the process with the same GPU model, GPU count and cap ('not measured', the GPU count changes no bit)."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths as gp
    monkeypatch.setattr(gp, '_calibration_misfits', {})
    attempts = []

    def misfit(*args, **kwargs):
        attempts.append(kwargs.get('max_gpu_memory'))
        raise gaussian_te.DeviceMemoryError('no block of the calibration fits the device bound')
    monkeypatch.setattr(gp, 'calibrate', misfit)
    module = gaussian_te._module(True)
    x = np.zeros((1000, 20000), dtype=np.float32)
    plan = gaussian_te.sample_plan(np.array([0]), 20000, 1, 1)
    shape = dict(gp.problem_shape((1000, 20000), np.arange(1000), 1, 1, 0, plan), tile=256, sample_major=False,
                 ns=1000, n_lags=1)
    notes = []
    for cap in ('1G', '1G', '1G', '2G'):
        choice = gp.choose(module, [0, 0], shape, 'auto', None, 'auto', 4, cap, plan, 'float64')
        notes.append(choice['calibration']['status'] if choice.get('calibration') else None)
    assert attempts == ['1G', '2G'], attempts
    assert notes == ['not measured'] * 4
    del x


_CONTEXTS = textwrap.dedent("""
    import ctypes
    import numpy as np, torch
    from tenex import gaussian_te
    cuda = ctypes.CDLL('libcuda.so.1')
    cuda.cuInit(0)
    def active(d):
        flags, state = ctypes.c_uint(), ctypes.c_int()
        cuda.cuDevicePrimaryCtxGetState(d, ctypes.byref(flags), ctypes.byref(state))
        return state.value
    x = np.random.default_rng(4).gamma(1.4, 1.0, size=(10, 300)).astype(np.float32)
    out = gaussian_te.compute(x, np.arange(10), [0, 1])
    print(out['n_gpus'], active(0), active(1))
""")


@pytest.mark.skipif(not CUDA or torch.cuda.device_count() < 2, reason='needs two CUDA devices')
def test_a_call_that_stays_on_one_gpu_makes_no_context_on_the_others():
    """compute(devices=[0, 1]) of a call that the one-GPU rules keep on its first GPU reads only that GPU, so no CUDA
    primary context is made on the second one (checked in a fresh process)."""
    run = subprocess.run([sys.executable, '-c', _CONTEXTS], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    n_gpus, first, second = (int(v) for v in run.stdout.split()[-3:])
    assert n_gpus == 1 and first == 1 and second == 0


_FIRST_STEP_MEMORY = textwrap.dedent("""
    import sys
    import numpy as np
    from tenex import gaussian_te as G
    from tenex.inference import surrogate_testing as S
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200, 12001), dtype=np.float32)
    cond = rng.standard_normal((1, 12001))
    # the runtime of the route first, as the engine initializes it before its checks
    G.initialize_route([0], data=x, src=np.arange(20), tau=1, history=1, history_step=1, lags=(0,), n_conditions=1,
                       starts=None, segment_standardize=True, gemm_path='auto', gemm_precision='float64',
                       outputs=G.OUTPUTS, te_dtype='float64', sparse='auto', sample_major=False)
    analytic = G.analytic_host_need(np.array([0]), 12001, 1, 0, (0,), True)
    S._available_host_bytes = lambda: analytic - 1             # below the smallest blocks of the p-value step: refused
    try:
        G.compute(x, np.arange(20), [0], max_gpu_memory='0.5G', conditions=cond)
        print('not refused')
        sys.exit(0)
    except ValueError as error:
        assert 'host bound' in str(error), error
    # the host plan of the call (gpu_host_plan: its least parts, the p-value step among them), read at its check
    plans = []
    real_check = G.check_gpu_host
    G.check_gpu_host = lambda plan, what: plans.append(plan) or real_check(plan, what)
    S._available_host_bytes = lambda: analytic
    try:
        G.compute(x, np.arange(20), [0], max_gpu_memory='0.5G', conditions=cond)
        print('not refused')
        sys.exit(0)
    except ValueError as error:
        assert 'the least blocks of the steps' in str(error), error
    need = plans[-1]['need']
    assert plans[-1]['analytic'] == analytic
    S._available_host_bytes = lambda: need - 1                 # a host just below the plan: refused before any work
    try:
        G.compute(x, np.arange(20), [0], max_gpu_memory='0.5G', conditions=cond)
        print('not refused')
        sys.exit(0)
    except ValueError as error:
        assert 'the least blocks of the steps' in str(error), error
    S._available_host_bytes = lambda: need                     # the smallest host that runs
    inner, rec = G.analytic_stream, {}
    def stream(*args, **kwargs):
        with CgroupPeak() as peak:
            out = inner(*args, **kwargs)
        rec['peak'] = peak.value
        return out
    G.analytic_stream = stream
    G.compute(x, np.arange(20), [0], max_gpu_memory='0.5G', conditions=cond)
    print(rec['peak'], G.analytic_host_bound())
""")


@GPU
@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='reads the cgroup of a systemd scope')
def test_the_p_value_step_refuses_a_host_bound_below_its_need_and_stays_within_it_above():
    """After the runtime of the route is initialized (initialize_route: the first use of the PyTorch strided device
    copies and of the series code, about 32 MB of host memory, which the first step of a process took beyond its blocks
    before), a call whose host memory is below its host plan (gpu_host_plan, with the smallest blocks of the p-value
    step) raises a ValueError before any work, and at that plan the peak of the step stays within its bound and the
    charge batches that the room of a cgroup
    leaves for the CPUs (the peak of the cgroup counts the pages that the CPUs charge in batches before pages hold
    them, surrogate_testing._charge_batches; fresh process)."""
    import child_hooks
    from tenex.inference.surrogate_testing import _charge_batches
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    run = child_hooks.run_in_scope(_FIRST_STEP_MEMORY, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    assert 'not refused' not in run.stdout
    peak, bound = (int(v) for v in run.stdout.split()[-2:])
    assert peak <= bound + _charge_batches(), (peak, bound)


@GPU
def test_a_call_that_stays_on_one_gpu_never_reads_the_other_devices():
    """The same with one visible GPU and devices=[0, 1] (fresh process): device 1 does not exist there, so any read of
    it (its memory, its profile, a context) would raise; the call runs on GPU 0."""
    import os
    first = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0] or '0'
    script = _CONTEXTS.replace("print(out['n_gpus'], active(0), active(1))", "print(out['n_gpus'])")
    run = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=600,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=first))
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split()[-1] == '1'


@GPU
def test_the_reason_states_the_gpu_counts_of_the_dense_and_the_sparse_sources(monkeypatch):
    """With sparse and dense sources, the dense sources take the GPU count of their own predictions: when it differs
    from that of the sparse sources, path_choice['reason'] states both (the dense choice forced to one GPU here)."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths as gp
    x = sparse_counts(n=300, n_time=5000)
    inner = gp.choose
    calls = []

    def choose(module, devices, shape, *args, **kwargs):
        calls.append(shape['ns'])
        out = inner(module, devices, shape, *args, **kwargs)
        if len(calls) == 1:
            out = dict(out, devices=[0, 0])           # the whole call on two (the same) devices
        else:
            out = dict(out, devices=[0])              # the dense sources on one
        return out
    monkeypatch.setattr(gp, 'choose', choose)
    result = gaussian_te.compute(x, np.arange(300), [0, 0])
    choice = result['path_choice']
    assert len(calls) == 2 and choice['sparse']['n_sparse'] > 0
    assert 'dense sources on 1 GPU(s)' in choice['reason'] and 'sparse sources on 2' in choice['reason']


@pytest.mark.parametrize('accelerator,sparse', [('cpu', 'auto')] + (
    [('cuda', False), ('cuda', True)] if CUDA else []))
def test_pairwise_output_dtypes_round_only_the_scores(accelerator, sparse, monkeypatch, hooks):
    hooks(gaussian_results='device')
    x, _ = make_data()
    x[::2, ::3] = 0
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    engine = _TransferEntropyEngine(x, names, sources=names[[1, 2, 6]])
    options = dict(accelerator=accelerator, devices=[0] if accelerator == 'cuda' else None,
                   density='gaussian', sparse_sources=sparse)
    wide = engine.compute(output_dtype=np.float64, **options)
    narrow = engine.compute(output_dtype='float32', **options)
    assert wide.dtype == np.float64 and narrow.dtype == np.float32
    if accelerator == 'cuda':
        assert wide._matrix.host is None and narrow._matrix.host is None
        assert wide.matrix_device.dtype == torch.float64
        assert narrow.partial_correlation_device.dtype == torch.float32
        assert narrow.p_values_device.dtype == torch.float64
    np.testing.assert_array_equal(narrow.matrix, wide.matrix.astype(np.float32))
    np.testing.assert_array_equal(narrow.partial_correlation, wide.partial_correlation.astype(np.float32))
    np.testing.assert_array_equal(narrow.p_values, wide.p_values)
    assert narrow.p_values.dtype == np.float64


def test_add_in_order_gives_the_bits_of_the_plain_loop(monkeypatch):
    """The in-order sums of the samples split in slices on the host threads have the bits of acc += row in order."""
    from tenex import gaussian_te
    monkeypatch.setattr(gaussian_te, 'ADD_SLICE_VALUES', 1000)
    rng = np.random.default_rng(3)
    rows = [rng.standard_normal(10_007) * 10.0 ** rng.integers(-8, 9, 10_007) for _ in range(9)]
    expected = np.zeros(10_007)
    for row in rows:
        expected += row
    got = np.zeros(10_007)
    gaussian_te.add_in_order(got, rows)
    assert np.array_equal(got.view(np.int64), expected.view(np.int64))


def test_the_target_block_of_the_cpu_route_changes_no_bit(monkeypatch):
    """The CPU route computes its targets in blocks whose size the host plan sets (CPU_TARGET_BLOCK, fewer when the host
    is short): blocks of 1, 7 and 256 targets give the same bits, with and without standardized segments."""
    from tenex import gaussian_te
    rng = np.random.default_rng(9)
    x = rng.normal(size=(40, 300))
    x[7, 1:] += 0.6 * x[3, :-1]
    results = {}
    for block in (1, 7, 256):
        monkeypatch.setattr(gaussian_te, "CPU_TARGET_BLOCK", block)
        for standardize in (True, False):
            out = gaussian_te.compute(x, np.arange(0, 40, 3), [], segments=[0, 120], history=2,
                                      segment_standardize=standardize)
            results[(block, standardize)] = [np.asarray(out[k]) for k in ('te_bits', 'partial_correlation', 'p_value')]
    for standardize in (True, False):
        for block in (7, 256):
            for a, b in zip(results[(1, standardize)], results[(block, standardize)]):
                assert np.array_equal(a, b), (block, standardize)


_CPU_CGROUP_SCRIPT = r"""
import gc, hashlib, json, sys
import numpy as np, torch
import tenex as tnx
from tenex import gaussian_te
from tenex._memory_plan import MemoryRefusal

n, T, s = (int(v) for v in sys.argv[1:4])
rng = np.random.default_rng(6)
x = rng.normal(size=(n, T)).astype(np.float32)
names = np.array([f"g{i}" for i in range(n)])
estimator = tnx.GaussianTE(outputs=("te", "p_values"))
native = []                                         # the native computes on the data (not the small input of the runtime)
real_module = gaussian_te._module
class Counted:
    def __init__(self, module):
        self.module = module
    def __getattr__(self, name):
        return getattr(self.module, name)
    def compute(self, data, *args, **kwargs):
        if data.shape[0] == n:
            native.append(kwargs.get("target_block", args[10] if len(args) > 10 else None))
        return self.module.compute(data, *args, **kwargs)
gaussian_te._module = lambda gpu=False, *a, **k: real_module(gpu, *a, **k) if gpu else Counted(real_module(gpu))
real_initialize = gaussian_te.initialize_route
def initialize(*args, **kwargs):
    real_initialize(*args, **kwargs)
    print("runtime ready", flush=True)
gaussian_te.initialize_route = initialize
expr = tnx.ExpressionData(x, variable_names=names, sources=None if s == n else names[:s])
gc.collect()
out = {"current": cgroup_current()}
try:
    scores = estimator(expr, device="cpu")
    out["outcome"] = "ran"
    out["bits"] = [hashlib.sha256(np.ascontiguousarray(v.cpu().numpy()).tobytes()).hexdigest()[:16]
                   for v in (scores.matrix, scores.p_values)]
    out["block"] = native[-1]
except MemoryRefusal as error:
    out["outcome"] = "refused after work" if native else "refused before work"
    out["text"] = str(error)[:300]
print(json.dumps(out))
"""


@pytest.mark.slow
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
@pytest.mark.parametrize("n,T,s", [(400, 300, 400), (300, 2000, 300), (500, 300, 40)])
def test_cpu_route_refuses_before_work_or_runs_in_a_cgroup(n, T, s):
    """GaussianTE on the CPU in fresh processes in cgroups whose memory limits lie from 1 MiB to 256 MiB above the
    memory of the process before the call: once the runtime of the route is initialized (its imports and the first use
    of its extensions, before its checks; a cgroup that cannot hold even that ends the process there, before any
    check, as an import that does not fit), the call refuses before its native compute or runs with the bits of a run
    without a limit and its blocks of targets as large as the cgroup holds; it never refuses after its work and is
    never ended by the out-of-memory killer after its runtime is ready (the cgroup counts every page exactly)."""
    import json
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)

    def run(limit):
        done = child_hooks.run_in_scope(_CPU_CGROUP_SCRIPT, n, T, s, memory_max=limit, timeout=600)
        last = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
        return done, (json.loads(last) if last.startswith("{") else {})

    done, reference = run(None)
    assert done.returncode == 0 and reference["outcome"] == "ran", done.stderr[-3000:]
    outcomes = {}
    for mib in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 192, 256):
        done, out = run(reference["current"] + (mib << 20))
        ready = "runtime ready" in done.stdout
        outcomes[mib] = out.get("outcome", "killed before the runtime" if not ready else "killed")
        assert not (child_hooks.killed(done.returncode) and ready), (mib, done.stdout[-500:])
        if not child_hooks.killed(done.returncode):
            assert done.returncode == 0, (mib, done.stderr[-3000:])
            assert out["outcome"] in ("ran", "refused before work"), (mib, out)
            assert out["outcome"] != "ran" or out["bits"] == reference["bits"], (mib, out)
    assert outcomes[256] == "ran", outcomes
    assert "refused before work" in outcomes.values(), outcomes
