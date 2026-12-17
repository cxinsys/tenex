"""The steps of the exact filter of the Gaussian pairs with |r| = 1 (gaussian_te_degenerate) that are kernels of the
module on a GPU give the integers of the PyTorch steps they replace and take no device memory beyond their results:
the projections and the constant flags of the variables from the CSR by variable (_csr_projections, the kernel
degenerate_csr_projections) and the projections of the parts of the surrogate filter (_Run._project_piece, the kernel
of _modp_product). GaussianTE on sparse input and the Gaussian surrogate test, with pairs of |r| = 1, give the bits of
the PyTorch steps."""
import numpy as np
import pytest
import torch

from tenex import gaussian_te
from tenex import gaussian_te_degenerate as D
from tenex.inference import gaussian_surrogate as gs
from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine

CUDA = torch.cuda.is_available()
GPU = pytest.mark.skipif(not CUDA, reason="needs CUDA")
pytestmark = pytest.mark.filterwarnings("ignore:n_surrogates=[0-9]+ is few for:UserWarning")


# ---------------------------------------------------------------- the PyTorch steps
def reference_piece(proj, res, deltas, c0, acc):
    """_Run._project_piece with the float64 products of PyTorch: for each segment, prime and part of at most 2^18
    samples, the projection rows of every delta placed at the columns of their samples (float64), the product of the
    residues (as float64) and those rows (exact: below 2^53), its int64 copy added to acc mod p."""
    smp = proj.samples
    width = int(res[0].shape[1])
    c1 = c0 + width
    nd, m = len(deltas), proj.m
    several = len(proj.groups) > 1
    for g in range(len(smp.starts)):
        count = int(smp.counts[g])
        if count == 0:
            continue
        firsts = [int(smp.starts[g]) + smp.lead + int(delta) for delta in deltas]
        lo, hi = max(c0, min(firsts)), min(c1, max(firsts) + count)
        gi = g if several else 0
        for a in range(lo, hi, 1 << 18):
            b = min(hi, a + (1 << 18))
            for pi, p in enumerate(D.PRIMES):
                placed = torch.zeros((b - a, nd * m), dtype=torch.float64, device=proj.device)
                for di, t0 in enumerate(firsts):
                    u0, u1 = max(a, t0), min(b, t0 + count)
                    if u0 < u1:
                        k0 = int(smp.offsets[g]) + u0 - t0
                        placed[u0 - a:u1 - a, di * m:(di + 1) * m] = \
                            proj.R[pi][:, k0:k0 + u1 - u0].t().to(torch.float64)
                r = res[pi][:, a - c0:b - c0]
                block = (r if r.dtype == torch.float64 else r.to(torch.float64)) @ placed
                acc[pi][:, gi] = (acc[pi][:, gi] + block.to(torch.int64).reshape(-1, nd, m)) % p
                del placed, block


def entries_csr(proj, csr, deltas, chunk=None):
    """_csr_projections through the PyTorch steps on the device of the CSR."""
    return D._csr_projections_entries(proj, csr, deltas, chunk)


# ---------------------------------------------------------------- CSR inputs
def rows_of_every_kind(rng, n_time, lead, dtype):
    """(rows x n_time) values with the rows the filter meets: no entry, one value at every time (positive or
    negative), one value at every time but one, every time but one, one entry at the first or the last time, one
    value at every time but a different value in the first `lead` times (constant at some deltas only), values of a
    wide range of exponents with subnormal ones, and sparse rows of random density (negative values and small
    integers among them)."""
    x = np.zeros((48, n_time))
    x[1] = 2.5
    x[2] = -0.75
    x[3] = 1.5
    x[3, n_time // 2] = 1.25
    x[4] = 3.0
    x[4, n_time // 2] = 0.0
    x[5, 0] = 4.0
    x[6, n_time - 1] = -4.0
    x[7] = 0.5
    x[7, :lead] = 7.0
    x[8] = rng.normal(size=n_time) * np.exp(rng.normal(scale=20.0, size=n_time))
    tiny = 1e-42 if dtype == np.float32 else 1e-310
    x[9] = rng.normal(size=n_time) * tiny
    x[9, ::3] = rng.normal(size=len(x[9, ::3]))
    for r in range(10, 48):
        density = rng.uniform(0.02, 0.6)
        keep = rng.random(n_time) < density
        values = rng.normal(size=n_time) if r % 3 else rng.integers(-3, 4, size=n_time).astype(float)
        x[r] = np.where(keep, values, 0.0)
    return x.astype(dtype)


def csr_of(x, index_dtype, shuffle_rows=(), rng=None):
    """The CSR by variable of x (int64 ptr, index_dtype times, values of x), with the entries of the rows
    shuffle_rows in a random order (the steps do not need the times of a row in order)."""
    ptr = [0]
    idx, val = [], []
    for r, row in enumerate(x):
        t = np.flatnonzero(row)
        if r in shuffle_rows:
            t = rng.permutation(t)
        idx.append(t)
        val.append(row[t])
        ptr.append(ptr[-1] + len(t))
    return (torch.tensor(ptr, dtype=torch.int64), torch.from_numpy(np.concatenate(idx)).to(index_dtype),
            torch.from_numpy(np.concatenate(val)))


def on_device(csr, device, strided):
    """The CSR on device, its times and values as views of every second element of a buffer when strided."""
    ptr, idx, val = csr
    if not strided:
        return ptr.to(device), idx.to(device), val.to(device)
    out = []
    for t in (idx, val):
        buffer = torch.zeros(2 * max(1, t.numel()), dtype=t.dtype, device=device)
        buffer[::2][:t.numel()] = t.to(device)
        out.append(buffer[::2][:t.numel()])
    return (ptr.to(device), *out)


def assert_same_projections(got, want, where):
    assert list(got) == list(want), where
    for d in want:
        assert len(got[d][0]) == len(want[d][0]) == len(D.PRIMES), where
        for a, b in zip(got[d][0], want[d][0]):
            assert a.shape == b.shape and a.dtype == b.dtype == torch.int64, (where, d)
            assert torch.equal(a.cpu(), b.cpu()), (where, d)
        assert got[d][1].shape == want[d][1].shape and got[d][1].dtype == want[d][1].dtype == torch.bool, (where, d)
        assert torch.equal(got[d][1].cpu(), want[d][1].cpu()), (where, d)


# (segment starts, time points, tau, lead, projection rows, deltas): one segment; four segments of the pooled samples,
# one of them without a sample; 320 columns (two passes of the threads of a block); no sample at all
LAYOUTS = [(np.array([0]), 700, 1, 3, 7, [1, 0, -1, -2, -3]),
           (np.array([0, 150, 153, 420]), 700, 2, 4, 5, [2, 0, -1, -4]),
           (np.array([0]), 300, 1, 7, 40, [1, 0, -1, -2, -3, -4, -5, -7]),
           (np.array([0]), 6, 3, 4, 4, [3, 0, -1])]


@pytest.mark.cuda
@GPU
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("value_dtype", [np.float32, np.float64])
def test_the_csr_projections_of_the_kernel_are_those_of_the_pytorch_steps(value_dtype, index_dtype):
    """On a GPU the projections and the constant flags from the CSR (one kernel of the module) are the integers of
    the PyTorch steps on the GPU (every entry at once and in chunks) and on the CPU, for every kind of row, int32 and
    int64 times, float32 and float64 values, contiguous and strided entries, and the layouts of LAYOUTS; the call
    takes no device memory beyond its results."""
    dev = torch.device("cuda", 0)
    D.prepare(dev)
    rng = np.random.default_rng(41 if value_dtype == np.float32 else 42)
    flags = set()
    for li, (starts, n_time, tau, lead, m, deltas) in enumerate(LAYOUTS):
        x = rows_of_every_kind(rng, n_time, lead, value_dtype)
        csr_cpu = csr_of(x, index_dtype, shuffle_rows=(8, 20), rng=rng)
        cpu = D.Projector(starts, n_time, tau, lead, m, False, torch.device("cpu"))
        gpu = D.Projector(starts, n_time, tau, lead, m, False, dev)
        want_cpu = D._csr_projections(cpu, csr_cpu, deltas)
        for strided in (False, True):
            csr = on_device(csr_cpu, dev, strided)
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
            got = D._csr_projections(gpu, csr, deltas)
            torch.cuda.synchronize(dev)
            results = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                       for d in got for t in (*got[d][0], got[d][1])}
            extra = torch.cuda.max_memory_allocated(dev) - base - sum(results.values())
            assert extra <= 4096, (li, strided, extra)
            where = (li, strided)
            assert_same_projections(got, want_cpu, where)
            for chunk in (None, 97):
                assert_same_projections(got, entries_csr(gpu, csr, deltas, chunk), where + (chunk,))
            for d in deltas:
                flags.update(got[d][1].cpu().tolist())
            if gpu.samples.n:
                assert any(bool(got[d][0][0].any()) for d in deltas), where
    assert flags == {False, True}


@pytest.mark.cuda
@GPU
@pytest.mark.parametrize("by_segment", [False, True])
def test_the_surrogate_projection_pieces_are_those_of_the_float64_products(by_segment):
    """The projections of a part of the surrogate filter (_Run._project_piece: one kernel of the module for each
    segment and prime) add to the projections the integers of the float64 products of PyTorch, for residues of int32
    (as the filter makes them), int64 and float64 and strided views, parts of the columns that cross the segments or
    lie within one, several deltas, one group or one group for each segment, and projections that are row views of a
    larger tensor (the parts of the shifts); the part takes no device memory beyond the placed projection rows and the
    int64 copy of the residues of a prime (no tensor of the rows)."""
    dev = torch.device("cuda", 0)
    D.prepare(dev)
    rng = np.random.default_rng(51 + int(by_segment))
    starts, T, tau, lead, m = np.array([0, 90, 95, 260]), 400, 1, 3, 6
    proj = D.Projector(starts, T, tau, lead, m, by_segment, dev)
    G = len(proj.groups)
    rows = 29
    x = rng.normal(size=(rows, T)).astype(np.float32)
    x[:, ::5] = 0.0
    x[3] = 0.0
    base_res = [r.to(torch.int32) for r in D.residue_rows(torch.from_numpy(x).to(dev))]
    kinds = {"int32": base_res, "int64": [r.to(torch.int64) for r in base_res],
             "float64": [r.to(torch.float64) for r in base_res],
             "strided": [torch.cat([r, r], dim=1)[:, ::2] for r in base_res]}
    checked = 0
    for deltas in ([-1, 0, 1], [-3], [1, -2, 0, -1]):
        nd = len(deltas)
        for kind, res in kinds.items():
            for c0, c1 in ((0, T), (0, 137), (137, 300), (300, T), (93, 94), (260, 262)):
                start = [torch.from_numpy(rng.integers(0, p, size=(2 * rows, G, nd, m))).to(dev) for p in D.PRIMES]
                old = [a.clone() for a in start]
                new = [a.clone() for a in start]
                part = [r[:, c0:c1] for r in res]
                reference_piece(proj, part, deltas, c0, [a[rows:] for a in old])
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                held = torch.cuda.memory_allocated(dev)
                gs._Run._project_piece(proj, part, deltas, c0, [a[rows:] for a in new])
                torch.cuda.synchronize(dev)
                extra = torch.cuda.max_memory_allocated(dev) - held
                # (the columns of the part that the samples of a segment read at some delta, the most of a segment)
                width = max([min(c1, int(s) + lead + max(deltas) + int(n)) - max(c0, int(s) + lead + min(deltas))
                             for s, n in zip(proj.samples.starts, proj.samples.counts) if n] + [0])
                bound = 8 * width * nd * m + (0 if kind == "int64" else 8 * rows * width) + 1024
                assert extra <= bound, (deltas, kind, c0, c1, extra, bound)
                for a, b, s in zip(new, old, start):
                    assert torch.equal(a, b), (deltas, kind, c0, c1)
                    assert torch.equal(a[:rows], s[:rows]), (deltas, kind, c0, c1)
                checked += int(not all(torch.equal(a, s) for a, s in zip(new, start)))
    assert checked > 0


# ---------------------------------------------------------------- GaussianTE from the CSR of the sparse route
def sparse_with_pairs_of_r_one(tau, lag, seed=5, n=240, n_time=6000, dense=10):
    """Counts-like data (most rows sparse, `dense` rows dense) with pairs of |r| = 1 at tau and the source lag lag:
    target 51 nonzero in one cell and source 50 in the cell that the lag reads for its future, target 40 the copy of
    source 41 that the lag reads (x40(t + tau) = x41(t - lag)), and target 45 the sum of its own value and of source
    46 (x45(t + tau) = x45(t) + x46(t - lag): its future in the span of its own lag and the source, not of either)."""
    rng = np.random.default_rng(seed)
    rate = rng.gamma(0.3, 1.0, size=n)[:, None] * (rng.random((n, n_time)) < 0.01)
    x = np.log1p(rng.poisson(rate * 5.0)).astype(np.float32)
    x[:dense] = rng.normal(size=(dense, n_time)).astype(np.float32) * 0.5 + 1.0
    x[dense:dense + 5, ::7] += 0.25
    x[50] = 0.0
    x[51] = 0.0
    x[51, 301] = 0.5
    x[50, 301 - tau - lag] = 1.25
    x[41] = 0.0
    x[41, rng.choice(n_time, 40, replace=False)] = rng.integers(1, 6, size=40)
    x[40] = 0.0
    x[40, tau + lag:] = x[41, :n_time - tau - lag]
    x[46] = 0.0
    x[46, rng.choice(n_time, 30, replace=False)] = rng.integers(1, 4, size=30)
    x[45] = 0.0
    for t in range(lag, n_time - tau):
        x[45, t + tau] = x[45, t] + x[46, t - lag]
    return x


SHAPES = ['h1', 'h3_cond1_chunks', 'lags_sample_major', 'raw_segments', 'two_conditions']


def shape_args(shape, x):
    rng = np.random.default_rng(2)
    n_time = x.shape[1]
    c2 = np.vstack([np.log1p(np.abs(x).sum(0)), rng.normal(size=n_time)])
    return {'h1': dict(),
            'h3_cond1_chunks': dict(history=3, history_step=2, conditions=c2[:1]),
            'lags_sample_major': dict(source_lags=(0, 2), tau=2),
            'raw_segments': dict(segments=np.array([0, 900, 2500, 4100]), segment_standardize=False, history=2),
            'two_conditions': dict(conditions=c2)}[shape]


@pytest.mark.cuda
@GPU
@pytest.mark.parametrize("shape", SHAPES)
def test_gaussian_te_from_the_device_csr_has_the_bits_of_the_pytorch_steps(monkeypatch, shape):
    """GaussianTE on sparse input whose exact filter reads the CSR that the sparse route keeps on the GPU: with the
    projections of the kernel the call finds the pairs with |r| = 1 (the filter passes the same candidates) and gives
    the TE, the partial correlations and the p-values of the PyTorch steps, for every shape of the call."""
    tau = 2 if shape == 'lags_sample_major' else 1
    x = sparse_with_pairs_of_r_one(tau, 0)
    kw = shape_args(shape, x)
    sample_major = shape == 'lags_sample_major'
    data = np.ascontiguousarray(x.T) if sample_major else x
    if shape == 'h3_cond1_chunks':
        monkeypatch.setattr(gaussian_te, 'CHUNK_SAMPLES', 1700)
    D.prepare(torch.device("cuda", 0))          # (the first launches of the filter, before the steps are watched)
    real_candidates = D.candidates
    real_csr = D._csr_projections
    out, found, reads = {}, {}, {}
    for mode in ('kernel', 'pytorch'):
        calls, cands = [], []

        def csr_projections(proj, csr, deltas, chunk=None, mode=mode, calls=calls):
            calls.append(csr[2].device.type)
            return real_csr(proj, csr, deltas, chunk) if mode == 'kernel' else entries_csr(proj, csr, deltas, chunk)

        def candidates(*args, cands=cands, **kwargs):
            cands.append(real_candidates(*args, **kwargs))
            return cands[-1]
        monkeypatch.setattr(D, '_csr_projections', csr_projections)
        monkeypatch.setattr(D, 'candidates', candidates)
        out[mode] = gaussian_te.compute(data, np.arange(x.shape[0]), [0], sample_major=sample_major, **kw)
        found[mode], reads[mode] = cands, calls
        assert out[mode]['path_choice']['sparse']['dense_rows'] == 'device CSR', (shape, mode)
    assert reads['kernel'] == reads['pytorch'] == ['cuda'], shape
    assert out['kernel']['degenerate_pairs'] == out['pytorch']['degenerate_pairs'] >= 3, shape
    assert len(found['kernel']) == len(found['pytorch']) == 1
    for a, b in zip(found['kernel'][0], found['pytorch'][0]):
        np.testing.assert_array_equal(a, b)
    for key in ('te_bits', 'partial_correlation', 'p_value'):
        np.testing.assert_array_equal(out['kernel'][key], out['pytorch'][key], err_msg=f"{shape} {key}")
    assert np.isinf(out['kernel']['te_bits'][46, 45]), shape


# ---------------------------------------------------------------- the Gaussian surrogate test
def spike_data(seed, n_spikes=40, n_dense=10, T=120):
    """Variables nonzero in one cell each (3 i for variable i), whose shifted series give pairs of |r| = 1 in some
    surrogates (one series a cell before the other), and dense ones."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_spikes + n_dense, T), dtype=np.float32)
    for i in range(n_spikes):
        x[i, 3 * i] = 1.0 + 0.25 * i
    x[n_spikes:] = rng.normal(size=(n_dense, T))
    return x


def surrogate_network(x, **kw):
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    engine = _TransferEntropyEngine(x, names, devices=[0])
    return engine.infer_network('surrogate_test', density='gaussian', outputs=('edges', 'statistics'),
                                n_surrogates=12, seed=9, shuffle_method='circular', p_method='pooled', **kw)


@pytest.mark.cuda
@GPU
@pytest.mark.parametrize("case", ['shifted_targets', 'condition', 'segments', 'pooled_segments'])
def test_the_surrogate_filter_has_the_bits_of_the_float64_products(monkeypatch, case):
    """The Gaussian surrogate test with surrogate pairs of |r| = 1 (+inf in the store) gives the same filter hits, the
    same marks and the same network with the projections of the kernel as with the float64 products of PyTorch: shifted
    targets (no condition), a condition (the targets as they are), two standardized segments (a group for each) and
    two segments without standardization (one group of both)."""
    x = spike_data(3)
    rng = np.random.default_rng(4)
    kw = {'shifted_targets': {}, 'condition': dict(conditions=rng.normal(size=(1, x.shape[1]))),
          'segments': dict(segments=np.array([0, 60])),
          'pooled_segments': dict(segments=np.array([0, 60]), segment_standardize=False)}[case]
    surrogate_network(x, **kw)                  # (the first launches of the steps of a run, before they are watched)
    real_mask = D.pair_mask
    nets, hits = {}, {}
    for mode in ('kernel', 'float64'):
        found = []

        def pair_mask(*args, found=found, **kwargs):
            mask = real_mask(*args, **kwargs)
            found.append(torch.nonzero(mask).cpu())
            return mask
        monkeypatch.setattr(D, 'pair_mask', pair_mask)
        if mode == 'float64':
            monkeypatch.setattr(gs._Run, '_project_piece', staticmethod(reference_piece))
        nets[mode], hits[mode] = surrogate_network(x, **kw), found
    assert nets['kernel'].plan['shift_targets'] is (case != 'condition')
    assert nets['kernel'].plan['degenerate_surrogates'] == nets['float64'].plan['degenerate_surrogates'] > 0, case
    assert len(hits['kernel']) == len(hits['float64']) > 0
    for a, b in zip(hits['kernel'], hits['float64']):
        assert torch.equal(a, b), case
    for key in ('p_values', 'effective_te', 'mean_surrogate_te', 'std_surrogate_te'):
        np.testing.assert_array_equal(np.asarray(getattr(nets['kernel'], key)),
                                      np.asarray(getattr(nets['float64'], key)), err_msg=f"{case} {key}")
    np.testing.assert_array_equal(nets['kernel'].grn.pairs, nets['float64'].grn.pairs)
