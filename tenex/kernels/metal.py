"""Metal histogram strategies. Host bins in, synchronous float32 scores out."""
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from math import isqrt
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from tenex.kernels import TEKernel


@lru_cache(maxsize=64)
def _shader(method, bins, group, rows):
    source = Path(__file__).resolve().parents[1] / "csrc" / (method + ".metal")
    lib = torch.mps.compile_shader(f"#define B {bins}u\n#define ROWS {rows}u\n#define GROUP {group}u\n" + source.read_text())
    function = getattr(lib, method)
    if function.thread_execution_width != 32 or function.max_threads_per_threadgroup < group:
        raise RuntimeError("TENEX Metal requires 32-lane SIMD groups and a supported threadgroup size")
    return lib


_calibration = ContextVar("tenex_metal_calibration", default=None)


@contextmanager
def metal_groups(plan, *, calibrate=False):
    """Keep calibration local to the calling pipeline and thread."""
    token = _calibration.set((plan, calibrate))
    try:
        yield
    finally:
        _calibration.reset(token)


def _hot_cell(bins, b, observations):
    n, t, _ = bins.shape
    # Bound the sample to 64 x 128 states. Wider tables need longer runs
    # to amortize the extra SIMD reduction.
    minimum = 128 if b <= 5 else 768
    if observations < minimum:
        return 0
    probe = bins[::max(1, (n+63)//64), ::max(1, (t+127)//128), 0].numpy()
    return int(2*np.count_nonzero(probe) < probe.size)


def shared_histogram(bins, b, tau):
    """Use the native output layout for dense tables without overriding compact paths."""
    from tenex.kernels._loader import selected_aot

    n, t, k = bins.shape
    if b > 5 or bins.numel() >= 2**32 or t*k >= 2**31:
        return None
    native = selected_aot("te_cpu", ("compute", "compute_pairfree"))
    if native is None or not hasattr(native, "apple_histogram_scores"):
        return None
    rows = bins.reshape(n, -1)
    lag = tau*k
    hot = _hot_cell(bins, b, (t-tau)*k)
    root = str(Path(__file__).resolve().parents[1])

    def score(data, group):
        return native.apple_histogram_scores(data, lag, b, group, bool(hot), root)

    group = _histogram_group(rows, b, lag, hot, score)
    return score(rows, group).numpy()


def _histogram_group(src, b, lag, hot, native_score=None):
    n, length = src.shape
    observations = length - lag
    default = (32 if b <= 3 else 64) if b <= 5 and observations <= 2048 else 128
    context = _calibration.get()
    if context is None:
        return default
    plan, calibrate = context
    key = (b, n, length, lag, hot)
    if key in plan or not calibrate or b > 16 or n < 64:
        return plan.get(key, default)
    # Warm up and time the same backend that the plan will execute.
    count = min(n * (n - 1), 32768, max(1024, (1 << 25) // observations))
    if native_score is not None:
        sample = src[:min(n, isqrt(count)+1)]

        def probe(group):
            return native_score(sample, group)
    else:
        args = (torch.empty(count, device="mps"), src, torch.zeros(2, device="mps", dtype=torch.int32),
                n, length, lag, 0, 0)

        def probe(group):
            fn = _shader("histogram", b, group, hot).histogram
            fn(*args, threads=count*group, group_size=group)
            return args[0].cpu()

    times = {}
    for group in (128, 32, 64, 256):
        actual = probe(group)
        if group == 128:
            ref = actual
        elif not torch.allclose(actual, ref, rtol=1e-5, atol=1e-6):
            continue
        times[group] = []
    order = list(times)
    for _ in range(3):
        for g in order:
            start = perf_counter()
            probe(g)
            times[g].append(perf_counter() - start)
        order = order[1:] + order[:1]
    plan[key] = min(times, key=lambda g: median(times[g]))
    return plan[key]


def _adaptive_histogram(src, sizes, b, lag, hot):
    n, length = src.shape
    small = sizes.numpy() <= 4
    m = int(small.sum())
    if 4*m < 3*n:
        return None
    # O(n) metadata instead of materializing an O(n²) pair list.
    layout = np.empty((n, 2), dtype=np.int32)
    layout[:, 0] = np.concatenate((np.flatnonzero(small), np.flatnonzero(~small)))
    layout[:, 1] = m
    layout = torch.from_numpy(layout).to("mps")
    out = torch.empty(n*(n-1), device="mps", dtype=torch.float32)
    for mode, bins, count in ((2, 4, m*m), (3, b, n*n-m*m)):
        if not count:
            continue
        group = _histogram_group(src, bins, lag, hot) if mode == 3 else (64 if length-lag <= 2048 else 128)
        fn = _shader("histogram", bins, group, hot | 2).histogram
        for start in range(0, count, 1 << 18):
            size = min(count-start, 1 << 18)
            fn(out, src, layout, n, length, lag, start, mode, threads=size*group, group_size=group)
    return out.cpu().numpy()


class MetalKernel(TEKernel):
    @property
    def supports_pairfree(self):
        return True

    @property
    def auto_selectable(self):
        # The legacy boolean selector only represents CPU and CUDA.
        return False

    def supports(self, b_max, on_cuda, smem_optin, smem_bytes, n_per_var, source_filter):
        return False

    def accepts_bins(self, b_max):
        return 1 <= b_max <= 64

    @abstractmethod
    def _input(self, x, lag, b):
        """Prepare device storage and the shader's time and lag arguments."""

    def compute_single_gpu(self, bin_arrs, pairs, b_max, n_per_var, tau, batch_size, device, **kwargs):
        if (pairs.device.type != 'cpu' or pairs.dtype != torch.int64 or
                pairs.ndim != 2 or pairs.shape[1] != 2):
            raise ValueError("Metal requires a CPU int64 matrix of (target, source) pairs")
        if pairs.numel() and (pairs.min() < 0 or pairs.max() >= len(bin_arrs)):
            raise ValueError("Metal pair index outside input")
        return self._run(bin_arrs, b_max, n_per_var, tau, 0, len(pairs), pairs)

    def compute_pairfree(self, bin_arrs, n_vars, b_max, n_per_var, tau, device,
                         pair_offset=0, n_pairs_local=-1, **kwargs):
        if n_vars != len(bin_arrs):
            raise ValueError("Metal variable count does not match bins")
        total = n_vars * (n_vars - 1)
        count = total - pair_offset if n_pairs_local == -1 else n_pairs_local
        if pair_offset < 0 or count < 0 or pair_offset + count > total:
            raise ValueError("Invalid Metal pair range")
        return self._run(bin_arrs, b_max, n_per_var, tau, pair_offset, count, None)

    def _run(self, bins, b_max, sizes, tau, offset, count, pairs):
        n, t, components = bins.shape
        integers = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
        if (not self.accepts_bins(b_max) or n < 2 or not 1 <= tau < t or components < 1
                or bins.device.type != 'cpu' or bins.dtype not in integers
                or sizes.dtype not in integers or sizes.shape != (n,)
                or sizes.device.type != 'cpu' or sizes.min() < 1 or sizes.max() > b_max):
            raise ValueError("Invalid Metal histogram input or lag")
        # PyTorch passes scalar shader arguments as signed int32. The shaders
        # use uint32 for linear addresses and int32-compatible sample counts.
        if bins.numel() >= 2**32 or offset + count >= 2**31 or t * components >= 2**31:
            raise ValueError("Metal index or histogram count exceeds its 32-bit range")
        if bins.min() < 0 or (bins.amax(dim=(1, 2)).long() >= sizes.long()).any():
            raise ValueError("Metal bin value outside the declared range")
        if not count:
            return np.empty(0, dtype=np.float32)
        # Flatten components in time order. The lag in this layout is tau * K.
        method, src, length, lag, rows, extra = self._input(
            bins.reshape(n, -1), int(tau) * components, int(b_max))
        if method == "histogram":
            rows = _hot_cell(bins, b_max, length-lag)
            if (6 <= b_max <= 16 and 128 <= n <= 4096 and pairs is None and not offset
                    and count == n*(n-1)):
                adaptive = _adaptive_histogram(src, sizes, int(b_max), lag, rows)
                if adaptive is not None:
                    return adaptive
            group = _histogram_group(src, int(b_max), lag, rows)
        else:
            group = self._group_size(rows)
        program = _shader(method, int(b_max), group, rows)
        return self._dispatch(getattr(program, method), src, n, length, lag, rows, extra,
                              int(b_max), offset, count, pairs, group)

    def _group_size(self, rows):
        return self.group

    def _dispatch(self, launch, src, n, length, lag, rows, extra, b, offset, count, pairs, group):
        output = np.empty(count, dtype=np.float32)
        # Bound the dispatch grid and temporary output independently of n².
        # Use larger output tiles for the one-thread-per-pair binary shader.
        individual = self.method == "binary" and rows == 1
        chunk = 1 << (22 if individual else 18)
        scratch = torch.empty(min(count, chunk), device='mps', dtype=torch.float32)
        dummy = torch.zeros(2, device='mps', dtype=torch.int32)
        for start in range(0, count, chunk):
            size = min(count - start, chunk)
            indices = dummy if pairs is None else pairs[start:start+size].to(
                device='mps', dtype=torch.int32).contiguous()
            launch(scratch, src, indices, n, length, lag, offset + start if pairs is None else 0,
                   int(pairs is not None), *extra, threads=size if individual else size * group,
                   group_size=min(size, group) if individual else group)
            output[start:start+size] = scratch[:size].cpu().numpy()
        return output


class MetalExactKernel(MetalKernel):
    """GPU joint histograms or sorted keys, host correctly rounded log2."""
    name = "Metal-Exact"
    group = 128

    def accepts_bins(self, b_max):
        return 1 <= b_max <= 1024

    def _input(self, x, lag, b):
        # The dense table and four prefix counts share 32 KiB.
        cells = b**3
        capacity = 8192 - self.group // 32
        rows = cells if cells <= capacity else 0
        extra = ()
        if b <= 64 and (not rows or (b >= 6 and len(x) >= 256)):
            # Map each target's occupied (future, past) keys in ascending
            # order to dense rows. Keep the inverse for the host reducer.
            arr = x.numpy()
            keys = arr[:, lag:].astype(np.int32) * b + arr[:, :-lag]
            occupied = [np.unique(row) for row in keys]
            width = max(map(len, occupied))
            if width * b <= capacity and (not rows or 2 * width <= b*b):
                rows = width * b
                inverse = np.zeros((len(x), width), dtype=np.int32)
                ids = np.empty_like(keys, dtype=np.int16)
                for i, states in enumerate(occupied):
                    inverse[i, :len(states)] = states
                    ids[i] = np.searchsorted(states, keys[i])
                extra = (torch.from_numpy(ids).to("mps"), torch.from_numpy(inverse).to("mps"))
        return "exact_counts", x.to("mps", torch.int16).contiguous(), x.shape[1], lag, rows, extra

    def _dispatch(self, launch, src, n, length, lag, rows, extra, b, offset, count, pairs, group):
        from tenex._cpu_math import cpu_math
        from tenex.kernels.cpu_kernel import _load_module
        reduce_counts = _load_module().reduce_joint_counts
        samples = length - lag
        stride = 1 + 2*min(samples, rows) if rows else samples
        # Bound dispatches independently of the number of variable pairs.
        chunk = min(count, max(1, (1 << 23) // stride))
        output = np.empty(count, dtype=np.float32)
        dummy = torch.zeros(2, device="mps", dtype=torch.int32)
        libm = cpu_math() != "fixed"

        def finish(records, start):
            output[start:start+len(records)] = reduce_counts(records, b, samples, not rows, libm).numpy()

        # Overlap GPU counting with host reduction, keeping at most one
        # previous chunk in flight. The caller owns all MPS operations.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = None
            for start in range(0, count, chunk):
                size = min(count - start, chunk)
                indices = dummy if pairs is None else pairs[start:start+size].to(
                    device="mps", dtype=torch.int32).contiguous()
                records = torch.empty((size, stride), dtype=torch.int32, device="mps")
                launch(records, src, indices, n, length, lag, offset+start if pairs is None else 0,
                       int(pairs is not None), stride, *extra, threads=size*self.group, group_size=self.group)
                if rows:
                    records = records.cpu()
                else:
                    # MPS integer sort can round keys above 2**24. Sort the bits
                    # encoded by exact_counts.metal and undo the bias on the host.
                    ordered = records.view(torch.float32).sort(dim=1).values
                    records = ordered.cpu().view(torch.int32).sub_(1 << 23)
                    del ordered
                if pending is not None:
                    pending.result()
                if start + size < count:
                    pending = pool.submit(finish, records, start)
                else:
                    finish(records, start)
        return output


class MetalHistogramKernel(MetalKernel):
    name = "Metal-Histogram"
    method = "histogram"
    group = 128

    def _group_size(self, rows):
        return 64 if 0 < rows <= 64 else self.group

    def _input(self, x, lag, b):
        # Sparse short histories can benefit from compact histograms even
        # when the entire dense cube would fit in threadgroup memory.
        length = x.shape[1] - lag
        large = b * (b + 1)**2 > 8192
        sparse_candidate = b >= 6 and len(x) >= 256 and length >= 64
        if (large or sparse_candidate) and length * max(b, len(x)) < 2**31:
            arr = x.numpy()
            hist = np.empty((len(arr), b*b), dtype=np.int32)
            for i, row in enumerate(arr):
                keys = row[lag:].astype(np.int32) * b + row[:-lag]
                hist[i] = np.bincount(keys, minlength=b*b)
            active = np.count_nonzero(hist, axis=1)
            rows = int(active.max())
            past = hist.reshape(len(x), b, b).sum(axis=1)
            omitted = past.max(axis=1)
            if (rows*b + b*b + self.group//32 <= 8192 and omitted.mean() >= length / 2
                    and (large or rows * 2 <= b*b)):
                return self._compact(arr, lag, b, hist, past, rows, active, omitted)
        return self.method, x.to(device='mps', dtype=torch.int8).contiguous(), x.shape[1], lag, 0, ()

    @staticmethod
    def _compact(arr, lag, b, hist, past, rows, active, omitted):
        n, length = len(arr), arr.shape[1] - lag
        # Per variable: occupied rows, mode, sample range, past totals,
        # transition totals and the past state of each transition.
        meta = np.zeros((n, 4 + b + 2*rows), dtype=np.int32)
        meta[:, 0] = active
        meta[:, 1] = past.argmax(axis=1)
        meta[:, 3] = np.cumsum(length - omitted)
        meta[1:, 2] = meta[:-1, 3]
        meta[:, 4:4+b] = past
        # Constant sources read no samples, but Metal still needs a buffer.
        samples = np.empty(max(1, int(meta[-1, 3])), dtype=np.int32)
        ids = np.empty((n, length), dtype=np.int16)
        for i, row in enumerate(arr):
            count, mode, start, end = meta[i, :4]
            occupied = np.flatnonzero(hist[i])
            meta[i, 4+b:4+b+count] = hist[i, occupied]
            meta[i, 4+b+rows:4+b+rows+count] = occupied % b
            lookup = np.zeros(b*b, dtype=np.int16)
            lookup[occupied] = np.arange(count)
            ids[i] = lookup[row[lag:].astype(np.int32) * b + row[:-lag]]
            q = np.flatnonzero(row[:-lag] != mode)
            samples[start:end] = q * b + row[q]

        def upload(array):
            return torch.from_numpy(array).to('mps')

        return 'compact', upload(ids), length, 0, rows, (upload(samples), upload(meta))


class MetalBinaryKernel(MetalKernel):
    name = "Metal-Binary"
    method = "binary"
    group = 32

    def accepts_bins(self, b_max):
        return b_max == 2

    def _input(self, x, lag, b):
        arr = x.numpy()
        bits = np.packbits(np.concatenate((arr[:, :-lag], arr[:, lag:])), axis=1)
        bits = np.pad(bits, ((0, 0), (0, -bits.shape[1] % 4)))
        words = bits.view(np.int32)
        # Adjacent lanes read adjacent source words at the same time index.
        individual = words.shape[1] <= 32
        if individual:
            words = np.ascontiguousarray(words.T)
        return self.method, torch.from_numpy(words).to('mps'), x.shape[1] - lag, 0, int(individual), ()


def count_states(codes, totals):
    """Count the exact joint states of one multivariate tile and add to host int64 totals."""
    pairs, samples = codes.shape
    states = totals.shape[1]
    group = 128
    if (codes.dtype != torch.uint8 or not codes.is_contiguous() or totals.shape[0] != pairs
            or not 1 <= states <= 256 or samples >= 2**31 or codes.max().item() >= states):
        raise ValueError("Invalid Metal joint state tile")
    program = _shader("joint_states", states, group, 0)
    step = min(2**22 // states, (2**32 - 1) // samples)
    for start in range(0, pairs, step):
        tile = codes[start:start+step].to("mps")
        result = torch.empty((len(tile), states), device="mps", dtype=torch.int32)
        program.joint_states(tile, result, samples, threads=len(tile)*group, group_size=group)
        totals[start:start+step].add_(result.cpu())
