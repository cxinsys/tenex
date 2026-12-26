"""Metal histogram strategies. Host bins in, synchronous float32 scores out."""
from abc import abstractmethod
from functools import lru_cache
from pathlib import Path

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
        program = _shader(method, int(b_max), self.group, rows)
        return self._dispatch(getattr(program, method), src, n, length, lag, rows, extra,
                              int(b_max), offset, count, pairs)

    def _dispatch(self, launch, src, n, length, lag, rows, extra, b, offset, count, pairs):
        output = np.empty(count, dtype=np.float32)
        # Bound the dispatch grid and temporary output independently of n².
        chunk = 1 << 18
        scratch = torch.empty(min(count, chunk), device='mps', dtype=torch.float32)
        dummy = torch.zeros(2, device='mps', dtype=torch.int32)
        for start in range(0, count, chunk):
            size = min(count - start, chunk)
            indices = dummy if pairs is None else pairs[start:start+size].to(
                device='mps', dtype=torch.int32).contiguous()
            launch(scratch, src, indices, n, length, lag, offset + start if pairs is None else 0,
                   int(pairs is not None), *extra, threads=size * self.group, group_size=self.group)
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
        if not rows and b <= 64:
            # Map each target's occupied (future, past) keys in ascending
            # order to dense rows. Keep the inverse for the host reducer.
            arr = x.numpy()
            keys = arr[:, lag:].astype(np.int32) * b + arr[:, :-lag]
            occupied = [np.unique(row) for row in keys]
            width = max(map(len, occupied))
            if width * b <= capacity:
                rows = width * b
                inverse = np.zeros((len(x), width), dtype=np.int32)
                ids = np.empty_like(keys, dtype=np.int16)
                for i, states in enumerate(occupied):
                    inverse[i, :len(states)] = states
                    ids[i] = np.searchsorted(states, keys[i])
                extra = (torch.from_numpy(ids).to("mps"), torch.from_numpy(inverse).to("mps"))
        return "exact_counts", x.to("mps", torch.int16).contiguous(), x.shape[1], lag, rows, extra

    def _dispatch(self, launch, src, n, length, lag, rows, extra, b, offset, count, pairs):
        from tenex._cpu_math import cpu_math
        from tenex.kernels.cpu_kernel import _load_module
        reduce_counts = _load_module().reduce_joint_counts
        samples = length - lag
        stride = 1 + 2*min(samples, rows) if rows else samples
        # Bound dispatches independently of the number of variable pairs.
        chunk = min(count, max(1, (1 << 23) // stride))
        output = np.empty(count, dtype=np.float32)
        dummy = torch.zeros(2, device="mps", dtype=torch.int32)
        for start in range(0, count, chunk):
            size = min(count - start, chunk)
            indices = dummy if pairs is None else pairs[start:start+size].to(
                device="mps", dtype=torch.int32).contiguous()
            records = torch.empty((size, stride), dtype=torch.int32, device="mps")
            launch(records, src, indices, n, length, lag, offset+start if pairs is None else 0,
                   int(pairs is not None), stride, *extra, threads=size*self.group, group_size=self.group)
            if rows:
                counts = records.cpu()
            else:
                # MPS integer sort can round keys above 2**24. Sort the bits
                # encoded by exact_counts.metal and undo the bias on the host.
                ordered = records.view(torch.float32).sort(dim=1).values
                counts = ordered.cpu().view(torch.int32).sub_(1 << 23)
            output[start:start+size] = reduce_counts(counts, b, samples, not rows,
                                                     cpu_math() != "fixed").numpy()
        return output


class MetalHistogramKernel(MetalKernel):
    name = "Metal-Histogram"
    method = "histogram"
    group = 128

    def _input(self, x, lag, b):
        # Plan before dispatch. When a dense histogram needs multiple passes,
        # test whether only the occupied target transitions fit in one pass.
        length = x.shape[1] - lag
        if (b * (b + 1)**2 > 8192 and length * max(b, len(x)) < 2**31):
            arr = x.numpy()
            hist = np.empty((len(arr), b*b), dtype=np.int32)
            for i, row in enumerate(arr):
                keys = row[lag:].astype(np.int32) * b + row[:-lag]
                hist[i] = np.bincount(keys, minlength=b*b)
            active = np.count_nonzero(hist, axis=1)
            rows = int(active.max())
            past = hist.reshape(len(x), b, b).sum(axis=1)
            omitted = past.max(axis=1)
            if (rows*b + b*b + self.group//32 <= 8192 and omitted.mean() >= length / 2):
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
        return self.method, torch.from_numpy(bits.view(np.int32)).to('mps'), x.shape[1] - lag, 0, 0, ()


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
