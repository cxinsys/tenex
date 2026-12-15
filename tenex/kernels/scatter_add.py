"""
Core Transfer Entropy computation engine for TENEX.

Key innovation vs original FastTENET/MATE:
- Replace 4x torch.unique (O(N log N)) with scatter_add (O(N))
- All pairs in a batch are processed simultaneously in one GPU kernel
- No multiprocessing overhead; multi-GPU via thread-parallel dispatch
- Optional torch.compile for graph-level fusion

TE formula (Y -> X):
    TE = sum_{xt+1, xt, yt}  p(xt+1, xt, yt) * log2[ p(xt+1,xt,yt)*p(xt) / (p(xt+1,xt)*p(xt,yt)) ]

Probabilities are estimated empirically:
    p(xt+1, xt, yt) = count(xt+1, xt, yt) / N
where N = (T - tau) * K is the number of (time, kernel) observations per variable pair.
"""


import math
from typing import Optional

import numpy as np
import torch
from tenex._memory_plan import release_cache

from tenex._device_calls import carried


# ─────────────────────────────────────────────────────────────────────────────
# Batch TE  (scatter_add path)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_te_batch(
    bin_arrs: torch.Tensor,   # (n_vars, T, K) int32
    t_genes:  torch.Tensor,   # (batch,) int64
    s_genes:  torch.Tensor,   # (batch,) int64
    B:        int,            # global max-bin + 1
    tau:       int = 1,
) -> torch.Tensor:             # (batch,) float32
    """
    Core scatter_add-based TE computation for one batch of variable pairs.

    Memory-optimized: intermediates are freed eagerly via ``del`` and
    index / TE computations use in-place ops so that peak GPU memory
    equals exactly ``_peak_bytes_per_pair(B, T, K, tau) * batch``. The
    cached blocks of the allocator are released before the histogram and
    before the marginals, so that no block of an earlier step stays split
    under a later one: each step holds the segments of _batch_blocks.

    Memory: O(batch * max(N, B^3))   where N = (T-tau)*K
    Time  : O(batch * T * K)
    """
    device = bin_arrs.device
    batch  = t_genes.shape[0]
    T, K   = bin_arrs.shape[1], bin_arrs.shape[2]
    L      = T - tau
    N      = L * K
    B2, B3 = B * B, B * B * B

    # ── 0. Flush residual cache from prior batches ──────────────────────────
    if device.type == 'cuda':
        release_cache(device)

    # ── 1. Extract + compute flat index (in-place) ─────────────────────────
    # Peak: T*K*4 + 2*L*K*8  (target + two int64 slices)
    target = bin_arrs[t_genes]                          # (batch, T, K) int32
    xt1 = target[:, tau:,  :].to(torch.int64)            # (batch, L, K) int64
    xt  = target[:, :-tau, :].to(torch.int64)            # (batch, L, K) int64
    del target

    # In-place: xt1 = xt1*B^2 + xt*B  (no temporary allocations)
    xt1.mul_(B2)
    xt1.add_(xt.mul_(B))
    del xt

    source = bin_arrs[s_genes]                          # (batch, T, K) int32
    yt = source[:, :-tau, :].to(torch.int64)             # (batch, L, K) int64
    del source

    # In-place: xt1 = xt1 + yt + pair_offset
    xt1.add_(yt)
    del yt
    pair_off = torch.arange(batch, device=device, dtype=torch.int64)
    xt1.add_(pair_off.view(-1, 1, 1) * B3)
    idx = xt1.reshape(-1)                               # (batch*N,)
    del xt1
    # Live: idx only -- L*K*8 per pair
    if device.type == 'cuda':
        release_cache(device)       # (the blocks of step 2 are PyTorch tensors: the cache serves them, release_cache)

    # ── 2. Histogram via scatter_add ───────────────────────────────────────
    # Peak: N*8 + N*4 + B^3*4  (idx + ones + cnt3_flat)
    ones = torch.ones(batch * N, dtype=torch.int32, device=device)
    cnt3_flat = torch.zeros(batch * B3, dtype=torch.int32, device=device)
    cnt3_flat.scatter_add_(0, idx, ones)
    del idx, ones
    if device.type == 'cuda':
        release_cache(device)       # (the blocks of step 3 are PyTorch tensors: the cache serves them, release_cache)

    # ── 3. Marginals as exact integer sums, each rounded once to float32 ──
    # The sums are int32 like the counts (a sum of a pair is at most N, which the int32 counts hold already), so
    # they are exact and no int64 copy of the counts is made.
    c3i = cnt3_flat.view(batch, B, B, B)
    cnt2a = c3i.sum(dim=3, dtype=torch.int32).float()   # (batch, B, B) f32
    cnt2b = c3i.sum(dim=1, dtype=torch.int32).float()   # (batch, B, B) f32
    cnt1  = c3i.sum(dim=(1, 3), dtype=torch.int32).float()  # (batch, B)   f32
    c3f = c3i.float()                                   # (batch, B, B, B) f32
    del cnt3_flat, c3i

    # ── 4. TE formula ─────────────────────────────────────────────────────

    # TE = sum (c3/N) * log2( c3*c1 / (c2a*c2b) )
    # Peak: c3f + numer + denom + cnt2a + cnt2b = 3*B^3*4 + 2*B^2*4
    numer = c3f * cnt1[:, None, :, None]                # (batch, B, B, B) f32
    del cnt1
    denom = cnt2a[:, :, :, None] * cnt2b[:, None, :, :] # (batch, B, B, B) f32
    del cnt2a, cnt2b

    # In-place: ratio -> log2 -> multiply by c3f -> nan_to_num -> sum
    denom.clamp_(min=1)          # avoid div-by-zero
    numer.div_(denom)            # numer = c3*c1 / (c2a*c2b)
    del denom
    numer.log2_()                # numer = log2(ratio)
    numer.mul_(c3f)              # numer = c3f * log2(ratio)
    # When c3f=0: numer was 0, log2(0/x)=-inf, 0*(-inf)=NaN -> fix:
    numer.nan_to_num_(0.0)
    # Sum of the B^3 terms of each pair by halving in place: the upper half is added to the lower half until one
    # term is left. The order of the additions follows B only, so the value of a pair does not follow the batch
    # it is computed in (a reduction over the whole batch orders its additions by the batch shape).
    terms = numer.view(batch, B3)
    width = B3
    while width > 1:
        half = width // 2
        terms[:, :half].add_(terms[:, width - half:width])
        width -= half
    te = terms[:, 0].div(N)
    del terms, numer, c3f
    # A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
    return torch.where(te > 0, te, torch.zeros_like(te))


# ─────────────────────────────────────────────────────────────────────────────
# Precise memory estimation
# ─────────────────────────────────────────────────────────────────────────────

def _peak_bytes_per_pair(B: int, T: int, K: int, tau: int = 1) -> int:
    """
    Peak GPU *allocated* memory per variable pair in ``_compute_te_batch``.

    Tracks the maximum simultaneously-alive tensors at each phase:

    Phase 1 (Extract + index):
        target(int32) + xt1(int64) + xt(int64), before del target.
        => T*K*4 + 2*L*K*8

    Phase 2 (Histogram build):
        idx(int64) + ones(int32) + cnt3_flat(int32).
        => N*8 + N*4 + B^3*4  =  12*N + 4*B^3

    Phase 3 (Marginals and float conversion):
        cnt3_flat(int32) + c3f(f32) coexist before del cnt3_flat (the
        marginals are int32 sums of the counts: no int64 copy of them).
        => 2*B^3*4  =  8*B^3

    Phase 4 (Marginals + TE):
        c3f + numer + denom + cnt2a + cnt2b.
        => 3*B^3*4 + 2*B^2*4  =  12*B^3 + 8*B^2
    """
    L = T - tau
    N = L * K
    B2 = B * B
    B3 = B ** 3

    p_extract = T * K * 4 + 2 * L * K * 8    # target + xt1 + xt
    p_hist    = N * 12 + B3 * 4               # idx + ones + cnt3_flat
    p_conv    = 8 * B3                         # cnt3_flat + c3f
    p_te      = 12 * B3 + 8 * B2             # c3f + numer + denom + marginals

    return max(p_extract, p_hist, p_conv, p_te)


def _batch_blocks(B: int, T: int, K: int, tau: int = 1, batch: int = 1, item_bytes: int = 4) -> tuple:
    """The device blocks that ``_compute_te_batch`` holds at one time for a batch of ``batch`` pairs and bins of
    ``item_bytes`` bytes, at each of its peaks (the batch releases the cached blocks of the allocator after step 1
    and after step 2, so a step holds only these blocks; a block freed and taken again with the same size counts
    once, and the freed int32 sum and int32 cnt1 blocks of step 3 stay cached in step 4):

    1. target bins, xt1, xt (source and yt take the blocks of target and xt), the row offsets and their product
    2. idx, ones, cnt3
    3. cnt3, c3f, cnt2a, cnt2b and the int32 sum block, cnt1 and its int32 sum
    4. c3f, numer, denom, cnt2a, cnt2b, the int32 sum block, cnt1 and its int32 sum, the TE values
    """
    b = int(batch)
    L = int(T) - int(tau)
    N = L * int(K)
    B = int(B)
    rows, wide, small = int(T) * int(K) * int(item_bytes) * b, 8 * N * b, 8 * b
    counts, plane, line = 4 * B ** 3 * b, 4 * B * B * b, 4 * B * b
    return ((rows, wide, wide, small, small, small, small),
            (wide, 4 * N * b, counts, small, small, small),
            (counts, counts, plane, plane, plane, line, line, small, small, small),
            (counts, counts, counts, plane, plane, plane, line, line, small, small, small, 4 * b))


def _batch_reserved_bytes(B: int, T: int, K: int, tau: int = 1, batch: int = 1, item_bytes: int = 4,
                          held: tuple = (), device=None) -> int:
    """Device bytes of the segments of the PyTorch allocator that a batch of ``_compute_te_batch`` needs: the most
    over its steps (_batch_blocks) of tenex.kernels.reserved_bytes, which models the 2 MiB segments of its small pool,
    the shared 20 MiB segments of the blocks below 10 MiB and the 2 MiB rounding of the larger ones. ``held``: blocks
    allocated beside the batch (for example the bins of a gene block), whose segments the blocks of the batch share,
    counted with it; beside the held free blocks of CUDA device ``device`` (None: from an empty cache)."""
    from tenex.kernels import reserved_bytes
    return max(reserved_bytes(*held, *step, device=device) for step in _batch_blocks(B, T, K, tau, batch, item_bytes))


def _batch_within(B: int, T: int, K: int, tau: int, room: int, available: int, item_bytes: int = 4, device=None,
                  name: str = "Scatter-Add") -> int:
    """Pairs of one batch whose segments (_batch_reserved_bytes) fit ``room`` bytes: a multiple of 64 from 64 on,
    else as many as fit, at least one. A pair whose batch exceeds the ``available`` device bytes cannot run in any
    batch: ValueError before any work. The values of a pair do not depend on its batch."""
    def need(pairs):
        return _batch_reserved_bytes(B, T, K, tau, pairs, item_bytes, device=device)

    one = need(1)
    if one > available:
        from tenex._memory_plan import refusal
        raise refusal(f"one gene pair of the {name} kernel", one, available, device,
                      suffix="; coarsening=True (the default) or bin_max_fix bound the bins")
    if one > room:
        return 1
    low, high = 1, 2
    while need(high) <= room:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if need(middle) <= room:
            low = middle
        else:
            high = middle
    return (low // 64) * 64 if low >= 64 else low


# ─────────────────────────────────────────────────────────────────────────────
# Batch-size selection: heuristic (default) + runtime auto-tuning (optional)
# ─────────────────────────────────────────────────────────────────────────────

_L2_MULTIPLIER = 350  # optimal_working_set ~ 350 * L2_cache_size
_FALLBACK_VRAM_FRAC = 0.17  # when L2 size unavailable


def _heuristic_batch_size(
    B: int, T: int, K: int,
    device: torch.device,
    tau: int = 1,
    item_bytes: int = 4,
) -> int:
    """
    VRAM-aware default batch size (no measurement). It follows the free memory of the device; the value of a
    pair does not follow the batch it is computed in (see _compute_te_batch), so the batch changes the speed
    and the memory only.

    Two stages:
    1. L2-based throughput target (350x L2 cache size).
    2. Memory cap: the device memory available now (free memory and the unused cache of the PyTorch
       allocator), which the segments of a batch (_batch_reserved_bytes, bins of ``item_bytes`` bytes) must fit.

    Falls back to 17% of total VRAM when L2 size is unavailable.
    """
    from tenex._device_calls import hold_pending
    hold_pending()                  # a memory plan takes the pending GPUs of its call, before it frees the cache
    release_cache(device)
    free, total = torch.cuda.mem_get_info(device)

    # Stage 1: L2-based throughput target
    props = torch.cuda.get_device_properties(device)
    l2 = getattr(props, 'L2_cache_size', 0)
    if l2 > 0:
        target = _L2_MULTIPLIER * l2
    else:
        target = int(total * _FALLBACK_VRAM_FRAC)

    # Stage 2: the device memory available now (_batch_reserved_bytes holds every block of a batch)
    from tenex.kernels import available_device_bytes
    cap = available_device_bytes(device)
    budget = min(target, cap)

    return _batch_within(B, T, K, tau, budget, cap, item_bytes, device=device)


def _auto_batch_size(
    bin_arrs: torch.Tensor,
    B: int,
    tau: int = 1,
) -> int:
    """
    Choose batch_size that maximizes GPU throughput without OOM.

    Parameters
    ----------
    bin_arrs  : discretized data tensor (on GPU)
    B         : b_max (number of histogram bins per dimension)
    tau        : time delay

    For multi-GPU, each device selects its own batch size independently.
    """
    device = bin_arrs.device
    if not device.type.startswith('cuda'):
        return 2048

    T, K = bin_arrs.shape[1], bin_arrs.shape[2]
    return _heuristic_batch_size(B, T, K, device, tau, bin_arrs.element_size())


# ─────────────────────────────────────────────────────────────────────────────
# Public API: compute all pair TEs on one device
# ─────────────────────────────────────────────────────────────────────────────

def compute_te_scatter_add(
    bin_arrs: torch.Tensor,   # (n_vars, T, K) int32 -- already on device
    pairs:    torch.Tensor,   # (n_pairs, 2) int64    -- already on device
    n_bins:        int,
    tau:       int = 1,
    batch_size: Optional[int] = None,
) -> np.ndarray:              # (n_pairs,) float32
    """
    Compute Transfer Entropy for all variable pairs on one GPU device (scatter_add path).

    Uses a scatter_add-based histogram (O(N) per pair). No torch.unique overhead.
    Works for any n_bins (no SMEM size constraint).

    Parameters
    ----------
    bin_arrs   : discretized expression array (n_vars, T, K), int32 on GPU
    pairs      : (n_pairs, 2) -- column 0 = target, column 1 = source
    n_bins     : global max-bin + 1 (from preprocess.discretize)
    tau         : time delay (default 1)
    batch_size : pairs per GPU batch (auto-selected if None); the values do not follow it

    Returns
    -------
    entropies  : (n_pairs,) float32 numpy array
    """
    n_pairs = pairs.shape[0]
    if n_pairs == 0:
        return np.empty(0, dtype=np.float32)

    if batch_size is None:
        batch_size = _auto_batch_size(bin_arrs, n_bins, tau=tau)
    elif isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError(f"batch_size must be a positive integer or None; got {batch_size!r}")
    elif batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer or None; got {batch_size!r}")

    # The TE values of each batch go to the host as the batch is done, so that the device holds one batch.
    entropies = np.empty(n_pairs, dtype=np.float32)

    for beg in range(0, n_pairs, batch_size):
        end = min(beg + batch_size, n_pairs)
        batch_pairs = pairs[beg:end]

        te = _compute_te_batch(
            bin_arrs,
            batch_pairs[:, 0],
            batch_pairs[:, 1],
            n_bins, tau,
        )
        entropies[beg:end] = te.cpu().numpy()
        del te

    return entropies


# ─────────────────────────────────────────────────────────────────────────────
# Multi-GPU dispatcher
# ─────────────────────────────────────────────────────────────────────────────

def compute_te_scatter_add_multi_gpu(
    bin_arrs_cpu: torch.Tensor,   # (n_vars, T, K) int32 on CPU
    pairs_cpu:    np.ndarray,     # (n_pairs, 2) int32
    n_bins:            int,
    device_ids:   list,
    tau:           int = 1,
    batch_size:   Optional[int] = None,
) -> np.ndarray:
    """
    Distribute scatter_add TE computation across multiple GPUs (thread pool).

    Each GPU selects its own batch size (from its free memory), so
    heterogeneous GPU setups are handled correctly.

    Parameters
    ----------
    bin_arrs_cpu : discretized data on CPU (copied to each GPU)
    pairs_cpu    : all (target, source) pairs as numpy int32 array
    n_bins       : global max-bin + 1
    device_ids   : list of CUDA device indices, e.g. [0, 1, 2, 3]
    tau           : time delay
    batch_size   : batch size on each GPU (auto if None)
    """
    from tenex._worker_pool import ThreadPoolExecutor
    from concurrent.futures import as_completed

    from tenex.kernels import _try_pin

    n_gpus  = len(device_ids)
    n_pairs = len(pairs_cpu)
    if n_pairs == 0:
        return np.empty(0, dtype=np.float32)
    chunk   = math.ceil(n_pairs / n_gpus)

    # Pin CPU tensor for async H2D transfer
    bin_pinned = _try_pin(bin_arrs_cpu)

    results = [None] * n_gpus

    def _run(gpu_rank: int):
        dev_id = device_ids[gpu_rank]
        torch.cuda.set_device(dev_id)
        device = torch.device(f'cuda:{dev_id}')

        beg = gpu_rank * chunk
        end = min(beg + chunk, n_pairs)
        if beg >= n_pairs:
            return gpu_rank, np.empty(0, dtype=np.float32)

        # Async transfer from pinned memory
        arr = bin_pinned.to(device, non_blocking=True)

        bs = batch_size
        if bs is None:
            bs = _auto_batch_size(arr, n_bins, tau=tau)

        # The pairs of this GPU go to the device in chunks planned together with the batch (at most the pairs of
        # a chunk) from one reading of the memory available; a pair has the same value in any chunk and batch.
        from tenex.kernels import available_device_bytes
        from tenex.kernels import pair_chunk
        T, K = arr.shape[1], arr.shape[2]
        pairs_per_chunk = pair_chunk(
            end - beg, available_device_bytes(device),
            batch_bytes=lambda pairs: _batch_reserved_bytes(n_bins, T, K, tau, min(bs, pairs), arr.element_size(),
                                                            device=device), device=device)
        ents = np.empty(end - beg, dtype=np.float32)
        for start in range(beg, end, pairs_per_chunk):
            stop = min(start + pairs_per_chunk, end)
            p = torch.from_numpy(pairs_cpu[start:stop].astype(np.int64)).to(device)
            ents[start - beg:stop - beg] = compute_te_scatter_add(arr, p, n_bins, tau=tau, batch_size=bs)
            del p
        return gpu_rank, ents

    with ThreadPoolExecutor(max_workers=n_gpus) as pool:
        futures = [pool.submit(carried(_run), i) for i in range(n_gpus)]
        for fut in as_completed(futures):
            rank, ents = fut.result()
            results[rank] = ents

    return np.concatenate([r for r in results if r is not None and len(r) > 0])


# ─────────────────────────────────────────────────────────────────────────────
# TEKernel interface
# ─────────────────────────────────────────────────────────────────────────────

from tenex.kernels import TEKernel


class ScatterAddKernel(TEKernel):
    """Reference TE kernel using scatter_add (CPU or GPU), run only by name."""

    @property
    def name(self) -> str:
        return "Scatter-Add"

    def supports(self, b_max, on_cuda, smem_optin, smem_bytes,
                 n_per_var, source_filter) -> bool:
        return True

    @property
    def auto_selectable(self) -> bool:
        return False

    def heuristic_batch_size(self, bin_arrs, b_max, tau=1):
        """The batch of _heuristic_batch_size: the segments of a batch (_batch_reserved_bytes, bins of the
        element size of ``bin_arrs``) within the L2 target and the device memory available now."""
        if not bin_arrs.device.type.startswith('cuda'):
            return 2048
        return _heuristic_batch_size(b_max, bin_arrs.shape[1], bin_arrs.shape[2], bin_arrs.device, tau,
                                     bin_arrs.element_size())

    def compute_single_gpu(self, bin_arrs, pairs, b_max, n_per_var,
                           tau, batch_size, device, **kwargs):
        return compute_te_scatter_add(bin_arrs, pairs, b_max,
                                      tau=tau, batch_size=batch_size)

    def compute_multi_gpu(self, bin_arrs_cpu, pairs_np, b_max,
                          n_per_var_cpu, tau, batch_size, device_ids, **kwargs):
        return compute_te_scatter_add_multi_gpu(
            bin_arrs_cpu, pairs_np, b_max, device_ids,
            tau=tau, batch_size=batch_size
        )
