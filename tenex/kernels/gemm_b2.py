"""
GEMM-based exact TE for binary (b_max=2) data.

For binary data (bin_arrs values ∈ {0, 1}), all n² pair-wise TE values
can be computed simultaneously using 3 matrix multiplications (GEMMs),
without any pair enumeration, sorting, or atomic operations.

Math overview
-------------
TE(j→i) = Σ_{a,b,c} (cnt3[a,b,c] / N) · log₂(cnt3[a,b,c]·cnt1[b] / (cnt2a[a,b]·cnt2b[b,c]))

where:
  cnt3[a,b,c] = count(X_i(t+tau)=a, X_i(t)=b, X_j(t)=c)  — 3-way joint
  cnt2a[a,b]  = count(X_i(t+tau)=a, X_i(t)=b)              — per variable i (no j dependency)
  cnt2b[b,c]  = count(X_i(t)=b,    X_j(t)=c)              — per pair (i,j)
  cnt1[b]     = count(X_i(t)=b)                            — per variable i

With binary variables (a,b,c ∈ {0,1}), define:
  f  = future  = bin_arrs[:, tau:]    shape (n, L)   ∈ {0, 1}
  p  = past    = bin_arrs[:, :-tau]   shape (n, L)   ∈ {0, 1}
  fp = f * p                         shape (n, L)   ∈ {0, 1}

The 8 joint counts reduce to 3 GEMMs + arithmetic:

  C[i,j] = (fp @ p.T)[i,j]  = Σ_t fp_i[t]·p_j[t]  =  cnt3[1,1,1](i,j)
  D[i,j] = (p  @ p.T)[i,j]  = Σ_t p_i[t]·p_j[t]   =  cnt2b[1,1](i,j)
  E[i,j] = (f  @ p.T)[i,j]  = Σ_t f_i[t]·p_j[t]   =  cnt[fut_i=1, past_j=1](i,j)

All 8 joint counts can be derived from C, D, E plus per-var marginals
n_f[i], n_p[i], n_fp[i].

Result convention (matches scatter_add.py / tenex.py):
  result_matrix[i, j] = TE(j → i)

Expected speedup vs Full-SMEM kernel
-------------------------------------
Tutorial (n=3281, T=459): ~600× (from ~1.2s → ~2ms)
  - Eliminates pairs_np construction (0.135s)
  - Eliminates pairs argsort (0.311s)
  - Eliminates H2D transfer of pairs (0.130s)
  - Replaces 10.76M-pair kernel (0.689s) with 3 GEMMs (~1ms)
"""


import numpy as np
import torch

from tenex import _hooks
from tenex._memory_plan import release_cache
from tenex._memory_plan import require_torch_blas_image
from tenex._memory_plan import retries_out_of_memory
from tenex._device_calls import hold_for_call
from tenex._device_calls import scoped


# ─────────────────────────────────────────────────────────────────────────────
# TE of the counts: a compiled CUDA kernel of the package (te_gmem)
# ─────────────────────────────────────────────────────────────────────────────

def _te_from_counts(
    C: torch.Tensor,      # (n, m): cnt3[1,1,1](i,j)
    D: torch.Tensor,      # (n, m): cnt2b[1,1](i,j)
    E: torch.Tensor,      # (n, m): count(fut_i=1, past_j=1)
    n_f:  torch.Tensor,   # (n,):  count(fut_i=1)
    n_p:  torch.Tensor,   # (n,):  count(past_i=1)
    n_fp: torch.Tensor,   # (n,):  count(fut_i=1 AND past_i=1)
    n_p_j: torch.Tensor,  # (m,):  count(past_j=1)  — j column marginals
    L: int,               # number of time steps
) -> torch.Tensor:        # (n, m) float32
    """
    TE(j→i) for all (i, j) pairs of one block from the exact counts of the 3 GEMMs, on the device of C.

    The compiled kernel te_binary_counts_launch (tenex/csrc/gmem.cu) forms the 8 joint counts and the marginals
    of each pair in integers and the TE with the arithmetic and the order of the histogram kernels of two bins,
    so the values are those of backend='native' and of kernel='Full-SMEM' bit for bit. C, D and E are int32,
    int64 or float32 exact counts; the marginals are integers.
    """
    from tenex.kernels.gmem import _load_module
    as_int64 = lambda v: v.to(device=C.device, dtype=torch.int64).contiguous()
    return _load_module().te_binary_counts_launch(
        C, D, E, as_int64(n_f), as_int64(n_p), as_int64(n_fp), as_int64(n_p_j), int(L))


# ─────────────────────────────────────────────────────────────────────────────
# Exact int8 tensor-core counts
# ─────────────────────────────────────────────────────────────────────────────
# The three count matrices are inner products of 0/1 rows. On GPUs with int8
# tensor cores (Turing and newer) they run as int8 GEMMs with int32 sums, exact
# for any sample count below 2^31. The float32 GEMMs are exact for up to 2^24
# samples and are summed in int64 over pieces of 2^24 samples above, so both give
# the same counts and the same TE bits. Rows and the sample axis are zero-padded to
# multiples of 32 (the shape rule of the int8 GEMMs on Turing); zero rows and
# columns add nothing to the counts. The private hook gemm_b2_int8="0"
# (tenex._hooks) selects the float32 GEMMs, for the tests of the equal counts.

_PAD = 32


def _round_up(v: int, unit: int = _PAD) -> int:
    return -(-v // unit) * unit


def _int8_counts_available(device: torch.device) -> bool:
    if _hooks.get('gemm_b2_int8', '1') == '0':
        return False
    return (device.type == 'cuda' and hasattr(torch, '_int_mm')
            and torch.cuda.get_device_capability(device) >= (7, 5))


def _padded_int8(rows: torch.Tensor, n_rows: int, n_cols: int) -> torch.Tensor:
    """(n_rows, n_cols) int8 zeros with rows copied into the top left corner."""
    out = torch.zeros((n_rows, n_cols), dtype=torch.int8, device=rows.device)
    out[:rows.shape[0], :rows.shape[1]] = rows
    return out


def _binary_rows_int8(bin_arrs, tau: int, device: torch.device, lo: int = 0, hi: int | None = None):
    """future, past and future AND past of the rows lo:hi as zero-padded int8 (rows, L_pad) on the device, the
    int64 marginals of those rows (exact integer sums), the row count and L."""
    if isinstance(bin_arrs, np.ndarray):
        src = bin_arrs[lo:hi] if hi is not None or lo else bin_arrs
        arr = torch.as_tensor(np.ascontiguousarray(src), device=device)
    else:
        arr = bin_arrs[lo:hi].to(device=device)
    if arr.dim() == 3:
        if arr.shape[2] != 1:
            raise ValueError(f"GEMM-B2 kernel only supports K=1, got K={arr.shape[2]}")
        arr = arr[:, :, 0]
    arr = arr.to(torch.int8)
    n, T = arr.shape
    L = T - tau
    n_pad, L_pad = _round_up(max(n, _PAD)), _round_up(L)
    future = _padded_int8(arr[:, tau:], n_pad, L_pad)
    past = _padded_int8(arr[:, :-tau], n_pad, L_pad)
    del arr
    fp = future & past
    ones = torch.ones((_PAD, L_pad), dtype=torch.int8, device=future.device)
    n_f, n_p, n_fp = (_count_gemm(rows, ones)[:n, 0].to(torch.int64) for rows in (future, past, fp))
    del ones
    return future, past, fp, n_f, n_p, n_fp, n, L


def _count_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact int32 counts a @ b.T of zero-padded int8 rows (row counts and widths multiples of 32)."""
    return torch._int_mm(a, b.t())


# The marginal counts of the rows (the ones of each row) are the products with rows of ones: exact integers, without
# the int64 copy of all rows that a sum to int64 makes.


# float32 holds every integer up to 2^24, so a float32 GEMM of 0/1 rows over at most 2^24 samples is exact
_FLOAT32_EXACT_SAMPLES = 1 << 24


def _count_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact counts a @ b.T of 0/1 float32 rows: one float32 GEMM up to 2^24 samples (float32), int64 sums of
    float32 GEMMs over pieces of 2^24 samples above."""
    if a.shape[1] <= _FLOAT32_EXACT_SAMPLES:
        return torch.mm(a, b.t())
    counts = None
    for s in range(0, a.shape[1], _FLOAT32_EXACT_SAMPLES):
        part = torch.mm(a[:, s:s + _FLOAT32_EXACT_SAMPLES], b[:, s:s + _FLOAT32_EXACT_SAMPLES].t()).to(torch.int64)
        counts = part if counts is None else counts.add_(part)
    return counts


def _item_bytes(bin_arrs) -> int:
    """Bytes of one bin of a NumPy array or a tensor."""
    return int(bin_arrs.itemsize if isinstance(bin_arrs, np.ndarray) else bin_arrs.element_size())


def _is_int8(bin_arrs) -> bool:
    return bin_arrs.dtype == (np.int8 if isinstance(bin_arrs, np.ndarray) else torch.int8)


def _chunk_sizes(n: int, rows: int, columns: int, L: int, int8: bool) -> tuple:
    """The device tensors of a chunk of ``columns`` source columns against ``rows`` count rows (n_pad on the int8
    path, n otherwise): the three count blocks (int32 of the int8 GEMMs, float32, or above 2^24 samples int64 sums
    with the int64 part of one piece) and the float32 TE block of the n target rows."""
    if int8:
        return (4 * rows * columns,) * 3 + (4 * n * columns,)
    if L > _FLOAT32_EXACT_SAMPLES:
        return (8 * rows * columns,) * 4 + (4 * n * columns,)
    return (4 * rows * columns,) * 3 + (4 * n * columns,)


def unsplit_bytes(bin_arrs, tau: int, device: torch.device, resident: bool = False) -> int:
    """Device bytes, beyond the bins themselves and in the segments of the PyTorch allocator (reserved_bytes), of the
    single-GPU computation that holds the future, past and future AND past rows of every gene at once: the copy of
    the bins to the device (none when they are resident there) and their int8 conversion, those rows (zero-padded
    int8 for the int8 GEMMs with the rows of ones of the marginals, else the float32 copy of the bins, future * past
    and the row of ones), and the counts of the smallest chunk of source columns (_chunk_sizes)."""
    from tenex._memory_plan import device_reserved_bytes
    n, T = int(bin_arrs.shape[0]), int(bin_arrs.shape[1])
    L = T - tau
    copy = 0 if resident else n * T * _item_bytes(bin_arrs)
    if _int8_counts_available(device):
        n_pad, L_pad = _round_up(max(n, _PAD)), _round_up(L)
        return device_reserved_bytes(device, copy, 0 if _is_int8(bin_arrs) else n * T, *(n_pad * L_pad,) * 3,
                                     _PAD * L_pad, *_chunk_sizes(n, n_pad, _PAD, L, True))
    return device_reserved_bytes(device, copy, n * T * 4, n * L * 4, L * 4, *_chunk_sizes(n, n, 64, L, False))


def _slab(bin_arrs, r0: int, r1: int, c0: int, c1: int, device: torch.device, dtype: torch.dtype):
    """Rows r0:r1 and samples c0:c1 of the (n, T) or (n, T, 1) bins on the device in ``dtype``."""
    if isinstance(bin_arrs, np.ndarray):
        part = torch.as_tensor(np.ascontiguousarray(bin_arrs[r0:r1, c0:c1]), device=device)
    else:
        part = bin_arrs[r0:r1, c0:c1].to(device=device)
    if part.dim() == 3:
        if part.shape[2] != 1:
            raise ValueError(f"GEMM-B2 kernel only supports K=1, got K={part.shape[2]}")
        part = part[:, :, 0]
    return part.to(dtype)


def _gemm_b2_slabs(bin_arrs, tau: int, device: torch.device, out: np.ndarray, lo: int = 0, hi: int | None = None):
    """TE rows lo:hi of ``out`` ((n, n) float32 on the host, out[i, j] = TE(j -> i)) from slabs of the samples and
    chunks of the source columns whose rows and counts fit the device memory available (the rows of all genes need
    not fit). The counts are exact integer sums over the slabs (int32 sums of int8 GEMMs below 2^31 samples, or int64
    sums of float32 GEMMs of at most 2^24 samples, each exact), so every value is that of the unsplit computation.
    A slab and a chunk of the pad unit (32 with int8 GEMMs, else 1) that do not fit raise ValueError before any
    work."""
    from tenex.kernels import available_device_bytes
    int8_counts = _int8_counts_available(device)
    n, T = int(bin_arrs.shape[0]), int(bin_arrs.shape[1])
    hi = n if hi is None else hi
    n_t = hi - lo
    L = T - tau
    if n_t <= 0:
        return
    unit = _PAD if int8_counts else 1
    value_bytes = 1 if int8_counts else 4
    count_bytes = 4 if int8_counts else 8
    product_bytes = 4 if int8_counts else 12      # the int32 product, or the float32 product and its int64 copy
    in_bytes = _item_bytes(bin_arrs)
    dtype = torch.int8 if int8_counts else torch.float32
    largest_samples = L if int8_counts else min(L, _FLOAT32_EXACT_SAMPLES)    # float32 sums are exact to 2^24

    def pad(value):
        return _round_up(max(value, unit), unit) if int8_counts else value

    t_pad = pad(n_t)

    from tenex.kernels import reserved_bytes

    def need(columns, samples):
        # the blocks held at one time, in the segments of the PyTorch allocator: the three count blocks and the
        # marginals of a chunk, the future, past and future AND past rows of a slab with the copy and conversion
        # of its bins, the past rows of the sources and a product
        c_pad, s_pad = pad(columns), pad(samples)
        counts = (t_pad * c_pad * count_bytes,) * 3 + (8 * n_t,) * 3 + (8 * columns,)
        rows = (t_pad * s_pad * value_bytes,) * 3 + ((samples + tau) * n_t * in_bytes, (samples + tau) * n_t * 4)
        sources = (c_pad * s_pad * value_bytes, samples * columns * in_bytes, samples * columns * 4)
        ones = (_PAD if int8_counts else 1) * s_pad * value_bytes
        return reserved_bytes(*counts, *rows, *sources, ones, t_pad * c_pad * product_bytes, n_t * columns * 4,
                              device=device)

    release_cache(device)
    room = available_device_bytes(device)
    plan = None
    columns = n
    while True:
        low, high = 0, largest_samples        # the most samples of a slab that fit with these columns
        while low < high:
            middle = (low + high + 1) // 2
            if need(columns, middle) <= room:
                low = middle
            else:
                high = middle - 1
        samples = low if low >= largest_samples else low // unit * unit
        if samples >= 1:
            launches = -(-n // columns) * -(-L // samples)
            if plan is None or launches < plan[0]:
                plan = (launches, columns, samples)
        if columns <= unit:
            break
        columns = max(unit, (columns // 2) // unit * unit)
    if plan is None:
        from tenex._memory_plan import refusal
        raise refusal("GEMM-B2", need(unit, unit), room, device,
                      detail=f" for one slab of {unit} samples and {unit} source genes")
    _, columns, samples = plan

    def gemm(a, b):
        return _count_gemm(a, b) if int8_counts else torch.mm(a, b.t()).to(torch.int64)

    for j0 in range(0, n, columns):
        j1 = min(j0 + columns, n)
        m = j1 - j0
        m_pad = pad(m)
        counts_type = torch.int32 if int8_counts else torch.int64
        C = torch.zeros((t_pad, m_pad), dtype=counts_type, device=device)
        D = torch.zeros_like(C)
        E = torch.zeros_like(C)
        n_f = torch.zeros(n_t, dtype=torch.int64, device=device)
        n_p = torch.zeros_like(n_f)
        n_fp = torch.zeros_like(n_f)
        n_p_j = torch.zeros(m, dtype=torch.int64, device=device)
        for s0 in range(0, L, samples):
            s1 = min(s0 + samples, L)
            width = pad(s1 - s0)
            rows = _slab(bin_arrs, lo, hi, s0, s1 + tau, device, dtype)
            if int8_counts:
                future = _padded_int8(rows[:, tau:], t_pad, width)
                past = _padded_int8(rows[:, :s1 - s0], t_pad, width)
                fp = future & past
            else:
                future, past = rows[:, tau:], rows[:, :s1 - s0]
                fp = future * past
            del rows
            source = _slab(bin_arrs, j0, j1, s0, s1, device, dtype)
            past_j = _padded_int8(source, m_pad, width) if int8_counts else source
            del source
            C.add_(gemm(fp, past_j))
            D.add_(gemm(past, past_j))
            E.add_(gemm(future, past_j))
            # the ones of each row: products with rows of ones (exact; no int64 copy of the rows)
            ones = (torch.ones((_PAD, width), dtype=torch.int8, device=device) if int8_counts
                    else torch.ones((1, width), dtype=torch.float32, device=device))
            for total, rows_of, count in ((n_f, future, n_t), (n_p, past, n_t), (n_fp, fp, n_t), (n_p_j, past_j, m)):
                total.add_(gemm(rows_of, ones)[:count, 0].to(torch.int64))
            del future, past, fp, past_j, ones
        te = _te_from_counts(C[:n_t, :m], D[:n_t, :m], E[:n_t, :m], n_f, n_p, n_fp, n_p_j, L)
        del C, D, E
        out[lo:hi, j0:j1] = te.cpu().numpy()
        del te
    index = np.arange(lo, hi)
    out[index, index] = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

@retries_out_of_memory
def compute_te_gemm_b2(
    bin_arrs: np.ndarray | torch.Tensor,
    tau: int = 1,
    device: torch.device | None = None,
    chunk_size: int | None = None,
) -> np.ndarray:
    """
    Compute TE for all n*(n-1) pairs via 3 GEMMs (binary data only) on a CUDA device.

    The counts come from the GEMMs (int8 tensor cores, or float32 GEMMs summed exactly), and the TE of each pair
    from a compiled CUDA kernel of the package with the arithmetic of the histogram kernels: the values are those
    of backend='native' bit for bit. No run-time compiler is needed.

    Parameters
    ----------
    bin_arrs   : (n, T) or (n, T, 1) array of ints ∈ {0, 1}
    tau         : temporal lag (default 1)
    device     : CUDA torch.device; default cuda:0. A CPU device raises
                 ValueError (on the CPU compute() selects CPU-Kernel).
    chunk_size : process j-axis in chunks (memory saving for large n).
                 Defaults to full-matrix computation.

    Returns
    -------
    result : (n, n) float32 ndarray
             result[i, j] = TE(j → i), diagonal = 0
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError(f"GEMM-B2 runs on a CUDA device, got device={device}; on the CPU compute() selects "
                         f"CPU-Kernel")
    # (the cuBLAS handle of PyTorch with its workspace and, under eager loading, the image of cuBLAS, made before the
    # plans of the counts: refused typed when the device cannot hold them, tenex._memory_plan)
    require_torch_blas_image(device, 'GEMM-B2', ('int8', 'float32'))     # (torch._int_mm or float32 counts)
    if chunk_size is None:
        from tenex.kernels import available_device_bytes
        resident = isinstance(bin_arrs, torch.Tensor) and bin_arrs.device == device
        release_cache(device)
        if unsplit_bytes(bin_arrs, tau, device, resident) > available_device_bytes(device):
            # The rows of all genes do not fit the device: slabs of samples and chunks of columns (the same counts)
            n = int(bin_arrs.shape[0])
            out = np.empty((n, n), dtype=np.float32)
            _gemm_b2_slabs(bin_arrs, tau, device, out)
            return out
    if _int8_counts_available(device):
        return _compute_te_gemm_b2_int8(bin_arrs, tau, device, chunk_size)

    # Coerce to (n, T) float32 tensor on device
    if isinstance(bin_arrs, np.ndarray):
        arr = torch.as_tensor(bin_arrs, dtype=torch.float32, device=device)
    else:
        arr = bin_arrs.to(dtype=torch.float32, device=device)

    if arr.dim() == 3:
        if arr.shape[2] != 1:
            raise ValueError(
                f"GEMM-B2 kernel only supports K=1, got K={arr.shape[2]}"
            )
        arr = arr[:, :, 0]   # (n, T, 1) → (n, T)

    n, T = arr.shape
    L = T - tau

    future = arr[:, tau:]    # (n, L)
    past   = arr[:, :-tau]   # (n, L)
    fp     = future * past  # (n, L)

    # Per-variable marginals (stay on device), exact int64 counts of the 0/1 rows: products with a row of ones
    # (exact, see _count_mm), without the copies of all rows that count_nonzero makes
    ones = torch.ones((1, L), dtype=torch.float32, device=arr.device)
    n_f, n_p, n_fp = (_count_mm(rows, ones)[:, 0].to(torch.int64) for rows in (future, past, fp))
    del ones

    # Auto chunk_size: estimate peak memory for full n*n computation.
    # Full path needs: 3 GEMMs (n,n) + the TE output. If that exceeds available VRAM, auto-chunk.
    if chunk_size is None and device.type == 'cuda':
        release_cache(device, None)  # (the cuBLAS handle of a first product is made outside the allocator)
        # The GEMM workspace of this device and stream is allocated by a first small product (it stays cached), so
        # the memory available afterwards is what the count matrices can take.
        if n > 0:
            _count_mm(past[:1], past[:1])
        from tenex._memory_plan import fits
        from tenex._memory_plan import fitting_items
        from tenex.kernels import available_device_bytes
        free_mem = available_device_bytes(device)
        # the three count matrices and the TE of every pair at once, else chunks of source columns (the output is
        # kept in host memory), counted in the segments of the PyTorch allocator
        if not fits(free_mem, *_chunk_sizes(n, n, n, L, False), device=device):
            chunk_size = max(64, fitting_items(n, lambda columns: _chunk_sizes(n, n, columns, L, False), free_mem, device=device))
            chunk_size = min(chunk_size, n)

    if chunk_size is None or chunk_size >= n:
        # ── Full matrix computation (3 GEMMs, O(n²) peak memory) ─────────────
        C = _count_mm(fp, past)        # (n, n)
        D = _count_mm(past, past)      # (n, n)
        E = _count_mm(future, past)    # (n, n)

        te = _te_from_counts(C, D, E, n_f, n_p, n_fp, n_p, L)
        te.fill_diagonal_(0.0)

        # ── D2H with pinned memory (7-8× faster than pageable copy) ─────────────
        pin_buf = torch.empty(n, n, dtype=torch.float32, pin_memory=True)
        pin_buf.copy_(te)
        return pin_buf.numpy()

    # ── Chunked computation: keep the full output on host pinned memory so
    # we don't undo the chunk-size memory savings with an (n, n) GPU buffer.
    out_pinned = torch.empty(n, n, dtype=torch.float32, pin_memory=True)

    for j0 in range(0, n, chunk_size):
        j1 = min(j0 + chunk_size, n)
        past_j   = past[j0:j1]     # (chunk, L)
        n_p_j    = n_p[j0:j1]      # (chunk,)

        C_c = _count_mm(fp,     past_j)   # (n, chunk)
        D_c = _count_mm(past,   past_j)   # (n, chunk)
        E_c = _count_mm(future, past_j)   # (n, chunk)

        te_c = _te_from_counts(C_c, D_c, E_c, n_f, n_p, n_fp, n_p_j, L)
        out_pinned[:, j0:j1].copy_(te_c, non_blocking=False)
        del C_c, D_c, E_c, te_c

    out_np = out_pinned.numpy()
    np.fill_diagonal(out_np, 0.0)
    return out_np


def _compute_te_gemm_b2_int8(bin_arrs, tau, device, chunk_size):
    """compute_te_gemm_b2 with exact int8 tensor-core counts (the results of the float32 GEMMs)."""
    future, past, fp, n_f, n_p, n_fp, n, L = _binary_rows_int8(bin_arrs, tau, device)
    n_pad = past.shape[0]

    if chunk_size is None:
        release_cache(device, None)  # (the cuBLAS handle of a first product is made outside the allocator)
        # The GEMM workspace is allocated by a first small product (it stays cached), as in the float32 path.
        if n > 0:
            _count_gemm(past[:_PAD], past[:_PAD])
        from tenex._memory_plan import fits
        from tenex._memory_plan import fitting_items
        from tenex.kernels import available_device_bytes
        free_mem = available_device_bytes(device)
        # the three int32 count matrices and the TE of every pair at once, else chunks of whole multiples of 32
        # source columns (the output is kept in host memory), counted in the segments of the PyTorch allocator
        if not fits(free_mem, *_chunk_sizes(n, n_pad, n_pad, L, True), device=device):
            chunk_size = _PAD * fitting_items(n_pad // _PAD, lambda tiles: _chunk_sizes(n, n_pad, _PAD * tiles, L, True),
                                              free_mem, device=device)
    if chunk_size is not None:
        chunk_size = max(_PAD, _round_up(min(chunk_size, n_pad)))

    if chunk_size is None or chunk_size >= n_pad:
        C = _count_gemm(fp, past)[:n, :n]
        D = _count_gemm(past, past)[:n, :n]
        E = _count_gemm(future, past)[:n, :n]
        te = _te_from_counts(C, D, E, n_f, n_p, n_fp, n_p, L)
        del C, D, E
        te.fill_diagonal_(0.0)
        pin_buf = torch.empty(n, n, dtype=torch.float32, pin_memory=True)
        pin_buf.copy_(te)
        return pin_buf.numpy()

    out_pinned = torch.empty(n, n, dtype=torch.float32, pin_memory=True)
    for j0 in range(0, n, chunk_size):
        j1 = min(j0 + chunk_size, n)
        past_j = past[j0:j0 + chunk_size]          # a whole multiple of 32 rows (n_pad is one)
        C_c = _count_gemm(fp, past_j)[:n, :j1 - j0]
        D_c = _count_gemm(past, past_j)[:n, :j1 - j0]
        E_c = _count_gemm(future, past_j)[:n, :j1 - j0]
        te_c = _te_from_counts(C_c, D_c, E_c, n_f, n_p, n_fp, n_p[j0:j1], L)
        out_pinned[:, j0:j1].copy_(te_c, non_blocking=False)
        del C_c, D_c, E_c, te_c
    out_np = out_pinned.numpy()
    np.fill_diagonal(out_np, 0.0)
    return out_np


@scoped
@retries_out_of_memory
def compute_te_gemm_b2_multi_gpu(
    bin_arrs: np.ndarray,
    tau: int = 1,
    device_ids: list[int] | None = None,
    chunk_size: int | None = None,
) -> np.ndarray:
    """
    Multi-GPU GEMM TE for binary data.

    Each GPU handles a contiguous slice of target variables (rows of the result).

    Parameters
    ----------
    bin_arrs   : (n, T) or (n, T, 1) int array ∈ {0, 1}
    tau         : temporal lag (default 1)
    device_ids : list of GPU indices (default: all available; every GPU of the call is held for the whole call, in one
                 request, after the input is read)
    chunk_size : passed to compute_te_gemm_b2 on each device

    Returns
    -------
    result : (n, n) float32 ndarray, result[i,j] = TE(j→i)
    """

    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count()))
    if not device_ids:
        return compute_te_gemm_b2(bin_arrs, tau=tau)

    # Coerce input
    if isinstance(bin_arrs, torch.Tensor):
        bin_arrs = bin_arrs.numpy()
    if bin_arrs.ndim == 3:
        bin_arrs = bin_arrs[:, :, 0]

    n, T = bin_arrs.shape
    # every GPU of the call (also all GPUs for device_ids=None) in one request, from here to the end of the call
    # (tenex._device_calls): the workers of the GPUs run under it
    hold_for_call(device_ids)
    L = T - tau
    N = float(L)
    n_gpus = len(device_ids)

    # Distribute target variables across GPUs as contiguous row ranges so each
    # device slices views (no fancy-index copy on the host under the GIL).
    bounds = np.linspace(0, n, n_gpus + 1).astype(int)
    ranges = [(int(bounds[i]), int(bounds[i + 1]))
              for i in range(n_gpus) if bounds[i + 1] > bounds[i]]

    # The device bytes of a GPU of the row split below, in the segments of the PyTorch allocator (worker_bytes),
    # and the host bytes of the int8 copies (the bins, future, past and their AND) and the result. When a GPU or the
    # host cannot hold them, every GPU computes its targets from slabs of the samples and chunks of the columns read
    # from the bins (_gemm_b2_slabs: the same counts).
    from tenex._memory_plan import blas_workspace_bytes
    from tenex._memory_plan import host_room
    from tenex._memory_plan import device_reserved_bytes
    from tenex.kernels import available_device_bytes

    def worker_bytes(dev_id, lo, hi):
        # the tensors of _worker in the order of their allocation: the int8 copy of the past rows of all genes (the
        # largest copy before a conversion or a padding, freed after it, counted for all of them), the past rows of
        # all genes and the future, past and future AND past rows of the targets (zero-padded int8, else float32),
        # the int64 marginals, the cuBLAS workspace of the worker thread, the three count blocks (above 2^24 samples
        # the int64 sums with the float32 product and the int64 part of one piece), the TE block and the indices of
        # its diagonal
        dev = torch.device(f'cuda:{dev_id}')
        rows = hi - lo
        marginals = (8 * rows,) * 3 + (8 * n,)
        if _int8_counts_available(dev):
            n_pad, rows_pad, L_pad = _round_up(max(n, _PAD)), _round_up(max(rows, _PAD)), _round_up(L)
            sizes = (n * L, n_pad * L_pad) + (rows_pad * L_pad,) * 3 + marginals + (blas_workspace_bytes(dev),) \
                + (4 * rows_pad * n_pad,) * 3
        else:
            counts = (8 * rows * n,) * 4 + (4 * rows * n,) if L > _FLOAT32_EXACT_SAMPLES else (4 * rows * n,) * 3
            sizes = (n * L, 4 * n * L) + (4 * rows * L,) * 3 + marginals + (blas_workspace_bytes(dev),) + counts
        return device_reserved_bytes(dev, *sizes, 4 * rows * n, 8 * rows, 8 * rows)

    host = host_room()
    split = ((host is not None and 4 * n * T + 4 * n * n > host)
             or any(worker_bytes(device_ids[k], lo, hi) > available_device_bytes(torch.device(f'cuda:{device_ids[k]}'))
                    for k, (lo, hi) in enumerate(ranges)))
    from tenex._worker_pool import Progress
    from tenex._worker_pool import run_threads
    if split:
        result = np.zeros((n, n), dtype=np.float32)
        slab_rows = Progress(n)

        def _slab_worker(dev_idx: int, lo: int, hi: int):
            torch.cuda.set_device(device_ids[dev_idx])
            _gemm_b2_slabs(bin_arrs, tau, torch.device(f'cuda:{device_ids[dev_idx]}'), result, lo, hi)
            slab_rows.add(hi - lo)

        # (the first error of a device is raised after the join, then a row that no device finished)
        run_threads(_slab_worker, [(k, lo, hi) for k, (lo, hi) in enumerate(ranges)], stop=slab_rows.stop)
        slab_rows.check('the slabs of the multi-GPU GEMM-B2 TE')
        return result

    # Precompute all marginals on the host. The data is binary {0,1}, so the
    # future/past/joint matrices are kept as int8 and pinned. The shared past
    # matrix is copied to every device, so an int8 (1 B) rather than float32
    # (4 B) copy cuts the per-device H2D traffic 4x. This matters because all
    # GPUs pull from host memory over one NUMA node, and the row-split replicates
    # the full past matrix per device (aggregate copy grows with the GPU count).
    # The float cast happens on-device where bandwidth is abundant.
    b = np.ascontiguousarray(bin_arrs).astype(np.int8)
    arr_f  = np.ascontiguousarray(b[:, tau:])      # (n, L) {0,1}
    arr_p  = np.ascontiguousarray(b[:, :-tau])     # (n, L) {0,1}
    arr_fp = arr_f & arr_p                          # (n, L) {0,1}  (logical AND)
    n_f  = arr_f.sum(1, dtype=np.int64)   # (n,) exact counts
    n_p  = arr_p.sum(1, dtype=np.int64)   # (n,)
    n_fp = arr_fp.sum(1, dtype=np.int64)  # (n,)

    t_f  = torch.from_numpy(arr_f).pin_memory()
    t_p  = torch.from_numpy(arr_p).pin_memory()
    t_fp = torch.from_numpy(arr_fp).pin_memory()
    tn_f  = torch.from_numpy(n_f).pin_memory()
    tn_p  = torch.from_numpy(n_p).pin_memory()
    tn_fp = torch.from_numpy(n_fp).pin_memory()

    result = np.zeros((n, n), dtype=np.float32)
    done_rows = Progress(n)

    def _worker(dev_idx: int, lo: int, hi: int):
        torch.cuda.set_device(device_ids[dev_idx])
        dev = torch.device(f'cuda:{device_ids[dev_idx]}')

        int8_counts = _int8_counts_available(dev)
        if int8_counts:
            # Async H2D of int8 rows, zero-padded on the device for the exact int8 GEMMs
            L_pad, rows_i = _round_up(L), _round_up(max(hi - lo, _PAD))
            p_all = _padded_int8(t_p.to(dev, non_blocking=True), _round_up(max(n, _PAD)), L_pad)
            f_i   = _padded_int8(t_f[lo:hi].to(dev, non_blocking=True), rows_i, L_pad)
            p_i   = _padded_int8(t_p[lo:hi].to(dev, non_blocking=True), rows_i, L_pad)
            fp_i  = _padded_int8(t_fp[lo:hi].to(dev, non_blocking=True), rows_i, L_pad)
        else:
            # Async H2D of int8, then cast to float32 on-device
            p_all = t_p.to(dev, non_blocking=True).to(torch.float32)      # (n, L)
            f_i   = t_f[lo:hi].to(dev, non_blocking=True).to(torch.float32)
            p_i   = t_p[lo:hi].to(dev, non_blocking=True).to(torch.float32)
            fp_i  = t_fp[lo:hi].to(dev, non_blocking=True).to(torch.float32)

        nf_i  = tn_f[lo:hi].to(dev, non_blocking=True)  # (n_i,)
        np_i  = tn_p[lo:hi].to(dev, non_blocking=True)  # (n_i,)
        nfp_i = tn_fp[lo:hi].to(dev, non_blocking=True)  # (n_i,)
        np_j  = tn_p.to(dev, non_blocking=True)          # (n,)

        # 3 GEMMs: (n_i, L) × (L, n)
        if int8_counts:
            C = _count_gemm(fp_i, p_all)[:hi - lo, :n]   # (n_i, n): cnt3[1,1,1], exact int32
            D = _count_gemm(p_i,  p_all)[:hi - lo, :n]
            E = _count_gemm(f_i,  p_all)[:hi - lo, :n]   # cnt[fut=1, past_j=1]
        else:
            C = _count_mm(fp_i, p_all)   # (n_i, n): cnt3[1,1,1]
            D = _count_mm(p_i,  p_all)   # (n_i, n)
            E = _count_mm(f_i,  p_all)   # (n_i, n): cnt[fut=1, past_j=1]

        te_block = _te_from_counts(C, D, E, nf_i, np_i, nfp_i, np_j, L)

        # Zero self-TE on diagonal rows
        rows = torch.arange(hi - lo, device=dev)
        te_block[rows, torch.arange(lo, hi, device=dev)] = 0.0

        # Disjoint row ranges per device, so this write needs no lock and
        # the D2H copies overlap across devices.
        result[lo:hi, :] = te_block.cpu().numpy()
        done_rows.add(hi - lo)

    # Launch all GPUs in parallel: every device runs its GEMMs and the compiled TE kernel (the first error of a device
    # is raised after the join, then a row that no device finished).
    run_threads(_worker, [(dev_idx, lo, hi) for dev_idx, (lo, hi) in enumerate(ranges)], stop=done_rows.stop)
    done_rows.check('the multi-GPU GEMM-B2 TE')
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TEKernel interface
# ─────────────────────────────────────────────────────────────────────────────

from tenex.kernels import TEKernel


class GEMMB2Kernel(TEKernel):
    """GEMM-based exact TE for binary (b_max=2) data — fastest kernel."""

    @property
    def name(self) -> str:
        return "GEMM-B2"

    @property
    def is_matrix_kernel(self) -> bool:
        return True

    def supports(self, b_max, on_cuda, smem_optin, smem_bytes,
                 n_per_var, source_filter) -> bool:
        return on_cuda and b_max == 2 and not source_filter

    def supports_components(self, n_components: int) -> bool:
        # the three products count one 0/1 value of each sample (K = 1)
        return int(n_components) == 1

    def compute_single_gpu(self, bin_arrs, pairs, b_max, n_per_var,
                           tau, batch_size, device, **kwargs):
        te_matrix = compute_te_gemm_b2(bin_arrs, tau=tau, device=device)
        p_np = pairs.cpu().numpy() if isinstance(pairs, torch.Tensor) else pairs
        return te_matrix[p_np[:, 0], p_np[:, 1]]

    def compute_matrix(self, data, n_vars, tau, device, **kwargs):
        return compute_te_gemm_b2(data, tau=tau, device=device)

    def compute_matrix_multi_gpu(self, data, n_vars, tau, device_ids, **kwargs):
        # the GPUs of the call (device_ids; None: every GPU of the host) and the GPU of a CUDA input, in one request,
        # before any device work (the copy of a CUDA input to the host included)
        ids = list(range(torch.cuda.device_count())) if device_ids is None else list(device_ids)
        hold_for_call(ids + ([data.device] if isinstance(data, torch.Tensor) and data.is_cuda else []))
        arr_np = data.cpu().numpy() if isinstance(data, torch.Tensor) else data
        return compute_te_gemm_b2_multi_gpu(arr_np, tau=tau, device_ids=ids)

    def log_description(self, **kwargs):
        return "GEMM-B2 (3 GEMMs + compiled TE kernel, exact)"
