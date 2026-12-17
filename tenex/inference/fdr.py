"""
The FDR rule: z-scores of the TE of the pairs, Benjamini-Hochberg at the level fdr, optional DPI trimming.

Original approach used in TENET (Kim et al., 2021) and FastTENET (Sung et al., 2024).
"""

import numpy as np
import torch

from tenex.inference import _bh_adjusted
from tenex.inference import _candidate_threshold
from tenex.inference import _FLOAT64_BLOCK
from tenex.inference import _float32_moments_trusted
from tenex.inference import _float64_moments
from tenex.inference import pair_values
from tenex.inference import _host_block_sums
from tenex.inference import _host_zscores
from tenex.inference import _select_candidates
from tenex.inference import _note_scipy_fallback
from tenex.inference import InferenceMethod
from tenex.inference import build_pairs
from tenex.inference import make_grn
from tenex.inference import _source_index
from tenex.inference import threshold_matrix
from tenex.inference import pairs_at
from tenex._log import vprint
from tenex.result import PairBlock
from tenex._host_arithmetic import default_host_arithmetic
from tenex._pairwise_sum import pairwise_moments
from tenex._pairwise_sum import pairwise_sum
from tenex import _hooks
from tenex._device_copy import to_device
from tenex._memory_plan import release_cache
from tenex._memory_plan import retries_out_of_memory
from tenex._device_calls import hold_for_call
from tenex._device_calls import holding_gpus

_FDR_OPTIONS = frozenset({'fdr', 'top_k', 'sources', 'dpi_trim', 'dpi_trim_threshold'})

# The rows of the DPI evaluation of a batch (_trim). The trimmed edges do not depend on it.
_DPI_BATCH_PAIRS = 512

# A host matrix is thresholded on a GPU (a device copy of it) when that copy and the selection fit the memory that
# the process can take on the device (_host_matrix_fits), else on the host; both routes select the same pairs. An
# integer here sets a pair count instead, up to which a host matrix goes to the GPU (tests of the two routes). A
# device-resident matrix (or the pair values of a result with sources) is thresholded on its device at every pair
# count, with top links and with FDR thresholding (see FDRMethod.infer).
GPU_PAIR_LIMIT = None


class FDRMethod(InferenceMethod):

    @property
    def name(self) -> str:
        return 'fdr'

    @default_host_arithmetic()          # (the CPU path runs nothing on the intra-op pool of PyTorch)
    @holding_gpus
    @retries_out_of_memory              # (inside the lease of the call: a retry keeps the GPUs of its call)
    def infer(self, te_matrix, variable_names, device, **kwargs):
        unknown = set(kwargs) - _FDR_OPTIONS
        if unknown:
            raise TypeError(f"unknown options of the 'fdr' method: {sorted(unknown)} (options: {sorted(_FDR_OPTIONS)})")
        fdr, top_k = check_fdr_options(kwargs.get('fdr', 0.01), kwargs.get('top_k', 0))
        sources = kwargs.get('sources', None)
        dpi_trim = kwargs.get('dpi_trim', True)
        dpi_trim_threshold = kwargs.get('dpi_trim_threshold', 0.0)
        batch_size = _DPI_BATCH_PAIRS

        n = len(variable_names)
        # the shape before any device work: an index outside the matrix would stop a CUDA kernel
        shape = (te_matrix.n, te_matrix.n) if isinstance(te_matrix, PairBlock) else tuple(te_matrix.shape) \
            if isinstance(te_matrix, torch.Tensor) else np.shape(te_matrix)
        if tuple(shape) != (n, n):
            raise ValueError(f"the 'fdr' method needs an (n, n) score matrix for the {n} variables; got shape "
                             f"{tuple(shape)}")
        src_idx = _source_index(variable_names, sources)
        hold_for_call([device])         # the call holds its GPUs before any device work
        n_pairs = (n if src_idx is None else len(src_idx)) * (n - 1)
        n_infinite = _require_finite_pairs(te_matrix, n, src_idx, n_pairs)
        if n_infinite and top_k == 0:
            # +inf values (the Gaussian TE of pairs with |r| = 1): the FDR rule over the finite values
            return _infer_infinite(te_matrix, variable_names, device, src_idx, n_pairs, fdr=fdr,
                                   dpi_trim=dpi_trim, dpi_trim_threshold=dpi_trim_threshold, batch_size=batch_size)

        # FDR thresholding (every fdr) on a GPU selects the pairs from the matrix in place with the native pair
        # sums, candidates and Benjamini-Hochberg step (_fdr_select_matrix) at every pair count: the arithmetic of
        # NumPy and SciPy, so the edges are those of the CPU on every GPU model. Top links are selected on the GPU
        # from one copy of the pair values at every pair count, without building the pairs.
        fdr_native = top_k == 0
        use_gpu = device.type == 'cuda' and not fdr_native
        if isinstance(te_matrix, PairBlock):
            # the values of the computed pairs of a run with sources, read in place when the request uses
            # those sources on their device; for other sources or another GPU the pair values of the requested
            # sources are gathered from them on the requested GPU (zero for a source that the block does not hold,
            # the values of its (n, n) matrix), and for the CPU the (n, n) matrix is made on the host
            if (src_idx is not None and te_matrix.n == n and np.array_equal(src_idx, te_matrix.src_idx)
                    and _on_device(te_matrix.values, device, use_gpu, fdr, top_k)):
                return _infer_pairs(
                    te_matrix, variable_names, device, src_idx, use_gpu,
                    fdr=fdr, top_k=top_k, dpi_trim=dpi_trim,
                    dpi_trim_threshold=dpi_trim_threshold, batch_size=batch_size)
            if device.type == 'cuda' and te_matrix.n == n:
                return _infer_pairs(
                    _requested_pairs(te_matrix, src_idx, device), variable_names, device, src_idx, use_gpu,
                    fdr=fdr, top_k=top_k, dpi_trim=dpi_trim,
                    dpi_trim_threshold=dpi_trim_threshold, batch_size=batch_size)
            te_matrix = te_matrix.to_host()
        from tenex._memory_plan import record_route
        if isinstance(te_matrix, torch.Tensor) and te_matrix.is_cuda:
            if _on_device(te_matrix, device, use_gpu, fdr, top_k):
                record_route("fdr.resident")
                return _infer_resident(
                    te_matrix, variable_names, device, src_idx, n_pairs, use_gpu,
                    fdr=fdr, top_k=top_k, dpi_trim=dpi_trim,
                    dpi_trim_threshold=dpi_trim_threshold, batch_size=batch_size)
            te_matrix = te_matrix.cpu().numpy()
        te_matrix = np.asarray(te_matrix, dtype=np.float32)
        if device.type == 'cuda' and _host_matrix_fits(te_matrix, n_pairs, device, dpi_trim):
            # a host matrix thresholded on the GPU: its device copy goes through the device selection
            record_route("fdr.device_copy")
            return _infer_resident(
                torch.from_numpy(np.ascontiguousarray(te_matrix)).to(device), variable_names, device, src_idx,
                n_pairs, use_gpu, fdr=fdr, top_k=top_k, dpi_trim=dpi_trim, dpi_trim_threshold=dpi_trim_threshold,
                batch_size=batch_size)

        # The pair values and the kept pairs come straight from the matrix: the n * (n - 1) pairs are never built
        # (same values, order and types as build_pairs).
        record_route("fdr.host")
        te_cut, pairs_cut = threshold_matrix(te_matrix, variable_names, sources, fdr=fdr, top_k=top_k)
        grn = make_grn(variable_names, pairs_cut, te_cut)
        vprint(f"[TENEX] inference(fdr): {len(grn)} links after thresholding")

        if not dpi_trim:
            return grn

        trimmed_grn = _trim(te_matrix, variable_names, pairs_cut, te_cut,
                            device=device, batch_size=batch_size,
                            dpi_trim_threshold=dpi_trim_threshold)
        vprint(f"[TENEX] inference(fdr): {len(trimmed_grn)} links after trimming")
        return grn, trimmed_grn


def _host_matrix_fits(te_matrix, n_pairs, device, dpi_trim):
    """Whether a host matrix is thresholded on ``device``: its float32 device copy and the fixed arrays of the
    least unit of the native selection (_selection_bytes) fit the memory that the process can take there. The later stages plan their own memory there (the
    candidates or the z-scores in place, the selected ids, the edges in chunks, DPI in passes), so the selection
    and the trimming do not need more."""
    if GPU_PAIR_LIMIT is not None:
        return n_pairs <= GPU_PAIR_LIMIT
    from tenex._memory_plan import device_room
    from tenex._memory_plan import device_reserved_bytes
    matrix_bytes = 4 * int(np.prod(np.shape(te_matrix)))
    return device_reserved_bytes(device, matrix_bytes) + _selection_bytes(n_pairs) <= device_room(device)


# The device page of cudaMalloc and the tasks of the native pair sums (kDevicePageBytes and kPairwiseTask of the native
# extension), the bit shift of the first buckets of its Benjamini-Hochberg search (tnx_fdr::kBucketShift) and the
# values of a chunk of its selection (kBlock x 64)
_DEVICE_PAGE = 2 << 20
_PAIRWISE_TASK = 16384
_BUCKET_SHIFT = 44
_SELECTION_CHUNK = 256 * 64


def _native_allocated_bytes(sizes) -> int:
    """The device bytes that cudaMalloc takes for allocations of ``sizes`` bytes made in this order in a context that
    holds no page yet (allocated_bytes of the native extension): an allocation of at most a page takes whole 512-byte
    units in the page of such allocations with the least room that holds it, the earliest of pages with equal room,
    else a new page; a larger one takes whole pages of its own."""
    large, rooms = 0, []
    for size in sizes:
        size = int(size)
        if size <= 0:
            continue
        if size > _DEVICE_PAGE:
            large += -(-size // _DEVICE_PAGE) * _DEVICE_PAGE
            continue
        units = -(-size // 512) * 512
        page = None
        for index, room in enumerate(rooms):
            if room >= units and (page is None or room < rooms[page]):
                page = index
        if page is None:
            rooms.append(_DEVICE_PAGE - units)
        else:
            rooms[page] -= units
    return large + len(rooms) * _DEVICE_PAGE


def _bh_bucket_count(fdr) -> int:
    """The first buckets of the native Benjamini-Hochberg search for ``fdr`` (tnx_fdr::bh_bucket_count): the leading
    bits of the float64 p-values below fdr, at most 261,889 for fdr up to 1."""
    import struct
    return (struct.unpack('<Q', struct.pack('<d', float(fdr)))[0] >> _BUCKET_SHIFT) + 1


def _selection_bytes(n_pairs, fdr=1.0) -> int:
    """The device memory of the least unit of the native selection of the FDR rule on ``n_pairs`` pair values, which
    the native extension allocates outside the PyTorch allocator (_native_allocated_bytes): the most of its steps, each
    of which frees its buffers before the next one.
    - The pair sums: an int64 offset, an int32 size and a float32 sum for each task of at most 16,384 values; the
      float64 block sums (blocks of 2^20 values) take a float64 sum in place of the float32 one.
    - The first counts of the Benjamini-Hochberg search: 8 bytes for each bucket of _bh_bucket_count(fdr).
    - Its finer counts at their least: two of 8 bytes, as the native search takes as many bits as the memory holds.
      Then a gather of one p-value and its cursor.
    - The selection: the count of each chunk of 16,384 values (8 bytes) and the ids of one chunk, which go to the
      host when no more fit.
    The candidates, the stored p-values, the gathers and the selected ids beyond these follow the memory that is
    left. fdr None or 1 gives the most buckets."""
    m = max(0, int(n_pairs))
    tasks = m // (_PAIRWISE_TASK // 2) + 2
    blocks = tasks + -(-m // (1 << 20))
    chunk = _SELECTION_CHUNK
    while -(-m // chunk) > (1 << 20):
        chunk *= 2
    steps = (
        (8 * tasks, 4 * tasks, 4 * tasks),
        (8 * blocks, 4 * blocks, 8 * blocks),
        (8 * _bh_bucket_count(1.0 if fdr is None else min(1.0, float(fdr))),),
        (8 * 2,),
        (8, 8),
        (8 * max(1, -(-m // chunk)), 8 * max(1, min(chunk, m))),
    )
    return max(_native_allocated_bytes(sizes) for sizes in steps)


def check_fdr_options(fdr, top_k):
    """fdr and top_k of the 'fdr' method, checked before any work and returned as (float, int): fdr is a finite
    number in (0, 1] and top_k an integer of at least 0 (Python or NumPy, 0 selects by fdr). A bool, a string or
    another type raises TypeError, a value outside the range (also NaN) ValueError."""
    if isinstance(fdr, (bool, np.bool_)) or not isinstance(fdr, (int, float, np.integer, np.floating)):
        raise TypeError(f"fdr must be a number in (0, 1]; got {fdr!r}")
    try:
        level = float(fdr)
    except OverflowError:                       # an integer beyond the float range
        level = float('inf')
    if not 0.0 < level <= 1.0:
        raise ValueError(f"fdr must be a finite number in (0, 1]; got {fdr!r}")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)):
        raise TypeError(f"top_k must be an integer >= 0; got {top_k!r}")
    if top_k < 0:
        raise ValueError(f"top_k must be an integer >= 0; got {top_k!r}")
    return level, int(top_k)


def _require_finite_pairs(te_matrix, n, src_idx, n_pairs):
    """ValueError when the value of a tested pair (an entry outside the diagonal, in the rows of the sources) is
    NaN or -inf, before anything is computed: a NaN would make every z-score NaN, and among the top links it
    would rank first. Returns the number of tested pairs whose value is +inf (the Gaussian TE of a pair with
    |r| = 1), which the FDR rule selects (_infer_infinite). The smallest and the largest entry are taken where the
    matrix is (NaN propagates to both); the pairs are searched only in a matrix with a value that is not finite."""
    if n_pairs == 0:
        return 0
    if isinstance(te_matrix, PairBlock):
        values = te_matrix.values
        values = values if isinstance(values, torch.Tensor) else torch.from_numpy(np.asarray(values))
        low, high = torch.aminmax(values)
        if bool(torch.isfinite(low)) and bool(torch.isfinite(high)):
            return 0
        values = values.reshape(-1)

        def count_chunk(start, stop):
            chunk = values[start:stop]
            return int((torch.isnan(chunk) | torch.isneginf(chunk)).sum()), int(torch.isposinf(chunk).sum())
        # the masks of a chunk, not of every pair
        count, infinite = _sum_chunks(count_chunk, values.numel(),
                                      _finite_check_chunk(values.numel(), _FINITE_CHECK_TENSORS, values.device),
                                      "fdr.finite_check_chunks")
    else:
        if isinstance(te_matrix, torch.Tensor):
            matrix = te_matrix.contiguous()
            low, high = torch.aminmax(matrix.reshape(-1))
            if bool(torch.isfinite(low)) and bool(torch.isfinite(high)):
                return 0
            # the rows of the sources a block at a time (a copy of the rows and their masks), the diagonal entries
            # of the block set to 0
            rows = torch.arange(n, device=matrix.device) if src_idx is None else torch.as_tensor(
                np.asarray(src_idx, dtype=np.int64), device=matrix.device)

            def count_rows(start, stop):
                block = matrix[rows[start:stop]]
                block[torch.arange(stop - start, device=matrix.device), rows[start:stop]] = 0
                return int((torch.isnan(block) | torch.isneginf(block)).sum()), int(torch.isposinf(block).sum())
            count, infinite = _sum_chunks(count_rows, len(rows), _finite_check_chunk(
                len(rows), tuple(n * size for size in (matrix.element_size(),) + _FINITE_CHECK_TENSORS),
                matrix.device, n), "fdr.finite_check_chunks")
        else:
            with np.errstate(over='ignore'):            # a value beyond the float32 range is refused below
                matrix = np.asarray(te_matrix, dtype=np.float32)
            if np.isfinite(matrix.min()) and np.isfinite(matrix.max()):
                return 0
            # the rows of the sources a block at a time (a copy of the rows and their masks), the diagonal entries
            # of the block set to 0
            rows = np.arange(n) if src_idx is None else np.asarray(src_idx, dtype=np.int64)
            count = infinite = 0
            from tenex._memory_plan import host_room
            from tenex._memory_plan import items
            step = items(len(rows), n * (matrix.itemsize + _FINITE_CHECK_BYTES), host_room())
            for start in range(0, len(rows), step):
                block = matrix[rows[start:start + step]]
                block[np.arange(len(block)), rows[start:start + step]] = 0
                count += int((np.isnan(block) | np.isneginf(block)).sum())
                infinite += int(np.isposinf(block).sum())
                del block
    if count == 0:
        return infinite                             # +inf values, or only the diagonal or rows that are not tested
    raise ValueError(f"FDR needs TE values that are not NaN or -inf, and {count} "
                     f"of {n_pairs} tested pairs hold such values")


# Bytes for each value of a chunk of the search of _require_finite_pairs besides a copy of the value: the masks of
# NaN and -inf and their union, and the int64 copy of a mask that its sum makes (each a tensor of its own).
_FINITE_CHECK_TENSORS = (1, 1, 1, 8)
_FINITE_CHECK_BYTES = sum(_FINITE_CHECK_TENSORS)


def _finite_check_chunk(count, per_tensor, device, values_per_item=1):
    """The items (pair values, or rows of ``values_per_item`` values) of one chunk of the search of
    _require_finite_pairs among ``count`` on ``device``, each holding ``per_tensor[i]`` bytes of tensor i: as many as
    the memory available there holds in the segments of the PyTorch allocator (_GATHER_CHUNK values when it is
    set)."""
    if _GATHER_CHUNK is not None:
        return max(1, int(_GATHER_CHUNK) // int(values_per_item))
    from tenex._memory_plan import room
    from tenex._memory_plan import tensor_items
    return tensor_items(count, per_tensor, room(device), device=device)


def _each_chunk(work, total, step, name=None):
    """``work(start, stop)`` for the chunks [start, stop) of ``total`` items in order, ``step`` items each; a chunk
    that the device allocator cannot take (its cached memory in pieces) is split in halves until it fits. ``work``
    keeps its results only when it returns, so the results do not depend on the chunks. ``name``: the step of the
    report of the pieces (tenex._memory_plan.plan_report), with the chunks that ran."""
    start = 0
    pieces = 0
    while start < total:
        stop = min(total, start + step)
        try:
            work(start, stop)
        except torch.cuda.OutOfMemoryError:
            if step == 1:
                raise
            step = max(1, step // 2)
            continue
        start = stop
        pieces += 1
    if name is not None:
        from tenex._memory_plan import record_pieces
        record_pieces(name, max(1, pieces), 1)


def _sum_chunks(work, total, step, name=None):
    """The sums of the pairs of numbers that ``work(start, stop)`` gives for the chunks of _each_chunk."""
    sums = [0, 0]

    def add(start, stop):
        first, second = work(start, stop)
        sums[0] += first
        sums[1] += second
    _each_chunk(add, total, step, name)
    return sums[0], sums[1]


def _infer_infinite(te_matrix, variable_names, device, src_idx, m, *, fdr, dpi_trim, dpi_trim_threshold,
                    batch_size):
    """FDRMethod.infer (FDR thresholding) of a TE matrix whose tested pairs hold +inf values (the Gaussian TE of
    pairs with |r| = 1). The z-score of a finite value takes the moments of the finite values only, by the rule of
    fdr_select_cpu (the float32 mean and standard deviation of pairwise_moments when _float32_moments_trusted
    accepts them, else the float64 moments of _float64_zscores). A +inf value has the z-score +inf and the p-value
    0, and the Benjamini-Hochberg step runs over all m tested pairs, so every +inf pair is selected and the finite
    pairs are selected with their ranks after the +inf ones. On a GPU the selection runs where the values are
    (_infinite_select_device, the same pairs as the host route), and a host matrix goes to the device when its copy
    and the finite values fit there (_host_matrix_fits); otherwise, and for an fdr without a candidate threshold,
    the pair values are copied to the host once, or read in chunks that the available host memory holds when the
    arrays of the whole selection do not fit it (_infinite_select_host_chunks, the same pairs and values). DPI trims
    the selected edges with the rule of _trim (the evaluation of positive values, +inf included, without the n x n
    matrix of the edges)."""
    n = len(variable_names)
    if device.type == 'cuda':
        given = te_matrix
        if isinstance(te_matrix, np.ndarray) and te_matrix.ndim == 2 and _host_matrix_fits(te_matrix, m, device,
                                                                                            False):
            # a host matrix whose device copy and finite values fit the device: the device route on that copy
            given = torch.from_numpy(np.ascontiguousarray(te_matrix, dtype=np.float32)).to(device)
        found = _infinite_select_device(given, n, src_idx, m, fdr, device)
        del given
        if found is not None:
            return _infinite_edges(found, variable_names, device, src_idx, dpi_trim, dpi_trim_threshold, batch_size)
    if isinstance(te_matrix, PairBlock) and src_idx is not None and te_matrix.n == n \
            and np.array_equal(src_idx, te_matrix.src_idx):
        values = te_matrix.values
        values = (values.cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values))
        values = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
        if not _infinite_host_fits(m):
            found = _infinite_select_host_chunks(lambda start, stop: values[start:stop], lambda index: values[index],
                                                 m, fdr)
            return _infinite_host_edges(found, variable_names, device, src_idx, dpi_trim, dpi_trim_threshold,
                                        batch_size)
    else:
        if isinstance(te_matrix, PairBlock):
            te_matrix = te_matrix.to_host()
        if isinstance(te_matrix, torch.Tensor):
            te_matrix = te_matrix.cpu().numpy()
        te_matrix = np.asarray(te_matrix, dtype=np.float32)
        if not _infinite_host_fits(m):
            from tenex.inference import _pair_value_block
            # the pair values and the arrays of the selection do not fit the available host memory: the same
            # selection on chunks of the pair values read from the rows of the matrix
            found = _infinite_select_host_chunks(lambda start, stop: _pair_value_block(te_matrix, src_idx, start,
                                                                                       stop),
                                                 lambda index: _matrix_at(te_matrix, index, n, src_idx), m, fdr)
            return _infinite_host_edges(found, variable_names, device, src_idx, dpi_trim, dpi_trim_threshold,
                                        batch_size)
        values = pair_values(te_matrix, src_idx)
    plus = np.flatnonzero(np.isposinf(values))
    finite = np.delete(values, plus) if len(plus) else values
    count = finite.size
    # position in the pairs of the finite value at position c of the finite values
    shifted = plus - np.arange(len(plus))

    def positions(c):
        return c + np.searchsorted(shifted, c, side='right')

    threshold = _candidate_threshold(fdr)
    scores, cand = [], []
    if count:
        with np.errstate(over='ignore', invalid='ignore'):
            mean, std = pairwise_moments(finite)
        if _float32_moments_trusted(count, mean, std):
            z = (finite - mean) / std
        else:
            pivot, center, scale = _float64_moments(_host_block_sums(lambda a, b: finite[a:b], count), finite[0],
                                                    count)
            z = None if scale == 0.0 else np.concatenate(
                [_host_zscores(finite[a:a + _FLOAT64_BLOCK], pivot, center, scale)
                 for a in range(0, count, _FLOAT64_BLOCK)])
        if z is not None:
            keep = np.arange(count) if threshold is None else np.flatnonzero(z > threshold)
            scores.append(np.asarray(z[keep], dtype=np.float32))
            cand.append(positions(keep))
            del z
    scores.append(np.full(len(plus), np.inf, dtype=np.float32))
    cand.append(plus.astype(np.int64))
    ids = np.concatenate(cand).astype(np.int64)
    z_all = np.concatenate(scores)
    order = np.argsort(ids, kind='stable')
    idx = np.asarray(_select_candidates(z_all[order], ids[order], m, fdr), dtype=np.int64)
    idx = np.sort(idx)
    pairs_cut = pairs_at(idx, n, src_idx)
    te_cut = values[idx]
    grn = make_grn(variable_names, pairs_cut, te_cut)
    vprint(f"[TENEX] inference(fdr): {len(grn)} links after thresholding ({len(plus)} pairs with TE +inf)")
    if not dpi_trim:
        return grn
    trimmed_grn = _trim(np.empty((n, 0), dtype=np.float32), variable_names, pairs_cut, te_cut, device=device,
                        batch_size=batch_size, dpi_trim_threshold=dpi_trim_threshold)
    vprint(f"[TENEX] inference(fdr): {len(trimmed_grn)} links after trimming")
    return grn, trimmed_grn


# Host bytes for each pair value of the host route of _infer_infinite on whole arrays: the pair values (4), the +inf
# mask (1), the finite values (4), the deviations of the standard deviation (4), the z-scores and the temporary of
# their quotient (8) and the candidate mask (1). The chunks of _infinite_select_host_chunks take the copy of the rows
# of a chunk and its mask (5), the pair values (4), the +inf mask (1), the finite values (4), the z-scores and the
# temporary of their quotient (8), the candidate mask (1) and the positions of the candidates (8).
_INFINITE_HOST_BYTES = 22
_INFINITE_HOST_CHUNK_BYTES = 31


def _infinite_host_fits(m) -> bool:
    """Whether the host route of _infer_infinite on whole arrays of the m pair values fits the available host memory
    (unknown: it is taken)."""
    from tenex._memory_plan import host_room
    room = host_room()
    return room is None or _INFINITE_HOST_BYTES * int(m) <= room


def _matrix_at(matrix, index, n, src_idx):
    """The values of the pairs at positions index (the order of pair_values) read from the host matrix."""
    pairs = pairs_at(np.asarray(index, dtype=np.int64), n, src_idx)
    return matrix[pairs[:, 0], pairs[:, 1]]


def _host_pairwise_sum(read, count, step, term=None):
    """pairwise_sum (tenex._pairwise_sum) of the values read(a, b) (a .. b - 1 of count values), or of term(values)
    (elementwise), bit for bit, reading at most step values at a time: the pairwise sum of the whole vector, a block
    of more than 128 values as its first half (n / 2 rounded down to a multiple of 8) and its second half added in
    the type of the values, from the identity 0. A part of at most step values is a whole block of that recursion
    and is summed by pairwise_sum (a block of at most 128 values always); a zero of either sign at a block changes no
    other sum."""
    step = max(int(step), 128)

    def block(start, size):
        if size <= step:
            return pairwise_sum(read(start, start + size), term)
        half = size // 2
        half -= half % 8
        left = block(start, half)
        return left.dtype.type(left + block(start + half, size - half))
    if count == 0:
        return np.float32(0.0)
    total = block(0, int(count))
    return total.dtype.type(total.dtype.type(0.0) + total)


def _host_block_sums_chunks(read, count, step):
    """_host_block_sums (the float64 sums of _float64_moments, one for each block of _FLOAT64_BLOCK values) with each
    block summed from parts of at most step values (_host_pairwise_sum): the same sums."""
    def block_sums(pivot, center, squared):
        def term(values):
            deviation = values.astype(np.float64) - pivot
            if squared:
                deviation = deviation - center
                deviation = deviation * deviation
            return deviation
        for start in range(0, count, _FLOAT64_BLOCK):
            size = min(start + _FLOAT64_BLOCK, count) - start
            yield _host_pairwise_sum(lambda a, b: read(start + a, start + b), size, step, term)
    return block_sums


def _infinite_select_host_chunks(read, read_at, m, fdr):
    """The selection of the host route of _infer_infinite from the m pair values read in chunks (read(start, stop)
    float32, read_at(index) at given positions), as many values at a time as the available host memory holds: the
    positions of the +inf values, the float32 moments of the finite values (_host_pairwise_sum: the sums of
    pairwise_moments over the finite values), else their float64 moments, the z-scores and candidates of each chunk
    and the Benjamini-Hochberg step over every candidate. The same pairs and values as the whole arrays; (selected pair
    indices, their values)."""
    from tenex._memory_plan import host_room
    from tenex._memory_plan import items

    def step():
        return items(m, _INFINITE_HOST_CHUNK_BYTES, host_room())
    plus = []
    size = step()
    for start in range(0, m, size):
        plus.append(np.flatnonzero(np.isposinf(read(start, min(m, start + size)))) + start)
    plus = np.concatenate(plus).astype(np.int64) if plus else np.empty(0, dtype=np.int64)
    count = m - len(plus)
    shifted = plus - np.arange(len(plus))

    def positions(c):
        return c + np.searchsorted(shifted, c, side='right')

    def finite_at(c0, c1):
        """The finite values c0 .. c1 - 1 (in the order of the pairs)."""
        if c1 <= c0:
            return np.empty(0, dtype=np.float32)
        p0, p1 = int(positions(c0)), int(positions(c1 - 1)) + 1
        chunk = np.asarray(read(p0, p1), dtype=np.float32)
        return chunk if p1 - p0 == c1 - c0 else chunk[~np.isposinf(chunk)]
    threshold = _candidate_threshold(fdr)
    scores, cand = [], []
    if count:
        n64 = np.float64(count)
        with np.errstate(over='ignore', invalid='ignore'):
            # the mean and the standard deviation of pairwise_moments (float32 sums, float64 quotients rounded to
            # float32)
            total = _host_pairwise_sum(finite_at, count, step())
            mean = np.float32(np.float64(total) / n64)

            def squared(values):
                deviation = values - mean
                deviation *= deviation
                return deviation
            squares = _host_pairwise_sum(finite_at, count, step(), squared)
            std = np.sqrt(np.float32(np.float64(squares) / n64))
        trusted = _float32_moments_trusted(count, mean, std)
        if not trusted:
            pivot, center, scale = _float64_moments(_host_block_sums_chunks(finite_at, count, step()),
                                                    finite_at(0, 1)[0], count)
        if trusted or scale != 0.0:
            size = step()
            for start in range(0, count, size):
                values = finite_at(start, min(count, start + size))
                if trusted:
                    with np.errstate(over='ignore', invalid='ignore'):
                        z = (values - mean) / std
                else:
                    z = _host_zscores(values, pivot, center, scale)
                keep = np.arange(len(z)) if threshold is None else np.flatnonzero(z > threshold)
                scores.append(np.asarray(z[keep], dtype=np.float32))
                cand.append(positions(keep + start))
                del values, z
    scores.append(np.full(len(plus), np.inf, dtype=np.float32))
    cand.append(plus)
    ids = np.concatenate(cand).astype(np.int64)
    z_all = np.concatenate(scores)
    order = np.argsort(ids, kind='stable')
    idx = np.sort(np.asarray(_select_candidates(z_all[order], ids[order], m, fdr), dtype=np.int64))
    return idx, np.asarray(read_at(idx), dtype=np.float32), len(plus)


def _infinite_host_edges(found, variable_names, device, src_idx, dpi_trim, dpi_trim_threshold, batch_size):
    """The GRNs of _infer_infinite from the selection of _infinite_select_host_chunks."""
    n = len(variable_names)
    idx, te_cut, n_plus = found
    pairs_cut = pairs_at(idx, n, src_idx)
    grn = make_grn(variable_names, pairs_cut, te_cut)
    vprint(f"[TENEX] inference(fdr): {len(grn)} links after thresholding ({n_plus} pairs with TE +inf)")
    if not dpi_trim:
        return grn
    trimmed_grn = _trim(np.empty((n, 0), dtype=np.float32), variable_names, pairs_cut, te_cut, device=device,
                        batch_size=batch_size, dpi_trim_threshold=dpi_trim_threshold)
    vprint(f"[TENEX] inference(fdr): {len(trimmed_grn)} links after trimming")
    return grn, trimmed_grn


def _infinite_select_device(te_matrix, n, src_idx, m, fdr, device):
    """The selection of _infer_infinite on the GPU: (selected pair indices, their values), both on the device, or
    None where the host route runs (a matrix on another device, fdr without a candidate threshold, candidates that
    do not fit the device memory beside the finite values, or a device without the memory for the finite values).
    The pair values are read where they are, in chunks that the memory available on the device holds
    (_infinite_chunk): the positions of the +inf values are found and the finite values are written in their order
    into one float32 vector (the only copy, no index or mask of every pair). The moments, the candidates and their
    z-scores of the finite values come from the native functions of _fdr_select_values (the pairwise sums of
    tenex._pairwise_sum, the same bits as the host route); the +inf pairs join the candidates with the z-score +inf
    before the Benjamini-Hochberg step over all m pairs. The values of the selected pairs are read from the matrix
    (or the pair values) at the end."""
    from tenex.native import _native_extension
    native = _native_extension()
    if not hasattr(native, 'value_candidates'):
        return None
    zc = _candidate_threshold(fdr)
    if zc is None:
        return None
    if isinstance(te_matrix, PairBlock):
        if not (src_idx is not None and te_matrix.n == n and np.array_equal(src_idx, te_matrix.src_idx)
                and isinstance(te_matrix.values, torch.Tensor) and te_matrix.values.device == device):
            return None
        flat = te_matrix.values.reshape(-1)

        def read(start, stop):
            return flat[start:stop].to(torch.float32)

        def read_at(index):
            return flat[index].to(torch.float32)
    elif isinstance(te_matrix, torch.Tensor) and te_matrix.is_cuda and te_matrix.device == device:
        matrix = te_matrix
        rows = None if src_idx is None else torch.as_tensor(np.asarray(src_idx, dtype=np.int64), device=device)

        def read(start, stop):
            return _device_pair_chunk(matrix, n, rows, start, stop).to(torch.float32)

        def read_at(index):
            sources_t, targets_t = _device_pairs_at(index, n, src_idx)
            return matrix[sources_t, targets_t].to(torch.float32)
    else:
        return None
    try:
        return _infinite_select_chunks(read, read_at, m, fdr, zc, native, device)
    except torch.cuda.OutOfMemoryError:
        # an allocation beyond the plan (the candidates of the native step) did not fit: the host route (the same
        # pairs)
        release_cache(device)
        return None


def _infinite_select_chunks(read, read_at, m, fdr, zc, native, device):
    """_infinite_select_device on the pair values that ``read(start, stop)`` gives as float32 chunks (and
    ``read_at(index)`` at given positions); None when the finite values do not fit the device."""
    from tenex._memory_plan import device_room
    plus = []

    def find(start, stop):
        plus.append(torch.nonzero(torch.isposinf(read(start, stop))).reshape(-1) + start)
    _each_chunk(find, m, _infinite_chunk(m, device), "fdr.infinite_chunks")
    plus = torch.cat(plus)
    count = m - int(plus.numel())
    if _infinite_finite_bytes(count, device) > device_room(device):
        return None                             # the finite values do not fit: the host route (the same pairs)
    finite = torch.empty(count, dtype=torch.float32, device=device)
    offset = [0]

    def copy(start, stop):
        chunk = read(start, stop)
        chunk = chunk[~torch.isposinf(chunk)]
        finite[offset[0]:offset[0] + chunk.numel()] = chunk
        offset[0] += int(chunk.numel())
    _each_chunk(copy, m, _infinite_chunk(m, device), "fdr.infinite_copy_chunks")  # (planned again beside the values)
    ids, scores = [], []
    if count:
        n64 = np.float64(count)
        total = np.float32(native.numpy_pairwise_sum(finite))
        mean = np.float32(np.float64(total) / n64)
        squares = np.float32(native.numpy_pairwise_sum(finite, True, float(mean)))
        std = np.sqrt(np.float32(np.float64(squares) / n64))
        moments = (float(mean), float(std))
        if not _float32_moments_trusted(count, mean, std):
            moments = _float64_device_moments(
                lambda pivot, center, squared: native.numpy_float64_block_sums(finite, pivot, center, squared,
                                                                               _FLOAT64_BLOCK), finite, count)
        if moments is not None:
            found = native.value_candidates(finite, moments, float(zc), -1, True)
            if found is None:
                return None
            cand, z = found
            # the position among the pairs of the finite value at position c of the finite values
            shifted = plus - torch.arange(len(plus), device=device, dtype=plus.dtype)
            ids.append(cand + torch.searchsorted(shifted, cand, right=True))
            scores.append(z.to(torch.float32))
            del cand, z
    del finite
    ids.append(plus)
    scores.append(torch.full((len(plus),), float('inf'), dtype=torch.float32, device=device))
    ids = torch.cat(ids)
    z = torch.cat(scores)
    order = torch.sort(ids).indices
    ids, z = ids[order].contiguous(), z[order].contiguous()
    selected = _native_bh(z, ids, m, fdr)
    if selected is None:
        selected = _scipy_bh(lambda start, stop: z[start:stop].cpu().numpy(), int(z.numel()), m, fdr, ids, device,
                             True)
    selected = torch.sort(torch.as_tensor(selected, device=device).reshape(-1)).values
    return selected, read_at(selected)


# Pair values read at a time by _infinite_select_device and searched at a time by _require_finite_pairs: None plans
# them from the memory that the process can take where they are (_DEVICE_PAIR_CHUNK_BYTES and
# _INFINITE_CHUNK_EXTRA_BYTES for each value), an integer sets the number (tests of the chunks).
_GATHER_CHUNK = None
# Bytes of the temporaries of _device_pair_chunk for each pair value, a tensor each: the int64 positions, rows,
# columns and their intermediate results and the float32 values.
_DEVICE_PAIR_CHUNK_TENSORS = (8, 8, 8, 8, 8, 4, 4)
_DEVICE_PAIR_CHUNK_BYTES = sum(_DEVICE_PAIR_CHUNK_TENSORS)
# Bytes for each pair value of a chunk of _infinite_select_chunks besides those of _device_pair_chunk: the float32
# conversion of a value of another type, its +inf mask and the negation, the int64 index of the finite values and
# their float32 copy.
_INFINITE_CHUNK_EXTRA_TENSORS = (4, 1, 1, 8, 4)
_INFINITE_CHUNK_EXTRA_BYTES = sum(_INFINITE_CHUNK_EXTRA_TENSORS)


def _infinite_finite_bytes(count, device=None):
    """Device bytes that _infinite_select_chunks needs for ``count`` finite values: their float32 copy and one
    pair value of a chunk read next to it, in the segments of the PyTorch allocator beside the held free blocks of
    ``device`` (device_reserved_bytes)."""
    from tenex._memory_plan import device_reserved_bytes
    return device_reserved_bytes(device, 4 * int(count), *_DEVICE_PAIR_CHUNK_TENSORS,
                                 *_INFINITE_CHUNK_EXTRA_TENSORS)


def _infinite_chunk(count, device):
    """The pair values of one chunk that _infinite_select_chunks reads from ``count`` values on ``device``: as many
    as the memory available there holds (_GATHER_CHUNK when it is set). The selection does not depend on it."""
    if _GATHER_CHUNK is not None:
        return max(1, int(_GATHER_CHUNK))
    from tenex._memory_plan import device_room
    from tenex._memory_plan import tensor_items
    return tensor_items(count, _DEVICE_PAIR_CHUNK_TENSORS + _INFINITE_CHUNK_EXTRA_TENSORS, device_room(device), device=device)


def _infinite_edges(found, variable_names, device, src_idx, dpi_trim, dpi_trim_threshold, batch_size):
    """The GRNs of _infer_infinite from the selection of _infinite_select_device."""
    n = len(variable_names)
    index, values_t = found
    sources_t, targets_t = _device_pairs_at(index, n, src_idx)
    pairs_cut = _host_pairs(sources_t, targets_t, src_idx)
    te_cut = values_t.cpu().numpy()
    del sources_t, targets_t, values_t, index
    grn = make_grn(variable_names, pairs_cut, te_cut)
    vprint(f"[TENEX] inference(fdr): {len(grn)} links after thresholding (TE +inf values)")
    if not dpi_trim:
        return grn
    trimmed_grn = _trim(np.empty((n, 0), dtype=np.float32), variable_names, pairs_cut, te_cut, device=device,
                        batch_size=batch_size, dpi_trim_threshold=dpi_trim_threshold)
    vprint(f"[TENEX] inference(fdr): {len(trimmed_grn)} links after trimming")
    return grn, trimmed_grn


def _on_device(te_matrix, device, use_gpu, fdr, top_k) -> bool:
    """Whether a device-resident TE matrix is thresholded where it is.

    Decided before any computation from the request alone. The matrix stays
    on its device when the request names that device: top links (the order
    of top_links on the device) and FDR thresholding at every fdr (the
    arithmetic of the NumPy path), at every pair count.
    """
    if device.type != 'cuda' or te_matrix.device != device:
        return False
    if use_gpu:
        return True
    return top_k == 0


def _device_pair_chunk(matrix, n, rows, start, stop):
    """pair_values(matrix, src_idx)[start:stop] on the device: a float32 copy of these pair values only, gathered
    from the matrix (the matrix is not written)."""
    index = torch.arange(start, stop, device=matrix.device, dtype=torch.long)
    block = torch.div(index, n - 1, rounding_mode='floor')
    rest = index - block * (n - 1)
    del index
    sources = block if rows is None else rows[block]
    del block
    return matrix[sources, rest + (rest >= sources)]


def _device_pairs_at(index, n, src_idx):
    """pairs_at(index, n, src_idx) on the device: (sources, targets) as int64 tensors."""
    block = torch.div(index, n - 1, rounding_mode='floor')
    rest = index - block * (n - 1)
    src = block if src_idx is None else torch.as_tensor(
        np.asarray(src_idx, dtype=np.int64), device=index.device)[block]
    return src, rest + (rest >= src)


def _host_pairs(sources, targets, src_idx):
    """The (k, 2) host array of pairs_at (int32 without sources, else the type of the source indices)."""
    dtype = np.int32 if src_idx is None else np.asarray(src_idx).dtype
    torch_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
    return torch.stack((sources, targets), dim=1).to(torch_dtype).cpu().numpy()


# The native upper-tail p-values are compared with SciPy before their first use on a device on these float32
# values: 65,536 bit patterns spread over the whole range (NaN excluded) and the 131,072 values from
# z = 2.0693805 (bits 0x400470bb), where the builds of exp with and without fused multiply-adds give different
# p-values for four of them.
_UPPER_TAIL_BUILD = {}
# The probe goes to the device in pieces of this many values: a piece (256 KiB) and its float64 p-values (512 KiB)
# come from the 2 MiB segments of the small pool of the PyTorch allocator. The p-values are elementwise, the same in
# pieces of any size.
_PROBE_PIECE = 1 << 16


def _upper_tail_probe():
    spread = np.arange(0, 1 << 32, 65537, dtype=np.uint64).astype(np.uint32)
    run = np.arange(0x400470bb, 0x400470bb + (1 << 17), dtype=np.uint64).astype(np.uint32)
    z = np.concatenate((spread, run)).view(np.float32)
    return z[~np.isnan(z)]


def _native_upper_tail(device):
    """The exp build (True: with fused multiply-adds) with which the native p-values equal
    1.0 - scipy.stats.norm.cdf(z) on this device, or None (SciPy converts the z-scores).

    The native extension converts the z-scores with a port of the ndtr of SciPy (fdr_select.h) whose exp is
    that of the GNU C library in the build that this process uses (host_exp_variant). Before its first use on
    a device the port is compared bit for bit with SciPy on a fixed probe; another C library or another SciPy
    build (any difference) keeps the SciPy conversion. Decided once for each device."""
    key = (device.type, device.index)
    if key in _UPPER_TAIL_BUILD:
        return _UPPER_TAIL_BUILD[key]
    build = None
    if device.type == 'cuda':
        native = _native_pipeline()
        if hasattr(native, 'bh_select'):
            variant = int(native.host_exp_variant())
            if variant >= 0:
                import scipy.stats
                z = _upper_tail_probe()
                ref = 1.0 - scipy.stats.norm.cdf(z)
                got = np.empty(z.shape, dtype=np.float64)
                for start in range(0, z.size, _PROBE_PIECE):
                    piece = torch.from_numpy(z[start:start + _PROBE_PIECE]).to(device)
                    got[start:start + piece.numel()] = native.upper_tail_pvalues(piece, bool(variant)).cpu().numpy()
                    del piece
                if np.array_equal(ref.view(np.uint64), got.view(np.uint64)):
                    build = bool(variant)
            if build is None:
                _note_scipy_fallback('cuda')
    _UPPER_TAIL_BUILD[key] = build
    return build


def _native_bh(z, ids, m, fdr):
    """The ids (positions when ids is None) of the candidates that the Benjamini-Hochberg step of
    fdr_select_cpu keeps, as an int64 tensor on the device of z, computed natively (p-values of the candidates
    and the cutoff without sorting them all); None when the native p-values are not those of SciPy here."""
    build = _native_upper_tail(z.device)
    if build is None:
        return None
    selected, _ = _native_pipeline().bh_select(z.contiguous(), ids, int(m), float(fdr), build)
    return selected


def _native_bh_all(select, device):
    """The positions (int64 tensor on ``device``) that the Benjamini-Hochberg step of fdr_select_cpu keeps among
    every z-score, with ``select(build)`` the native call that computes the z-scores from the pair values in place
    (bh_select_pairs or bh_select_values), or None when the native p-values are not those of SciPy here."""
    build = _native_upper_tail(device)
    if build is None:
        return None
    selected, _ = select(build)
    return selected


def _fdr_select_values(values, fdr, on_device=False, target_major=0):
    """The positions that fdr_select_cpu(values on the host, fdr) keeps, for a contiguous float32 vector of pair
    values on a GPU: the same selection, with the values read in place and never written. With ``target_major`` =
    n > 0 the vector holds the n (n - 1) pair values of a native run without sources (target by target), which are
    read in place in the pair order of build_pairs: the positions are those of build_pairs.

    The moments are the native pair sums of the values (float64 block sums
    when float32 cannot be trusted with them), the candidates come with their
    z-scores from value_candidates, and when every z-score is needed (fdr
    from 0.5 on, or fdr at most 6.575354440976593e-18, where _candidate_threshold
    gives no threshold) or the candidates do not fit the device memory, the native
    Benjamini-Hochberg step computes them from the values (_native_bh_all).
    When the native p-values are not those of SciPy here, SciPy converts the
    z-scores of the same candidates, or of every value, chunk by chunk on the
    host (_scipy_bh).
    """
    from tenex.native import _native_extension
    native = _native_extension()
    m = int(values.numel())
    order = int(target_major)
    n64 = np.float64(m)
    total = np.float32(native.numpy_pairwise_sum(values, False, 0.0, order))
    mean = np.float32(np.float64(total) / n64)
    squares = np.float32(native.numpy_pairwise_sum(values, True, float(mean), order))
    std = np.sqrt(np.float32(np.float64(squares) / n64))
    moments = (float(mean), float(std))
    if not _float32_moments_trusted(m, mean, std):
        # the first value of build_pairs: the pair 0 -> 1, the first value of target 1 in the target-major order
        first = values[order - 1:order] if order else values
        moments = _float64_device_moments(
            lambda pivot, center, squared: native.numpy_float64_block_sums(values, pivot, center, squared,
                                                                           _FLOAT64_BLOCK, order), first, m)
        if moments is None:                     # every value the same: no pair
            return _host_selection(np.empty(0, dtype=np.int64), values.device, on_device)
    zc = _candidate_threshold(fdr)
    # the candidates when they fit the device memory (planned), else None
    found = None if zc is None else native.value_candidates(values, moments, float(zc), -1, True, order)
    if found is None:
        # every z-score is needed, or the candidates do not fit: every z-score in place (the same selection)
        selected = _native_bh_all(lambda build: native.bh_select_values(values, moments, float(fdr), build, 0, order),
                                  values.device)
        if selected is None:
            read = ((lambda start, stop: _target_major_chunk(values, order, start, stop)) if order
                    else (lambda start, stop: values[start:stop].clone()))
            return _scipy_bh(_zscore_reader(read, moments, native, values.device), m, m, fdr, None, values.device,
                             on_device)
    else:
        cand_t, z_t = found
        del found
        selected = _native_bh(z_t, cand_t, m, fdr)
        if selected is None:
            return _scipy_bh(lambda start, stop: z_t[start:stop].cpu().numpy(), int(z_t.numel()), m, fdr, cand_t,
                             values.device, on_device)
        del cand_t, z_t
    return selected if on_device else selected.cpu().numpy()


def _target_major_chunk(values, n, start, stop):
    """The pair values of build_pairs [start, stop) of the target-major pair values of a native run without sources
    (a float32 copy of these values only): pair (row, column) is value column (n - 1) + row - (row > column)."""
    index = torch.arange(start, stop, device=values.device, dtype=torch.long)
    rows = torch.div(index, n - 1, rounding_mode='floor')
    rest = index - rows * (n - 1)
    del index
    columns = rest + (rest >= rows)
    del rest
    return values[columns * (n - 1) + rows - (rows > columns).to(torch.long)]


def _zscore_reader(read, moments, native, device):
    """``read_z`` of _scipy_bh: the float32 z-scores of the 'fdr' method (the operations of the native z-scores)
    of the pair values that ``read(start, stop)`` gives as a new float32 tensor (a copy of those values only,
    written here), as a host array. ``moments``: (mean, scale) of float32 z-scores or (pivot, center, scale) of
    float64 ones."""
    if len(moments) == 3:
        def read_z(start, stop):
            chunk = read(start, stop)
            native.float64_zscores(chunk, *moments)
            return chunk.cpu().numpy()
        return read_z
    mean = torch.tensor(moments[0], dtype=torch.float32, device=device)
    scale = torch.tensor(moments[1], dtype=torch.float32, device=device)

    def read_z(start, stop):
        return read(start, stop).sub_(mean).div_(scale).cpu().numpy()
    return read_z


# The SciPy conversion (the native p-values differ from SciPy here) reads the z-scores in chunks of _SCIPY_CHUNK and
# finds the cutoff with the search of the native step (tenex/csrc/fdr_select.h, bh_search): the p-values below fdr
# counted in buckets of their leading bits (_BUCKET_SHIFT), at most _GATHER_LIMIT of them gathered and sorted at a
# time, and a bucket of more of them split into 2^_REFINE_BITS buckets. None plans both sizes from the available
# memory (_SCIPY_POSITION_BYTES on the host, and _DEVICE_PAIR_CHUNK_BYTES on the device where the z-scores are read
# from it, for each position of a chunk; _GATHER_VALUE_BYTES on the host for each gathered p-value); an integer sets
# the size (tests of the chunks). The cutoff and the selection do not depend on them. Where the available host
# memory is unknown, the chunks take _SCIPY_CHUNK_UNKNOWN positions and _GATHER_LIMIT_UNKNOWN p-values.
_SCIPY_CHUNK = None
_GATHER_LIMIT = None
_SCIPY_POSITION_BYTES = 40      # the float32 z-score, its float64 p-value, the masks and the bucket keys
_GATHER_VALUE_BYTES = 56        # the gathered float64 p-values, their concatenation, sorted copy, ranks and ratios
_SCIPY_CHUNK_UNKNOWN = 1 << 20
_GATHER_LIMIT_UNKNOWN = 1 << 22
_BUCKET_SHIFT = 44
_REFINE_BITS = 20


def _scipy_bh(read_z, count, m, fdr, ids, device, on_device):
    """The ids (positions when ids is None) of the ``count`` z-scores that the Benjamini-Hochberg step of
    fdr_select_cpu keeps, with p = 1.0 - scipy.stats.norm.cdf(z) and m tests, in ascending order (an int64
    tensor on ``device`` with ``on_device``, else a NumPy array). ``read_z(start, stop)`` gives the float32 z-scores
    of the positions [start, stop) as a host array, and ``ids`` is an int64 tensor or None. The z-scores and
    p-values are held for _SCIPY_CHUNK positions at a time and at most _GATHER_LIMIT p-values are gathered (the
    cutoff is that of fdr_select_cpu, see _bh_search), so the memory does not grow with the number of pairs."""
    import scipy.stats

    from tenex._memory_plan import device_room
    from tenex._memory_plan import host_room
    from tenex._memory_plan import items
    if _SCIPY_CHUNK is not None:
        step = max(1, int(_SCIPY_CHUNK))
    else:
        step = items(count, _SCIPY_POSITION_BYTES, host_room(), unknown=_SCIPY_CHUNK_UNKNOWN)
        if torch.device(device).type == 'cuda':
            from tenex._memory_plan import tensor_items
            step = min(step, tensor_items(count, _DEVICE_PAIR_CHUNK_TENSORS, device_room(device), device=device))
    from tenex._memory_plan import record_pieces
    record_pieces("fdr.pvalue_pieces", count, step)

    def chunks():
        for start in range(0, count, step):
            stop = min(start + step, count)
            yield start, 1.0 - scipy.stats.norm.cdf(read_z(start, stop))

    def inside(p, lo, hi):
        bits = p.view(np.uint64)
        return (p < fdr) & (bits >= np.uint64(lo)) & (bits < np.uint64(hi))

    def histogram(lo, hi, shift):
        counts = np.zeros(((hi - lo - 1) >> shift) + 1, dtype=np.int64)
        for _, p in chunks():
            keys = (p[inside(p, lo, hi)].view(np.uint64) - np.uint64(lo)) >> np.uint64(shift)
            counts += np.bincount(keys.astype(np.int64), minlength=len(counts))
        return counts

    def gather(lo, hi):
        return np.concatenate([np.empty(0, dtype=np.float64)] + [p[inside(p, lo, hi)] for _, p in chunks()])

    # the gathered p-values share the host memory with the p-values of a chunk read meanwhile
    found = _bh_search(histogram, gather, m, fdr, step * _SCIPY_POSITION_BYTES) if count > 0 else None
    if found is None:
        return _host_selection(np.empty(0, dtype=np.int64), device, on_device)
    positions = np.concatenate([np.empty(0, dtype=np.int64)]
                               + [np.flatnonzero(p <= found[0]) + start for start, p in chunks()])
    if ids is None:
        return _host_selection(positions, device, on_device)
    selected = ids[torch.as_tensor(positions, device=ids.device)]
    return selected if on_device else selected.cpu().numpy()


def _bh_search(histogram, gather, m, fdr, held=0):
    """(p_(k), k) of the Benjamini-Hochberg step of fdr_select_cpu: the largest rank k among the sorted p-values
    below fdr with fl(p_(k) / fl(k / m)) < fdr, or None. ``histogram(lo, hi, shift)`` counts the p-values below
    fdr whose bits lie in [lo, hi) by (bits - lo) >> shift, and ``gather(lo, hi)`` gives them; the bits of a
    non-negative float64 are in the order of the values. The buckets are those of bh_bucket_range at first.
    ``held``: host bytes that the reads of the p-values take besides the gathered ones."""
    top = (int(np.float64(fdr).view(np.uint64)) >> _BUCKET_SHIFT) + 1
    return _bh_search_window(histogram, gather, 0, _BUCKET_SHIFT,
                             histogram(0, top << _BUCKET_SHIFT, _BUCKET_SHIFT), 0, m, fdr, _gather_limit(held))


def _bh_search_window(histogram, gather, lo, shift, counts, below, m, fdr, limit=None):
    """_bh_search among the p-values of the buckets [lo + b 2^shift, lo + (b + 1) 2^shift) with the counts
    ``counts`` (``below``: the p-values below fdr under lo). The buckets are visited from the top. A bucket is
    passed over when fl(v_b / fl(r_b / m)) >= fdr for its smallest value v_b and its largest rank r_b (no rank of
    it can be the cutoff), its p-values are gathered with those of the buckets below it, at most _GATHER_LIMIT and
    down to the first bucket whose largest value and smallest rank pass, and a bucket of more p-values is
    searched in 2^_REFINE_BITS buckets (a bucket of one bit pattern is decided by its count). ``limit``: the
    p-values gathered at a time (_gather_limit when None)."""
    m64 = np.float64(m)
    limit = _gather_limit() if limit is None else limit
    before = np.concatenate(([below], below + np.cumsum(counts))).astype(np.int64)
    edges = (np.uint64(lo) + (np.arange(len(counts) + 1, dtype=np.uint64) << np.uint64(shift))).view(np.float64)
    occupied = counts > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        live = np.flatnonzero(occupied & ~(edges[:-1] / (before[1:] / m64) >= fdr))
        passes = np.flatnonzero(occupied & (edges[1:] / ((before[:-1] + 1) / m64) < fdr))
    j = len(live) - 1
    while j >= 0:
        b = int(live[j])
        if shift == 0:
            return float(edges[b]), int(before[b + 1])
        if counts[b] > limit:
            sub = max(shift - _REFINE_BITS, 0)
            start = lo + (b << shift)
            found = _bh_search_window(histogram, gather, start, sub, histogram(start, start + (1 << shift), sub),
                                      int(before[b]), m, fdr, limit)
            if found is not None:
                return found
            j -= 1
            continue
        g = int(np.searchsorted(before, before[b + 1] - limit, 'left'))
        k = int(np.searchsorted(passes, b, 'right')) - 1
        if k >= 0:
            g = max(g, int(passes[k]))
        found = _bh_cutoff(gather(lo + (g << shift), lo + ((b + 1) << shift)), int(before[g]), m, fdr)
        if found is not None:
            return found
        j = int(np.searchsorted(live, g, 'left')) - 1
    return None


def _gather_limit(held=0):
    """The p-values that _bh_search_window gathers at a time, with ``held`` host bytes taken besides them."""
    if _GATHER_LIMIT is not None:
        return max(1, int(_GATHER_LIMIT))
    from tenex._memory_plan import host_room
    available = host_room()
    if available is None:
        return _GATHER_LIMIT_UNKNOWN
    return max(1, (available - int(held)) // _GATHER_VALUE_BYTES)


def _bh_cutoff(values, below, m, fdr):
    """(p_(k), k) of the largest rank k with fl(p_(k) / fl(k / m)) < fdr among the sorted ``values`` of the ranks
    below + 1, below + 2, ... (bh_cutoff of fdr_select.h, the rule of _bh_adjusted), or None."""
    values = np.sort(values)
    ranks = below + np.arange(1, len(values) + 1, dtype=np.int64)
    ok = np.flatnonzero(values / (ranks / np.float64(m)) < fdr)
    if len(ok) == 0:
        return None
    return float(values[ok[-1]]), int(ranks[ok[-1]])


def _device_top_positions(key, k):
    """top_links(key, k) for a float32 tensor of keys already in the form of top_links (no NaN, -0.0 as 0.0): the
    positions of the k largest keys in decreasing order of key, the earlier position first among equal keys, as
    int64 on the device of key. The k-th largest key comes from torch.kthvalue (no copy of the keys); the tied
    positions are taken in chunks, so no index of every position is made."""
    key = key.reshape(-1)
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=key.device)
    kth = torch.kthvalue(key, key.numel() - k + 1).values
    above = torch.nonzero(key > kth).reshape(-1)
    need = k - above.numel()
    ties = []
    if _TIE_CHUNK is not None:
        step = max(1, int(_TIE_CHUNK))
    else:
        from tenex._memory_plan import device_room
        from tenex._memory_plan import tensor_items
        step = tensor_items(key.numel(), _TIE_POSITION_TENSORS, device_room(key.device), device=key.device) if key.is_cuda \
            else key.numel()
    from tenex._memory_plan import record_pieces
    record_pieces("fdr.tie_chunks", key.numel(), step)
    for start in range(0, key.numel(), step):
        if need <= 0:
            break
        found = torch.nonzero(key[start:start + step] == kth).reshape(-1)[:need] + start
        ties.append(found)
        need -= found.numel()
    selected = torch.sort(torch.cat([above] + ties)).values
    return selected[torch.sort(key[selected], descending=True, stable=True).indices]


# Positions of a chunk of the search of tied keys in _device_top_positions: None plans them from the memory that the
# process can take on the device (_TIE_POSITION_TENSORS for each position, a tensor each: the comparison, the int64
# positions of torch.nonzero and their shifted copy), an integer sets the number (tests of the chunks).
_TIE_CHUNK = None
_TIE_POSITION_TENSORS = (1, 8, 8)


def _top_links_key_(key):
    """The keys of top_links written over ``key`` (a float32 copy of finite values, as the tested pair values are
    checked to be): -0.0 as 0.0."""
    key.add_(0.0)
    return key


def _device_top_links(matrix, n, src_idx, top_k):
    """top_links(pair_values(matrix, src_idx), top_k) for a CUDA matrix: the pair indices (int64, on the device) in
    the order of top_links, from one copy of the rows of the sources (the matrix without sources) as keys, in which
    the diagonal entries take -inf. The tested pair values are finite (checked before), so no diagonal entry is
    taken, and the positions of the rows are in the order of the pairs."""
    m = (n if src_idx is None else len(src_idx)) * (n - 1)
    k = min(int(top_k), m)
    if not _top_keys_fit((n if src_idx is None else len(src_idx)) * n, k, matrix.device):
        # the copy of the keys does not fit: the k-th largest key by a radix selection over the pair values read in
        # chunks (the same positions in the same order)
        return _chunked_top_links(matrix, n, src_idx, k)
    if src_idx is None:
        sources = torch.arange(n, device=matrix.device)
        key = matrix.clone()
    else:
        sources = torch.as_tensor(np.asarray(src_idx, dtype=np.int64), device=matrix.device)
        key = matrix.index_select(0, sources)
    _top_links_key_(key)
    key[torch.arange(len(sources), device=matrix.device), sources] = float('-inf')
    positions = _device_top_positions(key, k)
    del key
    rows = torch.div(positions, n, rounding_mode='floor')
    columns = positions - rows * n
    return rows * (n - 1) + columns - (columns > sources[rows]).to(torch.long)


# Keys up to which _device_top_links ranks one copy of the keys (the rows of the sources): None plans it from the memory
# that the process can take on the device (_TOP_KEY_TENSORS for each key, a tensor each: the float32 copy, the
# comparison with the k-th key and a float32 temporary of the selection, and 16 bytes for each selected position), an
# integer sets the number (tests).
_TOP_KEY_LIMIT = None
_TOP_KEY_TENSORS = (4, 1, 4)


def _top_keys_fit(count, k, device) -> bool:
    if _TOP_KEY_LIMIT is not None:
        return count <= int(_TOP_KEY_LIMIT)
    from tenex._memory_plan import device_room
    from tenex._memory_plan import fits
    return fits(device_room(device), *(count * size for size in _TOP_KEY_TENSORS), 16 * int(k), device=device)


def _key_image(key):
    """int64 images in [0, 2^32) of float32 keys in their order (the bits, the sign bit set for a positive key and
    every bit inverted for a negative one)."""
    bits = key.contiguous().view(torch.int32).to(torch.int64)
    return torch.where(bits >= 0, bits + (1 << 31), -1 - bits)


def _chunked_top_links(matrix, n, src_idx, k):
    """_device_top_links without a copy of the keys (_chunked_top_positions over the pair values of the matrix read
    in chunks): the pair indices in the order of top_links, those of _device_top_links."""
    rows = None if src_idx is None else torch.as_tensor(np.asarray(src_idx, dtype=np.int64), device=matrix.device)

    def read_at(positions):
        sources, targets = _device_pairs_at(positions, n, src_idx)
        return matrix[sources, targets]
    return _chunked_top_positions(lambda start, stop: _device_pair_chunk(matrix, n, rows, start, stop), read_at,
                                  (n if src_idx is None else len(src_idx)) * (n - 1), k, matrix.device)


def _chunked_top_positions(read, read_at, m, k, device):
    """_device_top_positions of the keys (value + 0.0) of the m finite pair values that ``read(start, stop)`` gives
    chunk by chunk (new float32 tensors, chunks of what the device memory holds, _TIE_CHUNK when it is set), without
    a copy of every key: the k-th largest key is found from two histograms of the 16 leading and the 16 trailing
    bits of its order image, then the positions above it and the earliest positions equal to it are taken chunk by
    chunk and ordered by their keys (``read_at(positions)``). The same positions in the same order."""
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if _TIE_CHUNK is not None:
        step = max(1, int(_TIE_CHUNK))
    else:
        from tenex._memory_plan import device_room
        from tenex._memory_plan import tensor_items
        step = tensor_items(m, _DEVICE_PAIR_CHUNK_TENSORS + _TOP_CHUNK_EXTRA_TENSORS, device_room(device), device=device)
    from tenex._memory_plan import record_pieces
    record_pieces("fdr.top_chunks", m, step)

    def images(start, stop):
        return _key_image(read(start, stop).add_(0.0))

    def counts(select, shift):
        total = torch.zeros(1 << 16, dtype=torch.int64, device=device)
        for start in range(0, m, step):
            image = images(start, min(m, start + step))
            image = image[select(image)] if select is not None else image
            total += torch.bincount((image >> shift) & 0xFFFF, minlength=1 << 16)
            del image
        return total.cpu().numpy()

    def from_top(histogram, wanted):
        """(bucket, count above it) of the bucket that holds the wanted-th largest entry."""
        above = np.concatenate((np.cumsum(histogram[::-1])[::-1][1:], [0]))
        bucket = int(np.flatnonzero(above + histogram >= wanted)[-1])
        return bucket, int(above[bucket])
    high, above_high = from_top(counts(None, 16), k)
    low, _ = from_top(counts(lambda image: (image >> 16) == high, 0), k - above_high)
    kth = (high << 16) | low
    above, ties = [], []
    need = k
    for start in range(0, m, step):
        found = torch.nonzero(images(start, min(m, start + step)) > kth).reshape(-1) + start
        above.append(found)
        need -= found.numel()
        del found
    for start in range(0, m, step):
        if need <= 0:
            break
        found = torch.nonzero(images(start, min(m, start + step)) == kth).reshape(-1)[:need] + start
        ties.append(found)
        need -= found.numel()
        del found
    selected = torch.sort(torch.cat(above + ties)).values
    key = read_at(selected) + 0.0
    return selected[torch.sort(key, descending=True, stable=True).indices]


# Bytes for each pair value of a chunk of _chunked_top_links besides those of _device_pair_chunk, a tensor each: the
# int64 image of the key, the mask of a bucket and the selected images, the shifted and the masked images, the
# comparison with the k-th key and the positions of torch.nonzero.
_TOP_CHUNK_EXTRA_TENSORS = (8, 1, 8, 8, 8, 1, 8)


def _float64_device_moments(block_sums, first, count):
    """(pivot, center, scale) of tenex.inference._float64_moments from block sums computed on the device, with
    ``first`` the device tensor whose first element is the first value. None without spread (every value the
    same) or without values."""
    if count == 0:
        return None
    pivot, center, scale = _float64_moments(block_sums, np.float32(first.reshape(-1)[0].item()), count)
    return None if scale == 0.0 else (pivot, center, scale)


def _host_selection(selected, device, on_device):
    """The int64 indices of a selection made on the host, as a tensor with ``on_device``: on the device, or a CPU
    tensor when they do not fit the memory that the process can take there."""
    if not on_device:
        return selected
    if torch.device(device).type == 'cuda':
        from tenex._memory_plan import device_room
        from tenex._memory_plan import fits
        if not fits(device_room(device), 8 * len(selected), device=device):
            return torch.as_tensor(selected, dtype=torch.long)
    return torch.as_tensor(selected, dtype=torch.long, device=device)


def _fdr_select_matrix(matrix, n, src_idx, fdr, on_device=False):
    """The pairs that fdr_select_cpu(pair_values(matrix, src_idx) on the host, fdr) keeps, for a square float32
    matrix on a GPU: the same selection, with the pair values read in place in the matrix and never written.

    The native extension sums the pair values where they are in the matrix,
    in the order of the pairwise summation of tenex._pairwise_sum, and selects the pairs whose
    float32 z-score is above the candidate threshold together with their
    z-scores; the arithmetic is that of the NumPy route, so the selected
    pairs are the same. Moments that float32 cannot be trusted with are taken
    in float64 (the native float64 block sums of the pair values in place) and
    the candidates come with their float64 z-scores. Device memory: the
    candidates, not the n * (n - 1) pair values. When every z-score is needed
    (fdr from 0.5 on, or fdr at most 6.575354440976593e-18, where
    _candidate_threshold gives no threshold) or the candidates do not fit the device memory, the
    native Benjamini-Hochberg step computes them from the pair values in place
    (_native_bh_all: no copy, no candidates). The p-values of the candidates
    and the Benjamini-Hochberg cut are computed on the device when the native
    p-values are those of SciPy (_native_bh). Otherwise SciPy converts the
    z-scores of the same candidates, or of every pair, chunk by chunk on the
    host (_scipy_bh). The selected indices are returned as a tensor with
    ``on_device`` (on the device, or on the host when they do not fit the
    device memory).
    """
    from tenex.native import _native_extension
    native = _native_extension()
    if not hasattr(native, 'pair_candidates'):
        raise RuntimeError("the installed native pipeline extension has no pair_candidates; rebuild the CUDA "
                           "wheel from the current source tree")
    dev = matrix.device
    rows = None if src_idx is None else torch.as_tensor(np.asarray(src_idx, dtype=np.int64), device=dev)
    m = (n if src_idx is None else len(src_idx)) * (n - 1)
    n64 = np.float64(m)
    total = np.float32(native.numpy_pairwise_sum_pairs(matrix, rows))
    mean = np.float32(np.float64(total) / n64)
    squares = np.float32(native.numpy_pairwise_sum_pairs(matrix, rows, True, float(mean)))
    std = np.sqrt(np.float32(np.float64(squares) / n64))
    moments = None
    if not _float32_moments_trusted(m, mean, std):
        # the float64 moments of the host route, summed on the device from the pair values in place
        first = matrix[0 if src_idx is None else int(src_idx[0])]
        first = first[1:] if src_idx is None or int(src_idx[0]) == 0 else first
        moments = _float64_device_moments(
            lambda pivot, center, squared: native.numpy_float64_block_sums_pairs(matrix, rows, pivot, center,
                                                                                 squared, _FLOAT64_BLOCK), first, m)
        if moments is None:                     # every value the same: no pair
            return _host_selection(np.empty(0, dtype=np.int64), dev, on_device)
    zc = _candidate_threshold(fdr)
    found = None
    if zc is not None:
        # candidates that do not fit the device memory (planned): every z-score in place instead (the same
        # selection)
        if moments is None:
            found = native.pair_candidates(matrix, rows, float(mean), float(std), float(zc), -1, True)
        else:
            found = native.pair_candidates_float64(matrix, rows, *moments, float(zc), -1, True)
    if moments is None:
        moments = (float(mean), float(std))
    if found is None:
        # every z-score is needed: computed from the pair values where they are
        selected = _native_bh_all(lambda build: native.bh_select_pairs(matrix, rows, moments, float(fdr), build),
                                  dev)
        if selected is None:
            selected = _scipy_bh(_zscore_reader(lambda start, stop: _device_pair_chunk(matrix, n, rows, start, stop),
                                                moments, native, dev), m, m, fdr, None, dev, on_device)
            del rows
            return selected
        del rows
        return selected if on_device else selected.cpu().numpy()
    cand_t, z_t = found
    del found, rows
    selected = _native_bh(z_t, cand_t, m, fdr)
    if selected is None:
        return _scipy_bh(lambda start, stop: z_t[start:stop].cpu().numpy(), int(z_t.numel()), m, fdr, cand_t, dev,
                         on_device)
    del cand_t, z_t
    return selected if on_device else selected.cpu().numpy()


@default_host_arithmetic()
def threshold_scores(scores, variable_names, sources=None, fdr=0.01, top_k=0):
    """threshold_matrix(scores as NumPy, variable_names, sources, fdr, top_k) for a score matrix in a tensor.

    A CUDA matrix with FDR thresholding (top_k == 0, 0 < fdr < 0.5) is
    thresholded where it is (_fdr_select_matrix); only the selected pairs and
    their values go to the host. Otherwise the host copy is thresholded. The
    values and pairs are those of threshold_matrix on the host copy.
    """
    if (scores.is_cuda and top_k == 0 and 0.0 < fdr < 0.5
            and hasattr(_native_pipeline(), 'pair_candidates')):
        n = len(variable_names)
        src_idx = _source_index(variable_names, sources)
        scores = scores.contiguous()
        idx = _fdr_select_matrix(scores, n, src_idx, fdr, on_device=True)
        # the pairs and their scores in chunks that the device memory holds (the pairs of pairs_at)
        pairs_cut, values = _extract_edges(idx, n, src_idx, lambda sources, targets, positions: scores[sources, targets],
                                           scores.device)
        return values, pairs_cut
    return threshold_matrix(scores.cpu().numpy(), variable_names, sources, fdr=fdr, top_k=top_k)


def _native_pipeline():
    from tenex.native import _native_extension
    return _native_extension()


def _require_copy_room(copy, native, n, device) -> None:
    """MemoryRefusal before any work when the float32 row-major copy of a device matrix (``copy`` bytes) does not fit
    the memory that the process can take on ``device`` as the allocator places it in its cache (require_room), or when
    the device memory left beside its segments does not hold the ``native`` bytes that the native selection allocates
    outside the PyTorch allocator (cudaMalloc: the free memory of the device less the part that it never takes, with
    the cached segments of PyTorch without a tensor, which the native extension releases before it fails; no memory
    fraction of the process bounds it), both at the share of the plans (plan_share, as device_room_parts counts the
    room of the allocator)."""
    from tenex._memory_plan import SHARE_ONE
    from tenex._memory_plan import device_room_parts
    from tenex._memory_plan import plan_share
    from tenex._memory_plan import refusal
    from tenex._memory_plan import require_room
    from tenex._memory_plan import device_reserved_bytes
    from tenex._memory_plan import unusable_free_bytes
    what = f"the FDR rule on a device matrix of {n:,} variables"
    detail = (" (its float32 row-major copy and the fixed arrays of the native selection)" if copy
              else " (the fixed arrays of the native selection)")
    if copy:
        require_room(what, [(copy,)], device, detail=detail)
    if not native:
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    free = int(torch.cuda.mem_get_info(index)[0])
    room = max(0, free - unusable_free_bytes(free, index)) * plan_share(index) // SHARE_ONE + device_room_parts(index)[1]
    need = device_reserved_bytes(device, copy) + int(native)
    if need > room:
        raise refusal(what, need, room, index, detail=detail)


def _infer_resident(te_matrix, variable_names, device, src_idx, n_pairs, use_gpu, *,
                    fdr, top_k, dpi_trim, dpi_trim_threshold, batch_size):
    """FDRMethod.infer on a TE matrix in device memory, with the same GRNs.

    The matrix is not copied to the host. Top links are selected on the
    device from one copy of the rows of the sources (_device_top_links),
    without building the pairs, at every pair count. FDR thresholding
    reproduces the NumPy path without a copy of the pair values
    (_fdr_select_matrix), at every pair count and every fdr.
    """
    n = len(variable_names)
    copy = 0 if (te_matrix.dtype == torch.float32 and te_matrix.is_contiguous()) else 4 * te_matrix.numel()
    native = 0 if use_gpu else _selection_bytes(n_pairs, fdr)
    if copy or native:
        # the least unit before any work: the one row-major float32 copy of the matrix (the conversion makes it
        # contiguous; none for a contiguous float32 matrix), as the allocator places it in its cache, and beside it the
        # fixed arrays of the native selection of the FDR rule (_host_matrix_fits), which the native extension
        # allocates outside the PyTorch allocator, also when no copy is made
        _require_copy_room(copy, native, n, device)
    matrix = te_matrix if not copy else te_matrix.to(torch.float32, memory_format=torch.contiguous_format)
    if use_gpu:
        # top links from one copy of the rows of the sources, without building the pairs
        index = _device_top_links(matrix, n, src_idx, top_k)
        sources_t, targets_t = _device_pairs_at(index, n, src_idx)
        del index
        te_cut = matrix[sources_t, targets_t].cpu().numpy()
        pairs_cut = _host_pairs(sources_t, targets_t, src_idx)
        del sources_t, targets_t
        edges = None
    else:
        # (the least unit of the selection, which does not split: the matrix in place and the fixed arrays of the
        # native selection beside it)
        from tenex._memory_plan import record_pieces
        from tenex._memory_plan import record_unit
        record_unit("fdr.selection")
        index = _fdr_select_matrix(matrix, n, src_idx, fdr, on_device=True)
        if index.is_cuda and _edges_fit(int(index.numel()), dpi_trim, device):
            # The selected pairs stay on the device for the trimming (in row-major order without sources).
            record_pieces("fdr.edge_chunks", 1, 1)
            sources_t, targets_t = _device_pairs_at(index, n, src_idx)
            del index
            values_t = matrix[sources_t, targets_t]
            pairs_cut = _host_pairs(sources_t, targets_t, src_idx)
            te_cut = values_t.cpu().numpy()
            edges = (sources_t, targets_t, values_t, src_idx is None) if dpi_trim else None
            del sources_t, targets_t, values_t
        else:
            # more edges than the device holds at once: extracted in chunks, trimmed from the host arrays. The ids
            # that the selection left on the device go to the host first: the chunks then take the room of the
            # device as when the selection gave them on the host (whose chunks are then no more than at less room)
            if index.is_cuda:
                index = index.cpu()
            pairs_cut, te_cut = _extract_edges(
                index, n, src_idx, lambda sources, targets, positions: matrix[sources, targets], device)
            del index
            edges = None
    grn = make_grn(variable_names, pairs_cut, te_cut)
    vprint(f"[TENEX] inference(fdr): {len(grn)} links after thresholding (device-resident matrix)")
    if not dpi_trim:
        return grn
    trimmed_grn = _trim(matrix, variable_names, pairs_cut, te_cut,
                        device=device, batch_size=batch_size,
                        dpi_trim_threshold=dpi_trim_threshold, edges=edges)
    vprint(f"[TENEX] inference(fdr): {len(trimmed_grn)} links after trimming")
    return grn, trimmed_grn


def _infer_pairs(block, variable_names, device, src_idx, use_gpu, *,
                 fdr, top_k, dpi_trim, dpi_trim_threshold, batch_size):
    """_infer_resident on the values of the computed pairs (PairBlock), with the same GRNs.

    The values are those of the pairs of build_pairs in their order, so top links rank one copy of them
    (the keys of top_links) and FDR thresholding selects from them in place with the arithmetic of the NumPy
    route (_fdr_select_values). Device memory: the s (n - 1) values (and for top links one copy
    of them), no (n, n) matrix and no index of every pair.
    """
    n = block.n
    values = block.values.reshape(-1)
    if values.dtype != torch.float32:
        values = values.to(torch.float32)
    values = values.contiguous()
    if use_gpu:
        k = min(int(top_k), values.numel())
        if _top_keys_fit(values.numel(), k, values.device):
            index = _device_top_positions(_top_links_key_(values.clone()), k)
        else:
            # the copy of the keys does not fit: the same positions from the values read in chunks
            index = _chunked_top_positions(lambda start, stop: values[start:stop].clone(),
                                           lambda positions: values[positions], values.numel(), k, values.device)
        sources_t, targets_t = _device_pairs_at(index, n, src_idx)
        te_cut = values[index].cpu().numpy()
        del index
        pairs_cut = _host_pairs(sources_t, targets_t, src_idx)
        del sources_t, targets_t
        edges = None
    else:
        pairs_cut, te_cut, edges = _select_pair_values(values, n, src_idx, 0, fdr, dpi_trim, values.device)
    grn = make_grn(variable_names, pairs_cut, te_cut)
    vprint(f"[TENEX] inference(fdr): {len(grn)} links after thresholding (device-resident pair values)")
    if not dpi_trim:
        return grn
    trimmed_grn = _trim(block, variable_names, pairs_cut, te_cut,
                        device=device, batch_size=batch_size,
                        dpi_trim_threshold=dpi_trim_threshold, edges=edges)
    vprint(f"[TENEX] inference(fdr): {len(trimmed_grn)} links after trimming")
    return grn, trimmed_grn


def _select_pair_values(values, n, src_idx, target_major, fdr, keep_edges, device):
    """(pairs, values, edges) of the FDR selection of _infer_pairs on a contiguous float32 vector of pair values on
    ``device`` (with ``target_major`` = n the target-major pair values of a native run without sources, see
    _fdr_select_values): the selected pairs and their values as host arrays in the order of build_pairs, and with
    ``keep_edges`` the same edges on the device for the trimming (sources, targets, values, row-major flag) when
    they fit there with the trimming (_edges_fit), else None (the trimming reads the host arrays)."""
    index = _fdr_select_values(values, fdr, on_device=True, target_major=target_major)
    if target_major:
        def read(sources, targets, positions):
            return values[targets * (n - 1) + sources - (sources > targets).to(torch.long)]
    else:
        def read(sources, targets, positions):
            return values[positions]
    if index.is_cuda and _edges_fit(int(index.numel()), keep_edges, device):
        sources_t, targets_t = _device_pairs_at(index, n, src_idx)
        values_t = read(sources_t, targets_t, index)
        del index
        pairs_cut = _host_pairs(sources_t, targets_t, src_idx)
        te_cut = values_t.cpu().numpy()
        edges = (sources_t, targets_t, values_t, src_idx is None) if keep_edges else None
        return pairs_cut, te_cut, edges
    pairs_cut, te_cut = _extract_edges(index, n, src_idx, read, device)
    return pairs_cut, te_cut, None


# Device bytes of the extraction of one selected pair (_infer_resident, _select_pair_values), a tensor each: its int64
# id, the int64 temporaries of its source and target, the source, target and value that stay for the trimming, the
# stacked pair and its cast. With trimming the native DPI of _trim_sparse takes up to _DPI_EDGE_TENSORS more for each
# edge (the row-major keys, the int32 copies, the removed flags, the three lists and their sort, see
# dpi_existence_bytes).
_EXTRACT_EDGE_TENSORS = (8, 8, 8, 8, 8, 4, 16, 4)
_DPI_EDGE_TENSORS = (8,) * 16
# The edges up to which the selected pairs are extracted at once and kept on the device for the trimming, and up to
# which _trim_sparse and _trim_dense evaluate them in the device route: None plans it from the memory that the process
# can take on the device; an integer sets the number (tests of the routes). The edges do not depend on it.
_DEVICE_EDGE_LIMIT = None
# Selected pairs of a chunk of _extract_edges: None plans them from the memory that the process can take on the
# device (_EXTRACT_EDGE_TENSORS each), an integer sets the number (tests of the chunks).
_EXTRACT_CHUNK = None


def _edges_fit(count, dpi_trim, device) -> bool:
    """Whether ``count`` selected pairs are extracted at once on ``device`` and, with trimming, kept there for the
    DPI evaluation of every edge at once."""
    if _DEVICE_EDGE_LIMIT is not None:
        return count <= int(_DEVICE_EDGE_LIMIT)
    # (as the allocator places them in its cache, beside the small tensors of a step)
    from tenex._memory_plan import device_fits
    return device_fits((512, 512) + tuple(count * size for size in _EXTRACT_EDGE_TENSORS
                                          + (_DPI_EDGE_TENSORS if dpi_trim else ())), device)


def _extract_edges(index, n, src_idx, read, device, dtype=np.float32):
    """(pairs, values) of the selected pair indices ``index`` (an int64 tensor on ``device`` or on the host): the
    pairs of pairs_at (int32 without sources, else the type of the source indices) and the values that
    ``read(sources, targets, positions)`` gives on the device, as host arrays, computed for chunks of the indices that
    the device memory holds (_EXTRACT_CHUNK). The pairs and values do not depend on the chunks."""
    index = index if isinstance(index, torch.Tensor) else torch.as_tensor(np.asarray(index, dtype=np.int64))
    count = int(index.numel())
    pairs = np.empty((count, 2), dtype=np.int32 if src_idx is None else np.asarray(src_idx).dtype)
    values = np.empty(count, dtype=dtype)
    if count == 0:
        return pairs, values
    if _EXTRACT_CHUNK is not None:
        step = max(1, int(_EXTRACT_CHUNK))
    else:
        # (the tensors of a chunk as the allocator places them in its cache, beside the small tensors of a step; when
        # the segments without a tensor that the earlier steps left would be split by the tensors of the chunks that
        # the room holds in new segments, so that fewer of them fit the cache as it is, they are released first and
        # the chunks follow the room)
        from tenex._memory_plan import device_items
        from tenex._memory_plan import device_room
        from tenex._memory_plan import fitting_items
        from tenex._memory_plan import release_cache

        def sizes_of(chunk):
            return (512, 512) + tuple(chunk * size for size in _EXTRACT_EDGE_TENSORS)
        step = device_items(count, sizes_of, device)
        whole = fitting_items(count, sizes_of, device_room(device), device=device)
        if step < whole and release_cache(device, sizes=sizes_of(whole)):
            step = device_items(count, sizes_of, device)

    def work(start, stop):
        positions = index[start:stop].to(device)
        sources, targets = _device_pairs_at(positions, n, src_idx)
        values[start:stop] = read(sources, targets, positions).cpu().numpy()
        pairs[start:stop, 0] = sources.cpu().numpy()
        pairs[start:stop, 1] = targets.cpu().numpy()
    _each_chunk(work, count, step, "fdr.edge_chunks")
    return pairs, values


def _requested_pairs(block, src_idx, device):
    """PairBlock of the pair values of the requested sources (``src_idx``, None for every variable) on ``device``,
    gathered from ``block``: a source of the block gives its values, another source zeros (the values of the (n, n)
    matrix of the block). The rows are copied in chunks of what the device memory holds."""
    n = block.n
    rows = np.arange(n, dtype=np.int64) if src_idx is None else np.asarray(src_idx, dtype=np.int64)
    slot = np.full(n, -1, dtype=np.int64)
    slot[block.src_idx] = np.arange(len(block.src_idx))
    width = n - 1
    held = block.values if isinstance(block.values, torch.Tensor) else torch.from_numpy(np.asarray(block.values))
    held = held.reshape(-1)
    held = held if held.dtype == torch.float32 else held.to(torch.float32)
    out = torch.zeros(len(rows) * width, dtype=torch.float32, device=device)
    source = held.reshape(len(block.src_idx), width) if width else held.reshape(len(block.src_idx), 0)
    target = out.view(len(rows), width)
    present = np.flatnonzero(slot[rows] >= 0)
    from tenex._memory_plan import device_room
    from tenex._memory_plan import tensor_items
    step = tensor_items(len(present), (8 * max(width, 1),), device_room(device), device=device)
    from tenex._memory_plan import record_pieces
    record_pieces("fdr.requested_pair_chunks", len(present), step)
    for start in range(0, len(present), step):
        positions = present[start:start + step]
        picked = source.index_select(0, torch.as_tensor(slot[rows[positions]], device=held.device))
        target[torch.as_tensor(positions, device=device)] = to_device(picked, device)     # (through the host)
        del picked
    return PairBlock(out, rows, n)


def _trim(te_matrix, variable_names, pairs, te_values, device, batch_size, dpi_trim_threshold, edges=None):
    """DPI trimming — remove indirect edges (GPU-accelerated, sparsity-aware).

    An edge i -> j is kept when its TE is at least max(0, max_k min(TE(i -> k), TE(k -> j))) (plus
    dpi_trim_threshold), k over the mediators (variables with outgoing edges). Only k with TE(i -> k) > 0 can
    raise that maximum, so it is evaluated for the edges themselves from the out-edges of i, in batches of
    rows as before; min and max are exact, so the result does not depend on the evaluation order.

    Only the mediators that can decide the edge are visited: with v = TE(i -> j) and t = dpi_trim_threshold, a
    mediator k with fl(TE(i -> k) + t) <= v cannot remove the edge, because fl(min(TE(i -> k), TE(k -> j)) + t)
    <= fl(TE(i -> k) + t) <= v (rounded addition is monotone), and fl(max(0, M) + t) is the maximum of the
    rounded terms. If some mediator removes the edge, the one attaining the maximum has fl(TE(i -> k) + t) > v
    and is visited, so the kept edges are those of the full evaluation. The out-edges of each row are sorted
    by fl(TE + t) and every edge visits the top ones only (also with +inf values: fl(inf + t) = inf, and an edge of
    +inf is never removed). With NaN values the full evaluation is used.

    ``edges`` optionally gives the same edges on the device (sources, targets, values, row-major flag), so
    that the sparse evaluation does not copy them from the host again.

    On the CPU every value (zero, negative, infinite and NaN values included) goes to the native existence test of
    _trim_native_any, whose host arrays follow the number of the edges (the selection from p-values plans its trim
    for the edges only); on a CUDA device values that are not all positive go there when the dense matrix of
    _trim_dense does not fit the device. The dense evaluation remains for a device that holds its matrix, a
    threshold that is not finite and the hook fdr_dpi='torch' (the reference of the tests); every route keeps the
    same edges in the same order."""
    n = te_matrix.shape[0]
    te_values = np.asarray(te_values)
    if len(te_values) == 0:
        return make_grn(variable_names, pairs, te_values)       # no edge, no mediator (as below)
    finite_threshold = bool(np.isfinite(float(dpi_trim_threshold)))
    if device.type != 'cuda' and finite_threshold:
        native = _native_dpi(device)
        if native is not None:
            # the CPU route of every value: host arrays of the order of the edges (the plan of the selection)
            return _trim_native_any(native, n, variable_names, pairs, te_values, device, dpi_trim_threshold)
    if np.all(te_values.astype(np.float32) > 0):            # positive values, +inf included (no NaN)
        return _trim_sparse(n, variable_names, pairs, te_values, device, batch_size, dpi_trim_threshold, edges)
    if device.type == 'cuda' and finite_threshold and not _dense_dpi_fits(n, len(te_values), device):
        native = _native_dpi(device)
        if native is not None:
            return _trim_native_any(native, n, variable_names, pairs, te_values, device, dpi_trim_threshold)
    return _trim_dense(n, variable_names, pairs, te_values, device, batch_size, dpi_trim_threshold)


# Bytes of the index and value temporaries of one (edge, mediator) term of the DPI evaluation, and of the arrays of one
# edge that the evaluation allocates after its terms are planned (the sort of the out-edges, the keys, bounds and
# counts of a batch of rows and its indirect values).
_TERM_TENSORS = (8,) * 12
_TERM_BYTES = sum(_TERM_TENSORS)
_TERM_EDGE_TENSORS = (8,) * 8
_TERM_EDGE_BYTES = sum(_TERM_EDGE_TENSORS)


def _term_chunk(device, n_edges):
    """The (edge, mediator) terms of one chunk of the DPI evaluation of ``n_edges`` edges on ``device``: as many as
    the memory available there holds after the arrays of the edges still to come (the host memory for a CPU device;
    2^27 terms where it is unknown). The kept edges do not depend on it (the maximum and the minimum are exact)."""
    from tenex._memory_plan import items
    from tenex._memory_plan import room
    from tenex._memory_plan import tensor_items
    available = room(device)
    if torch.device(device).type != 'cuda':
        return items(1 << 62, _TERM_BYTES, available, _TERM_EDGE_BYTES * int(n_edges), unknown=1 << 27)
    return tensor_items(1 << 62, _TERM_TENSORS, available,
                        held=tuple(int(n_edges) * size for size in _TERM_EDGE_TENSORS), device=device)


def _keep_without_mediators(b_rows, b_cols, b_vals, dpi_trim_threshold, trimmed_pairs, trimmed_tes):
    """The edges of a batch without mediators that the rule keeps: v >= fl(0 + dpi_trim_threshold) (v >= 0 without a
    threshold), the comparison of the batches with mediators for an indirect TE of 0."""
    bound = torch.zeros((), dtype=torch.float32, device=b_vals.device)
    if dpi_trim_threshold != 0.0:
        bound += dpi_trim_threshold
    keep = b_vals >= bound
    if bool(keep.all()):
        trimmed_pairs.append(torch.stack((b_rows, b_cols), dim=1).cpu().numpy())
        trimmed_tes.append(b_vals.cpu().numpy())
    elif bool(keep.any()):
        trimmed_pairs.append(torch.stack((b_rows[keep], b_cols[keep]), dim=1).cpu().numpy())
        trimmed_tes.append(b_vals[keep].cpu().numpy())


def _trim_dense(n, variable_names, pairs, te_values, device, batch_size, dpi_trim_threshold):
    """_trim on the dense n x n matrix of the edges (any values, including zero, negative and NaN values).

    The edges are the given pairs, also those with the value 0: such an edge is kept when no indirect path
    with two positive values exists and dpi_trim_threshold is at most 0. A variable is a mediator when its row
    holds a positive value and the float64 sum of its row is not NaN (a row without a NaN, or without both +inf
    and -inf; a float64 sum of float32 values cannot overflow, so this does not depend on the order of the sum).

    _trim sends such values to the native existence test of _trim_native_any instead where the matrix does not fit
    (and on the CPU); that test keeps the same edges in the same order."""
    pairs_t = torch.as_tensor(np.asarray(pairs), dtype=torch.long, device=device)
    values_t = torch.as_tensor(te_values.astype(np.float32), device=device)
    arr = torch.zeros((n, n), dtype=torch.float32, device=device)
    arr[pairs_t[:, 0], pairs_t[:, 1]] = values_t
    # The edges in row-major order (the order of the output): the given pairs sorted by row * n + column. The
    # nonzero entries of the matrix would not list an edge whose value is 0.
    keys, order = torch.sort(pairs_t[:, 0] * n + pairs_t[:, 1])
    del pairs_t

    # A row sum is positive exactly when the row holds a positive value as long as no value is negative. With
    # negative values a row can hold a positive value although its sum is not positive. The sums are float64, so
    # that a sum is NaN exactly when its row holds a NaN or both +inf and -inf (float32 values cannot overflow it).
    row_sums = arr.sum(dim=1, dtype=torch.float64)
    has_outgoing = row_sums > 0
    if bool((values_t < 0).any()):
        has_outgoing |= (row_sums <= 0) & (arr > 0).any(dim=1)
    del row_sums
    n_mediators = int(has_outgoing.sum())

    if n_mediators == 0:
        # no mediator: the indirect TE of every edge is 0, and the rule keeps v >= fl(0 + dpi_trim_threshold)
        host_values = te_values.astype(np.float32)
        keep = host_values >= (np.float32(dpi_trim_threshold) if dpi_trim_threshold != 0.0 else np.float32(0.0))
        if bool(keep.all()):
            return make_grn(variable_names, pairs, te_values)
        return make_grn(variable_names, np.asarray(pairs)[keep], te_values[keep])

    chunk = _term_chunk(device, len(te_values))

    rows = torch.div(keys, n, rounding_mode='floor')
    cols = keys - rows * n
    vals = values_t[order]
    del keys, order, values_t
    row_ptr = torch.zeros(n + 1, dtype=torch.long, device=device)
    row_ptr[1:] = torch.cumsum(torch.bincount(rows, minlength=n), 0)
    # out-edges i -> k that can carry an indirect path: positive TE into a mediator
    kmask = (vals > 0) & has_outgoing[cols]
    k_rows, k_cols, k_vals = rows[kmask], cols[kmask], vals[kmask]
    k_ptr = torch.zeros(n + 1, dtype=torch.long, device=device)
    k_ptr[1:] = torch.cumsum(torch.bincount(k_rows, minlength=n), 0)
    flat = arr.view(-1)
    row_ptr_h = row_ptr.cpu().numpy()
    # Visited mediators of an edge: the out-edges of its row with fl(TE(i -> k) + t) > TE(i -> j). They are
    # sorted within each row by that key (an order-preserving integer image of the float32 value), so they
    # form the top of the row's list; NaN values keep the full evaluation.
    pruned = not bool(torch.isnan(vals).any())
    if pruned:
        def _order_key(x):
            b = x.contiguous().view(torch.int32).to(torch.int64)
            return torch.where(b >= 0, b + (1 << 31), (1 << 31) - 1 - (b & 0x7FFFFFFF))
        k_shift = k_vals + dpi_trim_threshold if dpi_trim_threshold != 0.0 else k_vals
        k_key = (k_rows << 32) | _order_key(k_shift.to(torch.float32))
        k_sort = torch.argsort(k_key, stable=True)
        k_key, k_cols, k_vals = k_key[k_sort], k_cols[k_sort], k_vals[k_sort]
        del k_sort, k_shift

    trimmed_pairs = []
    trimmed_tes = []

    for row_start in range(0, n, batch_size):
        row_end = min(row_start + batch_size, n)
        e0, e1 = int(row_ptr_h[row_start]), int(row_ptr_h[row_end])
        if e1 == e0:
            continue
        b_rows, b_cols, b_vals = rows[e0:e1], cols[e0:e1], vals[e0:e1]

        if not bool(has_outgoing[b_cols].any()):
            # no mediator among the targets of the batch: the indirect TE of every edge is 0 (plus dpi_trim_threshold)
            _keep_without_mediators(b_rows, b_cols, b_vals, dpi_trim_threshold, trimmed_pairs, trimmed_tes)
            continue

        indirect = torch.zeros(e1 - e0, dtype=torch.float32, device=device)
        if pruned:
            # terms (edge e, mediator k) with k among the top c_e of the edge's row
            e_key = (b_rows << 32) | _order_key(b_vals)
            first = torch.searchsorted(k_key, e_key, right=True)          # first mediator with key > v
            k_end = k_ptr[b_rows + 1]
            cnt = k_end - first
            del e_key
            cum = torch.cumsum(cnt, 0)
            total = int(cum[-1])
            start = cum - cnt
            for q0 in range(0, total, chunk):
                q = torch.arange(q0, min(q0 + chunk, total), device=device)
                ee = torch.searchsorted(cum, q, right=True)
                kk = first[ee] + (q - start[ee])
                look = flat[k_cols[kk] * n + b_cols[ee]]
                indirect.scatter_reduce_(0, ee, torch.minimum(k_vals[kk], look), reduce='amax',
                                         include_self=True)
                del q, kk, ee, look
            del first, k_end, cnt, cum, start
        else:
            # terms (edge i -> j, mediator k): row r of the batch has nk[r] * nj[r] of them
            r_idx = torch.arange(row_start, row_end, device=device)
            nj = row_ptr[r_idx + 1] - row_ptr[r_idx]
            nk = k_ptr[r_idx + 1] - k_ptr[r_idx]
            cnt = nj * nk
            cum = torch.cumsum(cnt, 0)
            total = int(cum[-1])
            start = cum - cnt
            for q0 in range(0, total, chunk):
                q = torch.arange(q0, min(q0 + chunk, total), device=device)
                r = torch.searchsorted(cum, q, right=True)
                off = q - start[r]
                njr = nj[r]
                kpos = torch.div(off, njr, rounding_mode='floor')
                jpos = off - kpos * njr
                del off
                kk = k_ptr[row_start + r] + kpos
                ee = row_ptr[row_start + r] + jpos - e0
                del r, kpos, jpos, njr
                look = flat[k_cols[kk] * n + b_cols[ee]]
                indirect.scatter_reduce_(0, ee, torch.minimum(k_vals[kk], look), reduce='amax',
                                         include_self=True)
                del q, kk, ee, look

        if dpi_trim_threshold != 0.0:
            indirect += dpi_trim_threshold

        keep = b_vals >= indirect
        if not bool(keep.any()):
            continue
        trimmed_pairs.append(torch.stack((b_rows[keep], b_cols[keep]), dim=1).cpu().numpy())
        trimmed_tes.append(b_vals[keep].cpu().numpy())

    if not trimmed_pairs:
        return make_grn(variable_names, np.empty((0, 2), dtype=np.int32),
                        np.empty(0, dtype=np.float32))

    all_pairs = np.concatenate(trimmed_pairs, axis=0)
    all_tes = np.concatenate(trimmed_tes, axis=0)
    return make_grn(variable_names, all_pairs, all_tes)


def _trim_sparse(n, variable_names, pairs, te_values, device, batch_size, dpi_trim_threshold, edges=None):
    """_trim for edges whose TE values are all positive (+inf included), without the n x n matrix of the edges.

    _trim_dense scatters the edges into a dense n x n float32 matrix and
    reads it two ways: its rows (a variable is a mediator when its row holds
    a positive value) and single entries TE(k -> j) (zero for a pair that is
    not an edge). Its edges are the pairs sorted by (row, column). With
    positive values (+inf included) a row holds a positive value exactly when it
    holds an edge, and an entry is
    found by a binary search among the sorted edge keys row * n + column.
    The terms, the batches and the comparisons are those of _trim, so the
    kept edges and values are the same. Device memory: O(edges) instead of
    n * n * 4 bytes. With ``edges`` (the same edges on ``device``: sources,
    targets, values and whether they are in row-major order) the edges are
    not copied from the host again, and edges in row-major order are not
    sorted.
    """
    if device.type == 'cuda' and not _dpi_fits(len(te_values), device):
        native = _native_dpi(device)
        if native is not None:
            # the edges and the lists of every edge do not fit the device at once: host arrays of the edges, and
            # the native evaluation in passes over ranges of the mediators that it plans (the same kept edges)
            return _trim_native_planned(native, n, variable_names, pairs, te_values, device, dpi_trim_threshold)
    if edges is not None and edges[0].device == device:
        rows, cols, vals, row_major = edges
        rows = rows.to(torch.long)
        cols = cols.to(torch.long)
        vals = vals.to(torch.float32)
        keys = rows * n + cols
        if not row_major:
            keys, order = torch.sort(keys)               # distinct keys: the row-major order of the edges
            vals = vals[order]
            del order
            rows = torch.div(keys, n, rounding_mode='floor')
            cols = keys - rows * n
    else:
        pairs_t = torch.as_tensor(np.asarray(pairs), dtype=torch.long, device=device)
        vals = torch.as_tensor(te_values.astype(np.float32), device=device)
        keys = pairs_t[:, 0] * n + pairs_t[:, 1]
        del pairs_t
        keys, order = torch.sort(keys)                   # distinct keys: the row-major order of the edges
        vals = vals[order]
        del order
        rows = torch.div(keys, n, rounding_mode='floor')
        cols = keys - rows * n
    n_edges = int(keys.numel())

    native = _native_dpi(device)
    if native is not None:
        # The same rule as an existence test in the native extension: an edge goes when some mediator k has
        # fl(TE(i -> k) + t) > TE(i -> j) and fl(TE(k -> j) + t) > TE(i -> j) (or fl(0 + t) > TE(i -> j)), the
        # shorter side scanned until the first such k. The kept edges and their order are those below.
        keep = ~native.dpi_removed(rows, cols, vals, n, float(dpi_trim_threshold))
        if not bool(keep.any()):
            return make_grn(variable_names, np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32))
        return make_grn(variable_names, torch.stack((rows[keep], cols[keep]), dim=1).cpu().numpy(),
                        vals[keep].cpu().numpy())

    counts = torch.bincount(rows, minlength=n)
    has_outgoing = counts > 0
    row_ptr = torch.zeros(n + 1, dtype=torch.long, device=device)
    row_ptr[1:] = torch.cumsum(counts, 0)
    del counts
    kmask = (vals > 0) & has_outgoing[cols]
    k_rows, k_cols, k_vals = rows[kmask], cols[kmask], vals[kmask]
    del kmask
    k_ptr = torch.zeros(n + 1, dtype=torch.long, device=device)
    k_ptr[1:] = torch.cumsum(torch.bincount(k_rows, minlength=n), 0)
    row_ptr_h = row_ptr.cpu().numpy()

    chunk = _term_chunk(device, n_edges)

    def _order_key(x):
        b = x.contiguous().view(torch.int32).to(torch.int64)
        return torch.where(b >= 0, b + (1 << 31), (1 << 31) - 1 - (b & 0x7FFFFFFF))

    def _lookup(q):
        """TE(k -> j) of the dense edge matrix for keys q = k * n + j (0 for a pair that is not an edge)."""
        pos = torch.searchsorted(keys, q).clamp_(max=n_edges - 1)
        return torch.where(keys[pos] == q, vals[pos], torch.zeros((), dtype=torch.float32, device=device))

    k_shift = k_vals + dpi_trim_threshold if dpi_trim_threshold != 0.0 else k_vals
    k_key = (k_rows << 32) | _order_key(k_shift.to(torch.float32))
    k_sort = torch.argsort(k_key, stable=True)
    k_key, k_cols, k_vals = k_key[k_sort], k_cols[k_sort], k_vals[k_sort]
    del k_sort, k_shift

    trimmed_pairs = []
    trimmed_tes = []
    for row_start in range(0, n, batch_size):
        row_end = min(row_start + batch_size, n)
        e0, e1 = int(row_ptr_h[row_start]), int(row_ptr_h[row_end])
        if e1 == e0:
            continue
        b_rows, b_cols, b_vals = rows[e0:e1], cols[e0:e1], vals[e0:e1]
        if not bool(has_outgoing[b_cols].any()):
            _keep_without_mediators(b_rows, b_cols, b_vals, dpi_trim_threshold, trimmed_pairs, trimmed_tes)
            continue
        indirect = torch.zeros(e1 - e0, dtype=torch.float32, device=device)
        e_key = (b_rows << 32) | _order_key(b_vals)
        first = torch.searchsorted(k_key, e_key, right=True)
        k_end = k_ptr[b_rows + 1]
        cnt = k_end - first
        del e_key
        cum = torch.cumsum(cnt, 0)
        total = int(cum[-1])
        start = cum - cnt
        for q0 in range(0, total, chunk):
            q = torch.arange(q0, min(q0 + chunk, total), device=device)
            ee = torch.searchsorted(cum, q, right=True)
            kk = first[ee] + (q - start[ee])
            look = _lookup(k_cols[kk] * n + b_cols[ee])
            indirect.scatter_reduce_(0, ee, torch.minimum(k_vals[kk], look), reduce='amax', include_self=True)
            del q, kk, ee, look
        del first, k_end, cnt, cum, start
        if dpi_trim_threshold != 0.0:
            indirect += dpi_trim_threshold
        keep = b_vals >= indirect
        if not bool(keep.any()):
            continue
        trimmed_pairs.append(torch.stack((b_rows[keep], b_cols[keep]), dim=1).cpu().numpy())
        trimmed_tes.append(b_vals[keep].cpu().numpy())

    if not trimmed_pairs:
        return make_grn(variable_names, np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32))
    return make_grn(variable_names, np.concatenate(trimmed_pairs, axis=0), np.concatenate(trimmed_tes, axis=0))


def _dpi_fits(count, device) -> bool:
    """Whether the edges of _trim_sparse and the native evaluation of every edge at once fit ``device``."""
    if _DEVICE_EDGE_LIMIT is not None:
        return count <= int(_DEVICE_EDGE_LIMIT)
    from tenex._memory_plan import device_room
    from tenex._memory_plan import fits
    return fits(device_room(device), *(count * size for size in _EXTRACT_EDGE_TENSORS + _DPI_EDGE_TENSORS),
                device=device)


# Bytes of _trim_dense for each entry of the n x n matrix (the float32 matrix and a comparison) and for each edge (the
# arrays of the edges, their keys and sort, and the terms of a batch).
_DENSE_ENTRY_TENSORS = (4, 1)
_DENSE_EDGE_TENSORS = (8,) * 16


def _dense_dpi_fits(n, count, device) -> bool:
    if _DEVICE_EDGE_LIMIT is not None:
        return count <= int(_DEVICE_EDGE_LIMIT)
    from tenex._memory_plan import device_room
    from tenex._memory_plan import fits
    return fits(device_room(device), *(n * n * size for size in _DENSE_ENTRY_TENSORS),
                *(count * size for size in _DENSE_EDGE_TENSORS), device=device)


def _trim_native_planned(native, n, variable_names, pairs, te_values, device, dpi_trim_threshold):
    """_trim_sparse with the native evaluation for edges that do not fit the device at once: the edges in row-major
    order as int32 host arrays (sorted on the host when they are not), given to native.dpi_removed, which evaluates
    them at once when that fits the device memory after all and else in passes over ranges of the mediators that it
    plans (reading the edges in chunks). The kept edges, their values and their order are those of _trim_sparse."""
    pairs = np.asarray(pairs)
    values = np.asarray(te_values).astype(np.float32)
    keys = pairs[:, 0].astype(np.int64) * n + pairs[:, 1].astype(np.int64)
    if len(keys) > 1 and not bool(np.all(keys[1:] > keys[:-1])):
        order = np.argsort(keys, kind='stable')            # distinct keys: the row-major order of the edges
        keys = keys[order]
        values = values[order]
        del order
    rows = (keys // n).astype(np.int32)
    cols = (keys - rows.astype(np.int64) * n).astype(np.int32)
    del keys
    removed = native.dpi_removed(torch.from_numpy(rows), torch.from_numpy(cols), torch.from_numpy(values), n,
                                 float(dpi_trim_threshold), False, int(device.index if device.index is not None
                                                                   else torch.cuda.current_device()))
    keep = ~(removed.cpu().numpy() if isinstance(removed, torch.Tensor) else np.asarray(removed))
    del removed
    if not bool(keep.any()):
        return make_grn(variable_names, np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32))
    return make_grn(variable_names, np.stack((rows[keep], cols[keep]), axis=1), values[keep])


def _trim_native_any(native, n, variable_names, pairs, te_values, device, dpi_trim_threshold):
    """_trim_dense for any values (zero, negative, infinite and NaN values included) with the native existence test
    (native.dpi_removed of the CPU extension, or the planned passes of the native pipeline on a CUDA device), in
    host memory of the order of the edges: no n x n matrix.

    The existence test removes an edge of value v when fl(0 + t) > v or some k has fl(TE(i -> k) + t) > v and
    fl(TE(k -> j) + t) > v. For a finite threshold t this is the dense rule for values without NaN wherever every
    variable with an out-edge of a positive value is a mediator: rounded addition is monotone, and a term with a
    value <= 0 can only meet the condition when fl(0 + t) > v. The dense rule differs in two places, which are
    handled here first:
      - an edge whose value is NaN is always removed there (v >= x is false); it does not go to the test, and as an
        out-edge it can never meet the condition (its row is no mediator, below)
      - a variable whose row holds a NaN or both +inf and -inf (its float64 row sum is NaN) is no mediator there. Its
        out-edges go to the test from a new variable n + r of their own, which has no in-edge: they are tested with
        the same out-edges, and neither variable can be the mediator k of another edge.
    The kept edges are given in the order of _trim_dense: in row-major order, with their values, or, when no
    variable is a mediator, in the given order (every edge then keeps v >= fl(0 + t)).

    Host memory (the plan of the selection from p-values, tenex.inference.selectors._FDR_TRIM_EDGE_BYTES): at most
    45 bytes for each edge at once beside the given pairs and values, in steps that free their arrays and give the
    freed heap of the C library back to the system before the next (_release_free_heap): the float32 values (4) with
    the int64 keys of the edges (8), their order and sorted copies (8 + 8 + 4); the rows and columns (16) for the
    native test, whose lists take 24 and its result 1; then the kept pairs (16) and values (4) with the mask (1)."""
    from tenex.inference.surrogate_testing import _release_free_heap
    pairs = np.asarray(pairs)
    values = np.asarray(te_values).astype(np.float32)
    count = len(values)
    hidden = np.zeros(n, dtype=bool)                          # rows that are no mediators of the dense rule
    mediators = np.zeros(n, dtype=bool)
    positive_inf = np.zeros(n, dtype=bool)
    negative_inf = np.zeros(n, dtype=bool)
    for lo in range(0, count, _ANY_STEP):                  # (in steps, so that the masks of the edges stay small)
        hi = min(count, lo + _ANY_STEP)
        rows, part = pairs[lo:hi, 0], values[lo:hi]
        hidden[rows[np.isnan(part)]] = True
        mediators[rows[part > 0]] = True
        positive_inf[rows[part == np.inf]] = True
        negative_inf[rows[part == -np.inf]] = True
        del rows, part
    hidden |= positive_inf & negative_inf
    del positive_inf, negative_inf
    if not bool((mediators & ~hidden).any()):
        # no mediator: the indirect TE of every edge is 0, and the rule keeps v >= fl(0 + t) in the given order
        keep = values >= np.float32(dpi_trim_threshold)
        if bool(keep.all()):
            return make_grn(variable_names, pairs, values)
        return make_grn(variable_names, pairs[keep], values[keep])
    del mediators
    keys = pairs[:, 0].astype(np.int64)
    keys *= n
    keys += pairs[:, 1]
    if count > 1 and not bool(np.all(keys[1:] > keys[:-1])):
        order = np.argsort(keys, kind='stable')            # distinct keys: the row-major order of the edges
        keys = keys[order]
        values = values[order]
        del order
        _release_free_heap()
    rows, cols = np.divmod(keys, n)
    del keys
    _release_free_heap()
    nan = np.isnan(values)
    tested = None
    sources, n_test = rows, n
    if bool(hidden.any()):
        rank = np.cumsum(hidden) - 1                          # (n + the rank of a hidden row among them)
        moved = hidden[rows]
        sources = rows.copy()
        sources[moved] = n + rank[rows[moved]]
        n_test = n + int(hidden.sum())
        del rank, moved
    if bool(nan.any()):
        tested = ~nan
        sources, targets, test_values = sources[tested], cols[tested], values[tested]
    else:
        targets, test_values = cols, values
    del hidden, nan
    if device.type == 'cuda':
        removed = native.dpi_removed(torch.from_numpy(sources.astype(np.int32)),
                                     torch.from_numpy(targets.astype(np.int32)), torch.from_numpy(test_values), n_test,
                                     float(dpi_trim_threshold), False, int(device.index if device.index is not None
                                                                           else torch.cuda.current_device()))
    else:
        removed = native.dpi_removed(torch.from_numpy(sources), torch.from_numpy(targets),
                                     torch.from_numpy(test_values), n_test, float(dpi_trim_threshold))
    del sources, targets, test_values
    _release_free_heap()
    gone = removed.cpu().numpy() if isinstance(removed, torch.Tensor) else np.asarray(removed)
    del removed
    if tested is None:
        keep = ~gone
    else:
        keep = np.zeros(count, dtype=bool)
        keep[tested] = ~gone
        del tested
    del gone
    kept = int(keep.sum())
    if not kept:
        return make_grn(variable_names, np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32))
    out = np.empty((kept, 2), dtype=np.int64)
    at = 0
    for lo in range(0, count, _ANY_STEP):                  # (in steps: no copy of the kept rows and columns)
        hi = min(count, lo + _ANY_STEP)
        part = keep[lo:hi]
        size = int(part.sum())
        out[at:at + size, 0] = rows[lo:hi][part]
        out[at:at + size, 1] = cols[lo:hi][part]
        at += size
        del part
    del rows, cols
    _release_free_heap()
    return make_grn(variable_names, out, values[keep])


# Edges of one step of the masks of _trim_native_any.
_ANY_STEP = 1 << 20


def _native_dpi(device):
    """The native extension that evaluates DPI for edges on this device, or None for the PyTorch evaluation,
    which the hook fdr_dpi='torch' selects (tenex._hooks; the reference of the native one in the tests). On the CPU the native CPU
    extension evaluates it (tenex._ext.te_cpu.dpi_removed, the same rule). A CUDA device needs the native
    pipeline extension with dpi_removed, and a missing one raises RuntimeError."""
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    if (_hooks.get('fdr_dpi') or '').lower() == 'torch':
        return None
    if device.type == 'cpu':
        from tenex.kernels._loader import load_compiled
        module = load_compiled('te_cpu')
        if not hasattr(module, 'dpi_removed'):
            raise RuntimeError("the installed CPU extension tenex._ext.te_cpu has no dpi_removed; rebuild the "
                               "wheel from the current source tree")
        return module
    if device.type != 'cuda':
        return None
    # No automatic change of route: a missing extension or function is an error.
    try:
        native = _native_pipeline()
    except RuntimeError as error:
        if not isinstance(error.__cause__, ImportError):
            raise
        raise RuntimeError(f"DPI on CUDA needs the native pipeline extension tenex._ext.native_pipeline, which "
                           f"cannot be loaded ({error}). Install a compatible CUDA wheel.") from error
    if not hasattr(native, 'dpi_removed'):
        raise RuntimeError("DPI on CUDA needs the function dpi_removed of the native pipeline extension "
                           "tenex._ext.native_pipeline, which the installed extension does not have. Rebuild the "
                           "CUDA wheel from the current source tree.")
    return native


def _trim_dense_reference(n, variable_names, pairs, te_values, device, batch_size, dpi_trim_threshold):
    """The dense evaluation of _trim for any values (the reference of _trim_sparse in the tests)."""
    return _trim_dense(n, variable_names, pairs, np.asarray(te_values), device, batch_size, dpi_trim_threshold)
