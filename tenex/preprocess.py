"""GPU-accelerated preprocessing for TENEX.

FastTENET/MATE defines the discretization semantics for every method. The
NumPy reference implementation and the compiled CUDA ports produce identical
partitions; backend selection is independent of optional bin coarsening.
"""

import numpy as np
import torch
from tenex._device_calls import carried

from .fasttenet_discretizer import discretize as discretize_fasttenet
from tenex._memory_plan import release_cache
from tenex._memory_plan import refusal
from tenex._memory_plan import retries_out_of_memory


# ─────────────────────────────────────────────────────────────────────────────
# Data alignment (CPU, done once)
# ─────────────────────────────────────────────────────────────────────────────

def align_data(exp_data: np.ndarray,
               trajectory: np.ndarray,
               branch: np.ndarray,
               branch_id: int = 1) -> np.ndarray:
    """
    Select cells on a given branch, sort by pseudotime.

    Parameters
    ----------
    exp_data : (n_genes, n_cells) float32
    trajectory : (n_cells,) float32  pseudotime
    branch : (n_cells,) int32
    branch_id : which branch to use

    Returns
    -------
    refined : (n_genes, n_selected_cells) float32
    """
    n_cells = exp_data.shape[1]
    if len(trajectory) != n_cells or len(branch) != n_cells:
        raise ValueError(
            f"Dimension mismatch: exp_data has {n_cells} cells, "
            f"trajectory has {len(trajectory)}, branch has {len(branch)}"
        )
    mask = branch == branch_id
    if mask.sum() == 0:
        raise ValueError(f"No cells found with branch_id={branch_id}")
    selected_trj = trajectory[mask]
    # A stable sort keeps cells with equal pseudotime in their input order.
    # The default sort of NumPy breaks ties differently depending on the CPU
    # (SIMD sorting with or without AVX-512), and the order of tied cells
    # changes TE: in float32, 11,506 zebrafish and 37,834 CeNGEN cells share
    # a pseudotime value with another cell.
    order = np.argsort(selected_trj, kind='stable')
    return exp_data[:, mask][:, order]


# ─────────────────────────────────────────────────────────────────────────────
# Discretizers (FastTENET reference and CUDA port)
# ─────────────────────────────────────────────────────────────────────────────

def bin_fsbw_l_cuda(arr: torch.Tensor, kp: float = 0.5, bin_limit: int = None):
    """Run FSBW-L and dense remapping with the TENEX AOT CUDA extension.

    The extension computes per-gene statistics with the sequential float32
    reduction used on FastTENET's aligned matrix, assigns raw bins, and remaps
    occupied bins consecutively.
    Dense remapping uses one CUDA block per gene and an occupancy vector in
    dynamic shared memory. If an unusually wide raw-bin range does not fit in
    shared memory, the general remapper (:func:`remap_bins`) is used only for
    the remapping stage; statistics and raw-bin assignment remain in CUDA.

    ``bin_limit`` caps the number of bins of each gene during binning, as in
    :func:`tenex.fasttenet_discretizer.discretize`.

    Returns
    -------
    bin_arr : (n_genes, T, 1) int32 CUDA tensor with dense bin indices
    n_bins : (n_genes,) int32 CUDA tensor with FSBW-L formula bin counts
    n_per_var : (n_genes,) int32 CUDA tensor with occupied bin counts
    b_max : maximum occupied bin count
    """
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    if arr.device.type != 'cuda':
        raise ValueError("the CUDA binning backend requires a CUDA device")
    if arr.dtype != torch.float32 or arr.ndim != 2:
        raise ValueError(
            "the CUDA binning backend expects a two-dimensional float32 tensor"
        )

    # The binning extension has no run-time build: its compiled module is loaded in every mode, after the check of
    # its build tag, once in a process (load_compiled).
    from tenex.kernels import _loader
    binning_cuda = _loader.load_compiled("binning_cuda")

    raw_bins, n_bins, raw_spans = binning_cuda.fsbw_l_raw(
        arr.contiguous(), float(kp), int(bin_limit or 0)
    )
    max_raw_span = int(raw_spans.max().item())
    if max_raw_span == 2**31 - 1:
        # The binning kernel marks a gene without a float32 bin width with this span and -1 formula bins.
        marked = torch.nonzero(n_bins.reshape(-1) == -1).reshape(-1)
        if marked.numel():
            raise ValueError(
                f"no float32 bin width represents the values of the gene in row {int(marked[0])} of the binned "
                f"rows: their standard deviation rounds to 0 or to infinity in float32, or their maximum - minimum "
                f"exceeds the float32 range; scale the data")
    props = torch.cuda.get_device_properties(arr.device)
    shared_limit = max(
        getattr(props, 'shared_memory_per_block_optin', 0),
        props.shared_memory_per_block,
    )

    if max_raw_span * raw_bins.element_size() <= shared_limit:
        dense_bins, n_per_var = binning_cuda.dense_remap(raw_bins, raw_spans)
        dense_bins = dense_bins.unsqueeze(-1)
        b_max = int(n_per_var.max().item())
    else:
        # The raw range can be wider than the device's dynamic shared-memory
        # limit for pathological inputs. Keep the custom CUDA discretization
        # and use the general remapper for this uncommon case.
        dense_bins, n_per_var, b_max = remap_bins(raw_bins.unsqueeze(-1))

    return dense_bins, n_bins, n_per_var, b_max


# FastTENET/MATE is the semantic reference for every Python-facing method.
def _fasttenet_tensor_discretizer(method):
    """Adapt the NumPy reference implementation to the tensor interface of the discretizers."""
    def apply(arr: torch.Tensor, kp: float = 0.5, num_bins: int = None):
        values, counts = discretize_fasttenet(
            arr.detach().cpu().numpy(), method, kp=kp, num_bins=num_bins
        )
        values = np.asarray(values)
        if np.issubdtype(values.dtype, np.integer):
            values = values.astype(np.int32, copy=False)
        return (
            torch.from_numpy(values.copy()).to(arr.device),
            torch.from_numpy(np.asarray(counts, dtype=np.int32).copy()).to(arr.device),
        )

    return apply


bin_fsbw = _fasttenet_tensor_discretizer('fsbw')
bin_fsbw_l = _fasttenet_tensor_discretizer('fsbw-l')
bin_fsbw_r = _fasttenet_tensor_discretizer('fsbw-r')
bin_fsbw_b = _fasttenet_tensor_discretizer('fsbw-b')
bin_fsbw_i = _fasttenet_tensor_discretizer('fsbw-i')
bin_fsbw_t = _fasttenet_tensor_discretizer('fsbw-t')
bin_fsbn = _fasttenet_tensor_discretizer('fsbn')
bin_fsbq = _fasttenet_tensor_discretizer('fsbq')
bin_kmeans = _fasttenet_tensor_discretizer('k-means')
bin_log = _fasttenet_tensor_discretizer('log')

BINNING_METHODS = {
    'fsbw': bin_fsbw,
    'fsbw-l': bin_fsbw_l,
    'fsbw-r': bin_fsbw_r,
    'fsbw-b': bin_fsbw_b,
    'fsbw-i': bin_fsbw_i,
    'fsbw-t': bin_fsbw_t,
    'fsbn': bin_fsbn,
    'fsbq': bin_fsbq,
    'k-means': bin_kmeans,
    'log': bin_log,
    'default': bin_fsbw_l,
}


def _compact_dtype(bin_arr: torch.Tensor, b_max: int) -> torch.Tensor:
    """
    Auto type decision: choose the smallest integer dtype that can represent
    all bin values (0..b_max-1).  Reduces GPU memory by up to 4×.

    Bin values after remap_bins are always 0..b_max-1.
    After coarsen_bins, b_max ≤ smem_bin_limit (typically 28).
    Typical b_max: mESC≈11, skin≈23, zebrafish≈32, cengen≈55.

    Decision table:
        b_max ≤ 127   → int8   (4× savings vs int32)
        b_max ≤ 32767 → int16  (2× savings vs int32)
        otherwise        → int32  (no change)
    int16 bins with b_max ≤ 127 (after merging) → int8, on every device.
    """
    if bin_arr.dtype == torch.int32:
        if b_max <= 127:
            return bin_arr.to(torch.int8)
        elif b_max <= 32767:
            return bin_arr.to(torch.int16)
    elif bin_arr.dtype == torch.int16 and b_max <= 127:
        return bin_arr.to(torch.int8)
    return bin_arr


def remap_bins_multi_gpu(bin_arr: torch.Tensor, device_ids: list) -> tuple:
    """
    Multi-GPU version of remap_bins: split genes across GPUs, remap in parallel.

    bin_arr must be on CPU. Each GPU processes a chunk of genes independently.
    Results are gathered back to CPU and concatenated.
    Produces bit-for-bit identical results to single-GPU remap_bins.
    """
    from concurrent.futures import as_completed
    from tenex._worker_pool import ThreadPoolExecutor
    import math

    n_genes, T, K = bin_arr.shape
    n_gpus = len(device_ids)
    chunk = math.ceil(n_genes / n_gpus)

    results = [None] * n_gpus

    def _remap_chunk(rank):
        dev_id = device_ids[rank]
        torch.cuda.set_device(dev_id)
        dev = torch.device(f'cuda:{dev_id}')
        beg = rank * chunk
        end = min(beg + chunk, n_genes)
        if beg >= n_genes:
            return rank, torch.empty(0, T, K, dtype=torch.int32), \
                   torch.empty(0, dtype=torch.int32), 0

        # the rows of this GPU in chunks of genes that its memory holds beside the remap of one row
        remapped = torch.empty((end - beg, T, K), dtype=torch.int32)
        npg = _remap_on_device(bin_arr[beg:end], dev, remapped)
        return rank, remapped, npg, int(npg.max())

    with ThreadPoolExecutor(max_workers=n_gpus) as pool:
        futures = {pool.submit(carried(_remap_chunk), i): i for i in range(n_gpus)}
        for fut in as_completed(futures):
            rank, rem, npg, mb = fut.result()
            results[rank] = (rem, npg, mb)
    if any(result is None for result in results):
        raise RuntimeError("the multi-GPU remap of the bins: a device gave no rows, and none raised an error")

    all_rem = [r[0] for r in results if r[0].shape[0] > 0]
    all_npg = [r[1] for r in results if r[1].shape[0] > 0]
    b_max = max(r[2] for r in results)

    return torch.cat(all_rem), torch.cat(all_npg), b_max


def remap_bins(bin_arr: torch.Tensor) -> tuple:
    """
    Remap each gene's bin indices to a dense 0..n_unique-1 range.

    The original FSBW-L formula assigns bin indices based on each gene's own
    std/min, so the *values* in bin_arr can be arbitrary non-negative integers.
    For example, binary data (make_binary=True) maps expression 0 → bin 0 and
    expression 1 → bin k_i where k_i = floor(1/std_i + 0.5).  With 1960 skin
    genes the global maximum k_i may reach 44, giving b_max=45 even though
    each gene uses only 2 distinct bins.

    This function performs a per-gene injective relabeling so that every gene's
    bin values are the consecutive integers 0, 1, ..., n_unique_i - 1.

    Mathematical note
    -----------------
    TE(Y→X) = Σ p(xt+1, xt, yt) log [ p(xt+1,xt,yt)·p(xt) / (p(xt+1,xt)·p(xt,yt)) ]

    TE depends only on the *joint distribution* p(xt+1, xt, yt), not on the
    specific integer labels used for the bins.  An injective relabeling leaves
    the distribution unchanged:  every (xt+1, xt, yt) combination that occurred
    before the remapping still occurs with exactly the same count after, just
    under a different (smaller) label.  TE values are therefore bit-for-bit
    identical before and after remapping.

    Performance impact
    ------------------
    For binary data (skin dataset):  b_max 44 → 2, b_max³ 85184 → 8.
      - Full-SMEM kernel becomes applicable  (smem: 345 KB → 0.1 KB)
      - scatter_add batch tensors shrink 10 000×
      - OOM on formula broadcast eliminated
    For continuous data: b_max may stay the same if the gene with the
    globally largest bin already uses all bins 0..b_max-1, but intermediate
    genes get tighter bounds, reducing average histogram fill fraction.

    Parameters
    ----------
    bin_arr : (n_genes, T, K) int32 tensor (on CPU or GPU)

    Returns
    -------
    remapped   : (n_genes, T, K) int32 tensor — dense bin indices
    n_per_var : (n_genes,) int32 tensor — unique bin count per gene
    b_max   : int — max unique bins across all genes
    """
    n_genes, T, K = bin_arr.shape
    n = T * K
    flat = bin_arr.reshape(n_genes, n)           # (n_genes, T*K)
    if bin_arr.dtype == torch.int32:
        remapped = bin_arr
    else:
        # FSBW-I intentionally returns float32 interpolation values in MATE.
        # Map exact equality classes to dense integer states without flooring.
        remapped = torch.empty(
            (n_genes, T, K), dtype=torch.int32, device=bin_arr.device
        )
    remapped_flat = remapped.reshape(n_genes, n)
    n_per_var = torch.empty(n_genes, dtype=torch.int32, device=bin_arr.device)
    if n == 0:
        n_per_var.zero_()
        return remapped, n_per_var, int(n_per_var.max()) if n_genes else 0

    # In-place remapping: write the ranks back into the input tensor (no full copy, ~8.5 GB for CeNGEN). Integer
    # bins of a row whose span is at most max(n, 1024) states take the rank table of a block of rows (the occupancy
    # of each state, its prefix sum and a gather: O(n) time); the other rows (float32 FSBW-I values, or a wider
    # span) take torch.unique of the row. Both give the index of each value among the sorted distinct values.
    # A block holds as many rows as the memory available where the bins are (all rows when it is unknown); on a CUDA
    # device as the allocator places the blocks in its cache, beside the rows that it holds (the plans of
    # _remap_on_device and discretize, which count the table of every row of a chunk, leave one block).
    from tenex import _memory_plan
    from tenex.kernels import planned_items
    spans = _row_spans(flat)
    limit = _table_span_limit(n)
    item = bin_arr.element_size()
    if bin_arr.is_cuda and n_genes:
        _memory_plan.require_room(f"the remap of the bins of one gene ({n:,} values)",
                                  [(512, 512) + phase for phase in _remap_phases(n, spans, item)], bin_arr.device)
    elif n_genes:
        room = _memory_plan.room(bin_arr.device)
        one = None if room is None else _remap_row_bytes(n, spans, item, device=bin_arr.device)
        if one is not None and one > room:
            raise refusal(f"the remap of the bins of one gene ({n:,} values)", one, room, None, memory='host')
    start = 0
    blocks = 0
    while start < n_genes:
        if spans is None or spans[start] > limit:
            _, inv = torch.unique(flat[start], return_inverse=True)
            remapped_flat[start] = inv.to(torch.int32)
            n_per_var[start] = int(_.shape[0])
            del _, inv
            start += 1
            continue
        stop = start + 1
        while stop < n_genes and spans[stop] <= limit:
            stop += 1
        widths = np.maximum.accumulate(spans[start:stop])
        if bin_arr.is_cuda:
            rows = _memory_plan.device_items(
                stop - start, lambda r: (512, 512) + _table_blocks(r, n, int(widths[r - 1])), bin_arr.device)
        else:
            room = _memory_plan.room(bin_arr.device)
            rows = stop - start if room is None else planned_items(
                stop - start, lambda r: _table_blocks(r, n, int(widths[r - 1])), room, device=bin_arr.device)
        _remap_table(flat, remapped_flat, n_per_var, start, start + rows, int(widths[rows - 1]))
        start += rows
        blocks += 1
    if blocks:
        _memory_plan.record_pieces("discretize.remap_row_blocks", blocks, 1)

    b_max = int(n_per_var.max())
    return remapped, n_per_var, b_max


def _table_span_limit(n: int) -> int:
    """The widest span of states of a row of ``n`` values whose remap takes the rank table (as the counts of
    tenex.fasttenet_discretizer._occupied_bin_counts): max(n, 1024)."""
    return max(int(n), 1024)


def _row_spans(flat: torch.Tensor):
    """max - min + 1 of the integer states of each row of ``flat`` (int64 NumPy array), None for float values."""
    if flat.dtype.is_floating_point:
        return None
    if flat.shape[0] == 0 or flat.shape[1] == 0:
        return np.zeros(flat.shape[0], dtype=np.int64)
    spans = flat.amax(dim=1).to(torch.int64) - flat.amin(dim=1).to(torch.int64) + 1
    return spans.cpu().numpy()


def _table_blocks(rows: int, n: int, width: int) -> tuple:
    """Device blocks of the rank table of ``rows`` rows of ``n`` values and states of a span of ``width``: the int64
    offsets of the values, the int32 table, a scan buffer of its size and the row minima."""
    return (8 * rows * n, 4 * rows * width, 4 * rows * width, 8 * rows)


def _unique_blocks(n: int, item: int) -> tuple:
    """Device blocks of torch.unique of one row of ``n`` values of ``item`` bytes with the inverse: the sorted copy
    and its sort buffer, the int64 inverse and sort order, and the int32 copy of the inverse (a peak of about 33
    bytes a value measured for int32 and float32 rows of 10^5 to 4 x 10^6 values)."""
    return (n * item, n * item, 8 * n, 8 * n, 4 * n)


def _remap_ways(n: int, spans, item: int) -> list:
    """For each way that a row takes in remap_bins (_remap_row_bytes), the tensors of the remap of a block of rows as
    a function of its rows: the rank table of that many rows at the widest span of the table rows (one block of
    remap_bins), and torch.unique of a row (float values or a wider span), which takes one row at a time."""
    limit = _table_span_limit(n)
    ways = []
    if spans is None or bool((spans > limit).any()):
        unique = tuple(_unique_blocks(n, item))
        ways.append(lambda rows: unique)
    if spans is not None and bool((spans <= limit).any()):
        width = int(spans[spans <= limit].max())
        ways.append(lambda rows: tuple(_table_blocks(max(1, int(rows)), n, width)))
    return ways


def _remap_phases(n: int, spans, item: int, rows: int = 1) -> list:
    """The tensors of the remap of a block of ``rows`` rows, one tuple for each way that a row takes (_remap_ways)."""
    return [way(rows) for way in _remap_ways(n, spans, item)]


def _remap_row_bytes(n: int, spans, item: int, *held, device=None) -> int:
    """The segments of the PyTorch allocator that the remap of the largest row needs beside the blocks ``held`` (and
    beside the held free blocks of CUDA device ``device``): the rank table of the widest table row, or torch.unique
    of a row (float values or a wider span)."""
    from tenex.kernels import reserved_bytes
    limit = _table_span_limit(n)
    need = 0
    if spans is None or bool((spans > limit).any()):
        need = reserved_bytes(*held, *_unique_blocks(n, item), device=device)
    if spans is not None and bool((spans <= limit).any()):
        need = max(need, reserved_bytes(*held, *_table_blocks(1, n, int(spans[spans <= limit].max())), device=device))
    return need


def _remap_table(flat, remapped_flat, n_per_var, start: int, stop: int, width: int) -> None:
    """Ranks of the integer states of rows start:stop among the distinct states of each row: the occupancy of each
    state over the span of the row, its prefix sum and a gather (the index of the value in torch.unique of the
    row). The ranks are written into ``remapped_flat`` (which may be ``flat`` itself)."""
    block = flat[start:stop]
    low = block.amin(dim=1, keepdim=True)
    offsets = block.to(torch.int64).sub_(low)
    del low
    table = torch.zeros((stop - start, width), dtype=torch.int32, device=flat.device)
    table.scatter_(1, offsets, 1)
    table.cumsum_(1)
    n_per_var[start:stop] = table[:, -1]
    out = remapped_flat[start:stop]
    torch.gather(table, 1, offsets, out=out)
    out.sub_(1)


def _remap_on_device(rows_cpu: torch.Tensor, device: torch.device, out_cpu: torch.Tensor) -> torch.Tensor:
    """remap_bins of the host rows ``rows_cpu`` (n_genes, T, K) on CUDA ``device`` in chunks of genes, written into
    the int32 host array ``out_cpu`` (which may be ``rows_cpu`` itself); returns n_per_var on the host. A chunk holds
    as many genes as the memory available holds beside the remap of its rows (the rank table of every row of the
    chunk, so that remap_bins takes it in one block, or torch.unique of one row), at least one: a gene whose row and
    remap do not fit is refused with ValueError before any work. The ranks of a gene do not depend on the other
    genes."""
    from tenex._memory_plan import device_items
    from tenex._memory_plan import require_room
    n_genes = rows_cpu.shape[0]
    n = rows_cpu[0].nelement() if n_genes else 0
    flat = rows_cpu.reshape(n_genes, n)
    item = rows_cpu.element_size()
    spans = _row_spans(flat)
    n_per_var = torch.empty(n_genes, dtype=torch.int32)
    if n_genes == 0:
        return n_per_var
    ways = _remap_ways(n, spans, item)
    phases = [way(1) for way in ways]

    def blocks(genes):
        # the rows of a chunk, and the int32 ranks of float values beside them
        return (genes * n * item,) + ((genes * n * 4,) if rows_cpu.dtype.is_floating_point else ())

    # (the rows of a chunk beside the remap of its rows and the small tensors of a step, as the allocator places them
    # in its cache)
    require_room(f"the remap of the bins of one gene ({n:,} values)", [blocks(1) + phase for phase in phases], device)
    start = 0
    pieces = 0
    while start < n_genes:
        genes = min(device_items(n_genes - start, lambda g, way=way: (512, 512) + blocks(g) + way(g), device)
                    for way in ways)
        pieces += 1
        stop = start + genes
        chunk = rows_cpu[start:stop].to(device)
        chunk, npg, _ = remap_bins(chunk)
        out_cpu[start:stop] = chunk.cpu()
        n_per_var[start:stop] = npg.cpu()
        del chunk, npg
        release_cache(device)
        start = stop
    from tenex._memory_plan import record_pieces
    record_pieces("discretize.remap_chunks", pieces, 1)
    return n_per_var


def coarsen_bins(bin_arr: torch.Tensor,
                 n_per_var: torch.Tensor,
                 smem_bin_limit: int) -> tuple:
    """
    Bin coarsening: reduce each gene's bin count to smem_bin_limit via uniform merging.

    For genes where n_per_var[g] > smem_bin_limit, map old bins to new bins:
        new_bin = old_bin * smem_bin_limit // n_per_var[g]

    This maps [0, ng) → [0, smem_bin_limit) with all smem_bin_limit values present
    when ng > smem_bin_limit, because ng/smem_bin_limit > 1 ensures each new bin
    receives at least one old bin.

    After coarsening, n_per_var[g] = smem_bin_limit for affected genes (conservative:
    actual unique count equals smem_bin_limit for ng > smem_bin_limit, so the
    Adaptive-SMEM kernel allocates exactly the right SMEM and all pairs are
    guaranteed to fit within smem_optin).

    Accuracy tradeoff
    -----------------
    Coarsening reduces histogram resolution for high-bin genes.
    Impact is data-dependent:
      - Datasets with b_max ≤ smem_bin_limit: no coarsening applied → no accuracy loss.
      - CeNGEN (b_max=55, smem_bin_limit=28): corr 1.000→0.997, Top-10K 100%→98.8%.
      - Binary/low-density data (b_max ≤ 2): never affected.

    Vectorized: operates on GPU or CPU tensors without a Python loop over genes.

    Parameters
    ----------
    bin_arr        : (n_genes, T, K) int32
    n_per_var     : (n_genes,) int32
    smem_bin_limit : maximum bins per gene derived from device SMEM opt-in

    Returns
    -------
    bin_arr_coarsened : (n_genes, T, K) int32
    n_per_var_new    : (n_genes,) int32  — n_per_var_new[g] ≤ smem_bin_limit for all g
    b_max_new      : int               — max(n_per_var_new)
    """
    n_genes, T, K = bin_arr.shape
    needs_coarsen = (n_per_var > smem_bin_limit)          # (n_genes,) bool

    if not needs_coarsen.any():
        return bin_arr, n_per_var, int(n_per_var.max())

    n_coarsen = int(needs_coarsen.sum().item())

    # In-place coarsening: new_bin = old_bin * limit // n_per_var[g]
    idx = needs_coarsen.nonzero(as_tuple=True)[0]

    if bin_arr.device.type == 'cuda' and bin_arr.dtype == torch.int8:
        # CUDA kernel: zero extra memory, pure in-place
        # Ensure contiguous layout (dtype conversion may produce non-contiguous)
        bin_arr = bin_arr.contiguous()
        from tenex.kernels.adaptive_smem import _load_module
        _load_module().coarsen_bins_cuda(bin_arr, n_per_var, smem_bin_limit)
        torch.cuda.synchronize(bin_arr.device)
    else:
        # Vectorized, over blocks of the merged genes: a value of a merged row takes its gathered copy, an int32
        # copy, the product, the quotient and the copy in the type of the bins. A block holds as many rows as the
        # memory available where the bins are (all rows when it is unknown); the bins of a gene depend on its row
        # only.
        from tenex._memory_plan import items
        from tenex._memory_plan import room
        values, width = bin_arr[0].nelement(), bin_arr.element_size()
        if bin_arr.is_cuda:
            from tenex.kernels import planned_items
            # the blocks of the merged rows in the segments of the PyTorch allocator
            rows = planned_items(n_coarsen, lambda r: (r * values * width, r * values * 4, r * values * 4,
                                                       r * values * 4, r * values * width), room(bin_arr.device), device=bin_arr.device)
        else:
            rows = items(n_coarsen, max(1, values * (2 * width + 12)), room(bin_arr.device))
        for start in range(0, n_coarsen, rows):
            sub = idx[start:start + rows]
            ng_sub = n_per_var[sub].view(-1, 1, 1)
            bin_arr[sub] = (bin_arr[sub].to(torch.int32) * smem_bin_limit // ng_sub).to(bin_arr.dtype)

    # Update n_per_var: coarsened genes now have exactly smem_bin_limit distinct values
    # (proof: for ng > smem_bin_limit, the mapping i → i*smem_bin_limit//ng hits every
    # value 0..smem_bin_limit-1 at least once since ng/smem_bin_limit > 1).
    n_per_var[needs_coarsen] = smem_bin_limit
    new_max = int(n_per_var.max())

    # Re-compact dtype: after coarsening, b_max ≤ smem_bin_limit (typically 28)
    bin_arr = _compact_dtype(bin_arr, new_max)

    return bin_arr, n_per_var, new_max


def _bin_type(b_max: int) -> torch.dtype:
    """The type of _compact_dtype for bins of at most b_max values: int8, int16 or int32."""
    if b_max <= 127:
        return torch.int8
    return torch.int16 if b_max <= 32767 else torch.int32


def _fits_device(sizes, device: torch.device) -> bool:
    """Whether tensors of ``sizes`` bytes (one size or a tuple, allocated in this order and held at one time) fit the
    memory available on CUDA device ``device`` now, in the segments of the PyTorch allocator (reserved_bytes)."""
    from tenex._memory_plan import device_fits
    sizes = (sizes,) if isinstance(sizes, (int, np.integer)) else tuple(sizes)
    # (as the allocator places them in its cache: the plans read the room without emptying it)
    return device_fits(sizes, device)


def _binning_chunk(n_genes: int, T: int, device: torch.device) -> int:
    """Genes of one chunk of the FSBW-L binning on the GPU: as many as the memory that the process can take on the
    device holds: the float32 input, the int32 raw bins, the statistics, the dense bins and their narrow copy, in
    the segments of the PyTorch allocator. The bins of a gene do not depend on the other genes."""
    from tenex._memory_plan import device_items
    # (beside the small tensors of a step, as the allocator places them in its cache)
    return device_items(n_genes, lambda g: (512, 512, 4 * g * T, 4 * g * T, 4 * g * T, 4 * g * T, g * T), device)


def _rows(arr, start: int, stop: int) -> np.ndarray:
    """Rows start:stop of the data to bin as a float32 NumPy array (a view of a NumPy array, or the dense rows of
    another row source that slices to them)."""
    return np.asarray(arr[start:stop])


def _require_result_room(sizes, device, what, detail='') -> None:
    """MemoryRefusal before the bins go to ``device`` (or before any work, with the least size they can take) when
    the tensors of ``sizes`` bytes, held at one time on the device, do not fit the memory that the plans can take
    there (in the segments of the PyTorch allocator): they are the least unit of a call that returns its bins on
    the device."""
    from tenex._memory_plan import require_room
    # (as the allocator places them in its cache: the plans read the room without emptying it)
    require_room(what, [tuple(sizes)], device, detail=detail)


@retries_out_of_memory
def discretize(arr: np.ndarray,
               method: str = 'fsbw-l',
               kp: float = 0.5,
               device: torch.device = None,
               binning_backend: str = 'numpy',
               num_bins: int = None,
               bin_limit: int = None,
               host_when_short: bool = False) -> tuple:
    """
    Full preprocessing pipeline: numpy → GPU tensor → binned integer array.

    Parameters
    ----------
    arr            : (n_genes, T) float32 numpy array (already aligned). With
                     binning_backend='cuda' also an object of that shape whose
                     row slices give the dense float32 rows (the rows of
                     compressed sparse data, made dense one chunk at a time).
    method         : binning method name
    kp             : bin width fraction
    device         : target torch device
    binning_backend : 'numpy' computes every method with the FastTENET/MATE
                      reference implementation. 'cuda' uses the compiled
                      FSBW-L CUDA kernel in this established path; all methods
                      are available in the native CUDA pipeline.
    num_bins        : fixed bin count for FSBN, FSBQ, k-means, and log. None
                      uses the FastTENET/MATE per-gene formula.
    bin_limit       : largest number of FSBW-L bins of a gene, applied during
                      binning without merging bins afterwards. None keeps the
                      FastTENET bins.
    host_when_short : True keeps the bins (and n_bins and n_per_var) in host
                      memory when the bins do not fit the memory available on
                      a CUDA ``device`` after the binning; the caller then moves
                      rows of them. False (default) returns them on ``device``.

    Returns
    -------
    bin_arr    : (n_genes, T, K) torch.Tensor on device, of the narrowest of
                 int8, int16 and int32 that holds b_max values
    n_bins     : (n_genes,)     int32 torch.Tensor on device (FSBW formula bins)
    b_max   : int  (max unique bins per gene after remap, used for kernel selection)
    n_per_var : (n_genes,) int32 torch.Tensor on device (unique bins after remap)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if binning_backend not in {'numpy', 'cuda'}:
        raise ValueError(
            "binning_backend must be 'numpy' or 'cuda' after resolution; "
            f"got {binning_backend!r}"
        )
    if device.type == 'cuda' and not host_when_short and len(getattr(arr, 'shape', ())) >= 2:
        # the least unit of a call that returns its bins on the device, before any work: the bins of every value in
        # the narrowest type (one byte), n_bins and n_per_var
        rows, values = int(arr.shape[0]), int(np.prod(arr.shape[1:]))
        _require_result_room((rows * values, 4 * rows, 4 * rows), device,
                             f"the bins of {rows:,} genes of {values:,} values",
                             detail=" (int8 bins, n_bins and n_per_var on the device)")

    if binning_backend == 'cuda':
        if device.type != 'cuda':
            raise ValueError("binning_backend='cuda' requires a CUDA device")
        if method.lower() not in ('fsbw-l', 'default'):
            raise ValueError(
                "binning_backend='cuda' currently supports only FSBW-L"
            )

        n_genes, T = arr.shape
        # Input and raw bins each use 4 bytes per element, and two arrays'
        # worth more for the statistics and the dtype compaction: as many genes
        # as the memory that the process can take on the device holds (the
        # bins of a gene do not depend on the other genes).
        max_genes = _binning_chunk(n_genes, T, device)
        from tenex._memory_plan import record_pieces
        record_pieces("discretize.gene_chunks", n_genes, max_genes)

        if max_genes < n_genes:
            # The bins of a chunk are made narrow on the device and copied into one host array of the type of
            # _compact_dtype for the largest bin count so far (int8, widened once to int16 or int32 when a chunk
            # needs it): the same integers as the int32 bins, in the type of the whole array.
            bin_arr_cpu = None
            n_bins_cpu = torch.empty(n_genes, dtype=torch.int32)
            n_per_var_cpu = torch.empty(n_genes, dtype=torch.int32)
            b_max = 0
            for i in range(0, n_genes, max_genes):
                end = min(i + max_genes, n_genes)
                chunk = torch.from_numpy(_rows(arr, i, end)).to(
                    dtype=torch.float32, device=device
                )
                bins, nbins, npg, chunk_max = bin_fsbw_l_cuda(
                    chunk, kp=kp, bin_limit=bin_limit
                )
                del chunk
                b_max = max(b_max, chunk_max)
                dtype = _bin_type(b_max)
                if bin_arr_cpu is None:
                    bin_arr_cpu = torch.empty((n_genes,) + tuple(bins.shape[1:]), dtype=dtype)
                elif bin_arr_cpu.dtype != dtype:
                    bin_arr_cpu = bin_arr_cpu.to(dtype)
                bin_arr_cpu[i:end].copy_(bins.to(dtype))
                n_bins_cpu[i:end].copy_(nbins)
                n_per_var_cpu[i:end].copy_(npg)
                del bins, nbins, npg
                release_cache(device)

            # (the counts first, as they go to the device below: they take the small pool of the allocator)
            if host_when_short and not _fits_device(
                    (4 * n_genes, 4 * n_genes, bin_arr_cpu.nelement() * bin_arr_cpu.element_size()), device):
                return bin_arr_cpu, n_bins_cpu, b_max, n_per_var_cpu
            # (the counts first: they take the small pool of the allocator, which the early check counted)
            n_bins_dev, n_per_var_dev = n_bins_cpu.to(device), n_per_var_cpu.to(device)
            _require_result_room((bin_arr_cpu.nelement() * bin_arr_cpu.element_size(),), device,
                                 f"the bins of {n_genes:,} genes", detail=f" ({bin_arr_cpu.dtype} bins on the device)")
            return bin_arr_cpu.to(device), n_bins_dev, b_max, n_per_var_dev

        arr_t = torch.from_numpy(_rows(arr, 0, n_genes)).to(dtype=torch.float32, device=device)
        bin_arr, n_bins, n_per_var, b_max = bin_fsbw_l_cuda(
            arr_t, kp=kp, bin_limit=bin_limit
        )
        del arr_t
        bin_arr = _compact_dtype(bin_arr, b_max)
        return bin_arr, n_bins, b_max, n_per_var

    if binning_backend == 'numpy':
        # One reference path prevents host backends from selecting different
        # bins at floating-point boundaries.
        bin_arr_np, n_bins_np = discretize_fasttenet(
            arr, method, kp=kp, num_bins=num_bins, bin_limit=bin_limit
        )
        if np.issubdtype(bin_arr_np.dtype, np.integer):
            bin_arr_np = bin_arr_np.astype(np.int32, copy=False)
        n_bins = torch.from_numpy(n_bins_np.copy()).to(device)

        n_genes = bin_arr_np.shape[0]
        T_np = bin_arr_np.shape[1]
        K_np = bin_arr_np.shape[2]

        if device.type == 'cuda':
            # Memory budget: bin_arr on GPU = n_genes * T * K * 4 bytes.
            # remap_bins is in-place, but _compact_dtype then makes a narrower
            # copy (int8: a quarter of the int32 array) while the int32 array
            # is still resident, so the whole-array path needs about 1.25x.
            # Without this margin an 11 GB GPU runs out of memory on CeNGEN
            # (9.1 GB of int32 bins plus a 2.1 GB int8 copy). The whole array
            # goes to the device when it and that copy (and the int64 temporaries
            # of remap_bins, a quarter more) fit the memory that the process can
            # take there; the bins are the same either way.
            n_values = T_np * K_np
            item = bin_arr_np.dtype.itemsize
            floating = not np.issubdtype(bin_arr_np.dtype, np.integer)
            # The whole array, its int32 ranks (in place for int32 bins) and its narrow copy, beside the remap of
            # every row in one block (the rank table of the rows at the widest span of the table rows, or
            # torch.unique of a row), as remap_bins takes them
            from tenex._memory_plan import device_fits
            from tenex._memory_plan import record_pieces
            from tenex._memory_plan import record_route
            spans = None if floating else _row_spans(torch.from_numpy(bin_arr_np.reshape(n_genes, n_values)))
            phases = _remap_phases(n_values, spans, item, n_genes)
            whole = (n_genes * n_values * item, n_genes * n_values * 4 if floating else 0, n_genes * n_values * 2)

            # (as the allocator places them in its cache)
            if not all(device_fits(whole + phase, device) for phase in phases):
                record_route("discretize.remap_in_chunks")
                # Too large for the GPU all at once: the rows are remapped on the GPU in chunks of genes planned
                # from the memory available, into an int32 host array, which goes to the GPU afterwards.
                raw_bin_arr_cpu = torch.from_numpy(bin_arr_np.copy())
                bin_arr_cpu = (
                    raw_bin_arr_cpu
                    if raw_bin_arr_cpu.dtype == torch.int32
                    else torch.empty(raw_bin_arr_cpu.shape, dtype=torch.int32)
                )
                n_per_var = _remap_on_device(raw_bin_arr_cpu, device, bin_arr_cpu)
                b_max = int(n_per_var.max())
                bin_arr = _compact_dtype(bin_arr_cpu, b_max)
                # (n_per_var first, as it goes to the device below)
                if host_when_short and not _fits_device((4 * n_genes, bin_arr.nelement() * bin_arr.element_size()),
                                                        device):
                    return bin_arr, n_bins.cpu(), b_max, n_per_var
                # (n_per_var first: it takes the small pool of the allocator beside n_bins, which the early check
                # counted)
                n_per_var_dev = n_per_var.to(device)
                _require_result_room((bin_arr.nelement() * bin_arr.element_size(),), device,
                                     f"the bins of {n_genes:,} genes", detail=f" ({bin_arr.dtype} bins on the device)")
                return bin_arr.to(device), n_bins, b_max, n_per_var_dev

            record_route("discretize.remap_whole")
            record_pieces("discretize.remap_chunks", n_genes, n_genes)
        bin_arr = torch.from_numpy(bin_arr_np.copy()).to(device)
    # Per-gene dense remapping: eliminate sparse histograms.
    # For binary data this reduces b_max from ~44 to 2 (8000× fewer histogram cells).
    # TE values are mathematically identical — only bin labels change.
    bin_arr, n_per_var, b_max = remap_bins(bin_arr)

    bin_arr = _compact_dtype(bin_arr, b_max)
    return bin_arr, n_bins, b_max, n_per_var


@retries_out_of_memory
def discretize_bin_max(arr, method: str = 'fsbw-l', kp: float = 0.5, device: torch.device = None,
                       binning_backend: str = 'numpy', num_bins: int = None) -> int:
    """The b_max of :func:`discretize` with the same arguments (no bin_limit), without keeping the bins: the CUDA
    binning runs over chunks of genes that the memory available on the device holds and keeps only the largest
    count of occupied bins (the bins of a gene depend on its row only); the NumPy binning keeps its bins on the
    host when they do not fit the device, and they are released at once."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if binning_backend != 'cuda':
        return int(discretize(arr, method=method, kp=kp, device=device, binning_backend=binning_backend,
                              num_bins=num_bins, host_when_short=True)[2])
    if device.type != 'cuda':
        raise ValueError("binning_backend='cuda' requires a CUDA device")
    if method.lower() not in ('fsbw-l', 'default'):
        raise ValueError("binning_backend='cuda' currently supports only FSBW-L")
    n_genes, T = arr.shape
    max_genes = _binning_chunk(n_genes, T, device)      # the chunk rule of discretize
    b_max = 0
    for i in range(0, n_genes, max_genes):
        chunk = torch.from_numpy(_rows(arr, i, min(i + max_genes, n_genes))).to(dtype=torch.float32, device=device)
        b_max = max(b_max, int(bin_fsbw_l_cuda(chunk, kp=kp)[3]))
        del chunk
    return b_max
