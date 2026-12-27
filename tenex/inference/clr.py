"""
CLR — Context Likelihood of Relatedness.

Reference: Faith et al., PLoS Biology 5, e8 (2007), doi:10.1371/journal.pbio.0050008.

For each entry M[i,j], compute z-scores along both the row (i) and
the column (j), clamp negatives to zero, then combine:
    clr[i,j] = sqrt( max(z_row, 0)^2 + max(z_col, 0)^2 )

The mean and standard deviation (n - 1 in the denominator) of each row and
column are computed from integer sums (``statistics="fixed"``, default): the
values of a line are rounded to 64-bit fixed point at a scale set by the
largest magnitude of the line, and the integer sums do not depend on the order
of the additions. The scores are then formed with IEEE division, products,
sum and square root (a CUDA kernel on a GPU; PyTorch and NumPy on the CPU), so the
statistics, scores and edges are the same bits on every GPU model, on the CPU
and on any number of threads. ``statistics="library"`` takes the reductions
and elementwise operations of PyTorch in float64 and rounds the scores to
float32 at the end. Its reductions can differ between devices in their last
bits.

The TE values must be finite: a NaN or infinite entry raises a ``ValueError``
that gives their number, before any score is computed.

A row or column whose values are all equal has no spread. Its z-scores are 0
with both settings, on every device.
"""

import numpy as np
import torch

from tenex.inference import InferenceMethod
from tenex.inference import make_grn
from tenex.inference import check_sources
from tenex.inference.fdr import check_fdr_options
from tenex.inference.fdr import threshold_scores
from tenex._log import vprint
from tenex._memory_plan import device_reserved_bytes
from tenex._memory_plan import retries_out_of_memory
from tenex._device_calls import hold_for_call
from tenex._device_calls import holding_gpus

STATISTICS = ('fixed', 'library')

# Elements of the matrix per step of the reference statistics and of the 'library' scores (float64 and int64
# temporaries of this many elements): None takes as many rows as the memory available where the matrix is holds
# (_REFERENCE_ELEMENT_BYTES for each element; 2^24 elements where the available host memory is unknown), an integer
# sets the number (tests of the steps). The scores do not depend on it.
REFERENCE_CHUNK_ELEMENTS = None
_REFERENCE_ELEMENT_BYTES = 40


def _reference_rows(M, n):
    """The rows of one step of the reference statistics of the n x n matrix M."""
    if REFERENCE_CHUNK_ELEMENTS is not None:
        return max(1, REFERENCE_CHUNK_ELEMENTS // max(n, 1))
    from tenex._memory_plan import items
    from tenex._memory_plan import room
    if M.is_cuda:
        # the float64 arrays of a block of rows held at one time (the two standardized squares, their sum, its square
        # root and a temporary of the operations), as the allocator places them in its cache (device_items)
        from tenex._memory_plan import device_items
        return device_items(n, lambda rows: (8 * rows * max(n, 1),) * 5, M.device)
    return items(n, _REFERENCE_ELEMENT_BYTES * max(n, 1), room(M.device), unknown=max(1, (1 << 24) // max(n, 1)))


# The options of CLRMethod.infer (NetWeaver.infer('clr')): the thresholding options of the 'fdr' method and statistics.
_CLR_OPTIONS = frozenset({'fdr', 'top_k', 'sources', 'statistics'})


class CLRMethod(InferenceMethod):

    @property
    def name(self) -> str:
        return 'clr'

    @holding_gpus
    @retries_out_of_memory
    def infer(self, te_matrix, variable_names, device, **kwargs):
        unknown = set(kwargs) - _CLR_OPTIONS
        if unknown:
            raise TypeError(f"unknown options of the 'clr' method: {sorted(unknown)} (options: {sorted(_CLR_OPTIONS)})")
        # the thresholding options of the 'fdr' method, with its checks, before any score is computed
        fdr, top_k = check_fdr_options(kwargs.get('fdr', 0.01), kwargs.get('top_k', 0))
        sources = kwargs.get('sources', None)
        statistics = kwargs.get('statistics', 'fixed')
        if statistics not in STATISTICS:
            raise ValueError(f"statistics must be one of {STATISTICS}, got {statistics!r}")
        check_sources(variable_names, sources)      # before any score is computed
        hold_for_call([device])                     # the call holds its GPUs before any device work
        if device.type == 'cuda':
            _require_score_room(te_matrix, device, statistics)

        M = _score_input(te_matrix, device)       # (row-major: at most the one copy that _require_score_room counted)
        _require_finite(M)

        if statistics == 'fixed':
            # (the n x n scores in one piece: the least unit of the stage, which does not split)
            from tenex._memory_plan import record_unit
            record_unit("clr.scores")
            clr = clr_scores(M)
            del M
        else:
            clr = _library_scores(M)
            del M

        # Threshold on the device (FDR) or on the host copy (top-k).
        te_cut, pairs_cut = threshold_scores(clr, variable_names, sources, fdr=fdr, top_k=top_k)
        del clr
        grn = make_grn(variable_names, pairs_cut, te_cut)
        vprint(f"[TENEX] inference(clr): {len(grn)} links")
        return grn


def copied_bytes(te_matrix, device) -> int:
    """Device bytes of the float32 copy of te_matrix that the CLR scores make on ``device``: 0 when the matrix is a
    contiguous float32 tensor there, which is read in place; a float32 tensor of the device that is not contiguous
    (a transposed matrix) is read through its row-major copy (_score_input: clr_statistics, clr_scores and the
    deconvolution read a row-major matrix)."""
    if isinstance(te_matrix, torch.Tensor) and te_matrix.device == device and te_matrix.dtype == torch.float32 \
            and te_matrix.is_contiguous():
        return 0
    return 4 * int(np.prod(np.shape(te_matrix)))


def score_phases(n, statistics='fixed') -> tuple:
    """The device tensors (bytes, in the order of their allocation) of the CLR scores of an n x n float32 matrix on a
    CUDA device besides the matrix, in phases whose tensors are held at one time: with statistics='fixed' the
    statistics (the int64 maxima and sums and the float32 means and standard deviations of the rows and columns),
    then the scores (the means, the clamped standard deviations and the n x n float32 scores); with
    statistics='library' the float64 copy of the matrix, its statistics and their clamped copies, the masks of the
    lines without spread, the float32 scores and the float64 temporaries of one row."""
    n = int(n)
    if statistics == 'fixed':
        return ((16 * n, 16 * n, 8 * n, 8 * n), (8 * n, 8 * n, 4 * n, 4 * n, 4 * n * n))
    return ((8 * n * n,) + (8 * n,) * 8 + (n, n, 4 * n * n) + (8 * n,) * 5,)


def score_device_bytes(n, statistics='fixed', held=(), device=None) -> int:
    """The least device memory (bytes in the segments of the PyTorch allocator) of the CLR scores of an n x n float32
    matrix on CUDA device ``device`` (score_phases), after the tensors of ``held`` bytes (the copy of the matrix),
    beside the held free blocks of the device (device_reserved_bytes; None: from an empty cache). The call itself
    checks its room with require_room, as the allocator places the phases in its cache."""
    return max(device_reserved_bytes(device, *held, *phase) for phase in score_phases(n, statistics))


def _require_score_room(te_matrix, device, statistics):
    """MemoryRefusal before any work when the least device memory of the CLR scores (score_device_bytes) does not fit
    the memory that the plans can take on ``device``: the scores of every pair are one n x n tensor there."""
    from tenex._memory_plan import require_room
    n = int(np.shape(te_matrix)[0])
    copied = copied_bytes(te_matrix, device)
    copy = ' and the float32 copy of the matrix' if copied else ''
    # (as the allocator places the tensors in its cache: the plans read the room without emptying it)
    require_room(f"the CLR scores of {n:,} variables", [(copied,) + phase for phase in score_phases(n, statistics)],
                 device, detail=f" (the n x n float32 scores{copy}, with statistics={statistics!r})")


def _require_finite(M):
    """ValueError when an entry of M is NaN or infinite: the statistics of CLR read every entry of a row and a
    column. The smallest and the largest entry are taken where M is (NaN propagates to both); the entries are
    counted only for a matrix with such a value."""
    if M.numel() == 0:
        return
    low, high = torch.aminmax(M)
    if bool(torch.isfinite(low)) and bool(torch.isfinite(high)):
        return
    count = int((~torch.isfinite(M)).sum())
    raise ValueError(f"CLR needs finite TE values; entries that are NaN or infinite: {count} of {M.numel()}")


def _without_spread(M, dim):
    """The rows (dim=1) or columns (dim=0) of M whose values are all the same finite value, as a mask that
    broadcasts over M. The smallest and the largest value of a line are exact, so the mask is the same on every
    device."""
    smallest, largest = torch.aminmax(M, dim=dim, keepdim=True)
    return (smallest == largest) & torch.isfinite(smallest)


def _library_scores(M):
    """The CLR scores with the reductions and elementwise operations of PyTorch in float64, rounded to float32 at
    the end (statistics='library'): the means and standard deviations of the rows and columns of the float64
    matrix, then the z-scores, their squares, sum and square root in blocks of rows. float64 keeps the squares of
    values up to the float32 maximum and the z-scores of a line whose spread is a few units in the last place of
    float32.

    A row or column whose values are all equal has no spread, and its z-scores are 0 as with statistics='fixed'."""
    n = M.shape[0]
    D = M.to(torch.float64)
    row_std, row_mean = torch.std_mean(D, dim=1, keepdim=True)
    col_std, col_mean = torch.std_mean(D, dim=0, keepdim=True)
    row_std = row_std.clamp(min=1e-12)
    col_std = col_std.clamp(min=1e-12)
    flat_rows = _without_spread(M, 1)
    flat_cols = _without_spread(M, 0)
    clr = torch.empty_like(M)
    step = _reference_rows(M, n)
    from tenex._memory_plan import record_pieces
    record_pieces("clr.reference_rows", n, step)
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        block = D[i0:i1]
        z2 = ((block - row_mean[i0:i1]) / row_std[i0:i1]).clamp(min=0).square()
        z2.masked_fill_(flat_rows[i0:i1], 0)
        t = ((block - col_mean) / col_std).clamp(min=0).square()
        t.masked_fill_(flat_cols, 0)
        clr[i0:i1] = (z2 + t).sqrt().to(torch.float32)
    del D
    clr.fill_diagonal_(0)
    return clr


def clr_scores(matrix, *, metal=False):
    """The CLR scores of the float32 ``matrix`` with the statistics of clr_statistics (statistics='fixed'): a CUDA
    kernel on a CUDA device (IEEE division, products, sum and square root), the same IEEE operations on the CPU
    (PyTorch, and NumPy for the square root), so the scores are the same bits on every device."""
    row_mean, row_std, col_mean, col_std = (clr_statistics_reference(matrix, metal=True)
                                             if metal else clr_statistics(matrix))
    row_std = row_std.clamp(min=1e-12)
    col_std = col_std.clamp(min=1e-12)
    if matrix.is_cuda:
        from tenex.inference.nd import native_module
        with torch.cuda.device(matrix.device):
            return native_module().clr_scores(matrix.contiguous(), row_mean, row_std, col_mean, col_std)
    z2 = matrix - row_mean.reshape(-1, 1)
    z2.div_(row_std.reshape(-1, 1)).clamp_(min=0).square_()
    t = matrix - col_mean.reshape(1, -1)
    t.div_(col_std.reshape(1, -1)).clamp_(min=0).square_()
    z2 += t
    del t
    # NumPy's float32 square root is the IEEE one; the vectorized CPU square root of PyTorch is not correctly
    # rounded (it differs from it in about 17% of random values)
    z2 = z2.contiguous()
    np.sqrt(z2.numpy(), out=z2.numpy())
    z2[torch.isnan(z2)] = float('nan')              # one quiet NaN (0x7fc00000), as the CUDA kernel writes
    z2.fill_diagonal_(0)
    return z2


def clr_statistics(matrix):
    """(row mean, row std, column mean, column std) of the float32 ``matrix`` as float32 tensors on its device,
    with integer sums (see the module docstring): the CUDA kernels of tenex._ext.network_deconvolution on a
    CUDA device, clr_statistics_reference elsewhere (the same bits)."""
    if matrix.shape[0] < 2:
        raise ValueError("CLR needs at least two variables")
    if matrix.is_cuda:
        from tenex.inference.nd import native_module
        with torch.cuda.device(matrix.device):
            return native_module().clr_statistics(matrix.contiguous())
    return clr_statistics_reference(matrix)


def _powers_of_two(k):
    """2.0 ** k for int64 exponents in [-1022, 1023], exactly (built from the bits of the float64 values)."""
    return ((k + 1023) << 52).view(torch.float64)


def _line_scales(maxima, f_bits):
    """(scale 2^(F - e), exponent e, line usable) of float64 line maxima: maxima that are zero or not finite get
    scale 0 (their lines are skipped)."""
    usable = torch.isfinite(maxima) & (maxima > 0)
    _, e = torch.frexp(torch.where(usable, maxima, torch.ones_like(maxima)))
    e = e.to(torch.int64)
    scale = torch.where(usable, _powers_of_two(f_bits - e), torch.zeros_like(maxima))
    return scale, e, usable


def _finish(sums, maxima, f_bits, divisor, root):
    """mean (or std with root) of the lines from their integer sums, as clr_finish_kernel."""
    scale, e, usable = _line_scales(maxima, f_bits)
    total = sums.to(torch.float64) * torch.where(usable, _powers_of_two(e - f_bits), torch.zeros_like(maxima))
    value = total / float(divisor)
    if root:
        value = value.sqrt()
    out = value.to(torch.float32)
    out = torch.where(usable, out, torch.zeros_like(out))
    return torch.where(torch.isfinite(maxima), out, torch.full_like(out, float('nan')))


def _quantized(values, scale):
    """rint(values * scale) in int64, 0 where scale is 0."""
    q = torch.round(values * scale)
    return torch.where(scale != 0, q, torch.zeros_like(q)).to(torch.int64)


def clr_statistics_reference(matrix, between=None, *, metal=False):
    """clr_statistics with PyTorch operations on any device, in row blocks: float64 products, round half to
    even, int64 sums (exact, so their order does not matter). ``between`` (optional) is called before every block,
    with blocks of at most 2^22 elements then, so that a caller can stop the work within one block."""
    n = matrix.shape[0]
    f_bits = 62 - (n - 1).bit_length()
    matrix = matrix.to(torch.float32)
    step = _reference_rows(matrix, n)
    if between is not None:
        step = min(step, max(1, (1 << 22) // max(n, 1)))
    blocks = [(i, min(n, i + step)) for i in range(0, n, step)]

    def maxima(dev_rows, dev_cols):
        row = torch.empty(n, dtype=torch.float64, device=matrix.device)
        col = torch.full((n,), 0.0, dtype=torch.float64, device=matrix.device)
        for i0, i1 in blocks:
            if between is not None:
                between()
            r, c = dev_rows(i0, i1), dev_cols(i0, i1)
            row[i0:i1] = r.amax(dim=1)
            col = torch.maximum(col, c.amax(dim=0)) if i0 else c.amax(dim=0)
        return row, col

    def reduce_line(block, dim):
        # Products and rounding stay in binary64. Each quantized block is
        # int64 with a guaranteed exact sum in any reduction order.
        if metal:
            return block.to("mps").sum(dim=dim).cpu()
        return block.sum(dim=dim)

    def sums(values_rows, values_cols, row_scale, col_scale):
        row = torch.empty(n, dtype=torch.int64, device=matrix.device)
        col = torch.zeros(n, dtype=torch.int64, device=matrix.device)
        for i0, i1 in blocks:
            if between is not None:
                between()
            row[i0:i1] = reduce_line(_quantized(values_rows(i0, i1), row_scale[i0:i1, None]), 1)
            col += reduce_line(_quantized(values_cols(i0, i1), col_scale[None, :]), 0)
        return row, col

    def absolute(i0, i1):
        return matrix[i0:i1].abs().to(torch.float64)

    def plain(i0, i1):
        return matrix[i0:i1].to(torch.float64)

    row_max, col_max = maxima(absolute, absolute)
    row_scale, _, _ = _line_scales(row_max, f_bits)
    col_scale, _, _ = _line_scales(col_max, f_bits)
    row_sum, col_sum = sums(plain, plain, row_scale, col_scale)
    row_mean = _finish(row_sum, row_max, f_bits, n, False)
    col_mean = _finish(col_sum, col_max, f_bits, n, False)

    def row_squares(i0, i1):
        return (matrix[i0:i1].to(torch.float64) - row_mean[i0:i1, None].to(torch.float64)).square()

    def col_squares(i0, i1):
        return (matrix[i0:i1].to(torch.float64) - col_mean[None, :].to(torch.float64)).square()

    row_max2, col_max2 = maxima(row_squares, col_squares)
    row_scale2, _, _ = _line_scales(row_max2, f_bits)
    col_scale2, _, _ = _line_scales(col_max2, f_bits)
    row_sum2, col_sum2 = sums(row_squares, col_squares, row_scale2, col_scale2)
    row_std = _finish(row_sum2, row_max2, f_bits, n - 1, True)
    col_std = _finish(col_sum2, col_max2, f_bits, n - 1, True)
    return row_mean, row_std, col_mean, col_std


def _score_input(te_matrix, device):
    """The TE matrix as a row-major float32 tensor on ``device``: a contiguous float32 tensor of that device is used
    where it is, any other tensor of the device is converted in one row-major copy there (copied_bytes), and host
    values are made row-major on the host before their upload."""
    if isinstance(te_matrix, torch.Tensor):
        if te_matrix.device == device:
            if te_matrix.dtype == torch.float32 and te_matrix.is_contiguous():
                return te_matrix
            return te_matrix.to(torch.float32, memory_format=torch.contiguous_format)
        te_matrix = te_matrix.cpu().numpy()
    return torch.from_numpy(np.ascontiguousarray(te_matrix, dtype=np.float32)).to(device)
