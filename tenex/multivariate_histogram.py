"""Native conditional histogram transfer entropy (TNX-mHTE) for segmented count series."""

from functools import lru_cache
from numbers import Integral, Real
import math
import signal
import sys
import threading

import numpy as np
import torch

from tenex._current_device import keeps_current_device
from tenex._device_calls import scoped
from tenex import _hooks
from tenex._dtype import resolve_dtype
from tenex._multivariate_devices import gather_columns, parallel_targets, resolve_counts, uses_cuda
from tenex._row_sample import sample_rows
from tenex.kernels._loader import load_compiled
from tenex.kernels._loader import selected_aot
from tenex.multivariate import MultivariateTEResult
from tenex.multivariate import _resolve_sources
from tenex.native import _cuda_tensor


# Rows of the bin cuts: the cuts of the change of the targets come from up to 50,000 lagged rows and the cuts of the
# summaries of each pair from up to 5,000 lagged rows; the cuts of the sources and of the current targets, and the
# default PCA sample, from up to 50,000 rows of the series (all rows when there are fewer). Each sample is the rows with
# the smallest SplitMix64 keys of their indices (tenex._row_sample, shared with mGTE).
_CHANGE_ROWS = 50_000
_SUMMARY_ROWS = 5_000
_LEVEL_ROWS = 50_000


_PYTHON_HANDLER = []


def _ignore_signal(signum, frame):
    return None


def _python_signals(module):
    """The signals that have a Python handler now, and the address of the C handler that Python installs for every such
    signal (0 when it cannot be found): the CPU path puts its own handler in front of that one only, and in front of a
    handler of another library only on a signal it never chained before. The address is found once, on the main
    thread, by giving a spare signal (one with the default action, from SIGRTMAX down, then SIGURG and SIGWINCH) a
    Python handler for a moment."""
    signals = [s for s in signal.valid_signals() if callable(signal.getsignal(s))]
    if _PYTHON_HANDLER:
        return _PYTHON_HANDLER[0], signals
    if threading.current_thread() is not threading.main_thread():
        return 0, signals
    spare = []
    if hasattr(signal, "SIGRTMAX") and hasattr(signal, "SIGRTMIN"):
        spare = list(range(int(signal.SIGRTMAX), int(signal.SIGRTMIN), -1))
    spare += [getattr(signal, name) for name in ("SIGURG", "SIGWINCH") if hasattr(signal, name)]
    address = 0
    for sig in spare:
        if signal.getsignal(sig) is not signal.SIG_DFL or module.signal_handler_address(int(sig)) != 0:
            continue
        signal.signal(sig, _ignore_signal)
        try:
            address = module.signal_handler_address(int(sig))
        finally:
            signal.signal(sig, signal.SIG_DFL)
        break
    _PYTHON_HANDLER.append(max(address, 0))
    return _PYTHON_HANDLER[0], signals


def host_pool_api():
    """The address of the table of the host pool of the CPU module, which the entries of the CUDA module take so that a
    process runs the host loops of both modules on one pool of threads."""
    return load_compiled("histogram_te_cpu", ("host_pool_api",)).host_pool_api()


def _check_counts(counts, sources, half_life):
    """A ValueError before any work for counts that are not finite and nonnegative, and for accumulated source counts
    (half_life) beyond the float64 range: one reduction over the counts (on their device), and the accumulation of the
    sources (activity = decay activity + count, in time order, as the native code) only when the largest count could
    reach that range. When a CUDA device has no room for these reductions, the same checks run over host copies of
    as many cells at a time as the host memory holds (the cells are independent)."""
    try:
        _check_counts_of(counts, sources, half_life)
    except RuntimeError as error:
        if not counts.is_cuda or "out of memory" not in str(error):
            raise
        torch.cuda.empty_cache()
        cells, steps = counts.shape[0], counts.shape[1]
        per_cell = steps * counts.shape[2] * counts.element_size() + (steps + 2) * len(sources) * 8
        room = _host_bytes()
        chunk = cells if room < 0 else max(1, min(cells, room // per_cell))
        for first in range(0, cells, chunk):
            _check_counts_of(counts[first:first + chunk].cpu(), sources, half_life)


def _check_counts_of(counts, sources, half_life):
    if counts.numel() == 0:
        return
    if not counts.is_cuda:
        _check_host_counts(counts, sources, half_life)
        return
    dtype = counts.dtype
    if dtype.is_floating_point:
        low, high = torch.aminmax(counts)
        low, high = float(low), float(high)
        if not (low >= 0.0 and high < math.inf):
            raise ValueError("counts must be finite and nonnegative")
    elif dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        low, high = torch.aminmax(counts)
        if int(low) < 0:
            raise ValueError("counts must be finite and nonnegative")
        high = float(high)
    else:
        high = float(2 ** (8 * counts.element_size()) - 1)
    if half_life is None:
        return
    decay = _decay(float(half_life))
    if high / (1.0 - decay) < sys.float_info.max / 2:
        return
    values = counts[:, :, list(sources)].to(torch.float64)
    activity = torch.zeros_like(values[:, 0, :])
    for t in range(values.shape[1]):
        activity = decay * activity + values[:, t, :]
        if not bool(torch.isfinite(activity).all()):
            raise ValueError("exponentially accumulated counts exceed float64 range")


def _check_host_counts(counts, sources, half_life):
    """_check_counts_of for host counts (a contiguous CPU tensor): one native pass over the counts on the host threads of
    the package (the reductions of PyTorch on the CPU run on the OpenMP threads of ATen, which a child of os.fork()
    cannot use after its parent ran a parallel region), and the accumulation with NumPy on the calling thread."""
    dtype = counts.dtype
    if dtype.is_floating_point or dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        low, high, nan = load_compiled("histogram_te_cpu", ("count_range",)).count_range(counts)
        if nan or not (low >= 0.0 and high < math.inf):
            raise ValueError("counts must be finite and nonnegative")
    else:
        high = float(2 ** (8 * counts.element_size()) - 1)
    if half_life is None:
        return
    decay = _decay(float(half_life))
    if high / (1.0 - decay) < sys.float_info.max / 2:
        return
    values = counts.numpy()[:, :, list(sources)].astype(np.float64)
    activity = np.zeros_like(values[:, 0, :])
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(values.shape[1]):
            activity = decay * activity + values[:, t, :]
            if not np.isfinite(activity).all():
                raise ValueError("exponentially accumulated counts exceed float64 range")


@lru_cache(maxsize=64)
def _decay(half_life):
    """The decay of the accumulation for a half-life, as the native code computes it (the host-independent exp of the
    package)."""
    module = load_compiled("gaussian_te_cpu", ("fixed_math",))
    argument = torch.tensor([-float.fromhex("0x1.62e42fefa39efp-1") / half_life], dtype=torch.float64)
    return float(module.fixed_math("exp", argument)[0])


_EMPTY = torch.empty(0, dtype=torch.int64)
_TARGET_FORMS = ("change", "level")
# the count dtypes (torch.uint16 and torch.uint32 exist from PyTorch 2.3)
_COUNT_DTYPES = tuple(dtype for dtype in (getattr(torch, name, None) for name in (
    "uint8", "uint16", "uint32", "int8", "int16", "int32", "int64", "float32", "float64")) if dtype is not None)
_CONDITIONINGS = ("summaries", "target")


def _host_bytes():
    """The host memory that the checks of CUDA counts in host chunks can use (-1 when unknown); the hook
    multivariate_host_bytes (tests) emulates a host with less memory. The CPU path measures its own host memory in
    native code by the same rule (without the GIL)."""
    from tenex._memory_plan import host_room
    room = host_room()
    emulated = _hooks.get("multivariate_host_bytes", "")
    if emulated:
        room = int(emulated) if room is None else min(int(room), int(emulated))
    return -1 if room is None else int(room)


def _device_short_of_memory(error):
    """Whether an error of the CLR on the device is a device without memory: torch.OutOfMemoryError, or the CUDA error
    "out of memory" (torch.AcceleratorError, a RuntimeError) when the driver could not load the code of a kernel."""
    return isinstance(error, torch.cuda.OutOfMemoryError) or (isinstance(error, RuntimeError) and
                                                         "out of memory" in str(error))


def _clr_rows(matrix, source_indices, genes):
    """CLR (tenex.inference.clr.clr_scores) of the genes x genes matrix that holds the source rows and zeros elsewhere,
    for the source rows, without that matrix: the statistics of its rows and columns come from the source rows, with
    the zero rows added exactly (_clr_source_rows), so the memory is that of blocks of the (sources, genes) rows. On a
    GPU that runs out of memory all the same (another process took it), the scores are computed on the CPU (the same
    bits) and copied back. The CPU work runs on a new thread (_on_new_thread) in stages that it can stop."""
    device = matrix.device
    if device.type == "cuda":
        try:
            scores = _clr_source_rows(None, matrix, source_indices, genes)
        except RuntimeError as error:                # torch.OutOfMemoryError and torch.AcceleratorError among them
            if not _device_short_of_memory(error):
                raise
            torch.cuda.empty_cache()
            return _on_new_thread(_clr_rows_on_host, matrix, source_indices, genes, device)
        return scores
    return _on_new_thread(_clr_rows_on_host, matrix, source_indices, genes, device)


class _Stopped(Exception):
    """The work of a call on a new thread stopped because the call ended (_on_new_thread)."""


def _clr_rows_on_host(stop, matrix, source_indices, genes, device):
    """_clr_rows on the CPU (_clr_source_rows), the scores copied to ``device``."""
    return _clr_source_rows(stop, matrix.to(device="cpu"), source_indices, genes).to(device)


def _clr_source_rows(stop, matrix, source_indices, genes):
    """The CLR scores (statistics='fixed') of the source rows of the genes x genes matrix P that holds the
    (sources, genes) rows of ``matrix`` at ``source_indices`` and zeros elsewhere, on the device of ``matrix``, with
    the operations of clr_statistics_reference and clr_scores, so the same bits as clr_scores(P)[source_indices].

    The row statistics of a source row are those of the row. A column of P holds the source values and genes - s
    zeros: a zero quantizes to 0 in the integer sums, its absolute value does not raise the maximum, and its squared
    deviation is the square of the column mean, the same integer for each zero row, so the column sums are those of
    the source rows plus genes - s times that integer. The rows go in blocks that the memory available there holds
    (no genes x genes array); ``stop`` (optional) is checked between the blocks."""
    from tenex.inference.clr import _finish
    from tenex.inference.clr import _line_scales
    from tenex.inference.clr import _quantized
    from tenex.inference.clr import _reference_rows

    def check():
        if stop is not None and stop.is_set():
            raise _Stopped()

    if genes < 2:
        raise ValueError("CLR needs at least two variables")
    dev = matrix.device
    rows32 = matrix.to(dtype=torch.float32)
    s = int(rows32.shape[0])
    zero_rows = genes - s
    f_bits = 62 - (genes - 1).bit_length()
    step = max(1, min(s, _reference_rows(rows32, genes)))
    blocks = [(i, min(s, i + step)) for i in range(0, s, step)]

    row_mean = torch.empty(s, dtype=torch.float32, device=dev)
    row_std = torch.empty(s, dtype=torch.float32, device=dev)
    col_max = None
    for i0, i1 in blocks:
        check()
        block = rows32[i0:i1].to(torch.float64)
        magnitude = block.abs()
        r_max = magnitude.amax(dim=1)
        c_max = magnitude.amax(dim=0)
        col_max = c_max if col_max is None else torch.maximum(col_max, c_max)
        del magnitude
        r_scale, _, _ = _line_scales(r_max, f_bits)
        r_mean = _finish(_quantized(block, r_scale[:, None]).sum(dim=1), r_max, f_bits, genes, False)
        squares = (block - r_mean[:, None].to(torch.float64)).square()
        r_max2 = squares.amax(dim=1)
        r_scale2, _, _ = _line_scales(r_max2, f_bits)
        row_mean[i0:i1] = r_mean
        row_std[i0:i1] = _finish(_quantized(squares, r_scale2[:, None]).sum(dim=1), r_max2, f_bits, genes - 1, True)
        del block, squares
    if zero_rows:
        col_max = torch.maximum(col_max, torch.zeros_like(col_max))
    col_scale, _, _ = _line_scales(col_max, f_bits)
    col_sum = torch.zeros(genes, dtype=torch.int64, device=dev)
    for i0, i1 in blocks:
        check()
        col_sum += _quantized(rows32[i0:i1].to(torch.float64), col_scale[None, :]).sum(dim=0)
    col_mean = _finish(col_sum, col_max, f_bits, genes, False)
    center = col_mean.to(torch.float64)
    col_max2 = None
    for i0, i1 in blocks:
        check()
        c_max2 = (rows32[i0:i1].to(torch.float64) - center[None, :]).square().amax(dim=0)
        col_max2 = c_max2 if col_max2 is None else torch.maximum(col_max2, c_max2)
    zero_square = (torch.zeros_like(center) - center).square()       # the squared deviation of a zero row
    if zero_rows:
        col_max2 = torch.maximum(col_max2, zero_square)
    col_scale2, _, _ = _line_scales(col_max2, f_bits)
    col_sum2 = torch.zeros(genes, dtype=torch.int64, device=dev)
    for i0, i1 in blocks:
        check()
        col_sum2 += _quantized((rows32[i0:i1].to(torch.float64) - center[None, :]).square(),
                               col_scale2[None, :]).sum(dim=0)
    if zero_rows:
        col_sum2 += zero_rows * _quantized(zero_square, col_scale2)
    col_std = _finish(col_sum2, col_max2, f_bits, genes - 1, True)

    row_std = row_std.clamp(min=1e-12)
    col_std = col_std.clamp(min=1e-12)
    rows = torch.as_tensor(np.asarray(source_indices, dtype=np.int64), device=dev)
    out = torch.empty((s, genes), dtype=torch.float32, device=dev)
    for i0, i1 in blocks:
        check()
        source = rows32[i0:i1]
        z2 = source - row_mean[i0:i1].reshape(-1, 1)
        z2.div_(row_std[i0:i1].reshape(-1, 1)).clamp_(min=0).square_()
        t = source - col_mean.reshape(1, -1)
        t.div_(col_std.reshape(1, -1)).clamp_(min=0).square_()
        z2 += t
        del t
        z2 = z2.contiguous()
        if dev.type == "cpu":
            # NumPy's float32 square root is the IEEE one (as clr_scores)
            np.sqrt(z2.numpy(), out=z2.numpy())
        else:
            torch.sqrt_(z2)
        z2[torch.isnan(z2)] = float("nan")         # one quiet NaN, as clr_scores
        z2[torch.arange(i1 - i0, device=dev), rows[i0:i1]] = 0      # the diagonal of the whole matrix
        out[i0:i1] = z2
        del z2
    return out


def _on_new_thread(function, *args):
    """function(stop, *args) on a new thread, for the PyTorch work of a call on the CPU: the OpenMP threads of ATen
    belong to the thread that started them, and in a child of os.fork() those of the thread that forked do not exist (a
    parallel region there waits for them forever), while a new thread starts threads of its own. The elementwise
    operations and the integer sums of that work give the same bits on any number of threads. When the call ends with
    an error (Ctrl-C), `stop` is set and the thread is joined before the error goes on, so no work of the call
    outlives it (the function checks `stop` between its stages)."""
    # (through the pool helper of the package, tenex._worker_pool.run_threads: one thread, joined also after a second
    # Ctrl-C, its error raised on the calling thread, under the device lease of the call)
    from tenex._worker_pool import run_threads
    stop = threading.Event()
    out = {}

    def run():
        out["value"] = function(stop, *args)

    run_threads(run, [()], stop=stop)
    return out["value"]


# The calling thread gets its current CUDA context and the current device of PyTorch back, as from every entry. The
# host work runs on the host pool of the package (host_pool.h), which gives its threads the default floating-point
# state itself (histogram_te_host_fpu.h), and nothing on the intra-op pool of PyTorch: so a host call leaves that pool
# alone (host_pool=False) and starts none of its threads, also in a child forked after the parent used them. A CUDA
# call holds its GPU from the checks of the device to its end, the CLR scores included (tenex._device_calls).
@keeps_current_device(uses_cuda, host_pool=False)
@scoped
def multivariate_histogram_te(
    counts, sources, *, variable_names=None, tau=1, half_life=None, n_components=0, burn_in=0, num_bins=2,
    target_form="change", conditioning="summaries", clr=False, pca_sample_indices=None, device=None,
    batch_cells=None, batch_targets=None, output_dtype="float32",
) -> MultivariateTEResult:
    """TNX-mHTE: the conditional histogram TE of each source to each target.

    Use CPU, a CUDA device or a list of CUDA devices. With multiple GPUs,
    TENEX splits target columns and gathers on the first GPU before CLR.

    ``counts`` is a contiguous nonnegative array of shape (cells, time, genes),
    as for ``multivariate_gaussian_te``: NumPy, CPU or CUDA PyTorch tensors, and
    CUDA DLPack producers such as CuPy. ``sources`` are distinct zero-based
    gene indices, or names of ``variable_names`` (one name for each gene), in
    the order of the output rows. Each cell is a
    separate series, standardized log1p counts within the cell (a half-life
    accumulates the source counts first), and the lagged rows (t, t + tau)
    start at ``burn_in``.

    With ``conditioning="summaries"`` (TNX-mHTE) the score of source i for
    target g is I(x_i(t); F_g | yhat, xhat) in bits: F_g is the future of the
    target (``target_form="change"``: y_g(t + tau) - y_g(t), or ``"level"``:
    y_g(t + tau)), xhat is the linear prediction of x_i from the conditioning
    set without x_i (the current target, the other sources, ``n_components``
    expression PCs and a constant; the source of the target itself is left
    out), and yhat is the linear prediction of the future level y_g(t + tau)
    from that set, less y_g(t) in the change form (the regression is on the
    level; in exact arithmetic this equals the prediction of the change, and on
    the rounded standardized values it is the definition the scores follow). x_i and F_g take ``num_bins`` quantile bins
    (cuts from up to 50,000 rows), yhat and xhat ``num_bins`` quantile bins of
    each pair (cuts from up to 5,000 lagged rows), so the conditioning has
    ``num_bins ** 2`` states. ``conditioning="target"`` conditions on the
    binned current target only: the pairwise histogram TE of the same rows
    (no PCs; the estimator of the result is then "TNX-HTE"). With ``clr=True``
    the result also holds the CLR scores of the TE matrix (``clr_matrix``:
    ``tenex.inference.clr.clr_scores`` of the genes x genes matrix with zero
    rows for the other genes, float32).

    The standardized series and the changes are the doubles nearest to their
    exact values, so values that are equal in exact arithmetic (for example
    the zeros of every series with a single nonzero point) share their bins,
    and yhat and xhat are functions of the conditioning row alone, so rows
    with the same conditioning row share their bins too. The sampled rows
    depend on the number of rows only. Counts that are not finite and
    nonnegative raise a ValueError before any work.
    The counts of every pair are integers, the PCA covariance and the
    regression products are exact integer sums rounded once, every other value
    has a fixed order of operations, and the cuts are exact order statistics.
    So the scores are the same bits on every GPU model, on the CPU path
    (``device="cpu"``, any host and number of threads) and for any
    ``batch_cells``, ``batch_targets`` or free memory. ``device=None`` takes the device
    of CUDA counts, else the current CUDA device when one is available, else
    the CPU. The call plans its memory from what it needs and the memory
    available when it starts, and splits cells, cut columns, targets and
    sources into batches when that memory is short. ``batch_cells`` and
    ``batch_targets`` set the most cells of one launch (one pass on the CPU)
    and the most targets of one block. Only a call whose smallest batches do
    not fit raises a ValueError, before any work. When other processes take
    device memory during the call, it starts again with a smaller plan within
    the memory then free, as long as a smaller plan fits (each restart shrinks
    the plan, and the scores do not depend on it). A single GPU that cannot hold the
    smallest batches hands the call to the host. A multi-GPU call raises a
    ValueError if a worker cannot hold its smallest batch. The CPU path computes the same
    bits into a result buffer that the device takes first, and a ValueError
    comes before any work when the device cannot take the result or the host
    cannot hold the smallest batches of the CPU path (which reads CUDA counts a
    pass of cells at a time). Ctrl-C ends the host work within its current
    parallel loop.
    ``memory_plan`` records the batches and the restarts; after such a handoff
    it holds the plan of the CPU path (its batches and host bytes) with
    ``cells_on_host`` equal to the number of cells. The TE uses
    ``output_dtype`` (float32 or float64: a name, or a NumPy, PyTorch or CuPy
    dtype). Returns a ``MultivariateTEResult``: the outputs of a CUDA call stay
    on its device (the ``*_device`` tensors), and the NumPy attributes are
    copies made on first access (for a call on the CPU, views of its tensors).
    """
    if isinstance(counts, np.ndarray):
        if not counts.flags.c_contiguous or not counts.dtype.isnative:
            raise ValueError("counts must be C-contiguous and native-endian")
        if counts.dtype.kind not in "iuf" or counts.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError("counts must contain integer, float32 or float64 values")
        counts = torch.from_numpy(counts if counts.flags.writeable else counts.copy())
    elif not isinstance(counts, torch.Tensor):
        counts = _cuda_tensor(counts)
    if counts is None or not counts.is_contiguous() or counts.ndim != 3:
        raise ValueError("counts must be a contiguous NumPy, PyTorch or CUDA DLPack array of shape (cells, time, genes)")
    if counts.dtype not in _COUNT_DTYPES:
        raise TypeError("counts must have a supported integer, float32 or float64 dtype")
    cells, steps, genes = counts.shape
    indices, names = _resolve_sources(sources, variable_names, genes)
    for name, value in (("tau", tau), ("burn_in", burn_in), ("n_components", n_components),
                        ("batch_cells", batch_cells if batch_cells is not None else 1),
                        ("batch_targets", batch_targets if batch_targets is not None else 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0 or value > 2**31 - 1:
            raise ValueError(f"{name} must be a nonnegative 32-bit integer")
    if cells == 0 or tau < 1 or tau + burn_in >= steps:
        raise ValueError("tau and burn_in must leave at least one valid lagged row in each cell")
    if batch_cells == 0 or batch_targets == 0:
        raise ValueError("batch_cells and batch_targets must be positive")
    if isinstance(num_bins, bool) or not isinstance(num_bins, Integral) or num_bins not in (2, 3, 4):
        raise ValueError("num_bins must be 2, 3 or 4")
    if target_form not in _TARGET_FORMS:
        raise ValueError(f"target_form must be one of {_TARGET_FORMS}")
    if conditioning not in _CONDITIONINGS:
        raise ValueError(f"conditioning must be one of {_CONDITIONINGS}")
    if conditioning == "target" and n_components:
        raise ValueError("conditioning='target' takes no principal components (n_components=0)")
    if not isinstance(clr, bool):
        raise TypeError("clr must be a bool")
    if half_life is not None and (isinstance(half_life, bool) or not isinstance(half_life, Real)
                                  or not math.isfinite(half_life) or half_life <= 0):
        raise ValueError("half_life must be positive and finite")
    output_dtype = resolve_dtype(output_dtype, name="output_dtype", allowed=("float32", "float64"))
    total_rows = cells * steps
    lagged_rows = cells * (steps - tau - burn_in)
    pca_rows = _EMPTY
    if n_components:
        if n_components > genes:
            raise ValueError("n_components cannot exceed the number of genes")
        if pca_sample_indices is None:
            pca_rows = sample_rows(total_rows, _LEVEL_ROWS)
        else:
            sample = np.asarray(pca_sample_indices)
            if sample.ndim != 1 or sample.dtype.kind not in "iu" or np.any(sample < 0) or np.any(sample >= total_rows):
                raise ValueError("pca_sample_indices must be a sequence of valid integers")
            pca_rows = torch.from_numpy(np.unique(sample).astype(np.int64))
            if pca_rows.numel() <= n_components:
                raise ValueError("pca_sample_indices must hold more distinct rows than n_components")
    elif pca_sample_indices is not None:
        raise ValueError("pca_sample_indices requires n_components > 0")
    summaries = conditioning == "summaries"
    change = target_form == "change"
    level_rows = sample_rows(total_rows, _LEVEL_ROWS)
    change_rows = sample_rows(lagged_rows, _CHANGE_ROWS) if change else _EMPTY
    summary_rows = sample_rows(lagged_rows, _SUMMARY_ROWS) if summaries else _EMPTY
    if summaries and lagged_rows <= len(indices) + n_components + 2:
        raise ValueError("too few lagged rows for the requested predictors")
    _check_counts(counts, indices.tolist(), half_life)
    metal = isinstance(device, str) and device.strip().lower() == "metal"
    if metal:
        from tenex.kernels.backends import backends
        from tenex.kernels.metal import count_states
        backends.get("metal").capabilities(())
        device = "cpu"
    resolved = resolve_counts(counts, device, "MultivariateHistogramTE", stream_cuda=True)
    device = resolved.primary
    source_indices = tuple(indices.tolist())
    sources = list(source_indices)
    def on_host(context):
        # The CPU path within the host memory; CUDA counts stay on their device and the CPU path copies a pass of cells
        # at a time (its host plan counts that copy).
        module = load_compiled("histogram_te_cpu", ("multivariate_histogram",))
        interruptible = threading.current_thread() is threading.main_thread()
        python_handler, python_signals = _python_signals(module) if interruptible else (0, [])
        try:
            return module.multivariate_histogram(
                counts, sources, int(tau), int(burn_in), 0.0 if half_life is None else float(half_life),
                int(n_components), pca_rows, level_rows, change_rows, summary_rows, int(num_bins), change, summaries,
                output_dtype == "float64", 0 if batch_cells is None else int(batch_cells),
                0 if batch_targets is None else int(batch_targets), interruptible, python_handler,
                [int(sig) for sig in python_signals],
                **({"count_states": count_states} if metal else {}),
            )
        except ValueError as error:
            if not context:
                raise
            raise ValueError(f"multivariate histogram TE{context}, and there: {error}") from None

    cells_on_host = 0
    if device.type == "cpu":
        matrix, plan = on_host("")
        cells_on_host = int(counts.shape[0])
    elif device.type == "cuda":
        index = resolved.index
        module = selected_aot("gaussian_te_cuda", ("multivariate_histogram",))
        if module is None:
            raise RuntimeError("multivariate histogram TE requires the compiled CUDA extension. "
                               "Install a rebuilt TENEX wheel.")
        pool = host_pool_api()

        def compute(local, gpu, first, end):
            return module.multivariate_histogram(
                local, sources, int(tau), int(burn_in), 0.0 if half_life is None else float(half_life),
                int(n_components), pca_rows, level_rows, change_rows, summary_rows, int(num_bins), change,
                summaries, output_dtype == "float64", gpu, 0 if batch_cells is None else int(batch_cells),
                0 if batch_targets is None else int(batch_targets), pool, first, end,
            )

        if resolved.is_multi:
            ranges, parts = parallel_targets(counts, resolved.indices, compute)
            for (gpu, _, _), (_, local_plan) in zip(ranges, parts):
                if local_plan[0] < 0:
                    raise ValueError(f"insufficient device memory for multivariate histogram TE on cuda:{gpu}")
            plan = parts[0][1]
            matrix = gather_columns(parts, ranges, 0)
            del parts
        else:
            matrix, plan = compute(counts, index, 0, genes)
        if plan[0] < 0:
            # The device cannot hold the parts that do not split (one cell, the Gram matrix of the design, the local
            # memory of the kernels, ...): the call runs on the host through the CPU path, which gives the same bits,
            # within the host plan of that path (a ValueError before any work when the host cannot hold its own
            # smallest plan either). The result buffer on the device comes first, so that the host work always has a
            # place for its result: a ValueError before any work when the device cannot take it either.
            # plan: -1, the need, the free memory when the call started, the state of the need (bit 0: a new cuBLAS
            # handle of a size not known yet comes on top of it; bit 1: the parts fitted but the new handle did not;
            # bit 2: the need holds the bound of the rest of the setup, at most) and the new handle within the need (0
            # when not named)
            # (and the first cuBLAS use under EAGER within the need, a term of its own; 0 when none)
            state, handle_bytes = (plan[3], plan[4]) if len(plan) > 4 else (0, 0)
            image_bytes = plan[5] if len(plan) > 5 else 0
            image = (f", and the first cuBLAS use under EAGER ({image_bytes} bytes: the code of cuBLAS that the first "
                     f"handle of the process loads under CUDA_MODULE_LOADING=EAGER, counted again when a call outside "
                     f"the package loaded it)" if image_bytes else "")
            if state & 1 and state & 2:
                context = (f" needs more than the {plan[2]} bytes of device memory that were free on cuda:{index} when "
                           f"the call started: its parts that do not split and its setup without the handle "
                           f"({plan[1] - image_bytes} bytes) fit, but a new cuBLAS handle did not, whose memory cuBLAS "
                           f"sets (its default workspace, CUBLAS_WORKSPACE_CONFIG){image}, so the call runs on the "
                           f"host")
            else:
                handle = f" (with a new cuBLAS handle of {handle_bytes} bytes)" if handle_bytes else ""
                unknown = (", and a new cuBLAS handle, whose memory cuBLAS sets (its default workspace, "
                           "CUBLAS_WORKSPACE_CONFIG)," if state & 1 else "")
                failed = ": the parts fit, but the new cuBLAS handle did not" if state & 2 else ""
                qualifier = 'at least ' if state & 1 else 'at most ' if state & 4 else ''
                context = (f" needs {qualifier}{plan[1]} bytes of device memory for the parts "
                           f"that do not split{handle}{image}{unknown} but {plan[2]} bytes were free on "
                           f"cuda:{index} when the call started{failed}, so the call runs on the host")
            result_dtype = torch.float64 if output_dtype == "float64" else torch.float32
            result_bytes = len(sources) * genes * (8 if output_dtype == "float64" else 4)
            result = None
            for _ in range(2):
                try:
                    result = torch.empty((len(sources), genes), dtype=result_dtype, device=device)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()           # the cached blocks of this process first, then once more
            if result is None:
                free = torch.cuda.mem_get_info(index)[0]
                raise ValueError(f"multivariate histogram TE{context}, but the device cannot take the result of "
                                 f"{result_bytes} bytes ({free} bytes free on cuda:{index})")
            host_matrix, plan = on_host(context)
            result.copy_(host_matrix)
            matrix = result
            cells_on_host = int(counts.shape[0])
    else:
        raise ValueError("multivariate_histogram_te runs on a CUDA device or on the CPU")
    scores = None
    if clr:
        scores = (_clr_source_rows(None, matrix, source_indices, genes) if resolved.is_multi
                  else _clr_rows(matrix, source_indices, genes))
    memory_plan = dict(zip(("cells_per_launch", "columns_per_selection", "targets_per_block", "smallest_bytes",
                            "available_bytes", "resident_series", "launches_in_flight", "restarts",
                            "product_columns", "product_targets", "sources_per_block", "passes",
                            "cached_series", "cached_design", "pca_on_host", "local_bytes"), plan))
    if resolved.is_multi:
        memory_plan["target_ranges"] = tuple(ranges)
    memory_plan.setdefault("local_bytes", 0)
    memory_plan["cells_on_host"] = cells_on_host
    name = "TNX-mHTE" if summaries else "TNX-HTE"
    return MultivariateTEResult(estimator=name.replace("TNX-", "MTL-") if metal else name, matrix=matrix, clr_matrix=scores,
                                source_indices=source_indices, variable_names=names, memory_plan=memory_plan)
