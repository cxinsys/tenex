"""
POINT: conditional transfer-entropy network inference by forward selection,
backward elimination and a joint test (Julian Lee, 2025).

Reference
---------
Julian Lee, "Identifying key drivers in a stochastic dynamical system
through estimation of transfer entropy between univariate and multivariate
time series," Physical Review E 111, 024308 (2025).

Procedure (histogram density, exact plug-in entropies of the bins)
-------------------------------------------------------------------
For each target y, with yf = y(t + tau), yp = y(t) and optional conditions
c held at t + tau and t:

  forward   repeatedly add the source x with the largest conditional mutual
            information I(x; yf | yp, c, S) while a surrogate test of it is
            significant ('paper': the winner against permutations of the
            winner; 'max_statistic': the winner against the maximum over all
            remaining candidates under one permutation per surrogate);
  backward  repeatedly drop the member of S with the smallest
            I(x; yf | yp, c, S \\ x) while its surrogate test is not
            significant;
  final     joint test of I(S; yf | yp, c) against independent permutations
            of every member of S; the edges x -> y are kept when it is
            significant (or by Benjamini-Hochberg over the targets, fdr).

Every entropy sum is an integer sum of table[c] = c times the sum of
rint(log2(p) 2^s) over the prime factors p of c, with a correctly rounded
log2, so the conditional mutual information has the same bits on any GPU,
kernel path, number of GPUs and number of workers. Two sums of c log2(c) that
are equal mathematically have the same exponent of every prime, so they are
equal integers and tie exactly (argmax takes the first candidate, surrogate
ties count as exceedances).
The permutations are drawn on the device from a stream keyed
by (seed, target, stage, step), so the targets are independent of each other
and of the device that runs them. random_stream='bijection' (the default) needs no sort:
rows of at most 1,024 values by Fisher-Yates with counter-based draws, longer
rows by a keyed generalized Feistel network with cycle walking, so a
permutation costs O(n) and one of its values O(1), with the same bits on every
GPU model, number of GPUs and chunk size; random_stream='device' sorts random
keys (the stream of torch.randint with a fixed launch grid, as PointFast), and
a 'max_statistic' step that runs in several chunks also keys each chunk by its
first surrogate, so that stream depends on the chunks; random_stream='shared'
is the reference stream of the paper code (one NumPy stream over the targets
in order).

Usage
-----
``TransferEntropyEngine.infer_network('point', ...)`` bins the data (before
coarsening) and runs POINT on the bins. ``NetWeaver(result).infer('point')``
runs it on the bins of a histogram TE result computed without coarsening
(``engine.compute(coarsening=False)``), with the same bits. Both return a
NetworkResult whose ``point`` is a POINTDetails.
"""

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from tenex.inference import InferenceMethod
from tenex._dtype import host_array
from tenex._dtype import host_indices
from tenex._dtype import output_precision
from tenex._memory_plan import retries_out_of_memory
from tenex._device import apple_silicon
from tenex._device_calls import hold_for_call
from tenex._device_calls import holding_gpus

class POINTStep(NamedTuple):
    """One test of POINT (a record of POINTDetails.steps): the target, the stage ('forward', 'backward' or
    'final'), the source tested (the list of the selected sources for 'final'), the conditional mutual information
    of the test in bits and its p-value, (exceedances + 1) / (n_surrogates + 1)."""
    target: int
    stage: str
    source: object
    cmi_bits: float
    p_value: float


@dataclass(frozen=True)
class POINTDetails:
    """The outputs of POINT (Julian Lee, 2025) beside the selected edges: NetworkResult.point of
    infer_network('point') and NetWeaver.infer('point').

    network        : dict target index -> list of the selected source indices, in selection order (empty for a
                     target whose final joint test, or the Benjamini-Hochberg step of fdr, keeps no edge).
    p_values       : dict target index -> p-value of the final joint test (empty with final_test=False).
    steps          : list of POINTStep (target, stage, source, cmi_bits, p_value): every test of the forward
                     selection, the backward elimination and the final joint test, in the order of the targets.
    alpha          : the level of each selection and elimination test.
    test           : 'paper' or 'max_statistic'.
    shuffle_method : 'sample' or 'segment'.
    random_stream  : 'bijection', 'device' or 'shared'.
    """
    network: dict
    p_values: dict
    steps: list
    alpha: float
    test: str
    shuffle_method: str
    random_stream: str

    def to_numpy(self, *, output_dtype=None, index_dtype=None):
        """NumPy arrays of the outputs: network (target -> source indices), targets and p_values (the final
        joint test of each target, in target order) and steps (one array for each field of POINTStep; source is
        an object array, as a final step holds a list of sources). Indices in index_dtype and the bits and
        p-values (float64) in output_dtype; None keeps them (tenex._dtype.resolve_dtype names the accepted
        forms)."""
        precision = output_precision(output_dtype)
        targets = np.asarray(sorted(self.p_values), dtype=np.int64)
        p_values = np.asarray([self.p_values[int(target)] for target in targets], dtype=np.float64)
        sources = np.empty(len(self.steps), dtype=object)
        sources[:] = [step.source for step in self.steps]
        steps = dict(target=host_indices(np.asarray([step.target for step in self.steps], dtype=np.int64),
                                         index_dtype),
                     stage=np.asarray([step.stage for step in self.steps], dtype=str),
                     source=sources,
                     cmi_bits=host_array(np.asarray([step.cmi_bits for step in self.steps], dtype=np.float64),
                                         precision),
                     p_value=host_array(np.asarray([step.p_value for step in self.steps], dtype=np.float64),
                                        precision))
        return dict(network={int(target): host_indices(np.asarray(chosen, dtype=np.int64), index_dtype)
                             for target, chosen in self.network.items()},
                    targets=host_indices(targets, index_dtype),
                    p_values=host_array(p_values, precision),
                    steps=steps)


def as_rows(bins):
    """POINT rows of bins (n, W, K) or (n, W), a tensor or a host array: (n, K W) uint8, component-major (the K
    components of a variable one after the other), the layout that run_point takes. One-byte bins stay in place
    where they can; a value outside [0, 256) raises ValueError."""
    if not isinstance(bins, torch.Tensor):
        bins = torch.from_numpy(np.ascontiguousarray(bins))
    if bins.dim() == 2:
        bins = bins.unsqueeze(2)
    bins = bins.permute(0, 2, 1).reshape(bins.shape[0], -1)
    low, high = (int(v) for v in torch.aminmax(bins)) if bins.numel() else (0, 0)
    if low < 0 or high > 255:
        raise ValueError("POINT takes bins in [0, 256)")
    if bins.dtype == torch.uint8:
        return bins
    if bins.dtype == torch.int8 and bins.is_contiguous():
        return bins.view(torch.uint8)          # one-byte bins in place
    return bins.to(torch.uint8)


def point_grn(details, variable_names):
    """The GRN of the network of POINT: the edges source -> target in target order (the sources of a target in
    selection order), each weighted by the conditional mutual information (bits, float32) of the source at its
    forward step."""
    from tenex.inference import make_grn
    selected = {(step.target, step.source): step.cmi_bits for step in details.steps if step.stage == 'forward'}
    pairs = [(x, y) for y, chosen in sorted(details.network.items()) for x in chosen]
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray([selected.get((y, x), 0.0) for x, y in pairs], dtype=np.float32)
    return make_grn(np.asarray(variable_names), pairs, weights)


_REQUIRED = ('Engine', 'run_many', 'table', 'key_seed')
_module = None

TESTS = ('paper', 'max_statistic')
SHUFFLE_METHODS = ('sample', 'segment')
RANDOM_STREAMS = ('device', 'shared', 'bijection')


def engine_sizes(module, n_samples: int, n_values: int, device: int) -> tuple:
    """The device tensors of the work of an engine of n_samples samples and n_values values on CUDA device ``device``
    besides its rows, which module.engine_bytes sums (8 (L + 1) + worker_bytes of point_cuda.cu, L = n_samples): the
    int64 table, the six int32 id vectors of the folds and of the base and selected fields, a hash fold (its uint64
    table and int32 flags and counts of at most 4 L slots, its int32 slot of each sample and its ids) and, where the
    tile path is open (the sum holds its 20 L bytes), the five int32 arrays of each sample of the tile structure."""
    n_samples = int(n_samples)
    tiles = int(module.engine_bytes(n_samples, int(n_values), int(device))) - 8 * (n_samples + 1) > 96 * n_samples
    return ((8 * (n_samples + 1),) + (4 * n_samples,) * 6
            + (32 * n_samples, 4 * n_samples, 16 * n_samples, 16 * n_samples, 4 * n_samples)
            + ((4 * n_samples,) * 5 if tiles else ()))


def native_module():
    """The POINT CUDA extension (AOT; the hook kernel_jit="1" builds it from tenex/csrc/point_cuda.cu with the nvcc
    flags of the packaged build in setup.py, -O3 --use_fast_math)."""
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _module
    if _module is None:
        from tenex.kernels._loader import selected_aot
        module = selected_aot('point_cuda', _REQUIRED)
        if module is None:
            from torch.utils.cpp_extension import load
            src = Path(__file__).resolve().parent.parent / 'csrc' / 'point_cuda.cu'
            module = load('tenex_point_cuda', sources=[str(src)], extra_cuda_cflags=['-O3', '--use_fast_math'],
                          extra_include_paths=[str(src.parent)], extra_ldflags=['-lcusolver'], verbose=False)
            from tenex.kernels._loader import prepare_code
            module = prepare_code(module)
        _module = module
    return _module


def bh_filter(network, p_values, fdr):
    """Benjamini-Hochberg over the final joint-test p-values of the targets, the procedure of the POINT paper:
    the m targets sorted by (p-value, target) and those of the ranks 1..k kept, k the largest rank with
    p_(k) <= fdr k / m (float64, the product fdr k first, then the division by m, and a p-value equal to the
    bound counts). The 'fdr' method compares p_k / fl(k / m) < fdr and the surrogate tests (p_k m) / k < fdr."""
    ys = sorted(p_values, key=lambda y: (p_values[y], y))
    m = len(ys)
    k = 0
    for i, y in enumerate(ys, 1):
        if p_values[y] <= fdr * i / m:
            k = i
    keep = set(ys[:k])
    return {y: (chosen if y in keep else []) for y, chosen in network.items()}


def _variable_indices(values, n, name):
    """The entries of sources or targets as row indices of the bins; an entry that is not an integer in [0, n) or
    that repeats an earlier one is an error."""
    indices = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} takes variable indices, not booleans; got {value!r}")
        try:
            index = operator.index(value)
        except TypeError:
            raise ValueError(f"{name} takes integer variable indices; got {value!r}") from None
        if not 0 <= index < n:
            raise ValueError(f"{name} holds the index {index}; the bins have {n} variables (indices 0 to {n - 1})")
        indices.append(index)
    if len(set(indices)) != len(indices):
        repeated = sorted({index for index in indices if indices.count(index) > 1})
        raise ValueError(f"{name} holds a variable more than once (index {repeated[0]}): each variable is given "
                         f"once")
    return indices


def _whole_numbers(values, name):
    """Refuses values that are not whole numbers: the cast to integer bins would cut the fraction off."""
    if isinstance(values, torch.Tensor):
        integer = not (values.dtype.is_floating_point or values.dtype.is_complex)
        whole = integer or (not values.dtype.is_complex and bool(torch.isfinite(values).all())
                            and bool((values == values.round()).all()))
    else:
        integer = values.dtype.kind in 'bui'
        whole = integer or (values.dtype.kind == 'f' and bool(np.isfinite(values).all())
                            and bool((values == np.rint(values)).all()))
    if not whole:
        raise ValueError(f"{name} must be integer bins in [0, 256); got {values.dtype} values that are not whole "
                         f"numbers")


def _integer(value, name, rule):
    """An integer option as an int (a Python or NumPy integer). A bool, a float (also 2.0), a string and None raise
    a TypeError that names the option, as the options of the surrogate test do."""
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be {rule}; got {value!r}") from None


def _flag(value, name):
    """A switch of POINT as a bool: True or False (also a NumPy bool). Any other value raises a TypeError that
    names the option."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be True or False; got {value!r}")
    return bool(value)


def _host_thread_limit():
    """The number of threads that this host lets a process start at most: the smaller of the limit of the system
    (/proc/sys/kernel/threads-max) and the soft limit of processes and threads of the user (RLIMIT_NPROC), where
    they are known, and at most 2^31 - 1 (the int of the kernels)."""
    limit = 2**31 - 1
    try:
        with open('/proc/sys/kernel/threads-max') as handle:
            limit = min(limit, int(handle.read().split()[0]))
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_NPROC)
        if soft != resource.RLIM_INFINITY and soft > 0:
            limit = min(limit, int(soft))
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    return limit


def _level(value, name, rule):
    """A level as a float in (0, 1]. A bool, a string and None raise a TypeError, a number outside (0, 1] (NaN
    included) raises a ValueError, and both name the option."""
    level = None
    if not isinstance(value, (bool, np.bool_, str, bytes)):
        try:
            level = float(value)
        except (TypeError, ValueError):
            pass
    if level is None:
        raise TypeError(f"{name} must be {rule}; got {value!r}")
    if not 0.0 < level <= 1.0:
        raise ValueError(f"{name} must be {rule}; got {value!r}")
    return level


def check_point_alpha(alpha) -> float:
    """The level alpha of POINT (both densities) as a float in the open interval (0, 1): a bool, a string or None
    raises a TypeError, a number outside (0, 1) (also 1 and NaN) a ValueError."""
    level = _level(alpha, 'alpha', 'a number in (0, 1)')
    if level >= 1.0:
        raise ValueError(f"alpha must be a number in (0, 1); got {alpha!r}")
    return level


def check_point_options(*, tau=1, alpha=0.05, n_surrogates=100, seed=42, test='paper', shuffle_method='sample',
                        random_stream='bijection', fdr=None, final_test=True, max_steps=None, workers=None,
                        pruning=True):
    """The options of POINT that do not depend on the data, checked on the host. Returns the values POINT runs
    with: dict(tau, alpha, n_surrogates, seed, fdr, max_steps, workers, pruning, final_test), where fdr is None
    without the Benjamini-Hochberg step and its level otherwise, max_steps is -1 without a limit and workers is 0
    for the automatic number.

    A value of the wrong kind raises a TypeError and a value outside its range raises a ValueError, and both name
    the option. tau, n_surrogates, seed, max_steps and workers are integers (a Python or NumPy integer): a bool, a
    float (also 2.0) or a string is refused. tau is at least 1, n_surrogates lies in [1, 2^31 - 2] and seed in
    [0, 2^64). max_steps is None or an integer (a negative value sets no limit). workers is None or an integer of
    worker threads for each GPU: a value below 1 leaves the number to POINT, and a value above the threads that
    the host lets a process start (_host_thread_limit) is refused. alpha is a number in (0, 1) (check_point_alpha,
    the rule of both densities). fdr is None (no
    Benjamini-Hochberg step) or a level in (0, 1] over the final joint-test p-values of the targets. pruning and
    final_test are True or False.
    """
    if test not in TESTS:
        raise ValueError(f"test must be one of {TESTS}; got {test!r}")
    if shuffle_method not in SHUFFLE_METHODS:
        raise ValueError(f"shuffle_method must be one of {SHUFFLE_METHODS}; got {shuffle_method!r}")
    if random_stream not in RANDOM_STREAMS:
        raise ValueError(f"random_stream must be one of {RANDOM_STREAMS}; got {random_stream!r}")
    if test == 'max_statistic' and random_stream == 'shared':
        raise ValueError("test='max_statistic' runs on a device stream (random_stream='bijection' or 'device')")
    lag = _integer(tau, 'tau', 'an integer >= 1')
    if lag < 1:
        raise ValueError(f"tau must be an integer >= 1; got {tau!r}")
    level = check_point_alpha(alpha)
    count = _integer(n_surrogates, 'n_surrogates', 'an integer >= 1')
    if not 1 <= count <= 2**31 - 2:
        raise ValueError(f"n_surrogates must be an integer in [1, 2^31 - 2]; got {n_surrogates!r}")
    key = _integer(seed, 'seed', 'an integer in [0, 2^64)')
    if not 0 <= key < 2**64:
        raise ValueError(f"seed must be an integer in [0, 2^64); got {seed!r}")
    steps = -1 if max_steps is None else _integer(max_steps, 'max_steps', 'None or an integer')
    threads = 0 if workers is None else _integer(workers, 'workers', 'None or an integer')
    if threads > 0:
        limit = _host_thread_limit()
        if threads > limit:
            raise ValueError(f"workers={workers!r} exceeds the {limit} threads that this host lets a process start; "
                             f"give fewer workers (None: the number of POINT)")
    pruning = _flag(pruning, 'pruning')
    final_test = _flag(final_test, 'final_test')
    fdr_level = None if fdr is None else _level(fdr, 'fdr', 'None or a level in (0, 1]')
    if fdr_level is not None and not final_test:
        raise ValueError("fdr applies to the final joint test; give final_test=True or fdr=None")
    # outside the int of the kernels a limit is no limit
    return dict(tau=lag, alpha=level, n_surrogates=count, seed=key, fdr=fdr_level,
                max_steps=-1 if steps < 0 else min(steps, 2**31 - 1), workers=max(threads, 0), pruning=pruning,
                final_test=final_test)


def check_point_conditions(conditions, n_time):
    """The conditions of POINT as a host array of shape (m, n_time), or None. One series of n_time values counts
    as one condition, and a tensor (also in the memory of a CUDA device) is copied to the host. Anything else
    raises a ValueError that names the argument and gives the shape."""
    if conditions is None:
        return None
    if isinstance(conditions, (list, tuple)):
        conditions = [row.detach().cpu().numpy() if isinstance(row, torch.Tensor) else row for row in conditions]
    try:
        cond = (conditions.detach().cpu().numpy() if isinstance(conditions, torch.Tensor)
                else np.asarray(conditions))
    except (TypeError, ValueError) as error:
        raise ValueError(f"conditions must be an array of shape (m, {n_time}): {error}") from None
    if cond.dtype.kind not in 'buif':
        raise ValueError(f"conditions must hold numbers; got the dtype {cond.dtype}")
    shape = cond.shape
    if cond.ndim == 1:
        cond = cond[None, :]
    if cond.ndim != 2 or cond.shape[0] < 1 or cond.shape[1] != n_time:
        raise ValueError(f"conditions must have the shape (m, {n_time}), one row of {n_time} values for each "
                         f"condition; got the shape {shape}")
    return cond


@holding_gpus
@retries_out_of_memory
def run_point(bins, *, tau=1, segments=None, sources=None, targets=None, devices=(0,), alpha=0.05,
              n_surrogates=100, seed=42, test='paper', shuffle_method='sample', random_stream='bijection',
              fdr=None, pruning=True, final_test=True, max_steps=None, conditions=None, workers=None, _scan_plan=None, _group=()):
    """POINT on integer bins (n_vars, T) in [0, 256).

    sources, targets: variable indices (default: all). segments: start indices of the segments of the series
    (a lag pair never crosses a segment). conditions: (m, T) integer bins in [0, 256), held at t + tau and t in
    every entropy. Returns a POINTDetails: network {target: [sources in selection order]}, p_values {target: final
    joint-test p} and steps [POINTStep(target, stage, source(s), cmi_bits, p_value)].

    The p of a step is (exceedances + 1) / (n_surrogates + 1) over every surrogate. With test='max_statistic' the
    surrogates of a forward step run in chunks when candidates times n_surrogates exceeds 32,768.

    The arguments are checked before anything runs on a device, and a ValueError names the argument: sources and
    targets are integers in [0, n_vars) without a repeated entry, the segment starts increase inside the series
    and at least one segment is longer than tau, bins and conditions hold whole numbers in [0, 256), and devices
    names at least one device. The options follow check_point_options (a TypeError for a value of the wrong kind,
    a ValueError for a value outside its range) and the conditions check_point_conditions.

    bins may be a host array or a tensor. A one-byte tensor in the memory of one of the devices is used there in
    place. Bins reach the other devices through the host as uint8, and the samples of segments are gathered on the
    host. A device that cannot hold them beside the work of its engine reads them in pinned host memory (the same
    network).

    workers is the number of worker threads for each GPU (None: the number of POINT). The network does not depend
    on it. When the host cannot create one of the threads, the started workers stop and are joined, and a
    RuntimeError names the thread.
    """
    checked = check_point_options(tau=tau, alpha=alpha, n_surrogates=n_surrogates, seed=seed, test=test,
                                  shuffle_method=shuffle_method, random_stream=random_stream, fdr=fdr,
                                  final_test=final_test, max_steps=max_steps, workers=workers, pruning=pruning)
    tau, alpha, fdr = checked['tau'], checked['alpha'], checked['fdr']
    pruning, final_test = checked['pruning'], checked['final_test']
    bins = bins.detach() if isinstance(bins, torch.Tensor) else np.ascontiguousarray(bins)
    if bins.ndim != 2 or bins.shape[0] < 1:
        raise ValueError(f"POINT takes bins of shape (n_vars, T) with at least one variable; got the shape "
                         f"{tuple(bins.shape)}")
    n, T = bins.shape
    starts = np.asarray([0] if segments is None else segments)
    if starts.ndim != 1 or starts.size < 1 or starts.dtype.kind not in 'ui':
        raise ValueError(f"segments must be a list of integer start indices; got {segments!r}")
    starts = starts.astype(np.int64)
    if starts[0] < 0 or starts[-1] >= max(T, 1) or (np.diff(starts) <= 0).any():
        raise ValueError(f"segments must be increasing start indices in [0, {T}); got {segments!r}")
    ends = np.append(starts[1:], T)
    if not any(e - s > tau for s, e in zip(starts, ends)):
        raise ValueError(f"tau = {tau} leaves no lag pair: POINT needs a segment of more than {tau} samples, and "
                         f"the longest segment has {int((ends - starts).max())}")
    pool = list(range(n)) if sources is None else _variable_indices(sources, n, 'sources')
    tg = list(range(n)) if targets is None else _variable_indices(targets, n, 'targets')
    devices = [int(d) for d in devices]
    host = not devices and apple_silicon() and not getattr(bins, "is_cuda", False)
    if not devices and not host:
        raise ValueError("devices must name at least one CUDA device")
    cond = check_point_conditions(conditions, T)
    # the call holds its GPUs before any device work (the value checks of CUDA bins included)
    hold_for_call(devices + ([bins.device] if isinstance(bins, torch.Tensor) and bins.is_cuda else []))
    _whole_numbers(bins, 'bins')
    lo, hi = int(bins.min()), int(bins.max())
    if lo < 0 or hi > 255:
        raise ValueError("POINT takes bins in [0, 256)")
    past = np.concatenate([np.arange(s, e - tau) for s, e in zip(starts, ends) if e - s > tau])
    seg_lens = np.array([e - s - tau for s, e in zip(starts, ends) if e - s > tau])
    if shuffle_method == 'segment' and (len(seg_lens) < 2 or (seg_lens != seg_lens[0]).any()):
        raise ValueError("shuffle_method='segment' needs at least two segments of equal length")
    L, R = len(past), hi + 1
    if cond is not None:
        _whole_numbers(cond, 'conditions')
        cond = cond.astype(np.int64)
        if cond.min() < 0 or cond.max() > 255:
            raise ValueError("conditions must be (m, T) integer bins in [0, 256)")
        R = max(R, int(cond.max()) + 1)
    opts = dict(alpha=alpha, n_surrogates=checked['n_surrogates'], seed=checked['seed'],
                rng={'device': 0, 'shared': 1, 'bijection': 2}[random_stream],
                test=1 if test == 'max_statistic' else 0, max_steps=checked['max_steps'], pruning=bool(pruning),
                final_test=bool(final_test), surrogate=1 if shuffle_method == 'segment' else 0,
                seg_len=int(seg_lens[0]) if shuffle_method == 'segment' else 1,
                n_seg=len(seg_lens) if shuffle_method == 'segment' else L,
                workers=1 if random_stream == 'shared' else checked['workers'])
    if host:
        return _host_point(bins, cond, starts, pool, tg, checked, test, shuffle_method, random_stream,
                           scan_plan=_scan_plan, group=_group)
    module = native_module()
    if random_stream == 'shared':
        devices = devices[:1]
    engines = []
    host = None
    whole = len(starts) == 1 and starts[0] == 0

    def one_byte(b):
        """The bins as uint8 (values in [0, 256), checked): one-byte bins in place."""
        if b.dtype == torch.uint8:
            return b
        if b.dtype == torch.int8:
            return b.view(torch.uint8)
        return b.to(torch.uint8)

    def host_bins():
        """One host uint8 copy of the bins for the devices that do not hold them (no copy from device to device),
        converted on the host."""
        nonlocal host
        if host is None:
            if isinstance(bins, torch.Tensor):
                host = one_byte(bins.cpu() if bins.dtype not in (torch.uint8, torch.int8) else bins).cpu()
            else:
                host = torch.from_numpy(np.ascontiguousarray(bins).astype(np.uint8, copy=False))
            host = host.contiguous()
        return host

    def gathered(src, columns, dev):
        """src[:, columns] (host uint8 rows) on the device (dev None: in pinned host memory), gathered on the host in
        blocks of rows: as many rows as the host memory holds (all of them when it is unknown)."""
        from tenex._memory_plan import host_room
        from tenex._memory_plan import items
        if dev is None:
            out = torch.empty((n, len(columns)), dtype=torch.uint8, pin_memory=True)
        else:
            out = torch.empty((n, len(columns)), dtype=torch.uint8, device=dev)
        index = torch.from_numpy(np.ascontiguousarray(columns, dtype=np.int64))
        r = 0
        while r < n:
            m = items(n - r, max(1, len(columns)), host_room())
            out[r:r + m].copy_(src[r:r + m].index_select(1, index))
            r += m
        return out

    pinned = {}

    def pinned_rows():
        """The past and future samples in pinned host memory, which the kernels of every device read in place when
        the device cannot hold them (one host copy for every such device)."""
        if not pinned:
            if whole:
                src = host_bins().pin_memory()
                pinned['P'], pinned['F'] = src[:, :L], src[:, tau:tau + L]
            else:
                pinned['P'], pinned['F'] = gathered(host_bins(), past, None), gathered(host_bins(), past + tau, None)
        return pinned['P'], pinned['F']

    from tenex._memory_plan import device_reserved_bytes
    from tenex._memory_plan import device_room
    # the uint8 future and past samples of every conditioning row (two tensors of L bytes each), which the engine
    # holds beside its rows and its work
    cz_sizes = (L,) * (2 * len(cond)) if cond is not None else ()
    for d in devices:
        dev = torch.device('cuda', d)
        # (the code of the kernels of POINT on the device before its first engine there: refused typed when the device
        # cannot hold it, tenex._kernel_code)
        if hasattr(module, "_tenex_preload_code"):
            module._tenex_preload_code(int(d))
        if (isinstance(bins, torch.Tensor) and bins.is_cuda and bins.device == dev
                and bins.dtype in (torch.uint8, torch.int8) and bins.is_contiguous()):
            # one-byte bins in the memory of this device, read in place (the kernels read rows of unit stride); the
            # past and future samples of segments gathered there when they fit beside the work of the engine, else
            # read from pinned host memory
            dt = one_byte(bins)
            if whole:
                P, F = dt[:, :L], dt[:, tau:tau + L]
            elif device_reserved_bytes(dev, 8 * L, n * L, 8 * L, n * L, *cz_sizes, *engine_sizes(module, L, R, d)) \
                    <= device_room(dev):
                # (each gather with its int64 index on the device, counted as held)
                P = dt[:, torch.as_tensor(past, device=dev)].contiguous()
                F = dt[:, torch.as_tensor(past + tau, device=dev)].contiguous()
            else:
                P, F = pinned_rows()
        else:
            # bins in host memory or in the memory of another device reach this one through the host: every sample,
            # or the past and future samples of the segments only, gathered on the host (the bins are not copied);
            # when the device cannot hold them beside the work of its engine, its kernels read them from pinned
            # host memory (the same values)
            # (every sample, or the past and the future samples: a tensor each)
            rows = (n * T,) if whole else (n * L, n * L)
            if device_reserved_bytes(dev, *rows, *cz_sizes, *engine_sizes(module, L, R, d)) > device_room(dev):
                P, F = pinned_rows()
            elif whole:
                dt = host_bins().to(dev)
                P, F = dt[:, :L], dt[:, tau:tau + L]
            else:
                dt = None
                P = gathered(host_bins(), past, dev)
                F = gathered(host_bins(), past + tau, dev)
        cz = []
        if cond is not None:
            for row in cond:
                cz += [torch.as_tensor(row[past + tau].astype(np.uint8), device=dev),
                       torch.as_tensor(row[past].astype(np.uint8), device=dev)]
        engines.append(module.Engine(P, F, cz, R, opts if P.is_cuda else dict(opts, device=d)))
    unit = engines[0].unit
    res = module.run_many(engines, tg, pool)
    network, p_values, steps = {}, {}, []
    for y, net, net_all, p, lg, _ in res:
        network[y] = list(net_all) if fdr is not None else list(net)
        if final_test:
            p_values[y] = p
        for (yy, stage, src, num, pv) in lg:
            steps.append(POINTStep(yy, stage, src, float(num) * unit, pv))
    if fdr is not None:
        network = bh_filter(network, p_values, fdr)
    return POINTDetails(network=network, p_values=p_values, steps=steps, alpha=alpha, test=test,
                        shuffle_method=shuffle_method, random_stream=random_stream)


# The options of NetWeaver.infer('point') besides sources, devices and conditions (those of check_point_options that
# the result does not give: tau comes from the result).
_NETWEAVER_OPTIONS = ('alpha', 'n_surrogates', 'seed', 'test', 'shuffle_method', 'random_stream', 'fdr', 'pruning',
                      'final_test', 'max_steps')


def point_bins_on_device(bins, tau, segments, conditions):
    """``bins`` (the (n, T) uint8 rows of run_point) where run_point takes them: a tensor in the memory of a device
    stays there when the device holds the work of an engine (and the gathered past and future samples of segments, 2
    bytes for each variable and lag pair) beside it, else its host copy is returned, which run_point takes to the
    devices (or reads in pinned host memory). Host bins are returned as they are."""
    if not (isinstance(bins, torch.Tensor) and bins.is_cuda):
        return bins
    from tenex._memory_plan import device_reserved_bytes
    from tenex._memory_plan import device_room
    starts = [0] if segments is None else list(segments)
    ends = starts[1:] + [int(bins.shape[1])]
    pairs = sum(max(0, e - s - int(tau)) for s, e in zip(starts, ends))
    values = int(bins.max()) + 1 if conditions is None else max(int(bins.max()), int(conditions.max())) + 1
    # (the gathered past and future samples of segments and the work of the engine, in the segments of the PyTorch
    # allocator)
    rows = () if starts == [0] else (int(bins.shape[0]) * pairs, int(bins.shape[0]) * pairs)
    need = device_reserved_bytes(bins.device, *rows,
                                 *engine_sizes(native_module(), pairs, values, int(bins.device.index)))
    return bins.cpu() if need > device_room(bins.device) else bins


class POINTMethod(InferenceMethod):
    """NetWeaver.infer('point'): POINT (Julian Lee, 2025) on the bins of a histogram TE result. POINT takes the bins
    before coarsening, so the result must hold them (engine.compute(coarsening=False), or a run whose coarsening
    merged no bin); its network, p-values, steps and edge weights are then those of
    engine.infer_network('point') with the same options, bit for bit, on any number of GPUs."""

    @property
    def name(self) -> str:
        return 'point'

    def infer(self, te_matrix, variable_names, device, *, result=None, sources=None, devices=None, conditions=None,
              **options):
        """(GRN, POINTDetails) of POINT on the bins of ``result`` (a TransferEntropyResult), with its tau, its
        series and, unless ``sources`` (variable names) is given, its sources. ``te_matrix`` is not read: POINT
        selects the sources of each target by conditional mutual information on the bins.

        devices: GPU indices that run the targets (None: the CUDA ``device``). conditions: the bins of the
        conditions in the layout of the bins of the result, (m, T) or (m, T, K) integers in [0, 256) (one row for
        each condition; binned like the variables, for example by computing the TE of the condition rows with the
        same options). Options: alpha, n_surrogates, seed, test, shuffle_method, random_stream, fdr, pruning,
        final_test, max_steps (check_point_options); another keyword raises TypeError.

        ValueError, before any device work: an array input or a result without bins, a Gaussian result (the result
        holds no continuous values: engine.infer_network('point', density='gaussian')), and a result whose bins
        were merged by coarsening or bin_max_fix (engine.compute(coarsening=False) or engine.infer_network('point')).
        """
        unknown = sorted(set(options) - set(_NETWEAVER_OPTIONS))
        if unknown:
            raise TypeError(f"NetWeaver.infer('point') takes no option {unknown[0]!r}; its options are "
                            f"{', '.join(_NETWEAVER_OPTIONS)}, sources, devices and conditions")
        # the options as given (no conversion that would cut a fraction off), before the result is read
        check_point_options(**options)
        if result is None:
            raise ValueError("NetWeaver.infer('point') runs POINT on the bins of a histogram TE result; a TE matrix "
                             "holds no bins. Use NetWeaver(engine.compute(coarsening=False)).infer('point') or "
                             "engine.infer_network('point')")
        if getattr(result, 'density', 'histogram') == 'gaussian':
            raise ValueError("NetWeaver.infer('point') takes a histogram TE result: a Gaussian result holds neither "
                             "the continuous values nor bins. Use engine.infer_network('point', "
                             "density='gaussian')")
        held = result.bins_device
        if held is not None and not (held.dtype in (torch.uint8, torch.int8) and held.is_contiguous()
                                     and (held.dim() == 2 or held.shape[2] == 1)):
            # the rows of POINT are a uint8 copy of these bins: made on their device when it holds them, else from
            # the host copy of the result
            from tenex._memory_plan import device_room
            from tenex._memory_plan import fits
            if not fits(device_room(held.device), held.numel(), device=held.device):
                held = None
        if held is None:
            held = result.bins
        if held is None:
            raise ValueError("NetWeaver.infer('point') needs the bins of the result, and this result holds none. "
                             "Use NetWeaver(engine.compute(coarsening=False)).infer('point') or "
                             "engine.infer_network('point')")
        bin_max, bin_max_alg = getattr(result, 'bin_max', None), getattr(result, 'bin_max_alg', None)
        if getattr(result, 'bin_max_fix', None) is not None or (
                bin_max is not None and bin_max_alg is not None and int(bin_max) < int(bin_max_alg)):
            raise ValueError(f"POINT takes the bins before coarsening, and the bins of this result were merged "
                             f"(bin_max={bin_max} < bin_max_alg={bin_max_alg}, or bin_max_fix given). Use "
                             f"NetWeaver(engine.compute(coarsening=False)).infer('point') or "
                             f"engine.infer_network('point')")
        if isinstance(conditions, str) or (isinstance(conditions, (list, tuple)) and
                                           any(isinstance(c, str) for c in conditions)):
            raise ValueError("NetWeaver.infer('point') takes the bins of the conditions; a condition by name (for "
                             "example 'log_total_counts') is an option of engine.infer_network('point')")
        names = np.asarray(variable_names)
        chosen = sources if sources is not None else getattr(result, 'sources', None)
        if chosen is not None:
            # (checked by the rules of every method, then taken in the order given, as the engine takes its sources)
            from tenex.inference import check_sources
            check_sources(names, chosen)
            position = {str(name): i for i, name in enumerate(names.tolist())}
            chosen = [position[str(name)] for name in np.atleast_1d(np.asarray(chosen)).tolist()]
        if devices is None and device is not None and torch.device(device).type == "cpu" and apple_silicon():
            devices = []
        if devices is None:
            if device is None or torch.device(device).type != 'cuda':
                raise ValueError("POINT runs on CUDA devices; give a CUDA device or devices")
            device = torch.device(device)
            devices = [device.index if device.index is not None else torch.cuda.current_device()]
        devices = [int(d) for d in devices]
        width = int(held.shape[1])
        components = int(held.shape[2]) if held.ndim == 3 else 1
        tau = int(result.tau)
        from tenex.transferentropy import _point_segments
        n_samples = int(result.n_samples) if result.segments is not None else width
        segments = _point_segments(result.segments, n_samples, width, components)
        cond = None
        if conditions is not None:
            cond = conditions.detach() if isinstance(conditions, torch.Tensor) else np.asarray(conditions)
            if cond.ndim == 1:
                cond = cond[None, :]
            if not ((cond.ndim == 2 and components == 1 and cond.shape[1] == width)
                    or (cond.ndim == 3 and tuple(cond.shape[1:]) == (width, components))):
                raise ValueError(f"conditions must be the bins of the conditions in the layout of the bins of the "
                                 f"result, (m, {width}) or (m, {width}, {components}); got the shape "
                                 f"{tuple(cond.shape)}")
            _whole_numbers(cond, 'conditions')
            cond = as_rows(cond).cpu().numpy()
        bins = point_bins_on_device(as_rows(held), tau, segments, cond)
        details = run_point(bins, tau=tau, segments=segments, sources=chosen, devices=devices, conditions=cond,
                            **options)
        return point_grn(details, names), details

def _host_point(data, conditions, starts, sources, targets, options, test, shuffle, rng,
                *, gaussian=False, standardize=False, scan_plan=None, group=()):
    """Prepare the native host inputs and expose the same POINTDetails as the CUDA driver."""
    from tenex.kernels.cpu_kernel import _load_module

    module = _load_module()
    if not hasattr(module, "point_host"):
        raise RuntimeError("Native host POINT requires a rebuilt Apple Silicon wheel")
    values = torch.as_tensor(data)
    controls = (torch.empty((0, values.shape[1]), dtype=values.dtype) if conditions is None
                else torch.as_tensor(conditions))
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[1]) if scan_plan is not None else ""
    records, metal_rows, ml_rows, cpu_rows = module.point_host(
        values, controls, list(starts), list(sources), list(targets), options["tau"], gaussian, standardize,
        shuffle == "segment", RANDOM_STREAMS.index(rng), options["seed"], options["n_surrogates"],
        options["alpha"], test == "max_statistic", options["pruning"], options["final_test"], options["max_steps"],
        root, group)
    if metal_rows or ml_rows:
        scan_plan["first_scan"] = {"metal_targets": metal_rows, "coreml_targets": ml_rows}
        if cpu_rows:
            scan_plan["first_scan"]["cpu_targets"] = cpu_rows
    network, p_values, steps = {}, {}, []
    for y, selected, p, history in records:
        network[y] = selected if options["fdr"] is not None or not options["final_test"] or p < options["alpha"] else []
        if options["final_test"]:
            p_values[y] = p
        for stage, group, bits, pv in history:
            steps.append(POINTStep(y, ("forward", "backward", "final")[stage - 1],
                                   group if stage == 3 else group[0], bits, pv))
    if options["fdr"] is not None:
        network = bh_filter(network, p_values, options["fdr"])
    return POINTDetails(network, p_values, steps, options["alpha"], test, shuffle, rng)
