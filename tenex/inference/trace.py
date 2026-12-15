"""
TRACE — Threshold-Refined Aggregate Causal Entropy.

TRACE is a GPU-accelerated key-driver inference method. It constructs a
directed causal network from a pairwise TE matrix via marginal surrogate
thresholding, then aggregates OutTE / InTE on each variable's connected
neighborhood.

Relationship to POINT (Lee 2025)
--------------------------------
TRACE borrows the OutTE / InTE definitions from Julian Lee's POINT paper
(Phys. Rev. E 111, 024308, 2025) but does NOT implement POINT's procedure.
POINT prescribes conditional-MI forward selection + conditional backward
elimination + final joint TE significance test. TRACE instead uses a
marginal TE threshold for candidate generation, descending algorithmically
from TENET (Kim et al. 2021) rather than POINT.

Algorithm
---------
1. Compute pairwise TE matrix (via TENEX's fast TE kernels).
2. Threshold by ``mean + z_threshold·std`` over ``n_cutoff_draws`` random
   off-diagonal entries of the TE matrix to obtain a directed network.
3. For each variable X, compute
     OutTE(X) — transfer entropy from X to its connected targets;
     InTE(X)  — transfer entropy from X's connected sources into X.
   Each H(·) is computed on the GPU by the 4-way hash-fusion kernels in
   ``tenex/csrc/trace_sort_entropy.cu`` from exact integer counts of the
   joint states (a state set in which two distinct states share a key is
   counted from the states themselves), in float64; OutTE and InTE are rounded to float32 at the
   end. The GPU routes give the same bits as each other. The CPU path
   sums p·log2(p) in float64 with a correctly rounded log2, so GPU and
   CPU values agree within the float32 rounding of the result and are not
   promised to be the same bits.

Usage
-----
``TransferEntropyEngine.infer_network('trace', ...)`` or
``NetWeaver(engine.compute()).infer('trace', ...)`` (the same bits): a
NetworkResult whose ``grn`` holds the edges of the causal network and whose
``trace`` is a TRACEDetails (OutTE, InTE, the causal network, the cutoff).

When NOT to use TRACE
---------------------
TRACE is a *marginal* method. If confounders or mediators are strong,
TRACE retains spurious edges and OutTE / InTE are biased. The conditional
procedure, which tests every source given the sources already selected, is
``TransferEntropyEngine.infer_network(method='point')``.

References
----------
- Julian Lee, Phys. Rev. E 111, 024308 (2025) — OutTE / InTE definitions,
  and the procedure of ``method='point'``.
- Kim et al., Nucleic Acids Research (2021) — TENET, the marginal-TE
  thresholding lineage that TRACE descends from algorithmically.
"""

from dataclasses import dataclass

import numpy as np
import torch

import math
import operator
import os
import threading

from tenex import _hooks

from tenex.inference import GRN
from tenex.inference import InferenceMethod
from tenex.inference import make_grn
from tenex._log import vprint
from tenex._memory_plan import release_cache
from tenex._memory_plan import record_pieces
from tenex._memory_plan import device_room
from tenex._memory_plan import fits
from tenex._memory_plan import fitting_items
from tenex._pairwise_sum import pairwise_moments
from tenex._pairwise_sum import pairwise_sum
from tenex._warnings import warn
from tenex._dtype import host_array
from tenex._dtype import output_precision
from tenex._host_arithmetic import default_host_arithmetic
from tenex._device_calls import hold_for_call
from tenex._device_calls import holding_gpus
from tenex._device_calls import DeviceLeaseError

# CUDA kernel loading
_trace_remap_module = None
_trace_remap_lock = threading.Lock()


def _get_trace_remap_module():
    """Load the remap CUDA kernel (AOT or JIT).

    These kernels compute the multivariate entropies of TRACE via state
    remapping.
    """
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _trace_remap_module
    if _trace_remap_module is not None:
        return _trace_remap_module

    with _trace_remap_lock:
        if _trace_remap_module is not None:
            return _trace_remap_module

        from tenex.kernels._loader import prepare_code
        from tenex.kernels._loader import selected_aot
        _mod = selected_aot('trace_remap', ['trace_outte_remap_launch', 'trace_inte_remap_launch'])
        if _mod is not None:
            _trace_remap_module = _mod
            return _trace_remap_module

        csrc_dir = os.path.join(os.path.dirname(__file__), '..', 'csrc')
        src_path = os.path.join(csrc_dir, 'trace_remap.cu')
        with open(src_path, 'r') as f:
            cuda_src = f.read()

        from torch.utils.cpp_extension import load_inline
        _trace_remap_module = prepare_code(load_inline(
            name="trace_remap",
            cpp_sources='',
            cuda_sources=cuda_src,
            extra_cuda_cflags=['-O3'],
            extra_include_paths=[os.path.abspath(csrc_dir)],      # (kernel_code.h, device_calls_api.h)
            verbose=False,
        ))
        return _trace_remap_module


_trace_sort_module = None
_trace_sort_lock = threading.Lock()
# The launchers of the CUDA path of TRACE: the 4-way entropies, the exact count of states with a shared key, and
# the device-resident run.
_SORT_LAUNCHERS = ['sorted_entropy_launch', 'fused_outte_4way_launch', 'fused_inte_4way_launch', 'state_keys_launch',
                   'state_collisions_launch', 'state_check_launch', 'state_check_bytes', 'trace_run',
                   'last_trace_plan']


def _get_trace_sort_module():
    """Load the TRACE joint-state key and entropy CUDA kernels (AOT or JIT)."""
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _trace_sort_module
    if _trace_sort_module is not None:
        return _trace_sort_module

    with _trace_sort_lock:
        if _trace_sort_module is not None:
            return _trace_sort_module

        from tenex.kernels._loader import prepare_code
        from tenex.kernels._loader import selected_aot
        _mod = selected_aot('trace_sort_entropy', _SORT_LAUNCHERS)
        if _mod is not None:
            _trace_sort_module = _registered_refusal(_mod)
            return _trace_sort_module

        csrc_dir = os.path.join(os.path.dirname(__file__), '..', 'csrc')
        src_path = os.path.join(csrc_dir, 'trace_sort_entropy.cu')
        with open(src_path, 'r') as f:
            cuda_src = f.read()

        from torch.utils.cpp_extension import load_inline
        _trace_sort_module = load_inline(
            name="trace_sort_entropy",
            cpp_sources='',
            cuda_sources=cuda_src,
            extra_cuda_cflags=['-O3', '--allow-unsupported-compiler'],
            extra_include_paths=[os.path.abspath(csrc_dir)],      # (memory_refusal.h, device_calls_api.h)
            verbose=False,
        )
        _trace_sort_module = _registered_refusal(prepare_code(_trace_sort_module))
        return _trace_sort_module


def _registered_refusal(module):
    """``module`` (the TRACE sort extension) with its refusal type registered: the retry of a stage takes its
    MemoryRefusalError (a unit that does not fit the memory of its device) as a refusal
    (tenex._memory_plan.register_refusal_type), and its plans follow the share of the room of a retry
    (tenex._memory_plan.add_share_hook)."""
    from tenex import _memory_plan
    if hasattr(module, 'MemoryRefusalError'):
        _memory_plan.register_refusal_type(module.MemoryRefusalError)
    if hasattr(module, 'set_plan_share'):
        _memory_plan.add_share_hook(module.set_plan_share)
    return module


_trace_fused_module = None
_trace_fused_lock = threading.Lock()


def _get_trace_fused_module():
    """Load the TRACE fused hash-entropy CUDA kernel."""
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _trace_fused_module
    if _trace_fused_module is not None:
        return _trace_fused_module

    with _trace_fused_lock:
        if _trace_fused_module is not None:
            return _trace_fused_module

        from tenex.kernels._loader import prepare_code
        from tenex.kernels._loader import selected_aot
        _mod = selected_aot('trace_hash_entropy', ['fused_hash_entropy_launch'])
        if _mod is not None:
            _trace_fused_module = _mod
            return _trace_fused_module

        csrc_dir = os.path.join(os.path.dirname(__file__), '..', 'csrc')
        src_path = os.path.join(csrc_dir, 'trace_hash_entropy.cu')
        with open(src_path, 'r') as f:
            cuda_src = f.read()

        from torch.utils.cpp_extension import load_inline
        _trace_fused_module = prepare_code(load_inline(
            name="trace_hash_entropy",
            cpp_sources='',
            cuda_sources=cuda_src,
            extra_cuda_cflags=['-O3'],
            extra_include_paths=[os.path.abspath(csrc_dir)],      # (kernel_code.h, device_calls_api.h)
            verbose=False,
        ))
        return _trace_fused_module


@dataclass(frozen=True, eq=False)
class TRACEDetails:
    """The outputs of TRACE beside the selected edges: NetworkResult.trace of infer_network('trace') and
    NetWeaver.infer('trace'). OutTE and InTE follow the definitions of Julian Lee, 2025 (Phys. Rev. E 111, 024308)
    on the causal network of the marginal cutoff.

    out_te         : (n,) float32, OutTE of each variable (the TE from it to its targets in the causal network).
    in_te          : (n,) float32, InTE of each variable (the TE from its sources in the causal network into it).
    variable_names : (n,) the names of the variables.
    causal_network : dict target index -> int64 array of its source indices (every variable a key).
    cutoff         : the edge cutoff, mean + z_threshold x std of the drawn off-diagonal TE entries (NaN when no
                     entry was drawn: no edge).
    z_threshold    : the z cutoff of the call.
    n_cutoff_draws : the off-diagonal TE entries drawn for the mean and the std of the cutoff.
    """
    out_te: np.ndarray
    in_te: np.ndarray
    variable_names: np.ndarray
    causal_network: dict
    cutoff: float
    z_threshold: float
    n_cutoff_draws: int

    def to_numpy(self, *, output_dtype=None):
        """OutTE and InTE as host arrays, in output_dtype (None keeps float32; tenex._dtype.resolve_dtype names the
        accepted forms)."""
        precision = output_precision(output_dtype)
        return dict(out_te=host_array(self.out_te, precision), in_te=host_array(self.in_te, precision))

    def top_drivers(self, k: int = 10) -> list[tuple[str, float]]:
        """The k variables of the largest OutTE, as (name, OutTE), largest first."""
        idx = np.argsort(self.out_te)[::-1][:k]
        return [(self.variable_names[i], float(self.out_te[i])) for i in idx]

    def top_receivers(self, k: int = 10) -> list[tuple[str, float]]:
        """The k variables of the largest InTE, as (name, InTE), largest first."""
        idx = np.argsort(self.in_te)[::-1][:k]
        return [(self.variable_names[i], float(self.in_te[i])) for i in idx]


# OutTE / InTE on the CPU (4-way polynomial hash fusion)
_HASH_P_NP = np.int64(1000000007)


def _entropy_of_keys(h: np.ndarray, columns: list[np.ndarray]) -> float:
    """-(sum of p log2 p) over the distinct keys h of the joint states of ``columns`` (the columns in the order in
    which the keys fold them), the terms in ascending order of the keys as numpy.unique gives them and summed by
    pairwise_sum (the order of the native CPU path on every NumPy version).

    Where distinct states of these columns can share a key (their number and the number of their values, see
    _key_is_exact), two samples with the same key are compared column by column. When two states share a key, the
    terms are those of the distinct states, in ascending order of key and then of state (the columns compared in
    order as int64 values), the order of the native CPU path."""
    L = len(h)
    _, counts = np.unique(h, return_counts=True)
    if len(columns) > 1 and len(counts) < L:
        low = min(int(np.min(column)) for column in columns)
        high = max(int(np.max(column)) for column in columns)
        if not _key_is_exact(len(columns), high - low + 1):
            order = np.argsort(h, kind='stable')
            repeated = h[order[1:]] == h[order[:-1]]
            first, second = order[:-1][repeated], order[1:][repeated]
            if any(np.any(column[first] != column[second]) for column in columns):
                states = [np.asarray(column, dtype=np.int64) for column in columns]
                order = np.lexsort(tuple(reversed(states)) + (h,))
                change = np.ones(L, dtype=bool)
                change[1:] = h[order[1:]] != h[order[:-1]]
                for state in states:
                    change[1:] |= state[order[1:]] != state[order[:-1]]
                counts = np.diff(np.append(np.flatnonzero(change), L))
    p = counts / L
    return -float(pairwise_sum(p * np.log2(p)))


def compute_out_te_cpu(data: np.ndarray, var_idx: int, connected: list[int],
                       tau: int = 1) -> float:
    """OutTE(X) on CPU with 4-way polynomial hash fusion."""
    if len(connected) == 0:
        return 0.0
    T = data.shape[1]
    L = T - tau
    yf_cols = [data[j, tau:tau+L] for j in connected]
    yp_cols = [data[j, :L] for j in connected]
    xp_col = data[var_idx, :L]

    # 4-way: h_yf, h_yp computed once, derive all 4 entropies
    h_yf = np.zeros(L, dtype=np.int64)
    h_yp = np.zeros(L, dtype=np.int64)
    for yf, yp in zip(yf_cols, yp_cols):
        h_yf = h_yf * _HASH_P_NP + yf.astype(np.int64)
        h_yp = h_yp * _HASH_P_NP + yp.astype(np.int64)
    h_xp = xp_col.astype(np.int64)

    d = len(connected)
    P_d = np.int64(1)
    with np.errstate(over='ignore'):          # the key arithmetic wraps modulo 2^64
        for _ in range(d):
            P_d = np.int64(P_d * _HASH_P_NP)

    e0 = _entropy_of_keys(h_yf * P_d + h_yp, yf_cols + yp_cols)                          # H(Yf,Yp)
    e1 = _entropy_of_keys(h_yp, yp_cols)                                                  # H(Yp)
    e2 = _entropy_of_keys((h_yf * _HASH_P_NP + h_xp) * P_d + h_yp, yf_cols + [xp_col] + yp_cols)  # H(Yf,Xp,Yp)
    e3 = _entropy_of_keys(h_xp * P_d + h_yp, [xp_col] + yp_cols)                          # H(Xp,Yp)

    value = max(e0 - e1 - e2 + e3, 0.0)
    if 0.0 < value <= _EXACT_ZERO_CHECK and _cancels_exactly(yf_cols, [xp_col], yp_cols):
        return 0.0
    return value


def compute_in_te_cpu(data: np.ndarray, var_idx: int, connected: list[int],
                      tau: int = 1) -> float:
    """InTE(X) on CPU with 4-way polynomial hash fusion."""
    if len(connected) == 0:
        return 0.0
    T = data.shape[1]
    L = T - tau
    yp_cols = [data[j, :L] for j in connected]
    xf_col = data[var_idx, tau:tau+L]
    xp_col = data[var_idx, :L]

    h_yp = np.zeros(L, dtype=np.int64)
    for yp in yp_cols:
        h_yp = h_yp * _HASH_P_NP + yp.astype(np.int64)
    h_xf = xf_col.astype(np.int64)
    h_xp = xp_col.astype(np.int64)
    h_xfxp = h_xf * _HASH_P_NP + h_xp

    d = len(connected)
    P_d = np.int64(1)
    with np.errstate(over='ignore'):          # the key arithmetic wraps modulo 2^64
        for _ in range(d):
            P_d = np.int64(P_d * _HASH_P_NP)

    e0 = _entropy_of_keys(h_xfxp, [xf_col, xp_col])                          # H(Xf,Xp)
    e1 = _entropy_of_keys(h_xp, [xp_col])                                    # H(Xp)
    e2 = _entropy_of_keys(h_xfxp * P_d + h_yp, [xf_col, xp_col] + yp_cols)   # H(Xf,Xp,Yp)
    e3 = _entropy_of_keys(h_xp * P_d + h_yp, [xp_col] + yp_cols)             # H(Xp,Yp)

    value = max(e0 - e1 - e2 + e3, 0.0)
    if 0.0 < value <= _EXACT_ZERO_CHECK and _cancels_exactly([xf_col], yp_cols, [xp_col]):
        return 0.0
    return value


# OutTE and InTE of at most this many bits are checked for an exact 0 (_cancels_exactly): the four float64
# entropies of the CPU are off by less than 2^-40 bits and those of a GPU by less than 2^-25 bits, so a value whose
# exact value is 0 lies below it.
_EXACT_ZERO_CHECK = 2.0 ** -20


def _log_sum_vanishes(count_sets) -> bool:
    """Whether sum over (sign, counts) of sign * sum of c log2(c) is exactly 0: the product of c^(c sign) is 1, so
    for every prime p the sum of sign * c * (exponent of p in c) vanishes (exact integers)."""
    net = {}
    for sign, counts in count_sets:
        values, multiplicity = np.unique(counts[counts > 1], return_counts=True)
        for count, times in zip(values.tolist(), multiplicity.tolist()):
            net[count] = net.get(count, 0) + sign * times
    exponents = {}
    for count, times in net.items():
        if times == 0:
            continue
        weight, rest, prime = times * count, count, 2
        while prime * prime <= rest:
            while rest % prime == 0:
                exponents[prime] = exponents.get(prime, 0) + weight
                rest //= prime
            prime += 1
        if rest > 1:
            exponents[rest] = exponents.get(rest, 0) + weight
    return all(value == 0 for value in exponents.values())


def _dense_labels(key) -> tuple:
    """(labels 0..k-1 in the order of the keys, k) of an int64 key array."""
    distinct, labels = np.unique(key, return_inverse=True)
    return labels.reshape(-1).astype(np.int64, copy=False), len(distinct)


# The joint-state keys of _joint_labels stay below this bound (int64 without overflow).
_LABEL_KEY_BOUND = 1 << 62


def _joint_labels(label_sets, columns) -> list:
    """Each (labels, k) of ``label_sets`` (the dense labels of the joint states of earlier columns, or (None, 1) for
    no column) extended with the joint states of ``columns`` (equal-length integer arrays, read once, one at a
    time): the dense labels of the joint states of the earlier columns and these ((None, 1) without any column).
    A key label * span + (value - low) is distinct for distinct states, and the keys are made dense again before
    they could pass 2^62, so the memory is a few arrays of the series length whatever the number of columns."""
    keys = [None if labels is None else labels for labels, _ in label_sets]
    bounds = [int(distinct) for _, distinct in label_sets]
    for column in columns:
        values = np.asarray(column).astype(np.int64)
        low = int(values.min()) if values.size else 0
        span = (int(values.max()) - low + 1) if values.size else 1
        values -= low
        for i, key in enumerate(keys):
            if key is None:
                keys[i], bounds[i] = values.copy(), span
                continue
            if bounds[i] * span > _LABEL_KEY_BOUND:
                key, bounds[i] = _dense_labels(key)
            keys[i] = key * span + values
            bounds[i] *= span
    return [(None, 1) if key is None else _dense_labels(key) for key in keys]


def _cancels_exactly(future, other, past) -> bool:
    """Whether the conditional mutual information I(future; other | past) of the columns is exactly 0:
    H(future, past) - H(past) - H(future, other, past) + H(other, past) with the entropies of the exact counts of
    the joint states (OutTE: future Yf, other Xp and past Yp, InTE: future Xf, other Yp and past Xp). The log2(L)
    parts cancel, and the rest is exactly 0 when the sums of c log2(c) cancel (_log_sum_vanishes). The columns
    are sequences (or objects that give them on each iteration) read one at a time: the past once, the other
    columns and the future columns once each."""
    (past_labels, n_past), = _joint_labels([(None, 1)], past)
    (other_past, n_other_past), = _joint_labels([(past_labels, n_past)], other)
    (future_past, _), (future_other_past, _) = _joint_labels(
        [(past_labels, n_past), (other_past, n_other_past)], future)
    sets = (future_past, past_labels, future_other_past, other_past)
    length = next((len(labels) for labels in sets if labels is not None), None)
    if length is None:
        return True                             # no column: every entropy is 0
    counts = [np.array([length]) if labels is None else np.bincount(labels) for labels in sets]
    return _log_sum_vanishes([(1, counts[0]), (-1, counts[1]), (-1, counts[2]), (1, counts[3])])


class _BinRows:
    """The columns bins[i, start:start + length] of the rows ``indices``, read one at a time on each iteration (a
    host copy of one row of a tensor at a time)."""

    def __init__(self, bins, indices, start, length):
        self.bins, self.indices, self.start, self.length = bins, [int(i) for i in indices], int(start), int(length)

    def __iter__(self):
        for index in self.indices:
            row = self.bins[index, self.start:self.start + self.length]
            yield row.cpu().numpy() if isinstance(row, torch.Tensor) else np.asarray(row)


def _exact_zero_outputs(out_te, in_te, bins, sources, targets, tau) -> None:
    """OutTE and InTE (float32 arrays, changed in place) whose exact value is 0 set to 0.0, on every path: the
    values in (0, _EXACT_ZERO_CHECK] are checked with the exact counts of their joint states (_cancels_exactly),
    the others are not changed. ``bins`` are the (n, T) bins (a NumPy array or a tensor, of which one row of a
    checked variable or a partner is copied at a time), ``sources`` and ``targets`` the edges of the network. A
    check of a variable with d partners reads 2 d + 1 rows and keeps a few arrays of the series length L. Its work is
    O(d L log L): a pass over each row and at most 3 d + 5 sorts of the L dense labels (_joint_labels sorts a label
    set before a column would take its keys past 2^62, and once at the end)."""
    out_te_check = np.flatnonzero((out_te > 0) & (out_te <= _EXACT_ZERO_CHECK))
    in_te_check = np.flatnonzero((in_te > 0) & (in_te <= _EXACT_ZERO_CHECK))
    if len(out_te_check) == 0 and len(in_te_check) == 0:
        return
    sources, targets = np.asarray(sources, dtype=np.int64), np.asarray(targets, dtype=np.int64)
    L = int(bins.shape[1]) - int(tau)

    for variable in out_te_check.tolist():
        partners = targets[sources == variable]
        if _cancels_exactly(_BinRows(bins, partners, tau, L), _BinRows(bins, [variable], 0, L),
                            _BinRows(bins, partners, 0, L)):
            out_te[variable] = 0.0
    for variable in in_te_check.tolist():
        partners = sources[targets == variable]
        if _cancels_exactly(_BinRows(bins, [variable], tau, L), _BinRows(bins, partners, 0, L),
                            _BinRows(bins, [variable], 0, L)):
            in_te[variable] = 0.0


# Causal network construction (vectorized)
# The largest number of bin values (a range of consecutive integers) for which the joint-state key of m columns gives
# distinct states distinct keys (docs/inference.md, "Joint-state key"); one column is exact for any number of values.
_EXACT_KEY_VALUES = (None, None, 1000000007, 1977989, 39911, 4282, 1014, 275, 134, 63, 37, 31, 17, 16, 11, 8, 7, 7,
                     7, 6, 5)

# Bytes that one batch of joint states of the check of the keys may take (the native call state_check_launch, whose
# bytes state_check_bytes gives, and the column starts and segment bounds of the batch): None takes the memory that
# the process can take on the device, an integer sets the bytes (tests of the batches). The entropies do not depend
# on it.
_STATE_CHECK_BYTES = None


class _KeyCheckData:
    """The bins that the check of the keys reads. Bins on the device of the call in a type of the native check
    (uint8, int16, int32, int64; int8 bins without a negative value as uint8) are read in place (``flat``); other
    bins (bins in host memory, of another type or with negative int8 values) give the rows of each batch of the
    check, copied to the device in the narrowest of uint8, int16 and int32 that holds their values (``rows``), and
    single columns."""

    def __init__(self, bins, device, low, high):
        self.bins, self.device = bins, device
        self.T = int(bins.shape[1])
        flat = None
        if bins.is_cuda and bins.device == device and bins.is_contiguous():
            if bins.dtype == torch.int8 and low >= 0:
                flat = bins.view(torch.uint8)
            elif bins.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
                flat = bins
        self.flat = None if flat is None else flat.reshape(-1)
        self.type = torch.uint8 if 0 <= low and high <= 255 else torch.int16 if -32768 <= low and high <= 32767 \
            else torch.int32
        # device bytes of one copied row: the row in that type and, for bins on the device, the gathered row in its
        # own type
        self.row_bytes = self.T * (torch.empty(0, dtype=self.type).element_size() +
                                   (bins.element_size() if bins.is_cuda else 0))

    @classmethod
    def of(cls, data_flat):
        """A flat CUDA tensor read in place (the callers that hold the data on the device already)."""
        data = cls.__new__(cls)
        data.bins, data.device, data.flat, data.T, data.row_bytes = data_flat, data_flat.device, data_flat, 0, 0
        data.type = data_flat.dtype
        return data

    def rows(self, rows):
        """The rows ``rows`` (ascending int64 indices) on the device, flat, in the copy type."""
        index = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.int64))
        if self.bins.is_cuda:
            block = self.bins.index_select(0, index.to(self.bins.device))
        else:
            block = self.bins.index_select(0, index)
        return block.to(device=self.device, dtype=self.type).contiguous().reshape(-1)

    def column(self, start, length):
        """The int64 values of the data from flat position ``start`` for ``length`` values, on the device."""
        source = self.flat if self.flat is not None else self.bins.reshape(-1)
        return source[start:start + length].to(device=self.device, dtype=torch.int64)


def _native_host_bins(bins):
    """Host bins as a CPU tensor that the native call reads (uint8, int8, int16, int32 or int64 as they are, bool
    as the one-byte values 0 and 1); bins of another type (whole numbers in the int32 range, checked before) in the
    narrowest of int16 and int32 that holds their values."""
    bins = np.ascontiguousarray(bins)
    if bins.dtype == np.bool_:
        bins = bins.view(np.uint8)
    elif bins.dtype not in (np.uint8, np.int8, np.int16, np.int32, np.int64):
        low, high = (float(bins.min()), float(bins.max())) if bins.size else (0.0, 0.0)
        bins = bins.astype(np.int16 if -32768 <= low and high <= 32767 else np.int32)
    return torch.from_numpy(bins)


def _narrow_type(bins):
    """The narrowest of uint8, int16 and int32 that holds the values of host bins (the data type of the hash
    kernels; the keys are those of the int64 values)."""
    low, high = (int(bins.min()), int(bins.max())) if bins.size else (0, 0)
    if 0 <= low and high <= 255:
        return np.uint8
    return np.int16 if -32768 <= low and high <= 32767 else np.int32


def _segment_bytes(n_bytes) -> int:
    """The bytes that the PyTorch allocator reserves at most for one allocation of ``n_bytes`` (a new segment): 2 MiB
    up to 1 MiB, 20 MiB below 10 MiB, else the size rounded up to 2 MiB (as state_check_bytes counts them)."""
    n_bytes, mib = int(n_bytes), 1 << 20
    if n_bytes <= mib:
        return 2 * mib
    if n_bytes < 10 * mib:
        return 20 * mib
    return -(-n_bytes // (2 * mib)) * (2 * mib)


def _state_check_batch(mod, index, column_bounds, first, L, room, rows_of=None, row_bytes=0) -> int:
    """The joint states of the batch of the check of the keys that starts at state ``first``: as many as ``room``
    bytes hold (state_check_bytes of the native call, and the int64 column starts and segment bounds of the batch,
    from the cumulative column counts ``column_bounds``; with ``rows_of``, the copy of the rows that the states
    first .. first + count - 1 read, at most rows_of(first, count) rows of ``row_bytes`` each), all of them when they
    fit, at least one, and at most 2^31 - 1 keys (the int32 time points of the sort, a bound of correctness)."""
    def need(count):
        columns = int(column_bounds[first + count] - column_bounds[first])
        rows = 0 if rows_of is None else 2 * _segment_bytes(row_bytes * int(rows_of(first, count)))
        return int(mod.state_check_bytes(index, count, L)) + _segment_bytes(8 * columns) + \
            _segment_bytes(8 * (count + 1)) + rows
    low, high = 1, max(1, min(len(column_bounds) - 1 - first, (2 ** 31 - 1) // L))
    if need(high) <= room:
        return high
    while low < high:
        middle = (low + high + 1) // 2
        if need(middle) <= room:
            low = middle
        else:
            high = middle - 1
    return low


def _key_is_exact(m: int, n_values: int) -> bool:
    """Whether every pair of distinct states of m columns of n_values bin values has distinct keys."""
    return m <= 1 or (m < len(_EXACT_KEY_VALUES) and n_values <= _EXACT_KEY_VALUES[m])


def _state_columns(outgoing_kind, partner_starts, var_start, tau):
    """The column starts of the four joint states of one variable, in the order of the keys of the hash kernels.
    OutTE (partners: targets): (Yf, Yp), (Yp), (Yf, Xp, Yp), (Xp, Yp); InTE (partners: sources): (Xf, Xp), (Xp),
    (Xf, Xp, Yp), (Xp, Yp). A start is row * T (past) or row * T + tau (future)."""
    yp = np.asarray(partner_starts, dtype=np.int64)
    xp = np.asarray([var_start], dtype=np.int64)
    if outgoing_kind:
        yf = yp + tau
        return (np.concatenate((yf, yp)), yp, np.concatenate((yf, xp, yp)), np.concatenate((xp, yp)))
    xf = xp + tau
    return (np.concatenate((xf, xp)), xp, np.concatenate((xf, xp, yp)), np.concatenate((xp, yp)))


def _exact_segment_entropy(mod, data_flat, starts, L, low, n_values):
    """The entropy of the joint states of the columns ``starts`` from the states themselves: the states are ranked
    column by column (rank * n_values + value - low, then the rank of that among the samples), so states that
    differ get different ranks, and the entropy of the ranks comes from the integer sum of the hash kernels.
    ``data_flat`` is the flat data on the device or a _KeyCheckData (one column read at a time)."""
    data = data_flat if isinstance(data_flat, _KeyCheckData) else _KeyCheckData.of(data_flat)
    # (the plan of the step: the ranks, the column of the states and its shifted values, their key and its unique
    # inverse beside the unique of the keys; then the ranks beside their sort. Refused before any work when the device
    # cannot hold it: the step does not split)
    from tenex._memory_plan import require_room
    from tenex._memory_plan import stable_sort_sizes
    from tenex._memory_plan import unique_sizes
    column = 8 * int(L)
    require_room(f"TRACE: the exact entropy of a segment of {int(L):,} samples",
                 [(column,) * 5 + unique_sizes(L, 8), (column,) + stable_sort_sizes(L, 8)], data.device,
                 detail=" (the unique of the states and the sort of their ranks, which do not split)")
    rank = torch.zeros(L, dtype=torch.int64, device=data.device)
    for start in np.asarray(starts, dtype=np.int64).tolist():
        values = data.column(start, L) - int(low)
        rank = torch.unique(rank * int(n_values) + values, return_inverse=True)[1]
    return mod.sorted_entropy_launch(torch.sort(rank).values.contiguous(), 1, L)[0]


def _segments_to_check(mod, outgoing_kind, d_vals, n_values, L, entropies, device):
    """The (variable position, joint state) pairs of a descriptor list whose keys must be checked: the number of
    columns and of bin values allow two distinct states with the same key, and the entropy (when ``entropies``
    holds the four entropies of every variable) is not that of L distinct keys."""
    d_vals = np.asarray(d_vals, dtype=np.int64)
    if outgoing_kind:
        sizes = np.stack((2 * d_vals, d_vals, 2 * d_vals + 1, d_vals + 1), axis=1)
    else:
        sizes = np.stack((np.full_like(d_vals, 2), np.ones_like(d_vals), d_vals + 2, d_vals + 1), axis=1)
    limits = np.asarray([0, 0] + list(_EXACT_KEY_VALUES[2:]), dtype=np.int64)
    exact = (sizes <= 1) | (n_values <= np.where(sizes < len(limits), limits[np.minimum(sizes, len(limits) - 1)], 0))
    candidate = ~exact
    if entropies is not None and candidate.any():
        distinct = float(mod.sorted_entropy_launch(torch.arange(L, dtype=torch.int64, device=device), 1, L)[0])
        candidate &= entropies.reshape(-1, 4).cpu().numpy() != distinct
    return [(int(k), int(segment)) for k, segment in zip(*np.nonzero(candidate))]


def _exact_where_keys_collide(mod, data_flat, outgoing_kind, d_vals, d_offsets, partner_starts, var_starts, tau, L,
                              value_range, entropies=None):
    """The four entropies of the variables of a descriptor list whose joint states share a key: (positions in the
    list, exact entropies (k, 4) float64) or None.

    Every joint state whose number of columns and of bin values (value_range = (lowest value, number of values))
    allow two distinct states with the same key is checked: its keys are sorted, and two adjacent samples with the
    same key are compared column by column. A state set whose entropy (in ``entropies``) is that of L distinct keys
    has no repeated key and is not checked. The entropies of a variable with such a pair come from its states
    (_exact_segment_entropy); the others keep their values. ``data_flat`` is the flat data on the device, or a
    _KeyCheckData whose rows of each batch are copied to the device (the batch then holds them too)."""
    data = data_flat if isinstance(data_flat, _KeyCheckData) else _KeyCheckData.of(data_flat)
    low, n_values = value_range
    d_offsets = np.asarray(d_offsets, dtype=np.int64)
    partner_starts = np.asarray(partner_starts, dtype=np.int64)
    var_starts = np.asarray(var_starts, dtype=np.int64)
    checked = _segments_to_check(mod, outgoing_kind, d_vals, n_values, L, entropies, data.device)
    if not checked:
        return None
    d_vals = np.asarray(d_vals, dtype=np.int64)
    columns = {}
    flagged = set()
    # the column counts of the joint states (the order of _state_columns) and the batches that the memory holds
    widths = [(2 * d, d, 2 * d + 1, d + 1)[segment] if outgoing_kind else (2, 1, d + 2, d + 1)[segment]
              for d, segment in ((int(d_vals[k]), segment) for k, segment in checked)]
    column_bounds = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    rows_of = None
    if data.flat is None:
        # the rows that the states of a batch read: at most d + 1 for each variable (its partners and its own row),
        # counted at the first state of the variable in the batch
        variables = np.asarray([k for k, _ in checked], dtype=np.int64)
        new_variable = np.ones(len(checked), dtype=bool)
        new_variable[1:] = variables[1:] != variables[:-1]
        row_bounds = np.concatenate(([0], np.cumsum(np.where(new_variable, d_vals[variables] + 1, 0))))

        def rows_of(first, count):
            return int(row_bounds[first + count] - row_bounds[first]) + int(d_vals[variables[first]] + 1)
    index = data.device.index if data.device.index is not None else torch.cuda.current_device()
    first = 0
    batches = 0
    while first < len(checked):
        batches += 1
        # the room after the batch before (its segments released, so that every allocation of this batch can take
        # a new segment)
        release_cache(data.device)
        room = _STATE_CHECK_BYTES if _STATE_CHECK_BYTES is not None else device_room(data.device)
        batch = _state_check_batch(mod, index, column_bounds, first, L, room, rows_of, data.row_bytes)
        part = checked[first:first + batch]
        first += batch
        starts, offsets = [], [0]
        for k, segment in part:
            if k not in columns:
                off = int(d_offsets[k])
                columns[k] = _state_columns(outgoing_kind, partner_starts[off:off + int(d_vals[k])],
                                            int(var_starts[k]), tau)
            starts.append(columns[k][segment])
            offsets.append(offsets[-1] + len(columns[k][segment]))
        starts = np.concatenate(starts)
        if data.flat is not None:
            flat = data.flat
        else:
            # the rows of the batch on the device, the starts in them
            rows = np.unique(starts // data.T)
            flat = data.rows(rows)
            starts = np.searchsorted(rows, starts // data.T) * data.T + starts % data.T
        starts_t = torch.from_numpy(starts).to(data.device)
        offsets_t = torch.as_tensor(offsets, dtype=torch.int64, device=data.device)
        flags = mod.state_check_launch(flat, starts_t, offsets_t, L).cpu().numpy()
        del starts_t, offsets_t, flat
        flagged.update(part[i][0] for i in np.flatnonzero(flags).tolist())
        # the column starts are kept for the variables whose entropies are made from their states
        following = checked[first][0] if first < len(checked) else None
        for k in [k for k in columns if k not in flagged and k != following]:
            del columns[k]
    record_pieces("trace.state_check_batches", batches, 1)
    if not flagged:
        return None
    positions = sorted(flagged)
    exact = torch.empty((len(positions), 4), dtype=torch.float64, device=data.device)
    for row, k in enumerate(positions):
        for segment in range(4):
            exact[row, segment] = _exact_segment_entropy(mod, data, columns[k][segment], L, low, n_values)
    return positions, exact


def _four_way_te(entropies: torch.Tensor) -> torch.Tensor:
    """TE of each variable from its four float64 entropies (h0, h1, h2, h3, consecutive):
    (h0 - h2) + (h3 - h1), clamped at 0 and rounded to float32. Equal entropies cancel exactly in this
    grouping, so a variable whose partners carry no information gets exactly 0."""
    e = entropies.view(-1, 4)
    return ((e[:, 0] - e[:, 2]) + (e[:, 3] - e[:, 1])).clamp(min=0.0).to(torch.float32)


class _EdgeLists(dict):
    """Variable -> int64 array of its partners (a plain dict to the caller), with the same edges as one
    variable-major CSR (variables with edges, their counts, the partners joined in that order), which the
    descriptor builds read in place of iterating the dict. It pickles and copies as the plain dict."""
    csr = None

    def __reduce__(self):
        return dict, (dict(self),)


def _edge_dict(n: int, keys: np.ndarray, partners: np.ndarray) -> _EdgeLists:
    """keys sorted (stable), partners in that order -> {k: partners of k} for every k in range(n)."""
    d = _EdgeLists((k, []) for k in range(n))
    if len(keys) > 0:
        splits = np.searchsorted(keys, np.arange(n + 1))
        for k in np.flatnonzero(splits[1:] > splits[:-1]).tolist():
            d[k] = partners[splits[k]:splits[k + 1]]
        counts = np.diff(splits)
        has = np.flatnonzero(counts > 0)
        d.csr = (has, counts[has], partners)
    else:
        d.csr = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64))
    return d


def _cutoff(drawn_values, z_threshold):
    """mean + z_threshold * std of the drawn entries of the TE matrix (finite values and a finite z_threshold,
    checked before), the moments of pairwise_moments (drawn_values.mean() and drawn_values.std() of NumPy 2.3 and
    later, on every NumPy version). Without a drawn entry (n_cutoff_draws is 0) the cutoff is not a number: it
    selects no edge, and one warning at the line of the caller says so."""
    if drawn_values.size == 0:
        cutoff = float('nan')
    else:
        with np.errstate(invalid='ignore'):
            mean, std = pairwise_moments(drawn_values)
            cutoff = float(mean + z_threshold * std)
    if cutoff != cutoff:
        warn("the edge cutoff of TRACE is not a number, so no edge is selected: n_cutoff_draws is 0",
             RuntimeWarning)
    return cutoff


def check_trace_values(te_matrix, bin_data):
    """The checks of the values that every TRACE path shares, made before anything is computed: the TE matrix
    holds finite values (NaN, an infinite value or a value beyond the float32 range would make the edge cutoff
    meaningless) and the bins are integers in the int32 range: whole numbers (bins of a floating type take their
    values as integers), not complex, from -2^31 to 2^31 - 1 (ValueError otherwise). The minimum and the maximum
    are taken where the arrays are (NaN propagates to both)."""
    if te_matrix.shape[0] > 0:
        if isinstance(te_matrix, torch.Tensor):
            low, high = (float(value) for value in torch.aminmax(te_matrix))
        else:
            low, high = float(te_matrix.min()), float(te_matrix.max())
        if not (np.isfinite(low) and np.isfinite(high)):
            raise ValueError("the TE matrix of TRACE holds a value that is not finite (NaN, infinite or beyond the "
                             "float32 range); the edge cutoff and the edges need finite values")
    if isinstance(bin_data, torch.Tensor) and bin_data.is_complex():
        raise ValueError(f"bin_data of type {bin_data.dtype} holds complex values; TRACE takes integer bins")
    if bin_data.shape[0] > 0 and bin_data.shape[1] > 0:
        if isinstance(bin_data, torch.Tensor):
            low, high = (float(value) for value in torch.aminmax(bin_data))
        else:
            low, high = float(bin_data.min()), float(bin_data.max())
        if not (-2.0**31 <= low and high <= 2.0**31 - 1):
            raise ValueError(f"bin_data holds the values {low!r} to {high!r}; TRACE takes integer bins in the int32 "
                             f"range [-2^31, 2^31 - 1]")
        if isinstance(bin_data, torch.Tensor):
            fraction = bin_data.dtype.is_floating_point and bool((bin_data != torch.trunc(bin_data)).any())
        else:
            fraction = bin_data.dtype.kind == 'f' and bool((bin_data != np.trunc(bin_data)).any())
        if fraction:
            raise ValueError(f"bin_data of type {bin_data.dtype} holds values with a fraction; TRACE takes integer "
                             f"bins (whole numbers)")


def _check_real(values, label):
    """ValueError for a TE matrix or bins of a complex type (a tensor, an array or nested sequences), before any
    conversion would drop the imaginary part."""
    if values.is_complex() if isinstance(values, torch.Tensor) else np.iscomplexobj(values):
        raise ValueError(f"{label} holds complex values; TRACE takes real TE values and integer bins")


def _host_array(tensor):
    """A host NumPy copy of a tensor. bfloat16 values, which NumPy has no type for, come as float32 (every one of
    them is a float32 value)."""
    host = tensor.detach().cpu()
    if host.dtype == torch.bfloat16:
        host = host.to(torch.float32)
    return host.numpy()


def _real_bins(bins):
    """Host bins of a real type (bool, integer or floating) as they are. An object array takes the type NumPy
    gives its values (int64, float64 or bool, then checked as those). Values that are not real numbers, and
    arrays of another type (strings for example), raise ValueError."""
    if bins.dtype.kind == 'O':
        values = np.array(bins.tolist()) if bins.size else bins.astype(np.int64)
        if values.shape != bins.shape or values.dtype.kind not in 'biuf':
            raise ValueError("bin_data of type object holds values that are not real numbers of one type; TRACE "
                             "takes integer bins")
        return values
    if bins.dtype.kind not in 'biuf':
        raise ValueError(f"bin_data of type {bins.dtype} does not hold real numbers; TRACE takes integer bins")
    return bins


def check_cutoff_draws(n_cutoff_draws) -> int:
    """n_cutoff_draws of TRACE (the off-diagonal TE entries drawn for the mean and the std of the edge cutoff) as an
    int: an integer (Python or NumPy) of at least 0. A bool, a float (also 2.0) or a string raises TypeError, a
    negative value ValueError."""
    try:
        if isinstance(n_cutoff_draws, (bool, np.bool_)):
            raise TypeError
        count = operator.index(n_cutoff_draws)
    except TypeError:
        raise TypeError(f"n_cutoff_draws must be an integer >= 0; got {n_cutoff_draws!r}") from None
    if count < 0:
        raise ValueError(f"n_cutoff_draws must be an integer >= 0; got {n_cutoff_draws!r}")
    return count


def check_z_threshold(z_threshold) -> float:
    """z_threshold of TRACE (the cutoff mean + z_threshold x std of the drawn TE entries), returned as one Python
    float: a finite real number (Python or NumPy) within the float32 range, the type in which the cutoff is
    computed. A bool, a string or another type raises TypeError, NaN, an infinite value or a value beyond the
    float32 range ValueError. The cutoff of one value is then the same whatever its type (an int, a float,
    np.float32, np.float64 or a NumPy integer)."""
    if isinstance(z_threshold, (bool, np.bool_)) or not isinstance(z_threshold, (int, float, np.integer,
                                                                                  np.floating)):
        raise TypeError(f"z_threshold must be a finite number; got {z_threshold!r}")
    try:
        value = float(z_threshold)
    except OverflowError:                       # an integer beyond the float range
        value = math.inf
    if not (math.isfinite(value) and abs(value) <= float(np.finfo(np.float32).max)):
        raise ValueError(f"z_threshold must be a finite number within the float32 range; got {z_threshold!r}")
    return value


def check_trace_sources(variable_names, sources):
    """The source list given to TRACE: None or a list that names every variable. TRACE takes the TE of every pair
    of the matrix (the cutoff from entries drawn over all of them, OutTE and InTE of every variable), so a list of
    fewer variables, also that of a result computed with sources, raises a ValueError (the names follow the rules
    of tenex.inference.check_sources)."""
    if sources is None:
        return
    from tenex.inference import check_sources
    index = check_sources(np.asarray(variable_names), sources)
    if len(index) != len(variable_names):
        raise ValueError(f"TRACE uses the TE of every pair of the matrix; sources names {len(index)} of the "
                         f"{len(variable_names)} variables. Compute the TE without sources for TRACE, or give "
                         f"sources=None")


def _host_cutoff(te_matrix, n_cutoff_draws, z_threshold, seed):
    """The edge cutoff of a host TE matrix: mean + z_threshold * std of n_cutoff_draws off-diagonal entries drawn
    from default_rng(seed)."""
    n = te_matrix.shape[0]
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n, size=n_cutoff_draws)
    cols = rng.integers(0, n, size=n_cutoff_draws)
    mask = rows == cols
    cols[mask] = (cols[mask] + 1) % n
    return _cutoff(te_matrix[rows, cols], z_threshold)


def _entropy_terms(L: int) -> np.ndarray:
    """p * log2(p) of p = c / L for the counts c = 1..L, as the cpu_math hook selects (tenex._cpu_math): the
    correctly rounded log2 of the CPU extension ('fixed', default; the same bits on every CPU), the C library
    ('libm'), or NumPy ('numpy': the values of compute_out_te_cpu on this host)."""
    from tenex._cpu_math import cpu_math
    mode = cpu_math()
    if mode == 'numpy':
        p = np.arange(1, L + 1, dtype=np.int64) / L
        return p * np.log2(p)
    return _cpu_trace_module().entropy_terms(int(L), libm_log2=mode == 'libm').numpy()


def _cpu_trace_module():
    """The native CPU extension with trace_cpu (tenex._ext.te_cpu)."""
    from tenex.kernels._loader import load_compiled
    module = load_compiled('te_cpu')
    if not hasattr(module, 'trace_cpu') or not hasattr(module, 'entropy_terms'):
        raise RuntimeError("the installed CPU extension tenex._ext.te_cpu has no trace_cpu; rebuild the wheel "
                           "from the current source tree")
    return module


def _trace_cpu_native(te_matrix, bin_data, tau, n_cutoff_draws, z_threshold, seed):
    """TRACE of a host TE matrix (float32) and (n, T) bins in one native CPU call: (sources, targets, values) of
    the edges in target-major order, OutTE, InTE (float32) and the cutoff: the edges of _causal_edges(...,
    values=True) and the hashes, state order and sums of compute_out_te_cpu / compute_in_te_cpu (computed in
    float64, then rounded to float32), with the entropy terms of _entropy_terms (the values of those functions bit
    for bit with the hook cpu_math="numpy")."""
    cutoff = _host_cutoff(te_matrix, n_cutoff_draws, z_threshold, seed)
    bins = np.asarray(bin_data)
    if bins.dtype not in (np.int8, np.uint8, np.int16, np.int32, np.int64):
        bins = bins.astype(np.int64)          # the int64 values that compute_out_te_cpu hashes
    L = bins.shape[1] - int(tau)
    if L < 0:
        raise ValueError(f"tau={tau} exceeds the {bins.shape[1]} time points of bin_data")
    src, tgt, values, out_te, in_te = _cpu_trace_module().trace_cpu(
        torch.from_numpy(np.ascontiguousarray(te_matrix, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(bins)), cutoff, int(tau), torch.from_numpy(_entropy_terms(L)))
    src, tgt, out_te, in_te = src.numpy(), tgt.numpy(), out_te.numpy(), in_te.numpy()
    # the rule of compute_out_te_cpu / compute_in_te_cpu for a value whose exact value is 0 (on the float64 values)
    _exact_zero_outputs(out_te, in_te, bins, src, tgt, int(tau))
    return src, tgt, values.numpy(), out_te.astype(np.float32), in_te.astype(np.float32), cutoff


def _causal_edges(te_matrix, n_cutoff_draws, z_threshold, seed, device, values=False):
    """Edges of the causal network: (src, tgt) sorted by target then source, (src, tgt) sorted by source then
    target (both int64), with values=True the TE of the target-major edges (float32), and the cutoff.

    Entries drawn from default_rng(seed) avoiding the diagonal, cutoff mean + z_threshold * std. An edge is
    an off-diagonal entry above the cutoff. The diagonal is never an edge, also when the cutoff is negative, so
    the GPU and the CPU select the same edges for every cutoff. The two orders come from the row-major nonzeros
    of the mask and of its transpose (on the CPU from a stable sort), which equal the stable sorts of either
    list."""
    n = te_matrix.shape[0]
    threshold = _host_cutoff(te_matrix, n_cutoff_draws, z_threshold, seed)

    use_gpu = False
    if device is not None and device.type == 'cuda':
        te_bytes = n * n * 4  # float32
        # the device copy, the mask and a contiguous copy of its transpose, and the int64 positions of the edges in
        # both orders with their values (40 bytes for each edge, counted on the host); else the host branch below
        n_edges = int(np.count_nonzero(te_matrix > threshold))
        # (a tensor each, in the segments of the PyTorch allocator)
        use_gpu = fits(device_room(device), te_bytes, n * n, n * n, *(8 * n_edges,) * 5, device=device)

    te_t = None
    if use_gpu:
        te_gpu = torch.from_numpy(te_matrix).to(device)
        edge_mask = te_gpu > threshold
        edge_mask.fill_diagonal_(False)
        e = torch.nonzero(edge_mask, as_tuple=False)
        src_s, tgt_s = e[:, 0].cpu().numpy(), e[:, 1].cpu().numpy()
        del e
        e = torch.nonzero(edge_mask.t(), as_tuple=False)            # (target, source), target-major
        del edge_mask
        if values:
            te_t = te_gpu[e[:, 1], e[:, 0]].cpu().numpy()
        tgt_t, src_t = e[:, 0].cpu().numpy(), e[:, 1].cpu().numpy()
        del te_gpu, e
        release_cache(device)
    else:
        edges = te_matrix > threshold
        np.fill_diagonal(edges, False)
        src_s, tgt_s = np.where(edges)
        del edges
        src_s, tgt_s = src_s.astype(np.int64, copy=False), tgt_s.astype(np.int64, copy=False)
        order = np.argsort(tgt_s, kind='stable')
        tgt_t, src_t = tgt_s[order], src_s[order]
        del order
        if values:
            te_t = te_matrix[src_t, tgt_t]
    return (src_t.astype(np.int64, copy=False), tgt_t.astype(np.int64, copy=False),
            src_s.astype(np.int64, copy=False), tgt_s.astype(np.int64, copy=False), te_t, threshold)


def _resident_cutoff(te_matrix, n_cutoff_draws, z_threshold, seed):
    """The cutoff of _causal_edges for a TE matrix in device memory: the same default_rng(seed) draws, the
    n_cutoff_draws entries gathered on the device, their mean and standard deviation from NumPy on the host."""
    n = te_matrix.shape[0]
    device = te_matrix.device
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n, size=n_cutoff_draws)
    cols = rng.integers(0, n, size=n_cutoff_draws)
    mask = rows == cols
    cols[mask] = (cols[mask] + 1) % n
    return _cutoff(te_matrix[torch.as_tensor(rows, device=device),
                             torch.as_tensor(cols, device=device)].cpu().numpy(), z_threshold)


def _causal_edges_resident(te_matrix, n_cutoff_draws, z_threshold, seed):
    """_causal_edges for a TE matrix in device memory, with the same threshold, edges and values.

    The cutoff is that of _resident_cutoff. The matrix is compared in place and the diagonal is never an edge.
    """
    threshold = _resident_cutoff(te_matrix, n_cutoff_draws, z_threshold, seed)
    edge_mask = te_matrix > threshold
    edge_mask.fill_diagonal_(False)
    e = torch.nonzero(edge_mask, as_tuple=False)
    src_s, tgt_s = e[:, 0].cpu().numpy(), e[:, 1].cpu().numpy()
    del e
    e = torch.nonzero(edge_mask.t(), as_tuple=False)            # (target, source), target-major
    del edge_mask
    te_t = te_matrix[e[:, 1], e[:, 0]].cpu().numpy()
    tgt_t, src_t = e[:, 0].cpu().numpy(), e[:, 1].cpu().numpy()
    del e
    return (src_t.astype(np.int64, copy=False), tgt_t.astype(np.int64, copy=False),
            src_s.astype(np.int64, copy=False), tgt_s.astype(np.int64, copy=False), te_t, threshold)


def build_causal_network(
    te_matrix: np.ndarray,
    n_cutoff_draws: int = 100,
    z_threshold: float = 2.0,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[int, list[int]]:
    """
    The directed causal network of TRACE from a pairwise TE matrix: the off-diagonal entries above the cutoff
    mean + z_threshold * std of n_cutoff_draws off-diagonal entries drawn from default_rng(seed).

    GPU-accelerated when device is a CUDA device: threshold + edge extraction
    on GPU, then transfer sparse edges to CPU for dict construction.
    Returns {target: int64 array of its sources} for every variable.
    ``n_cutoff_draws`` and ``z_threshold`` follow check_cutoff_draws and
    check_z_threshold (one cutoff for one value of z_threshold, whatever
    its type).
    """
    n_cutoff_draws = check_cutoff_draws(n_cutoff_draws)
    z_threshold = check_z_threshold(z_threshold)
    n = te_matrix.shape[0]
    src_t, tgt_t, _, _, _, _ = _causal_edges(te_matrix, n_cutoff_draws, z_threshold, seed, device)
    return _edge_dict(n, tgt_t, src_t)


def check_trace_inputs(matrix_shape, bin_shape, tau) -> int:
    """The checks of tau and of the shape of bin_data that every TRACE path shares, made from the shapes alone
    before anything is copied or computed. Returns tau as an int.

    tau is an integer (Python or NumPy) of at least 1: a bool, a float (also 2.0) or a string raises TypeError, a
    value below 1 raises ValueError. bin_data is (n, T) or (n, T, 1) with one row for each row of the (n, n) TE
    matrix and more than tau time points (ValueError otherwise).
    """
    try:
        if isinstance(tau, (bool, np.bool_)):
            raise TypeError
        lag = operator.index(tau)
    except TypeError:
        raise TypeError(f"tau must be an integer >= 1; got {tau!r}") from None
    if lag < 1:
        raise ValueError(f"tau must be an integer >= 1; got {tau!r}")
    matrix_shape, bin_shape = tuple(matrix_shape), tuple(bin_shape)
    if len(bin_shape) == 3 and bin_shape[2] != 1:
        raise ValueError(
            f"TRACE requires K=1 bin arrays; got shape {bin_shape}. "
            f"Multi-kernel binning (e.g. FSBW-B/FSBW-T) is not supported "
            f"by the TRACE descriptors."
        )
    if len(matrix_shape) != 2 or matrix_shape[0] != matrix_shape[1]:
        raise ValueError(f"the TE matrix must be square, (n, n); got shape {matrix_shape}")
    if len(bin_shape) not in (2, 3) or bin_shape[0] != matrix_shape[0]:
        raise ValueError(f"bin_data must be (n, T) or (n, T, 1) with one row for each row of the TE matrix: "
                         f"bin_data has shape {bin_shape} and the TE matrix has shape {matrix_shape}")
    if bin_shape[1] <= lag:
        raise ValueError(f"tau = {lag} leaves no lag pair: TRACE needs more than {lag} time points, and "
                         f"bin_data has {bin_shape[1]} (shape {bin_shape})")
    return lag


# bin types that a device-resident path widens to int64 first, as the host path takes their values: bool and the
# unsigned types wider than one byte (the hash kernels read uint8, int8, int16, int32 and int64 values)
_WIDENED_BIN_TYPES = (torch.bool,) + tuple(getattr(torch, name) for name in ('uint16', 'uint32', 'uint64')
                                           if hasattr(torch, name))


# TRACE inference method
class TRACEMethod(InferenceMethod):

    @property
    def name(self) -> str:
        return 'trace'

    @default_host_arithmetic()          # (the CPU path runs on threads of its own, which start in this state)
    @holding_gpus
    def infer(self, te_matrix, variable_names, device, *, bin_data=None, tau=1, n_cutoff_draws=100,
              z_threshold=2.0, devices=None, sources=None, **refused):
        """
        TRACE (Threshold-Refined Aggregate Causal Entropy) on a TE matrix and its bins: (GRN, TRACEDetails).

        The causal network holds the off-diagonal entries of the TE matrix above the cutoff mean + z_threshold x
        std of n_cutoff_draws off-diagonal entries drawn at random (default_rng(42)); the GRN holds its edges with
        their TE. OutTE and InTE of every variable on that network follow the definitions of Julian Lee, 2025.
        TRACE takes no fdr, top_k or DPI trimming (its rule is the z cutoff): such a keyword, and any other keyword
        than those below, raises TypeError so that nobody relies on an option that is not applied.

        bin_data       : (n, T) or (n, T, 1) int array — discretized time
                         series for OutTE/InTE computation. Required.
                         Multi-kernel data (K>1) is not supported. Whole
                         numbers of a floating type (also bfloat16) are
                         taken as integers, complex or other non-real
                         types raise ValueError.
        tau            : time lag (default 1), an integer of at least 1
                         (TypeError for another type, also a float such
                         as 2.0, ValueError below 1). bin_data needs one
                         row for each row of the TE matrix and more than
                         tau time points (ValueError otherwise).
        n_cutoff_draws : off-diagonal TE entries drawn for the cutoff
                         (default 100), an integer of at least 0 (0: the
                         cutoff is NaN and no edge is selected).
        z_threshold    : the z cutoff (default 2.0), a finite number within
                         the float32 range, taken as a Python float
                         (TypeError for another type, ValueError for NaN,
                         an infinite value or a value beyond the float32
                         range).
        sources        : None, or a list that names every variable (TRACE
                         uses the TE of every pair; ValueError otherwise).
        devices        : list of GPU indices (default: ``device`` alone). TRACE
                         runs on every GPU of the list when each of them holds
                         the bins beside the workspace of one variable, else
                         on the first GPU of the list (the same results). An
                         index that names no GPU of this host raises
                         ValueError before any work.
        """
        if refused:
            name = sorted(refused)[0]
            if name in ('fdr', 'top_k', 'dpi_trim', 'dpi_trim_threshold'):
                raise TypeError(f"TRACE does not accept {name!r}: it selects the edges by a marginal TE cutoff "
                                f"(n_cutoff_draws, z_threshold)")
            raise TypeError(f"TRACE takes no option {name!r}; its options are n_cutoff_draws, z_threshold, sources "
                            f"and devices (the bins and tau come with the TE result)")
        # (a device that runs out of memory at the page that it keeps beside another context runs the call again with
        # smaller plans: tenex._memory_plan.retry_out_of_memory, whose share the plans of the TRACE module follow)
        from tenex._memory_plan import call_devices
        from tenex._memory_plan import retry_out_of_memory
        named = {'device': device}
        if devices is not None:
            named['devices'] = devices
        call = call_devices((te_matrix, bin_data), named)
        return retry_out_of_memory(
            lambda: self._infer(te_matrix, variable_names, device, bin_data, tau, n_cutoff_draws, z_threshold,
                                devices, sources), call)

    def _infer(self, te_matrix, variable_names, device, bin_data, tau, n_cutoff_draws, z_threshold, devices,
               sources):
        """One run of infer."""
        if bin_data is None:
            raise ValueError(
                "TRACE requires 'bin_data' (discretized time series). "
                "Pass the bin arrays used for TE computation."
            )
        # One set of checks for every path, before anything is copied or computed.
        from tenex.inference.netweaver import _check_devices
        devices = _check_devices(devices)
        check_trace_sources(variable_names, sources)
        tau = check_trace_inputs(np.shape(te_matrix), np.shape(bin_data), tau)
        n_cutoff_draws = check_cutoff_draws(n_cutoff_draws)
        z_threshold = check_z_threshold(z_threshold)
        _check_real(te_matrix, "the TE matrix")
        _check_real(bin_data, "bin_data")
        hold_for_call([device] + list(devices or ()))        # the call holds its GPUs before any device work

        # On one CUDA device every TRACE runs in one native call (trace_run). A TE matrix and bins in the memory of
        # that device (a device-resident result) are used where they are; others are read from host memory, which
        # the call copies to the device in pieces when the device cannot hold them. The results equal those of
        # host arrays.
        single = device.type == 'cuda' and not (devices and len(devices) > 1)
        te_on = (single and isinstance(te_matrix, torch.Tensor) and te_matrix.is_cuda
                 and te_matrix.device == device)
        bins_on = (single and isinstance(bin_data, torch.Tensor) and bin_data.is_cuda
                   and bin_data.device == device)
        resident = te_on and bins_on
        if te_on:
            # the type of the host path: the TE matrix in float32
            if te_matrix.dtype != torch.float32:
                te_matrix = te_matrix.to(torch.float32)
        else:
            if isinstance(te_matrix, torch.Tensor):
                te_matrix = _host_array(te_matrix)
            with np.errstate(over='ignore'):            # a value beyond the float32 range is refused below
                te_matrix = np.asarray(te_matrix, dtype=np.float32)
        if bins_on:
            # the values of the host path: bool bins as the one-byte values 0 and 1 (in place), unsigned bins
            # wider than one byte in int64
            if bin_data.dtype == torch.bool:
                bin_data = bin_data.view(torch.uint8)
            elif bin_data.dtype in _WIDENED_BIN_TYPES:
                bin_data = bin_data.to(torch.int64)
        else:
            if isinstance(bin_data, torch.Tensor):
                bin_data = _host_array(bin_data)
            bin_data = _real_bins(np.asarray(bin_data))
        if bin_data.ndim == 3:
            bin_data = bin_data[:, :, 0]
        check_trace_values(te_matrix, bin_data)
        n = te_matrix.shape[0]

        if single:
            return self._infer_native(te_matrix, bin_data, te_on, bins_on, device, int(tau), n_cutoff_draws,
                                      z_threshold, variable_names)
        if device.type == 'cuda' and not self._multigpu_fits(bin_data, tau, devices):
            # the bins do not fit on every GPU of the run: the native call on the first of them, which copies them
            # in pieces (the same results)
            return self._infer_native(te_matrix, bin_data, False, False, torch.device('cuda', int(devices[0])),
                                      int(tau), n_cutoff_draws, z_threshold, variable_names)
        if device.type != 'cuda' and (_hooks.get('trace_cpu') or '').lower() != 'numpy':
            # One native call on the CPU: the edges, OutTE and InTE of the NumPy path below with the correctly
            # rounded log2 (the test hook trace_cpu="numpy" selects that path; the hook cpu_math="numpy" gives its
            # values here).
            all_src, all_tgt, te_net, out_te, in_te, cutoff = _trace_cpu_native(
                te_matrix, bin_data, tau, n_cutoff_draws, z_threshold, 42)
            network = _edge_dict(n, all_tgt, all_src)
            n_edges = len(all_src)
            grn = make_grn(variable_names, np.column_stack([all_src, all_tgt]) if n_edges > 0
                           else np.empty((0, 2), dtype=np.int64), te_net if n_edges > 0
                           else np.empty(0, dtype=np.float32))
            vprint(f"[TENEX] TRACE:{n_edges} causal edges (native CPU)")
            vprint(f"[TENEX] TRACE:OutTE non-zero: {(out_te > 0).sum()}/{n}, "
                   f"InTE non-zero: {(in_te > 0).sum()}/{n}")
            return grn, TRACEDetails(out_te, in_te, variable_names, network, cutoff, z_threshold, n_cutoff_draws)
        if resident:
            all_src, all_tgt, src_major, tgt_of_src, te_net, cutoff = _causal_edges_resident(
                te_matrix, n_cutoff_draws, z_threshold, 42)
        else:
            all_src, all_tgt, src_major, tgt_of_src, te_net, cutoff = _causal_edges(
                te_matrix, n_cutoff_draws, z_threshold, 42, device, values=True)
        network = _edge_dict(n, all_tgt, all_src)
        outgoing = _edge_dict(n, src_major, tgt_of_src)
        del src_major, tgt_of_src
        n_edges = len(all_src)

        # Step 2: Build GRN from causal edges (vectorized)
        if n_edges > 0:
            pairs_net = np.column_stack([all_src, all_tgt])
            grn = make_grn(variable_names, pairs_net, te_net)
        else:
            grn = make_grn(variable_names, np.empty((0, 2), dtype=np.int64),
                           np.empty(0, dtype=np.float32))
        vprint(f"[TENEX] TRACE:{n_edges} causal edges")

        # Step 3: Compute OutTE and InTE
        use_cuda_kernel = (device.type == 'cuda')
        n_per_var = None
        K = 1

        out_te = np.zeros(n, dtype=np.float32)
        in_te = np.zeros(n, dtype=np.float32)

        if use_cuda_kernel:
            # Multi-GPU if devices list provided with >1 GPUs
            if devices and len(devices) > 1:
                out_te, in_te = self._compute_cuda_multigpu(
                    bin_data, outgoing, network, n, tau, K, devices,
                )
            else:
                out_te, in_te = self._compute_cuda(
                    bin_data, n_per_var, outgoing, network, n, tau, K, device,
                )
            if n_edges > 0:
                _exact_zero_outputs(out_te, in_te, bin_data, all_src, all_tgt, int(tau))
        else:
            for i in range(n):
                out_te[i] = compute_out_te_cpu(bin_data, i, outgoing[i], tau=tau)
                in_te[i] = compute_in_te_cpu(bin_data, i, network[i], tau=tau)

        n_nonzero_out = (out_te > 0).sum()
        n_nonzero_in = (in_te > 0).sum()
        vprint(f"[TENEX] TRACE:OutTE non-zero: {n_nonzero_out}/{n}, "
              f"InTE non-zero: {n_nonzero_in}/{n}")

        return grn, TRACEDetails(out_te, in_te, variable_names, network, cutoff, z_threshold, n_cutoff_draws)

    def _infer_native(self, te_matrix, bin_data, te_on, bins_on, device, tau, n_cutoff_draws, z_threshold,
                      variable_names):
        """TRACE in one native call on one CUDA device (trace_run): the edges, the source and target lists, the
        descriptors and the 4-way entropies, then the check of the keys and of the exact zeros. ``te_matrix`` and
        ``bin_data`` are tensors in the memory of ``device`` (``te_on`` / ``bins_on``) or host arrays."""
        n = te_matrix.shape[0]
        if te_on:
            te_arg = te_matrix.contiguous()
            cutoff = _resident_cutoff(te_matrix, n_cutoff_draws, z_threshold, 42)
        else:
            te_arg = torch.from_numpy(np.ascontiguousarray(te_matrix))
            cutoff = _host_cutoff(te_matrix, n_cutoff_draws, z_threshold, 42)
        if bins_on:
            bins_arg = bin_data.contiguous()
        else:
            bins_arg = _native_host_bins(bin_data)
        # (one native call, which plans its own pieces in C++ and gives them in last_trace_plan: where the rows of the
        # data are, the batches of variables and the windows of the data; the call is one unit when no batch ran)
        from tenex._memory_plan import record_retries
        from tenex._memory_plan import record_route
        from tenex._memory_plan import record_unit
        record_route("trace.native")
        module = _get_trace_sort_module()
        src_d, tgt_d, te_d, out_te_d, in_te_d, out_ent, in_ent = module.trace_run(
            te_arg, bins_arg, cutoff, int(tau), -1 if device.index is None else int(device.index))
        del te_arg
        native_plan = dict(module.last_trace_plan())
        if native_plan.get("data"):
            record_route(f"trace.native_{native_plan['data']}")
        for step, key in (("trace.out_variable_batches", "out_batches"), ("trace.in_variable_batches", "in_batches")):
            if int(native_plan.get(key, 0)) > 0:
                record_pieces(step, int(native_plan[key]), 1)
        if int(native_plan.get("windows", 0)) > 0:
            record_pieces("trace.windows", int(native_plan["windows"]), 1)
        if not any(int(native_plan.get(key, 0)) > 0 for key in ("out_batches", "in_batches")):
            record_unit("trace.native_call")
        record_retries(int(native_plan.get("retries", 0)))
        # The edge indices come as int32 and are widened into one int64 (edges, 2) array on the host: the pairs of
        # the GRN, whose columns are the source and target arrays of the network lists (views, no further copies).
        n_edges = int(src_d.numel())
        pairs = np.empty((n_edges, 2), dtype=np.int64)
        if n_edges > 0:
            pairs[:, 0] = src_d.cpu().numpy()
            del src_d
            pairs[:, 1] = tgt_d.cpu().numpy()
            del tgt_d
        all_src, all_tgt = pairs[:, 0], pairs[:, 1]
        network = _edge_dict(n, all_tgt, all_src)
        te_host = te_d.cpu().numpy() if n_edges > 0 else np.empty(0, dtype=np.float32)
        del te_d
        grn = GRN._from_pairs(variable_names, pairs, te_host)
        vprint(f"[TENEX] TRACE:{n_edges} causal edges (native)")
        out_te, in_te = out_te_d.cpu().numpy(), in_te_d.cpu().numpy()
        if n_edges > 0:
            self._exact_resident(bins_arg, all_src, all_tgt, network, n, int(tau), out_te, in_te, out_ent, in_ent)
            _exact_zero_outputs(out_te, in_te, bin_data, all_src, all_tgt, int(tau))
        return grn, TRACEDetails(out_te, in_te, variable_names, network, cutoff, z_threshold, n_cutoff_draws)

    @staticmethod
    def _multigpu_fits(bin_data, tau, devices) -> bool:
        """Whether every GPU of a run on several GPUs holds the bins (in the type of _compute_cuda_multigpu) beside
        the workspace of one variable (the batches split the rest)."""
        T = bin_data.shape[1]
        # (the bins and the nine int64 arrays of the samples of one variable, a tensor each)
        need = (bin_data.shape[0] * T * np.dtype(_narrow_type(bin_data)).itemsize,) + ((T - int(tau)) * 8,) * 9
        for d in devices:
            if not fits(device_room(torch.device('cuda', int(d))), *need, device=torch.device('cuda', int(d))):
                return False
        return True

    def _exact_resident(self, bin_data, all_src, all_tgt, network, n, tau, out_te, in_te, out_ent, in_ent):
        """The check of the keys for the results of trace_run (the bins of the call, a tensor on its device or in
        host memory; the target-major edges and network, the four entropies of the variables with edges in
        ascending order): OutTE and InTE of a variable whose joint states share a key are replaced by the values
        from its states (float32 arrays, in place). The lists of partners and the access to the bins
        (_KeyCheckData) are made only when a joint state is checked."""
        mod = _get_trace_sort_module()
        T = bin_data.shape[1]
        L = T - tau
        low, high = (int(value) for value in torch.aminmax(bin_data))
        device = out_ent.device
        data = None
        out_degree = np.bincount(all_src, minlength=n)
        for outgoing_kind, values, entropies in ((True, out_te, out_ent), (False, in_te, in_ent)):
            degree = out_degree[out_degree > 0] if outgoing_kind else network.csr[1]
            if not _segments_to_check(mod, outgoing_kind, degree, high - low + 1, L, entropies, device):
                continue
            if data is None:
                data = _KeyCheckData(bin_data, device, low, high)
            if outgoing_kind:
                # the source-major order of the edges: a stable sort on the device when its keys, values, indices
                # and temporary storage (40 bytes for each edge) fit, else the same order from a stable sort on the
                # host (a radix sort of 16-bit keys while the indices fit them)
                n_edges = len(all_src)
                if fits(device_room(device), *(8 * n_edges,) * 5, device=device):
                    order = torch.sort(torch.from_numpy(all_src).to(device), stable=True).indices.cpu().numpy()
                else:
                    keys = all_src.astype(np.uint16) if n <= 1 << 16 else all_src
                    order = np.argsort(keys, kind='stable')
                    del keys
                lists = _edge_dict(n, all_src[order], all_tgt[order])
                del order
                build = self._build_descriptors_out
            else:
                lists = network
                build = self._build_descriptors_in
            var_ids, d_list, first, second, third = build(lists, n, T, tau)
            d_vals = np.asarray(d_list, dtype=np.int64)
            d_offsets = np.zeros(len(d_vals) + 1, dtype=np.int64)
            np.cumsum(d_vals, out=d_offsets[1:])
            partner_starts = second if outgoing_kind else first     # targets * T (OutTE), sources * T (InTE)
            found = _exact_where_keys_collide(mod, data, outgoing_kind, d_vals, d_offsets, partner_starts,
                                              third, tau, L, (low, high - low + 1), entropies)
            if found is not None:
                positions, exact = found
                values[np.asarray(var_ids)[positions]] = _four_way_te(exact).cpu().numpy()

    @staticmethod
    def _build_descriptors_out(outgoing, n, T, tau, var_remap=None):
        """Vectorized OutTE descriptor build.
        If var_remap is provided, translates variable indices to compact form.
        """
        csr = getattr(outgoing, 'csr', None)
        if csr is not None:
            var_ids, d_list, all_targets = csr[0].tolist(), csr[1].tolist(), csr[2]
        else:
            var_ids = [i for i in range(n) if len(outgoing[i]) > 0]
        if not var_ids:
            return [], [], np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64)

        if csr is None:
            d_list = [len(outgoing[i]) for i in var_ids]
            all_targets = np.concatenate(
                [np.asarray(outgoing[i], dtype=np.int64) for i in var_ids])

        if var_remap is not None:
            all_targets = var_remap[all_targets]
            xp_idx = var_remap[np.array(var_ids, dtype=np.int64)]
        else:
            xp_idx = np.array(var_ids, dtype=np.int64)

        yf_all = all_targets * T + tau
        yp_all = all_targets * T
        xp_all = xp_idx * T
        return var_ids, d_list, yf_all, yp_all, xp_all

    @staticmethod
    def _build_descriptors_in(network, n, T, tau, var_remap=None):
        """Vectorized InTE descriptor build.
        If var_remap is provided, translates variable indices to compact form.
        """
        csr = getattr(network, 'csr', None)
        if csr is not None:
            var_ids, d_list, all_sources = csr[0].tolist(), csr[1].tolist(), csr[2]
        else:
            var_ids = [i for i in range(n) if len(network[i]) > 0]
        if not var_ids:
            return [], [], np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64)

        if csr is None:
            d_list = [len(network[i]) for i in var_ids]
            all_sources = np.concatenate(
                [np.asarray(network[i], dtype=np.int64) for i in var_ids])

        if var_remap is not None:
            all_sources = var_remap[all_sources]
            xp_idx = var_remap[np.array(var_ids, dtype=np.int64)]
        else:
            xp_idx = np.array(var_ids, dtype=np.int64)

        yp_all = all_sources * T
        xf_all = xp_idx * T + tau
        xp_all = xp_idx * T
        return var_ids, d_list, yp_all, xf_all, xp_all

    def _compute_cuda(self, bin_data, n_per_var, outgoing, network, n, tau, K, device):
        """
        TRACE via 4-way fused CUDA hash-sort-entropy pipeline.

        4-way hash fusion reads each target/source column ONCE and derives
        all 4 entropy hashes algebraically from the polynomial identity:
            h(A,B) = h(A) * P^|B| + h(B)   (int64 wrapping)

        Column-read savings: OutTE 6d+2 → 2d+1 (3×), InTE 2d+6 → d+2 (2×).
        """
        T_data = bin_data.shape[1]
        L = T_data - tau
        T = T_data

        mod = _get_trace_sort_module()

        # Data upload: adaptive dtype + compact if VRAM is tight
        # The narrowest of uint8, int16 and int32 that holds every value (the keys are those of the int64 values)
        on_device = isinstance(bin_data, torch.Tensor)
        min_val = int(bin_data[:, :T_data].min())
        max_val = int(bin_data[:, :T_data].max())
        small = -32768 <= min_val and max_val < 32768
        one_byte = 0 <= min_val and max_val <= 255
        value_range = (min_val, max_val - min_val + 1)      # the values of the joint states (check of the keys)
        np_dtype = np.uint8 if one_byte else np.int16 if small else np.int32
        torch_dtype = torch.uint8 if one_byte else torch.int16 if small else torch.int32
        elem_bytes = np.dtype(np_dtype).itemsize

        release_cache(device)
        full_data_bytes = n * T * elem_bytes
        # The full data when it fits the memory that the process can take on the device with what the call puts
        # there next: the descriptors (int64 starts of the edges in both directions, 24 bytes each with the
        # variables), the outputs and the entropies (40 bytes for each variable), and the launch of one variable
        # (L * 4 * 17 bytes); otherwise only the referenced genes. The values are the same.
        n_edges = sum(len(outgoing[i]) + len(network[i]) for i in range(n))
        L_call = T_data - tau
        # (a tensor each: three int64 arrays of the edges, five of the variables and the launch of one variable)
        call_tensors = (8 * n_edges,) * 3 + (8 * n,) * 5 + (32 * L_call, 32 * L_call, 4 * L_call)

        if fits(device_room(device), full_data_bytes, *call_tensors, device=device):
            # Plenty of VRAM: upload full data (device bins: converted where they are)
            if on_device:
                data_gpu = bin_data[:, :T_data].to(torch_dtype).contiguous()
            else:
                data_cpu = torch.from_numpy(
                    bin_data[:, :T_data].astype(np_dtype)).pin_memory()
                data_gpu = data_cpu.to(device, non_blocking=True)
                del data_cpu
            data_flat = data_gpu.reshape(-1)
            var_remap = None
        else:
            # Tight VRAM: upload only referenced genes (the sorted union of the variables with edges and
            # their partners, as one NumPy pass over the edges)
            parts = [np.asarray(outgoing[i], dtype=np.int64) for i in range(n) if len(outgoing[i]) > 0]
            parts += [np.asarray(network[i], dtype=np.int64) for i in range(n) if len(network[i]) > 0]
            parts.append(np.array([i for i in range(n) if len(outgoing[i]) > 0 or len(network[i]) > 0],
                                  dtype=np.int64))
            ref_list = np.unique(np.concatenate(parts)).tolist()
            n_ref = len(ref_list)

            var_remap = np.full(n, -1, dtype=np.int64)
            var_remap[ref_list] = np.arange(n_ref, dtype=np.int64)

            if on_device:
                data_gpu = bin_data[torch.as_tensor(ref_list, dtype=torch.long, device=device), :T_data].to(
                    torch_dtype).contiguous()
            else:
                compact_data = bin_data[ref_list, :T_data].astype(np_dtype)
                data_cpu = torch.from_numpy(compact_data).pin_memory()
                data_gpu = data_cpu.to(device, non_blocking=True)
                del data_cpu, compact_data
            data_flat = data_gpu.reshape(-1)
            T = T_data

        # Build structured descriptors (vectorized)
        # Column reference: var_idx * T + time_offset
        # If compacted, var_remap translates original → compact index
        out_var_ids, out_d_list, out_yf_all, out_yp_all, out_xp_all = \
            self._build_descriptors_out(outgoing, n, T, tau, var_remap)
        n_out_vars = len(out_var_ids)

        in_var_ids, in_d_list, in_yp_all, in_xf_all, in_xp_all = \
            self._build_descriptors_in(network, n, T, tau, var_remap)
        n_in_vars = len(in_var_ids)

        if n_out_vars == 0 and n_in_vars == 0:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

        out_te = torch.zeros(n, dtype=torch.float32, device=device)
        in_te  = torch.zeros(n, dtype=torch.float32, device=device)

        # VRAM-adaptive batch sizing
        # fused launcher allocates per batch:
        #   hashes (bs*4*L*8) + sorted (bs*4*L*8) + CUB temp (~bs*4*L)
        #   + seg_offsets (bs*4*4) ≈ bs * 4 * L * 17
        # Measure free VRAM after uploading descriptors for accurate sizing.
        per_var_bytes = L * 4 * 17  # 4 segs/var × L × (8+8+1) bytes
        # CUB segment offsets require int32: 4*batch*L < 2^31
        max_vars_int32 = max(1, (2**31 - 1) // (4 * max(L, 1)))

        def _compute_batch(device, per_var_bytes, held=0):
            # as many variables as the memory that the process can take on the device holds after ``held`` bytes
            # still to come
            release_cache(device)
            # (a tensor each: the hashes and the sorted hashes of the 4 segments of L samples of a variable, the
            # temporary storage of CUB and the segment offsets, as listed above)
            return fitting_items(max_vars_int32,
                                 lambda count: (32 * L * count, 32 * L * count, 4 * L * count, 16 * count),
                                 device_room(device), held_of=lambda count: held, device=device)

        # OutTE: 4-way fused pipeline
        if n_out_vars > 0:
            out_d_vals = np.array(out_d_list, dtype=np.int32)
            out_d_offsets = np.zeros(n_out_vars + 1, dtype=np.int32)
            np.cumsum(out_d_vals, out=out_d_offsets[1:])

            yf_t = torch.from_numpy(out_yf_all).to(device)
            yp_t = torch.from_numpy(out_yp_all).to(device)
            xp_t = torch.from_numpy(out_xp_all).to(device)
            dv_t = torch.from_numpy(out_d_vals).to(device)
            do_t = torch.from_numpy(out_d_offsets).to(device)

            # Measure free VRAM AFTER descriptor upload, less the entropies allocated next
            batch_vars = _compute_batch(device, per_var_bytes, 32 * n_out_vars)
            record_pieces("trace.out_variable_batches", n_out_vars, batch_vars)

            out_ent = torch.empty(n_out_vars * 4, dtype=torch.float64,
                                  device=device)
            s = 0
            while s < n_out_vars:
                bs = min(batch_vars, n_out_vars - s)
                try:
                    out_ent[s*4:(s+bs)*4] = mod.fused_outte_4way_launch(
                        data_flat, yf_t, yp_t, xp_t, dv_t, do_t,
                        s, bs, L)
                    s += bs
                except torch.cuda.OutOfMemoryError:
                    if bs <= 1:
                        raise           # one variable does not fit
                    release_cache(device)
                    per_var_bytes *= 2
                    batch_vars = min(_compute_batch(device, per_var_bytes), bs // 2)
                    continue

            found = _exact_where_keys_collide(mod, data_flat, True, out_d_vals, out_d_offsets, out_yp_all,
                                              out_xp_all, tau, L, value_range, out_ent)
            if found is not None:
                out_ent.view(-1, 4)[torch.as_tensor(found[0], device=device)] = found[1]
            out_te[torch.tensor(out_var_ids, device=device)] = _four_way_te(out_ent)
            del out_ent, yf_t, yp_t, xp_t, dv_t, do_t

        # InTE: 4-way fused pipeline
        if n_in_vars > 0:
            in_d_vals = np.array(in_d_list, dtype=np.int32)
            in_d_offsets = np.zeros(n_in_vars + 1, dtype=np.int32)
            np.cumsum(in_d_vals, out=in_d_offsets[1:])

            yp_t = torch.from_numpy(in_yp_all).to(device)
            xf_t = torch.from_numpy(in_xf_all).to(device)
            xp_t = torch.from_numpy(in_xp_all).to(device)
            dv_t = torch.from_numpy(in_d_vals).to(device)
            do_t = torch.from_numpy(in_d_offsets).to(device)

            # Re-measure after OutTE freed + InTE descriptors uploaded
            per_var_bytes = L * 4 * 17
            batch_vars = _compute_batch(device, per_var_bytes, 32 * n_in_vars)
            record_pieces("trace.in_variable_batches", n_in_vars, batch_vars)

            in_ent = torch.empty(n_in_vars * 4, dtype=torch.float64,
                                 device=device)
            s = 0
            while s < n_in_vars:
                bs = min(batch_vars, n_in_vars - s)
                try:
                    in_ent[s*4:(s+bs)*4] = mod.fused_inte_4way_launch(
                        data_flat, yp_t, xf_t, xp_t, dv_t, do_t,
                        s, bs, L)
                    s += bs
                except torch.cuda.OutOfMemoryError:
                    if bs <= 1:
                        raise           # one variable does not fit
                    release_cache(device)
                    per_var_bytes *= 2
                    batch_vars = min(_compute_batch(device, per_var_bytes), bs // 2)
                    continue

            found = _exact_where_keys_collide(mod, data_flat, False, in_d_vals, in_d_offsets, in_yp_all,
                                              in_xp_all, tau, L, value_range, in_ent)
            if found is not None:
                in_ent.view(-1, 4)[torch.as_tensor(found[0], device=device)] = found[1]
            in_te[torch.tensor(in_var_ids, device=device)] = _four_way_te(in_ent)
            del in_ent, yp_t, xf_t, xp_t, dv_t, do_t

        return out_te.cpu().numpy(), in_te.cpu().numpy()

    def _compute_cuda_multigpu(self, bin_data, outgoing, network, n, tau, K, devices):
        from tenex._memory_plan import record_route
        record_route("trace.multi_gpu")
        return self._compute_cuda_multigpu_routed(bin_data, outgoing, network, n, tau, K, devices)

    def _compute_cuda_multigpu_routed(self, bin_data, outgoing, network, n, tau, K, devices):
        """
        Multi-GPU TRACE: split genes across GPUs by workload.

        Each GPU gets a copy of data_flat and a partition of genes.
        Genes are sorted by d (descending) and assigned round-robin
        for workload balance.
        """
        n_gpus = len(devices)
        cuda_devices = [torch.device(f'cuda:{d}') for d in devices]

        # Pre-load CUDA module before spawning threads (thread-safe init)
        mod = _get_trace_sort_module()

        # Build descriptors (same as _compute_cuda)
        T_data = bin_data.shape[1]
        T = T_data
        L = T_data - tau

        out_var_ids, out_yf_chunks, out_yp_chunks = [], [], []
        out_xp_list, out_d_list = [], []
        for i in range(n):
            tgt = outgoing[i]
            if len(tgt) == 0:
                continue
            tgt_a = np.array(tgt, dtype=np.int64)
            out_yf_chunks.append(tgt_a * T + tau)
            out_yp_chunks.append(tgt_a * T)
            out_xp_list.append(np.int64(i * T))
            out_d_list.append(len(tgt))
            out_var_ids.append(i)

        in_var_ids, in_yp_chunks, in_xf_list = [], [], []
        in_xp_list, in_d_list = [], []
        for i in range(n):
            src = network[i]
            if len(src) == 0:
                continue
            src_a = np.array(src, dtype=np.int64)
            in_yp_chunks.append(src_a * T)
            in_xf_list.append(np.int64(i * T + tau))
            in_xp_list.append(np.int64(i * T))
            in_d_list.append(len(src))
            in_var_ids.append(i)

        # Partition genes by workload (round-robin on sorted-by-d)
        def partition_vars(var_ids, d_list, chunks_list, n_gpus):
            """Partition genes round-robin by descending d for balance."""
            if not var_ids:
                return [[] for _ in range(n_gpus)]
            order = np.argsort(d_list)[::-1]  # heaviest first
            partitions = [[] for _ in range(n_gpus)]
            for rank, idx in enumerate(order):
                partitions[rank % n_gpus].append(idx)
            return partitions

        out_parts = partition_vars(out_var_ids, out_d_list, out_yf_chunks, n_gpus)
        in_parts = partition_vars(in_var_ids, in_d_list, in_yp_chunks, n_gpus)

        # Prepare per-GPU data (in the narrowest type that holds the values; the keys are those of the values)
        bin_data_narrow = np.ascontiguousarray(bin_data[:, :T_data]).astype(_narrow_type(bin_data), copy=False)
        low = int(bin_data_narrow.min()) if bin_data_narrow.size else 0
        value_range = (low, (int(bin_data_narrow.max()) - low + 1) if bin_data_narrow.size else 1)
        out_te = np.zeros(n, dtype=np.float32)
        in_te = np.zeros(n, dtype=np.float32)
        results = [None] * n_gpus

        # The variables of a launch hold nine int64 arrays of L samples each (per_var_bytes = 72 L). The least unit of
        # every GPU is refused before any GPU works when it does not fit: for each worker of the GPU (workers that share
        # a GPU hold their tensors at the same time) the copy of the bins, the descriptors of the larger of its two
        # partitions with their entropies, and one variable.
        from tenex._memory_plan import device_reserved_bytes
        from tenex._memory_plan import refusal
        from tenex._memory_plan import reserved_bytes
        unit_bytes = L * 8 * 4 * 2 + L * 8

        def least_unit(gpu_idx):
            # (OutTE: the future and past starts of the targets, the past starts, the counts and offsets, the
            # entropies; InTE: the past starts of the sources, the future and past starts, the counts and offsets, the
            # entropies)
            found, variables = (), 0
            parts = [(out_parts[gpu_idx], (out_yf_chunks, out_yp_chunks), 1), (in_parts[gpu_idx], (in_yp_chunks,), 2)]
            for my, chunk_lists, starts in parts:
                if not my:
                    continue
                descriptors = [sum(int(chunks[j].nbytes) for j in my) for chunks in chunk_lists]
                need = (int(bin_data_narrow.nbytes), *descriptors, *(8 * len(my),) * starts, 4 * len(my),
                        4 * (len(my) + 1), 32 * len(my), *(unit_bytes // 9,) * 9)
                # (empty cache: which of two units takes the more segments, an order of the units and not a fit)
                if reserved_bytes(*need) > reserved_bytes(*found):
                    found, variables = need, len(my)
            return found, variables

        workers_of = {}
        for gpu_idx, dev in enumerate(cuda_devices):
            workers_of.setdefault(dev, []).append(gpu_idx)
        for dev, workers in workers_of.items():
            units = [least_unit(g) for g in workers]
            need = tuple(size for unit, _ in units for size in unit)
            if not need:
                continue
            release_cache(dev)
            room = device_room(dev)
            if not fits(room, *need, device=dev):
                variables = sum(count for _, count in units)
                raise refusal("TRACE", device_reserved_bytes(dev, *need), room, dev,
                              f" for one variable of {L} lag pairs beside the bins and the descriptors of "
                              f"{variables:,} variables of {len(workers)} "
                              f"worker{'s' if len(workers) > 1 else ''} (at least, before any work)",
                              suffix=". Use fewer GPUs, a device with more memory or device='cpu'")

        pool_stop = threading.Event()

        def gpu_worker(gpu_idx):
            dev = cuda_devices[gpu_idx]
            # (the workers that share a device hold their tensors at the same time: each plans its share of the room)
            share = len(workers_of[dev])
            torch.cuda.set_device(dev)
            data_gpu = torch.from_numpy(bin_data_narrow).to(dev)
            data_flat = data_gpu.reshape(-1)

            out_result = np.zeros(n, dtype=np.float32)
            in_result = np.zeros(n, dtype=np.float32)

            # The variables of a launch: as many as the memory that the process can take on the device holds
            # (planned after the descriptors and the entropies of the partition are on the device), at most those
            # whose CUB segment offsets stay in int32 (4 batch L < 2^31).
            per_var_bytes = L * 8 * 4 * 2 + L * 8
            max_vars_int32 = max(1, (2**31 - 1) // (4 * max(L, 1)))

            def one_variable_refused():
                # one variable does not fit after the launches before it (beside the other workers that share the
                # device): a refusal when its arrays do not fit the share of the room of this worker, else None (the
                # other workers held the memory at that moment: the error itself, which the retry of the stage takes)
                need = (unit_bytes // 9,) * 9
                room = device_room(dev) // share
                if device_reserved_bytes(dev, *need) <= room:
                    return None
                return refusal("TRACE", device_reserved_bytes(dev, *need), room, dev,
                               f" for one variable of {L} lag pairs beside the bins and the descriptors (after the "
                               f"variables before it" + (f", in its share of the {share} workers of the device)"
                                                         if share > 1 else ")"),
                               suffix=". Use fewer GPUs, a device with more memory or device='cpu'")

            def plan(per_var_bytes, at_most):
                # (nine arrays of a variable, a tensor each: int64 arrays of L samples, per_var_bytes / 9 bytes each,
                # twice as much after a launch that ran out of memory, in the share of the room of this worker)
                return fitting_items(min(max_vars_int32, max(1, int(at_most))),
                                     lambda count: (per_var_bytes // 9 * count,) * 9, device_room(dev) // share, device=dev)

            # OutTE for this GPU's partition
            my_out = out_parts[gpu_idx]
            if my_out:
                my_yf = np.concatenate([out_yf_chunks[j] for j in my_out])
                my_yp = np.concatenate([out_yp_chunks[j] for j in my_out])
                my_xp = np.array([out_xp_list[j] for j in my_out], dtype=np.int64)
                my_dv = np.array([out_d_list[j] for j in my_out], dtype=np.int32)
                my_do = np.zeros(len(my_out) + 1, dtype=np.int32)
                np.cumsum(my_dv, out=my_do[1:])
                my_ids = [out_var_ids[j] for j in my_out]

                yf_t = torch.from_numpy(my_yf).to(dev)
                yp_t = torch.from_numpy(my_yp).to(dev)
                xp_t = torch.from_numpy(my_xp).to(dev)
                dv_t = torch.from_numpy(my_dv).to(dev)
                do_t = torch.from_numpy(my_do).to(dev)

                n_my = len(my_out)
                out_ent = torch.empty(n_my * 4, dtype=torch.float64, device=dev)
                batch_vars = plan(per_var_bytes, n_my)
                record_pieces("trace.out_variable_batches", n_my, batch_vars)
                s = 0
                while s < n_my:
                    if pool_stop.is_set():          # (an error of another GPU, or of the caller: see run_threads)
                        return
                    bs = min(batch_vars, n_my - s)
                    try:
                        out_ent[s*4:(s+bs)*4] = mod.fused_outte_4way_launch(
                            data_flat, yf_t, yp_t, xp_t, dv_t, do_t, s, bs, L)
                        s += bs
                    except torch.cuda.OutOfMemoryError as error:
                        if bs <= 1:
                            refused = one_variable_refused()
                            if refused is None:
                                raise
                            raise refused from error
                        per_var_bytes *= 2
                        batch_vars = plan(per_var_bytes, bs // 2)
                        record_pieces("trace.out_variable_batches", n_my, batch_vars)
                        continue

                found = _exact_where_keys_collide(mod, data_flat, True, my_dv, my_do, my_yp, my_xp, tau, L,
                                                  value_range, out_ent)
                if found is not None:
                    out_ent.view(-1, 4)[torch.as_tensor(found[0], device=dev)] = found[1]
                te = _four_way_te(out_ent).cpu().numpy()
                for k, gid in enumerate(my_ids):
                    out_result[gid] = te[k]
                del out_ent, yf_t, yp_t, xp_t, dv_t, do_t

            # InTE for this GPU's partition
            my_in = in_parts[gpu_idx]
            if my_in:
                per_var_bytes = L * 8 * 4 * 2 + L * 8

                my_yp = np.concatenate([in_yp_chunks[j] for j in my_in])
                my_xf = np.array([in_xf_list[j] for j in my_in], dtype=np.int64)
                my_xp = np.array([in_xp_list[j] for j in my_in], dtype=np.int64)
                my_dv = np.array([in_d_list[j] for j in my_in], dtype=np.int32)
                my_do = np.zeros(len(my_in) + 1, dtype=np.int32)
                np.cumsum(my_dv, out=my_do[1:])
                my_ids = [in_var_ids[j] for j in my_in]

                yp_t = torch.from_numpy(my_yp).to(dev)
                xf_t = torch.from_numpy(my_xf).to(dev)
                xp_t = torch.from_numpy(my_xp).to(dev)
                dv_t = torch.from_numpy(my_dv).to(dev)
                do_t = torch.from_numpy(my_do).to(dev)

                n_my = len(my_in)
                in_ent = torch.empty(n_my * 4, dtype=torch.float64, device=dev)
                batch_vars = plan(per_var_bytes, n_my)
                record_pieces("trace.in_variable_batches", n_my, batch_vars)
                s = 0
                while s < n_my:
                    if pool_stop.is_set():
                        return
                    bs = min(batch_vars, n_my - s)
                    try:
                        in_ent[s*4:(s+bs)*4] = mod.fused_inte_4way_launch(
                            data_flat, yp_t, xf_t, xp_t, dv_t, do_t, s, bs, L)
                        s += bs
                    except torch.cuda.OutOfMemoryError as error:
                        if bs <= 1:
                            refused = one_variable_refused()
                            if refused is None:
                                raise
                            raise refused from error
                        per_var_bytes *= 2
                        batch_vars = plan(per_var_bytes, bs // 2)
                        record_pieces("trace.in_variable_batches", n_my, batch_vars)
                        continue

                found = _exact_where_keys_collide(mod, data_flat, False, my_dv, my_do, my_yp, my_xp, tau, L,
                                                  value_range, in_ent)
                if found is not None:
                    in_ent.view(-1, 4)[torch.as_tensor(found[0], device=dev)] = found[1]
                te = _four_way_te(in_ent).cpu().numpy()
                for k, gid in enumerate(my_ids):
                    in_result[gid] = te[k]
                del in_ent, yp_t, xf_t, xp_t, dv_t, do_t

            del data_gpu, data_flat
            release_cache(dev)
            results[gpu_idx] = (out_result, in_result)

        # Launch workers in parallel threads; the first error of a worker, or one of the caller, stops the others at
        # their next batch
        errors = [None] * n_gpus
        reports = [None] * n_gpus

        def safe_worker(g):
            from tenex._memory_plan import plan_report
            from tenex._memory_plan import reset_plan_report
            reset_plan_report()
            try:
                gpu_worker(g)
            except Exception as e:
                errors[g] = e
                pool_stop.set()
            finally:
                reports[g] = plan_report()

        from tenex._worker_pool import run_threads
        run_threads(safe_worker, [(g,) for g in range(n_gpus)], stop=pool_stop)
        # (the pieces of the workers, in the report of the calling thread)
        from tenex._memory_plan import merge_plan_report
        for report in reports:
            if report:
                merge_plan_report(report)

        # Check for errors
        from tenex._memory_plan import is_memory_refusal
        for g in range(n_gpus):
            if isinstance(errors[g], DeviceLeaseError):
                raise errors[g]             # a request of the GPUs that failed, with its type
            if errors[g] is not None and is_memory_refusal(errors[g]):
                raise errors[g]         # (a refusal of the memory of the device, in the one wording)
            if isinstance(errors[g], torch.cuda.OutOfMemoryError):
                # stays an out-of-memory error for the caller
                raise torch.cuda.OutOfMemoryError(
                    f"TRACE GPU worker {g} (cuda:{devices[g]}) is out of memory: {errors[g]}") from errors[g]
            if errors[g] is not None:
                raise RuntimeError(
                    f"TRACE GPU worker {g} (cuda:{devices[g]}) failed: "
                    f"{errors[g]}"
                ) from errors[g]

        missing = [g for g in range(n_gpus) if results[g] is None]
        if missing:
            raise RuntimeError(f"TRACE GPU workers {missing} gave no results, and none raised an error")

        # Merge results
        for g in range(n_gpus):
            out_r, in_r = results[g]
            out_te += out_r
            in_te += in_r

        return out_te, in_te

