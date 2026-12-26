"""
TENEX inference: edge selection on a TE matrix.

Each method implements the InferenceMethod interface; NetWeaver dispatches to the methods of _METHODS and returns a
NetworkResult (tenex.inference.result) for every method.

Methods:
  - 'fdr'             : FDR rule. z-scores of the TE of the pairs, Benjamini-Hochberg at the level fdr, optional DPI
                        trimming. The rule of TENET (Kim et al., 2021) and FastTENET (Sung et al., 2024).
  - 'surrogate_test'  : time-axis shuffle surrogate test. The effective TE (observed minus the mean surrogate TE),
                        the p-values of the null of the surrogates and the edges selected by Benjamini-Hochberg.
  - 'trace'           : TRACE. Edges whose TE exceeds mean + z_threshold x std of randomly drawn off-diagonal TE
                        entries, with the OutTE and InTE of every variable (Julian Lee, 2025).
  - 'point'           : POINT. For every target, forward selection of sources by conditional mutual information with
                        a surrogate test, backward elimination and a final joint test (Julian Lee, 2025), on the bins
                        of the result.
  - 'clr'             : Context Likelihood of Relatedness (Faith et al., 2007).
  - 'nd'              : Network Deconvolution (Feizi et al., Nature Biotech 2013).
"""

import math
from abc import ABC, abstractmethod

import numpy as np
import torch
from tenex._memory_plan import release_cache

from tenex.inference.grn import GRN
from tenex._device_calls import holding_gpus
from tenex._host_arithmetic import default_host_arithmetic
from tenex._pairwise_sum import pairwise_moments
from tenex._pairwise_sum import pairwise_sum


class InferenceMethod(ABC):
    """Abstract base class for link inference algorithms."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name for this method (e.g., 'fdr', 'clr', 'point')."""

    @abstractmethod
    def infer(
        self,
        te_matrix: np.ndarray,
        variable_names: np.ndarray,
        device: torch.device,
        **kwargs,
    ) -> GRN | tuple[GRN, GRN]:
        """
        Run link inference on a TE matrix.

        Parameters
        ----------
        te_matrix      : (n, n) float32 — pairwise TE matrix.
        variable_names : (n,) str array.
        device         : torch device.
        **kwargs       : method-specific parameters (fdr, top_k, etc.)

        Returns
        -------
        GRN or (GRN, trimmed_GRN)
        """


# Shared utilities
def _name_kind(value):
    """The kind of a variable name ('str', 'bytes', 'bool', 'int' or 'float'), or None for anything else."""
    if isinstance(value, (bool, np.bool_)):
        return 'bool'
    if isinstance(value, str):
        return 'str'
    if isinstance(value, bytes):
        return 'bytes'
    if isinstance(value, (int, np.integer)):
        return 'int'
    if isinstance(value, (float, np.floating)):
        return 'float'
    return None


def _nested(value) -> bool:
    """True for a list, a tuple or an array (an item that would add a dimension)."""
    return isinstance(value, (list, tuple, np.ndarray)) or (hasattr(value, '__array__') and not isinstance(
        value, np.generic))


def source_names(sources, variable_names) -> np.ndarray:
    """sources (not None) as a 1-D NumPy array of names in the order given, with the one rule of
    TransferEntropyEngine, NetWeaver, trajectory_grn and the native entries, checked on the items as given (before any
    conversion by NumPy):

    - a set, a mapping, a view of a mapping, an iterator or another object that is neither a sequence nor an array
      raise a TypeError naming sources;
    - an array of more than one dimension and an item that is a list, a tuple or an array (a nested or ragged list)
      raise a ValueError "sources must be 1-D ...";
    - every item has the type of the variable names (a str for str names, a bytes for bytes names, an integer for
      integer names), else a TypeError naming sources and the item (None, a number or a bool among str names, a
      bytes name among str names or a str name among bytes names, a set or a dict as an item). Names match
      exactly, with no conversion between str and bytes;
    - an empty list, names that are not variables (up to five listed in the order given, with their count) and a
      repeated name raise a ValueError, in this order.
    """
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import MappingView
    from collections.abc import Set
    from tenex.native import EMPTY_SOURCES_MESSAGE
    if isinstance(sources, (Set, Mapping, MappingView, Iterator)):
        raise TypeError(f"sources must be a list, a tuple or a 1-D array of variable names (or None); got "
                        f"{type(sources).__name__}")
    # the items as given
    if isinstance(sources, (str, bytes, np.generic)) or _name_kind(sources) is not None:
        items = [sources]
    elif isinstance(sources, np.ndarray) or hasattr(sources, '__array__'):
        try:
            array = np.asarray(sources)
        except (TypeError, ValueError, RuntimeError):     # for example a tensor on a GPU
            raise TypeError(f"sources must be a list, a tuple or a 1-D array of variable names (or None); got "
                            f"{type(sources).__name__} that NumPy cannot read") from None
        if array.ndim > 1:
            raise ValueError(f"sources must be 1-D (one variable name for each item); got shape {array.shape}")
        items = np.atleast_1d(array).tolist()
    elif hasattr(sources, '__len__') and hasattr(sources, '__getitem__'):
        items = [sources[i] for i in range(len(sources))]
    else:
        raise TypeError(f"sources must be a list, a tuple or a 1-D array of variable names (or None); got "
                        f"{type(sources).__name__}")
    for item in items:
        if _nested(item):
            raise ValueError(f"sources must be 1-D (one variable name for each item); got the item {item!r}")
    names = np.asarray(variable_names)
    if names.dtype.kind in 'USbiuf':
        kinds = {'U': {'str'}, 'S': {'bytes'}, 'b': {'bool'}, 'i': {'int'}, 'u': {'int'},
                 'f': {'float'}}[names.dtype.kind]
    else:
        kinds = {_name_kind(name) for name in names.tolist()} - {None}
    for item in items:
        if _name_kind(item) not in kinds:
            raise TypeError(f"sources must hold variable names of the type of variable_names "
                            f"({' or '.join(sorted(kinds))}); got {item!r}")
    if not items:
        raise ValueError(EMPTY_SOURCES_MESSAGE)
    known = set(names.tolist())
    unknown = list(dict.fromkeys(item for item in items if item not in known))
    if unknown:
        count = "1 unknown name" if len(unknown) == 1 else f"{len(unknown)} unknown names"
        if len(unknown) > 5:
            count = f"the first 5 of {count}"
        raise ValueError(f"source names not found in variable_names: {unknown[:5]} ({count})")
    if len(set(items)) != len(items):
        raise ValueError("sources must not contain duplicate names")
    if len({_name_kind(item) for item in items}) > 1:
        return np.array(items, dtype=object)      # names of two types stay as given (no conversion)
    return np.atleast_1d(np.asarray(sources))


def check_sources(variable_names: np.ndarray, sources) -> np.ndarray | None:
    """The source list of every inference method, checked with the rules of TransferEntropyEngine.

    None means all variables and returns None. Otherwise the indices of the sources among the variables are
    returned, in the order of the sorted source names (the row order of the pairs of build_pairs). The list is
    checked by source_names, with its errors.
    """
    if sources is None:
        return None
    given = source_names(sources, variable_names)
    _, src_idx, _ = np.intersect1d(variable_names, given, return_indices=True)
    return src_idx


def build_pairs(variable_names: np.ndarray, sources: np.ndarray | list | None = None) -> np.ndarray:
    """Build directed variable pairs, optionally filtered by source list (checked by check_sources)."""
    n = len(variable_names)
    if sources is not None:
        src_idx = check_sources(variable_names, sources)
        all_idx = np.arange(n)
        src_rep = np.repeat(src_idx, n)
        tgt_rep = np.tile(all_idx, len(src_idx))
        mask = src_rep != tgt_rep
        pairs = np.stack((src_rep[mask], tgt_rep[mask]), axis=1)
    else:
        # int32 throughout (the result type), without int64 temporaries
        pairs = np.empty((n * (n - 1), 2), dtype=np.int32)
        src = np.repeat(np.arange(n, dtype=np.int32), n - 1)
        tgt = np.tile(np.arange(n - 1, dtype=np.int32), n)
        tgt += tgt >= src
        pairs[:, 0] = src
        pairs[:, 1] = tgt
    return pairs


def _source_index(variable_names: np.ndarray, sources) -> np.ndarray | None:
    """Row order of the pairs of build_pairs: None for all pairs, else the source indices (check_sources)."""
    return check_sources(variable_names, sources)


def pair_values(matrix: np.ndarray, src_idx: np.ndarray | None) -> np.ndarray:
    """matrix[pairs[:, 0], pairs[:, 1]] for the pairs of build_pairs, without building the pairs."""
    n = matrix.shape[0]
    if src_idx is None:
        # The off-diagonal entries in row-major order: the n entries that follow each diagonal entry.
        flat = np.ascontiguousarray(matrix).reshape(-1)
        return np.ascontiguousarray(flat[1:].reshape(n - 1, n + 1)[:, :n]).reshape(-1)
    rows = np.asarray(matrix)[src_idx]
    keep = np.ones(rows.shape, dtype=bool)
    keep[np.arange(len(src_idx)), src_idx] = False
    return rows[keep]


def pairs_at(index: np.ndarray, n: int, src_idx: np.ndarray | None) -> np.ndarray:
    """build_pairs(...)[index] (same values and type), without building the pairs."""
    index = np.asarray(index, dtype=np.int64)
    block, rest = np.divmod(index, n - 1)
    src = block if src_idx is None else src_idx[block]
    tgt = rest + (rest >= src)
    out = np.empty((len(index), 2), dtype=np.int32 if src_idx is None else np.asarray(src_idx).dtype)
    out[:, 0] = src
    out[:, 1] = tgt
    return out


def make_grn(variable_names: np.ndarray, pairs: np.ndarray | torch.Tensor, edge_scores: np.ndarray | torch.Tensor) -> GRN:
    """GRN of the pairs and their scores (device-native: GPU tensors stay on GPU).

    ``pairs`` are always ``int64`` ``(n_edges, 2)`` and ``edge_scores`` are
    ``float32`` ``(n_edges,)``. String name arrays ``source`` and ``target``
    are materialized lazily on host when accessed.
    """
    if isinstance(pairs, torch.Tensor):
        p = pairs.detach().to(dtype=torch.int64)
    else:
        arr = np.asarray(pairs)
        p = arr if arr.dtype == np.int64 else arr.astype(np.int64)
    if isinstance(edge_scores, torch.Tensor):
        s = edge_scores.detach().to(dtype=torch.float32)
    else:
        s = np.asarray(edge_scores, dtype=np.float32)
    return GRN._from_pairs(variable_names, p, s)


@default_host_arithmetic()


def bh_fdr_gpu(p_values: torch.Tensor, fdr: float) -> torch.Tensor:
    """Benjamini–Hochberg adjusted p-values of the surrogate tests (float64, on the device of p_values); a pair is
    selected when its adjusted value is below the level (adjusted < fdr, compared in float64). The z-score test
    of the 'fdr' method divides by fl(k / m) instead (_bh_adjusted).

    The p-values are sorted ascending and read as float64, with the ranks k = 1..m and the count m:
    adjusted_k = min(1, (p_k * m) / k), the product first, then the reverse cumulative minimum. A NaN p-value
    sorts after every number, counts in m and gets the adjusted value 1 (it is never selected, as p = 1), so
    the other pairs keep their values. Tied p-values get the same adjusted value.

    On a CUDA device whose available memory does not hold the one sort of every p-value (bh_device_need), the same
    values come from buckets of the p-values (_bh_adjusted_in_buckets): every float64 operation of a value is the
    same and the minimum is exact, so the result is the same bits; it is then a CPU tensor when the m float64
    values do not fit the device either. bh_fdr_select gives the pairs below the level without the adjusted
    values."""
    m = p_values.shape[0]
    if m == 0:
        return p_values.to(torch.float64)
    if p_values.is_cuda:
        from tenex._memory_plan import device_room
        if bh_device_need(m, p_values.device) > device_room(p_values.device):
            return _bh_adjusted_in_buckets(p_values)
        try:
            return _bh_adjusted_one_sort(p_values, m)
        except torch.cuda.OutOfMemoryError:
            # the cached segments of other blocks held what the plan counted as room: the buckets (the same bits)
            release_cache(p_values.device)
            return _bh_adjusted_in_buckets(p_values)
    return _bh_adjusted_one_sort(p_values, m)


def _bh_adjusted_one_sort(pval: torch.Tensor, m: int) -> torch.Tensor:
    """The adjusted values of bh_fdr_gpu from one sort of every p-value."""
    sorted_pval, sort_idx = pval.sort()
    rank = torch.arange(1, m + 1, device=pval.device, dtype=torch.float64)
    adjusted = (sorted_pval.to(torch.float64) * float(m)) / rank
    adjusted = torch.where(torch.isnan(adjusted), torch.ones_like(adjusted), adjusted).clamp(max=1.0)
    adjusted = adjusted.flip(0).cummin(0).values.flip(0)
    result = torch.empty_like(adjusted)
    result[sort_idx] = adjusted
    return result


# The device bytes of the Benjamini-Hochberg steps, from the blocks that their plans hold at one time, packed into the
# segments that the PyTorch caching allocator makes for them (_granules: tenex._memory_plan.reserved_bytes, in the
# granule of tenex._memory_plan). The sort of k values with their int64 indices (torch.sort, a radix sort) holds the
# sorted values and indices, the index sequence it starts from and its temporary storage (the alternate key and index
# buffers and the counters of its passes), which the cache keeps afterwards.
BH_HOST_BYTES = 14          # host bytes of a pair: the float32 copy (4), the float64 result (8), the selection (1 + 1)
_BH_BUCKET_BITS = 16        # buckets of the float32 bits of a count (and of each refinement)
BH_SELECT_LIMIT = None      # None: as many p-values gathered at a time as the device holds; a number: at most these (tests)


def _granules(*sizes, device=None) -> int:
    """The bytes of the new segments that the PyTorch caching allocator reserves for blocks of these sizes allocated
    in the order given and held at one time on ``device`` (tenex._memory_plan.device_reserved_bytes: beside the held
    free blocks of a CUDA device; None, a host plan: from an empty cache)."""
    from tenex._memory_plan import device_reserved_bytes
    return device_reserved_bytes(device, *sizes)


def bh_device_need(m: int, device=None) -> int:
    """Device bytes of bh_fdr_gpu for m p-values besides its input: the blocks alive at its peak, the reverse
    cumulative minimum (the sorted values 4 m, the sort indices 8 m, the ranks 8 m, the adjusted values 8 m, their
    flipped copy 8 m, the minimum values and indices 8 m each), and the temporary storage of the sort kept by the cache
    (_bh_sort_storage). The sort itself holds fewer (the sorted values and indices, the index sequence 8 m and its
    temporary storage)."""
    m = int(m)
    return _granules(4 * m, 8 * m, 8 * m, 8 * m, 8 * m, 8 * m, 8 * m, _bh_sort_storage(m), device=device)


def _bh_sort_storage(k: int) -> int:
    """Bytes of the temporary storage of the radix sort of k float32 values with int64 indices: the alternate key and
    index buffers (4 k + 8 k) and the counters of its passes (a 32-bit count of each of the 256 digits of each of its
    four passes for each tile of 256 entries, at most 16 k), kept by the cache after the sort."""
    k = int(k)
    return 12 * k + 4 * 256 * 4 * (-(-k // 256))


def _bh_entry_blocks(entries: int, device=None) -> int:
    """Device bytes of a chunk of a counting pass over `entries` p-values: the values (4, uploaded from a host
    array), the flags of the candidates and of the tested entries (1 + 1), the order keys (8) and their filtered copy
    (8), shifted twice (8 + 8), and three flags of the comparisons (1 each)."""
    e = int(entries)
    return _granules(4 * e, e, e, 8 * e, 8 * e, 8 * e, 8 * e, e, e, e, device=device)


def _bh_chunk_entries(total: int, available: int, device=None) -> int:
    """The entries of a chunk of a counting pass whose blocks (_bh_entry_blocks, on ``device``) fit `available`
    bytes, at least one entry."""
    from tenex._memory_plan import fitting_items
    return fitting_items(total, lambda entries: (), available,
                         held_of=lambda entries: _bh_entry_blocks(entries, device), device=device)


def _bh_gather_need(count: int, positions: bool, device=None) -> int:
    """Device bytes of `count` gathered p-values sorted with the rule applied: the gathered parts and their joined
    copy (4 + 4, and 8 + 8 for their positions), the sort (sorted values 4, indices 8, the alternate buffers 4 and 8,
    the index sequence 8) and, with positions, their sorted copy (8); then the ranks, the float64 values and their
    reverse cumulative minimum (8 each, the minimum with its indices)."""
    k = int(count)
    sort = _granules(4 * k, 4 * k, 4 * k, 8 * k, 4 * k, 8 * k, 8 * k, device=device)
    if not positions:
        return max(sort, _granules(4 * k, 8 * k, 8 * k, 8 * k, 8 * k, device=device))
    return max(sort + _granules(8 * k, 8 * k, 8 * k, device=device),
               _granules(4 * k, 8 * k, 8 * k, 8 * k, 8 * k, 8 * k, 8 * k, 8 * k, device=device))


def _bh_gather_limit(available: int, positions: bool, device=None) -> int:
    """The p-values gathered at a time whose blocks (_bh_gather_need) fit `available` bytes (BH_SELECT_LIMIT when
    set, for tests), at least one."""
    if BH_SELECT_LIMIT is not None:
        return max(1, int(BH_SELECT_LIMIT))
    lo, hi = 1, max(1, int(available) // 40)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _bh_gather_need(mid, positions, device) <= available:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _bh_keys(v: torch.Tensor) -> torch.Tensor:
    """int64 keys in the order of the float32 values (not NaN): the bits of a non-negative value, minus the bits of
    the magnitude of a negative one (-0.0 and +0.0 have the key 0)."""
    bits = (v + 0.0).view(torch.int32).to(torch.int64)
    return torch.where(bits >= 0, bits, -(bits & 0x7FFFFFFF))


def _bh_value(key: int) -> float:
    """The float32 value of a key of _bh_keys, as a Python float."""
    bits = key if key >= 0 else ((-key) | 0x80000000)
    return float(np.array([bits], dtype=np.uint32).view(np.float32)[0])


_BH_PASSES = [0]            # passes over the chunks of the p-values made by _bh_adjusted_in_buckets (read by tests)


def _bh_adjusted_in_buckets(pval: torch.Tensor) -> torch.Tensor:
    """bh_fdr_gpu of a CUDA tensor without the sort of every p-value: the non-NaN p-values are counted in buckets of
    their order keys (_bh_keys, in chunks planned from the available device memory), which gives the rank of the
    first value of each bucket. From the top bucket down, the values of the buckets that fit the device (a bucket
    that alone does not fit is counted again in finer buckets) are gathered with their positions and sorted,
    a_k = min(1, (p_(k) m) / k) is formed with their ranks, and its reverse cumulative minimum, carried from the
    buckets above, is written at their positions. A bucket of one value gives every entry the value of its last
    rank (a_k does not grow with k among tied values). A NaN p-value gets 1. The result is on the device of pval
    when its m float64 values fit there with the smallest gather, else on the host."""
    from tenex._memory_plan import device_room
    device = pval.device
    flat = pval.reshape(-1)
    m = int(flat.numel())
    on_device = _granules(8 * m, device=device) + _bh_gather_need(1, True, device) <= device_room(device)
    result_device = device if on_device else torch.device('cpu')
    result = torch.empty(m, dtype=torch.float64, device=result_device)

    def chunks():
        """(start, values, flags of the values that are not NaN) of each chunk of the entries (views of pval)."""
        _BH_PASSES[0] += 1
        step = _bh_chunk_entries(m, device_room(device), device)
        for a in range(0, m, step):
            v = flat[a:a + step]
            yield a, v, ~torch.isnan(v)

    for a, v, valid in chunks():                         # NaN: adjusted 1
        nan = torch.nonzero(~valid).reshape(-1)
        if nan.numel():
            result[(nan + a).to(result_device)] = 1.0
    lo, hi = -0x7F800000, 0x7F800000 + 1                 # the keys of -inf .. +inf

    def histogram(start, end, shift):
        n_buckets = (end - start + (1 << shift) - 1) >> shift
        counts = torch.zeros(n_buckets, dtype=torch.int64, device=device)
        for _, v, valid in chunks():
            keys = _bh_keys(v[valid])
            keys = keys[(keys >= start) & (keys < end)]
            counts += torch.bincount((keys - start) >> shift, minlength=n_buckets)
        return counts.cpu().numpy()

    def gather(start, end):
        values, places = [], []
        for a, v, valid in chunks():
            keys = _bh_keys(v)
            inside = valid & (keys >= start) & (keys < end)
            values.append(v[inside])
            places.append(torch.nonzero(inside).reshape(-1) + a)
            keys = inside = None
        v = torch.cat(values)
        values = None
        place = torch.cat(places)
        places = None
        v, order = v.sort()
        return v, place[order]

    running = [float('inf')]                              # the minimum of a_j over the ranks above

    def fill(start, shift, counts, below):
        before = np.concatenate(([below], below + np.cumsum(counts))).astype(np.int64)
        occupied = np.flatnonzero(counts > 0)
        j = len(occupied) - 1
        if shift == 0 and len(occupied):
            # one value in each bucket: the value of its last rank, the minimum carried from the top bucket down, the
            # same float64 operations; every value of the range written in one pass over the chunks
            table = np.empty(len(counts), dtype=np.float64)
            for j in range(len(occupied) - 1, -1, -1):
                b = int(occupied[j])
                a_last = min(float(np.float64(_bh_value(start + b)) * np.float64(m) / np.float64(before[b + 1])),
                             1.0)
                running[0] = min(a_last, running[0])
                table[b] = running[0]
            table_t = torch.from_numpy(table).to(device)
            end = start + len(counts)
            for a, v, valid in chunks():
                keys = _bh_keys(v)
                inside = torch.nonzero(valid & (keys >= start) & (keys < end)).reshape(-1)
                if inside.numel():
                    result[(inside + a).to(result_device)] = table_t[keys[inside] - start].to(result_device)
                keys = inside = None
            return
        while j >= 0:
            b = int(occupied[j])
            first = start + (b << shift)
            cap = _bh_gather_limit(device_room(device), True, device)
            if counts[b] > cap:
                # finer buckets of the bucket: single values when it spans at most twice the buckets of a count (the
                # top level), so that its values are written in one pass (fill at shift 0) however small the gathers
                sub = 0 if shift <= _BH_BUCKET_BITS + 1 else shift - _BH_BUCKET_BITS
                fill(first, sub, histogram(first, first + (1 << shift), sub), int(before[b]))
                j -= 1
                continue
            g = int(np.searchsorted(before, before[b + 1] - cap, 'left'))      # buckets g .. b hold at most cap
            v, place = gather(start + (g << shift), first + (1 << shift))
            rank = torch.arange(int(before[g]) + 1, int(before[b + 1]) + 1, device=device, dtype=torch.float64)
            adjusted = (v.to(torch.float64) * float(m)) / rank
            v = rank = None
            adjusted = torch.where(torch.isnan(adjusted), torch.ones_like(adjusted), adjusted).clamp(max=1.0)
            adjusted = adjusted.flip(0).cummin(0).values.flip(0).clamp(max=running[0])
            running[0] = float(adjusted[0].item())
            result[place.to(result_device)] = adjusted.to(result_device)
            place = adjusted = None
            j = int(np.searchsorted(occupied, g, 'left')) - 1

    shift = max(0, (hi - lo).bit_length() - _BH_BUCKET_BITS)
    fill(lo, shift, histogram(lo, hi, shift), 0)
    return result


@default_host_arithmetic()


def bh_fdr_select(p_values: np.ndarray, fdr: float, tested: np.ndarray | None = None, device=None) -> np.ndarray:
    """The entries whose Benjamini-Hochberg adjusted p-value of bh_fdr_gpu over the tested entries is below the
    level fdr (adjusted < fdr in float64), as a bool array of the shape of ``p_values`` (False where not tested), without sorting
    every p-value. ``p_values``: a host float32 array; ``tested``: a bool mask of the same shape (None: every entry); the
    count m of bh_fdr_gpu is that of the tested entries, NaN included; fdr in (0, 1]; ``device``: the CUDA device
    of the passes (None: the current one).

    With the sorted p-values p_(1) <= ... <= p_(m) and a_k = min(1, (p_(k) m) / k) in float64, bh_fdr_gpu selects
    the ranks k at or below k* = max{k : a_k < fdr} (its adjusted value is the minimum of a_j over j >= k). a_k
    does not grow with k among tied p-values, so k* is the last rank of its value p*, and the selected entries are
    exactly the tested ones with p <= p*: the same entries for any order of the ties. Only p-values at or below c,
    two float32 steps above fdr, can have a_k < fdr ((p m) / k >= p (1 - 2^-52)^2 for k <= m), and they hold
    the ranks 1, 2, ... in their order. They are counted in buckets of their order keys (_bh_keys: the float32
    bits of a non-negative value); from the top, a bucket that cannot hold k* (its smallest
    value at its largest rank has a_k >= fdr) is passed over, and the p-values of a bucket are gathered and sorted
    with those of the buckets below it as far as they fit, or the bucket is counted again in finer buckets when it
    alone does not fit. Every pass reads the entries in chunks planned from the device memory available
    (tenex._memory_plan.device_room), so no step holds more than one chunk and the gathered p-values."""
    from tenex._memory_plan import device_room
    values = np.asarray(p_values)
    if values.dtype != np.float32:
        raise TypeError(f"p_values must be float32; got {values.dtype}")
    flat = values.reshape(-1)
    mask = None if tested is None else np.asarray(tested, dtype=bool).reshape(-1)
    if mask is not None and mask.shape != flat.shape:
        raise ValueError("tested must have the shape of p_values")
    selected = np.zeros(flat.shape, dtype=bool)
    m = int(flat.size if mask is None else np.count_nonzero(mask))
    if m == 0:
        return selected.reshape(values.shape)
    fdr = float(fdr)
    device = torch.device('cuda', torch.cuda.current_device()) if device is None else torch.device(device)
    top = np.nextafter(np.nextafter(np.float32(fdr), np.float32(np.inf)), np.float32(np.inf))
    top_bits = int(np.asarray(top, dtype=np.float32).view(np.int32))
    top_t = torch.tensor(float(top), dtype=torch.float32, device=device)
    m64 = np.float64(m)

    def chunks(held=0):
        """(start, end, values, candidate mask) of each chunk of the entries on the device."""
        step = _bh_chunk_entries(flat.size, device_room(device) - int(held), device)
        for a in range(0, flat.size, step):
            b = min(flat.size, a + step)
            v = torch.from_numpy(flat[a:b]).to(device)
            keep = v <= top_t                                       # NaN is never a candidate
            if mask is not None:
                keep &= torch.from_numpy(mask[a:b]).to(device)
            yield a, b, v, keep

    def histogram(lo, hi, shift):
        """The candidates with bits in [lo, hi) counted in buckets of 2^shift bit patterns."""
        n_buckets = (hi - lo + (1 << shift) - 1) >> shift
        counts = torch.zeros(n_buckets, dtype=torch.int64, device=device)
        for _, _, v, keep in chunks():
            bits = _bh_keys(v[keep])
            bits = bits[(bits >= lo) & (bits < hi)]
            counts += torch.bincount((bits - lo) >> shift, minlength=n_buckets)
        return counts.cpu().numpy()

    def gather(lo, hi, count):
        """The candidates with bits in [lo, hi), sorted."""
        parts = []
        for _, _, v, keep in chunks(_bh_gather_need(count, False, device)):
            v = v[keep]
            bits = _bh_keys(v)
            parts.append(v[(bits >= lo) & (bits < hi)])
            v = keep = bits = None
        return torch.cat(parts).sort().values

    def limit():
        return _bh_gather_limit(device_room(device), False, device)

    def search(lo, shift, counts, below):
        """(p*, k*) among the candidates with bits from lo on in buckets of 2^shift (``below``: the candidates under
        lo), or None."""
        before = np.concatenate(([below], below + np.cumsum(counts))).astype(np.int64)
        occupied = np.flatnonzero(counts > 0)
        j = len(occupied) - 1
        while j >= 0:
            b = int(occupied[j])
            start = lo + (b << shift)
            smallest = np.float64(_bh_value(start))
            # the a_k of the bucket are at least that of its smallest value at its largest rank
            if not min(1.0, float(smallest * m64 / np.float64(before[b + 1]))) < fdr:
                j -= 1
                continue
            if shift == 0:                                   # one value: k* is the last rank of the value
                return float(smallest), int(before[b + 1])
            cap = limit()
            if counts[b] > cap:
                sub = max(0, shift - _BH_BUCKET_BITS)
                found = search(start, sub, histogram(start, start + (1 << shift), sub), int(before[b]))
                if found is not None:
                    return found
                j -= 1
                continue
            g = int(np.searchsorted(before, before[b + 1] - cap, 'left'))      # buckets g .. b hold at most cap
            v = gather(lo + (g << shift), start + (1 << shift), int(before[b + 1] - before[g]))
            rank = torch.arange(int(before[g]) + 1, int(before[b + 1]) + 1, device=device, dtype=torch.float64)
            ok = torch.nonzero(((v.to(torch.float64) * float(m)) / rank).clamp(max=1.0) < fdr)
            if ok.numel():
                last = int(ok[-1, 0])
                return float(v[last].item()), int(before[g]) + last + 1
            j = int(np.searchsorted(occupied, g, 'left')) - 1
        return None

    lowest = -0x7F800000                                     # the key of -inf (_bh_keys)
    shift = max(0, (top_bits + 1 - lowest).bit_length() - _BH_BUCKET_BITS)
    found = search(lowest, shift, histogram(lowest, top_bits + 1, shift), 0)
    if found is None:
        return selected.reshape(values.shape)
    cut = torch.tensor(found[0], dtype=torch.float32, device=device)
    for a, b, v, keep in chunks():
        selected[a:b] = (keep & (v <= cut)).cpu().numpy()
    return selected.reshape(values.shape)


def _fdr_threshold_device(te: torch.Tensor, pairs: torch.Tensor, fdr: float):
    """(te_cut, pairs_cut) of fdr_threshold_cpu for the values of a CUDA tensor, as tensors on its device: the
    float32 moments are summed on the device in the pairwise order of tenex._pairwise_sum and the p-values and the
    cut are those of SciPy (tenex.inference.fdr._fdr_select_values, which reads the values in place), so they are
    the same on every GPU model and on the CPU."""
    from tenex.inference.fdr import _fdr_select_values
    values = te.reshape(-1).to(torch.float32).contiguous()
    keep = torch.as_tensor(_fdr_select_values(values, fdr, on_device=True), device=te.device, dtype=torch.long)
    del values
    return te[keep], pairs[keep]


_CPU_UPPER_TAIL = []
_SCIPY_FALLBACK_NOTED = set()


def _note_scipy_fallback(where: str) -> None:
    """A RuntimeWarning, once for each of 'cpu' and 'cuda' in a process, that the FDR step converts the z-scores
    with SciPy because the native p-values differ from SciPy here (the selected pairs are the same)."""
    if where in _SCIPY_FALLBACK_NOTED:
        return
    _SCIPY_FALLBACK_NOTED.add(where)
    from tenex._warnings import warn
    warn(
        f"FDR on {where}: the native p-values differ from 1.0 - scipy.stats.norm.cdf(z) in this process (another "
        "C library or SciPy build), so SciPy converts the z-scores; the selected pairs are the same",
        RuntimeWarning)


def _native_bh_cpu():
    """The native CPU extension when its p-values equal 1.0 - scipy.stats.norm.cdf(z) in this process, else None.

    The extension converts float32 z-scores with a port of the ndtr of SciPy that calls the exp of the C library
    (tenex/csrc/fdr_select.h). Before the first use it is compared bit for bit with SciPy on the probe of
    tenex.inference.fdr; any difference (another SciPy build) keeps the SciPy conversion. Decided once."""
    if not _CPU_UPPER_TAIL:
        native = None
        from tenex.kernels._loader import load_compiled
        module = load_compiled('te_cpu')                # the build tag is checked, a missing module is an error
        if hasattr(module, 'bh_select'):
            import scipy.stats
            import torch
            from tenex.inference.fdr import _upper_tail_probe
            z = _upper_tail_probe()
            ref = 1.0 - scipy.stats.norm.cdf(z)
            got = module.upper_tail_pvalues(torch.from_numpy(z)).numpy()
            if np.array_equal(ref.view(np.uint64), got.view(np.uint64)):
                native = module
            else:
                _note_scipy_fallback('cpu')
        _CPU_UPPER_TAIL.append(native)
    return _CPU_UPPER_TAIL[0]


def _bh_cpu(z: np.ndarray, ids, m: int, fdr: float):
    """fdr_select_cpu's Benjamini-Hochberg step on float32 candidates (z-scores, int64 ids or None for the
    positions) in the native CPU extension, or None when it is not available or z is not float32."""
    if z.dtype != np.float32:
        return None
    native = _native_bh_cpu()
    if native is None:
        return None
    import torch
    ids_t = None if ids is None else torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int64))
    selected = native.bh_select(torch.from_numpy(np.ascontiguousarray(z)), ids_t, int(m), float(fdr))[0]
    return selected.numpy()


def _bh_adjusted(small: np.ndarray, m: int) -> np.ndarray:
    """p_k / fl(k / m) in float64 for the ascending p-values p_1..p_K (K <= m) of the Benjamini-Hochberg step of
    the 'fdr' method: the arithmetic of statsmodels.multipletests(method='fdr_bh') that TENET uses (the factor
    k / m of the int64 rank and count rounded first, then the division of the p-value by it), the same as the
    native selection of tenex/csrc/fdr_select.h. The largest k with a value below the level is the cutoff."""
    factors = np.arange(1, len(small) + 1, dtype=np.int64) / np.float64(m)
    return np.asarray(small, dtype=np.float64) / factors


# The z-score of the 'fdr' method takes the float32 moments of the values (te.mean() and te.std() of NumPy 2.3 and
# later: pairwise float32 sums of the whole vector, tenex._pairwise_sum.pairwise_moments, ddof 0) where an error bound
# shows them to be accurate, and float64 moments otherwise (_float64_zscores).
_MOMENTS_TOLERANCE = 2.0 ** -10


def _float32_moments_trusted(count: int, mean, std) -> bool:
    """Whether the float32 mean and standard deviation of the ``count`` tested values (pairwise_moments, or the
    same sums of the native extensions) are within 2^-10 of the exact standard deviation s of the
    values (the mean) and within a factor 1 +- 2^-10 of it (the standard deviation). Then every z-score is within
    t / (1 - t) (1 + |z|), t = 2^-10, of the z-score z of the exact moments before its own float32 rounding: the
    difference is z (s / std - 1) - (mean error) / std, with |s / std - 1| <= t / (1 - t) and
    |mean error| / std <= t s / std <= t / (1 - t).

    The bound, with u = 2^-24, e = 2^-149 and D = 25 + bit_length(count) additions on the path of a value through
    the pairwise sum of the whole vector (at most 25 in a block of 128 values, one for each level above): the
    float32 sum errs by at most gamma(D) sum|x| (gamma(k) = k u / (1 - k u)), and sum|x| / count <=
    sqrt(s^2 + mu^2) for the exact mean mu. The mean is the sum divided in float64 and rounded to float32, so it
    errs by at most delta = (c (sqrt(s^2) + |mean|) + e / 2) / (1 - c) with c = u1 (1 + gamma(D)) + gamma(D),
    u1 = u + 2^-52.
    The sum of the squared deviations about the float32 mean is count (s^2 + delta^2) exactly, and its float32
    evaluation (subtraction, square, pairwise sum) errs by at most gamma(D + 3) relative plus e for each value.
    The division and the square root add u1 and u. These bounds give an interval [s2_low, s2_high] for s^2 from
    std alone. The moments are trusted when s2_low > 0, delta <= 2^-10 sqrt(s2_low) and std lies within a factor
    1 +- 2^-10 of sqrt(s^2) for every s^2 of the interval. Otherwise (squares that overflow, a mean that is large
    against the spread, values that are all equal) they are not. The test takes the same float64 operations on
    every route, so every route decides alike."""
    mean = float(mean)
    std = float(std)
    if not (math.isfinite(mean) and math.isfinite(std)) or std <= 0.0 or count < 1:
        return False
    unit = 2.0 ** -24
    tiny = 2.0 ** -149
    unit1 = unit + 2.0 ** -52
    depth = 25 + int(count).bit_length()
    if not (depth + 3) * unit < 0.5:
        return False
    gamma_sum = depth * unit / (1.0 - depth * unit)
    gamma_squares = (depth + 3) * unit / (1.0 - (depth + 3) * unit)
    c = unit1 * (1.0 + gamma_sum) + gamma_sum
    # the bounds of the float64 quotient (sum of squares) / count from the float32 variance std^2 (rounded)
    low = (std * std / ((1.0 + unit) * (1.0 + unit)) - tiny / 2.0) / (1.0 + unit1)
    high = (std * std / ((1.0 - unit) * (1.0 - unit)) + tiny / 2.0) / (1.0 - unit1)
    s2_high = (high + tiny) / (1.0 - gamma_squares)
    delta = (c * (math.sqrt(s2_high) + abs(mean)) + tiny / 2.0) / (1.0 - c)
    s2_low = (low - tiny) / (1.0 + gamma_squares) - delta * delta
    if not s2_low > 0.0:
        return False
    tolerance = _MOMENTS_TOLERANCE
    s_low = math.sqrt(s2_low)
    return (delta <= tolerance * s_low and std <= (1.0 + tolerance) * s_low
            and std >= (1.0 - tolerance) * math.sqrt(s2_high))


# Values of a block of the float64 sums of _float64_zscores.
_FLOAT64_BLOCK = 1 << 20


def _float64_moments(block_sums, first, count):
    """(pivot, center, scale) of the float64 two-pass moments of _float64_zscores, from ``block_sums(pivot, center,
    squared)``: the float64 pairwise sums (tenex._pairwise_sum.pairwise_sum) of the terms d_i = x_i - pivot (squared:
    (d_i - center)^2) of the blocks of _FLOAT64_BLOCK consecutive values, in block order, and ``first``, the first
    value. The block sums are added in block order, so the moments are the same bits for every route that gives the
    same block sums (NumPy on the host, the native reduction on a GPU), without a copy of the values."""
    pivot = float(np.float64(first))
    total = 0.0
    for value in block_sums(pivot, 0.0, False):
        total += float(value)
    center = total / count
    squares = 0.0
    for value in block_sums(pivot, center, True):
        squares += float(value)
    return pivot, center, math.sqrt(squares / count)


def _host_block_sums(read, count):
    """block_sums of _float64_moments for the values that ``read(start, stop)`` gives as float32 arrays."""
    def block_sums(pivot, center, squared):
        for start in range(0, count, _FLOAT64_BLOCK):
            deviation = read(start, min(start + _FLOAT64_BLOCK, count)).astype(np.float64) - pivot
            if squared:
                deviation = deviation - center
                deviation = deviation * deviation
            yield pairwise_sum(deviation)
    return block_sums


def _host_zscores(values, pivot, center, scale):
    """The float32 z-scores of _float64_zscores for a block of float32 values."""
    return (((values.astype(np.float64) - pivot) - center) / scale).astype(np.float32)


def _float64_zscores(values) -> np.ndarray | None:
    """float32 z-scores of the values (in the order of the pairs of build_pairs) from float64 two-pass moments,
    or None when every value is the same (no spread, no pair selected). The z-score of the 'fdr' method when the
    float32 moments are not trusted (_float32_moments_trusted).

    With the first value x_0 as pivot, d_i = x_i - x_0 in float64, c = (sum of d_i) / m and
    s = sqrt((sum of (d_i - c)^2) / m) (ddof 0); z_i = float32((d_i - c) / s). Each sum adds the float64 pairwise
    sums of blocks of 2^20 consecutive values in the order of the blocks (_float64_moments), so the moments are
    the same bits on every route and host. Equal values give d_i = c = 0 and s = 0 exactly."""
    values = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    count = values.size
    if count == 0:
        return None
    pivot, center, scale = _float64_moments(_host_block_sums(lambda a, b: values[a:b], count), values[0], count)
    if scale == 0.0:
        return None
    z = np.empty(count, dtype=np.float32)
    for start in range(0, count, _FLOAT64_BLOCK):
        z[start:start + _FLOAT64_BLOCK] = _host_zscores(values[start:start + _FLOAT64_BLOCK], pivot, center, scale)
    return z


def _float64_select(values, fdr: float) -> np.ndarray:
    """fdr_select_cpu with the z-scores of _float64_zscores (moments that float32 cannot be trusted with)."""
    values = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    return _float64_select_blocks(lambda start, stop: values[start:stop], values.size, fdr)


def _float64_select_blocks(read, count, fdr: float) -> np.ndarray:
    """_float64_select of the ``count`` values that ``read(start, stop)`` gives block by block (float32 arrays),
    without a copy of them: the moments from the block sums, then the z-scores block by block, of which only the
    candidates above the threshold of _candidate_threshold are kept (every z-score when it gives none)."""
    if count == 0:
        return np.empty(0, dtype=np.int64)
    pivot, center, scale = _float64_moments(_host_block_sums(read, count), read(0, 1)[0], count)
    if scale == 0.0:
        return np.empty(0, dtype=np.int64)
    threshold = _candidate_threshold(fdr)
    scores, positions = [], []
    for start in range(0, count, _FLOAT64_BLOCK):
        z = _host_zscores(read(start, min(start + _FLOAT64_BLOCK, count)), pivot, center, scale)
        if threshold is None:
            scores.append(z)
        else:
            keep = np.flatnonzero(z > threshold)
            scores.append(z[keep])
            positions.append(keep + start)
    z = np.concatenate(scores)
    return _select_candidates(z, None if threshold is None else np.concatenate(positions), count, fdr)


def _pair_value_block(matrix, src_idx, start, stop) -> np.ndarray:
    """pair_values(matrix, src_idx)[start:stop], made from the rows that hold these pairs only."""
    width = matrix.shape[0] - 1
    first, last = start // width, (stop - 1) // width + 1
    rows = np.arange(first, last) if src_idx is None else np.asarray(src_idx)[first:last]
    block = np.asarray(matrix)[rows]
    keep = np.ones(block.shape, dtype=bool)
    keep[np.arange(len(rows)), rows] = False
    return block[keep][start - first * width:stop - first * width]


@default_host_arithmetic()


def fdr_select_cpu(te: np.ndarray, fdr: float) -> np.ndarray:
    """Indices (ascending) of the pairs that fdr_threshold_cpu keeps: z-score, upper-tail normal p-value,
    Benjamini-Hochberg as statsmodels.multipletests(method='fdr_bh'), adjusted p-value below fdr. The z-score
    takes the float32 mean and standard deviation of the values (pairwise_moments: te.mean() and te.std() of NumPy
    2.3 and later, on every NumPy version) when _float32_moments_trusted accepts them, and the float64 moments of
    _float64_zscores otherwise (equal values: no pair).

    The adjusted p-value of the j-th smallest p-value is the minimum over i >= j of p_(i) / (i / m), so a
    pair is kept exactly when its p-value is at most p_(k), k the largest rank with p_(k) / (k / m) < fdr.
    Only p-values below fdr can satisfy that, and they are the smallest ones, so only the pairs above a z
    threshold that is safe for fdr are converted and sorted. The kept set equals the full computation."""
    with np.errstate(over='ignore', invalid='ignore'):      # sums or squares beyond float32: not trusted below
        mean, std = pairwise_moments(te)
    if not _float32_moments_trusted(len(te), mean, std):
        return _float64_select(te, fdr)
    z = (te - mean) / std
    return _zscore_select(z, len(te), fdr)


def _candidate_threshold(fdr: float):
    """The float32 z threshold above which every pair with a p-value below fdr lies (fdr_select_cpu converts only
    the z-scores above it), or None when every z-score is converted: for fdr from 0.5 on, and for fdr of at most
    6.575354440976593e-18 (the largest such float64), where 1 - cdf of the threshold rounds to 0 in float64. Every
    fdr between these two has a threshold."""
    import scipy.stats
    if 0.0 < fdr < 0.5:
        zc = np.float32(scipy.stats.norm.isf(fdr) - 0.25)
        if 1.0 - scipy.stats.norm.cdf(np.float64(zc)) > fdr * 1.01:
            return zc
    return None


def _zscore_select(z: np.ndarray, m: int, fdr: float) -> np.ndarray:
    """The selection of fdr_select_cpu from the z-scores z of the m tested values."""
    zc = _candidate_threshold(fdr)
    if zc is None:
        return _select_candidates(z, None, m, fdr)
    cand = np.flatnonzero(z > zc)
    return _select_candidates(z[cand], cand, m, fdr)


def _select_candidates(z: np.ndarray, cand, m: int, fdr: float) -> np.ndarray:
    """The Benjamini-Hochberg step of fdr_select_cpu on the z-scores of the candidates (their positions ``cand``
    among the m tested values, or None when z holds every z-score)."""
    import scipy.stats
    selected = _bh_cpu(z, cand, m, fdr)
    if selected is not None:
        return selected
    if cand is None:
        cand = np.arange(m, dtype=np.int64)
    pval = 1.0 - scipy.stats.norm.cdf(z)
    del z
    small = np.sort(pval[pval < fdr])
    if len(small) == 0:
        return np.empty(0, dtype=np.int64)
    ok = np.flatnonzero(_bh_adjusted(small, m) < fdr)
    if len(ok) == 0:
        return np.empty(0, dtype=np.int64)
    return cand[pval <= small[ok[-1]]]


@default_host_arithmetic()


def fdr_threshold_cpu(te: np.ndarray, pairs: np.ndarray, fdr: float):
    """z-score → p-value → BH-FDR (the result of scipy/statsmodels on the CPU)."""
    keep = fdr_select_cpu(te, fdr)
    return te[keep], pairs[keep]


def top_links(values: np.ndarray, top_k: int) -> np.ndarray:
    """Positions of the ``top_k`` largest values in decreasing order of value; among equal values (-0.0 equals
    0.0) the earlier position comes first, and NaN counts as the largest value. The selection and the order are
    defined by the values alone, so they are the same on every host and device (top_links_torch); the k-th largest
    value is found by a partition, O(P)."""
    values = np.asarray(values)
    k = min(int(top_k), len(values))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    key = np.where(np.isnan(values), np.inf, values) + 0.0     # NaN largest, -0.0 -> 0.0
    if k < len(key):
        kth = np.partition(key, len(key) - k)[len(key) - k]
        above = np.flatnonzero(key > kth)
        ties = np.flatnonzero(key == kth)[:k - len(above)]
        sel = np.sort(np.concatenate((above, ties)))
    else:
        sel = np.arange(len(key))
    return sel[np.argsort(-key[sel], kind='stable')].astype(np.int64)


def top_links_torch(values: torch.Tensor, top_k: int) -> torch.Tensor:
    """top_links for a floating-point tensor (any device): the same positions in the same order, int64."""
    values = values.reshape(-1)
    k = min(int(top_k), values.numel())
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    key = torch.where(torch.isnan(values), torch.full_like(values, float('inf')), values) + 0.0
    if k < key.numel():
        kth = torch.topk(key, k).values.min()
        above = torch.nonzero(key > kth).reshape(-1)
        ties = torch.nonzero(key == kth).reshape(-1)[:k - above.numel()]
        sel = torch.sort(torch.cat((above, ties))).values
    else:
        sel = torch.arange(key.numel(), device=key.device)
    return sel[torch.sort(key[sel], descending=True, stable=True).indices]

@holding_gpus
def threshold_pairs(te, pairs, device, fdr=0.01, top_k=0, sources=None):
    """Apply top-K or FDR thresholding. Returns (te_cut, pairs_cut) as numpy."""
    if isinstance(te, torch.Tensor):
        if top_k > 0:
            idx = top_links_torch(te, top_k)
            return te[idx].cpu().numpy(), pairs[idx].cpu().numpy()
        else:
            if te.device.type == 'cuda':
                te_c, p_c = _fdr_threshold_device(te, pairs, fdr)
            else:
                te_c, p_c = fdr_threshold_cpu(
                    te.cpu().numpy(), pairs.cpu().numpy(), fdr)
                return te_c, p_c
            return te_c.cpu().numpy(), p_c.cpu().numpy()
    else:
        if top_k > 0:
            idx = top_links(te, top_k)
            return te[idx], pairs[idx]
        else:
            return fdr_threshold_cpu(te, pairs, fdr)


def _cpu_extension():
    """The native CPU extension (tenex._ext.te_cpu) with the pair functions of the FDR thresholding."""
    from tenex.kernels._loader import load_compiled
    module = load_compiled('te_cpu')
    if not hasattr(module, 'pair_candidates'):
        raise RuntimeError("the installed CPU extension tenex._ext.te_cpu has no pair_candidates; rebuild the "
                           "wheel from the current source tree")
    return module


@default_host_arithmetic()


def fdr_select_native_cpu(matrix: np.ndarray, src_idx, fdr: float) -> np.ndarray:
    """fdr_select_cpu(pair_values(matrix, src_idx), fdr) for 0 < fdr < 0.5, with the O(n^2) work in C++.

    The native CPU extension sums the pair values in place with the pairwise
    summation of tenex._pairwise_sum (several threads, the leaves combined in its order)
    and selects the candidates above the z threshold with their float32
    z-scores; the p-values of the candidates and the Benjamini-Hochberg cut
    are those of fdr_select_cpu. The selected indices are the same; the pair
    values are not copied.
    """
    import scipy.stats
    import torch
    native = _cpu_extension()
    n = matrix.shape[0]
    m_t = torch.from_numpy(np.ascontiguousarray(matrix, dtype=np.float32))
    rows = None if src_idx is None else torch.from_numpy(np.ascontiguousarray(src_idx, dtype=np.int64))
    m = (n if src_idx is None else len(src_idx)) * (n - 1)
    n64 = np.float64(m)
    total = np.float32(native.numpy_pairwise_sum_pairs(m_t, rows))
    mean = np.float32(np.float64(total) / n64)
    squares = np.float32(native.numpy_pairwise_sum_pairs(m_t, rows, True, float(mean)))
    std = np.sqrt(np.float32(np.float64(squares) / n64))
    if not _float32_moments_trusted(m, mean, std):
        # the float64 moments, summed block by block from the rows of the matrix (no copy of the pair values)
        return _float64_select_blocks(lambda start, stop: _pair_value_block(matrix, src_idx, start, stop), m, fdr)
    zc = np.float32(scipy.stats.norm.isf(fdr) - 0.25)
    if not 1.0 - scipy.stats.norm.cdf(np.float64(zc)) > fdr * 1.01:
        return fdr_select_cpu(pair_values(matrix, src_idx), fdr)
    cand_t, z_t = native.pair_candidates(m_t, rows, float(mean), float(std), float(zc))
    if _native_bh_cpu() is not None:
        return _native_bh_cpu().bh_select(z_t, cand_t, int(m), float(fdr))[0].numpy()
    cand = cand_t.numpy()
    pval = 1.0 - scipy.stats.norm.cdf(z_t.numpy())
    small = np.sort(pval[pval < fdr])
    if len(small) == 0:
        return np.empty(0, dtype=np.int64)
    ok = np.flatnonzero(_bh_adjusted(small, m) < fdr)
    if len(ok) == 0:
        return np.empty(0, dtype=np.int64)
    return cand[pval <= small[ok[-1]]]


def threshold_matrix(matrix: np.ndarray, variable_names: np.ndarray, sources=None, fdr=0.01, top_k=0):
    """threshold_pairs(matrix[pairs[:, 0], pairs[:, 1]], pairs, cpu, fdr, top_k) with pairs = build_pairs(
    variable_names, sources): the same (values, pairs), without building the n * (n - 1) pairs.

    FDR thresholding (top_k == 0, 0 < fdr < 0.5) of a float32 matrix runs in
    the native CPU extension (fdr_select_native_cpu, the same selection); top_k
    selections, other fdr values and other dtypes use NumPy. FDR thresholding of a
    float32 matrix whose copies of the pair values (and candidates) do not fit
    the available host memory reads the pair values in blocks of rows
    (_fdr_select_rows, the same selection)."""
    n = len(variable_names)
    src_idx = _source_index(variable_names, sources)
    if (top_k == 0 and n > 1 and np.asarray(matrix).dtype == np.float32
            and not _host_selection_fits((n if src_idx is None else len(src_idx)) * (n - 1), fdr)):
        matrix = np.ascontiguousarray(matrix)
        idx = _fdr_select_rows(matrix, src_idx, fdr)
        if idx is not None:
            pairs = pairs_at(idx, n, src_idx)
            return matrix[pairs[:, 0], pairs[:, 1]], pairs
    if top_k == 0 and 0.0 < fdr < 0.5 and n > 1 and np.asarray(matrix).dtype == np.float32:
        matrix = np.ascontiguousarray(matrix)
        idx = fdr_select_native_cpu(matrix, src_idx, fdr)
        pairs = pairs_at(idx, n, src_idx)
        return matrix[pairs[:, 0], pairs[:, 1]], pairs
    values = pair_values(matrix, src_idx)
    if top_k > 0:
        idx = top_links(values, top_k)
    else:
        idx = fdr_select_cpu(values, fdr)
    return values[idx], pairs_at(idx, n, src_idx)


# Host bytes for each tested pair of the FDR selection of threshold_matrix: with fdr below 0.5 the candidates (their
# index, z-score and p-value) of the native CPU selection, at most every pair; from 0.5 on the copy of the pair values,
# the z-scores and the temporaries of their moments and of the p-values of every pair (fdr_select_cpu).
_HOST_CANDIDATE_BYTES = 20
_HOST_SELECTION_BYTES = 40


def _host_selection_fits(count, fdr) -> bool:
    """Whether the FDR selection of threshold_matrix takes its copies of ``count`` pair values in the available host
    memory, with fdr below 0.5 as many candidates as pairs (unknown host memory: it does)."""
    from tenex._memory_plan import host_room
    available = host_room()
    if available is None:
        return True
    return count * (_HOST_CANDIDATE_BYTES if 0.0 < fdr < 0.5 else _HOST_SELECTION_BYTES) <= available


def _fdr_select_rows(matrix, src_idx, fdr) -> np.ndarray:
    """fdr_select_cpu(pair_values(matrix, src_idx), fdr) for a float32 host matrix, reading the pair values in blocks
    of rows: the moments are the native pair sums in place (the float32 moments of pairwise_moments, or the float64
    moments of _float64_moments from the blocks), the z-scores of each block are those of fdr_select_cpu, and the
    Benjamini-Hochberg cutoff and the selection come from the bucketed search over the blocks
    (tenex.inference.fdr._scipy_bh), whose host memory follows the available memory. The selected indices are the
    same. With fdr below 0.5 the candidates are counted first, and None is returned when they fit the available
    host memory (the native selection of threshold_matrix then takes them)."""
    from tenex.inference.fdr import _scipy_bh
    import torch
    native = _cpu_extension()
    n = matrix.shape[0]
    m_t = torch.from_numpy(matrix)
    rows = None if src_idx is None else torch.from_numpy(np.ascontiguousarray(src_idx, dtype=np.int64))
    m = (n if src_idx is None else len(src_idx)) * (n - 1)
    n64 = np.float64(m)

    def read(start, stop):
        return _pair_value_block(matrix, src_idx, start, stop)
    total = np.float32(native.numpy_pairwise_sum_pairs(m_t, rows))
    mean = np.float32(np.float64(total) / n64)
    squares = np.float32(native.numpy_pairwise_sum_pairs(m_t, rows, True, float(mean)))
    std = np.sqrt(np.float32(np.float64(squares) / n64))
    if _float32_moments_trusted(m, mean, std):
        def read_z(start, stop):
            return (read(start, stop) - mean) / std
    else:
        pivot, center, scale = _float64_moments(_host_block_sums(read, m), read(0, 1)[0], m)
        if scale == 0.0:
            return np.empty(0, dtype=np.int64)

        def read_z(start, stop):
            return _host_zscores(read(start, stop), pivot, center, scale)
    threshold = _candidate_threshold(fdr)
    if threshold is not None:
        from tenex._memory_plan import host_room
        from tenex._memory_plan import items
        step = items(m, 4 * _HOST_CANDIDATE_BYTES, host_room())
        candidates = sum(int(np.count_nonzero(read_z(start, min(m, start + step)) > threshold))
                         for start in range(0, m, step))
        available = host_room()
        if available is None or candidates * _HOST_CANDIDATE_BYTES <= available:
            return None
    return np.asarray(_scipy_bh(read_z, m, m, fdr, None, 'cpu', False), dtype=np.int64)


# The methods of NetWeaver.infer
def _make_methods() -> dict:
    from tenex.inference.fdr import FDRMethod
    from tenex.inference.clr import CLRMethod
    from tenex.inference.nd import NDMethod
    from tenex.inference.trace import TRACEMethod
    from tenex.inference.point import POINTMethod
    from tenex.inference.surrogate_testing import SurrogateTestMethod
    return {'fdr': FDRMethod(), 'surrogate_test': SurrogateTestMethod(), 'trace': TRACEMethod(),
            'point': POINTMethod(), 'clr': CLRMethod(), 'nd': NDMethod()}


# The methods of NetWeaver.infer, in the order of NetWeaver.available_methods().
_METHODS: dict[str, InferenceMethod] = _make_methods()


def get_method(name: str) -> InferenceMethod:
    """The method ``name`` of _METHODS; another name raises ValueError naming the methods."""
    if name not in _METHODS:
        raise ValueError(f"Unknown inference method: {name!r}. Available: {', '.join(_METHODS)}")
    return _METHODS[name]


fdr_threshold_gpu = _fdr_threshold_device


from tenex.inference.netweaver import NetWeaver as NetWeaver  # noqa: E402
from tenex.inference.results import (  # noqa: E402
    NetworkResult,
    POINTResult,
    SurrogateResult,
    TRACEResult,
    TrajectoryResult,
)
from tenex.inference.selectors import (  # noqa: E402
    FDR,
    POINT,
    Selector,
    SurrogateTest,
    TRACE,
)

__all__ = [
    "Selector",
    "FDR",
    "SurrogateTest",
    "TRACE",
    "POINT",
    "GRN",
    "NetworkResult",
    "SurrogateResult",
    "TRACEResult",
    "POINTResult",
    "TrajectoryResult",
]
