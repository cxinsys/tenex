"""Surrogate test of the Gaussian transfer entropy (engine.infer_network('surrogate_test', density='gaussian')).

Null hypothesis: the source carries no information about the future of the target beyond the own lags of the target
and the conditions, while every series keeps its own temporal structure. A surrogate of a variable replaces its series,
within each segment, by a window of the segment length taken from the mirrored segment [x, reversed(x)] at a random
offset ('mirror', the default) or by a circular shift ('circular'), and standardizes it again within the segment.
Without conditions every variable is replaced with its own offset (shift_targets): with only
the source shifted the null scale rests on one realization of the target and the source, so it has few degrees of
freedom on smooth series and the test exceeds its level (docs/compute.md). With conditions only the source is
replaced: the target, its own lags and the conditions stay aligned sample by sample, because the conditions (for
example the log total counts) describe each sample of the target. shift_targets=True with conditions shifts the
target and its conditions as one block (each condition read at the offset of the target), the conditions then
being rows of the target block. Lag pairs never cross a segment.

The offset of variable v in segment g of surrogate s is the first output of Philox4x32-10 with the key of surrogate s
at subsequence g * n_vars + v, reduced to the offset range of the segment. The key is the (s + 1)-th output of a
SplitMix64 stream started at the seed (surrogate_key), so seeds that differ by 1 share no surrogate. The seed is an
integer in [-2^63, 2^64 - 1], taken as an unsigned 64-bit value (seed_key).

The TE of a surrogate is the Gaussian TE of compute(density='gaussian') with the series replaced: the same
samples, standardization within segments, centering, conditioning set (own lags, history_step, conditions at t + tau
and t), source lags and the arithmetic of gaussian_te_common.h. Its source x target products run on the GEMM path of
the observed TE (gaussian_te_cuda: the CRT or Ozaki int8 paths, DGEMM, the FP64 emulation, SGEMM or FP16), with the
moduli or slices of gemm_precision. When only the source is shifted, everything that does not depend on the source is
made once for each block of targets and reused by every surrogate: the standardized target rows and their lags, the
moments of the target and of the conditions, and the Cholesky factor of the conditioning set of each target with the
forward solution of its future. With shifted targets these are made for each block and surrogate. With one segment a
shifted series is the series standardized once and read at the shifted positions (the standardization of a window is
an affine map, which leaves the TE unchanged with one segment): on the CRT path its residues take the exponent of the
whole series and the int8 products read them straight from window planes of the series (crt_cross_windows of
gaussian_te_cuda: one period of the shuffle method for each series of a block, no gathered copy for each surrogate;
exact integer sums, the same bits as the residues gathered by gather_residues), and the moments of every surrogate
are range sums of segment trees of the period sequences of the block (made once per block: O(n L) instead of
O(S n L)), so the products and the moments equal those of rows made as float64 and the moments by their definition,
bit for bit (test-only identities). With several segments the same holds for the circular shift (the window of a
segment holds the values of the segment, so its mean and sd are those of the segment): the rows are gathered with the
offset of each segment and the moments are range sums of a segment tree for each segment, added in segment order
(segment_gather_residues; the window products serve one segment). With several segments and
the mirror shift each window is standardized again (the definition there: the series standardized once keeps the
mean and sd of the mirrored window, which inflated the null on smooth segmented series), so the rows are rebuilt for
every surrogate, by two kernels with the arithmetic of target_rows, target_moments and crt_residues (the same bits).

The surrogates read the values that the observed call read (gaussian_te.sparse_handoff, gaussian_te.read_values): the
input, or its float64 copy with the variables far from zero centered or out of the float64 range of the moments scaled
by a power of two (and, with segment_standardize=False, the constant ones read as 0), and the condition rows read by
the same rules.

Sparse sources: a source keeps the route of its observed TE (compute(sparse=...)) for its surrogates with one
segment: the observed call leaves its mask and CSR (gaussian_te.sparse_handoff); the shifted series as it is (it keeps
its zeros), as a CSR made from the nonzeros of the series, against the CSR by sample of the (shifted) targets, in
sparse_cross of gaussian_te_cuda, and with the block shift the conditions at the offset of each target as dense rows.
Every output is one chain over the nonzeros of the source, so the bits do not depend on the units. With several
segments every surrogate takes the GEMM path.

Work is split into units of (a group of sources with all their surrogates) x (a block of targets), dealt to the GPUs
in turn. On the int8 paths every product is an exact integer sum and every other step runs in a fixed order for each
pair, so the results do not depend on the units: they are the same bits on every GPU model and GPU count, and the
units grow with the free memory and the size of the problem. On the other paths the units follow from the problem
sizes only (UNIT_BYTES), so every GEMM shape, and so every bit, is the same on every GPU count of one GPU model; a
device that cannot hold the smallest unit of these shapes is refused with a ValueError before the work. Where memory
is short, the input rows of the sources go to a unit in pieces, the stores of the groups of shifted targets are kept
for passes of groups, the sparse surrogates run in batches with the CSR by variable from the host, and the int8 units
shrink (blocks below 64 targets, parts of a block that does not fit when it starts, units and parts in halves after a
failed allocation): none of these changes a value.

Statistics, as in the histogram surrogate test: the mean and standard deviation of the surrogate TE of each pair
(the sample standard deviation: the squared deviations of the S surrogates divided by S - 1), the effective TE
(observed - mean) and the p-values (float32 on the host: a p-value below the smallest positive float32, 2^-149 or
about 1.4e-45, is stored as that value, never as 0), with
R^2 = 1 - 2^(-2 TE):
  'scaled_chi2' the upper tail of the F distribution with (d, d S) degrees of freedom at
                R^2 / mean(R^2 of the S surrogates): R^2 of a pair without coupling is taken as a scaled chi-square
                variable with d degrees of freedom, and its scale (the effective sample count of the null) is the
                estimate of the S surrogates, which the F tail accounts for (the chi-square tail at d times the
                ratio is its limit for many surrogates); d = 1 for one source lag, and for several lags
                2 mean^2 / variance of the surrogate R^2 within [1, lags] (Satterthwaite) from
                SATTERTHWAITE_MIN_SURROGATES surrogates on, 1 below. run() warns when the
                surrogates are too few for the tested pairs (few_surrogates_notice).
  'pooled'      the observed TE standardized by the mean and sample sd of its own surrogates, against the pool of
                the surrogate values of all pairs of its stratum, each standardized by the other S - 1 surrogates
                of its pair; p = (1 + #pool >= z) / (1 + #pool). A pair above every pool value of its stratum
                gets the p-value of the exponential tail fitted to the largest pool values (at least 250 of them),
                the rule and the arithmetic of the histogram test (surrogate_testing._tail_p_values), at most
                1 / (1 + #pool). Pairs whose surrogates take fewer than min_distinct distinct values or have no
                spread get p = 1.
  'mc'          (1 + #surrogates >= observed) / (1 + S).
Benjamini-Hochberg runs over the tested pairs; an edge has a BH-adjusted p below fdr and a positive effective TE.

'scaled_chi2' takes a Gaussian-theory law for a pair without coupling, which holds in the far tail only while the
index tail_factor(source) x tail_factor(target) / samples is small (tail_factor: max(skewness^2, kurtosis - 3, 0) of
a variable, which bounds the squared skewness and the excess kurtosis of sqrt(samples) x the partial correlation of
two independent variables). A tested pair whose index is above the bound of the p_method (MONTE_CARLO_BOUND: by
default gaussian_te.heavy_tail_bound of the tested pairs at the fdr of the test, recorded in plan['heavy_tail_bound'])
therefore takes the Monte Carlo p-value of its own surrogates, (1 + #surrogates >= observed) / (1 + S), the value of
'mc' for that pair, and a pair at or below the bound keeps the p-value of the p_method. The factors are those of
compute() (gaussian_te.heavy_tail_factors_of): without conditions the factor of every variable is that of its series
(gaussian_te.tail_factor, one pass over the input on the host); with conditions a variable has a factor in the
source role, that of y(t) given the conditions, and one in the target role, that of x(t + tau) given the conditions.
plan['pairs_monte_carlo'] counts the pairs that took the Monte Carlo p-value. 'pooled' and 'mc' do not take the rule.

The pooled null reads the surrogate values twice (statistics, then the pooled counts). They are kept on the devices
when they fit, else in host memory, else recomputed for the second pass (the same values), chosen from the sizes
before the run (run(store_mode=) forces a mode, for the tests). The observed z-scores of the valid pairs are sorted
and located by the pool in ranges of them that the devices hold (one range when they fit, plan['pooled_ranges']), and
the Benjamini-Hochberg step finds its cut from counts of the p-values in chunks when the sort of every tested p-value
does not fit the first device (tenex.inference.bh_fdr_select): the same p-values and edges. The steps on the host
arrays of the pairs run in blocks of rows that the available host memory holds, and a run whose host arrays
(host_need) do not fit the available host memory is refused before any work. A compressed sparse input
(tenex.native.SparseRows, gene rows) is read in blocks of rows, never made dense as a whole (_Input).
"""
from __future__ import annotations

import threading
import time

import numpy as np
import torch

from tenex import gaussian_te
from tenex import gaussian_te_paths
from tenex._memory_plan import blocks_fit
from tenex._memory_plan import counts_call_code
from tenex._memory_plan import fits
from tenex._memory_plan import fitting_items
from tenex._memory_plan import frozen_free_blocks
from tenex._memory_plan import placed_items
from tenex._memory_plan import plan_free_blocks
from tenex._memory_plan import device_reserved_bytes
from tenex._memory_plan import refusal
from tenex._memory_plan import reserved_bytes
from tenex._memory_plan import tensor_items
from tenex.kernels._loader import load_compiled
from tenex.inference.surrogate_testing import _TAIL_CELLS
from tenex.inference.surrogate_testing import _tail_p_values
from tenex._warnings import warn
from tenex._worker_pool import Progress
from tenex._worker_pool import run_threads
from tenex._host_arithmetic import default_host_arithmetic
from tenex._host_arithmetic import device_on_host

SHUFFLE_METHODS = {'mirror': 0, 'circular': 1}
P_METHODS = ('scaled_chi2', 'pooled', 'mc')
CHUNK_SAMPLES = gaussian_te.CHUNK_SAMPLES   # samples of a chunk (at most 131,072: exact int32 sums of the int8 paths)
TARGET_BLOCK = 1024                         # targets of a block at most (a multiple of 64)
TARGET_ROWS_SHARE = 0.4                     # share of the unit bytes the target rows of a block (every chunk) may take
UNIT_BYTES = 5 << 29                        # device bytes of the working set of a unit (2.5 GiB: fits 11 GB GPUs)
# The int8 paths sum exact integers, so their bits do not depend on the units: there the units grow with the free
# memory (fewer passes over the target and source rows): the products of a unit up to INT8_UNIT_MAX bytes, and the
# rows of a block (TARGET_ROWS_SHARE of the bytes of the block) from the memory left on the smallest device by the
# products of a unit, the input kept on the devices and the kept surrogate values, with blocks of up to
# INT8_TARGET_BLOCK targets. 8 GiB: on zebrafish (source only) units of 24 GiB took 21.5 GiB of device memory and
# units of 8 GiB 14.5 GiB (below the 15.8 GiB of the observed TE) at the same time within 3% (4 GiB: 12% more time).
INT8_UNIT_SHARE = None                      # a number (tests): the bytes of a block are this share of the memory left
INT8_BLOCK_MAX = None                       # a number (tests): the bytes of a block at most
INT8_UNIT_MAX = 8 << 30
INT8_UNIT_MIN = 1 << 28                     # products of a unit at least (256 MiB)
UNIT_FACTOR = 8                             # ... and at most this many times the surrogate values and float64 data
# (mESC source only: 2.3 -> 1.2 GiB device peak at the same time; a factor of 2 gave 0.4 GiB for 12% more time)
INT8_TARGET_BLOCK = 4096
# ... and with the size of the problem: at most WORKSPACE_FACTOR times the bytes of the surrogate values of all pairs
# and of the data as float64 (at least UNIT_BYTES), so a small problem does not take the free memory of a shared GPU
WORKSPACE_FACTOR = 8
# The rooms whose int8 plans run() compares (int8_plan): this base times this ratio to a power, at most the room of
# the units. A plan within a room of the ladder fits every larger room, so the units never grow with the room; the
# ratio bounds the room that a plan leaves unused (6 % at 2^(1/12)).
INT8_LADDER_BASE = 1 << 20
INT8_LADDER_RATIO = 2 ** (1 / 12)
# The cost of a plan of the int8 units, which int8_plan and the route of run() take the lowest of: a unit costs
# PLAN_UNIT_RATIO pieces beside its pieces (units x passes of its stores x parts of its exact filter), and the route
# ROUTE_COST pieces, by the compute capability of the device; a device of another capability takes the values of the
# nearest one measured. Quiet rows of the gaussian_surrogate family of the edge gate (median of 5 timed runs):
#   - the ratio ranks every pair of measured plans in the order of their times only between 2 and 4 (at 70 pages
#     56 x 4 parts, 2.15 to 2.19 s, before 32 x 10, 2.48 to 2.54 s, needs it below 4; at 78 pages 28 x 8, 1.7 s,
#     before 56 x 3, 1.97 to 2.6 s, above 2): 3 on the RTX PRO 6000 and on the RTX 2080 Ti;
#   - the route: at equal plans (1 unit x 4 parts at 222 pages) the RTX PRO 6000 took 0.205 s on the host route, 0.198 s
#     with the input kept and 0.186 s with the stores kept too, the RTX 2080 Ti (1 x 3) 1.074, 0.914 and 0.900 s: the
#     differences in pieces of 0.0057 s and of 0.0202 s (the fits of the rows at the ratio 3).
PLAN_UNIT_RATIO = {(12, 0): 3.0, (7, 5): 3.0}
ROUTE_COST = {(12, 0): {'host': 3.3, 'input': 2.1, 'device': 0.0},
              (7, 5): {'host': 8.6, 'input': 0.7, 'device': 0.0}}
# The input (and the rows of the sources) stay on each device when they fit its free memory with the smallest work of
# a unit (UNIT_BYTES and the rows of its block); the surrogate values of the pooled null stay on the devices when they
# fit there besides these, else in host memory when they fit there with the statistics of the pairs (55 bytes a pair
# on the host), else they are made again for the second pass. A number sets the share of the free memory of the
# older rule instead (tests).
DEVICE_STORE_SHARE = None                   # share of the free device memory the kept surrogate values may take
HOST_STORE_SHARE = None                     # share of the available host memory the kept surrogate values may take
RESIDENT_DATA_SHARE = None                  # share of the free device memory the input may take on each device
PAIR_HOST_BYTES = 55                        # host bytes of the statistics of a pair of the pooled null (pair_host_bytes)
# A tested pair keeps the p-value of its p_method while its index tail_factor(source) x tail_factor(target) / samples
# is at or below the bound of the p_method, and takes its Monte Carlo p-value above it (docs/compute.md):
#   'scaled_chi2'  None: gaussian_te.heavy_tail_bound of the tested pairs at the fdr of the test (a number: that
#                  bound, for tests).
MONTE_CARLO_BOUND = {'scaled_chi2': None}
# Several source lags: 'scaled_chi2' estimates the degrees of freedom of a pair from its surrogates (Satterthwaite) from
# this many surrogates on. Fewer surrogates take 1 degree of freedom, the value with the heaviest tail.
SATTERTHWAITE_MIN_SURROGATES = 100

_REQUIRED = ('kernel_stack_growth', 'offsets', 'segment_stats', 'source_rows', 'target_rows', 'condition_rows',
             'row_moments', 'lag_gram',
             'target_moments', 'condition_moments', 'target_factor', 'pair_te', 'pair_statistics', 'pooled_hits',
             'series_exponents', 'series_columns', 'shifted_rows', 'build_trees', 'query_moments', 'gather_residues',
             'shifted_csr', 'target_csr', 'sparse_moments', 'sparse_rows_to_targets', 'segment_exponents',
             'segment_columns', 'segment_shifted_rows', 'segment_gather_residues', 'segment_build_trees',
             'segment_query_moments', 'rebuild_rows', 'rows_residues')
# The work arrays of a step below are made as large as the device memory free at that point holds (free memory and
# blocks that PyTorch holds unused, _room), the whole step when it fits; a number sets a fixed size instead (tests).
# None of them changes a value: each value of a part, a tree, a product or a shifted row is made on its own.
PIECE_BYTES = None                          # float64 bytes of a part of the series converted to residues at once
TREE_BYTES = None                           # bytes of the segment trees of the targets of a block made at once
SPARSE_L2_BYTES = 6 << 20                   # outputs of one sparse product launch (in the L2 cache)
SPARSE_BATCH_BYTES = None                   # products of the surrogates of one sparse call (shifted targets)
SHIFT_CHUNK_VALUES = None                   # values of the shifted rows of a part of the exact filter (surrogates x
                                            # rows x samples) at most: None the work of the device (_work_values), a
                                            # number these values (a part takes one surrogate at least)
EXACT_FILTER_BYTES = None                   # device bytes the exact filter of the surrogate pairs plans with
# The device tensors of a value of the series read at the shifted positions in the exact filter at the peak of the
# gather, in the order of their allocation: the gathered value in the type of the rows and its two residues (int32),
# its position (int64, reduced in place) and the mirrored position of the reflection (int64; the position takes the
# smaller of the two in place). A gathered tensor then takes the block of the mirrored position. _GATHER_BYTES: their
# sum beside the value.
def _gather_tensors(itemsize: int) -> tuple:
    return (int(itemsize), 4, 4, 8, 8)


_GATHER_BYTES = sum(_gather_tensors(0))
SPARSE_LAUNCH_ROWS = 2048                   # source rows of one sparse product launch at least (blocks of the GPU)


# rebuilt shifted rows (several segments, mirror) from two kernels (rows, moments and exponents; residues) instead of
# target_rows, target_moments and crt_residues; the same bits either way (tests)
FUSED_REBUILD = True
REBUILD_MAX_ROWS = 4                        # rows of each target that the rebuild kernel holds at most (kv)


def _room(device) -> int:
    """Bytes free on a CUDA device now: its free memory and the blocks that PyTorch holds there unused, within the
    memory fraction of the process (tenex._memory_plan.device_room_parts), less what a launch of a kernel of the test
    may still add to the stack reservation of the device (tenex._memory_plan.kernel_stack_growth), which the driver
    takes from the free memory only: when the free memory does not hold it, the cached segments go back to the device
    before the room is read (gaussian_te.room_parts). ``device`` without an index: the current device."""
    index = gaussian_te._cuda_index(device)
    return sum(gaussian_te.room_parts(index, _surrogate_launch(index)))


def _surrogate_launch(index: int) -> int:
    """What a launch of a kernel of the test may still add to the stack reservation of CUDA device ``index``: the
    kernels of the surrogate module (its stack groups included: the pair kernel of every unit, the sparse moments) and
    those of the estimator that belong to no stack group (gaussian_te.launch_growth)."""
    return gaussian_te.launch_growth(index, 0, surrogate=-1)


def _call_launch(index: int) -> int:
    """The bytes that a step whose native calls hold a cuBLAS handle (the GEMMs of the units) takes of the free memory
    of CUDA device ``index`` outside the allocator of PyTorch: the handle (gaussian_te.blas_handle_bytes, measured on
    the device) and what a launch of a kernel of the test or of the estimator may still add to the stack reservation."""
    return _surrogate_launch(index) + gaussian_te.blas_handle_bytes(index)


def _call_room(device, shared: bool = True) -> int:
    """The room of a device for a step whose native calls hold a cuBLAS handle (the GEMMs of the units): the free
    memory less the handle and the launch (_call_launch; outside the allocator of PyTorch, so outside a memory fraction
    of the process), with the blocks that PyTorch holds unused, within the memory fraction, the cached segments
    released first when the free memory does not hold the handle and the launch (gaussian_te.room_parts). ``device``
    without an index: the current device; ``shared`` False: the whole room, not the share of a retry."""
    index = gaussian_te._cuda_index(device)
    return sum(gaussian_te.room_parts(index, _call_launch(index), shared=shared))


def _handle_part(device) -> int:
    """The bytes of the cuBLAS handle that _call_room leaves out of the room of ``device`` beyond the launch, at the
    whole room: the whole handle where the free memory binds, none where a memory fraction of the process binds (the
    handle lies outside the allocator). A refusal states its need and its room with it (gaussian_te.smallest_bound)."""
    index = gaussian_te._cuda_index(device)
    launch = _surrogate_launch(index)
    without = sum(gaussian_te.room_parts(index, launch, shared=False))
    return min(gaussian_te.blas_handle_bytes(index), max(0, without - _call_room(index, shared=False)))


def _work_values(device) -> int:
    """Values of a part of the exact filter of the surrogate pairs that give every resident thread of the device 32
    values (multiprocessors x resident threads of each x 32): a bound from the work of one wave of the device, not from
    its memory (a larger part runs no faster). A part still takes no more than the room of the device, so its size
    follows both the work and the memory available."""
    props = torch.cuda.get_device_properties(device)
    return int(props.multi_processor_count) * int(props.max_threads_per_multi_processor) * 32


def _release_cache(device) -> None:
    """After a failed allocation of a step on ``device`` (a native call, whose buffers and kernel local memory come
    from the device, not from the cache of PyTorch): the work of the device done, and its cached segments released
    when it holds one (gaussian_te.release_device_cache: a release empties every device, so a device that caches no
    segment releases nothing). Counted as a recovery of the run (last_plan()['retries'])."""
    _count_retry()
    with torch.cuda.device(device):
        torch.cuda.synchronize()
    gaussian_te.release_device_cache(device)


# The plan of the last run() of each thread (last_plan, for the tests). Its counts (gaussian_te._CallCounts: the
# recoveries and the largest count of pieces of each split step) go with the work to the worker thread of each device.
_RUN = threading.local()
_LAST_PLAN = threading.local()


def _count_retry() -> None:
    """Counts a recovery of the run of this thread (last_plan()['retries'])."""
    gaussian_te._count_retry(_RUN)


def _note_pieces(step: str, pieces: int) -> None:
    """The pieces of a split step of the run of this thread (the largest count of the run: last_plan)."""
    counts = getattr(_RUN, 'counts', None)
    if counts is not None:
        counts.note(step, pieces)


def _start_run() -> None:
    """The start of a run() of this thread: new counts and no route until the run plans one."""
    _RUN.counts = gaussian_te._CallCounts()
    _LAST_PLAN.plan = dict(route=None, counts=_RUN.counts)


def last_plan() -> dict:
    """The plan of the last run() of the calling thread (for the tests), reset at the start of every run: the pieces
    of every split step that ran, 1 for a step in one piece ('units', the groups of sources times the blocks of
    targets of the plan; 'chunks' of the samples; and the largest count of one call of a step: 'target_parts' of a
    block, 'group_passes' of the stores of a block, 'source_pieces' of the input rows of a unit, 'sparse_batches' of
    the surrogates of a sparse unit, 'exact_filter' of a part of the exact filter, 'pooled_ranges' of the queries of
    the pooled null); 'route', where the run keeps the surrogate stores ('store none', 'store device', 'store host' or
    'store recompute') and the input and the source rows ('device' or 'host'); and 'retries', the recoveries of the
    run (every release after a failed allocation, every halving of a unit, a part or a filter step: a run at the
    memory that its plans count has none). Read only, no effect on a run."""
    plan = getattr(_LAST_PLAN, 'plan', None)
    if plan is None:
        return {}
    counts = plan['counts']
    with counts._lock:
        out = dict(counts.pieces)
    if plan.get('route') is not None:
        out['route'] = plan['route']
    if plan.get('cost') is not None:
        out['cost'] = plan['cost']
    out['retries'] = int(counts.retries)
    return out


def plan_unit_ratio(device) -> float:
    """PLAN_UNIT_RATIO of CUDA device ``device``: of its compute capability, else of the nearest one measured (the
    difference of major * 10 + minor, the lower of two at equal distance)."""
    major, minor = torch.cuda.get_device_capability(gaussian_te._cuda_index(device))
    near = min(PLAN_UNIT_RATIO, key=lambda cc: (abs(cc[0] * 10 + cc[1] - (major * 10 + minor)), cc))
    return float(PLAN_UNIT_RATIO[near])


def route_cost(device, resident: bool, stores_on_device: bool) -> float:
    """ROUTE_COST of a route on CUDA device ``device``, of the nearest capability measured (plan_unit_ratio): 'device'
    when the input and the stores stay on the device, 'input' when the input does and the stores are in host memory,
    'host' otherwise."""
    major, minor = torch.cuda.get_device_capability(gaussian_te._cuda_index(device))
    near = min(ROUTE_COST, key=lambda cc: (abs(cc[0] * 10 + cc[1] - (major * 10 + minor)), cc))
    name = 'device' if resident and stores_on_device else ('input' if resident else 'host')
    return float(ROUTE_COST[near][name])


def last_ladder():
    """The choice of int8_plan for the last run() of the calling thread (for the tests): 'room' when a room of its
    ladder was taken (ladder_plan: the passes of its stores and the chunks of its exact filter), 'smallest
    room' when none was and the plan of the smallest room ran, None off
    the int8 ladder (another path, or INT8_UNIT_SHARE). Read only."""
    plan = getattr(_LAST_PLAN, 'plan', None)
    return None if plan is None else plan.get('ladder')


def planned_passes():
    """The passes of the stores of a block that the plan of the last run() of the calling thread counted from the
    shapes (int8_plan on a room of its ladder), None when group_passes counts them at run time. Read only."""
    plan = getattr(_LAST_PLAN, 'plan', None)
    return None if plan is None else plan.get('passes')


def planned_filter_parts():
    """The parts of the exact filter that the plan of the last run() of the calling thread took from the shapes
    (int8_plan on a room of its ladder: ceil(S / chunk)), None when the filter sized them at run time. Read only."""
    plan = getattr(_LAST_PLAN, 'plan', None)
    return None if plan is None else plan.get('filter_parts')


def _module():
    """The compiled module of the test (no run-time build: loaded in every mode of the hook kernel_jit, after the check
    of its build tag)."""
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    return load_compiled('gaussian_surrogate_cuda', _REQUIRED)


# ---------------------------------------------------------------- geometry
class Geometry:
    """Samples of the Gaussian TE: in segment g (start a_g, length L_g) the times t = a_g + lead .. a_g + L_g - tau
    - 1, in segment order; chunks of at most CHUNK_SAMPLES samples (equal parts of the whole)."""

    def __init__(self, starts, n_time, tau, history, history_step, lags, chunk_samples=CHUNK_SAMPLES):
        self.starts = np.asarray(starts, dtype=np.int64)
        self.lengths = np.diff(np.append(self.starts, n_time)).astype(np.int64)
        self.tau, self.k, self.d = int(tau), int(history), int(history_step)
        self.lags = tuple(int(v) for v in lags)
        self.lead = gaussian_te.plan_lead(history, history_step, self.lags)
        counts = np.maximum(0, self.lengths - self.lead - self.tau)
        self.cols = np.concatenate([np.arange(a + self.lead, a + self.lead + c, dtype=np.int64)
                                    for a, c in zip(self.starts, counts)]) if counts.sum() else np.zeros(0, np.int64)
        self.segv = np.repeat(np.arange(len(self.starts), dtype=np.int32), counts)
        self.n_samples = int(len(self.cols))
        q = max(1, -(-self.n_samples // chunk_samples))
        edges = [round(i * self.n_samples / q) for i in range(q + 1)]
        self.chunks = [(edges[i], edges[i + 1]) for i in range(q)]
        self.max_chunk = max(b - a for a, b in self.chunks)


def _round_up(v: int, unit: int) -> int:
    return -(-int(v) // unit) * unit


def unit_sizes(rows: int, targets: int, kv: int, nc: int, path: str, n_surrogates: int, l: int,
               target_residues: bool = False) -> tuple:
    """The device tensors of one unit (bytes, in the order of their allocation): the source rows of a chunk, the
    products and their accumulator, the store and the moments of the unit, and the buffers of the GEMM path.
    target_residues: the residue planes of the target rows are those of the block (counted with the block), not made
    by the unit."""
    W = kv * targets
    r16, w16, n16 = _round_up(rows, 16), _round_up(W, 16), _round_up(nc, 16)
    sizes = [rows * nc * 8, rows * W * 8, rows * W * 8, rows // l * targets * 4, rows * 64]
    if path in gaussian_te_paths.PATH_MODULI:
        n_mod = gaussian_te_paths.PATH_MODULI[path]
        sizes += [n_mod * r16 * n16, 0 if target_residues else n_mod * w16 * n16, n_mod * w16 * r16 * 4]
    elif path in gaussian_te_paths.PATH_SLICES:
        sl = gaussian_te_paths.PATH_SLICES[path]
        sizes += [rows * nc * 8, W * nc * 8, sl * r16 * n16, sl * w16 * n16, sl * w16 * r16 * 12]
    elif path in ('sgemm', 'fp16'):
        es = 4 if path == 'sgemm' else 2
        sizes += [r16 * n16 * es, w16 * n16 * es, rows * W * 4]
    return tuple(int(size) for size in sizes)


def unit_memory(rows: int, targets: int, kv: int, nc: int, path: str, n_surrogates: int, l: int,
                target_residues: bool = False) -> tuple:
    """The device tensors of one unit for the memory plans: unit_sizes (the rule of the units, which fixes the GEMM
    shapes) and what a call of the GEMM path also takes, in the order of their allocation: the workspace of the cuBLAS
    FP64 emulation (path 'emulated', gaussian_te.EMULATION_BYTES_PER_VALUE for each value of the two operands, as
    gaussian_te.call_bytes counts it) and the exponents of the Ozaki and CRT paths."""
    sizes = unit_sizes(rows, targets, kv, nc, path, n_surrogates, l, target_residues)
    W = kv * targets
    r16, w16, n16 = _round_up(rows, 16), _round_up(W, 16), _round_up(nc, 16)
    if path == 'emulated':
        sizes += (gaussian_te.EMULATION_BYTES_PER_VALUE * (r16 + w16) * n16,)
    elif path in gaussian_te_paths.PATH_SLICES or path in gaussian_te_paths.PATH_MODULI:
        sizes += ((rows + W) * 4,)
    return tuple(int(size) for size in sizes)


def unit_bytes(rows: int, targets: int, kv: int, nc: int, path: str, n_surrogates: int, l: int,
               target_residues: bool = False) -> int:
    """Device bytes of one unit (the sum of unit_sizes): the rule of the units of plan_units, from the problem sizes
    only."""
    return int(sum(unit_sizes(rows, targets, kv, nc, path, n_surrogates, l, target_residues)))


def plan_units(n_sources: int, n_vars: int, n_surrogates: int, l: int, kv: int, geometry: Geometry, path: str,
               budget: int | None = None, max_block: int | None = None, row_bytes: int = 8,
               shift_targets: bool = False, series_rows: int = 0, target_residues: bool = False,
               unit_budget: int | None = None, source_row_bytes: int = 0, room: int | None = None, device=None):
    """(sources of a group, targets of a block) of units of at most budget bytes (UNIT_BYTES: from the problem
    sizes only). row_bytes: device bytes of a value of the target rows that a block keeps (8 for float64 rows, 16
    for the residue planes of the CRT path). shift_targets: the target rows change with the surrogate, so a call
    holds one surrogate of each source of a group, and the block keeps the stores of all its groups. series_rows:
    rows of the whole series a block keeps besides its target rows (the residue planes of the series of the targets
    when the shifted rows are gathered). target_residues: the block keeps the residues of its target rows (row_bytes
    = moduli), so a unit plus the rows of its block stay within the bytes of a unit. unit_budget (the int8 paths): the
    bytes of the products of a unit at most, apart from the rows of its block (which budget bounds).
    source_row_bytes: device bytes of the input row of a source that a unit uploads (the source rows are not kept on
    the device), counted in a unit on the int8 paths (their bits do not depend on the units). On the int8 paths a
    block takes fewer than 64 targets when the rows of 64 targets exceed their share of budget, and room (the device
    bytes left for the units and the rows of a block) bounds the rows of a block with their float64 rows of a chunk
    before the conversion and their input rows, beside the products of a unit (unit_budget). device: the CUDA device
    of room, or the devices of the run (a list), beside whose held free blocks the tensors of room count
    (tenex._memory_plan.fits)."""
    budget = UNIT_BYTES if budget is None else int(budget)
    tb = min(TARGET_BLOCK if max_block is None else max_block, _round_up(n_vars, 64))
    n_time = int(geometry.lengths.sum())
    while tb > 64 and ((kv * geometry.n_samples + series_rows * n_time) * tb * row_bytes > TARGET_ROWS_SHARE * budget or
                       (shift_targets and n_sources * tb * n_surrogates * 4 > TARGET_ROWS_SHARE * budget)):
        tb -= 64
    int8 = path in gaussian_te_paths.INT8_PATHS
    per_target = (kv * geometry.n_samples + series_rows * n_time) * row_bytes
    if int8 and per_target * tb > TARGET_ROWS_SHARE * budget:
        tb = int(max(1, TARGET_ROWS_SHARE * budget // max(1, per_target)))
    # the tensors of a target of a block on the int8 paths (in the segments of the PyTorch allocator): its rows of
    # every chunk, its float64 rows of a chunk before the conversion, its input row
    peak = (per_target, kv * geometry.max_chunk * 8 if target_residues else 0, 8 * n_time)
    if int8 and room is not None:
        allowed = int(room) - (0 if unit_budget is None else int(unit_budget))
        if not fits(allowed, *(tb * size for size in peak), device=device):
            tb = tensor_items(tb, peak, allowed, device=device)
            tb = tb // 64 * 64 if tb >= 64 else tb
    tb = min(tb, n_vars)
    per_source = l if shift_targets else n_surrogates * l
    kept = (kv * geometry.n_samples + series_rows * n_time) * tb * row_bytes if target_residues else 0
    limit, kept = (budget, kept) if unit_budget is None else (int(unit_budget), 0)
    raw = int(source_row_bytes) if int8 else 0
    group = n_sources
    while group > 1 and unit_bytes(group * per_source, tb, kv, geometry.max_chunk, path, n_surrogates, l,
                                   target_residues) + group * raw + kept > limit:
        group = -(-group // 2)
    if int8 and room is not None and shift_targets:
        # the store of a group stays until every surrogate has run: it fits with the products of a unit and the rows
        # of its block (the groups then run in passes, block_stores)
        while group > 1 and not fits(int(room), *(tb * size for size in peak), group * raw, group * 4 * tb * n_surrogates,
                                     *unit_sizes(group * per_source, tb, kv, geometry.max_chunk, path, n_surrogates, l,
                                                 target_residues), device=device):
            group = -(-group // 2)
    return group, tb


def _cross(gte, S, TP, path, crt_bits):
    """S TP^T (float64) on the GEMM path."""
    if path in gaussian_te_paths.PATH_MODULI:
        return gte.crt_cross_product(S, TP, gaussian_te_paths.PATH_MODULI[path], crt_bits)
    if path in gaussian_te_paths.PATH_SLICES:
        return gte.ozaki_cross_product(S, TP, gaussian_te_paths.PATH_SLICES[path])
    return gte.blas_cross_product(S, TP, gaussian_te_paths.PATH_CODE[path])


# ---------------------------------------------------------------- stratification
# The pooled null locates the pool of each stratum among the sorted observed z-scores of its valid pairs in ranges of
# these queries that the devices hold: on each device in the second pass the sorted value and the counter of a query
# (8 bytes each), on the first device while a range is sorted its values and the tensors of the sort
# (gaussian_te.stable_sort_sizes of float64 keys). POOLED_QUERIES: None, or at most this many (tests).
POOLED_QUERIES = None


def _pooled_sort_sizes(queries: int) -> tuple:
    """The device tensors of a range of queries of the pooled null while it is sorted: their float64 values and the
    tensors of the sort."""
    return (8 * int(queries),) + gaussian_te.stable_sort_sizes(queries, 8)


def _host_rows_of(n_rows: int, row_bytes: int, held: int = 0) -> int:
    """Rows of a block of row_bytes host bytes each that the available host memory holds now (tenex._memory_plan),
    after ``held`` bytes still to come: at least one, every row when they fit (or when the memory is unknown)."""
    from tenex._memory_plan import host_room
    from tenex._memory_plan import items
    return items(n_rows, max(1, int(row_bytes)), host_room(), held)


def nonzero_fraction(x: np.ndarray, sample_major: bool, rows: np.ndarray | None = None, block: int = 256):
    """Fraction of the samples of each variable that differ from its most frequent value (for scRNA-seq data the
    detection rate: the zeros are the most frequent value). Shifts of the samples leave it unchanged."""
    n = x.shape[1] if sample_major else x.shape[0]
    rows = np.arange(n) if rows is None else np.asarray(rows)
    out = np.empty(len(rows))
    for a in range(0, len(rows), block):
        r = rows[a:a + block]
        v = np.sort(np.asarray(x[:, r].T if sample_major else x[r]), axis=1)
        T = v.shape[1]
        change = np.ones((len(r), T + 1), dtype=bool)
        change[:, 1:T] = v[:, 1:] != v[:, :-1]
        for i in range(len(r)):
            run = np.diff(np.flatnonzero(change[i]))
            out[a + i] = 1.0 - run.max() / T
    return out


def _linear_quantiles(value_at, count: int, q: np.ndarray) -> np.ndarray:
    """np.quantile(values, q) (method 'linear') of ``count`` values from their order statistics: value_at(i) gives the
    i-th smallest values (an array of positions i). The virtual index (count - 1) q, its floor and the next position
    (the last one at or above the end), the weight and the interpolation of numpy (a + (b - a) w, or b - (b - a)
    (1 - w) for w >= 0.5), operation for operation, so the values are those of np.quantile."""
    virtual = (count - 1) * np.asarray(q, dtype=np.float64)
    previous = np.floor(virtual)
    following = previous + 1
    above = virtual >= count - 1
    previous[above] = -1
    following[above] = -1
    below = virtual < 0
    previous[below] = 0
    following[below] = 0
    previous, following = previous.astype(np.intp), following.astype(np.intp)
    gamma = virtual - previous
    a = value_at(np.where(previous < 0, count + previous, previous))
    b = value_at(np.where(following < 0, count + following, following))
    diff = b - a
    out = a + diff * gamma
    late = gamma >= 0.5
    out[late] = (b - diff * (1 - gamma))[late]
    return out


def pair_strata(key_src: np.ndarray, key_tgt: np.ndarray, tested: np.ndarray, n_strata: int) -> np.ndarray:
    """Stratum of every (source, target) pair: quantiles of min(key[source], key[target]) over the tested pairs
    (the rule of the histogram surrogate test). The quantiles are those of np.quantile (method 'linear') of the
    values of the tested pairs, from the counts of each distinct value (a value is one of the keys), and the pairs
    are counted and placed in blocks of rows that the available host memory holds, so no (sources x targets) array
    other than the strata is made."""
    key_src, key_tgt = np.asarray(key_src, dtype=np.float64), np.asarray(key_tgt, dtype=np.float64)
    tested = np.asarray(tested, dtype=bool)
    ns, n = len(key_src), len(key_tgt)
    keys = np.unique(np.concatenate([key_src, key_tgt]))
    rank_src = np.searchsorted(keys, key_src).astype(np.int64)
    rank_tgt = np.searchsorted(keys, key_tgt).astype(np.int64)
    counts = np.zeros(len(keys), dtype=np.int64)
    step = _host_rows_of(ns, 33 * n)                 # the ranks (8), the values (8), the places (16) and a mask
    for a in range(0, ns, step):
        ranks = np.minimum(rank_src[a:a + step, None], rank_tgt[None, :])
        counts += np.bincount(ranks[tested[a:a + step]], minlength=len(keys))
    upto = np.cumsum(counts)
    total = int(upto[-1]) if len(upto) else 0
    if total == 0:
        raise ValueError("pair_strata needs at least one tested pair")
    edges = _linear_quantiles(lambda i: keys[np.searchsorted(upto, i, side='right')], total,
                              np.linspace(0.0, 1.0, n_strata + 1))
    out = np.empty((ns, n), dtype=np.int32)
    for a in range(0, ns, step):
        k = np.minimum(key_src[a:a + step, None], key_tgt[None, :])
        out[a:a + step] = np.clip(np.searchsorted(edges, k, side='right') - 1, 0, n_strata - 1)
    return out


def _is_sparse_rows(data) -> bool:
    from tenex.native import SparseRows
    return isinstance(data, SparseRows)


class _Input:
    """The input of a run read in blocks of rows, without a copy of the whole: a dense array (float32 or float64,
    (variables, T), or (T, variables) when sample_major; other types read as float64) or the compressed gene rows of
    a sparse input (tenex.native.SparseRows, (variables, T)), whose rows are made dense one block at a time (zeros,
    then the entries of the rows: the float32 values of the dense array). ``read``: None, or (conditions, starts,
    segment_standardize, level, key): each block is then the values that gaussian_te.read_values gives for it
    ('values') or its values scaled by the power of two of that function only ('scaled'). Every rule of read_values
    reads the statistics of one row, so a block holds the values of those rows in the copy of the whole input.
    ``wide``: the blocks as float64 (the type of the whole copy when some row of the input changes). Indexing is that
    of the dense array of the layout: x[i], x[a:b] and x[rows] for (variables, T), x[:, i], x[:, a:b] and x[:, rows]
    for (T, variables)."""

    ndim = 2

    def __init__(self, data, sample_major: bool, read=None, wide: bool = False):
        self.data = data
        self.sparse = _is_sparse_rows(data)
        self.sample_major = bool(sample_major) and not self.sparse
        self.read = read
        self.shape = tuple(int(v) for v in data.shape)
        self.n = self.shape[1] if self.sample_major else self.shape[0]
        self.T = self.shape[0] if self.sample_major else self.shape[1]
        self.base = np.dtype(np.float32 if self.sparse or data.dtype == np.float32 else np.float64)
        self.dtype = np.dtype(np.float64) if wide else self.base
        self.itemsize = self.dtype.itemsize
        self.nbytes = self.n * self.T * self.itemsize

    def raw(self, index: np.ndarray) -> np.ndarray:
        """The values of the variables ``index`` (int64) in the layout of the input, C-contiguous, of the type of
        the input (float32 or float64), before read."""
        if self.sparse:
            rows = self.data
            lo, hi = rows.indptr[index], rows.indptr[index + 1]
            counts = hi - lo
            out = np.zeros((len(index), self.T), dtype=np.float32)
            if counts.sum():
                at = np.repeat(lo - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts) + \
                    np.arange(int(counts.sum()), dtype=np.int64)
                out[np.repeat(np.arange(len(index)), counts), rows.indices[at]] = rows.values[at]
            return out
        out = self.data[:, index] if self.sample_major else self.data[index]
        return np.ascontiguousarray(out, dtype=self.base)

    def block(self, index: np.ndarray) -> np.ndarray:
        """raw(index) with ``read`` applied, of the type of the blocks."""
        out = self.raw(index)
        if self.read is not None:
            conditions, starts, standardize, level, key = self.read
            values, _, info = gaussian_te.read_values(out, conditions, starts, standardize, self.sample_major, level)
            out = values if key == 'values' else info['scaled_data']
        return np.ascontiguousarray(out, dtype=self.dtype)

    def __getitem__(self, key):
        if self.sample_major:
            if not (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)):
                raise TypeError("a sample-major input is read by columns: x[:, variables]")
            key = key[1]
        scalar = isinstance(key, (int, np.integer))
        if scalar:
            index = np.array([int(key)], dtype=np.int64)
        elif isinstance(key, slice):
            index = np.arange(self.n, dtype=np.int64)[key]
        else:
            index = np.asarray(key, dtype=np.int64).reshape(-1)
        out = self.block(index)
        if scalar:
            return out[:, 0] if self.sample_major else out[0]
        return out


def _whole_read_fits(x) -> bool:
    """Whether gaussian_te.read_values of the whole dense input fits the available host memory: a float64 copy for
    a type other than float32 and float64 or an array that is not C-contiguous, and two float64 copies (the values
    scaled by a power of two, then centered) when rows change."""
    from tenex._memory_plan import host_room
    available = host_room()
    if available is None:
        return True
    a = np.asarray(x)
    convert = a.dtype not in (np.float32, np.float64) or not a.flags.c_contiguous
    return (2 + int(convert)) * 8 * a.size <= available


def _heavy_tail_factors(data, conditions, g, standardize: bool, sample_major: bool, src: np.ndarray):
    """gaussian_te.heavy_tail_factors_of for the run (a dense array as a whole; an _Input in blocks of rows, each
    factor being that of the series of its own variable: the same values)."""
    kw = dict(tau=g.tau, history=g.k, history_step=g.d, lags=g.lags)
    if not isinstance(data, _Input):
        return gaussian_te.heavy_tail_factors_of(data, conditions, g.starts, standardize, sample_major, src, **kw)
    n = data.n
    factor, target = np.zeros(n), None
    step = _host_rows_of(n, data.T * (data.itemsize + 32))
    for a in range(0, n, step):
        b = min(n, a + step)
        local = src[(src >= a) & (src < b)] - a
        f, t = gaussian_te.heavy_tail_factors_of(data.block(np.arange(a, b, dtype=np.int64)), conditions, g.starts,
                                                 standardize, data.sample_major, local, **kw)
        factor[a:b] = f
        if t is not None:
            target = np.zeros(n) if target is None else target
            target[a:b] = t
    return factor, target


def _reads_counts(p_method: str) -> bool:
    """Whether a run of the p_method reads the count of the surrogates at or above the observed TE of each pair
    ('mc' and the Monte Carlo p-value of the pairs above the bound of MONTE_CARLO_BOUND)."""
    return p_method == 'mc' or p_method in MONTE_CARLO_BOUND


def pair_host_bytes(p_method: str) -> int:
    """Host bytes of a (source, target) pair of run(): the returned mean, std, effective TE, p-value, flags of
    significance and validity (18), the tested flags (1) and the statistics the p_method reads besides them: the
    count of the surrogates at or above the observed TE (4: 'mc', 'scaled_chi2' with its Monte Carlo
    bound), the tail of 'scaled_chi2' (8), and for 'pooled' the z-score, the float64 mean and sum of squares (24),
    the stratum (4) and the place of a valid pair in its stratum (8)."""
    total = 18 + 1
    if _reads_counts(p_method):
        total += 4
    if p_method == 'scaled_chi2':
        total += 8
    if p_method == 'pooled':
        total += 24 + 4 + 8
    return total


def host_need(n_sources: int, n_vars: int, p_method: str) -> int:
    """Host bytes of the statistics and outputs of run() for n_sources x n_vars pairs (pair_host_bytes; the
    observed TE and the kept surrogate values of the pooled null are counted by the caller)."""
    return int(n_sources) * int(n_vars) * pair_host_bytes(p_method)


def check_host(n_sources: int, n_vars: int, p_method: str, extra: int = 0, what: str = 'the surrogate test') -> None:
    """ValueError before any work when the host memory available now (tenex._memory_plan.host_room) cannot hold
    host_need(...) + extra bytes: the outputs and statistics of every pair are host arrays of the call."""
    from tenex._memory_plan import host_room
    available = host_room()
    need = host_need(n_sources, n_vars, p_method) + int(extra)
    if available is not None and need > available:
        raise refusal(
            what, need, available, memory='host',
            detail=f" for the statistics and outputs of its {int(n_sources) * int(n_vars):,} (source, target) pairs "
                   f"({pair_host_bytes(p_method)} bytes a pair"
                   + (f" and {int(extra):,} bytes of (n_vars, n_vars) outputs" if extra else '') + ")",
            suffix="; give fewer sources or variables")


def _permute_rows(array: np.ndarray, inv: np.ndarray) -> None:
    """array[i] = array[inv[i]] for every row i, in place (the cycles of the permutation, one row held aside)."""
    done = np.zeros(len(inv), dtype=bool)
    for start in range(len(inv)):
        if done[start] or inv[start] == start:
            done[start] = True
            continue
        held = array[start].copy()
        i = start
        while True:
            done[i] = True
            j = int(inv[i])
            if j == start:
                array[i] = held
                break
            array[i] = array[j]
            i = j


def _as_input(data, sample_major: bool):
    """The input as the run reads it: a SparseRows as an _Input, any other input as it is."""
    return _Input(data, sample_major) if _is_sparse_rows(data) else data


def _read_input(data, conditions, starts, segment_standardize: bool, sample_major: bool, level: str):
    """gaussian_te.read_values of the input without a copy of the whole (data: a dense array or a SparseRows):
    (values, conditions, scaled values, scaled conditions) as read_values gives them, the values as _Input readers
    that apply the rules to each block of rows. The rules are found in one pass over blocks of rows that the
    available host memory holds."""
    raw = _Input(data, sample_major)
    T = raw.T
    step = _host_rows_of(raw.n, T * (raw.base.itemsize + 32))      # a block, its float64 copies and statistics
    moved = scaled = False
    c, c_scaled = conditions, conditions
    for a in range(0, raw.n, step):
        _, c, info = gaussian_te.read_values(raw.raw(np.arange(a, min(raw.n, a + step), dtype=np.int64)), conditions,
                                             starts, segment_standardize, raw.sample_major, level)
        c_scaled = info['scaled_condition_values']
        moved |= bool(info['scaled_variables'] or info['centered_variables'])
        scaled |= bool(info['scaled_variables'])
    rule = (conditions, starts, segment_standardize, level)
    values = _Input(data, sample_major, (*rule, 'values'), wide=True) if moved else raw
    scaled_values = _Input(data, sample_major, (*rule, 'scaled')) if scaled else raw
    return values, c, scaled_values, c_scaled


# ---------------------------------------------------------------- the run
class _Device:
    """Per-device constants of a run: the geometry, the conditions and their moments, the source rows."""

    def __init__(self, module, index, cond, geometry, src_raw):
        self.index = index
        self.dev = torch.device('cuda', index)
        with torch.cuda.device(self.dev):
            self.seg_start = torch.as_tensor(geometry.starts, device=self.dev)
            self.seg_len = torch.as_tensor(geometry.lengths, device=self.dev)
            self.seg_of = torch.as_tensor(np.repeat(np.arange(len(geometry.starts), dtype=np.int32),
                                                    geometry.lengths), device=self.dev)
            self.lags = torch.as_tensor(np.asarray(geometry.lags, dtype=np.int64), device=self.dev)
            self.cols = [torch.as_tensor(geometry.cols[a:b], device=self.dev) for a, b in geometry.chunks]
            self.segv = [torch.as_tensor(geometry.segv[a:b], device=self.dev) for a, b in geometry.chunks]
            self.m = 0 if cond is None else cond.shape[0]
            mc = 2 * self.m
            if self.m:
                cz = torch.as_tensor(np.ascontiguousarray(cond, dtype=np.float64), device=self.dev)
                self.C = [module.condition_rows(cz, geometry.tau, c) for c in self.cols]
                del cz
                self.cacc = torch.zeros(mc + mc * (mc + 1) // 2, dtype=torch.float64, device=self.dev)
                for C in self.C:
                    module.condition_moments(C, self.cacc)
            else:
                self.C = [torch.zeros(0, dtype=torch.float64, device=self.dev) for _ in self.cols]
                self.cacc = torch.zeros(0, dtype=torch.float64, device=self.dev)
            self.src_raw = None if src_raw is None else src_raw.to(self.dev)
            self.data = None                          # the input on the device when it is resident (run)
            # the conditions (float64 rows, the block shift reads them at the offsets of the targets)
            self.cond = None if cond is None else torch.as_tensor(np.ascontiguousarray(cond, dtype=np.float64),
                                                                  device=self.dev)
            self.C_none = torch.zeros(0, dtype=torch.float64, device=self.dev)
            self.Zc = self.ec = None


def _integer(name: str, value) -> int:
    """value as a Python int: TypeError unless it is an integer (bool, float and str are not)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    return int(value)


def seed_key(seed) -> int:
    """The 64-bit key of a seed as the signed integer the native generator takes: seed is an integer in
    [-2^63, 2^64 - 1] (the range of torch.manual_seed; TypeError for another type, ValueError outside the range), and
    a seed of 2^63 or more has the key of seed - 2^64, the same unsigned 64-bit value."""
    value = _integer('seed', seed)
    if not -2 ** 63 <= value < 2 ** 64:
        raise ValueError(f"seed must be an integer in [-2^63, 2^64 - 1]; got {seed!r}")
    return value - 2 ** 64 if value >= 2 ** 63 else value


def surrogate_key(seed, k: int) -> int:
    """The unsigned 64-bit key of surrogate k (0, 1, ...) of a test with the given seed: the (k + 1)-th output of a
    SplitMix64 stream started at the seed taken as an unsigned 64-bit value (the key of offsets_kernel)."""
    mask = (1 << 64) - 1
    z = (seed_key(seed) + (int(k) + 1) * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def check_settings(settings) -> None:
    """The settings of a test that depend on no data, so that a caller can check them before the observed TE is
    computed: n_surrogates, fdr, seed and, when given, n_strata and min_distinct (TypeError for a wrong type,
    ValueError for a wrong value)."""
    if not 3 <= _integer('n_surrogates', settings['n_surrogates']) <= 1024:
        raise ValueError(f"n_surrogates must be in [3, 1024]; got {settings['n_surrogates']}")
    fdr = settings['fdr']
    if isinstance(fdr, (bool, np.bool_)) or not isinstance(fdr, (int, float, np.integer, np.floating)):
        raise TypeError(f"fdr must be a number; got {fdr!r}")
    if not 0.0 < float(fdr) <= 1.0:
        raise ValueError(f"fdr must lie in (0, 1]; got {fdr!r}")
    seed_key(settings['seed'])
    for name in ('n_strata', 'min_distinct'):
        if name in settings and _integer(name, settings[name]) < 1:
            raise ValueError(f"{name} must be a positive integer; got {settings[name]!r}")


def sum_tail(n_surrogates: int) -> float:
    """P(F(1, S) > S): the 'scaled_chi2' p-value of a pair with one source lag whose observed R^2 equals the sum of
    the R^2 of its S surrogates. F(1, S) is the square of a Student t variable with S degrees of freedom, whose
    density (1 + t^2 / S)^(-(S + 1) / 2) follows the Gaussian up to about t^2 = S and a power of t beyond."""
    from scipy.special import fdtrc
    return float(fdtrc(1.0, float(n_surrogates), float(n_surrogates)))


def few_surrogates_notice(n_surrogates: int, n_pairs: int, fdr: float):
    """The text of the warning of p_method='scaled_chi2' for too few surrogates, or None.

    The Benjamini-Hochberg threshold of a single edge among n_pairs tested pairs is fdr / n_pairs. When
    sum_tail(n_surrogates) is above it, a pair reaches the threshold only with an observed R^2 above the sum of the
    R^2 of all its surrogates: the threshold then lies in the power-law part of the reference, where the p-value
    follows the smallest surrogate values of the pair and the test loses power (docs/compute.md)."""
    if n_pairs < 1:
        return None
    threshold = float(fdr) / float(n_pairs)
    tail = sum_tail(n_surrogates)
    if not tail > threshold:
        return None
    enough = next((s for s in range(int(n_surrogates) + 1, 1025) if not sum_tail(s) > threshold), None)
    advice = (f"n_surrogates >= {enough} brings it below that threshold" if enough is not None else
              "no n_surrogates up to 1024 brings it below that threshold")
    return (f"n_surrogates={int(n_surrogates)} is few for {int(n_pairs):,} tested pairs at fdr={float(fdr):g} with "
            f"p_method='scaled_chi2': a pair whose observed R^2 equals the sum of the R^2 of its "
            f"{int(n_surrogates)} surrogates has p = {tail:.2g}, above the Benjamini-Hochberg threshold of a "
            f"single edge ({threshold:.2g}): an edge then needs an observed R^2 above that sum, and the test "
            f"loses power; {advice}")


def pass_partition(need, held, room: int, device=None) -> list:
    """The passes of the stores of the groups of a block (group_passes): the positions of the groups in passes of
    consecutive groups whose stores and offsets (need: a pair of sizes for each group) fit `room` bytes with the
    tensors `held` beside them, every group in one pass when they all fit, at least one group in a pass. The stores of a
    pass are allocated before the work of its units. One rule for the run and for the plan of a room of the ladder
    (int8_plan), which counts the passes from the shapes. device: the CUDA device of the room, or the devices of the
    run, beside whose held free blocks the stores count (tenex._memory_plan.fits)."""
    if len(need) <= 1:
        return [list(range(len(need)))] if need else []
    if fits(int(room), *(size for sizes in need for size in sizes), *held, device=device):
        return [list(range(len(need)))]
    passes, used = [[]], ()
    for i, sizes in enumerate(need):
        if passes[-1] and not fits(int(room), *used, *sizes, *held, device=device):
            passes.append([])
            used = ()
        passes[-1].append(i)
        used += tuple(sizes)
    return passes


class _Run:
    def __init__(self, inputs, settings, path, devices, observed, budget=None, max_block=None,
                 shift_targets=False, sparse=None, unit_budget=None, source_row_bytes=0, room=None):
        self.module = _module()
        self.gte = gaussian_te._module(True)
        self.inputs = inputs
        self.sample_major = inputs['sample_major']
        self.x = _as_input(inputs['data'], self.sample_major)
        self.src = np.asarray(inputs['src_idx'], dtype=np.int64)
        self.n = self.x.shape[1] if self.sample_major else self.x.shape[0]
        self.T = self.x.shape[0] if self.sample_major else self.x.shape[1]
        self.S = int(settings['n_surrogates'])
        self.seed = seed_key(settings['seed'])
        self.method = SHUFFLE_METHODS[settings['shuffle_method']]
        self.min_distinct = int(settings['min_distinct'])
        self.standardize = bool(inputs['segment_standardize'])
        starts = gaussian_te.segment_starts(inputs['segments'], self.T)
        # the conditions as compute() uses them: float64 rows, standardized within the segments
        cond = None
        if inputs['conditions'] is not None:
            cond = gaussian_te._conditions(inputs['conditions'], self.T)
            if self.standardize:
                cond = gaussian_te._standardize_rows(cond, starts, self.T)
            if cond.shape[0] == 0:
                cond = None
        self.cond = cond
        self.geometry = Geometry(starts, self.T, inputs['tau'], inputs['history'], inputs['history_step'],
                                 gaussian_te.source_lag_tuple(inputs['source_lags']))
        g = self.geometry
        self.k, self.l, self.kv = g.k, len(g.lags), g.k + 1
        # the length of a segment that holds a lag pair (the combination guard of the offsets of several segments)
        self.pair_len = g.lead + g.tau + 1
        self.m = 0 if cond is None else cond.shape[0]
        if g.n_samples <= self.k + 2 * self.m + self.l + 1:
            raise ValueError(f"too few samples for the conditioning set: {g.n_samples} samples, "
                             f"{self.k + 2 * self.m + self.l} regressors")
        self.path = path
        self.crt_bits = (int(self.gte.crt_bits(gaussian_te_paths.PATH_MODULI[path], g.max_chunk))
                         if path in gaussian_te_paths.PATH_MODULI else 0)
        self.devices = list(devices)
        self.observed = observed                                   # (ns, n) float32 host
        self.ns = len(self.src)
        self.budget = UNIT_BYTES if budget is None else int(budget)
        self.unit_budget = unit_budget
        # the CRT path keeps the residues of the target rows of a block for every group of surrogate rows when the
        # GEMM module has the two-step products (the same bits as one call per product)
        self.n_moduli = gaussian_te_paths.PATH_MODULI.get(path, 0)
        self.residues = bool(self.n_moduli)
        self.shift_targets = bool(shift_targets)
        # shifted targets with conditions: the block shift (the conditions read at the offset of each target, so the
        # target, its own lags and the conditions stay aligned); the conditions then join the target rows (kv + 2m
        # rows of each target, a conditioning set of k + 2m rows from the target moments and no separate condition
        # moments)
        self.block_shift = self.shift_targets and self.m > 0
        self.k_eff = self.k + (2 * self.m if self.block_shift else 0)
        self.kv_eff = self.k_eff + 1
        self.mc_eff = 0 if self.shift_targets else 2 * self.m
        # one segment, or the circular shift: the shifted rows are the series standardized once within each
        # segment and read at the shifted positions (with one segment the standardization of a window is an affine
        # map, which leaves the TE unchanged; a circular window holds the values of its segment, so its mean and sd
        # are those of the segment); several segments with the mirror shift: each window standardized again
        # (rebuilt rows; the series standardized once inflates the null on smooth segmented series, docs/compute.md)
        self.gather = self.shift_targets and (len(g.starts) == 1 or self.method == SHUFFLE_METHODS['circular'])
        self.segments = len(g.starts) > 1          # the kernels of several segments (one segment: those of one)
        self.gather_residues = self.gather and self.residues
        # ... and with one segment on the CRT path the products read those rows straight from window planes of the
        # series (crt_cross_windows of gaussian_te_cuda: the same integers as the gathered rows, without the gathered
        # copies), where crt_window_route serves the sources of a group on the device
        self.windows = self.gather_residues and not self.segments and hasattr(self.gte, 'crt_cross_windows')
        self.group, self.tb = plan_units(self.ns, self.n, self.S, self.l, self.kv_eff, g, path, self.budget,
                                         max_block, row_bytes=self.n_moduli if self.residues else 8,
                                         shift_targets=self.shift_targets,
                                         series_rows=1 if self.gather_residues else 0,
                                         target_residues=self.residues, unit_budget=self.unit_budget,
                                         source_row_bytes=source_row_bytes, room=room, device=self.devices)
        # sparse sources (the rule of the observed TE): their surrogates take the sparse products. The sources are
        # ordered dense then sparse (perm: the given order of each), and a group holds one kind only
        self.sparse = sparse if sparse is not None and sparse['mask'].any() and len(g.starts) == 1 else None
        self.perm = None
        n_dense = self.ns
        if self.sparse is not None:
            mask = self.sparse['mask']
            csr = self.sparse['csr']
            by_var = csr['other_ptr'] if csr['sample_major'] else csr['ptr']
            self.var_nnz = np.diff(by_var.numpy())             # nonzeros of each variable (capacities, no wait)
            self.perm = np.concatenate([np.flatnonzero(~mask), np.flatnonzero(mask)])
            self.src = self.src[self.perm]
            self.observed = np.ascontiguousarray(self.observed[self.perm])
            n_dense = int((~mask).sum())
        self.groups = [(a, min(n_dense, a + self.group)) for a in range(0, n_dense, self.group)]
        self.sparse_group = [False] * len(self.groups)
        if self.sparse is not None:
            self.groups += [(a, min(self.ns, a + self.group)) for a in range(n_dense, self.ns, self.group)]
            self.sparse_group += [True] * (len(self.groups) - len(self.sparse_group))
        self.any_dense = not all(self.sparse_group)
        self.dense_group = max([b - a for (a, b), sg in zip(self.groups, self.sparse_group) if not sg], default=0)
        self.blocks = [(a, min(self.n, a + self.tb)) for a in range(0, self.n, self.tb)]
        self.tested = np.ones((self.ns, self.n), dtype=bool)
        self.tested[np.arange(self.ns), self.src] = False
        self.timings = {}
        self._lock = threading.Lock()
        # the input values and conditions as given (the exact test of the pairs with |r| = 1)
        # (gaussian_te.exact_data: a dense array as it is, compressed rows as a row reader of the exact filter)
        self.exact = dict(data=gaussian_te.exact_data(inputs.get('exact_data', inputs['data'])),
                          sample_major=self.sample_major,
                          conditions=inputs.get('exact_conditions', inputs['conditions']))
        self.degenerate_surrogates = 0
        # the degenerate surrogate pairs of the exact test before the stores (finish_marks): (surrogate, source,
        # target) rows
        self.marks = None

    # rows of the input as a (len(rows), T) array of the type of the data on the devices: float64 for float64 data
    # (the values the observed call read), else float32 (a view when the rows are contiguous)
    def host_rows(self, a, b=None, index=None):
        dtype = np.float64 if self.x.dtype == np.float64 else np.float32
        if index is not None:
            r = np.asarray(index)
            return np.ascontiguousarray(self.x[:, r].T if self.sample_major else self.x[r], dtype=dtype)
        if self.sample_major:
            return np.ascontiguousarray(self.x[:, a:b].T, dtype=dtype)
        return np.ascontiguousarray(self.x[a:b], dtype=dtype)

    def upload(self, states, name, index):
        """Sets attribute ``name`` of each device state to a device copy of input rows: the rows of the variables
        ``index`` as (len(index), T) of the type of host_rows, or with index None the whole input in its layout and
        type. A dense input as a whole goes to each device from its array; other rows go in blocks of rows that the
        available host memory holds, into one device tensor for each device (the same values)."""
        x = self.x
        if index is None and isinstance(x, np.ndarray):
            for d in states.values():
                setattr(d, name, torch.from_numpy(np.ascontiguousarray(x)).to(d.dev))
            return
        if index is None:
            shape, dtype, count = x.shape, x.dtype, self.n
        else:
            shape, dtype, count = (len(index), self.T), (np.float64 if x.dtype == np.float64 else np.float32), len(index)
        dtype = torch.from_numpy(np.zeros(0, dtype=dtype)).dtype
        tensors = {dv: torch.empty(shape, dtype=dtype, device=d.dev) for dv, d in states.items()}
        step = _host_rows_of(count, self.T * (8 if dtype == torch.float64 else 4))
        for a in range(0, count, step):
            b = min(count, a + step)
            if index is None:
                block = torch.from_numpy(x.block(np.arange(a, b, dtype=np.int64)))
            else:
                block = torch.from_numpy(self.host_rows(None, index=index[a:b]))
            for t in tensors.values():
                (t[:, a:b] if index is None and self.sample_major else t[a:b]).copy_(block)
            del block
        for dv, d in states.items():
            setattr(d, name, tensors.pop(dv))

    def device_rows(self, d, a, b):
        if d.data is not None:
            rows = d.data[:, a:b].t() if self.sample_major else d.data[a:b]
            return rows.contiguous()
        return torch.from_numpy(self.host_rows(a, b)).to(d.dev)

    def sparse_state(self, d):
        """The CSR by variable of the data (from the host CSR of the observed call: its copy by variable, or the
        transposed copy for samples-first data), the valid samples, the condition values and the target shifts on a
        device, made once. The CSR goes whole to a device when it fits there with the target rows of a block and the
        work of a unit; else it stays on the host (gptr None) and each call takes the rows of its variables
        (variable_csr): the same entries in the same order, so the same values either way."""
        if getattr(d, 'sp', None) is None:
            shape, h = self.sparse['shape'], self.sparse['csr']
            nnz, whole = int(h['nnz']), 'var_ptr' in h or not h['sample_major']
            if self.any_dense:
                held = self.block_sizes(self.tb) + self.unit_tensors(
                    self.group * (1 if self.shift_targets else self.S), self.tb)
            else:                                     # sparse units only: one surrogate of a group at least
                held = max((self.sparse_unit_sizes(a, b, self.tb) for a, b in self.groups), key=sum)
            # the CSR by variable (offsets, indices, values), and its build on the device from the CSR by sample (the
            # offsets of the other order, the rows of each entry, the keys and the order of the stable sort and the
            # other copy)
            need = (8 * (self.n + 1), 4 * nnz, 8 * nnz)
            if not whole:
                need += (8 * (self.T + 1), 4 * nnz, 4 * nnz, 8 * nnz, 4 * nnz, 8 * nnz, 8 * nnz)
            if not fits(_call_room(d.dev), *need, *held, device=d.dev):
                gptr = gidx = gval = None
            elif whole:
                ptr, idx, val = (h['var_ptr'], h['var_idx'], h['var_val']) if 'var_ptr' in h else \
                    (h['ptr'], h['idx'], h['val'])
                gptr, gidx, gval = (ptr.to(d.dev), idx.to(d.dev), val.to(d.dev))
            else:
                c = gaussian_te._sparse_device(h, d.index)
                gptr, gidx, gval = c['gptr'], c['gidx'], c['gval']
                del c
            cb = shape.condition_values() if self.m else np.zeros((0, self.T))
            d.sp = dict(gptr=gptr, gidx=gidx, gval=gval, streamed=gptr is None,
                        valid=torch.from_numpy(shape.valid()).to(d.dev),
                        cb=torch.as_tensor(np.ascontiguousarray(cb, dtype=np.float64), device=d.dev),
                        shifts=torch.tensor(shape.shifts, dtype=torch.int32, device=d.dev))
        return d.sp

    def host_variable_csr(self):
        """The CSR by variable of the data on the host (numpy ptr, idx, val), made once for the streamed CSR: the
        host copy by variable, or for samples-first data the stable transpose of the CSR by sample (the order of the
        device build of gaussian_te._sparse_device)."""
        with self._lock:
            if getattr(self, '_host_csr', None) is None:
                h = self.sparse['csr']
                if 'var_ptr' in h or not h['sample_major']:
                    ptr, idx, val = (h['var_ptr'], h['var_idx'], h['var_val']) if 'var_ptr' in h else \
                        (h['ptr'], h['idx'], h['val'])
                    self._host_csr = (ptr.numpy(), idx.numpy(), val.numpy())
                else:
                    ptr, idx, val = h['ptr'].numpy(), h['idx'].numpy(), h['val'].numpy()
                    order = np.argsort(idx, kind='stable')
                    rows = np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), np.diff(ptr))
                    self._host_csr = (h['other_ptr'].numpy(), rows[order], val[order])
                    del order, rows
            return self._host_csr

    def variable_csr(self, d, variables):
        """(gptr, gidx, gval) on device d of the CSR by variable: the whole CSR of sparse_state, or with a streamed
        CSR the rows of the given variables (numpy, in their order) only, whose row i is variable variables[i]."""
        sp = self.sparse_state(d)
        if not sp['streamed']:
            return sp['gptr'], sp['gidx'], sp['gval']
        hptr, hidx, hval = self.host_variable_csr()
        variables = np.asarray(variables, dtype=np.int64)
        first, counts = hptr[variables], hptr[variables + 1] - hptr[variables]
        ptr = np.zeros(len(variables) + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        at = np.repeat(first - ptr[:-1], counts) + np.arange(int(ptr[-1]), dtype=np.int64)
        return (torch.from_numpy(ptr).to(d.dev), torch.from_numpy(np.ascontiguousarray(hidx[at])).to(d.dev),
                torch.from_numpy(np.ascontiguousarray(hval[at])).to(d.dev))

    def target_csr(self, d, j0, j1, offsets=None):
        """The CSR by sample of the targets j0 .. j1 (shifted by offsets (targets,) in the surrogate mode)."""
        sp = self.sparse_state(d)
        cap = int(self.var_nnz[j0:j1].sum()) * (2 if offsets is not None and self.method == 0 else 1)
        if sp['streamed']:
            gptr, gidx, gval = self.variable_csr(d, np.arange(j0, j1))
            first = 0
        else:
            gptr, gidx, gval, first = sp['gptr'], sp['gidx'], sp['gval'], j0
        tptr, tidx, tval = self.module.target_csr(gptr, gidx, gval, first, j1 - j0, offsets, self.T,
                                                  self.method, cap)
        return dict(tptr=tptr, tidx=tidx, tval=tval)

    def tick(self, name, t0):
        with self._lock:
            self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - t0

    # ---- one block of targets on a device: target rows of every chunk, their moments and factors
    def block(self, d, j0, j1, offsets=None, raw=None):
        """Target rows of every chunk of the targets j0 .. j1, their moments and factors; with offsets (targets x
        segments), the rows of the surrogate series of the targets (shift_targets)."""
        mod, g = self.module, self.geometry
        t0 = time.perf_counter()
        tb = j1 - j0
        raw = self.device_rows(d, j0, j1) if raw is None else raw
        all_rows = torch.arange(tb, dtype=torch.int32, device=d.dev)
        off = offsets
        mean, sd = mod.segment_stats(raw, all_rows, off, d.seg_start, d.seg_len, self.method)
        mc, kw = self.mc_eff, self.kv_eff
        tacc = torch.zeros(tb * (kw + kw * (kw + 1) // 2 + kw * mc), dtype=torch.float64, device=d.dev)
        cstats = []
        if self.block_shift:                       # each condition at the offsets of the targets
            zeros = torch.zeros(tb, dtype=torch.int32, device=d.dev)
            cstats = [mod.segment_stats(d.cond[c:c + 1], zeros, off, d.seg_start, d.seg_len, self.method)
                      for c in range(self.m)]
        TP = []
        fused = FUSED_REBUILD and off is not None and not self.block_shift and self.kv <= REBUILD_MAX_ROWS
        for ci, cols in enumerate(d.cols):
            if fused:                              # rows, moments, exponents in one kernel; residues in another
                rows, expo = mod.rebuild_rows(raw, self.kv, g.tau, g.d, mean, sd, cols, d.segv[ci], self.standardize,
                                              off, d.seg_start, d.seg_len, self.method, tacc)
                if not self.any_dense:
                    rows = None
                elif self.residues:
                    rows = (mod.rows_residues(rows, expo, self.n_moduli, self.crt_bits), expo)
                TP.append(rows)
                continue
            if self.block_shift:
                rows = torch.empty((kw * tb, len(cols)), dtype=torch.float64, device=d.dev)
                mod.target_rows(raw, self.kv, g.tau, g.d, mean, sd, cols, d.segv[ci], self.standardize, off,
                                d.seg_start, d.seg_len, self.method, out=rows)
                for c, (cm, cs) in enumerate(cstats):
                    mod.target_rows(d.cond[c:c + 1], 2, g.tau, g.d, cm, cs, cols, d.segv[ci], self.standardize, off,
                                    d.seg_start, d.seg_len, self.method, out=rows, a_base=self.kv + c, a_step=self.m,
                                    n_targets=tb)
            else:
                rows = mod.target_rows(raw, self.kv, g.tau, g.d, mean, sd, cols, d.segv[ci], self.standardize, off,
                                       d.seg_start, d.seg_len, self.method)
            mod.target_moments(rows, kw, d.C[ci] if mc else d.C_none, tacc)
            if not self.any_dense:
                rows = None
            elif self.residues:                    # the residue planes and row exponents, made once per block
                rows = self.gte.crt_residues(rows, self.n_moduli, self.crt_bits)
            TP.append(rows)
        L, keep, wF, rF = mod.target_factor(tacc, d.cacc if mc else d.C_none, tb, self.k_eff, mc,
                                            float(g.n_samples))
        blk = dict(j0=j0, j1=j1, tb=tb, TP=TP, tacc=tacc, L=L, keep=keep, wF=wF, rF=rF)
        if self.sparse is not None:                # sources as they are; the targets at offsets (one segment)
            if not self.standardize:
                mean, sd = torch.zeros_like(mean), torch.ones_like(sd)
            blk.update(self.target_csr(d, j0, j1, None if off is None else off.reshape(-1).contiguous()),
                       mean=mean.reshape(-1).contiguous(),
                       scale=torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, 1.0), 0.0).reshape(-1).contiguous())
        del raw, mean, sd, off, cstats
        self.tick('targets', t0)
        return blk

    def series_planes(self, d, raw, mean, scale, cond):
        """Residue planes (n_moduli, rows, T) and exponents of the series of gathered rows: the targets ((raw - mean)
        scale, with the mean and scale of each segment) then the conditions (cond), each with the exponent of its
        whole series, converted in parts."""
        mod = self.module
        seg = self.segments
        e = mod.segment_exponents(raw, mean, scale, self.standardize, cond, d.seg_of) if seg else \
            mod.series_exponents(raw, mean, scale, self.standardize, cond)
        n, T = int(e.numel()), self.T
        Z = torch.empty((self.n_moduli, n, T), dtype=torch.int8, device=d.dev)
        # a column of a part: its float64 values and the residues of every modulus (the planes and their copy), in
        # the room left by the work still to come in the block
        piece = self.transient_room(d, raw.shape[0]) if PIECE_BYTES is None else PIECE_BYTES
        width = max(16, tensor_items(self.geometry.max_chunk, (8 * n, self.n_moduli * n, self.n_moduli * n), piece,
                                     device=d.dev))
        for p0 in range(0, T, width):
            w = min(width, T - p0)
            cols = mod.segment_columns(raw, mean, scale, self.standardize, cond, d.seg_of, p0, w) if seg else \
                mod.series_columns(raw, mean, scale, self.standardize, cond, p0, w)
            planes, _ = self.gte.crt_residues(cols, self.n_moduli, self.crt_bits, expo=e)
            Z[:, :, p0:p0 + w] = planes[:, :n, :w]
            del cols, planes
        return Z, e

    def window_planes(self, d, raw, mean, scale, cond):
        """Window planes (n_moduli, rows, crt_window_length(T, method)) and exponents of the series of one segment: the
        residues of series_planes (the targets, then the conditions of the block shift) in columns 0 .. T - 1, then a
        period of the shuffle method and its first columns again (crt_window_fill), from which crt_cross_windows reads
        every shifted row."""
        mod = self.module
        e = mod.series_exponents(raw, mean, scale, self.standardize, cond)
        n, T = int(e.numel()), self.T
        W = torch.empty((self.n_moduli, n, int(self.gte.crt_window_length(T, self.method))), dtype=torch.int8,
                        device=d.dev)
        # a column of a part: its float64 values and the residues of every modulus (the planes and their copy), in
        # the room left by the work still to come in the block
        piece = self.transient_room(d, raw.shape[0]) if PIECE_BYTES is None else PIECE_BYTES
        width = max(16, tensor_items(self.geometry.max_chunk, (8 * n, self.n_moduli * n, self.n_moduli * n), piece,
                                     device=d.dev))
        for p0 in range(0, T, width):
            w = min(width, T - p0)
            cols = mod.series_columns(raw, mean, scale, self.standardize, cond, p0, w)
            planes, _ = self.gte.crt_residues(cols, self.n_moduli, self.crt_bits, expo=e)
            W[:, :, p0:p0 + w] = planes[:, :n, :w]
            del cols, planes
        self.gte.crt_window_fill(W, T, self.method)
        return W, e

    def window_rows(self, tb, expo):
        """The block rows of a target for crt_cross_windows (the rows of gather_residues): the series of row a (-1:
        the target itself; tb + c: condition c) and its position relative to the sample, and the exponent of every
        row a tb + j."""
        g, m = self.geometry, (self.m if self.block_shift else 0)
        series = [-1] * self.kv + [tb + (c if c < m else c - m) for c in range(2 * m)]
        delta = [g.tau] + [-(a - 1) * g.d for a in range(1, self.kv)] + [g.tau if c < m else 0 for c in range(2 * m)]
        of_row = np.concatenate([np.arange(tb) if v < 0 else np.full(tb, v) for v in series]).astype(np.int64)
        return series, delta, expo[torch.as_tensor(of_row, device=expo.device)].contiguous()

    def condition_planes(self, d):
        """Residue planes and exponents of the conditions on a device (the block shift of one segment), made once."""
        if getattr(d, 'Zc', None) is None:
            empty = torch.zeros((0, self.T), dtype=torch.float32, device=d.dev)
            none = torch.zeros(0, dtype=torch.float64, device=d.dev)
            d.Zc, d.ec = self.series_planes(d, empty, none, none, d.cond)
        return d.Zc, d.ec

    def moment_specs(self):
        """The sequences of the moments of a shifted block of one segment (see build_trees of the extension): the specs
        of the trees of each target, those shared by every target (conditions only), and for each moment (the layout
        of target_moments: the sums of the kw rows, then the products of the rows a <= b) its spec, whether shared,
        and the delta of its first row."""
        g, kv = self.geometry, self.kv
        m = self.m if self.block_shift else 0
        kw = kv + 2 * m
        delta = [g.tau] + [-(a - 1) * g.d for a in range(1, kv)] + [g.tau] * m + [0] * m
        series = [(0, 0)] * kv + [(1, c) for c in range(m)] * 2          # (kind, condition): 0 the target, 1 a condition
        target_specs, shared_specs, table = [], [], []

        def index(spec, shared):
            specs = shared_specs if shared else target_specs
            if spec not in specs:
                specs.append(spec)
            return specs.index(spec)
        for a in range(kw):
            shared = series[a][0] == 1
            table.append((index((series[a][0], series[a][1], -1, 0, 0), shared), int(shared), delta[a]))
        for a in range(kw):
            for b in range(a, kw):
                shared = series[a][0] == 1 and series[b][0] == 1
                spec = (series[a][0], series[a][1], series[b][0], series[b][1], delta[b] - delta[a])
                table.append((index(spec, shared), int(shared), delta[a]))
        return target_specs, shared_specs, table

    def shifted_moments_all(self, d, j0, j1, base, target_off):
        """The moments of the targets j0 .. j1 for every surrogate (S, tb, moments) from range sums of segment trees of
        their sequences (one segment), made once for the block."""
        if self.segments:
            return self.shifted_moments_segments(d, j0, j1, base, target_off)
        mod, g = self.module, self.geometry
        tb = j1 - j0
        target_specs, shared_specs, table = self.moment_specs()
        P = (2 if self.method == SHUFFLE_METHODS['mirror'] else 1) * self.T
        cond = d.cond if self.block_shift else d.C_none
        dev = d.dev
        tspec = torch.tensor(target_specs, dtype=torch.int32, device=dev).reshape(-1, 5)
        tab = torch.tensor(table, dtype=torch.int32, device=dev).reshape(-1, 3)
        acc = torch.empty((self.S, tb, len(table)), dtype=torch.float64, device=dev)
        shared = d.C_none
        if shared_specs:
            shared = mod.build_trees(base['raw'], base['mean'], base['scale'], self.standardize, cond, self.method,
                                     torch.tensor(shared_specs, dtype=torch.int32, device=dev), 0, 1, True)
        per_target = max(1, len(target_specs)) * 2 * P * 8
        sub = tensor_items(tb, (per_target,), self.transient_room(d, tb) if TREE_BYTES is None else TREE_BYTES,
                           device=d.dev)
        for a in range(0, tb, sub):
            nt = min(sub, tb - a)
            trees = mod.build_trees(base['raw'], base['mean'], base['scale'], self.standardize, cond, self.method,
                                    tspec, a, nt, False)
            mod.query_moments(trees, shared, tab, len(target_specs), a, nt, target_off, g.lead, g.n_samples, P, acc)
            del trees
        return acc

    def shifted_moments_segments(self, d, j0, j1, base, target_off):
        """shifted_moments_all with several segments: a tree for each (target, sequence, segment) over the period
        sequence of the segment; a moment adds the range sums of its segments in segment order. offsets (S, tb, G)."""
        mod, g = self.module, self.geometry
        tb = j1 - j0
        target_specs, shared_specs, table = self.moment_specs()
        periods = (2 if self.method == SHUFFLE_METHODS['mirror'] else 1) * g.lengths
        Ptot = int(periods.sum())
        cond = d.cond if self.block_shift else d.C_none
        dev = d.dev
        poff = torch.as_tensor(np.concatenate([[0], np.cumsum(periods)[:-1]]).astype(np.int64), device=dev)
        tspec = torch.tensor(target_specs, dtype=torch.int32, device=dev).reshape(-1, 5)
        tab = torch.tensor(table, dtype=torch.int32, device=dev).reshape(-1, 3)
        acc = torch.empty((self.S, tb, len(table)), dtype=torch.float64, device=dev)
        shared = d.C_none
        if shared_specs:
            shared = mod.segment_build_trees(base['raw'], base['mean'], base['scale'], self.standardize, cond,
                                             self.method, torch.tensor(shared_specs, dtype=torch.int32, device=dev), 0,
                                             1, True, d.seg_start, d.seg_len, poff, Ptot)
        per_target = max(1, len(target_specs)) * 2 * Ptot * 8
        sub = tensor_items(tb, (per_target,), self.transient_room(d, tb) if TREE_BYTES is None else TREE_BYTES,
                           device=d.dev)
        for a in range(0, tb, sub):
            nt = min(sub, tb - a)
            trees = mod.segment_build_trees(base['raw'], base['mean'], base['scale'], self.standardize, cond,
                                            self.method, tspec, a, nt, False, d.seg_start, d.seg_len, poff, Ptot)
            mod.segment_query_moments(trees, shared, tab, len(target_specs), a, nt, target_off, g.lead, g.tau,
                                      d.seg_len, poff, Ptot, self.method, acc)
            del trees
        return acc

    def shifted_block(self, d, j0, j1, base, offsets, tacc):
        """The gathered block at the offsets (targets, segments) of one surrogate: rows (or residues) gathered from
        the series, the moments of the surrogate (tacc, from shifted_moments_all), the factors."""
        mod, g = self.module, self.geometry
        t0 = time.perf_counter()
        tb = j1 - j0
        cond = d.cond if self.block_shift else d.C_none
        TP = []
        for ci, cols in enumerate(d.cols):
            if not self.any_dense:
                TP.append(None)
            elif 'W' in base:                         # the rows of the chunk are runs of the window planes
                TP.append(dict(windows=base['W'], offsets=offsets, cols0=int(g.cols[g.chunks[ci][0]]),
                               series=base['series'], delta=base['delta'], expo=base['tp_expo']))
            elif self.segments and self.gather_residues:
                TP.append(mod.segment_gather_residues(base['Zt'], base['et'], base['Zc'], base['ec'], self.kv, g.tau,
                                                      g.d, cols, d.segv[ci], offsets, d.seg_start, d.seg_len,
                                                      self.method))
            elif self.segments:
                TP.append(mod.segment_shifted_rows(base['raw'], base['mean'], base['scale'], self.standardize, cond,
                                                   self.kv, g.tau, g.d, cols, d.segv[ci], offsets, d.seg_start,
                                                   d.seg_len, self.method))
            elif self.gather_residues:
                TP.append(mod.gather_residues(base['Zt'], base['et'], base['Zc'], base['ec'], self.kv, g.tau, g.d,
                                              cols, offsets, self.method))
            else:
                TP.append(mod.shifted_rows(base['raw'], base['mean'], base['scale'], self.standardize, cond, self.kv,
                                           g.tau, g.d, cols, offsets, self.method))
        L, keep, wF, rF = mod.target_factor(tacc, d.C_none, tb, self.k_eff, 0, float(g.n_samples))
        blk = dict(j0=j0, j1=j1, tb=tb, TP=TP, tacc=tacc, L=L, keep=keep, wF=wF, rF=rF)
        if self.sparse is not None:
            blk.update(self.target_csr(d, j0, j1, offsets), mean=base['mean'].reshape(-1).contiguous(),
                       scale=base['scale'].reshape(-1).contiguous(), offsets=offsets)
        self.tick('targets', t0)
        return blk

    def target_part(self, d, j0: int, j1: int) -> int:
        """Targets of a part of the block j0 .. j1: the whole block when its target rows and planes, the work of a
        unit and the store of a group fit the room of the device now; else on the int8 paths (whose bits do not
        depend on the targets of a unit) as many targets as fit, at least one."""
        tb = j1 - j0
        if self.path not in gaussian_te_paths.INT8_PATHS or tb <= 1:
            return tb
        combos = self.dense_group * (1 if self.shift_targets else self.S)
        widest = max(b - a for a, b in self.groups)
        planes = self.n_moduli * int(self.gte.crt_window_length(self.T, self.method)) if self.gather_residues else 0

        def sizes_of(t):
            """The tensors of a part of t targets (its target rows of every chunk, their input rows, float64 rows of
            a chunk and planes), the work of a unit and the store of a group of shifted targets."""
            return self.block_sizes(t) + (t * 4 * self.T, t * 8 * self.kv_eff * self.geometry.max_chunk,
                                          t * planes) + \
                self.unit_tensors(combos, t) + ((4 * self.S * t * widest,) if self.shift_targets else ())
        from tenex._memory_plan import fitting_items
        room = _call_room(d.dev)
        part = fitting_items(tb, sizes_of, room, device=d.dev)
        # (the free parts of the segments held already take tensors that new segments of the room would not, as the
        # allocator places them: at 0.3 of the peak of a test of 400 variables on the RTX PRO 6000 the new segments
        # alone cut the blocks to one target)
        return part if part >= tb else max(part, placed_items(tb, sizes_of, room, plan_free_blocks(d.dev)))

    def block_units(self, d, j0, j1):
        """(group index, i0, i1, a, b, store) of every group of sources against the targets a .. b of the block j0 ..
        j1: the whole block (block_stores) when it fits the room of the device, else on the int8 paths parts of its
        targets (target_part), and a part that runs out of device memory again as two halves for the groups it has
        not given yet. A pair has the same values in any part."""
        part = self.target_part(d, j0, j1)
        _note_pieces('target_parts', -(-(j1 - j0) // part))
        todo = [(a, min(j1, a + part), frozenset()) for a in range(j0, j1, part)]
        while todo:
            a, b, done = todo.pop(0)
            given = set(done)
            try:
                for gi, i0, i1, store in self.block_stores(d, a, b, None if not done else
                                                           [g for g in range(len(self.groups)) if g not in done]):
                    given.add(gi)
                    yield gi, i0, i1, a, b, store
                    del store                 # no reference while the next stores are made
            except Exception as error:  # noqa: BLE001 (re-raised unless it is a failed allocation of an int8 part)
                if self.path not in gaussian_te_paths.INT8_PATHS or b - a < 2 or \
                        not gaussian_te._out_of_memory(error):
                    raise
                _release_cache(d.dev)
                mid = a + (b - a + 1) // 2
                todo[:0] = [(a, mid, frozenset(given)), (mid, b, frozenset(given))]

    def block_stores(self, d, j0, j1, groups=None):
        """(group index, i0, i1, store) of every group of sources (of the group indices groups) against the targets
        j0 .. j1."""
        if not self.shift_targets:
            blk = self.block(d, j0, j1)
            for gi, (i0, i1) in enumerate(self.groups):
                if groups is not None and gi not in groups:
                    continue
                store = self.unit_in_halves(d, blk, i0, i1)
                self.mark_degenerate(d, j0, j1, i0, i1, store)
                yield gi, i0, i1, store
            return
        tb, S, mod = j1 - j0, self.S, self.module
        raw = self.device_rows(d, j0, j1)

        def offsets_of(variables):                    # (surrogate, variable, segment) offsets of every surrogate
            v = torch.as_tensor(np.tile(np.asarray(variables, dtype=np.int64), S), device=d.dev)
            s_ = torch.as_tensor(np.repeat(np.arange(S, dtype=np.int32), len(variables)), device=d.dev)
            return mod.offsets(v, s_, d.seg_len, self.n, self.seed, self.method,
                               self.pair_len).reshape(S, len(variables), -1)
        target_off = offsets_of(np.arange(j0, j1))
        base = None
        if self.gather:                               # one segment: the series of the block, once
            t0 = time.perf_counter()
            rows = torch.arange(tb, dtype=torch.int32, device=d.dev)
            mean, sd = mod.segment_stats(raw, rows, None, d.seg_start, d.seg_len, self.method)
            scale = torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, 1.0), 0.0)     # (x - mean) / sd as a product
            if not self.standardize:
                mean, scale = torch.zeros_like(mean), torch.ones_like(scale)
            base = dict(raw=raw, mean=mean, scale=scale, Zc=d.C_none, ec=d.C_none)
            # the window planes (rows of the period of the shuffle) when they fit with the work of a unit, else the
            # residue planes of the series (the same integers of every shifted row)
            n_series = tb + (self.m if self.block_shift else 0)
            window_bytes = self.n_moduli * n_series * int(self.gte.crt_window_length(self.T, self.method)) \
                if self.windows else 0
            if self.windows and self.any_dense and self.gte.crt_window_route(d.dev.index, self.dense_group * self.l) \
                    and fits(_room(d.dev), window_bytes, *self.unit_tensors(self.dense_group, tb), device=d.dev):
                base['W'], ew = self.window_planes(d, raw, mean, scale, d.cond if self.block_shift else d.C_none)
                base['series'], base['delta'], base['tp_expo'] = self.window_rows(tb, ew)
            elif self.gather_residues and self.any_dense:
                base['Zt'], base['et'] = self.series_planes(d, raw, mean, scale, d.C_none)
                if self.block_shift:
                    base['Zc'], base['ec'] = self.condition_planes(d)
            target_off = (target_off if self.segments else target_off.reshape(S, tb)).contiguous()
            base['tacc'] = self.shifted_moments_all(d, j0, j1, base, target_off)
            self.tick('targets', t0)
        # the stores of the groups of a pass stay until every surrogate of the pass has run: every group in one pass
        # when their stores fit, else passes of consecutive groups (the targets of each surrogate made again for each
        # pass; every value of a unit is the same in any pass)
        passes = self.group_passes(d, j0, j1, groups)
        _note_pieces('group_passes', len(passes))
        for p_index, passed in enumerate(passes):
            stores = {gi: torch.empty((self.groups[gi][1] - self.groups[gi][0]) * tb * S, dtype=torch.float32,
                                      device=d.dev) for gi in passed}
            source_off = {gi: offsets_of(self.src[self.groups[gi][0]:self.groups[gi][1]]) for gi in passed}
            sparse_groups = [gi for gi in passed if self.sparse_group[gi]]
            batch = 1
            if sparse_groups:                         # surrogates of the sparse groups in one call each
                # the products stay while the units of the block run: the room less the bytes of a unit
                batch_bytes = (max(0, _room(d.dev) - int(self.unit_budget or self.budget))
                               if SPARSE_BATCH_BYTES is None else SPARSE_BATCH_BYTES)
                per_surrogate = max((self.sparse_batch_sizes(self.groups[gi][0], self.groups[gi][1], j0, j1)
                                     for gi in sparse_groups), key=sum)
                batch = tensor_items(S, per_surrogate, batch_bytes, device=d.dev)
            pending = []
            for s in range(S):                        # the targets of surrogate s, then every group of the pass at s
                if base is not None:
                    blk = self.shifted_block(d, j0, j1, base, target_off[s], base['tacc'][s].reshape(-1))
                else:
                    blk = self.block(d, j0, j1, offsets=target_off[s], raw=raw)
                for gi in passed:
                    if not self.sparse_group[gi]:
                        i0, i1 = self.groups[gi]
                        self.unit_in_halves(d, blk, i0, i1, surrogates=(s, s + 1), store=stores[gi],
                                            offsets=source_off[gi][s])
                if sparse_groups:
                    blk['TP'] = None                  # the dense rows are not needed by the sparse groups
                    pending.append((s, blk))
                    if len(pending) == batch or s == S - 1:
                        for gi in sparse_groups:
                            i0, i1 = self.groups[gi]
                            self.sparse_batch(d, pending, i0, i1, stores[gi], source_off[gi])
                        pending = []
                del blk
            del source_off
            if p_index == len(passes) - 1:
                del raw, base
            for gi in passed:
                i0, i1 = self.groups[gi]
                self.mark_degenerate(d, j0, j1, i0, i1, stores[gi])
                yield gi, i0, i1, stores[gi]
                stores[gi] = None

    # ---- surrogate pairs with |r| = 1 (gaussian_te_degenerate): TE +inf in the store, by the rule of compute()
    def shifted_series(self, d, variables, rows, s):
        """The surrogate series (len(variables) x T, on the device, in the type of rows) of the input rows of the
        variables (exact values, without standardization): each segment read at the shifted positions of its offset.
        s: the surrogate of every row, or one surrogate for each row."""
        mod, g = self.module, self.geometry
        var_t = torch.as_tensor(np.asarray(variables, dtype=np.int64), device=d.dev)
        if np.ndim(s) == 0:
            surr = torch.full((len(variables),), int(s), dtype=torch.int32, device=d.dev)
        else:
            surr = torch.as_tensor(np.asarray(s, dtype=np.int32), device=d.dev)
        off = mod.offsets(var_t, surr, d.seg_len, self.n, self.seed, self.method,
                          self.pair_len).reshape(len(variables), -1)
        out = torch.empty_like(rows)
        for gi, (a, L) in enumerate(zip(g.starts.tolist(), g.lengths.tolist())):
            u = torch.arange(L, device=d.dev, dtype=torch.int64)
            if self.method == SHUFFLE_METHODS['circular']:
                pos = (u[None, :] + off[:, gi:gi + 1].to(torch.int64)) % L
            else:
                pos = (u[None, :] + off[:, gi:gi + 1].to(torch.int64)) % (2 * L)
                pos = torch.where(pos < L, pos, 2 * L - 1 - pos)
            out[:, a:a + L] = torch.gather(rows[:, a:a + L], 1, pos)
        return out

    # The filter of gaussian_te_degenerate in parts (its rules target_nulls and pair_mask, shared with candidates):
    # the projections of a set of rows are sums over the samples of exact integer products mod each prime, the flags
    # of the samples of each group are running bounds, and every flag and determinant belongs to one row, target or
    # pair, so rows, surrogates, samples, targets and pairs may be taken in any parts: the candidates of a surrogate
    # are those of gaussian_te_degenerate.candidates on its shifted series for every split.

    @staticmethod
    def _project_piece(proj, res: list, deltas: list, c0: int, acc: list) -> None:
        """Adds to acc ([rows x G x len(deltas) x m] int64 for each prime, values below p) the part of the projections
        at each delta that reads the columns c0 .. c0 + P - 1 of the series of the rows, from their residues res (for
        each prime: rows x P, values below p, any integer or float type) and the projection rows of proj
        (gaussian_te_degenerate.Projector). For each segment and prime the projection rows of every delta are placed at
        the columns of their samples (int64), and one kernel of the module adds the product of the residues (as int64)
        and those rows to acc in place mod p (gaussian_te_degenerate._modp_product: exact integer sums, no tensor
        beyond its operands)."""
        from tenex import gaussian_te_degenerate as gd
        smp = proj.samples
        width = int(res[0].shape[1])
        c1 = c0 + width
        nd, m = len(deltas), proj.m
        several = len(proj.groups) > 1                  # one group for each segment, else one group of every segment
        for g in range(len(smp.starts)):
            count = int(smp.counts[g])
            if count == 0:
                continue
            firsts = [int(smp.starts[g]) + smp.lead + int(delta) for delta in deltas]
            lo, hi = max(c0, min(firsts)), min(c1, max(firsts) + count)
            if lo >= hi:
                continue
            gi = g if several else 0
            for pi, p in enumerate(gd.PRIMES):
                placed = torch.zeros((hi - lo, nd * m), dtype=torch.int64, device=proj.device)
                for di, t0 in enumerate(firsts):
                    u0, u1 = max(lo, t0), min(hi, t0 + count)
                    if u0 < u1:
                        k0 = int(smp.offsets[g]) + u0 - t0
                        placed[u0 - lo:u1 - lo, di * m:(di + 1) * m] = proj.R[pi][:, k0:k0 + u1 - u0].t()
                r = res[pi][:, lo - c0:hi - c0]
                gd._modp_product(r if r.dtype == torch.int64 else r.to(torch.int64), placed, p,
                                 acc[pi][:, gi].view(acc[pi].shape[0], nd * m))
                del placed, r

    @staticmethod
    def _span_bounds(proj, n_rows: int, deltas: list, by_segment: bool, dtype, device) -> tuple:
        """(low, high): the running smallest and largest values of gaussian_te_degenerate._in_intercept_span for
        n_rows rows (one column for each segment with by_segment, else for each delta)."""
        width = len(proj.samples.starts) if by_segment else len(deltas)
        low = torch.full((n_rows, width), float('inf'), dtype=dtype, device=device)
        high = torch.full((n_rows, width), float('-inf'), dtype=dtype, device=device)
        return low, high

    @staticmethod
    def _span_piece(proj, values: torch.Tensor, deltas: list, by_segment: bool, c0: int, low: torch.Tensor,
                    high: torch.Tensor) -> None:
        """Updates (low, high) of _span_bounds with the columns c0 .. c0 + P - 1 of the rows (values: rows x P) that
        _in_intercept_span reads: the whole segment with by_segment, else the samples at t + delta."""
        smp = proj.samples
        c1 = c0 + int(values.shape[1])
        if by_segment:
            ranges = [(g, int(smp.starts[g]), int(smp.ends[g])) for g in range(len(smp.starts))]
        else:
            ranges = [(di, int(smp.starts[g]) + smp.lead + int(delta), int(smp.starts[g]) + smp.lead + int(delta) +
                       int(smp.counts[g])) for di, delta in enumerate(deltas) for g in range(len(smp.starts))
                      if int(smp.counts[g])]
        for col, t0, t1 in ranges:
            lo, hi = max(c0, t0), min(c1, t1)
            if lo < hi:
                part = values[:, lo - c0:hi - c0]
                low[:, col] = torch.minimum(low[:, col], part.min(dim=1).values)
                high[:, col] = torch.maximum(high[:, col], part.max(dim=1).values)

    @staticmethod
    def _span_flags(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        """The rows of _in_intercept_span from the bounds of _span_piece: one value over every column read."""
        return (low == high).all(dim=1)

    def filter_shape(self) -> tuple:
        """(G, m, q, k, l, c, itemsize) of the exact filter of this run: the groups of its projector (one for each
        segment when the segments are standardized each, else one), the columns of a row and the columns without the
        lags of the sources, the history, the lags, the conditions, and the bytes of a value of the exact rows."""
        g, ex = self.geometry, self.exact
        c = 0 if ex['conditions'] is None else int(np.shape(ex['conditions'])[0])
        k, l = g.k, len(tuple(g.lags))
        m = 2 + k + 2 * c + l
        by_segment = self.standardize and len(g.starts) > 1
        G = len(g.starts) if by_segment else 1
        itemsize = 4 if np.dtype(ex['data'].dtype) == np.float32 else 8
        return G, m, m - l, k, l, c, itemsize

    def filter_shift_sizes(self, nd: int) -> tuple:
        """(per_value, per_column, per_row) of a part of the shifts of row_parts in the exact filter, nd deltas: the
        tensors of a gathered value, of a column (its projection rows at each delta) and of a row (none: the products
        of _project_piece are added to the projections in place, by a kernel of the module with no tensor of its
        own)."""
        _, m, _, _, _, _, itemsize = self.filter_shape()
        return _gather_tensors(itemsize), (nd * m * 8,), ()

    def filter_pooled(self) -> bool:
        """Whether the exact filter adds the pooled group in F_(p^2) (gaussian_te_degenerate.pooled_needed: several
        standardized segments, none with m samples)."""
        from tenex import gaussian_te_degenerate as gd
        g = self.geometry
        _, m, _, _, _, _, _ = self.filter_shape()
        if not (self.standardize and len(g.starts) > 1):
            return False
        return gd.pooled_needed(gd._Samples(g.starts, self.T, g.tau, g.lead).counts, m)

    def filter_pooled_sizes(self, kind: str, n_c: int = 1) -> tuple:
        """The tensors of the pooled group (gaussian_te_degenerate.pooled_target_parts, pooled_null_spaces,
        _pooled_columns, pooled_pair_flags) for both primes: of a target ('target': its columns over the segments and
        their two products, the pooled part and its null space, the workspace of the native elimination, the flags),
        of a source row for n_c surrogates ('source': the segment terms and their two products, the pooled
        projections, the flags), of a pair ('pair': its flag and the mask of the step), and for each series of the
        unit ('series': the images of its scales, the segment sums of its residues, the flags); () without the
        pooled group."""
        from tenex import gaussian_te_degenerate as gd
        if not self.filter_pooled():
            return ()
        G, m, q, _, l, _, _ = self.filter_shape()
        P = len(gd.PRIMES)
        if kind == 'target':
            return ((24 * G * m * q, 16 * m * q, 24 * G * q, 16 * l * m, 16 * q * m + 8 * q, 1) * P)
        if kind == 'source':
            return ((24 * n_c * G * l * m, 16 * n_c * l * m, 24 * n_c * G, n_c) * P)
        if kind == 'pair':
            return (1, 1)
        return (8 * G,) * (3 * P) + (1,) * P

    def _pooled_layout(self, n_src, tb):
        """Offsets of conditions and sources and the total series count in the shared tables."""
        c = self.filter_shape()[5]
        conditions = self.S * tb if self.shift_targets else tb
        sources = conditions + (self.S * tb * c if self.block_shift else c)
        return conditions, sources, sources + self.S * n_src

    def _pooled_storage(self, n_src, tb):
        """Tables and projections held across the row batches, in addition to the condition rows."""
        from tenex import gaussian_te_degenerate as gd
        G, m, _, _, _, c, _ = self.filter_shape()
        P = len(gd.PRIMES)
        series = self._pooled_layout(n_src, tb)[2]
        held = (n_src * tb,) if self.shift_targets else ()
        held += (8 * G * m,) * P  # projections of the intercept
        if c and not self.block_shift:
            held += (8 * c * G * 2 * m,) * P  # shared condition projections
        return held + (8 * G,) + tuple(series * v for v in self.filter_pooled_sizes('series'))

    def _pooled_row_sizes(self, itemsize):
        """Workspace for one input row, including shifting, residues and segment prefix sums."""
        from tenex import gaussian_te_degenerate as gd
        T, G = self.T, len(self.geometry.starts)
        # Both input and shifted row can be live. Account for the shift indices and offsets, then the
        # two int64 residue rows, padded input and output of cumsum, and indexed segment differences.
        return ((T * itemsize,) * 2 + (8, 4, 8 * G, T) + (8 * T,) * len(gd.PRIMES)
                + (8 * (T + 1),) * 2 + (8 * G,) * 3)

    def filter_row_sizes(self, kind: str, n_c: int) -> tuple:
        """The tensors of a row of the exact filter for n_c surrogates: of a target of the block (kind 'target',
        target_stage) or of a source of the group ('source'), with those of the pooled group."""
        if kind == 'source':
            return self._filter_row_sizes(kind, n_c) + self.filter_pooled_sizes('source', n_c)
        return self._filter_row_sizes(kind, n_c)

    def _filter_row_sizes(self, kind: str, n_c: int) -> tuple:
        G, m, _, k, l, c, itemsize = self.filter_shape()
        T = self.T
        if kind == 'target':
            return (T * itemsize, 4 * T, 4 * T) + (n_c * G * (k + 1) * m * 8,) * 2 + \
                (n_c * itemsize, n_c * itemsize, n_c) + \
                ((n_c * c * G * 2 * m * 8,) * 2 if self.block_shift else ()) + \
                ((n_c * G * (k + 1) * itemsize,) * 2 + (n_c * G * (k + 1),) if G > 1 else ()) + (n_c * G,)
        return (T * itemsize, 4 * T, 4 * T) + (n_c * G * l * m * 8,) * 2 + \
            (n_c * itemsize, n_c * itemsize, n_c) + \
            ((n_c * G * l * itemsize,) * 2 + (n_c * G * l,) if G > 1 else ())

    def filter_null_sizes(self) -> tuple:
        """The tensors of a target of the nulls of the exact filter: the columns of each prime (int64), the copies of
        the elimination and the null space, the kind."""
        from tenex import gaussian_te_degenerate as gd
        G, m, q, _, l, _, _ = self.filter_shape()
        return ((8 * G * m * q,) * 5 + (8 * G * m * l,)) * len(gd.PRIMES) + (G,) + self.filter_pooled_sizes('target')

    def filter_surrogate_sizes(self, tb: int) -> tuple:
        """The tensors of a surrogate of a chunk of the exact filter against tb targets: the target part of each
        (shifted targets) and the projections of one source row."""
        G, m, _, _, l, _, itemsize = self.filter_shape()
        pooled = self.filter_pooled()
        return ((tb * G * l * m * 8,) * 2 + (tb * G, tb, tb) if self.shift_targets else ()) + \
            ((tb * l * m * 16, tb) * 2 if self.shift_targets and pooled else ()) + \
            (G * l * m * 8,) * 2 + (itemsize, itemsize, 1) + ((G * l * itemsize,) * 2 + (G * l,) if G > 1 else ()) + \
            ((l * m * 16, 1) * 2 if pooled else ())

    def filter_pair_sizes(self) -> tuple:
        """The tensors of a pair of the determinant step of the exact filter (gaussian_te_degenerate.pair_tensors),
        with the negation of the mask of the self pairs (shifted targets)."""
        from tenex import gaussian_te_degenerate as gd
        _, _, _, _, l, _, _ = self.filter_shape()
        return gd.pair_tensors(l) + ((1,) if self.shift_targets else ()) + self.filter_pooled_sizes('pair')

    def exact_filter_phases(self, n_src: int, tb: int, n_c: int | None = None) -> list:
        """The tensors of the exact filter of a unit of n_src sources against tb targets for a chunk of n_c surrogates
        (None: every surrogate), phase by phase, each with what it keeps from the phases before it (_mark_degenerate):
        a chunk keeps the tensors of its surrogates, the null spaces of the targets of the block (the target stage)
        and the conditions; the target stage holds the rows of the block and the largest of the residues of every
        column, the shifts and samples of row_parts and the nulls of every target; the stage of the sources holds the
        rows of the group and the largest of their residues, their row_parts and the pairs of the unit (every pair:
        the candidates that pass the filter depend on the data). Every step of a phase in one part: a chunk whose
        phases fit runs each step in one part (filter_chunk)."""
        from tenex import gaussian_te_degenerate as gd
        G, m, q, k, l, c, itemsize = self.filter_shape()
        T, P = self.T, len(gd.PRIMES)
        S = self.S if n_c is None else max(1, min(self.S, int(n_c)))
        by_segment = self.standardize and len(self.geometry.starts) > 1
        residue = (itemsize,) + gd.RESIDUE_TENSORS[8 if itemsize == 8 else 4]
        # (kept for the chunk: its surrogates, the null spaces of the targets of the block, the conditions)
        kept = [S * v for v in self.filter_surrogate_sizes(tb)] + [T * itemsize, 4 * T, 4 * T]
        kept += [T * v for v in _gather_tensors(itemsize)]
        kept += [S * tb * G * l * m * 8] * P + [S * tb * G, S * tb, S * tb]
        if c:
            kept += [8 * c * T] + [4 * c * T] * P
        phases = []
        if self.filter_pooled():
            # (the pooled group: the series of the unit, pooled_unit, and the null spaces of the targets of the block)
            kept += self._pooled_storage(n_src, tb)
            for rows, width in ((max(tb, n_src), itemsize), (c, 8)):
                if rows:
                    phases.append(tuple(kept) + (8 * G,) * 2 + tuple(rows * v for v in self._pooled_row_sizes(width)))
            kept += [(S if self.shift_targets else 1) * tb * l * m * 16, (S if self.shift_targets else 1) * tb] * P

        def shifts(rows, nd, spans):
            B = S * rows
            width = len(self.geometry.starts) if by_segment else spans
            per_value, per_column, per_row = self.filter_shift_sizes(nd)
            out = [B * width * itemsize] * 2 + ([B * G * nd * itemsize] * 2 if G > 1 else [])
            return out + [B * T * v for v in per_value] + [B * v for v in per_row] + [T * v for v in per_column]
        target_rows = [tb * v for v in self.filter_row_sizes('target', S)]
        nulls = [S * tb * v for v in self.filter_null_sizes()] + [S * tb * G * l * m * 8] * P + [S * tb * G, S * tb]
        source_rows = [n_src * v for v in self.filter_row_sizes('source', S)]
        pairs = [S * n_src * tb * v for v in self.filter_pair_sizes()] + [gd.PAIR_TABLE_BYTES * l * m]
        for step in ([tb * T * v for v in residue], shifts(tb, k + 1, 1), nulls):
            phases.append(tuple(kept + target_rows + step))
        for step in ([n_src * T * v for v in residue], shifts(n_src, l, l), pairs):
            phases.append(tuple(kept + source_rows + step))
        return [tuple(int(v) for v in phase if v > 0) for phase in phases]

    def exact_filter_bound(self, n_src: int, tb: int, n_c: int | None = None) -> tuple:
        """The tensors of the largest phase of the exact filter of a unit of n_src sources against tb targets for a
        chunk of n_c surrogates (exact_filter_phases, by the bytes that the allocator reserves for them)."""
        return max(self.exact_filter_phases(n_src, tb, n_c),
                   key=lambda phase: device_reserved_bytes(self.devices, *phase))

    def filter_chunk(self, n_src: int, tb: int, room: int, beside: tuple = ()) -> int:
        """The surrogates of a chunk of the exact filter of a unit of n_src sources against tb targets: the most, up to
        every surrogate, whose phases (exact_filter_phases) each fit `room` bytes beside the tensors `beside` (the stores
        of a pass and the target rows of the block); 0 when not one surrogate does. The phases grow with the chunk, so
        the chunk is found by bisection. From the shapes only: the plan takes it (int8_plan), and the filter runs its
        surrogates in chunks of it, ceil(S / chunk) parts ('exact_filter' of the plan). The phases count beside the held
        free blocks of every device of the run (fits with the devices), which a plan reads before the work."""
        def chunk_fits(n_c):
            # (the bytes that the largest phase of a chunk takes beside `beside`, from the shapes and beside the held
            # free blocks of the devices of the run: computed once for each unit, chunk, beside and reading of the
            # blocks, then compared with each room; the plans of int8_plan read it for every room of the ladder at
            # every `left`)
            blocks = []
            for device in self.devices:
                found = plan_free_blocks(device)
                blocks.append(None if found is None else (tuple(found[0]), tuple(found[1])))
            key = (int(n_src), int(tb), int(n_c), tuple(int(v) for v in beside), tuple(blocks))
            cache = self.__dict__.setdefault('_chunk_need', {})
            if key not in cache:
                cache[key] = max(device_reserved_bytes(self.devices, *beside, *phase)
                                 for phase in self.exact_filter_phases(n_src, tb, n_c))
            return cache[key] <= int(room)
        if not chunk_fits(1):
            return 0
        low, high = 1, int(self.S)
        while low < high:
            middle = (low + high + 1) // 2
            if chunk_fits(middle):
                low = middle
            else:
                high = middle - 1
        return low

    def exact_filter_least(self, made: bool = False, segments: bool = True, *, unit=None) -> int:
        """Device bytes of the smallest part of the exact filter of the surrogate pairs (mark_degenerate): one row of
        the series with its residues (two int32 values a sample) and one gathered value, the conditions (float64)
        with their residues, and the projection rows of the call (int64, m for each sample and prime) unless they are
        made already. A pooled unit also needs its shared tables and space to prepare one row."""
        from tenex import gaussian_te_degenerate as gd
        g, T, ex = self.geometry, self.T, self.exact
        itemsize = 4 if np.dtype(ex['data'].dtype) == np.float32 else 8
        c = 0 if ex['conditions'] is None else int(np.shape(ex['conditions'])[0])
        m = 2 + g.k + 2 * c + len(tuple(g.lags))
        # (the row, its residues of each prime, the gathered value, the conditions with their residues, the
        # projection rows of each prime; with segments, in the segments of the PyTorch allocator)
        sizes = (T * itemsize, *(4 * T,) * len(gd.PRIMES), *_gather_tensors(itemsize), 8 * c * T, 8 * c * T,
                 *((0,) if made else (8 * m * max(1, g.n_samples),) * len(gd.PRIMES)))
        if self.filter_pooled():
            if unit is None:
                unit = (max(b - a for a, b in self.groups), self.tb)
            G = len(g.starts)
            if not made:
                sizes += (8 * G,) * len(gd.PRIMES)  # projector weights
            sizes += self._pooled_storage(*unit) + (8 * G,) * 2 + self._pooled_row_sizes(8 if c else itemsize)
        return device_reserved_bytes(self.devices, *sizes) if segments else int(sum(sizes))

    def mark_degenerate(self, d, j0, j1, i0, i1, store, candidates=None, found=None):
        """_mark_degenerate within the room of the device; a part that runs out of device memory (memory taken by
        another process after its plan, or a native allocation outside the cache) is planned again within half of
        the room, read again, until the smallest part (whose refusal is a ValueError). The marks are the same for
        any parts. candidates (a list): the (surrogate, source, target) arrays of the pairs that pass the filter are
        appended to it instead of being tested (the tests of the filter). found (a dict of two lists, 'degenerate' and
        'pending'): the exact test runs on the candidates, before any store (exact_one), and the degenerate pairs
        (surrogate, source, target), and those left to the bordering of minors with their bound and checker, are
        appended there. With the marks of the exact test made (self.marks, finish_marks), the store only takes
        them."""
        if found is None and candidates is None and self.marks is not None:
            return self.apply_marks(j0, j1, i0, i1, store)
        scale = 1
        kept = None if candidates is None else len(candidates)
        kept_found = None if found is None else {key: len(value) for key, value in found.items()}
        while True:
            try:
                return self._mark_degenerate(d, j0, j1, i0, i1, store, scale, candidates, found)
            except Exception as error:          # noqa: BLE001 (re-raised unless it is a failed allocation)
                if not gaussian_te._out_of_memory(error):
                    raise
                if candidates is not None:
                    del candidates[kept:]              # the parts of the failed plan, read again
                if found is not None:
                    for key, size in kept_found.items():
                        del found[key][size:]
            _release_cache(d.dev)
            scale *= 2

    def pair_check_bytes(self) -> int:
        """Host bytes of the exact test of one surrogate pair (gaussian_te_degenerate.Checker of its two rows and its
        conditions): the rows (8 T each), and for each of its 2 + c series the times, the integers (B bits, B as in
        exact_host_bytes) and their object array, and for each of its m columns the positions, the values and their
        int64 copy over the samples."""
        from tenex import gaussian_te_degenerate as gd
        _, m, _, _, _, c, itemsize = self.filter_shape()
        bits = (24 + 277) if itemsize == 4 else (53 + 2098)
        T = self.T
        return int((2 + c) * T * (8 + 8 + 8 + gd._int_bytes(bits)) + m * T * 24)

    def exact_host_bytes(self) -> int:
        """Host bytes of the exact test of the surrogate pairs before its fallbacks (exact_one of run), on each device
        of the run at once, from the shapes of the plan: the reductions of the targets and the tests of the candidates
        keep the host series of the targets of one surrogate at a time (target_host: tb rows of 8 T bytes, each with
        its c shifted conditions under block_shift) and test one pair at a time (pair_check_bytes). With the pooled group (filter_pooled) also the
        radicands of every series of a unit (the targets of a block, shifted for each surrogate when the targets move;
        the conditions, shifted for each target and surrogate with block_shift; the sources of a group for each
        surrogate: K series), each R of G segments a Python integer of at most 2 B + 2 log2(T) + 2 bits (B the bits
        of the integer of a value of the input type: 24 + 277 for float32, 53 + 2098 for float64), its list and the
        coprime base and factor lists (an entry of 64 + 56 bytes for each radicand), the images and flags of the
        scales (16 P G + P bytes a series), the host copy of a block of rows (8 T a row, at most max(tb, group, c)
        rows) and the integers of one series (T integers of B bits)."""
        from tenex import gaussian_te_degenerate as gd
        G, _, _, _, _, c, itemsize = self.filter_shape()
        T, tb = self.T, self.tb
        per_device = tb * T * 8 * (1 + (c if self.block_shift else 0)) + self.pair_check_bytes()
        if self.filter_pooled():
            group = max((i1 - i0 for i0, i1 in self.groups), default=0)
            series = self._pooled_layout(group, tb)[2]
            bits = (24 + 277) if itemsize == 4 else (53 + 2098)
            radicand = gd._int_bytes(2 * bits + 2 * max(1, int(T).bit_length()) + 2)
            P = len(gd.PRIMES)
            per_device += series * (G * (radicand + 8 + 64 + 56) + 56 + 16 * P * G + P) + \
                max(tb, group, c) * T * 8 + T * (gd._int_bytes(bits) + 8)
        return int(per_device * len(self.devices))

    def check_exact_host(self, held: int = 0) -> None:
        """Refuses (host memory) before the exact test of the surrogate pairs and before the scores when
        exact_host_bytes does not fit the available host memory beside ``held`` bytes that the run takes after it
        (the host arrays of its passes)."""
        from tenex._memory_plan import host_room
        need = self.exact_host_bytes()
        available = host_room()
        if available is not None and need + int(held) > available:
            raise refusal("the exact test of the surrogate pairs with |r| = 1", need + int(held), available,
                          memory='host', detail=f" ({need:,} bytes beside the {int(held):,} bytes of the host arrays "
                                                f"of the passes)")

    def finish_marks(self, found_lists, held: int = 0) -> None:
        """The marks of the exact test before the stores (self.marks: (surrogate, source, target) rows of the
        degenerate surrogate pairs, sorted): the pairs left to the bordering of minors (each a checker of its rows
        whose caches were dropped) are decided one at a time after their largest bound
        (gaussian_te_degenerate.fallback_bound) with the caches of one pair (pair_check_bytes) is checked against the
        available host memory beside ``held`` bytes (the host arrays of the passes), a refusal before the scores."""
        from tenex._memory_plan import host_room
        degenerate = [t for found in found_lists for t in found['degenerate']]
        pending = [t for found in found_lists for t in found['pending']]
        need = max((t[3] for t in pending), default=0)
        if pending:
            need += self.pair_check_bytes()
        available = host_room()
        if need and available is not None and need + int(held) > available:
            raise refusal("the exact test of the surrogate pairs with |r| = 1", need + int(held), available,
                          memory='host', detail=f" for the bordering of minors of {len(pending)} pairs beside the "
                                                f"{int(held):,} bytes of the host arrays of the passes")
        for s, i, j, _, test in pending:
            test.fallback_room = None if available is None else int(available) - int(held)
            if test.check(0, 1)[0]:
                degenerate.append((s, i, j))
            test.release()
        self.marks = np.array(sorted(degenerate), dtype=np.int64).reshape(-1, 3)
        with self._lock:
            self.degenerate_surrogates = len(self.marks)

    def apply_marks(self, j0, j1, i0, i1, store) -> None:
        """+inf in the store of the unit (sources i0 .. i1 of the group, targets j0 .. j1, S surrogates) for the
        degenerate surrogate pairs of finish_marks that fall in it."""
        marks = self.marks
        if store is None or len(marks) == 0:
            return
        s_, i_, j_ = marks[:, 0], marks[:, 1], marks[:, 2]
        inside = (i_ >= i0) & (i_ < i1) & (j_ >= j0) & (j_ < j1)
        if inside.any():
            flat = store.view(-1)
            index = ((i_[inside] - i0) * (j1 - j0) + (j_[inside] - j0)) * self.S + s_[inside]
            flat[torch.as_tensor(index, device=flat.device)] = float('inf')

    def _mark_degenerate(self, d, j0, j1, i0, i1, store, scale=1, candidates=None, found_out=None):
        """Sets the surrogate TE of the pairs of a unit whose partial correlation is exactly +-1 to +inf: the pairs of
        every surrogate that pass the exact filter of gaussian_te_degenerate (the rules of candidates, on the
        input values of the shifted series) and then its exact test. The decision reads the input values only, so
        every route marks the same surrogate values. The filter takes the rows (targets, then sources), the
        surrogates, the samples, the targets of its rank step and the pairs of its determinants in parts that fit the
        memory available on the device (every part at once when it fits): each projection is an exact sum mod a
        prime and each flag belongs to one row, target or pair, so the parts change no mark. ValueError when one row
        of the series with its residues does not fit. candidates: as for mark_degenerate."""
        from tenex import gaussian_te_degenerate as gd

        # the parts count in the segments of the PyTorch allocator on the room of the device, and in the bytes of
        # the tensors within EXACT_FILTER_BYTES (tests: a bound of the allocated bytes)
        allocator_segments = EXACT_FILTER_BYTES is None

        def items(total, per_item, room, held=0):
            """The items of a part whose tensors (per_item: the bytes of each tensor for one item, or of one tensor;
            after the tensors `held`, bytes or a tuple of them) fit `room` beside the free blocks of the segments that
            hold tensors (they take tensors first: held_free_blocks, read after the release of available; after a
            failed allocation, scale > 1, the new segments alone count). With a room of new segments too small for
            the tensors of one column the parts took one column each, one piece for each of the 3,000 samples of a
            row (0.25 of the peak of the test on the RTX PRO 6000, more than 10 minutes), while the free blocks of the
            segments held took them."""
            per_item = tuple(int(v) for v in per_item) if isinstance(per_item, tuple) else (max(1, int(per_item)),)
            held = tuple(int(v) for v in held) if isinstance(held, tuple) else (int(held),)
            if allocator_segments:
                part = tensor_items(total, per_item, room, held=held, device=dev)
                if part < total and scale == 1:
                    part = max(part, placed_items(total, lambda count: held + tuple(count * v for v in per_item),
                                                  room, plan_free_blocks(dev)))
                ready(held + tuple(part * v for v in per_item))
                _note_pieces('exact_filter', -(-int(total) // max(1, part)))
                return part
            from tenex._memory_plan import items as plain_items
            part = plain_items(total, max(1, sum(per_item)), room, sum(held))
            _note_pieces('exact_filter', -(-int(total) // max(1, part)))
            return part
        g, S, tb, T, dev = self.geometry, self.S, j1 - j0, self.T, d.dev
        ex = self.exact
        x, sample_major = ex['data'], ex['sample_major']
        src_vars = self.src[i0:i1]
        ns = len(src_vars)
        cond = ex['conditions']
        c = 0 if cond is None else int(np.shape(cond)[0])
        lags = tuple(g.lags)
        k, l, tau = g.k, len(lags), g.tau
        m = 2 + k + 2 * c + l
        q = m - l
        by_segment = self.standardize and len(g.starts) > 1
        # the exact rows in the type the filter reads them: float32 data as float32, other data as float64
        itemsize = 4 if np.dtype(x.dtype) == np.float32 else 8
        gd.prepare(dev)                          # (what the steps of the filter keep once, before the room is read)
        from tenex._memory_plan import allocator_stats
        held_before = int(allocator_stats(dev).get('allocated_bytes.all.current', 0))

        launch = _surrogate_launch(gaussian_te._cuda_index(dev))

        def ready(sizes):
            """Before the first piece of a part (items) and before each later piece (its tensors `sizes`, in the order
            that items counts them): the parts count their tensors in the free blocks of the segments that hold
            tensors and in the room with the cached segments of the PyTorch allocator, and the cached segments without
            a tensor go back to the device when the piece does not fit beside them (gaussian_te.release_unless_fits;
            after a failed allocation, scale > 1, before every piece). A piece that started beside the cached
            segments of the piece before placed a tensor of 1.7 MB in a cached segment of 14 MiB and found no room for
            its next tensor of 14 MiB (0.5 of the peak of the test on the RTX PRO 6000; also the gather under 0.35 to
            0.5 on the RTX 2080 Ti and RTX A5000). A piece that fits beside them releases nothing: a release takes
            the cached segments of every device and waits for the work on each, so the units of the other GPUs of a
            run would wait for it."""
            if not allocator_segments:
                return
            if scale > 1:
                gaussian_te.release_device_cache(dev)
            else:
                gaussian_te.release_unless_fits(dev, sizes, launch)

        def available():
            if EXACT_FILTER_BYTES is not None:
                held = int(allocator_stats(dev).get('allocated_bytes.all.current', 0)) - held_before
                return max(0, int(EXACT_FILTER_BYTES) - held) // scale
            return _room(dev) // scale
        # the values of a part: as many surrogates as the room holds, but no more than keep every resident thread of
        # the device busy (_work_values) unless one surrogate alone holds more (the memory follows the work, not the
        # room: a part of more values runs no faster)
        work = _work_values(dev) if SHIFT_CHUNK_VALUES is None else int(SHIFT_CHUNK_VALUES)
        # one Projector for each device (the units of several GPUs run in threads of their own)
        key = (m, id(g), str(dev))
        with self._lock:
            projectors = self.__dict__.setdefault('_projectors', {})
            made = key in projectors
        smallest = self.exact_filter_least(made, allocator_segments, unit=(ns, tb))
        if available() < smallest:
            raise refusal(
                "the exact filter of the surrogate pairs with |r| = 1", smallest, available(), dev,
                detail=f" for its smallest part (one row of {T:,} samples with its residues"
                       f"{', the conditions' if c else ''}{', the pooled tables' if self.filter_pooled() else ''}"
                       f"{'' if made else ' and the projection rows of the call'})")
        with self._lock:
            if key not in projectors:
                projectors[key] = gd.Projector(g.starts, self.T, g.tau, g.lead, m, by_segment, d.dev)
            proj = projectors[key]
        G = len(proj.groups)
        target_deltas = [-j * g.d for j in range(k)] + [tau]        # own lags of the target, then its future
        source_deltas = [-lag for lag in lags]
        tgt_vars = np.arange(j0, j1)
        same = None
        if self.shift_targets:
            # self pairs (one series, shifted alike): compute() never computes them
            same = torch.as_tensor(src_vars, device=d.dev)[:, None] == torch.as_tensor(tgt_vars, device=d.dev)[None]
        flat = None if store is None else store.view(-1)
        mod = self.module
        circular = self.method == SHUFFLE_METHODS['circular']
        segments = list(zip(g.starts.tolist(), g.lengths.tolist()))
        same_values = self.x is x                   # the rows on the devices hold the exact values
        cond_host = None if c == 0 else np.ascontiguousarray(cond, dtype=np.float64)
        cond_t = None if c == 0 else torch.from_numpy(cond_host).to(dev)

        def rows_of(kind, a, b):
            """The exact rows a .. b - 1 of the sources of the group ('source') or of the targets of the block
            ('target') on the device (the rows on the device when they hold the exact values)."""
            if same_values and kind == 'source' and d.src_raw is not None:
                return d.src_raw[i0 + a:i0 + b]
            if same_values and kind == 'target' and d.data is not None:
                return self.device_rows(d, j0 + a, j0 + b)
            index = src_vars[a:b] if kind == 'source' else np.arange(j0 + a, j0 + b)
            if hasattr(x, 'indptr') and hasattr(x, 'values'):     # compressed variable rows (tenex.native.SparseRows)
                rows = np.zeros((len(index), T), dtype=np.float32)
                for r, v in enumerate(index.tolist()):
                    rows[r, x.indices[x.indptr[v]:x.indptr[v + 1]]] = x.values[x.indptr[v]:x.indptr[v + 1]]
            else:
                rows = x[:, index].T if sample_major else x[index]
            rows = np.ascontiguousarray(rows) if rows.dtype in (np.float32, np.float64) else \
                np.ascontiguousarray(rows, dtype=np.float64)
            return torch.from_numpy(rows).to(dev)

        def residues_of(raw):
            """The residues of the rows mod each prime (int32: below 2^17), made in parts of the samples that fit."""
            out = [torch.empty(tuple(raw.shape), dtype=torch.int32, device=dev) for _ in gd.PRIMES]
            # (the residue tensors of a column of the rows, gaussian_te_degenerate.RESIDUE_TENSORS, after the
            # contiguous copy that residue_rows makes of a part of the columns)
            residue = (raw.element_size(),) + gd.RESIDUE_TENSORS[8 if raw.dtype == torch.float64 else 4]
            per_column = tuple(max(1, raw.shape[0]) * size for size in residue)
            width = items(T, per_column, available())
            for a in range(0, T, width):
                b = min(T, a + width)
                if a:
                    ready(tuple(width * v for v in per_column))
                for dst, part in zip(out, gd.residue_rows(raw[:, a:b])):
                    dst[:, a:b] = part
            return out

        def offsets_of(variables, surrogates):
            """(len(variables) x n_seg) int64: the offsets of the (variable, surrogate) combos."""
            var_t = torch.as_tensor(np.asarray(variables, dtype=np.int64), device=dev)
            surr_t = torch.as_tensor(np.asarray(surrogates, dtype=np.int32), device=dev)
            return mod.offsets(var_t, surr_t, d.seg_len, self.n, self.seed, self.method, self.pair_len).to(torch.int64)

        def grid_offsets(variables, s_first):
            """offsets(s_a, s_b): the ((s_b - s_a) x len(variables) x n_seg) offsets of the surrogates s_first + s_a
            .. s_first + s_b - 1."""
            variables = np.asarray(variables, dtype=np.int64)

            def offsets(s_a, s_b):
                surr = np.repeat(np.arange(s_first + s_a, s_first + s_b, dtype=np.int32), len(variables))
                return offsets_of(np.tile(variables, s_b - s_a), surr).reshape(s_b - s_a, len(variables), -1)
            return offsets

        def gathered(tensors, off, c0, c1):
            """[(n x rows x (c1 - c0)) for each tensor (rows x T)]: the columns c0 .. c1 - 1 of the rows read at the
            shifted positions of the offsets off (n x rows x n_seg), one segment at a time."""
            n_, rows_ = int(off.shape[0]), int(off.shape[1])
            out = [torch.empty((n_, rows_, c1 - c0), dtype=t.dtype, device=dev) for t in tensors]
            for gi, (a, L) in enumerate(segments):
                lo, hi = max(a, c0), min(a + L, c1)
                if lo >= hi:
                    continue
                u = torch.arange(lo - a, hi - a, device=dev, dtype=torch.int64)
                # the positions in place (_gather_tensors): a temporary sum and a flag of the reflection took the
                # block that the next position of 28 MiB needed (failed allocations at the peak of the test on the
                # RTX PRO 6000); the mirror of a position p in L .. 2 L - 1 is 2 L - 1 - p, the smaller of the two
                pos = off[:, :, gi:gi + 1] + u
                if circular:
                    pos.remainder_(L)
                else:
                    pos.remainder_(2 * L)
                    mirrored = (2 * L - 1) - pos
                    torch.minimum(pos, mirrored, out=pos)
                    del mirrored
                for t, dst in zip(tensors, out):
                    dst[:, :, lo - c0:hi - c0] = torch.gather(t[None, :, a:a + L].expand(n_, rows_, L), 2, pos)
                del u, pos
            return out

        def row_parts(raw, res, n_shift, offsets, deltas, span_deltas, group_deltas=None):
            """(projections, flags, group flags): the projections (for each prime (n_shift rows) x G x len(deltas) x
            m, int64), the flags of _in_intercept_span at span_deltas (None: no flags) and, with several groups, the
            column at each of group_deltas constant over the samples of each group ((n_shift rows) x G x
            len(group_deltas), gaussian_te_degenerate.group_constant; None without group_deltas) of the rows read at
            the offsets of n_shift shifts (offsets(s_a, s_b): (s_b - s_a) x rows x n_seg) or, offsets None, as they
            are (n_shift 1), with the shifts and the samples of a part from the memory available."""
            rows_ = int(raw.shape[0])
            B = n_shift * rows_
            nd = len(deltas)
            acc = [torch.zeros((B, G, nd, m), dtype=torch.int64, device=dev) for _ in gd.PRIMES]
            if span_deltas is not None:
                low, high = self._span_bounds(proj, B, span_deltas, by_segment, raw.dtype, dev)
            groups = group_deltas is not None and G > 1
            if groups:
                g_low, g_high = gd.group_bounds(B, G, len(group_deltas), raw.dtype, dev)
            # the tensors of a value of a part: those of the gather (_gather_tensors), or without offsets the int64
            # copy of the residues of one prime (the values and the residues are then views of the rows); of a column:
            # its projection rows at each delta (placed); of a row: none (_project_piece adds its products in place)
            per_value, per_column, per_row = self.filter_shift_sizes(nd)   # (exact_filter_bound counts the same)
            if offsets is None:
                per_value = (8,)
            step = n_shift
            if offsets is not None:
                step = items(n_shift, tuple(rows_ * T * v for v in per_value) + tuple(rows_ * v for v in per_row),
                             available(), held=tuple(T * v for v in per_column))
                step = min(step, max(1, work // max(1, rows_ * T)))
            piece_held = tuple(step * rows_ * v for v in per_row)
            piece_column = tuple(step * rows_ * v for v in per_value) + per_column
            width = items(T, piece_column, available(), held=piece_held)
            for s_a in range(0, n_shift, step):
                s_b = min(n_shift, s_a + step)
                off = None if offsets is None else offsets(s_a, s_b)
                part = slice(s_a * rows_, s_b * rows_)
                part_acc = [a_[part] for a_ in acc]
                for c0 in range(0, T, width):
                    c1 = min(T, c0 + width)
                    if s_a or c0:
                        ready(piece_held + tuple(width * v for v in piece_column))
                    if off is None:
                        values, pieces = raw[:, c0:c1], [r[:, c0:c1] for r in res]
                    else:
                        values, *pieces = (t.reshape(-1, c1 - c0) for t in gathered([raw] + res, off, c0, c1))
                    self._project_piece(proj, pieces, deltas, c0, part_acc)
                    if span_deltas is not None:
                        self._span_piece(proj, values, span_deltas, by_segment, c0, low[part], high[part])
                    if groups:
                        gd.group_bounds_piece(proj, values, group_deltas, c0, g_low[part], g_high[part])
                    del values, pieces
                del off
            return (acc, self._span_flags(low, high) if span_deltas is not None else None,
                    gd.group_constant(g_low, g_high, proj) if groups else None)

        def checker(rows, conditions):
            return gd.Checker(rows, conditions, g.starts, T, tau=g.tau, history=g.k, history_step=g.d, lags=lags,
                              segment_standardize=self.standardize, sample_major=False)
        target_cache = {}
        cached_surrogate = [None]

        def target_host(s, j):
            """The series of target j of the block in surrogate s (None: as it is; float64 when shifted) and its
            conditions, as host arrays, kept for the targets of one surrogate at a time (the reductions and the tests
            read the targets surrogate by surrogate: exact_host_bytes)."""
            if s != cached_surrogate[0]:
                target_cache.clear()
                cached_surrogate[0] = s
            if (s, j) not in target_cache:
                raw = rows_of('target', j, j + 1)
                if s is None:
                    tg = raw.cpu().numpy()
                else:
                    tg = self.shifted_series(d, [j0 + j], raw.to(torch.float64), s).cpu().numpy()
                cj = cond_host
                if c and self.block_shift:            # the conditions at the offsets of the target
                    cj = self.shifted_series(d, [j0 + j] * c, cond_t, s).cpu().numpy()
                target_cache[(s, j)] = (tg, cj)
            return target_cache[(s, j)]

        def reduce(key_, gi):
            tg, cj = target_host(*key_)
            return checker(tg, cj).target_columns(0, [gi] if by_segment else range(len(g.starts)))
        ones = proj.ones()
        shared_cond = cond_res = None
        if c:
            cond_res = residues_of(cond_t)
            if not self.block_shift:              # the conditions of every target: at tau and at 0
                shared_cond, _, _ = row_parts(cond_t, cond_res, 1, None, [tau, 0], None)
                cond_res = None

        def explained(key_):
            tg, _ = target_host(*key_)
            return checker(tg, None).target_explained(0)

        def nulls(acc_t, acc_c, n_b, key_of, constant, groups):
            """(U, kind, constrained) of n_b targets (gaussian_te_degenerate.target_nulls) from their projections and
            the flags of their own lags and future in each group (groups, or None), in batches that fit; constant is
            updated in place."""
            cols = []
            for pi in range(len(gd.PRIMES)):
                col = [ones[pi][None].expand(n_b, G, m)] + [acc_t[pi][:, :, di] for di in range(k)]
                for r in range(c):
                    if acc_c is None:
                        col += [shared_cond[pi][r, :, 0][None].expand(n_b, G, m),
                                shared_cond[pi][r, :, 1][None].expand(n_b, G, m)]
                    else:
                        part = acc_c[pi].reshape(n_b, c, G, 2, m)
                        col += [part[:, r, :, 0], part[:, r, :, 1]]
                col.append(acc_t[pi][:, :, k])
                cols.append(col)
            # the columns of each prime (int64), the copies of the elimination and the null space, the kind
            per_target = self.filter_null_sizes()
            nb = items(n_b, per_target, available())
            U = [torch.empty((n_b, G, l, m), dtype=torch.int64, device=dev) for _ in gd.PRIMES]
            kind = torch.empty((n_b, G), dtype=torch.int8, device=dev)
            constrained = torch.empty(n_b, dtype=torch.bool, device=dev)
            flat = None if groups is None else groups[:, :, k]
            codes = None if groups is None else \
                (groups[:, :, :k].to(torch.int64) << torch.arange(k, device=dev)).sum(dim=2)
            if pooled is not None:
                U_pool = [tuple(torch.empty((n_b, l, m), dtype=torch.int64, device=dev) for _ in range(2))
                          for _ in gd.PRIMES]
                full_pool = [torch.empty(n_b, dtype=torch.bool, device=dev) for _ in gd.PRIMES]
            for b0 in range(0, n_b, nb):
                b1 = min(n_b, b0 + nb)
                Ws = [torch.stack([t[b0:b1] for t in col], dim=3) for col in cols]     # b x G x m x q
                if pooled is not None:
                    # (no segment has m samples: a group of kind 1 passes every pair, so the groups of the segments
                    # are not made, and the pooled group gives the condition)
                    for dst in U:
                        dst[b0:b1] = 0
                    kind[b0:b1] = 0
                    constrained[b0:b1] = False
                    part_u, part_full = pooled_targets(Ws, b1 - b0, lambda b, b0=b0: key_of(b0 + b))
                    for pi in range(len(gd.PRIMES)):
                        for dst, part in zip(U_pool[pi], part_u[pi]):
                            dst[b0:b1] = part
                        full_pool[pi][b0:b1] = part_full[pi]
                    del part_u, part_full, Ws
                    continue
                part_c = constant[b0:b1]
                part_u, kind[b0:b1], constrained[b0:b1] = gd.target_nulls(
                    Ws, proj, l, part_c, reduce=lambda b, gi, b0=b0: reduce(key_of(b0 + b), gi),
                    explained=lambda b, b0=b0: explained(key_of(b0 + b)),
                    flat=None if flat is None else flat[b0:b1], codes=None if codes is None else codes[b0:b1], k=k)
                constant[b0:b1] = part_c
                for dst, part in zip(U, part_u):
                    dst[b0:b1] = part
                del part_u, Ws
                target_cache.clear()
            if pooled is not None:
                return U, kind, constrained, U_pool, full_pool
            return U, kind, constrained

        def target_stage(s0, s1):
            """(U, kind, constrained, constant) of the targets of the block: shared by the surrogates (s0 None: tb
            targets as they are) or for the surrogates s0 .. s1 - 1 ((s1 - s0) x tb, shifted)."""
            n_c = 1 if s0 is None else s1 - s0
            shape = (tb,) if s0 is None else (n_c, tb)
            U_all = [torch.empty((*shape, G, l, m), dtype=torch.int64, device=dev) for _ in gd.PRIMES]
            kind = torch.empty((*shape, G), dtype=torch.int8, device=dev)
            constrained = torch.empty(shape, dtype=torch.bool, device=dev)
            constant = torch.empty(shape, dtype=torch.bool, device=dev)
            U_pool = full_pool = None
            if pooled is not None:
                U_pool = [tuple(torch.empty((*shape, l, m), dtype=torch.int64, device=dev) for _ in range(2))
                          for _ in gd.PRIMES]
                full_pool = [torch.empty(shape, dtype=torch.bool, device=dev) for _ in gd.PRIMES]
            # with the bounds and flags of the own lags and the future in each group (several groups) and the kind
            # (a target row of a part: the row and its two residues; for each surrogate its projections of each prime,
            # the bounds and the flag of the intercept test, the projections of the conditions at the offsets of the
            # target, the bounds and flags of each group, the kind)
            per_row = self.filter_row_sizes('target', n_c)
            rb = items(tb, per_row, available(), held=tuple(T * v for v in _gather_tensors(itemsize)))
            for a in range(0, tb, rb):
                b = min(tb, a + rb)
                rows_ = b - a
                raw = rows_of('target', a, b)
                res = residues_of(raw)
                acc_t, const_t, groups_t = row_parts(raw, res, n_c, None if s0 is None else grid_offsets(np.arange(
                    j0 + a, j0 + b), s0), target_deltas, [tau], target_deltas)
                del raw, res
                acc_c = None
                if self.block_shift:
                    # the conditions at the offsets of each target: rows (surrogate, target, condition)
                    def cond_offsets(s_a, s_b, a=a, rows_=rows_):
                        combos = np.arange(s_a, s_b, dtype=np.int64)
                        off = offsets_of(j0 + a + combos % rows_, s0 + combos // rows_)
                        return off[:, None, :].expand(s_b - s_a, c, off.shape[1])
                    acc_c, _, _ = row_parts(cond_t, cond_res, n_c * rows_, cond_offsets, [tau, 0], None)
                if s0 is None:
                    U, kinds, cons, *extra = nulls(acc_t, acc_c, rows_, lambda b, a=a: (None, a + b), const_t,
                                                   groups_t)
                    for dst, part in zip(U_all, U):
                        dst[a:b] = part
                    kind[a:b], constrained[a:b], constant[a:b] = kinds, cons, const_t
                    if extra:
                        for pi in range(len(gd.PRIMES)):
                            for dst, part in zip(U_pool[pi], extra[0][pi]):
                                dst[a:b] = part
                            full_pool[pi][a:b] = extra[1][pi]
                else:
                    U, kinds, cons, *extra = nulls(acc_t, acc_c, n_c * rows_,
                                                   lambda b, a=a, rows_=rows_: (s0 + b // rows_, a + b % rows_),
                                                   const_t, groups_t)
                    for dst, part in zip(U_all, U):
                        dst[:, a:b] = part.reshape(n_c, rows_, G, l, m)
                    kind[:, a:b] = kinds.reshape(n_c, rows_, G)
                    constrained[:, a:b] = cons.reshape(n_c, rows_)
                    constant[:, a:b] = const_t.reshape(n_c, rows_)
                    if extra:
                        for pi in range(len(gd.PRIMES)):
                            for dst, part in zip(U_pool[pi], extra[0][pi]):
                                dst[:, a:b] = part.reshape(n_c, rows_, l, m)
                            full_pool[pi][:, a:b] = extra[1][pi].reshape(n_c, rows_)
                del acc_t, acc_c, const_t, groups_t, U, kinds, cons, extra
            return U_all, kind, constrained, constant, U_pool, full_pool

        def pooled_unit():
            """The pooled group in F_(p^2) of the unit (no segment has m samples, so the groups of the segments carry
            no information; the comment of gaussian_te_degenerate.field_nonresidue): the images of the scales and the
            segment sums of the residues of every series that its pairs read (the targets of the block, shifted for
            each surrogate when the targets move; the conditions, shifted for each target and surrogate with
            block_shift; the sources of the group for each surrogate), over one coprime base, so that the columns of
            every pair have images under one homomorphism. A mirrored segment is no permutation of the segment, so
            each shifted series has scales of its own. Rows: the targets (j, or s tb + j), the conditions (r, or
            (s tb + j) c + r) and the sources (s ns + i), one after another."""
            smp = proj.samples
            cond_first, source_first, count = self._pooled_layout(ns, tb)
            # One slot per series in the original surrogate order. A smaller batch overwrites only its
            # own slots, so all batches share the same coprime base without concatenating device copies.
            radicands = [None] * count
            sums = [torch.empty((count, G), dtype=torch.int64, device=dev) for _ in gd.PRIMES]

            def add(first, rows):
                res = gd.residue_rows(rows)
                for pi, p in enumerate(gd.PRIMES):
                    sums[pi][first:first + len(rows)] = gd._segment_residue_sums(res[pi], smp.starts, smp.ends, p)
                del res
                for i, row in enumerate(rows.cpu().numpy()):
                    radicands[first + i] = gd._segment_radicands(row, smp.starts, smp.ends)

            def collect(kind, a, b):
                if kind == 'condition':
                    raw = cond_t[a:b]
                    if self.block_shift:
                        for s in range(S):
                            for j in range(tb):
                                first = cond_first + (s * tb + j) * c + a
                                add(first, self.shifted_series(d, [j0 + j] * (b - a), raw, s))
                    else:
                        add(cond_first + a, raw)
                    return
                raw = rows_of(kind, a, b)
                if kind == 'target' and not self.shift_targets:
                    add(a, raw)
                    return
                if kind == 'target':
                    variables, first, stride = tgt_vars[a:b], a, tb
                else:
                    variables, first, stride = src_vars[a:b], source_first + a, ns
                for s in range(S):
                    add(first + s * stride, self.shifted_series(d, variables, raw, s))

            for kind, total, width in (('target', tb, itemsize), ('condition', c, 8), ('source', ns, itemsize)):
                if not total:
                    continue
                per_row = self._pooled_row_sizes(width)
                indices = (8 * G, 8 * G)
                batch = items(total, per_row, available(), held=indices)
                a = 0
                while a < total:
                    b = min(total, a + batch)
                    if a:
                        ready(indices + tuple((b - a) * v for v in per_row))
                    try:
                        collect(kind, a, b)
                    except Exception as error:
                        if b - a == 1 or not gaussian_te._out_of_memory(error):
                            raise
                    else:
                        a = b
                        continue
                    # Release the failed frame before a retry. Even if the allocator still reports ample
                    # room, retry fewer rows and retain the summaries of the completed batches.
                    _release_cache(dev)
                    batch = (b - a) // 2
                    _note_pieces('exact_filter', -(-total // batch))
            scales = gd._FieldScales(None, count, smp.starts, smp.ends, radicands=radicands)
            return dict(nus=scales.nus, cond_first=cond_first, source_first=source_first,
                        lengths=torch.as_tensor(scales.lengths, device=dev),
                        sig=[tuple(torch.as_tensor(v, device=dev) for v in pair) for pair in scales.sigma],
                        defined=[torch.as_tensor(v, device=dev) for v in scales.defined], sums=sums)

        def pooled_targets(Ws, n_b, key_of):
            """(U, full) of n_b targets of the pooled group (for each prime the parts (a, b) of the null spaces, n_b x
            l x m, and the flags of the targets with a condition), from their projections over each segment (Ws, for
            each prime n_b x G x m x q) and the series of each (key_of(b): (surrogate or None, target of the block))."""
            keys = [key_of(b) for b in range(n_b)]
            t_idx = torch.as_tensor([j if s is None or not self.shift_targets else s * tb + j for s, j in keys],
                                    dtype=torch.int64, device=dev)
            if c and self.block_shift:
                c_idx = torch.as_tensor([[pooled['cond_first'] + ((s * tb + j) * c + r) for r in range(c)]
                                         for s, j in keys], dtype=torch.int64, device=dev)
            else:
                c_idx = torch.arange(pooled['cond_first'], pooled['cond_first'] + c, dtype=torch.int64, device=dev)
            U, full = [], []
            for pi, p in enumerate(gd.PRIMES):
                sa, sb = pooled['sig'][pi]
                Wa, Wb = gd.pooled_target_parts(Ws[pi], pooled['sums'][pi][t_idx], sa[t_idx], sb[t_idx],
                                                pooled['sums'][pi][c_idx] if c else None, sa[c_idx], sb[c_idx],
                                                ones[pi], pooled['lengths'], k, c, p)
                Ua, Ub, ok = gd.pooled_null_spaces(Wa, Wb, p, pooled['nus'][pi])
                ok = ok & pooled['defined'][pi][t_idx]
                if c:
                    ok = ok & (pooled['defined'][pi][c_idx].all(dim=-1) if c_idx.dim() == 2 else
                               pooled['defined'][pi][c_idx].all())
                U.append((Ua, Ub))
                full.append(ok)
                del Wa, Wb
            return U, full

        def check_hits(hit):
            """The exact test of the candidates (rows (surrogate, source of the group, target of the block)): +inf
            in the store for the degenerate ones."""
            found = []
            for s, i, j in hit.tolist():
                src_np = self.shifted_series(d, [int(src_vars[i])], rows_of('source', i, i + 1).to(torch.float64),
                                             s).cpu().numpy()
                tg, cj = target_host(s if self.shift_targets else None, j)
                test = checker(np.vstack([src_np, tg]), cj)
                if found_out is not None:
                    # (before the stores: the pairs that need the bordering of minors wait with their bound)
                    test.defer_fallback = True
                    try:
                        degenerate, _ = test.check(0, 1)
                    except gd.FallbackDeferred as deferred:
                        test.defer_fallback = False
                        test.release()              # (its caches: made again when finish_marks decides it)
                        found_out['pending'].append((s, i0 + i, j0 + j, deferred.bytes, test))
                        continue
                    if degenerate:
                        found_out['degenerate'].append((s, i0 + i, j0 + j))
                    continue
                degenerate, _ = test.check(0, 1)
                if degenerate:
                    found.append((i * tb + j) * S + s)
            target_cache.clear()
            if found_out is not None:
                return
            if found:
                flat[torch.as_tensor(found, device=flat.device)] = float('inf')
            with self._lock:
                self.degenerate_surrogates += len(found)
        pooled = None
        if by_segment and gd.pooled_needed(proj.samples.counts, m):
            pooled = pooled_unit()
        shared = None if self.shift_targets else target_stage(None, None)
        # the surrogates of a chunk: the target part of each (shifted targets) and the projections of one source row
        # (the null spaces of each prime, the kind and the flags of the targets of a surrogate; the projections of each
        # prime, the bounds and the flag of the intercept test and the bounds and flags of each group of a source row)
        per_surrogate = self.filter_surrogate_sizes(tb)
        planned = getattr(self, 'planned_filter_chunk', None)
        if planned and scale == 1:
            # (the chunk of the plan, from the shapes: int8_plan, filter_chunk)
            sc = int(min(S, planned))
            _note_pieces('exact_filter', -(-S // sc))
        else:
            sc = items(S, per_surrogate, available(), held=(T * itemsize, 4 * T, 4 * T) +
                       tuple(T * v for v in _gather_tensors(itemsize)))
        sc = min(sc, max(1, work // max(1, (ns + (tb if self.shift_targets else 0)) * T)))
        # (a pair of the determinant step, gaussian_te_degenerate.pair_tensors: its flags, its determinant sum and its
        # l x l matrices, with the negation of the mask of the pairs left out; beside the table of the step)
        per_pair = self.filter_pair_sizes()
        for s0 in range(0, S, sc):
            s1 = min(S, s0 + sc)
            n_c = s1 - s0
            U, kind, constrained, tgt_constant, U_pool, full_pool = shared if shared is not None else \
                target_stage(s0, s1)
            # with the bounds and flags of the source columns in each group (several groups)
            per_row = self.filter_row_sizes('source', n_c)
            rb = items(ns, per_row, available(), held=tuple(T * v for v in _gather_tensors(itemsize)))
            for a in range(0, ns, rb):
                b = min(ns, a + rb)
                rows_ = b - a
                raw = rows_of('source', a, b)
                res = residues_of(raw)
                acc_s, flags_s, groups_s = row_parts(raw, res, n_c, grid_offsets(src_vars[a:b], s0),
                                                     source_deltas, source_deltas, source_deltas)
                del raw, res
                P_src = [part.reshape(n_c, rows_, G, l, m) for part in acc_s]
                src_constant = flags_s.reshape(n_c, rows_)
                src_groups = None if groups_s is None else groups_s.reshape(n_c, rows_, G, l)
                Y_pool = usable = None
                if pooled is not None:
                    # the pooled projections of the sources of each surrogate (the series s ns + i of pooled_unit)
                    idx = pooled['source_first'] + (torch.arange(s0, s1, device=dev)[:, None] * ns +
                                                     torch.arange(a, b, device=dev)[None, :]).reshape(-1)
                    Y_pool, usable = [], []
                    for pi, p in enumerate(gd.PRIMES):
                        sa, sb = pooled['sig'][pi]
                        ya, yb = gd._pooled_columns(acc_s[pi], pooled['sums'][pi][idx], ones[pi], sa[idx], sb[idx],
                                                    pooled['lengths'], p)
                        Y_pool.append((ya.reshape(n_c, rows_, l, m), yb.reshape(n_c, rows_, l, m)))
                        usable.append(pooled['defined'][pi][idx].reshape(n_c, rows_))
                        del ya, yb
                    del idx
                del acc_s, flags_s, groups_s
                n_pairs = items(n_c * rows_ * tb, per_pair, available(), held=(gd.PAIR_TABLE_BYTES * l * m,))
                t_step = min(tb, n_pairs)
                i_step = min(rows_, max(1, n_pairs // t_step))
                x_step = min(n_c, max(1, n_pairs // (t_step * i_step)))
                for x0 in range(0, n_c, x_step):
                    x1 = min(n_c, x0 + x_step)
                    for ia in range(0, rows_, i_step):
                        ib = min(rows_, ia + i_step)
                        for t0 in range(0, tb, t_step):
                            t1 = min(tb, t0 + t_step)
                            if shared is not None:
                                parts = ([u[t0:t1] for u in U], kind[t0:t1], constrained[t0:t1],
                                         tgt_constant[t0:t1])
                            else:
                                parts = ([u[x0:x1, t0:t1] for u in U], kind[x0:x1, t0:t1], constrained[x0:x1, t0:t1],
                                         tgt_constant[x0:x1, t0:t1])
                            # the rules of the filter (gaussian_te_degenerate.pair_mask, shared with candidates)
                            mask = gd.pair_mask(
                                [p_[x0:x1, ia:ib] for p_ in P_src], src_constant[x0:x1, ia:ib],
                                None if src_groups is None else src_groups[x0:x1, ia:ib], *parts,
                                None if same is None else same[a + ia:a + ib, t0:t1])
                            if pooled is not None:
                                # and the pooled group (gaussian_te_degenerate.pooled_pair_flags) of each surrogate
                                for xx in range(x0, x1):
                                    tu = slice(t0, t1) if shared is not None else (xx, slice(t0, t1))
                                    mask[xx - x0] &= gd.pooled_pair_flags(
                                        [(ua[tu], ub[tu]) for ua, ub in U_pool], [f[tu] for f in full_pool],
                                        [(ya[xx, ia:ib], yb[xx, ia:ib]) for ya, yb in Y_pool],
                                        [v[xx, ia:ib] for v in usable], pooled['nus'])
                            hit = torch.nonzero(mask)
                            del mask
                            if hit.numel():
                                hit = hit.cpu().numpy()
                                hit += np.array([s0 + x0, a + ia, t0], dtype=hit.dtype)
                                if candidates is not None:
                                    candidates.append(hit)
                                else:
                                    check_hits(hit)
                            del hit
                del P_src, src_constant, src_groups, Y_pool, usable
            if shared is None:
                del U, kind, constrained, tgt_constant, U_pool, full_pool

    def sparse_batch(self, d, pending, i0, i1, store, offsets):
        """The sparse sources i0 .. i1 at the surrogates of pending ((s, block of surrogate s) of shifted targets) in
        one sparse product call: the sample axis of surrogate number b of the batch is moved by b T (its rows and
        its targets), so the products of every surrogate keep their own samples and the same chains."""
        mod, g = self.module, self.geometry
        t0 = time.perf_counter()
        sp = self.sparse_state(d)
        T, n_src, l, kv, mc = self.T, i1 - i0, self.l, self.kv, self.mc_eff
        k = len(pending)
        tb = pending[0][1]['tb']
        var = np.tile(self.src[i0:i1], k)                                   # surrogate-major combos
        var_t = torch.as_tensor(var, device=d.dev)
        off = torch.cat([offsets[s].reshape(-1) for s, _ in pending]).contiguous()
        shift = torch.as_tensor(np.repeat(np.arange(k, dtype=np.int64) * T, n_src), device=d.dev)
        cap = int(self.var_nnz[self.src[i0:i1]].sum()) * k * (2 if self.method == 0 else 1)
        gptr, gidx, gval = self.variable_csr(d, self.src[i0:i1])
        rows_of = torch.as_tensor(np.tile(np.arange(n_src, dtype=np.int64), k), device=d.dev) if sp['streamed'] \
            else var_t
        optr, oidx, oval = mod.shifted_csr(gptr, gidx, gval, rows_of, off, T, self.method, cap, shift)
        del gptr, gidx, gval, rows_of
        valid = sp['valid'].repeat(k)
        sacc, gram = mod.sparse_moments(optr, oidx, oval, d.lags, valid, sp['cb'] if mc else d.C_none, T)
        t1 = time.perf_counter()
        # the target CSR of the batch: the entries of each surrogate (one wait for their counts) one after another
        sizes = torch.stack([blk['tptr'][-1] for _, blk in pending]).cpu().numpy()
        starts = np.concatenate([[0], np.cumsum(sizes)])
        tptr = torch.cat([blk['tptr'][:-1] + int(starts[b]) for b, (_, blk) in enumerate(pending)] +
                         [torch.tensor([int(starts[-1])], dtype=torch.int64, device=d.dev)])
        tidx = torch.cat([blk['tidx'][:int(sizes[b])] for b, (_, blk) in enumerate(pending)])
        tval = torch.cat([blk['tval'][:int(sizes[b])] for b, (_, blk) in enumerate(pending)])
        rows, kw = k * n_src * l, self.kv_eff
        row_of = torch.arange(k * n_src, dtype=torch.int64, device=d.dev).repeat_interleave(l)
        lag = d.lags.to(torch.int32).repeat(k * n_src)
        Gt = torch.zeros((rows, kv, tb), dtype=torch.float64, device=d.dev)
        step = max(SPARSE_LAUNCH_ROWS, SPARSE_L2_BYTES // max(1, kv * 8 * tb))
        for a in range(0, rows, step):
            b = min(rows, a + step)
            self.gte.sparse_cross(optr, oidx, oval, tptr, tidx, tval, valid, row_of[a:b], lag[a:b], sp['shifts'],
                                  Gt[a:b], 256)
        if self.block_shift:                      # the condition rows of each target at the offset of the target
            G = torch.zeros((rows, kw, tb), dtype=torch.float64, device=d.dev)
            G[:, :kv] = Gt
            del Gt
            offs = torch.stack([blk['offsets'] for _, blk in pending]).contiguous()
            mod.sparse_condition_products(optr, oidx, oval, row_of, lag, valid, d.cond, kv, g.tau, offs,
                                          self.method, G)
        else:
            G = Gt
        nvs, np_ = 2 + mc, l * (l + 1) // 2
        per = n_src * l
        if self.standardize:                      # the target rows of each surrogate (window statistics if rebuilt)
            for b, (_, blk) in enumerate(pending):
                mod.sparse_rows_to_targets(G[b * per:(b + 1) * per], kw, kv, tb,
                                           sacc[b * per * nvs:(b + 1) * per * nvs], nvs, blk['mean'], blk['scale'])
        self.tick('sparse_products', t1)
        for b, (s, blk) in enumerate(pending):
            mod.pair_te(G[b * per:(b + 1) * per].reshape(-1), n_src, l, tb, self.k_eff, mc, float(g.n_samples),
                        sacc[b * per * nvs:(b + 1) * per * nvs], gram[b * n_src * np_:(b + 1) * n_src * np_]
                        if l > 1 else gram, blk['tacc'], d.cacc if mc else d.C_none, blk['L'], blk['keep'],
                        blk['wF'], blk['rF'], var_t[b * n_src:(b + 1) * n_src], blk['j0'], 1, store, self.S, s)
        del G, sacc, gram, optr, oidx, oval, tptr, tidx, tval
        self.tick('surrogates', t0)

    # ---- the surrogate TE of one unit (sources i0 .. i1, all surrogates) x (the targets of a block)
    def sparse_unit(self, d, blk, i0, i1, surrogates=None, store=None, offsets=None):
        """unit() for a group of sparse sources: the shifted rows as CSR from the nonzeros of the series, their
        moments, and their products with the target rows from the sparse products of the observed TE."""
        mod, g = self.module, self.geometry
        n_src = i1 - i0
        s0, s1 = (0, self.S) if surrogates is None else surrogates
        if offsets is None and s1 - s0 > 1:
            # the surrogates of one call: all of them when their shifted CSR, moments and products fit the room of
            # the device, else batches that fit (each surrogate keeps its own chains: the same bits)
            batch = tensor_items(s1 - s0, self.sparse_unit_sizes(i0, i1, blk['tb']),
                                 _call_room(d.dev), device=d.dev)
            _note_pieces('sparse_batches', -(-(s1 - s0) // batch))
            if batch < s1 - s0:
                if store is None:
                    store = torch.empty(n_src * blk['tb'] * self.S, dtype=torch.float32, device=d.dev)
                for a in range(s0, s1, batch):
                    self.sparse_unit(d, blk, i0, i1, (a, min(s1, a + batch)), store)
                return store
        t0 = time.perf_counter()
        sp = self.sparse_state(d)
        S, l, tb, kv = s1 - s0, self.l, blk['tb'], self.kv
        combos = n_src * S
        var_t = torch.as_tensor(np.repeat(self.src[i0:i1], S), device=d.dev)
        surr = torch.as_tensor(np.tile(np.arange(s0, s1, dtype=np.int32), n_src), device=d.dev)
        off = offsets if offsets is not None else \
            mod.offsets(var_t, surr, d.seg_len, self.n, self.seed, self.method, self.pair_len)
        cap = int(self.var_nnz[self.src[i0:i1]].sum()) * S * (2 if self.method == 0 else 1)
        gptr, gidx, gval = self.variable_csr(d, self.src[i0:i1])
        rows_of = torch.as_tensor(np.repeat(np.arange(n_src, dtype=np.int64), S), device=d.dev) if sp['streamed'] \
            else var_t
        optr, oidx, oval = mod.shifted_csr(gptr, gidx, gval, rows_of, off.reshape(-1).contiguous(),
                                           self.T, self.method, cap)
        del gptr, gidx, gval, rows_of
        mc = self.mc_eff
        sacc, gram = mod.sparse_moments(optr, oidx, oval, d.lags, sp['valid'], sp['cb'] if mc else d.C_none)
        t1 = time.perf_counter()
        G = torch.zeros((combos * l, kv, tb), dtype=torch.float64, device=d.dev)
        rows = torch.arange(combos, dtype=torch.int64, device=d.dev).repeat_interleave(l)
        lag = d.lags.to(torch.int32).repeat(combos)
        step = max(SPARSE_LAUNCH_ROWS, SPARSE_L2_BYTES // max(1, kv * 8 * tb))
        for a in range(0, combos * l, step):
            b = min(combos * l, a + step)
            self.gte.sparse_cross(optr, oidx, oval, blk['tptr'], blk['tidx'], blk['tval'], sp['valid'], rows[a:b],
                                  lag[a:b], sp['shifts'], G[a:b], 256)
        if self.standardize:
            mod.sparse_rows_to_targets(G, kv, kv, tb, sacc, 2 + mc, blk['mean'], blk['scale'])
        self.tick('sparse_products', t1)
        if store is None:
            store = torch.empty(n_src * tb * self.S, dtype=torch.float32, device=d.dev)
        mod.pair_te(G.reshape(-1), combos, l, tb, self.k_eff, mc, float(g.n_samples), sacc, gram, blk['tacc'],
                    d.cacc if mc else d.C_none, blk['L'], blk['keep'], blk['wF'], blk['rF'], var_t, blk['j0'], S,
                    store, self.S, s0)
        del G, sacc, gram, optr, oidx, oval
        self.tick('surrogates', t0)
        return store

    def units_of(self, budget: int, unit_budget: int, max_block: int, source_row_bytes: int, room: int) -> tuple:
        """(units, beside, group, tb) of the plan of these sizes for the shapes of this run (plan_units, as __init__
        makes them, with its sources of a group and targets of a block):
        the int8 candidates of run() without a run of their own. units: the groups of sources times the blocks of
        targets; beside: the bytes that a block of shifted targets holds beside the room of the plan while every
        surrogate of the block runs (shift_targets; 0 otherwise): the stores of every group with the offsets of their
        sources (group_passes), the input rows of the targets with their offsets and moments, and the residue planes
        of their series when the shifted rows are gathered."""
        group, tb = plan_units(self.ns, self.n, self.S, self.l, self.kv_eff, self.geometry, self.path, budget,
                               max_block, row_bytes=self.n_moduli if self.residues else 8,
                               shift_targets=self.shift_targets, series_rows=1 if self.gather_residues else 0,
                               target_residues=self.residues, unit_budget=unit_budget,
                               source_row_bytes=source_row_bytes, room=room, device=self.devices)
        n_sparse = 0 if self.sparse is None else int(self.sparse['mask'].sum())
        units = (-(-(self.ns - n_sparse) // group) + -(-n_sparse // group)) * -(-self.n // tb)
        if not self.shift_targets:
            return units, 0, group, tb
        tb = min(tb, self.n)
        planes = self.n_moduli * int(self.gte.crt_window_length(self.T, self.method)) if self.gather_residues else 0
        beside = self.ns * self.S * 4 * (tb + len(self.geometry.starts)) + sum(self.shifted_sizes(tb)) + tb * planes
        return units, int(beside), group, tb

    def least_bytes(self, sources_resident: bool) -> int:
        """Device bytes that the smallest unit of the plan needs at once with the target rows of its block: on the
        int8 paths one surrogate of one source against one target (any unit gives the same bits), and for sparse
        sources one surrogate of the source with the most entries against one target; on the other paths the largest
        group of dense sources against the planned block (the GEMM shapes, which fix their values): its source rows
        of a chunk, the products and their sum, its store and the target rows of every chunk."""
        per_source = 1 if self.shift_targets else self.S
        sparse = 0
        if self.sparse is not None and not all(sg is False for sg in self.sparse_group):
            # a sparse unit: one surrogate of its source with the most entries against one target
            widest = int(np.argmax(self.var_nnz[self.src[self.ns - int(self.sparse['mask'].sum()):]]))
            first = self.ns - int(self.sparse['mask'].sum()) + widest
            sparse = device_reserved_bytes(self.devices, *self.sparse_unit_sizes(first, first + 1, 1), 4 * self.S)
        if not self.any_dense:
            return int(sparse)
        if self.path in gaussian_te_paths.INT8_PATHS:
            row = 0 if sources_resident else self.T * (8 if self.x.dtype == np.float64 else 4)
            return int(max(sparse, device_reserved_bytes(self.devices, *self.shifted_sizes(1), *self.block_sizes(1),
                                                         *self.unit_tensors(1, 1), 4 * self.S, row)))
        group = self.dense_group
        rows = group * per_source * self.l
        sums = 2 if len(self.geometry.chunks) > 1 else 1
        # (when the input rows of the sources are not kept on the device, the source rows of a chunk go to the
        # buffer of the rows, beside the input row of one source of a piece and its rows of the chunk)
        piece = (0, 0) if sources_resident else (self.T * (8 if self.x.dtype == np.float64 else 4),
                                                 per_source * self.l * self.geometry.max_chunk * 8)
        # (the buffers of the GEMM path of a call beyond the products: the float32 or float16 operands and the block of
        # one product, the workspace of the FP64 emulation; unit_memory after the five tensors of the rule)
        gemm = self.unit_tensors(group * per_source, self.tb)[5:]
        return int(max(sparse, device_reserved_bytes(self.devices, *self.shifted_sizes(self.tb),
                                                     *self.block_sizes(self.tb), rows * self.geometry.max_chunk * 8,
                                                     *(rows * self.kv_eff * self.tb * 8,) * sums,
                                                     4 * group * self.S * self.tb, *piece, *gemm)))

    def work_bytes(self, sources_resident: bool, filter_kept: bool = False) -> int:
        """Device bytes (in the segments of the PyTorch allocator) of the work of a unit of the plan with the target
        rows of its block and the smallest part of the exact filter of its surrogate pairs: on the paths other than
        int8 the largest unit (least_bytes, whose GEMM shapes fix the values); on the int8 paths the planned unit
        (group sources against tb targets: their products, the shifted targets, the store of the group and the input
        rows of its sources when they are not kept on the device). filter_kept: the projection rows of the exact
        filter are kept on the device apart from it."""
        least = self.least_bytes(sources_resident)
        if self.path in gaussian_te_paths.INT8_PATHS and self.any_dense:
            per_source = 1 if self.shift_targets else self.S
            row = 0 if sources_resident else self.T * (8 if self.x.dtype == np.float64 else 4)
            least = max(least, device_reserved_bytes(self.devices, *self.shifted_sizes(self.tb),
                                                     *self.block_sizes(self.tb),
                                                     *self.unit_tensors(self.group * per_source, self.tb),
                                                     4 * self.group * self.S * self.tb, self.group * row))
        return int(least + self.exact_filter_least(made=filter_kept))

    def store_sizes(self, i: int) -> tuple:
        """The device tensors of the stores of the pooled null that device i of the run keeps between the two
        passes (device mode): the store of every group of each block dealt to it (block b to device b mod the
        devices), its sources x the targets of the block x S float32 values."""
        nd = len(self.devices)
        return tuple(int((g1 - g0) * (b1 - b0) * self.S * 4) for b, (b0, b1) in enumerate(self.blocks) if b % nd == i
                     for g0, g1 in self.groups)

    def store_bytes(self) -> int:
        """The bytes (in the segments of the PyTorch allocator) of the stores of the device of the run that keeps the
        most (store_sizes)."""
        return int(max(device_reserved_bytes(dv, *self.store_sizes(i)) for i, dv in enumerate(self.devices)))

    def reserve_rows_buffers(self, states) -> None:
        """The buffer of the source rows of a chunk of the largest unit (d.rows_buffer), made before the work on each
        device where the input rows of the sources of a unit do not fit at once beside its work, so that no unit
        allocates it during the work (the units then upload their input rows in pieces and make the rows of a chunk
        into it). It takes its segment within the room of the device, after the cached segments without a tensor are
        released when it does not fit there; else ValueError before the work (a unit keeps the GEMM shape of its
        rows, which fixes its values)."""
        from tenex.kernels import reserved_bytes
        combos = self.dense_group * (1 if self.shift_targets else self.S)
        need = combos * self.l * self.geometry.max_chunk
        for d in states.values():
            with torch.cuda.device(d.dev):
                # (the work of a unit beside the target rows of its block and its shifted targets, made later)
                later = self.shifted_sizes(self.tb) + self.block_sizes(self.tb)
                if self.source_piece(d, self.dense_group, combos, self.tb, later=later) >= self.dense_group:
                    continue
                if reserved_bytes(8 * need, device=d.dev) > _room(d.dev):
                    # (a step of the plan, before the work: the cached segments of this device only, no recovery)
                    gaussian_te.release_device_cache(d.dev)
                if reserved_bytes(8 * need, device=d.dev) > _room(d.dev):
                    raise refusal(
                        "the Gaussian surrogate test", reserved_bytes(8 * need, device=d.dev), _room(d.dev), d.dev,
                        detail=f" for the source rows of a chunk of its largest unit ({combos} combos, the GEMM shape "
                               f"of the {self.path} path, which fixes its values)")
                d.rows_buffer = torch.empty(need, dtype=torch.float64, device=d.dev)

    def transient_room(self, d, tb: int) -> int:
        """The device bytes that a step of a block of tb targets may take for its parts made at once (segment trees,
        columns converted to residues): the room of the device less the work still to come in the block (a unit, the
        store of a group of shifted targets and the target rows of a surrogate), so that the parts do not leave the
        memory of the later steps in pieces. Every part gives the same values in any size."""
        later = self.block_sizes(tb) + self.unit_tensors(self.dense_group, tb)
        if self.shift_targets:
            later += (4 * self.S * tb * max(b - a for a, b in self.groups),)
        return int(max(0, _call_room(d.dev) - device_reserved_bytes(d.dev, *later)))

    def shifted_sizes(self, tb: int) -> tuple:
        """The device tensors of a block of tb shifted targets beside its target rows (shift_targets; none
        otherwise): the input rows of its targets, the offsets of every surrogate, the mean and the scale of each
        target and segment, and the moments of every surrogate of its targets (block_stores)."""
        if not self.shift_targets:
            return ()
        G, S = len(self.geometry.starts), self.S
        kw = self.kv + (2 * self.m if self.block_shift else 0)
        return (tb * self.T * (8 if self.x.dtype == np.float64 else 4), S * tb * G * 8, tb * G * 8, tb * G * 8,
                S * tb * (kw + kw * (kw + 1) // 2) * 8)

    def block_sizes(self, tb: int) -> tuple:
        """The device tensors of the target rows of a block of tb targets kept for its units (one for each chunk)."""
        per = self.kv_eff * tb * (self.n_moduli if self.residues else 8)
        return tuple(int(per * (b - a)) for a, b in self.geometry.chunks)

    def sparse_batch_sizes(self, i0: int, i1: int, j0: int, j1: int) -> tuple:
        """The device tensors that one surrogate adds to a sparse call of the sources i0 .. i1 against the targets j0 ..
        j1: the shifted CSR of the sources, their moments and products, and the target CSR of the surrogate (kept
        with its block until the call, and its copy in the CSR of the batch)."""
        n_src, l, tb = i1 - i0, self.l, j1 - j0
        mirror = 2 if self.method == SHUFFLE_METHODS['mirror'] else 1
        cap = int(self.var_nnz[self.src[i0:i1]].sum()) * mirror
        cap_t = int(self.var_nnz[j0:j1].sum()) * mirror
        rows = n_src * l
        sizes = (4 * cap, 8 * cap, 8 * (n_src + 1), 8 * n_src, 8 * n_src)      # shifted CSR, variables and shifts
        sizes += (rows * (2 + self.mc_eff) * 8, n_src * (l * (l + 1) // 2) * 8, 4 * rows, 8 * rows)  # moments, index
        sizes += (rows * self.kv * tb * 8, rows * self.kv_eff * tb * 8 if self.block_shift else 0)   # products
        sizes += (4 * cap_t, 8 * cap_t, 8 * (self.T + 1)) * 2 + (self.T,)     # target CSR (twice), valid samples
        return sizes

    def sparse_unit_sizes(self, i0: int, i1: int, tb: int) -> tuple:
        """The device tensors that one surrogate adds to sparse_unit of the sources i0 .. i1 against tb targets: the
        shifted CSR of its combos, their offsets, moments, row index and products."""
        n_src, l = i1 - i0, self.l
        mirror = 2 if self.method == SHUFFLE_METHODS['mirror'] else 1
        cap = int(self.var_nnz[self.src[i0:i1]].sum()) * mirror
        rows = n_src * l
        return (4 * cap, 8 * cap, 8 * (n_src + 1), 16 * n_src, 4 * len(self.geometry.starts) * n_src,
                rows * (2 + self.mc_eff) * 8, n_src * (l * (l + 1) // 2) * 8, 4 * rows, 8 * rows,
                rows * self.kv * tb * 8)

    def pass_sizes(self, group_sizes, tb: int, dense_group: int, sources_resident: bool) -> tuple:
        """(need, held) of group_passes for groups of group_sizes sources of a block of tb targets: the store and the
        offsets of the sources of each group, and what a pass holds beside them (the target rows of the block, the
        work of a unit of dense_group sources and, sources not kept on the device, their input rows). int8_plan
        counts the plan of a room with the same sizes."""
        need = [(int(n) * self.S * 4 * tb, int(n) * self.S * 4 * len(self.geometry.starts)) for n in group_sizes]
        held = self.block_sizes(tb) + self.unit_tensors(dense_group, tb)
        if not sources_resident:
            held += (dense_group * self.T * (8 if self.x.dtype == np.float64 else 4),)
        return need, held

    def group_passes(self, d, j0: int, j1: int, groups=None) -> list:
        """The groups (of the group indices groups) of the block of targets j0 .. j1 in passes (shift_targets: the
        stores of the groups of a pass stay until all surrogates have run): every group in one pass when their stores
        and the offsets of their sources fit the room of the device with the work of a unit and the target rows of a
        surrogate, else passes of consecutive groups that fit (at least one group each)."""
        tb = j1 - j0
        index = list(range(len(self.groups))) if groups is None else [gi for gi in range(len(self.groups))
                                                                          if gi in groups]
        # the store and the offsets of the sources of each group, and what a pass holds beside them (pass_sizes)
        need, held = self.pass_sizes([self.groups[gi][1] - self.groups[gi][0] for gi in index], tb, self.dense_group,
                                     d.src_raw is not None)
        if len(need) <= 1:
            return [index] if index else []
        sparse = [gi for gi, sg in enumerate(self.sparse_group) if sg]
        if sparse:
            held += max((self.sparse_batch_sizes(self.groups[gi][0], self.groups[gi][1], j0, j1) for gi in sparse),
                        key=sum)
        # (the room of the plan of a room of the ladder, which counted these passes from the shapes, int8_plan;
        # else the room of the device now)
        planned = getattr(self, 'planned_pass_room', None)
        room = int(planned) if planned is not None else _call_room(d.dev)
        return [[index[i] for i in part] for part in pass_partition(need, held, room, device=d.dev)]

    def unit_in_halves(self, d, blk, i0, i1, surrogates=None, store=None, offsets=None):
        """unit(); on the int8 paths a unit that runs out of device memory runs again as two halves of its sources,
        and a unit of one source as two halves of its surrogates (exact integer sums: each value of a source and
        surrogate is the same in any unit)."""
        s0, s1 = (0, self.S) if surrogates is None else surrogates
        try:
            return self.unit(d, blk, i0, i1, surrogates, store, offsets)
        except Exception as error:      # noqa: BLE001 (re-raised unless it is a failed allocation)
            if not gaussian_te._out_of_memory(error):
                raise
        # the segments that PyTorch caches without a tensor go back to the device and the same unit runs once more:
        # the native buffers and the local memory of a kernel launch are allocated outside that cache (on every path,
        # as the unit is the same)
        _release_cache(d.dev)
        try:
            return self.unit(d, blk, i0, i1, surrogates, store, offsets)
        except Exception as error:      # noqa: BLE001 (re-raised unless it is a failed allocation of an int8 unit)
            if self.path not in gaussian_te_paths.INT8_PATHS or (i1 - i0 < 2 and s1 - s0 < 2) or \
                    not gaussian_te._out_of_memory(error):
                raise
        per = blk['tb'] * self.S
        if store is None:
            store = torch.empty((i1 - i0) * per, dtype=torch.float32, device=d.dev)
        if i1 - i0 < 2:                               # one source: halves of its surrogates
            mid = s0 + (s1 - s0 + 1) // 2
            for a, b in ((s0, mid), (mid, s1)):
                part = None if offsets is None else offsets[a - s0:b - s0]
                self.unit_in_halves(d, blk, i0, i1, (a, b), store, part)
            return store
        mid = i0 + (i1 - i0 + 1) // 2
        for a, b in ((i0, mid), (mid, i1)):
            part = None if offsets is None else offsets[(a - i0) * (s1 - s0):(b - i0) * (s1 - s0)]
            self.unit_in_halves(d, blk, a, b, surrogates, store[(a - i0) * per:(b - i0) * per], part)
        return store

    def unit_tensors(self, combos: int, tb: int) -> tuple:
        """The device tensors of the work of a unit of combos (source, surrogate) combinations against tb targets
        (unit_memory: the rule of the units and what its GEMM path also takes)."""
        return unit_memory(combos * self.l, tb, self.kv_eff, self.geometry.max_chunk, self.path, self.S, self.l,
                           self.residues)

    def source_piece(self, d, n_src: int, combos: int, tb: int, held: int = 0, later: tuple = ()) -> int:
        """Sources whose input rows a unit uploads at once (sources not kept on the device): every source of the unit
        when their rows fit with the work of the unit, else as many as the room left holds, each with its float64
        source rows of a chunk (at least one). held: bytes of the work of the unit that the device already holds
        (the buffer of the source rows). later: tensors of its block that the device does not hold yet (a plan
        before the work: the target rows of the block and its shifted targets), counted in segments of their own as
        the unit finds them when it runs (the room it reads then leaves out the segments of the block, also their free
        parts; counted with the tensors of the unit, a plan at 0.3 of the peak of a test of 400 variables found the
        rows of every source at once beside the block, and the unit then found no room for them nor for the
        buffer)."""
        row = self.T * (8 if self.x.dtype == np.float64 else 4)
        room = _call_room(d.dev) + int(held) - (device_reserved_bytes(d.dev, *later) if later else 0)
        unit = self.unit_tensors(combos, tb)
        if not held and fits(room, *unit, n_src * row, device=d.dev):
            return n_src
        if not held and not later and blocks_fit(room, *unit, n_src * row, free_blocks=plan_free_blocks(d.dev)):
            return n_src                    # (in the free parts of the segments held already, as the allocator does)
        # each source of a piece: its input row and its float64 source rows of a chunk (with the buffer, a piece makes
        # its rows of a chunk before they go into the buffer, also when the piece holds every source)
        per_source = combos // max(1, n_src)
        per = (row, per_source * self.l * self.geometry.max_chunk * 8)
        piece = tensor_items(n_src, per, room, held=unit, device=d.dev)
        if piece < n_src and not later:
            # (in the free parts of the segments held already, as the allocator places them: at 0.3 of the peak of a
            # test of 400 variables on the RTX PRO 6000 the new segments alone gave pieces of one source, 3,121 of them)
            piece = max(piece, placed_items(n_src, lambda k: unit + tuple(k * v for v in per), room,
                                            plan_free_blocks(d.dev)))
        return piece

    def source_pieces(self, d, i0, i1, n_surrogates, piece, off, mean=None, sd=None, ci=None, buffer=None):
        """The segment statistics (mean, sd; ci None) or the float64 source rows of chunk ci of the combos of the
        sources i0 .. i1 (n_surrogates surrogates each; in the front of buffer), from their input rows uploaded in pieces of
        piece sources: each statistic and each value is made from its own row and offset, so the pieces give the
        bits of one call."""
        mod = self.module
        l = self.l
        n_rows, nc = (i1 - i0) * n_surrogates * l, (0 if ci is None else int(d.cols[ci].numel()))
        rows = None if ci is None else buffer[:n_rows * nc].view(n_rows, nc)
        parts = []
        for a in range(i0, i1, piece):
            b = min(i1, a + piece)
            raw = torch.from_numpy(self.host_rows(None, index=self.src[a:b])).to(d.dev)
            row_of = torch.as_tensor(np.repeat(np.arange(b - a, dtype=np.int32), n_surrogates), device=d.dev)
            c0, c1 = (a - i0) * n_surrogates, (b - i0) * n_surrogates
            if ci is None:
                parts.append(mod.segment_stats(raw, row_of, off[c0:c1].contiguous(), d.seg_start, d.seg_len,
                                               self.method))
            else:
                part = mod.source_rows(raw, row_of, off[c0:c1].contiguous(), mean[c0:c1].contiguous(),
                                       sd[c0:c1].contiguous(), d.lags, d.cols[ci], d.segv[ci], d.seg_start,
                                       d.seg_len, self.method, self.standardize)
                rows[c0 * l:c1 * l] = part
                del part
            del raw, row_of
        if ci is None:
            return torch.cat([m for m, _ in parts]), torch.cat([v for _, v in parts])
        return rows

    def unit(self, d, blk, i0, i1, surrogates=None, store=None, offsets=None):
        """The surrogate TE of sources i0 .. i1 against the targets of blk for the surrogates s0 .. s1 (default all)
        into store[(i * tb + j) * S + s] (a new store of the unit by default); offsets: those of the combos when made
        before (sources x surrogates x segments)."""
        if self.sparse is not None and i0 >= self.ns - int(self.sparse['mask'].sum()):
            return self.sparse_unit(d, blk, i0, i1, surrogates, store, offsets)
        mod, g = self.module, self.geometry
        t0 = time.perf_counter()
        n_src = i1 - i0
        s0, s1 = (0, self.S) if surrogates is None else surrogates
        S, l, tb = s1 - s0, self.l, blk['tb']
        combos = n_src * S
        var = np.repeat(self.src[i0:i1], S)
        surr = np.tile(np.arange(s0, s1, dtype=np.int32), n_src)
        piece = n_src
        if d.src_raw is not None:
            raw = d.src_raw
            row_of = torch.as_tensor(np.repeat(np.arange(i0, i1, dtype=np.int32), S), device=d.dev)
        else:
            # the input rows of the sources from the host: all at once when they fit with the work of the unit, else
            # in pieces of sources made again for each chunk (each value of a row is made on its own: the same bits)
            # (the source rows of a chunk then go to one buffer of the device, made once and kept for the run, so
            # that the units do not leave their memory in pieces)
            buffer = getattr(d, 'rows_buffer', None)
            need = combos * l * g.max_chunk
            buffer = buffer if buffer is not None and buffer.numel() >= need else None
            piece = self.source_piece(d, n_src, combos, tb, 0 if buffer is None else 8 * need)
            if buffer is None and piece < n_src:
                d.rows_buffer = None
                # (the plan made it before the work where the input rows did not fit at once, reserve_rows_buffers;
                # here the room left by the work since then is short of them): the buffer takes its segment within
                # the room of the device, after the cached segments without a tensor are released when it does not
                # fit there
                from tenex.kernels import reserved_bytes
                if not blocks_fit(_room(d.dev), 8 * need, free_blocks=plan_free_blocks(d.dev)):
                    _release_cache(d.dev)
                if not blocks_fit(_room(d.dev), 8 * need, free_blocks=plan_free_blocks(d.dev)):
                    raise refusal(
                        "the Gaussian surrogate test", reserved_bytes(8 * need, device=d.dev), _room(d.dev), d.dev,
                        detail=f" for the source rows of a chunk of {n_src} sources ({combos} combos, the GEMM shape "
                               f"of the {self.path} path, which fixes its values)")
                buffer = d.rows_buffer = torch.empty(need, dtype=torch.float64, device=d.dev)
            raw = torch.from_numpy(self.host_rows(None, index=self.src[i0:i1])).to(d.dev) if buffer is None else None
            row_of = torch.as_tensor(np.repeat(np.arange(n_src, dtype=np.int32), S), device=d.dev)
        _note_pieces('source_pieces', -(-n_src // piece))
        var_t = torch.as_tensor(var, device=d.dev)
        off = offsets if offsets is not None else \
            mod.offsets(var_t, torch.as_tensor(surr, device=d.dev), d.seg_len, self.n, self.seed, self.method,
                        self.pair_len)
        if raw is None:
            mean, sd = self.source_pieces(d, i0, i1, S, piece, off)
        else:
            mean, sd = mod.segment_stats(raw, row_of, off, d.seg_start, d.seg_len, self.method)
        mc = self.mc_eff
        sacc = torch.zeros(combos * l * (2 + mc), dtype=torch.float64, device=d.dev)
        gram = torch.zeros(combos * (l * (l + 1) // 2) if l > 1 else 0, dtype=torch.float64, device=d.dev)
        G = None
        for ci, cols in enumerate(d.cols):
            if raw is None:
                rows = self.source_pieces(d, i0, i1, S, piece, off, mean, sd, ci, buffer)
            else:
                rows = mod.source_rows(raw, row_of, off, mean, sd, d.lags, cols, d.segv[ci], d.seg_start, d.seg_len,
                                       self.method, self.standardize)
            mod.row_moments(rows, d.C[ci] if mc else d.C_none, sacc)
            if l > 1:
                mod.lag_gram(rows, l, gram)
            t1 = time.perf_counter()
            if self.residues:
                planes, expo = self.gte.crt_residues(rows, self.n_moduli, self.crt_bits)
                tp = blk['TP'][ci]
                if isinstance(tp, dict):
                    prod = self.gte.crt_cross_windows(planes, expo, tp['windows'], tp['offsets'], tp['series'],
                                                      tp['delta'], tp['cols0'], self.T, self.method, tp['expo'],
                                                      self.n_moduli, self.crt_bits, rows.shape[1])
                else:
                    tp_planes, tp_expo = tp
                    prod = self.gte.crt_cross_residues(planes, expo, tp_planes, tp_expo, self.n_moduli,
                                                       self.crt_bits, rows.shape[1])
                del planes, expo
            else:
                prod = _cross(self.gte, rows, blk['TP'][ci], self.path, self.crt_bits)
            self.tick('gemm', t1)
            if G is None:
                G = prod
            else:
                G.add_(prod)
            del rows, prod
        if store is None:
            store = torch.empty(n_src * tb * self.S, dtype=torch.float32, device=d.dev)
        mod.pair_te(G, combos, l, tb, self.k_eff, mc, float(g.n_samples), sacc, gram, blk['tacc'],
                    d.cacc if mc else d.C_none, blk['L'],
                    blk['keep'], blk['wF'], blk['rF'], var_t, blk['j0'], S, store, self.S, s0)
        del G, sacc, gram, off, mean, sd
        self.tick('surrogates', t0)
        return store


def _sparse_plan(inputs, handoff):
    """The sparse route of the observed call (its path_choice['sparse']['mask'] over the sources, and its host CSR and
    shape from gaussian_te.sparse_handoff), which the surrogates of the sparse sources follow with one segment. None
    when no source took it. With several segments every surrogate takes the GEMM path (docs/compute.md)."""
    mask = None if not handoff else handoff.get('mask')
    if mask is None or not np.asarray(mask).any() or handoff.get('csr') is None:
        return None
    n_time = inputs['data'].shape[0] if inputs['sample_major'] else inputs['data'].shape[1]
    if len(gaussian_te.segment_starts(inputs['segments'], n_time)) != 1:
        return None
    return dict(mask=np.asarray(handoff['mask'], dtype=bool), csr=handoff['csr'], shape=handoff['shape'])


def _in_run_stage(fn):
    """run() inside the stage of the launch reserve of the kernels of the test (gaussian_te.launch_stage: every group
    of the surrogate module), whose plans read the reserve through stage_launch_reserve of that module."""
    import functools

    @functools.wraps(fn)
    def call(*args, **options):
        module = _module()
        with gaussian_te.launch_stage(module, sum(int(bit) for bit in module.stack_groups().values())):
            return fn(*args, **options)
    return call


@default_host_arithmetic(pool=device_on_host(3, 'devices'))
@_in_run_stage
@counts_call_code
def run(inputs, settings, path, devices, observed, store_mode=None, sparse=None):
    """The surrogate test on the resolved inputs of compute(density='gaussian'); see the module docstring.

    inputs   : dict(data, sample_major, src_idx, segments, conditions ((m, T) rows as resolved by the engine, or
               None), tau, history, history_step, source_lags, segment_standardize and, optional, gemm_precision of
               the observed call (else the level of path, which is that of the default 'float64' and of every path
               below float64))
    settings : n_surrogates, seed, shuffle_method, p_method, n_strata, min_distinct, fdr, shift_targets
    path     : the GEMM path (gaussian_te_paths canonical name) of the observed TE
    devices  : CUDA device indices
    observed : (n_sources, n_vars) float32 observed TE (the rows of the sources)
    store_mode : None (from the sizes), or 'device', 'host' or 'recompute' (the pooled null only; for the tests)
    sparse   : the dict of gaussian_te.sparse_handoff() of the observed call (the values and the conditions it read
               and its route for each source), or None
    Returns a dict of host arrays (n_sources, n_vars): mean, std, effective, p (float32), significant and valid
    (bool), with the plan and the timings.
    """
    _start_run()
    t_start = time.perf_counter()
    check_settings(settings)
    for name in ('tau', 'history', 'history_step'):
        value = inputs[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
    # Python integers (a NumPy integer type would carry its range into the sizes of the run)
    inputs = dict(inputs, tau=int(inputs['tau']), history=int(inputs['history']),
                  history_step=int(inputs['history_step']))
    devices = list(devices)
    # the host arrays of the statistics of every pair, before any work
    check_host(len(inputs['src_idx']), int(np.shape(inputs['data'])[1 if inputs['sample_major'] else 0]),
               settings['p_method'])
    # the input values as given, before any centered copy (the exact test of the pairs with |r| = 1); compressed gene
    # rows (a tenex.native.SparseRows) are read in blocks of rows, never made dense as a whole
    exact_data = inputs['data']
    inputs = dict(inputs, data=_as_input(inputs['data'], inputs['sample_major']))
    exact_conditions = None
    if inputs['conditions'] is not None:
        exact_conditions = gaussian_te._conditions(
            inputs['conditions'], np.shape(inputs['data'])[0 if inputs['sample_major'] else 1])
        if exact_conditions.shape[0] == 0:
            exact_conditions = None
    inputs = dict(inputs, exact_data=exact_data, exact_conditions=exact_conditions)
    # what the exact filter of the units keeps once on each device (gaussian_te_degenerate.prepare: the tables of its
    # residues and the cuBLAS workspace of PyTorch), made before the room is read; in a thread of its own for each
    # device (run_threads), whose cuBLAS handle (with its workspace) the worker thread of the device then takes from
    # the pool of PyTorch
    from tenex import gaussian_te_degenerate
    # (first the cached segments of a device go back to it when its free memory does not hold the handle and the launch
    # of the units: a tensor that the run keeps placed in a cached segment splits it, and a split segment never goes
    # back, so the free memory would stay below the launch; the cache that a step before the test filled was refused
    # with 0 bytes available, RTX 2080 Ti)
    for dv in devices:
        gaussian_te.room_parts(dv, _call_launch(dv))
    run_threads(gaussian_te_degenerate.prepare, [(torch.device('cuda', dv),) for dv in devices])
    free = {}
    for dv in devices:
        free[dv] = _call_room(dv)            # (the units of the run call the native GEMM with a cuBLAS handle)
    if sparse is not None and sparse.get('data') is not None:
        # the values the observed call read on its GPU routes (the input, or its float64 copy with the variables far
        # from zero centered or scaled and, with segment_standardize=False, the constant ones read as 0) and the
        # condition rows it read: the surrogates read the same values on every route, and the CSR of the sparse
        # sources was made from them
        inputs = dict(inputs, data=_as_input(sparse['data'], inputs['sample_major']))
        if 'conditions' in sparse:
            inputs['conditions'] = sparse['conditions']
        if 'scaled_data' in sparse:
            # the values of the heavy-tail rule of the observed call (scaled, not centered)
            inputs['scaled_data'] = _as_input(sparse['scaled_data'], inputs['sample_major'])
            inputs['scaled_conditions'] = sparse.get('scaled_conditions')
    else:
        # without the values of the observed call: those of compute() (read_values) at its gemm_precision
        level = inputs.get('gemm_precision') or gaussian_te_paths.PATH_LEVEL.get(path, 'float64')
        if level not in gaussian_te_paths.PRECISIONS:
            raise ValueError(f"gemm_precision must be one of {gaussian_te_paths.PRECISIONS}; got {level!r}")
        x = inputs['data']
        n_time = x.shape[0] if inputs['sample_major'] else x.shape[1]
        cond = gaussian_te._conditions(inputs['conditions'], n_time)
        starts = gaussian_te.segment_starts(inputs['segments'], n_time)
        if isinstance(x, _Input) or not _whole_read_fits(x):
            # the rules of read_values applied to each block of rows (the same values, no copy of the whole)
            x, cond, scaled_x, scaled_cond = _read_input(x.data if isinstance(x, _Input) else x, cond, starts,
                                                         bool(inputs['segment_standardize']), inputs['sample_major'],
                                                         level)
        else:
            x = np.asarray(x)
            if x.dtype not in (np.float32, np.float64) or not x.flags.c_contiguous:
                x = np.ascontiguousarray(x, dtype=np.float32 if x.dtype == np.float32 else np.float64)
            x, cond, info = gaussian_te.read_values(x, cond, starts, bool(inputs['segment_standardize']),
                                                    inputs['sample_major'], level)
            scaled_x, scaled_cond = info['scaled_data'], info['scaled_condition_values']
        inputs = dict(inputs, data=x, conditions=None if inputs['conditions'] is None else cond,
                      scaled_data=scaled_x, scaled_conditions=None if inputs['conditions'] is None else scaled_cond)
    x = inputs['data']
    data_bytes = x.nbytes
    src_bytes = len(inputs['src_idx']) * (x.shape[0] if inputs['sample_major'] else x.shape[1]) * \
        (8 if x.dtype == np.float64 else 4)
    p_method = settings['p_method']
    pooled = p_method == 'pooled'
    n_vars = x.shape[1] if inputs['sample_major'] else x.shape[0]
    if p_method == 'scaled_chi2':               # the tested pairs: every source against the other variables
        notice = few_surrogates_notice(int(settings['n_surrogates']), len(inputs['src_idx']) * (n_vars - 1),
                                       float(settings['fdr']))
        if notice is not None:
            warn(notice, UserWarning)
    store_total = len(inputs['src_idx']) * n_vars * int(settings['n_surrogates']) * 4
    if store_mode not in (None, 'device', 'host', 'recompute'):
        raise ValueError(f"store_mode must be 'device', 'host' or 'recompute'; got {store_mode!r}")
    shift_targets = settings.get('shift_targets')
    if shift_targets is None:                   # every variable shifted unless conditions describe the targets
        shift_targets = inputs['conditions'] is None
    sparse = _sparse_plan(inputs, sparse)
    n_t = x.shape[0] if inputs['sample_major'] else x.shape[1]
    # the input row of each source that a unit uploads when the source rows are not kept on the devices
    raw_row = n_t * x.dtype.itemsize
    int8_path = path in gaussian_te_paths.INT8_PATHS
    if int8_path and INT8_UNIT_SHARE is None:
        # the arrays each device keeps for the run: the conditions and the projection rows of the exact filter with
        # their copies placed at each delta (gaussian_te_degenerate.Projector): the conditions and their residues,
        # the projection rows of each of the two primes
        n_c = 0 if inputs['conditions'] is None else int(np.shape(inputs['conditions'])[0])
        k_l = int(inputs['history']) + len(gaussian_te.source_lag_tuple(inputs['source_lags']))
        m_t = 2 + 2 * n_c + k_l
        filter_kept = device_reserved_bytes(list(devices), 8 * n_t * n_c, 8 * n_t * n_c,
                                            *(8 * n_t * m_t * (2 + k_l),) * 2)
    else:
        filter_kept = 0
    problem = store_total + n_vars * n_t * 8

    def int8_specs(left):
        """The (budget, unit_budget) of the int8 units within `left` bytes: the products of a unit first (up to the
        measured INT8_UNIT_MAX), the rows of its block from the rest; when less is left than the smallest of these
        (INT8_UNIT_MIN products and the rows of a block of UNIT_BYTES), both take their part of what is left, and the
        products take the share of the rule or a half, a quarter, ... of it down to 1/64 (the candidates of the fewest
        units: below the floors the rows of a block meet the granularity of the PyTorch allocator, whose tensors of 1
        to 10 MiB take segments of 20 MiB, so a little less for the products can leave a segment for the rows of many
        more targets; at 0.35 of the peak of a test of 400 variables, 25 MB left: 5 MB for the products left 20.1 MB
        for the rows, one segment of 20 MiB too few, and blocks of 7 targets). The bits do not depend on the units."""
        unit_floor, budget_floor = INT8_UNIT_MIN, UNIT_BYTES
        least_int8 = INT8_UNIT_MIN + TARGET_ROWS_SHARE * UNIT_BYTES
        if left < least_int8:
            unit_floor, budget_floor = (value * max(0, left) / least_int8 for value in (INT8_UNIT_MIN, UNIT_BYTES))
        unit_budget = int(max(unit_floor, min(INT8_UNIT_MAX, UNIT_FACTOR * problem,
                                              left - TARGET_ROWS_SHARE * UNIT_BYTES)))
        budget = int(max(budget_floor, min((left - unit_budget) / TARGET_ROWS_SHARE, INT8_BLOCK_MAX or left,
                                           WORKSPACE_FACTOR * problem)))
        if left >= least_int8:
            return [(budget, min(unit_budget, budget))]
        specs = []
        for halving in range(7):
            ub = max(1, unit_budget >> halving)
            b = int(max(budget_floor, min((left - ub) / TARGET_ROWS_SHARE, INT8_BLOCK_MAX or left,
                                          WORKSPACE_FACTOR * problem)))
            specs.append((b, min(ub, b)))
        return specs

    shape_run = []                       # (the run whose shapes count the units of the int8 candidates)
    # (the cost of a unit in pieces on the devices of the run, PLAN_UNIT_RATIO: int8_plan and the route take the lowest
    # cost)
    ratio = plan_unit_ratio(devices[0])

    def plan_cost(r):
        """(cost, units, pieces) of the run r: ratio x units + its pieces, units x passes x filter parts, as its plan
        counted them (int8_plan; one pass and one part where the run counts them itself)."""
        units = len(r.groups) * len(r.blocks)
        chunk = getattr(r, 'planned_filter_chunk', None)
        pieces = units * (getattr(r, 'planned_passes', None) or 1) * (-(-r.S // chunk) if chunk else 1)
        return (ratio * units + pieces, units, pieces)
    int8_units = {}

    def ladder_plan(found, left, src_resident):
        """(passes, chunk) of the plan `found` of a room of the ladder (int8_plan) within `left` bytes, from the shapes,
        or None when it does not fit there: the passes of the stores of the groups of its largest block, with the
        sizes and the rule of group_passes (pass_sizes, pass_partition), and the surrogates of a chunk of the exact
        filter of its largest unit beside the stores of its largest pass and the target rows of its block
        (filter_chunk). The run takes both (group_passes at the room of the plan, the chunks of the filter), so the
        plan reports what it counted. A plan whose stores alone were checked ran them in 4 passes where its plan said
        1 (gaussian_surrogate family of the edge gate, 54 pages on the RTX PRO 6000); a filter bound at every surrogate
        at once, and stores in one pass, left only the rooms of 1,798 and 3,364 units (31 to 58 s a call, where 56 units
        took about 1 s)."""
        base = shape_run[0]
        group, tb = int(found[5]), int(found[6])
        n_sparse = 0 if base.sparse is None else int(base.sparse['mask'].sum())
        n_dense = base.ns - n_sparse
        dense = [(a, min(n_dense, a + group)) for a in range(0, n_dense, group)]
        sparse = [(a, min(base.ns, a + group)) for a in range(n_dense, base.ns, group)]
        need, held = base.pass_sizes([b - a for a, b in dense + sparse], tb, min(group, n_dense), src_resident)
        if sparse:
            held += max((base.sparse_batch_sizes(a, b, 0, tb) for a, b in sparse), key=sum)
        # (beside the held free blocks of the devices of the run, which the plan reads before the work: the same blocks
        # for every room of the ladder, so the pieces still never grow with the room)
        passes = pass_partition(need, held, int(left), device=base.devices)
        stores = [tuple(v for i in part for v in need[i]) for part in passes]
        if not all(fits(int(left), *part, *held, device=base.devices) for part in stores):
            return None
        widest = max(stores, key=lambda part: device_reserved_bytes(base.devices, *part)) if stores else ()
        chunk = base.filter_chunk(min(group, base.ns), tb, int(left), widest + base.block_sizes(tb))
        return (max(1, len(passes)), chunk) if chunk else None

    def int8_plan(left, src_resident):
        """(units, budget, unit_budget, room, taken, chunk) of the int8 plan within `left` bytes, monotone in `left`: of
        the rooms of a fixed ladder (INT8_LADDER_BASE times INT8_LADDER_RATIO to a power) at most `left`, the plan of
        the room whose candidates (int8_specs, planned within that room) take the fewest units, that leaves what a
        block of its plan holds beside it (units_of) within `left`, and of those
        the plan of the fewest pieces, its units times the passes of its stores times the parts of its exact filter
        (ladder_plan: from the shapes), the smallest such room of equal pieces (taken True, with the chunk of the
        filter and the passes); else the plan of the smallest room (taken False: the run counts them). A larger `left`
        has every room that a smaller one has, with no more passes and a larger chunk for each, so the pieces never
        grow with the room (the edge gate: units, group_passes and exact_filter compare by their product). The units of the rule of one room rose and
        fell with the room (12 units at 46 pages and 16 at 50 for a test of 400 variables on the RTX 2080 Ti), and the
        plan of a room just below `left` left its stores no room (56 units in one pass at 26 pages, then 32 units with
        their stores in 8 passes at 30; with the stores alone left beside the room, 4 passes at 34 pages). The bits do
        not depend on the units."""
        # (the rooms of the ladder count the same shapes beside the held free blocks of the devices, which nothing
        # allocates or frees while they are planned: read once, frozen_free_blocks)
        with frozen_free_blocks():
            if not shape_run:
                shape_run.append(_Run(inputs, settings, path, devices, observed, None, None, shift_targets, sparse,
                                      None))
            base = shape_run[0]
            rooms, room = [], float(INT8_LADDER_BASE)
            while room <= left:
                rooms.append(int(room))
                room *= INT8_LADDER_RATIO
            best, fitting = None, []
            rooms = rooms or [int(max(0, left))]
            for room in rooms:
                key = (room, bool(src_resident))
                if key not in int8_units:
                    found = None
                    for budget, unit_budget in int8_specs(room):
                        units, stores, group, tb = base.units_of(budget, unit_budget, INT8_TARGET_BLOCK,
                                                                 0 if src_resident else raw_row, room)
                        if found is None or units < found[0]:
                            found = (units, budget, unit_budget, room, stores, group, tb)
                    int8_units[key] = found
                found = int8_units[key]
                # (a room whose plan leaves the stores and the shifted targets of a block beside it: the products of a
                # unit take the room of the plan, so a plan of a room just below `left` left its stores no room and ran
                # them in passes; and the passes of its stores and the chunks of its exact filter within `left`,
                # ladder_plan: of those, the fewest pieces, units x passes x filter parts, one grid)
                if room + found[4] > left:
                    continue
                fitting.append(found)
            # (the lowest cost, then the fewest units, then the fewest pieces, then the smallest room. Every unit takes
            # at least one piece, so a room costs at least (ratio + 1) x its units: the rooms are planned in the order
            # of that bound, and a bound above the lowest cost found ends the search with the plan that a scan of every
            # room gives. Planning every room of every route made a call of 0.2 s take 75 ms more (214 pages of the
            # gaussian_surrogate family on the RTX PRO 6000))
            for found in sorted(fitting, key=lambda f: ((ratio + 1) * f[0], f[3])):
                if best is not None and (ratio + 1) * found[0] > best[0][0]:
                    break
                planned = ladder_plan(found, left, src_resident)
                if planned:
                    passes, chunk = planned
                    pieces = found[0] * passes * -(-base.S // chunk)
                    key = (ratio * found[0] + pieces, found[0], pieces, found[3])
                    if best is None or key < best[0]:
                        best = (key, found, chunk, passes)
            if best is None:                         # (no room leaves the stores: the plan of the smallest room)
                return int8_units[(rooms[0], bool(src_resident))][:4] + (False, None, None)
            return best[1][:4] + (True, best[2], best[3])

    def plan_of(devices, taken, share, src_resident):
        """The plan of the units beside taken bytes of input and share bytes of stores on the smallest device:
        the run."""
        budget, max_block, unit_budget, room, ladder, chunk, passes = None, None, None, None, None, None, None
        if int8_path:
            left = min(free[dv] for dv in devices) - taken - share - filter_kept
            if INT8_UNIT_SHARE is not None:
                budget = int(max(UNIT_BYTES, min(INT8_UNIT_SHARE * left, INT8_BLOCK_MAX or left,
                                                 WORKSPACE_FACTOR * problem)))
                unit_budget = int(max(INT8_UNIT_MIN, min(budget, INT8_UNIT_MAX, UNIT_FACTOR * problem)))
            else:
                _, budget, unit_budget, room, taken, chunk, passes = int8_plan(left, src_resident)
                ladder = 'room' if taken else 'smallest room'
            max_block = INT8_TARGET_BLOCK
        r = _Run(inputs, settings, path, devices, observed, budget, max_block, shift_targets, sparse, unit_budget,
                 source_row_bytes=0 if src_resident else raw_row, room=room)
        r.ladder = ladder
        # (the surrogates of a chunk of the exact filter that the plan of a room of the ladder takes; None: the
        # filter sizes its chunks at run time)
        r.planned_filter_chunk = chunk if ladder == 'room' else None
        # (the room at which the plan counted the passes of the stores: group_passes takes it)
        r.planned_pass_room = int(left) if ladder == 'room' else None
        r.planned_passes = passes if ladder == 'room' else None
        return r

    def fits_beside(r, taken_sizes, src_resident, stores=False, held=None):
        """Whether the work of a unit of the plan (work_bytes, in the segments of the PyTorch allocator) fits every
        device beside the input it keeps (taken_sizes) and, with stores, the stores of the blocks dealt to it. The int8
        units of the plan take the rest of the room (plan_of). held: the free blocks of the segments that each device
        holds with tensors (plan_free_blocks), which the input and the stores take first."""
        work = r.work_bytes(src_resident, filter_kept=bool(filter_kept))
        return all(reserved_bytes(*taken_sizes, *(r.store_sizes(i) if stores else ()),
                                  free_blocks=None if held is None else held[dv]) + filter_kept + work
                   <= free[dv] for i, dv in enumerate(r.devices))

    while True:
        # the input (and the rows of the sources) on each device when it fits there beside the work of a unit of the
        # plan, else the rows of each block from the host (the input and the source rows are one tensor each on a
        # device, counted in the segments of the PyTorch allocator)
        free_min = min(free[dv] for dv in devices)
        if RESIDENT_DATA_SHARE is not None:
            src_resident = all(src_bytes <= RESIDENT_DATA_SHARE * free[dv] for dv in devices)
            resident = all(data_bytes <= RESIDENT_DATA_SHARE * free[dv] for dv in devices)
            options = ((resident, src_resident),)
        else:
            options = ((True, True), (False, True), (False, False))
        # The first option that fits, of the input and the source rows kept, the source rows kept, and neither: the
        # paths other than int8 keep the units of their rule whatever the input takes. On the int8 paths an option that
        # keeps rows on the devices is taken only when its plan is one unit: the room that the rows take would make
        # more units, and the choice of the fewest units (the input kept first of equal counts) went back and forth
        # between the routes as the room grew (six times between 22 and 158 pages for a test of 400 variables on the
        # RTX 2080 Ti), with more units on the larger room. Taken at one unit, a route that keeps rows stays for every
        # larger room, and it takes no more units than the room without the rows gave (an input that left its units
        # little room made blocks of one target, 160,000 units, more than 20 minutes, at 0.25 of the peak of a test of
        # 400 variables on the RTX PRO 6000; the rows of a unit from the host cost less than so many more units).
        # On the int8 paths with the pooled null and no fixed shares, every route that fits is planned and the run takes
        # the lowest cost (plan_cost; the stores made again cost their work twice), then the fewest units, the fewest
        # pieces and the fixed order of the routes (the rows kept first, the stores on the devices first). The routes
        # that fit only grow with the room and the cost of each never rises, so the cost of the run never rises (the
        # edge gate). A route taken at its first fit kept its rows on the device at a cost of 5 filter parts where the
        # host route took 4 (214 and 222 pages of the gaussian_surrogate family on the RTX PRO 6000).
        joint = None
        if int8_path and pooled and store_mode is None and RESIDENT_DATA_SHARE is None and \
                DEVICE_STORE_SHARE is None:
            from tenex.inference.surrogate_testing import _available_host_bytes
            avail = _available_host_bytes()
            on_host = avail is None or (store_total <= HOST_STORE_SHARE * avail if HOST_STORE_SHARE is not None else
                                        store_total + PAIR_HOST_BYTES * len(inputs['src_idx']) * n_vars <= avail)
            # (the input and the source rows that a route keeps take the free blocks of the segments that each device
            # holds with tensors first, as the allocator places them, in the order of their uploads: the rows of the
            # sources, then the input. Counted in new segments alone, the input of a test of 400 variables took a
            # segment of 20 MiB that it never took, the rows went to the free part of the segment of the cuBLAS
            # workspace of PyTorch, and the units planned again after the uploads were fewer than those whose cost
            # the route had compared: the cost of the run rose from 176.7 to 208.7 at 52 pages, and at 114 the host
            # route was taken at 30.6 where the input kept gave 26.7 (RTX 2080 Ti))
            held = {dv: plan_free_blocks(dv) for dv in devices}
            for order, option in enumerate(options):
                resident, src_resident = option
                taken_sizes = (src_bytes if src_resident else 0, data_bytes if resident else 0)
                taken = max(reserved_bytes(*taken_sizes, free_blocks=held[dv]) for dv in devices)
                r = plan_of(devices, taken, 0, src_resident)
                candidates = []
                if fits_beside(r, taken_sizes, src_resident, held=held):
                    candidates.append((r, 'host' if on_host else 'recompute', 0, 1))
                share = r.store_bytes()
                for _ in range(8):
                    r_dev = plan_of(devices, taken, share, src_resident)
                    need = r_dev.store_bytes()
                    if need <= share:
                        if fits_beside(r_dev, taken_sizes, src_resident, stores=True, held=held):
                            candidates.append((r_dev, 'device', share, 0))
                        break
                    share = need
                for rr, mode_of, share_of, later in candidates:
                    cost, units, pieces = plan_cost(rr)
                    if mode_of == 'recompute':
                        cost *= 2
                    cost += route_cost(devices[0], bool(option[0]), mode_of == 'device')
                    key = (cost, units, pieces, 2 * order + later)
                    if joint is None or key < joint[0]:
                        joint = (key, option, taken_sizes, taken, rr, mode_of, share_of)
        chosen = None if joint is None else joint[1:5]
        for option in (() if joint is not None else options):
            resident, src_resident = option
            taken_sizes = (data_bytes if resident else 0, src_bytes if src_resident else 0)
            taken = device_reserved_bytes(list(devices), *taken_sizes)
            r = plan_of(devices, taken, 0, src_resident)
            last = option == options[-1]
            if last or (fits_beside(r, taken_sizes, src_resident) and
                        (not int8_path or len(r.groups) * len(r.blocks) == 1)):
                chosen = (option, taken_sizes, taken, r)                    # (none fits: the last, refused below)
                break
        (resident, src_resident), taken_sizes, taken, r = chosen
        # where the surrogate values live between the two passes of the pooled null (decided before the run): on the
        # devices when the stores of the blocks dealt to each fit there beside the input it keeps and the work of a
        # unit, else in host memory when they fit there with the statistics of the pairs, else made again
        mode = store_mode
        share = 0
        if not pooled:
            mode = 'none'
        elif joint is not None:
            mode, share = joint[5], joint[6]
        elif mode is None:
            from tenex.inference.surrogate_testing import _available_host_bytes
            avail = _available_host_bytes()
            if HOST_STORE_SHARE is not None:
                on_host = avail is None or store_total <= HOST_STORE_SHARE * avail
            else:
                on_host = avail is None or store_total + PAIR_HOST_BYTES * len(inputs['src_idx']) * n_vars <= avail
            on_device = False
            if DEVICE_STORE_SHARE is not None:
                # (tests: the older rule, 1.25 times an even share beside UNIT_BYTES)
                on_device = 1.25 * store_total / len(devices) + UNIT_BYTES + taken <= DEVICE_STORE_SHARE * free_min
                share = int(1.25 * store_total / len(devices)) if on_device else 0
            else:
                # the stores of the blocks dealt to each device in the segments of the PyTorch allocator: on the int8
                # paths they take part of the room of the units, which changes the blocks, so the plan is made again
                # until the stores it deals fit what it set aside for them
                # The stores stay on the devices when the plan keeps its units beside them: in host memory they cost
                # one copy of each store to the device in the second pass whatever the units, while more units cost
                # their work in both passes (at 0.4 of the peak of a test of 400 variables on the RTX PRO 6000 the
                # stores on the device took 31 x 58 units instead of 104, and 31 s instead of 2.5 s). Without room in
                # host memory the stores take the devices with any units (made again, they would cost the work of
                # every unit twice).
                # On the int8 paths, with room for the stores in host memory, the stores stay on the devices only when
                # the plan beside them is one unit: the stores on the devices took more units than in host memory at
                # some rooms and not at others, so the route went back and forth as the room grew (stores on the
                # devices from 94 to 146 pages, in host memory from 150 to 157 and on the devices from 158, for a test
                # of 400 variables on the RTX 2080 Ti). Taken at one unit they stay for every larger room.
                share = r.store_bytes()
                for _ in range(8):
                    r_dev = plan_of(devices, taken, share, src_resident)
                    need = r_dev.store_bytes()
                    if need <= share:
                        units_dev = len(r_dev.groups) * len(r_dev.blocks)
                        on_device = fits_beside(r_dev, taken_sizes, src_resident, stores=True) and \
                            (not on_host or (units_dev == 1 if int8_path else
                                             units_dev <= len(r.groups) * len(r.blocks)))
                        break
                    share = need
                if on_device:
                    r = r_dev
                else:
                    share = 0
            mode = 'device' if on_device else ('host' if on_host else 'recompute')
        elif mode == 'device':
            share = r.store_bytes()
            r = plan_of(devices, taken, share, src_resident)
            share = max(share, r.store_bytes())
        if len(r.blocks) >= len(devices):
            break
        # the blocks of targets are dealt to the GPUs in turn: a GPU beyond the number of blocks would compute
        # nothing, so the run takes the first GPUs, one for each block, with the sizes of those GPUs
        devices = devices[:len(r.blocks)]
    device_share = share
    # the smallest unit of the plan with the target rows of its block must fit the room of the devices (before work)
    least = r.least_bytes(src_resident)
    room = free_min - taken - (device_share if mode == 'device' else 0)
    # (a refusal names the device whose room binds and states the need and the room with the cuBLAS handle that the
    # room leaves out there, both whole)
    smallest = min(devices, key=lambda dv: free[dv])
    if least > room:
        what = ('one surrogate of one source against one target' if path in gaussian_te_paths.INT8_PATHS else
                f'{r.dense_group or r.group} sources against {r.tb} targets: the GEMM shapes of the {path} path, '
                f'which fix its values')
        handle = _handle_part(smallest)
        beside = f" and the {handle:,} bytes of its cuBLAS handle" if handle else ""
        raise refusal("the Gaussian surrogate test", least + handle, max(0, room) + handle, smallest,
                      detail=f" for its smallest unit ({what}) with the target rows of its block ({least:,} bytes)"
                             f"{beside}")
    # ... and with it the smallest part of the exact filter of its surrogate pairs (mark_degenerate), before work
    exact_least = r.exact_filter_least()
    if least + exact_least > room:
        handle = _handle_part(smallest)
        beside = f" and the {handle:,} bytes of its cuBLAS handle" if handle else ""
        raise refusal(
            "the Gaussian surrogate test", least + exact_least + handle, max(0, room) + handle, smallest,
            detail=f" for its smallest unit with the target rows of its block ({least:,} bytes) and the smallest part "
                   f"of the exact filter of its surrogate pairs ({exact_least:,} bytes, one row of {r.T:,} samples "
                   f"with its residues){beside}")
    S, ns, n = r.S, r.ns, r.n
    states = {dv: _Device(r.module, dv, r.cond, r.geometry, None) for dv in r.devices}
    if src_resident:                            # the rows of the sources on each device, from blocks of host rows
        r.upload(states, 'src_raw', r.src)
    elif r.any_dense:                           # the buffer of the source rows of a chunk where a unit takes pieces
        r.reserve_rows_buffers(states)
    if resident:                                # the input on each device
        r.upload(states, 'data', None)
    if int8_path and INT8_UNIT_SHARE is None and (resident or src_resident):
        # The int8 units take the room that the devices have once the input is there. The plan counted the input in
        # new segments of the PyTorch allocator, but a tensor of 1 to 10 MiB takes the free part of a segment of 20
        # MiB that the process holds already (the one of the cuBLAS workspace of PyTorch, of 8 MiB on the RTX 2080
        # Ti), so the room after the uploads can be a segment larger than the plan counted (at 0.3 of the peak of a
        # test of 400 variables on the RTX 2080 Ti: 44 MB for the work instead of the 21 MB of the plan). The units
        # are planned again from it when that gives fewer (their bits do not depend on the units); stores on the
        # devices keep the blocks that they were counted for.
        for dv in r.devices:
            free[dv] = _call_room(dv)
        if mode != 'device':
            r_now = plan_of(r.devices, 0, 0, src_resident)
            # (the route of the lowest cost takes the plan of the lower cost, plan_cost; the other routes the fewer
            # units)
            if (plan_cost(r_now) < plan_cost(r)) if joint is not None else \
                    len(r_now.groups) * len(r_now.blocks) < len(r.groups) * len(r.blocks):
                r = r_now
    plan = dict(devices=[f'cuda:{d}' for d in r.devices], gemm_path=path,
                unit_bytes=r.budget if r.unit_budget is None else r.unit_budget,
                source_group=r.group, target_block=r.tb,
                units=len(r.groups) * len(r.blocks), chunks=len(r.geometry.chunks), n_samples=r.geometry.n_samples,
                store=mode, store_bytes=int(store_total), input_on_device=resident, sources_on_device=src_resident,
                shuffle_method=settings['shuffle_method'], p_method=p_method, shift_targets=r.shift_targets,
                sparse_sources=0 if r.sparse is None else int(r.sparse['mask'].sum()),
                shifted_rows=None if not r.shift_targets else ('gathered' if r.gather else 'rebuilt'),
                block_shift=r.block_shift)
    # (read-only, for the tests: last_plan)
    _note_pieces('units', plan['units'])
    _note_pieces('chunks', plan['chunks'])
    _LAST_PLAN.plan['route'] = (f"store {mode}/input {'device' if resident else 'host'}/sources "
                                f"{'device' if src_resident else 'host'}")
    _LAST_PLAN.plan['ladder'] = getattr(r, 'ladder', None)
    chunk = getattr(r, 'planned_filter_chunk', None)
    _LAST_PLAN.plan['filter_parts'] = -(-r.S // chunk) if chunk else None
    _LAST_PLAN.plan['passes'] = getattr(r, 'planned_passes', None)
    # (the cost that the route of the run minimized: the plan, twice for the stores made again, and the route)
    _LAST_PLAN.plan['cost'] = round(float(plan_cost(r)[0] * (2 if mode == 'recompute' else 1) +
                                          route_cost(devices[0], bool(resident), mode == 'device')), 3) \
        if int8_path else None

    kept = {}                                                     # (block, group) -> device store (device mode)

    def assigned(i):
        return [b for b in range(len(r.blocks)) if b % len(r.devices) == i]

    def pass_one(i, dv, blocks_done):
        d = states[dv]
        with torch.cuda.device(d.dev):
            for b in assigned(i):
                if not blocks_done.running():           # (an error of another device, or of the caller)
                    return
                b0, b1 = r.blocks[b]
                # the targets j0 .. j1 of a part of the block (the whole block unless the device has no room for it)
                for gi, i0, i1, j0, j1, store in r.block_units(d, b0, b1):
                    t0 = time.perf_counter()
                    obs = torch.from_numpy(np.ascontiguousarray(r.observed[i0:i1, j0:j1])).to(d.dev)
                    tst = torch.from_numpy(np.ascontiguousarray(r.tested[i0:i1, j0:j1]).view(np.uint8)).to(d.dev)
                    out = r.module.pair_statistics(store, obs.reshape(-1), tst.reshape(-1), S, r.min_distinct,
                                                   r.l if S >= SATTERTHWAITE_MIN_SURROGATES else 1, pooled)
                    shape = (i1 - i0, j1 - j0)
                    for dst, src in zip((mean32, std32, eff32, z64, mean64, ss64, valid, count_ge, scaled), out):
                        if dst is not None:
                            dst[i0:i1, j0:j1] = src.reshape(shape).cpu().numpy()
                    if mode == 'device' and (j0, j1) == (b0, b1):
                        kept[(b, gi)] = store
                    elif mode == 'device':                # the store of the block, filled part by part
                        whole = kept.get((b, gi))
                        if whole is None:
                            whole = kept[(b, gi)] = torch.empty((i1 - i0) * (b1 - b0) * S, dtype=torch.float32,
                                                                device=d.dev)
                        whole.view(i1 - i0, b1 - b0, S)[:, j0 - b0:j1 - b0] = store.view(i1 - i0, j1 - j0, S)
                    elif mode == 'host':
                        host_store[i0:i1, j0:j1] = store.reshape(i1 - i0, j1 - j0, S).cpu().numpy()
                    del store, out, obs, tst
                    r.tick('statistics', t0)
                blocks_done.add()

    def run_workers(fn, stage):
        """fn(i, device, blocks_done) on every device: the first error of a device is raised after the join, then a
        block of the targets that no device finished."""
        blocks_done = Progress(len(r.blocks))
        run_threads(gaussian_te._carrying_counts(fn, _RUN), [(i, dv, blocks_done) for i, dv in enumerate(r.devices)],
                    stop=blocks_done.stop)
        blocks_done.check(stage)

    # the exact test of the surrogate pairs with |r| = 1 before any store (exact_one): its host memory (the pooled
    # group of saturated segments and the bordering of minors of the pairs that need it) is checked here, so that a
    # refusal comes before the scores, and the stores of the passes take the marks (apply_marks)
    found_lists = [dict(degenerate=[], pending=[]) for _ in r.devices]

    def exact_one(i, dv, blocks_done):
        d = states[dv]
        with torch.cuda.device(d.dev):
            for b in assigned(i):
                if not blocks_done.running():           # (an error of another device, or of the caller)
                    return
                b0, b1 = r.blocks[b]
                for gi, (i0, i1) in enumerate(r.groups):
                    r.mark_degenerate(d, b0, b1, i0, i1, None, found=found_lists[i])
                blocks_done.add()
    # (the host arrays of the passes come after it: the exact test leaves them their bytes, host_need and the host
    # store)
    held = host_need(ns, n, p_method) + (4 * ns * n * S if mode == 'host' else 0)
    r.check_exact_host(held)
    run_workers(exact_one, 'the exact test of the Gaussian surrogate pairs')
    r.finish_marks(found_lists, held)
    found_lists.clear()
    from tenex.inference.surrogate_testing import _release_free_heap
    _release_free_heap()
    # per-pair outputs on the host (sources x targets): the statistics that the p_method reads (pair_host_bytes)
    mean32 = np.zeros((ns, n), dtype=np.float32)
    std32 = np.zeros((ns, n), dtype=np.float32)
    eff32 = np.zeros((ns, n), dtype=np.float32)
    z64 = np.full((ns, n), -np.inf) if pooled else None
    mean64 = np.zeros((ns, n)) if pooled else None
    ss64 = np.zeros((ns, n)) if pooled else None
    valid = np.zeros((ns, n), dtype=np.uint8)
    count_ge = np.zeros((ns, n), dtype=np.int32) if _reads_counts(p_method) else None
    scaled = np.ones((ns, n)) if p_method == 'scaled_chi2' else None
    host_store = np.empty((ns, n, S), dtype=np.float32) if mode == 'host' else None
    run_workers(pass_one, 'the statistics of the Gaussian surrogate test')
    # (the steps on whole (sources x targets) arrays below run in blocks of rows that the available host memory
    # holds: the same values)
    step = _host_rows_of(ns, 16 * n)
    # a surrogate TE of +inf (|r| = 1) makes the mean +inf: the effective TE of an observed TE of +inf is then 0
    # (inf - inf), and -inf for a finite one
    for a in range(0, ns, step):
        eff32[a:a + step][np.isposinf(mean32[a:a + step]) & np.isposinf(r.observed[a:a + step])] = 0.0
    plan['degenerate_surrogates'] = int(r.degenerate_surrogates)
    tested = r.tested
    ok = valid.view(bool)                          # 0 or 1: the same flags without a copy
    # pairs whose surrogates have no spread (and, for 'pooled', fewer than min_distinct distinct values)
    plan['pairs_not_valid'] = sum(int(np.count_nonzero(tested[a:a + step] & ~ok[a:a + step]))
                                  for a in range(0, ns, step))
    if p_method in ('scaled_chi2', 'mc'):
        p = np.empty((ns, n), dtype=np.float32)
        for a in range(0, ns, step):
            if p_method == 'scaled_chi2':          # a tail below the smallest positive float32 is stored as that value
                p[a:a + step] = np.maximum(scaled[a:a + step], gaussian_te.SMALLEST_P_VALUE)
            else:                                  # 'mc'
                p[a:a + step] = (1.0 + count_ge[a:a + step]) / (1.0 + S)
        scaled = None
    else:
        t0 = time.perf_counter()
        n_strata = int(settings['n_strata'])
        if n_strata == 1:
            strata = np.zeros((ns, n), dtype=np.int32)
            n_strata = 1
        else:
            k_all = nonzero_fraction(r.x, r.sample_major)
            strata = pair_strata(k_all[r.src], k_all, tested, n_strata)
        dev0 = torch.device('cuda', r.devices[0])
        # the valid pairs of each stratum (positions in the (ns, n) arrays, ascending), found in blocks of rows
        rows_step = _host_rows_of(ns, 2 * n)
        positions = [[] for _ in range(n_strata)]
        for a in range(0, ns, rows_step):
            ok_rows, strata_rows = ok[a:a + rows_step], strata[a:a + rows_step]
            for h in range(n_strata):
                positions[h].append(np.flatnonzero(ok_rows if n_strata == 1 else ok_rows & (strata_rows == h)) + a * n)
        positions = [np.concatenate(parts) if len(parts) > 1 else parts[0] for parts in positions]
        sizes = [len(idx) for idx in positions]
        bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        total_q = int(bounds[-1])
        # The observed z-scores of the valid pairs are sorted and located by the pool in ranges of these queries
        # (their concatenation in stratum order), as many at once as the devices hold: each range sorted on its
        # own, with the counts of its pool values; the count of the pool values at or above a query is the same
        # integer for any range that holds it, so the p-values do not depend on the ranges. A unit of the second
        # pass takes its statistics (21 bytes a pair) and its surrogate values (host mode: copied to the device;
        # recompute: made again with the work of a unit) besides them.
        unit_pairs = r.group * r.tb
        # (the mean, the sum of squares, the valid flag and the stratum of each pair of a unit: one tensor each)
        reserve = (8 * unit_pairs, 8 * unit_pairs, unit_pairs, 4 * unit_pairs)
        if mode == 'host':
            reserve += (4 * S * unit_pairs,)
        elif mode == 'recompute':
            reserve += (r.work_bytes(src_resident),)
        # (a unit made again calls the native GEMM, which holds its cuBLAS handle)
        pass_room = _call_room if mode == 'recompute' else _room
        q_step = max(1, total_q)
        if total_q:
            # (in the segments of the PyTorch allocator: the statistics and the surrogate values of a unit, then the
            # sorted value and the counter of each query; on the first device the peak of the sort, measured in
            # those segments)
            for dv in r.devices:
                q_step = min(q_step, tensor_items(total_q, (8, 8), pass_room(dv), held=reserve, device=dv))
            q_step = min(q_step, fitting_items(total_q, _pooled_sort_sizes, _room(dev0), device=dev0))
            if POOLED_QUERIES is not None:
                q_step = min(q_step, max(1, int(POOLED_QUERIES)))
        ranges = [(q0, min(total_q, q0 + q_step)) for q0 in range(0, total_q, q_step)]
        plan['pooled_ranges'] = len(ranges)
        _note_pieces('pooled_ranges', len(ranges))
        r.tick('pooled_setup', t0)

        def pass_two_of(sorted_q, first, final, tail_out):
            """The second pass for one range of queries: the counts of each device."""
            # the sorted queries reach the other devices through the host: a direct copy between two GPUs gives wrong
            # values on hosts whose peer copies are broken (RTX A5000 host, driver 580: 8,192 of 1,000,000 values)
            sorted_host = sorted_q.cpu() if len(r.devices) > 1 else None

            def pass_two(i, dv, blocks_done):
                d = states[dv]
                with torch.cuda.device(d.dev):
                    sz = sorted_q if sorted_q.device == torch.device(d.dev) else sorted_host.to(d.dev)
                    fz = torch.as_tensor(first, device=d.dev)
                    hits = torch.zeros(int(first[-1]) + n_strata, dtype=torch.int64, device=d.dev)
                    tail = torch.zeros(n_strata * (_TAIL_CELLS + 1), dtype=torch.int64, device=d.dev)
                    for b in assigned(i):
                        if not blocks_done.running():   # (an error of another device, or of the caller)
                            return
                        j0, j1 = r.blocks[b]
                        if mode == 'recompute':
                            # the stores made again, in parts of the targets of the block when the room has shrunk
                            units = r.block_units(d, j0, j1)
                        else:
                            units = ((gi, i0, i1, j0, j1, None) for gi, (i0, i1) in enumerate(r.groups))
                        for gi, i0, i1, c0, c1, store in units:
                            if mode == 'device':
                                store = kept.pop((b, gi)) if final else kept[(b, gi)]
                            elif mode == 'host':
                                store = torch.from_numpy(np.ascontiguousarray(host_store[i0:i1, j0:j1])).to(d.dev)
                            t0 = time.perf_counter()
                            sl = (slice(i0, i1), slice(c0, c1))

                            def dev_of(a):
                                return torch.from_numpy(np.ascontiguousarray(a[sl])).to(d.dev).reshape(-1)
                            r.module.pooled_hits(store.reshape(-1), dev_of(mean64), dev_of(ss64), dev_of(valid),
                                                 dev_of(strata), S, sz, fz, hits, tail)
                            del store
                            r.tick('pooled_counts', t0)
                        blocks_done.add()
                    del sz, fz
                    tail_out[dv] = (hits, tail)
            return pass_two

        p = np.ones((ns, n), dtype=np.float32)
        pf = p.reshape(-1)
        z_flat = z64.reshape(-1)
        tails = None
        for q0, q1 in ranges:
            t0 = time.perf_counter()
            first = np.zeros(n_strata + 1, dtype=np.int64)
            pieces, parts = [], []
            for h in range(n_strata):
                a, b = max(q0, int(bounds[h])), min(q1, int(bounds[h + 1]))
                first[h + 1] = first[h] + max(0, b - a)
                if b <= a:
                    continue
                idx = positions[h][a - int(bounds[h]):b - int(bounds[h])]
                q_sorted, q_order = torch.sort(torch.as_tensor(z_flat[idx], device=dev0))
                parts.append(q_sorted)
                pieces.append((h, idx, q_order.cpu()))
                del q_order
            sorted_q = torch.cat(parts) if len(parts) > 1 else parts[0]
            del parts
            r.tick('pooled_setup', t0)
            counts_of = {}
            run_workers(pass_two_of(sorted_q, first, (q1 == total_q), counts_of),
                        'the pooled counts of the Gaussian surrogate test')
            if len(counts_of) != len(r.devices):
                raise RuntimeError("the pooled counts of the Gaussian surrogate test: a device gave no counts, and "
                                   "no device raised an error")
            del sorted_q
            t0 = time.perf_counter()
            total = None
            range_tails = None
            for dv in r.devices:                      # integer counts: the sum does not depend on the order
                h_cpu, t_cpu = (a.cpu() for a in counts_of.pop(dv))
                total = h_cpu if total is None else total + h_cpu
                range_tails = t_cpu if range_tails is None else range_tails + t_cpu
            if tails is None:                         # every pool value is counted in the tail cells of each range
                tails = range_tails.numpy().reshape(n_strata, _TAIL_CELLS + 1)
            for h, idx, q_order in pieces:
                n_pool = sizes[h] * S
                c = total[first[h] + h: first[h + 1] + h + 1]
                ge_sorted = n_pool - torch.cumsum(c, 0)[:-1]
                ge = torch.empty_like(ge_sorted)
                ge[q_order] = ge_sorted
                ge = ge.numpy()
                ph = (1.0 + ge) / (1.0 + n_pool)
                beyond = ge == 0
                if beyond.any():
                    ph[beyond] = _tail_p_values(z_flat[idx[beyond]], tails[h], n_pool)
                pf[idx] = ph.astype(np.float32)
            del total, pieces
            r.tick('pooled_p_values', t0)
    # a pair above the bound of the p_method takes the Monte Carlo p-value of its own surrogates
    plan['pairs_monte_carlo'] = 0
    if p_method in MONTE_CARLO_BOUND:
        # the factors of compute(): of the values without conditions, of the series given the conditions with them
        # (a factor for the source role and one for the target role)
        g = r.geometry
        factor, target_factor = _heavy_tail_factors(_as_input(r.inputs.get('scaled_data', r.x), r.sample_major),
                                                    r.inputs.get('scaled_conditions'), g, r.standardize,
                                                    r.sample_major, r.src)
        bound = MONTE_CARLO_BOUND[p_method]
        if bound is None:
            bound = gaussian_te.heavy_tail_bound(factor, r.src, r.geometry.n_samples, float(settings['fdr']),
                                                 target_factor)
        plan['heavy_tail_bound'] = float(bound)
        for a, b, above in gaussian_te.heavy_tail_blocks(factor, r.src, r.geometry.n_samples, bound, target_factor):
            above &= tested[a:b]
            p[a:b][above] = ((1.0 + count_ge[a:b][above]) / (1.0 + S)).astype(np.float32)
            plan['pairs_monte_carlo'] += int(above.sum())
    count_ge = z64 = mean64 = ss64 = None
    for a in range(0, ns, step):
        p[a:a + step][~tested[a:a + step]] = 1.0
        if p_method == 'pooled':
            p[a:a + step][tested[a:a + step] & ~ok[a:a + step]] = 1.0
    if r.perm is not None:                       # the rows back in the order of the sources (in place)
        inv = np.argsort(r.perm)
        for array in (mean32, std32, eff32, p, ok, tested):
            _permute_rows(array, inv)
    # Benjamini-Hochberg over the tested pairs
    t0 = time.perf_counter()
    from tenex.inference import BH_HOST_BYTES
    from tenex.inference import bh_device_need
    from tenex.inference import bh_fdr_gpu
    from tenex.inference import bh_fdr_select
    from tenex.inference import _granules
    from tenex._memory_plan import host_room
    fdr = float(settings['fdr'])
    dev0 = torch.device('cuda', r.devices[0])
    m_tested = int(np.count_nonzero(tested))
    available = host_room()
    if _granules(4 * m_tested) + bh_device_need(m_tested) <= _room(dev0) and \
            (available is None or m_tested * BH_HOST_BYTES <= available):
        # every tested p-value sorted at once
        pt = torch.as_tensor(p[tested], device=dev0)
        adj = bh_fdr_gpu(pt, fdr).cpu().numpy()
        del pt
        sig = np.zeros((ns, n), dtype=bool)
        sig[tested] = adj < fdr
        del adj
    else:
        # the same edges from counts of the p-values in chunks (bh_fdr_select)
        sig = bh_fdr_select(p, fdr, tested, dev0)
    step = _host_rows_of(ns, n)                    # the comparison of a block of rows (one byte a pair)
    for a in range(0, ns, step):
        sig[a:a + step] &= eff32[a:a + step] > 0
    r.tick('bh', t0)
    for dstate in states.values():
        dstate.data = None
    r.timings['total'] = time.perf_counter() - t_start
    plan['timings'] = dict(r.timings)
    return dict(mean=mean32, std=std32, effective=eff32, p=p, significant=sig, plan=plan, timings=dict(r.timings),
                valid=ok)
