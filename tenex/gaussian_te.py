"""Gaussian transfer entropy (the TE of a linear Gaussian model, equal to Granger causality / (2 ln 2) in bits).

For a target x, a source y, lag tau and history k,

    TE(y -> x) = I(x(t + tau); y(t) | x(t), ..., x(t - k + 1), c(t + tau), c(t)) = -0.5 log2(1 - r^2)

where r is the partial correlation of x(t + tau) and y(t) given the own lags of x and the optional conditions c
(for example the log total counts of the cell, a factor shared by every gene).
Samples are pooled over segments (for example the time series of individual cells); a lag pair never crosses a
segment boundary, and every variable and condition is standardized within each segment by default.

The computation runs in native code in float64: C++ on the CPU, C++/CUDA on one or more GPUs. On the GPU the work
follows a plan fixed by the problem alone: the samples in chunks of at most CHUNK_SAMPLES (a longer segment is split
and standardized with its mean and sd from the whole segment), the sources in tiles of SOURCE_TILE and the targets in
tiles of target_tile (default_tile). Each native call computes one block (some source tiles x a range of target tiles,
usually every target) and streams the chunks through the device; within a chunk the targets go in steps of whole
target tiles, the sources of the chunk once. Its memory depends on the block, the step and the chunk length only; the
block sizes and the step follow the free memory of each device (or max_gpu_memory), and a smaller bound only means
more source blocks or smaller steps. The moments of every chunk are
added in chunk order, so the values do not depend on the blocks, on the devices or on their number. Several GPUs
share the blocks (a target or source split) or, for few sources and many samples, the chunks (a sample split, the
per-chunk moments added on the host in chunk order). The source x target products run on the GEMM path chosen for
the architecture (tenex.gaussian_te_paths). At the default level, gemm_precision='float64', this is the int8 CRT path
wherever int8 tensor cores pass the accuracy probe (the same bits on every GPU that runs it), otherwise DGEMM; the
int8 Ozaki slices and the FP64 emulation of cuBLAS are further float64-accurate paths that gemm_path can name.
gemm_precision='float32' or 'float16' selects a path of a lower accuracy level for these products only (compute
describes the levels); the z-scores and every other moment stay float64.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import os
import queue
import threading
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from tenex import gaussian_te_paths
from tenex import gaussian_te_degenerate
from tenex import _hooks
from tenex._memory_plan import counts_call_code
from tenex._storage import current as current_storage, mapped_outputs, runtime_memory
from tenex.kernels._loader import load_compiled
from tenex.native import SparseRows
from tenex.result import PairBlock
from tenex.result import _PairRows
from tenex.result import _Resident
from tenex.result import _to_host
from tenex._device_calls import carried
from tenex._device_calls import DeviceLeaseError
from tenex._device_calls import hold_for_call
from tenex._device_calls import hold_pending
from tenex._device_calls import held
from tenex._device_calls import scoped
from tenex._warnings import warn
from tenex._worker_pool import WorkItems
from tenex._worker_pool import run_threads
from tenex._host_arithmetic import default_host_arithmetic
from tenex._memory_plan import MemoryRefusal
from tenex._memory_plan import _call_code
from tenex._memory_plan import memory_refusal
from tenex._memory_plan import refusal
from tenex._memory_plan import stable_sort_sizes
from tenex._host_arithmetic import device_on_host
from tenex._device_copy import to_device

CHUNK_SAMPLES = 65536              # samples of a chunk of the plan (at most 131,072: exact int32 sums of the Ozaki path)
SOURCE_TILE = 256                  # sources of a source tile: the row count of every DGEMM
TILE = 64                          # unit of the target tile (default_tile gives a multiple of it)
# Device bytes that a call takes outside the buffers that call_bytes counts: the cuBLAS handle that every native call
# holds while it runs, its default workspace and its state, which cuBLAS allocates outside the allocator of PyTorch
# (blas_handle_bytes, measured once on each device: 66 MiB with cuBLAS 13 on an RTX PRO 6000). device_bound leaves it
# out of the bound of a call, once. A call that still finds too little memory (another process took it in the
# meantime) is split into smaller blocks and runs again (run_devices), with the same bits.
_HANDLE_BYTES = {}
_HANDLE_LOCK = threading.Lock()
# Measurements of the handle at most, until the smallest comes twice (blas_handle_bytes): an allocation of another
# process or thread between the two reads of the free memory raises the measurement of that window only.
HANDLE_MEASUREMENTS = 6
# Upper bound on cuBLAS handle memory (default workspace and state) by compute capability.
# Devices without a specific entry use the largest value (handle_bytes_bound).
# Clamping observed free-memory drops to this bound prevents unrelated concurrent allocations
# from distorting the measured handle footprint.
HANDLE_BYTES_MAX = {(7, 5): 10 << 20, (8, 6): 10 << 20, (12, 0): 66 << 20}
# Device memory taken outside the caching allocator by the first launches of the PyTorch kernels of the exact filter
# under lazy module loading (gaussian_te_degenerate._FILTER_LAUNCHES), indexed by compute capability: the largest
# reading over the builds pt215cu132, pt212cu132 and pt211cu128 of the free memory that the launches took in a fresh
# process (a CUDA context, then the launches; an empty kernel cache of the driver), three processes each with equal
# readings (PyTorch 2.15 loads the most: 154, 70 and 32 MiB, the others 8 to 12 MiB).
FILTER_FIRST_LAUNCH_BYTES = {(7, 5): 32 << 20, (8, 9): 70 << 20, (12, 0): 154 << 20}
# The host memory of the runtime of a route beyond the import of the package (initialize_route), for each build
# (the PyTorch and CUDA versions, major.minor) and GPU architecture (compute capability) on which it was measured.
# Readings: each option set of a call (outputs, conditions, source lags, history, segments with and without their
# standardization, sources, sample-major and sparse input, float64 input, every GEMM path at every level) in a fresh
# process in a cgroup of its own, three times or more, as the peak of the memory charged in the initialization (the
# anonymous and kernel memory and every file page that the process writes, among them the entries of the kernel
# cache of the CUDA driver, dirty or written back), with the cache states of a first call: an empty kernel cache of
# the driver (the kernels that the libraries hold as PTX are compiled at their first launch) and an empty, a
# read-only or a stale cache folder of TENEX (the probes of the GEMM paths then run in the first route) or the probe
# file present. Wheels of the release workflow (their architecture lists) of pt215cu132, pt212cu132 and pt211cu128 on
# an RTX PRO 6000 Blackwell Max-Q (12.0), a GeForce RTX 4090 (8.9) and a GeForce RTX 2080 Ti (7.5). Each value is the
# largest reading of its part plus the spread S of that build and GPU: the largest range of the readings of one
# option set in one cache state over its repeated processes (up to 207 MB on the RTX PRO 6000, whose kernel cache of
# PTX-only kernels varies by up to about 140 MB for one set); the shapes take the spread of the shape readings. For
# normal readings and three processes the largest reading lies about 0.85 sigma above the mean and the range is
# about 1.7 sigma, so a bound lies at least about 2.5 sigma above the mean of its heaviest set. Every reading lies
# within its bound. Read again for the pooled group of the exact filter (round two: every first set, the later and
# device sequences cold and with the probe file present, and sets whose small input runs the pooled group), with S at
# least the S of the round before.
#   first, first_fp16: the first route of the process on its first GPU with the probe file of the GPU present, its
#     CUDA context and the first launches of the kernels of PyTorch, cuBLAS and the extensions (first_fp16: a route
#     that may take the fp16 path, at least first)
#   probes: the bytes that the probes of the GEMM paths add when the process holds no probes of the device and no
#     fresh probe file of it exists (absent, unreadable, of another format or of other device facts, also a cache
#     folder that cannot be written): the largest first-route reading without one less first (first_fp16 for the
#     fp16 routes), the larger of the two, at least the reading of a further device without one less device and its
#     later part (gaussian_te_paths.probes_cached)
#   device: a further GPU of the process with no route on it yet, beside a later route (the largest reading plus S
#     less its later part over the readings cold and with the probe file present, 0 where the later part is larger;
#     the RTX PRO 6000, with no second GPU free for its device readings of round two, takes the largest device value
#     of its build)
#   later, later_fp16: another route on a GPU that holds a route (one that takes a GEMM family new to the process
#     loads, and on 12.0 compiles, its kernels; later_fp16 at least later)
#   per_sample, per_condition: the small inputs of the route and their work for each sample of the call beyond
#     RUNTIME_SAMPLES and, for each of their conditions, each sample (the least-squares slope of the readings of a
#     route at 400, 100,000 and 200,000 samples, the largest of three passes, and at least the slope that covers every
#     reading of 8,000 to 200,000 samples; the largest over the routes, builds and GPUs above; one value for every
#     GPU)
#   per_sample_pooled, per_condition_pooled: the full slopes of a route whose small input of the exact filter adds the
#     pooled group (_initialization_pooled: its standardized segments hold too few samples for its columns): the
#     largest least-squares slope over three passes of 100, 1,000 and 5,000 segments of 4 samples at 400, 4,000 and
#     20,000 samples (with 13 conditions 50, 500 and 2,500 segments of 8), at least the least slope that covers every
#     pooled reading above RUNTIME_SAMPLES and at least per_sample and per_condition; one value for every GPU
#   shapes: for each GEMM path (the family of its moduli or slices), the host memory that a call takes after its
#     checks for the kernels that cuBLAS picks for the GEMM shapes of its products beyond those of the small inputs
#     (the memory charged between the check of a pipeline and the check of its selection in the first call of a
#     process, with an empty kernel cache of the driver, over calls of 1,000 to 12,000 variables and 300 to 2,000
#     samples with conditions, segments and source lags; a family that a build cannot run takes the largest of its
#     others); the plans of a GPU call count them beside its steps (shape_kernel_bytes)
# CPU_RUNTIME_HOST_BYTES holds the same for the CPU route (the extensions and the small inputs), by PyTorch version,
# the largest reading over the three hosts of the GPUs above (32 to 64 CPUs, every CPU of the host; a reading holds
# the charge batches of the CPUs, which the room of a check leaves aside as well) plus the largest range of one CPU
# set. A build or a device without a reading takes the largest value of each part over the table
# (runtime_host_bound).
RUNTIME_HOST_BYTES = {
    ('2.11', '12.8', (7, 5)): dict(  # GeForce RTX 2080 Ti
        first=568_000_000, first_fp16=635_000_000, probes=138_000_000, device=87_000_000,
        later=88_000_000, later_fp16=140_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=19_000_000, ozaki=19_000_000, dgemm=19_000_000, emulated=40_000_000,
                    sgemm=40_000_000, fp16=19_000_000)),
    ('2.11', '12.8', (8, 9)): dict(  # GeForce RTX 4090
        first=609_000_000, first_fp16=677_000_000, probes=233_000_000, device=65_000_000,
        later=132_000_000, later_fp16=190_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=23_000_000, ozaki=21_000_000, dgemm=32_000_000, emulated=41_000_000,
                    sgemm=41_000_000, fp16=32_000_000)),
    ('2.11', '12.8', (12, 0)): dict(  # RTX PRO 6000 Blackwell Max-Q
        first=1_645_000_000, first_fp16=1_776_000_000, probes=369_000_000, device=87_000_000,
        later=409_000_000, later_fp16=512_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=68_000_000, ozaki=50_000_000, dgemm=63_000_000, emulated=78_000_000,
                    sgemm=78_000_000, fp16=63_000_000)),
    ('2.12', '13.2', (7, 5)): dict(  # GeForce RTX 2080 Ti
        first=560_000_000, first_fp16=606_000_000, probes=124_000_000, device=76_000_000,
        later=68_000_000, later_fp16=106_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=22_000_000, ozaki=20_000_000, dgemm=19_000_000, emulated=30_000_000,
                    sgemm=43_000_000, fp16=21_000_000)),
    ('2.12', '13.2', (8, 9)): dict(  # GeForce RTX 4090
        first=625_000_000, first_fp16=703_000_000, probes=246_000_000, device=54_000_000,
        later=140_000_000, later_fp16=198_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=24_000_000, ozaki=21_000_000, dgemm=29_000_000, emulated=21_000_000,
                    sgemm=41_000_000, fp16=29_000_000)),
    ('2.12', '13.2', (12, 0)): dict(  # RTX PRO 6000 Blackwell Max-Q
        first=1_836_000_000, first_fp16=1_910_000_000, probes=313_000_000, device=76_000_000,
        later=356_000_000, later_fp16=480_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=75_000_000, ozaki=61_000_000, dgemm=66_000_000, emulated=45_000_000,
                    sgemm=70_000_000, fp16=73_000_000)),
    ('2.15', '13.2', (7, 5)): dict(  # GeForce RTX 2080 Ti
        first=545_000_000, first_fp16=594_000_000, probes=130_000_000, device=80_000_000,
        later=70_000_000, later_fp16=108_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=22_000_000, ozaki=22_000_000, dgemm=22_000_000, emulated=31_000_000,
                    sgemm=43_000_000, fp16=21_000_000)),
    ('2.15', '13.2', (8, 9)): dict(  # GeForce RTX 4090
        first=598_000_000, first_fp16=682_000_000, probes=254_000_000, device=59_000_000,
        later=132_000_000, later_fp16=190_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=26_000_000, ozaki=23_000_000, dgemm=30_000_000, emulated=23_000_000,
                    sgemm=43_000_000, fp16=30_000_000)),
    ('2.15', '13.2', (12, 0)): dict(  # RTX PRO 6000 Blackwell Max-Q
        first=1_239_000_000, first_fp16=1_388_000_000, probes=516_000_000, device=80_000_000,
        later=321_000_000, later_fp16=490_000_000, per_sample=600, per_condition=100,
        per_sample_pooled=2_990, per_condition_pooled=100,
        shapes=dict(crt=61_000_000, ozaki=61_000_000, dgemm=84_000_000, emulated=43_000_000,
                    sgemm=94_000_000, fp16=92_000_000)),
}
CPU_RUNTIME_HOST_BYTES = {
    '2.11': dict(first=68_000_000, later=49_000_000, per_sample=880, per_condition=230,
                 per_sample_pooled=3_440, per_condition_pooled=3_100),
    '2.12': dict(first=77_000_000, later=50_000_000, per_sample=890, per_condition=230,
                 per_sample_pooled=3_400, per_condition_pooled=3_090),
    '2.15': dict(first=79_000_000, later=53_000_000, per_sample=890, per_condition=230,
                 per_sample_pooled=3_370, per_condition_pooled=3_100),
}
RUNTIME_SAMPLES = 400
# Bytes of the cuBLAS FP64 emulation workspace for each value of the two operands of a GEMM: 4.6 measured (int8
# slices and their scales), 12 for the largest slice count of the dynamic mantissa control (79 bits: 10 slices).
EMULATION_BYTES_PER_VALUE = 12
# Sources of a product tile of the int8 paths when the call does not measure its tile (gaussian_te_paths.tile_seconds:
# a call whose GEMMs are short, so that the tile changes little), and the tile with which the blocks are sized. The
# fastest tile depends on the GPU model and the shape (see gaussian_te_paths.TILE_SIZES); every tile gives the same
# bits.
PRODUCT_TILE_SOURCES = 1024
TARGET_STEP_MAX = 2048             # largest target step of a call (larger steps take more memory, no less time)
STAGING_THREADS = 4
STAGING_PIECE_BYTES = 256 << 20     # pinned staging of a call: two pieces of at most this size on each GPU (less when
                                    # the available host memory is less: staging_piece_bytes)
MAX_SOURCE_LAGS = 4                # lags of a source entered jointly as one block (source_lags)
MAX_HISTORY = 32                   # own lags of the target (kMaxHistory of the native code)
MAX_CONDITIONS = 32                # conditions of a call (kMaxConditions of the native code)
MAX_CONDITIONING = 8 + 2 * MAX_CONDITIONS     # history + 2 x conditions of a call (kMaxConditioning)
VARIANCE_FLOOR = 1e-12             # a row variance at or below this share of its mean square is zero (kVarianceFloor)
# Heavy-tailed pairs. The p-value of a pair takes the Gaussian-theory law of its partial correlation, which fails in
# the far tail for two heavy-tailed variables. The tail factor of a variable is a = max(skewness^2, kurtosis - 3, 0)
# (tail_factor, where a skewness or a kurtosis - 3 within its float64 rounding bound counts as 0) and the index of a
# pair a_source a_target / samples: the squared skewness g_s^2 g_t^2 / samples and the excess kurtosis
# ((k_s - 3)(k_t - 3) - 6) / samples of sqrt(samples) r are at most this index (k - 3 >= -2). The reference of a pair
# of index i is the standardized Poisson sum of mean 1 / i (a sum of rare jumps, whose squared skewness and excess
# kurtosis are both i): its two-sided tail at the normal quantile of p* = fdr / m (the Benjamini-Hochberg threshold
# of one edge among m tested pairs) exceeds p* by the excess of the pair. heavy_tail_bound gives the largest index B
# such that the pairs of index at most B hold an excess of at most HEAVY_TAIL_SHARE x fdr in sum, so a complete null
# of independent variables whose pairs have tails no heavier than the reference of their index gives a false edge
# with a chance of at most (1 + HEAVY_TAIL_SHARE) fdr at the threshold of one edge (the reference is not the
# heaviest tail of an index: docs/compute.md). A pair above B takes the Monte Carlo p-value of its surrogates in the
# surrogate test and p = 1 in compute() (fdr HEAVY_TAIL_FDR there).
HEAVY_TAIL_SHARE = 0.25
HEAVY_TAIL_FDR = 0.01
HEAVY_TAIL_BOUND = None            # None: heavy_tail_bound of the call; a number: this bound on the index (tests)
HEAVY_TAIL_BLOCK_PAIRS = None      # pairs of one block of that rule (None: as many as the host memory holds, 9 bytes each)
HEAVY_TAIL_BINS = 1024             # log bins of the tail factor of the bound (the pairs counted in bins of factors)
# The smallest p-value of the estimator and of the Gaussian surrogate test: 2^-149, the smallest positive float32 (a
# smaller tail is stored as this value, a valid p-value, never 0; kSmallestPValue of gaussian_te_common.h)
SMALLEST_P_VALUE = float(np.nextafter(np.float32(0), np.float32(1)))
# Constant variables. A variable is constant within a segment (the whole series with segment_standardize=False) when
# all its values there are equal, on every route, type and device: it is 0 there. With segment_standardize=False the
# GPU routes read a constant variable as 0 (centered_data).
# Variables far from zero. The TE does not change when a constant is added to a variable, but the moments of the GPU
# paths and of the sparse route are sums of the raw products, centered at the end, which lose (mean / sd)^2 units in
# the last place, the float32 and float16 levels round the raw values, and with several standardized segments the
# float64 mean of each segment rounds by a different amount, which moves the segments apart. So a variable or a
# condition that varies is read centered at its float64 mean (read_values: centered_data, sparse_centered, with the
# mean and sd of two passes) where:
#   - every route with several standardized segments, within each segment: |mean| above OFFSET_SD times its sd there
#   - the dense and sparse GPU routes with segment_standardize=False: |mean| above OFFSET_SD times its sd, and above
#     LOW_LEVEL_OFFSET_SD times its sd on the float32 and float16 levels. A variable with at most half of its values
#     nonzero has |mean| <= sd (the variance is at least p (1 - p) E[v]^2 for a share p of nonzero values v), so
#     sparse data keep their zeros on every level
#   - the sparse route with one standardized segment, over the whole series: |mean| above OFFSET_SD times its sd
#   - the CPU route with segment_standardize=False, which centers every lagged row in two passes, only where the row
#     rule of kVarianceFloor would otherwise apply: sd at most CPU_OFFSET_SPREAD of |mean|
# The call reads the centered copy on all its routes, and the Gaussian surrogate test reads the same copy.
OFFSET_SD = 32.0
LOW_LEVEL_OFFSET_SD = 1.0
CPU_OFFSET_SPREAD = 1e-5
# Rows out of the range of the moments: a row of float64 values whose largest magnitude within a unit lies outside
# [2^-SCALE_EXPONENT, 2^SCALE_EXPONENT) is read multiplied by a power of two (read_values)
SCALE_EXPONENT = 256
# canonical paths: 'crt' (int8, CRT; 'crt8' and 'crt7' its float32 and float16 levels), 'ozaki' (int8 slices;
# 'ozaki4' the float32 level), 'dgemm', 'emulated', 'sgemm' (float32 level), 'fp16' (float16 level)
GEMM_PATHS = ('auto', 'crt', 'ozaki', 'dgemm', 'emulated', 'sgemm', 'fp16', 'crt8', 'ozaki4', 'crt7')
GEMM_PATH_ALIASES = {'int8': 'crt', 'int8_slices': 'ozaki', 'fp64': 'dgemm', 'fp64_emulated': 'emulated',
                     'fp32': 'sgemm'}
SPLITS = ('auto', 'blocks', 'samples')
_STAGES = ('setup', 'h2d', 'z_scores', 'gather_sources', 'gather_targets', 'gather_conditions', 'partial_reduce',
           'gemm_sources_targets', 'gemm_conditions', 'finalize', 'pair_kernel')

_REQUIRED = {'gaussian_te_cpu': ('compute', 'fixed_math', 'series_kurtosis', 'series_moments',
                                 'series_mean_variance', 'csr_segment_sums', 'segment_sums', 'bartlett_series',
                                 'bartlett_periodograms', 'bartlett_p_values', 'degenerate_product_add',
                                 'degenerate_pair_flags', 'degenerate_field_null', 'degenerate_field_flags',
                                 'mapped_cutoff', 'mapped_order', 'mapped_edges', 'mapped_trim'),
             'gaussian_te_cuda': ('compute', 'finish', 'moments_size', 'segment_moments', 'device_info',
                                  'kernel_stack_growth', 'ozaki_cross_product', 'blas_cross_product', 'host_register',
                                  'blas_handle_bytes',
                                  'host_unregister', 'degenerate_product_add', 'degenerate_pair_flags',
                                  'degenerate_residues', 'degenerate_csr_projections', 'degenerate_left_null',
                                  'degenerate_field_null', 'degenerate_field_flags',
                                  'bartlett_periodograms', 'bartlett_p_values')}


def cpu_library_math() -> bool:
    """Whether the CPU TE takes log1p of the C library (its last bits can differ between hosts, C libraries and
    instruction sets): the test hook cpu_math "libm" or "numpy" (tenex._cpu_math). By default ("fixed") it takes the
    host-independent log1p of gaussian_te_fixed_math.h. The analytic p-values take the fixed functions in every mode
    (the bits of the CUDA code)."""
    from tenex._cpu_math import cpu_math
    return cpu_math() != 'fixed'


def _module(cuda: bool):
    """The compiled module of the CPU or the CUDA estimator (no run-time build: loaded in every mode of the hook
    kernel_jit, after the check of its build tag)."""
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    name = 'gaussian_te_cuda' if cuda else 'gaussian_te_cpu'
    return load_compiled(name, _REQUIRED[name])


def gemm_path_name(value) -> str:
    """Canonical GEMM path of a name or alias, case-insensitive: 'int8' = 'crt', 'int8_slices' = 'ozaki',
    'fp64' = 'dgemm', 'fp64_emulated' = 'emulated', 'fp32' = 'sgemm', 'fp16'."""
    if not isinstance(value, str):
        raise ValueError(f"gemm_path must be a string; got {value!r}")
    name = value.strip().lower().replace('-', '_')
    name = GEMM_PATH_ALIASES.get(name, name)
    if name not in GEMM_PATHS:
        raise ValueError(f"gemm_path must be one of {GEMM_PATHS} or an alias in {tuple(GEMM_PATH_ALIASES)}; "
                         f"got {value!r}")
    return name


def segment_starts(segments, n_time: int) -> np.ndarray:
    """Validate segment starts (ascending, first 0, all < n_time). None means one segment."""
    if segments is None:
        return np.zeros(1, dtype=np.int64)
    s = np.asarray(segments)
    if s.ndim != 1 or s.size == 0 or not np.issubdtype(s.dtype, np.integer):
        raise ValueError("segments must be a non-empty 1-D integer array of segment start indices")
    s = s.astype(np.int64)
    if s[0] != 0 or np.any(np.diff(s) <= 0) or s[-1] >= n_time:
        raise ValueError("segments must start at 0, increase strictly and stay below the number of time points")
    return s


def default_tile(n_targets: int) -> int:
    """Targets of a target tile, from the problem size only: a multiple of 64 that gives at least 16 tiles when the
    targets allow, at most 256 (a tile is one GEMM output block and the unit of a block of targets; small tiles
    balance several GPUs, large tiles make longer GEMMs)."""
    return int(min(256, max(TILE, n_targets // 16 // TILE * TILE)))


def split_tiles(n: int, parts: int, tile: int = TILE) -> list[tuple[int, int]]:
    """Contiguous ranges of whole tiles, as even as the tiles allow."""
    n_tiles = (n + tile - 1) // tile
    edges = np.linspace(0, n_tiles, min(parts, n_tiles) + 1).round().astype(int)
    return [(int(min(n, edges[i] * tile)), int(min(n, edges[i + 1] * tile))) for i in range(len(edges) - 1)
            if edges[i + 1] > edges[i]]


def _conditions(conditions, n_time: int) -> np.ndarray:
    if conditions is None:
        return np.zeros((0, n_time), dtype=np.float64)
    c = np.ascontiguousarray(np.atleast_2d(np.asarray(conditions, dtype=np.float64)))
    if c.ndim != 2 or c.shape[1] != n_time:
        raise ValueError(f"conditions must have shape (n_conditions, {n_time}); got {c.shape}")
    if not np.isfinite(c).all():
        raise ValueError("conditions contain NaN or infinite values")
    return c


def _standardize_rows(c: np.ndarray, starts: np.ndarray, n_time: int) -> np.ndarray:
    """(x - mean) / sd of every row within each segment (population sd, two passes). A row is constant within a
    segment, and 0 there, when all its values in the segment are equal (segment_sd of gaussian_te_common.h: also
    when its variance there is 0)."""
    if c.shape[0] == 0:
        return c
    lens = np.diff(np.append(starts, n_time))
    mean = np.add.reduceat(c, starts, axis=1) / lens
    dev = c - np.repeat(mean, lens, axis=1)
    variance = np.add.reduceat(dev * dev, starts, axis=1) / lens
    spread = np.maximum.reduceat(c, starts, axis=1) > np.minimum.reduceat(c, starts, axis=1)
    varies = np.repeat(spread & (variance > 0), lens, axis=1)
    sd = np.repeat(np.sqrt(variance), lens, axis=1)
    return np.ascontiguousarray(np.where(varies, dev / np.where(varies, sd, 1.0), 0.0))


@dataclass
class SamplePlan:
    """Chunks of the samples, fixed by the segments, the history, tau and CHUNK_SAMPLES (see the native compute)."""
    ts: torch.Tensor               # empty (int32): the native code makes the local column of every sample of a chunk
    sg: torch.Tensor               # empty (int32), kept for the call signature
    tab: torch.Tensor              # chunk table (int64, chunks x 7)
    seg_off: torch.Tensor          # column offsets of the segments of every chunk (int64)
    seg_stat: torch.Tensor         # -1, or the split segment of a chunk segment (int32)
    split_bounds: np.ndarray       # columns [a, b) of the split segments (n_split x 2)
    n_samples: int
    n_chunks: int
    max_cols: int
    max_nc: int
    max_seg: int
    lead: int = 0                  # steps before t that a sample reads
    tau: int = 1

    def columns(self) -> np.ndarray:
        """Local column of every sample (int32, chunks in order), by the rule the native code applies to each chunk:
        sample i of chunk segment s at column offset_s + lead + i, for max(0, offset_{s+1} - offset_s - lead - tau)
        samples. For tests and inspection; a call never builds it (no array of the samples on the host)."""
        tab, off = self.tab.numpy(), self.seg_off.numpy()
        out = []
        for c in tab:
            o = off[c[4]:c[4] + c[6] + 1]
            for s in range(c[6]):
                n_s = max(0, int(o[s + 1] - o[s]) - self.lead - self.tau)
                out.append(np.arange(n_s, dtype=np.int64) + int(o[s]) + self.lead)
        return np.concatenate(out).astype(np.int32) if out else np.zeros(0, dtype=np.int32)


def sample_plan(starts: np.ndarray, n_time: int, history: int, tau: int, chunk_samples: int | None = None,
                lead: int | None = None) -> SamplePlan:
    """lead: steps before the present t that a sample reads (the own lags and the source lags); history - 1 by
    default."""
    chunk_samples = CHUNK_SAMPLES if chunk_samples is None else chunk_samples
    lead = history - 1 if lead is None else int(lead)
    if n_time >= 2 ** 31:
        raise ValueError(f"at most 2^31 - 1 samples in one call; got {n_time}")
    a = starts
    b = np.append(starts[1:], n_time)
    n_seg = np.maximum(0, b - a - lead - tau)
    # Whole segments are packed greedily into chunks of at most chunk_samples samples (a chunk takes the longest run of
    # segments that fits); a longer segment is split into equal pieces. One step per chunk, not per segment.
    chunks, split = [], []                              # ('w', first segment, end segment) or ('p', segment, p0, p1)
    cs = np.concatenate([[0], np.cumsum(n_seg)])
    big = np.flatnonzero(n_seg > chunk_samples)
    j, n_segs = 0, len(n_seg)
    while j < n_segs:
        nj = int(n_seg[j])
        if nj > chunk_samples:
            q = -(-nj // chunk_samples)
            edges = [round(i * nj / q) for i in range(q + 1)]
            chunks += [('p', j, edges[i], edges[i + 1]) for i in range(q)]
            split.append(j)
            j += 1
            continue
        k = int(np.searchsorted(cs, cs[j] + chunk_samples, side='right')) - 1
        nb = np.searchsorted(big, j)
        if nb < len(big):
            k = min(k, int(big[nb]))
        chunks.append(('w', j, k))
        j = k
    split_index = {j: i for i, j in enumerate(split)}
    seg_start = np.concatenate([[0], np.cumsum(n_seg)])          # first global sample of each segment
    tab = np.zeros((len(chunks), 7), dtype=np.int64)
    seg_off, seg_stat = [], []
    s0, off_pos, stat_pos = 0, 0, 0
    for ci, c in enumerate(chunks):
        if c[0] == 'w':
            _, j0, j1 = c
            col0, cols = int(a[j0]), int(b[j1 - 1] - a[j0])
            offs = np.append(a[j0:j1] - col0, cols)
            stats = [-1] * (j1 - j0)
            nc = int(seg_start[j1] - seg_start[j0])
        else:
            _, j, p0, p1 = c
            t_first, t_last = int(a[j] + lead + p0), int(a[j] + lead + p1 - 1)
            col0, cols = t_first - lead, t_last + tau + 1 - (t_first - lead)
            offs = np.array([0, cols])
            stats = [split_index[j]]
            nc = p1 - p0
        tab[ci] = (col0, cols, s0, nc, off_pos, stat_pos, len(stats))
        seg_off.append(offs)
        seg_stat += stats
        s0 += nc
        off_pos += len(offs)
        stat_pos += len(stats)
    n_samples = int(seg_start[-1])
    empty = torch.zeros(0, dtype=torch.int32)
    return SamplePlan(ts=empty, sg=empty, tab=torch.from_numpy(tab),
                      seg_off=torch.from_numpy(np.concatenate(seg_off).astype(np.int64)),
                      seg_stat=torch.from_numpy(np.asarray(seg_stat, dtype=np.int32)),
                      split_bounds=np.array([[a[j], b[j]] for j in split], dtype=np.int64).reshape(-1, 2),
                      n_samples=n_samples, n_chunks=len(chunks), max_cols=int(tab[:, 1].max()),
                      max_nc=int(max(1, tab[:, 3].max())), max_seg=int(tab[:, 6].max()), lead=int(lead),
                      tau=int(tau))


# ---------------------------------------------------------------- device memory
def _r16(v):
    return (v + 15) // 16 * 16


def _r32(v):
    return (v + 31) // 32 * 32


def call_bytes(module, sb: int, tb: int, plan: SamplePlan, path: str, history: int, n_conditions: int,
               itemsize: int, n_chunks: int, tile: int = TILE, sample_major: bool = False, n_lags: int = 1,
               out_bytes: int = 24, product_tile: int | None = PRODUCT_TILE_SOURCES, step: int | None = None,
               free_blocks=None) -> int:
    """Device memory of one native call (block of sb sources x tb targets over n_chunks chunks, the targets in steps
    of `step` targets; None: every target in one step): the accumulators plus the larger of the chunk buffers and the
    outputs (the chunk buffers are freed before the outputs). The chunk buffers hold the rows of one step (the sources
    and the targets of the first step of a chunk, or the targets of a later step), so they grow with the step and not
    with tb. out_bytes: device bytes of the outputs of a pair (pair_out_bytes); the pair kernels read the source x
    target covariances from the accumulators, so the outputs are the only source x target buffers of the finish.
    product_tile: sources of a tile of the integer products of the int8 paths (None: every source of the block, one
    tile). free_blocks: the free blocks of the segments that the process holds with tensors on the device
    (held_free_blocks, device_rooms), which the allocator gives the tensors of the call first: they change how the
    tensors pack into new segments, to more new bytes or fewer. With them the count is the larger of the counts beside
    them and from an empty cache (a release or a failed item can leave the cache without them). None: an empty
    cache."""
    k, m = history, n_conditions
    kv, mc = k + 1, 2 * m
    fused = mc in (0, 2)
    h = tb if not step or step >= tb else int(step)
    n_steps = n_chunks * -(-tb // max(h, 1))
    cols, nc, rup, W = plan.max_cols, plan.max_nc, sb + h, kv * h
    slots = 2 if n_steps > 1 else 1
    cslots = 2 if n_chunks > 1 else 1
    s_tile = min(SOURCE_TILE, sb)
    n_st, n_tt = -(-sb // s_tile), -(-h // tile)
    acc = module.moments_size(sb, tb, k, m, SOURCE_TILE, tile, n_lags) * 8
    # the tensors of a chunk, each counted in the segments of the PyTorch allocator (reserved_bytes)
    chunk = [rup * cols * itemsize] * slots
    chunk += [m * cols * 8, nc * 8, plan.max_seg * 12 + 16] * cslots
    chunk += [rup * cols * 8, rup * 8, rup * 4]                              # z-scores, row maxima, exponents
    if sample_major:
        chunk.append(rup * cols * itemsize)                                 # variable rows of a sample-major chunk
    float_rows = [n_st * _r32(s_tile * nc) * 8, n_tt * _r32(kv * tile * nc) * 8]
    g1_step = [n_tt * n_st * _r32(s_tile * kv * tile) * 8]                  # G1 blocks of the target tiles of a step
    rest = [] if fused else [_r32((sb + kv * tb) * mc) * 8, _r32(mc * mc) * 8]   # G2 and CCr
    if path in gaussian_te_paths.PATH_SLICES:
        slices = gaussian_te_paths.PATH_SLICES[path]
        nsp, rows, ncp = _r16(sb), _r16(W), _r16(nc)
        digits = fused and slices <= 9
        if digits:
            chunk += [slices * nsp * ncp, slices * rows * ncp]
        else:
            chunk += [slices * nsp * ncp, ozaki_group(slices, sb, W, nc) * rows * ncp] + float_rows
        # order sums and int32 products (digits: a tile of at most PRODUCT_TILE_SOURCES sources), exponents
        chunk += [slices * rows * (min(nsp, product_tile or nsp) if digits else nsp) * 12, (sb + W) * 4]
        if n_chunks > 1:
            chunk += rest                                                   # product buffer: G2 and CCr
    elif path in gaussian_te_paths.PATH_MODULI:
        n_mod = gaussian_te_paths.PATH_MODULI[path]
        nsp, rows, ncp = _r16(sb), _r16(W), _r16(nc)
        chunk += [n_mod * nsp * ncp, n_mod * rows * ncp] + ([] if fused else float_rows)   # residue planes
        # int32 sums of every modulus for a tile of at most CRT_TILE_SOURCES sources, exponents
        chunk += [n_mod * rows * min(nsp, product_tile or nsp) * 4, (sb + W) * 4]
        if n_chunks > 1:
            chunk += rest
    elif path == 'emulated':
        chunk += float_rows + [EMULATION_BYTES_PER_VALUE * (sb + W) * _r16(nc)]
        if n_chunks > 1:
            chunk += g1_step + rest                                         # product buffer of a step
    elif path in ('sgemm', 'fp16'):
        es = 4 if path == 'sgemm' else 2
        ncp = _r16(nc)
        chunk += float_rows + [n_st * _r32(s_tile * ncp) * es, n_tt * _r32(kv * tile * ncp) * es,
                               s_tile * kv * tile * 4]
        if n_chunks > 1:
            chunk += g1_step + rest                                         # product buffer of a step
    else:
        chunk += float_rows
        if n_chunks > 1:
            chunk += g1_step + rest                                         # product buffer of a step
    if not fused:
        chunk.append(mc * nc * 8)
    parts = -(-nc // 4096)
    chunk.append((sb * (2 + mc) + h * (kv + kv * (kv + 1) // 2 + kv * mc) + 64) * parts * 8)
    if n_lags > 1:
        chunk.append(sb // n_lags * (n_lags * (n_lags + 1) // 2) * parts * 8)   # lag product sums of source blocks
    # the outputs of the finish (after the chunk buffers are freed), the per-target statistics and the source rows
    finish = [int(out_bytes) * (sb // n_lags) * tb, (k * k + 2 + 2 * k) * tb * 8, (4 + n_lags) * sb * 8]
    from tenex._memory_plan import reserved_bytes
    # (empty cache: the larger of this count and of the count beside ``free_blocks``, as device_reserved_bytes takes it)
    counts = [reserved_bytes(acc, *chunk), reserved_bytes(acc, *finish)]
    if free_blocks is not None:
        counts += [reserved_bytes(acc, *chunk, free_blocks=free_blocks),
                   reserved_bytes(acc, *finish, free_blocks=free_blocks)]
    return int(max(counts))


def ozaki_group(slices: int, ns: int, nrows: int, max_nc: int) -> int:
    """TP slices that the non-digit Ozaki route holds at once (ozaki_alloc with ozaki_slice_budget of
    gaussian_te_cuda.cu, a size of the problem): max(1, min(slices, int(0.25 budget / (rows ncp)))) with the budget
    twice the bytes of every slice of S and TP, in the same float64 arithmetic."""
    nsp, rows, ncp = _r16(max(int(ns), 1)), _r16(max(int(nrows), 1)), _r16(max(int(max_nc), 1))
    budget = 2.0 * (float(slices) * float(nsp + rows) * float(ncp))
    return int(max(1, min(int(slices), int(0.25 * budget / (float(rows) * float(ncp))))))


def blas_handle_bytes(device_index: int) -> int:
    """Device bytes that the cuBLAS handle of a native call takes on CUDA device ``device_index`` outside the allocator
    of PyTorch (its default workspace and state), measured in a process on each device (blas_handle_bytes of the
    module: the drop of the free memory around the creation of a handle, the device idle, without the GIL). The drop
    also holds whatever another process or thread allocates or frees between its two reads, so the handle is measured
    until the smallest reading comes twice (at most HANDLE_MEASUREMENTS times), and the smallest reading is kept for
    the process (a drop of 0 or less, a free of another process in its window, is no reading): an allocation of
    another process raises the readings of its windows only, also when it comes twice (blocks of one size). The kept
    value is at most handle_bytes_bound of the device (an allocation in every window; the bound when no reading is
    left). A
    handle that cannot be made for want of device memory (cuBLAS status 3, CUBLAS_STATUS_ALLOC_FAILED, or a CUDA
    out-of-memory error) releases the cached segments of the device when it holds one and is measured again; when it
    still fails, the call is refused (DeviceMemoryError, from that error) before any work. Any other error of the
    measurement goes to the caller as it is."""
    index = int(device_index)
    value = _HANDLE_BYTES.get(index)
    if value is not None:
        return value
    # (the GPU before the lock: the measurement runs while no other call of the process works on the device, and a
    # thread that waits for the lock already holds its GPU, so no call holds the lock while it waits for a GPU)
    with held([index]), _HANDLE_LOCK:
        if index in _HANDLE_BYTES:
            return _HANDLE_BYTES[index]
        module = _module(True)
        seen = []
        for _ in range(max(2, int(HANDLE_MEASUREMENTS))):
            try:
                value = int(module.blas_handle_bytes(index, 0))
            except DeviceLeaseError:
                raise                       # (a request of the GPU that failed, not a shortage of memory)
            except (RuntimeError, ValueError) as error:
                if not _handle_out_of_memory(error):
                    raise
                if not release_device_cache(index):
                    raise _handle_refusal(index, error) from error
                try:
                    value = int(module.blas_handle_bytes(index, 0))
                except DeviceLeaseError:
                    raise
                except (RuntimeError, ValueError) as again:
                    if not _handle_out_of_memory(again):
                        raise
                    raise _handle_refusal(index, again) from again
            seen.append(value)
            # (a free of another process in the window gives a drop of 0 or less: not a reading of the handle)
            readings = [v for v in seen if v > 0]
            if readings and readings.count(min(readings)) > 1:
                break
        bound = handle_bytes_bound(index)
        value = min(min(readings or [bound]), bound)
        _HANDLE_BYTES[index] = value
        return value


def handle_bytes_bound(device_index: int) -> int:
    """The bytes that the measurement of the cuBLAS handle may give at most on CUDA device ``device_index``
    (HANDLE_BYTES_MAX): the measured value of its architecture. The package ships code for sm_75, sm_86, sm_89 and
    sm_120 (TORCH_CUDA_ARCH_LIST), and a device of another minor runs the code of the shipped architecture of its major
    with the largest minor below its own (sm_87 the sm_86 code, sm_121 the sm_120 code): it takes the value of that
    architecture. sm_89, shipped but not measured yet, and a device that runs none of the shipped code take the largest
    value."""
    major, minor = (int(v) for v in torch.cuda.get_device_capability(int(device_index)))
    largest = max(HANDLE_BYTES_MAX.values())
    if (major, minor) in HANDLE_BYTES_MAX:
        return int(HANDLE_BYTES_MAX[(major, minor)])
    if (major, minor) == (8, 9):
        return int(largest)
    below = [m for (j, m) in HANDLE_BYTES_MAX if j == major and m < minor]
    return int(HANDLE_BYTES_MAX[(major, max(below))] if below else largest)


def _handle_out_of_memory(error) -> bool:
    """Whether the failed measurement of a cuBLAS handle failed for want of device memory: cuBLAS status 3
    (CUBLAS_STATUS_ALLOC_FAILED) of cublasCreate, a CUDA out-of-memory error, or the typed refusal of the handle
    (create_blas_handle, _out_of_memory)."""
    if isinstance(error, ValueError):
        return _out_of_memory(error)
    text = str(error)
    return 'cuBLAS error 3 ' in text or 'out of memory' in text or _out_of_memory(error)


def _handle_refusal(index: int, error) -> 'DeviceMemoryError':
    """The refusal of a call whose cuBLAS handle cannot be made on CUDA device ``index`` (its free memory does not hold
    the workspace and state of a handle, after the release of the cached segments), with the handle measured on the
    other devices of the process as its need when there is one."""
    free = int(torch.cuda.mem_get_info(index)[0])
    known = max(_HANDLE_BYTES.values(), default=None)
    need = (f"{known:,} bytes of device memory (the handle measured on another device of the process)" if known
            else "device memory")
    return DeviceMemoryError(
        f"the cuBLAS handle of a Gaussian TE call needs {need} outside the allocator of PyTorch, and it could not be "
        f"made with {free:,} bytes free on GPU {index} ({error})", need=known, available=free, device=index)


def room_parts(device_index, launch: int = 0, shared: bool = True) -> tuple:
    """(new, releasable) of tenex._memory_plan.device_room_parts for a step that also takes ``launch`` bytes of the free
    memory outside the allocator of PyTorch (the growth of the stack of its kernels, launch_growth, and the cuBLAS
    handle of its native calls). device_room_parts takes the launch from the free memory only and releases the cached
    segments first when the free memory does not hold it, so they count only once released. ``shared`` False: the
    whole room, not the share of a retry."""
    from tenex._memory_plan import device_room_parts
    return device_room_parts(_cuda_index(device_index), launch=launch, shared=shared)


# The release of the cached segments of the PyTorch allocator (release_device_cache). PyTorch 2.12.1 has no public
# release of the default pool of one device: c10 emptyCache(MempoolId_t) and torch._C._cuda_emptyCache() take no
# device, NativeCachingAllocator::emptyCache loops over every device (and waits for the work on each), and releasePool
# frees private pools only. Two other routes were not taken: an allocation that fails on purpose makes the allocator
# release the device that runs out of memory only, but it raises num_ooms (the edge gate reads it as a retry) and
# fires the out-of-memory observers and the memory history of the user; and a private MemPool for the tensors of the
# steps would change where every step allocates, too large a change. So a release empties every device, and the steps
# release only where the device in use needs it: when that device holds a segment without a tensor (its reserved
# bytes beyond its allocated bytes and the free parts of its split segments, from memory_stats of that device alone)
# and the step does not fit the new segments that the device can take without it.
def release_device_cache(device, sizes=None, launch: int = 0, need=None) -> bool:
    """Releases the cached segments (torch.cuda.empty_cache) for a step on CUDA device ``device`` only when that device
    holds a segment without a tensor and the step does not fit without it: its tensors ``sizes`` (bytes, in the order
    of their allocation, counted in new segments: reserved_bytes) or its bytes ``need`` (already in segments) beside
    ``launch`` bytes of the free memory exceed the new segments of the device (device_room_parts; tensors ``sizes`` also
    the free blocks of its segments that hold tensors, held_free_blocks); with neither, a step
    that did not fit (after a failed allocation). Returns whether it released. See the comment above: the release
    empties every device, so a step that fits beside the cache, or a device that holds none, releases nothing."""
    from tenex._memory_plan import allocator_stats
    from tenex._memory_plan import blocks_fit
    from tenex._memory_plan import device_reserved_bytes
    from tenex._memory_plan import device_room_parts
    from tenex._memory_plan import held_free_blocks
    index = _cuda_index(device)
    stats = allocator_stats(index)
    split = int(stats.get('inactive_split_bytes.all.current', 0))
    cached = int(stats.get('reserved_bytes.all.current', 0)) - int(stats.get('allocated_bytes.all.current', 0)) - split
    if cached <= 0:
        return False
    if sizes is not None or need is not None:
        new = device_room_parts(index, launch=launch)[0]
        if (int(need) if need is not None else device_reserved_bytes(index, *(int(v) for v in sizes))) <= new:
            return False
        # (tensors that do not fit the new segments can still fit them with the free parts of the segments that hold
        # tensors, as the allocator places them: read, from a snapshot of the allocator, only for a step that would
        # otherwise release and on a device whose split segments have free parts)
        if sizes is not None and split > 0 and \
                blocks_fit(new, *(int(v) for v in sizes), free_blocks=held_free_blocks(index)):
            return False
    with torch.cuda.device(index):
        torch.cuda.empty_cache()
    return True


def release_unless_fits(device, sizes, launch: int = 0) -> bool:
    """release_device_cache for a step whose tensors ``sizes`` a plan counted in the room with the cached segments,
    beside ``launch`` bytes of the free memory: tensors that fit the new segments of the device need no cached segment
    (one that the allocator places in a cached segment takes no new segment, so the others still fit); otherwise a
    tensor placed in a cached segment of another size could leave no room for the next. Reads memory_stats of the device
    alone, and the free blocks of its split segments (held_free_blocks, a snapshot of the allocator) only for a step
    that does not fit the new segments (a snapshot of every device before every piece cost the steps their time)."""
    return release_device_cache(device, sizes=sizes, launch=launch)


def _cuda_index(device) -> int:
    """The CUDA index of ``device`` (an index, a torch.device or 'cuda[:n]'); the current device when it names none."""
    if isinstance(device, int) and not isinstance(device, bool):
        return int(device)
    index = torch.device(device).index
    return int(torch.cuda.current_device() if index is None else index)


def release_cached_segments(device) -> bool:
    """release_device_cache of a step that did not fit (a failed allocation): the release when ``device`` holds a
    segment without a tensor."""
    hold_pending()                      # a release of the cache is device work of its call: the pending GPUs first
    return release_device_cache(device)


# The stack groups of the kernels of the estimator whose stack frame exceeds the default limit of 1,024 bytes on some
# GPU (kernel_stack_stage.h tenex_stack::groups; the module gives the same values, stack_groups()), and the
# conditioning set of the fast pair kernels (kMaxConditioningFast).
STACK_GROUPS = {'lag_pairs': 1 << 5, 'wide_pairs': 1 << 6, 'multivariate_scores': 1 << 7}
MAX_CONDITIONING_FAST = 24


def pair_stack_groups(n_lags: int, history: int, n_conditions: int) -> int:
    """The stack group of the pair kernel that a call launches (the rule of pair_stack_groups of gaussian_te_cuda.cu,
    which the native code declares for its stage): source blocks of n_lags lags and a
    conditioning set of history + 2 n_conditions values; 0 for the default route (one lag, a conditioning set of at
    most MAX_CONDITIONING_FAST values), whose kernels belong to no group."""
    if int(history) + 2 * int(n_conditions) > MAX_CONDITIONING_FAST:
        return STACK_GROUPS['wide_pairs']
    return STACK_GROUPS['lag_pairs'] if int(n_lags) > 1 else 0


def launch_growth(device_index, groups: int = 0, surrogate=None) -> int:
    """What a launch of the kernels of a step may still add to the stack reservation of CUDA device ``device_index``
    (the growth to their largest stack frame beyond the stack limit; 0 once the limit holds it): the kernels of the
    estimator that belong to no stack group and those of ``groups`` (pair_stack_groups), and with ``surrogate`` (a mask
    of the stack groups of the surrogate module, -1 for every kernel) the kernels of the surrogate test as well. The
    kernels of a group count only in the plans of the steps that launch them (kernel_stack_stage.h): every Gaussian plan
    counted the frame of pair_block_kernel (3,120 to 3,696 bytes, about 146 MB on the RTX 2080 Ti and 740 MB on the RTX
    PRO 6000), which the default routes never launch. In the observed call of a surrogate test (sparse_handoff, also in
    the worker threads of that call) the plans count the kernels of the test as well: the tensors that the call keeps
    for the test (the tables of the exact filter and the cuBLAS workspace of PyTorch) took a cached segment that the
    free memory needed for the launch of the test, a split segment never goes back, and the test was refused with 0
    bytes available (a whole cached segment beside a free memory below the launch)."""
    index = _cuda_index(device_index)
    module = _module(True)
    growth = int(module.kernel_stack_growth(index, int(groups)))
    if in_launch_stage(module):
        growth = max(growth, int(module.stage_launch_reserve(index)))
    if surrogate is None and getattr(_HANDOFF, 'box', None) is not None:
        surrogate = -1
    if surrogate is not None:
        from tenex.inference.gaussian_surrogate import _module as surrogate_module
        other = surrogate_module()
        growth = max(growth, int(other.kernel_stack_growth(index, int(surrogate))))
        if in_launch_stage(other):
            growth = max(growth, int(other.stage_launch_reserve(index)))
    return growth


# The stages of the launch reserve of the calling thread (kernel_stack_stage.h), as (module, groups): the Gaussian
# plans are made here in Python, so a call opens the stage of its module with the groups of its kernels before its
# plans read the reserve (launch_stage), and the plans read it through stage_launch_reserve of that module on each
# device of the call. That read counts the groups of every stage of the process on the device (the registry that
# every extension joins, kernel_stack_bindings.h) and records the groups of this stage there until it ends, so a
# Gaussian call and a pseudotime or native stage on one device count each other's kernels. The worker threads of a
# call run in its stages (_carrying_counts).
_LAUNCH_STAGES = threading.local()


def _open_stages() -> list:
    stages = getattr(_LAUNCH_STAGES, 'open', None)
    if stages is None:
        stages = _LAUNCH_STAGES.open = []
    return stages


def in_launch_stage(module) -> bool:
    """Whether the calling thread is in a stage of the launch reserve of ``module`` (launch_stage)."""
    return any(each is module for each, _ in _open_stages())


@contextlib.contextmanager
def launch_stage(module, groups: int):
    """A stage of the launch reserve of the calling thread in the compiled ``module`` (the estimator or its surrogate
    test) that launches the kernels of ``groups`` (a mask of tenex_stack::groups) besides those of no group: entered
    before the plans of the call read the reserve, ended with the call (stack_stage_enter, stack_stage_leave of
    kernel_stack_bindings.h)."""
    module.stack_stage_enter(int(groups))
    stages = _open_stages()
    stages.append((module, int(groups)))
    try:
        yield
    finally:
        stages.pop()
        module.stack_stage_leave()


def _call_groups(options: dict) -> int:
    """The stack groups of the kernels of a compute() with these options (pair_stack_groups of its source lags, its
    history and its conditions); every group of the estimator when the options do not say (a call that its checks
    refuse)."""
    try:
        conditions = options.get('conditions')
        n_conditions = 0 if conditions is None else int(np.atleast_2d(np.asarray(conditions)).shape[0])
        return pair_stack_groups(len(source_lag_tuple(options.get('source_lags'))), int(options.get('history', 1)),
                                 n_conditions)
    except (TypeError, ValueError):
        return STACK_GROUPS['lag_pairs'] | STACK_GROUPS['wide_pairs']


def _stack_modules() -> tuple:
    """The compiled CUDA modules whose kernels a Gaussian TE call launches: the estimator and its surrogate test (when
    that module is built)."""
    modules = [_module(True)]
    try:
        from tenex.inference.gaussian_surrogate import _module as surrogate_module
        modules.append(surrogate_module())
    except (ImportError, RuntimeError, OSError):
        pass
    return tuple(modules)


def device_bound(device_index: int, max_gpu_memory=None, blas: bool = True, shared: bool = True,
                 groups: int = 0) -> int:
    """Bytes the buffers of a call may take on a device (call_bytes is planned within it): the room of the device for
    new segments of the allocator of PyTorch and its cached segments that hold no tensor (tenex._memory_plan
    .device_room_parts: the free memory less the part that cudaMalloc never takes, within a memory fraction of the
    process), less what a launch of its kernels may still add to the stack of the device (kernel_stack_growth) and less
    the cuBLAS handle that the call holds (blas_handle_bytes, outside the allocator and outside a memory fraction; blas
    False: a step whose native calls hold no handle, such as the sparse products, the exact filter and the analytic
    p-values),
    capped by max_gpu_memory (bytes, or a string with a unit; None: no cap), and its share while a
    stage runs again after the device ran out of memory (plan_share). The cap bounds what the process holds on the
    device during the call: the memory that PyTorch holds allocated there (tensors of the caller, the cuBLAS workspaces
    of PyTorch, which stay allocated) and the handle count against it. ``shared`` False: the whole room, not the share
    of a retry (the handle that a refusal states). ``groups``: the stack groups of the kernels that the step launches
    besides those of no group (pair_stack_groups; launch_growth)."""
    hold_pending()                      # a memory plan takes the pending GPUs of its call (tenex._device_calls)
    # (what a launch of a kernel of the step may still add to the stack reservation of the device: counted below)
    launch = launch_growth(device_index, groups)
    handle = blas_handle_bytes(device_index) if blas else 0
    # the new segments (the free memory less the launch, the part that cudaMalloc never takes and the handle, which
    # take free memory and not the segments of PyTorch; within a memory fraction) and the cached segments without a
    # tensor, released first when the free memory does not hold the launch and the handle (room_parts), at the share
    # of a retry
    new, releasable = room_parts(device_index, launch + handle, shared=shared)
    bound = new + releasable
    cap = _parse_bytes(max_gpu_memory)
    if cap is not None:
        from tenex._memory_plan import allocator_stats
        allocated = allocator_stats(device_index).get('allocated_bytes.all.current', 0)
        capped = cap - allocated - handle
        if shared:
            # (the capped room at the share of the plans as well, as room_parts takes it: the share of a retry, and
            # the test hook plan_share, whose shares above SHARE_ONE make the plans count on more than the cap)
            from tenex._memory_plan import SHARE_ONE
            from tenex._memory_plan import plan_share
            share = plan_share(_cuda_index(device_index))
            if share != SHARE_ONE and capped > 0:
                capped = capped * share // SHARE_ONE
        bound = min(bound, capped)
    return int(max(0, bound))


def bound_and_handle(devices, max_gpu_memory=None) -> tuple:
    """(bound, handle) of smallest_bound."""
    return smallest_bound(devices, max_gpu_memory)[:2]


def held_blocks(device) -> tuple:
    """The free blocks of the segments that the process holds with tensors on CUDA device ``device`` (plan_free_blocks
    of tenex._memory_plan: the counters of the allocator first, a snapshot only where segments that hold tensors have
    free parts); else none."""
    from tenex._memory_plan import plan_free_blocks
    blocks = plan_free_blocks(_cuda_index(device))
    return blocks if blocks is not None else ([], [])


def device_rooms(devices, max_gpu_memory=None, groups: int = 0) -> dict:
    """{device: (bound, handle, free_blocks)} for the devices of a call (CUDA indices): device_bound, the bytes of the
    cuBLAS handle that this bound leaves out there (as smallest_bound), and the free blocks of the segments that the
    process holds there with tensors (held_blocks). The allocator places the tensors of a native call in those free
    blocks before it makes new segments, so they change the new bytes of the call by the packing of its segments, to
    more or to fewer: the observed TE of the surrogate test took two segments of 20 MiB, 41,943,040 bytes, beside the
    blocks of the surrogate stage on the RTX PRO 6000, where its count from an empty cache was 35,651,584. The plans of
    run_devices count the tensors of a call with them (call_bytes)."""
    rooms = {}
    for d in devices:
        bound = device_bound(d, max_gpu_memory, groups=groups)
        handle = min(blas_handle_bytes(d), max(0, device_bound(d, max_gpu_memory, blas=False, shared=False,
                                                               groups=groups) -
                                                  device_bound(d, max_gpu_memory, shared=False, groups=groups)))
        rooms[_cuda_index(d)] = (bound, handle, held_blocks(d))
    return rooms


def smallest_bound(devices, max_gpu_memory=None, groups: int = 0) -> tuple:
    """(bound, handle, device): the smallest device_bound of the devices of a call, the bytes of its cuBLAS handle that
    this bound leaves out there, and the CUDA index of that device. The handle part is read at the whole room (not the
    share of a retry): the bound without the handle less the bound, so the whole handle where the free memory or a cap
    binds and none where a memory fraction of the process binds (the handle lies outside the allocator). A refusal
    states its need and the room with that part of the handle, both whole. ``groups``: the stack groups of the kernels
    that the call launches (device_bound)."""
    best = None
    for d in devices:
        bound = device_bound(d, max_gpu_memory, groups=groups)
        handle = min(blas_handle_bytes(d), max(0, device_bound(d, max_gpu_memory, blas=False, shared=False,
                                                               groups=groups) -
                                                  device_bound(d, max_gpu_memory, shared=False, groups=groups)))
        if best is None or bound < best[0]:
            best = (bound, handle, _cuda_index(d))
    return best


def _parse_bytes(value):
    if value is None or value == '':
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return int(value)
    text = str(value).strip().upper().replace('IB', '').replace('B', '')
    units = {'K': 2 ** 10, 'M': 2 ** 20, 'G': 2 ** 30, 'T': 2 ** 40}
    if text and text[-1] in units:
        return int(float(text[:-1]) * units[text[-1]])
    return int(float(text))


def _round_up(v: int, unit: int) -> int:
    return -(-v // unit) * unit


class DeviceMemoryError(MemoryRefusal):
    """The smallest block of a call (one source tile, one target tile, one chunk, and tiles of 16 sources for the
    integer products of the int8 paths) does not fit the device memory available to it: an indivisible unit, refused
    before any work (a MemoryRefusal, a ValueError)."""


@counts_call_code
def block_sizes(module, ns: int, n: int, plan: SamplePlan, path: str, history: int, n_conditions: int,
                itemsize: int, bound: int, tile: int = TILE, sample_major: bool = False,
                n_lags: int = 1, out_bytes: int = 24, handle: int = 0, device=None,
                rooms: dict | None = None) -> tuple[int, int, int]:
    """Source block, target block and target step (sb, tb, step) of a call within bound bytes. Each source block of
    a call goes to the device once per chunk and target block, and every target once per chunk and source block; the
    step (the targets that go through a chunk at a time, whole target tiles) sets the size of the chunk buffers and the
    number of GEMMs. Of the shapes that fit (target blocks of every target, then halved in whole tiles; source blocks
    of equal size, a multiple of lcm(SOURCE_TILE, n_lags) rows: whole source tiles and whole source blocks of n_lags
    rows, ns counting source rows; each with its largest step of whole tiles, one tile doubling to at most
    TARGET_STEP_MAX), the call takes the one with the fewest pieces (source blocks x target blocks x target steps of a
    target block, for each chunk); of equal pieces the fewest target blocks (every target first), then the fewest source
    blocks (the fewest copies of the targets). A larger bound fits every shape that a smaller one fits, so the pieces
    never grow with the bound. (Taking the largest source block that fit with one tile, then the step, gave 2 x 32
    pieces where 4 x 8 fit: 2,000 sources and targets on the RTX PRO 6000; halving the target block only when no source
    block fit with every target gave more pieces with a little more room, near chunks of 60 samples.) The three counts
    are the tiles of one grid of the call: one search, no route between them (each count alone can rise where the
    pieces fall, as 8 x 32 x 1 = 256 to 8 x 2 x 16 = 256 with fewer copies of the sources). The blocks and the step
    change no value.
    DeviceMemoryError (a MemoryRefusal, with the bytes) when even the smallest block does not fit: its need is the
    buffers of that block and the cuBLAS handle of the call (``handle``: the bytes of the handle that device_bound left
    out of ``bound``, smallest_bound), its available bytes the bound and that handle, on ``device`` (the CUDA index of
    the device whose bound binds, smallest_bound; None: the smallest device of the call). ``rooms`` (device_rooms: the
    bound, the handle and the held free blocks of each device of the call): a shape fits when its tensors, placed in
    the held free blocks of a device as the allocator places them, fit the bound of that device on every device, and
    the refusal names the device that the smallest block misses by the most (None: ``bound``, from an empty cache)."""
    unit = math.lcm(SOURCE_TILE, n_lags)
    min_sb, min_tb = min(ns, unit), min(n, tile)
    cap = TARGET_STEP_MAX if TARGET_STEP_MAX else n

    def need_of(s, t, h, free_blocks=None, product_tile=PRODUCT_TILE_SOURCES):
        return call_bytes(module, s, t, plan, path, history, n_conditions, itemsize, plan.n_chunks, tile,
                          sample_major, n_lags, out_bytes, product_tile=product_tile, step=h, free_blocks=free_blocks)

    def shape_fits(s, t, h):
        # (with ``rooms`` each device beside its held free blocks; without them the bound from an empty cache, the
        # facts of a call that plans for a device it does not hold yet)
        if rooms:
            return all(need_of(s, t, h, blocks) <= room for room, _, blocks in rooms.values())
        return need_of(s, t, h) <= bound

    def step_of(s, t):
        """The largest step of whole tiles (one tile, doubling, at most cap and t) at which the blocks (s, t) fit; 0
        when not even one tile fits."""
        h = min(t, tile)
        if not shape_fits(s, t, h):
            return 0
        while h < min(t, cap) and shape_fits(s, t, min(t, 2 * h)):
            h = min(t, 2 * h)
        return h
    # target blocks: every target, then halved (whole tiles) down to one tile; for each, source blocks of equal size for
    # 1, 2, ... blocks with their largest step. A shape of nb source blocks and nt target blocks has nb x nt pieces at
    # least, so the search of a target block stops at the first count of source blocks that cannot have fewer pieces
    # than the best one.
    best = None
    targets = [n]
    while targets[-1] > min_tb:
        targets.append(max(min_tb, _round_up(-(-targets[-1] // 2), tile)))
    for tb in targets:
        nt = -(-n // tb)
        if best is not None and nt >= best[0]:
            break
        seen = set()
        for blocks in range(1, -(-ns // max(1, min_sb)) + 1):
            sb = min(ns, _round_up(-(-ns // blocks), unit))
            nb = -(-ns // sb)                                   # (a size of equal blocks may take fewer of them)
            if best is not None and nb * nt >= best[0]:
                break
            if sb in seen:
                continue
            seen.add(sb)
            h = step_of(sb, tb)
            if h and (best is None or nb * nt * -(-tb // h) < best[0]):
                best = (nb * nt * -(-tb // h), sb, tb, h)
    if best is not None:
        return best[1], best[2], best[3]
    # not even the smallest block fits with steps of one tile: the smallest block with tiles of 16 sources for the
    # integer products (run_devices takes the largest tile that fits); a block that does not fit even so is refused
    # before any work
    if rooms:
        # (the device that the smallest block misses by the most, with its held free blocks)
        short = {d: (need_of(min_sb, min_tb, min_tb, blocks, 16), room, part) for d, (room, part, blocks) in rooms.items()}
        device = max(short, key=lambda d: short[d][0] - short[d][1])
        need, bound, handle = short[device]
    else:
        need = need_of(min_sb, min_tb, min_tb, product_tile=16)
    if need <= bound:
        return min_sb, min_tb, min_tb
    total, room = need + int(handle), max(0, int(bound)) + int(handle)
    beside = f" and the {int(handle):,} bytes of its cuBLAS handle" if handle else ""
    where = 'the smallest device of the call' if device is None else int(device)
    # (the code of the kernels that the call loaded, in both figures: tenex._memory_plan.memory_refusal)
    code = 0 if device is None else _call_code(int(device), 'device')
    raise DeviceMemoryError(memory_refusal(
        "the Gaussian TE", total, room, where,
        detail=f" ({total / 2 ** 30:.2f} GiB) for the {need:,} bytes of its smallest block ({min_sb} sources x "
               f"{min_tb} targets, chunks of {plan.max_nc} samples){beside}", code=code), need=total + code,
        available=room + code, device=None if device is None else int(device))


# ---------------------------------------------------------------- native calls
def _host_tensor(a: np.ndarray) -> torch.Tensor:
    """A tensor over the caller's array without a copy; the native code only reads it, so a read-only array is fine."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
        return torch.from_numpy(a)


def _call(module, x, c, plan, split_mean, split_sd, src_t, g0, g1, chunk_ids, tau, history, standardize, dev,
          path, per_chunk, profile, tile, sample_major, history_step=1, lags_t=None, n_lags=1, out_flags=None,
          product_tile=0, target_step=0, rows=None, staging_bytes=None):
    if lags_t is None:
        lags_t = torch.zeros(src_t.numel(), dtype=torch.int64)
    if rows is None:                                     # rows staged from the host
        rows = (torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32),
                torch.empty(0, dtype=torch.float64))
    # the input as the staging reads it: a dense tensor, or the tensors of InputValues.staging()
    x, host = (x[0], x[1:]) if isinstance(x, tuple) else (x, _PLAIN_STAGING)
    return module.compute(x, c, plan.ts, plan.sg, plan.tab, plan.seg_off, plan.seg_stat, split_mean, split_sd, src_t,
                          int(g0), int(g1), chunk_ids, int(tau), int(history), bool(standardize), int(dev),
                          gaussian_te_paths.PATH_CODE[path], SOURCE_TILE, int(tile),
                          {**gaussian_te_paths.PATH_SLICES, **gaussian_te_paths.PATH_MODULI}.get(
                              path, gaussian_te_paths.OZAKI_SLICES),
                          STAGING_THREADS, bool(per_chunk), bool(profile), bool(sample_major), int(history_step),
                          lags_t, int(n_lags), int(staging_piece_bytes() if staging_bytes is None else staging_bytes),
                          OUT_ALL if out_flags is None else int(out_flags), int(product_tile), int(target_step),
                          rows[0], rows[1], rows[2], *host)


# the staging tensors of a dense input (no compressed rows, no power of two, no shift)
_PLAIN_STAGING = (torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32),
                  torch.empty(0, dtype=torch.float32), 0, torch.empty(0, dtype=torch.int64),
                  torch.empty(0, dtype=torch.float64), torch.empty(0, dtype=torch.int64))


OUTPUTS = ('te', 'partial_correlation', 'p_values')
OUT_PC, OUT_PV, OUT_TE32, OUT_PC32 = 1, 2, 4, 8   # matches the native finish_device flags
OUT_ALL = OUT_PC | OUT_PV
OUT_SHARE_SHIFT = 8                         # out_flags bits 8 to 15: the code of the residual share (kOutShareShift)
OUT_COUPLING_SHIFT = 16                     # out_flags bits 16 to 23: the coupling share code (kOutCouplingShift)
# Residual shares of the float32 and float16 levels. Their products round each value against the largest of its row
# (in the chunk), so a pair loses its accuracy when one of these keeps only a small share of its variance:
#   - its target future given the conditioning set (a step or a trend that the own lags follow)
#   - its target future given the conditioning set and the source, (1 - r^2) of the former (a target future that the
#     source nearly reproduces: the TE of such a pair rests on 1 - r^2)
#   - its source given the conditioning set, with several source lags each lag given the conditioning set and the
#     lags before it (a variable that the own lags of the target or the conditions nearly reproduce, smooth sources
#     whose lags nearly reproduce each other)
# The pair kernels mark a pair below the share s of its GEMM path, level and number of samples (LEVEL_SHARES, the
# shares from the float64 moments of the target and the products of the pair), and compute() then takes the float64
# level (docs/compute.md, "GEMM path and precision"). LEVEL_SHARES: (path, level) -> ((largest samples or None, v),
# ...), s = 10^(-v / 10) up to that many samples. Basis: the raw differences from float64 (without marks) of 170,400
# pairs of an adversarial set (AR series, random walks, heavy tails, counts, steps, trends, two steps and sines of 10
# to 1e4 sd, near copies, heavy-tailed near copies, lag copies, smooth multi-lag sources, lag differences, smooth
# targets with history 2 to 4, tau 3, condition trends, sources near a condition, offsets, spikes) at T 300, 1,500,
# 10,000, 30,000 and 70,000 (more than one chunk): s is the smallest share of the grid of 1, 3 times a power of ten at
# which the largest difference of the pairs at or above s stays at least 3 times below the limit of the level
# (DATA_CHECK_LIMIT, 1e-4 and 1e-2) at every T (with LEVEL_PEAKS on the int8 slices at float32 and FP16). On a
# second draw of the set with the heavy-tailed copies below (895 calls on each path) the calls that keep their level
# differ from float64 by at most: CRT 8 moduli 8.8e-6, CRT 7 moduli 1.1e-3, the int8 slices 6.1e-6 (float32) and
# 1.5e-3 (float16), SGEMM 2.4e-5 (float32) and 1.3e-3 (float16), FP16 1.9e-3; in the TE 5.2e-6, 5.5e-4, 2.0e-5,
# 2.2e-4, 2.4e-5, 1.3e-3 and 9.4e-4 bits. The SGEMM path sums in float32 within a chunk, so its share grows with
# the samples, and FP16 rounds each value to 11 bits, which a few samples do not average out.
# The TE of a pair, -log2(1 - r^2) / 2, amplifies the error of r by r / ((1 - r^2) ln 2), so a pair whose 1 - r^2
# (its coupling share) lies below the share c of its path, level and samples (LEVEL_COUPLINGS, same layout) is marked
# as well. Basis: the raw differences of 214,800 pairs of the set above with copies of heavy-tailed sources (Student
# t 3 and 2.5, Laplace) one step later added, at the same T: c is the smallest share of the grid (with 0) at which the
# largest TE difference of the pairs at or above s and c stays at least 3 times below the limit of the level in bits
# (1e-4 and 1e-2) at every T. Without it the kept pairs reached TE differences of 2.0e-4 (CRT 8 moduli), 1.2e-1 (CRT
# 7 moduli), 3.0e-4 and 5.2e-1 (the int8 slices at float32 and float16) and 1.1e-1 bits (FP16); SGEMM needs none.
LEVEL_COUPLINGS = {('crt8', 'float32'): ((None, 25),), ('crt7', 'float16'): ((None, 30),),
                   ('ozaki4', 'float32'): ((None, 15),), ('ozaki4', 'float16'): ((None, 15),),
                   ('sgemm', 'float32'): ((None, 0),), ('sgemm', 'float16'): ((None, 0),),
                   ('fp16', 'float16'): ((999, 10), (None, 15))}
LEVEL_SHARES = {('crt8', 'float32'): ((None, 35),), ('crt7', 'float16'): ((None, 50),),
                ('ozaki4', 'float32'): ((None, 25),), ('ozaki4', 'float16'): ((None, 40),),
                ('sgemm', 'float32'): ((15000, 20), (None, 15)), ('sgemm', 'float16'): ((None, 35),),
                ('fp16', 'float16'): ((999, 20), (None, 30))}


def level_share_code(path: str, level: str, n_samples: int) -> int:
    """The code v of the residual share s = 10^(-v / 10) of a GEMM path at a level for a call of n_samples samples
    (LEVEL_SHARES), 0 for a path of the float64 level (no pair is marked). A path of a higher level than the call
    takes the share of its own level; a path without a share raises a ValueError."""
    if path in gaussian_te_paths.LEVEL_PATHS['float64']:
        return 0
    rule = LEVEL_SHARES.get((path, level)) or LEVEL_SHARES.get((path, gaussian_te_paths.PATH_LEVEL.get(path)))
    if rule is None:
        raise ValueError(f"no residual share for the GEMM path {path!r} at the level {level!r}")
    for top, tenths in rule:
        if top is None or int(n_samples) <= top:
            return int(tenths)
    raise ValueError(f"no residual share for the GEMM path {path!r} at {n_samples} samples")


def level_coupling_code(path: str, level: str, n_samples: int) -> int:
    """The code w of the coupling share c = 10^(-w / 10) (a pair with 1 - r^2 below c is marked; 0: none) of a GEMM
    path at a level for a call of n_samples samples (LEVEL_COUPLINGS), with the rules of level_share_code."""
    if path in gaussian_te_paths.LEVEL_PATHS['float64']:
        return 0
    rule = LEVEL_COUPLINGS.get((path, level)) or LEVEL_COUPLINGS.get((path, gaussian_te_paths.PATH_LEVEL.get(path)))
    if rule is None:
        raise ValueError(f"no coupling share for the GEMM path {path!r} at the level {level!r}")
    for top, tenths in rule:
        if top is None or int(n_samples) <= top:
            return int(tenths)
    raise ValueError(f"no coupling share for the GEMM path {path!r} at {n_samples} samples")


# The int8 slices at float32 and FP16 round the values of a row against its largest value with 28 and 11 bits, so a
# row whose largest deviation from its mean is many standard deviations (a heavy tail or a spike) keeps few bits for
# its other values, whatever the residual shares. A call on these paths whose largest deviation (largest_deviation)
# reaches LEVEL_PEAKS takes the float64 level (a path of the lower levels only raises a ValueError). Basis: on the
# adversarial set of LEVEL_SHARES and a second draw of it, the calls of the int8 slices at float32 below 30 standard
# deviations kept differences of at most 6.1e-6 (up to 6.8e-5 above, heavy-tailed near copies and Cauchy rows) and
# those of FP16 below 100 at most 2.5e-3 (9.3e-3 above, one spike of 1e4 sd), against limits of 1e-4 and 1e-2.
LEVEL_PEAKS = {('ozaki4', 'float32'): 30.0, ('fp16', 'float16'): 100.0}


def largest_deviation(data: np.ndarray, starts: np.ndarray, segment_standardize: bool, sample_major: bool) -> float:
    """The largest |x - mean| / sd of the values as a call reads them, over every variable and unit (each segment
    with segment_standardize, else the whole series): segment_sums of the native module (two passes). 0 for data
    without variation. data may also be InputValues (read in blocks of rows)."""
    x = _array_or_values(data)
    n_time = x.shape[0] if sample_major else x.shape[1]
    units = np.ascontiguousarray(starts if segment_standardize else np.zeros(1), dtype=np.int64)
    stats = _by_rows(x, sample_major, lambda rows, major: _module(False).segment_sums(
        rows, torch.from_numpy(units), major, True)).numpy()
    lengths = np.diff(np.append(units, n_time)).astype(np.float64)
    mean = stats[..., 0] / lengths
    sd = np.sqrt(stats[..., 1] / lengths)
    top = np.maximum(np.abs(stats[..., 3] - mean), np.abs(stats[..., 2] - mean))
    ratio = np.where((sd > 0) & (stats[..., 3] > stats[..., 2]), top / np.where(sd > 0, sd, 1.0), 0.0)
    return float(np.nanmax(ratio, initial=0.0))


def out_flags_of(out) -> int:
    """Match the presence and storage precision of the requested output arrays."""
    te, pc, pv = out
    te32 = te is not None and str(te.dtype).endswith('float32')
    pc32 = pc is not None and str(pc.dtype).endswith('float32')
    return ((OUT_PC if pc is not None else 0) | (OUT_PV if pv is not None else 0)
            | (OUT_TE32 if te32 else 0) | (OUT_PC32 if pc32 else 0))


def pair_out_bytes(flags: int) -> int:
    """Device bytes of one pair's outputs."""
    te = 4 if flags & OUT_TE32 else 8
    pc = (4 if flags & OUT_PC32 else 8) if flags & OUT_PC else 0
    return te + pc + (8 if flags & OUT_PV else 0)


def output_flags(outputs) -> tuple:
    """(te, partial correlation, p-value) flags of the requested outputs: a subset of OUTPUTS that includes 'te'."""
    if isinstance(outputs, str):
        outputs = (outputs,)
    names = tuple(outputs)
    unknown = [v for v in names if v not in OUTPUTS]
    if unknown or 'te' not in names:
        raise ValueError(f"outputs must be a subset of {OUTPUTS} that includes 'te'; got {outputs!r}")
    return tuple(v in names for v in OUTPUTS)


def source_lag_tuple(source_lags) -> tuple:
    """Validated source lags: (0,) for None; distinct integers >= 0, at most MAX_SOURCE_LAGS of them."""
    if source_lags is None:
        return (0,)
    values = np.atleast_1d(np.asarray(source_lags))
    if values.size and (values.dtype == np.bool_ or values.dtype.kind not in 'iu'):
        raise TypeError(f"source_lags must hold integers (as history and tau); got {source_lags!r}")
    lags = tuple(int(v) for v in values.ravel().tolist()) if values.ndim == 1 else ()
    if not lags or len(lags) > MAX_SOURCE_LAGS or len(set(lags)) != len(lags) or min(lags) < 0:
        raise ValueError(f"source_lags must hold 1 to {MAX_SOURCE_LAGS} distinct integers >= 0; got {source_lags!r}")
    return lags


def plan_lead(history: int, history_step: int, lags: tuple) -> int:
    """Steps before the present t that a sample reads: the oldest own lag and the largest source lag."""
    return max((int(history) - 1) * int(history_step), max(lags))


def condition_count(conditions, n_time: int) -> int:
    """Number of conditions of a call (the shape is checked here, the values by _conditions)."""
    if conditions is None:
        return 0
    shape = np.atleast_2d(conditions).shape
    if len(shape) != 2 or shape[1] != n_time:
        raise ValueError(f"conditions must have shape (n_conditions, {n_time}); got {shape}")
    return int(shape[0])


def check_problem(source_index: np.ndarray, n_vars: int, tau: int, history: int, n_conditions: int, n_lags: int,
                  starts: np.ndarray, n_time: int, lead: int) -> int:
    """The limits of a problem, checked in one order with one exception type (ValueError) for the CPU, the GPU and
    the sparse route: tau, history, the conditions, the sources, then the samples. A source with l lags enters
    history + 2 x conditions + l regressors, and the p-value needs at least one degree of freedom beyond them and the
    mean. Returns the number of samples (the time points t of every segment with t - lead and t + tau inside it)."""
    if tau < 1:
        raise ValueError(f"tau must be >= 1; got {tau}")
    if not 1 <= history <= MAX_HISTORY:
        raise ValueError(f"history must be in [1, {MAX_HISTORY}]; got {history}")
    if n_conditions > MAX_CONDITIONS:
        raise ValueError(f"at most {MAX_CONDITIONS} conditions are supported; got {n_conditions}")
    if history + 2 * n_conditions > MAX_CONDITIONING:
        raise ValueError(f"the conditioning set is too large: history + 2 x conditions must be at most "
                         f"{MAX_CONDITIONING}; got {history + 2 * n_conditions}")
    if source_index.ndim != 1 or source_index.size == 0:
        raise ValueError("sources must be a non-empty 1-D array of variable indices")
    if source_index.min() < 0 or source_index.max() >= n_vars:
        raise ValueError(f"source index out of range: the indices must lie in [0, {n_vars})")
    # a lead or tau of the length of the series or more leaves no sample (and would not fit the integers below)
    n_samples = 0 if int(lead) + int(tau) >= n_time else \
        int(np.maximum(0, np.diff(np.append(starts, n_time)) - int(lead) - int(tau)).sum())
    regressors = history + 2 * n_conditions + n_lags
    if n_samples <= regressors + 1:
        raise ValueError(f"too few samples for the conditioning set: {n_samples} samples, {regressors} regressors")
    return n_samples


RESULT_COPY_BYTES = 64 << 20                 # page-locked bytes of two pieces of the result writes


# The host outputs that running GPU calls have allocated and not yet written: a new array takes its pages when they are
# first written, so the available memory still counts them until the writes reach them. The steps of a call that size
# page-locked pieces or blocks of rows against the available host memory while its outputs are written (the staging
# and result pieces, the waves of the moments, the row blocks of the input) read it less these bytes (call_host_room),
# so that the pieces and the outputs never take the same memory twice.
_PENDING_HOST = {}
_PENDING_HOST_LOCK = threading.Lock()


@contextlib.contextmanager
def pending_host(size: int):
    """Counts ``size`` bytes of outputs of the calling call as pending (call_host_room) while the block runs."""
    key = object()
    with _PENDING_HOST_LOCK:
        _PENDING_HOST[key] = max(0, int(size))
    try:
        yield
    finally:
        with _PENDING_HOST_LOCK:
            _PENDING_HOST.pop(key, None)


def call_host_room():
    """tenex._memory_plan.host_room less the pending outputs of the running calls (pending_host), or None when the
    available memory is unknown."""
    from tenex._memory_plan import host_room
    room = host_room()
    if room is None:
        return None
    with _PENDING_HOST_LOCK:
        pending = sum(_PENDING_HOST.values())
    return max(0, int(room) - pending)
# Pinning avoids a staging copy but locks pages for the lifetime of the engine. The default
# overlaps staging with GPU computation. The gaussian_pin_input test hook can request pinning
# on the first call ('1') or on reuse ('auto') for inputs of at least PIN_MIN_BYTES.
_PIN_INPUT_MODE = '0'
PIN_MIN_BYTES = 64 << 20


def _unpin(module, ptr: int, _array) -> None:
    try:
        module.host_unregister(ptr)
    except Exception:                                     # interpreter shutdown: the process releases the pages
        pass


def pin_input(owner, array: np.ndarray, n_call: int, n_devices: int = 1) -> bool:
    """Page-locks array (C-contiguous, owned by or referenced from owner) for the lifetime of owner, following
    _PIN_INPUT_MODE (or the hook gaussian_pin_input) and the number n_call (1, 2, ...) of the owner's GPU calls. True when the array is
    page-locked after the call; a refused registration leaves the staging path in place (the same results). Only a
    dense NumPy array is registered, and only when the available host memory holds it besides the staging pieces of
    a call on n_devices GPUs (the pages it locks are no longer available to the call); otherwise the call stages its
    rows through those pieces."""
    import weakref
    if getattr(owner, '_pinned_input', None) is not None:
        return True
    mode = _hooks.get('gaussian_pin_input', _PIN_INPUT_MODE).strip().lower()
    if mode not in ('auto', '0', '1'):
        raise ValueError(f"the hook gaussian_pin_input must be 'auto', '0' or '1'; got {mode!r}")
    if not isinstance(array, np.ndarray):
        return False
    if mode == '0' or array.nbytes < PIN_MIN_BYTES or (mode == 'auto' and n_call < 2) or not array.flags['C_CONTIGUOUS']:
        return False
    from tenex._memory_plan import host_room
    room = host_room()
    if room is not None and array.nbytes + 2 * STAGING_PIECE_BYTES * max(1, int(n_devices)) > room:
        return False
    module = _module(True)
    ptr = int(array.ctypes.data)
    if module.host_register(ptr, int(array.nbytes)) != 0:    # e.g. memory already registered by another engine
        return False
    owner._pinned_input = weakref.finalize(owner, _unpin, module, ptr, array)
    return True


RESULT_WRITE_THREADS = 8                     # host threads that write result blocks into the output arrays
RESULT_PIECES = 16                           # page-locked pieces of RESULT_COPY_BYTES / 2 for the writes (kept)
RESULT_INLINE_BYTES = 4 << 20                # a block of at most these bytes is written by the calling thread
_write_pool = None
_write_pool_lock = threading.Lock()


def _writer_pool():
    """The host threads of the result writes, made once for the process (no thread start in a call)."""
    global _write_pool
    with _write_pool_lock:
        if _write_pool is None:
            from tenex._worker_pool import ThreadPoolExecutor
            _write_pool = ThreadPoolExecutor(max_workers=max(1, min(RESULT_WRITE_THREADS, _host_threads())),
                                             thread_name_prefix='tenex-result')
        return _write_pool


# Page-locked pieces of RESULT_COPY_BYTES / 2 kept for the process (at most RESULT_PIECES): a writer takes the pieces
# of a block (as many as the block fills, up to RESULT_PIECES) before its copies start and gives them back when it
# closes, so a later call of the same shapes allocates no page-locked memory. Pieces made on demand while the copies
# run would leave their count to the timing of the host threads, so that the second call of a process could make the
# pieces that the first did not need (mESC: 7 ms of a call of 23 ms).
_free_pieces: list = []
_free_pieces_lock = threading.Lock()


def release_host_pieces() -> None:
    """Gives the page-locked pieces that the process keeps for the result writes (_free_pieces) back, and the
    page-locked blocks that the PyTorch allocator of page-locked memory keeps, when that allocator exists in this
    build (a cache of the copies: a later call makes its pieces again, with the same values)."""
    with _free_pieces_lock:
        _free_pieces.clear()
    empty = getattr(torch._C, '_host_emptyCache', None)
    if empty is not None and torch.cuda.is_initialized():
        empty()


def result_pieces() -> int:
    """Page-locked pieces of RESULT_COPY_BYTES / 2 that a ResultWriter takes at most: RESULT_PIECES, fewer (at least
    one) when the available host memory does not hold them besides the pieces that the process keeps. The pieces
    only stage the copies, so their number changes no value."""
    room = call_host_room()
    if room is None:
        return int(RESULT_PIECES)
    with _free_pieces_lock:
        kept = len(_free_pieces)
    return int(max(1, min(RESULT_PIECES, kept + room // (RESULT_COPY_BYTES // 2))))


def _is_device_output(dst) -> bool:
    return isinstance(dst, torch.Tensor) and dst.is_cuda


class ResultWriter:
    """Writes the device result blocks of a call into its output arrays: NumPy arrays on the host, or CUDA tensors
    (device-resident results, all on one device).
    Host outputs: a block of at most RESULT_INLINE_BYTES is written by the device worker itself. A larger block goes
    to page-locked pieces (device to host at the link rate) and the worker goes on with its next block, while the
    host threads of the process write the pieces into the output arrays (the float64 -> float32 rounding of the TE
    included). The output arrays of a call are new, so these writes also take the page faults of their first touch;
    on several cores they run at several times the rate of one (about 10 GB/s on one core, 40 GB/s on eight, RTX PRO
    6000 Max-Q host).
    Device outputs: a block of the output device is copied there by the worker; a block of another device goes
    through a page-locked piece on the host (GPU-to-GPU copies are not used) and a host thread copies it to the output
    device on a side stream.
    The values reach the outputs unchanged (the TE rounded once to float32, as the NumPy assignment does), so the bits
    do not depend on the thread count, the order or where the outputs live."""

    def __init__(self, out, n_threads: int | None = None, piece_bytes: int | None = None,
                 n_pieces: int | None = None, inline_bytes: int | None = None):
        self.out = out
        self.workspace = current_storage.get() if mapped_outputs(out) else None
        self.write_lock = threading.Lock()
        self.piece_elems = max(1, (piece_bytes or RESULT_COPY_BYTES // 2) // 8)
        self.inline_bytes = RESULT_INLINE_BYTES if inline_bytes is None else int(inline_bytes)
        self.free = queue.Queue()
        self._n_pieces = 1 if self.workspace is not None else int(n_pieces) if n_pieces else None   # (result_pieces at the first reservation)
        self.made = 0
        self.errors = []
        self.futures = []
        self.closed = False                      # (close: a write after it raises instead of waiting for a piece)
        self.lock = threading.Lock()
        self.pool = None
        if n_threads is not None:                # a pool of its own (tests); the process pool otherwise
            from tenex._worker_pool import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(max_workers=max(1, int(n_threads)), thread_name_prefix='tenex-result')
        self.side = {}                           # output device -> side stream of the host-thread copies
        for dst in out:
            if _is_device_output(dst) and dst.device not in self.side:
                with torch.cuda.device(dst.device):
                    stream = torch.cuda.Stream(device=dst.device)
                    stream.wait_stream(torch.cuda.current_stream(dst.device))   # after the outputs are filled
                self.side[dst.device] = stream

    @property
    def n_pieces(self) -> int:
        """The pieces of the writer: result_pieces when the writer first takes one (the staging pieces of the call
        are made by then, so the count reads the memory that they leave)."""
        if self._n_pieces is None:
            self._n_pieces = int(result_pieces())
        return self._n_pieces

    def least_bytes(self, n_devices: int = 1) -> int:
        """The page-locked bytes that the writes take at least: one piece when a block can go through pieces (host
        outputs, or blocks of several GPUs), else none."""
        host = any(dst is not None and not _is_device_output(dst) for dst in self.out)
        return int(RESULT_COPY_BYTES // 2) if host or int(n_devices) > 1 else 0

    def _reserve(self, count: int) -> None:
        """Pieces of the standard size for the writer up to count (from the process, else new ones)."""
        if self.piece_elems != RESULT_COPY_BYTES // 2 // 8:
            return
        with self.lock:
            while self.made < min(count, self.n_pieces):
                with _free_pieces_lock:
                    piece = _free_pieces.pop() if _free_pieces else None
                if piece is None:
                    # (counted once it exists: a failed page-locked allocation leaves no piece to wait for)
                    piece = torch.empty(self.piece_elems, dtype=torch.float64, pin_memory=True)
                self.made += 1
                self.free.put(piece)

    def _piece(self, elems: int) -> torch.Tensor:
        with self.lock:
            if self.closed:
                raise RuntimeError("the result writer of the call is closed")
            # pieces of the standard size come from _reserve only (write takes those of a block before its copies),
            # so the count of a call does not depend on the timing of the host threads: wait for a free one
            standard = self.piece_elems == RESULT_COPY_BYTES // 2 // 8 and self.made > 0
            if not standard and self.made < self.n_pieces and self.free.empty():
                piece = None
                if self.piece_elems == RESULT_COPY_BYTES // 2 // 8 and elems <= self.piece_elems:
                    with _free_pieces_lock:
                        if _free_pieces:
                            piece = _free_pieces.pop()
                if piece is None:
                    piece = torch.empty(max(self.piece_elems, elems), dtype=torch.float64, pin_memory=True)
                self.made += 1                                         # (once the piece exists)
                return piece
        while True:
            try:
                piece = self.free.get(timeout=1.0)
                break
            except queue.Empty:
                if self.closed:
                    raise RuntimeError("the result writer of the call is closed") from None
        if piece.numel() < elems:                                      # rows wider than a piece: one row at a time
            try:
                piece = torch.empty(elems, dtype=torch.float64, pin_memory=True)
            except BaseException:
                self.free.put(piece)                                   # (the piece it would replace)
                raise
        return piece

    @staticmethod
    def _rows_index(r, device):
        return r if isinstance(r, slice) else torch.as_tensor(np.asarray(r, dtype=np.int64), device=device)

    def _put(self, dst, r, g0, g1, view):
        """view (rows x columns, host page-locked) into rows r and columns g0 .. g1 of dst."""
        if _is_device_output(dst):
            stream = self.side[dst.device]
            with torch.cuda.device(dst.device), torch.cuda.stream(stream):
                dst[self._rows_index(r, dst.device), g0:g1] = view.to(dst.device, non_blocking=True).to(dst.dtype)
            stream.synchronize()                                       # the piece is free again
        elif self.workspace is not None:
            # one write into the mapped outputs at a time, its dirty pages within the room of the call beside the
            # reservations of the running calls (call_host_room)
            with self.write_lock:
                step = self.workspace.write_rows(4096 + (g1 - g0) * dst.itemsize, len(view), room=call_host_room())
                for i in range(0, len(view), step):
                    part = view[i:i + step]
                    rows = (slice(r.start + i, r.start + i + len(part)) if isinstance(r, slice) else r[i:i + step])
                    dst[rows, g0:g1] = part.numpy()
                    dst.flush()
        else:
            dst[r, g0:g1] = view.numpy()

    def _task(self, piece, dst, r, g0, g1, n_rows, cols, dtype):
        try:
            if not self.errors:
                self._put(dst, r, g0, g1, piece.view(dtype)[:n_rows * cols].view(n_rows, cols))
        except Exception as e:      # noqa: BLE001 (re-raised by close)
            self.errors.append(e)
        finally:
            self.free.put(piece)

    def write(self, rows, g0: int, g1: int, blocks) -> None:
        """Copies the device blocks (te, partial correlation, p-value of len(rows) x (g1 - g0); None for an output
        that is not wanted) into rows (a slice or an index array) and columns g0 .. g1 of the outputs: blocks on the
        device of a device output and small blocks directly, the others through page-locked pieces and the host
        threads; returns when the blocks may be freed."""
        if self.closed:
            raise RuntimeError("the result writer of the call is closed")
        # the pieces of every output of the block that goes through pieces, taken together before the first copy
        # (pieces taken for one output at a time would leave the count of a call to the timing of the host threads)
        pieces = 0
        for dst, t in zip(self.out, blocks):
            if dst is None or t is None or int(t.shape[0]) == 0 or int(t.shape[1]) == 0:
                continue
            if (_is_device_output(dst) and t.device == dst.device) or \
                    (not _is_device_output(dst) and t.numel() * t.element_size() <= self.inline_bytes):
                continue
            ratio = 8 // t.element_size()
            per = max(1, min(int(t.shape[0]), self.piece_elems * ratio // max(1, int(t.shape[1]))))
            pieces += -(-int(t.shape[0]) // per)
        if pieces:
            self._reserve(pieces)
        for dst, t in zip(self.out, blocks):
            if dst is None or t is None:
                continue
            n_rows, cols = int(t.shape[0]), int(t.shape[1])
            if n_rows == 0 or cols == 0:
                continue
            if _is_device_output(dst) and t.device == dst.device:
                with torch.cuda.device(dst.device):
                    dst[self._rows_index(rows, dst.device), g0:g1] = t.to(dst.dtype)
                continue
            if not _is_device_output(dst) and t.numel() * t.element_size() <= self.inline_bytes:
                self._put(dst, rows, g0, g1, t.cpu())                    # small block, no handoff
                continue
            ratio = 8 // t.element_size()                   # elements of the block in one float64 element of a piece
            per = max(1, min(n_rows, self.piece_elems * ratio // max(1, cols)))
            pool = self.pool or _writer_pool()
            for k0 in range(0, n_rows, per):
                k1 = min(n_rows, k0 + per)
                piece = self._piece(-(-(k1 - k0) * cols // ratio))
                try:
                    piece.view(t.dtype)[:(k1 - k0) * cols].view(k1 - k0, cols).copy_(t[k0:k1])
                    r = slice(rows.start + k0, rows.start + k1) if isinstance(rows, slice) else rows[k0:k1]
                    fut = pool.submit(carried(self._task), piece, dst, r, g0, g1, k1 - k0, cols, t.dtype)
                except BaseException:
                    self.free.put(piece)               # (a copy or a submit that fails gives the piece back)
                    raise
                with self.lock:
                    self.futures.append(fut)

    def close(self) -> None:
        """Waits for every queued write (and the device copies of device outputs), gives the pieces back and raises
        the first error last; a write after it raises."""
        with self.lock:
            self.closed = True
        failure = None
        for fut in self.futures:
            try:
                fut.result()
            except BaseException as error:      # noqa: BLE001 (raised after the cleanup)
                failure = failure or error
        fut = None                              # (the last future, which may hold the error)
        self.futures = []
        if self.pool is not None:
            self.pool.shutdown(wait=True)
        # the pieces of the standard size go back to the process (at most RESULT_PIECES of them are kept)
        size = RESULT_COPY_BYTES // 2 // 8
        while not self.free.empty():
            piece = self.free.get()
            with _free_pieces_lock:
                if piece.numel() == size and len(_free_pieces) < RESULT_PIECES:
                    _free_pieces.append(piece)
        for dst in self.out:
            if _is_device_output(dst):
                torch.cuda.current_stream(dst.device).synchronize()
        if failure is None and self.errors:
            failure = self.errors[0]
        # The writer keeps no error once it raised one: the traceback of the error holds the frames of the write
        # (_task, whose self is this writer) and of this close, so a kept error, future or local would hold the error
        # and those frames (with their pieces and outputs) in a cycle until the cycle collector runs.
        self.errors = []
        if failure is not None:
            try:
                raise failure
            finally:
                failure = None


# Device-resident results of the engine (TransferEntropyEngine.compute with density='gaussian' on a GPU): the TE
# (float32), partial correlation and p-value (float64) stay on the first device when they fit there together with the
# blocks that the call would take with its outputs on the host, so that keeping them never shrinks the blocks of the
# work; host copies are made on first access. With sources (fewer than the variables) the outputs hold the rows of the
# sources only (output_rows_bytes). The test hook gaussian_results (tenex._hooks): 'auto' (the default, the hook
# unset), 'device' (always; a ValueError before any work when the outputs alone exceed the bound of the device) or
# 'host' (never). Outputs that the host cannot hold
# stay on the device when they fit there alone. Where the outputs live changes no value.
RESULTS_DEVICE_SHARE = None        # None: that plan; a number: the outputs on the device up to this share of its bound


def output_rows_bytes(n_vars: int, n_sources: int | None, want_pc: bool, want_pv: bool, *, te_bytes: int = 4,
                      pc_bytes: int = 8) -> tuple[int, int]:
    """(bytes of the outputs of an engine call, bytes it holds besides them at the end): the rows of the sources
    (every variable without sources, or with as many sources as variables), the TE (te_bytes: 4 for float32, the
    default, 8 for float64), the partial correlation (pc_bytes: 8 for float64, the default, 4 for float32) and the
    float64 p-value, the float64 partial-correlation buffer of the analytic p-values when the partial correlation is
    not an output; at the end of a device-resident call with sources the float32 TE rows become the values of the
    computed pairs (4 bytes for each, made while the rows are held)."""
    outputs, ends = output_rows_sizes(n_vars, n_sources, want_pc, want_pv, te_bytes=te_bytes, pc_bytes=pc_bytes)
    return int(sum(outputs)), int(sum(ends))


def output_rows_sizes(n_vars: int, n_sources: int | None, want_pc: bool, want_pv: bool, *, te_bytes: int = 4,
                      pc_bytes: int = 8) -> tuple[tuple, tuple]:
    """output_rows_bytes by tensor: (the bytes of each output tensor of an engine call, in the order of their
    allocation, the bytes of each tensor it holds besides them at the end)."""
    ns = n_vars if n_sources is None else int(n_sources)
    rows = ns if ns < n_vars else n_vars
    cells = rows * n_vars
    outputs = (cells * int(te_bytes), cells * int(pc_bytes) * bool(want_pc), cells * 8 * bool(want_pv),
               cells * 8 * bool(want_pv and not want_pc))
    ends = (4 * rows * (n_vars - 1),) if rows < n_vars and int(te_bytes) == 4 else ()
    return tuple(int(size) for size in outputs if size > 0), tuple(int(size) for size in ends)


def check_host_outputs(n_vars: int, n_sources: int | None, want_pc: bool, want_pv: bool, *, te_bytes: int = 4,
                       pc_bytes: int = 8) -> None:
    """A ValueError, before any work, when the host outputs of an engine call (output_rows_bytes) exceed the
    available host memory (tenex._memory_plan.host_room; no check when it is unknown): the outputs are the result of
    the call and cannot be split."""
    from tenex._memory_plan import host_room
    need, _ = output_rows_bytes(n_vars, n_sources, want_pc, want_pv, te_bytes=te_bytes, pc_bytes=pc_bytes)
    room = host_room()
    if room is not None and need > room:
        from tenex._memory_plan import refusal
        raise refusal(f"the outputs of the Gaussian TE ({n_vars:,} variables, "
                      f"{n_vars if n_sources is None else int(n_sources):,} sources)", need, room, 'the host',
                      memory='host')


class SourceRows(_Resident):
    """An (n, n) output of an engine call with density='gaussian' and sources (fewer than the variables), held as its
    computed rows: the (sources, n) rows in the order of src_idx, a host array (``rows``) or, for device-resident
    outputs, a CUDA tensor (``device``). Every other row of the (n, n) array holds ``fill`` (0 for the TE and the
    partial correlation, 1 for the p-value), as in the (n, n) outputs that the call would write. The (n, n) host
    array is made on first use (get), with the type of the rows; release_device moves device rows to the host as
    rows. A copy or pickle is the (n, n) host array."""

    __slots__ = ('rows', 'src_idx', 'n', 'fill')

    def __init__(self, rows, src_idx, n: int, fill: float):
        super().__init__(None)
        self.src_idx = np.asarray(src_idx, dtype=np.int64)
        self.n = int(n)
        self.fill = fill
        if torch.is_tensor(rows) and rows.is_cuda:
            self.device = rows
        else:
            self.rows = rows

    def set(self, value):
        self.rows = None
        super().set(value)

    def source_rows(self) -> np.ndarray | None:
        """The (sources, n) host rows without the (n, n) array (rows of it once it is made)."""
        if self.host is not None:
            return self.host[self.src_idx]
        if self.rows is not None:
            return self.rows
        return None if self.device is None else _to_host(self.device)

    def get(self):
        if self.host is None:
            rows = self.source_rows()
            if rows is not None:
                host = np.full((self.n, self.n), self.fill, dtype=rows.dtype)
                host[self.src_idx] = rows
                self.host, self.rows = host, None
        return self.host

    def release_device(self):
        if self.device is not None:
            if self.host is None and self.rows is None:
                self.rows = _to_host(self.device)
            self.device = None

    def restore_bytes(self) -> int:
        return 0

    def restore_device(self, device):
        return None

    def __reduce__(self):
        return (_Resident, (self.get(),))


def source_rows_output(rows, src_idx, n: int, fill: float):
    """The holder of an (n, n) output computed as the rows of the sources src_idx (SourceRows); the TE rows on a
    device become the values of the computed pairs (_PairRows of a PairBlock, which the FDR method reads in place),
    made from the rows in the pair order of build_pairs (the source with itself is not a computed pair: 0 in the
    (n, n) matrix, as the call leaves it)."""
    if fill == 0.0 and torch.is_tensor(rows) and rows.is_cuda and rows.dtype == torch.float32:
        from tenex._memory_plan import device_room
        from tenex._memory_plan import fitting_items
        src = np.asarray(src_idx, dtype=np.int64)
        s, n = int(rows.shape[0]), int(n)
        dev = rows.device
        with torch.cuda.device(dev):
            values = torch.empty(s * (n - 1), dtype=torch.float32, device=dev)
            src_t = torch.as_tensor(src, device=dev)
            # blocks of rows: the mask (1 byte), the row positions (8 bytes a row), the int64 positions of its
            # entries (16) and the values (4) of a pair, in the segments of the PyTorch allocator
            step = fitting_items(s, lambda rows: (rows * n, 8 * rows, 16 * rows * n, 4 * rows * n), device_room(dev),
                                 device=dev)
            for a in range(0, s, step):
                b = min(s, a + step)
                keep = torch.ones((b - a, n), dtype=torch.bool, device=dev)
                keep[torch.arange(b - a, device=dev), src_t[a:b]] = False
                values[a * (n - 1):b * (n - 1)] = rows[a:b][keep]
                del keep
        return _PairRows(PairBlock(values, src, n))
    return SourceRows(rows, src_idx, n, fill)


def te_source_rows(result, source_index) -> np.ndarray:
    """(sources, n) float32 host rows of the TE of the sources source_index of a TransferEntropyResult (a new array),
    without its (n, n) matrix when the result holds the rows (SourceRows) or the pair values (_PairRows) of these
    sources."""
    src = np.asarray(source_index, dtype=np.int64)
    held = result._matrix
    if isinstance(held, SourceRows) and np.array_equal(held.src_idx, src):
        rows = held.source_rows()
        if rows is not None:
            return np.array(rows, dtype=np.float32, order='C', copy=True)
    if isinstance(held, _PairRows) and held.host is None and held.pairs is not None and \
            np.array_equal(held.pairs.src_idx, src) and held.pairs.n == len(result.variable_names):
        block = held.pairs
        rows = np.zeros((len(src), block.n), dtype=np.float32)
        rows[block._row_mask(np)] = _to_host(block.values)
        return rows
    return np.ascontiguousarray(np.asarray(result.matrix, dtype=np.float32)[src])


def results_on_device(device_index: int, n_vars: int, want_pc: bool, want_pv: bool, max_gpu_memory=None, *,
                      n_time: int | None = None, n_sources: int | None = None, itemsize: int = 4,
                      history: int = 1, n_conditions: int = 0, source_lags=None, sample_major: bool = False,
                      segments=None, tau: int = 1, history_step: int = 1, gemm_precision: str | None = None,
                      te_bytes: int = 4, pc_bytes: int = 8) -> bool:
    """Whether the engine keeps the outputs of a call on device_index: when the outputs and the blocks of the call
    (block_sizes with the outputs on the host, on the GEMM path of the call that takes the most memory) fit the
    memory bound of the device together. n_time, n_sources, itemsize (of the data), history, n_conditions, source_lags,
    sample_major, segments, tau and history_step describe the call as compute() takes them; without n_time the outputs
    stay on the host. gemm_precision: the level of the call, whose paths are those of
    gaussian_te_paths.LEVEL_PATHS (with the float64 paths that a lower level takes for an input it cannot hold);
    None: every path. te_bytes and pc_bytes: the bytes of a TE and of a partial correlation value (4 for float32
    storage, 8 for float64; the p-value is float64)."""
    mode = _hooks.get('gaussian_results', 'auto').strip().lower() or 'auto'
    if mode not in ('auto', 'device', 'host'):
        raise ValueError(f"the hook gaussian_results must be 'auto', 'device' or 'host'; got {mode!r}")
    if mode == 'host':
        return False
    from tenex._memory_plan import device_reserved_bytes
    outputs, ends = output_rows_sizes(n_vars, n_sources, want_pc, want_pv, te_bytes=te_bytes, pc_bytes=pc_bytes)
    # the outputs, and the outputs with the tensors of the end, in the segments of the PyTorch allocator beside the
    # held free blocks of the device
    need = device_reserved_bytes(device_index, *outputs)
    end = device_reserved_bytes(device_index, *outputs, *ends)
    bound = device_bound(device_index, max_gpu_memory,
                         groups=pair_stack_groups(len(source_lag_tuple(source_lags)), history, n_conditions))
    if mode == 'device':
        if end > bound:
            raise refusal("the hook gaussian_results=device keeps the outputs of the Gaussian TE on the device: it", end,
                          bound, device_index, detail=f" ({end / 2 ** 30:.2f} GiB)")
        return True
    if RESULTS_DEVICE_SHARE is not None:
        return need <= RESULTS_DEVICE_SHARE * bound
    if n_time is None or end > bound:
        return False
    from tenex._memory_plan import host_room
    room = host_room()
    if room is not None and sum(outputs) > room:
        return True                    # the host cannot hold the outputs: the blocks of the call take the rest
    ns = n_vars if n_sources is None else int(n_sources)
    history, n_conditions, itemsize = int(history), int(n_conditions), int(itemsize)
    lags = source_lag_tuple(source_lags)
    n_lags = len(lags)
    plan = sample_plan(segment_starts(segments, int(n_time)), int(n_time), int(history), int(tau),
                       lead=plan_lead(int(history), int(history_step), lags))
    module = _module(True)
    out_bytes = int(te_bytes) + int(pc_bytes) * bool(want_pc) + 8 * bool(want_pv)
    tile = default_tile(n_vars)
    paths = gaussian_te_paths.PATH_LIMIT if gemm_precision is None else gaussian_te_paths.LEVEL_PATHS[gemm_precision]
    for path in paths:
        if path in gaussian_te_paths.INT8_PATHS and plan.max_nc > 131072:
            continue
        try:
            sb, tb, h = block_sizes(module, ns * n_lags, n_vars, plan, path, history, n_conditions, itemsize, bound,
                                    tile, sample_major, n_lags, out_bytes)
        except DeviceMemoryError:
            return False
        work = call_bytes(module, sb, tb, plan, path, history, n_conditions, itemsize, plan.n_chunks, tile,
                          sample_major, n_lags, out_bytes, step=h if h < tb else None,
                          free_blocks=held_blocks(device_index))
        if max(need + work, end) > bound:
            return False
    return True


def _stage_dict(stage_ms) -> dict:
    v = stage_ms.tolist()
    out = {k: v[i] / 1e3 for i, k in enumerate(_STAGES)}
    out.update(chunks=int(v[11]), chunk_samples=int(v[12]), ozaki_digits=v[13] < 0, ozaki_chunks=int(v[14]),
               ozaki_slicing=v[15] / 1e3, ozaki_gemm=v[16] / 1e3, ozaki_combine=v[17] / 1e3, host_fill=v[18] / 1e3)
    return out


def _add_stages(total: dict, st: dict) -> None:
    for key, value in st.items():
        if isinstance(value, bool):
            total[key] = total.get(key, False) or value
        else:
            total[key] = total.get(key, 0) + value


def split_moments(module, data: np.ndarray, plan: SamplePlan, sample_major: bool, segment_standardize: bool):
    """Mean and sd (float64, variables x split segments) of every variable over each segment that the plan splits over
    chunks (a host pass over those segments, by rows in a fixed order, on the host threads of the process: the chains
    of a row do not depend on them); empty when there is none or no standardization."""
    if segment_standardize and len(plan.split_bounds):
        bounds = torch.from_numpy(plan.split_bounds)
        return _by_rows(data, sample_major, lambda rows, major: module.segment_moments(
            rows, bounds[:, 0], bounds[:, 1], max(STAGING_THREADS * 4, _host_threads()), major))
    empty = torch.empty((0, 0), dtype=torch.float64)
    return empty, empty


def run_devices(module, data: np.ndarray, source_index: np.ndarray, devices: list[int], *, tau: int = 1,
                history: int = 1, conditions=None, segments=None, segment_standardize: bool = True,
                gemm_path: str = 'dgemm', split: str = 'blocks', max_gpu_memory=None, block=None, plan=None,
                tile: int | None = None, out=None, out_rows=None, profile: bool = False,
                sample_major: bool = False, history_step: int = 1, source_lags=None, outputs=OUTPUTS,
                writer: ResultWriter | None = None, split_stats=None, device_rows: dict | None = None,
                level_share: int = 0, level_coupling: int = 0, product_tile=None) -> dict:
    """The work of a problem on the given devices with the given path and split (no automatic choice).
    data stays float32 or float64 (C-contiguous) and is never copied as a whole: (n_vars, T), or (T, n_vars) when
    sample_major (each chunk then goes to the device as sample rows and is turned into variable rows there), or
    InputValues (the staging writes the values of the rows of each step from the input and its tables).
    out: optional (te, partial correlation, p-value) arrays of shape (n_rows, n_vars) that receive source i in row
    out_rows[i]; writer: the ResultWriter of out (a new one, closed before the return, when None); split_stats: the
    split_moments of the data and plan (or a future of them), made here when None; device_rows: for some devices
    the CSR of the data by variable on that device (gptr, gidx, gval of the sparse route), from which a call on that
    device makes its rows instead of staging them from the host (the same values). level_share: v > 0 marks the pairs
    below the residual share 10^(-v / 10) (TE NaN, level_share_code), and level_coupling: w > 0 those whose
    1 - r^2 lies below 10^(-w / 10) (TE NaN, level_coupling_code), both counted in 'level_marks' of the result.
    product_tile (int8 paths): None for tiles of PRODUCT_TILE_SOURCES source rows, 'auto' for the tile of the fastest
    GEMM stage measured on the first device (gaussian_te_paths.tile_seconds; 'product_tile_choice' of the result says
    how it was chosen), or a number of source rows; a smaller tile when it does not fit the memory bound. The tile
    changes no value."""
    t0 = time.perf_counter()
    tau, history, history_step = int(tau), int(history), int(history_step)
    n_time, n = data.shape if sample_major else data.shape[::-1]
    starts = segment_starts(segments, n_time)
    c = _conditions(conditions, n_time)
    if segment_standardize:
        c = _standardize_rows(c, starts, n_time)
    lags = source_lag_tuple(source_lags)
    n_lags = len(lags)
    if plan is None:
        plan = sample_plan(starts, n_time, history, tau, lead=plan_lead(history, history_step, lags))
    m = c.shape[0]
    # (the stack group of the pair kernel of the call: its plans count the growth of that kernel alone, launch_growth)
    groups = pair_stack_groups(n_lags, history, m)
    if plan.n_samples <= history + 2 * m + n_lags + 1:
        raise ValueError(f"too few samples for the conditioning set: {plan.n_samples} samples, "
                         f"{history + 2 * m + n_lags} regressors")
    if gemm_path in gaussian_te_paths.INT8_PATHS and plan.max_nc > 131072:
        raise ValueError("the int8 paths need chunks of at most 131,072 samples")
    xt, ct = (data.staging() if isinstance(data, InputValues) else _host_tensor(data)), torch.from_numpy(c)
    if split_stats is not None:
        split_mean, split_sd = split_stats.result() if hasattr(split_stats, 'result') else split_stats
    else:
        split_mean, split_sd = split_moments(module, data, plan, sample_major, segment_standardize)
    src = np.ascontiguousarray(source_index, dtype=np.int64)
    ns = len(src)
    # source rows: the n_lags rows of each source block, in order, each with its lag
    src_rows = np.repeat(src, n_lags)
    lag_rows = np.tile(np.asarray(lags, dtype=np.int64), ns)
    if out is None:                                     # every entry is written by the blocks
        want = output_flags(outputs)
        out = tuple(np.empty((ns, n)) if w else None for w in want)
        out_rows = np.arange(ns)
    out_rows = np.asarray(out_rows, dtype=np.int64)
    contiguous_rows = bool(np.all(np.diff(out_rows) == 1)) if ns > 1 else True
    t_prep = time.perf_counter() - t0
    tile = default_tile(n) if tile is None else int(tile)
    if block is None:
        # (each device with the free blocks that the process holds there with tensors, device_rooms; the smallest
        # bound, as smallest_bound, for the refusal)
        rooms = device_rooms(devices, max_gpu_memory, groups)
        where = min(rooms, key=lambda d: rooms[d][0])
        bound, handle = rooms[where][:2]
        block = block_sizes(module, ns * n_lags, n, plan, gemm_path, history, m, data.dtype.itemsize, bound, tile,
                            sample_major, n_lags, pair_out_bytes(out_flags_of(out)), handle=handle, device=where,
                            rooms=rooms)
    sb, tb = block[0] // n_lags, block[1]                # sources of a block (whole source blocks), targets
    step = int(block[2]) if len(block) > 2 and block[2] < block[1] else 0   # targets of a step (0: every target)
    _note_plan(block=(sb, tb, step or tb), chunks=plan.n_chunks)
    stages = {d: {} for d in devices}
    lock = threading.Lock()

    own_writer = writer is None
    if own_writer:
        writer = ResultWriter(out)
    staging = staging_piece_bytes(len(devices), reserve=writer.least_bytes(len(devices)))
    flags = out_flags_of(out)
    pair_bytes = pair_out_bytes(flags)
    flags |= int(level_share) << OUT_SHARE_SHIFT | int(level_coupling) << OUT_COUPLING_SHIFT
    marks = [0]
    # int8 paths: the integer products of the sources of a block in tiles of the requested size (every source of a
    # block with fewer), else in the largest tile of whole groups of 16 sources that fits the memory bound (the block
    # was sized with tiles of PRODUCT_TILE_SOURCES sources, the tile when the memory has shrunk since); the same bits
    # either way
    rooms_now = device_rooms(devices, max_gpu_memory, groups)
    where_now = min(rooms_now, key=lambda d: rooms_now[d][0])
    bound_now, handle_now = rooms_now[where_now][:2]

    def tile_fits(product_tile):
        """Whether the block with integer products in tiles of product_tile sources fits every device of the call, its
        tensors placed in the held free blocks of each (device_rooms)."""
        return all(call_bytes(module, block[0], block[1], plan, gemm_path, history, m, data.dtype.itemsize,
                              plan.n_chunks, tile, sample_major, n_lags, pair_bytes, product_tile=product_tile,
                              step=step or None, free_blocks=blocks) <= room for room, _, blocks in rooms_now.values())

    def tile_probe(tiles):
        """{tile: (GEMM-stage seconds, max / min of the timed runs)}: the source rows of the first block against the
        targets of its first step over the first chunk, on the first device, in tiles of each size (the stages that
        the tile changes: the integer products, their combination and the slicing). The sizes take turns in rounds,
        a warm-up round and then TILE_RUNS timed rounds (the faster run of each size counts), so that a change of
        the clock of the GPU during the measurement reaches every size alike."""
        h = step or block[1]
        ids = torch.zeros(1, dtype=torch.int64)
        rows = min(block[0], ns * n_lags)
        src_t, lags_t = torch.from_numpy(src_rows[:rows]), torch.from_numpy(lag_rows[:rows])
        runs = {t: [] for t in tiles}
        try:
            for _ in range(1 + gaussian_te_paths.TILE_RUNS):
                for t in tiles:
                    res = _call(module, xt, ct, plan, split_mean, split_sd, src_t, 0, h, ids, tau, history,
                                segment_standardize, devices[0], gemm_path, True, True, tile, sample_major,
                                history_step, lags_t, n_lags, flags, 0 if t >= rows else t, 0,
                                (device_rows or {}).get(devices[0]))
                    st = _stage_dict(res[4])
                    del res
                    runs[t].append(st['ozaki_gemm'] + st['ozaki_combine'] + st['ozaki_slicing'])
            out = {t: (min(v[1:]), max(v[1:]) / max(min(v[1:]), 1e-12)) for t, v in runs.items()}
        except _ALLOCATION_ERRORS as e:
            if not _out_of_memory(e):
                raise
            release_device_cache(devices[0])
            return {}
        return out
    requested, tile_choice = PRODUCT_TILE_SOURCES, None
    if product_tile == 'auto':
        unit = math.lcm(16, n_lags)                 # whole groups of 16 rows and whole source blocks
        tiles = sorted({t // unit * unit for t in gaussian_te_paths.TILE_SIZES if unit <= t < block[0]} | {block[0]})
        tiles = [t for t in tiles if tile_fits(None if t >= block[0] else t)]
        if gemm_path in gaussian_te_paths.INT8_PATHS and len(tiles) > 1:
            shape_key = (f"{gemm_path}/{_r16(block[0])}/{_r16((history + 1) * (step or block[1]))}/"
                         f"{_r16(plan.max_nc)}")
            gemm_s = 2.0 * ns * n_lags * (history + 1) * n * plan.n_samples / gaussian_te_paths.SLOWEST_GEMM_RATE
            seconds, status = gaussian_te_paths.tile_seconds(module, devices[0], shape_key, tiles, tile_probe,
                                                             gemm_s >= gaussian_te_paths.TILE_MEASURE_MIN_S)
            if seconds:
                requested = min(tiles, key=lambda t: (seconds[t], -t))
            tile_choice = dict(status=status, shape=shape_key, seconds=seconds, tile=int(requested))
    elif product_tile is not None:
        requested = int(product_tile)
    product_tile = 0 if block[0] <= requested else requested
    if gemm_path in gaussian_te_paths.INT8_PATHS and not tile_fits(16):
        # not even tiles of 16 sources fit the block planned before (the memory has shrunk since): the block is planned
        # again within the memory there is now (smaller blocks, the same bits); block_sizes refuses, before any work, a
        # call whose smallest block does not fit
        block = block_sizes(module, ns * n_lags, n, plan, gemm_path, history, m, data.dtype.itemsize, bound_now, tile,
                            sample_major, n_lags, pair_bytes, handle=handle_now, device=where_now, rooms=rooms_now)
        sb, tb = block[0] // n_lags, block[1]
        step = int(block[2]) if block[2] < block[1] else 0
        _note_plan(block=(sb, tb, step or tb))
        product_tile = 0 if block[0] <= requested else requested
    if not tile_fits(product_tile or None):
        lo, hi = 1, max(1, -(-min(block[0], requested) // 16))      # tiles of lo .. hi groups of 16 sources
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if tile_fits(16 * mid):
                lo = mid
            else:
                hi = mid - 1
        product_tile = 16 * lo                                       # the largest tile that fits (16 sources at least)

    def write(rows0, rows1, g0, g1, te, pc, pv):
        """Device blocks of sources rows0 .. rows1 and targets g0 .. g1 into the requested outputs (None: skipped)."""
        r = slice(int(out_rows[rows0]), int(out_rows[rows0]) + rows1 - rows0) if contiguous_rows else out_rows[rows0:rows1]
        if level_share or level_coupling:
            marked = int(torch.isnan(te).sum())
            if marked:
                with lock:
                    marks[0] += marked
        writer.write(r, g0, g1, (te, pc, pv))

    try:
        all_chunks = torch.arange(plan.n_chunks, dtype=torch.int64)
        waves = None
        if split == 'samples' and len(devices) > 1 and plan.n_chunks > 1 and (sb, tb) == (ns, n):
            waves = sample_waves(8 * int(module.moments_size(block[0], n, history, m, SOURCE_TILE, tile, n_lags)),
                                 plan.n_chunks, len(devices))
        done = False
        if waves is not None:
            src_t = torch.from_numpy(src_rows)
            lags_all = torch.from_numpy(lag_rows)
            errors = []
            acc, t_add = None, 0.0
            try:
                for ranges in waves:
                    parts = [None] * len(ranges)

                    wave_stop = threading.Event()

                    def run_range(i, ranges=ranges, parts=parts, wave_stop=wave_stop):
                        try:
                            dev = devices[i]
                            pieces = [np.ascontiguousarray(ranges[i], dtype=np.int64)]
                            got = []
                            while pieces:
                                if wave_stop.is_set():          # (an error of another range, or of the caller)
                                    return
                                piece = pieces.pop(0)
                                try:
                                    res = _call(module, xt, ct, plan, split_mean, split_sd, src_t, 0, n,
                                                torch.from_numpy(piece), tau, history, segment_standardize, dev,
                                                gemm_path, True, profile, tile, sample_major, history_step, lags_all,
                                                n_lags, flags, product_tile, step, (device_rows or {}).get(dev),
                                                staging_bytes=staging)
                                except _ALLOCATION_ERRORS as e:
                                    # the room has shrunk since the plan: the chunks of the range one call at a time
                                    # (the same per-chunk moments), else the blocks split below
                                    if not _out_of_memory(e) or len(piece) == 1:
                                        raise
                                    _count_retry()
                                    release_device_cache(dev)
                                    pieces = [piece[j:j + 1] for j in range(len(piece))] + pieces
                                    continue
                                got.append(res[5].numpy())
                                if profile:
                                    with lock:
                                        _add_stages(stages[dev], _stage_dict(res[4]))
                                del res
                            parts[i] = got[0] if len(got) == 1 else np.concatenate(got)
                        except Exception as e:      # noqa: BLE001 (re-raised in the caller thread)
                            errors.append(e)
                            return
                    run_threads(_carrying_counts(run_range), [(i,) for i in range(len(ranges))], errors, wave_stop)
                    missing = [i for i, part in enumerate(parts) if part is None]
                    if missing:
                        raise RuntimeError(f"the sample chunks of the Gaussian TE: the ranges {missing} of a wave "
                                           f"were not finished, and no worker raised an error")
                    t_wave = time.perf_counter()
                    if acc is None:
                        acc = np.zeros(parts[0].shape[1])
                    add_in_order(acc, [row for p in parts for row in p])   # chunk order: waves, ranges, rows
                    parts.clear()                            # the page-locked moments of the wave
                    t_add += time.perf_counter() - t_wave
                te, pc, pv = module.finish(torch.from_numpy(acc), src_t, 0, n, plan.n_samples, history, m, SOURCE_TILE,
                                           tile, devices[0], n_lags, flags)
                done = True
            except _ALLOCATION_ERRORS as e:
                # a whole block or the finish no longer fits a device: the blocks split, which splits its items
                # until they fit and adds the chunks in the same order (the outputs are written only at the end)
                if not _out_of_memory(e):
                    raise
                acc = parts = None
                _count_retry()
                for d in devices:
                    release_device_cache(d)
        if done:
            write(0, ns, 0, n, te, pc, pv)
            del te, pc, pv
            n_used = max(len(ranges) for ranges in waves)
            info = dict(split='samples', host_add_s=t_add, product_tile=product_tile, waves=len(waves),
                        product_tile_choice=tile_choice)
        else:
            src_blocks = [(i, min(ns, i + sb)) for i in range(0, ns, sb)]
            source_unit = math.lcm(SOURCE_TILE, n_lags) // n_lags          # sources of the smallest source block
            n_tiles = -(-n // tile)
            per_block = -(-tb // tile)
            n_tb = max(-(-n_tiles // per_block), min(len(devices), n_tiles) if len(src_blocks) < len(devices) else 1)
            tgt_blocks = split_tiles(n, n_tb, tile)
            # with several blocks the items differ in size: give the cached blocks back after each item, so the cache
            # never holds the segments of two items at once and the peak stays within the planned bound
            release = [len(src_blocks) * len(tgt_blocks) > len(devices)]
            items = WorkItems((s0, s1, g0, g1) for s0, s1 in src_blocks for g0, g1 in tgt_blocks)
            n_items = items.qsize()
            n_used = min(len(devices), n_items)
            errors = []

            def item_bytes(s0, s1, g0, g1, dev):
                """call_bytes of the item (sources s0 .. s1, targets g0 .. g1) with the steps and tile of the call, on
                device dev with the free blocks that the process holds there with tensors now (held_blocks, read
                again: a failed item or a release changes them since the plan)."""
                h = step if 0 < step < g1 - g0 else 0
                return call_bytes(module, (s1 - s0) * n_lags, g1 - g0, plan, gemm_path, history, m, data.dtype.itemsize,
                                  plan.n_chunks, tile, sample_major, n_lags, pair_bytes,
                                  product_tile=product_tile or None, step=h or None, free_blocks=held_blocks(dev))

            def item_launch(dev):
                """The free memory that an item takes outside the allocator of PyTorch on device dev: the stack growth
                of its kernels (launch_growth) and its cuBLAS handle."""
                return launch_growth(dev, groups) + blas_handle_bytes(dev)


            def least_shapes():
                """The (sources, targets) of the least items of the call: the items that no halving splits, one
                source unit against one target tile, and the rest of the sources and of the targets at the ends of
                the call where they leave less than a unit or a tile. A rest can take more memory than a whole unit:
                its tensors pack into the segments of the PyTorch allocator differently (144 sources x 64 targets
                took 2 + 20 + 20 MiB where 256 x 64 took 2 + 20 + 12 MiB, the gaussian_surrogate family of the edge
                gate, RTX 2080 Ti)."""
                sources = {min(source_unit, ns)} | ({ns % source_unit} if ns > source_unit and ns % source_unit else set())
                targets = {min(tile, n)} | ({n % tile} if n > tile and n % tile else set())
                return [(a, b) for a in sorted(sources) for b in sorted(targets)]

            def check_least(dev, shared=False):
                """Before an item is split again: the refusal of the call when its least item (one source unit
                against one target tile) does not fit the room of device dev without the share of the plans
                (device_bound, shared=False). The halves of an item that ran out of memory went down to the least item,
                which then ran in the cached segments that the failed items left, below the capacity at which its plan
                fits: the edge gate found the call running two pages below its edge under plans that counted on four
                times the room (RTX 2080 Ti, 159 halvings)."""
                room = device_bound(dev, max_gpu_memory, shared=shared, groups=groups)
                least_item, least_sources, least_targets = max(
                    (item_bytes(0, s, 0, t, dev), s, t) for s, t in least_shapes())
                if least_item <= room:
                    return
                handle = min(blas_handle_bytes(dev), max(0, device_bound(dev, max_gpu_memory, blas=False, shared=False,
                                                                         groups=groups) - room))
                total, available = least_item + handle, max(0, room) + handle
                beside = f" and the {handle:,} bytes of its cuBLAS handle" if handle else ""
                # (the code of the kernels that the call loaded, in both figures: tenex._memory_plan.memory_refusal)
                code = _call_code(int(dev), 'device')
                raise DeviceMemoryError(memory_refusal(
                    "the Gaussian TE", total, available, int(dev),
                    detail=f" ({total / 2 ** 30:.2f} GiB) for the {least_item:,} bytes of its smallest block "
                           f"({least_sources * n_lags} sources x {least_targets} targets, chunks of "
                           f"{plan.max_nc} samples){beside}", code=code), need=total + code,
                    available=available + code, device=int(dev))

            def by_chunks(dev, s0, s1, g0, g1):
                """The item one chunk at a time: the moments of each chunk to the host, added in chunk order, then
                the outputs (finish): the bits of one call over every chunk, with the memory of one chunk."""
                rows_t = torch.from_numpy(src_rows[s0 * n_lags:s1 * n_lags])
                lags_t = torch.from_numpy(lag_rows[s0 * n_lags:s1 * n_lags])
                acc, stage = None, None
                for c in range(plan.n_chunks):
                    res = _call(module, xt, ct, plan, split_mean, split_sd, rows_t, g0, g1,
                                torch.tensor([c], dtype=torch.int64), tau, history, segment_standardize, dev, gemm_path,
                                True, profile, tile, sample_major, history_step, lags_t, n_lags, flags, product_tile,
                                step if 0 < step < g1 - g0 else 0, (device_rows or {}).get(dev), staging_bytes=staging)
                    part = res[5].numpy()
                    if acc is None:
                        acc = np.zeros(part.shape[1])
                    acc += part[0]
                    stage = res[4].clone() if stage is None else stage + res[4]
                    del res, part
                te, pc, pv = module.finish(torch.from_numpy(acc), rows_t, g0, g1, plan.n_samples, history, m,
                                           SOURCE_TILE, tile, dev, n_lags, flags)
                return te, pc, pv, None, stage

            def worker(dev):
                while True:
                    item = items.take()
                    if item is None:
                        return
                    s0, s1, g0, g1 = item[:4]
                    try:
                        t_call = time.perf_counter()
                        if len(item) > 4:                       # the smallest item, one chunk at a time
                            res = by_chunks(dev, s0, s1, g0, g1)
                            t_out = time.perf_counter()
                            write(s0, s1, g0, g1, res[0], res[1], res[2])
                            del res
                            items.finish()
                            continue
                        # the room of the device now (another process may have taken memory since the plan): an
                        # item that no longer fits goes back in halves before its call (the same bits), and the
                        # smallest item runs one chunk at a time
                        whole = item_bytes(s0, s1, g0, g1, dev) <= device_bound(dev, max_gpu_memory, groups=groups)
                        halves = None if whole else _item_halves(s0, s1, g0, g1, source_unit, tile)
                        if halves is None and not whole and plan.n_chunks == 1:
                            # (the least item in one chunk, which the room no longer holds beside the free blocks held
                            # now: refused typed before its call when its need exceeds the room without the share.
                            # The first call of a fresh process found free blocks held after its plan, and its least
                            # item ran out of memory in two segments of 20 MiB where the plan counted 35,651,584
                            # bytes: the gaussian_surrogate family of the edge gate, cold, on the RTX 2080 Ti)
                            check_least(dev)
                        if halves is not None:
                            check_least(dev)
                            _count_retry()
                            release_device_cache(dev, need=max(item_bytes(*half[:4], dev) for half in halves),
                                                 launch=item_launch(dev))
                            for half in halves:
                                items.put(half)
                            items.finish()
                            release[0] = True
                            continue
                        try:
                            # (the cuBLAS handle of the call takes the free memory outside the allocator, and the
                            # tensors of the call the free memory beside it: the segments that the item before cached
                            # go back to the device first when that leaves too little for the tensors. The second item
                            # found 96 MB free beside 84 MB cached, its handle took 66 MB and its tensors ran out of
                            # memory: RTX PRO 6000, 85 to 160 pages of the gaussian family of the edge gate)
                            release_device_cache(dev, need=item_bytes(s0, s1, g0, g1, dev), launch=item_launch(dev))
                            if whole or plan.n_chunks == 1:
                                res = _call(module, xt, ct, plan, split_mean, split_sd,
                                            torch.from_numpy(src_rows[s0 * n_lags:s1 * n_lags]), g0, g1, all_chunks,
                                            tau, history, segment_standardize, dev, gemm_path, False, profile, tile,
                                            sample_major, history_step,
                                            torch.from_numpy(lag_rows[s0 * n_lags:s1 * n_lags]),
                                            n_lags, flags, product_tile, step if 0 < step < g1 - g0 else 0,
                                            (device_rows or {}).get(dev), staging_bytes=staging)
                            else:
                                res = by_chunks(dev, s0, s1, g0, g1)
                        except DeviceLeaseError:
                            raise                   # (kept for the caller below, never a reason to split)
                        except _ALLOCATION_ERRORS as e:
                            # too little memory for the planned block (memory taken since the plan, or an
                            # allocation the plan does not know): the item goes back in two halves of whole source
                            # units (else of whole target tiles), which give the same bits; the smallest item runs
                            # again one chunk at a time
                            halves = _split_item(e, s0, s1, g0, g1, source_unit, tile)
                            if halves is not None:
                                check_least(dev)
                            if halves is None:
                                if not (_out_of_memory(e) and whole and plan.n_chunks > 1):
                                    raise
                                _count_retry()
                                release_device_cache(dev)
                                items.put((s0, s1, g0, g1, 'chunks'))
                                items.finish()
                                release[0] = True
                                continue
                            _count_retry()
                            release_device_cache(dev)
                            for half in halves:
                                items.put(half)
                            items.finish()
                            release[0] = True
                            continue
                        t_out = time.perf_counter()
                        write(s0, s1, g0, g1, res[0], res[1], res[2])
                        items.finish()
                        stage_ms = res[4]
                        del res
                        if profile:
                            st = _stage_dict(stage_ms)
                            st.update(native_call=t_out - t_call, results_to_host=time.perf_counter() - t_out)
                            with lock:
                                _add_stages(stages[dev], st)
                    except Exception as e:      # noqa: BLE001 (re-raised in the caller thread)
                        errors.append(e)
                        return
            # (before the first item: a call whose least items do not fit the room that its plans take on a device
            # (the share of the plans, as the items read it) is refused typed with the need of the largest of them,
            # before any item runs. The first call of a fresh process ran three items, and its rest of 144 sources
            # ran out of memory after eight attempts: 24 pages of the gaussian_surrogate family of the edge gate,
            # RTX 2080 Ti)
            for d in devices[:n_used]:
                check_least(d, shared=True)
            run_threads(_carrying_counts(worker), [(d,) for d in devices[:n_used]], errors, items.stop)
            items.check('the blocks of the Gaussian TE')
            info = dict(split='blocks', items=n_items, product_tile=product_tile, product_tile_choice=tile_choice)
    finally:
        if own_writer:
            writer.close()
    res = dict(te_bits=out[0], partial_correlation=out[1], p_value=out[2], n_samples=plan.n_samples, source_lags=lags,
               seconds=time.perf_counter() - t0, block=(sb, tb, step or tb), n_gpus=n_used, chunks=plan.n_chunks,
               prepare_s=t_prep, level_marks=marks[0], **info)
    if profile:
        res['stages'] = {d: s for d, s in stages.items() if s}
    return res


ADD_SLICE_VALUES = 1 << 20              # values of a slice of the in-order sums of add_in_order (a thread task)


def add_in_order(acc: np.ndarray, rows: list) -> None:
    """acc += rows[0]; acc += rows[1]; ... (float64), in slices of the elements on the host write threads: every
    element takes its additions in the order of the rows, so the sums have the bits of the plain loop for any
    slices and threads."""
    n = acc.shape[0]
    if not rows:
        return
    if n * len(rows) < 4 * ADD_SLICE_VALUES:
        for row in rows:
            acc += row
        return

    def add(a, b):
        target = acc[a:b]
        for row in rows:
            target += row[a:b]
    pool = _writer_pool()
    for job in [pool.submit(carried(add), a, min(n, a + ADD_SLICE_VALUES)) for a in range(0, n, ADD_SLICE_VALUES)]:
        job.result()


def sample_waves(part_bytes: int, n_chunks: int, n_devices: int):
    """The chunks of the samples split as waves of ranges: wave w is a list of chunk ranges in chunk order, range i
    for device i, and the host adds the per-chunk moments (part_bytes each, page-locked) of a wave in chunk order
    before the next wave starts, so the sum is the same sequence of float64 additions for any waves. One wave of the
    ranges of every device when the host holds the moments of every chunk with their sum (or its memory is unknown),
    else waves whose moments fit the available host memory with the sum; None when it does not hold the sum and the
    moments of one chunk (the blocks split then adds the chunks on the devices, in the same order)."""
    n_ranges = min(int(n_devices), int(n_chunks))
    whole = [r for r in np.array_split(np.arange(n_chunks), n_ranges) if len(r)]
    room = call_host_room()
    if room is None or (n_chunks + 1) * part_bytes <= room:
        return [whole]
    held = int(room) // max(1, int(part_bytes)) - 1                  # moments of chunks a wave holds besides the sum
    if held < 1:
        return None
    n_ranges = min(n_ranges, held)
    per_wave = n_ranges * max(1, held // n_ranges)
    waves = []
    for w0 in range(0, n_chunks, per_wave):
        ids = np.arange(w0, min(n_chunks, w0 + per_wave))
        waves.append([r for r in np.array_split(ids, min(n_ranges, len(ids))) if len(r)])
    return waves


def staging_piece_bytes(n_calls: int = 1, reserve: int = 0) -> int:
    """Bytes of each of the two page-locked staging pieces of a native call when n_calls calls run at once: at most
    STAGING_PIECE_BYTES (the size that overlaps the host fill with the copies), less when the available host memory
    (call_host_room) beside ``reserve`` bytes (the least result pieces of the call) does not hold two of them for every
    call: the largest power of two that the room holds twice for every call (at least one byte: a piece then holds
    one row or sample row of a step). The pieces only stage the copies, so their size changes no value."""
    room = call_host_room()
    if room is None:
        return int(STAGING_PIECE_BYTES)
    room = max(0, int(room) - int(reserve))
    if room >= 2 * max(1, int(n_calls)) * STAGING_PIECE_BYTES:
        return int(STAGING_PIECE_BYTES)
    # a power of two: the allocator of page-locked memory of PyTorch rounds every block up to a power of two, so a
    # piece of another size would take up to twice its bytes
    share = int(room // (2 * max(1, int(n_calls))))
    return int(1 << (share.bit_length() - 1)) if share >= 1 else 1


def _find_degenerate(src: np.ndarray, args: dict, device: int, device_csr, max_gpu_memory, devices=None,
                     prepare: bool = False):
    """gaussian_te_degenerate.find on CUDA device `device` within the room of the device: a filter that runs out of
    memory (an allocation that its plan does not count, or memory taken by another process since the plan) runs again
    within half the room it was given, read again, down to its smallest blocks. It only reads the inputs, and its
    pairs are exact, so the blocks change no pair. devices: the GPUs of the call, which share the pass over a dense
    input (gaussian_te_degenerate.native_projections). prepare: gaussian_te_degenerate.prepare_find instead (the
    pairs left to the bordering of minors pending, for finish_find)."""
    gaussian_te_degenerate.prepare(torch.device('cuda', device))     # (what its steps keep once, before the room)
    available = device_bound(device, max_gpu_memory, blas=False)
    step = gaussian_te_degenerate.prepare_find if prepare else gaussian_te_degenerate.find
    while True:
        try:
            return step(src, args, torch.device('cuda', device), device_csr=device_csr, available=available,
                        devices=devices)
        except _ALLOCATION_ERRORS as e:
            if not _out_of_memory(e) or available <= 1:
                raise
            _count_retry()
            release_device_cache(device)
            available = min(available // 2, device_bound(device, max_gpu_memory, blas=False))


def _prepare_degenerate(src: np.ndarray, args: dict, device, max_gpu_memory, devices, held: int):
    """With several standardized segments, the exact test of the pairs with |r| = 1 runs before the work of the call
    (gaussian_te_degenerate.prepare_find, on the CPU or CUDA device `device`): only there can a pair need the bordering
    of minors, whose host memory no shape bounds; its bound is checked beside the ``held`` host bytes of the call
    (check_fallback), so that a refusal comes before any score, and finish_find decides those pairs after the scores
    within it. None otherwise: the test runs after the scores (find), with the device CSR of the call when there is
    one."""
    if not args['segment_standardize'] or len(args['starts']) < 2:
        return None
    if device is None:
        prepared = gaussian_te_degenerate.prepare_find(src, args)
    else:
        found = []
        run_threads(_carrying_counts(lambda: found.append(_find_degenerate(src, args, int(device), None,
                                                                           max_gpu_memory, devices=devices,
                                                                           prepare=True))), [()])
        prepared = found[0]
    gaussian_te_degenerate.check_fallback(prepared, held)
    return prepared


# The errors of a native call that _out_of_memory may take for a failed device allocation: those of the PyTorch
# allocator and of CUDA (RuntimeError), and the typed refusal of a cuBLAS handle that the call could not make
# (MemoryRefusalError of the extension, a ValueError). Any other error goes on as it is.
_ALLOCATION_ERRORS = (torch.cuda.OutOfMemoryError, RuntimeError, ValueError)


def _out_of_memory(error: BaseException) -> bool:
    """True for a failed device allocation of a native call: of the PyTorch allocator or of cuBLAS. A cuBLAS handle
    that the call could not make is refused typed after a release of the cached blocks of PyTorch
    (create_blas_handle, blas_handle_room.h). It counts as a failed allocation, as the untyped status 3 of cublasCreate
    did, so the item, block or launch runs again in smaller parts and the least part ends with the typed refusal. No
    other ValueError is one."""
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    text = str(error)
    if isinstance(error, ValueError):
        return 'for a handle of cuBLAS' in text
    return 'out of memory' in text or 'cuBLAS error 3 ' in text or 'CUBLAS_STATUS_ALLOC_FAILED' in text


def _split_item(error, s0: int, s1: int, g0: int, g1: int, source_unit: int, tile: int):
    """The two halves of the item (sources s0 .. s1, targets g0 .. g1) of a call that ran out of device memory: the
    sources in whole units of source_unit, else the targets in whole tiles; None when the error is not a failed
    allocation or the item is a single unit and tile."""
    if not _out_of_memory(error):
        return None
    return _item_halves(s0, s1, g0, g1, source_unit, tile)


def _item_halves(s0: int, s1: int, g0: int, g1: int, source_unit: int, tile: int):
    """The two halves of an item: the sources in whole units of source_unit, else the targets in whole tiles; None
    for a single unit and tile."""
    if s1 - s0 > source_unit:
        mid = s0 + _round_up(-(-(s1 - s0) // 2), source_unit)
        return [(s0, mid, g0, g1), (mid, s1, g0, g1)]
    if g1 - g0 > tile:
        mid = g0 + _round_up(-(-(g1 - g0) // 2), tile)
        return [(s0, s1, g0, mid), (s0, s1, mid, g1)]
    return None


DATA_CHECK_SOURCES, DATA_CHECK_TARGETS = 64, 256
# the check (about 0.1-0.2 s) runs for calls of at least DATA_CHECK_MIN_WORK source rows x variables x samples, so
# that it stays within a few percent of the call: a rule of the problem alone (never of a predicted time), so whether
# a call is checked does not depend on the GPU or the load
DATA_CHECK_MIN_WORK = 10 ** 13


def _data_check(module, x, src, choice, plan, starts, conditions, tau, history, standardize, sample_major,
                history_step, lags, precision, max_gpu_memory) -> dict:
    """Error of the chosen lower-precision path on the caller's own data: a fixed sample of sources and targets over
    every sample of the call, run with the chosen path and with the float64 CRT int8 route (exact sums, the same bits
    on every GPU) on the first device. Raises when the largest partial-correlation difference exceeds the limit of the
    level; never switches paths. The pairs that the chosen path marks below the residual share or the coupling share
    of its level (level_share_code, level_coupling_code) are left out of the comparison (the call takes the float64 level for them). Runs for calls
    of at least DATA_CHECK_MIN_WORK, so its outcome depends only on the data and the arguments. It copies the rows of
    the sample (at most DATA_CHECK_SOURCES + DATA_CHECK_TARGETS) over the whole series."""
    limit = gaussian_te_paths.DATA_CHECK_LIMIT[gaussian_te_paths.PATH_LEVEL[choice['path']]]
    n_vars = x.shape[1] if sample_major else x.shape[0]
    if len(src) * len(lags) * n_vars * plan.n_samples < DATA_CHECK_MIN_WORK:
        return dict(skipped='short call', limit=limit)
    t0 = time.perf_counter()
    pick = lambda m, k: np.unique(np.linspace(0, m - 1, min(m, k)).round().astype(np.int64))  # noqa: E731
    src_sel = src[pick(len(src), DATA_CHECK_SOURCES)]
    tgt_sel = pick(n_vars, DATA_CHECK_TARGETS)
    rows = np.union1d(src_sel, tgt_sel)
    c = _conditions(conditions, x.shape[0] if sample_major else x.shape[1])
    if isinstance(x, InputValues):           # the values of the rows, by variable (the same bits in both layouts)
        sub, sample_major = x.rows(rows), False
    else:
        sub = np.ascontiguousarray(x[:, rows] if sample_major else x[rows])  # the rows over every sample of the call
    seg = starts
    index = np.searchsorted(rows, src_sel)
    kw = dict(tau=tau, history=history, conditions=c if c.shape[0] else None, segments=seg,
              segment_standardize=standardize, split='blocks', max_gpu_memory=max_gpu_memory,
              sample_major=sample_major, history_step=history_step, source_lags=lags,
              outputs=('te', 'partial_correlation'))
    dev = choice['devices'][:1]
    low = run_devices(module, sub, index, dev, gemm_path=choice['path'],
                      level_share=level_share_code(choice['path'], precision, plan.n_samples),
                      level_coupling=level_coupling_code(choice['path'], precision, plan.n_samples), **kw)
    ref = run_devices(module, sub, index, dev, gemm_path=gaussian_te_paths.CRT_PATH['float64'], **kw)
    # the pairs below the residual or the coupling share of the level (TE NaN) take the float64 level in the call:
    # not compared
    kept = ~np.isnan(low['te_bits'])
    err = float(np.nanmax(np.abs(low['partial_correlation'] - ref['partial_correlation'])[kept], initial=0.0))
    out = dict(max_partial_correlation_error=err, limit=limit, sources=int(len(src_sel)), variables=int(len(rows)),
               samples=int(low['n_samples']), pairs_marked=int(low['level_marks']),
               seconds=time.perf_counter() - t0)
    if not err <= limit:
        raise ValueError(
            f"gemm_precision={precision!r} with gemm_path {gaussian_te_paths.PATH_LABEL[choice['path']]!r} gives a "
            f"partial-correlation error of {err:.3g} on this data (a check of {len(src_sel)} sources x {len(rows)} "
            f"variables over the {out['samples']} samples of the call, against float64; the limit of the level is "
            f"{limit:g}). "
            f"Use gemm_precision='float64', or gemm_path='int8' at this level, which keeps the error lower on sparse "
            f"rows of large values.")
    return out


# ---------------------------------------------------------------- sparse products
# For sparse data (snapshot scRNA-seq: most values zero) the cross products of a sparse source are summed over its
# nonzero samples only, from CSR copies of the data on the device (see sparse_cross of the native module). Zeros still
# count as samples: they enter the moments through the sums and the sample count, so the estimator is the same as on
# the dense path, within float64 rounding. Each output element is one chain of fused multiply-adds over the samples in
# increasing order, so the bits do not depend on the GPU, the GPU count, the source grouping or the memory bound.
# Every shape of the dense path is covered: own lags (history, history_step), source lags, conditions and segments.
# With one segment, or several without standardization, the products use the data as they are (the partial
# correlation does not change under the affine map of a standardization over one segment). Whether a variable has
# variation is decided against its own mean square, and a residual against the variance of its variable (see
# variance_or_zero and residual_or_zero of the native module), so the units of the data do not matter.
# With several standardized
# segments each value x becomes u = x / sd of its segment (zeros stay zeros) and z = u - m_s; the sums of z follow
# from the sums of u over the nonzeros and corrections over the segments where a variable has nonzeros (see the
# native sparse_var and sparse_correct).
# A source takes the sparse path when the multiply-adds of its products, W = sum over its lags L and its nonzero
# samples p (with p + L valid) of the nonzeros of the samples p + L + alpha for each target shift alpha (tau, 0, -d,
# ..), plus those of the segment corrections, are at most SPARSE_RHO[level] x (history + 1) x n_lags x n_vars x
# n_samples (the work of the dense products). The sparse products and the GEMM paths differ in their last bits, so
# the rule reads only the data and the requested precision level: every GPU count, memory bound and GPU model takes
# the same paths and gives the same bits. The dense GEMM of a lower level is faster, so its share is smaller (shares:
# the least geometric mean of the time against the dense path over CeNGEN and zebrafish on 1 and 3 GPUs). The sparse
# products are float64-accurate, so they meet every
# level; an explicit GEMM path keeps every source on that path.
SPARSE_RHO = {'float64': 0.001, 'float32': 0.001, 'float16': 0.0005}
SPARSE_MAX_CSR_BYTES = 4 << 30    # a rule of the data: CSR copies (bytes estimated from the sampled density) above
                                  # which sparse='auto' keeps the call dense (sparse=True streams them in pieces)
SPARSE_MAX_DENSITY = 0.1          # sampled density above which the sparse path is not considered
SPARSE_SAMPLE_COLUMNS = 1024      # columns sampled for that density
SPARSE_GROUP = 256                # sources finished together
SPARSE_HOST_THREADS = 32          # host threads of the CSR build (at most the CPUs of the process)
SPARSE_SUB = None                 # source rows of one product launch (None: those whose outputs fit the L2 cache)
SPARSE_ORDER_BY_WORK = True       # sparse sources in decreasing order of their work (False: in the given order)
# Target slices of a sparse product launch: the rows of a launch are few where the L2 cache is small (16 rows of 22,469
# targets on a 5.5 MB L2), so each row is split over this many blocks (each block the targets of one slice; every
# output keeps its chain, so no value changes). None: enough blocks for SPARSE_BLOCKS_PER_SM on every multiprocessor,
# at most SPARSE_MAX_SLICES and at least SPARSE_SLICE_TARGETS targets a slice.
SPARSE_TARGET_SLICES = None
SPARSE_BLOCKS_PER_SM = 2
SPARSE_MAX_SLICES = 16
SPARSE_SLICE_TARGETS = 512
SPARSE_SLICE_THREADS = 128       # threads of a block of a sliced launch (256 for one slice)
# Outputs of a sparse product block in shared memory (sparse_cross_shared; same values): the target slices are as
# narrow as SPARSE_SHARED_BLOCKS blocks of SPARSE_SHARED_THREADS threads on a multiprocessor need, and a launch takes
# every row of its group (the L2 rule above is for outputs in the L2 cache). None: that kernel where a slice holds at
# least SPARSE_SHARED_MIN_WIDTH targets (or every target), else the one above; False: the one above.
SPARSE_SHARED = None
SPARSE_SHARED_BLOCKS = 4
SPARSE_SHARED_THREADS = 128
SPARSE_SHARED_MIN_WIDTH = 64
SPARSE_SHARED_SLICES = None      # None: the slices of that rule; a count: these slices for that kernel (tests)
# Sources finished together with that kernel: a launch takes the rows of a group and lasts as long as its longest row
# (one chain over the nonzeros of its source), so the groups are larger; at most a quarter of the sources of a device.
SPARSE_SHARED_GROUP = 4096


# the dense rows of a call with sparse rows are made on the device from the CSR that the sparse route keeps there
# (False: staged from the host input, as for data without sparse rows); the same values either way (tests)
DENSE_ROWS_FROM_DEVICE = True


def segment_level_shifts(data: np.ndarray, conditions: np.ndarray, starts: np.ndarray, sample_major: bool) -> int:
    """segment_standardize=False with several segments, below the float64 level: the rows (variables, then
    conditions) whose mean within a segment lies more than LOW_LEVEL_OFFSET_SD times their sd within that segment from
    their mean over the whole series, in a segment where they vary. The float32 and float16 levels round the values
    with an error relative to their magnitude, so such a row loses its variation within the segment as an uncentered
    offset of that size would (the rule of centered_data over the whole series), and no shift removes the level of
    every segment at once (the TE with segment_standardize=False reads the levels). compute() takes the float64 level
    for a call with such a row. The rule reads the values as read_values scales them, so a positive power of two on a
    variable changes no decision at any scale that float64 carries."""
    module = _module(False)
    units = torch.from_numpy(np.ascontiguousarray(starts, dtype=np.int64))
    count = 0
    for x, major in ((data, sample_major), (conditions, False)):
        if x.shape[0] == 0 or x.shape[1] == 0:
            continue
        if isinstance(x, SparseRows):
            x = InputValues(x, False, starts)
        n_time = x.shape[0] if major else x.shape[1]
        if x.dtype == np.float64:
            # the values as read_values scales them (the whole series is the unit without standardization), so that
            # the squares stay in range and a power of two on a variable changes no decision (InputValues: the
            # scaled values read in blocks of rows, no copy of the whole input)
            ends = _by_rows(x, major, lambda rows, m: module.series_mean_variance(rows, m)).numpy()
            top = np.maximum(np.abs(ends[:, 2]), np.abs(ends[:, 3]))
            outside = np.isfinite(top) & (top > 0) & ((top < 2.0 ** -SCALE_EXPONENT) | (top >= 2.0 ** SCALE_EXPONENT))
            if outside.any():
                exponent = np.where(outside, 1 - np.frexp(top)[1], 0).astype(np.int64)[:, None]
                x = (x if isinstance(x, InputValues) else InputValues(x, major, starts)).with_exponent(exponent)
        stats = _by_rows(x, major, lambda rows, m: module.segment_sums(rows, units, m, True)).numpy()
        mean = _by_rows(x, major, lambda rows, m: module.series_mean_variance(rows, m)).numpy()[:, 0]
        lengths = np.diff(np.append(starts, n_time)).astype(np.float64)
        level = stats[..., 0] / lengths - mean[:, None]
        sd = np.sqrt(stats[..., 1] / lengths)
        moves = (stats[..., 3] > stats[..., 2]) & (np.abs(level) > LOW_LEVEL_OFFSET_SD * sd)
        count += int(moves.any(axis=1).sum())
    return count


def sparse_density(x: np.ndarray, sample_major: bool) -> float:
    """Fraction of nonzero values on a fixed set of evenly spaced columns (samples) of the data."""
    n_time = x.shape[0] if sample_major else x.shape[1]
    cols = np.unique(np.linspace(0, n_time - 1, min(n_time, SPARSE_SAMPLE_COLUMNS)).astype(np.int64))
    if isinstance(x, SparseRows):
        x = InputValues(x)
    if isinstance(x, InputValues):
        # the same count from blocks of rows: the entries in those columns (compressed rows as they are), else the
        # columns of the rows of a block
        count = 0
        if x.sparse and x.plain:
            mark = np.zeros(x.n_time, dtype=bool)
            mark[cols] = True
            ptr, idx, val = x.base.indptr, x.base.indices, x.base.values
            for a, b in x.row_blocks():
                p0, p1 = int(ptr[a]), int(ptr[b])
                count += int(np.count_nonzero(mark[idx[p0:p1]] & (val[p0:p1] != 0)))
        else:
            for a, b in x.row_blocks():
                count += int(np.count_nonzero(x.rows(slice(a, b))[:, cols]))
        return float(count) / max(1, x.n_vars * len(cols))
    sample = x[cols, :] if sample_major else x[:, cols]
    return float(np.count_nonzero(sample)) / max(1, sample.size)


def sparse_mode(sparse) -> str:
    """The sparse argument of compute as 'auto', 'on' or 'off' (True / False, or their names)."""
    if isinstance(sparse, (bool, np.bool_)):
        mode = 'on' if sparse else 'off'
    elif isinstance(sparse, str) and sparse.strip().lower() in ('auto', 'on', 'off', 'true', 'false'):
        mode = {'true': 'on', 'false': 'off'}.get(sparse.strip().lower(), sparse.strip().lower())
    else:
        raise ValueError(f"sparse must be 'auto', True or False; got {sparse!r}")
    return mode


def sparse_scope(history: int, n_conditions: int, lags: tuple, n_segments: int, standardize: bool,
                 gemm_path_requested: str, gemm_precision: str, mode: str = 'auto') -> str | None:
    """None when a call may use the sparse path, else the reason it does not. mode (sparse_mode): 'auto' applies the
    rule of the data sparsity and the level, 'on' takes every source, 'off' none; whatever the GEMM path."""
    if mode == 'off':
        return 'sparse=False'
    if mode == 'auto' and SPARSE_RHO.get(gemm_precision, 0.0) <= 0.0:
        return f'no sparse path at the {gemm_precision} level'
    return None


@dataclass
class SparseShape:
    """The sample shape of a call on the sparse path."""
    tau: int
    shifts: tuple                  # target shifts: tau, then the own lags 0, -d, .., -(history - 1) d
    lags: tuple                    # source lags
    lead: int
    starts: np.ndarray             # segment starts
    n_time: int
    standardize: bool
    raw_conditions: np.ndarray     # (n_conditions, n_time) float64, as given
    _conditions: np.ndarray | None = field(default=None, repr=False)

    @property
    def conditions(self) -> np.ndarray:
        """Standardize conditions lazily so dense-only calls avoid duplicating host work."""
        if self._conditions is None:
            c = self.raw_conditions
            self._conditions = _standardize_rows(c, self.starts, self.n_time) if self.standardize else c
        return self._conditions

    @property
    def kv(self) -> int:
        return len(self.shifts)

    @property
    def corrected(self) -> bool:
        """Several standardized segments: scaled values and segment corrections."""
        return self.standardize and len(self.starts) > 1

    def valid(self) -> np.ndarray:
        """1 for each sample t whose window [t - lead, t + tau] lies in its segment, as uint8."""
        valid = np.zeros(self.n_time, dtype=np.uint8)
        ends = np.append(self.starts[1:], self.n_time)
        for a, b in zip(self.starts, ends):
            valid[a + self.lead:max(a + self.lead, b - self.tau)] = 1
        return valid

    def bounds(self) -> np.ndarray:
        return np.append(self.starts, self.n_time).astype(np.int64)

    def seg_valid(self) -> np.ndarray:
        b = self.bounds()
        return np.maximum(0, b[1:] - b[:-1] - self.lead - self.tau).astype(np.float64)

    def condition_values(self) -> np.ndarray:
        """cb (2 m x n_time): c_b(t + tau) for b < m, c_(b - m)(t) for b >= m (the order of the native gather)."""
        m = self.conditions.shape[0]
        cb = np.zeros((2 * m, self.n_time))
        if m:
            cb[:m, :self.n_time - self.tau] = self.conditions[:, self.tau:]
            cb[m:] = self.conditions
        return cb

    def quantities(self) -> np.ndarray:
        """Descriptors (kind, s1, s2, b) of the sums of each variable (see sparse_var): target sums, products of
        the pairs a <= b, products with each condition value; then for each source lag its sum, square and products
        with the condition values; then the products of the pairs of source lags a <= b (several lags only)."""
        mc = 2 * self.conditions.shape[0]
        q = [(0, a, 0, 0) for a in self.shifts]
        q += [(1, self.shifts[a], self.shifts[b], 0) for a in range(self.kv) for b in range(a, self.kv)]
        q += [(2, a, 0, b) for a in self.shifts for b in range(mc)]
        for L in self.lags:
            q += [(0, -L, 0, 0), (1, -L, -L, 0)] + [(2, -L, 0, b) for b in range(mc)]
        if len(self.lags) > 1:
            q += [(1, -self.lags[a], -self.lags[b], 0) for a in range(len(self.lags))
                  for b in range(a, len(self.lags))]
        return np.asarray(q, dtype=np.int32).reshape(-1, 4)


def sparse_shape(tau, history, history_step, lags, starts, n_time, standardize, conditions) -> SparseShape:
    c = _conditions(conditions, n_time)
    shifts = (int(tau),) + tuple(-j * int(history_step) for j in range(int(history)))
    return SparseShape(tau=int(tau), shifts=shifts, lags=tuple(int(v) for v in lags),
                       lead=plan_lead(history, history_step, lags), starts=np.asarray(starts, dtype=np.int64),
                       n_time=int(n_time), standardize=bool(standardize), raw_conditions=c)


def sparse_shared_slices(module, devices, n: int, kv: int) -> int:
    """Target slices of the sparse products with the outputs of a block in shared memory (SPARSE_SHARED), from the
    shared memory of the multiprocessors of the devices (their least) and the shape; 0 for the kernel with the outputs
    in global memory. The values do not depend on it."""
    if SPARSE_SHARED is False or not hasattr(module, 'sparse_cross_shared') or n < 1:
        return 0
    if SPARSE_SHARED_SLICES:
        return int(SPARSE_SHARED_SLICES)
    cap = None
    for d in devices:
        props = torch.cuda.get_device_properties(d)
        per_sm = int(getattr(props, 'shared_memory_per_multiprocessor', 0) or 0)
        optin = int(getattr(props, 'shared_memory_per_block_optin', 0) or 0)
        c = min(optin, per_sm // SPARSE_SHARED_BLOCKS - 1024)
        cap = c if cap is None else min(cap, c)
    width = (cap - module.sparse_cross_shared_bytes(kv, 0, 1, SPARSE_SHARED_THREADS)) // (8 * kv)
    if width < min(n, SPARSE_SHARED_MIN_WIDTH):
        return 0
    return int(min(65535, -(-n // min(width, n))))


def _host_threads() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                      # not on Linux
        n = os.cpu_count() or 1
    return max(1, min(SPARSE_HOST_THREADS, n))


def _sparse_host(module, x: np.ndarray, sample_major: bool, shape: SparseShape, by_variable: bool = False) -> dict:
    """The CSR of the data, built once on the host (page-locked) for every device: by row of x (by variable, or by
    sample when sample_major), the nonzeros of each column of x and the work of the rule of each variable.
    by_variable: also the host CSR by variable (var_ptr, var_idx, var_val; the transpose for samples-first input),
    which the streamed path copies piece by piece. InputValues (or a SparseRows) give the same arrays by variable
    (_sparse_host_values), with no copy of the whole input."""
    if isinstance(x, SparseRows):
        x = InputValues(x)
    if isinstance(x, InputValues):
        return _sparse_host_values(x, shape, by_variable)
    seg = torch.from_numpy(shape.starts) if shape.corrected else torch.zeros(0, dtype=torch.int64)
    transpose = bool(by_variable and sample_major)
    ptr, idx, val, other, work, act_work, t_idx, t_val, special = module.csr_host(
        _host_tensor(x), torch.from_numpy(shape.valid()), torch.tensor(shape.shifts, dtype=torch.int64),
        torch.tensor(shape.lags, dtype=torch.int64), bool(sample_major), _host_threads(), seg, transpose)
    nnz = int(ptr[-1])
    other_ptr = torch.zeros(other.numel() + 1, dtype=torch.int64)
    torch.cumsum(other, 0, out=other_ptr[1:])
    other_ptr = other_ptr.pin_memory()
    n_time, n = (x.shape[0], x.shape[1]) if sample_major else (x.shape[1], x.shape[0])
    work = work.numpy()
    if act_work.numel():                        # the segment corrections: 2 kv multiply-adds per entry and lag
        work = work + 2 * shape.kv * len(shape.lags) * act_work.numpy()
    h = dict(ptr=ptr, idx=idx[:nnz], val=val[:nnz], other_ptr=other_ptr, work=work, nnz=nnz,
             sample_major=bool(sample_major), n=n, n_time=n_time, special=int(special))
    if by_variable:
        h.update(var_ptr=other_ptr, var_idx=t_idx[:nnz], var_val=t_val[:nnz]) if sample_major else \
            h.update(var_ptr=ptr, var_idx=h['idx'], var_val=h['val'])
    return h


def _sparse_host_values(x: InputValues, shape: SparseShape, by_variable: bool = False) -> dict:
    """_sparse_host of InputValues: the host CSR by variable with the arrays of csr_host of the native module (the
    nonzeros of each row as float64 values with their samples, the nonzeros of each sample, the work of the rule of
    each variable, the segment work and the count of NaN, infinite and -0.0 values), from blocks of rows that the
    available host memory holds: the entries of compressed rows that do not compare equal to 0, or the nonzeros of the
    dense rows of a block. The work and the segment work are integer sums from the counts of every sample and
    segment, so they are those of csr_host."""
    n, n_time = x.n_vars, x.n_time
    valid = shape.valid().astype(bool)
    seg = np.asarray(shape.starts, dtype=np.int64) if shape.corrected else np.zeros(0, dtype=np.int64)
    n_seg = len(seg)
    direct = x.sparse and x.plain

    def entries(a, b):
        """(nonzeros of each row, samples (int32), values (float64), special values) of the rows a .. b."""
        if direct:
            ptr = x.base.indptr
            p0, p1 = int(ptr[a]), int(ptr[b])
            v = x.base.values[p0:p1]
            keep = v != 0
            total = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
            lengths = total[ptr[a + 1:b + 1] - p0] - total[ptr[a:b] - p0]
            special = int(np.count_nonzero(~np.isfinite(v) | ((v == 0) & np.signbit(v))))
            return lengths, x.base.indices[p0:p1][keep].astype(np.int32), v[keep].astype(np.float64), special
        rows = x.rows(slice(a, b))
        keep = rows != 0
        special = int(np.count_nonzero(~np.isfinite(rows) | ((rows == 0) & np.signbit(rows))))
        r, c = np.nonzero(keep)
        return keep.sum(1).astype(np.int64), c.astype(np.int32), rows[r, c].astype(np.float64), special

    def segments_of(lengths, samples):
        """(row of each (row, segment) with nonzeros, its segment) of a block (the samples increase in a row)."""
        g = np.searchsorted(seg, samples, side='right') - 1
        row = np.repeat(np.arange(len(lengths)), lengths)
        first = np.ones(len(g), dtype=bool)
        first[1:] = (row[1:] != row[:-1]) | (g[1:] != g[:-1])
        return row[first], g[first]

    per_row = n_time * (x.dtype.itemsize + 1 + 32) if not direct else 64 * max(1, int(x.base.nnz) // max(1, n))
    blocks = x.row_blocks(per_row)
    counts = np.zeros(n, dtype=np.int64)
    other = np.zeros(n_time, dtype=np.int64)
    seg_count = np.zeros(max(1, n_seg), dtype=np.int64)
    special = 0
    for a, b in blocks:                                   # pass 1: the nonzeros of each row, sample and segment
        lengths, samples, _, sp = entries(a, b)
        counts[a:b] = lengths
        other += np.bincount(samples, minlength=n_time).astype(np.int64)
        special += sp
        if n_seg > 1:
            seg_count += np.bincount(segments_of(lengths, samples)[1], minlength=n_seg).astype(np.int64)
    ptr = torch.empty(n + 1, dtype=torch.int64, pin_memory=True)
    ptr[0] = 0
    torch.cumsum(torch.from_numpy(counts), 0, out=ptr[1:])
    nnz = int(ptr[-1])
    if not nnz < (1 << 31) - 1:
        raise RuntimeError("too many nonzero values for the sparse path")
    idx = torch.empty(max(nnz, 1), dtype=torch.int32, pin_memory=True)
    val = torch.empty(max(nnz, 1), dtype=torch.float64, pin_memory=True)
    # the work of a nonzero at sample p: over the lags L with p + L valid, the nonzeros of the samples p + L + alpha
    weight = np.zeros(n_time, dtype=np.int64)
    for lag in shape.lags:
        t = np.arange(int(lag), n_time, dtype=np.int64)
        t = t[valid[t]]
        for alpha in shape.shifts:
            weight[t - int(lag)] += other[t + int(alpha)]
    work = np.zeros(n, dtype=np.int64)
    act_work = np.zeros(n if n_seg > 1 else 0, dtype=np.int64)
    p = ptr.numpy()
    for a, b in blocks:                                   # pass 2: the entries, the work of each row
        lengths, samples, values, _ = entries(a, b)
        idx.numpy()[p[a]:p[b]] = samples
        val.numpy()[p[a]:p[b]] = values
        total = np.concatenate([[0], np.cumsum(weight[samples], dtype=np.int64)])
        bounds = np.concatenate([[0], np.cumsum(lengths)])
        work[a:b] = total[bounds[1:]] - total[bounds[:-1]]
        if n_seg > 1:
            row, g = segments_of(lengths, samples)
            part = np.concatenate([[0], np.cumsum(seg_count[g], dtype=np.int64)])
            ends = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=b - a))])
            act_work[a:b] = part[ends[1:]] - part[ends[:-1]]
    other_ptr = torch.zeros(n_time + 1, dtype=torch.int64)
    torch.cumsum(torch.from_numpy(other), 0, out=other_ptr[1:])
    other_ptr = other_ptr.pin_memory()
    if n_seg > 1:                               # the segment corrections: 2 kv multiply-adds per entry and lag
        work = work + 2 * shape.kv * len(shape.lags) * act_work
    h = dict(ptr=ptr, idx=idx[:nnz], val=val[:nnz], other_ptr=other_ptr, work=work, nnz=nnz, sample_major=False,
             n=n, n_time=n_time, special=int(special))
    if by_variable:
        h.update(var_ptr=ptr, var_idx=h['idx'], var_val=h['val'])
    return h


def _sparse_device(h: dict, d: int, bounds=None) -> dict:
    """The two CSR copies of the (variables x time) data on device d from the host CSR: by variable (gptr, gidx,
    gval; columns increasing) and by column (tptr, tidx, tval; variables increasing). The host CSR goes to the device
    as it is, the other is made there by a stable sort of its indices (the order of the host build within each row).
    bounds (several standardized segments): the segment bounds; the values become x / sd of their segment."""
    dd = f'cuda:{d}'
    with torch.cuda.device(d):
        ptr = h['ptr'].to(dd, non_blocking=True)
        idx = h['idx'].to(dd, non_blocking=True)
        val = h['val'].to(dd, non_blocking=True)
        other_ptr = h['other_ptr'].to(dd, non_blocking=True)
        rows_total = ptr.numel() - 1
        rows = torch.repeat_interleave(torch.arange(rows_total, dtype=torch.int32, device=dd), torch.diff(ptr),
                                       output_size=h['nnz'])
        order = torch.sort(idx, stable=True).indices
        o_idx = rows[order]
        del rows
        if bounds is None:
            o_val = val[order]
        elif h['sample_major']:                 # scale the by-variable copy, then give its values back to the host CSR
            o_val = val[order]
            _module(True).sparse_scale(other_ptr, o_idx, o_val, bounds)
            val[order] = o_val
        else:
            _module(True).sparse_scale(ptr, idx, val, bounds)
            o_val = val[order]
        del order
        torch.cuda.current_stream(d).synchronize()
    if h['sample_major']:       # the host CSR is by sample: (ptr, idx, val) is by column of the variables x time data
        return dict(gptr=other_ptr, gidx=o_idx, gval=o_val, tptr=ptr, tidx=idx, tval=val, n=h['n'],
                    n_time=h['n_time'])
    return dict(gptr=ptr, gidx=idx, gval=val, tptr=other_ptr, tidx=o_idx, tval=o_val, n=h['n'], n_time=h['n_time'])


def _sparse_setup(module, h: dict, d: int, shape: SparseShape) -> dict:
    """Everything a device needs for the sparse rows: the CSR copies, the sums of every variable, the condition
    statistics and (several standardized segments) the active (variable, segment) entries of the corrections."""
    dd = f'cuda:{d}'
    n, n_time = h['n'], h['n_time']
    with torch.cuda.device(d):
        bounds = torch.from_numpy(shape.bounds()).to(dd)
        c = _sparse_device(h, d, bounds if shape.corrected else None)
        valid = torch.from_numpy(shape.valid()).to(dd)
        cb = torch.from_numpy(shape.condition_values()).to(dd)
        seg_valid = torch.from_numpy(shape.seg_valid()).to(dd)
        csum, cprod, cseg = module.sparse_conditions(cb, valid, bounds)
        quant = shape.quantities()
        sums = module.sparse_var(c['gptr'], c['gidx'], c['gval'], valid, torch.from_numpy(quant).to(dd), cb, bounds,
                                 seg_valid, cseg, shape.corrected)
        kv, l, mc = shape.kv, len(shape.lags), cb.shape[0]
        nqt, nqs = kv + kv * (kv + 1) // 2 + kv * mc, l * (2 + mc)
        keep = None
        if shape.standardize and not shape.corrected:
            # one standardized segment: a variable constant over it is zero after standardization on the dense path
            # (no nonzeros, every value the same, or a variance at or below the floor: column 8 of the moments)
            mom = module.sparse_moments(c['gptr'], c['gidx'], c['gval'], valid, int(shape.tau))
            const = (mom[:n, 7] == 0) | ((mom[:n, 7] == n_time) & (mom[:n, 5] == mom[:n, 6])) | (mom[:n, 8] == 0)
            keep = torch.ones(n, dtype=torch.float64, device=dd)
            keep[const] = 0.0
            sums = sums * keep[:, None]
            del mom
        tq = sums[:, :nqt].contiguous()
        sq = sums[:, nqt:nqt + nqs].contiguous()
        lg = sums[:, nqt + nqs:].contiguous()
        del sums
        act = None
        if shape.corrected:
            shifts_all = torch.tensor(list(shape.shifts) + [-L for L in shape.lags], dtype=torch.int32, device=dd)
            aptr, aseg, aval = module.sparse_activity(c['gptr'], c['gidx'], c['gval'], valid, bounds, shifts_all)
            W = 1 + shifts_all.numel()
            order = torch.sort(aseg, stable=True).indices
            var_of = torch.repeat_interleave(torch.arange(n, dtype=torch.int32, device=dd), torch.diff(aptr),
                                             output_size=aseg.numel())
            svar = var_of[order].contiguous()
            sval = aval.view(-1, W)[order].contiguous().view(-1)
            sptr = torch.zeros(len(shape.starts) + 1, dtype=torch.int64, device=dd)
            sptr[1:] = torch.cumsum(torch.bincount(aseg.to(torch.int64), minlength=len(shape.starts)), 0)
            act = dict(aptr=aptr, aseg=aseg, aval=aval, sptr=sptr, svar=svar, sval=sval, W=W, seg_valid=seg_valid)
            del order, var_of
        shifts = torch.tensor(shape.shifts, dtype=torch.int32, device=dd)
        torch.cuda.current_stream(d).synchronize()
    return dict(csr=c, valid=valid, tq=tq, sq=sq, lg=lg, csum=csum, cprod=cprod, keep=keep, act=act, shifts=shifts)


# The CSR copies stay whole on every device when they fit its memory bound with the work of one source of the sparse
# products (its outputs and moments over every target, and the slice bounds of the columns); else the streamed path
# takes the bound: pieces of variables of the first pass as large as the bound holds, then target blocks as large as
# the bound holds with the work of one source, and groups of sources from the rest. A number (tests) sets the share
# of the bound of the older rule instead: CSR copies up to SPARSE_RESIDENT_SHARE of it stay whole, and a piece or a
# target block takes SPARSE_STREAM_SHARE of it.
SPARSE_STREAM_SHARE = None
SPARSE_RESIDENT_SHARE = None


def _sparse_entry_sizes(entries: int) -> tuple:
    """The device tensors of the entries of a piece or of a block of target rows of the streamed sparse path at the
    peak of their build: their indices and values, their rows, and the stable sort of the indices
    (stable_sort_sizes). After the sort they hold less: the order and their index and value in the other order."""
    e = int(entries)
    return (4 * e, 8 * e, 4 * e) + stable_sort_sizes(e, 4)


def _ranges_by_nnz(ptr: np.ndarray, limit: int, unit: int = 1) -> list[tuple[int, int]]:
    """Contiguous row ranges (multiples of unit rows, but at least one unit) whose entries stay within limit."""
    n = len(ptr) - 1
    out, a = [], 0
    while a < n:
        b = min(n, a + unit)
        while b < n and ptr[min(n, b + unit)] - ptr[a] <= limit:
            b = min(n, b + unit)
        out.append((a, b))
        a = b
    return out


def _rows_to_device(h_ptr: torch.Tensor, h_idx: torch.Tensor, h_val: torch.Tensor, rows: np.ndarray, dd: str):
    """CSR of the given host rows (in that order) on device dd: local ptr, idx, val."""
    p = h_ptr.numpy()
    lens = p[rows + 1] - p[rows]
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lens, out=ptr[1:])
    if len(rows) and np.all(np.diff(rows) == 1):          # one contiguous piece: copied straight from the pinned CSR
        a, b = int(p[rows[0]]), int(p[rows[-1] + 1])
        idx, val = h_idx[a:b], h_val[a:b]
    else:
        take = torch.from_numpy(np.concatenate([np.arange(p[r], p[r + 1]) for r in rows]) if len(rows) else
                                np.zeros(0, dtype=np.int64))
        idx, val = h_idx[take], h_val[take]
    return (torch.from_numpy(ptr).to(dd), idx.to(dd, non_blocking=True), val.to(dd, non_blocking=True))


def _run_sparse_streamed(module, source_index, devices, *, shape: SparseShape, n_samples: int, tile: int, out_rows,
                         csr: dict, bound: int, profile: bool, writer) -> dict:
    """The sparse rows when the CSR copies do not fit the memory bound: the host CSR by variable goes to the devices
    piece by piece. A first pass over pieces of variables gives the sums of every variable (and, for several
    standardized segments, the scaled values and the active (variable, segment) entries, kept on the host); then
    each item, a block of targets and a group of sources, copies the rows of its targets (made by-column on the
    device) and of its sources. Every output is the same chain of multiply-adds as on the unbounded path, so the
    bits do not depend on the pieces, the blocks or the groups."""
    t0 = time.perf_counter()
    n, n_time = csr['n'], csr['n_time']
    kv, l, mc = shape.kv, len(shape.lags), 2 * shape.conditions.shape[0]
    n_cond = shape.conditions.shape[0]
    h_ptr, h_idx, h_val = csr['var_ptr'], csr['var_idx'], csr['var_val']
    p = h_ptr.numpy()
    pair_bytes = pair_out_bytes(out_flags_of(writer.out))
    from tenex._memory_plan import fits
    from tenex._memory_plan import fitting_items
    from tenex._memory_plan import tensor_items
    # the device tensors of the entries of a piece or of a block of target rows (_sparse_entry_sizes)
    if SPARSE_STREAM_SHARE is not None:
        share = int(SPARSE_STREAM_SHARE * bound)
        kept, room = (), None
        piece_nnz = max(1, share // sum(_sparse_entry_sizes(1)))
    else:
        # the sums of every variable (kept on each device: the sums of the moments, the keep factors) and the row
        # bounds of a block stay for the whole call; every other tensor counts with them in the segments of the
        # PyTorch allocator
        share = None
        kept = (n * 8 * (3 * (1 + kv + l) + kv * (kv + 1) // 2 + 2 * kv * mc), n * 8 * 8, (n_time + 1) * 8,
                (n_time + 1) * 8)
        room = int(bound)
        piece_nnz = fitting_items(max(1, csr['nnz']), _sparse_entry_sizes, room, held=kept, device=list(devices))
    d0 = devices[0]
    dd0 = f'cuda:{d0}'
    quant = shape.quantities()
    W = 1 + kv + l
    # pass 1 (first device): sums of every variable; scaled values and activity entries when corrected
    with torch.cuda.device(d0):
        bounds = torch.from_numpy(shape.bounds()).to(dd0)
        valid0 = torch.from_numpy(shape.valid()).to(dd0)
        cb = torch.from_numpy(shape.condition_values()).to(dd0)
        seg_valid0 = torch.from_numpy(shape.seg_valid()).to(dd0)
        csum, cprod, cseg = module.sparse_conditions(cb, valid0, bounds)
        quant_d = torch.from_numpy(quant).to(dd0)
        sums, keeps, act_parts = [], [], []
        scaled = torch.empty_like(h_val).pin_memory() if shape.corrected else h_val
        shifts_all = torch.tensor(list(shape.shifts) + [-L for L in shape.lags], dtype=torch.int32, device=dd0)
        for v0, v1 in _ranges_by_nnz(p, piece_nnz):
            gptr, gidx, gval = _rows_to_device(h_ptr, h_idx, h_val, np.arange(v0, v1), dd0)
            if shape.corrected:
                module.sparse_scale(gptr, gidx, gval, bounds)
                scaled[int(p[v0]):int(p[v1])].copy_(gval)
            sums.append(module.sparse_var(gptr, gidx, gval, valid0, quant_d, cb, bounds, seg_valid0, cseg,
                                          shape.corrected).cpu())
            if shape.standardize and not shape.corrected:
                mom = module.sparse_moments(gptr, gidx, gval, valid0, int(shape.tau))
                keeps.append(((mom[:v1 - v0, 7] == 0) | (mom[:v1 - v0, 8] == 0) |
                              ((mom[:v1 - v0, 7] == n_time) & (mom[:v1 - v0, 5] == mom[:v1 - v0, 6]))).cpu())
            if shape.corrected:
                aptr, aseg, aval = module.sparse_activity(gptr, gidx, gval, valid0, bounds, shifts_all)
                act_parts.append((aptr.cpu(), aseg.cpu(), aval.cpu()))
            del gptr, gidx, gval
        csum, cprod = csum.cpu(), cprod.cpu()
        del cb, cseg, valid0, seg_valid0, bounds
    sums = torch.cat(sums)
    keep = None
    if keeps:
        keep = torch.ones(n, dtype=torch.float64)
        keep[torch.cat(keeps)] = 0.0
        sums = sums * keep[:, None]
    nqt, nqs = kv + kv * (kv + 1) // 2 + kv * mc, l * (2 + mc)
    act = None
    if shape.corrected:                                   # activity entries by variable, on the host
        counts = torch.cat([torch.diff(a[0]) for a in act_parts])
        a_ptr = torch.zeros(n + 1, dtype=torch.int64)
        torch.cumsum(counts, 0, out=a_ptr[1:])
        act = dict(ptr=a_ptr, ptr_np=a_ptr.numpy(), seg=torch.cat([a[1] for a in act_parts]),
                   val=torch.cat([a[2].view(-1, W) for a in act_parts]), seg_valid=shape.seg_valid())
        del act_parts
    t_prep = time.perf_counter()
    # items: blocks of targets (their rows fit a share of the bound) x groups of sources
    src = np.ascontiguousarray(source_index, dtype=np.int64)
    block_nnz = piece_nnz
    while True:
        blocks = _ranges_by_nnz(p, block_nnz, TILE)
        max_nb = max(b - a for a, b in blocks)
        per_source = max_nb * (8 * (2 * kv * l + 3) + pair_bytes)
        if share is not None:
            group = max(1, min(SPARSE_GROUP, share // max(1, per_source)))
            break
        # the target rows of a block and its group of sources within the bound: for each source its cross
        # products, their moments, the finish work space and the outputs
        entries = max(int(p[b] - p[a]) for a, b in blocks)
        block = kept + _sparse_entry_sizes(entries)
        source = (max_nb * 8 * kv * l, max_nb * 8 * kv * l, max_nb * 24, max_nb * pair_bytes)
        if fits(room, *block, *source, device=list(devices)) or block_nnz <= 1 or max_nb <= TILE:
            group = min(SPARSE_GROUP, tensor_items(len(src), source, room, held=block, device=list(devices)))
            break
        block_nnz = max(1, block_nnz // 2)
    items = WorkItems((g0, g1, i0, min(len(src), i0 + group)) for g0, g1 in blocks
                      for i0 in range(0, len(src), group))
    errors, lock = [], threading.Lock()
    lags_np = np.asarray(shape.lags, dtype=np.int32)
    val_host = scaled if shape.corrected else h_val
    n_items = items.qsize()

    def worker(d):
        dd = f'cuda:{d}'
        try:
            with torch.cuda.device(d):
                valid = torch.from_numpy(shape.valid()).to(dd)
                shifts = torch.tensor(shape.shifts, dtype=torch.int32, device=dd)
                tq_all, sq, lg = (sums[:, :nqt].contiguous().to(dd), sums[:, nqt:nqt + nqs].contiguous().to(dd),
                                  sums[:, nqt + nqs:].contiguous().to(dd))
                cs, cp = csum.to(dd), cprod.to(dd)
                keep_d = None if keep is None else keep.to(dd)
                seg_valid = None if act is None else torch.from_numpy(act['seg_valid']).to(dd)
        except Exception as e:      # noqa: BLE001
            errors.append(e)
            return
        cached = (None, None)
        while True:
            item = items.take()
            if item is None:
                return
            g0, g1, i0, i1 = item
            try:
                with torch.cuda.device(d):
                    nb = g1 - g0
                    if cached[0] != (g0, g1):
                        cached = (None, None)
                        # the rows of the targets, made by-column (targets numbered from g0) by a stable sort
                        bptr, bidx, bval = _rows_to_device(h_ptr, h_idx, val_host, np.arange(g0, g1), dd)
                        rows = torch.repeat_interleave(torch.arange(nb, dtype=torch.int32, device=dd),
                                                       torch.diff(bptr), output_size=bidx.numel())
                        order = torch.sort(bidx, stable=True).indices
                        tptr = torch.zeros(n_time + 1, dtype=torch.int64, device=dd)
                        tptr[1:] = torch.cumsum(torch.bincount(bidx.to(torch.int64), minlength=n_time), 0)
                        blk = dict(tptr=tptr, tidx=rows[order].contiguous(), tval=bval[order].contiguous())
                        del bptr, bidx, bval, rows, order
                        if act is not None:               # active entries of the targets, by segment
                            a0, a1 = int(act['ptr'][g0]), int(act['ptr'][g1])
                            aseg = act['seg'][a0:a1].to(dd)
                            avar = torch.repeat_interleave(torch.arange(nb, dtype=torch.int32),
                                                           torch.diff(act['ptr'][g0:g1 + 1])).to(dd)
                            o = torch.sort(aseg, stable=True).indices
                            sptr = torch.zeros(len(shape.starts) + 1, dtype=torch.int64, device=dd)
                            sptr[1:] = torch.cumsum(torch.bincount(aseg.to(torch.int64),
                                                                   minlength=len(shape.starts)), 0)
                            blk.update(sptr=sptr, svar=avar[o].contiguous(),
                                       sval=act['val'][a0:a1].to(dd)[o].contiguous().view(-1))
                            del aseg, avar, o
                        cached = ((g0, g1), blk)
                    blk = cached[1]
                    ns = i1 - i0
                    group_src = src[i0:i1]
                    gptr, gidx, gval = _rows_to_device(h_ptr, h_idx, val_host, group_src, dd)
                    s_d = torch.from_numpy(np.repeat(group_src, l)).to(dd)
                    s_loc = torch.from_numpy(np.repeat(np.arange(ns, dtype=np.int64), l)).to(dd)
                    lag_d = torch.from_numpy(np.tile(lags_np, ns)).to(dd)
                    j_d = torch.from_numpy(np.tile(np.arange(l, dtype=np.int32), ns)).to(dd)
                    cross = torch.zeros((ns * l, kv, nb), dtype=torch.float64, device=dd)
                    module.sparse_cross(gptr, gidx, gval, blk['tptr'], blk['tidx'], blk['tval'], valid, s_loc,
                                        lag_d, shifts, cross, 256)
                    if act is not None:
                        ap = act['ptr_np']
                        a_rows = torch.from_numpy(np.concatenate([np.arange(ap[v], ap[v + 1]) for v in group_src]))
                        a_ptr = torch.zeros(ns + 1, dtype=torch.int64)
                        a_ptr[1:] = torch.from_numpy(np.cumsum(ap[group_src + 1] - ap[group_src]))
                        module.sparse_correct(a_ptr.to(dd), act['seg'][a_rows].to(dd),
                                              act['val'][a_rows].contiguous().view(-1).to(dd), blk['sptr'],
                                              blk['svar'], blk['sval'], seg_valid, s_loc, j_d, kv, W, cross, 256)
                    del gptr, gidx, gval
                    if keep_d is not None:
                        cross *= keep_d[None, None, g0:g1]
                        cross *= keep_d[s_d][:, None, None]
                    te, pc, pv = module.sparse_finish(cross, tq_all[g0:g1].contiguous(), sq, lg, cs, cp, s_d, j_d,
                                                      kv - 1, n_cond, l, int(tile), int(n_samples), int(g0),
                                                      out_flags_of(writer.out))
                    del cross
                rws = out_rows[i0:i1]
                r = slice(int(rws[0]), int(rws[0]) + len(rws)) if (len(rws) == 1 or np.all(np.diff(rws) == 1)) \
                    else rws
                writer.write(r, g0, g1, (te, pc, pv))
                del te, pc, pv
                items.finish()
            except Exception as e:  # noqa: BLE001 (re-raised in the caller thread)
                errors.append(e)
                return

    n_used = max(1, min(len(devices), n_items))
    run_threads(_carrying_counts(worker), [(d,) for d in devices[:n_used]], errors, items.stop)
    items.check('the streamed sparse route of the Gaussian TE')
    return dict(n_sources=len(src), group=group, n_gpus=n_used, streamed=True, target_blocks=len(blocks),
                items=n_items, prepare_s=t_prep - t0, seconds=time.perf_counter() - t0)


def run_sparse(module, x: np.ndarray, source_index: np.ndarray, devices: list[int], *, shape: SparseShape,
               n_samples: int, tile: int, out, out_rows, sample_major: bool, max_gpu_memory=None,
               csr: dict | None = None, profile: bool = False, writer: ResultWriter | None = None,
               keep_rows: dict | None = None) -> dict:
    """The sparse rows of the given sources: products from the CSR of the data, moments in the layout of the native
    code and the native pair arithmetic (sparse_finish) on the device. csr: the host CSR of _sparse_host (built here
    when None); every device copies it and makes its own by-column copy. writer: the ResultWriter of out (a new one,
    closed before the return, when None). keep_rows: a dict that receives, for each device, the CSR of the data by
    variable (gptr, gidx, gval) when its values are the data's (not with several standardized segments, whose values
    are scaled on the device), for the dense rows of the call (run_devices device_rows)."""
    t0 = time.perf_counter()
    n_time, n = (x.shape[0], x.shape[1]) if sample_major else (x.shape[1], x.shape[0])
    dev0 = devices[0]
    bound = min(device_bound(d, max_gpu_memory, blas=False) for d in devices)
    if int(shape.valid().sum()) != n_samples:
        raise RuntimeError("sparse path: valid samples differ from the sample plan")
    if csr is None:
        csr = _sparse_host(module, x, sample_major, shape)
    out_rows = np.asarray(out_rows, dtype=np.int64)
    # the sources in decreasing order of their work (stable): a product launch lasts as long as its longest row, so
    # launches of rows of similar work wait less for a single long row (RTX 2080 Ti, CeNGEN: products 11.4 -> 4.7 s
    # with the L2 rule unchanged); each source keeps its output row, and its values are one chain over its own
    # nonzeros whatever its group, so no value changes
    source_index = np.ascontiguousarray(source_index, dtype=np.int64)
    if SPARSE_ORDER_BY_WORK:
        order = np.argsort(-np.asarray(csr['work'])[source_index], kind='stable')
        source_index, out_rows = source_index[order], out_rows[order]
    if csr.get('streamed'):
        own_writer = writer is None
        if own_writer:
            writer = ResultWriter(out)
        try:
            return _run_sparse_streamed(module, source_index, devices, shape=shape, n_samples=n_samples, tile=tile,
                                        out_rows=out_rows, csr=csr, bound=bound, profile=profile, writer=writer)
        finally:
            if own_writer:
                writer.close()
    t_build = time.perf_counter()
    kv, l, n_cond = shape.kv, len(shape.lags), shape.conditions.shape[0]
    lags_np = np.asarray(shape.lags, dtype=np.int32)
    per_dev = {}

    src = np.ascontiguousarray(source_index, dtype=np.int64)
    out_rows = np.asarray(out_rows, dtype=np.int64)
    # cross products, their moments, finish workspace and the outputs (the source x target covariances are read from
    # the moments, no buffer of their own)
    per_source = n * (8 * (2 * kv * l + 3) + pair_out_bytes(out_flags_of(out)))
    props = torch.cuda.get_device_properties(dev0)
    shared_slices = sparse_shared_slices(module, devices, n, kv)
    # the slice bounds of every column on each device (sparse_column_slices)
    slice_bytes = (n_time + 1) * ((shared_slices or SPARSE_MAX_SLICES) + 1) * 8
    group = SPARSE_GROUP if not shared_slices else \
        min(SPARSE_SHARED_GROUP, -(-len(source_index) // (4 * len(devices))))
    # the sources of a group besides the device CSR copies (by variable and by column: offsets, indices, values)
    # and the slice bounds, in the segments of the PyTorch allocator: for each source its cross products, their
    # moments, the finish work space and the outputs
    from tenex._memory_plan import tensor_items
    nnz = int(csr['nnz'])
    csr_sizes = ((n + 1) * 8, nnz * 4, nnz * 8, (n_time + 1) * 8, nnz * 4, nnz * 8, slice_bytes)
    group = min(group, tensor_items(len(src), (n * 8 * kv * l, n * 8 * kv * l, n * 24,
                                               n * pair_out_bytes(out_flags_of(out))), bound, held=csr_sizes,
                                    device=list(devices)))
    l2 = int(getattr(props, 'L2_cache_size', 0) or (6 << 20))
    sub = max(1, min(group, SPARSE_SUB or l2 // (kv * 8 * n)))          # source rows whose outputs stay in L2
    rows_per_launch = max(1, sub // l) * l
    n_slices = int(shared_slices or SPARSE_TARGET_SLICES or
                   max(1, min(SPARSE_MAX_SLICES, n // SPARSE_SLICE_TARGETS,
                              -(-SPARSE_BLOCKS_PER_SM * props.multi_processor_count // rows_per_launch))))
    items = WorkItems((i0, min(len(src), i0 + group)) for i0 in range(0, len(src), group))
    errors, lock = [], threading.Lock()
    stage_s = {}

    def tick(d, name, t):
        """Seconds of a stage (summed over the devices) when profiling; returns the time of the next mark."""
        if not profile:
            return t
        torch.cuda.synchronize(d)
        now = time.perf_counter()
        with lock:
            stage_s[name] = stage_s.get(name, 0.0) + now - t
        return now

    def worker(d):
        t = time.perf_counter()
        try:
            st = per_dev[d] = _sparse_setup(module, csr, d, shape)
            c, keep, act = st['csr'], st['keep'], st['act']
            cslice = None
            if n_slices > 1 or shared_slices:
                with torch.cuda.device(d):
                    cslice = module.sparse_column_slices(c['tptr'], c['tidx'], n, n_slices)
            t = tick(d, 'device_setup', t)
        except Exception as e:      # noqa: BLE001 (re-raised in the caller thread)
            errors.append(e)
            return
        dd = f'cuda:{d}'
        while True:
            item = items.take()
            if item is None:
                return
            i0, i1 = item
            try:
                with torch.cuda.device(d):
                    ns = i1 - i0
                    rows_np = np.repeat(src[i0:i1], l)
                    s_d = torch.from_numpy(rows_np).to(dd)
                    lag_d = torch.from_numpy(np.tile(lags_np, ns)).to(dd)
                    j_d = torch.from_numpy(np.tile(np.arange(l, dtype=np.int32), ns)).to(dd)
                    cross = torch.zeros((ns * l, kv, n), dtype=torch.float64, device=dd)
                    rows_per = ns * l if shared_slices else max(1, sub // l) * l
                    for j0 in range(0, ns * l, rows_per):
                        j1 = min(ns * l, j0 + rows_per)
                        if shared_slices:
                            module.sparse_cross_shared(c['gptr'], c['gidx'], c['gval'], c['tptr'], c['tidx'],
                                                       c['tval'], st['valid'], s_d[j0:j1], lag_d[j0:j1], st['shifts'],
                                                       cross[j0:j1], SPARSE_SHARED_THREADS, cslice, n_slices)
                        elif cslice is not None:
                            module.sparse_cross_sliced(c['gptr'], c['gidx'], c['gval'], c['tptr'], c['tidx'],
                                                       c['tval'], st['valid'], s_d[j0:j1], lag_d[j0:j1], st['shifts'],
                                                       cross[j0:j1], SPARSE_SLICE_THREADS, cslice, n_slices)
                        else:
                            module.sparse_cross(c['gptr'], c['gidx'], c['gval'], c['tptr'], c['tidx'], c['tval'],
                                                st['valid'], s_d[j0:j1], lag_d[j0:j1], st['shifts'], cross[j0:j1], 256)
                        if act is not None:
                            module.sparse_correct(act['aptr'], act['aseg'], act['aval'], act['sptr'], act['svar'],
                                                  act['sval'], act['seg_valid'], s_d[j0:j1], j_d[j0:j1], kv,
                                                  act['W'], cross[j0:j1], 256)
                    t = tick(d, 'sparse_rows', t)
                    if keep is not None:
                        cross *= keep[None, None, :]
                        cross *= keep[s_d][:, None, None]
                    te, pc, pv = module.sparse_finish(cross, st['tq'], st['sq'], st['lg'], st['csum'], st['cprod'],
                                                      s_d, j_d, len(shape.shifts) - 1, n_cond, l, int(tile),
                                                      int(n_samples), 0, out_flags_of(writer.out))
                    del cross
                    t = tick(d, 'finish', t)
                rows = out_rows[i0:i1]
                r = slice(int(rows[0]), int(rows[0]) + len(rows)) if (len(rows) == 1 or np.all(np.diff(rows) == 1)) \
                    else rows
                writer.write(r, 0, n, (te, pc, pv))
                del te, pc, pv
                items.finish()
                t = tick(d, 'result_copy', t)
            except Exception as e:  # noqa: BLE001 (re-raised in the caller thread)
                errors.append(e)
                return

    n_used = max(1, min(len(devices), items.qsize()))
    own_writer = writer is None
    if own_writer:
        writer = ResultWriter(out)
    done = False
    try:
        run_threads(_carrying_counts(worker), [(d,) for d in devices[:n_used]], errors, items.stop)
        items.check('the sparse route of the Gaussian TE')
        done = True
    finally:
        try:
            if own_writer:
                writer.close()
        finally:
            # the device copies of every device go, also when the pool raised (the CSR rows of a call that finished
            # stay for the dense rows of the call: keep_rows)
            for d in list(per_dev):
                with torch.cuda.device(d):
                    if done and keep_rows is not None and not shape.corrected:
                        c = per_dev[d]['csr']
                        keep_rows[d] = (c['gptr'], c['gidx'], c['gval'])
                    del per_dev[d]
    out_info = dict(n_sources=len(src), group=group, sub=sub, n_slices=n_slices, shared=bool(shared_slices),
                    n_gpus=n_used, build_s=t_build - t0,
                    seconds=time.perf_counter() - t0)
    if profile:
        out_info['stages_s'] = stage_s
    return out_info


def sparse_split(module, x: np.ndarray, source_index: np.ndarray, devices: list[int], *, shape: SparseShape,
                 sample_major: bool, n_samples: int, precision: str = 'float64', max_gpu_memory=None,
                 every: bool = False):
    """The sources that take the sparse path (bool mask over source_index) and the host CSR (None when no source
    does), by the rule of SPARSE_RHO at the precision level, or every source (every=True, compute(sparse=True)). The
    rule reads the data and the level only (SPARSE_MAX_DENSITY and SPARSE_MAX_CSR_BYTES are rules of the data, not
    memory plans). A CSR that does not fit the memory bound of the devices with the work of one source, and with
    every=True any CSR above SPARSE_MAX_CSR_BYTES, goes to them piece by piece from the host CSR; a host CSR that the
    available host memory cannot hold raises a ValueError before it is built. x may be InputValues (the host CSR
    is then built from blocks of rows, _sparse_host_values); the centered values of the sparse route are InputValues
    with the shift (csr['data']), never a copy of the whole input."""
    n_time, n = (x.shape[0], x.shape[1]) if sample_major else (x.shape[1], x.shape[0])
    rho = SPARSE_RHO.get(precision, 0.0)
    density = sparse_density(x, sample_major)
    info = dict(rho=rho, sampled_density=round(density, 6), every=bool(every))
    src = np.asarray(source_index, dtype=np.int64)
    if density > SPARSE_MAX_DENSITY and not every:
        info['reason'] = f'sampled density {density:.3f} above {SPARSE_MAX_DENSITY}'
        return np.zeros(len(src), dtype=bool), None, info
    est = int(density * n * n_time) * 48 + (n + n_time) * 16
    if shape.corrected:                          # active (variable, segment) entries, by variable and by segment
        est += min(int(density * n * n_time), n * len(shape.starts)) * (16 * (1 + shape.kv + len(shape.lags)) + 16)
    above = est > SPARSE_MAX_CSR_BYTES
    if above and not every:
        info['reason'] = f'CSR copies of about {est / 2 ** 30:.1f} GiB, above SPARSE_MAX_CSR_BYTES'
        return np.zeros(len(src), dtype=bool), None, info
    bound = min(device_bound(d, max_gpu_memory, blas=False) for d in devices)
    # CSR copies that do not fit the memory bound with the work of one source go to the devices piece by piece (same
    # bits, more time)
    if above:
        # sparse=True above SPARSE_MAX_CSR_BYTES: the host CSR goes to the devices piece by piece. It holds 12 bytes
        # an entry (and 8 more for the scaled values of several standardized segments, 12 more for the copy by
        # variable of dense sample-major data); the call stops before the build when the host cannot hold it
        streamed = True
        entries = int(density * n * n_time)
        host_need = entries * (12 + (8 if shape.corrected else 0) +
                               (12 if sample_major and not isinstance(x, InputValues) else 0)) + (n + n_time) * 16
        from tenex._memory_plan import host_room
        room = host_room()
        if room is not None and host_need > room:
            from tenex._memory_plan import refusal
            raise refusal("sparse=True: the host CSR of the data", host_need, room, 'the host', memory='host',
                          detail=f" (about {entries:,} entries)", suffix="; use sparse='auto' or False")
        info['reason'] = f'CSR copies of about {est / 2 ** 30:.1f} GiB, above SPARSE_MAX_CSR_BYTES: streamed'
    elif SPARSE_RESIDENT_SHARE is not None:
        streamed = est > SPARSE_RESIDENT_SHARE * bound
    else:
        # the device copies while _sparse_device makes them, in the segments of the PyTorch allocator: the host CSR
        # (offsets, indices, values) and the offsets of the other order; while the indices are sorted, the rows of
        # each entry (with the range and the lengths of the rows) and the stable sort (stable_sort_sizes); then the
        # order with the other copy, the activity of several standardized segments (with the stable sort of its
        # segments), the slice bounds and the work of one source (its cross products, their moments, the finish work
        # space and the outputs)
        from tenex._memory_plan import fits
        entries, rows_n = int(density * n * n_time), (n_time if sample_major else n)
        other_n = n + n_time - rows_n
        copies = [(rows_n + 1) * 8, entries * 4, entries * 8, (other_n + 1) * 8]
        sorting = copies + [rows_n * 4, rows_n * 8, entries * 4, *stable_sort_sizes(entries, 4)]
        sizes = copies + [entries * 8, entries * 4, entries * 8]
        if shape.corrected:
            active = min(entries, n * len(shape.starts))
            sizes += [active * (16 * (1 + shape.kv + len(shape.lags)) + 16), *stable_sort_sizes(active, 4)]
        kl = shape.kv * len(shape.lags)
        sizes += [(n_time + 1) * (SPARSE_MAX_SLICES + 1) * 8, n * 8 * kl, n * 8 * kl, n * 24, n * 24]
        streamed = not (fits(bound, *sorting, device=list(devices)) and fits(bound, *sizes, device=list(devices)))
    t0 = time.perf_counter()
    csr = _sparse_host(module, x, sample_major, shape, by_variable=streamed)
    shift = sparse_centered(csr, shape)
    if shift is not None:
        # variables far from zero within a segment: the CSR of the data with them centered there (csr['data']: the
        # values with the shift, read in blocks of rows)
        values = x if isinstance(x, InputValues) else InputValues(x, sample_major, shape.starts)
        x = values.with_shift(shift, shape.starts if shape.corrected else None)
        csr = _sparse_host(module, x, sample_major, shape, by_variable=streamed)
        csr['data'] = x
        info['centered_variables'] = int((shift != 0).any(1).sum())
    csr['streamed'] = streamed
    limit = int(rho * shape.kv * len(shape.lags) * n * n_samples)
    mask = np.ones(len(src), dtype=bool) if every else csr['work'][src] <= limit
    info.update(n_sparse=int(mask.sum()), n_dense=int(len(src) - mask.sum()), work_limit=limit,
                nonzeros=csr['nnz'], host_build_s=time.perf_counter() - t0, streamed=streamed)
    if not mask.any():
        info['reason'] = 'no source under the rule'
        return mask, None, info
    return mask, csr, info


_HANDOFF = threading.local()


@contextlib.contextmanager
def sparse_handoff():
    """Within the block, compute() leaves in the yielded dict the values its GPU routes read, 'data' (the input, or
    the float64 copy with the variables it scales, centers or reads as 0, in the layout of the input) and
    'conditions' (the condition rows it read, read_values, or None), and the host CSR of its sparse route when some
    source took it: 'csr' (of _sparse_host, made from 'data') and 'shape' (the SparseShape);
    path_choice['sparse']['mask'] tells which sources did. For a caller that runs more products on the
    same data with the representation and the route of the call (the surrogates of
    infer_network('surrogate_test', density='gaussian')), without a second rule or CSR build."""
    box = {}
    previous = getattr(_HANDOFF, 'box', None)
    _HANDOFF.box = box
    try:
        yield box
    finally:
        _HANDOFF.box = previous


def series_kurtosis(data: np.ndarray, starts: np.ndarray, standardize: bool, sample_major: bool = False) -> np.ndarray:
    """The kurtosis of every variable as the estimator reads its series (float64, one value for each variable): the
    fourth moment over the squared second moment of the values centered and scaled within each segment (standardize;
    a constant segment is 0 there), or of the values about the mean of the whole series. 0 for a variable without
    variation. Native code on the host with every sum in the order of the samples: float32 and float64 copies of the
    same values, both layouts, any thread count and any device of the call give the same bits. Two reads of the
    data, no copy of it (InputValues: in blocks of rows)."""
    x = _array_or_values(data)
    starts_t = torch.from_numpy(np.ascontiguousarray(starts, dtype=np.int64))
    k = _by_rows(x, sample_major, lambda rows, major: _module(False).series_kurtosis(
        rows, starts_t, bool(standardize), major)).numpy()
    return np.where(np.isfinite(k), k, 0.0)


def _moments_and_bounds(data: np.ndarray, starts: np.ndarray, standardize: bool, sample_major: bool) -> np.ndarray:
    """(variables x 4) float64: the kurtosis, the skewness and the rounding bounds of the skewness and of the
    kurtosis (series_moments of the native module, a value that is not finite as 0; InputValues in blocks of rows)."""
    x = _array_or_values(data)
    starts_t = torch.from_numpy(np.ascontiguousarray(starts, dtype=np.int64))
    out = _by_rows(x, sample_major, lambda rows, major: _module(False).series_moments(
        rows, starts_t, bool(standardize), major)).numpy()
    return np.where(np.isfinite(out), out, 0.0)


def series_moments(data: np.ndarray, starts: np.ndarray, standardize: bool,
                   sample_major: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The kurtosis (the bits of series_kurtosis) and the skewness (third moment over the second to the power 1.5) of
    every variable as the estimator reads its series, float64. 0 for a variable without variation."""
    out = _moments_and_bounds(data, starts, standardize, sample_major)
    return np.ascontiguousarray(out[:, 0]), np.ascontiguousarray(out[:, 1])


def tail_factor(data: np.ndarray, starts: np.ndarray, standardize: bool, sample_major: bool = False) -> np.ndarray:
    """max(skewness^2, kurtosis - 3, 0) of every variable (series_moments): the index of a pair is the product of the
    factors of its source and its target over the samples. 0 for a variable without variation. A skewness within
    its rounding bound counts as 0, and so does a kurtosis - 3 within the rounding bound of the kurtosis: the bounds
    of the float64 moments of the series (rounding_bounds of gaussian_te_cpu.cpp, from the length of each unit and the
    sums of |x|, |x - mean|, d^2, |d|^3 and d^4 of its deviations d from the mean of two passes, so the bounds follow
    the spread of the values and not their distance from zero), so a factor of rounding size, such as the squared
    skewness of a whole number of periods of a sinusoid, is 0."""
    out = _moments_and_bounds(data, starts, standardize, sample_major)
    kurtosis, skewness, skewness_bound, kurtosis_bound = out.T
    skew = np.where(np.abs(skewness) > skewness_bound, skewness * skewness, 0.0)
    kurt = np.where(kurtosis - 3.0 > kurtosis_bound, kurtosis - 3.0, 0.0)
    return np.maximum(np.maximum(skew, kurt), 0.0)


# The Poisson tails of the rule at large means. scipy's pdtrc sums a series of at most 2,000 terms where the upper
# tail lies beyond 4.5 sd, which holds the tail within 1e-14 up to a mean of POISSON_EXACT_MEAN and falls short above
# it (2.4e-6 relative at 1e6, a third at 1e8). pdtr loses the lower tail above about 1e30, and from about 1e33 on
# lam + z sqrt(lam) rounds to lam in float64. So above POISSON_EXACT_MEAN both tails come from the uniform expansion
# of the incomplete gamma ratios of Temme (_gamma_ratio_large: P(N >= k) = P(k, lam), P(N <= k) = Q(k + 1, lam)),
# within 1e-12 relative of 60-digit values from 1e4 to 1e14. Above POISSON_NORMAL_MEAN the lattice of the sum is finer
# than float64 resolves around lam, and the excess is 0 (the normal limit): there the excess of a pair is about twice
# the normal density at z times the lattice step 1 / sqrt(lam), below 2e-7 p* for z up to 10, so all such pairs
# together hold less than 2e-7 fdr.
POISSON_EXACT_MEAN = 1e5
POISSON_NORMAL_MEAN = 2.0 ** 52
_TEMME_C0 = (-1 / 3, 1 / 12, -2 / 135, 1 / 864, 1 / 2835, -139 / 777600, 1 / 25515, -571 / 261273600,
             -281 / 151559100, 163879 / 197522841600)
_TEMME_C1 = (-1 / 540, -1 / 288, 1 / 378, -77 / 77760, 1 / 4860, -1 / 2488320)
_TEMME_C2 = (25 / 6048,)
_LOG_SERIES = tuple((-1.0) ** j / (j + 2) for j in range(10))      # (mu - log(1 + mu)) / mu^2 = 1/2 - mu/3 + ...


def _polynomial(coefficients, x: np.ndarray) -> np.ndarray:
    acc = np.zeros_like(x)
    for c in reversed(coefficients):
        acc = acc * x + c
    return acc


def _gamma_ratio_large(a: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P(a, x), Q(a, x)), the regularized incomplete gamma ratios, for large a (at least about 1e4) and x near a
    (Temme): Q = erfc(eta sqrt(a / 2)) / 2 + R and P = erfc(-eta sqrt(a / 2)) / 2 - R, where eta^2 / 2 = mu -
    log(1 + mu) with the sign of mu = (x - a) / a (a series in mu below |mu| = 0.01, without cancellation) and R =
    exp(-a eta^2 / 2) / sqrt(2 pi a) (C0(eta) + C1(eta) / a + C2(eta) / a^2) with the Taylor series of the C."""
    from scipy.special import erfc
    mu = (x - a) / a
    small = np.abs(mu) < 0.01
    m = np.where(small, mu, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        half = np.where(small, _polynomial(_LOG_SERIES, m) * m * m, mu - np.log1p(np.where(small, 0.0, mu)))
    half = np.maximum(half, 0.0)
    eta = np.sign(mu) * np.sqrt(2.0 * half)
    t = eta * np.sqrt(0.5 * a)
    r = np.exp(-a * half) / np.sqrt(2.0 * np.pi * a) * (_polynomial(_TEMME_C0, eta) + _polynomial(_TEMME_C1, eta) / a +
                                                       _polynomial(_TEMME_C2, eta) / (a * a))
    return 0.5 * erfc(-t) - r, 0.5 * erfc(t) + r


def _poisson_tails(lam: np.ndarray, z: float) -> np.ndarray:
    """P(N >= ceil(lam + z sqrt(lam))) + P(N <= floor(lam - z sqrt(lam))) for N Poisson of mean lam (at most
    POISSON_NORMAL_MEAN): scipy up to POISSON_EXACT_MEAN, the expansion of Temme above."""
    from scipy.special import pdtr, pdtrc
    root = np.sqrt(lam)
    up = np.ceil(lam + z * root)
    low = np.floor(lam - z * root)
    out = np.empty_like(lam)
    exact = lam <= POISSON_EXACT_MEAN
    if exact.any():
        e = exact
        out[e] = pdtrc(up[e] - 1.0, lam[e]) + np.where(low[e] >= 0, pdtr(np.maximum(low[e], 0.0), lam[e]), 0.0)
    if not exact.all():
        e = ~exact
        out[e] = _gamma_ratio_large(up[e], lam[e])[0] + _gamma_ratio_large(low[e] + 1.0, lam[e])[1]
    return out


def _poisson_excess(index: np.ndarray, p_star: float, z: float) -> np.ndarray:
    """The two-sided tail of the standardized Poisson sum of mean 1 / index at z, less p_star (at least 0), made
    non-decreasing in the index (the largest excess of every smaller index). An index of 0, or one whose mean is
    above POISSON_NORMAL_MEAN, has the excess 0 (the normal limit)."""
    index = np.asarray(index, dtype=np.float64)
    with np.errstate(divide='ignore', over='ignore'):
        lam = 1.0 / index
    live = (index > 0) & (lam <= POISSON_NORMAL_MEAN)
    excess = np.zeros(len(index))
    if live.any():
        excess[live] = np.maximum(_poisson_tails(lam[live], z) - p_star, 0.0)
    return np.maximum.accumulate(excess)


def heavy_tail_bound(factor: np.ndarray, source_index: np.ndarray, n_samples: int, fdr: float,
                     target_factor: np.ndarray | None = None) -> float:
    """The largest pair index B (see HEAVY_TAIL_SHARE) such that the tested pairs (every source against every other
    variable) of index at most B hold a Poisson excess of at most HEAVY_TAIL_SHARE x fdr in sum at p* = fdr / m. The
    pairs are counted in HEAVY_TAIL_BINS log bins of the factors of the sources and of the targets, each cell of two
    bins at the largest index and excess it holds, so B never admits more excess than the exact count. factor: the
    factor of every variable in the source role (and in the target role unless target_factor is given:
    heavy_tail_factors with conditions). A number in HEAVY_TAIL_BOUND replaces the bound (tests)."""
    if HEAVY_TAIL_BOUND is not None:
        return float(HEAVY_TAIL_BOUND)
    if target_factor is not None:
        return _heavy_tail_bound_two(factor, target_factor, source_index, n_samples, fdr)
    from scipy.special import ndtri
    a = np.asarray(factor, dtype=np.float64)
    src = np.asarray(source_index, dtype=np.int64)
    n, ns = len(a), len(src)
    m = ns * (n - 1)
    if m < 1:
        return float('inf')
    p_star = float(fdr) / m
    z = -float(ndtri(0.5 * p_star))
    # a factor below samples / (POISSON_NORMAL_MEAN x the largest factor) forms only pairs of an index below
    # 1 / POISSON_NORMAL_MEAN, whose excess is 0: the bins start there, so that such factors do not widen them
    positive = a[a > 0]
    if len(positive) == 0:
        return float('inf')
    positive = positive[positive >= float(n_samples) / (POISSON_NORMAL_MEAN * positive.max())]
    if len(positive) == 0:
        return float('inf')
    least = positive.min()
    lo, hi = np.log(least), np.log(positive.max())
    edges = np.exp(np.linspace(lo, hi + 1e-12 * max(1.0, abs(hi)), HEAVY_TAIL_BINS + 1)) if hi > lo else \
        np.array([positive.min(), positive.min()])
    n_bins = len(edges) - 1

    def counts(values):
        v = values[values >= least]
        cell = np.clip(np.searchsorted(edges, v, side='right') - 1, 0, n_bins - 1)
        return np.bincount(cell, minlength=n_bins).astype(np.float64)
    c_src, c_all = counts(a[src]), counts(a)
    pairs = np.outer(c_src, c_all)
    pairs[np.arange(n_bins), np.arange(n_bins)] -= c_src                   # a source with itself is not tested
    top = np.outer(edges[1:], edges[1:]) / float(n_samples)                # the largest index of a cell
    bottom = np.outer(edges[:-1], edges[:-1]) / float(n_samples)
    keep = pairs > 0
    top, bottom, pairs = top[keep], bottom[keep], pairs[keep]
    order = np.argsort(top, kind='stable')
    top, bottom, pairs = top[order], bottom[order], pairs[order]
    excess = np.cumsum(_poisson_excess(top, p_star, z) * pairs)
    k = int(np.searchsorted(excess, HEAVY_TAIL_SHARE * float(fdr), side='right'))
    if k >= len(top):
        return float('inf')
    # every cell from k on lies above the bound: B below the smallest index such a cell holds
    return float(np.nextafter(bottom[k:].min(), 0.0))


def _heavy_tail_bound_two(source_factor: np.ndarray, target_factor: np.ndarray, source_index: np.ndarray,
                          n_samples: int, fdr: float) -> float:
    """heavy_tail_bound with a factor for the source role and one for the target role (each over the variables):
    the log bins over the positive factors of both roles, the pairs of a source with every other variable counted in
    the cells (bin of its source factor, bin of the target factor). With the same vector for both roles it gives the
    bound of the one-vector form."""
    from scipy.special import ndtri
    s_f = np.asarray(source_factor, dtype=np.float64)
    t_f = np.asarray(target_factor, dtype=np.float64)
    src = np.asarray(source_index, dtype=np.int64)
    n, ns = len(t_f), len(src)
    m = ns * (n - 1)
    if m < 1:
        return float('inf')
    p_star = float(fdr) / m
    z = -float(ndtri(0.5 * p_star))
    both = np.concatenate([s_f[src], t_f])
    positive = both[both > 0]
    if len(positive) == 0:
        return float('inf')
    positive = positive[positive >= float(n_samples) / (POISSON_NORMAL_MEAN * positive.max())]
    if len(positive) == 0:
        return float('inf')
    least = positive.min()
    lo, hi = np.log(least), np.log(positive.max())
    edges = np.exp(np.linspace(lo, hi + 1e-12 * max(1.0, abs(hi)), HEAVY_TAIL_BINS + 1)) if hi > lo else \
        np.array([positive.min(), positive.min()])
    n_bins = len(edges) - 1

    def cells(values):
        v = np.asarray(values, dtype=np.float64)
        return v >= least, np.clip(np.searchsorted(edges, v, side='right') - 1, 0, n_bins - 1)
    ok_s, cs = cells(s_f[src])
    ok_t, ct = cells(t_f)
    c_src = np.bincount(cs[ok_s], minlength=n_bins).astype(np.float64)
    c_all = np.bincount(ct[ok_t], minlength=n_bins).astype(np.float64)
    pairs = np.outer(c_src, c_all)
    own = ok_s & ok_t[src]                                                 # a source with itself is not tested
    np.subtract.at(pairs, (cs[own], ct[src][own]), 1.0)
    top = np.outer(edges[1:], edges[1:]) / float(n_samples)
    bottom = np.outer(edges[:-1], edges[:-1]) / float(n_samples)
    keep = pairs > 0
    top, bottom, pairs = top[keep], bottom[keep], pairs[keep]
    order = np.argsort(top, kind='stable')
    top, bottom, pairs = top[order], bottom[order], pairs[order]
    excess = np.cumsum(_poisson_excess(top, p_star, z) * pairs)
    k = int(np.searchsorted(excess, HEAVY_TAIL_SHARE * float(fdr), side='right'))
    if k >= len(top):
        return float('inf')
    return float(np.nextafter(bottom[k:].min(), 0.0))


class InputValues:
    """The values that the routes of compute() read from an input, without a copy of the whole input: the rows of a
    dense float32 or float64 array ((variables, T), or (T, variables) when sample_major) or of the compressed gene rows
    of a tenex.native.SparseRows (a sample without an entry holds 0), with, for each variable and segment of starts, a
    power of two (exponent) and shifts applied as a value is read: ldexp(x, exponent), then minus each shift in turn,
    in float64. These are the single operations of scaled_copy and shifted_copy (0 leaves a value as it is), so every
    value is the value of those copies. dtype: float64 with a power of two or a shift, else the type of the input. The
    host steps read rows (rows) in blocks that the available host memory holds (row_blocks); the native staging of a
    GPU call reads the input with the tables (staging) and writes the same values to its pinned pieces."""

    def __init__(self, base, sample_major: bool = False, starts=None, exponent=None, shifts=()):
        self.base = base
        self.sparse = isinstance(base, SparseRows)
        if self.sparse and sample_major:
            raise ValueError("compressed rows (SparseRows) hold the variables by row: sample_major must be False")
        self.sample_major = bool(sample_major)
        shape = tuple(int(v) for v in base.shape)
        self.shape = shape
        self.ndim = 2
        self.n_vars, self.n_time = (shape[1], shape[0]) if self.sample_major else shape
        self.starts = np.zeros(1, dtype=np.int64) if starts is None else np.ascontiguousarray(starts, dtype=np.int64)
        self.exponent = exponent                  # (variables, segments) int64, or None
        self.shifts = tuple(shifts)               # (variables, segments) float64 tables, applied in order
        transformed = exponent is not None or len(self.shifts) > 0
        self.dtype = np.dtype(np.float64) if transformed or np.dtype(base.dtype) == np.float64 \
            else np.dtype(np.float32)

    @property
    def plain(self) -> bool:
        """True when the values are those of the input (no power of two, no shift)."""
        return self.exponent is None and not self.shifts

    @property
    def nbytes(self) -> int:
        """The bytes of the values as one dense array of dtype (never made)."""
        return self.n_vars * self.n_time * self.dtype.itemsize

    def _table(self, values, units) -> np.ndarray:
        """A table over the variables (variables,) or (variables, units) with units the starts of its units (None or
        one unit: the whole series) as a (variables, segments) table over the segments of starts."""
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[:, None]
        units = np.zeros(1, dtype=np.int64) if units is None else np.asarray(units, dtype=np.int64)
        if values.shape[1] == len(self.starts) and np.array_equal(units, self.starts):
            return np.ascontiguousarray(values)
        if values.shape[1] != 1:
            raise ValueError("a table of several units must hold the segments of the call")
        return np.ascontiguousarray(np.repeat(values, len(self.starts), axis=1))

    def with_exponent(self, exponent, units=None) -> 'InputValues':
        """These values with a power of two (integers, variables x units; units None: the whole series)."""
        if self.exponent is not None or self.shifts:
            raise ValueError("a power of two comes before any shift")
        table = self._table(np.asarray(exponent, dtype=np.int64), units)
        return InputValues(self.base, self.sample_major, self.starts, table, self.shifts)

    def with_shift(self, shift, units=None) -> 'InputValues':
        """These values minus shift (float64, (variables,) over the whole series, or variables x units)."""
        table = self._table(np.asarray(shift, dtype=np.float64), units)
        return InputValues(self.base, self.sample_major, self.starts, self.exponent, self.shifts + (table,))

    def check_entries(self) -> None:
        """ValueError unless the samples of every compressed row increase within the series (canonical rows, as
        SparseRows.from_scipy makes them), in blocks of rows; nothing for dense input."""
        if not self.sparse:
            return
        ptr, idx = self.base.indptr, self.base.indices
        if len(ptr) != self.n_vars + 1 or ptr[0] != 0 or ptr[-1] != len(idx) or np.any(np.diff(ptr) < 0):
            raise ValueError("SparseRows: indptr must run from 0 to the entries without decreasing")
        for a, b in self.row_blocks(16 * max(1, int(ptr[-1]) // max(1, self.n_vars))):
            p0, p1 = int(ptr[a]), int(ptr[b])
            part = idx[p0:p1].astype(np.int64)
            if len(part) and (part.min() < 0 or part.max() >= self.n_time):
                raise ValueError("SparseRows: a sample index lies outside the series")
            step = np.diff(part)
            first = (ptr[a + 1:b] - p0)[(ptr[a + 1:b] > p0) & (ptr[a + 1:b] < p1)]   # the first entry of each later row
            ok = step > 0
            ok[first - 1] = True
            if not ok.all():
                raise ValueError("SparseRows: the samples of a row must increase (no repeated sample); make it with "
                                 "SparseRows.from_scipy")

    def rows(self, index, dtype=None) -> np.ndarray:
        """The values of the variables index (an integer array or a slice) over every sample: (len, T), C-contiguous,
        of dtype (default: self.dtype; a wider type holds the same values)."""
        if isinstance(index, slice):
            index = np.arange(*index.indices(self.n_vars))
        index = np.asarray(index, dtype=np.int64).reshape(-1)
        dtype = self.dtype if dtype is None else np.dtype(dtype)
        if self.sparse:
            out = np.zeros((len(index), self.n_time), dtype=dtype)
            ptr = self.base.indptr
            lo, hi = ptr[index], ptr[index + 1]
            counts = hi - lo
            total = int(counts.sum())
            if total:
                starts = np.cumsum(counts) - counts
                pos = np.repeat(lo - starts, counts) + np.arange(total, dtype=np.int64)
                out[np.repeat(np.arange(len(index)), counts), self.base.indices[pos]] = self.base.values[pos]
        else:
            block = self.base[:, index].T if self.sample_major else self.base[index]
            out = np.array(block, dtype=dtype, order='C')
        if not self.plain:
            bounds = [int(v) for v in self.starts] + [self.n_time]
            for g, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
                if self.exponent is not None:
                    e = self.exponent[index, g]
                    r = np.flatnonzero(e)
                    if len(r):
                        out[r, a:b] = np.ldexp(out[r, a:b], e[r][:, None])
                for table in self.shifts:
                    s = table[index, g]
                    r = np.flatnonzero(s)
                    if len(r):
                        out[r, a:b] -= s[r][:, None]
        return out

    def row_blocks(self, per_row: int | None = None, held: int = 0) -> list[tuple[int, int]]:
        """Ranges [a, b) of the variables whose rows (per_row host bytes each; default the dense row of dtype and the
        index work of compressed rows) the available host memory (call_host_room) holds after held bytes, at least one
        row each."""
        from tenex._memory_plan import items
        if per_row is None:
            per_row = self.n_time * (self.dtype.itemsize + (16 if self.sparse else 0))
        step = items(self.n_vars, per_row, call_host_room(), held, unknown=ANALYTIC_HOST_UNKNOWN // max(1, per_row))
        return [(a, min(self.n_vars, a + step)) for a in range(0, self.n_vars, step)]

    def materialize(self) -> np.ndarray:
        """The values as one array in the layout of the input ((T, variables) when sample_major), as the copies of
        scaled_copy and shifted_copy give them (the input itself when the values are those of the input and dense)."""
        if self.plain and not self.sparse:
            return self.base
        out = np.empty((self.n_time, self.n_vars) if self.sample_major else (self.n_vars, self.n_time),
                       dtype=self.dtype)
        for a, b in self.row_blocks():
            if self.sample_major:
                out[:, a:b] = self.rows(slice(a, b)).T
            else:
                out[a:b] = self.rows(slice(a, b))
        return out

    def staging(self) -> tuple:
        """The tensors of the native staging (_call): (dense input or an empty tensor, the compressed rows (ptr, idx,
        val) or empty tensors, the samples, the powers of two (variables x segments, int64) or an empty tensor, the
        shifts (tables x variables x segments, float64) or an empty tensor, the segment starts)."""
        empty_i64, empty_f64 = torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.float64)
        if self.sparse:
            dense = torch.empty(0, dtype=torch.float32)
            ptr, idx, val = (_host_tensor(a) for a in (self.base.indptr, self.base.indices, self.base.values))
        else:
            dense = _host_tensor(self.base)
            ptr, idx, val = empty_i64, torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.float32)
        expo = empty_i64 if self.exponent is None else torch.from_numpy(np.ascontiguousarray(self.exponent))
        shifts = empty_f64 if not self.shifts else torch.from_numpy(np.ascontiguousarray(np.stack(self.shifts)))
        return (dense, ptr, idx, val, int(self.n_time), expo, shifts, torch.from_numpy(self.starts))


def _by_rows(x, sample_major: bool, call):
    """call(tensor, sample_major) of a native statistic with a row for each variable: over the whole array x in place
    (sample_major as given; one call, no copy) for a dense input, else over blocks of the rows of InputValues (variables
    by row), joined. The
    statistics of a variable do not depend on the other rows, on the layout or on the type of the same values (the
    native functions sum in the order of the samples), so the blocks give the bits of one call."""
    if not isinstance(x, InputValues):
        return call(_host_tensor(x), bool(sample_major))
    parts = [call(torch.from_numpy(x.rows(slice(a, b))), False) for a, b in x.row_blocks()]
    if isinstance(parts[0], (tuple, list)):
        return tuple(torch.cat([p[i] for p in parts]) for i in range(len(parts[0])))
    return torch.cat(parts)


def _given_values(values, data):
    """The values a route read as an array for the surrogate test: the input data as given when the values are those
    of the input, else the values (the float64 copy of InputValues with a power of two or a shift)."""
    if isinstance(values, InputValues):
        return data if values.plain else values.materialize()
    return values


def _array_or_values(data):
    """InputValues as they are, a SparseRows as InputValues, else a C-contiguous float32 or float64 array (a float32
    array stays float32, any other type becomes float64)."""
    if isinstance(data, InputValues):
        return data
    if isinstance(data, SparseRows):
        return InputValues(data)
    x = np.asarray(data)
    if x.dtype not in (np.float32, np.float64) or not x.flags.c_contiguous:
        x = np.ascontiguousarray(x, dtype=np.float32 if x.dtype == np.float32 else np.float64)
    return x


def shifted_copy(x: np.ndarray, sample_major: bool, shift: np.ndarray, starts: np.ndarray | None = None) -> np.ndarray:
    """A float64 copy of x (same layout) with shift subtracted from every variable: shift (variables,) over the whole
    series, or (variables x segments) within the segments of starts. 0 leaves a value as it is."""
    y = np.array(x, dtype=np.float64, order='C')
    n_time = y.shape[0] if sample_major else y.shape[1]
    shift = np.asarray(shift, dtype=np.float64)
    if shift.ndim == 1:
        shift, bounds = shift[:, None], [0, n_time]
    else:
        bounds = [int(v) for v in (starts if starts is not None else [0])] + [n_time]
    for g, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        rows = np.flatnonzero(shift[:, g])
        if len(rows) and sample_major:
            y[a:b, rows] -= shift[rows, g]
        elif len(rows):
            y[rows, a:b] -= shift[rows, g][:, None]
    return y


def centered_data(x: np.ndarray, sample_major: bool, level: str, cpu: bool = False, *, starts=None,
                  lazy: bool = False) -> tuple[np.ndarray, int]:
    """segment_standardize=False: the data with every varying variable far from zero centered at its float64 mean
    (on the GPU |mean| above OFFSET_SD sd, above LOW_LEVEL_OFFSET_SD sd on the float32 and float16 levels; on the CPU
    sd at most CPU_OFFSET_SPREAD of |mean|) and, on the GPU, every constant variable (all its values equal) read as 0,
    and the count of the variables that move. The data as given (no copy) when no variable moves. The TE does not
    change under these shifts. x may also be InputValues (or a SparseRows); lazy (or such an x): the shifted values
    as InputValues over the segments of starts instead of a float64 copy."""
    if isinstance(x, SparseRows):
        x = InputValues(x, False, starts)
    stats = _by_rows(x, sample_major, lambda rows, major: _module(False).series_mean_variance(rows, major)).numpy()
    mean, spread = stats[:, 0], np.sqrt(stats[:, 1])
    size = np.abs(mean)
    varies = (stats[:, 3] > stats[:, 2]) & np.isfinite(mean) & np.isfinite(spread)
    if cpu:
        moves = varies & (spread <= CPU_OFFSET_SPREAD * size)
        shift = np.where(moves, mean, 0.0)
    else:
        moves = varies & (size > (OFFSET_SD if level == 'float64' else LOW_LEVEL_OFFSET_SD) * spread)
        constant = (stats[:, 3] == stats[:, 2]) & (stats[:, 2] != 0) & np.isfinite(stats[:, 2])
        shift = np.where(moves, mean, np.where(constant, stats[:, 2], 0.0))
        moves |= constant
    if not moves.any():
        return x, 0
    if lazy or isinstance(x, InputValues):
        values = x if isinstance(x, InputValues) else InputValues(x, sample_major, starts)
        return values.with_shift(shift), int(moves.sum())
    return shifted_copy(x, sample_major, shift), int(moves.sum())


def sparse_centered(csr: dict, shape) -> np.ndarray | None:
    """The shifts of the sparse route (variables x segments of its arithmetic: the segments with several standardized
    segments, else the whole series), from its host CSR (two passes, csr_segment_sums): the mean of a variable within
    a segment where it varies (not all its values there equal, zeros included) and |mean| is above OFFSET_SD times its
    sd, else 0. None when no variable moves."""
    starts = np.ascontiguousarray(shape.starts if shape.corrected else np.zeros(1), dtype=np.int64)
    n, n_time = csr['n'], csr['n_time']
    stats = _module(False).csr_segment_sums(csr['ptr'], csr['idx'], csr['val'], torch.from_numpy(starts), int(n),
                                            int(n_time), bool(csr['sample_major'])).numpy()
    lengths = np.diff(np.append(starts, n_time)).astype(np.float64)
    mean = stats[..., 0] / lengths
    sd = np.sqrt(stats[..., 1] / lengths)
    moves = (stats[..., 3] > stats[..., 2]) & (np.abs(mean) > OFFSET_SD * sd)
    return np.where(moves, mean, 0.0) if moves.any() else None


def scaled_copy(x: np.ndarray, sample_major: bool, exponent: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """A float64 copy of x (same layout) with every variable multiplied by 2^exponent within each segment of starts
    (exponent: variables x segments, integers, where 0 leaves a value as it is). np.ldexp: exact for every result
    above the subnormal range of float64."""
    y = np.array(x, dtype=np.float64, order='C')
    n_time = y.shape[0] if sample_major else y.shape[1]
    bounds = [int(v) for v in starts] + [n_time]
    for g, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        rows = np.flatnonzero(exponent[:, g])
        if len(rows) and sample_major:
            y[a:b, rows] = np.ldexp(y[a:b, rows], exponent[rows, g][None, :])
        elif len(rows):
            y[rows, a:b] = np.ldexp(y[rows, a:b], exponent[rows, g][:, None])
    return y


def _read_rows(x: np.ndarray, sample_major: bool, starts: np.ndarray, standardize: bool, level: str,
               cpu: bool, lazy: bool = False) -> tuple[np.ndarray, int, int, np.ndarray]:
    """read_values for one array (the data, or the conditions as (rows, T)): (values, scaled rows, moved rows,
    values scaled but not centered). lazy: InputValues (with the power of two and the shift of each variable and
    segment) where a float64 copy would be made, so no copy of the whole input is made; the statistics read the
    input in blocks of rows. A SparseRows input is read as InputValues; without lazy its changed values come back as
    the float64 copies (the input itself when nothing changes)."""
    module = _module(False)
    given = x
    if isinstance(x, SparseRows):
        x = InputValues(x, False, starts)
    n_time = x.shape[0] if sample_major else x.shape[1]
    units = np.ascontiguousarray(starts if standardize else np.zeros(1), dtype=np.int64)
    several = bool(standardize and len(starts) > 1)
    stats, scaled, moved = None, 0, 0

    def sums(deviations):
        return _by_rows(x, sample_major, lambda rows, major: module.segment_sums(
            rows, torch.from_numpy(units), major, deviations)).numpy()

    def values_of(x):
        return x if isinstance(x, InputValues) else InputValues(x, sample_major, starts)
    requested, lazy = lazy, lazy or isinstance(x, InputValues)
    if x.dtype == np.float64:
        stats = sums(several)
        top = np.maximum(np.abs(stats[..., 2]), np.abs(stats[..., 3]))
        outside = np.isfinite(top) & (top > 0) & ((top < 2.0 ** -SCALE_EXPONENT) | (top >= 2.0 ** SCALE_EXPONENT))
        if outside.any():
            # 2^(1 - e) top lies in [1, 2) for top = f 2^e with f in [0.5, 1)
            exponent = np.where(outside, 1 - np.frexp(top)[1], 0).astype(np.int64)
            x = values_of(x).with_exponent(exponent, units) if lazy else scaled_copy(x, sample_major, exponent, units)
            scaled = int(outside.any(1).sum())
            stats = None
    scaled_values = x
    if several:
        if stats is None:
            stats = sums(True)
        lengths = np.diff(np.append(starts, n_time)).astype(np.float64)
        mean = stats[..., 0] / lengths
        sd = np.sqrt(stats[..., 1] / lengths)
        moves = (stats[..., 3] > stats[..., 2]) & (np.abs(mean) > OFFSET_SD * sd)
        if moves.any():
            shift = np.where(moves, mean, 0.0)
            x = values_of(x).with_shift(shift, starts) if lazy else shifted_copy(x, sample_major, shift, starts)
            moved = int(moves.any(1).sum())
    elif not standardize:
        x, moved = centered_data(x, sample_major, level, cpu, starts=starts, lazy=lazy)
    if not requested and isinstance(given, SparseRows):
        # the input as given when its values do not change, else the float64 copy of the changed values
        x, scaled_values = (given if v.plain else v.materialize() for v in (x, scaled_values))
    return x, scaled, moved, scaled_values


def read_values(data: np.ndarray, conditions: np.ndarray, starts: np.ndarray, segment_standardize: bool,
                sample_major: bool = False, level: str = 'float64', cpu: bool = False, lazy: bool = False):
    """The values that compute() reads on all its routes, and the Gaussian surrogate test with them: (data,
    conditions, info). data: float32 or float64 (C-contiguous, (variables, T) or (T, variables) when sample_major);
    conditions: (n_conditions, T) float64 (_conditions). The same rules for the variables and the conditions:
      - a row of float64 values whose largest magnitude within a unit (a segment with segment_standardize, else the
        whole series) lies outside [2^-SCALE_EXPONENT, 2^SCALE_EXPONENT) is multiplied there by the power of two that
        brings it into [1, 2), so no square or product of the moments leaves the range of float64 and a constant is
        "all values equal" at every scale (the TE does not change under a positive factor, and float32 values always
        lie in the range)
      - several standardized segments: a row is centered within a segment where it varies and its absolute mean is
        above OFFSET_SD times its sd there (segment_sums: the sum over the length and two passes, the rule of
        sparse_centered), since the float64 mean of each segment would otherwise round by a different amount
      - segment_standardize=False: centered_data at the level (cpu: the rule of the CPU route).
    A copy (float64) is made only for an array with a row that changes. info counts the rows that were scaled and
    those that were centered (or read as 0), and holds the values scaled by the first rule only (scaled_data,
    scaled_conditions: the same on every route and level, read by the analytic p-values and the heavy-tail rule).
    data may also be a SparseRows (variables by row, sample_major False). lazy: the data as InputValues (the power of
    two and the shift of each variable and segment, applied as the routes read the values) instead of a float64 copy
    of the whole input, with the statistics read in blocks of rows (compute() on a GPU); the values are the same."""
    x, scaled, moved, x_scaled = _read_rows(data, sample_major, starts, segment_standardize, level, cpu, lazy)
    c, c_scaled, c_moved, c_scaled_values = (conditions, 0, 0, conditions) if conditions.shape[0] == 0 else \
        _read_rows(conditions, False, starts, segment_standardize, level, cpu)
    return x, c, dict(scaled_variables=scaled, centered_variables=moved, scaled_conditions=c_scaled,
                      centered_conditions=c_moved, scaled_data=x_scaled, scaled_condition_values=c_scaled_values)


def heavy_tail_blocks(factor: np.ndarray, source_index: np.ndarray, n_samples: int, bound: float,
                      target_factor: np.ndarray | None = None, device=None):
    """The pairs whose index factor(source) x factor(target) / samples is above bound (tail_factor; target_factor:
    the factors of the target role when they differ, heavy_tail_factors), in blocks of source rows: yields (a, b,
    above) for the blocks that hold such a pair, above a bool array over source_index[a:b] x variables. The pair of a
    variable with itself is never above, nor a pair with a factor of 0. The blocks fit the available host memory
    and, with a CUDA device (where the p-values of the blocks are read and written), the memory of that device."""
    k_all = np.asarray(factor, dtype=np.float64)
    k = k_all if target_factor is None else np.asarray(target_factor, dtype=np.float64)
    src = np.asarray(source_index, dtype=np.int64)
    limit = float(bound) * float(n_samples)
    k_src = k_all[src]
    largest = float(k.max(initial=0.0))
    width = max(1, len(k))
    if HEAVY_TAIL_BLOCK_PAIRS is None:          # the mask and the float64 products of a block: 9 bytes a pair
        from tenex._memory_plan import host_room
        available = host_room()
        # (with mapped outputs the writes of a block also dirty the pages of its p-values: 8 bytes a pair more)
        per = 9 + (8 if current_storage.get() is not None else 0)
        step = len(src) if available is None else available // (per * width)
        if device is not None and torch.device(device).type == 'cuda':
            # the device tensors of a block (its row index, the copy of its p-values and its mask) in the segments of
            # the PyTorch allocator
            from tenex._memory_plan import device_room
            from tenex._memory_plan import tensor_items
            step = min(step, tensor_items(len(src), (8, 8 * width, width), device_room(device), device=device))
    else:
        step = int(HEAVY_TAIL_BLOCK_PAIRS) // width
    step = max(1, step)
    for a in range(0, len(src), step):
        b = min(len(src), a + step)
        if not float(k_src[a:b].max(initial=0.0)) * largest > limit:
            continue
        above = k_src[a:b, None] * k[None, :] > limit
        above[np.arange(b - a), src[a:b]] = False
        if above.any():
            yield a, b, above


def limit_p_values(p_value, out_rows, source_index: np.ndarray, factor: np.ndarray, n_samples: int,
                   target_factor: np.ndarray | None = None) -> int:
    """Set the p-value of every pair above heavy_tail_bound (fdr HEAVY_TAIL_FDR) to 1 and return the count of those
    pairs. p_value: the (rows x variables) host array or device tensor of compute(), with source i in row
    out_rows[i]; factor: tail_factor of every variable (target_factor: the factors of the target role when they
    differ, heavy_tail_factors)."""
    rows = np.asarray(out_rows, dtype=np.int64)
    count = 0
    bound = heavy_tail_bound(factor, source_index, n_samples, HEAVY_TAIL_FDR, target_factor)
    device = p_value.device if torch.is_tensor(p_value) else None
    for a, b, above in heavy_tail_blocks(factor, source_index, n_samples, bound, target_factor, device):
        count += int(above.sum())
        if torch.is_tensor(p_value):
            index = torch.as_tensor(rows[a:b], device=p_value.device)
            block = p_value[index]
            block[torch.as_tensor(above, device=p_value.device)] = 1.0
            p_value[index] = block
            del block, index                    # one block at a time
        elif isinstance(p_value, np.memmap) and current_storage.get() is not None:
            # Update just the matching cells without copying a full block
            # of p-values while the next mask is computed.
            for row, mask in zip(rows[a:b], above):
                p_value[row, mask] = 1.0
            p_value.flush()
        else:
            block = p_value[rows[a:b]]
            block[above] = 1.0
            p_value[rows[a:b]] = block
    return count


# ---------------------------------------------------------------- analytic p-values
# The p-value of a pair tests its partial correlation r (the multiple partial correlation R for several source lags)
# against the t law (F law) at an effective number of samples N / f, with the denominator degrees of freedom capped
# by the Satterthwaite degrees of freedom of the estimate of f (docs/compute.md, gaussian_te_bartlett.h). f is the
# Bartlett factor of two series over the samples of the call: the residual e of the target future on its own lags,
# the conditions and an intercept, and the source series s, y(t) on the conditions and an intercept
# (analytic_series, native code on the host). The periodograms of the series and the pair values run on the CPU
# (CPU route) or on the first GPU of the call (GPU routes) with the same arithmetic and the same bits for the same
# series; the series are the same on every route (they read the values scaled by read_values, never the centered
# copies), so the p-values of two routes differ only through r. Each pair reads only the series of its source and
# its target, so the step runs in blocks with the bits of one block (analytic_stream):
#   - the transposed periodograms of the source rows are made once, in blocks of rows, and kept for every block of
#     targets when they fit: on the device of the pair values when all of them fit there with the smallest blocks of
#     the step (one target row, one source row made again with the work space of its launch), else on the host, as
#     many as the host holds besides those blocks (on the CPU route all of them or none: with fewer kept rows each
#     block of targets is larger, and a row that is not kept is made again for every block of targets, so a part of
#     the rows kept makes more rows again than none). The others are made again for every block of targets
#   - the targets go in blocks as large as the memory left by the kept rows holds with one source row made again: the
#     series of a block are made on the host (bartlett_series of a range of variables), then their periodograms and
#     the pairs of the block with every source, in blocks of source rows whose host copies (r, the codes and the
#     p-values, the columns of the kept rows or the series of the rows made again) and device copies (with the work
#     space of the launches that make the periodograms of the rows made again) fit the memory left by the kept rows
#     and the target block; a launch of the periodograms takes as many rows as that memory holds
#   - the series of the heavy-tail rule with conditions come from the same blocks.
# The memory is the device bound (device_bound) and the available host memory (analytic_host_bound): the step plans
# for what it holds at once, so its peak stays within both whatever the number of variables. The plan depends on the
# free memory and decides only the blocks, never a value.
ANALYTIC_SHARE = None              # None: the device bound; a number: this share of it (tests)
ANALYTIC_HOST_PAIRS = None         # None: the pairs of a CPU block follow the host bound; a number: at most these (tests)
ANALYTIC_HOST_SHARE = None         # None: the available host memory; a number: this share of it (tests)
ANALYTIC_HOST_UNKNOWN = 8 << 30    # host bytes that the step plans for when the platform reports no available memory
def analytic_host_need(starts: np.ndarray, n_time: int, tau: int, lead: int, lags: tuple, conditioned: bool) -> int:
    """The smallest host bound of the p-value step on a GPU: the host bytes of the smallest blocks of analytic_stream
    (the series of one target row, the series of one source row made again and the host copy of the periodograms of
    one row). The host memory that the first step of a process keeps (the kernels of the device copies and the work
    space of the first series call) is taken before the checks, by initialize_route."""
    a = np.asarray(starts, dtype=np.int64)
    b = np.append(a[1:], n_time)
    counts = np.maximum(0, b - a - int(lead) - int(tau))
    span = int(max(lags) - min(lags))
    N, _, K, Ks = analytic_geometry(counts, span)
    row = (K + Ks) * 8
    return int(max((2 if conditioned else 1) * N * 8, N * 8, row))


def check_analytic_host(starts, n_time, tau, lead, lags, conditioned) -> None:
    """ValueError before any work when the host bound of the p-value step on a GPU is below analytic_host_need."""
    need = analytic_host_need(starts, n_time, tau, lead, lags, conditioned)
    host = analytic_host_bound()
    if host < need:
        from tenex._memory_plan import refusal
        raise refusal("the analytic p-value step on a GPU", need, host, 'the host', memory='host',
                      detail=" within its host bound (the smallest blocks of this call)",
                      suffix=". Free host memory, or leave 'p_values' out of outputs.")
_NO_DETAILS = torch.empty(0, dtype=torch.float64)


ANALYTIC_CACHE_BYTES = None        # None: the last-level cache of the host (cache_targets); a number: these bytes


def cache_targets(row_bytes: int) -> int:
    """Targets of one call of the pair values on the CPU: as many as half of the last-level cache of a core holds
    (their periodograms, row_bytes each; 32 MiB when the host does not report it). Parts that stay in the cache read
    the same periodograms as one call of every target, several times faster (2,000 variables, 1,000 sources, 33,000
    samples: 183 s for parts of 174 targets of 1.0 MB, 69 s for parts of 44); every pair has the same value."""
    size = ANALYTIC_CACHE_BYTES
    if size is None:
        size = 32 << 20
        try:
            with open('/sys/devices/system/cpu/cpu0/cache/index3/size') as f:
                text = f.read().strip().upper()
            units = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30}
            size = int(text[:-1]) * units[text[-1]] if text[-1] in units else int(text)
        except (OSError, ValueError):
            pass
    return int(max(1, (int(size) // 2) // max(1, int(row_bytes))))


def analytic_host_bound() -> int:
    """Host bytes that the analytic p-value step plans for: the available host memory (MemAvailable, or the room that
    a cgroup memory limit leaves when that is smaller, as the surrogate test reads it; ANALYTIC_HOST_SHARE of it when
    set), or ANALYTIC_HOST_UNKNOWN when it is unknown. No available memory gives 0 (blocks of one row)."""
    from tenex._memory_plan import host_room
    available = host_room()
    share = 1.0 if ANALYTIC_HOST_SHARE is None else ANALYTIC_HOST_SHARE
    return int(ANALYTIC_HOST_UNKNOWN) if available is None else int(share * max(0, available))


def _series_call(data: np.ndarray, conditions: np.ndarray, starts: np.ndarray, segment_standardize: bool,
                 sample_major: bool, source_index: np.ndarray, *, tau: int, history: int, history_step: int,
                 lags: tuple, condition_series: bool = False, target_begin: int = 0, target_end: int = -1,
                 residuals: bool = True):
    """bartlett_series of the native module: (e, s, counts, target series given the conditions) of the targets
    target_begin .. target_end - 1 (target_end -1: to the last variable) and of the source rows source_index.
    InputValues (or a SparseRows): the call on the rows of those targets and sources only (each row of the series
    is made on its own, so the bits are those of the call on the whole input)."""
    x = _array_or_values(data)
    if isinstance(x, InputValues):
        n = x.n_vars
        end = n if target_end < 0 else int(target_end)
        src = np.ascontiguousarray(source_index, dtype=np.int64)
        need = np.union1d(np.arange(int(target_begin), end, dtype=np.int64), src)
        # no row: one row of zeros that the call never reads (the sample counts follow from the shape)
        rows = x.rows(need) if len(need) else np.zeros((1, x.n_time), dtype=x.dtype)
        first = int(np.searchsorted(need, int(target_begin)))
        x, sample_major = rows, False
        source_index = np.searchsorted(need, src)
        target_begin, target_end = first, first + max(0, end - int(target_begin))
    c = np.ascontiguousarray(conditions, dtype=np.float64)
    return _module(False).bartlett_series(
        _host_tensor(x), torch.from_numpy(c), torch.from_numpy(np.ascontiguousarray(starts, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(source_index, dtype=np.int64)), int(tau), int(history),
        int(history_step), torch.tensor(list(lags), dtype=torch.int64), bool(segment_standardize), bool(sample_major),
        bool(condition_series), int(target_begin), int(target_end), bool(residuals))


def analytic_series(data: np.ndarray, conditions: np.ndarray, starts: np.ndarray, segment_standardize: bool,
                    sample_major: bool, source_index: np.ndarray, *, tau: int, history: int, history_step: int,
                    lags: tuple, condition_series: bool = False) -> dict:
    """The series of the analytic p-values (bartlett_series of the native module) of every variable at once: e
    (variables x N), s (source rows x N), the samples of each segment (counts) and, with condition_series and
    conditions, the series of the heavy-tail rule x(t + tau) given the conditions (target, variables x N). data: the
    values scaled by read_values (info['scaled_data']), conditions the scaled condition rows (n_conditions x T).
    compute() makes the same series in blocks of variables (analytic_stream)."""
    e, s, counts, target = _series_call(data, conditions, starts, segment_standardize, sample_major, source_index,
                                        tau=tau, history=history, history_step=history_step, lags=lags,
                                        condition_series=condition_series)
    return dict(e=e, s=s, counts=counts, target=target if target.shape[0] else None)


def analytic_geometry(counts, span: int) -> tuple[int, int, int, int]:
    """(N, L, K, Ks) of the periodograms: the samples, the padded length L = 2^ceil(log2(2 N_max + span)), its
    frequencies K = L / 2 + 1 and the frequencies of the segment periodograms (several segments)."""
    c = [int(v) for v in np.asarray(counts)]
    pad = lambda v: 1 << max(0, int(v) - 1).bit_length()          # noqa: E731
    L = pad(2 * max(c) + span)
    Ks = sum(pad(2 * v + span) // 2 + 1 for v in c if v > 1) if len(c) > 1 else 0
    return sum(c), L, L // 2 + 1, Ks


def _rows_of(array, rows: np.ndarray, g0: int, g1: int) -> torch.Tensor:
    """The block rows x [g0, g1) of a host array or a device tensor, float64 and contiguous."""
    if torch.is_tensor(array):
        return array[torch.as_tensor(rows, device=array.device), g0:g1].to(torch.float64).contiguous()
    return torch.from_numpy(np.ascontiguousarray(array[rows, g0:g1], dtype=np.float64))


def _put_rows(array, rows: np.ndarray, g0: int, g1: int, block: torch.Tensor) -> None:
    if torch.is_tensor(array):
        array[torch.as_tensor(rows, device=array.device), g0:g1] = to_device(block, array.device, array.dtype)
    else:
        if isinstance(array, np.memmap) and current_storage.get() is not None:
            # Account for dirty pages in narrow, strided tiles as well.
            step = current_storage.get().write_rows(4096 + 8 * (g1 - g0), len(rows))
            for i in range(0, len(rows), step):
                array[rows[i:i + step], g0:g1] = block[i:i + step].cpu().numpy()
                array.flush()
        else:
            array[rows, g0:g1] = block.cpu().numpy()


def _first_samples(counts) -> np.ndarray:
    """The first sample of each segment with samples (the units of the tail factors of the series)."""
    c = np.asarray(counts)
    return np.concatenate([[0], np.cumsum(c)[:-1]])[c > 0].astype(np.int64)


def analytic_stream(target_rows, source_rows, counts, n: int, source_index: np.ndarray, lags: tuple,
                    n_conditioning: int, tau: int, r_out, p_out, out_rows, devices=(), max_gpu_memory=None, *,
                    series_floats: int = 1, factors: bool = False):
    """The analytic p-values of the pairs in blocks (the memory rule in the comment above). The codes of the moments
    in p_out (source i in row out_rows[i], 1 for a pair without variation, -m for m degrees of freedom) become the
    p-values of the pairs, from the partial correlations in r_out (host arrays or device tensors).
      - target_rows(g0, g1) gives (e, target series given the conditions or None) of the targets [g0, g1), and
        source_rows(a, b) the series s of the source rows [a, b) (float64 CPU tensors, analytic_series)
      - counts: the samples of each segment. series_floats: the float64 values of a target row of target_rows for
        each sample (2 with the series given the conditions). n_conditioning: history + 2 x conditions
      - devices: the CUDA devices of the call (the first computes), empty for the CPU.
    With factors, returns (source factors, target factors) of the heavy-tail rule from the series given the
    conditions (heavy_tail_factors), else None. Every value is that of one block."""
    lag_t = torch.tensor(sorted(int(v) for v in lags), dtype=torch.int64)
    span = int(lag_t.max() - lag_t.min())
    src = np.ascontiguousarray(source_index, dtype=np.int64)
    rows = np.asarray(out_rows, dtype=np.int64)
    ns, q = len(src), int(n_conditioning)
    first = _first_samples(counts)
    source_factor = np.zeros(n) if factors else None
    target_factor = np.zeros(n) if factors else None
    if ns == 0 and not factors:
        return None
    N, L, K, Ks = analytic_geometry(counts.numpy(), span)
    host = analytic_host_bound()
    row_bytes = (K + Ks) * 8                                     # the transposed periodograms of one row
    made_bytes = N * 8 + 2 * row_bytes                           # the series and periodograms of a row made on the host
    module = _module(bool(devices))
    dev = torch.device('cuda', int(devices[0])) if devices else None
    on_host = not (torch.is_tensor(r_out) and r_out.device.type == 'cuda')
    pair_host = 24 if on_host else 0                             # host copies of r, the code and p of a pair
    series_bytes = series_floats * N * 8                         # host bytes of the series of a target row
    made_host = N * 8 if dev is not None else made_bytes        # host bytes of a source row made again
    if dev is not None:
        from tenex._memory_plan import device_reserved_bytes
        from tenex._memory_plan import fitting_items
        from tenex._memory_plan import reserved_bytes
        bound = int((1.0 if ANALYTIC_SHARE is None else ANALYTIC_SHARE) *
                    device_bound(int(devices[0]), max_gpu_memory, blas=False))
        # the device tensors of the step, counted in the segments of the PyTorch allocator beside the held free
        # blocks of the device (device_reserved_bytes, and fitting_items with the device) in the order of their
        # allocation: the kept periodograms and the source indices; the tables of a launch or of a
        # block of pair values (twiddles, segments, small tensors); the periodograms of a block of targets; a block
        # of source rows (their periodograms) with its pairs (r, codes, sources, p-values) or with the launches that
        # make the periodograms of the rows made again (series, work space, sums, outputs and their transposed copies)
        tables = (8 * L,) + (8 * len(counts),) * 7 + (512,) * 16

        def store_sizes(rows: int) -> tuple:
            return (K * rows * 8, Ks * rows * 8, ns * 8) if rows else (ns * 8,)

        def launch_sizes(rows: int) -> tuple:
            return (rows * N * 8, rows * 2 * L * 8, rows * (N // 64 + 64) * 8, rows * K * 8, rows * Ks * 8,
                    rows * K * 8, rows * Ks * 8)

        def target_sizes(targets: int) -> tuple:
            """A block of targets with one source row made again: its launch and its pairs with the block."""
            return (K * targets * 8, Ks * targets * 8, K * 8, Ks * 8) + launch_sizes(1) + (targets * 8,) * 4

        def device_targets(before: tuple, room: int) -> int:
            """Target rows the device holds in `room` bytes after the tensors `before`, with one source row made
            again (0 when not even one)."""
            t = fitting_items(n, target_sizes, room, held=before, device=dev)
            return t if device_reserved_bytes(dev, *before, *target_sizes(t)) <= room else 0
        if ns and device_targets(store_sizes(ns) + tables, bound) >= 1:
            store_on, kept = dev, ns
        else:                                                    # on the host, besides a block of targets
            store_on = 'cpu'
            tb_plan = int(min(n, max(1, device_targets(store_sizes(0) + tables, bound)),
                              max(1, (host - made_host) // max(1, series_bytes))))
            kept = int(min(ns, max(0, (host - tb_plan * series_bytes - made_host - tb_plan * pair_host) //
                                   max(1, row_bytes))))
        store_host = kept * row_bytes if store_on == 'cpu' else 0
        before = store_sizes(kept if store_on == dev else 0) + tables
        target_rows_max = int(max(1, min(n, device_targets(before, bound),
                                         (host - store_host - made_host) // max(1, series_bytes + pair_host))))
        # the rows of a launch besides the kept rows and the target block
        launch = fitting_items(max(n, ns, 1), launch_sizes, bound,
                               held=before + (K * target_rows_max * 8, Ks * target_rows_max * 8), device=dev)
    else:
        bound = 0
        # every source row kept when they fit with the smallest blocks, else none (see the comment above)
        target_row = series_bytes + 2 * row_bytes + pair_host
        store_on, kept = 'cpu', (ns if ns * row_bytes + target_row + made_host <= host else 0)
        store_host = kept * row_bytes
        target_rows_max = int(max(1, min(n, (host - store_host - made_host) // max(1, target_row))))
    # host rows of a block of the store fill: their series, on the CPU their periodograms, and on a GPU route with
    # the store on the host the host copy of the periodograms of a launch
    fill_row = made_bytes if dev is None else N * 8 + (row_bytes if store_on == 'cpu' else 0)
    fill_rows = int(max(1, (host - store_host) // max(1, fill_row)))
    guard = torch.cuda.device(dev) if dev is not None else contextlib.nullcontext()

    def periodograms(series: torch.Tensor, on, out=None):
        """(A^T, As^T) of the rows of series (K x rows, Ks x rows) on the device or the host `on`; on the GPU routes
        written into out (two views of the store) when given."""
        m_rows = int(series.shape[0])
        if dev is None:
            A, As = module.bartlett_periodograms(series, counts, span)
            return A.t().contiguous(), As.t().contiguous()
        nonlocal launch
        if out is not None:
            out_a, out_s = out
        else:
            out_a = torch.empty((K, m_rows), dtype=torch.float64, device=on)
            out_s = torch.empty((Ks, m_rows), dtype=torch.float64, device=on)
        stack = launch_growth(dev)                      # (the periodogram kernels: no stack group)
        a = 0
        while a < m_rows:
            b = min(m_rows, a + launch)
            # the cached segments without a tensor go back to the device before a launch whose tensors do not fit the
            # new segments of the device beside them: a launch placed its smaller tensors in a cached segment (the work
            # space of the launch before, or of the steps before) and then found no room for its own work space (one
            # failed allocation under a memory fraction of 0.35 to 0.85 of the peak of the call: RTX PRO 6000, RTX 2080
            # Ti, RTX A5000); a launch that fits beside them releases nothing (release_unless_fits: a release takes the
            # cached segments of every device)
            release_unless_fits(dev, launch_sizes(b - a), stack)
            # the rows of the launch within the room of the device now, the same values in any rows: the tensors that
            # the step placed after its plan (the periodograms kept, the pairs of a block) took the free parts of the
            # cached segments that the plan counted as room, and a launch of the planned rows ran out of memory (1,784
            # rows, 446 MiB of work space, with 449 MB free and 304 MB in the free parts of split segments: RTX 2080
            # Ti, 500 pages of the gaussian family of the edge gate, a recovery in every call between 80 and 588 pages)
            from tenex._memory_plan import device_room as room_now
            rows_now = fitting_items(b - a, launch_sizes, room_now(dev, stack), device=dev)
            if rows_now < b - a:
                b = a + max(1, rows_now)
                launch = b - a
            try:
                A, As = module.bartlett_periodograms(to_device(series[a:b], dev), counts, span, b - a)
            except _ALLOCATION_ERRORS as e:
                # the room has shrunk since the plan (another process): launches of fewer rows, the same values
                if not _out_of_memory(e) or b - a == 1:
                    raise
                _count_retry()
                release_device_cache(dev)
                launch = max(1, (b - a) // 2)
                continue
            out_a[:, a:b] = A.t().to(on)
            out_s[:, a:b] = As.t().to(on)
            del A, As
            a = b
        return out_a, out_s

    def source_blocks(tb: int) -> list:
        """Blocks [a, b) of source rows for the pairs with tb targets: within the kept rows and then the rows made
        again, each within the host memory left by the kept rows and the target block (the host copies of r, the codes
        and the p-values, and the columns of the kept rows or the series of the rows made again) and, on the GPU,
        within the device bound left by the kept periodograms and the target block."""
        blocks = []
        host_left = host - store_host - (0 if dev is not None else tb * 2 * row_bytes)
        for lo, hi, made in ((0, kept, False), (kept, ns, True)):
            if hi <= lo:
                continue
            if made:                                             # the series (and, on the CPU, periodograms)
                source_host = made_host
            else:                                                # a copy of the kept columns on the host
                source_host = row_bytes if store_on == 'cpu' else 0
            per_row = tb * pair_host + source_host
            sb = max(1, host_left // max(1, per_row))
            if dev is None:
                if ANALYTIC_HOST_PAIRS is not None:
                    sb = min(sb, max(1, ANALYTIC_HOST_PAIRS // tb))
            else:
                held = store_sizes(kept if store_on == dev else 0) + tables + (K * tb * 8, Ks * tb * 8)

                def block_need(d: int) -> int:
                    """The periodograms of the block with the pair values, or (rows made again) with the work space
                    of the launches that make those periodograms."""
                    need = device_reserved_bytes(dev, *held, K * d * 8, Ks * d * 8, *(d * tb * 8,) * 4)
                    if made:
                        need = max(need, device_reserved_bytes(dev, *held, K * d * 8, Ks * d * 8,
                                                               *launch_sizes(min(d, launch))))
                    return need
                d = hi - lo
                while d > 1 and block_need(d) > bound:
                    d = -(-d // 2)
                sb = min(sb, d)
            blocks += [(a, min(hi, a + sb), made) for a in range(lo, hi, sb)]
        return blocks

    with guard:
        # the source rows: their factors and the periodograms of the kept rows
        store = None
        if kept:
            try:
                store = (torch.empty((K, kept), dtype=torch.float64, device=store_on),
                         torch.empty((Ks, kept), dtype=torch.float64, device=store_on))
            except _ALLOCATION_ERRORS as e:
                # the device no longer holds the kept rows (memory taken since the plan): on the host when it
                # holds them, else every source row is made again for each block of targets (the same values)
                if store_on != dev or not _out_of_memory(e):
                    raise
                store = None
                _count_retry()
                release_device_cache(dev)
                if kept * row_bytes + made_host + series_bytes + pair_host <= analytic_host_bound():
                    store_on, store_host = 'cpu', kept * row_bytes
                    store = (torch.empty((K, kept), dtype=torch.float64), torch.empty((Ks, kept), dtype=torch.float64))
                else:
                    kept, store_host = 0, 0
                fill_row = N * 8 + (row_bytes if store_on == 'cpu' else 0)
                fill_rows = int(max(1, (host - store_host) // max(1, fill_row)))
        if store is not None or factors:
            for a in range(0, ns if factors else kept, fill_rows):
                b = min(ns if factors else kept, a + fill_rows)
                s = source_rows(a, b)
                if factors:
                    source_factor[src[a:b]] = tail_factor(s.numpy(), first, True)
                if store is not None and a < kept:
                    if dev is not None:                          # straight into the store
                        periodograms(s[:min(b, kept) - a], store_on,
                                     out=(store[0][:, a:min(b, kept)], store[1][:, a:min(b, kept)]))
                    else:
                        A, As = periodograms(s[:min(b, kept) - a], store_on)
                        store[0][:, a:min(b, kept)] = A
                        store[1][:, a:min(b, kept)] = As
                        del A, As
                del s
        src_d = torch.from_numpy(src).to(dev) if dev is not None else torch.from_numpy(src)

        def target_rows_now() -> int:
            """The targets of the next block: those of the plan while they fit the room of the device now, else
            as many as it holds (another process took memory since the plan); the kept rows are allocated."""
            nonlocal bound, launch
            if dev is None:
                return target_rows_max
            room = int((1.0 if ANALYTIC_SHARE is None else ANALYTIC_SHARE) *
                       device_bound(int(devices[0]), max_gpu_memory, blas=False))
            # (the kept rows and the source indices are allocated: the room holds the rest)
            if device_reserved_bytes(dev, *tables, *target_sizes(target_rows_max)) <= room:
                return target_rows_max
            # (empty cache: the segments of the kept rows, which are allocated, as the room of the plan counted them)
            bound = min(bound, room + reserved_bytes(*store_sizes(kept if store_on == dev else 0)))
            launch = min(launch, fitting_items(max(n, ns, 1), launch_sizes, room,
                                               held=tables + (K * target_rows_max * 8, Ks * target_rows_max * 8),
                                               device=dev))
            return int(max(1, min(target_rows_max, device_targets(tables, room))))

        def target_block(g0: int, g1: int, a_done: int) -> None:
            """The pairs of the targets [g0, g1) with the source rows from a_done on; _ShrinkTargets (with the
            first source row not done) when the device cannot hold the block with one source row."""
            tb = g1 - g0
            e, target = target_rows(g0, g1)
            if factors:
                target_factor[g0:g1] = tail_factor(target.numpy(), first, True)
            del target
            if ns == 0:
                return
            if dev is None:
                # on the CPU the pairs read the periodograms of the targets in parts that stay in the last-level cache
                # (cache_targets): one part per call of the pair values, the same values
                sub = cache_targets(row_bytes)
                parts = [(t0, min(tb, t0 + sub)) + tuple(periodograms(e[t0:t0 + sub], 'cpu'))
                         for t0 in range(0, tb, sub)]
            else:
                try:
                    parts = [(0, tb) + tuple(periodograms(e, dev))]
                except _ALLOCATION_ERRORS as err:
                    if not _out_of_memory(err):
                        raise
                    raise _ShrinkTargets(a_done, err) from None
            del e
            work = [(max(a, a_done), b, made) for a, b, made in source_blocks(tb) if b > a_done]
            while work:
                a, b, made = work.pop(0)
                try:
                    if made:
                        As_b, Ass_b = periodograms(source_rows(a, b), dev if dev is not None else 'cpu')
                    elif a == 0 and b == kept == ns:
                        As_b, Ass_b = store                      # every source row at once: no copy
                    else:
                        As_b, Ass_b = store[0][:, a:b].contiguous(), store[1][:, a:b].contiguous()
                    for t0, t1, Ae, Aes in parts:
                        h0, h1 = g0 + t0, g0 + t1
                        if dev is None:
                            p = module.bartlett_p_values(Ae, As_b, Aes, Ass_b, _rows_of(r_out, rows[a:b], h0, h1),
                                                         _rows_of(p_out, rows[a:b], h0, h1),
                                                         torch.from_numpy(src[a:b]), h0, counts, q, int(tau), lag_t,
                                                         _NO_DETAILS)
                        else:
                            p = module.bartlett_p_values(Ae, to_device(As_b, dev), Aes, to_device(Ass_b, dev),
                                                         to_device(_rows_of(r_out, rows[a:b], h0, h1), dev),
                                                         to_device(_rows_of(p_out, rows[a:b], h0, h1), dev),
                                                         src_d[a:b].contiguous(), h0, counts, q, int(tau), lag_t,
                                                         _NO_DETAILS.to(dev))
                        _put_rows(p_out, rows[a:b], h0, h1, p)
                        del p
                    del As_b, Ass_b
                except _ALLOCATION_ERRORS as err:
                    # the room has shrunk (another process): the source block in halves, then fewer targets; a
                    # block writes its p-values only once they are all made, so no pair is made twice
                    if dev is None or not _out_of_memory(err):
                        raise
                    As_b = Ass_b = p = None
                    _count_retry()
                    release_device_cache(dev)
                    if b - a > 1:
                        mid = a + (b - a + 1) // 2
                        work[:0] = [(a, mid, made), (mid, b, made)]
                        continue
                    raise _ShrinkTargets(a, err) from None

        g_next, todo = 0, []                     # todo: (g0, g1, first source row not done) of shrunk blocks
        while g_next < n or todo:
            if todo:
                g0, g1, a_done = todo.pop()
            else:
                g0, a_done = g_next, 0
                g1 = g_next = min(n, g_next + target_rows_now())
            try:
                target_block(g0, g1, a_done)
            except _ShrinkTargets as shrink:
                _count_retry()
                release_device_cache(dev)
                if g1 - g0 > 1:                      # fewer targets, the source rows from the first not done
                    mid = g0 + (g1 - g0 + 1) // 2
                    todo += [(mid, g1, shrink.a_done), (g0, mid, shrink.a_done)]
                elif store is not None and store_on == dev:
                    # one target row and one source row do not fit besides the kept rows: the kept rows go to the
                    # host when it holds them, else they are made again (the same values)
                    if kept * row_bytes + made_host + series_bytes + pair_host <= analytic_host_bound():
                        store = (store[0].cpu(), store[1].cpu())
                        store_on, store_host = 'cpu', kept * row_bytes
                    else:
                        store, kept, store_host = None, 0, 0
                    release_device_cache(dev)
                    todo.append((g0, g1, shrink.a_done))
                else:
                    raise shrink.error
        if dev is not None:
            torch.cuda.current_stream(dev).synchronize()
    return (source_factor, target_factor) if factors else None


class _ShrinkTargets(Exception):
    """A block of targets of analytic_stream that the device cannot hold with one source row: a_done is the first
    source row whose pairs with the block are not written, error the out-of-memory error."""

    def __init__(self, a_done: int, error: BaseException):
        super().__init__(str(error))
        self.a_done, self.error = int(a_done), error


def analytic_p_values(series: dict, source_index: np.ndarray, lags: tuple, n_conditioning: int, tau: int, r_out,
                      p_out, out_rows, devices=(), max_gpu_memory=None) -> None:
    """Replaces the codes of the moments in p_out (rows out_rows: source i in row out_rows[i]; 1 for a pair without
    variation, -m for m degrees of freedom) by the analytic p-values of the pairs, from the partial correlations in
    r_out (host arrays or device tensors) and the series of analytic_series (every row given at once).
    n_conditioning: history + 2 x conditions. devices: the CUDA devices of the call (the first computes), empty for
    the CPU. The pairs run in the blocks of analytic_stream, which compute() calls with series made in blocks."""
    e, s = series['e'], series['s']
    analytic_stream(lambda g0, g1: (e[g0:g1], None), lambda a, b: s[a:b], series['counts'], int(e.shape[0]),
                    source_index, lags, n_conditioning, tau, r_out, p_out, out_rows, devices, max_gpu_memory)


def analytic_step(data: np.ndarray, conditions: np.ndarray, starts: np.ndarray, segment_standardize: bool,
                  sample_major: bool, source_index: np.ndarray, *, tau: int, history: int, history_step: int,
                  lags: tuple, r_out, p_out, out_rows, devices=(), max_gpu_memory=None) -> tuple:
    """The analytic p-values of compute() and the factors of its heavy-tail rule, with the series made in blocks of
    variables (analytic_stream): (source factors, target factors), the target factors None without conditions (one
    vector for both roles, tail_factor of the values). data and conditions: the values scaled by read_values and the
    scaled condition rows (n_conditions x T)."""
    src = np.ascontiguousarray(source_index, dtype=np.int64)
    n = int(np.shape(data)[1 if sample_major else 0])
    conditioned = np.shape(conditions)[0] > 0
    kw = dict(tau=tau, history=history, history_step=history_step, lags=lags)
    none = np.zeros(0, dtype=np.int64)
    counts = _series_call(data, conditions, starts, segment_standardize, sample_major, none, target_begin=0,
                          target_end=0, residuals=False, **kw)[2]

    def target_rows(g0, g1):
        e, _, _, target = _series_call(data, conditions, starts, segment_standardize, sample_major, none,
                                       condition_series=conditioned, target_begin=g0, target_end=g1, **kw)
        return e, target

    def source_rows(a, b):
        return _series_call(data, conditions, starts, segment_standardize, sample_major, src[a:b], target_begin=0,
                            target_end=0, residuals=False, **kw)[1]

    factors = analytic_stream(target_rows, source_rows, counts, n, src, lags, history + 2 * np.shape(conditions)[0],
                              tau, r_out, p_out, out_rows, devices, max_gpu_memory,
                              series_floats=(2 if conditioned else 1) + (1 if isinstance(data, InputValues) else 0),
                              factors=conditioned)
    if factors is None:
        return tail_factor(data, starts, segment_standardize, sample_major), None
    return factors


def heavy_tail_factors_of(data: np.ndarray, conditions, starts: np.ndarray, segment_standardize: bool,
                          sample_major: bool, source_index: np.ndarray, *, tau: int, history: int, history_step: int,
                          lags: tuple) -> tuple[np.ndarray, np.ndarray | None]:
    """(source factors, target factors or None) of the heavy-tail rule of compute() for the values data and the
    condition rows (n_conditions x T or None), both scaled by read_values: None for the target factors without
    conditions (one vector for both roles)."""
    if conditions is None or np.shape(conditions)[0] == 0:
        return tail_factor(data, starts, segment_standardize, sample_major), None
    # the series given the conditions in blocks of rows (the bits of heavy_tail_factors on the series of every row)
    src = np.ascontiguousarray(source_index, dtype=np.int64)
    n = int(np.shape(data)[1 if sample_major else 0])
    kw = dict(tau=tau, history=history, history_step=history_step, lags=lags, residuals=False)
    none = np.zeros(0, dtype=np.int64)
    counts = _series_call(data, conditions, starts, segment_standardize, sample_major, none, target_begin=0,
                          target_end=0, **kw)[2]
    first = _first_samples(counts)
    # two series rows of a variable (and its dense row when the rows are read from InputValues or compressed rows)
    rows_read = 3 if isinstance(data, (InputValues, SparseRows)) else 2
    step = max(1, analytic_host_bound() // max(1, rows_read * int(counts.sum()) * 8))
    source, target = np.zeros(n), np.zeros(n)
    for g0 in range(0, n, step):
        rows = _series_call(data, conditions, starts, segment_standardize, sample_major, none, condition_series=True,
                            target_begin=g0, target_end=min(n, g0 + step), **kw)[3]
        target[g0:g0 + rows.shape[0]] = tail_factor(rows.numpy(), first, True)
    for a in range(0, len(src), step):
        rows = _series_call(data, conditions, starts, segment_standardize, sample_major, src[a:a + step],
                            target_begin=0, target_end=0, **kw)[1]
        source[src[a:a + step]] = tail_factor(rows.numpy(), first, True)
    return source, target


def heavy_tail_factors(data: np.ndarray, starts: np.ndarray, segment_standardize: bool, sample_major: bool,
                       source_index: np.ndarray, series: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(source factors, target factors) of the heavy-tail rule, each over the variables. Without conditions (series
    None or without a target series) both are tail_factor of the values (data: the values scaled by read_values, the
    same on every route). With conditions the factor of a variable is that of its series given the conditions:
    in the target role x(t + tau) and in the source role y(t), each residualized on c(t + tau), c(t) and an intercept
    (analytic_series), with the moments within the segments of the samples."""
    if series is None or series.get('target') is None:
        factor = tail_factor(data, starts, segment_standardize, sample_major)
        return factor, factor
    counts = series['counts'].numpy()
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])[counts > 0].astype(np.int64)
    target = tail_factor(series['target'].numpy(), first, True)
    source = np.zeros(len(target))
    source[np.asarray(source_index, dtype=np.int64)] = tail_factor(series['s'].numpy(), first, True)
    return source, target


def _all_finite(data) -> bool:
    """True when every value of the data is finite. A finite sum (multithreaded) proves it, because a NaN or an
    infinity makes the sum NaN or infinite; a sum that is not finite (a NaN or an infinity, or an overflow of large
    finite values) is settled by the exact test, in blocks of rows so that it takes little memory. Integer data are
    finite. A SparseRows: its stored values (a sample without an entry holds 0)."""
    if isinstance(data, SparseRows):
        return _all_finite(data.values)
    if isinstance(data, InputValues):
        return _all_finite(data.base) if data.plain else all(
            bool(np.isfinite(data.rows(slice(a, b))).all()) for a, b in data.row_blocks())
    x = np.asarray(data)
    if x.dtype.kind != 'f':
        return True
    if x.dtype in (np.float32, np.float64) and x.flags.c_contiguous and x.flags.writeable and \
            np.isfinite(torch.from_numpy(x).sum().item()):
        return True
    from tenex._memory_plan import host_room
    available = host_room()                     # the flags of a block: one byte a value
    width = max(1, x.shape[-1] if x.ndim else 1)
    rows = max(1, x.shape[0] if x.ndim else 1) if available is None else max(1, available // width)
    return all(bool(np.isfinite(x[a:a + rows]).all()) for a in range(0, max(1, x.shape[0] if x.ndim else 1), rows))


# The runtime of a route of compute() in this process: the first call of a route takes host memory that it keeps for
# the process. On the CPU these are the modules that it imports and the extensions that it loads (about 20 MB); on a
# GPU, beyond the CUDA context, mostly the kernels of PyTorch and of the extensions of the route, which the CUDA driver
# loads at their first launch (about 1.2 GB for the first call with p-values, RTX PRO 6000 with PyTorch 2.12 and CUDA
# 13.2), and the kernels that the libraries pick for the sample count of the call (about 20 MB for 400 samples). A
# check that reads the available memory before that counts this memory as available, and the call takes it after its
# check. So the engine runs each route once on a small input of its own before its first check (initialize_route): 8
# variables at the samples and segment starts of the call, with the device, the input type, the outputs and the
# options that choose the kernels (lags, history, the conditions of the kernel class of the call, segments, sources,
# GEMM path and precision, sparse sums) of the call. Its values are independent standard normal values (no constant
# or equal variable), which every GEMM path resolves at its level, so that the route runs to its end. The exact
# filter of the degenerate pairs then runs on a second small input of its own with a constant variable and two equal
# ones, so that its exact test and its writes of the degenerate pairs run too (_initialize_filter). The checks of the
# call then read the memory that the runtime keeps as taken. A host that cannot hold the runtime itself is refused
# before any of this, from the measured bounds of RUNTIME_HOST_BYTES (check_runtime_room).
_INITIALIZED_ROUTES = set()
_INITIALIZE_LOCK = threading.RLock()
# set while initialize_route runs its small inputs on the calling thread: the notes of compute() about the level of a
# call (the float64 level taken for an input that a lower level cannot hold) are notes of the small input, never of
# the call, and are not issued (a context variable: other threads and other calls issue theirs)
_SMALL_INPUT = contextvars.ContextVar('tenex_gaussian_small_input', default=False)
INITIALIZATION_VARIABLES = 8


_RUNTIME_DEVICES = set()        # the CUDA indices on which this process initialized a route (initialize_route)
_RUNTIME_CPU = []               # a route initialized on the CPU in this process (one entry)
_RUNTIME_PARTS = ('first', 'first_fp16', 'probes', 'device', 'later', 'later_fp16', 'per_sample',
                  'per_condition', 'per_sample_pooled', 'per_condition_pooled')
_SHAPE_CLASSES = {'crt': 'crt', 'crt8': 'crt', 'crt7': 'crt', 'ozaki': 'ozaki', 'ozaki4': 'ozaki', 'dgemm': 'dgemm',
                  'emulated': 'emulated', 'sgemm': 'sgemm', 'fp16': 'fp16'}


def _versions() -> tuple:
    return ('.'.join(torch.__version__.split('+')[0].split('.')[:2]),
            '.'.join(str(torch.version.cuda or '').split('.')[:2]))


def _runtime_reading(device_index: int) -> dict:
    """The reading of RUNTIME_HOST_BYTES for the PyTorch and CUDA versions of the process and the compute capability of
    CUDA device ``device_index``, else the largest value of each part over the table."""
    capability = tuple(int(v) for v in torch.cuda.get_device_capability(int(device_index)))
    found = RUNTIME_HOST_BYTES.get(_versions() + (capability,))
    if found is not None:
        return found
    largest = {part: max(reading[part] for reading in RUNTIME_HOST_BYTES.values()) for part in _RUNTIME_PARTS}
    largest['shapes'] = {path: max(reading['shapes'][path] for reading in RUNTIME_HOST_BYTES.values())
                         for path in set(_SHAPE_CLASSES.values())}
    return largest


def _cpu_runtime_reading() -> dict:
    """The reading of CPU_RUNTIME_HOST_BYTES for the PyTorch version of the process, else the largest value of each
    part over the table."""
    found = CPU_RUNTIME_HOST_BYTES.get(_versions()[0])
    if found is not None:
        return found
    return {part: max(reading[part] for reading in CPU_RUNTIME_HOST_BYTES.values()) for part in
            ('first', 'later', 'per_sample', 'per_condition', 'per_sample_pooled', 'per_condition_pooled')}


def _shape_classes(device_index: int, gemm_path, gemm_precision: str) -> set:
    """The GEMM path families whose products a call with these options can run on CUDA device ``device_index``: the
    requested path at its level (with the float64 level that a lower level takes for an input that it cannot hold),
    and for 'auto' the CRT int8 route and every path that the rule of the level takes when a probe fails."""
    name = gemm_path_name(gemm_path) if isinstance(gemm_path, str) else 'auto'
    if name != 'auto':
        return {_SHAPE_CLASSES[gaussian_te_paths.resolve_path(name, gemm_precision)]}
    classes = {'crt', 'dgemm'}
    if gemm_precision != 'float64':
        classes.add('sgemm')
    if gemm_precision == 'float16':
        classes.add('fp16')
    return classes


def shape_kernel_bytes(devices, gemm_path='auto', gemm_precision: str = 'float64') -> int:
    """The host bytes of the kernels that cuBLAS may load for the shapes of the products of a call on the CUDA devices
    ``devices`` beyond those of the initialization of its route: the largest part 'shapes' of RUNTIME_HOST_BYTES over
    the path families that the call can run (_shape_classes), for each device, read on the first one (a call that
    stays on its first GPU reads no other device)."""
    devices = [int(d) for d in devices]
    if not devices:
        return 0
    shapes = _runtime_reading(devices[0])['shapes']
    return int(len(devices) * max(shapes[c] for c in _shape_classes(devices[0], gemm_path, gemm_precision)))


def runtime_host_bound(device_index, n_time: int, n_conditions: int, fp16: bool = True, pooled: bool = False) -> int:
    """An upper bound of the host memory that the initialization of a route takes on CUDA device ``device_index``
    (RUNTIME_HOST_BYTES), or on the CPU when it is None (CPU_RUNTIME_HOST_BYTES): the first route of the process, a
    first route on a further GPU (with a later route) or a later route, with its small inputs at ``n_time`` samples
    and ``n_conditions`` conditions, and the probes of the GEMM paths when the device has none in the process or in
    a fresh probe file (gaussian_te_paths.probes_cached). ``fp16``: the route may take the fp16 path (gemm_path
    'fp16', or 'auto' at the float16 level). ``pooled``: the exact filter of the small inputs adds the pooled group
    (_initialization_pooled), whose samples take the slopes per_sample_pooled and per_condition_pooled."""
    if device_index is None:
        reading = _cpu_runtime_reading()
        base = reading['later'] if _RUNTIME_CPU else reading['first']
    else:
        reading = _runtime_reading(device_index)
        index = int(device_index)
        later = reading['later_fp16' if fp16 else 'later']
        if not _RUNTIME_DEVICES:
            base = reading['first_fp16' if fp16 else 'first']
        elif index not in _RUNTIME_DEVICES:
            base = reading['device'] + later
        else:
            base = later
        if not gaussian_te_paths.probes_cached(index):
            base += reading['probes']                  # (the probes of the GEMM paths run in this route)
    per_sample, per_condition = ((reading['per_sample_pooled'], reading['per_condition_pooled']) if pooled else
                                 (reading['per_sample'], reading['per_condition']))
    extra = max(0, int(n_time) - RUNTIME_SAMPLES) * (per_sample + per_condition * int(n_conditions))
    return int(base + extra)


def check_runtime_room(device_index, n_time: int, n_conditions: int, fp16: bool = True, pooled: bool = False) -> None:
    """A MemoryRefusal (a ValueError) before the initialization of a route on CUDA device ``device_index`` (on the CPU
    when it is None) when the available host memory (tenex._memory_plan.host_room; no check when it is unknown) does
    not hold its runtime (runtime_host_bound), after the page-locked pieces that the process keeps for later calls
    went back to the system. The runtime cannot be split, so a host that does not hold it gets this refusal before
    any work instead of an end of the process in the step."""
    from tenex._memory_plan import host_room
    need = runtime_host_bound(device_index, n_time, n_conditions, fp16, pooled)
    room = host_room()
    if room is None or need <= room:
        return
    release_host_pieces()
    from tenex.inference.surrogate_testing import _release_free_heap
    _release_free_heap()
    room = host_room()
    if room is None or need <= room:
        return
    from tenex._memory_plan import refusal
    where = 'the CPU' if device_index is None else f"GPU {int(device_index)}"
    detail = (" (its extensions and the small inputs of its initialization)" if device_index is None else
              " (its CUDA context and the kernels of PyTorch, cuBLAS and TENEX that the first call of the route "
              "loads, with the small inputs of its initialization)")
    raise refusal(f"the runtime of the Gaussian TE on {where}", need, int(room), 'the host', memory='host',
                  detail=detail)


def _initialization_conditions(history: int, n_conditions: int) -> int:
    """The conditions of the small input: none without conditions, else as few as keep the pair kernels of the call
    (a conditioning set of history + 2 conditions within MAX_CONDITIONING_FAST values, or above it), at most two in
    the first class and at most n_conditions."""
    n_conditions, history = int(n_conditions), int(history)
    if n_conditions == 0:
        return 0
    if history + 2 * n_conditions <= MAX_CONDITIONING_FAST:
        return min(n_conditions, 2)
    return min(n_conditions, max(1, (MAX_CONDITIONING_FAST - history) // 2 + 1))


def _initialization_pooled(n_time: int, starts: np.ndarray, small_conditions: int, tau: int, history: int,
                           history_step: int, lags: tuple, segment_standardize: bool) -> bool:
    """Whether the exact filter of the small inputs adds the pooled group in F_(p^2): several standardized segments
    of the call and none with the m = 2 + history + 2 small_conditions + len(lags) samples of its columns after the
    lead and tau (gaussian_te_degenerate.pooled_needed, as find tests it)."""
    from tenex import gaussian_te_degenerate
    starts = np.asarray(starts, dtype=np.int64)
    if not segment_standardize or len(starts) <= 1:
        return False
    lags = tuple(int(v) for v in lags)
    m = 2 + int(history) + 2 * int(small_conditions) + len(lags)
    lead = max((int(history) - 1) * int(history_step), max(lags))
    counts = np.maximum(0, np.diff(np.append(starts, int(n_time))) - lead - int(tau))
    return gaussian_te_degenerate.pooled_needed(counts, m)


def _segment_centered(values: np.ndarray, starts: np.ndarray, nonzero: np.ndarray | None = None) -> np.ndarray:
    """``values`` (rows x samples, float64) with the mean of each row within each segment of ``starts`` subtracted from
    its values at the samples of ``nonzero`` (every sample when None), so that every segment of every row has mean 0
    (the zeros elsewhere stay 0): no row has a level between its segments."""
    n_time = values.shape[1]
    ends = np.append(starts[1:], n_time)
    for a, b in zip(starts.tolist(), ends.tolist()):
        keep = np.arange(a, b) if nonzero is None else np.flatnonzero(nonzero[a:b]) + a
        if len(keep):
            values[:, keep] -= values[:, keep].mean(axis=1, keepdims=True)
    return values


def _initialization_input(n_time: int, starts: np.ndarray, n_conditions: int, dtype, sample_major: bool,
                          sparse_rows: bool, subset: bool):
    """The small input of initialize_route: INITIALIZATION_VARIABLES variables of independent standard normal values
    (every third sample 0, so that the sparse sums find nonzero runs) over the ``n_time`` samples and segment
    ``starts`` of the call, centered within each segment (so that no path below the float64 level finds a level
    between segments, segment_level_shifts, whatever the segments and their standardization), the conditions
    (centered alike), the source indices and the segment starts (None for one segment)."""
    rng = np.random.default_rng(0)
    starts = np.asarray(starts, dtype=np.int64)
    x = rng.standard_normal((INITIALIZATION_VARIABLES, n_time))
    nonzero = np.ones(n_time, dtype=bool)
    nonzero[::3] = False
    x[:, ~nonzero] = 0.0
    x = _segment_centered(x, starts, nonzero)
    conditions = _segment_centered(rng.standard_normal((n_conditions, n_time)), starts) if n_conditions else None
    small_starts = None if len(starts) < 2 else np.array(starts, dtype=np.int64)
    src = np.arange(0, INITIALIZATION_VARIABLES, 2, dtype=np.int64) if subset else \
        np.arange(INITIALIZATION_VARIABLES, dtype=np.int64)
    if sparse_rows:
        dense = x.astype(np.float32)
        nonzero_values = dense != 0
        indptr = np.concatenate([[0], np.cumsum(nonzero_values.sum(axis=1))]).astype(np.int64)
        columns = np.nonzero(nonzero_values)[1].astype(np.int32)
        return SparseRows(indptr, columns, dense[nonzero_values], dense.shape), conditions, src, small_starts
    data = np.ascontiguousarray(x.T if sample_major else x, dtype=dtype)
    return data, conditions, src, small_starts


def _initialize_filter(target: list, *, n_time: int, starts: np.ndarray, conditions, dtype, sample_major: bool,
                       tau: int, history: int, history_step: int, lags: tuple, segment_standardize: bool) -> None:
    """The exact filter of the degenerate pairs on its own small input (gaussian_te_degenerate.find, then its writes
    into host arrays and, on a GPU, into device tensors), on the device of the route (``target``: [] for the CPU, else
    [the CUDA index]): 4 variables over the samples and segment starts of the call, variable 1 constant and variable 3
    the series of variable 0 at the lag of the call (variable 3 at t + tau is variable 0 at t - lag, the first source
    lag), so that the filter finds a degenerate pair, its exact test decides it and its writes run."""
    rng = np.random.default_rng(1)
    x = _segment_centered(rng.standard_normal((4, n_time)), np.asarray(starts, dtype=np.int64))
    x[1] = 0.0
    shift = int(tau) + int(lags[0])
    x[3] = x[0]
    if 0 < shift < n_time:
        x[3, shift:] = x[0, :-shift]
    data = np.ascontiguousarray(x.T if sample_major else x, dtype=dtype)
    args = dict(data=data, conditions=conditions, starts=starts, n_time=int(n_time), tau=int(tau),
                history=int(history), history_step=int(history_step), lags=lags,
                segment_standardize=bool(segment_standardize), sample_major=bool(sample_major))
    src = np.arange(4, dtype=np.int64)
    host = (np.zeros((4, 4)), np.zeros((4, 4)), np.ones((4, 4)))
    if not target:
        found = gaussian_te_degenerate.find(src, args)
        gaussian_te_degenerate.write(host, src, found)
        return
    device = int(target[0])
    found = _find_degenerate(src, args, device, None, None, devices=[device])
    gaussian_te_degenerate.write(host, src, found)
    with torch.cuda.device(device):
        tensors = (torch.zeros((4, 4), dtype=torch.float32, device=device),
                   torch.zeros((4, 4), dtype=torch.float64, device=device),
                   torch.ones((4, 4), dtype=torch.float64, device=device))
        gaussian_te_degenerate.write(tensors, src, found)
        del tensors


@runtime_memory()
def initialize_route(devices, *, data, src, tau: int, history: int, history_step: int, lags: tuple,
                     n_conditions: int, starts, segment_standardize: bool, gemm_path: str, gemm_precision: str,
                     outputs, te_dtype: str, sparse, sample_major: bool) -> int:
    """Runs the route of a compute() call (``devices``: [] for the CPU, else the CUDA indices; ``data`` and ``src``
    the input and the sources of the call, read for their type and shape only; ``starts`` the segment starts of the
    call, None or an array) once in this process on a small input of its own at the samples of the call, then the
    exact filter on a second one, before the call checks its memory (see the comment above). Once for each device,
    sample count, segment starts and kernel-choosing options; the outputs are dropped, the caching allocator of each
    device is emptied and the freed host memory of the C library goes back to the system, so that the checks see the
    memory that the runtime keeps and nothing more. Before the first small input of a device (or of the CPU) the room
    for its runtime is checked (check_runtime_room). Nothing of the small inputs reaches the caller: their notes are
    not issued (_SMALL_INPUT), and an error of them leaves the route uninitialized (a later call runs the small inputs
    again). Returns the host bytes of the runtimes that stay uninitialized after an error of a small input
    (runtime_host_bound of each such device), which the plans of the call count (0 when every route is
    initialized)."""
    from tenex._log import verbose_mode
    from tenex.inference.surrogate_testing import _release_free_heap
    sparse_rows = isinstance(data, SparseRows)
    dtype = 'float64' if sparse_rows else ('float32' if np.dtype(getattr(data, 'dtype', np.float64)) == np.float32
                                           else 'float64')
    n_vars = int(np.shape(data)[1 if sample_major else 0])
    n_time = int(np.shape(data)[0 if sample_major else 1])
    subset = len(src) < n_vars
    call_starts = segment_starts(starts, n_time)
    small_conditions = _initialization_conditions(history, n_conditions)
    lags = tuple(int(v) for v in lags)
    want = tuple(sorted(set(outputs)))
    sums = (sparse,) if sparse != 'auto' or not devices else (True, False)
    targets = [[]] if not devices else [[int(d)] for d in devices]

    def key_of(target, sparse_sums):
        return (tuple(target), dtype, sparse_rows, bool(sample_major), subset, n_time, call_starts.tobytes(),
                small_conditions, bool(segment_standardize), int(tau), int(history), int(history_step), lags, want,
                te_dtype, (gemm_path, gemm_precision, sparse_sums) if target else None)
    fp16 = gemm_path_name(gemm_path) == 'fp16' or (gemm_path_name(gemm_path) == 'auto' and gemm_precision == 'float16')
    pooled = _initialization_pooled(n_time, call_starts, small_conditions, tau, history, history_step, lags,
                                    segment_standardize)
    uninitialized = 0
    for target in targets:
        device = int(target[0]) if target else None
        bound = None
        if any(key_of(target, sparse_sums) not in _INITIALIZED_ROUTES for sparse_sums in sums):
            # the runtime of the route on this device, before any of it is loaded (RUNTIME_HOST_BYTES)
            bound = runtime_host_bound(device, n_time, small_conditions, fp16, pooled)
            check_runtime_room(device, n_time, small_conditions, fp16, pooled)
        failed = False
        for sparse_sums in sums:
            key = key_of(target, sparse_sums)
            with _INITIALIZE_LOCK:
                if key in _INITIALIZED_ROUTES:
                    continue
                # (a call of the route below comes through here again with the same key: it is marked first)
                _INITIALIZED_ROUTES.add(key)
                x, conditions, small_src, small_starts = _initialization_input(
                    n_time, call_starts, small_conditions, dtype, sample_major, sparse_rows, subset)

                def route():
                    out = compute(x, small_src, torch.device('cpu') if not target else target, tau=int(tau),
                                  history=int(history), conditions=conditions, segments=small_starts,
                                  segment_standardize=bool(segment_standardize),
                                  gemm_path=gemm_path if target else 'auto',
                                  gemm_precision=gemm_precision if target else 'float64',
                                  sample_major=bool(sample_major) and not sparse_rows,
                                  history_step=int(history_step), source_lags=lags, outputs=want,
                                  te_dtype=te_dtype, sparse=sparse_sums if target else 'auto')
                    del out

                def exact_filter():
                    _initialize_filter(target, n_time=n_time, starts=call_starts, conditions=conditions,
                                       dtype=np.float32 if dtype == 'float32' or sparse_rows else np.float64,
                                       sample_major=bool(sample_major) and not sparse_rows, tau=tau,
                                       history=history, history_step=history_step, lags=lags,
                                       segment_standardize=segment_standardize)
                token = _SMALL_INPUT.set(True)
                try:
                    with verbose_mode(False):
                        for step in (route, exact_filter) if sparse_sums is sums[-1] else (route,):
                            try:
                                step()
                            except Exception:   # noqa: BLE001 (an error of a small input is not the call's)
                                # the route stays uninitialized: a later call runs its small inputs again, and the
                                # plans of this call count the bound of its runtime
                                _INITIALIZED_ROUTES.discard(key)
                                failed = True
                                break
                finally:
                    _SMALL_INPUT.reset(token)
                    if key in _INITIALIZED_ROUTES:
                        if target:
                            _RUNTIME_DEVICES.add(int(target[0]))
                        elif not _RUNTIME_CPU:
                            _RUNTIME_CPU.append(True)
                    if target:
                        with torch.cuda.device(int(target[0])):
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                        release_host_pieces()       # (the page-locked pieces of the small input: a cache)
                    _release_free_heap()
        if failed and bound is not None:
            uninitialized += int(bound)
    return int(uninitialized)


_BEFORE_WORK = threading.local()


@contextlib.contextmanager
def before_work(check):
    """Runs ``check(resident, kernels)`` in the engine call of the Gaussian TE that starts in this block on this
    thread, after the route is initialized (initialize_route) and before the host checks, the outputs and the work of
    the call (``resident``: whether its outputs stay on the device; ``kernels``: the host bytes of the kernels that
    the call may still load, shape_kernel_bytes and the runtime of a route left uninitialized). A pipeline checks the
    plan of its selection there, so that the check reads the memory that the runtime of the estimator keeps as taken.
    Yields a dict whose 'ran' tells whether the check ran."""
    state = {'check': check, 'ran': False}
    stack = getattr(_BEFORE_WORK, 'stack', None)
    if stack is None:
        stack = _BEFORE_WORK.stack = []
    stack.append(state)
    try:
        yield state
    finally:
        stack.remove(state)


def run_before_work(resident: bool, kernels: int = 0) -> None:
    """The check of before_work of this thread, once (see there)."""
    stack = getattr(_BEFORE_WORK, 'stack', None)
    if stack and not stack[-1]['ran']:
        stack[-1]['ran'] = True
        stack[-1]['check'](bool(resident), int(kernels))


def check_arguments(shape, source_index, *, tau=1, history=1, conditions=None, segments=None,
                    segment_standardize=True, gemm_path='auto', n_gpus=None, split='auto', target_tile=None,
                    sample_major=False, history_step=1, source_lags=None, gemm_precision='float64', outputs=OUTPUTS,
                    te_dtype='float64', sparse='auto', gpu=True, host_checks=True) -> dict:
    """Every check of the arguments of compute(), in its order and with its exceptions, from the shape of the data
    (shape: (n_vars, T), or (T, n_vars) when sample_major) and the arguments alone: no read of the values and no
    device work, so a caller that checks first (the engine) makes no CUDA context for a refused call. gpu: the call
    runs on a GPU (target_tile is read there only). host_checks: also the check of the host bound of the p-value step
    on a GPU (check_analytic_host), which reads the available memory; the engine checks the arguments without it,
    initializes the route (initialize_route) and then checks the host. Returns the resolved values (tau, history,
    history_step, lags, lead, want, requested_path, gemm_path, mode, split, n_gpus, n_time, src, starts,
    n_conditions)."""
    for name, value in (('tau', tau), ('history', history), ('history_step', history_step)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
    # Python integers from here on (a NumPy integer type would carry its range into the sizes of the call)
    tau, history, history_step = int(tau), int(history), int(history_step)
    if history_step < 1:
        raise ValueError(f"history_step must be >= 1; got {history_step}")
    lags = source_lag_tuple(source_lags)
    lead = plan_lead(history, history_step, lags)
    want = output_flags(outputs)
    if te_dtype not in ('float64', 'float32'):
        raise ValueError(f"te_dtype must be 'float64' or 'float32'; got {te_dtype!r}")
    if not isinstance(segment_standardize, (bool, np.bool_)):
        raise TypeError("segment_standardize must be True or False")
    if gemm_precision not in gaussian_te_paths.PRECISIONS:
        raise ValueError(f"gemm_precision must be one of {gaussian_te_paths.PRECISIONS}; got {gemm_precision!r}")
    gemm_path = gemm_path_name(gemm_path)
    requested_path = gemm_path
    mode = sparse_mode(sparse)
    gemm_path = gaussian_te_paths.resolve_path(gemm_path, gemm_precision)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}; got {split!r}")
    if n_gpus is not None and (isinstance(n_gpus, bool) or not isinstance(n_gpus, (int, np.integer)) or n_gpus < 1):
        raise ValueError("n_gpus must be a positive integer or None")
    n_gpus = None if n_gpus is None else int(n_gpus)
    if len(shape) != 2:
        raise ValueError(f"data must be 2-D; got shape {tuple(shape)}")
    n_time = int(shape[0 if sample_major else 1])
    if np.size(source_index) and np.asarray(source_index).dtype.kind not in 'iu':
        raise TypeError(f"source_index must hold integers; got {np.asarray(source_index).dtype}")
    src = np.ascontiguousarray(source_index, dtype=np.int64)
    starts = segment_starts(segments, n_time)
    n_conditions = condition_count(conditions, n_time)
    if n_conditions and not np.isfinite(np.asarray(conditions, dtype=np.float64)).all():
        raise ValueError("conditions contain NaN or infinite values")
    check_problem(src, int(shape[1 if sample_major else 0]), tau, history, n_conditions, len(lags), starts, n_time,
                  lead)
    if gpu and target_tile is not None and (isinstance(target_tile, bool) or
                                            not isinstance(target_tile, (int, np.integer)) or target_tile < TILE
                                            or target_tile % TILE):
        raise ValueError(f"batch_targets (the targets of a target tile) must be a positive multiple of {TILE}; "
                         f"got {target_tile!r}")
    if gpu and want[2] and host_checks:
        # the host bound of the p-value step on a GPU, before any work
        check_analytic_host(starts, n_time, tau, lead, lags, n_conditions > 0)
    return dict(tau=tau, history=history, history_step=history_step, lags=lags, lead=lead, want=want,
                requested_path=requested_path, gemm_path=gemm_path, mode=mode, split=split, n_gpus=n_gpus,
                n_time=n_time, src=src, starts=starts, n_conditions=n_conditions)


class _ExactRows:
    """Compressed gene rows (tenex.native.SparseRows) read as the dense (n, T) float32 array of their values, a few
    rows at a time: rows[i] (an int, negative from the end) is the (T,) row of variable i, rows[index] (an int
    array, a list of ints, a bool mask or a slice) the (k, T) rows in that order, C-contiguous float32 with zeros
    where a row has no entry, the bits of the same rows of the dense array; shape, ndim, dtype, size and len() are
    those of the dense array. Only these row reads are served (no column index, no assignment), so no dense copy of
    the whole input is ever made."""

    __slots__ = ('rows', 'shape', 'ndim', 'dtype', 'size')

    def __init__(self, rows):
        self.rows = rows
        self.shape = (int(rows.shape[0]), int(rows.shape[1]))
        self.ndim = 2
        self.dtype = np.dtype(rows.values.dtype)
        self.size = self.shape[0] * self.shape[1]

    def __len__(self) -> int:
        return self.shape[0]

    def _dense(self, index: np.ndarray) -> np.ndarray:
        out = np.zeros((len(index), self.shape[1]), dtype=self.dtype)
        ptr, cols, values = self.rows.indptr, self.rows.indices, self.rows.values
        for r, v in enumerate(index.tolist()):
            a, b = int(ptr[v]), int(ptr[v + 1])
            out[r, cols[a:b]] = values[a:b]
        return out

    def __getitem__(self, key):
        if isinstance(key, tuple):
            raise TypeError("the exact filter reads whole rows of compressed gene rows: give one row index, an "
                            "index array or a slice, not a tuple of indices")
        if isinstance(key, (int, np.integer)):
            return self._dense(np.arange(self.shape[0])[[key]])[0]
        return self._dense(np.arange(self.shape[0])[key].reshape(-1))


def exact_data(data):
    """The input as the exact filter of the pairs with |r| = 1 reads it (gaussian_te_degenerate.find and Checker):
    a dense array as it is, and compressed gene rows (tenex.native.SparseRows, sample_major False) as rows made from
    their entries when they are read (_ExactRows), never a dense copy of the whole input."""
    from tenex.native import SparseRows
    return _ExactRows(data) if isinstance(data, SparseRows) else data


def _in_call_stage(fn):
    """compute() inside the stage of the launch reserve of its kernels (launch_stage, _call_groups) when it runs on a
    GPU."""
    import functools

    @functools.wraps(fn)
    def call(data, source_index, device, *args, **options):
        on_cpu = (isinstance(device, torch.device) and device.type == 'cpu') or \
            (isinstance(device, (list, tuple, np.ndarray)) and len(device) == 0)
        if on_cpu:
            return fn(data, source_index, device, *args, **options)
        with launch_stage(_module(True), _call_groups(options)):
            return fn(data, source_index, device, *args, **options)
    return call


# The targets of one block of the work space of the CPU compute (their series and their moments with the sources) when
# the host holds them; fewer when it does not (cpu_host_plan). Each target reads only its own rows, so the block
# changes no value.
CPU_TARGET_BLOCK = 256


def cpu_host_plan(shape, dtype, *, sample_major: bool, sparse_rows: bool, n_sources: int, n_conditions: int,
                  starts, tau: int, history: int, history_step: int, lags: tuple, lead: int, want: tuple,
                  segment_standardize: bool, te_dtype: str, out=None, threads: int | None = None,
                  materialized: int = 0, runtime: int = 0) -> dict:
    """The host memory that the CPU route of compute() needs, before any work: 'need' (target block -> bytes), 'least'
    (the need with blocks of one target: the least requirement of the call) and the parts. It is not a bound of the
    peak of a call on a host with more room: the later steps (the exact filter, the analytic p-values and the
    heavy-tail rule) size their blocks to the memory available when they start, so their blocks grow with the room
    and the peak can exceed need(block), while it stays within the memory that was available. The route holds
      - the float64 copy of the input (unless it is already float64, C-contiguous and by variable) and at most two
        float64 copies of read_values (values scaled into range, then centered within segments), the same for the
        conditions
      - in the native compute: its own float64 copy of the values and conditions, the source rows S (source rows x
        samples), the conditions at the two times (2 c x samples), their moments, the three float64 outputs
        (sources x variables each) and the work space of one block of targets (their series, own lags, conditions and
        moments with every source row; with segment_standardize=False the series of one target for each thread)
      - then the outputs with the given out arrays (or the float32 copy of the TE) and the least blocks of the steps
        that plan their own blocks against the memory left (the exact filter of the degenerate pairs, the analytic
        p-values, the heavy-tail rule with its bound over log bins of the factors)
      - at the end the given out arrays with ``materialized`` bytes: the (n, n) host arrays that a call with sources
        makes of their rows on first access (the engine passes them)
      - throughout, ``runtime`` bytes: a runtime that the call may still load (initialize_route).
    The steps after the compute plan their blocks against the memory then available, so the call needs this plan
    with blocks of one target at least; blocks change no value."""
    n_vars, n_time = (int(shape[1]), int(shape[0])) if sample_major else (int(shape[0]), int(shape[1]))
    s, m, k, l = int(n_sources), int(n_conditions), int(history), len(lags)
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.append(starts[1:], n_time)
    counts = np.maximum(0, ends - starts - int(lead) - int(tau))
    N = int(counts.sum())
    nv, mc = s * l, 2 * m
    q = k + mc
    X, C = 8 * n_vars * n_time, 8 * m * n_time
    as_is = (not sparse_rows and not sample_major and np.dtype(dtype) == np.float64)
    copies = (0 if as_is else X) + 2 * X + 2 * C
    fixed = X + C + 8 * nv * N + 8 * max(mc, 1) * N + 8 * (mc * mc + nv * mc + 2 * nv + s * l * l + max(mc, 1))
    outputs = 24 * s * n_vars
    given = 0 if out is None else sum(int(np.asarray(a).nbytes) for a in out if a is not None)
    # mapped outputs (storage="mmap"): the native output buffers and any dtype conversion live in mapped files; the
    # compute writes them a part of the sources at a time, whose dirty pages count until it flushes them (at least
    # one source row of the three float64 outputs)
    dirty = 0
    if mapped_outputs(out):
        outputs = given = 0
        dirty = 24 * n_vars
    te32 = 4 * s * n_vars if out is None and te_dtype == 'float32' else 0
    threads = int(torch.get_num_threads() if threads is None else threads)

    def work(block: int) -> int:
        if not segment_standardize:
            return threads * 8 * N * (2 + q + l) + threads * 8 * q
        return 8 * (1 + k) * int(block) * (N + nv + max(mc, 1) + 1)

    from tenex import gaussian_te_degenerate
    # (the pooled group of the filter when no standardized segment holds the m = q + l samples of its columns)
    filter_lags = tuple(int(v) for v in lags)
    filter_m = 2 + int(k) + 2 * int(m) + len(filter_lags)
    filter_lead = max((int(k) - 1) * int(history_step), max(filter_lags))
    starts_ = np.asarray(starts, dtype=np.int64)
    counts = np.maximum(0, np.diff(np.append(starts_, int(n_time))) - filter_lead - int(tau))
    pooled = bool(segment_standardize) and len(starts_) > 1 and gaussian_te_degenerate.pooled_needed(counts, filter_m)
    filter_least = gaussian_te_degenerate.least_filter_bytes(s, n_vars, n_time, len(starts), k, history_step, tau, lags,
                                                             m, segment_standardize,
                                                             8 if np.dtype(dtype) == np.float64 or sparse_rows else 4,
                                                             pooled=pooled)
    analytic_least = heavy = 0
    if want[2]:
        analytic_least = analytic_host_need(starts, n_time, tau, lead, lags, m > 0)
        # the bound of the heavy-tail rule with a block of one row (heavy_tail_least)
        heavy = heavy_tail_least(n_vars, s)
    steps = max(filter_least, analytic_least, heavy, 17 * n_vars)

    def need(block: int) -> int:
        compute_stage = fixed + outputs + given + dirty + work(block)
        after = outputs + given + te32 + steps
        return int(max(copies + max(compute_stage, after), given + int(materialized)) + int(runtime))

    return dict(need=need, least=need(1), copies=copies, fixed=fixed, outputs=outputs, given=given, te32=te32,
                steps=steps, samples=N, materialized=int(materialized), runtime=int(runtime), work=work, dirty=dirty)


def heavy_tail_least(n_vars: int, n_sources: int) -> int:
    """The host bytes of the heavy-tail rule with its least block (its bound with blocks of one row): the bound
    (heavy_tail_bound) holds B x B float64 cells of the pairs, the largest and the smallest index and their transient
    products (33 bytes a cell, B = HEAVY_TAIL_BINS), then for every cell that holds a pair (at most min(B^2, sources x
    variables)) the kept values, their order, the reordered copies and the terms of the Poisson excess and its sum
    (120 bytes a cell); a block of one row of the rule (heavy_tail_blocks) holds 9 bytes a pair and the copy of the
    p-values of the row."""
    cells = int(HEAVY_TAIL_BINS) ** 2
    return 33 * cells + 120 * min(cells, int(n_sources) * int(n_vars)) + 17 * int(n_vars)


def gpu_host_plan(shape, dtype, *, sample_major: bool, sparse_rows: bool, contiguous: bool, n_sources: int,
                  n_conditions: int, starts, tau: int, lead: int, lags: tuple, want: tuple, outputs: int = 0,
                  host_writes: bool = True, n_devices: int = 1, kernels: int = 0) -> dict:
    """The host memory that the GPU routes of compute() need beyond the runtime of the route (initialize_route), before
    any work: 'need' (bytes, the least requirement of the call) and its parts. The steps of a call plan their blocks,
    pieces and waves against the memory available when they start, so the call needs at least
      - the float32 or float64 copy of an input that is neither of these types nor C-contiguous (compressed gene rows
        are read in blocks of rows), and the float64 copies of the conditions (three at most: as given, read by the
        exact filter, scaled)
      - ``outputs``: the host bytes of the outputs that the call makes (0 for outputs on the device or given)
      - ``kernels``: the kernels that cuBLAS may load for the shapes of the products of the call (shape_kernel_bytes)
      - then the largest of the least parts of its steps: the dense step holds two page-locked staging pieces of one
        row or sample row of a step on each GPU and, when blocks go to host outputs through pieces (``host_writes``:
        blocks above RESULT_INLINE_BYTES, or several GPUs), one page-locked result piece (RESULT_COPY_BYTES / 2, or a
        row when it is wider); the exact filter of the degenerate pairs holds the host copy of one row of a block with
        the rows of its conditions and the row of the exact test of a target; the analytic p-values hold their smallest
        blocks (analytic_host_need); the heavy-tail rule holds its bound with blocks of one row (heavy_tail_least).
    The plan reads the shape and the arguments only; blocks change no value."""
    n_vars, n_time = (int(shape[1]), int(shape[0])) if sample_major else (int(shape[0]), int(shape[1]))
    s, m = int(n_sources), int(n_conditions)
    itemsize = 4 if np.dtype(dtype) == np.float32 else 8
    as_is = sparse_rows or (np.dtype(dtype) in (np.float32, np.float64) and bool(contiguous))
    copies = (0 if as_is else itemsize * n_vars * n_time) + 3 * 8 * m * n_time
    unit = 8 * max(n_time, n_vars)                          # a row or a sample row of a step, float64 at most
    dense = 2 * max(1, int(n_devices)) * unit
    if host_writes:
        dense += max(int(RESULT_COPY_BYTES) // 2, 8 * n_vars)
    exact_filter = 8 * (2 + m) * n_time
    analytic = heavy = 0
    if want[2]:
        analytic = analytic_host_need(starts, n_time, tau, lead, lags, m > 0)
        heavy = heavy_tail_least(n_vars, s)
    steps = max(dense, exact_filter, analytic, heavy)
    need = copies + int(outputs) + int(kernels) + steps
    return dict(need=int(need), copies=int(copies), outputs=int(outputs), kernels=int(kernels), dense=int(dense),
                exact_filter=int(exact_filter), analytic=int(analytic), heavy=int(heavy), steps=int(steps))


def check_gpu_host(plan: dict, what: str) -> None:
    """A MemoryRefusal (a ValueError) before any work when the available host memory (tenex._memory_plan.host_room;
    no check when it is unknown) does not hold the plan of a GPU route (gpu_host_plan), after the page-locked pieces
    that the process keeps for later calls went back to the system (release_host_pieces: a cache). The small inputs
    of the initialization of a route are not checked: the bound of the runtime of the route counts them, and its
    check ran before them (check_runtime_room)."""
    from tenex._memory_plan import host_room
    if _SMALL_INPUT.get():
        return
    room = host_room()
    if room is None or plan['need'] <= room:
        return
    release_host_pieces()
    from tenex.inference.surrogate_testing import _release_free_heap
    _release_free_heap()
    room = host_room()
    if room is None or plan['need'] <= room:
        return
    from tenex._memory_plan import refusal
    raise refusal(what, plan['need'], int(room), 'the host', memory='host',
                  detail=" (the copies of the input, the host outputs and the least blocks of the steps: the page-"
                         "locked staging and result pieces, the exact filter, the analytic p-values and the heavy-tail "
                         "rule)")


def cpu_target_block(plan: dict, n_vars: int, what: str) -> int:
    """The target block of the CPU compute: CPU_TARGET_BLOCK (at most the variables) when the available host memory
    (tenex._memory_plan.host_room) holds the plan with it, else the largest block that it holds; a MemoryRefusal
    (ValueError) before any work when it does not hold blocks of one target. The small inputs of the initialization
    of a route take CPU_TARGET_BLOCK unchecked (the bound of the runtime counts them: check_runtime_room)."""
    from tenex._memory_plan import host_room
    top = max(1, min(int(CPU_TARGET_BLOCK), int(n_vars)))
    if _SMALL_INPUT.get():
        return top
    room = host_room()
    if room is None or plan['need'](top) <= room:
        return top
    if plan['least'] > room:
        from tenex._memory_plan import refusal
        raise refusal(what, plan['least'], int(room), 'the host', memory='host',
                      detail=" (the copies of the input, the native work space of one target, the float64 outputs "
                             "and the least blocks of the later steps)")
    low, high = 1, top
    while low < high:
        middle = (low + high + 1) // 2
        if plan['need'](middle) <= room:
            low = middle
        else:
            high = middle - 1
    return low


_RESERVING = threading.local()


def _reserving_runtime(fn):
    """compute() with the kernels that cuBLAS may load for the shapes of its products and a runtime that it may still
    load (its argument runtime) counted as pending host memory while a GPU call runs (pending_host): the staging and
    result pieces and the blocks of rows that the call sizes against the available memory (call_host_room) leave
    those bytes free, as its host plan counts them (gpu_host_plan). Once for a call (not again in the call at the
    float64 level that a call of a lower level makes)."""
    import functools

    @functools.wraps(fn)
    def call(data, source_index, device, *args, **options):
        on_cpu = (isinstance(device, torch.device) and device.type == 'cpu') or \
            (isinstance(device, (list, tuple, np.ndarray)) and len(device) == 0)
        if on_cpu or getattr(_RESERVING, 'on', False):
            return fn(data, source_index, device, *args, **options)
        try:
            devices = [_cuda_index(device)] if isinstance(device, torch.device) else [int(d) for d in device]
            size = shape_kernel_bytes(devices, options.get('gemm_path', 'auto'),
                                      options.get('gemm_precision', 'float64')) + int(options.get('runtime', 0))
        except (TypeError, ValueError, RuntimeError, KeyError):
            size = 0                        # (arguments that compute refuses: no work, nothing to reserve)
        _RESERVING.on = True
        try:
            with pending_host(size):
                return fn(data, source_index, device, *args, **options)
        finally:
            _RESERVING.on = False
    return call


@default_host_arithmetic(pool=device_on_host(2))
@scoped
@_in_call_stage
@counts_call_code
@_reserving_runtime
def compute(data: np.ndarray, source_index: np.ndarray, device, *, tau: int = 1, history: int = 1,
            conditions: np.ndarray | None = None, segments=None, segment_standardize: bool = True,
            gemm_path: str = 'auto', n_gpus: int | None = None, split: str = 'auto', max_gpu_memory=None,
            target_tile: int | None = None, out=None, out_rows=None, profile: bool = False,
            sample_major: bool = False, history_step: int = 1, source_lags=None,
            gemm_precision: str = 'float64', outputs=OUTPUTS, te_dtype: str = 'float64', sparse='auto',
            materialized: int = 0, runtime: int = 0,
            check_values: bool = True, metal: bool = False, apple_group=()) -> dict:
    """Gaussian TE of every (source, target) pair.

    data          (n_vars, T) array, or (T, n_vars) when sample_major (each sample a row, as in a cells x genes
                  matrix; the GPU path reads it in place, chunk by chunk), or a tenex.native.SparseRows of the
                  variables by row (compressed rows, sample_major False: every route reads them without a dense copy
                  of the whole input and gives the bits of the dense array of the same values); conditions are
                  (n_conditions, T) in all cases. source_index (n_sources,) indices of the source variables.
    device        a torch.device, or a list of CUDA device indices (the GPU count among them and the split are chosen
                  automatically unless n_gpus or split is given; an empty list means the CPU).
    gemm_path     'auto' (default), 'int8' (the CRT int8 path,
                  'crt'), 'int8_slices' (the int8 slices, 'ozaki'), 'fp64' ('dgemm'), 'fp64_emulated' ('emulated'),
                  'fp32' ('sgemm', float32 and float16 levels only) or 'fp16' (float16 level only), case-insensitive:
                  the GEMM path of the source x target products on the GPU; the int8 paths take the moduli or
                  slices of the level. 'auto' takes the CRT int8 route of the level (16, 8 or 7 moduli) wherever int8
                  tensor cores exist (gaussian_te_paths.table_path): a rule of the GPU model and the level, never of
                  a measured rate or the load, with exact sums and the same bits on every GPU.
    split         'auto' (default), 'blocks' (target / source blocks over the GPUs) or 'samples'
                  (chunks of samples over the GPUs).
    gemm_precision  'float64' (default), 'float32' or 'float16': the accuracy level of the source x target products
                  on the GPU (z-scores and every other moment stay float64). 'float32' runs the CRT int8 path with 8
                  moduli (about 2e-8 of the correctly rounded products), 'float16' with 7 moduli (about 1e-6), both
                  bit-identical on every int8 GPU, where int8 tensor cores pass the probe (SGEMM, or FP16 tensor
                  cores at float16, elsewhere); 'auto' never lowers the level. Below float64 a call of at least
                  DATA_CHECK_MIN_WORK source rows x variables x samples first runs the chosen path and the float64
                  CRT path on a fixed sample of its own data and raises when they differ by more than
                  gaussian_te_paths.DATA_CHECK_LIMIT (path_choice['data_check'] holds the measured error). A pair
                  below the residual or coupling share of the path (LEVEL_SHARES, LEVEL_COUPLINGS) and, with
                  segment_standardize=False, levels between segments (segment_level_shifts) take the call to the
                  float64 level with a UserWarning (path_choice['requested_precision'] and ['precision_note']). A
                  path of the lower levels only raises a ValueError there.
    target_tile   targets of a target tile, a multiple of 64 (default: default_tile, from the number of targets).
                  The Ozaki path gives the same bits for any tile; on the DGEMM and emulated paths another tile
                  changes the GEMM shapes and can change the last bits.
    max_gpu_memory  bytes (or a string such as '4G') a call may use on each GPU, besides the free-memory bound
                  (None, the default: the free-memory bound alone).
    history_step  steps between the own lags of the target: x(t), x(t - d), ..., x(t - (history - 1) d).
    source_lags   lags of the source in steps before t, entered jointly as one block (None: (0,), y(t) alone); with
                  l > 1 lags the partial correlation output holds the multiple partial correlation R of the block and
                  the p-value has l degrees of freedom (fewer when lags are degenerate).
    out, out_rows optional (te, partial correlation, p-value) arrays (n_rows x n_vars) that receive source i in row
                  out_rows[i] (None for an output that is not wanted); otherwise new n_sources x n_vars float64 arrays
                  for the requested outputs.
    outputs       the outputs to return, a subset of ('te', 'partial_correlation', 'p_values') with 'te' (default all);
                  the others are None, never computed on the device and never copied to the host.
    sparse        'auto' (default), True or False, whatever the gemm_path: with 'auto' the sources whose products
                  touch few nonzero samples (the rule of SPARSE_RHO, which reads only the data and gemm_precision)
                  are summed over their nonzero samples (a different float64 summation order than the GEMM paths,
                  the same bits on every GPU); True sums every source so, False none.
    check_values  True (default): data with a NaN or infinite value raise a ValueError before any work (one
                  multithreaded pass over the data, _all_finite). The engine checks its data once when it is made
                  and passes False.
    te_dtype      'float64' (default) or 'float32': the TE output (rounded once to float32 on the device; with
                  outputs=('te',) a pair takes 4 bytes on the host instead of 24 for three float64 outputs). Given out
                  arrays set their own types (a float32 TE array is written in float32).
    materialized  host bytes that the caller makes from the outputs at the end (the (n, n) arrays of a call with
                  sources on the CPU), counted in the host plan of the CPU route (cpu_host_plan); 0 by default.
    runtime       host bytes of a runtime that the call may still load (the bound of a route that its initialization
                  left uninitialized, initialize_route), counted in the host plans; 0 by default.
    The p-value tests the partial correlation (R for several source lags) against the t law (F law) at the effective
    number of samples of the pair, N / f with f the Bartlett factor of the residual of the target future and the
    source series given the conditions, with the Satterthwaite degrees of freedom of f (analytic_p_values,
    docs/compute.md "Analytic p-values"); at least SMALLEST_P_VALUE. The law holds in the far tail while the index
    tail_factor(source) x tail_factor(target) / samples is small (with conditions the factors of the series given
    the conditions, heavy_tail_factors): a pair above heavy_tail_bound (at the FDR HEAVY_TAIL_FDR over the pairs of
    the call) gets p = 1, the same rule on the CPU and on every GPU route.
    Returns te_bits, partial_correlation, p_value, n_samples, pairs_above_bound (the count of the pairs whose p-value
    is 1 by that rule, None without the p-value output) and, on the GPU, kernel (path, GPU count and split) and the
    path choice.
    """
    _start_call(np.size(source_index), np.shape(data)[1 if sample_major else 0] if len(np.shape(data)) == 2 else 0)
    if isinstance(device, torch.device):
        devices = [] if device.type == 'cpu' else [_cuda_index(device)]
    else:
        devices = [int(d) for d in device]
    sparse_rows = isinstance(data, SparseRows)          # compressed rows (variables by row), read without a dense copy
    if sparse_rows and sample_major:
        raise ValueError("data as compressed rows (SparseRows) hold the variables by row: sample_major must be False")
    # the arguments as given (the call again at the float64 level, the messages)
    given = dict(conditions=conditions, gemm_path=gemm_path, split=split, target_tile=target_tile, out=out,
                 out_rows=out_rows)
    # every check of the arguments, before any work on the data or a device
    args = check_arguments(np.shape(data), source_index, tau=tau, history=history, conditions=conditions,
                           segments=segments, segment_standardize=segment_standardize, gemm_path=gemm_path,
                           n_gpus=n_gpus, split=split, target_tile=target_tile, sample_major=sample_major,
                           history_step=history_step, source_lags=source_lags, gemm_precision=gemm_precision,
                           outputs=outputs, te_dtype=te_dtype, sparse=sparse, gpu=bool(devices))
    target_block = cpu_plan = None
    if not devices:
        # the host plan of the CPU route, before any work on the data: the block of targets, or a refusal
        cpu_plan = cpu_host_plan(np.shape(data), getattr(data, 'dtype', np.float64), sample_major=sample_major,
                                 sparse_rows=sparse_rows, n_sources=len(args['src']), n_conditions=args['n_conditions'],
                                 starts=args['starts'], tau=args['tau'], history=args['history'],
                                 history_step=args['history_step'], lags=args['lags'], lead=args['lead'],
                                 want=args['want'], segment_standardize=segment_standardize, te_dtype=te_dtype,
                                 out=out, materialized=materialized, runtime=runtime)
        target_block = cpu_target_block(
            cpu_plan,
            int(np.shape(data)[1 if sample_major else 0]),
            f"the Gaussian TE on the CPU ({int(np.shape(data)[1 if sample_major else 0]):,} variables, "
            f"{len(args['src']):,} sources)")
    gpu_plan = None
    if devices:
        # the host plan of the GPU routes beside the runtime of the route, before any work on the data: the copies,
        # the outputs that the call makes and the least parts of its steps, or a refusal
        n_vars_call, rows_n, want_args = int(np.shape(data)[1 if sample_major else 0]), len(args['src']), args['want']
        if out is None:
            made = rows_n * n_vars_call * ((4 if te_dtype == 'float32' else 8) + 8 * bool(want_args[1]) +
                                           8 * bool(want_args[2]) + 8 * bool(want_args[2] and not want_args[1]))
            host_out = made
        else:
            # (given outputs exist; the buffer of the partial correlation of the p-values is made when it is not one)
            made = int(np.asarray(out[2]).nbytes) if out[2] is not None and out[1] is None and \
                not torch.is_tensor(out[2]) else 0
            host_out = made + sum(int(np.asarray(o).nbytes) for o in out if o is not None and not torch.is_tensor(o))
        gpu_plan = gpu_host_plan(np.shape(data), getattr(data, 'dtype', np.float64), sample_major=sample_major,
                                 sparse_rows=sparse_rows,
                                 contiguous=sparse_rows or bool(np.asarray(data).flags.c_contiguous),
                                 n_sources=rows_n, n_conditions=args['n_conditions'], starts=args['starts'],
                                 tau=args['tau'], lead=args['lead'], lags=args['lags'], want=want_args,
                                 outputs=made, host_writes=host_out > RESULT_INLINE_BYTES or len(devices) > 1,
                                 n_devices=len(devices),
                                 kernels=shape_kernel_bytes(devices, gemm_path, gemm_precision) + int(runtime))
        check_gpu_host(gpu_plan, f"the Gaussian TE on a GPU ({n_vars_call:,} variables, {rows_n:,} sources)")
    if check_values and not _all_finite(data):
        raise ValueError("data contains NaN or infinite values")
    # the GPUs of the call are held from the checks to its end, the memory plans, the path rates, the exact filter
    # and every native step included (one TENEX call at a time on each GPU, tenex._device_calls)
    hold_for_call(devices)
    tau, history, history_step, lags, lead, want = (args[key] for key in ('tau', 'history', 'history_step', 'lags',
                                                                          'lead', 'want'))
    requested_path, gemm_path, mode, split, n_gpus = (args[key] for key in ('requested_path', 'gemm_path', 'mode',
                                                                           'split', 'n_gpus'))
    n_time, src, starts, n_conditions = args['n_time'], args['src'], args['starts'], args['n_conditions']
    # the exact test of the pairs with |r| = 1 reads the input values and conditions as given
    exact = exact_data(data)            # compressed gene rows are read a few rows at a time
    degenerate_args = dict(data=exact, conditions=None if conditions is None else _conditions(conditions, n_time),
                           starts=starts, n_time=n_time, tau=tau, history=history, history_step=history_step,
                           lags=lags, segment_standardize=segment_standardize, sample_major=sample_major)
    if not devices:
        # (the pairs left to the bordering of minors are decided after the scores, beside what the call then holds:
        # the copies of the input, the outputs and the float32 copy of the TE of the plan, and a runtime that the
        # initialization left uninitialized; the native work space of the scores is gone by then)
        prepared = _prepare_degenerate(src, degenerate_args, None, None, None,
                                       held=cpu_plan['copies'] + cpu_plan['outputs'] + cpu_plan['given'] +
                                       cpu_plan['te32'] + cpu_plan['runtime'])
        c = degenerate_args['conditions'] if conditions is not None else _conditions(None, n_time)
        native = _module(False)
        read_major = False
        if sparse_rows:
            x = InputValues(data).rows(slice(None), np.float64)
        else:
            rows = np.asarray(data).T if sample_major else np.asarray(data)
            # Statistics accept either contiguous orientation. The Metal gather
            # can read the transposed view of sample-major float64 input.
            read_major = bool(metal and not apple_group and getattr(native, 'apple_moment_plan', False)
                              and rows.dtype == np.float64 and rows.flags.f_contiguous)
            x = rows.T if read_major else np.ascontiguousarray(rows, dtype=np.float64)
        x, c, info = read_values(x, c, starts, segment_standardize, read_major, 'float64', cpu=True)
        if read_major:
            x = x.T
        arguments = (_host_tensor(x), _host_tensor(c), torch.from_numpy(starts))
        options = (int(tau), int(history), bool(segment_standardize), int(history_step),
                   torch.tensor(lags, dtype=torch.int64), cpu_library_math(), int(target_block))
        extra = {}
        if apple_group:
            from pathlib import Path
            extra['cross_moments'] = (str(Path(__file__).resolve().parent), apple_group)
        elif metal:
            from tenex.kernels.metal_gaussian import MetalMoments
            if target_tile is not None:
                target_block = min(target_block, int(target_tile))
                options = (*options[:-1], target_block)
            if getattr(native, 'apple_moment_plan', False):
                from pathlib import Path
                room = torch.mps.recommended_max_memory() - torch.mps.current_allocated_memory()
                if max_gpu_memory is not None:
                    room = min(room, max_gpu_memory)
                samples = int(np.maximum(0, np.diff(np.append(starts, n_time)) - lead - tau).sum())
                if room < 8 * (2 * samples + 1):
                    raise ValueError("Metal Gaussian moments need room for two rows and their product")
                extra['cross_moments'] = (str(Path(__file__).resolve().parent), int(room))
            else:
                extra['cross_moments'] = MetalMoments(max_gpu_memory)
        mapped = mapped_outputs(out)
        if mapped:
            workspace = current_storage.get()
            canonical = np.array_equal(out_rows, np.arange(len(src)))
            te, pc, pv = (a if canonical and a is not None and a.dtype == np.float64
                          else workspace.array((len(src), x.shape[0]), np.float64) for a in out)
            # A write across all sources at once can dirty one page of each row for a single target: the compute
            # works through consecutive source rows, as many as the room holds as dirty pages beside the native work
            # space of its block of targets (the plan of the call)
            step = workspace.write_rows(24 * x.shape[0], len(src),
                                        held=cpu_plan['fixed'] + cpu_plan['work'](int(target_block)))
            for start in range(0, len(src), step):
                part = slice(start, start + step)
                buffers = [torch.from_numpy(a[part]) for a in (te, pc, pv)]
                n_samples = native.compute(*arguments, torch.from_numpy(src[part]), *options, buffers, **extra)[3]
                for a in (te, pc, pv):
                    a.flush()
            del buffers
        else:
            te, pc, pv, n_samples = native.compute(*arguments, torch.from_numpy(src), *options, **extra)
            te, pc, pv = (blk.numpy() for blk in (te, pc, pv))
        # pairs with |r| = 1 exactly: TE +inf, partial correlation +-1, p-value 0 (gaussian_te_degenerate)
        degenerate = gaussian_te_degenerate.find(src, degenerate_args) if prepared is None else \
            gaussian_te_degenerate.finish_find(prepared)
        gaussian_te_degenerate.write((te, pc, None), np.arange(len(src)), degenerate, p_value=False)
        above = None
        if want[2]:
            # the codes of the moments become the analytic p-values (in blocks of variables), then the heavy-tail rule
            source_factor, target_factor = analytic_step(
                info['scaled_data'], info['scaled_condition_values'], starts, segment_standardize, read_major, src,
                tau=tau, history=history, history_step=history_step, lags=lags, r_out=pc, p_out=pv,
                out_rows=np.arange(len(src)))
            gaussian_te_degenerate.write((None, None, pv), np.arange(len(src)), degenerate)
            above = limit_p_values(pv, np.arange(len(src)), src, source_factor, n_samples, target_factor)
        te, pc, pv = (blk if w else None for blk, w in zip((te, pc, pv), want))
        if te_dtype == 'float32' and not mapped:
            te = te.astype(np.float32)
        if out is not None:
            for dst, blk in zip(out, (te, pc, pv)):
                if dst is not None and blk is not None:
                    if mapped:
                        if not np.shares_memory(dst, blk):
                            workspace.copy(dst, blk, None if canonical else out_rows)
                    else:
                        dst[out_rows] = blk
            te, pc, pv = out
        return dict(te_bits=te, partial_correlation=pc, p_value=pv, n_samples=int(n_samples),
                    kernel=(('MTL-GTE-' if 'metal' in apple_group else 'TNX-GTE-') + '+'.join(apple_group)
                            if apple_group else 'MTL-GTE' if metal else 'Gaussian-CPU'),
                    source_lags=lags, pairs_above_bound=above, degenerate_pairs=len(degenerate[0]))
    if sparse_rows:
        # every route reads the values through InputValues: the staging of a call writes the rows of its steps from
        # the entries, the host steps read blocks of rows (no dense copy of the whole input)
        x = InputValues(data, False, starts)
        x.check_entries()
    else:
        x = np.asarray(data)
        if x.dtype not in (np.float32, np.float64) or not x.flags.c_contiguous:
            x = np.ascontiguousarray(x, dtype=np.float32 if x.dtype == np.float32 else np.float64)
    level_note = None
    if gemm_precision != 'float64' and not segment_standardize and len(starts) > 1:
        shifted = segment_level_shifts(x, _conditions(conditions, n_time), starts, sample_major)
        if shifted:
            # levels between segments that the lower level cannot hold: the call takes the float64 level
            try:
                level_path = gaussian_te_paths.resolve_path(requested_path, 'float64')
            except ValueError:
                raise ValueError(
                    f"gemm_path={given['gemm_path']!r} at gemm_precision={gemm_precision!r} cannot hold "
                    f"this input: with "
                    f"segment_standardize=False, {shifted} rows have a mean within a segment more than "
                    f"{LOW_LEVEL_OFFSET_SD:g} sd (within the segment) from their mean over the series, which the "
                    f"{gemm_precision} level rounds away. Use gemm_precision='float64' or segment_standardize=True."
                ) from None
            level_note = (f"{shifted} rows with segment_standardize=False have levels between segments that the "
                          f"{gemm_precision} level cannot hold: the float64 level")
            if not _SMALL_INPUT.get():
                warn(f"Gaussian TE: {level_note} is taken (gemm_precision={gemm_precision!r} requested)",
                     UserWarning)
            requested_precision, gemm_precision, gemm_path = gemm_precision, 'float64', level_path
    # the values every route reads (scaled and centered where read_values says so), the conditions with them
    x, c, info = read_values(x, _conditions(conditions, n_time), starts, segment_standardize, sample_major,
                             gemm_precision, lazy=True)
    conditions = c if c.shape[0] else None
    n_vars = x.shape[1] if sample_major else x.shape[0]
    target_tile = default_tile(n_vars) if target_tile is None else int(target_tile)
    module = _module(True)
    plan = sample_plan(starts, n_time, history, tau, lead=lead)
    shape = dict(gaussian_te_paths.problem_shape((n_vars, n_time), src, history, tau, n_conditions, plan),
                 tile=int(target_tile), sample_major=bool(sample_major))
    shape.update(ns=len(src) * len(lags), n_lags=len(lags))     # source rows: the lags of each source
    if out is None:
        out = tuple(np.empty((len(src), n_vars), dtype=np.float32 if (i == 0 and te_dtype == 'float32') else np.float64)
                    if w else None for i, w in enumerate(want))
        out_rows = np.arange(len(src))
    partial_buffer = None
    if out[2] is not None and out[1] is None:
        # the analytic p-values read the partial correlation of every pair: a buffer for it when it is not an output
        partial_buffer = torch.empty_like(out[2]) if torch.is_tensor(out[2]) else np.empty_like(out[2])
        out = (out[0], partial_buffer, out[2])
    shape['out_bytes'] = pair_out_bytes(out_flags_of(out))         # device bytes of the outputs of a pair
    choice = gaussian_te_paths.choose(module, devices, shape, gemm_path, n_gpus, split, x.dtype.itemsize,
                                      max_gpu_memory, plan, gemm_precision)
    def float64_call(reason: str) -> dict:
        """The call again at the float64 level (with the warning and the records), or the ValueError of a path of the
        lower levels only, for an input that the requested level does not resolve."""
        try:
            gaussian_te_paths.resolve_path(requested_path, 'float64')
        except ValueError:
            raise ValueError(f"gemm_path={given['gemm_path']!r} at gemm_precision={gemm_precision!r} "
                             f"cannot hold this input: {reason}. Use gemm_precision='float64'.") from None
        if not _SMALL_INPUT.get():
            warn(f"Gaussian TE: {reason}: the float64 level is taken (gemm_precision={gemm_precision!r} "
                 f"requested)", UserWarning)
        given_out, given_rows = given['out'], given['out_rows']
        if given_out is None:
            given_out, given_rows = out, out_rows
            if partial_buffer is not None:
                given_out = (out[0], None, out[2])
        res = compute(data, source_index, device, tau=tau, history=history, conditions=given['conditions'],
                      segments=segments, segment_standardize=segment_standardize, gemm_path=requested_path,
                      n_gpus=n_gpus, split=given['split'], max_gpu_memory=max_gpu_memory,
                      target_tile=given['target_tile'], out=given_out, out_rows=given_rows, profile=profile,
                      sample_major=sample_major, history_step=history_step, source_lags=source_lags,
                      gemm_precision='float64', outputs=outputs, te_dtype=te_dtype, sparse=sparse,
                      check_values=False)
        res['path_choice'].update(requested_precision=gemm_precision, precision_note=f"{reason}: the float64 level")
        return res

    peak_limit = LEVEL_PEAKS.get((choice['path'], gemm_precision))
    if peak_limit is not None:
        peak = largest_deviation(x, starts, segment_standardize, sample_major)
        if peak >= peak_limit:
            return float64_call(f"a variable reaches {peak:.3g} standard deviations from its mean (a heavy tail or a "
                                f"spike), and gemm_path {gaussian_te_paths.PATH_LABEL[choice['path']]!r} at the "
                                f"{gemm_precision} level resolves rows below {peak_limit:g}")
    if gaussian_te_paths.PATH_LEVEL.get(choice['path'], 'float64') != 'float64':
        choice['data_check'] = _data_check(module, x, src, choice, plan, starts, conditions, tau, history,
                                           segment_standardize, sample_major, history_step, lags, gemm_precision,
                                           max_gpu_memory)
    # (beside the host plan of the call, an upper bound of what it holds after its scores: the copies, the host
    # outputs, the kernels and a runtime left uninitialized, with the largest least part of its steps)
    prepared = _prepare_degenerate(src, degenerate_args, int(choice['devices'][0]), max_gpu_memory,
                                   [int(d) for d in choice['devices']], held=gpu_plan['need'])
    reason = sparse_scope(history, n_conditions, lags, len(starts), segment_standardize, requested_path,
                          gemm_precision, mode)
    sparse_mask, sparse_info = np.zeros(len(src), dtype=bool), dict(reason=reason)
    out_rows = np.asarray(out_rows, dtype=np.int64)
    if getattr(_HANDOFF, 'box', None) is not None:
        _HANDOFF.box.clear()
    # (the host outputs count as pending until the writes have reached them: call_host_room)
    pending = pending_host(0 if mapped_outputs(out) else sum(
        int(o.nbytes) for o in out if o is not None and not torch.is_tensor(o)))
    pending.__enter__()
    try:
        writer = ResultWriter(out)      # one set of host write threads for the sparse and the dense rows
    except BaseException:
        pending.__exit__(None, None, None)
        raise
    split_job = None
    device_rows = None
    filter_csr = None           # the device CSR of the data by variable for the filter of the pairs with |r| = 1
    try:
        if reason is None:
            sshape = sparse_shape(tau, history, history_step, lags, starts, n_time, segment_standardize, conditions)
            sparse_mask, csr, sparse_info = sparse_split(module, x, src, choice['devices'], shape=sshape,
                                                         sample_major=sample_major, n_samples=plan.n_samples,
                                                         precision=gemm_precision, max_gpu_memory=max_gpu_memory,
                                                         every=mode == 'on')
            if csr is not None and 'data' in csr:
                x = csr['data']             # the copy with the variables far from zero centered: every route reads it
            handoff = getattr(_HANDOFF, 'box', None)
            if handoff is not None and csr is not None:
                handoff.update(csr=csr, shape=sshape)
            if csr is not None and not sparse_mask.all() and segment_standardize and len(plan.split_bounds):
                # the host pass of the split-segment moments of the dense rows runs while the GPUs work on the
                # sparse rows (the same function and values as in run_devices)
                from tenex._worker_pool import ThreadPoolExecutor
                split_job = ThreadPoolExecutor(max_workers=1, thread_name_prefix='tenex-split')
                split_job = (split_job, split_job.submit(carried(split_moments), module, x, plan, sample_major,
                                                         segment_standardize))
            if csr is not None:
                # the dense rows of the call from the CSR that the sparse route keeps on its devices (no staging of
                # the input from the host): when the CSR is resident and gives the data back bit for bit
                keep = (not csr.get('streamed') and csr['special'] == 0 and not sparse_mask.all() and
                        DENSE_ROWS_FROM_DEVICE and 'data' not in csr)
                device_rows = {} if keep else None
                sparse_info.update(run_sparse(module, x, src[sparse_mask], choice['devices'],
                                              shape=sshape,
                                              n_samples=plan.n_samples, tile=int(target_tile), out=out,
                                              out_rows=out_rows[sparse_mask], sample_major=sample_major,
                                              max_gpu_memory=max_gpu_memory, csr=csr, profile=profile,
                                              writer=writer, keep_rows=device_rows))
                sparse_info['dense_rows'] = 'device CSR' if device_rows else 'host'
                del csr
        dense = ~sparse_mask
        if dense.any() and sparse_mask.any():
            # the GPU count, split and blocks of the dense rows from their own shape; the GEMM path stays that of
            # the whole call (the sparse rule reads the data and the level only, so this changes no bit)
            shape_d = dict(shape, ns=int(dense.sum()) * len(lags), src=np.unique(src[dense]))
            dense_choice = gaussian_te_paths.choose(module, devices, shape_d, choice['path'], n_gpus, split,
                                                    x.dtype.itemsize, max_gpu_memory, plan, gemm_precision)
            sparse_count = len(choice['devices'])
            choice.update({key: dense_choice[key] for key in ('devices', 'split', 'block', 'predicted_call_s')})
            choice['predictions_dense'] = dense_choice['predictions']
            if len(choice['devices']) != sparse_count:
                # the dense rows take the GPU count of their own predictions (predictions_dense), the sparse rows
                # that of the whole call: gpus and the kernel name give the count of the dense rows
                choice['reason'] += (f"; the {int(dense.sum())} dense sources on {len(choice['devices'])} GPU(s) "
                                     f"(their own prediction), the {int(sparse_mask.sum())} sparse sources on "
                                     f"{sparse_count}")
        if dense.any():
            out_d = run_devices(module, x, src[dense], choice['devices'], tau=tau, history=history,
                                conditions=conditions, segments=starts, segment_standardize=segment_standardize,
                                gemm_path=choice['path'], split=choice['split'], max_gpu_memory=max_gpu_memory,
                                block=choice['block'], plan=plan, tile=target_tile, out=out,
                                out_rows=out_rows[dense], profile=profile, sample_major=sample_major,
                                history_step=history_step, source_lags=lags, outputs=outputs, writer=writer,
                                split_stats=None if split_job is None else split_job[1], device_rows=device_rows,
                                level_share=level_share_code(choice['path'], gemm_precision, plan.n_samples),
                                level_coupling=level_coupling_code(choice['path'], gemm_precision, plan.n_samples),
                                product_tile='auto')
            choice['product_tile'] = out_d.get('product_tile_choice')
        else:
            out_d = dict(te_bits=out[0], partial_correlation=out[1], p_value=out[2], n_samples=plan.n_samples,
                         source_lags=lags, seconds=sparse_info.get('seconds', 0.0), block=None,
                         n_gpus=sparse_info.get('n_gpus', 1), chunks=plan.n_chunks, prepare_s=0.0, split='sparse')
    finally:
        if split_job is not None:
            split_job[0].shutdown(wait=True)
        if device_rows:
            # the exact input values by variable on the first device (one segment, or no standardization: no
            # scaling within segments): the filter of the pairs with |r| = 1 reads their nonzero entries
            if len(starts) == 1 or not segment_standardize:
                filter_csr = device_rows.get(int(choice['devices'][0]))
            for d in list(device_rows):
                del device_rows[d]
        try:
            writer.close()
        finally:
            pending.__exit__(None, None, None)
    # the steps after the products plan their blocks against the available host memory, and the exact filter, the
    # analytic p-values and the heavy-tail rule need their least parts there: the page-locked pieces that the writes and
    # the staging keep for later calls (a cache) go back to the system first when the memory does not hold those parts
    later = max(gpu_plan['exact_filter'], gpu_plan['analytic'], gpu_plan['heavy'])
    from tenex._memory_plan import host_room
    room = host_room()
    if room is not None and room < later:
        release_host_pieces()
        from tenex.inference.surrogate_testing import _release_free_heap
        _release_free_heap()
    marks = int(out_d.get('level_marks', 0)) if dense.any() else 0
    if marks:
        # pairs below the residual or the coupling share of the level (TE NaN): the call takes the float64 level
        share = 10.0 ** (-level_share_code(choice['path'], gemm_precision, plan.n_samples) / 10.0)
        code = level_coupling_code(choice['path'], gemm_precision, plan.n_samples)
        coupling = f", or a 1 - r^2 below {10.0 ** (-code / 10.0):.2g}" if code else ''
        return float64_call(f"{marks} pairs have a target future (given the conditioning set, or given it and the "
                            f"source) or a source that keeps less than {share:.2g} of its variance{coupling}, which "
                            f"gemm_path {gaussian_te_paths.PATH_LABEL[choice['path']]!r} at the {gemm_precision} level "
                            f"does not resolve over {plan.n_samples} samples")
    # pairs with |r| = 1 exactly: TE +inf, partial correlation +-1, p-value 0 (gaussian_te_degenerate)
    # (in a thread of its own, whose state of PyTorch goes back to its pools when it ends; the products of the filter
    # are kernels of the module, which take no cuBLAS handle or workspace)
    if prepared is None:
        found = []
        run_threads(_carrying_counts(lambda: found.append(_find_degenerate(
            src, degenerate_args, int(choice['devices'][0]), filter_csr, max_gpu_memory,
            devices=[int(d) for d in choice['devices']]))), [()])
        degenerate = found[0]
    else:
        degenerate = gaussian_te_degenerate.finish_find(prepared)   # (the pairs left to the bordering, host only)
    del filter_csr
    gaussian_te_degenerate.write((out[0], out[1], None), out_rows, degenerate, p_value=False)
    out_d['degenerate_pairs'] = len(degenerate[0])
    if getattr(_HANDOFF, 'box', None) is not None:
        # the values the call read (centered where it centered), for the surrogates: the input as given (a SparseRows
        # included) when its values do not change, else the float64 copy of the changed values (InputValues)
        _HANDOFF.box['data'] = _given_values(x, data)
        _HANDOFF.box['conditions'] = conditions     # the condition rows it read (None without conditions)
        _HANDOFF.box['scaled_data'] = _given_values(info['scaled_data'], data)  # of the heavy-tail rule (not centered)
        _HANDOFF.box['scaled_conditions'] = conditions if conditions is None else info['scaled_condition_values']
    out_d['pairs_above_bound'] = None
    if want[2] and out[2] is not None:
        # the codes of the moments become the analytic p-values (on the first device of the call, in blocks of
        # variables), then the heavy-tail rule
        source_factor, target_factor = analytic_step(
            info['scaled_data'], info['scaled_condition_values'], starts, segment_standardize, sample_major, src,
            tau=tau, history=history, history_step=history_step, lags=lags, r_out=out[1], p_out=out[2],
            out_rows=out_rows, devices=choice['devices'], max_gpu_memory=max_gpu_memory)
        gaussian_te_degenerate.write((None, None, out[2]), out_rows, degenerate)
        out_d['pairs_above_bound'] = limit_p_values(out[2], out_rows, src, source_factor, plan.n_samples,
                                                    target_factor)
    # the exact filter and the p-value step plan their blocks from the memory that is available on the first device,
    # cached blocks included. When the blocks that the call leaves in the cache of PyTorch hold more memory than the
    # device has free besides them, the next call would place its blocks in them (its plans count them as room): they
    # go back to the device, so that the next call starts from the memory state it found (cached blocks of the filter
    # slowed the sparse and dense work of the next call: zebrafish, RTX 3090, 3.08 -> 3.31 s dense). When the free
    # memory alone holds more, the next call has its room besides them and they stay (no release, no new segments)
    from tenex._memory_plan import device_room_parts
    first = torch.device('cuda', int(choice['devices'][0]))
    new, releasable = device_room_parts(first)
    out_d['cache_released'] = releasable > new and release_device_cache(first)
    if partial_buffer is not None:
        out_d['partial_correlation'] = None
    sparse_label = f"/sparse-{int(sparse_mask.sum())}of{len(src)}" if sparse_mask.any() else ''
    out_d['kernel'] = (f"Gaussian-CUDA/{gaussian_te_paths.PATH_LABEL[choice['path']]}/{out_d['n_gpus']}gpu"
                       f"/{out_d['split']}/tile-{int(target_tile)}/{gemm_precision}{sparse_label}")
    # the resolved sparse choice: its mode and the sources (bool over source_index) that took the sparse route
    choice['sparse'] = dict(sparse_info, mode=mode, mask=sparse_mask)
    # the arguments that give these bits again on the same input on any GPU, GPU count and load: the path and level
    # taken, the sparse route as it ran and the tile (which changes bits on the float GEMM paths only)
    choice['pinned'] = dict(gemm_path=PINNED_PATH_NAME[choice['path']], gemm_precision=gemm_precision,
                            sparse={'auto': 'auto', 'on': True, 'off': False}[mode], target_tile=int(target_tile))
    out_d['gemm_precision'] = gemm_precision
    out_d['target_tile'] = int(target_tile)
    if level_note is not None:
        choice['requested_precision'] = requested_precision
        choice['precision_note'] = level_note
    out_d['path_choice'] = choice
    # (read-only, for the tests: the plan of the last call of this thread, last_plan)
    block = out_d.get('block')
    _note_plan(split=out_d.get('split'), chunks=out_d.get('chunks'), block=block, n_gpus=out_d.get('n_gpus'),
               ozaki_chunks=out_d.get('ozaki_chunks'),
               route=None if out_d.get('split') is None else str(out_d['split']))
    return out_d


_LAST_PLAN = threading.local()
_CALL = threading.local()           # .counts: the counts of the call of this thread, or of the call this worker serves


class _CallCounts:
    """The recoveries of one call (for last_plan): every halving of a block or of a launch, every pass one chunk at a
    time and every move of a step to the host after the room fell or a device ran out of memory; and the largest
    count of pieces of each split step that a worker of the call noted (the surrogate test, note)."""

    def __init__(self):
        self.retries = 0
        self.pieces = {}
        self._lock = threading.Lock()

    def retry(self):
        with self._lock:
            self.retries += 1

    def note(self, step: str, pieces: int):
        with self._lock:
            self.pieces[step] = max(self.pieces.get(step, 1), max(1, int(pieces)))


def _count_retry(local=None) -> None:
    """Counts a recovery of the call of this thread (last_plan()['retries']); local: the thread-local of the counts
    (this module's by default)."""
    counts = getattr(_CALL if local is None else local, 'counts', None)
    if counts is not None:
        counts.retry()


def _carrying_counts(fn, local=None):
    """``fn`` for another thread, counting its recoveries in the call of the calling thread (local: as for
    _count_retry) and running in the stages of the launch reserve of the calling thread (launch_stage); a worker of a
    compute() also takes the handoff of its call (sparse_handoff: the plans of the observed call of a surrogate test,
    launch_growth)."""
    own = local is None
    local = _CALL if local is None else local
    counts = getattr(local, 'counts', None)
    box = getattr(_HANDOFF, 'box', None) if own else None
    stages = list(_open_stages())
    workspace = current_storage.get()

    def run(*args):
        token = current_storage.set(workspace)
        previous = getattr(local, 'counts', None)
        previous_box = getattr(_HANDOFF, 'box', None)
        local.counts = counts
        if own:
            _HANDOFF.box = box
        try:
            with contextlib.ExitStack() as entered:
                for module, groups in stages:
                    entered.enter_context(launch_stage(module, groups))
                return fn(*args)
        finally:
            current_storage.reset(token)
            local.counts = previous
            if own:
                _HANDOFF.box = previous_box
    return run


def _start_call(n_sources: int, n_targets: int) -> None:
    """The start of a compute() of this thread: new counts, and the plan of a call that splits nothing (every source,
    every target, one chunk) until the call plans its own."""
    _CALL.counts = _CallCounts()
    _LAST_PLAN.plan = dict(chunks=1, block=(int(n_sources), int(n_targets), int(n_targets)), route='whole',
                           counts=_CALL.counts, size=(int(n_sources), int(n_targets)))


def _note_plan(**plan) -> None:
    """The plan of the call of this thread as far as it is made (last_plan)."""
    known = getattr(_LAST_PLAN, 'plan', None)
    if known is not None:
        known.update({key: value for key, value in plan.items() if value is not None})


def last_plan() -> dict:
    """The plan of the last compute() of the calling thread (for the tests), reset at the start of every call: its
    chunks of samples and its block (sources, targets, targets of a step), never None (a call that splits nothing, or
    that ends before its plan, keeps every source, every target and one chunk); 'pieces', the tiles of the block grid
    (source blocks x target blocks x target steps of a target block: one step of the call, block_sizes, whose pieces
    never grow with the bound while each count alone can); its route (the split, 'blocks', 'samples' or 'sparse', or
    'whole' before a plan); 'retries', the recoveries of the call (every halving of a block or of a launch, every pass
    one chunk at a time and every move of a step to the host after the room fell or a device ran out of memory: a call
    at the memory that its plans count has none); and its GPUs and Ozaki chunks when it planned them. Read only, no
    effect on a call."""
    plan = dict(getattr(_LAST_PLAN, 'plan', None) or {})
    counts = plan.pop('counts', None)
    size = plan.pop('size', None)
    if plan:
        plan['retries'] = 0 if counts is None else int(counts.retries)
        sb, tb, step = (max(1, int(v)) for v in plan['block'])
        ns, n = size if size is not None else (sb, tb)
        plan['pieces'] = max(1, -(-int(ns) // sb)) * max(1, -(-int(n) // tb)) * -(-tb // step)
    return plan


# compute(gemm_path=...) names of the canonical paths (the int8 families take the moduli or slices of the level)
PINNED_PATH_NAME = {'crt': 'int8', 'crt8': 'int8', 'crt7': 'int8', 'ozaki': 'int8_slices', 'ozaki4': 'int8_slices',
                    'dgemm': 'fp64', 'emulated': 'fp64_emulated', 'sgemm': 'fp32', 'fp16': 'fp16'}
