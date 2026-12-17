"""Choice of the GEMM path and the GPU count of the Gaussian TE on each GPU architecture.

The source x target products of the Gaussian TE run on one of these paths:

    crt       int8 tensor-core GEMMs of the residues of rounded integers modulo CRT_MODULI coprime moduli, rebuilt
              exactly by the Chinese remainder theorem (CRT_MODULI GEMMs; at or below the error of DGEMM)
    crt7      the CRT path with CRT_MODULI_FLOAT16 moduli, the float16 level (about 1e-6)
    ozaki     int8 tensor-core GEMMs of exact 7-bit slices with exact int32 sums (9 slices, 45 slice products:
              about 1e-17 of the correctly rounded products in correlation units)
    dgemm     cuBLAS DGEMM (true float64)
    emulated  the FP64 fixed-point emulation of cuBLAS 13 (float64 accuracy or better by the library's rule)
    crt8      the CRT path with CRT_MODULI_FLOAT32 moduli, the float32 level (about 2e-8)
    ozaki4    the slices with 4 slices, the float32 level (about 1e-7)
    sgemm     cuBLAS SGEMM without TF32, the float32 level
    fp16      half-precision tensor-core GEMMs with float32 sums, the float16 level (about 1e-5)

The level is set by gemm_precision ('float64', 'float32', 'float16'); every path of a higher level meets a lower
one, and the automatic choice stays within the requested level (it never lowers it). The int8 paths ('crt', 'crt8',
'crt7', 'ozaki', 'ozaki4') sum exact integers, so each gives the same bits on every GPU that runs it.

Inputs of the choice:
  * a static capability table by compute capability (ARCH_TABLE): the FP64:FP32 class, int8 tensor cores, whether
    cuBLAS may emulate FP64 there, and the path expected to win;
  * device facts queried from the device (capability, name, memory, driver / runtime / cuBLAS versions);
  * probes: each candidate path must run on the device and meet the accuracy limit on a test block (S TP^T against
    the correctly rounded products, PATH_ERROR_LIMIT in correlation units); an emulated result equal bit for bit to
    the DGEMM is the silent float64 fallback of cuBLAS and is rejected;
  * with several GPUs, the rates of the paths that pass their probe, measured once on the device in the pipeline
    itself (the GEMM stage and the other passes of a thin and a wide source block, about 2 to 5 s) and cached for each
    GPU model, driver and cuBLAS (a measurement that looks contended, with another compute process on the GPU, timed
    runs that scatter, or rate ratios of a path family outside their bounds, is not cached, a warning is given once,
    and a later call measures again), and a longer calibration (about 5 to 30 s once, cached the same way) for the GPU
    count and the split: the copy rates with 1 .. G GPUs copying at once from a buffer larger than the CPU caches, the cost of the
    gather passes for each value, and the fixed time of a call and of each added GPU. A calibration measured while
    other processes used the GPUs (or on contended rates) sets the GPU count and the split of this process only
    (path_choice['calibration']) and is not cached. Both measurements run within the device bound of the call that
    makes them (max_gpu_memory); a call of one block of sources, one tile of targets and one chunk, which gives no
    work to a second GPU, and a call whose GEMMs take less than MULTI_GPU_MIN_S at SLOWEST_GEMM_RATE stay on one GPU
    without them.

gemm_path 'auto' takes the path of a fixed rule, which reads only the precision level and the device's architecture
(its table row and its accuracy probes, both properties of the GPU model, driver and cuBLAS): the CRT int8 route of the
level ('crt', 16 moduli, at float64; 'crt8', 8 moduli, at float32; 'crt7', 7 moduli, at float16) wherever int8
tensor cores pass the probe, which is every GPU from Turing on; without them, as on Volta, DGEMM at float64, and SGEMM
or FP16 below it where their probes pass. Every value of the CRT route is an exact integer sum, so the same input gives
the same bits on every GPU model, GPU count and memory bound. The basis (clean path rates of the RTX 2080 Ti, RTX 4090
and RTX PRO 6000 Max-Q; GEMM-stage rates of a thin block of 32 sources / a wide block of 512, 1e12 flop/s):
float64 crt 1.3 / 10.3, 3.3 / 30.8, 5.8 / 30.4 against ozaki 0.79 / 2.2, 2.3 / 7.9, 7.1 / 11.3 and DGEMM below 1.2;
float32 crt8 2.7 / 14.5, 6.3 / 45.5, 12.5 / 57.8 against ozaki4 1.8 / 10.6, 5.0 / 33.2, 21.4 / 49.8 and SGEMM
1.6 / 5.0, 3.2 / 18.2, 4.4 / 23.3; float16 FP16 2.5 / 15.5, 4.3 / 33.7, 7.5 / 63.3 against crt8 above (crt7 runs 7 of
its 8 GEMMs). The CRT route of the level is the fastest or within 10% of it everywhere except thin blocks on the
RTX PRO 6000 Max-Q (ozaki 1.2x, ozaki4 1.7x faster), where the products are a small share of a call. Measured rates and
calibrations never choose the path, so a call takes the same path under any load and in every process; with several
GPUs the calibration chooses only the GPU count and the split, which change no bit. Another path is taken only on
request (gemm_path 'int8_slices', 'fp64', 'fp64_emulated', 'fp32', 'fp16'); its bits can depend on the GPU model. The
GPU count, the split, the tiles and the memory bound change no bit (fixed tiles and chunk plan; exact int8 sums).
Probes and calibrations are cached in memory and, when the directory is writable, under $XDG_CACHE_HOME/tenex or
~/.cache/tenex (gaussian_te/). A probe result is a property of the device: the path ran and met its limit or not,
or the library does not run it there. A probe that was stopped by another error (out of memory on a device that other
processes fill, for example) is no result: it is not cached, 'auto' raises when its rule needs that path, and the next
call probes it again.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch

from tenex._device_calls import DeviceLeaseError
from tenex._pairwise_sum import row_pairwise_sums
from tenex._warnings import warn

OZAKI_SLICES = 9
PATH_ERROR_LIMIT = 1e-14          # S TP^T error against the correctly rounded products, correlation units
MULTI_GPU_MIN_S = 0.01             # below this predicted one-GPU time a call stays on one GPU (the fixed costs of
                                   # several devices, threads and staging rings outweigh the split)
SLOWEST_GEMM_RATE = 1.3e12         # flop/s: the slowest clean GEMM-stage rate of the CRT route (the default) in the
                                   # basis of the module docstring (a thin block on the RTX 2080 Ti); a call whose GEMMs
                                   # take less than MULTI_GPU_MIN_S at it stays on one GPU without the calibration
RATE_SAMPLES = 65536               # samples of a chunk of the rate measurement (two chunks are measured)
RATE_ROWS = 512                    # variables of the rate measurement (the wide block: every one a source)
RATE_RUNS = 3                      # timed runs of each path and block of the rate measurement (after a warm-up run)
# Contention checks of the rate measurement (another process on the GPU inflates and scatters the GEMM times; such
# rates are not cached). Basis, from measurements: clean (no other process on the GPU) the
# largest max / min of the GEMM stage over 3 timed runs was 1.039 (RTX PRO 6000 Max-Q, 8 measurements x 16 paths and
# blocks), and the rate ratios below lay within ozaki4/ozaki 2.22-3.02 (thin) and 4.39-4.86 (wide), crt8/crt
# 1.91-2.16 (thin) and 1.41-1.99 (wide) over 15 clean measurements (12 on the RTX PRO 6000 Max-Q, 2 on the RTX 4090,
# 1 on the RTX 2080 Ti). Under contention (FP16 GEMMs of another stream of the process during the measurement, 7
# measurements on the RTX PRO 6000 Max-Q; and 4 measurements of the test suite on shared GPUs that disagree with the
# clean ones) the spread reached 1.37-4.26 and the ratios ozaki4/ozaki 0.44-3.63 (thin) and 2.22-3.65 (wide), crt8/crt
# 0.74-5.06 (thin) and 0.57-2.08 (wide); each of these 11 measurements fails at least one check below, and none of
# the clean ones does. The bounds are the clean ranges widened by about 20% downward and 25% upward (for other GPU
# models); the spread limit lies between the clean and the contended values. On a host with more runnable threads
# than CPUs (RTX 2080 Ti host at load 65-71 on 48 threads, no other process on the GPU) launch delays enter the GEMM
# spans: spread up to 1.25, ozaki4/ozaki 1.75-1.78 (thin) and 3.14-3.38 (wide), crt8/crt 0.94-1.10 (wide); those
# measurements are also left uncached (the table path is taken), since they hold the host load of the moment.
RATE_SPREAD_MAX = 1.25             # largest max / min of the GEMM stage over the timed runs of a path and block
RATE_RATIO_BOUNDS = {              # rate of the path with fewer GEMMs over that of the same family with more
    ('ozaki4', 'ozaki'): {'thin': (1.8, 3.8), 'wide': (3.5, 6.1)},     # 10 against 45 slice products
    ('crt8', 'crt'): {'thin': (1.55, 2.7), 'wide': (1.13, 2.5)},       # 8 against 16 moduli
}
RATE_RETRY_FACTOR = 20             # a discarded measurement is repeated on a later call no sooner than this many times
                                   # its own duration (at most 5% of the time goes to repeated measurements)
KAPPA_VERSION = 5                  # copy factors for each input layout, split and GPU count (one problem size, as in
                                   # version 3; version 4 added fitted fixed times, reverted); pass costs per path
COPY_SAMPLES = 640_000             # samples of the copy-rate problem: 500 variables, 1.2 GB of float32, larger than
                                   # the CPU caches, so the host copies run at the memory rate that bounds a large call
OZAKI_SLICES_FLOAT32 = 4            # int8 slices of the float32 level (about 1e-7 of the correctly rounded products)
CRT_MODULI = 16                     # moduli of the float64 CRT path (53 bits for chunks of 65,536 samples; 15 moduli
                                    # stay above the DGEMM error on heavy-tailed rows)
CRT_MODULI_FLOAT32 = 8              # moduli of the float32 CRT path (23 bits: about 2e-8)
CRT_MODULI_FLOAT16 = 7              # moduli of the float16 CRT path, the fewest that meet the level (1e-4 in partial
                                    # correlation) on CeNGEN (300 sources, all targets, against DGEMM: 4.4e-5; 6 moduli
                                    # 7.0e-4, FP16 tensor cores 1.6e-4); probe block and heavy-tailed rows: at most
                                    # 2.9e-6 for chunks of 131,072 samples
PATH_ERROR_LIMIT_FLOAT32 = 1e-6     # probe limit of the float32 level, correlation units
PATH_ERROR_LIMIT_FLOAT16 = 1e-4     # probe limit of the float16 level, correlation units
PATH_CODE = {'dgemm': 0, 'emulated': 1, 'ozaki': 2, 'ozaki4': 2, 'crt': 3, 'crt8': 3, 'crt7': 3, 'sgemm': 4,
             'fp16': 5}
PATH_SLICES = {'ozaki': OZAKI_SLICES, 'ozaki4': OZAKI_SLICES_FLOAT32}
PATH_MODULI = {'crt': CRT_MODULI, 'crt8': CRT_MODULI_FLOAT32, 'crt7': CRT_MODULI_FLOAT16}
CRT_PATH = {'float64': 'crt', 'float32': 'crt8', 'float16': 'crt7'}   # the CRT int8 route of each level
INT8_PATHS = ('crt', 'crt8', 'crt7', 'ozaki', 'ozaki4')   # int8 tensor cores; chunks of at most 131,072 samples
PATH_LABEL = {'dgemm': 'dgemm', 'emulated': 'emulated-fp64', 'ozaki': f'ozaki-int8-{OZAKI_SLICES}',
              'ozaki4': f'ozaki-int8-{OZAKI_SLICES_FLOAT32}', 'crt': f'crt-int8-{CRT_MODULI}',
              'crt8': f'crt-int8-{CRT_MODULI_FLOAT32}', 'crt7': f'crt-int8-{CRT_MODULI_FLOAT16}',
              'sgemm': 'sgemm-fp32', 'fp16': 'tensor-fp16'}
# GEMM precision levels: the paths that meet each level (a path of a higher level meets every lower one)
PRECISIONS = ('float64', 'float32', 'float16')
# Largest partial-correlation error against the float64 path that a level accepts on the caller's data (the check of
# gaussian_te.compute before a run below float64): the probes use synthetic blocks, and sparse rows of large |z| can
# raise the error of a lower level by orders of magnitude.
DATA_CHECK_LIMIT = {'float32': 1e-4, 'float16': 1e-2}
LEVEL_PATHS = {'float64': ('crt', 'ozaki', 'dgemm', 'emulated'),
               'float32': ('crt8', 'ozaki4', 'sgemm', 'crt', 'ozaki', 'dgemm', 'emulated'),
               'float16': ('crt7', 'fp16', 'crt8', 'ozaki4', 'sgemm', 'crt', 'ozaki', 'dgemm', 'emulated')}
PATH_LIMIT = {'dgemm': PATH_ERROR_LIMIT, 'emulated': PATH_ERROR_LIMIT, 'ozaki': PATH_ERROR_LIMIT,
              'crt': PATH_ERROR_LIMIT, 'ozaki4': PATH_ERROR_LIMIT_FLOAT32, 'crt8': PATH_ERROR_LIMIT_FLOAT32,
              'sgemm': PATH_ERROR_LIMIT_FLOAT32, 'fp16': PATH_ERROR_LIMIT_FLOAT16, 'crt7': PATH_ERROR_LIMIT_FLOAT16}
# the level of each path (its probe limit)
PATH_LEVEL = {p: next(lv for lv in PRECISIONS if p in LEVEL_PATHS[lv] and
                      all(p in LEVEL_PATHS[low] for low in PRECISIONS[PRECISIONS.index(lv):]))
              for p in PATH_LIMIT}


def resolve_path(name: str, precision: str = 'float64') -> str:
    """The path of a canonical name (gaussian_te.gemm_path_name) at a precision level: 'crt' and 'ozaki' (the int8
    families) take the moduli or slices of the level (16, 8 and 7 moduli at float64, float32 and float16); a path below
    the level is an error."""
    if name == 'auto':
        return name
    if name in PATH_MODULI:
        name = CRT_PATH[precision]
    elif name in ('ozaki', 'ozaki4'):
        name = 'ozaki' if precision == 'float64' else 'ozaki4'
    if name not in LEVEL_PATHS[precision]:
        raise ValueError(f"gemm_path {name!r} does not meet gemm_precision={precision!r} (it meets "
                         f"{PATH_LEVEL[name]!r})")
    return name

# (major, minor) -> facts of the architecture family. fp64: FP64:FP32 throughput class of its parts ('fast' 1/2,
# 'slow32' 1/32, 'slow64' 1/64); int8: int8 tensor cores; emulation: cuBLAS 13 may run the FP64 emulation there
# (probed in any case); path: the family of the default path ('crt', the CRT int8 route of the level, wherever int8
# tensor cores exist, for exact sums and the same bits on every GPU; 'dgemm' without them).
ARCH_TABLE = {
    (7, 0): dict(family='Volta (V100)', fp64='fast', int8=False, emulation=False, path='dgemm'),
    (7, 5): dict(family='Turing (RTX 20, T4, Quadro RTX)', fp64='slow32', int8=True, emulation=False, path='crt'),
    (8, 0): dict(family='Ampere datacenter (A100, A30)', fp64='fast', int8=True, emulation=False, path='crt'),
    (8, 6): dict(family='Ampere RTX (RTX 30, A2000-A6000, A40)', fp64='slow64', int8=True, emulation=False,
                 path='crt'),
    (8, 9): dict(family='Ada (RTX 40, RTX 6000 Ada, L4, L40)', fp64='slow64', int8=True, emulation=False,
                 path='crt'),
    (9, 0): dict(family='Hopper (H100, H200)', fp64='fast', int8=True, emulation=False, path='crt'),
    (10, 0): dict(family='Blackwell datacenter (B200, GB200)', fp64='fast', int8=True, emulation=True, path='crt'),
    (10, 3): dict(family='Blackwell Ultra (B300, GB300)', fp64='slow64', int8=True, emulation=True, path='crt'),
    (12, 0): dict(family='Blackwell RTX (RTX 50, RTX PRO 6000)', fp64='slow64', int8=True, emulation=True,
                  path='crt'),
    (12, 1): dict(family='Blackwell (DGX Spark GB10)', fp64='slow64', int8=True, emulation=True, path='crt'),
}

_lock = threading.Lock()
_profiles: dict = {}               # device index -> device profile (facts, table row, probes, allowed paths)
_calibrations: dict = {}           # cache key -> calibration
_path_rates: dict = {}             # cache key -> GEMM rates of the paths on a device
# (calibration cache key, GPU count, memory cap) -> the reason of a calibration that did not fit the device bound of
# the cap in this process: not attempted again for that model, count and cap (the GPU count and the split change no
# bit, so the calls only go without a prediction)
_calibration_misfits: dict = {}
_discarded: dict = {}              # cache key -> the last measurement discarded for contention (with its reason and
                                   # time), until a later call measures again
_warned: set = set()               # cache keys whose discarded measurement was reported (one warning each)


def arch_row(info: dict) -> dict:
    """Row of the table for a device; 'known' is False when the capability is missing from the table."""
    key = (info['major'], info['minor'])
    if key in ARCH_TABLE:
        return dict(ARCH_TABLE[key], known=True)
    lower = [k for k in ARCH_TABLE if k[0] == key[0] and k[1] <= key[1]]
    if lower:
        near = max(lower)
        return dict(ARCH_TABLE[near], family=f'sm_{key[0]}{key[1]} (as sm_{near[0]}{near[1]})', known=False)
    return dict(family=f'sm_{key[0]}{key[1]}', fp64='fast', int8=key >= (7, 5), emulation=key >= (10, 0),
                path='crt' if key >= (7, 5) else 'dgemm', known=False)


# ---------------------------------------------------------------- disk cache
def _cache_dir() -> Path:
    """The folder of the probe and calibration files: gaussian_te/ in the cache folder of TENEX
    (tenex.utils.cache_root: $XDG_CACHE_HOME/tenex or ~/.cache/tenex; the private hook cache_dir in the tests)."""
    from tenex.utils import cache_root
    return Path(cache_root()) / 'gaussian_te'


def _cache_key(info: dict, kind: str) -> str:
    from tenex import __version__
    name = f"{kind}_{info['name']}_sm{info['major']}{info['minor']}_drv{info['driver_version']}" \
           f"_cublas{info['cublas_version']}_tenex{__version__}"
    return ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in name)


def _cache_read(key: str):
    """The cached object (a dict), or None when the file is missing, unreadable or holds anything else (also a
    document nested deeper than the parser allows)."""
    try:
        value = json.loads((_cache_dir() / f'{key}.json').read_text())
    except (OSError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _cache_write(key: str, value: dict) -> None:
    """Best effort: an unwritable cache only means the measurement is repeated in the next process."""
    try:
        d = _cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f'{key}.{os.getpid()}.tmp'
        tmp.write_text(json.dumps(value, indent=1))
        os.replace(tmp, d / f'{key}.json')
    except OSError:
        pass


# ---------------------------------------------------------------- probes
def _exact_dot(a: np.ndarray, b: np.ndarray) -> float:
    """Correctly rounded sum of a * b (exact products by the Dekker split, math.fsum of the products and errors)."""
    f = 134217729.0
    ca, cb = f * a, f * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    al, bl = a - ah, b - bh
    p = a * b
    return math.fsum(np.concatenate([p, ((ah * bh - p) + ah * bl + al * bh) + al * bl]))


def _test_block(dev: str, ns: int = 8, nr: int = 32, nc: int = 16384, seed: int = 0):
    g = torch.Generator(device=dev).manual_seed(seed)
    # z-score-like rows with a heavy tail and a shared factor (correlated rows)
    base = torch.randn(nc, device=dev, dtype=torch.float64, generator=g)
    S = 0.3 * base + torch.randn(ns, nc, device=dev, dtype=torch.float64, generator=g) ** 3 / 3.0
    T = 0.3 * base + torch.randn(nr, nc, device=dev, dtype=torch.float64, generator=g)
    return S, T


def _cross_product(module, S, T, path):
    if path in PATH_SLICES:
        return module.ozaki_cross_product(S, T, PATH_SLICES[path])
    if path in PATH_MODULI:
        return module.crt_cross_product(S, T, PATH_MODULI[path], 0)
    return module.blas_cross_product(S, T, PATH_CODE[path])


# A probe ends in one of three ways. Two are results of the device (of the GPU model, the driver and cuBLAS) and are
# cached: the path ran and its error is within the limit or not, or the library does not run the path there. The
# library says so with the cuBLAS statuses 7 (invalid value), 8 (architecture mismatch) and 15 (not supported), or
# the path needs a later cuBLAS. Every other error, such as out of memory on a device that other processes fill,
# says nothing about the path: the probe did not run, and nothing of it is kept.
PROBE_CACHE_FORMAT = 2             # format of the probe file on disk; a file of another format is measured again
_NOT_AVAILABLE = re.compile(r'cuBLAS error (7|8|15) in |needs cuBLAS 13')


def probe_paths(module, device_index: int, paths=None) -> dict:
    """Run each path (paths, default every path) on a test block; error in correlation units against the correctly
    rounded products. An entry holds ok and one of
      * error: the path ran (ok when the error is within PATH_LIMIT);
      * available False and reason: the library does not run the path on the device;
      * not_run True and reason: the probe was stopped by another error (for example out of memory). It is no
        result of the device, and device_profile neither caches it nor lets it choose a path."""
    dev = f'cuda:{device_index}'
    paths = [p for p in PATH_LIMIT if paths is None or p in paths]
    S, T = _test_block(dev)
    exact = scale = None
    out, results = {}, {}
    # the emulated result is compared with that of DGEMM
    for path in paths + (['dgemm'] if 'emulated' in paths and 'dgemm' not in paths else []):
        try:
            with torch.cuda.device(device_index):
                G = _cross_product(module, S, T, path)
            host = G.cpu().numpy()
        except DeviceLeaseError:
            raise                   # a request of the GPU that failed: never a path that the device cannot run
        except Exception as e:      # noqa: BLE001 (a probe stopped by any error is no result of the device)
            reason = (str(e).splitlines() or [type(e).__name__])[0][:160]
            out[path] = dict(ok=False, error=None, reason=reason,
                             **(dict(available=False) if _NOT_AVAILABLE.search(str(e)) else dict(not_run=True)))
            continue
        if exact is None:
            Sh, Th = S.cpu().numpy(), T.cpu().numpy()
            exact = np.array([[_exact_dot(Sh[i], Th[r]) for r in range(Th.shape[0])] for i in range(Sh.shape[0])])
            scale = np.sqrt(row_pairwise_sums(Sh ** 2)[:, None] * row_pairwise_sums(Th ** 2)[None, :])
        results[path] = G
        err = float((np.abs(host - exact) / scale).max())
        out[path] = dict(ok=bool(np.isfinite(err) and err <= PATH_LIMIT[path]), error=err)
    if 'emulated' in paths and out['emulated']['ok']:
        if 'dgemm' not in results:
            out['emulated'] = dict(ok=False, error=out['emulated']['error'], not_run=True,
                                   reason='not compared with DGEMM, whose probe did not run')
        elif torch.equal(results['emulated'], results['dgemm']):
            out['emulated'].update(ok=False, reason='float64 fallback (bit-identical to DGEMM)')
    return {p: out[p] for p in paths}


# The fields of a probe entry and their types (probe_paths): ok (bool), error (a number, or None when the path did not
# run), reason (str), available (bool), not_run (bool)
_PROBE_FIELDS = {'ok': (bool,), 'error': (int, float, type(None)), 'reason': (str,), 'available': (bool,),
                 'not_run': (bool,)}


def _probe_entry_valid(entry, path: str | None = None) -> bool:
    """Whether a probe entry has the layout and the values of probe_paths: a dict with ok and error, every field of
    _PROBE_FIELDS of its type and no other field. A path that ran has a number as its error (no bool, a float64
    value, not negative), and one that did not run has the error None, a reason and available False or not_run True.
    A path that passed is neither unavailable nor stopped and has a finite error within PATH_LIMIT[path]. A path that
    ran and failed has an error above the limit (or not finite), or a reason. A malformed entry counts as missing, so
    the path is probed again."""
    if not isinstance(entry, dict) or not {'ok', 'error'} <= set(entry) or not set(entry) <= set(_PROBE_FIELDS):
        return False
    for key, value in entry.items():
        if not isinstance(value, _PROBE_FIELDS[key]) or (key == 'error' and isinstance(value, bool)):
            return False
    limit = PATH_LIMIT.get(path) if path is not None else None
    if entry['ok']:
        return (_number(entry['error']) and (limit is None or entry['error'] <= limit) and
                entry.get('available', True) and not entry.get('not_run', False))
    if entry['error'] is None:
        return 'reason' in entry and (entry.get('available') is False or entry.get('not_run') is True)
    try:
        error = float(entry['error'])
    except OverflowError:
        return False
    if error != error or error == math.inf:                 # an error that is not finite: the path failed
        return True
    return error >= 0.0 and (limit is None or error > limit or 'reason' in entry)


def _probe_results(probes) -> dict:
    """The entries that are results of the device (every entry but a probe that did not run). A malformed entry is
    left out (missing)."""
    if not isinstance(probes, dict):
        return {}
    return {p: probes[p] for p in PATH_LIMIT
            if _probe_entry_valid(probes.get(p), p) and not probes[p].get('not_run')}


def probes_cached(device_index: int) -> bool:
    """Whether device_profile finds the probes of every GEMM path of CUDA device ``device_index`` without running one:
    a profile of the device in this process with no probe left to run, or a fresh probe file of the device (its
    format and every fact of device_info equal, a result for every path), tested as device_profile tests it. False
    when the facts of the device cannot be read."""
    with _lock:
        prof = _profiles.get(int(device_index))
    if prof is not None:
        return not prof['not_run']
    try:
        from tenex import gaussian_te
        info = gaussian_te._module(True).device_info(int(device_index))
    except Exception:  # noqa: BLE001 (no facts: the probes may run)
        return False
    cached = _cache_read(_cache_key(info, 'probes'))
    fresh = bool(cached) and cached.get('format') == PROBE_CACHE_FORMAT and cached.get('info') == info
    known = _probe_results(cached.get('probes')) if fresh else {}
    return all(p in known for p in PATH_LIMIT)


def device_profile(module, device_index: int, retry: bool = False) -> dict:
    """Facts, table row, probes and allowed paths of a device. The probe results are cached in memory and on disk.
    A probe that did not run (probe_paths) is not cached: the profile lists it in 'not_run' (path -> reason), the path
    is not allowed meanwhile, and retry (set by choose, once for each call) probes it again."""
    with _lock:
        prof = _profiles.get(device_index)
    if prof is not None and not (retry and prof['not_run']):
        return prof
    if prof is None:
        info = module.device_info(device_index)
        cached = _cache_read(_cache_key(info, 'probes'))
        fresh = bool(cached) and cached.get('format') == PROBE_CACHE_FORMAT and cached.get('info') == info
        known = _probe_results(cached.get('probes')) if fresh else {}
    else:
        info, known = prof['info'], _probe_results(prof['probes'])
    probes = dict(known)
    missing = [p for p in PATH_LIMIT if p not in known]
    if missing:
        probes.update(probe_paths(module, device_index, missing))
        results = _probe_results(probes)
        if len(results) > len(known):
            _cache_write(_cache_key(info, 'probes'), dict(format=PROBE_CACHE_FORMAT, info=info, probes=results,
                                                         measured=time.strftime('%Y-%m-%d %H:%M:%S')))
    probes = {p: probes[p] for p in PATH_LIMIT}
    row = arch_row(info)
    allowed = [p for p in PATH_LIMIT
               if probes[p]['ok'] and (p not in INT8_PATHS or row['int8']) and (p != 'emulated' or row['emulation'])]
    prof = dict(info=info, arch=row, probes=probes, allowed=allowed, device=device_index,
                not_run={p: probes[p].get('reason', '') for p in PATH_LIMIT if probes[p].get('not_run')})
    with _lock:
        _profiles[device_index] = prof
    return prof


def table_path(prof: dict, precision: str = 'float64', strict: bool = False) -> str:
    """The path of gemm_path 'auto' on a device at a precision level, from properties of the GPU model only (its table
    row and its probes, never a timing): the CRT int8 route of the level where the int8 tensor cores pass its probe;
    else, below the float64 level, FP16 (float16) or SGEMM where their probes pass; else DGEMM. strict (the choice
    of a call): when the probe of a path of the rule did not run in this call (prof['not_run']), a RuntimeError is
    raised instead of the next path, so that the path of a call never follows the load of the device."""
    allowed, row, not_run = prof['allowed'], prof['arch'], prof.get('not_run') or {}

    def passes(path):
        if strict and path in not_run and (path not in INT8_PATHS or row.get('int8', True)):
            raise RuntimeError(
                f"Gaussian TE: the accuracy probe of the GEMM path {PATH_LABEL[path]} did not run on GPU "
                f"{prof.get('device')} ({not_run[path]}). gemm_path='auto' takes no other path in its place, because "
                f"the path of a call must not depend on the load of the device. Call again when the device has free "
                f"memory, or name the path (gemm_path).")
        return path in allowed
    crt = CRT_PATH[precision]
    if row['path'] == 'crt' and passes(crt):
        return crt
    if precision == 'float16' and passes('fp16'):
        return 'fp16'
    return 'sgemm' if precision != 'float64' and passes('sgemm') else 'dgemm'


def _rates_of_profile(rates: dict, prof: dict) -> bool:
    """Whether measured rates hold the paths of a profile (a path whose probe did not run in this call may be among
    them or not)."""
    have, allowed = set(rates), set(prof['allowed'])
    return allowed <= have <= allowed | set(prof.get('not_run') or ())


def _by_width(value, positive: bool) -> bool:
    """Whether value is a dict of known paths, each a dict with finite 'thin' and 'wide' numbers (positive, or not
    negative): the layout of the rates and of the seconds for each value of path_rates."""
    return isinstance(value, dict) and all(
        isinstance(p, str) and p in PATH_LABEL and isinstance(w, dict) and _number(w.get('thin'), positive) and
        _number(w.get('wide'), positive) for p, w in value.items())


def _number(v, positive: bool = False) -> bool:
    """A finite float64 number (an integer too large for float64 is none), positive or not negative."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        v = float(v)
    except OverflowError:
        return False
    return math.isfinite(v) and (v > 0 if positive else v >= 0)


def _calibration_valid(cal: dict, info: dict, prof: dict) -> bool:
    """Whether a calibration cache object has the layout that calibrate writes for this device and profile (a
    malformed file counts as missing)."""
    copy = cal.get('copy_rates')
    kappa = cal.get('kappa')
    by_path = cal.get('pass_s_per_value_by_path', {})
    return (cal.get('info') == info and _by_width(cal.get('rates'), True) and _rates_of_profile(cal['rates'], prof) and
            isinstance(copy, dict) and len(copy) > 0 and
            all(isinstance(g, str) and g.isdigit() and isinstance(r, dict) and _number(r.get('fill'), True) and
                _number(r.get('h2d'), True) for g, r in copy.items()) and
            isinstance(kappa, dict) and all(isinstance(k, str) and _number(v, True) for k, v in kappa.items()) and
            isinstance(by_path, dict) and all(isinstance(k, str) and _number(v) for k, v in by_path.items()) and
            _number(cal.get('call_s')) and _number(cal.get('per_gpu_s')) and _number(cal.get('pass_s_per_value')) and
            isinstance(cal.get('n_devices_measured'), int) and not isinstance(cal.get('n_devices_measured'), bool) and
            isinstance(cal.get('shared_devices', []), list))


def _cached_rates_valid(cached: dict, info: dict, prof: dict) -> bool:
    """Whether a path_rates cache object has the layout that path_rates writes for this device and profile: a
    malformed file (a field of another type, a missing field) counts as missing, so it is measured again."""
    return (cached.get('info') == info and _by_width(cached.get('rates'), True) and
            _by_width(cached.get('pass_s_per_value'), False) and set(cached['pass_s_per_value']) == set(cached['rates'])
            and _rates_of_profile(cached['rates'], prof))


# ---------------------------------------------------------------- calibration and prediction
def _median_time(fn, dev, reps=3):
    fn()
    torch.cuda.synchronize(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(dev)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _device_rates(dev: str, max_gpu_memory=None) -> dict:
    """Device copy bandwidth and pinned H2D rate (bytes/s), with buffers of 512 MiB and 256 MiB, or smaller ones
    within the device bound of max_gpu_memory (two buffers of the copy and one of the H2D copy)."""
    from tenex import gaussian_te
    from tenex._memory_plan import fitting_items
    bound = gaussian_te.device_bound(gaussian_te._cuda_index(dev), max_gpu_memory, blas=False)
    # the buffer of the copy, its clone and the device copy of the host buffer, in the segments of the allocator
    n = fitting_items(2 ** 27, lambda count: (count * 4, count * 4, count // 2 * 4), bound, minimum=2 ** 20,
                      device=dev)
    b = torch.empty(n, dtype=torch.float32, device=dev)
    b.copy_(b)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    b2 = b.clone()
    torch.cuda.synchronize(dev)
    bw = 2 * b.numel() * 4 / (time.perf_counter() - t0)
    h = torch.empty(n // 2, dtype=torch.float32).pin_memory()
    h.to(dev, non_blocking=True)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    h.to(dev, non_blocking=True)
    torch.cuda.synchronize(dev)
    h2d = h.numel() * 4 / (time.perf_counter() - t0)
    del b, b2, h
    return dict(device_bw=bw, h2d_pinned=h2d)


def path_rates(module, device_index: int, force: bool = False, max_gpu_memory=None) -> dict:
    """Rates of the paths that pass their probe on a device, measured in the pipeline itself (one GPU, a thin block of
    32 sources and a wide block of RATE_ROWS sources x RATE_ROWS targets over two chunks of RATE_SAMPLES samples): the
    GEMM stage of the source x target products (float64-equivalent flop/s; the int8 path takes its digits from the
    gathers, so its rate holds no slicing of float64 rows) and the seconds of the other passes for each value, the
    median of RATE_RUNS timed runs after a warm-up run. One short measurement, cached for each GPU model, driver and
    cuBLAS on disk and in memory (measured once in each process when the disk cache cannot be written). A
    measurement that rate_contention finds contended is returned with 'contended' (its reason) and kept for this
    process only: not cached, warned once, and measured again on a later call (RATE_RETRY_FACTOR). max_gpu_memory:
    the device bound of the call that measures (gaussian_te.device_bound), within which the measurement runs."""
    from tenex import gaussian_te
    prof = device_profile(module, device_index)
    info = prof['info']
    key = _cache_key(info, 'path_rates')
    with _lock:
        cached = _path_rates.get(key)
    if cached is None and not force:
        cached = _cache_read(key)
        if cached is not None and (not _cached_rates_valid(cached, info, prof) or
                                   cached.get('ozaki_slices') != OZAKI_SLICES or
                                   cached.get('crt_moduli') != [CRT_MODULI, CRT_MODULI_FLOAT32, CRT_MODULI_FLOAT16] or
                                   cached.get('samples') != 2 * RATE_SAMPLES):
            cached = None
    if cached is not None and not force:
        with _lock:
            _path_rates[key] = cached
        return cached
    with _lock:
        last = _discarded.get(key)
    if last is not None and not force and not _measure_again(last, [device_index]):
        return last['value']
    t_start = time.perf_counter()
    others_before = other_processes([device_index])
    n, n_time = RATE_ROWS, 2 * RATE_SAMPLES
    x = np.random.default_rng(3).random((n, n_time), dtype=np.float32)
    rates, passes, gemm_runs = {}, {}, {}
    for p in prof['allowed']:
        for width, ns in (('thin', 32), ('wide', n)):
            kw = dict(tau=1, history=1, gemm_path=p, split='blocks', profile=True, max_gpu_memory=max_gpu_memory)
            gaussian_te.run_devices(module, x, np.arange(ns), [device_index], **kw)
            runs = [gaussian_te.run_devices(module, x, np.arange(ns), [device_index], **kw) for _ in range(RATE_RUNS)]
            st = [r['stages'][device_index] for r in runs]
            N = runs[0]['n_samples']
            gemm_runs.setdefault(p, {})[width] = [float(s['gemm_sources_targets']) for s in st]
            gemm = float(np.median(gemm_runs[p][width]))
            other = float(np.median([sum(s[k] for k in ('z_scores', 'gather_sources', 'gather_targets',
                                                         'partial_reduce', 'finalize', 'pair_kernel')) for s in st]))
            rates.setdefault(p, {})[width] = 2.0 * ns * 2 * n * N / max(gemm, 1e-9)
            passes.setdefault(p, {})[width] = other / ((ns + 2 * n) * N)
    del x
    out = dict(info=info, rates=rates, pass_s_per_value=passes, samples=n_time, rows=n, ozaki_slices=OZAKI_SLICES,
               crt_moduli=[CRT_MODULI, CRT_MODULI_FLOAT32, CRT_MODULI_FLOAT16], gemm_runs_s=gemm_runs,
               measured=time.strftime('%Y-%m-%d %H:%M:%S'))
    reason = rate_contention(gemm_runs, rates, [others_before, other_processes([device_index])])
    if prof['not_run']:                # rates of a part of the paths: for this process only
        reason = '; '.join(([reason] if reason else []) + [f"the probe of {', '.join(prof['not_run'])} did not run"])
    if reason is not None:
        _discard(key, out, reason, time.perf_counter() - t_start,
                 f"the path rates measured on GPU {device_index} were discarded ({reason}); the table path of the "
                 f"precision level is taken, and the rates are measured again on a later call")
        return out
    _cache_write(key, out)
    with _lock:
        _path_rates[key] = out
        _discarded.pop(key, None)
    return out


def rate_contention(gemm_runs: dict, rates: dict, others: list) -> str | None:
    """Why a rate measurement looks contended, else None: another compute process on the GPU before or after it
    (NVML), timed runs of a path and block that scatter by more than RATE_SPREAD_MAX (max / min), or a rate ratio of
    two paths of one family outside RATE_RATIO_BOUNDS."""
    why = []
    seen = sorted({c for o in others if o for c in o.values() if c})
    if seen:
        why.append(f'{max(seen)} other process(es) on the GPU')
    spread = {f'{p}/{w}': max(ts) / max(min(ts), 1e-12) for p, by in gemm_runs.items() for w, ts in by.items() if ts}
    wide = {k: v for k, v in spread.items() if v > RATE_SPREAD_MAX}
    if wide:
        k = max(wide, key=wide.get)
        why.append(f'timed runs of {k} scatter {wide[k]:.2f}x (at most {RATE_SPREAD_MAX:g}x)')
    for (fast, slow), bounds in RATE_RATIO_BOUNDS.items():
        if fast in rates and slow in rates:
            for w, (lo, hi) in bounds.items():
                r = rates[fast][w] / max(rates[slow][w], 1e-300)
                if not lo <= r <= hi:
                    why.append(f'{fast}/{slow} {w} rate ratio {r:.2f} outside [{lo:g}, {hi:g}]')
    return '; '.join(why) or None


def _discard(key: str, value: dict, reason: str, seconds: float, message: str) -> None:
    """Keeps a contended measurement for this process only (not on disk), with its reason and the earliest time of a
    new measurement (RATE_RETRY_FACTOR times its duration), and warns once for each cache key."""
    value['contended'] = reason
    wait = RATE_RETRY_FACTOR * max(seconds, 0.0)
    with _lock:
        _discarded[key] = dict(value=value, reason=reason, wait=wait, retry_at=time.time() + wait)
        first = key not in _warned
        _warned.add(key)
    if first:
        warn(f"Gaussian TE: {message}.", RuntimeWarning)


def _measure_again(last: dict, devices: list[int]) -> bool:
    """A discarded measurement is repeated once its waiting time has passed and NVML sees no other process on the
    devices (or cannot tell); while other processes remain, the waiting time starts again."""
    if time.time() < last['retry_at']:
        return False
    others = other_processes(list(devices))
    if others is not None and any(others.values()):
        last['retry_at'] = time.time() + last['wait']
        return False
    return True


def path_seconds(measured: dict, shape: dict, path: str, block) -> float:
    """Predicted seconds of the GEMMs and the passes of a call on one GPU (every block, every chunk), from the rates
    of path_rates (the copies are the same on every path and left out)."""
    from tenex import gaussian_te
    s_rows = min(gaussian_te.SOURCE_TILE, block[0])
    kv = shape['k'] + 1
    gemm = 2.0 * shape['ns'] * kv * shape['n'] * shape['N'] / _rate(dict(rates=measured['rates']), path, s_rows)
    pw = measured['pass_s_per_value'][path]
    f = min(1.0, max(0.0, (math.log(max(s_rows, 1)) - math.log(32)) / (math.log(RATE_ROWS) - math.log(32))))
    per_value = (1 - f) * pw['thin'] + f * pw['wide']
    return gemm + per_value * (shape['ns'] + kv * shape['n']) * shape['N']


def other_processes(devices: list[int], exclude=()):
    """Compute processes other than this one (and the process ids in ``exclude``) on each CUDA device (NVML, matched by
    PCI bus id): {device: count}, or None when NVML cannot tell (no driver library, or an error)."""
    import ctypes
    try:
        nvml = ctypes.CDLL('libnvidia-ml.so.1')
    except OSError:
        return None

    class Info(ctypes.Structure):
        _fields_ = [('pid', ctypes.c_uint), ('used', ctypes.c_ulonglong), ('gpu_instance', ctypes.c_uint),
                    ('compute_instance', ctypes.c_uint)]
    try:
        if nvml.nvmlInit_v2() != 0:
            return None
    except AttributeError:
        return None
    out = {}
    try:
        for d in devices:
            p = torch.cuda.get_device_properties(d)
            bus = f'{p.pci_domain_id:08x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0'.encode()
            handle = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByPciBusId_v2(ctypes.c_char_p(bus), ctypes.byref(handle)) != 0:
                return None
            count = ctypes.c_uint(256)
            buf = (Info * 256)()
            if nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), buf) != 0:
                return None
            ignored = {os.getpid(), *exclude}
            out[d] = sum(1 for i in range(count.value) if buf[i].pid not in ignored)
    except (AttributeError, OSError):
        return None
    finally:
        nvml.nvmlShutdown()
    return out


def calibrate(module, devices: list[int], force: bool = False, max_gpu_memory=None) -> dict:
    """Measured constants of the first device and of 1 .. len(devices) GPUs (cached for each GPU model, driver and
    cuBLAS; remeasured when more devices are given than measured before). The measurement runs within the device
    bound of max_gpu_memory (that of the call which measures, gaussian_te.device_bound)."""
    from tenex import gaussian_te
    d0 = devices[0]
    prof = device_profile(module, d0)
    info = prof['info']
    key = _cache_key(info, 'calibration')
    with _lock:
        cal = _calibrations.get(key)
    if cal is None and not force:
        cal = _cache_read(key)
        if cal is not None and (not _calibration_valid(cal, info, prof) or
                                cal.get('kappa_version') != KAPPA_VERSION or
                                cal.get('copy_samples') != COPY_SAMPLES):
            cal = None
    if cal is not None and not force and cal.get('shared_devices'):
        # measured while other processes used the GPUs: measured again once the GPUs are free of them
        now = other_processes(list(devices))
        if now is not None and not any(now.values()):
            cal = None
    if cal is not None and not force and cal.get('n_devices_measured', 0) >= len(devices):
        with _lock:
            _calibrations[key] = cal
        return cal
    with _lock:
        last = _discarded.get(key)
    if (last is not None and not force and last['value'].get('n_devices_measured', 0) >= len(devices) and
            not _measure_again(last, devices)):
        return last['value']
    t_start = time.perf_counter()
    dev = f'cuda:{d0}'
    allowed = list(prof['allowed'])
    others_before = other_processes(list(devices))
    measured_rates = path_rates(module, d0, force=force, max_gpu_memory=max_gpu_memory)
    rates = measured_rates['rates']
    base = _device_rates(dev, max_gpu_memory)
    rng = np.random.default_rng(2)
    path = table_path(prof)
    # fixed time of a call and of each added GPU: a tiny problem (four target tiles) on 1 .. G GPUs
    x = rng.standard_normal((4 * gaussian_te.TILE, 40 * 120)).astype(np.float32)
    kw = dict(tau=5, history=3, segments=np.arange(0, 40 * 120, 120), gemm_path=path, split='blocks',
              tile=gaussian_te.TILE, max_gpu_memory=max_gpu_memory)
    tiny = {}
    for n_use in range(1, min(len(devices), 4) + 1):
        use = list(devices)[:n_use]
        gaussian_te.run_devices(module, x, np.arange(8), use, **kw)
        tiny[n_use] = float(np.median([gaussian_te.run_devices(module, x, np.arange(8), use, **kw)['seconds']
                                       for _ in range(5)]))
    # copy rates under G-way concurrency (the host copies share the memory bandwidth of the host) and gather passes
    # per value, on a problem larger than the CPU caches with few sources (copies and passes, little GEMM), on the
    # path of the device
    xm = rng.random((500, COPY_SAMPLES), dtype=np.float32)
    seg_m = np.arange(0, COPY_SAMPLES, 200)
    n_src = 8
    ckw = dict(tau=20, history=3, segments=seg_m, gemm_path=path, split='blocks', tile=gaussian_te.TILE,
               profile=True, max_gpu_memory=max_gpu_memory)
    copy, totals, stages_1, n_s = {}, {}, None, 0
    for n_use in range(1, len(devices) + 1):
        use = list(devices)[:n_use]
        gaussian_te.run_devices(module, xm, np.arange(n_src), use, **ckw)
        runs = [gaussian_te.run_devices(module, xm, np.arange(n_src), use, **ckw) for _ in range(3)]
        rg = runs[-1]
        n_s = rg['n_samples']
        totals[str(n_use)] = float(np.median([r['seconds'] for r in runs]))
        if n_use == 1:
            stages_1 = rg['stages'][d0]
        fills, h2ds = [], []
        for dev_i, (g0, g1) in zip(use, gaussian_te.split_tiles(xm.shape[0], n_use, gaussian_te.TILE)):
            rup = len(set(range(n_src)) | set(range(g0, g1)))
            sd = rg['stages'][dev_i]
            fills.append(rup * xm.shape[1] * 4 / max(sd['host_fill'], 1e-6))
            h2ds.append(rup * xm.shape[1] * 4 / max(sd['h2d'], 1e-6))
        copy[str(n_use)] = dict(fill=float(np.median(fills)), h2d=float(np.median(h2ds)))
    pass_keys = ('z_scores', 'gather_sources', 'gather_targets', 'partial_reduce', 'finalize', 'pair_kernel')
    pass_s = sum(stages_1[k] for k in pass_keys)
    # the gather passes differ between paths (digits of the slices, residues of the moduli, float rows), so their cost
    # per value is measured for every path on the same problem (one GPU)
    pass_by_path = {}
    for p in rates:
        kw_p = dict(ckw, gemm_path=p)
        gaussian_te.run_devices(module, xm, np.arange(n_src), [d0], **kw_p)
        sums = [sum(r['stages'][d0][k] for k in pass_keys)
                for r in (gaussian_te.run_devices(module, xm, np.arange(n_src), [d0], **kw_p) for _ in range(3))]
        pass_by_path[p] = float(np.median(sums))
    per_gpu = [max(0.0, (tiny[g] - tiny[1]) / (g - 1)) for g in tiny if g > 1]
    cal = dict(info=info, arch=prof['arch'], allowed=allowed, rates=rates, copy_rates=copy, call_s=tiny[1],
               per_gpu_s=float(np.median(per_gpu)) if per_gpu else 0.0,
               pass_s_per_value=pass_s / ((n_src + 4 * 500) * n_s), calibration_path=path, tiny_totals=tiny,
               pass_s_per_value_by_path={p: v / ((n_src + 4 * 500) * n_s) for p, v in pass_by_path.items()}, **base)
    # what the copy model misses with G GPUs copying at once (shared host memory and PCIe): a factor on the copy
    # times that makes the model meet the measured total of the copy-bound problem (bisection, 0.5 to 8)
    plan_m = gaussian_te.sample_plan(seg_m, xm.shape[1], 3, 20)
    shape_m = problem_shape(xm.shape, np.arange(n_src), 3, 20, 0, plan_m)
    shape_m.update(block=(n_src, 500), tile=gaussian_te.TILE)
    # the same problem in each input layout (variables x time, or samples x variables read in place) and split, so
    # that the factor of a call is fitted where its copies have the same pattern (one factor per layout, split and
    # GPU count; 1 .. G GPUs)
    xm_sm = np.ascontiguousarray(xm.T)
    for layout, data_l in (('vf', xm), ('sm', xm_sm)):
        for split_l in ('blocks', 'samples'):
            for n_use in range(1, len(devices) + 1):
                if n_use == 1 and split_l == 'samples':
                    continue
                use = list(devices)[:n_use]
                kw_l = dict(ckw, split=split_l, sample_major=layout == 'sm', profile=False)
                gaussian_te.run_devices(module, data_l, np.arange(n_src), use, **kw_l)
                totals[f'{layout}/{split_l}/{n_use}'] = float(np.median(
                    [gaussian_te.run_devices(module, data_l, np.arange(n_src), use, **kw_l)['seconds']
                     for _ in range(3)]))
    del xm_sm
    kappa = {}
    for k, total in totals.items():
        parts = k.split('/')
        layout_k, split_k, g_k = (parts[0], parts[1], int(parts[2])) if len(parts) == 3 else ('vf', 'blocks', int(k))
        lo, hi = 0.05, 16.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if predict(dict(cal, kappa={k: mid}), dict(shape_m, sample_major=layout_k == 'sm'), path, g_k,
                       split_k) < total:
                lo = mid
            else:
                hi = mid
        kappa[k] = float(0.5 * (lo + hi))
    cal['kappa'] = kappa
    cal['kappa_version'] = KAPPA_VERSION
    cal.update(calibration_totals=totals, n_devices_measured=len(devices), ozaki_slices=OZAKI_SLICES,
               copy_samples=COPY_SAMPLES, measured=time.strftime('%Y-%m-%d %H:%M:%S'))
    # a calibration measured while other processes ran on these GPUs (their kernels and copies inflate every
    # constant), or on contended path rates, serves this process only (it sets the GPU count and the split, which
    # change no bit); it is not cached, and a later call measures again once the GPUs are free of other processes
    others = [o for o in (others_before, other_processes(list(devices))) if o]
    cal['shared_devices'] = sorted({d for o in others for d, c in o.items() if c})
    reasons = ([f"other processes on GPU(s) {', '.join(map(str, cal['shared_devices']))}"] if cal['shared_devices']
               else []) + ([f"path rates: {measured_rates['contended']}"] if measured_rates.get('contended') else [])
    if reasons:
        _discard(key, cal, '; '.join(reasons), time.perf_counter() - t_start,
                 f"the multi-GPU calibration of GPU(s) {', '.join(map(str, devices))} was measured under contention "
                 f"({'; '.join(reasons)}); it sets the GPU count and the split of this process only and is measured "
                 f"again on a later call")
        return cal
    _cache_write(key, cal)
    with _lock:
        _calibrations[key] = cal
        _discarded.pop(key, None)
    return cal


def _rate(cal: dict, path: str, ns: int) -> float:
    r = cal['rates'][path]
    # log-linear in the source count between the thin (32) and the wide (RATE_ROWS) block, clamped outside
    f = min(1.0, max(0.0, (math.log(max(ns, 1)) - math.log(32)) / (math.log(RATE_ROWS) - math.log(32))))
    return math.exp((1 - f) * math.log(r['thin']) + f * math.log(r['wide']))


def problem_shape(data_shape, source_index, history, tau, n_conditions, plan) -> dict:
    n, n_time = data_shape
    return dict(n=n, T=n_time, ns=int(len(source_index)), k=int(history), m=int(n_conditions), N=plan.n_samples,
                n_chunks=plan.n_chunks, max_nc=plan.max_nc, src=np.unique(np.asarray(source_index, dtype=np.int64)))


def _lpt(times: list[float], n_gpus: int) -> float:
    """Largest load when items go, longest first, to the least loaded GPU."""
    loads = [0.0] * n_gpus
    for t in sorted(times, reverse=True):
        loads[loads.index(min(loads))] += t
    return max(loads)


def predict(cal: dict, shape: dict, path: str, n_gpus: int, split: str, itemsize: int = 4) -> float:
    """Predicted seconds of a call with n_gpus GPUs. An item (a block over its chunks): the fixed call time, the
    first chunk copied before any work (host fill then H2D), then the larger of the remaining copies and the work
    (GEMM at the calibrated rate of the path, gather passes per value); copy rates measured with n_gpus GPUs copying
    at once. Blocks: items assigned longest first; samples: each GPU takes a share of the chunks of the whole block,
    then the per-chunk moments come to the host, are added there and finished on one GPU."""
    from tenex import gaussian_te
    n, n_time, ns, k, N = shape['n'], shape['T'], shape['ns'], shape['k'], shape['N']
    sb, tb = shape['block'][:2]
    step = shape['block'][2] if len(shape['block']) > 2 else tb   # targets of a step of a call
    kv = k + 1
    rates = cal['copy_rates'].get(str(n_gpus)) or cal['copy_rates'][max(cal['copy_rates'], key=int)]
    kappas = cal.get('kappa') or {}
    layout = 'sm' if shape.get('sample_major') else 'vf'
    kappa = kappas.get(f'{layout}/{split}/{n_gpus}') or kappas.get(str(n_gpus))
    if kappa is None:
        same = [v for key, v in kappas.items() if key.startswith(f'{layout}/{split}/')]
        kappa = same[-1] if same else (max(kappas.values()) if kappas else 1.0)
    src = set(shape['src'].tolist())
    f0 = min(1.0, shape['max_nc'] / max(N, 1))

    def item(s_rows, rows, targets, share):
        nbytes = rows * n_time * itemsize * share
        gemm = 2.0 * s_rows * kv * targets * N * share / _rate(cal, path, s_rows)
        per_value = (cal.get('pass_s_per_value_by_path') or {}).get(path, cal['pass_s_per_value'])
        passes = per_value * (s_rows + kv * targets) * N * share
        f_first = min(1.0, f0 / share)                  # share of the item's data in its first chunk
        f_first *= min(1.0, (s_rows + min(step, targets)) / max(rows, 1))   # ... and in its first target step
        first = f_first * nbytes * (1.0 / rates['fill'] + 1.0 / rates['h2d'])
        rest = (1.0 - f_first) * nbytes / min(rates['fill'], rates['h2d'])
        return cal['call_s'] + kappa * first + max(kappa * rest, gemm + passes)

    if split == 'samples':
        if n_gpus > shape['n_chunks'] or (sb, tb) != (ns, n):
            return float('inf')
        share = math.ceil(shape['n_chunks'] / n_gpus) / shape['n_chunks']
        acc_bytes = (ns * kv * n + n * (kv + kv * (kv + 1) // 2) + 2 * ns) * 8
        moments = math.ceil(shape['n_chunks'] / n_gpus) * acc_bytes / rates['h2d']
        host_add = shape['n_chunks'] * acc_bytes / 16e9               # numpy float64 adds, about 16 GB/s
        finish = cal['call_s'] + acc_bytes / rates['h2d']
        return (n_gpus - 1) * cal['per_gpu_s'] + item(ns, n, n, share) + moments + host_add + finish
    src_blocks = [(i, min(ns, i + sb)) for i in range(0, ns, sb)]
    tile = shape.get('tile', gaussian_te.TILE)
    n_tiles = -(-n // tile)
    per_block = -(-tb // tile)
    n_tb = max(-(-n_tiles // per_block), min(n_gpus, n_tiles) if len(src_blocks) < n_gpus else 1)
    tgt = gaussian_te.split_tiles(n, n_tb, tile)
    srcs = sorted(src)
    times = []
    for s0, s1 in src_blocks:
        block_src = set(srcs[s0:s1]) if len(src_blocks) == 1 else None
        for g0, g1 in tgt:
            rows = len(block_src | set(range(g0, g1))) if block_src is not None else min(n, (s1 - s0) + (g1 - g0))
            times.append(item(s1 - s0, rows, g1 - g0, 1.0))
    return (n_gpus - 1) * cal['per_gpu_s'] + _lpt(times, n_gpus)


# Product tiles of the int8 paths (gaussian_te.run_devices): the int8 GEMMs of a block take its sources in tiles, and
# the fastest tile depends on the GPU model and on the shape of the GEMMs. The GEMM stage (s) of 12,289 sources x
# 25,258 targets x 26,021 samples (zebrafish; tiles of 256 / 512 / 1,024 / 2,048 / 4,096 sources / the whole block):
# RTX 3090 2.64 / 2.45 / 2.39 / 2.51 / 3.65 / 3.76, RTX PRO 6000 Max-Q 1.43 / 1.18 / 1.11 / 1.02 / 1.01 / 0.95; of
# 4,083 x 22,469 x 100,954 (CeNGEN, chunks of 50,477; 256 / 512 / 1,024 / 2,048 / the whole block): RTX 3090
# 3.03 / 3.62 / 4.28 / 4.65 / 4.94, RTX PRO 6000 Max-Q 1.32 / 1.20 / 1.11 / 1.09 / 1.10. The tile changes no bit, so
# a call whose GEMMs are long measures the GEMM stage of its first source block against its first target step over
# its first chunk in tiles of each candidate size, once for each GPU model, driver, cuBLAS and shape class (path,
# source rows of a block, rows of a step, samples of a chunk), and takes the fastest; the result is cached on disk and
# in memory as the path rates are. A measurement with another process on the GPU, or whose runs scatter by more than
# RATE_SPREAD_MAX, serves this process only.
TILE_SIZES = (256, 512, 1024, 2048, 4096)   # candidate product tiles (source rows), with the whole block
# GEMM seconds of a call at SLOWEST_GEMM_RATE from which a call measures its tile. The measurement takes 3 runs of the
# GEMMs of one target step and chunk of the block for each candidate (about the GEMMs of a whole call on the zebrafish
# shape, 25,258 targets in steps of 2,048), once; a call below this (the RTX 2080 Ti rate: under 10 s of GEMMs) takes
# gaussian_te.PRODUCT_TILE_SOURCES, or a tile measured before for its shape class.
TILE_MEASURE_MIN_S = 10.0
TILE_RUNS = 2                      # timed runs of each candidate tile after a warm-up run (the faster one counts)
TILE_CACHE_FORMAT = 1
_product_tiles: dict = {}          # cache key -> {'info', 'format', 'shapes': {shape key: {tile: seconds per row}}}
_product_tiles_local: dict = {}    # (cache key, shape key) -> seconds of a contended measurement (this process only)


def _tile_entry(value) -> dict:
    """{tile: seconds per source row} of a cached shape entry ({str(tile): seconds}), {} when it is malformed."""
    if not isinstance(value, dict):
        return {}
    out = {}
    for t, v in value.items():
        if not (isinstance(t, str) and t.isdigit() and _number(v, True)):
            return {}
        out[int(t)] = float(v)
    return out


def tile_seconds(module, device_index: int, shape_key: str, tiles, measure, may_measure: bool = True):
    """(seconds, status): the GEMM-stage seconds of the product tiles `tiles` of a shape class on a device ({tile:
    seconds}; None when they are not known and may_measure is False), from the cache (memory, then disk) and, for the
    tiles not measured before, from measure(tiles) ({tile: (seconds, max / min of the timed runs)}, or {} when the
    measurement could not run). status: 'cached', 'measured', 'this process only (reason)' or 'not measured
    (reason)'. The tile changes no bit, so a measured value may choose it."""
    info = device_profile(module, device_index)['info']
    key = _cache_key(info, 'product_tiles')
    with _lock:
        known = _product_tiles.get(key)
        local = dict(_product_tiles_local.get((key, shape_key), {}))
    if known is None:
        known = _cache_read(key)
        if (known is None or known.get('info') != info or known.get('format') != TILE_CACHE_FORMAT or
                not isinstance(known.get('shapes'), dict)):
            known = dict(info=info, format=TILE_CACHE_FORMAT, shapes={})
        with _lock:
            _product_tiles[key] = known
    seconds = {**_tile_entry(known['shapes'].get(shape_key)), **local}
    missing = [int(t) for t in tiles if int(t) not in seconds]
    if not missing:
        return {int(t): seconds[int(t)] for t in tiles}, 'cached' if not local else 'this process only (earlier)'
    if not may_measure:
        return None, 'not measured (short call)'
    others_before = other_processes([device_index])
    measured = measure(missing)
    if len(measured) < len(missing):
        return None, 'not measured (a candidate tile did not run)'
    others = [o for o in (others_before, other_processes([device_index])) if o]
    why = []
    if any(c for o in others for c in o.values()):
        why.append('other processes on the GPU')
    spread = max(v[1] for v in measured.values())
    if spread > RATE_SPREAD_MAX:
        why.append(f'runs scatter {spread:.2f}x (at most {RATE_SPREAD_MAX:g}x)')
    new = {int(t): float(v[0]) for t, v in measured.items()}
    if why:
        with _lock:
            _product_tiles_local[(key, shape_key)] = {**local, **new}
        status = f"this process only ({'; '.join(why)})"
    else:
        with _lock:
            entry = _tile_entry(known['shapes'].get(shape_key))
            entry.update({t: v for t, v in new.items()})
            known['shapes'][shape_key] = {str(t): v for t, v in sorted(entry.items())}
            snapshot = json.loads(json.dumps(known))
        _cache_write(key, snapshot)
        status = 'measured'
    seconds.update(new)
    return {int(t): seconds[int(t)] for t in tiles}, status


def cached_path_rates(module, device_index: int):
    """The clean path rates of a device if they are already measured and cached (memory or disk), else None; never
    measures. For information in path_choice only: no rate chooses the path."""
    prof = device_profile(module, device_index)
    key = _cache_key(prof['info'], 'path_rates')
    with _lock:
        cached = _path_rates.get(key)
    if cached is None:
        cached = _cache_read(key)
        if cached is not None and (not _cached_rates_valid(cached, prof['info'], prof) or cached.get('contended')):
            cached = None
    return cached


def choose(module, devices: list[int], shape: dict, gemm_path: str = 'auto', n_gpus: int | None = None,
           split: str = 'auto', itemsize: int = 4, max_gpu_memory=None, plan=None, precision: str = 'float64') -> dict:
    """Path, devices and split of a call. gemm_path other than 'auto', n_gpus and split override the choice.

    'auto': the path of table_path, from the precision level and properties of the GPU model (its table row and
    probes) and, for chunks longer than the int8 paths allow, the shape; never from a measured rate or the load, so a
    call takes the same path, and gives the same bits, in every process, under any load, on any GPU count and memory
    bound. When the probe of a path of that rule did not run in this call (out of memory, for example), the call
    raises a RuntimeError instead of taking another path; probes_not_run lists the probes that did not run. With
    several GPUs the calibration then gives the GPU count and split of that path (least predicted time; for
    sample-major input the blocks split on two or more GPUs is left out where the samples split can run); they change
    no bit. A call of one block of sources, one tile of targets and one chunk, or whose GEMMs take less than
    MULTI_GPU_MIN_S at SLOWEST_GEMM_RATE, stays on one GPU without the calibration, and the calibration runs within
    the device bound of the call. predicted_s holds, for information,
    the one-GPU prediction of the candidate paths of the level from
    clean rates already cached on the device (empty when none are), predictions the calibrated prediction of each GPU
    count and split, predicted_call_s that of the call as taken, and reason says why the path was taken."""
    from tenex import gaussian_te
    prof = device_profile(module, devices[0], retry=True)
    counts = [min(int(n_gpus), len(devices))] if n_gpus else list(range(1, len(devices) + 1))
    prior = table_path(prof, precision, strict=gemm_path == 'auto')
    if gemm_path != 'auto':
        path, reason = resolve_path(gemm_path, precision), 'requested'
    else:
        path = prior
        crt = CRT_PATH[precision]
        if path == crt:
            reason = 'the CRT int8 route of the level (exact sums)'
        elif prof['arch']['path'] == 'crt':            # the CRT route did not pass its probe on this device
            probe = prof['probes'][crt]
            why = probe.get('reason') or (f"error {probe['error']:.3g} above {PATH_LIMIT[crt]:g}"
                                         if probe.get('error') is not None else 'not allowed')
            reason = f"{PATH_LABEL[crt]} did not pass its probe on this device ({why}); {PATH_LABEL[path]} in its place"
        else:
            reason = f"the table path of the architecture ({prof['arch']['family']})"
    if shape['max_nc'] > 131072 and path in INT8_PATHS:
        if gemm_path != 'auto':
            raise ValueError(f"gemm_path {gemm_path!r} needs chunks of at most 131,072 samples; got {shape['max_nc']}")
        path, reason = 'dgemm', 'chunks above the 131,072 samples of the int8 paths'
    paths = [path]
    splits = [split] if split != 'auto' else ['blocks', 'samples']
    table, blocks = {}, {}
    def path_blocks(on):
        groups = gaussian_te.pair_stack_groups(shape.get('n_lags', 1), shape['k'], shape['m'])
        bound, handle, where = gaussian_te.smallest_bound(on, max_gpu_memory, groups)
        return gaussian_te.block_sizes(module, shape['ns'], shape['n'], plan, path, shape['k'], shape['m'],
                                       itemsize, bound, shape.get('tile', gaussian_te.TILE),
                                       shape.get('sample_major', False), shape.get('n_lags', 1),
                                       shape.get('out_bytes', 24), handle=handle, device=where)
    # the one-GPU rules below read the first device only, so a call that stays on one GPU makes no CUDA context on
    # the other devices of the call; the bound of every device of the GPU counts is read only when several remain
    blocks[path] = path_blocks(devices[:1])
    # clean rates already cached on the device, for information only (none is measured here)
    per_path, rates_note = {}, dict(status='not measured (rates never choose the path)')
    measured = cached_path_rates(module, devices[0])
    if measured is not None:
        whole = (shape['ns'], shape['n'])
        per_path = {p: path_seconds(measured, shape, p, whole) for p in LEVEL_PATHS[precision]
                    if p in measured['rates']}
        rates_note = dict(status='cached, for information', measured=measured.get('measured'))
    best, cal_note, cal = None, None, None
    # a call of one block of sources, one tile of targets and one chunk of samples gives no work to a second GPU
    # (either split), and a call whose GEMMs take less than MULTI_GPU_MIN_S at the slowest rate is short on any GPU:
    # such a call stays on one GPU without the calibration (the GPU count changes no bit)
    if (len(counts) > 1 and n_gpus is None and shape['n'] <= shape.get('tile', gaussian_te.TILE) and
            shape['ns'] <= blocks[path][0] and shape.get('n_chunks', 1) <= 1):
        counts = [1]
        reason += '; one GPU (one block)'
    gemm_flops = 2.0 * shape['ns'] * (shape['k'] + 1) * shape['n'] * shape['N']
    if len(counts) > 1 and n_gpus is None and gemm_flops / SLOWEST_GEMM_RATE < MULTI_GPU_MIN_S:
        counts = [1]
        reason += '; one GPU (short call)'
    if len(counts) > 1:
        blocks[path] = path_blocks(devices[:max(counts)])
        cap = gaussian_te._parse_bytes(max_gpu_memory)
        misfit_key = (_cache_key(device_profile(module, devices[0])['info'], 'calibration'), max(counts), cap)
        with _lock:
            misfit = _calibration_misfits.get(misfit_key)
        if misfit is not None:
            cal_note = dict(status='not measured', reason=misfit + ' (an earlier call of this process)')
        else:
            try:
                cal = calibrate(module, devices[:max(counts)], max_gpu_memory=max_gpu_memory)
                cal_note = (dict(status='this process only', reason=cal['contended']) if cal.get('contended')
                            else dict(status='measured', measured=cal.get('measured')))
            except gaussian_te.DeviceMemoryError as e:
                # no block of the calibration problems fits the device bound of the call: the GPUs of the call
                # without a prediction (the GPU count and the split change no bit), and not attempted again in this
                # process for the same GPU model, count and memory cap
                cal_note = dict(status='not measured', reason=str(e)[:200])
                with _lock:
                    _calibration_misfits[misfit_key] = cal_note['reason']
    if cal is not None:
        for p in paths:
            if p not in cal['rates']:
                continue
            for g in counts:
                for sp in splits:
                    if g == 1 and sp == 'samples':
                        continue
                    table[f'{p}/{g}/{sp}'] = predict(cal, dict(shape, block=blocks[p]), p, g, sp, itemsize)
        table = {key: v for key, v in table.items() if math.isfinite(v)}
        if shape.get('sample_major') and split == 'auto':
            # sample-major chunks go to a device as whole sample rows (every variable): each GPU of the blocks split
            # copies the whole input, while the samples split copies each chunk once
            table = {key: v for key, v in table.items()
                     if not (key.endswith('/blocks') and key.split('/')[1] != '1' and
                             key.replace('/blocks', '/samples') in table)}
        own = {key: v for key, v in table.items() if key.split('/')[0] == path}
        one = own.get(f'{path}/1/blocks')
        if one is not None and one < MULTI_GPU_MIN_S and n_gpus is None:
            own = {f'{path}/1/blocks': one}
            reason += '; one GPU (short call)'
        best = min(own, key=own.get) if own else None
    if best is not None:
        _, g, sp = best.split('/')
        g = int(g)
        call_s = table[best]
    else:
        g, sp = counts[-1], splits[0]
        call_s = per_path.get(path)
    return dict(path=path, devices=list(devices[:g]), split=sp, block=blocks[path], arch=prof['arch']['family'],
                prior=prior, reason=reason, predicted_s=per_path, predictions=table, predicted_call_s=call_s,
                allowed=prof['allowed'], precision=precision, rates=rates_note, calibration=cal_note,
                probes_not_run=dict(prof['not_run']))
