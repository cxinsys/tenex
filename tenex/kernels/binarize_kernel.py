"""Native CUDA kernels for binarization (fourth backend, alongside numpy/torch/cupy).

Two kernels, both streaming and allocation-free beyond the (n, T) output:

- ``mean_binarize_kernel``  : one block per variable. Pass 1 sums the row
  exactly (integer limbs) and takes the largest float32 value at most the exact
  mean as the threshold, pass 2 writes ``1[x > mean]``. No temporary copy of a
  row, so it never hits the sort-memory limit that ``torch.quantile`` does.
- ``threshold_binarize_kernel`` : elementwise ``1[x > thr[g]]`` for a supplied
  threshold vector with one value for each variable. Used by 'detection' (thr = 0) and by
  'median' / 'quantile' (the threshold of tenex.binarize from the order
  statistics of a chunked selection, which decides ``x > Q`` exactly).

Binarization is one memory-bound pass, so it runs on a single GPU. Large inputs
that exceed device memory are streamed in adaptive row-chunks on that one GPU
(the strategy discretize() uses), which keeps the result on the target device
with no cross-device gather (in host memory when the result does not fit the
device). Spreading the pass across GPUs is counterproductive
here. The saving is tiny and gathering the blocks back through host memory
(direct GPU-to-GPU copy is unreliable on this PCIe topology) costs far more, so
a single GPU is ~30x faster than a 4-GPU split plus gather on CeNGEN. The result
is always a torch int8 tensor.
"""
import os
import threading

import numpy as np
import torch

from tenex._current_device import cuda_available
from tenex._current_device import keeps_current_device
from tenex._device_copy import to_device

# the headers of the compiled sources (device_calls_api.h) for the run-time build of the same source
_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'csrc')

_CUDA_SRC = r"""#include "device_calls_api.h"
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>

// The float64 value of a float32 value, also of a subnormal one (the extension is built with fast math, whose
// float32 instructions take a subnormal value as zero).
__device__ __forceinline__ double exact_double(float x) {
    const unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7f800000u) != 0u) return (double)x;
    const double magnitude = (double)(bits & 0x007fffffu) * 0x1p-149;
    return (bits >> 31) ? -magnitude : magnitude;
}

// 'mean' is 1[x > S / T] with the exact sum S of the T values of a row, whatever the order of a summation. A finite
// float32 value is an integer multiple of 2^-149 below 2^128 in magnitude, so K = S 2^149 is an integer. The threads
// sum the values as integers in limbs of 16 bits (limb k counts multiples of 2^(16 k)): a value adds three pieces
// below 2^16 to three neighboring limbs, so no int64 sum overflows. The threshold is the largest float32 value v at
// most S / T: a float32 value exceeds S / T exactly when it exceeds v. The values are read from their bits, so fast
// math does not change them. The same rule as tenex.binarize and the native backend.
constexpr int kMeanLimbs = 18;
constexpr int kMeanDigits = 24;     // 384 bits hold K of every row of fewer than 2^47 values

__device__ __forceinline__ void add_mean_limbs(long long* limbs, float value) {
    const unsigned int bits = __float_as_uint(value);
    const unsigned int exponent = (bits >> 23) & 0xffu;
    const unsigned long long significand = exponent != 0u ? ((bits & 0x7fffffu) | 0x800000u) : (bits & 0x7fffffu);
    const unsigned int shift = exponent != 0u ? exponent - 1u : 0u;     // value = +-significand 2^(shift - 149)
    const unsigned long long scaled = significand << (shift & 15u);
    const int limb = static_cast<int>(shift >> 4);
    const bool negative = (bits >> 31) != 0u;
    for (int piece = 0; piece < 3; ++piece) {
        const long long part = static_cast<long long>((scaled >> (16 * piece)) & 0xffffull);
        limbs[limb + piece] += negative ? -part : part;
    }
}

// The largest float32 value at most K 2^-149 / count, K = the sum of limbs[k] 2^(16 k), as a double.
__device__ double mean_floor_threshold(const long long* limbs, long long count) {
    unsigned int digit[kMeanDigits];
    // Digits of 16 bits of K in two's complement: the carry out of the top digit is 0 or -1 (the sign of K). A
    // negative K takes the digits of -K.
    bool negative = false;
    for (int pass = 0; pass < 2; ++pass) {
        long long carry = 0;
        for (int k = 0; k < kMeanDigits; ++k) {
            const long long limb = k < kMeanLimbs ? limbs[k] : 0;
            const long long value = (negative ? -limb : limb) + carry;
            digit[k] = static_cast<unsigned int>(value & 0xffff);
            carry = (value - static_cast<long long>(digit[k])) / 65536;
        }
        if (carry >= 0) break;
        negative = true;
    }
    // |K| / count, digit by digit from the top: the quotient replaces the digits.
    const unsigned long long divisor = static_cast<unsigned long long>(count);
    unsigned long long remainder = 0;
    for (int k = kMeanDigits - 1; k >= 0; --k) {
        const unsigned long long current = (remainder << 16) | digit[k];
        digit[k] = static_cast<unsigned int>(current / divisor);
        remainder = current % divisor;
    }
    // The floor of a negative K / count is minus the ceiling of |K| / count.
    if (negative && remainder != 0) {
        for (int k = 0; k < kMeanDigits; ++k) {
            if (++digit[k] <= 0xffffu) break;
            digit[k] = 0;
        }
    }
    int top = kMeanDigits - 1;
    while (top >= 0 && digit[top] == 0) --top;
    if (top < 0) return 0.0;
    int length = 16 * top;
    for (unsigned int value = digit[top]; value != 0; value >>= 1) ++length;
    // The 24 significant bits of a float32 value: the quotient keeps them (rounded down for a positive K, up for
    // the magnitude of a negative K).
    const int drop = length > 24 ? length - 24 : 0;
    const int first = drop >> 4;
    unsigned long long window = 0;
    for (int k = 0; k < 3 && first + k < kMeanDigits; ++k) {
        window |= static_cast<unsigned long long>(digit[first + k]) << (16 * k);
    }
    unsigned long long kept = (window >> (drop & 15)) & 0xffffffull;
    bool below = (window & ((1ull << (drop & 15)) - 1ull)) != 0ull;
    for (int k = 0; k < first; ++k) below = below || digit[k] != 0u;
    if (negative && below) ++kept;
    const double magnitude = ldexp(static_cast<double>(kept), drop - 149);
    return negative ? -magnitude : magnitude;
}

constexpr int kMeanBlock = 256;

// One block of kMeanBlock threads per variable: the exact threshold of the row, then 1[x > threshold] (compared in
// float64).
__global__ void mean_binarize_kernel(
    const float* __restrict__ x,   // (n, T) row-major
    int8_t*      __restrict__ out, // (n, T)
    int n, long T)
{
    const int g = blockIdx.x;
    if (g >= n) return;
    const float* row  = x   + (long)g * T;
    int8_t*      orow = out + (long)g * T;
    const int tid = threadIdx.x, B = blockDim.x;
    long long limbs[kMeanLimbs] = {};
    for (long t = tid; t < T; t += B) add_mean_limbs(limbs, row[t]);
    __shared__ long long warp_limbs[kMeanBlock / 32][kMeanLimbs];
    __shared__ long long row_limbs[kMeanLimbs];
    __shared__ double threshold;
    for (int k = 0; k < kMeanLimbs; ++k) {
        long long sum = limbs[k];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
        if ((tid & 31) == 0) warp_limbs[tid >> 5][k] = sum;
    }
    __syncthreads();
    if (tid < kMeanLimbs) {
        long long sum = 0;
        for (int w = 0; w < (B >> 5); ++w) sum += warp_limbs[w][tid];
        row_limbs[tid] = sum;
    }
    __syncthreads();
    if (tid == 0) threshold = mean_floor_threshold(row_limbs, (long long)T);
    __syncthreads();
    const double thr = threshold;
    for (long t = tid; t < T; t += B)
        orow[t] = (exact_double(row[t]) > thr) ? (int8_t)1 : (int8_t)0;
}

// Elementwise 1[x > thr[row]] with a supplied per-variable float64 threshold.
__global__ void threshold_binarize_kernel(
    const float* __restrict__ x,   // (n, T)
    const double* __restrict__ thr, // (n,)
    int8_t*      __restrict__ out, // (n, T)
    int n, long T)
{
    const long total = (long)n * T;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (long)gridDim.x * blockDim.x) {
        const int g = (int)(i / T);
        out[i] = (exact_double(x[i]) > thr[g]) ? (int8_t)1 : (int8_t)0;
    }
}

torch::Tensor mean_binarize(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kFloat32,
                "mean_binarize expects a 2-D float32 CUDA tensor");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    const int  n = (int)x.size(0);
    const long T = (long)x.size(1);
    auto out = torch::empty({x.size(0), x.size(1)},
                            torch::dtype(torch::kInt8).device(x.device()));
    mean_binarize_kernel<<<n, kMeanBlock, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<int8_t>(), n, T);
    return out;
}

torch::Tensor threshold_binarize(torch::Tensor x, torch::Tensor thr) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kFloat32,
                "threshold_binarize expects a 2-D float32 CUDA tensor");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    thr = thr.to(torch::kFloat64).contiguous();
    const int  n = (int)x.size(0);
    const long T = (long)x.size(1);
    auto out = torch::empty({x.size(0), x.size(1)},
                            torch::dtype(torch::kInt8).device(x.device()));
    const long total = (long)n * T;
    const int  B = 256;
    const int  grid = (int)std::min<long>((total + B - 1) / B, 65535L);
    threshold_binarize_kernel<<<grid, B, 0,
                                at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), thr.data_ptr<double>(), out.data_ptr<int8_t>(), n, T);
    return out;
}

#include "kernel_code.h"
#include "kernel_code_bindings.h"

TENEX_KERNEL_CODE_MODULE(mean_binarize_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("mean_binarize", &mean_binarize, "fused per-variable mean binarize");
    m.def("threshold_binarize", &threshold_binarize, "per-variable threshold binarize");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {});
}
"""

_module = None
_lock = threading.Lock()


def _load_module():
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _module
    if _module is not None:
        return _module
    with _lock:
        if _module is not None:
            return _module
        from ._loader import selected_aot
        _mod = selected_aot("binarize_cuda")
        if _mod is not None:
            _module = _mod
            return _module
        from torch.utils.cpp_extension import load_inline
        _module = load_inline(
            name='binarize_cuda',
            cpp_sources='',
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=['-O3', '--use_fast_math'],
            extra_include_paths=[_CSRC_DIR],
            verbose=False,
        )
        return _module


def _quantile_threshold(x, q):
    """float64 per-variable thresholds (n,) of 1[x > Q(q)] with the rule of the native backend (see
    tenex.binarize), chunked to bound the selection memory (in the segments of the PyTorch allocator, beside the
    float64 thresholds of all rows)."""
    from tenex.binarize import _quantile_thresholds_torch
    from tenex.binarize import _selection_sizes
    from tenex._memory_plan import device_items
    n, T = x.shape
    # (the float64 thresholds of every row, then the selection of a chunk, as the allocator places them in its cache)
    chunk = device_items(n, lambda rows: (n * 8,) + tuple(_selection_sizes(rows)), x.device)
    from tenex._memory_plan import record_pieces
    record_pieces("binarize.threshold_chunks", n, chunk)
    thr = torch.empty(n, device=x.device, dtype=torch.float64)
    for i in range(0, n, chunk):
        thr[i:i + chunk] = _quantile_thresholds_torch(x[i:i + chunk], q)[:, 0]
    return thr


def _binarize_one_device(x, method, q):
    """Binarize a (n, T) float32 CUDA tensor on its current device -> int8 (n, T)."""
    mod = _load_module()
    x = x.contiguous()
    if method == 'mean':
        return mod.mean_binarize(x)
    if method == 'detection':
        thr = torch.zeros(x.size(0), device=x.device, dtype=torch.float64)
        return mod.threshold_binarize(x, thr)
    # median / quantile: the threshold from a chunked selection, then the compare kernel
    qq = 0.5 if method == 'median' else _check_quantile(q)
    thr = _quantile_threshold(x, qq)
    return mod.threshold_binarize(x, thr)


def _check_quantile(quantile):
    from tenex.binarize import _check_quantile as check_quantile
    return check_quantile(quantile)     # the rule of tnx.binarize: a real number in [0, 1]


def _block_sizes(method, rows, T, copied=True):
    """The tensors that the binarization of a block of ``rows`` rows of T values holds at one time on its device, in
    the order of their allocation: the float32 copy of the block (``copied``: the input is not a float32 tensor of the
    device), the float64 thresholds of 'detection', 'median' and 'quantile' with the selection of one row of the
    latter (the selection plans its own rows from the room left), and the int8 states."""
    sizes = (rows * T * 4,) if copied else ()
    if method == 'mean':
        return sizes + (rows * T,)
    if method in ('median', 'quantile'):
        from tenex.binarize import _selection_sizes
        return sizes + (rows * 8,) + _selection_sizes(1) + (rows * T,)
    return sizes + (rows * 8, rows * T)


def _binarize_chunked(x, method, q, dev, out):
    """Binarize ``(m, T)`` ``x`` on GPU ``dev`` with adaptive row-chunking.

    Writes the int8 result into ``out`` (a preallocated ``(m, T)`` int8 tensor on
    any device). Rows are independent for every method, so the input is streamed
    in row-blocks sized to the free memory of ``dev``. ``out`` is either on
    ``dev`` (same-device write) or on the host (D2H); it is never on a different
    GPU, so no unreliable GPU-to-GPU copy is issued. The current device of the
    calling thread is ``dev`` during the call and is restored afterwards.
    """
    ddev = torch.device(f'cuda:{dev}')
    with torch.cuda.device(ddev):
        m, T = x.shape
        # a block holds the tensors of _block_sizes (its values are copied unless they are a float32 tensor of the
        # device), in the segments of the PyTorch allocator (``out`` is allocated already)
        # (a float32 tensor of the device that is not contiguous goes through its contiguous copy too)
        copied = not (x.is_cuda and x.device == ddev and x.dtype == torch.float32 and x.is_contiguous())
        from tenex._memory_plan import device_items
        from tenex._memory_plan import require_room
        # (as the allocator places the blocks in its cache: the plan reads the room without emptying it)
        require_room(f"the binarization ({method}) of one row of {T:,} values", [_block_sizes(method, 1, T, copied)],
                     ddev)
        chunk = device_items(m, lambda r: _block_sizes(method, r, T, copied), ddev)
        from tenex._memory_plan import record_pieces
        record_pieces("binarize.kernel_chunks", m, chunk)
        for i in range(0, m, chunk):
            # (the rows of a CUDA input of another GPU, and the states for another device, through the host)
            res = _binarize_one_device(to_device(x[i:i + chunk], ddev), method, q)
            out[i:i + chunk] = res if out.device == ddev else to_device(res, out.device)
            # (the states of a block are released before the next block, which the plan counts alone: kept, they
            # would hold its free block of a held segment, a cached segment or the new bytes of the next one)
            del res
        torch.cuda.synchronize(ddev)


@keeps_current_device(cuda_available)
def binarize_cuda(arr, method='detection', *, device=None, devices=None, quantile=0.5):
    """Binarize a continuous ``(n, T)`` matrix with the native CUDA kernels.

    Binarization is one memory-bound pass, so a single GPU is used whenever the
    ``(n, T)`` int8 result fits in device memory. Large inputs are streamed in
    adaptive row-chunks on that one GPU, so the result stays on the target device
    with no cross-device gather. Multi-GPU is engaged only when the result is too
    large for a single GPU and several devices are supplied. Then the variables
    (rows) are split across the devices, each block streamed on its own GPU, and
    the int8 blocks gathered on the host (the result cannot live on one GPU, and
    direct GPU-to-GPU copy is unreliable on this PCIe topology). For data that
    fits a single GPU that is ~30x faster than a split plus gather, so multi-GPU
    is reserved for the out-of-core case where it is actually required.

    Parameters
    ----------
    arr        : (n, T) array of real numbers (numpy, torch or a list; data
                 of another shape, also a Python number, or without a value
                 raises ValueError), with
                 the rules of :func:`tenex.binarize.binarize`: a NaN or an
                 infinite value, also one that the float32 conversion makes,
                 raises its ValueError, and a value that is not a real number
                 TypeError.
    method     : 'detection' | 'mean' | 'median' | 'quantile'. Another name
                 raises ValueError, a name that is not a string TypeError.
    device     : CUDA device for the single-GPU compute and result (default:
                 current, or ``devices[0]`` when given), with the errors of
                 :func:`tenex.binarize.binarize`: a value that is not a device
                 raises TypeError, and another device, for example the CPU, or
                 a CUDA index that names no GPU of this host ValueError. On a
                 host without a GPU every call raises ValueError.
    devices    : GPUs available for the multi-GPU out-of-core path. Ignored while
                 the result fits a single GPU. GPU indices of this host
                 (TypeError for another type, ValueError for an index that
                 names no GPU or a repeated one), checked before any work.
    quantile   : the q of the 'quantile' method, a real number in [0, 1]
                 with the type rule of ``kp``, checked for every method.

    Returns
    -------
    (n, T) int8 torch.Tensor. On ``device`` when it fits the memory available
    there, else on the host (the single-GPU path then streams the blocks of
    rows back, the multi-GPU out-of-core path gathers them there).
    """
    if device is not None:
        # the types and texts of the errors of tnx.binarize: TypeError for a value that is not a device, ValueError
        # for a device that names no GPU of this host or is not a CUDA device, before any CUDA state is read ('cpu'
        # was taken as the current GPU)
        from tenex.binarize import _check_device
        from tenex.binarize import _parse_device
        parsed = _parse_device(device)
        _check_device(parsed, device)   # an index that names no GPU of this host: the ValueError of devices
        if parsed.type != 'cuda':
            raise ValueError("the cuda backend requires a CUDA device")
    if not torch.cuda.is_available():
        raise ValueError("the cuda backend requires a CUDA device")
    from tenex.binarize import available_binarizers
    if not isinstance(method, str):
        raise TypeError(f"method must be the name of a binarization method (str); got {method!r}")
    method = method.lower()
    if method not in available_binarizers():
        raise ValueError(f"unknown binarization '{method}'. available: {available_binarizers()}")
    q = _check_quantile(quantile)       # for every method, before any device work
    from tenex.binarize import _check_devices
    from tenex.binarize import _host_values
    from tenex.binarize import _refuse_complex
    devices = _check_devices(devices)
    _refuse_complex(arr)
    if not isinstance(arr, torch.Tensor) and isinstance(arr, (list, tuple, np.ndarray)):
        arr = _host_values(arr)         # real numbers, with the rule of tnx.binarize
    from tenex.binarize import _check_matrix
    _check_matrix(arr)                  # an (n, T) matrix
    if devices and device is None:
        device = torch.device(f'cuda:{devices[0]}')
    device = torch.device('cuda') if device is None else torch.device(device)
    if device.index is None:
        # 'cuda' without an index is the current device (as for torch tensors), for the work and the result
        device = torch.device(f'cuda:{torch.cuda.current_device()}')

    x = arr if isinstance(arr, torch.Tensor) else torch.as_tensor(arr)
    x = x.float()
    from tenex.binarize import _refuse_nonfinite
    _refuse_nonfinite(x, arr)           # NaN or infinite values: the ValueError of the engine
    n, T = x.shape

    ids = list(devices) if devices else None

    # Multi-GPU only when the int8 result and the work of one row (its float32 values, its states and the work of
    # the method, as _binarize_chunked plans them) cannot fit a single GPU, in the segments of the PyTorch
    # allocator as it places them in its cache (the plans read the room without emptying it). The blocks are gathered
    # on the host because the whole result exceeds one GPU anyway.
    from tenex._memory_plan import device_fits
    least = (n * T,) + _block_sizes(method, 1, T)
    from tenex._memory_plan import record_route
    if ids and len(ids) > 1 and not device_fits(least, device):
        record_route("binarize.multi_gpu")
        bounds = np.linspace(0, n, len(ids) + 1).astype(int)
        ranges = [(int(bounds[k]), int(bounds[k + 1])) for k in range(len(ids))
                  if bounds[k + 1] > bounds[k]]
        out = torch.empty((n, T), dtype=torch.int8)          # host
        from tenex._worker_pool import Progress
        from tenex._worker_pool import run_threads
        rows = Progress(n)

        def _worker(dev, lo, hi):
            _binarize_chunked(x[lo:hi], method, q, dev, out[lo:hi])
            rows.add(hi - lo)

        # (the first error of a device is raised after the join, then a row that no device finished)
        run_threads(_worker, [(ids[k], lo, hi) for k, (lo, hi) in enumerate(ranges)], stop=rows.stop)
        rows.check('the multi-GPU binarization')
        return out

    # Single-GPU: result on `device` when it and the work of one row fit there (adaptive input row-chunking, no
    # host copy), else on the host (the blocks are copied back as they are done).
    on_device = device_fits(least, device)
    record_route("binarize.result_on_device" if on_device else "binarize.result_on_host")
    out = torch.empty((n, T), dtype=torch.int8, device=device if on_device else 'cpu')
    _binarize_chunked(x, method, q, device.index if device.index is not None else 0, out)
    return out
