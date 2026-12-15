#include "device_calls_api.h"
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include "kernel_code.h"
#include "kernel_code_bindings.h"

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
