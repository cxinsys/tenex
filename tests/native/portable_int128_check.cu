// Device checks of the 128-bit integers of portable_int128.h (tests/test_portable_int128.py).
//
// Built by nvcc twice: as it is (the built-in 128-bit types of the host compiler, in host and device code) and with
// TENEX_FORCE_NO_INT128 (the classes U128 and I128 in host and device code, the code that nvcc compiles with cl as
// host compiler). One function of host and device code computes a digest of the arithmetic of tnx_uint128 and
// tnx_int128, of the bit scans and of the 64-bit products of the canonical histogram TE, and of the order of the host
// sort of the curves; the host and one thread of the device run it on the same operands. Both builds print the
// digests of the host and of the device (or "none" without a usable device), which must all be equal.
#include <cstdint>
#include <cstdio>

#include <cuda_runtime.h>

#include "histogram_te_canonical.h"
#include "portable_int128.h"
#include "trajectory/curve/curve_host_order.h"

#ifndef CHECK_ITERATIONS
#define CHECK_ITERATIONS 4096
#endif

namespace {

struct Digest {
    uint64_t state = 0x9e3779b97f4a7c15ull;
    uint64_t value = 1469598103934665603ull;   // FNV-1a over the result words
    __host__ __device__ uint64_t next() {     // SplitMix64
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    __host__ __device__ void mix(uint64_t word) {
        for (int i = 0; i < 8; ++i) {
            value ^= (word >> (8 * i)) & 0xff;
            value *= 1099511628211ull;
        }
    }
    __host__ __device__ void mix(tnx_uint128 word) {
        mix(static_cast<uint64_t>(word));
        mix(static_cast<uint64_t>(word >> 64));
    }
    __host__ __device__ void mix(tnx_int128 word) { mix(static_cast<tnx_uint128>(word)); }
};

__host__ __device__ uint64_t wide_digest(int iterations) {
    Digest d;
    for (int i = 0; i < iterations; ++i) {
        const uint64_t a1 = d.next(), a2 = d.next(), a3 = d.next(), a4 = d.next();
        const int shift = static_cast<int>(a1 % 128);
        const tnx_uint128 x = (static_cast<tnx_uint128>(a1) << 64) | static_cast<tnx_uint128>(a2);
        const tnx_uint128 y = (static_cast<tnx_uint128>(a3) << 64 >> (a4 % 120)) | static_cast<tnx_uint128>(a4 | 1u);
        d.mix(x + y); d.mix(x - y); d.mix(x * y); d.mix(x << shift); d.mix(x >> shift);
        d.mix(x & y); d.mix(x | y); d.mix(x ^ y); d.mix(x / y); d.mix(x % y);
        d.mix(static_cast<uint64_t>(x < y) | static_cast<uint64_t>(x == y) << 1);
        const tnx_int128 p = static_cast<tnx_int128>(x), q = static_cast<tnx_int128>(y);
        d.mix(p + q); d.mix(p - q); d.mix(p * q); d.mix(-p);
        if (!(q == static_cast<tnx_int128>(-1))) {
            d.mix(p / q);
            d.mix(p % q);
        }
        d.mix(static_cast<uint64_t>(p < q));
        uint64_t high = 0, low = 0;
        histogram_te::canonical::mul64(a1, a2, high, low);
        d.mix(high); d.mix(low);
        d.mix(tnx_wide::multiply_high64(a3, a4));
        d.mix(static_cast<uint64_t>(tnx_wide::count_leading_zeros64(a1 | 1u)));
        d.mix(static_cast<uint64_t>(tnx_wide::count_trailing_zeros64(a2 | (uint64_t{1} << 63))));
        d.mix(static_cast<uint64_t>(tnx_wide::count_set_bits32(static_cast<uint32_t>(a3))));
        if (i % 64 == 0) {
            tnx_traj::curve::host_order::OrderSlot slots[41];
            for (int k = 0; k < 41; ++k) slots[k] = {static_cast<double>(d.next() % 9) + (k % 3 == 0 ? 0.0 : 0.5), k};
            const bool ordered = tnx_traj::curve::host_order::order_slots_as_host(slots, 41);
            d.mix(static_cast<uint64_t>(ordered ? 1 : 0));
            for (int k = 0; k < 41; ++k) d.mix(static_cast<uint64_t>(slots[k].index));
        }
    }
    return d.value;
}

__global__ void wide_digest_kernel(int iterations, unsigned long long* out) {
    *out = static_cast<unsigned long long>(wide_digest(iterations));
}

}  // namespace

int main() {
    const uint64_t host = wide_digest(CHECK_ITERATIONS);
    char device_text[32] = "none";
    unsigned long long* out = nullptr;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0 && cudaMalloc(&out, sizeof *out) == cudaSuccess) {
        wide_digest_kernel<<<1, 1>>>(CHECK_ITERATIONS, out);
        unsigned long long device = 0;
        if (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(&device, out, sizeof device, cudaMemcpyDeviceToHost) == cudaSuccess)
            std::snprintf(device_text, sizeof device_text, "%016llx", device);
        cudaFree(out);
    }
    std::printf("int128 %d host %016llx device %s\n", TENEX_HAS_INT128, static_cast<unsigned long long>(host),
                device_text);
    return 0;
}
