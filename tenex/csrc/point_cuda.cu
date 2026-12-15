// Native engine of POINT (Julian Lee, 2025), histogram density: infer_network(method='point').
//
// One call runs whole targets (forward selection with surrogate tests, backward elimination, final joint test) in
// C++ on device-resident data. Every entropy sum is an integer sum of table[c] = c * (the sum of rint(log2(p) * 2^s)
// over the prime factors p of c), with log2 correctly rounded by an integer algorithm, so the numerators have the
// same bits on any GPU, kernel path, block size, number of workers and number of GPUs, and sums that are equal
// mathematically are equal integers (host_table). Permutations: 'device' replicates the torch CUDA stream of
// torch.randint(0, 2^62, (Q, n), generator seeded by SeedSequence(seed, target, stage, step, offset)) followed by a
// stable argsort, with a fixed launch grid (default 272 blocks, the grid of torch on a 68-SM, 1024-thread/SM
// device), so the stream does not depend on the GPU; 'shared' replicates numpy.random.default_rng(seed).permutation
// in the reference order (one host stream over the targets in order).
// (the one definition of the stage state of the launch reserve in this extension, kernel_stack_stage.h)
#define TENEX_KERNEL_STACK_STAGE_DEFINE
#include "kernel_stack_stage.h"
#include "device_calls_api.h"
#include <torch/extension.h>
#include "test_hooks.h"
#include "kernel_stack_bindings.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/cub.cuh>
#include "philox4x32.h"
#include "portable_int128.h"
#ifndef TENEX_WITH_CUDA
#define TENEX_WITH_CUDA 1       // (the CUDA part of the memory model below)
#endif
#include "pseudotime_memory.h"
#include "thread_group.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;
using torch::Tensor;
typedef unsigned long long ull;
typedef tnx_uint128 u128;

#define CK(x)                                                                                                     \
    do {                                                                                                          \
        cudaError_t e_ = (x);                                                                                     \
        if (e_ != cudaSuccess)                                                                                    \
            throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(e_) + " at line " +         \
                                     std::to_string(__LINE__));                                                   \
    } while (0)

static const uint64_t MASK62 = (1ULL << 62) - 1;
static const unsigned EMPTY_KEY = 0xFFFFFFFFu;

// ------------------------------------------------------------------------------------------------ host arithmetic
// (a * b) >> 126 for a, b < 2^128 with a * b < 2^254
static inline u128 mul_shr126(u128 a, u128 b) {
    uint64_t a0 = (uint64_t)a, a1 = (uint64_t)(a >> 64), b0 = (uint64_t)b, b1 = (uint64_t)(b >> 64);
    u128 p00 = (u128)a0 * b0, p01 = (u128)a0 * b1, p10 = (u128)a1 * b0, p11 = (u128)a1 * b1;
    u128 mid = p01 + p10;
    u128 mid_carry = (mid < p01) ? ((u128)1 << 64) : 0;
    u128 lo = p00 + (mid << 64);
    u128 c1 = (lo < p00) ? 1 : 0;
    u128 hi = p11 + (mid >> 64) + mid_carry + c1;
    return (hi << 2) | (lo >> 126);
}

static inline int bitlen128(u128 v) {
    uint64_t h = (uint64_t)(v >> 64), l = (uint64_t)v;
    if (h) return 128 - tnx_wide::count_leading_zeros64(h);
    if (l) return 64 - tnx_wide::count_leading_zeros64(l);
    return 0;
}

// correctly rounded double of log2(c) for an integer c >= 1 (integer squaring algorithm, 120 fraction bits)
double cr_log2_u64(uint64_t c) {
    if (c <= 1) return 0.0;
    int e = 63 - tnx_wide::count_leading_zeros64(c);
    if ((c & (c - 1)) == 0) return (double)e;
    u128 y = ((u128)c) << (126 - e);  // c / 2^e in (1, 2), Q2.126
    const int NB = 120;
    u128 f = 0;
    for (int i = 0; i < NB; i++) {
        y = mul_shr126(y, y);
        f <<= 1;
        if (y >> 127) {
            y >>= 1;
            f |= 1;
        }
    }
    u128 V = ((u128)e << NB) + f;
    int drop = bitlen128(V) - 53;
    u128 mant = V >> drop;
    u128 rem = V & (((u128)1 << drop) - 1);
    u128 half = (u128)1 << (drop - 1);
    if (rem > half || (rem == half && (mant & 1))) mant += 1;
    return std::ldexp((double)(uint64_t)mant, drop - NB);
}

int table_shift(int64_t L) {
    double lg = std::max(cr_log2_u64((uint64_t)std::max<int64_t>(L, 2)), 1.0);
    double v = (double)L * lg + 2.0;
    int k = 0;
    while (std::ldexp(1.0, k) < v) k++;  // k = ceil(log2(v))
    return 61 - k;
}

// table[c] = c * (the sum of rint(log2(p) * 2^shift) over the prime factors p of c, with multiplicity). A sum of
// table entries is the sum over the primes of (an integer exponent) * rint(log2(p) * 2^shift), and two sums of
// c log2(c) that are equal mathematically have the same exponent of every prime (the logarithms of the primes are
// linearly independent over the rationals), so they are equal integers: ties are exact.
std::vector<int64_t> host_table(int64_t L, int shift) {
    TORCH_CHECK(L < ((int64_t)1 << 32), "POINT takes fewer than 2^32 samples");
    std::vector<int64_t> t(L + 1, 0);
    if (L < 2) return t;
    const double sc = std::ldexp(1.0, shift);
    std::vector<uint32_t> factor(L + 1, 0);  // the smallest prime factor
    std::vector<int64_t> lg(L + 1, 0);       // the sum of rint(log2(p) * 2^shift) over the prime factors
    for (int64_t c = 2; c <= L; c++) {
        if (factor[c] == 0) {
            for (int64_t j = c; j <= L; j += c)
                if (factor[j] == 0) factor[j] = (uint32_t)c;
            lg[c] = (int64_t)std::nearbyint(cr_log2_u64((uint64_t)c) * sc);
        } else {
            lg[c] = lg[c / factor[c]] + lg[factor[c]];
        }
        t[c] = c * lg[c];
    }
    return t;
}

// numpy SeedSequence(entropy).generate_state(n_words64, uint64) for entropy words < 2^32 (pool size 4)
std::vector<uint64_t> seedseq_u64(const std::vector<uint64_t>& entropy_in, int n_words64) {
    std::vector<uint32_t> ent;
    for (uint64_t v : entropy_in) {
        if (v == 0) {
            ent.push_back(0);
            continue;
        }
        while (v) {
            ent.push_back((uint32_t)(v & 0xFFFFFFFFu));
            v >>= 32;
        }
    }
    const uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu, MULT_B = 0x58f38dedu;
    const uint32_t MIX_L = 0xca01f9ddu, MIX_R = 0x4973f715u;
    uint32_t hc = INIT_A;
    auto hashmix = [&](uint32_t v) {
        v ^= hc;
        hc *= MULT_A;
        v *= hc;
        v ^= v >> 16;
        return v;
    };
    auto mix = [&](uint32_t x, uint32_t y) {
        uint32_t r = MIX_L * x - MIX_R * y;
        r ^= r >> 16;
        return r;
    };
    uint32_t pool[4];
    for (int i = 0; i < 4; i++) pool[i] = hashmix(i < (int)ent.size() ? ent[i] : 0u);
    for (int s = 0; s < 4; s++)
        for (int d = 0; d < 4; d++)
            if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    for (size_t s = 4; s < ent.size(); s++)
        for (int d = 0; d < 4; d++) pool[d] = mix(pool[d], hashmix(ent[s]));
    std::vector<uint32_t> st(2 * n_words64);
    uint32_t hb = INIT_B;
    for (int i = 0; i < 2 * n_words64; i++) {
        uint32_t v = pool[i % 4];
        v ^= hb;
        hb *= MULT_B;
        v *= hb;
        v ^= v >> 16;
        st[i] = v;
    }
    std::vector<uint64_t> out(n_words64);
    for (int i = 0; i < n_words64; i++) out[i] = (uint64_t)st[2 * i] | ((uint64_t)st[2 * i + 1] << 32);
    return out;
}

uint64_t key_seed(const std::vector<uint64_t>& parts) { return seedseq_u64(parts, 1)[0] & MASK62; }

// numpy PCG64 (XSL-RR 128/64) seeded as default_rng(seed); random_interval and Generator.permutation(n)
struct Pcg64 {
    u128 state = 0, inc = 0;
    bool has32 = false;
    uint32_t u32 = 0;
    static u128 mult() { return ((u128)0x2360ED051FC65DA4ULL << 64) | (u128)0x4385DF649FCCF645ULL; }
    void step() { state = state * mult() + inc; }
    explicit Pcg64(uint64_t seed) {
        std::vector<uint64_t> v = seedseq_u64({seed}, 4);
        u128 s = ((u128)v[0] << 64) | v[1], i = ((u128)v[2] << 64) | v[3];
        state = 0;
        inc = (i << 1) | 1;
        step();
        state += s;
        step();
    }
    uint64_t next64() {
        step();
        uint64_t hi = (uint64_t)(state >> 64), lo = (uint64_t)state;
        unsigned rot = (unsigned)(hi >> 58);
        uint64_t x = hi ^ lo;
        return (x >> rot) | (x << ((64 - rot) & 63));
    }
    uint32_t next32() {
        if (has32) {
            has32 = false;
            return u32;
        }
        uint64_t n = next64();
        has32 = true;
        u32 = (uint32_t)(n >> 32);
        return (uint32_t)(n & 0xFFFFFFFFu);
    }
    uint64_t interval(uint64_t mx) {
        if (mx == 0) return 0;
        uint64_t mask = mx;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        uint64_t v;
        if (mx <= 0xFFFFFFFFULL) {
            while ((v = (next32() & mask)) > mx) {
            }
        } else {
            while ((v = (next64() & mask)) > mx) {
            }
        }
        return v;
    }
    void permutation(int64_t n, int* out) {
        for (int64_t i = 0; i < n; i++) out[i] = (int)i;
        for (int64_t i = n - 1; i >= 1; i--) {
            int64_t j = (int64_t)interval((uint64_t)i);
            std::swap(out[i], out[j]);
        }
    }
};

// ------------------------------------------------------------------------------------------------ keyed bijection
// rng='bijection' (no sort, no stored keys): row r of the stream with 64-bit key K is a permutation pi_r of [0, n).
// Every value is a pure function of (K, r, position), so any launch shape, chunking, number of GPUs and GPU model give
// the same bits. SplitMix64 outputs with state K: s(t) = mix64(K + t 0x9E3779B97F4A7C15), mix64 the Mix13 finalizer
// (Stafford 2011; Steele, Lea and Flood, OOPSLA 2014).
//  - n <= fy_max: Fisher-Yates (Durstenfeld) from i = n - 1 down to 1, j_i uniform in [0, i] by Lemire's bounded
//    method (ACM TOMACS 2019, rejection, unbiased) on u(i, 0), u(i, 1), ... with u(i, k) = mix64(K_r + (2^32 i + k
//    + 1) 0x9E3779B97F4A7C15) and K_r = s(r + 1): every j_i has its own counters, so all draws of a row are made in
//    parallel and only the swaps are sequential; O(n) per row, the row in shared memory.
//  - n > fy_max: keyed generalized Feistel network on Z_a x Z_c (Black and Rogaway, CT-RSA 2002), a = ceil(sqrt(n)),
//    c = ceil(n / a) (+1 when a and c are both odd, so that both parities are reachable), restricted to [0, n) by
//    cycle walking (apply the network again while the value is >= n; a c - n < 2a, so a walk is rare). The value
//    x = h c + l (h < a, l < c) passes `rounds` rounds; a round with moduli (mh, ml) maps (h, l) to
//    (l, (h + F(l)) mod mh) and swaps the moduli, F(l) = floor(mix64(l ^ k_i) mh / 2^64), round keys
//    k_i = s(r rounds + i + 1). One row costs O(n), a value at one position O(rounds).
static const int BIJ_MAX_ROUNDS = 32;
static const uint64_t BIJ_GAMMA = 0x9E3779B97F4A7C15ULL;

__host__ __device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__host__ __device__ __forceinline__ uint64_t mulhi64(uint64_t x, uint64_t y) {
#ifdef __CUDA_ARCH__
    return __umul64hi(x, y);
#elif !TENEX_HAS_INT128
    return tnx_wide::multiply_high64(x, y);
#else
    return (uint64_t)(((unsigned __int128)x * y) >> 64);
#endif
}

__host__ __device__ __forceinline__ uint64_t bij_round_key(uint64_t K, uint64_t row, int rounds, int i) {
    return mix64(K + (row * (uint64_t)rounds + (uint64_t)i + 1) * BIJ_GAMMA);
}

struct BijDom {
    uint32_t n, a, c;
    int rounds;
    int fy;  // 1: Fisher-Yates row (n <= fy_max)
};

static inline BijDom bij_dom(int64_t n, int rounds, int64_t fy_max) {
    TORCH_CHECK(n >= 1 && n < (1LL << 31), "bijection domain out of range");
    TORCH_CHECK(rounds >= 1 && rounds <= BIJ_MAX_ROUNDS, "bij_rounds out of range");
    uint64_t a = (uint64_t)std::sqrt((double)n);
    while (a * a < (uint64_t)n) a++;
    while (a > 1 && (a - 1) * (a - 1) >= (uint64_t)n) a--;
    uint64_t c = ((uint64_t)n + a - 1) / a;
    if ((a & 1) && (c & 1)) c++;
    TORCH_CHECK(fy_max <= 6144, "bij_fy_max above 6144 (Fisher-Yates rows use 8 n bytes of shared memory)");
    return BijDom{(uint32_t)n, (uint32_t)a, (uint32_t)c, rounds, n <= fy_max ? 1 : 0};
}

__host__ __device__ __forceinline__ uint64_t fy_row_key(uint64_t K, uint64_t r) { return mix64(K + (r + 1) * BIJ_GAMMA); }

// j_i of Fisher-Yates step i (uniform in [0, i]) of the row with key Kr
__host__ __device__ __forceinline__ uint32_t fy_draw(uint64_t Kr, uint32_t i) {
    const uint64_t s = (uint64_t)i + 1, base = (uint64_t)i << 32;
    uint64_t k = 0;
    uint64_t u = mix64(Kr + (base + (++k)) * BIJ_GAMMA);
    uint64_t lo = u * s, hi = mulhi64(u, s);
    if (lo < s) {
        uint64_t thr = (0ULL - s) % s;
        while (lo < thr) {
            u = mix64(Kr + (base + (++k)) * BIJ_GAMMA);
            lo = u * s;
            hi = mulhi64(u, s);
        }
    }
    return (uint32_t)hi;
}

// Fisher-Yates row r of [0, n) in p (host reference; p holds 0 .. n - 1 on entry)
static inline void fy_row_host(uint64_t K, uint64_t r, uint32_t n, int* p) {
    uint64_t Kr = fy_row_key(K, r);
    for (uint32_t i = n - 1; i >= 1; i--) {
        uint32_t j = fy_draw(Kr, i);
        int v = p[i];
        p[i] = p[j];
        p[j] = v;
    }
}

// one pass of the network on [0, a c)
__host__ __device__ __forceinline__ uint32_t bij_net(uint32_t x, uint32_t a, uint32_t c, int rounds,
                                                     const uint64_t* k) {
    uint32_t h = x / c, l = x - h * c, mh = a, ml = c;
    for (int i = 0; i < rounds; i++) {
        uint32_t f = (uint32_t)mulhi64(mix64((uint64_t)l ^ k[i]), (uint64_t)mh);
        uint32_t t = h + f;
        if (t >= mh) t -= mh;
        h = l;
        l = t;
        uint32_t m = mh;
        mh = ml;
        ml = m;
    }
    return h * ml + l;
}

__host__ __device__ __forceinline__ uint32_t bij_apply(uint32_t j, const BijDom& d, const uint64_t* k) {
    uint32_t y = bij_net(j, d.a, d.c, d.rounds, k);
    while (y >= d.n) y = bij_net(y, d.a, d.c, d.rounds, k);
    return y;
}

// inverse pass of the network: the rounds backwards, (h, l) of a round from (l, (h + F(l)) mod mh)
__host__ __device__ __forceinline__ uint32_t bij_net_inv(uint32_t y, uint32_t a, uint32_t c, int rounds,
                                                         const uint64_t* k) {
    uint32_t mh = (rounds & 1) ? c : a, ml = (rounds & 1) ? a : c;  // moduli after the last round
    uint32_t h = y / ml, l = y - h * ml;
    for (int i = rounds - 1; i >= 0; i--) {
        const uint32_t pmh = ml, pml = mh;  // moduli before round i
        const uint32_t pl = h;
        const uint32_t f = (uint32_t)mulhi64(mix64((uint64_t)pl ^ k[i]), (uint64_t)pmh);
        h = l >= f ? l - f : l + pmh - f;
        l = pl;
        mh = pmh;
        ml = pml;
    }
    return h * ml + l;
}

// pi^-1(y) of a network row: cycle walking backwards (the first value of the backward orbit below n)
__host__ __device__ __forceinline__ uint32_t bij_apply_inv(uint32_t y, const BijDom& d, const uint64_t* k) {
    uint32_t x = bij_net_inv(y, d.a, d.c, d.rounds, k);
    while (x >= d.n) x = bij_net_inv(x, d.a, d.c, d.rounds, k);
    return x;
}

// ------------------------------------------------------------------------------------------------ device helpers
__device__ __forceinline__ long long block_sum_ll(long long v, long long* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    long long t = 0;
    if (threadIdx.x < 32) {
        t = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    }
    __syncthreads();
    return t;
}

__device__ __forceinline__ unsigned hash32(unsigned k) {
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    k ^= k >> 16;
    return k;
}

__device__ __forceinline__ void ht_add(unsigned* keys, int* cnt, unsigned mask, unsigned k, int c) {
    unsigned h = hash32(k) & mask;
    while (true) {
        unsigned prev = atomicCAS(&keys[h], EMPTY_KEY, k);
        if (prev == EMPTY_KEY || prev == k) {
            atomicAdd(&cnt[h], c);
            return;
        }
        h = (h + 1) & mask;
    }
}

// ------------------------------------------------------------------------------------------------ fold kernels
// key of element t (row q = t / L, sample i): ids[t] * r + field[q * fstride + i]
__global__ void k_mark(const int* __restrict__ ids, const uint8_t* __restrict__ field, int64_t fstride,
                       const uint8_t* const* __restrict__ fptr, int64_t L, int64_t N, int r,
                       int* __restrict__ present) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / L, i = t - q * L;
        int64_t id = ids ? ids[t] : 0;
        present[id * r + (fptr ? fptr[q][i] : field[q * fstride + i])] = 1;
    }
}

__global__ void k_map(const int* __restrict__ ids, const uint8_t* __restrict__ field, int64_t fstride,
                      const uint8_t* const* __restrict__ fptr, int64_t L, int64_t N, int r,
                      const int* __restrict__ scan, int* __restrict__ out) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / L, i = t - q * L;
        int64_t id = ids ? ids[t] : 0;
        out[t] = scan[id * r + (fptr ? fptr[q][i] : field[q * fstride + i])] - 1;
    }
}

// relabel by hashing when the key space is much larger than the samples: the ids are dense in [0, m) but not in key
// order; every sum depends only on the partition, so the integers are the same as with the present flags
__global__ void k_hash_insert(const int* __restrict__ ids, const uint8_t* __restrict__ field, int64_t fstride,
                              const uint8_t* const* __restrict__ fptr, int64_t L, int64_t N, int r,
                              unsigned long long* __restrict__ table, int64_t mask, int* __restrict__ slot) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / L, i = t - q * L;
        unsigned long long key = (unsigned long long)(ids ? ids[t] : 0) * (unsigned long long)r +
                                 (fptr ? fptr[q][i] : field[q * fstride + i]);
        unsigned long long h = key * 0x9E3779B97F4A7C15ULL;
        int64_t sl = (int64_t)((h >> 20) & (unsigned long long)mask);
        while (true) {
            unsigned long long prev = atomicCAS(&table[sl], ~0ULL, key);
            if (prev == ~0ULL || prev == key) break;
            sl = (sl + 1) & mask;
        }
        slot[t] = (int)sl;
    }
}

__global__ void k_hash_flags(const unsigned long long* __restrict__ table, int64_t H, int* __restrict__ flags) {
    for (int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; k < H; k += (int64_t)gridDim.x * blockDim.x)
        flags[k] = table[k] != ~0ULL;
}

__global__ void k_hash_map(const int* __restrict__ slot, const int* __restrict__ scan, int64_t N,
                           int* __restrict__ out) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x)
        out[t] = scan[slot[t]];
}

// ids of Q rows: q * m + ids[i]
__global__ void k_rep_ids(const int* __restrict__ ids, int64_t L, int64_t N, int m, int* __restrict__ out) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / L;
        out[t] = (int)(q * m) + ids[t - q * L];
    }
}

__global__ void k_amap(const int* __restrict__ ida, const int* __restrict__ idb, int64_t L, int* __restrict__ amap) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < L; i += (int64_t)gridDim.x * blockDim.x)
        amap[ida[i]] = idb[i];
}

__global__ void k_hist(const int* __restrict__ ids, int64_t N, int* __restrict__ cnt) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x)
        atomicAdd(&cnt[ids[i]], 1);
}

// the same counts through one shared-memory histogram of the K ids per block (few ids: no contended global atomics)
__global__ void k_hist_smem(const int* __restrict__ ids, int64_t N, int K, int* __restrict__ cnt) {
    extern __shared__ int hs[];
    for (int k = threadIdx.x; k < K; k += blockDim.x) hs[k] = 0;
    __syncthreads();
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x)
        atomicAdd(&hs[ids[i]], 1);
    __syncthreads();
    for (int k = threadIdx.x; k < K; k += blockDim.x)
        if (hs[k]) atomicAdd(&cnt[k], hs[k]);
}

__global__ void k_sumtab(const int* __restrict__ cnt, int64_t K, const long long* __restrict__ tab,
                         ull* __restrict__ out) {
    __shared__ long long red[32];
    long long s = 0;
    for (int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; k < K; k += (int64_t)gridDim.x * blockDim.x)
        s += tab[cnt[k]];
    s = block_sum_ll(s, red);
    if (threadIdx.x == 0 && s) atomicAdd(out, (ull)s);
}

// per-row sum of table[count] over the distinct ids of each row: the first sample of an id to claim it adds its
// count (the counts are reset to zero on the way). grid (gx, Q), rows of L samples.
__global__ void k_claim(const int* __restrict__ ids, int64_t L, int* __restrict__ cnt,
                        const long long* __restrict__ tab, ull* __restrict__ out) {
    __shared__ long long red[32];
    int q = blockIdx.y;
    const int* id = ids + (int64_t)q * L;
    long long s = 0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < L; i += (int64_t)gridDim.x * blockDim.x) {
        int c = atomicExch(&cnt[id[i]], 0);
        if (c) s += tab[c];
    }
    s = block_sum_ll(s, red);
    if (threadIdx.x == 0 && s) atomicAdd(&out[q], (ull)s);
}

// ------------------------------------------------------------------------------------------------ CMI kernels
// rows b: candidate row X[row_of[b]] against the prefix ids of set set_of[b] (idsets row stride L).
// numerator[b] = (Sa - S1) - (Sb - S2) with Sa = sum table[c(ida, x)], Sb = sum table[c(idb, x)]
__global__ void k_cmi_smem(const int* __restrict__ idsets, const int* __restrict__ set_of, int64_t L,
                           const uint8_t* __restrict__ X, int64_t ldx, const int* __restrict__ row_of,
                           const int* __restrict__ amap, int R, int Ka, int Kb, const long long* __restrict__ tab,
                           long long S1, long long S2, long long* __restrict__ out, int copies, int unroll,
                           const int* __restrict__ bidx) {
    // copies > 1: one (ida, x) histogram per warp group (less contention for small key spaces), added afterwards
    extern __shared__ int sh[];
    __shared__ long long red[32];
    int* ha = sh;
    int* hb = sh + (int64_t)copies * Ka;
    int b = blockIdx.x;
    for (int k = threadIdx.x; k < copies * Ka + Kb; k += blockDim.x) sh[k] = 0;
    __syncthreads();
    const int* ids = idsets + (int64_t)(set_of ? set_of[b] : 0) * L;
    const uint8_t* x = X + (int64_t)row_of[b] * ldx;
    int* hw = ha + (int64_t)((threadIdx.x >> 5) % copies) * Ka;
    int64_t i = threadIdx.x;
    if (unroll == 2) {
        // eight independent load pairs in flight per thread before the atomics (same counts)
        const int64_t bd = blockDim.x;
        for (; i + 7 * bd < L; i += 8 * bd) {
            int a[8], v[8];
#pragma unroll
            for (int u = 0; u < 8; u++) a[u] = ids[i + u * bd];
#pragma unroll
            for (int u = 0; u < 8; u++) v[u] = x[i + u * bd];
#pragma unroll
            for (int u = 0; u < 8; u++) atomicAdd(&hw[a[u] * R + v[u]], 1);
        }
    }
    if (unroll) {
        // four independent load pairs in flight per thread before the atomics (same counts)
        const int64_t bd = blockDim.x;
        for (; i + 3 * bd < L; i += 4 * bd) {
            int a0 = ids[i], a1 = ids[i + bd], a2 = ids[i + 2 * bd], a3 = ids[i + 3 * bd];
            int v0 = x[i], v1 = x[i + bd], v2 = x[i + 2 * bd], v3 = x[i + 3 * bd];
            atomicAdd(&hw[a0 * R + v0], 1);
            atomicAdd(&hw[a1 * R + v1], 1);
            atomicAdd(&hw[a2 * R + v2], 1);
            atomicAdd(&hw[a3 * R + v3], 1);
        }
    }
    for (; i < L; i += blockDim.x) atomicAdd(&hw[ids[i] * R + x[i]], 1);
    __syncthreads();
    if (copies > 1) {
        for (int k = threadIdx.x; k < Ka; k += blockDim.x) {
            int c = ha[k];
            for (int w = 1; w < copies; w++) c += ha[(int64_t)w * Ka + k];
            ha[k] = c;
        }
        __syncthreads();
    }
    long long sa = 0;
    for (int k = threadIdx.x; k < Ka; k += blockDim.x) {
        int c = ha[k];
        if (c) {
            sa += tab[c];
            atomicAdd(&hb[amap[k / R] * R + k % R], c);
        }
    }
    __syncthreads();
    long long sb = 0;
    for (int k = threadIdx.x; k < Kb; k += blockDim.x) sb += tab[hb[k]];
    sa = block_sum_ll(sa, red);
    sb = block_sum_ll(sb, red);
    if (threadIdx.x == 0) out[bidx ? bidx[b] : b] = (sa - S1) - (sb - S2);
}

__global__ void k_hist_a(const int* __restrict__ idsets, const int* __restrict__ set_of, int64_t L,
                         const uint8_t* __restrict__ X, int64_t ldx, const int* __restrict__ row_of, int R,
                         int64_t Ka, int* __restrict__ ha) {
    int b = blockIdx.y;
    const int* ids = idsets + (int64_t)(set_of ? set_of[b] : 0) * L;
    const uint8_t* x = X + (int64_t)row_of[b] * ldx;
    int* h = ha + (int64_t)b * Ka;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < L; i += (int64_t)gridDim.x * blockDim.x)
        atomicAdd(&h[(int64_t)ids[i] * R + x[i]], 1);
}

__global__ void k_reduce_a(const int* __restrict__ ha, const int* __restrict__ amap, int R, int64_t Ka, int64_t Kb,
                           const long long* __restrict__ tab, int* __restrict__ hb, ull* __restrict__ outA) {
    __shared__ long long red[32];
    int b = blockIdx.y;
    const int* h = ha + (int64_t)b * Ka;
    long long s = 0;
    for (int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; k < Ka; k += (int64_t)gridDim.x * blockDim.x) {
        int c = h[k];
        if (c) {
            s += tab[c];
            atomicAdd(&hb[(int64_t)b * Kb + (int64_t)amap[k / R] * R + k % R], c);
        }
    }
    s = block_sum_ll(s, red);
    if (threadIdx.x == 0 && s) atomicAdd(&outA[b], (ull)s);
}

__global__ void k_sumtab_rows(const int* __restrict__ h, int64_t K, const long long* __restrict__ tab,
                              ull* __restrict__ out) {
    __shared__ long long red[32];
    int b = blockIdx.y;
    const int* hh = h + (int64_t)b * K;
    long long s = 0;
    for (int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; k < K; k += (int64_t)gridDim.x * blockDim.x)
        s += tab[hh[k]];
    s = block_sum_ll(s, red);
    if (threadIdx.x == 0 && s) atomicAdd(&out[b], (ull)s);
}

__global__ void k_combine(const long long* __restrict__ A, const long long* __restrict__ B, int n, long long S1,
                          long long S2, long long* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (A[i] - S1) - (B[i] - S2);
}

// dominant-state path: only the samples where x differs from its mode are visited; per row four hash tables
// (ida * R + v), (ida), (idb * R + v), (idb) count them; the mode count of each visited prefix state is the prefix
// count minus the visited count, so the integer sums equal the dense ones. numerator = dA - dB.
template <bool SMEM>
__global__ void k_cmi_sparse(const int* __restrict__ idsets, const int* __restrict__ setq, int64_t L,
                             const int* __restrict__ loc, const int* __restrict__ bidx,
                             const long long* __restrict__ rowptr, const int* __restrict__ pos,
                             const uint8_t* __restrict__ val, const int* __restrict__ amap,
                             const int* __restrict__ pca, const int* __restrict__ pcb, int R, int logH,
                             const long long* __restrict__ tab, unsigned* __restrict__ gkeys,
                             int* __restrict__ gcnt, long long* __restrict__ out, const int* __restrict__ mixed_b,
                             const int* __restrict__ gid, int64_t gstride) {
    extern __shared__ unsigned smraw[];
    __shared__ long long red[32];
    const int H = 1 << logH;
    const unsigned mask = (unsigned)H - 1;
    int t = blockIdx.x;
    unsigned* keys;
    int* cnt;
    if (SMEM) {
        keys = smraw;
        cnt = (int*)(smraw + 4 * H);
    } else {
        keys = gkeys + (int64_t)t * 4 * H;
        cnt = gcnt + (int64_t)t * 4 * H;
    }
    for (int k = threadIdx.x; k < 4 * H; k += blockDim.x) {
        keys[k] = EMPTY_KEY;
        cnt[k] = 0;
    }
    __syncthreads();
    // gid: the prefix ids at the visited samples already gathered, row setq[t] of gstride values (the permuted
    // samples of the inverse permutation); otherwise read at the sample positions of the id set
    const int* ids = gid ? nullptr : idsets + (int64_t)(setq ? setq[t] : 0) * L;
    const int* gq = gid ? gid + (int64_t)(setq ? setq[t] : 0) * gstride : nullptr;
    int r = loc[t];
    long long e0 = rowptr[r], e1 = rowptr[r + 1];
    for (long long e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        int p = pos[e];
        unsigned v = val[e];
        unsigned ja = gid ? (unsigned)gq[e - e0] : (unsigned)ids[p];
        unsigned jb = (unsigned)amap[ja];
        if (mixed_b && !mixed_b[jb]) continue;  // a pure idb group contributes zero
        ht_add(keys, cnt, mask, ja * (unsigned)R + v, 1);
        ht_add(keys + H, cnt + H, mask, ja, 1);
        ht_add(keys + 2 * H, cnt + 2 * H, mask, jb * (unsigned)R + v, 1);
        ht_add(keys + 3 * H, cnt + 3 * H, mask, jb, 1);
    }
    __syncthreads();
    long long s = 0;
    for (int k = threadIdx.x; k < H; k += blockDim.x) {
        if (keys[k] != EMPTY_KEY) s += tab[cnt[k]];
        unsigned j = keys[H + k];
        if (j != EMPTY_KEY) {
            int pc = pca[j];
            s += tab[pc - cnt[H + k]] - tab[pc];
        }
        if (keys[2 * H + k] != EMPTY_KEY) s -= tab[cnt[2 * H + k]];
        j = keys[3 * H + k];
        if (j != EMPTY_KEY) {
            int pc = pcb[j];
            s -= tab[pc - cnt[3 * H + k]] - tab[pc];
        }
    }
    s = block_sum_ll(s, red);
    if (threadIdx.x == 0) out[bidx[t]] = s;
}

// The same numerators counted by sorting instead of hashing: the keys (ida << vbits) | v of the visited samples of
// a row are sorted, the runs of equal keys are the (ida, v) counts and the runs of equal ida the ida counts; the keys
// (idb << vbits) | v are made from the sorted keys and sorted again. No atomics; every term of the sum is the same
// integer as with the hash tables, and integer sums do not depend on their order.
__device__ __forceinline__ int lower_bound_u32(const unsigned* a, int lo, int hi, unsigned k) {
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (a[mid] < k) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// sum over the runs that end in [g0, g1) of the sorted keys a[0 .. n) (n valid keys): table[run length] of every run
// of equal keys, plus table[pc[j] - c] - table[pc[j]] of every run of c keys with the same prefix id j = key >> vbits
__device__ __forceinline__ long long sorted_run_sums(const unsigned* a, int g0, int g1, int n, int vbits,
                                                     const int* __restrict__ pc, const long long* __restrict__ tab) {
    if (g1 > n) g1 = n;
    if (g0 >= g1) return 0;
    long long s = 0;
    unsigned prev = a[g0];
    int st = g0, sj = g0;
    if (g0 > 0) {
        const unsigned p = a[g0 - 1];
        if (p == prev) st = lower_bound_u32(a, 0, g0, prev);
        if ((p >> vbits) == (prev >> vbits)) sj = lower_bound_u32(a, 0, g0, (prev >> vbits) << vbits);
    }
    for (int g = g0; g < g1; g++) {
        const unsigned k = a[g];
        if (g > g0) {
            if (k != prev) st = g;
            if ((k >> vbits) != (prev >> vbits)) sj = g;
        }
        const bool last = g + 1 >= n;
        const unsigned nx = last ? 0u : a[g + 1];
        if (last || nx != k) s += tab[g - st + 1];
        if (last || (nx >> vbits) != (k >> vbits)) {
            const int c = g - sj + 1;
            const int p = pc[k >> vbits];
            s += tab[p - c] - tab[p];
        }
        prev = k;
    }
    return s;
}

struct SortArgs {
    const int* idsets;
    const int* setq;
    int64_t L;
    const int* loc;
    const int* bidx;
    const long long* rowptr;
    const int* pos;
    const uint8_t* val;
    const int* amap;
    const int* pca;
    const int* pcb;
    int vbits;
    int bits_a, bits_b;
    unsigned sent_a, sent_b;
    const long long* tab;
    long long* out;
    const int* mixed_b;
    const int* gid;
    int64_t gstride;
};

// key (ida << vbits) | v of entry j of row t, or the sentinel when the idb group of the sample is not mixed
__device__ __forceinline__ unsigned sort_key_a(const SortArgs& A, int t, long long e0, int j) {
    const long long e = e0 + j;
    const unsigned ja = A.gid ? (unsigned)A.gid[(int64_t)(A.setq ? A.setq[t] : 0) * A.gstride + j]
                              : (unsigned)A.idsets[(int64_t)(A.setq ? A.setq[t] : 0) * A.L + A.pos[e]];
    if (A.mixed_b && !A.mixed_b[A.amap[ja]]) return A.sent_a;
    return (ja << A.vbits) | (unsigned)A.val[e];
}

__device__ __forceinline__ unsigned sort_key_b(const SortArgs& A, unsigned ka) {
    const unsigned vm = (1u << A.vbits) - 1u;
    return ((unsigned)A.amap[ka >> A.vbits] << A.vbits) | (ka & vm);
}

// one block per row of at most THREADS x IPT visited samples; keys sorted in shared memory
template <int THREADS, int IPT>
struct SortClass {
    typedef cub::BlockRadixSort<unsigned, THREADS, IPT> Sorter;
    union Smem {
        typename Sorter::TempStorage sort;
        unsigned a[THREADS * IPT];
    };
};

template <int THREADS, int IPT>
__global__ void __launch_bounds__(THREADS) k_cmi_sort(SortArgs A) {
    typedef SortClass<THREADS, IPT> SC;
    extern __shared__ __align__(16) unsigned char smsort[];
    typename SC::Smem& sm = *reinterpret_cast<typename SC::Smem*>(smsort);
    __shared__ long long red[32];
    __shared__ int nvalid;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) nvalid = 0;
    const int r = A.loc[t];
    const long long e0 = A.rowptr[r];
    const int n = (int)(A.rowptr[r + 1] - e0);
    unsigned k[IPT];
    int cnt = 0;
#pragma unroll
    for (int i = 0; i < IPT; i++) {
        const int j = i * THREADS + threadIdx.x;
        unsigned key = A.sent_a;
        if (j < n) key = sort_key_a(A, t, e0, j);
        cnt += key != A.sent_a;
        k[i] = key;
    }
    __syncthreads();
    if (cnt) atomicAdd(&nvalid, cnt);
    typename SC::Sorter(sm.sort).Sort(k, 0, A.bits_a);
    __syncthreads();
    const int g0 = threadIdx.x * IPT;
#pragma unroll
    for (int i = 0; i < IPT; i++) sm.a[g0 + i] = k[i];
    __syncthreads();
    const int nv = nvalid;
    long long s = sorted_run_sums(sm.a, g0, g0 + IPT, nv, A.vbits, A.pca, A.tab);
#pragma unroll
    for (int i = 0; i < IPT; i++) k[i] = g0 + i < nv ? sort_key_b(A, k[i]) : A.sent_b;
    __syncthreads();
    typename SC::Sorter(sm.sort).Sort(k, 0, A.bits_b);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < IPT; i++) sm.a[g0 + i] = k[i];
    __syncthreads();
    s -= sorted_run_sums(sm.a, g0, g0 + IPT, nv, A.vbits, A.pcb, A.tab);
    s = block_sum_ll(s, red);
    if (threadIdx.x == 0) A.out[A.bidx[t]] = s;
}

// rows above the shared-memory classes: the keys of the rows of a chunk in one array, (row << bits) | key, sorted by
// one device radix sort; runs never cross rows. Grid (x, rows of the chunk) over the entries of each row.
template <typename KT>
__global__ void k_sort_gather(SortArgs A, const long long* __restrict__ koff, KT* __restrict__ keys) {
    const int t = blockIdx.y;
    const int r = A.loc[t];
    const long long e0 = A.rowptr[r];
    const int n = (int)(A.rowptr[r + 1] - e0);
    KT* kt = keys + koff[t];
    const KT hi = (KT)t << A.bits_a;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x)
        kt[j] = hi | (KT)sort_key_a(A, t, e0, j);
}

// run sums over the sorted array of N entries, CH contiguous entries per thread (runs found as in sorted_run_sums,
// the start of the run of the first entry by binary search from the start of its row); sums per row of the chunk
// added to acc[side * m + row]. side 0 also writes the idb keys (row << bits_b) | key at the same positions of nxt.
template <typename KT>
__device__ __forceinline__ int lower_bound_k(const KT* a, int64_t lo, int64_t hi, KT k, int64_t* out) {
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (a[mid] < k) lo = mid + 1;
        else hi = mid;
    }
    *out = lo;
    return 0;
}

template <typename KT, int CH>
__global__ void k_sort_runs(SortArgs A, const long long* __restrict__ koff, int m, const KT* __restrict__ keys,
                            int64_t N, KT* __restrict__ nxt, int side, ull* __restrict__ acc) {
    const int64_t g0 = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) * CH;
    if (g0 >= N) return;
    const int64_t g1 = g0 + CH < N ? g0 + CH : N;
    const int bits = side ? A.bits_b : A.bits_a;
    const KT kmask = ((KT)1 << bits) - 1;
    const unsigned sent = side ? A.sent_b : A.sent_a;
    const int* pc = side ? A.pcb : A.pca;
    const int vb = A.vbits;
    KT prev = keys[g0];
    int64_t st = g0, sj = g0;
    if (g0 > 0) {
        const KT p = keys[g0 - 1];
        const int64_t rs = koff[(int)(prev >> bits)];
        if (p == prev) lower_bound_k(keys, rs, g0, prev, &st);
        if ((p >> vb) == (prev >> vb)) lower_bound_k(keys, rs, g0, (KT)((prev >> vb) << vb), &sj);
    }
    long long s = 0;
    int cur = (int)(prev >> bits);
    for (int64_t g = g0; g < g1; g++) {
        const KT k = keys[g];
        const int row = (int)(k >> bits);
        const unsigned ka = (unsigned)(k & kmask);
        if (row != cur) {
            if (s) atomicAdd(&acc[side * m + cur], (ull)s);
            s = 0;
            cur = row;
        }
        if (g > g0) {
            if (k != prev) st = g;
            if ((k >> vb) != (prev >> vb)) sj = g;
        }
        prev = k;
        if (!side) {
            const KT hb = (KT)row << A.bits_b;
            nxt[g] = hb | (KT)(ka == sent ? A.sent_b : sort_key_b(A, ka));
        }
        if (ka == sent) continue;
        const KT nx = g + 1 < N ? keys[g + 1] : ~(KT)0;
        if (nx != k) s += A.tab[g - st + 1];
        if ((nx >> vb) != (k >> vb)) {
            const int c = (int)(g - sj + 1);
            const int p = pc[ka >> vb];
            s += A.tab[p - c] - A.tab[p];
        }
    }
    if (s) atomicAdd(&acc[side * m + cur], (ull)s);
}

__global__ void k_sort_put(SortArgs A, int m, const long long* __restrict__ acc) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < m) A.out[A.bidx[t]] = acc[t] - acc[m + t];
}

// Fold of at most THREADS x IPT keys in one launch: the keys id * R + field (or a * rb + b of two id vectors) with
// their positions sorted in shared memory; the new id of a position is the rank of its run of equal keys and
// m_out the number of runs. The ids are a numbering of the same partition as the present-flag and hash folds (the
// sums depend only on the partition).
template <int THREADS, int IPT>
struct FoldBlock {
    typedef cub::BlockRadixSort<unsigned, THREADS, IPT, int> Sorter;
    typedef cub::BlockScan<int, THREADS> Scan;
    union Smem {
        typename Sorter::TempStorage sort;
        typename Scan::TempStorage scan;
        unsigned keys[THREADS * IPT];
    };
};

template <int THREADS, int IPT>
__global__ void __launch_bounds__(THREADS) k_fold_block(const int* __restrict__ ids, const uint8_t* __restrict__ field,
                                                        int64_t fstride, const uint8_t* const* __restrict__ fptr,
                                                        int64_t L, int N, int R, const int* __restrict__ idb, int rb,
                                                        int end_bit, int* __restrict__ out, int* __restrict__ m_out) {
    typedef FoldBlock<THREADS, IPT> FB;
    extern __shared__ __align__(16) unsigned char smfold[];
    typename FB::Smem& sm = *reinterpret_cast<typename FB::Smem*>(smfold);
    unsigned k[IPT];
    int v[IPT];
#pragma unroll
    for (int i = 0; i < IPT; i++) {
        const int t = i * THREADS + threadIdx.x;
        unsigned key = 0xFFFFFFFFu;
        if (t < N) {
            if (idb) {
                key = (unsigned)ids[t] * (unsigned)rb + (unsigned)idb[t];
            } else {
                const int64_t q = t / L, j = t - q * L;
                key = (unsigned)(ids ? ids[t] : 0) * (unsigned)R + (fptr ? fptr[q][j] : field[q * fstride + j]);
            }
        }
        k[i] = key;
        v[i] = t;
    }
    typename FB::Sorter(sm.sort).Sort(k, v, 0, end_bit);
    __syncthreads();
    const int g0 = threadIdx.x * IPT;
#pragma unroll
    for (int i = 0; i < IPT; i++) sm.keys[g0 + i] = k[i];
    __syncthreads();
    int h[IPT];
#pragma unroll
    for (int i = 0; i < IPT; i++) {
        const int g = g0 + i;
        h[i] = g < N && (g == 0 || sm.keys[g - 1] != k[i]) ? 1 : 0;
    }
    __syncthreads();
    int r[IPT], total;
    typename FB::Scan(sm.scan).InclusiveSum(h, r, total);
#pragma unroll
    for (int i = 0; i < IPT; i++)
        if (g0 + i < N) out[v[i]] = r[i] - 1;
    if (threadIdx.x == 0) *m_out = total;
}

// Folds of Q rows of at most THREADS x IPT samples (one block per row): the ids of row q lie in
// [q * m_row, (q + 1) * m_row), so the keys of different rows never meet; row q sorts its keys (id - q m_row) R +
// field with their positions and gives its runs the ids q L + rank (bound Q L).
template <int THREADS, int IPT>
__global__ void __launch_bounds__(THREADS) k_fold_rows(const int* __restrict__ ids, const uint8_t* __restrict__ field,
                                                       int64_t fstride, const uint8_t* const* __restrict__ fptr,
                                                       int L, int R, int64_t m_row, int end_bit,
                                                       int* __restrict__ out) {
    typedef FoldBlock<THREADS, IPT> FB;
    extern __shared__ __align__(16) unsigned char smrows[];
    typename FB::Smem& sm = *reinterpret_cast<typename FB::Smem*>(smrows);
    const int64_t q = blockIdx.x;
    const int64_t base = q * L;
    unsigned k[IPT];
    int v[IPT];
#pragma unroll
    for (int i = 0; i < IPT; i++) {
        const int t = i * THREADS + threadIdx.x;
        unsigned key = 0xFFFFFFFFu;
        if (t < L) {
            const unsigned id = ids ? (unsigned)(ids[base + t] - q * m_row) : 0u;
            key = id * (unsigned)R + (fptr ? fptr[q][t] : field[q * fstride + t]);
        }
        k[i] = key;
        v[i] = t;
    }
    typename FB::Sorter(sm.sort).Sort(k, v, 0, end_bit);
    __syncthreads();
    const int g0 = threadIdx.x * IPT;
#pragma unroll
    for (int i = 0; i < IPT; i++) sm.keys[g0 + i] = k[i];
    __syncthreads();
    int h[IPT];
#pragma unroll
    for (int i = 0; i < IPT; i++) {
        const int g = g0 + i;
        h[i] = g < L && (g == 0 || sm.keys[g - 1] != k[i]) ? 1 : 0;
    }
    __syncthreads();
    int r[IPT], total;
    typename FB::Scan(sm.scan).InclusiveSum(h, r, total);
#pragma unroll
    for (int i = 0; i < IPT; i++)
        if (g0 + i < L) out[base + v[i]] = (int)(base + r[i] - 1);
}

// ------------------------------------------------------------------------------------------------ sparse index
// per row: value counts, mode (first most frequent value), visited count, marginal sum table[count]
__global__ void k_row_stats(const uint8_t* __restrict__ X, int64_t ldx, const int* __restrict__ rows, int64_t L,
                            const long long* __restrict__ tab, uint8_t* __restrict__ mode, int* __restrict__ nnz,
                            long long* __restrict__ sx) {
    __shared__ int h[256];
    int b = blockIdx.x;
    const uint8_t* x = X + (int64_t)rows[b] * ldx;
    for (int k = threadIdx.x; k < 256; k += blockDim.x) h[k] = 0;
    __syncthreads();
    for (int64_t i = threadIdx.x; i < L; i += blockDim.x) atomicAdd(&h[x[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        long long s = 0;
        for (int v = 0; v < 256; v++) {
            if (h[v] > h[best]) best = v;
            s += tab[h[v]];
        }
        mode[b] = (uint8_t)best;
        nnz[b] = (int)(L - h[best]);
        sx[b] = s;
    }
}

__global__ void k_row_fill(const uint8_t* __restrict__ X, int64_t ldx, const int* __restrict__ rows, int64_t L,
                           const uint8_t* __restrict__ mode, const long long* __restrict__ rowptr,
                           int* __restrict__ pos, uint8_t* __restrict__ val) {
    typedef cub::BlockScan<int, 256> BS;
    __shared__ typename BS::TempStorage tmp;
    int b = blockIdx.x;
    const uint8_t* x = X + (int64_t)rows[b] * ldx;
    uint8_t d = mode[b];
    long long base = rowptr[b];
    int run = 0;
    for (int64_t i0 = 0; i0 < L; i0 += 256) {
        int64_t i = i0 + threadIdx.x;
        uint8_t v = i < L ? x[i] : d;
        int f = (i < L && v != d) ? 1 : 0, ex, tot;
        BS(tmp).ExclusiveSum(f, ex, tot);
        if (f) {
            pos[base + run + ex] = (int)i;
            val[base + run + ex] = v;
        }
        run += tot;
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------ permutations
// torch CUDA random_from_to for range 2^62 (64-bit path, unroll 2) with grid `gridDim.x` of 256-thread blocks
__global__ void k_torch_randint62(uint64_t seed, int64_t numel, uint64_t* __restrict__ out) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    int64_t rounded = ((numel - 1) / (stride * 2) + 1) * stride * 2;
    uint64_t block = 0;
    for (int64_t li = idx; li < rounded; li += stride * 2, ++block) {
        const tenex_philox::Block r = tenex_philox::stream_block(seed, (uint64_t)idx, block);
        uint64_t a = ((uint64_t)r.x << 32) | r.y, b = ((uint64_t)r.z << 32) | r.w;
        if (li < numel) out[li] = a & MASK62;
        if (li + stride < numel) out[li + stride] = b & MASK62;
    }
}

// elements [lo, hi) of the same stream (grid from the full numel): thread idx starts at its block k_lo
__global__ void k_torch_randint62_range(uint64_t seed, int64_t lo, int64_t hi, uint64_t* __restrict__ out) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    int64_t d = lo - idx - stride;
    int64_t k_lo = d > 0 ? (d + 2 * stride - 1) / (2 * stride) : 0;
    uint64_t block = (uint64_t)k_lo;
    for (int64_t li = idx + k_lo * 2 * stride; li < hi; li += stride * 2, ++block) {
        const tenex_philox::Block r = tenex_philox::stream_block(seed, (uint64_t)idx, block);
        uint64_t a = ((uint64_t)r.x << 32) | r.y, b = ((uint64_t)r.z << 32) | r.w;
        if (li >= lo && li < hi) out[li - lo] = a & MASK62;
        if (li + stride >= lo && li + stride < hi) out[li + stride - lo] = b & MASK62;
    }
}

// One block per row q of the stream (Q x n keys, grid `grid` of 256-thread blocks as torch): the key of element
// li = q * n + j is the half ii of block k of the stream of thread idx (li = idx + 2 k S + ii S, S = 256 grid),
// recomputed by Philox when needed instead of stored. Counting sort of the row by the top `bbits` bits in shared
// memory, scatter of (key, j) to the row slots, insertion sort of every bucket by (key, j): the stable argsort.
__device__ __forceinline__ uint64_t torch_key62(uint64_t li, uint64_t S, uint2 key) {
    uint64_t idx = li % S, k = li / (2 * S), ii = (li / S) & 1;
    const tenex_philox::Block r = tenex_philox::philox4x32_10((unsigned)k, (unsigned)(k >> 32), (unsigned)idx,
                                                              (unsigned)(idx >> 32), key.x, key.y);
    uint64_t v = ii ? (((uint64_t)r.z << 32) | r.w) : (((uint64_t)r.x << 32) | r.y);
    return v & MASK62;
}

__global__ void k_perm_rows(uint64_t seed, int64_t n, int64_t row0, uint64_t S, int bbits,
                            uint64_t* __restrict__ skey, int* __restrict__ sidx, int* __restrict__ outp) {
    extern __shared__ int cnt[];
    const int NB = 1 << bbits;
    const int64_t q = blockIdx.x;
    const uint2 key = make_uint2((unsigned)seed, (unsigned)(seed >> 32));
    const uint64_t base = (uint64_t)(row0 + q) * (uint64_t)n;
    uint64_t* sk = skey + q * n;
    int* si = sidx + q * n;
    for (int b = threadIdx.x; b < NB; b += blockDim.x) cnt[b] = 0;
    __syncthreads();
    for (int64_t j = threadIdx.x; j < n; j += blockDim.x)
        atomicAdd(&cnt[torch_key62(base + j, S, key) >> (62 - bbits)], 1);
    __syncthreads();
    // exclusive scan of cnt (one thread per chunk of NB / blockDim entries, then a scan of the chunk sums)
    __shared__ int part[1024];
    int per = (NB + blockDim.x - 1) / blockDim.x;
    int b0 = threadIdx.x * per, b1 = min(NB, b0 + per);
    int sum = 0;
    for (int b = b0; b < b1; b++) sum += cnt[b];
    part[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int t = 0; t < (int)blockDim.x; t++) {
            int v = part[t];
            part[t] = run;
            run += v;
        }
    }
    __syncthreads();
    int run = part[threadIdx.x];
    for (int b = b0; b < b1; b++) {
        int v = cnt[b];
        cnt[b] = run;
        run += v;
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
        uint64_t kv = torch_key62(base + j, S, key);
        int slot = atomicAdd(&cnt[kv >> (62 - bbits)], 1);
        sk[slot] = kv;
        si[slot] = (int)j;
    }
    __syncthreads();
    // cnt[b] now holds the end of bucket b; bucket b starts at cnt[b - 1] (0 for b = 0). Each slot counts the
    // smaller (key, index) pairs of its bucket and writes its index to its rank: the stable order, in parallel.
    int* op = outp + q * n;
    for (int64_t sl = threadIdx.x; sl < n; sl += blockDim.x) {
        uint64_t kk = sk[sl];
        int v = si[sl];
        int b = (int)(kk >> (62 - bbits));
        int s0 = b ? cnt[b - 1] : 0, s1 = cnt[b];
        int r = 0;
        for (int t = s0; t < s1; t++) {
            uint64_t kt = sk[t];
            r += (kt < kk) || (kt == kk && si[t] < v);
        }
        op[s0 + r] = v;
    }
}

// rng='bijection', network rows: out[q, j] = pi_{row0 + q}(j), or with order (tile path) out[q, k] =
// pi_{row0 + q}(order[k]) for k < *lep only (O(Le) per row); item = (row q, part), bpr parts per row
__global__ void k_perm_bij(uint64_t K, int64_t row0, int64_t Q, BijDom d, int bpr, const int* __restrict__ order,
                           const int* __restrict__ lep, int* __restrict__ out) {
    __shared__ uint64_t k[BIJ_MAX_ROUNDS];
    const int64_t m = order ? (int64_t)*lep : (int64_t)d.n;
    for (int64_t item = blockIdx.x; item < Q * bpr; item += gridDim.x) {
        int64_t q = item / bpr;
        int part = (int)(item - q * bpr);
        __syncthreads();
        if (threadIdx.x < d.rounds)
            k[threadIdx.x] = mix64(K + ((uint64_t)(row0 + q) * (uint64_t)d.rounds + threadIdx.x + 1) * BIJ_GAMMA);
        __syncthreads();
        int* oq = out + q * m;
        for (int64_t i = (int64_t)part * blockDim.x + threadIdx.x; i < m; i += (int64_t)bpr * blockDim.x)
            oq[i] = (int)bij_apply(order ? (uint32_t)order[i] : (uint32_t)i, d, k);
    }
}

// rng='bijection', Fisher-Yates rows (n <= fy_max): one block per row, the row and the draws j_i in shared memory
// (draws by all threads, swaps by thread 0); output as k_perm_bij
__global__ void k_perm_fy(uint64_t K, int64_t row0, int64_t Q, uint32_t n, const int* __restrict__ order,
                          const int* __restrict__ lep, int* __restrict__ out) {
    extern __shared__ int prow[];
    int* js = prow + n;
    const int64_t m = order ? (int64_t)*lep : (int64_t)n;
    for (int64_t q = blockIdx.x; q < Q; q += gridDim.x) {
        const uint64_t Kr = fy_row_key(K, (uint64_t)(row0 + q));
        __syncthreads();
        for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
            prow[j] = (int)j;
            js[j] = j ? (int)fy_draw(Kr, j) : 0;
        }
        __syncthreads();
        if (threadIdx.x == 0)
            for (uint32_t i = n - 1; i >= 1; i--) {
                int j = js[i], v = prow[i];
                prow[i] = prow[j];
                prow[j] = v;
            }
        __syncthreads();
        int* oq = out + q * m;
        for (int64_t i = threadIdx.x; i < m; i += blockDim.x) oq[i] = prow[order ? order[i] : (int)i];
    }
}

// launch either kernel on rows [row0, row0 + Q) of the stream of key K; out holds Q x n (or Q x Le with order)
static void launch_bij(uint64_t K, int64_t row0, int64_t Q, const BijDom& d, const int* order, const int* lep,
                       int64_t m_bound, int* out, cudaStream_t st) {
    if (Q <= 0) return;
    if (d.fy) {
        int threads = d.n >= 1024 ? 256 : 64;
        k_perm_fy<<<(int)std::min<int64_t>(Q, 65535), threads, (size_t)d.n * 8, st>>>(K, row0, Q, d.n, order, lep,
                                                                                      out);
    } else {
        int bpr = (int)std::max<int64_t>(1, std::min<int64_t>(64, (m_bound + 2047) / 2048));
        k_perm_bij<<<(int)std::min<int64_t>(Q * bpr, 65535), 256, 0, st>>>(K, row0, Q, d, bpr, order, lep, out);
    }
    CK(cudaGetLastError());
}

// ---- permuted non-mode samples (rng='bijection', network rows). The surrogate x o pi takes x(pi(s) seg + u) at
// sample s seg + u, so the sample that receives the value of position p is pi^-1(p / seg) seg + p % seg; only the
// positions where x differs from its mode need the inverse.
// g[q, e] = ida[pi_{row0 + q}^-1(pos[e] / seg) seg + pos[e] % seg] for the nnz visited positions of one row
__global__ void k_inv_ids(uint64_t K, int64_t row0, int64_t Q, BijDom d, int seg, const int* __restrict__ pos,
                          int64_t nnz, const int* __restrict__ ida, int bpr, int* __restrict__ g) {
    __shared__ uint64_t k[BIJ_MAX_ROUNDS];
    for (int64_t item = blockIdx.x; item < Q * bpr; item += gridDim.x) {
        const int64_t q = item / bpr;
        const int part = (int)(item - q * bpr);
        __syncthreads();
        if (threadIdx.x < d.rounds) k[threadIdx.x] = bij_round_key(K, (uint64_t)(row0 + q), d.rounds, threadIdx.x);
        __syncthreads();
        int* gq = g + q * nnz;
        for (int64_t e = (int64_t)part * blockDim.x + threadIdx.x; e < nnz; e += (int64_t)bpr * blockDim.x) {
            const uint32_t p = (uint32_t)pos[e], sg = p / (uint32_t)seg, u = p - sg * (uint32_t)seg;
            gq[e] = ida[(int64_t)bij_apply_inv(sg, d, k) * seg + u];
        }
    }
}

// Final joint test, surrogate rows q of a chunk: for every non-mode entry e of column c (positions pos, values val,
// column offsets coff), the sample i that receives it and the values of all k permuted columns at i (forward
// network of the other columns, their data rows xs). The entry of the smallest column at which i is not at the
// mode owns the sample and writes its state keys (q, base id, packed values) of both bases; the other entries
// write the sentinel (q_count << used), which sorts last. Round keys rk[(c Q + q) rounds + r].
__global__ void k_final_entries(const uint64_t* __restrict__ rk, BijDom d, int seg, int k, int64_t Q, int64_t M,
                                const int* __restrict__ coff, const int* __restrict__ pos,
                                const uint8_t* __restrict__ val, const uint8_t* __restrict__ mode,
                                const uint8_t* const* __restrict__ xs, const int* __restrict__ ida,
                                const int* __restrict__ idb, int vbits, int used, uint64_t* __restrict__ ka,
                                uint64_t* __restrict__ kb, const long long* __restrict__ cbase) {
    const uint64_t sentinel = (uint64_t)Q << used;
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < Q * M; t += (int64_t)gridDim.x * blockDim.x) {
        const int64_t q = t / M, e0 = t - q * M;
        int c = 0;
        while (e0 >= coff[c + 1]) c++;
        // entry e0 of the concatenated columns; with cbase, the columns are slices of the engine index
        const int64_t e = cbase ? cbase[c] + (e0 - coff[c]) : e0;
        const uint32_t p = (uint32_t)pos[e], sg = p / (uint32_t)seg, u = p - sg * (uint32_t)seg;
        const uint64_t* kc = rk + ((int64_t)c * Q + q) * d.rounds;
        const uint32_t si = bij_apply_inv(sg, d, kc);
        const int64_t i = (int64_t)si * seg + u;
        uint64_t tup = 0;
        bool owner = true;
        for (int cc = 0; cc < k; cc++) {
            uint32_t v;
            if (cc == c) {
                v = val[e];
            } else {
                const uint32_t ps = bij_apply(si, d, rk + ((int64_t)cc * Q + q) * d.rounds);
                v = xs[cc][(int64_t)ps * seg + u];
                if (cc < c && v != mode[cc]) owner = false;
            }
            tup = (tup << vbits) | v;
        }
        if (owner) {
            const uint64_t qb = (uint64_t)q << used;
            ka[t] = qb | ((uint64_t)ida[i] << (k * vbits)) | tup;
            kb[t] = qb | ((uint64_t)idb[i] << (k * vbits)) | tup;
        } else {
            ka[t] = sentinel;
            kb[t] = sentinel;
        }
    }
}

// Runs of the sorted state keys (n of them): every run of a state adds table[count]; every run of a base id adds
// table[pc[id] - count] - table[pc[id]] (those samples leave the state where every column is at its mode). Sums by
// surrogate row into acc (int64, wrapping additions of exact integers).
__global__ void k_final_runs(const uint64_t* __restrict__ s, int64_t n, int used, int vk, int abits,
                             const int* __restrict__ pc, const long long* __restrict__ tab, int64_t Q,
                             ull* __restrict__ acc) {
    const uint64_t sentinel = (uint64_t)Q << used;
    const uint64_t amask = (1ULL << abits) - 1;
    for (int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; e < n; e += (int64_t)gridDim.x * blockDim.x) {
        const uint64_t key = s[e];
        if (key >= sentinel) continue;
        const int64_t q = (int64_t)(key >> used);
        long long add = 0;
        if (e == 0 || s[e - 1] != key) {
            int64_t lo = e + 1, hi = n;  // first index with a larger key
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                if (s[mid] > key) hi = mid; else lo = mid + 1;
            }
            add += tab[lo - e];
        }
        const uint64_t idk = key >> vk;
        if (e == 0 || (s[e - 1] >> vk) != idk) {
            int64_t lo = e + 1, hi = n;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                if ((s[mid] >> vk) > idk) hi = mid; else lo = mid + 1;
            }
            const int c0 = pc[idk & amask];
            add += tab[c0 - (lo - e)] - tab[c0];
        }
        if (add) atomicAdd(&acc[q], (ull)add);
    }
}

__global__ void k_take_u8(const uint8_t* __restrict__ src, const int* __restrict__ idx, int n, uint8_t* __restrict__ out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = src[idx[i]];
}

// out[q] = base + acc[q]
__global__ void k_final_put(const long long* __restrict__ base, const long long* __restrict__ acc, int64_t Q,
                            long long* __restrict__ out) {
    const int64_t q = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (q < Q) out[q] = *base + acc[q];
}

// As k_perm_rows with 2^bbits (up to 2^14) buckets kept as 16-bit counts packed two per word: within each group of
// 32 buckets the counts become 16-bit local offsets, the groups get 32-bit starts. Smaller buckets make the rank
// pass cheaper. Requires every group of 32 buckets to hold fewer than 65,536 keys.
__device__ __forceinline__ unsigned c16_get(const unsigned* w, int b) { return (w[b >> 1] >> (16 * (b & 1))) & 0xFFFFu; }

__global__ void k_perm_rows16(uint64_t seed, int64_t n, int64_t row0, uint64_t S, int bbits,
                              uint64_t* __restrict__ skey, int* __restrict__ sidx, int* __restrict__ outp) {
    extern __shared__ unsigned w16[];               // NB / 2 words
    __shared__ int gstart[512];                     // NB / 32 groups
    const int NB = 1 << bbits, NG = NB >> 5;
    const int64_t q = blockIdx.x;
    const uint2 key = make_uint2((unsigned)seed, (unsigned)(seed >> 32));
    const uint64_t base = (uint64_t)(row0 + q) * (uint64_t)n;
    uint64_t* sk = skey + q * n;
    int* si = sidx + q * n;
    for (int k = threadIdx.x; k < (NB >> 1); k += blockDim.x) w16[k] = 0;
    __syncthreads();
    for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
        int b = (int)(torch_key62(base + j, S, key) >> (62 - bbits));
        atomicAdd(&w16[b >> 1], 1u << (16 * (b & 1)));
    }
    __syncthreads();
    // local exclusive offsets inside each group, group totals
    for (int g = threadIdx.x; g < NG; g += blockDim.x) {
        unsigned run = 0;
        for (int k = 0; k < 32; k += 2) {
            unsigned word = w16[(g * 32 + k) >> 1];
            unsigned c0 = word & 0xFFFFu, c1 = word >> 16;
            w16[(g * 32 + k) >> 1] = run | ((run + c0) << 16);
            run += c0 + c1;
        }
        gstart[g] = (int)run;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int r = 0;
        for (int g = 0; g < NG; g++) {
            int v = gstart[g];
            gstart[g] = r;
            r += v;
        }
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
        uint64_t kv = torch_key62(base + j, S, key);
        int b = (int)(kv >> (62 - bbits));
        unsigned old = atomicAdd(&w16[b >> 1], 1u << (16 * (b & 1)));
        int slot = gstart[b >> 5] + (int)((old >> (16 * (b & 1))) & 0xFFFFu);
        sk[slot] = kv;
        si[slot] = (int)j;
    }
    __syncthreads();
    // the local value of bucket b is now its end inside the group; its start is the end of b - 1 in the group
    int* op = outp + q * n;
    for (int64_t sl = threadIdx.x; sl < n; sl += blockDim.x) {
        uint64_t kk = sk[sl];
        int v = si[sl];
        int b = (int)(kk >> (62 - bbits));
        int gs = gstart[b >> 5];
        int s0 = gs + ((b & 31) ? (int)c16_get(w16, b - 1) : 0), s1 = gs + (int)c16_get(w16, b);
        int r = 0;
        for (int t = s0; t < s1; t++) {
            uint64_t kt = sk[t];
            r += (kt < kk) || (kt == kk && si[t] < v);
        }
        op[s0 + r] = v;
    }
}

// As k_perm_rows, but only the buckets whose rank range holds a mixed sample are scattered and sorted, and the
// output is g[q, posk[i]] = perm[q, i] for the mixed samples i (the gather index of the tile path, Le per row).
// cum: number of mixed samples below each sample index (L + 1 entries).
__global__ void k_perm_rows_needed(uint64_t seed, int64_t n, int64_t row0, uint64_t S, int bbits,
                                   const int* __restrict__ cum, const int* __restrict__ posk,
                                   const int* __restrict__ lep, uint64_t* __restrict__ skey,
                                   int* __restrict__ sidx, int* __restrict__ g) {
    extern __shared__ int cnt[];
    __shared__ int part[1024];
    __shared__ unsigned need[256];  // up to 2^13 buckets
    const int NB = 1 << bbits;
    const int64_t q = blockIdx.x;
    const int64_t Le = *lep;
    const uint2 key = make_uint2((unsigned)seed, (unsigned)(seed >> 32));
    const uint64_t base = (uint64_t)(row0 + q) * (uint64_t)n;
    uint64_t* sk = skey + q * n;
    int* si = sidx + q * n;
    int* gq = g + q * Le;
    for (int b = threadIdx.x; b < NB; b += blockDim.x) cnt[b] = 0;
    for (int b = threadIdx.x; b < 256; b += blockDim.x) need[b] = 0;
    __syncthreads();
    for (int64_t j = threadIdx.x; j < n; j += blockDim.x)
        atomicAdd(&cnt[torch_key62(base + j, S, key) >> (62 - bbits)], 1);
    __syncthreads();
    int per = (NB + blockDim.x - 1) / blockDim.x;
    int b0 = threadIdx.x * per, b1 = min(NB, b0 + per);
    int sum = 0;
    for (int b = b0; b < b1; b++) sum += cnt[b];
    part[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int t = 0; t < (int)blockDim.x; t++) {
            int v = part[t];
            part[t] = run;
            run += v;
        }
    }
    __syncthreads();
    int run = part[threadIdx.x];
    for (int b = b0; b < b1; b++) {
        int v = cnt[b];
        if (cum[run + v] - cum[run] > 0) atomicOr(&need[b >> 5], 1u << (b & 31));
        cnt[b] = run;
        run += v;
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
        uint64_t kv = torch_key62(base + j, S, key);
        int b = (int)(kv >> (62 - bbits));
        int slot = atomicAdd(&cnt[b], 1);  // every counter advances to the end of its bucket
        if (!(need[b >> 5] & (1u << (b & 31)))) continue;
        sk[slot] = kv;
        si[slot] = (int)j;
    }
    __syncthreads();
    // rank of each scattered slot inside its (needed) bucket; the slot of rank r holds sample index s0 + r
    for (int64_t sl = threadIdx.x; sl < n; sl += blockDim.x) {
        // slots of buckets that were not scattered hold stale data: test the bucket of the slot position
        // through the bucket ends (binary search over cnt)
        int lo = 0, hi = NB - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cnt[mid] > sl) hi = mid;
            else lo = mid + 1;
        }
        int b = lo;
        if (!(need[b >> 5] & (1u << (b & 31)))) continue;
        int s0 = b ? cnt[b - 1] : 0, s1 = cnt[b];
        uint64_t kk = sk[sl];
        int v = si[sl];
        int r = 0;
        for (int t = s0; t < s1; t++) {
            uint64_t kt = sk[t];
            r += (kt < kk) || (kt == kk && si[t] < v);
        }
        int k = posk[s0 + r];
        if (k >= 0) gq[k] = v;
    }
}

// dense ids of the pairs (a[i], b[i]) (b in [0, rb)) by hashing
__global__ void k_hash_pairs(const int* __restrict__ a, const int* __restrict__ b, int64_t rb, int64_t N,
                             unsigned long long* __restrict__ table, int64_t mask, int* __restrict__ slot) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        unsigned long long key = (unsigned long long)a[t] * (unsigned long long)rb + (unsigned long long)b[t];
        unsigned long long h = key * 0x9E3779B97F4A7C15ULL;
        int64_t sl = (int64_t)((h >> 20) & (unsigned long long)mask);
        while (true) {
            unsigned long long prev = atomicCAS(&table[sl], ~0ULL, key);
            if (prev == ~0ULL || prev == key) break;
            sl = (sl + 1) & mask;
        }
        slot[t] = (int)sl;
    }
}

__global__ void k_info_tiles(const int* __restrict__ ti, long long* __restrict__ out) {
    for (int k = 0; k < 4; k++) out[k] = ti[k];
}

// stable argsort of each row of Q x n uniform 62-bit keys: counting sort by (row, top bits), then each small
// bucket sorted by (key, index)
__global__ void k_bucket_count(const uint64_t* __restrict__ keys, int64_t n, int64_t N, int bbits,
                               int* __restrict__ cnt) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / n;
        atomicAdd(&cnt[(q << bbits) + (int64_t)(keys[t] >> (62 - bbits))], 1);
    }
}

__global__ void k_bucket_scatter(const uint64_t* __restrict__ keys, int64_t n, int64_t N, int bbits,
                                 const int* __restrict__ start, int* __restrict__ fill, uint64_t* __restrict__ skey,
                                 int* __restrict__ sidx) {
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / n;
        int64_t bk = (q << bbits) + (int64_t)(keys[t] >> (62 - bbits));
        int slot = start[bk] + atomicAdd(&fill[bk], 1);
        skey[slot] = keys[t];
        sidx[slot] = (int)(t - q * n);
    }
}

__global__ void k_bucket_sort(int64_t NB, const int* __restrict__ start, const int* __restrict__ cnt,
                              uint64_t* __restrict__ skey, int* __restrict__ sidx) {
    for (int64_t bk = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; bk < NB; bk += (int64_t)gridDim.x * blockDim.x) {
        int c = cnt[bk];
        if (c < 2) continue;
        int s = start[bk];
        for (int i = 1; i < c; i++) {
            uint64_t k = skey[s + i];
            int v = sidx[s + i];
            int j = i - 1;
            while (j >= 0 && (skey[s + j] > k || (skey[s + j] == k && sidx[s + j] > v))) {
                skey[s + j + 1] = skey[s + j];
                sidx[s + j + 1] = sidx[s + j];
                j--;
            }
            skey[s + j + 1] = k;
            sidx[s + j + 1] = v;
        }
    }
}

// out[q, perm[q, s] * seg + t] = ids[s * seg + t]   (inverse permutation of the prefix ids)
__global__ void k_scatter_ids(const int* __restrict__ perm, int64_t n, int64_t Q, int seg,
                              const int* __restrict__ ids, int* __restrict__ out) {
    int64_t L = n * seg, N = Q * L;
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / L, i = t - q * L, s = i / seg, u = i - s * seg;
        out[q * L + (int64_t)perm[q * n + s] * seg + u] = ids[i];
    }
}

// out[q, s * seg + t] = x[perm[q, s] * seg + t]   (permuted source column)
__global__ void k_gather_col(const int* __restrict__ perm, int64_t n, int64_t Q, int seg,
                             const uint8_t* __restrict__ x, uint8_t* __restrict__ out) {
    int64_t L = n * seg, N = Q * L;
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < N; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t q = t / L, i = t - q * L, s = i / seg, u = i - s * seg;
        out[t] = x[(int64_t)perm[q * n + s] * seg + u];
    }
}

// ------------------------------------------------------------------------------------------------ tile path
// Samples sorted by (idb, yf): the ida groups are contiguous and nested in the idb groups. Tiles = runs of whole
// idb groups whose local histograms ((ida groups + idb groups) x R bins) fit a block; per (tile, row) the counts of
// (local group, x) are taken in shared memory and summed by claiming each bin once (the bins return to zero, so a
// persistent block zeroes its histogram once). The sums are integers: same result as the other paths.
__global__ void k_key2_hist(const int* __restrict__ idb, const uint8_t* __restrict__ yf, int64_t L, int R,
                            int* __restrict__ cnt2) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < L; i += (int64_t)gridDim.x * blockDim.x)
        atomicAdd(&cnt2[(int64_t)idb[i] * R + yf[i]], 1);
}

// mixed idb groups (at least two yf values): only they contribute to a CMI numerator. For a pure group the
// (ida, x) and (idb, x) counts are the same multiset, so its terms cancel exactly, for every candidate and for every
// permutation of the samples (the prefix partition does not change under the inverse permutation).
__global__ void k_group_mixed(const int* __restrict__ cnt2, int64_t mb, int R, int only, int* __restrict__ mixed) {
    for (int64_t g = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; g < mb; g += (int64_t)gridDim.x * blockDim.x) {
        int na = 0;
        for (int v = 0; v < R; v++) na += cnt2[g * R + v] > 0;
        mixed[g] = only ? na >= 2 : na >= 1;
    }
}

// Prefix tables of few samples in one launch (one block): amap, the counts pca / pcb, their table sums and the
// numbers of ids present (the ids are dense) into info[0 .. 3], the integers of the separate kernels. With mixed:
// also the (idb, yf) counts, the mixed idb groups (at least two yf values when only, else one) and their samples
// into info[7], as k_key2_hist / k_group_mixed / k_mixed_samples.
__global__ void k_prefix_block(const int* __restrict__ ida, const int* __restrict__ idb, int L, int ma, int mb,
                               const long long* __restrict__ tab, int* __restrict__ amap, int* __restrict__ pca,
                               int* __restrict__ pcb, long long* __restrict__ info, const uint8_t* __restrict__ yf,
                               int R, int* __restrict__ mixed, int only) {
    extern __shared__ int hpre[];
    __shared__ long long red[32];
    int* ha = hpre;
    int* hb = hpre + ma;
    int* h2 = hpre + ma + mb;
    const int n2 = mixed ? mb * R : 0;
    for (int k = threadIdx.x; k < ma + mb + n2; k += blockDim.x) hpre[k] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        const int a = ida[i], b = idb[i];
        amap[a] = b;
        atomicAdd(&ha[a], 1);
        atomicAdd(&hb[b], 1);
        if (mixed) atomicAdd(&h2[b * R + yf[i]], 1);
    }
    __syncthreads();
    if (mixed) {
        long long le = 0;
        for (int g = threadIdx.x; g < mb; g += blockDim.x) {
            int na = 0, c = 0;
            for (int v = 0; v < R; v++) {
                na += h2[g * R + v] > 0;
                c += h2[g * R + v];
            }
            const int mx = only ? na >= 2 : na >= 1;
            mixed[g] = mx;
            if (mx) le += c;
        }
        le = block_sum_ll(le, red);
        if (threadIdx.x == 0) info[7] = le;
    }
    long long sa = 0, sb = 0, na = 0, nb = 0;
    for (int k = threadIdx.x; k < ma; k += blockDim.x) {
        const int c = ha[k];
        pca[k] = c;
        sa += tab[c];
        na += c > 0;
    }
    for (int k = threadIdx.x; k < mb; k += blockDim.x) {
        const int c = hb[k];
        pcb[k] = c;
        sb += tab[c];
        nb += c > 0;
    }
    sa = block_sum_ll(sa, red);
    sb = block_sum_ll(sb, red);
    na = block_sum_ll(na, red);
    nb = block_sum_ll(nb, red);
    if (threadIdx.x == 0) {
        info[0] = sa;
        info[1] = sb;
        info[2] = na;
        info[3] = nb;
    }
}

// sum of table[count] over the ids of one row of few samples (one block, counts in shared memory), into *out
__global__ void k_sums_block(const int* __restrict__ ids, int N, int K, const long long* __restrict__ tab,
                             long long* __restrict__ out) {
    extern __shared__ int hsum[];
    __shared__ long long red[32];
    for (int k = threadIdx.x; k < K; k += blockDim.x) hsum[k] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += blockDim.x) atomicAdd(&hsum[ids[i]], 1);
    __syncthreads();
    long long s = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) s += tab[hsum[k]];
    s = block_sum_ll(s, red);
    if (threadIdx.x == 0) *out = s;
}

// samples of the mixed groups (the tile path's count of mixed samples), into *le (zeroed)
__global__ void k_mixed_samples(const int* __restrict__ cnt2, const int* __restrict__ mixed, int64_t K2, int R,
                                long long* __restrict__ le) {
    __shared__ long long red[32];
    long long c = 0;
    for (int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; k < K2; k += (int64_t)gridDim.x * blockDim.x)
        if (mixed[k / R]) c += cnt2[k];
    c = block_sum_ll(c, red);
    if (threadIdx.x == 0 && c) atomicAdd((ull*)le, (ull)c);
}

// masked counts of the mixed groups and their presence flags
__global__ void k_mask_counts(const int* __restrict__ cnt2, const int* __restrict__ mixed, int64_t K2, int R,
                              int* __restrict__ cntm, int* __restrict__ pres) {
    for (int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; k < K2; k += (int64_t)gridDim.x * blockDim.x) {
        int c = mixed[k / R] ? cnt2[k] : 0;
        cntm[k] = c;
        pres[k] = c > 0;
    }
}

// per compacted mixed group cg (group gl[cg]): cost (a groups + 1) and samples; n_mixed on the device
__global__ void k_compact_groups(const int* __restrict__ mixed, const int* __restrict__ cpos, int64_t mb,
                                 int* __restrict__ gl) {
    for (int64_t g = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; g < mb; g += (int64_t)gridDim.x * blockDim.x)
        if (mixed[g]) gl[cpos[g]] = (int)g;
}

__global__ void k_cgroup_cost(const int* __restrict__ gl, const int* __restrict__ nmp, int64_t mb,
                              const int* __restrict__ cnt2, int R, long long* __restrict__ cost,
                              long long* __restrict__ samp) {
    int nm = *nmp;
    for (int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; c < mb; c += (int64_t)gridDim.x * blockDim.x) {
        if (c >= nm) {
            cost[c] = 0;
            samp[c] = 0;
            continue;
        }
        int64_t g = gl[c];
        int na = 0;
        long long sm = 0;
        for (int v = 0; v < R; v++) {
            int x = cnt2[g * R + v];
            na += x > 0;
            sm += x;
        }
        cost[c] = na + 1;
        samp[c] = sm;
    }
}

__global__ void k_tile_brk(const long long* __restrict__ pcost, const long long* __restrict__ psamp,
                           const int* __restrict__ nmp, int64_t mb, long long Bc, long long Smax,
                           int* __restrict__ brk) {
    int nm = *nmp;
    for (int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; c < mb; c += (int64_t)gridDim.x * blockDim.x)
        brk[c] = c >= nm ? 0
                         : (c == 0 ? 1
                                   : ((pcost[c] / Bc != pcost[c - 1] / Bc) || (psamp[c] / Smax != psamp[c - 1] / Smax)));
}

__global__ void k_tile_info(const int* __restrict__ brk, const int* __restrict__ tinc, const int* __restrict__ gl,
                            int64_t mb, int R, const int* __restrict__ start2, const int* __restrict__ aidx,
                            int* __restrict__ t_fb, int* __restrict__ t_fa, int* __restrict__ t_ps) {
    for (int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; c < mb; c += (int64_t)gridDim.x * blockDim.x)
        if (brk[c]) {
            int t = tinc[c] - 1;
            int64_t g = gl[c];
            t_fb[t] = (int)c;
            t_fa[t] = aidx[g * R];
            t_ps[t] = start2[g * R];
        }
}

// info: [0] tiles, [1] mixed groups, [2] mixed a groups, [3] mixed samples (filled by the caller)
__global__ void k_tile_ends(const int* __restrict__ info, const int* __restrict__ t_fb, const int* __restrict__ t_fa,
                            const int* __restrict__ t_ps, int64_t cap, int* __restrict__ t_pe,
                            int* __restrict__ t_cost) {
    int nt = info[0], nm = info[1], na_total = info[2], Le = info[3];
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < cap && t < nt;
         t += (int64_t)gridDim.x * blockDim.x) {
        bool last = t == nt - 1;
        t_pe[t] = last ? Le : t_ps[t + 1];
        int na = (last ? na_total : t_fa[t + 1]) - t_fa[t];
        int nb = (last ? nm : t_fb[t + 1]) - t_fb[t];
        t_cost[t] = na | (nb << 16);
    }
}

__global__ void k_tile_scatter(const int* __restrict__ idb, const uint8_t* __restrict__ yf, int64_t L, int R,
                               const int* __restrict__ mixed, const int* __restrict__ cpos,
                               const int* __restrict__ start2, int* __restrict__ fill2, const int* __restrict__ aidx,
                               const int* __restrict__ tinc, const int* __restrict__ t_fb,
                               const int* __restrict__ t_fa, int* __restrict__ order, unsigned* __restrict__ loc,
                               int* __restrict__ posk, int* __restrict__ mark) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < L; i += (int64_t)gridDim.x * blockDim.x) {
        int g = idb[i];
        if (!mixed[g]) {
            posk[i] = -1;
            mark[i] = 0;
            continue;
        }
        int c = cpos[g];
        int64_t key = (int64_t)g * R + yf[i];
        int k = start2[key] + atomicAdd(&fill2[key], 1);
        int t = tinc[c] - 1;
        order[k] = (int)i;
        loc[k] = (unsigned)(aidx[key] - t_fa[t]) | ((unsigned)(c - t_fb[t]) << 16);
        posk[i] = k;
        mark[i] = 1;
    }
}

// table sums of the mixed groups: s[0] += table[n] over mixed a groups (cntm), s[1] over mixed b groups
__global__ void k_mixed_sums(const int* __restrict__ cntm, int64_t K2, const int* __restrict__ pcb,
                             const int* __restrict__ mixed, int64_t mb, const long long* __restrict__ tab,
                             ull* __restrict__ s) {
    __shared__ long long red[32];
    long long a = 0, b = 0;
    for (int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; k < K2; k += (int64_t)gridDim.x * blockDim.x)
        a += tab[cntm[k]];
    for (int64_t g = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; g < mb; g += (int64_t)gridDim.x * blockDim.x)
        if (mixed[g]) b += tab[pcb[g]];
    a = block_sum_ll(a, red);
    b = block_sum_ll(b, red);
    if (threadIdx.x == 0) {
        if (a) atomicAdd(&s[0], (ull)a);
        if (b) atomicAdd(&s[1], (ull)b);
    }
}

__global__ void k_fill_diff(long long* __restrict__ out, int64_t n, const long long* __restrict__ s) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = s[1] - s[0];
}

// persistent blocks over items (row b, tile t), item = b * nt + t; out[b] holds S2 - S1 on entry
__global__ void k_cmi_tile(const int* __restrict__ order, const unsigned* __restrict__ loc,
                           const int* __restrict__ t_ps, const int* __restrict__ t_pe, const int* __restrict__ t_cost,
                           const int* __restrict__ ntp, int64_t B, const uint8_t* __restrict__ X, int64_t ldx,
                           const int* __restrict__ row_of, const int* __restrict__ set_of,
                           const int* __restrict__ sig, int64_t n_sig, int seg, int R, int bins,
                           const long long* __restrict__ tab, ull* __restrict__ out,
                           const int* __restrict__ gidx, const int* __restrict__ lep) {
    extern __shared__ int hs[];
    __shared__ long long red[32];
    const int nt = *ntp;
    const int64_t Le = lep ? *lep : 0;
    const int64_t n_items = B * nt;
    for (int k = threadIdx.x; k < bins; k += blockDim.x) hs[k] = 0;
    __syncthreads();
    long long acc = 0;
    int64_t cur_b = -1;
    for (int64_t it = blockIdx.x; it < n_items; it += gridDim.x) {
        int64_t b = it / nt;
        int t = (int)(it - b * nt);
        if (b != cur_b) {
            if (cur_b >= 0) {
                long long s = block_sum_ll(acc, red);
                if (threadIdx.x == 0 && s) atomicAdd(&out[cur_b], (ull)s);
                acc = 0;
            }
            cur_b = b;
        }
        int na = t_cost[t] & 0xFFFF;
        int* ha = hs;
        int* hb = hs + na * R;
        const uint8_t* x = X + (int64_t)row_of[b] * ldx;
        const int* sg = sig ? sig + (int64_t)set_of[b] * n_sig : nullptr;
        const int* gg = gidx ? gidx + (int64_t)set_of[b] * Le : nullptr;
        int k0 = t_ps[t], k1 = t_pe[t];
        for (int k = k0 + threadIdx.x; k < k1; k += blockDim.x) {
            int i;
            if (gg) i = gg[k];
            else {
                i = order[k];
                if (sg) i = seg == 1 ? sg[i] : sg[i / seg] * seg + i % seg;
            }
            int v = x[i];
            unsigned u = loc[k];
            atomicAdd(&ha[(u & 0xFFFF) * R + v], 1);
            atomicAdd(&hb[(u >> 16) * R + v], 1);
        }
        __syncthreads();
        for (int k = k0 + threadIdx.x; k < k1; k += blockDim.x) {
            int i;
            if (gg) i = gg[k];
            else {
                i = order[k];
                if (sg) i = seg == 1 ? sg[i] : sg[i / seg] * seg + i % seg;
            }
            int v = x[i];
            unsigned u = loc[k];
            int c = atomicExch(&ha[(u & 0xFFFF) * R + v], 0);
            if (c) acc += tab[c];
            c = atomicExch(&hb[(u >> 16) * R + v], 0);
            if (c) acc -= tab[c];
        }
        __syncthreads();
    }
    if (cur_b >= 0) {
        long long s = block_sum_ll(acc, red);
        if (threadIdx.x == 0 && s) atomicAdd(&out[cur_b], (ull)s);
    }
}

__global__ void k_last(const int* __restrict__ scan, int64_t K, int* __restrict__ m) { *m = scan[K - 1]; }

__global__ void k_total(const int* __restrict__ in, const int* __restrict__ ex, int64_t K, int* __restrict__ m) {
    *m = ex[K - 1] + in[K - 1];
}

__global__ void k_put_m(const int* __restrict__ ma, const int* __restrict__ mb, long long* __restrict__ out) {
    out[0] = ma ? *ma : -1;
    out[1] = mb ? *mb : -1;
}

__global__ void k_fill_i64(long long* __restrict__ out, int64_t n, long long v) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = v;
}

// ------------------------------------------------------------------------------------------------ engine
struct Opts {
    double alpha = 0.05;
    int n_surr = 100;
    uint64_t seed = 42;
    int rng = 0;   // 0 device, 1 shared, 2 bijection
    int bij_rounds = 8;  // rounds of the keyed bijection (rng 2)
    int64_t bij_fy_max = 1024;  // rng 2: Fisher-Yates rows up to this size, the network above
    int test = 0;  // 0 paper, 1 maxstat
    int max_steps = -1;
    bool pruning = true, final_test = true, sparse = true, bound_prune = true;
    int surr_chunk = 0;
    bool early_stop = false;  // maxstat: stop once the exceedance count decides p >= alpha (the logged p then counts
                              // the surrogates up to there); off: every surrogate is counted
    int surrogate = 0;  // 0 sample, 1 segment
    int seg_len = 1, n_seg = 0;
    int rng_grid = 272;  // blocks of 256 threads of the torch-compatible key kernel; <= 0: torch grid of this GPU
    int64_t global_elems = 0;  // int32 elements of the global-memory buffers of a chunk (0: planned, Worker::room)
    double sparse_factor = 4.0;
    int path = 0;  // 0 auto, 1 force smem/global dense, 2 force global dense, 3 force sparse when possible, 4 tile
    int tile_bins = 6144;      // shared-memory bins of a tile block
    int tile_samples = 4096;   // samples of a tile (a larger idb group is one tile)
    int tile_threads = 512;
    double tile_sparse = 8.0;  // sparse instead of tile when tile_sparse * mean visited < L
    int workers = 0;  // worker threads (streams) per GPU; 0: 2 on compute capability 7.x, above 8 for series of at
                      // most 8,192 samples (latency-bound single-block kernels) and 4 for longer ones, at most as many
                      // as the device holds the work of one target for (worker_bytes); the outputs do not depend on it
    bool mixed = true;     // tile path visits only the idb groups with two or more yf values (exact)
    bool seq_test = false; // paper / backward tests stop once the decision is fixed (same networks, partial p)
    int seq_chunk = 20;
    int64_t perm_bytes = 0;          // work memory of one permutation chunk (0: planned, Worker::room)
    int perm_kernel = 1;             // 1 fused per-row argsort, 0 stored keys + global bucket sort
    int64_t final_bytes = 0;         // work memory of one surrogate chunk of the final test (0: planned, Worker::room)
    double hash_factor = 4.0;        // fold by hashing when the key space exceeds hash_factor x the samples
    double tile_frac = 0.5;          // tile path also when the mixed samples are at most this share of L
    bool needed_perm = true;         // tile path: permutations only at the mixed positions
    int backward_mode = 1;           // 1 prefix / suffix ids O(m L), 0 leave-one-out folds O(m^2 L)
    int smem_copies = 16;            // shared-memory path: histogram copies per block (one per warp at most)
    int smem_unroll = 1;             // shared-memory path: 1 four, 2 eight load pairs in flight per thread
    int64_t smem_copy_bytes = 16384; // shared memory the copies may take
    bool inverse = true;             // rng 'bijection', network rows: paper tests on the sparse path and the final
                                     // joint test visit only the permuted non-mode samples (same integers)
    double final_sparse_share = 0.5; // final test by the non-mode samples while they are at most this share of k L
    double inverse_factor = 8.0;     // paper-test surrogates by the inverse (sparse) also on the other paths when
                                     // inverse_factor x the non-mode samples of x is below L
    int sparse_count = 1;            // sparse path: 1 count by sorting the keys of each row, 0 hash tables
    int64_t sort_smem_cap = 1LL << 30; // rows with more visited samples are sorted in global memory
    double sparse_rows = -1.0;       // shared-memory dense batches: rows with sparse_rows x visited samples below L
                                     // take the sparse path (same integers); 0 keeps every row dense; < 0: 16 on
                                     // compute capability 7.x, 64 above (development timings, small tier)
    bool fold_block = true;          // folds of at most 8,192 keys in one launch (the same partitions)
    int device = -1;                 // the CUDA device of an engine whose rows lie in pinned host memory
};

struct LogRec {
    int64_t y;
    int stage;  // 1 forward, 2 backward, 3 final
    std::vector<int64_t> src;
    long long num;
    double p;
};

struct TargetResult {
    int64_t y;
    std::vector<int64_t> net;      // network of the target (final test applied)
    std::vector<int64_t> net_all;  // selected set before the final decision (for FDR)
    double p;                      // final p (NaN when final_test is off)
    std::vector<LogRec> log;
    std::vector<long long> stats;
};

static inline int grid_for(int64_t N, int threads = 256, int cap = 8192) {
    int64_t g = (N + threads - 1) / threads;
    return (int)std::max<int64_t>(1, std::min<int64_t>(g, cap));
}

// The bytes of new segments of the PyTorch allocator that this process can take on device `dev` now
// (tnx_pt::memory::device_room, as the plans of the pseudotime stages count them): the free memory of the device less
// the part below a page and one page, in whole 2 MiB granules (under a memory fraction of the process, at most that
// fraction of the device less what the allocator reserves), and the cached segments of the allocator that hold no
// tensor. The free parts of segments that also hold tensors are not in it: a plan counts them with its blocks
// (tnx_pt::memory::blocks_need). The test hook native_plan_bytes bounds it, as it bounds the plans of the
// native pipeline.
static int64_t device_bytes(int dev) {
    return tnx_pt::memory::device_room(static_cast<c10::DeviceIndex>(dev));
}

// The device blocks of the work of one target that a worker holds at least besides its chunks (the rule of the
// worker count of run_many), in the order of their allocation: the six int32 id vectors of the folds and of the base
// and selected fields, a hash fold (its uint64 table, its int32 slot of each sample, the int32 flags and counts of its
// at most 4 L slots and its ids) and, when the tile path is open (`tiles`), the five int32 arrays of each sample of
// the tile structure of a prefix. The arrays of the prefix states grow with the states of a target; a target whose
// work does not fit beside those of the other workers runs again with the device to itself (run_many).
static std::vector<int64_t> worker_blocks(int64_t L, bool tiles) {
    std::vector<int64_t> blocks(6, 4 * L);
    for (const int64_t bytes : {32 * L, 4 * L, 16 * L, 16 * L, 4 * L}) blocks.push_back(bytes);
    if (tiles)
        for (int i = 0; i < 5; ++i) blocks.push_back(4 * L);
    return blocks;
}

// The bytes of those blocks (their sum, which engine_bytes gives the Python layer).
static int64_t worker_bytes(int64_t L, bool tiles) {
    int64_t sum = 0;
    for (const int64_t bytes : worker_blocks(L, tiles)) sum += bytes;
    return sum;
}

// The blocks of `workers` workers held at one time.
static std::vector<int64_t> workers_blocks(int64_t L, bool tiles, int64_t workers) {
    std::vector<int64_t> blocks;
    const std::vector<int64_t> one = worker_blocks(L, tiles);
    for (int64_t w = 0; w < workers; ++w) blocks.insert(blocks.end(), one.begin(), one.end());
    return blocks;
}

struct Engine;

struct Prefix {
    Tensor ida, idb, amap, pca, pcb;
    int64_t ma = 0, mb = 0;
    long long S1 = 0, S2 = 0;
    const uint8_t* yf = nullptr;
    // tile structure (built on first use)
    bool tiles = false;
    Tensor order, loc, t_ps, t_pe, t_cost, t_n, t_s;
    Tensor mixed, posk, cum;  // mixed idb groups, tile position of each mixed sample (-1 otherwise), mixed counts
    bool groups = false;      // mixed groups and their sample count known (tiles built on first use)
    int64_t nt = -1, Le = -1;
};

struct Engine {
    int dev;
    Opts o;
    int n_workers = 1;  // workers that share the device memory (run_many)
    Tensor Pt, Ft;
    const uint8_t *P, *F;
    int64_t ldP, ldF, n_rows, L;
    int R;
    std::vector<Tensor> cond;  // uint8 (L,) contiguous: [c0 at t + tau, c0 at t, c1 ...]
    Tensor tab;                // int64 (L + 1)
    int shift;
    double unit, log2L;
    int smem_limit, sm_count, max_threads_sm, smem_per_sm, cc_major;
    // sparse index over the pool rows of the current run
    std::vector<int64_t> pool;
    Tensor sp_loc, sp_rowptr, sp_pos, sp_val;
    std::vector<int> sp_loc_h, sp_nnz_h;
    std::vector<long long> sp_rowptr_h;  // host copy of sp_rowptr
    std::vector<long long> sx_h;  // marginal sums of the pool rows
    Tensor sp_mode;               // mode of each pool row (uint8)
    bool csr = false;             // visited-sample index built
    std::mutex mu;
    // held shared by a worker for each target, and alone by a worker that runs a target again after it ran out of
    // memory beside the other workers of the device
    std::shared_mutex gate;

    // The rows of the samples (P: the past, F: the future) in the memory of the device, or in pinned host memory
    // that the kernels read in place (bins that the device cannot hold; opts "device" names the device then).
    static const uint8_t* rows_pointer(const Tensor& t, int dev) {
        if (t.is_cuda()) return t.data_ptr<uint8_t>();
        c10::cuda::CUDAGuard g(dev);
        const uint8_t* base = static_cast<const uint8_t*>(t.storage().data());
        void* mapped = nullptr;
        CK(cudaHostGetDevicePointer(&mapped, const_cast<uint8_t*>(base), 0));
        return static_cast<const uint8_t*>(mapped) + (t.data_ptr<uint8_t>() - base);
    }

    Engine(Tensor P_, Tensor F_, std::vector<Tensor> cond_, int64_t R_, py::dict opts) {
        TORCH_CHECK((P_.is_cuda() || P_.is_pinned()) && P_.scalar_type() == torch::kUInt8 && P_.dim() == 2 &&
                    P_.stride(1) == 1);
        TORCH_CHECK((F_.is_cuda() || F_.is_pinned()) && F_.scalar_type() == torch::kUInt8 && F_.dim() == 2 &&
                    F_.stride(1) == 1);
        TORCH_CHECK(P_.sizes() == F_.sizes() && P_.device() == F_.device());
        dev = P_.get_device();
        Pt = P_;
        Ft = F_;
        ldP = P_.stride(0);
        ldF = F_.stride(0);
        n_rows = P_.size(0);
        L = P_.size(1);
        R = (int)R_;
        TORCH_CHECK(R >= 1 && R <= 256, "R must be in [1, 256]");
        for (auto& c : cond_) {
            TORCH_CHECK(c.is_cuda() && c.scalar_type() == torch::kUInt8 && c.dim() == 1 && c.size(0) == L);
            cond.push_back(c.contiguous());
        }
        parse(opts);
        if (!P_.is_cuda()) {
            dev = o.device;
            TORCH_CHECK(dev >= 0 && dev < c10::cuda::device_count(), "POINT: rows in host memory need the device "
                        "option (a CUDA device index)");
        }
        P = rows_pointer(P_, dev);
        F = rows_pointer(F_, dev);
        c10::cuda::CUDAGuard g(dev);
        shift = table_shift(L);
        auto th = host_table(L, shift);
        tab = torch::from_blob(th.data(), {L + 1}, torch::kInt64).clone().to(torch::Device(torch::kCUDA, dev));
        unit = 1.0 / ((double)L * std::ldexp(1.0, shift));
        log2L = cr_log2_u64((uint64_t)L);
        cudaDeviceProp prop;
        CK(cudaGetDeviceProperties(&prop, dev));
        smem_limit = (int)prop.sharedMemPerBlockOptin - 1024;
        sm_count = prop.multiProcessorCount;
        max_threads_sm = prop.maxThreadsPerMultiProcessor;
        smem_per_sm = (int)prop.sharedMemPerMultiprocessor;
        cc_major = prop.major;
        if (o.sparse_rows < 0) o.sparse_rows = prop.major < 8 ? 16.0 : 64.0;
        CK(cudaFuncSetAttribute(k_cmi_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_limit));
        CK(cudaFuncSetAttribute(k_cmi_sparse<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_limit));
        CK(cudaFuncSetAttribute(k_cmi_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_limit));
        o.tile_bins = std::min(o.tile_bins, smem_limit / 4);
        sort_classes();
    }

    // shared-memory classes of the sorting sparse kernel that fit this GPU, by capacity (visited samples of a row)
    struct SortCls {
        int cap, threads;
        size_t smem;
        void (*launch)(const SortArgs&, int, size_t, cudaStream_t);
    };
    std::vector<SortCls> scls;
    template <int T, int I>
    static void launch_sort(const SortArgs& a, int rows, size_t smem, cudaStream_t s) {
        k_cmi_sort<T, I><<<rows, T, smem, s>>>(a);
    }
    template <int T, int I>
    void add_sort_class() {
        const size_t smem = sizeof(typename SortClass<T, I>::Smem);
        cudaFuncAttributes fa;
        CK(cudaFuncGetAttributes(&fa, k_cmi_sort<T, I>));
        if ((int64_t)smem + (int64_t)fa.sharedSizeBytes > (int64_t)smem_limit + 1024) return;
        CK(cudaFuncSetAttribute(k_cmi_sort<T, I>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        scls.push_back({T * I, T, smem, &Engine::launch_sort<T, I>});
    }
    void sort_classes() {
        add_sort_class<32, 4>();
        add_sort_class<64, 8>();
        add_sort_class<128, 8>();
        add_sort_class<256, 8>();
        add_sort_class<256, 16>();
        add_sort_class<512, 16>();
        add_sort_class<512, 32>();
    }

    void parse(py::dict d) {
        for (auto item : d) {
            std::string k = py::str(item.first);
            py::handle v = item.second;
            if (k == "alpha") o.alpha = v.cast<double>();
            else if (k == "n_surrogates") o.n_surr = v.cast<int>();
            else if (k == "seed") o.seed = v.cast<uint64_t>();
            else if (k == "rng") o.rng = v.cast<int>();
            else if (k == "test") o.test = v.cast<int>();
            else if (k == "max_steps") o.max_steps = v.cast<int>();
            else if (k == "pruning") o.pruning = v.cast<bool>();
            else if (k == "final_test") o.final_test = v.cast<bool>();
            else if (k == "sparse") o.sparse = v.cast<bool>();
            else if (k == "bound_prune") o.bound_prune = v.cast<bool>();
            else if (k == "surr_chunk") o.surr_chunk = v.cast<int>();
            else if (k == "early_stop") o.early_stop = v.cast<bool>();
            else if (k == "surrogate") o.surrogate = v.cast<int>();
            else if (k == "seg_len") o.seg_len = v.cast<int>();
            else if (k == "n_seg") o.n_seg = v.cast<int>();
            else if (k == "rng_grid") o.rng_grid = v.cast<int>();
            else if (k == "bij_rounds") o.bij_rounds = v.cast<int>();
            else if (k == "bij_fy_max") o.bij_fy_max = v.cast<int64_t>();
            else if (k == "smem_unroll") o.smem_unroll = v.cast<int>();
            else if (k == "global_elems") o.global_elems = v.cast<int64_t>();
            else if (k == "sparse_factor") o.sparse_factor = v.cast<double>();
            else if (k == "path") o.path = v.cast<int>();
            else if (k == "workers") o.workers = v.cast<int>();
            else if (k == "tile_bins") o.tile_bins = v.cast<int>();
            else if (k == "tile_samples") o.tile_samples = v.cast<int>();
            else if (k == "tile_threads") o.tile_threads = v.cast<int>();
            else if (k == "tile_sparse") o.tile_sparse = v.cast<double>();
            else if (k == "mixed") o.mixed = v.cast<bool>();
            else if (k == "seq_test") o.seq_test = v.cast<bool>();
            else if (k == "seq_chunk") o.seq_chunk = v.cast<int>();
            else if (k == "perm_bytes") o.perm_bytes = v.cast<int64_t>();
            else if (k == "perm_kernel") o.perm_kernel = v.cast<int>();
            else if (k == "final_bytes") o.final_bytes = v.cast<int64_t>();
            else if (k == "hash_factor") o.hash_factor = v.cast<double>();
            else if (k == "tile_frac") o.tile_frac = v.cast<double>();
            else if (k == "needed_perm") o.needed_perm = v.cast<bool>();
            else if (k == "backward_mode") o.backward_mode = v.cast<int>();
            else if (k == "smem_copies") o.smem_copies = v.cast<int>();
            else if (k == "smem_copy_bytes") o.smem_copy_bytes = v.cast<int64_t>();
            else if (k == "inverse") o.inverse = v.cast<bool>();
            else if (k == "final_sparse_share") o.final_sparse_share = v.cast<double>();
            else if (k == "inverse_factor") o.inverse_factor = v.cast<double>();
            else if (k == "sparse_count") o.sparse_count = v.cast<int>();
            else if (k == "sort_smem_cap") o.sort_smem_cap = v.cast<int64_t>();
            else if (k == "sparse_rows") o.sparse_rows = v.cast<double>();
            else if (k == "fold_block") o.fold_block = v.cast<bool>();
            else if (k == "device") o.device = v.cast<int>();
            else throw std::runtime_error("unknown option " + k);
        }
        // n + 1 surrogate rows and the p (e + 1) / (n + 1) need 1 <= n < 2^31 - 1; alpha is a level
        if (o.n_surr < 1 || o.n_surr > 2147483646)
            throw std::invalid_argument("n_surrogates must be an integer in [1, 2^31 - 2]; got " +
                                        std::to_string(o.n_surr));
        if (!(o.alpha > 0.0 && o.alpha <= 1.0))
            throw std::invalid_argument("alpha must be a number in (0, 1]; got " + std::to_string(o.alpha));
        if (o.surrogate == 0) {
            o.seg_len = 1;
            o.n_seg = (int)L;
        }
        TORCH_CHECK((int64_t)o.seg_len * o.n_seg == L, "segments must tile the samples");
    }

    // dominant-state index of the pool rows (once per pool)
    void build_pool(const std::vector<int64_t>& pool_, cudaStream_t st) {
        std::lock_guard<std::mutex> lk(mu);
        if (pool_ == pool && sp_loc.defined()) return;
        pool = pool_;
        c10::cuda::CUDAGuard g(dev);
        auto i32 = torch::dtype(torch::kInt32).device(torch::kCUDA, dev);
        int64_t np_ = (int64_t)pool.size();
        std::vector<int> rows_h(pool.begin(), pool.end());
        Tensor rows = torch::from_blob(rows_h.data(), {np_}, torch::kInt32).clone().to(torch::Device(torch::kCUDA, dev));
        Tensor mode = torch::empty({np_}, torch::dtype(torch::kUInt8).device(torch::kCUDA, dev));
        Tensor nnz = torch::empty({np_}, i32);
        Tensor sx = torch::empty({np_}, torch::dtype(torch::kInt64).device(torch::kCUDA, dev));
        if (np_)
            k_row_stats<<<(int)np_, 256, 0, st>>>(P, ldP, rows.data_ptr<int>(), L, (const long long*)tab.data_ptr<int64_t>(),
                                                  mode.data_ptr<uint8_t>(), nnz.data_ptr<int>(),
                                                  (long long*)sx.data_ptr<int64_t>());
        CK(cudaGetLastError());
        sp_nnz_h.assign(np_, 0);
        sx_h.assign(np_, 0);
        if (np_) {
            CK(cudaMemcpyAsync(sp_nnz_h.data(), nnz.data_ptr<int>(), 4 * np_, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(sx_h.data(), sx.data_ptr<int64_t>(), 8 * np_, cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
        sp_mode = mode;
        sp_loc_h.assign(n_rows, -1);
        for (int64_t i = 0; i < np_; i++) sp_loc_h[pool[i]] = (int)i;
        // the visited-sample index is built only when a row can take the sparse path (tile_sparse * visited < L
        // for R that the tile path takes; always for larger R or a forced sparse path)
        bool tile_r = (int64_t)(2 * (R + 1)) * R <= o.tile_bins && R <= 255;
        int min_nnz = np_ ? *std::min_element(sp_nnz_h.begin(), sp_nnz_h.end()) : 0;
        csr = o.sparse && np_ && (o.path == 3 || !tile_r || o.tile_sparse * min_nnz < (double)L);
        if (csr) {
            // the index (5 bytes for each visited sample and the row offsets) only when it fits beside the work of
            // one target: the numerators are the same integers on the dense and tile paths without it
            int64_t visited = 0;
            for (int64_t i = 0; i < np_; i++) visited += sp_nnz_h[i];
            std::vector<int64_t> blocks{4 * visited, visited, 8 * (np_ + 1)};
            const std::vector<int64_t> work = worker_blocks(L, tile_r);
            blocks.insert(blocks.end(), work.begin(), work.end());
            csr = tnx_pt::memory::blocks_need(blocks, static_cast<c10::DeviceIndex>(dev)) <= device_bytes(dev);
        }
        if (!csr) {
            sp_rowptr = Tensor();
            sp_pos = Tensor();
            sp_val = Tensor();
            sp_loc = rows;
            CK(cudaStreamSynchronize(st));
            return;
        }
        std::vector<long long> rp(np_ + 1, 0);
        for (int64_t i = 0; i < np_; i++) rp[i + 1] = rp[i] + sp_nnz_h[i];
        sp_rowptr = torch::from_blob(rp.data(), {np_ + 1}, torch::kInt64).clone().to(torch::Device(torch::kCUDA, dev));
        sp_rowptr_h = rp;
        sp_pos = torch::empty({std::max<long long>(rp[np_], 1)}, i32);
        sp_val = torch::empty({std::max<long long>(rp[np_], 1)}, torch::dtype(torch::kUInt8).device(torch::kCUDA, dev));
        if (np_)
            k_row_fill<<<(int)np_, 256, 0, st>>>(P, ldP, rows.data_ptr<int>(), L, mode.data_ptr<uint8_t>(),
                                                 (const long long*)sp_rowptr.data_ptr<int64_t>(),
                                                 sp_pos.data_ptr<int>(), sp_val.data_ptr<uint8_t>());
        CK(cudaGetLastError());
        sp_loc = rows;
        CK(cudaStreamSynchronize(st));
    }

    int key_grid(int64_t numel) const {
        int cap = o.rng_grid > 0 ? o.rng_grid : sm_count * (max_threads_sm / 256);
        int64_t g = (numel + 255) / 256;
        return (int)std::min<int64_t>(g, cap);
    }
};

struct Worker {
    Engine* E;
    const Opts& o;
    cudaStream_t st;
    int dev;
    int64_t L;
    int R;
    Pcg64* shared;
    std::vector<LogRec>* log;
    std::vector<long long> stats;  // rows, maxstat surrogates, bound pruned, smem, global, sparse, tile rows, permutation keys, paper surrogates
    torch::TensorOptions i32, i64, u8, u64;

    Worker(Engine* e, cudaStream_t s, Pcg64* sh)
        : E(e), o(e->o), st(s), dev(e->dev), L(e->L), R(e->R), shared(sh), log(nullptr), stats(10, 0) {
        i32 = torch::dtype(torch::kInt32).device(torch::kCUDA, dev);
        i64 = torch::dtype(torch::kInt64).device(torch::kCUDA, dev);
        u8 = torch::dtype(torch::kUInt8).device(torch::kCUDA, dev);
        u64 = torch::dtype(torch::kUInt64).device(torch::kCUDA, dev);
    }

    const long long* tabp() const { return (const long long*)E->tab.data_ptr<int64_t>(); }
    // The bytes that this worker plans a chunk with: device_room of the device (device_bytes), shared by the workers
    // of the device. The chunks of a step do not change its integers (the outputs do not depend on the plan).
    int64_t room() const { return device_bytes(dev) / std::max(1, E->n_workers); }
    int64_t global_elems() const { return o.global_elems > 0 ? o.global_elems : std::max<int64_t>(1, room() / 4); }
    int64_t perm_bytes() const { return o.perm_bytes > 0 ? o.perm_bytes : room(); }
    int64_t final_bytes() const { return o.final_bytes > 0 ? o.final_bytes : room(); }
    // counts of N ids in [0, K) into cnt (zeroed): shared-memory histograms while K is small against N
    void hist(const int* ids, int64_t N, int64_t K, int* cnt) {
        const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>((N + 1023) / 1024, 2LL * E->sm_count));
        if (K <= 12288 && 4 * K <= N) {
            k_hist_smem<<<(int)blocks, 256, (size_t)(4 * K), st>>>(ids, N, (int)K, cnt);
        } else {
            k_hist<<<grid_for(N), 256, 0, st>>>(ids, N, cnt);
        }
    }
    void sync() { CK(cudaStreamSynchronize(st)); }
    Tensor zeros32(int64_t n) {
        Tensor t = torch::empty({std::max<int64_t>(n, 1)}, i32);
        CK(cudaMemsetAsync(t.data_ptr(), 0, 4 * std::max<int64_t>(n, 1), st));
        return t;
    }
    Tensor zeros64(int64_t n) {
        Tensor t = torch::empty({std::max<int64_t>(n, 1)}, i64);
        CK(cudaMemsetAsync(t.data_ptr(), 0, 8 * std::max<int64_t>(n, 1), st));
        return t;
    }
    template <typename T>
    std::vector<T> to_host(const Tensor& t, int64_t n) {
        std::vector<T> h(n);
        if (n) CK(cudaMemcpyAsync(h.data(), t.data_ptr(), sizeof(T) * n, cudaMemcpyDeviceToHost, st));
        sync();
        return h;
    }
    template <typename T>
    Tensor to_dev(const std::vector<T>& h, torch::TensorOptions opt) {
        Tensor t = torch::empty({(int64_t)std::max<size_t>(h.size(), 1)}, opt);
        if (!h.empty()) CK(cudaMemcpyAsync(t.data_ptr(), h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice, st));
        return t;
    }

    const uint8_t* prow(int64_t r) const { return E->P + r * E->ldP; }
    const uint8_t* frow(int64_t r) const { return E->F + r * E->ldF; }

    // ---- dense lexicographic ids. Ids: ids of Q rows (global over the rows), an upper bound of their count, and
    // the exact count on the device (and on the host once read). No host synchronization.
    struct Ids {
        Tensor ids;
        int64_t bound = 1;
        Tensor m_dev;      // int32 (1), exact count
        int64_t m = -1;    // exact count when known on the host
        int64_t row_ids = 0;  // > 0: the ids of row q of a batch lie in [q row_ids, (q + 1) row_ids)
        int64_t size() const { return m >= 0 ? m : bound; }
    };

    // fold of at most 8,192 keys in one launch (sorted in shared memory); keys below kmax
    static constexpr int64_t FOLD_BLOCK_MAX = 8192;
    Ids fold_block(const int* ids, const uint8_t* field, int64_t fstride, const uint8_t* const* fptr, int64_t N,
                   const int* idb, int64_t rb, int64_t kmax) {
        int end_bit = 1;
        while ((1LL << end_bit) < kmax + 1 && end_bit < 32) end_bit++;
        Ids out;
        out.ids = torch::empty({std::max<int64_t>(N, 1)}, i32);
        out.m_dev = torch::empty({1}, i32);
        int* op = out.ids.data_ptr<int>();
        int* mp = out.m_dev.data_ptr<int>();
        if (N <= 512)
            k_fold_block<128, 4><<<1, 128, sizeof(FoldBlock<128, 4>::Smem), st>>>(ids, field, fstride, fptr, L, (int)N, R,
                                                                                 idb, (int)rb, end_bit, op, mp);
        else if (N <= 1024)
            k_fold_block<256, 4><<<1, 256, sizeof(FoldBlock<256, 4>::Smem), st>>>(ids, field, fstride, fptr, L, (int)N, R,
                                                                                 idb, (int)rb, end_bit, op, mp);
        else if (N <= 2048)
            k_fold_block<256, 8><<<1, 256, sizeof(FoldBlock<256, 8>::Smem), st>>>(ids, field, fstride, fptr, L, (int)N, R,
                                                                                 idb, (int)rb, end_bit, op, mp);
        else if (N <= 4096)
            k_fold_block<512, 8><<<1, 512, sizeof(FoldBlock<512, 8>::Smem), st>>>(ids, field, fstride, fptr, L, (int)N, R,
                                                                                 idb, (int)rb, end_bit, op, mp);
        else
            k_fold_block<512, 16><<<1, 512, sizeof(FoldBlock<512, 16>::Smem), st>>>(ids, field, fstride, fptr, L, (int)N,
                                                                                   R, idb, (int)rb, end_bit, op, mp);
        CK(cudaGetLastError());
        out.bound = std::min<int64_t>(kmax, N);
        return out;
    }

    // folds of Q rows of at most 8,192 samples, one block per row (ids q L + rank, bound Q L)
    Ids fold_rows(const int* ids, const uint8_t* field, int64_t fstride, const uint8_t* const* fptr, int64_t Q,
                  int64_t m_row) {
        const int64_t kmax = std::max<int64_t>(m_row, 1) * R;
        int end_bit = 1;
        while ((1LL << end_bit) < kmax + 1 && end_bit < 32) end_bit++;
        Ids out;
        out.ids = torch::empty({std::max<int64_t>(Q * L, 1)}, i32);
        int* op = out.ids.data_ptr<int>();
        const int grid = (int)Q;
        if (L <= 512)
            k_fold_rows<128, 4><<<grid, 128, sizeof(FoldBlock<128, 4>::Smem), st>>>(ids, field, fstride, fptr, (int)L, R,
                                                                                   m_row, end_bit, op);
        else if (L <= 1024)
            k_fold_rows<256, 4><<<grid, 256, sizeof(FoldBlock<256, 4>::Smem), st>>>(ids, field, fstride, fptr, (int)L, R,
                                                                                   m_row, end_bit, op);
        else if (L <= 2048)
            k_fold_rows<256, 8><<<grid, 256, sizeof(FoldBlock<256, 8>::Smem), st>>>(ids, field, fstride, fptr, (int)L, R,
                                                                                   m_row, end_bit, op);
        else if (L <= 4096)
            k_fold_rows<512, 8><<<grid, 512, sizeof(FoldBlock<512, 8>::Smem), st>>>(ids, field, fstride, fptr, (int)L, R,
                                                                                   m_row, end_bit, op);
        else
            k_fold_rows<512, 16><<<grid, 512, sizeof(FoldBlock<512, 16>::Smem), st>>>(ids, field, fstride, fptr, (int)L,
                                                                                     R, m_row, end_bit, op);
        CK(cudaGetLastError());
        out.bound = Q * L;
        out.row_ids = L;
        return out;
    }

    Ids fold(const Ids& in, const uint8_t* field, int64_t fstride, int64_t Q, const uint8_t* const* fptr = nullptr) {
        int64_t N = Q * L, K = in.size() * R;
        const int* idp0 = in.ids.defined() ? in.ids.data_ptr<int>() : nullptr;
        if (N <= FOLD_BLOCK_MAX && o.fold_block) return fold_block(idp0, field, fstride, fptr, N, nullptr, 0, K);
        if (Q > 1 && L <= FOLD_BLOCK_MAX && o.fold_block && (in.row_ids > 0 || !idp0))
            return fold_rows(idp0, field, fstride, fptr, Q, in.row_ids);
        if (K > o.hash_factor * N) {
            int64_t H = 1;
            while (H < 2 * N) H <<= 1;
            Tensor table = torch::empty({H}, u64);
            CK(cudaMemsetAsync(table.data_ptr(), 0xFF, 8 * H, st));
            Tensor slot = torch::empty({N}, i32), flags = torch::empty({H}, i32), sc = torch::empty({H}, i32);
            k_hash_insert<<<grid_for(N), 256, 0, st>>>(idp0, field, fstride, fptr, L, N, R,
                                                       (unsigned long long*)table.data_ptr(), H - 1,
                                                       slot.data_ptr<int>());
            k_hash_flags<<<grid_for(H), 256, 0, st>>>((const unsigned long long*)table.data_ptr(), H,
                                                      flags.data_ptr<int>());
            Ids out;
            out.m_dev = torch::empty({1}, i32);
            exsum(flags.data_ptr<int>(), sc.data_ptr<int>(), H, out.m_dev.data_ptr<int>());
            out.ids = torch::empty({N}, i32);
            k_hash_map<<<grid_for(N), 256, 0, st>>>(slot.data_ptr<int>(), sc.data_ptr<int>(), N,
                                                    out.ids.data_ptr<int>());
            CK(cudaGetLastError());
            out.bound = std::min<int64_t>(K, N);
            return out;
        }
        TORCH_CHECK(K < (1LL << 31), "fold key space exceeds 2^31");
        Tensor present = zeros32(K);
        const int* idp = in.ids.defined() ? in.ids.data_ptr<int>() : nullptr;
        k_mark<<<grid_for(N), 256, 0, st>>>(idp, field, fstride, fptr, L, N, R, present.data_ptr<int>());
        Tensor scan = torch::empty({K}, i32);
        size_t tmp = 0;
        CK(cub::DeviceScan::InclusiveSum(nullptr, tmp, present.data_ptr<int>(), scan.data_ptr<int>(), (int)K, st));
        Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
        CK(cub::DeviceScan::InclusiveSum(w.data_ptr(), tmp, present.data_ptr<int>(), scan.data_ptr<int>(), (int)K, st));
        Ids out;
        out.ids = torch::empty({N}, i32);
        k_map<<<grid_for(N), 256, 0, st>>>(idp, field, fstride, fptr, L, N, R, scan.data_ptr<int>(),
                                           out.ids.data_ptr<int>());
        out.m_dev = torch::empty({1}, i32);
        k_last<<<1, 1, 0, st>>>(scan.data_ptr<int>(), K, out.m_dev.data_ptr<int>());
        CK(cudaGetLastError());
        out.bound = std::min<int64_t>(K, N);
        return out;
    }

    // dense ids of the pairs of two id vectors of one row (hash relabel)
    Ids pair_ids(const Ids& a, const Ids& b) {
        if (L <= FOLD_BLOCK_MAX && o.fold_block)
            return fold_block(a.ids.data_ptr<int>(), nullptr, 0, nullptr, L, b.ids.data_ptr<int>(), b.size(),
                              a.size() * b.size());
        int64_t N = L, H = 1;
        while (H < 2 * N) H <<= 1;
        Tensor table = torch::empty({H}, u64);
        CK(cudaMemsetAsync(table.data_ptr(), 0xFF, 8 * H, st));
        Tensor slot = torch::empty({N}, i32), flags = torch::empty({H}, i32), sc = torch::empty({H}, i32);
        k_hash_pairs<<<grid_for(N), 256, 0, st>>>(a.ids.data_ptr<int>(), b.ids.data_ptr<int>(), b.size(), N,
                                                  (unsigned long long*)table.data_ptr(), H - 1, slot.data_ptr<int>());
        k_hash_flags<<<grid_for(H), 256, 0, st>>>((const unsigned long long*)table.data_ptr(), H, flags.data_ptr<int>());
        Ids out;
        out.m_dev = torch::empty({1}, i32);
        exsum(flags.data_ptr<int>(), sc.data_ptr<int>(), H, out.m_dev.data_ptr<int>());
        out.ids = torch::empty({N}, i32);
        k_hash_map<<<grid_for(N), 256, 0, st>>>(slot.data_ptr<int>(), sc.data_ptr<int>(), N, out.ids.data_ptr<int>());
        CK(cudaGetLastError());
        out.bound = N;
        return out;
    }

    Ids dense_ids(const std::vector<const uint8_t*>& fields) {
        Ids cur;
        cur.m = 1;
        for (auto f : fields) cur = fold(cur, f, 0, 1);
        if (!cur.ids.defined()) cur.ids = zeros32(L);
        return cur;
    }

    // ids of the base fields of the current target (yf, yp, conditions) and (yp, conditions), made once per target,
    // and the ids of the forward selection after its last fold (the final test of an unchanged selection)
    int64_t base_y = -1;
    Ids base_a, base_b, fwd_a, fwd_b;
    std::vector<int64_t> fwd_sel;
    const Ids& base_ids(int64_t y, bool with_future) {
        if (base_y != y) {
            base_a = dense_ids(base_fields(y, true));
            base_b = dense_ids(base_fields(y, false));
            base_y = y;
        }
        return with_future ? base_a : base_b;
    }
    // ids of the base fields and the rows S (folded in this order onto the base ids)
    Ids ids_with(int64_t y, bool with_future, const std::vector<int64_t>& S) {
        Ids cur = base_ids(y, with_future);
        for (auto s : S) cur = fold(cur, prow(s), 0, 1);
        return cur;
    }

    std::vector<const uint8_t*> base_fields(int64_t y, bool with_future) {
        std::vector<const uint8_t*> f;
        if (with_future) f.push_back(frow(y));
        f.push_back(prow(y));
        for (auto& c : E->cond) f.push_back(c.data_ptr<uint8_t>());
        return f;
    }

    // prefix tables on the device; info (4 int64 on the device): S1, S2, ma, mb, read by finish()
    Prefix prefix_launch(const Ids& a, const Ids& b, int64_t y, long long* info) {
        Prefix p;
        p.yf = frow(y);
        p.ida = a.ids;
        p.idb = b.ids;
        int64_t ma = a.size(), mb = b.size();
        p.ma = ma;
        p.mb = mb;
        p.amap = torch::empty({ma}, i32);
        const bool groups = tile_ok() && o.path != 1 && o.path != 2 && o.path != 3;
        const bool one = o.fold_block && L <= FOLD_BLOCK_MAX && ma + mb <= 12000;
        const bool one_groups = one && groups && ma + mb + mb * R <= 12000;
        if (one) {
            // few samples: the tables in one launch (dynamic shared memory within 48 KiB with the static part), with
            // the mixed groups when they fit as well
            p.pca = torch::empty({std::max<int64_t>(ma, 1)}, i32);
            p.pcb = torch::empty({std::max<int64_t>(mb, 1)}, i32);
            if (one_groups) p.mixed = torch::empty({std::max<int64_t>(mb, 1)}, i32);
            k_prefix_block<<<1, 1024, (size_t)(4 * (ma + mb + (one_groups ? mb * R : 0))), st>>>(
                a.ids.data_ptr<int>(), b.ids.data_ptr<int>(), (int)L, (int)ma, (int)mb, tabp(), p.amap.data_ptr<int>(),
                p.pca.data_ptr<int>(), p.pcb.data_ptr<int>(), info, p.yf, R,
                one_groups ? p.mixed.data_ptr<int>() : nullptr, o.mixed ? 1 : 0);
        } else {
            k_amap<<<grid_for(L), 256, 0, st>>>(a.ids.data_ptr<int>(), b.ids.data_ptr<int>(), L,
                                                p.amap.data_ptr<int>());
            p.pca = zeros32(ma);
            p.pcb = zeros32(mb);
            hist(a.ids.data_ptr<int>(), L, ma, p.pca.data_ptr<int>());
            hist(b.ids.data_ptr<int>(), L, mb, p.pcb.data_ptr<int>());
            CK(cudaMemsetAsync(info, 0, 16, st));
            k_sumtab<<<grid_for(ma, 256, 256), 256, 0, st>>>(p.pca.data_ptr<int>(), ma, tabp(), (ull*)info);
            k_sumtab<<<grid_for(mb, 256, 256), 256, 0, st>>>(p.pcb.data_ptr<int>(), mb, tabp(), (ull*)info + 1);
            k_put_m<<<1, 1, 0, st>>>(a.m < 0 ? a.m_dev.data_ptr<int>() : nullptr,
                                     b.m < 0 ? b.m_dev.data_ptr<int>() : nullptr, info + 2);
        }
        if (one_groups) {
            CK(cudaMemsetAsync(info + 4, 0xFF, 24, st));
            p.groups = true;
        } else {
            CK(cudaMemsetAsync(info + 4, 0xFF, 32, st));
        }
        if (groups && !one_groups) {
            // the mixed idb groups and their samples (the path choice and the sparse filter); the tiles themselves
            // are built when a launch takes the tile path
            const int64_t K2 = mb * R;
            TORCH_CHECK(K2 < (1LL << 31));
            Tensor cnt2 = zeros32(K2);
            k_key2_hist<<<grid_for(L), 256, 0, st>>>(p.idb.data_ptr<int>(), p.yf, L, R, cnt2.data_ptr<int>());
            p.mixed = torch::empty({std::max<int64_t>(mb, 1)}, i32);
            k_group_mixed<<<grid_for(mb), 256, 0, st>>>(cnt2.data_ptr<int>(), mb, R, o.mixed ? 1 : 0,
                                                        p.mixed.data_ptr<int>());
            CK(cudaMemsetAsync(info + 7, 0, 8, st));
            k_mixed_samples<<<grid_for(K2, 256, 256), 256, 0, st>>>(cnt2.data_ptr<int>(), p.mixed.data_ptr<int>(), K2,
                                                                   R, info + 7);
            p.groups = true;
        }
        CK(cudaGetLastError());
        return p;
    }

    void prefix_finish(Prefix& p, const long long* h) {
        p.S1 = h[0];
        p.S2 = h[1];
        if (h[2] >= 0) p.ma = h[2];
        if (h[3] >= 0) p.mb = h[3];
        if (p.groups) p.Le = h[7];
    }

    Prefix prefix(const Ids& a, const Ids& b, int64_t y) {
        Tensor info = torch::empty({8}, i64);
        Prefix p = prefix_launch(a, b, y, (long long*)info.data_ptr<int64_t>());
        auto h = to_host<long long>(info, 8);
        prefix_finish(p, h.data());
        return p;
    }

    Prefix prefix_of(int64_t y, const std::vector<int64_t>& S) {
        return prefix(ids_with(y, true, S), ids_with(y, false, S), y);
    }

    // ---- permutations (Q, n) int32 of key (seed, y, stage, step, offset)
    // permutations of rows [r0, r1) of the stream of key (seed, y, stage, step, offset) of Q rows (Q x n keys)
    Tensor perm(int64_t y, int stage, int64_t step, int64_t Q, int64_t offset, int64_t r0 = 0, int64_t r1 = -1) {
        if (r1 < 0) r1 = Q;
        int64_t n = E->o.n_seg, q = r1 - r0;
        if (o.rng == 1) {
            std::vector<int> h(q * n);
            for (int64_t i = 0; i < q; i++) shared->permutation(n, h.data() + i * n);
            return to_dev(h, i32);
        }
        if (o.rng == 2) {
            // rows offset + r0 .. offset + r1 of the stream (seed, y, stage, step): independent of the chunking
            BijDom d = bij_dom(n, o.bij_rounds, o.bij_fy_max);
            Tensor outp = torch::empty({std::max<int64_t>(q * n, 1)}, i32);
            launch_bij(bij_key(y, stage, step), offset + r0, q, d, nullptr, nullptr, n, outp.data_ptr<int>(), st);
            stats[7] += q * n;
            return outp;
        }
        uint64_t seed = key_seed({o.seed, (uint64_t)y, (uint64_t)stage, (uint64_t)step, (uint64_t)offset});
        int64_t N = Q * n;
        stats[7] += q * n;
        if (o.perm_kernel == 2) {
            // fused per-row argsort with 16-bit bucket counts (2^14 buckets)
            int bbits = 5;
            while ((1LL << (bbits + 1)) * 4 <= n && bbits < 14) bbits++;
            Tensor skey = torch::empty({q * n}, u64), sidx = torch::empty({q * n}, i32), outp = torch::empty({q * n}, i32);
            uint64_t S = 256ULL * (uint64_t)E->key_grid(N);
            k_perm_rows16<<<(int)q, 1024, (size_t)(2 << bbits), st>>>(seed, n, r0, S, bbits, (uint64_t*)skey.data_ptr(),
                                                                       sidx.data_ptr<int>(), outp.data_ptr<int>());
            CK(cudaGetLastError());
            return outp;
        }
        if (o.perm_kernel == 1) {
            // fused per-row argsort (keys recomputed, buckets in shared memory)
            int bbits = 4;
            while ((1LL << (bbits + 1)) * 8 <= n && bbits < 12) bbits++;
            Tensor skey = torch::empty({q * n}, u64), sidx = torch::empty({q * n}, i32), outp = torch::empty({q * n}, i32);
            uint64_t S = 256ULL * (uint64_t)E->key_grid(N);
            k_perm_rows<<<(int)q, 1024, (size_t)(4 << bbits), st>>>(seed, n, r0, S, bbits, (uint64_t*)skey.data_ptr(),
                                                                     sidx.data_ptr<int>(), outp.data_ptr<int>());
            CK(cudaGetLastError());
            return outp;
        }
        Tensor keys = torch::empty({q * n}, u64);
        if (r0 == 0 && r1 == Q)
            k_torch_randint62<<<E->key_grid(N), 256, 0, st>>>(seed, N, (uint64_t*)keys.data_ptr());
        else
            k_torch_randint62_range<<<E->key_grid(N), 256, 0, st>>>(seed, r0 * n, r1 * n, (uint64_t*)keys.data_ptr());
        CK(cudaGetLastError());
        return argsort_rows(keys, q, n);
    }

    // gather indices g[q, k] = perm[q, order[k]] of the tile path for rows [r0, r1) of the stream (mixed samples
    // only; sample surrogates, device stream, fused kernel)
    bool needed_ok(const Prefix& pre) const {
        return o.needed_perm && (o.rng == 2 || (o.rng == 0 && o.perm_kernel == 1)) && E->o.seg_len == 1 && pre.tiles &&
               pre.Le >= 0;
    }
    uint64_t bij_key(int64_t y, int stage, int64_t step) const {
        return seedseq_u64({o.seed, (uint64_t)y, (uint64_t)stage, (uint64_t)step, 0, 0x626A}, 1)[0];
    }
    Tensor perm_needed(int64_t y, int stage, int64_t step, int64_t Q, int64_t offset, int64_t r0, int64_t r1,
                       const Prefix& pre) {
        int64_t n = L, q = r1 - r0;
        if (o.rng == 2) {
            BijDom d = bij_dom(n, o.bij_rounds, o.bij_fy_max);
            Tensor g = torch::empty({std::max<int64_t>(q * pre.Le, 1)}, i32);
            launch_bij(bij_key(y, stage, step), offset + r0, q, d, pre.order.data_ptr<int>(),
                       pre.t_n.data_ptr<int>() + 3, pre.Le, g.data_ptr<int>(), st);
            stats[7] += d.fy ? q * n : q * pre.Le;
            return g;
        }
        uint64_t seed = key_seed({o.seed, (uint64_t)y, (uint64_t)stage, (uint64_t)step, (uint64_t)offset});
        int bbits = 4;
        while ((1LL << (bbits + 1)) * 8 <= n && bbits < 12) bbits++;
        Tensor skey = torch::empty({q * n}, u64), sidx = torch::empty({q * n}, i32);
        Tensor g = torch::empty({std::max<int64_t>(q * pre.Le, 1)}, i32);
        uint64_t S = 256ULL * (uint64_t)E->key_grid(Q * n);
        k_perm_rows_needed<<<(int)q, 1024, (size_t)(4 << bbits), st>>>(
            seed, n, r0, S, bbits, pre.cum.data_ptr<int>(), pre.posk.data_ptr<int>(), pre.t_n.data_ptr<int>() + 3,
            (uint64_t*)skey.data_ptr(), sidx.data_ptr<int>(), g.data_ptr<int>());
        CK(cudaGetLastError());
        stats[7] += q * n;
        return g;
    }

    // surrogate rows per chunk so that the permutation work memory stays below perm_bytes after `held` bytes of the
    // numerators of the chunk
    int64_t surr_rows_per_chunk(int n, int64_t held = 0) const {
        int64_t per = (int64_t)E->o.n_seg * (o.rng == 2 ? 4 : (o.perm_kernel == 1 ? 16 : 32)) + L * 8;  // sort slots (and keys, buckets) or the permutation, ids
        return std::max<int64_t>(1, std::min<int64_t>(n, (perm_bytes() - held) / std::max<int64_t>(per, 1)));
    }

    Tensor argsort_rows(const Tensor& keys, int64_t Q, int64_t n) {
        int bbits = 1;
        while ((1LL << (bbits + 1)) <= n && bbits < 24) bbits++;
        int64_t NB = Q << bbits, N = Q * n;
        TORCH_CHECK(NB < (1LL << 31) && N < (1LL << 31));
        Tensor cnt = zeros32(NB), fill = zeros32(NB), start = torch::empty({NB}, i32);
        k_bucket_count<<<grid_for(N), 256, 0, st>>>((const uint64_t*)keys.data_ptr(), n, N, bbits, cnt.data_ptr<int>());
        size_t tmp = 0;
        CK(cub::DeviceScan::ExclusiveSum(nullptr, tmp, cnt.data_ptr<int>(), start.data_ptr<int>(), (int)NB, st));
        Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
        CK(cub::DeviceScan::ExclusiveSum(w.data_ptr(), tmp, cnt.data_ptr<int>(), start.data_ptr<int>(), (int)NB, st));
        Tensor skey = torch::empty({N}, u64), sidx = torch::empty({N}, i32);
        k_bucket_scatter<<<grid_for(N), 256, 0, st>>>((const uint64_t*)keys.data_ptr(), n, N, bbits,
                                                      start.data_ptr<int>(), fill.data_ptr<int>(),
                                                      (uint64_t*)skey.data_ptr(), sidx.data_ptr<int>());
        k_bucket_sort<<<grid_for(NB), 256, 0, st>>>(NB, start.data_ptr<int>(), cnt.data_ptr<int>(),
                                                    (uint64_t*)skey.data_ptr(), sidx.data_ptr<int>());
        CK(cudaGetLastError());
        return sidx;
    }

    Tensor permuted_ids(const Tensor& ida, const Tensor& pm, int64_t Q) {
        Tensor out = torch::empty({Q * L}, i32);
        k_scatter_ids<<<grid_for(Q * L), 256, 0, st>>>(pm.data_ptr<int>(), E->o.n_seg, Q, E->o.seg_len,
                                                       ida.data_ptr<int>(), out.data_ptr<int>());
        return out;
    }

    // ---- CMI numerators of rows (host list) against a prefix; idsets (Q, L) optional with set_of per row
    // mean visited samples of the rows, or -1 when a row has no sparse index
    double mean_visited(const std::vector<int>& rows_h) {
        if (!E->csr) return -1;
        double tot = 0;
        for (int r : rows_h) {
            int lc = E->sp_loc_h[r];
            if (lc < 0) return -1;
            tot += E->sp_nnz_h[lc];
        }
        return rows_h.empty() ? 0 : tot / rows_h.size();
    }

    bool tile_ok() const { return (int64_t)(2 * (R + 1)) * R <= o.tile_bins && R <= 255; }

    // path: 1 smem, 2 global, 3 sparse, 4 tile
    int choose_path(const Prefix& pre, const std::vector<int>& rows_h) {
        int64_t Ka = pre.ma * R, Kb = pre.mb * R, K = Ka + Kb;
        bool smem_fits = K * 4 <= E->smem_limit;
        bool sp_able = o.sparse && Ka < (int64_t)EMPTY_KEY && Kb < (int64_t)EMPTY_KEY;
        double mv = sp_able ? mean_visited(rows_h) : -1;
        if (o.path == 1) return smem_fits ? 1 : 2;
        if (o.path == 2) return 2;
        if (o.path == 3) return mv >= 0 ? 3 : (smem_fits ? 1 : 2);
        if (o.path == 4) return tile_ok() ? 4 : 2;
        bool tiles = pre.groups && pre.Le >= 0;
        if (smem_fits && !(tiles && (double)pre.Le <= o.tile_frac * (double)L)) return 1;
        if (tiles) return (mv >= 0 && o.tile_sparse * mv < (double)L) ? 3 : 4;
        if (tile_ok()) return (mv >= 0 && o.tile_sparse * mv < (double)L) ? 3 : 4;
        return (mv >= 0 && o.sparse_factor * mv < (double)(L + K)) ? 3 : 2;
    }

    void build_tiles(Prefix& pre) {
        if (pre.tiles) return;
        int64_t mb = pre.mb, K2 = mb * R;
        TORCH_CHECK(K2 < (1LL << 31));
        Tensor cnt2 = zeros32(K2);
        k_key2_hist<<<grid_for(L), 256, 0, st>>>(pre.idb.data_ptr<int>(), pre.yf, L, R, cnt2.data_ptr<int>());
        Tensor mixed = torch::empty({mb}, i32), cpos = torch::empty({mb}, i32);
        k_group_mixed<<<grid_for(mb), 256, 0, st>>>(cnt2.data_ptr<int>(), mb, R, o.mixed ? 1 : 0, mixed.data_ptr<int>());
        Tensor cntm = torch::empty({K2}, i32), pres = torch::empty({K2}, i32), start2 = torch::empty({K2}, i32),
               aidx = torch::empty({K2}, i32);
        k_mask_counts<<<grid_for(K2), 256, 0, st>>>(cnt2.data_ptr<int>(), mixed.data_ptr<int>(), K2, R,
                                                    cntm.data_ptr<int>(), pres.data_ptr<int>());
        // info: tiles, mixed groups, mixed a groups, mixed samples
        pre.t_n = torch::empty({4}, i32);
        int* info = pre.t_n.data_ptr<int>();
        exsum(cntm.data_ptr<int>(), start2.data_ptr<int>(), K2, info + 3);
        exsum(pres.data_ptr<int>(), aidx.data_ptr<int>(), K2, info + 2);
        exsum(mixed.data_ptr<int>(), cpos.data_ptr<int>(), mb, info + 1);
        Tensor gl = torch::empty({mb}, i32);
        k_compact_groups<<<grid_for(mb), 256, 0, st>>>(mixed.data_ptr<int>(), cpos.data_ptr<int>(), mb, gl.data_ptr<int>());
        Tensor cost = torch::empty({mb}, i64), samp = torch::empty({mb}, i64), pcost = torch::empty({mb}, i64),
               psamp = torch::empty({mb}, i64);
        k_cgroup_cost<<<grid_for(mb), 256, 0, st>>>(gl.data_ptr<int>(), info + 1, mb, cnt2.data_ptr<int>(), R,
                                                    (long long*)cost.data_ptr<int64_t>(),
                                                    (long long*)samp.data_ptr<int64_t>());
        exsum64((long long*)cost.data_ptr<int64_t>(), (long long*)pcost.data_ptr<int64_t>(), mb);
        exsum64((long long*)samp.data_ptr<int64_t>(), (long long*)psamp.data_ptr<int64_t>(), mb);
        long long Bc = std::max<long long>(1, o.tile_bins / R - (R + 1));
        Tensor brk = torch::empty({mb}, i32), tinc = torch::empty({mb}, i32);
        k_tile_brk<<<grid_for(mb), 256, 0, st>>>((const long long*)pcost.data_ptr<int64_t>(),
                                                 (const long long*)psamp.data_ptr<int64_t>(), info + 1, mb, Bc,
                                                 (long long)o.tile_samples, brk.data_ptr<int>());
        insum(brk.data_ptr<int>(), tinc.data_ptr<int>(), mb, info + 0);
        int64_t nt = mb;  // bound; the count is on the device
        Tensor t_fb = torch::empty({nt}, i32), t_fa = torch::empty({nt}, i32);
        pre.t_ps = torch::empty({nt}, i32);
        pre.t_pe = torch::empty({nt}, i32);
        pre.t_cost = torch::empty({nt}, i32);
        k_tile_info<<<grid_for(mb), 256, 0, st>>>(brk.data_ptr<int>(), tinc.data_ptr<int>(), gl.data_ptr<int>(), mb, R,
                                                  start2.data_ptr<int>(), aidx.data_ptr<int>(), t_fb.data_ptr<int>(),
                                                  t_fa.data_ptr<int>(), pre.t_ps.data_ptr<int>());
        k_tile_ends<<<grid_for(nt), 256, 0, st>>>(info, t_fb.data_ptr<int>(), t_fa.data_ptr<int>(),
                                                  pre.t_ps.data_ptr<int>(), nt, pre.t_pe.data_ptr<int>(),
                                                  pre.t_cost.data_ptr<int>());
        Tensor fill2 = zeros32(K2);
        pre.order = torch::empty({L}, i32);
        pre.loc = torch::empty({L}, i32);
        pre.posk = torch::empty({L}, i32);
        Tensor mark = torch::empty({L}, i32);
        pre.cum = torch::empty({L + 1}, i32);
        pre.mixed = mixed;
        k_tile_scatter<<<grid_for(L), 256, 0, st>>>(pre.idb.data_ptr<int>(), pre.yf, L, R, mixed.data_ptr<int>(),
                                                    cpos.data_ptr<int>(), start2.data_ptr<int>(), fill2.data_ptr<int>(),
                                                    aidx.data_ptr<int>(), tinc.data_ptr<int>(), t_fb.data_ptr<int>(),
                                                    t_fa.data_ptr<int>(), pre.order.data_ptr<int>(),
                                                    (unsigned*)pre.loc.data_ptr<int>(), pre.posk.data_ptr<int>(),
                                                    mark.data_ptr<int>());
        exsum(mark.data_ptr<int>(), pre.cum.data_ptr<int>(), L, pre.cum.data_ptr<int>() + L);
        pre.t_s = zeros64(2);
        k_mixed_sums<<<grid_for(std::max(K2, mb), 256, 512), 256, 0, st>>>(
            cntm.data_ptr<int>(), K2, pre.pcb.data_ptr<int>(), mixed.data_ptr<int>(), mb, tabp(),
            (ull*)pre.t_s.data_ptr<int64_t>());
        CK(cudaGetLastError());
        pre.tiles = true;
    }

    // exclusive / inclusive scans (int32 in, int32 out), total written to *total (device) when given
    void exsum(const int* in, int* out, int64_t n, int* total) {
        TORCH_CHECK(n <= INT32_MAX, "POINT: a scan of more than 2^31 - 1 items (int32 item count)");
        size_t tmp = 0;
        CK(cub::DeviceScan::ExclusiveSum(nullptr, tmp, in, out, (int)n, st));
        Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
        CK(cub::DeviceScan::ExclusiveSum(w.data_ptr(), tmp, in, out, (int)n, st));
        if (total) k_total<<<1, 1, 0, st>>>(in, out, n, total);
    }
    void insum(const int* in, int* out, int64_t n, int* total) {
        TORCH_CHECK(n <= INT32_MAX, "POINT: a scan of more than 2^31 - 1 items (int32 item count)");
        size_t tmp = 0;
        CK(cub::DeviceScan::InclusiveSum(nullptr, tmp, in, out, (int)n, st));
        Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
        CK(cub::DeviceScan::InclusiveSum(w.data_ptr(), tmp, in, out, (int)n, st));
        if (total) k_last<<<1, 1, 0, st>>>(out, n, total);
    }
    void exsum64(const long long* in, long long* out, int64_t n) {
        TORCH_CHECK(n <= INT32_MAX, "POINT: a scan of more than 2^31 - 1 items (int32 item count)");
        size_t tmp = 0;
        CK(cub::DeviceScan::ExclusiveSum(nullptr, tmp, in, out, (int)n, st));
        Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
        CK(cub::DeviceScan::ExclusiveSum(w.data_ptr(), tmp, in, out, (int)n, st));
    }

    // numerators of rows against the prefix; sig: optional permutations (Q, n_seg) of the samples, row b against the
    // permutation setq_h[b] (pairs (ida[i], x[pi(i)]))
    Tensor cmi(Prefix& pre, const std::vector<int>& rows_h, const Tensor& sig = Tensor(),
               const std::vector<int>& setq_h = {}, const Tensor& gidx = Tensor(), int force = 0) {
        int64_t B = (int64_t)rows_h.size();
        Tensor out = torch::empty({std::max<int64_t>(B, 1)}, i64);
        if (B == 0) return out;
        stats[0] += B;
        int64_t Ka = pre.ma * R, Kb = pre.mb * R, K = Ka + Kb;
        int path = force ? force : choose_path(pre, rows_h);
        stats[2 + path] += B;
        if (path == 4) {
            build_tiles(pre);
            Tensor rows = to_dev(rows_h, i32);
            Tensor setq;
            if (sig.defined() || gidx.defined()) setq = to_dev(setq_h, i32);
            k_fill_diff<<<(int)((B + 255) / 256), 256, 0, st>>>((long long*)out.data_ptr<int64_t>(), B,
                                                                (const long long*)pre.t_s.data_ptr<int64_t>());
            int blocks_sm = std::max(1, std::min(E->max_threads_sm / o.tile_threads,
                                                 (E->smem_per_sm - 1024) / (o.tile_bins * 4 + 1024)));
            int64_t grid = (int64_t)E->sm_count * blocks_sm;
            k_cmi_tile<<<(int)grid, o.tile_threads, (size_t)o.tile_bins * 4, st>>>(
                pre.order.data_ptr<int>(), (const unsigned*)pre.loc.data_ptr<int>(), pre.t_ps.data_ptr<int>(),
                pre.t_pe.data_ptr<int>(), pre.t_cost.data_ptr<int>(), pre.t_n.data_ptr<int>(), B, E->P, E->ldP,
                rows.data_ptr<int>(), (sig.defined() || gidx.defined()) ? setq.data_ptr<int>() : nullptr,
                sig.defined() ? sig.data_ptr<int>() : nullptr, E->o.n_seg, E->o.seg_len, R, o.tile_bins, tabp(),
                (ull*)out.data_ptr<int64_t>(), gidx.defined() ? gidx.data_ptr<int>() : nullptr,
                gidx.defined() ? pre.t_n.data_ptr<int>() + 3 : nullptr);
            CK(cudaGetLastError());
            return out;
        }
        Tensor idsets;
        if (sig.defined()) {
            int64_t Q = sig.numel() / E->o.n_seg;
            idsets = permuted_ids(pre.ida, sig, Q);
        }
        const int* ids = idsets.defined() ? idsets.data_ptr<int>() : pre.ida.data_ptr<int>();
        if (path == 3) {
            cmi_sparse(pre, rows_h, ids, setq_h, out);
            return out;
        }
        if (path == 1 && o.path == 0 && o.sparse && o.sparse_rows > 0 && E->csr && Ka < (int64_t)EMPTY_KEY &&
            Kb < (int64_t)EMPTY_KEY) {
            // rows with few visited samples go to the sparse path, the others stay in the dense launch
            std::vector<int> sb, db;
            for (int64_t b = 0; b < B; b++) {
                const int lc = E->sp_loc_h[rows_h[b]];
                if (lc >= 0 && o.sparse_rows * (double)E->sp_nnz_h[lc] < (double)L) sb.push_back((int)b);
                else db.push_back((int)b);
            }
            if (!sb.empty()) {
                std::vector<int> rs(sb.size()), qs;
                for (size_t i = 0; i < sb.size(); i++) rs[i] = rows_h[sb[i]];
                if (!setq_h.empty()) {
                    qs.resize(sb.size());
                    for (size_t i = 0; i < sb.size(); i++) qs[i] = setq_h[sb[i]];
                }
                cmi_sparse(pre, rs, ids, qs, out, nullptr, 0, &sb);
                stats[3] -= (long long)sb.size();
                stats[5] += (long long)sb.size();
                if (db.empty()) return out;
                std::vector<int> rd(db.size()), qd;
                for (size_t i = 0; i < db.size(); i++) rd[i] = rows_h[db[i]];
                if (!setq_h.empty()) {
                    qd.resize(db.size());
                    for (size_t i = 0; i < db.size(); i++) qd[i] = setq_h[db[i]];
                }
                cmi_smem(pre, rd, qd, ids, out, &db);
                return out;
            }
        }
        if (path == 1) {
            cmi_smem(pre, rows_h, setq_h, ids, out, nullptr);
            return out;
        }
        Tensor rows = to_dev(rows_h, i32);
        Tensor setq;
        if (!setq_h.empty()) setq = to_dev(setq_h, i32);
        const int* sq = setq_h.empty() ? nullptr : setq.data_ptr<int>();
        int64_t step = std::min<int64_t>(65535, std::max<int64_t>(1, global_elems() / K));
        for (int64_t r0 = 0; r0 < B; r0 += step) {
            int64_t b = std::min(step, B - r0);
            Tensor ha = zeros32(b * Ka), hb = zeros32(b * Kb), A = zeros64(b), Bs = zeros64(b);
            int gx = (int)std::min<int64_t>((L + 255) / 256, 64);
            k_hist_a<<<dim3(gx, (unsigned)b), 256, 0, st>>>(ids, sq ? sq + r0 : nullptr, L, E->P, E->ldP,
                                                            rows.data_ptr<int>() + r0, R, Ka, ha.data_ptr<int>());
            int ga = (int)std::min<int64_t>((Ka + 255) / 256, 128);
            k_reduce_a<<<dim3(ga, (unsigned)b), 256, 0, st>>>(ha.data_ptr<int>(), pre.amap.data_ptr<int>(), R, Ka, Kb,
                                                              tabp(), hb.data_ptr<int>(), (ull*)A.data_ptr<int64_t>());
            int gb = (int)std::min<int64_t>((Kb + 255) / 256, 128);
            k_sumtab_rows<<<dim3(gb, (unsigned)b), 256, 0, st>>>(hb.data_ptr<int>(), Kb, tabp(),
                                                                 (ull*)Bs.data_ptr<int64_t>());
            k_combine<<<(int)((b + 255) / 256), 256, 0, st>>>((const long long*)A.data_ptr<int64_t>(),
                                                              (const long long*)Bs.data_ptr<int64_t>(), (int)b,
                                                              pre.S1, pre.S2,
                                                              (long long*)out.data_ptr<int64_t>() + r0);
            CK(cudaGetLastError());
        }
        return out;
    }

    // dense shared-memory numerators of rows (output positions outidx[b] when given)
    void cmi_smem(const Prefix& pre, const std::vector<int>& rows_h, const std::vector<int>& setq_h, const int* ids,
                  Tensor& out, const std::vector<int>* outidx) {
        const int64_t B = (int64_t)rows_h.size();
        const int64_t Ka = pre.ma * R, Kb = pre.mb * R;
        std::vector<int> pack(rows_h);
        if (!setq_h.empty()) pack.insert(pack.end(), setq_h.begin(), setq_h.end());
        if (outidx) pack.insert(pack.end(), outidx->begin(), outidx->end());
        Tensor pd = to_dev(pack, i32);
        const int* rows = pd.data_ptr<int>();
        const int* sq = setq_h.empty() ? nullptr : rows + B;
        const int* bidx = outidx ? rows + B + (setq_h.empty() ? 0 : B) : nullptr;
        int copies = 1;
        if (o.smem_copies > 1 && Ka > 0)
            copies = (int)std::max<int64_t>(1, std::min<int64_t>(o.smem_copies, (o.smem_copy_bytes / 4 - Kb) / Ka));
        int64_t bytes = ((int64_t)copies * Ka + Kb) * 4;
        k_cmi_smem<<<(int)B, 512, (size_t)bytes, st>>>(ids, sq, L, E->P, E->ldP, rows, pre.amap.data_ptr<int>(), R,
                                                      (int)Ka, (int)Kb, tabp(), pre.S1, pre.S2,
                                                      (long long*)out.data_ptr<int64_t>(), copies, o.smem_unroll, bidx);
        CK(cudaGetLastError());
    }

    void cmi_sparse(const Prefix& pre, const std::vector<int>& rows_h, const int* ids, const std::vector<int>& setq_h,
                    Tensor& out, const int* gid = nullptr, int64_t gstride = 0,
                    const std::vector<int>* outidx = nullptr) {
        if (o.sparse_count == 1 && cmi_sorted(pre, rows_h, ids, setq_h, out, gid, gstride, outidx)) return;
        int64_t B = (int64_t)rows_h.size();
        int smem_H = 1;
        while (32LL * (smem_H * 2) <= E->smem_limit) smem_H *= 2;
        // classes by table size: logH = ceil(log2(2 * nnz)), at least 5
        std::vector<std::vector<int>> cls(32);
        for (int64_t b = 0; b < B; b++) {
            int nz = E->sp_nnz_h[E->sp_loc_h[rows_h[b]]];
            int lg = 5;
            while ((1LL << lg) < 2LL * nz) lg++;
            cls[lg].push_back((int)b);
        }
        int smem_lg = 0;
        while ((1 << (smem_lg + 1)) <= smem_H) smem_lg++;
        // all rows that fit shared memory go in one launch with the largest needed table
        std::vector<int> small;
        int small_lg = 5;
        for (int lg = 5; lg <= smem_lg; lg++)
            if (!cls[lg].empty()) {
                small.insert(small.end(), cls[lg].begin(), cls[lg].end());
                small_lg = lg;
            }
        auto launch = [&](const std::vector<int>& bs, int lg, bool sm) {
            int64_t n = (int64_t)bs.size();
            std::vector<int> loc(n), sq(n);
            for (int64_t i = 0; i < n; i++) {
                loc[i] = E->sp_loc_h[rows_h[bs[i]]];
                sq[i] = setq_h.empty() ? 0 : setq_h[bs[i]];
            }
            std::vector<int> bo(bs);
            if (outidx)
                for (auto& v : bo) v = (*outidx)[v];
            Tensor locd = to_dev(loc, i32), bd = to_dev(bo, i32), sqd = to_dev(sq, i32);
            int64_t H = 1LL << lg;
            if (sm) {
                k_cmi_sparse<true><<<(int)n, 256, (size_t)(32 * H), st>>>(
                    ids, sqd.data_ptr<int>(), L, locd.data_ptr<int>(), bd.data_ptr<int>(),
                    (const long long*)E->sp_rowptr.data_ptr<int64_t>(), E->sp_pos.data_ptr<int>(),
                    E->sp_val.data_ptr<uint8_t>(), pre.amap.data_ptr<int>(), pre.pca.data_ptr<int>(),
                    pre.pcb.data_ptr<int>(), R, lg, tabp(), nullptr, nullptr, (long long*)out.data_ptr<int64_t>(),
                    pre.groups ? pre.mixed.data_ptr<int>() : nullptr, gid, gstride);
            } else {
                int64_t per = 4 * H;
                int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(n, (global_elems() / 2) / per));
                Tensor gk = torch::empty({chunk * per}, i32), gc = torch::empty({chunk * per}, i32);
                for (int64_t c0 = 0; c0 < n; c0 += chunk) {
                    int64_t m = std::min(chunk, n - c0);
                    k_cmi_sparse<false><<<(int)m, 256, 0, st>>>(
                        ids, sqd.data_ptr<int>() + c0, L, locd.data_ptr<int>() + c0, bd.data_ptr<int>() + c0,
                        (const long long*)E->sp_rowptr.data_ptr<int64_t>(), E->sp_pos.data_ptr<int>(),
                        E->sp_val.data_ptr<uint8_t>(), pre.amap.data_ptr<int>(), pre.pca.data_ptr<int>(),
                        pre.pcb.data_ptr<int>(), R, lg, tabp(), (unsigned*)gk.data_ptr<int>(), gc.data_ptr<int>(),
                        (long long*)out.data_ptr<int64_t>(), pre.groups ? pre.mixed.data_ptr<int>() : nullptr, gid,
                        gstride);
                }
            }
            CK(cudaGetLastError());
        };
        if (!small.empty()) launch(small, small_lg, true);
        for (int lg = smem_lg + 1; lg < 32; lg++)
            if (!cls[lg].empty()) launch(cls[lg], lg, false);
    }

    // rows of a chunk sorted together: keys (row << bits) | key, one device radix sort per side, run sums per row
    template <typename KT>
    void sorted_rows(const SortArgs& ag, const long long* koff, int64_t m, int64_t N, int64_t mx, int sbits, Tensor& k1,
                     Tensor& k2, Tensor& acc) {
        KT* p1 = (KT*)k1.data_ptr();
        KT* p2 = (KT*)k2.data_ptr();
        const int gx = (int)std::max<int64_t>(1, std::min<int64_t>((mx + 255) / 256, 64));
        k_sort_gather<KT><<<dim3(gx, (unsigned)m), 256, 0, st>>>(ag, koff, p1);
        CK(cudaGetLastError());
        constexpr int CH = 16;
        for (int side = 0; side < 2; side++) {
            cub::DoubleBuffer<KT> db(p1, p2);
            const int eb = (side ? ag.bits_b : ag.bits_a) + sbits;
            size_t tmp = 0;
            CK(cub::DeviceRadixSort::SortKeys(nullptr, tmp, db, (int)N, 0, eb, st));
            Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
            CK(cub::DeviceRadixSort::SortKeys(w.data_ptr(), tmp, db, (int)N, 0, eb, st));
            KT* cur = db.Current();
            KT* alt = db.Alternate();
            const int64_t th = (N + CH - 1) / CH;
            k_sort_runs<KT, CH><<<(int)((th + 255) / 256), 256, 0, st>>>(ag, koff, (int)m, cur, N, alt, side,
                                                                         (ull*)acc.data_ptr<int64_t>());
            CK(cudaGetLastError());
            p1 = alt;
            p2 = cur;
        }
    }

    // sparse numerators by sorting the keys of each row: rows by their visited samples into the shared-memory classes
    // (one launch per class that has rows), rows above the largest class sorted as segments in global memory. False
    // when the keys do not fit 32 bits (the caller then counts with the hash tables).
    bool cmi_sorted(const Prefix& pre, const std::vector<int>& rows_h, const int* ids, const std::vector<int>& setq_h,
                    Tensor& out, const int* gid, int64_t gstride, const std::vector<int>* outidx) {
        const int64_t B = (int64_t)rows_h.size();
        if (B == 0) return true;
        auto bitlen = [](uint64_t v) { int b = 0; while (v) { b++; v >>= 1; } return b; };
        const int vbits = bitlen((uint64_t)(R - 1));
        const uint64_t ka_end = (uint64_t)std::max<int64_t>(pre.ma, 1) << vbits;
        const uint64_t kb_end = (uint64_t)std::max<int64_t>(pre.mb, 1) << vbits;
        if (ka_end >= 0xFFFFFFFFULL || kb_end >= 0xFFFFFFFFULL || E->scls.empty()) return false;
        SortArgs a;
        a.idsets = ids;
        a.L = L;
        a.rowptr = (const long long*)E->sp_rowptr.data_ptr<int64_t>();
        a.pos = E->sp_pos.data_ptr<int>();
        a.val = E->sp_val.data_ptr<uint8_t>();
        a.amap = pre.amap.data_ptr<int>();
        a.pca = pre.pca.data_ptr<int>();
        a.pcb = pre.pcb.data_ptr<int>();
        a.vbits = vbits;
        a.bits_a = bitlen(ka_end);
        a.bits_b = bitlen(kb_end);
        a.sent_a = a.bits_a >= 32 ? 0xFFFFFFFFu : (1u << a.bits_a) - 1u;
        a.sent_b = a.bits_b >= 32 ? 0xFFFFFFFFu : (1u << a.bits_b) - 1u;
        a.tab = tabp();
        a.out = (long long*)out.data_ptr<int64_t>();
        a.mixed_b = pre.groups ? pre.mixed.data_ptr<int>() : nullptr;
        a.gid = gid;
        a.gstride = gstride;
        const int ncls = (int)E->scls.size();
        // rows of each class (class ncls: global segments), in row order
        std::vector<std::vector<int>> cls(ncls + 1);
        for (int64_t b = 0; b < B; b++) {
            const int nz = E->sp_nnz_h[E->sp_loc_h[rows_h[b]]];
            int c = 0;
            while (c < ncls && E->scls[c].cap < nz) c++;
            if (nz > o.sort_smem_cap) c = ncls;
            cls[c].push_back((int)b);
        }
        // one upload of loc, bidx, setq for all classes
        std::vector<int> loc(B), bid(B), sq(B);
        std::vector<int64_t> start(ncls + 2, 0);
        {
            int64_t i = 0;
            for (int c = 0; c <= ncls; c++) {
                start[c] = i;
                for (int b : cls[c]) {
                    loc[i] = E->sp_loc_h[rows_h[b]];
                    bid[i] = outidx ? (*outidx)[b] : b;
                    sq[i] = setq_h.empty() ? 0 : setq_h[b];
                    i++;
                }
            }
            start[ncls + 1] = i;
        }
        std::vector<int> pack(3 * B);
        std::copy(loc.begin(), loc.end(), pack.begin());
        std::copy(bid.begin(), bid.end(), pack.begin() + B);
        std::copy(sq.begin(), sq.end(), pack.begin() + 2 * B);
        Tensor pd = to_dev(pack, i32);
        const int* locd = pd.data_ptr<int>();
        const int* bidd = locd + B;
        const int* sqd = locd + 2 * B;
        for (int c = 0; c < ncls; c++) {
            const int64_t n = start[c + 1] - start[c];
            if (!n) continue;
            SortArgs ac = a;
            ac.loc = locd + start[c];
            ac.bidx = bidd + start[c];
            ac.setq = sqd + start[c];
            E->scls[c].launch(ac, (int)n, E->scls[c].smem, st);
            CK(cudaGetLastError());
        }
        const int64_t ng = start[ncls + 1] - start[ncls];
        if (ng) {
            // chunks of rows with at most max(global_elems / 4, largest row) keys per buffer
            const int* gl = locd + start[ncls];
            std::vector<int64_t> nzs(ng);
            for (int64_t i = 0; i < ng; i++) nzs[i] = E->sp_nnz_h[loc[start[ncls] + i]];
            // at most 2^31 - 1 keys in one sort (the int32 item count of the radix sort, a bound of correctness)
            int64_t cap = std::min<int64_t>(global_elems() / 4, INT32_MAX);
            for (auto v : nzs) cap = std::max(cap, v);
            std::vector<int64_t> c0s;
            {
                int64_t acc = 0;
                for (int64_t i = 0; i < ng; i++) {
                    if (i == 0 || acc + nzs[i] > cap) {
                        c0s.push_back(i);
                        acc = 0;
                    }
                    acc += nzs[i];
                }
                c0s.push_back(ng);
            }
            int64_t most = 0;
            for (size_t q = 0; q + 1 < c0s.size(); q++) {
                int64_t tot = 0;
                for (int64_t i = c0s[q]; i < c0s[q + 1]; i++) tot += nzs[i];
                most = std::max(most, tot);
            }
            int64_t mrows = 0;
            for (size_t q = 0; q + 1 < c0s.size(); q++) mrows = std::max(mrows, c0s[q + 1] - c0s[q]);
            const int sbits = bitlen((uint64_t)std::max<int64_t>(mrows - 1, 0));
            const bool wide = a.bits_a + sbits > 31 || a.bits_b + sbits > 31;
            const int ks = wide ? 8 : 4;
            Tensor k1 = torch::empty({std::max<int64_t>(most * ks, 1)}, u8), k2 = torch::empty({std::max<int64_t>(most * ks, 1)}, u8);
            for (size_t q = 0; q + 1 < c0s.size(); q++) {
                const int64_t i0 = c0s[q], m = c0s[q + 1] - i0;
                std::vector<long long> off(m + 1, 0);
                int64_t mx = 0;
                for (int64_t i = 0; i < m; i++) {
                    off[i + 1] = off[i] + nzs[i0 + i];
                    mx = std::max(mx, nzs[i0 + i]);
                }
                const int64_t N = off[m];
                Tensor offd = to_dev(off, i64);
                const long long* koff = (const long long*)offd.data_ptr<int64_t>();
                SortArgs ag = a;
                ag.loc = gl + i0;
                ag.bidx = bidd + start[ncls] + i0;
                ag.setq = sqd + start[ncls] + i0;
                Tensor acc = zeros64(2 * m);
                if (wide) sorted_rows<uint64_t>(ag, koff, m, N, mx, sbits, k1, k2, acc);
                else sorted_rows<unsigned>(ag, koff, m, N, mx, sbits, k1, k2, acc);
                k_sort_put<<<(int)((m + 255) / 256), 256, 0, st>>>(ag, (int)m, (const long long*)acc.data_ptr<int64_t>());
                CK(cudaGetLastError());
            }
        }
        return true;
    }

    // ---- permuted non-mode samples (rng 'bijection', network rows)
    bool inverse_ok() const {
        return o.rng == 2 && o.inverse && !bij_dom(E->o.n_seg, o.bij_rounds, o.bij_fy_max).fy;
    }

    // numerators of row x against rows q0 .. q0 + q of the stream (y, stage, step) on the sparse path: the prefix ids
    // of the samples that receive the non-mode values of x (inverse permutation of the visited positions)
    Tensor cmi_inverse(int64_t y, int stage, int64_t step, int64_t q0, int64_t q, Prefix& pre, int x,
                       const std::vector<int>& rows, const std::vector<int>& sq) {
        const int lc = E->sp_loc_h[x];
        const int64_t nnz = E->sp_nnz_h[lc], off = E->sp_rowptr_h[lc];
        BijDom d = bij_dom(E->o.n_seg, o.bij_rounds, o.bij_fy_max);
        Tensor g = torch::empty({std::max<int64_t>(q * nnz, 1)}, i32);
        if (nnz > 0) {
            int bpr = (int)std::max<int64_t>(1, std::min<int64_t>(64, (nnz + 2047) / 2048));
            k_inv_ids<<<(int)std::min<int64_t>(q * bpr, 65535), 256, 0, st>>>(
                bij_key(y, stage, step), q0, q, d, E->o.seg_len, E->sp_pos.data_ptr<int>() + off, nnz,
                pre.ida.data_ptr<int>(), bpr, g.data_ptr<int>());
            CK(cudaGetLastError());
        }
        stats[7] += q * nnz;
        Tensor out = torch::empty({std::max<int64_t>(q, 1)}, i64);
        stats[0] += q;
        stats[5] += q;
        cmi_sparse(pre, rows, nullptr, sq, out, g.data_ptr<int>(), nnz);
        return out;
    }

    // ---- tests
    // the smallest exceedance count e whose p = (e + 1) / (n + 1) is not below alpha, by the comparison of the
    // decision (p < alpha): a test that has reached it cannot become significant
    int stop_count() const {
        const int n = o.n_surr;
        int e = (int)std::ceil(o.alpha * (n + 1) - 1 - 1e-12);
        while ((double)(e + 1) / (double)(n + 1) < o.alpha) e++;
        while (e > 0 && (double)e / (double)(n + 1) >= o.alpha) e--;
        return e;
    }

    // surrogate test of x: rows of the permutation stream in chunks (same stream as one block); with seq_test the
    // chunks stop once the exceedance count decides p < alpha or p >= alpha (same decision, partial p)
    double paper_test(int64_t y, Prefix& pre, int x, long long obs, int stage, int64_t step) {
        int n = o.n_surr;
        int e_stop = stop_count();
        int e = 0;
        int path = choose_path(pre, {x});
        // the numerators of one surrogate row after the permutations of a chunk: the histograms of the global
        // dense path (4 bytes for each joint state) or the keys and counts of the sparse paths (at most 128 bytes
        // for each visited sample of x)
        const int64_t visited = E->csr && E->sp_loc_h[x] >= 0 ? (int64_t)E->sp_nnz_h[E->sp_loc_h[x]] : L;
        const int64_t held = std::max<int64_t>(4 * (pre.ma + pre.mb) * R + 16, 128 * std::max<int64_t>(visited, 32));
        int64_t qc = surr_rows_per_chunk(n, held);
        if (o.seq_test) qc = std::min<int64_t>(qc, std::max(1, o.seq_chunk));
        // the inverse visits only the non-mode samples of x: on the sparse path, and on the other paths when they
        // are few (the numerators are the same integers on every path)
        bool inv = false;
        if (inverse_ok() && o.sparse && E->csr && E->sp_loc_h[x] >= 0 && pre.ma * R < (int64_t)EMPTY_KEY &&
            pre.mb * R < (int64_t)EMPTY_KEY) {
            const double nz = (double)E->sp_nnz_h[E->sp_loc_h[x]];
            inv = path == 3 || o.inverse_factor * nz < (double)L;
        }
        if (path == 4 && !inv) build_tiles(pre);
        const bool nd = path == 4 && !inv && needed_ok(pre);
        for (int64_t q0 = 0; q0 < n; q0 += qc) {
            int64_t q = std::min<int64_t>(qc, n - q0);
            std::vector<int> rows(q, x), sq(q);
            for (int64_t i = 0; i < q; i++) sq[i] = (int)i;
            Tensor sur;
            if (inv) {
                sur = cmi_inverse(y, stage, step, q0, q, pre, x, rows, sq);
            } else if (nd) {
                Tensor g = perm_needed(y, stage, step, n, 0, q0, q0 + q, pre);
                sur = cmi(pre, rows, Tensor(), sq, g, 4);
            } else {
                Tensor pm = perm(y, stage, step, n, 0, q0, q0 + q);
                sur = cmi(pre, rows, pm, sq, Tensor(), path);
            }
            auto h = to_host<long long>(sur, q);
            for (auto v : h) e += (v >= obs);
            stats[8] += q;
            if (o.seq_test && (e >= e_stop || e + (n - (q0 + q)) < e_stop)) break;
        }
        return (double)(e + 1) / (double)(n + 1);
    }

    double maxstat_test(int64_t y, Prefix& pre, std::vector<int> cand, long long obs, int64_t step) {
        int n = o.n_surr;
        int e_stop = stop_count();
        if (o.bound_prune) {
            // the table sums are off by at most half a unit for every prime factor of every count: L log2(L) / 2
            // units for one sum, so a CMI by 2 log2(L) and H(x) by log2(L) / 2 units of L 2^shift
            double ob = (double)obs * E->unit - (1e-9 + 3.0 * E->log2L * std::ldexp(1.0, -E->shift));
            std::vector<int> keep;
            for (int c : cand) {
                double hx = E->log2L - (double)E->sx_h[E->sp_loc_h[c]] * E->unit;
                if (hx >= ob) keep.push_back(c);
            }
            stats[2] += (long long)(cand.size() - keep.size());
            cand.swap(keep);
            if (cand.empty()) return 1.0 / (n + 1);
        }
        int nc = (int)cand.size();
        int chunk = o.surr_chunk > 0 ? o.surr_chunk : std::max(1, std::min(n, (1 << 15) / std::max(nc, 1)));
        int exceed = 0;
        for (int s0 = 0; s0 < n; s0 += chunk) {
            int q = std::min(chunk, n - s0);
            std::vector<int> rows((size_t)q * nc), sq((size_t)q * nc);
            for (int a = 0; a < q; a++)
                for (int c = 0; c < nc; c++) {
                    rows[(size_t)a * nc + c] = cand[c];
                    sq[(size_t)a * nc + c] = a;
                }
            int path = choose_path(pre, rows);
            Tensor sur;
            if (path == 4) build_tiles(pre);
            if (path == 4 && needed_ok(pre)) {
                Tensor g = perm_needed(y, 1, step, q, s0, 0, q, pre);
                sur = cmi(pre, rows, Tensor(), sq, g, 4);
            } else {
                Tensor pm = perm(y, 1, step, q, s0);
                sur = cmi(pre, rows, pm, sq, Tensor(), path);
            }
            auto h = to_host<long long>(sur, (int64_t)q * nc);
            for (int a = 0; a < q; a++) {
                long long mx = h[(size_t)a * nc];
                for (int c = 1; c < nc; c++) mx = std::max(mx, h[(size_t)a * nc + c]);
                exceed += (mx >= obs);
            }
            stats[1] += q;
            if (o.early_stop && exceed >= e_stop) break;
        }
        return (double)(exceed + 1) / (double)(n + 1);
    }

    // ---- stages
    std::vector<int64_t> forward(int64_t y, const std::vector<int64_t>& pool) {
        std::vector<int64_t> sel;
        std::vector<int> rem;
        for (auto c : pool)
            if (c != y) rem.push_back((int)c);
        Ids ia = base_ids(y, true);
        Ids ib = base_ids(y, false);
        int64_t step = 0;
        while (!rem.empty() && (o.max_steps < 0 || step < o.max_steps)) {
            step++;
            Prefix pre = prefix(ia, ib, y);
            ia.m = pre.ma;
            ib.m = pre.mb;
            Tensor num = cmi(pre, rem);
            auto h = to_host<long long>(num, (int64_t)rem.size());
            size_t j = 0;
            for (size_t i = 1; i < h.size(); i++)
                if (h[i] > h[j]) j = i;
            int best = rem[j];
            long long obs = h[j];
            double p = o.test == 1 ? maxstat_test(y, pre, rem, obs, step) : paper_test(y, pre, best, obs, 1, step);
            log->push_back({y, 1, {best}, obs, p});
            if (p < o.alpha) {
                sel.push_back(best);
                rem.erase(rem.begin() + j);
                ia = fold(ia, prow(best), 0, 1);
                ib = fold(ib, prow(best), 0, 1);
            } else {
                break;
            }
        }
        fwd_sel = sel;
        fwd_a = ia;
        fwd_b = ib;
        return sel;
    }

    std::vector<int64_t> backward(int64_t y, std::vector<int64_t> S) {
        int64_t rnd = 0;
        while (!S.empty()) {
            rnd++;
            int64_t m = (int64_t)S.size();
            // numerator of x = (T(a, S) - T(a, S \ x)) - (T(b, S) - T(b, S \ x)), T = sum of table[count] of the joint
            // state, a = (yf, yp, conditions), b = (yp, conditions); the leave-one-out states of all x are folded
            // together (row i leaves out S[i])
            Tensor sums = torch::empty({2 + 2 * m}, i64);
            long long* sp = (long long*)sums.data_ptr<int64_t>();
            std::vector<long long> hn(m);
            {
                // the joint ids of S are those of the forward selection while S is that selection
                const bool same = S == fwd_sel && fwd_a.ids.defined();
                if (o.backward_mode == 1 && m > 3) {  // O(3 m L) beats the O(m^2 L) batch only for m > 3
                    // prefix / suffix ids: P_i = (base, S_0 .. S_{i-1}), Q_i = (S_{i+1} .. S_{m-1});
                    // S \ S_i = pair (P_i, Q_i), S = (P_{m-1}, S_{m-1}): O(m L) per side
                    std::vector<Ids> Qs(m);
                    for (int64_t i = m - 2; i >= 0; i--) {
                        if (i == m - 2) {
                            Ids e;
                            e.m = 1;
                            Qs[i] = fold(e, prow(S[m - 1]), 0, 1);
                        } else {
                            Qs[i] = fold(Qs[i + 1], prow(S[i + 1]), 0, 1);
                        }
                    }
                    for (int side = 0; side < 2; side++) {
                        Ids P = base_ids(y, side == 0);
                        for (int64_t i = 0; i < m; i++) {
                            Ids loo = i == m - 1 ? P : pair_ids(P, Qs[i]);
                            sums_rows(loo, 1, sp + 2 + side * m + i);
                            if (i == m - 1 && same) {
                                sums_rows(side == 0 ? fwd_a : fwd_b, 1, sp + side);
                                break;
                            }
                            Ids nxt = fold(P, prow(S[i]), 0, 1);
                            if (i == m - 1) sums_rows(nxt, 1, sp + side);
                            P = nxt;
                        }
                    }
                } else if (m > 1 && m * L * (4 + 80) > room()) {
                // the m leave-one-out rows one at a time when their batch (the ids of m rows, a hash fold of them and
                // their counts) does not fit: the states of a row are those of the batch, so the sums are the same
                sums_rows(same ? fwd_a : ids_with(y, true, S), 1, sp);
                sums_rows(same ? fwd_b : ids_with(y, false, S), 1, sp + 1);
                for (int side = 0; side < 2; side++)
                    for (int64_t i = 0; i < m; i++) {
                        Ids cur = base_ids(y, side == 0);
                        for (int64_t t = 0; t + 1 < m; t++) cur = fold(cur, prow(S[t < i ? t : t + 1]), 0, 1);
                        sums_rows(cur, 1, sp + 2 + side * m + i);
                    }
                } else {
                sums_rows(same ? fwd_a : ids_with(y, true, S), 1, sp);
                sums_rows(same ? fwd_b : ids_with(y, false, S), 1, sp + 1);
                std::vector<const uint8_t*> ptrs((size_t)std::max<int64_t>(m - 1, 1) * m);
                for (int64_t t = 0; t + 1 < m; t++)
                    for (int64_t i = 0; i < m; i++) ptrs[t * m + i] = prow(S[t < i ? t : t + 1]);
                Tensor pd = to_dev(std::vector<uint64_t>((uint64_t*)ptrs.data(), (uint64_t*)ptrs.data() + ptrs.size()), u64);
                for (int side = 0; side < 2; side++) {
                    Ids b0 = base_ids(y, side == 0);
                    Ids cur;
                    cur.ids = torch::empty({m * L}, i32);
                    k_rep_ids<<<grid_for(m * L), 256, 0, st>>>(b0.ids.data_ptr<int>(), L, m * L, (int)b0.size(),
                                                               cur.ids.data_ptr<int>());
                    cur.bound = m * b0.size();
                    cur.row_ids = b0.size();
                    for (int64_t t = 0; t + 1 < m; t++)
                        cur = fold(cur, nullptr, 0, m, (const uint8_t* const*)((uint64_t*)pd.data_ptr() + t * m));
                    sums_rows(cur, m, sp + 2 + side * m);
                }
                }
                auto h = to_host<long long>(sums, 2 + 2 * m);
                for (int64_t i = 0; i < m; i++) hn[i] = (h[0] - h[2 + i]) - (h[1] - h[2 + m + i]);
                stats[0] += m;
            }
            int64_t wi = 0;
            for (int64_t i = 1; i < m; i++)
                if (hn[i] < hn[wi]) wi = i;
            int64_t worst = S[wi];
            long long worst_c = hn[wi];
            std::vector<int64_t> rest;
            for (int64_t i = 0; i < m; i++)
                if (i != wi) rest.push_back(S[i]);
            Prefix wp = prefix_of(y, rest);
            double p = paper_test(y, wp, (int)worst, worst_c, 2, rnd);
            log->push_back({y, 2, {worst}, worst_c, p});
            if (p < o.alpha) break;
            S.erase(S.begin() + wi);
        }
        return S;
    }

    // sum table[count] of each of Q rows of ids (global ids) into out[0 .. Q) (device, zeroed here)
    void sums_rows(const Ids& x, int64_t Q, long long* out) {
        if (Q == 1 && o.fold_block && L <= FOLD_BLOCK_MAX && x.size() <= 12000) {
            k_sums_block<<<1, 1024, (size_t)(4 * x.size()), st>>>(x.ids.data_ptr<int>(), (int)L, (int)x.size(), tabp(),
                                                                 out);
            CK(cudaGetLastError());
            return;
        }
        Tensor cnt = zeros32(x.size());
        hist(x.ids.data_ptr<int>(), Q * L, x.size(), cnt.data_ptr<int>());
        CK(cudaMemsetAsync(out, 0, 8 * Q, st));
        if (Q == 1 && x.size() <= 4 * L) {
            // one row: the sum over the count array (no claim pass over the samples)
            k_sumtab<<<grid_for(x.size(), 256, 256), 256, 0, st>>>(cnt.data_ptr<int>(), x.size(), tabp(), (ull*)out);
            CK(cudaGetLastError());
            return;
        }
        int gx = (int)std::min<int64_t>((L + 255) / 256, 64);
        k_claim<<<dim3(gx, (unsigned)Q), 256, 0, st>>>(x.ids.data_ptr<int>(), L, cnt.data_ptr<int>(), tabp(), (ull*)out);
        CK(cudaGetLastError());
    }

    // joint sums with permuted source columns: base fields shared, cols (Q, L) per row
    void sums_joint(const Ids& b0, const std::vector<Tensor>& cols, int64_t Q, long long* out) {
        Ids cur;
        cur.ids = torch::empty({Q * L}, i32);
        k_rep_ids<<<grid_for(Q * L), 256, 0, st>>>(b0.ids.data_ptr<int>(), L, Q * L, (int)b0.size(),
                                                   cur.ids.data_ptr<int>());
        cur.bound = Q * b0.size();
        cur.row_ids = b0.size();
        for (auto& c : cols) cur = fold(cur, c.data_ptr<uint8_t>(), L, Q);
        sums_rows(cur, Q, out);
    }

    // Surrogate sums of the final test from the permuted non-mode samples only (rng 'bijection', network rows): the
    // state of a sample whose permuted columns are all at their modes is (base id, modes), so those states count
    // pc[id] minus the other samples of the id; the other samples (each owned by its first non-mode column) are
    // counted by sorting their exact state keys. Writes op[4 ..] as the folds would; false when the keys do not fit
    // 64 bits or the non-mode samples are not a small share (the caller then runs the folds).
    bool final_sparse(int64_t y, const std::vector<int64_t>& S, const Ids& ia, const Ids& ib, long long* op) {
        const int n = o.n_surr;
        const int64_t k = (int64_t)S.size();
        if (k == 0 || k > 64) return false;
        auto bitlen = [](uint64_t v) { int b = 0; while (v) { b++; v >>= 1; } return b; };
        const int vbits = std::max(1, bitlen((uint64_t)(R - 1)));
        // non-mode entries of the columns: slices of the engine index when every column is a pool row with one,
        // else counted and filled here
        std::vector<int> rows_h(S.begin(), S.end());
        bool indexed = E->csr;
        for (auto c : S) indexed = indexed && E->sp_loc_h[c] >= 0;
        Tensor rows, mode, cbase;
        std::vector<int> nz_h(k);
        if (indexed) {
            std::vector<int> lc(k);
            std::vector<long long> cb(k);
            for (int64_t c = 0; c < k; c++) {
                lc[c] = E->sp_loc_h[S[c]];
                nz_h[c] = E->sp_nnz_h[lc[c]];
                cb[c] = E->sp_rowptr_h[lc[c]];
            }
            Tensor lcd = to_dev(lc, i32);
            cbase = to_dev(cb, i64);
            mode = torch::empty({k}, u8);
            k_take_u8<<<1, 64, 0, st>>>(E->sp_mode.data_ptr<uint8_t>(), lcd.data_ptr<int>(), (int)k,
                                        mode.data_ptr<uint8_t>());
            CK(cudaGetLastError());
        } else {
            rows = to_dev(rows_h, i32);
            mode = torch::empty({k}, u8);
            Tensor nnz = torch::empty({k}, i32), sx = torch::empty({k}, i64);
            k_row_stats<<<(int)k, 256, 0, st>>>(E->P, E->ldP, rows.data_ptr<int>(), L, tabp(), mode.data_ptr<uint8_t>(),
                                                nnz.data_ptr<int>(), (long long*)sx.data_ptr<int64_t>());
            CK(cudaGetLastError());
            nz_h = to_host<int>(nnz, k);
        }
        std::vector<long long> rp(k + 1, 0);
        for (int64_t c = 0; c < k; c++) rp[c + 1] = rp[c] + nz_h[c];
        const int64_t M = rp[k];
        if ((double)M > o.final_sparse_share * (double)k * (double)L || M >= (1LL << 31)) return false;
        const int64_t ma = ia.m >= 0 ? ia.m : (int64_t)to_host<int>(ia.m_dev, 1)[0];
        const int64_t mb = ib.m >= 0 ? ib.m : (int64_t)to_host<int>(ib.m_dev, 1)[0];
        const int abits = bitlen((uint64_t)(std::max(ma, mb) - 1));
        const int used = abits + (int)k * vbits;
        if (used >= 63) return false;
        // chunk: Q surrogate rows with bitlen(Q) + used <= 64 and about 40 M bytes per row
        int64_t qmax = (used >= 62) ? 1 : std::min<int64_t>(n, ((int64_t)1 << (64 - used)) - 1);
        int64_t qc = std::max<int64_t>(1, std::min<int64_t>(qmax, final_bytes() / std::max<int64_t>(40 * M, 1)));
        // q M keys of a chunk in one radix sort: at most 2^31 - 1 (its int32 item count, a bound of correctness)
        qc = std::max<int64_t>(1, std::min<int64_t>(qc, INT32_MAX / std::max<int64_t>(M, 1)));
        std::vector<int> coff_h(rp.begin(), rp.end());
        Tensor coff = to_dev(coff_h, i32);
        Tensor pos, val;
        if (indexed) {
            pos = E->sp_pos;
            val = E->sp_val;
        } else {
            Tensor rpd = to_dev(rp, i64);
            pos = torch::empty({std::max<int64_t>(M, 1)}, i32);
            val = torch::empty({std::max<int64_t>(M, 1)}, u8);
            k_row_fill<<<(int)k, 256, 0, st>>>(E->P, E->ldP, rows.data_ptr<int>(), L, mode.data_ptr<uint8_t>(),
                                               (const long long*)rpd.data_ptr<int64_t>(), pos.data_ptr<int>(),
                                               val.data_ptr<uint8_t>());
        }
        std::vector<uint64_t> xs_h(k);
        for (int64_t c = 0; c < k; c++) xs_h[c] = (uint64_t)prow(S[c]);
        Tensor xs = to_dev(xs_h, u64);
        Tensor pca = zeros32(ma), pcb = zeros32(mb);
        hist(ia.ids.data_ptr<int>(), L, ma, pca.data_ptr<int>());
        hist(ib.ids.data_ptr<int>(), L, mb, pcb.data_ptr<int>());
        CK(cudaGetLastError());
        BijDom d = bij_dom(E->o.n_seg, o.bij_rounds, o.bij_fy_max);
        std::vector<uint64_t> kc(k);
        for (int64_t c = 0; c < k; c++) kc[c] = bij_key(y, 3, c);
        for (int64_t q0 = 0; q0 < n; q0 += qc) {
            const int64_t q = std::min<int64_t>(qc, n - q0);
            Tensor acc = zeros64(2 * q);
            if (M > 0) {
                std::vector<uint64_t> rk_h((size_t)k * q * d.rounds);
                for (int64_t c = 0; c < k; c++)
                    for (int64_t qi = 0; qi < q; qi++)
                        for (int r = 0; r < d.rounds; r++)
                            rk_h[((size_t)c * q + qi) * d.rounds + r] =
                                bij_round_key(kc[c], (uint64_t)(q0 + qi), d.rounds, r);
                Tensor rk = to_dev(rk_h, u64);
                const int64_t N = q * M;
                Tensor ka = torch::empty({N}, u64), kb = torch::empty({N}, u64), sa = torch::empty({N}, u64),
                       sb = torch::empty({N}, u64);
                k_final_entries<<<grid_for(N), 256, 0, st>>>(
                    (const uint64_t*)rk.data_ptr(), d, E->o.seg_len, (int)k, q, M, coff.data_ptr<int>(),
                    pos.data_ptr<int>(), val.data_ptr<uint8_t>(), mode.data_ptr<uint8_t>(),
                    (const uint8_t* const*)xs.data_ptr(), ia.ids.data_ptr<int>(), ib.ids.data_ptr<int>(), vbits,
                    used, (uint64_t*)ka.data_ptr(), (uint64_t*)kb.data_ptr(),
                    indexed ? (const long long*)cbase.data_ptr<int64_t>() : nullptr);
                CK(cudaGetLastError());
                const int end_bit = std::min(64, bitlen((uint64_t)q) + used);
                size_t tmp = 0;
                CK(cub::DeviceRadixSort::SortKeys(nullptr, tmp, (const uint64_t*)ka.data_ptr(), (uint64_t*)sa.data_ptr(),
                                                  (int)N, 0, end_bit, st));
                Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
                CK(cub::DeviceRadixSort::SortKeys(w.data_ptr(), tmp, (const uint64_t*)ka.data_ptr(),
                                                  (uint64_t*)sa.data_ptr(), (int)N, 0, end_bit, st));
                CK(cub::DeviceRadixSort::SortKeys(w.data_ptr(), tmp, (const uint64_t*)kb.data_ptr(),
                                                  (uint64_t*)sb.data_ptr(), (int)N, 0, end_bit, st));
                k_final_runs<<<grid_for(N), 256, 0, st>>>((const uint64_t*)sa.data_ptr(), N, used, (int)k * vbits,
                                                          abits, pca.data_ptr<int>(), tabp(), q,
                                                          (ull*)acc.data_ptr<int64_t>());
                k_final_runs<<<grid_for(N), 256, 0, st>>>((const uint64_t*)sb.data_ptr(), N, used, (int)k * vbits,
                                                          abits, pcb.data_ptr<int>(), tabp(), q,
                                                          (ull*)acc.data_ptr<int64_t>() + q);
                CK(cudaGetLastError());
                stats[7] += q * M;
            }
            k_final_put<<<(int)((q + 255) / 256), 256, 0, st>>>(op, (const long long*)acc.data_ptr<int64_t>(), q,
                                                                 op + 4 + q0);
            k_final_put<<<(int)((q + 255) / 256), 256, 0, st>>>(op + 1, (const long long*)acc.data_ptr<int64_t>() + q,
                                                                 q, op + 4 + n + q0);
            CK(cudaGetLastError());
        }
        return true;
    }

    std::pair<double, long long> final_test(int64_t y, const std::vector<int64_t>& S) {
        int n = o.n_surr;
        int64_t k = (int64_t)S.size();
        // out: 0 s_fp, 1 s_p, 2 observed a, 3 observed b, then n surrogate a, n surrogate b
        Tensor out = torch::empty({4 + 2 * (int64_t)n}, i64);
        long long* op = (long long*)out.data_ptr<int64_t>();
        Ids ia = base_ids(y, true), ib = base_ids(y, false);
        sums_rows(ia, 1, op);
        sums_rows(ib, 1, op + 1);
        // the joint ids of S: those of the forward selection when S is that selection (the same folds)
        const bool same = S == fwd_sel && fwd_a.ids.defined();
        sums_rows(same ? fwd_a : ids_with(y, true, S), 1, op + 2);
        sums_rows(same ? fwd_b : ids_with(y, false, S), 1, op + 3);
        if (inverse_ok() && final_sparse(y, S, ia, ib, op)) {
            auto h = to_host<long long>(out, 4 + 2 * (int64_t)n);
            long long s_fp = h[0], s_p = h[1];
            long long num_obs = (h[2] - s_fp) - (h[3] - s_p);
            int e = 0;
            for (int i = 0; i < n; i++) e += ((h[4 + i] - s_fp) - (h[4 + n + i] - s_p) >= num_obs);
            double p = (double)(e + 1) / (double)(n + 1);
            log->push_back({y, 3, S, num_obs, p});
            return {p, num_obs};
        }
        // surrogates in chunks: the permuted columns (k L), the ids (4 L), a hash fold (at most 72 L) and the counts
        // (4 L) of a chunk stay below final_bytes
        int64_t per_row = L * (k + 80);
        int64_t qc = std::max<int64_t>(1, std::min<int64_t>(n, final_bytes() / std::max<int64_t>(per_row, 1)));
        // q L ids of a chunk stay below 2^29 (the int32 item counts of the folds; a guard of the index range)
        qc = std::max<int64_t>(1, std::min<int64_t>(qc, (1LL << 29) / std::max<int64_t>(L, 1)));
        std::vector<std::vector<int>> hs;
        // a permutation orders the units of the surrogates of every stage: the samples, or the segments of a
        // segment surrogate
        const int64_t ns = E->o.n_seg;
        if (o.rng == 1) {
            // reference order: for each surrogate, every column in turn
            hs.assign(k, std::vector<int>((size_t)n * ns));
            for (int q = 0; q < n; q++)
                for (int64_t c = 0; c < k; c++) shared->permutation(ns, hs[c].data() + (size_t)q * ns);
        }
        for (int64_t q0 = 0; q0 < n; q0 += qc) {
            int64_t q = std::min<int64_t>(qc, n - q0);
            std::vector<Tensor> cc(k);
            for (int64_t c = 0; c < k; c++) {
                cc[c] = torch::empty({q * L}, u8);
                if (o.rng == 1) {
                    std::vector<int> part(hs[c].begin() + q0 * ns, hs[c].begin() + (q0 + q) * ns);
                    Tensor pm = to_dev(part, i32);
                    k_gather_col<<<grid_for(q * L), 256, 0, st>>>(pm.data_ptr<int>(), ns, q, E->o.seg_len,
                                                                  prow(S[c]), cc[c].data_ptr<uint8_t>());
                } else {
                    Tensor pm = perm(y, 3, c, n, 0, q0, q0 + q);
                    k_gather_col<<<grid_for(q * L), 256, 0, st>>>(pm.data_ptr<int>(), E->o.n_seg, q, E->o.seg_len,
                                                                  prow(S[c]), cc[c].data_ptr<uint8_t>());
                }
            }
            CK(cudaGetLastError());
            sums_joint(ia, cc, q, op + 4 + q0);
            sums_joint(ib, cc, q, op + 4 + n + q0);
        }
        auto h = to_host<long long>(out, 4 + 2 * (int64_t)n);
        long long s_fp = h[0], s_p = h[1];
        long long num_obs = (h[2] - s_fp) - (h[3] - s_p);
        int e = 0;
        for (int i = 0; i < n; i++) e += ((h[4 + i] - s_fp) - (h[4 + n + i] - s_p) >= num_obs);
        double p = (double)(e + 1) / (double)(n + 1);
        log->push_back({y, 3, S, num_obs, p});
        return {p, num_obs};
    }

    // the tensors that the worker keeps between the stages of a target (released before a target runs again)
    void release() {
        base_y = -1;
        base_a = Ids();
        base_b = Ids();
        fwd_a = Ids();
        fwd_b = Ids();
        fwd_sel.clear();
    }

    TargetResult run_target(int64_t y, const std::vector<int64_t>& pool) {
        TargetResult r;
        r.y = y;
        log = &r.log;
        std::fill(stats.begin(), stats.end(), 0);
        base_y = -1;
        fwd_sel.clear();
        fwd_a = Ids();
        fwd_b = Ids();
        auto S = forward(y, pool);
        if (o.pruning && !S.empty()) S = backward(y, S);
        r.net_all = S;
        r.p = std::nan("");
        if (o.final_test) {
            if (!S.empty()) {
                r.p = final_test(y, S).first;
                if (r.p < o.alpha) r.net = S;
            } else {
                r.p = 1.0;
            }
        } else {
            r.net = S;
        }
        r.stats = stats;
        log = nullptr;
        return r;
    }
};

// ------------------------------------------------------------------------------------------------ runs
// targets over engines (one per GPU) and workers (threads with their own streams); targets are taken in order from
// one counter, results are stored by target position, so the output does not depend on the number of GPUs or workers
// The plans of the engines of the last run_many of the calling thread (last_point_plan; read-only, for the tests):
// whether each engine built the visited-sample index and the workers that shared its device.
struct PointPlan {
    std::vector<int> csr_index, workers;
};
thread_local PointPlan last_point_plan_of_thread;

// A stream of the pool of PyTorch on device `dev`. PyTorch makes the streams of its pool on a device at their first use,
// outside its allocator, and that fails with "out of memory" on a device without the free memory for them (the RTX 2080
// Ti at three to ten free pages). A failed attempt leaves the pool to be made at the next use. So the cached blocks of
// PyTorch that hold no tensor go back to the driver and the streams are made again, and a device that still cannot
// hold them is refused (tenex_memory::DeviceRefusal; the driver does not state their size: the stated need is the
// free memory of the device that they did not fit, and one byte more).
c10::cuda::CUDAStream pool_stream(int dev) {
    for (int attempt = 0;; ++attempt) {
        try {
            return c10::cuda::getStreamFromPool(false, static_cast<c10::DeviceIndex>(dev));
        } catch (const c10::AcceleratorError& error) {
            (void)cudaGetLastError();
            if (error.get_error_code() != static_cast<int32_t>(cudaErrorMemoryAllocation)) throw;
            if (attempt == 0) {
                c10::cuda::CUDACachingAllocator::emptyCache();
                continue;
            }
            size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                free_bytes = 0;
            }
            throw tenex_memory::DeviceRefusal(tenex_memory::refusal(
                "POINT", static_cast<uint64_t>(free_bytes) + 1, static_cast<int64_t>(free_bytes), dev,
                " (at least) for the CUDA streams of PyTorch of its workers, which PyTorch makes at their first use "
                "on the device, outside its allocator, and which did not fit the " +
                    tenex_memory::grouped(static_cast<uint64_t>(free_bytes)) + " bytes of free memory of the device"));
        }
    }
}

std::vector<TargetResult> run_many(std::vector<Engine*> engines, const std::vector<int64_t>& targets,
                                   const std::vector<int64_t>& pool) {
    TORCH_CHECK(!engines.empty());
    const Opts& o0 = engines[0]->o;
    for (auto e : engines) {
        c10::cuda::CUDAGuard g(e->dev);
        // The rows and conditions of the engine are written by work queued on the caller's stream (gathers of the
        // samples), and the workers read them on streams of the pool, which do not wait for that stream by
        // themselves: that work ends first.
        CK(cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream(e->dev).stream()));
        auto s = pool_stream(e->dev);
        e->build_pool(pool, s.stream());
    }
    std::vector<TargetResult> res(targets.size());
    if (o0.rng == 1) {  // one host stream over the targets in order
        Engine* e = engines[0];
        e->n_workers = 1;
        c10::cuda::CUDAGuard g(e->dev);
        auto s = pool_stream(e->dev);
        c10::cuda::CUDAStreamGuard sg(s);
        Pcg64 sh(o0.seed);
        Worker w(e, s.stream(), &sh);
        for (size_t i = 0; i < targets.size(); i++) res[i] = w.run_target(targets[i], pool);
        return res;
    }
    std::atomic<size_t> next(0);
    std::vector<std::thread> th;
    std::exception_ptr err = nullptr;
    std::mutex emu;
    // the workers are joined on every way out: an exception of this thread while they run (the room query of a later
    // engine) stops them before their next target
    const tenex_threads::JoinOnExit joined(th, [&] {
        std::lock_guard<std::mutex> lk(emu);
        if (!err) err = std::make_exception_ptr(std::runtime_error("POINT stopped"));
    });
    bool started = true;
    for (auto e : engines) {
        if (!started) break;
        int nw = e->o.workers > 0 ? e->o.workers : (e->cc_major < 8 ? 2 : (e->L <= 8192 ? 8 : 4));
        const bool tiles = (int64_t)(2 * (e->R + 1)) * e->R <= e->o.tile_bins && e->R <= 255;
        if (e->o.workers <= 0) {
            // at most as many workers as the device holds the work of one target for, in the segments of the
            // allocator (the outputs do not depend on the number of workers)
            const int64_t room = device_bytes(e->dev);
            while (nw > 1 && tnx_pt::memory::blocks_need(workers_blocks(e->L, tiles, nw),
                                                         static_cast<c10::DeviceIndex>(e->dev)) > room)
                --nw;
        }
        e->n_workers = nw;
        for (int k = 0; k < nw && started; k++) {
            auto work = [&, e]() {
                try {
                    c10::cuda::CUDAGuard g(e->dev);
                    auto s = pool_stream(e->dev);
                    c10::cuda::CUDAStreamGuard sg(s);
                    Worker w(e, s.stream(), nullptr);
                    while (true) {
                        size_t i = next.fetch_add(1);
                        if (i >= targets.size()) break;
                        {
                            std::lock_guard<std::mutex> lk(emu);
                            if (err) break;
                        }
                        bool done = false;
                        {
                            std::shared_lock<std::shared_mutex> shared_gate(e->gate);
                            try {
                                res[i] = w.run_target(targets[i], pool);
                                done = true;
                            } catch (const c10::OutOfMemoryError&) {
                                // its work did not fit beside that of the other workers: again below, alone
                            }
                        }
                        if (!done) {
                            // the target again with the device to itself (the other workers of the device finish their
                            // targets and wait); its result is that of any run, and one that does not fit alone
                            // raises the error
                            std::unique_lock<std::shared_mutex> alone(e->gate);
                            w.release();
                            CK(cudaStreamSynchronize(s.stream()));
                            // (the cache of this device, when it holds segments without a tensor)
                            tnx_pt::memory::release_cache_for(static_cast<c10::DeviceIndex>(e->dev), 1);
                            res[i] = w.run_target(targets[i], pool);
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (!err) err = std::current_exception();
                }
            };
            try {
                tenex_threads::start(th, work);
            } catch (const std::exception& error) {
                // A thread that cannot be created (or stored): no further thread is started, the started workers
                // stop before their next target and are joined below, and the error reaches Python.
                std::lock_guard<std::mutex> lk(emu);
                if (!err) {
                    err = std::make_exception_ptr(std::runtime_error(
                        "POINT could not start worker thread " + std::to_string(th.size() + 1) + " (" +
                        error.what() + "); give fewer workers"));
                }
                started = false;
            }
        }
    }
    tenex_threads::join_all(th);
    last_point_plan_of_thread = PointPlan{};
    for (const Engine* e : engines) {
        last_point_plan_of_thread.csr_index.push_back(e->csr ? 1 : 0);
        last_point_plan_of_thread.workers.push_back(e->n_workers);
    }
    if (err) std::rethrow_exception(err);
    return res;
}

static py::list results_to_py(const std::vector<TargetResult>& res) {
    py::list out;
    for (auto& r : res) {
        py::list lg;
        for (auto& l : r.log) {
            py::object src = l.stage == 3 ? (py::object)py::tuple(py::cast(l.src)) : (py::object)py::int_(l.src[0]);
            const char* name = l.stage == 1 ? "forward" : (l.stage == 2 ? "backward" : "final");
            lg.append(py::make_tuple(r.y, name, src, l.num, l.p));
        }
        out.append(py::make_tuple(r.y, py::cast(r.net), py::cast(r.net_all), r.p, lg, py::cast(r.stats)));
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ test hooks
Tensor t_table(int64_t L) {
    auto h = host_table(L, table_shift(L));
    return torch::from_blob(h.data(), {L + 1}, torch::kInt64).clone();
}

Tensor t_torch_keys(uint64_t seed, int64_t Q, int64_t n, int grid, int device) {
    c10::cuda::CUDAGuard g(device);
    auto st = c10::cuda::getCurrentCUDAStream(device).stream();
    int64_t N = Q * n;
    Tensor keys = torch::empty({Q, n}, torch::dtype(torch::kUInt64).device(torch::kCUDA, device));
    int gx = (int)std::min<int64_t>((N + 255) / 256, grid);
    k_torch_randint62<<<gx, 256, 0, st>>>(seed, N, (uint64_t*)keys.data_ptr());
    CK(cudaGetLastError());
    return keys;
}

Tensor t_argsort(Tensor keys) {
    int device = keys.get_device();
    c10::cuda::CUDAGuard g(device);
    auto st = c10::cuda::getCurrentCUDAStream(device).stream();
    int64_t Q = keys.size(0), n = keys.size(1);
    // minimal worker-free path
    auto i32 = torch::dtype(torch::kInt32).device(torch::kCUDA, device);
    auto u8 = torch::dtype(torch::kUInt8).device(torch::kCUDA, device);
    int bbits = 1;
    while ((1LL << (bbits + 1)) <= n && bbits < 24) bbits++;
    int64_t NB = Q << bbits, N = Q * n;
    Tensor cnt = torch::zeros({NB}, i32), fill = torch::zeros({NB}, i32), start = torch::empty({NB}, i32);
    Tensor kc = keys.contiguous();
    k_bucket_count<<<grid_for(N), 256, 0, st>>>((const uint64_t*)kc.data_ptr(), n, N, bbits, cnt.data_ptr<int>());
    size_t tmp = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tmp, cnt.data_ptr<int>(), start.data_ptr<int>(), (int)NB, st));
    Tensor w = torch::empty({(int64_t)tmp + 1}, u8);
    CK(cub::DeviceScan::ExclusiveSum(w.data_ptr(), tmp, cnt.data_ptr<int>(), start.data_ptr<int>(), (int)NB, st));
    Tensor skey = torch::empty({N}, torch::dtype(torch::kUInt64).device(torch::kCUDA, device)), sidx = torch::empty({N}, i32);
    k_bucket_scatter<<<grid_for(N), 256, 0, st>>>((const uint64_t*)kc.data_ptr(), n, N, bbits, start.data_ptr<int>(),
                                                  fill.data_ptr<int>(), (uint64_t*)skey.data_ptr(), sidx.data_ptr<int>());
    k_bucket_sort<<<grid_for(NB), 256, 0, st>>>(NB, start.data_ptr<int>(), cnt.data_ptr<int>(),
                                                (uint64_t*)skey.data_ptr(), sidx.data_ptr<int>());
    CK(cudaGetLastError());
    return sidx.view({Q, n});
}

std::vector<int> t_pcg_perm(uint64_t seed, int64_t count, int64_t n) {
    Pcg64 g(seed);
    std::vector<int> out((size_t)count * n);
    for (int64_t q = 0; q < count; q++) g.permutation(n, out.data() + q * n);
    return out;
}

// rows [row0, row0 + Q) of the bijection stream of key K on the device (Q x n int32)
Tensor t_bij_perm(uint64_t K, int64_t row0, int64_t Q, int64_t n, int rounds, int64_t fy_max, int device) {
    c10::cuda::CUDAGuard g(device);
    BijDom d = bij_dom(n, rounds, fy_max);
    auto st = at::cuda::getCurrentCUDAStream(device).stream();
    Tensor out = torch::empty({Q, n}, torch::dtype(torch::kInt32).device(torch::kCUDA, device));
    launch_bij(K, row0, Q, d, nullptr, nullptr, n, out.data_ptr<int>(), st);
    return out;
}

// the same values on the host (same functions compiled for the CPU)
std::vector<int> t_bij_perm_host(uint64_t K, int64_t row0, int64_t Q, int64_t n, int rounds, int64_t fy_max) {
    BijDom d = bij_dom(n, rounds, fy_max);
    std::vector<int> out((size_t)Q * n);
    uint64_t k[BIJ_MAX_ROUNDS];
    for (int64_t q = 0; q < Q; q++) {
        int* oq = out.data() + (size_t)q * n;
        if (d.fy) {
            for (int64_t j = 0; j < n; j++) oq[j] = (int)j;
            fy_row_host(K, (uint64_t)(row0 + q), (uint32_t)n, oq);
            continue;
        }
        for (int i = 0; i < rounds; i++) k[i] = bij_round_key(K, (uint64_t)(row0 + q), rounds, i);
        for (int64_t j = 0; j < n; j++) oq[j] = (int)bij_apply((uint32_t)j, d, k);
    }
    return out;
}

// pi^-1 of network rows [row0, row0 + Q) elementwise on the device: out[q, y] = pi_{row0 + q}^-1(y)
__global__ void k_bij_inv_rows(uint64_t K, int64_t row0, int64_t Q, BijDom d, int* __restrict__ out) {
    __shared__ uint64_t k[BIJ_MAX_ROUNDS];
    for (int64_t q = blockIdx.x; q < Q; q += gridDim.x) {
        __syncthreads();
        if (threadIdx.x < d.rounds) k[threadIdx.x] = bij_round_key(K, (uint64_t)(row0 + q), d.rounds, threadIdx.x);
        __syncthreads();
        for (int64_t y = threadIdx.x; y < (int64_t)d.n; y += blockDim.x) out[q * d.n + y] = (int)bij_apply_inv((uint32_t)y, d, k);
    }
}

Tensor t_bij_inv(uint64_t K, int64_t row0, int64_t Q, int64_t n, int rounds, int64_t fy_max, int device) {
    c10::cuda::CUDAGuard g(device);
    BijDom d = bij_dom(n, rounds, fy_max);
    TORCH_CHECK(!d.fy, "the elementwise inverse is defined for network rows (n > fy_max)");
    auto st = at::cuda::getCurrentCUDAStream(device).stream();
    Tensor out = torch::empty({Q, n}, torch::dtype(torch::kInt32).device(torch::kCUDA, device));
    k_bij_inv_rows<<<(int)std::min<int64_t>(Q, 65535), 256, 0, st>>>(K, row0, Q, d, out.data_ptr<int>());
    CK(cudaGetLastError());
    return out;
}

#include "kernel_code.h"
#include "solver_handle_room.h"
#include "torch_blas_image.h"
#include "point_gaussian.cuh"
#include "kernel_code_bindings.h"

TENEX_KERNEL_CODE_MODULE(k_mark);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(m);
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // The refusal of allocator settings whose segments the plans do not model (backend:cudaMallocAsync): a subclass of
    // tenex._memory_plan.UnsupportedAllocatorSettings, as the Python plans raise it.
    pybind11::register_local_exception<tenex_memory::UnsupportedAllocatorSettings>(
        m, "UnsupportedAllocatorSettings",
        pybind11::module_::import("tenex._memory_plan").attr("UnsupportedAllocatorSettings").ptr());
    // (the stages of this extension in the registry of the process, whose groups its plans count; kernel_stack_bindings.h)
    tenex_stack::join_stage_registry();
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("run_gaussian", [](Tensor data, Tensor conditions, Tensor lag, int64_t tau, Tensor starts,
                             bool standardize, int device, std::vector<int64_t> targets, std::vector<int64_t> sources,
                             int segment, double alpha, int n_surr, uint64_t seed,
                             int rng, int test, bool pruning, bool final_test, int max_steps) {
        Opts o;
        o.alpha = alpha;
        o.n_surr = n_surr;
        o.seed = seed;
        o.rng = rng;
        o.test = test;
        o.pruning = pruning;
        o.final_test = final_test;
        o.max_steps = max_steps;
        return point_gaussian::run(data, conditions, lag, tau, starts, standardize, device, targets, sources, segment,
                                   o);
    }, py::call_guard<py::gil_scoped_release>());
    // The residency of the Gaussian POINT calls of this process (point_gaussian::residency): the calls whose rows
    // stayed on the device, those that held them in pinned host memory, those that moved them there at a later step,
    // and the steps that counted their tile.
    m.def("gaussian_residency", [] {
        const auto& counts = point_gaussian::residency();
        py::dict out;
        out["device"] = counts[0].load();
        out["host"] = counts[1].load();
        out["moved"] = counts[2].load();
        out["step_checks"] = counts[3].load();
        return out;
    });
    py::class_<Engine>(m, "Engine", py::module_local())
        .def(py::init<Tensor, Tensor, std::vector<Tensor>, int64_t, py::dict>())
        .def_readonly("shift", &Engine::shift)
        .def_readonly("unit", &Engine::unit)
        .def_readonly("smem_limit", &Engine::smem_limit)
        .def_readonly("L", &Engine::L)
        .def_readonly("R", &Engine::R)
        // the GPU of the engine: run_many holds the GPUs of its engines (tenex_device_calls::wrap_module)
        .def_readonly("_tenex_device", &Engine::dev);
    m.def("run_many", [](std::vector<Engine*> engines, std::vector<int64_t> targets, std::vector<int64_t> pool) {
        std::vector<TargetResult> res;
        {
            py::gil_scoped_release rel;
            res = run_many(engines, targets, pool);
        }
        return results_to_py(res);
    });
    // the device bytes that an engine of L samples and R values on `device` needs besides its rows: the table and
    // the work of one target of one worker (worker_bytes, with the tile path of that device)
    m.def("engine_bytes", [](int64_t L, int64_t R, int device) {
        cudaDeviceProp prop;
        CK(cudaGetDeviceProperties(&prop, device));
        const int64_t tile_bins = std::min<int64_t>(Opts().tile_bins, ((int64_t)prop.sharedMemPerBlockOptin - 1024) / 4);
        const bool tiles = 2 * (R + 1) * R <= tile_bins && R <= 255;
        return 8 * (L + 1) + worker_bytes(L, tiles);
    });
    // The plans of the engines of the last run_many of the calling thread, read-only (for the tests): for each engine
    // whether it built the visited-sample index (1) and the workers that shared its device.
    m.def("last_point_plan", []() {
        py::dict out;
        out["csr_index"] = last_point_plan_of_thread.csr_index;
        out["workers"] = last_point_plan_of_thread.workers;
        return out;
    });
    m.def("cr_log2", [](uint64_t c) { return cr_log2_u64(c); });
    m.def("table_shift", &table_shift);
    m.def("table", &t_table);
    m.def("key_seed", [](std::vector<uint64_t> parts) { return key_seed(parts); });
    m.def("seedseq", [](std::vector<uint64_t> ent, int n) { return seedseq_u64(ent, n); });
    m.def("torch_keys", &t_torch_keys);
    m.def("argsort_rows", &t_argsort);
    m.def("pcg_perm", &t_pcg_perm);
    m.def("bij_perm", &t_bij_perm);
    m.def("bij_perm_host", &t_bij_perm_host);
    m.def("bij_inv", &t_bij_inv);
    m.def("bij_dom", [](int64_t n, int rounds, int64_t fy_max) {
        BijDom d = bij_dom(n, rounds, fy_max);
        return std::vector<int64_t>{d.n, d.a, d.c, d.rounds, d.fy};
    });
    m.def("thread_join_counts", [] { return tenex_threads::thread_join_counts(); },
          "The threads that the pools of this extension started and joined in this process so far, (started, "
          "joined): after a call that returned or raised, every started thread was joined (for the tests).");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {{"torch_keys", 4, nullptr}, {"bij_perm", 6, nullptr}, {"bij_inv", 6, nullptr},
                                        {"run_gaussian", 6, nullptr}});
}
