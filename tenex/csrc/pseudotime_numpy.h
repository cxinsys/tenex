// NumPy numerics reproduced for tenex.pseudotime (CPU and GPU).
//
//   npy_pairwise_sum
//                   the pairwise summation of np.add.reduce
//                   (numpy/_core/src/umath/loops_utils.h.src, BSD-3-Clause)
//   SeedSequence, Pcg64
//                   np.random.default_rng(seed): SeedSequence and PCG64 of
//                   numpy.random (BSD-3-Clause; PCG by M. O'Neill, MIT)
//   openblas_ddot   BLAS ddot of OpenBLAS (BSD-3-Clause) with its split of
//                   long vectors across threads (blas_level1_thread)
//
// Third-party notices (license texts in THIRD_PARTY_NOTICES and in these
// directories of tenex/csrc/):
//   npy_pairwise_sum  third_party/numpy_reduction/LICENSE (NumPy, BSD-3-Clause)
//   SeedSequence      third_party/numpy_random/SEEDSEQUENCE-LICENSE.txt (MIT,
//                     Melissa E. O'Neill and NumPy Developers) and
//                     third_party/numpy_random/LICENSE (NumPy, BSD-3-Clause)
//   Pcg64             third_party/numpy_random/PCG64-LICENSE.md (MIT) and
//                     third_party/numpy_random/DISTRIBUTIONS-LICENSE.md
//                     (bounded integers of numpy/random/src/distributions)
//   openblas_ddot     third_party/openblas/LICENSE (OpenBLAS, BSD-3-Clause)
//
// See pseudotime_common.h for the rounding helpers.

#pragma once

#include <cfenv>
#include <vector>

#include "pseudotime_common.h"

namespace tnx_pt {

// ---------------------------------------------------------------------------
// pairwise summation of NumPy (np.add.reduce on a contiguous array)
// ---------------------------------------------------------------------------

PT_HDR double npy_pairwise_sum(const double* a, int64_t n, int64_t stride) {
    if (n < 8) {
        double res = -0.0;
        for (int64_t i = 0; i < n; ++i) res = d_add(res, a[i * stride]);
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int q = 0; q < 8; ++q) r[q] = a[q * stride];
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int q = 0; q < 8; ++q) r[q] = d_add(r[q], a[(i + q) * stride]);
        double res = d_add(d_add(d_add(r[0], r[1]), d_add(r[2], r[3])), d_add(d_add(r[4], r[5]), d_add(r[6], r[7])));
        for (; i < n; ++i) res = d_add(res, a[i * stride]);
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return d_add(npy_pairwise_sum(a, n2, stride), npy_pairwise_sum(a + n2 * stride, n - n2, stride));
}

// tail of the OpenBLAS ddot (the elements after the multiple of 16 that the
// kernel handles), as compiled into the library:
//   0  scalar loop with fused multiply-adds (OpenBLAS makefiles, -O2)
//   1  scalar loop without fusion
//   2  loop vectorized by GCC (-ftree-vectorize, e.g. conda-forge builds):
//      blocks of 8, then 4, products rounded separately and added in order,
//      the last 1 to 3 elements with fused multiply-adds
PT_HD double openblas_dot_tail(const double* x, const double* y, int64_t i, int64_t n, double dot, int tail) {
    if (tail == 2) {
        int64_t rem = n - i;
        if (rem >= 8) {
            const int64_t nb = rem >> 3;
            for (int64_t b = 0; b < nb; ++b, i += 8)
                for (int l = 0; l < 8; ++l) dot = d_add(dot, d_mul(y[i + l], x[i + l]));
            rem &= 7;
        }
        if (rem >= 4) {
            for (int l = 0; l < 4; ++l) dot = d_add(dot, d_mul(y[i + l], x[i + l]));
            i += 4;
        }
        for (; i < n; ++i) dot = d_fma(x[i], y[i], dot);
        return dot;
    }
    for (; i < n; ++i) dot = tail == 0 ? d_fma(y[i], x[i], dot) : d_add(dot, d_mul(y[i], x[i]));
    return dot;
}

// general BLAS ddot kernel of OpenBLAS (contiguous vectors, see ddot_self)
PT_HD double openblas_dot_compute(const double* x, const double* y, int64_t n, int kernel, int tail = 0) {
    double dot = 0.0;
    const int64_t n1 = n & -16;
    if (n1) {
        if (kernel == 0) {
            double acc8[4][8];
            for (int q = 0; q < 4; ++q)
                for (int l = 0; l < 8; ++l) acc8[q][l] = 0.0;
            const int64_t n32 = n1 & ~int64_t(31);
            int64_t i = 0;
            for (; i < n32; i += 32)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 8; ++l) acc8[q][l] = d_fma(x[i + 8 * q + l], y[i + 8 * q + l], acc8[q][l]);
            double acc[4][4];
            for (int q = 0; q < 4; ++q)
                for (int l = 0; l < 4; ++l) acc[q][l] = d_add(acc8[q][l], acc8[q][l + 4]);
            for (; i < n1; i += 16)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 4; ++l) acc[q][l] = d_fma(x[i + 4 * q + l], y[i + 4 * q + l], acc[q][l]);
            double s4[4];
            for (int l = 0; l < 4; ++l) s4[l] = d_add(d_add(d_add(acc[0][l], acc[1][l]), acc[2][l]), acc[3][l]);
            dot = d_add(d_add(s4[0], s4[2]), d_add(s4[1], s4[3]));
        } else {
            double acc[4][4];
            for (int q = 0; q < 4; ++q)
                for (int l = 0; l < 4; ++l) acc[q][l] = 0.0;
            for (int64_t i = 0; i < n1; i += 16)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 4; ++l) acc[q][l] = d_fma(x[i + 4 * q + l], y[i + 4 * q + l], acc[q][l]);
            double f[4][2];
            for (int q = 0; q < 4; ++q) {
                f[q][0] = d_add(acc[q][0], acc[q][2]);
                f[q][1] = d_add(acc[q][1], acc[q][3]);
            }
            double h[2];
            for (int l = 0; l < 2; ++l) h[l] = d_add(d_add(f[0][l], f[1][l]), d_add(f[2][l], f[3][l]));
            dot = d_add(h[0], h[1]);
        }
    }
    return openblas_dot_tail(x, y, n1, n, dot, tail);
}

// ---------------------------------------------------------------------------
// host only: random numbers of NumPy and the threaded ddot of OpenBLAS
// ---------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__)

// unsigned 128-bit integer as two 64-bit halves (portable to MSVC)
struct U128 {
    uint64_t hi, lo;
};

inline U128 u128_add(U128 a, U128 b) {
    U128 r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo ? 1 : 0);
    return r;
}

inline void mul64(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo) {
    const uint64_t a0 = a & 0xffffffffULL, a1 = a >> 32, b0 = b & 0xffffffffULL, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    *lo = (p00 & 0xffffffffULL) | (mid << 32);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

inline U128 u128_mul(U128 a, U128 b) {
    U128 r;
    mul64(a.lo, b.lo, &r.hi, &r.lo);
    r.hi += a.hi * b.lo + a.lo * b.hi;
    return r;
}

// numpy.random.SeedSequence(entropy) for a non-negative integer entropy
class SeedSequence {
public:
    explicit SeedSequence(uint64_t entropy) {
        std::vector<uint32_t> ent;
        if (entropy == 0) ent.push_back(0);
        while (entropy > 0) {
            ent.push_back(static_cast<uint32_t>(entropy & 0xffffffffULL));
            entropy >>= 32;
        }
        uint32_t hc = INIT_A;
        for (int i = 0; i < 4; ++i) pool_[i] = hashmix(i < static_cast<int>(ent.size()) ? ent[i] : 0u, &hc);
        for (int s = 0; s < 4; ++s)
            for (int d = 0; d < 4; ++d)
                if (s != d) pool_[d] = mix(pool_[d], hashmix(pool_[s], &hc));
        for (size_t s = 4; s < ent.size(); ++s)
            for (int d = 0; d < 4; ++d) pool_[d] = mix(pool_[d], hashmix(ent[s], &hc));
    }

    // generate_state(n_words, np.uint64)
    std::vector<uint64_t> generate_state64(int n_words) const {
        std::vector<uint32_t> st(2 * n_words);
        uint32_t hc = INIT_B;
        for (int i = 0; i < 2 * n_words; ++i) {
            uint32_t v = pool_[i % 4];
            v ^= hc;
            hc *= MULT_B;
            v *= hc;
            v ^= v >> 16;
            st[i] = v;
        }
        std::vector<uint64_t> out(n_words);
        for (int i = 0; i < n_words; ++i) out[i] = static_cast<uint64_t>(st[2 * i]) | (static_cast<uint64_t>(st[2 * i + 1]) << 32);
        return out;
    }

private:
    static constexpr uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu,
                              MULT_B = 0x58f38dedu, MIX_MULT_L = 0xca01f9ddu, MIX_MULT_R = 0x4973f715u;
    static uint32_t hashmix(uint32_t value, uint32_t* hc) {
        value ^= *hc;
        *hc *= MULT_A;
        value *= *hc;
        value ^= value >> 16;
        return value;
    }
    static uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t r = MIX_MULT_L * x - MIX_MULT_R * y;
        r ^= r >> 16;
        return r;
    }
    uint32_t pool_[4];
};

// numpy.random.PCG64 with the Generator methods random() and integers()
class Pcg64 {
public:
    explicit Pcg64(uint64_t seed) {
        const std::vector<uint64_t> v = SeedSequence(seed).generate_state64(4);
        const U128 initstate{v[0], v[1]}, initseq{v[2], v[3]};
        state_ = {0, 0};
        inc_ = {(initseq.hi << 1) | (initseq.lo >> 63), (initseq.lo << 1) | 1u};
        step();
        state_ = u128_add(state_, initstate);
        step();
    }
    uint64_t next64() {
        step();
        const uint64_t x = state_.hi ^ state_.lo;
        const unsigned rot = static_cast<unsigned>(state_.hi >> 58);
        return (x >> rot) | (x << ((64 - rot) & 63));
    }
    uint32_t next32() {
        if (has32_) {
            has32_ = false;
            return u32_;
        }
        const uint64_t nx = next64();
        has32_ = true;
        u32_ = static_cast<uint32_t>(nx >> 32);
        return static_cast<uint32_t>(nx & 0xffffffffULL);
    }
    double random() { return static_cast<double>(next64() >> 11) * (1.0 / 9007199254740992.0); }
    // Generator.integers(high) (int64, endpoint=False): Lemire's method
    int64_t integers(int64_t high) {
        const uint64_t rng = static_cast<uint64_t>(high) - 1;
        if (rng == 0) return 0;
        if (rng <= 0xffffffffULL) {
            if (rng == 0xffffffffULL) return static_cast<int64_t>(next32());
            const uint32_t rng_excl = static_cast<uint32_t>(rng) + 1;
            uint64_t m = static_cast<uint64_t>(next32()) * rng_excl;
            uint32_t leftover = static_cast<uint32_t>(m & 0xffffffffULL);
            if (leftover < rng_excl) {
                const uint32_t threshold = (0xffffffffu - static_cast<uint32_t>(rng)) % rng_excl;
                while (leftover < threshold) {
                    m = static_cast<uint64_t>(next32()) * rng_excl;
                    leftover = static_cast<uint32_t>(m & 0xffffffffULL);
                }
            }
            return static_cast<int64_t>(m >> 32);
        }
        // 64-bit Lemire
        const uint64_t rng_excl = rng + 1;
        uint64_t hi, lo;
        mul64(next64(), rng_excl, &hi, &lo);
        if (lo < rng_excl) {
            const uint64_t threshold = (0xffffffffffffffffULL - rng) % rng_excl;
            while (lo < threshold) mul64(next64(), rng_excl, &hi, &lo);
        }
        return static_cast<int64_t>(hi);
    }

private:
    void step() {
        static const U128 MULT{2549297995355413924ULL, 4865540595714422341ULL};
        state_ = u128_add(u128_mul(state_, MULT), inc_);
    }
    U128 state_, inc_;
    bool has32_ = false;
    uint32_t u32_ = 0;
};

// cblas_ddot of OpenBLAS: one thread up to 10,000 elements, otherwise the
// vector is split into n_threads parts of ceil(rest / threads left) elements
// and the partial results are added in order. quick_divide: the table
// division of the LP64 builds (exact for the sizes used here, kept for
// fidelity).
inline uint32_t openblas_quickdivide(uint32_t x, uint32_t y, bool table) {
    static const uint32_t TAB[65] = {
        0x00000000, 0x00000001, 0x80000001, 0x55555556, 0x40000001, 0x33333334, 0x2aaaaaab, 0x24924925,
        0x20000001, 0x1c71c71d, 0x1999999a, 0x1745d175, 0x15555556, 0x13b13b14, 0x12492493, 0x11111112,
        0x10000001, 0x0f0f0f10, 0x0e38e38f, 0x0d79435f, 0x0ccccccd, 0x0c30c30d, 0x0ba2e8bb, 0x0b21642d,
        0x0aaaaaab, 0x0a3d70a4, 0x09d89d8a, 0x097b425f, 0x0924924a, 0x08d3dcb1, 0x08888889, 0x08421085,
        0x08000001, 0x07c1f07d, 0x07878788, 0x07507508, 0x071c71c8, 0x06eb3e46, 0x06bca1b0, 0x06906907,
        0x06666667, 0x063e7064, 0x06186187, 0x05f417d1, 0x05d1745e, 0x05b05b06, 0x0590b217, 0x0572620b,
        0x05555556, 0x0539782a, 0x051eb852, 0x05050506, 0x04ec4ec5, 0x04d4873f, 0x04bda130, 0x04a7904b,
        0x04924925, 0x047dc120, 0x0469ee59, 0x0456c798, 0x04444445, 0x04325c54, 0x04210843, 0x04104105,
        0x04000001};
    if (!table || y > 64) return y == 0 ? x : x / y;
    if (y <= 1) return x;
    return static_cast<uint32_t>((static_cast<uint64_t>(x) * TAB[y]) >> 32);
}

inline double openblas_ddot(const double* x, const double* y, int64_t n, int kernel, int n_threads,
                            bool quick_divide, int tail = 0) {
    if (n <= 10000 || n_threads <= 1) return openblas_dot_compute(x, y, n, kernel, tail);
    std::vector<double> part(n_threads, 0.0);
    int64_t i = n, off = 0;
    int num = 0;
    while (i > 0 && num < n_threads) {
        int64_t width = quick_divide ? static_cast<int64_t>(openblas_quickdivide(
                                           static_cast<uint32_t>(i + n_threads - num - 1),
                                           static_cast<uint32_t>(n_threads - num), true))
                                     : (i + n_threads - num - 1) / (n_threads - num);
        i -= width;
        if (i < 0) width += i;
        part[num] = openblas_dot_compute(x + off, y + off, width, kernel, tail);
        off += width;
        ++num;
    }
    double dot = 0.0;
    for (int t = 0; t < n_threads; ++t) dot = d_add(dot, part[t]);
    return dot;
}

#endif  // !__CUDA_ARCH__

}  // namespace tnx_pt
