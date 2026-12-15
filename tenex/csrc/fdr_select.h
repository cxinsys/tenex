// Benjamini-Hochberg selection of tenex.inference.fdr_select_cpu on z-score
// candidates, shared by the CUDA (native_pipeline) and CPU (te_cpu) versions.
//
// p-values. fdr_select_cpu converts a float32 z-score with
// 1.0 - scipy.stats.norm.cdf(z), which evaluates scipy.special.ndtr on the
// float64 value: the Cephes ndtr of the xsf library of SciPy 1.18.1
// (subprojects/xsf/include/xsf/cephes/ndtr.h and polevl.h), erf and erfc by
// rational approximations and the exponential of erfc from the C library.
// upper_tail_pvalue follows those routines operation by operation, each
// operation rounded once (an intrinsic on the GPU, a plain operation compiled
// without contraction on the CPU). The exponential is a template argument:
// the CPU version calls the exp of the C library, as SciPy does; the CUDA
// version uses tnx_pt::exp_f64 (the exp of the GNU C library 2.28 and later,
// built with or without fused multiply-adds). Over all 2^32 float32 inputs
// the CUDA version with the build of the process equals SciPy bit for bit
// (x86-64, GNU C library with the FMA build of exp).
//
// Selection. With the p-values p of the candidates and m tests, the kept
// candidates are those with p <= p_(k), k the largest rank with
// fl(p_(k) / fl(k / m)) < fdr among the sorted p-values below fdr. k is found
// without sorting all of them: the p-values below fdr are counted in buckets
// of their leading bits (a monotone image of the value), the buckets that
// cannot hold the cutoff are excluded from the counts alone, and only the
// p-values of the few remaining buckets are sorted (bh_bucket_range,
// bh_cutoff). bh_search visits the buckets from the top and gathers at most
// `limit` p-values at a time (the native selection plans it from the memory of
// the device and the host): a bucket of more p-values is counted again in
// 2^kRefineBits finer buckets, so the gathered p-values never exceed that
// limit whatever the p-values are.
//
// The routines follow xsf of SciPy 1.18.1 (BSD-3-Clause, Copyright (c) 2024,
// SciPy), whose cephes files derive from the Cephes Math Library (BSD-3-Clause
// with permission of the author; Copyright 1984, 1995, 2000 by Stephen L.
// Moshier). License texts: third_party/scipy/xsf_LICENSE,
// third_party/scipy/cephes_LICENSE and THIRD_PARTY_NOTICES (entry 8, SciPy).
// The exp port tnx_pt::exp_f64 is that of Arm Optimized Routines (entry 1).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "pseudotime_common.h"

namespace tnx_fdr {

using tnx_pt::d_add;
using tnx_pt::d_div;
using tnx_pt::d_mul;
using tnx_pt::d_sub;

// The exponential of the C library of the process (CPU version).
struct LibraryExp {
    double operator()(double x) const { return std::exp(x); }
};

#if defined(__CUDACC__)
// tnx_pt::exp_f64 with the build of the process (CUDA version).
struct PortExp {
    bool fused;
    __device__ __forceinline__ double operator()(double x) const { return tnx_pt::exp_f64(x, fused); }
};
#endif

// Coefficients of the rational approximations (ndtr.h: P, Q, R, S, T, U; the
// leading 1 of Q, S and U is implicit, as in p1evl).
struct CoefP {
    PT_HD double operator()(int i) const {
        switch (i) {
            case 0: return 2.46196981473530512524E-10;
            case 1: return 5.64189564831068821977E-1;
            case 2: return 7.46321056442269912687E0;
            case 3: return 4.86371970985681366614E1;
            case 4: return 1.96520832956077098242E2;
            case 5: return 5.26445194995477358631E2;
            case 6: return 9.34528527171957607540E2;
            case 7: return 1.02755188689515710272E3;
            default: return 5.57535335369399327526E2;
        }
    }
};
struct CoefQ {
    PT_HD double operator()(int i) const {
        switch (i) {
            case 0: return 1.32281951154744992508E1;
            case 1: return 8.67072140885989742329E1;
            case 2: return 3.54937778887819891062E2;
            case 3: return 9.75708501743205489753E2;
            case 4: return 1.82390916687909736289E3;
            case 5: return 2.24633760818710981792E3;
            case 6: return 1.65666309194161350182E3;
            default: return 5.57535340817727675546E2;
        }
    }
};
struct CoefR {
    PT_HD double operator()(int i) const {
        switch (i) {
            case 0: return 5.64189583547755073984E-1;
            case 1: return 1.27536670759978104416E0;
            case 2: return 5.01905042251180477414E0;
            case 3: return 6.16021097993053585195E0;
            case 4: return 7.40974269950448939160E0;
            default: return 2.97886665372100240670E0;
        }
    }
};
struct CoefS {
    PT_HD double operator()(int i) const {
        switch (i) {
            case 0: return 2.26052863220117276590E0;
            case 1: return 9.39603524938001434673E0;
            case 2: return 1.20489539808096656605E1;
            case 3: return 1.70814450747565897222E1;
            case 4: return 9.60896809063285878198E0;
            default: return 3.36907645100081516050E0;
        }
    }
};
struct CoefT {
    PT_HD double operator()(int i) const {
        switch (i) {
            case 0: return 9.60497373987051638749E0;
            case 1: return 9.00260197203842689217E1;
            case 2: return 2.23200534594684319226E3;
            case 3: return 7.00332514112805075473E3;
            default: return 5.55923013010394962768E4;
        }
    }
};
struct CoefU {
    PT_HD double operator()(int i) const {
        switch (i) {
            case 0: return 3.35617141647503099647E1;
            case 1: return 5.21357949780152679795E2;
            case 2: return 4.59432382970980127987E3;
            case 3: return 2.26290000613890934246E4;
            default: return 4.92673942608635921086E4;
        }
    }
};

// polevl(x, coef, N): coef[0] x^N + ... + coef[N] by Horner's rule.
template <int N, class Coef>
PT_HD double polevl(double x, Coef coef) {
    double ans = coef(0);
#pragma unroll
    for (int i = 1; i <= N; ++i) ans = d_add(d_mul(ans, x), coef(i));
    return ans;
}

// p1evl(x, coef, N): x^N + coef[0] x^(N-1) + ... + coef[N-1].
template <int N, class Coef>
PT_HD double p1evl(double x, Coef coef) {
    double ans = d_add(x, coef(0));
#pragma unroll
    for (int i = 1; i < N; ++i) ans = d_add(d_mul(ans, x), coef(i));
    return ans;
}

// log(DBL_MAX) of xsf/cephes/const.h (MAXLOG).
constexpr double kMaxLog = 7.097827128933839730962063185871E2;

// erfc(a) for |a| >= 1, the only branch of erfc that ndtr reaches.
template <class Exp>
PT_HD double erfc_tail(double a, Exp exp_fn) {
    const double x = a < 0.0 ? -a : a;
    double z = d_mul(-a, a);
    if (z < -kMaxLog) return a < 0.0 ? 2.0 : 0.0;
    z = exp_fn(z);
    double p;
    double q;
    if (x < 8.0) {
        p = polevl<8>(x, CoefP{});
        q = p1evl<8>(x, CoefQ{});
    } else {
        p = polevl<5>(x, CoefR{});
        q = p1evl<6>(x, CoefS{});
    }
    double y = d_div(d_mul(z, p), q);
    if (a < 0.0) y = d_sub(2.0, y);
    if (y != 0.0) return y;
    return a < 0.0 ? 2.0 : 0.0;
}

// erf(x) for |x| < 1, the only branch of erf that ndtr reaches (-erf(-x) for x < 0).
PT_HD double erf_small(double x) {
    const bool negative = x < 0.0;
    const double v = negative ? -x : x;
    const double z = d_mul(v, v);
    const double y = d_div(d_mul(v, polevl<4>(z, CoefT{})), p1evl<5>(z, CoefU{}));
    return negative ? -y : y;
}

// ndtr(a) of xsf/cephes/ndtr.h (NaN for NaN).
template <class Exp>
PT_HD double ndtr(double a, Exp exp_fn) {
    if (a != a) return tnx_pt::u64_as_f64(0x7ff8000000000000ULL);
    const double x = d_mul(a, 0.70710678118654752440);    // M_SQRT1_2
    const double z = x < 0.0 ? -x : x;
    if (z < 1.0) return d_add(0.5, d_mul(0.5, erf_small(x)));
    double y = d_mul(0.5, erfc_tail(z, exp_fn));
    if (x > 0.0) y = d_sub(1.0, y);
    return y;
}

// 1.0 - scipy.stats.norm.cdf(z) for a float32 z.
template <class Exp>
PT_HD double upper_tail_pvalue(float z, Exp exp_fn) {
    return d_sub(1.0, ndtr(static_cast<double>(z), exp_fn));
}

// ---------------------------------------------------------------------------
// Benjamini-Hochberg cutoff from bucket counts (host)
// ---------------------------------------------------------------------------

// Buckets of the p-values below fdr: the leading 20 bits of the float64 value
// (sign, exponent and 8 mantissa bits), an order-preserving image of a
// non-negative value. A p-value of the candidates is 1.0 - ndtr(z) >= +0.0.
constexpr int kBucketShift = 44;

inline uint64_t double_bits(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline double bits_double(uint64_t bits) {
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Number of buckets that the p-values below fdr (fdr > 0) can occupy.
inline int64_t bh_bucket_count(double fdr) {
    return static_cast<int64_t>(double_bits(fdr) >> kBucketShift) + 1;
}

// fl(fl(k / m)) as numpy computes ecdffactor: np.arange(1, K + 1) / float(m).
inline double bh_rank_factor(int64_t k, int64_t m) {
    const volatile double ratio = static_cast<double>(k) / static_cast<double>(m);
    return ratio;
}

// The buckets [first, last] whose p-values are sorted to find the cutoff, and
// the number of p-values below fdr in buckets before `first` (`below`).
// With counts c_b and cumulative counts C_b (p-values in buckets before b):
//   - bucket b cannot hold the cutoff when fl(lo_b / fl((C_b + c_b) / m)) >=
//     fdr, lo_b the smallest value of the bucket: every p-value v of the
//     bucket has v >= lo_b and rank k <= C_b + c_b, so fl(v / fl(k / m)) is
//     at least that bound (rounding is monotone). `last` is the highest
//     occupied bucket that is not excluded (none: no cutoff).
//   - every p-value of bucket b passes when fl(hi_b / fl((C_b + 1) / m)) <
//     fdr, hi_b the first value above the bucket. `first` is the highest
//     occupied bucket at or below `last` for which this holds (else the
//     lowest occupied bucket): the cutoff is then in [first, last].
struct BhRange {
    bool any = false;
    int64_t first = 0;
    int64_t last = 0;
    int64_t below = 0;
    int64_t count = 0;    // p-values in [first, last]
};

inline BhRange bh_bucket_range(const std::vector<uint64_t>& counts, int64_t m, double fdr) {
    BhRange range;
    const int64_t n_buckets = static_cast<int64_t>(counts.size());
    std::vector<int64_t> before(static_cast<size_t>(n_buckets) + 1, 0);
    for (int64_t b = 0; b < n_buckets; ++b) before[b + 1] = before[b] + static_cast<int64_t>(counts[b]);
    int64_t last = -1;
    for (int64_t b = n_buckets - 1; b >= 0; --b) {
        if (counts[b] == 0) continue;
        const double lo = bits_double(static_cast<uint64_t>(b) << kBucketShift);
        const volatile double bound = lo / bh_rank_factor(before[b + 1], m);
        if (bound >= fdr) continue;
        last = b;
        break;
    }
    if (last < 0) return range;
    int64_t first = last;
    for (int64_t b = last; b >= 0; --b) {
        if (counts[b] == 0) continue;
        first = b;
        const double hi = bits_double(static_cast<uint64_t>(b + 1) << kBucketShift);
        const volatile double bound = hi / bh_rank_factor(before[b] + 1, m);
        if (bound < fdr) break;
    }
    range.any = true;
    range.first = first;
    range.last = last;
    range.below = before[first];
    range.count = before[last + 1] - before[first];
    return range;
}

// The cutoff p_(k) from the sorted p-values of the buckets [first, last]
// (rank of values[j] = below + j + 1): the largest rank with
// fl(p_(k) / fl(k / m)) < fdr. Returns false when no rank qualifies.
inline bool bh_cutoff(std::vector<double>& values, int64_t below, int64_t m, double fdr, double& cutoff,
                      int64_t& rank) {
    std::sort(values.begin(), values.end());
    for (int64_t j = static_cast<int64_t>(values.size()) - 1; j >= 0; --j) {
        const int64_t k = below + j + 1;
        const volatile double ratio = values[static_cast<size_t>(j)] / bh_rank_factor(k, m);
        if (ratio < fdr) {
            cutoff = values[static_cast<size_t>(j)];
            rank = k;
            return true;
        }
    }
    return false;
}

// The number of p-values that bh_search gathers and sorts at a time when its caller gives no limit (32 MiB of
// float64), and the bits by which it splits a bucket of more p-values.
constexpr int64_t kGatherLimit = int64_t{1} << 22;
constexpr int kRefineBits = 20;

// bh_search among the p-values below fdr whose bits lie in the buckets [lo + b 2^shift, lo + (b + 1) 2^shift) with
// the counts `counts` (`below`: the p-values below fdr under lo). The buckets are visited from the top:
//   - a bucket is passed over when fl(v_b / fl(r_b / m)) >= fdr for its smallest value v_b and the largest rank
//     r_b of its p-values (as in bh_bucket_range, no rank of it can be the cutoff);
//   - a bucket of one bit pattern (shift 0) holds one value, whose largest rank is the cutoff when it is not
//     passed over;
//   - a bucket of more than `limit` p-values is counted again in 2^refine_bits finer buckets (histogram(lo, hi, shift,
//     counts): the p-values below fdr with bits in [lo, hi), by (bits - lo) >> shift) and searched the same way;
//   - otherwise the p-values of the bucket and of the buckets below it, at most `limit` and down to the first
//     occupied bucket whose p-values all pass (as `first` of bh_bucket_range), are gathered (gather(lo, hi,
//     count, values)) and sorted, and bh_cutoff finds the largest rank among them.
// The cutoff is the largest qualifying rank among the buckets visited first, so it is that of bh_cutoff on every
// p-value below fdr, whatever `refine_bits` (1 to kRefineBits) is. `gathered` adds the number of gathered p-values and
// `largest` keeps the largest gather.
template <class Histogram, class Gather>
bool bh_search_window(Histogram& histogram, Gather& gather, uint64_t lo, int shift,
                      const std::vector<uint64_t>& counts, int64_t below, int64_t m, double fdr, int64_t limit,
                      double& cutoff, int64_t& rank, int64_t& gathered, int64_t& largest,
                      int refine_bits = kRefineBits) {
    const int64_t n_buckets = static_cast<int64_t>(counts.size());
    std::vector<int64_t> before(static_cast<size_t>(n_buckets) + 1, below);
    for (int64_t b = 0; b < n_buckets; ++b) before[b + 1] = before[b] + static_cast<int64_t>(counts[b]);
    const auto edge = [&](int64_t b) { return bits_double(lo + (static_cast<uint64_t>(b) << shift)); };
    const auto passed_over = [&](int64_t b) {
        const volatile double bound = edge(b) / bh_rank_factor(before[b + 1], m);
        return bound >= fdr;
    };
    const auto all_pass = [&](int64_t b) {
        if (counts[b] == 0) return false;
        const volatile double bound = edge(b + 1) / bh_rank_factor(before[b] + 1, m);
        return bound < fdr;
    };
    int64_t b = n_buckets - 1;
    while (b >= 0) {
        if (counts[b] == 0 || passed_over(b)) {
            --b;
            continue;
        }
        if (shift == 0) {
            cutoff = edge(b);
            rank = before[b + 1];
            return true;
        }
        if (static_cast<int64_t>(counts[b]) > limit) {
            const int sub = shift > refine_bits ? shift - refine_bits : 0;
            const uint64_t start = lo + (static_cast<uint64_t>(b) << shift);
            std::vector<uint64_t> sub_counts;
            histogram(start, start + (uint64_t{1} << shift), sub, sub_counts);
            if (bh_search_window(histogram, gather, start, sub, sub_counts, before[b], m, fdr, limit, cutoff, rank,
                                 gathered, largest, refine_bits)) {
                return true;
            }
            --b;
            continue;
        }
        int64_t g = b;
        while (g > 0 && !all_pass(g) && before[b + 1] - before[g - 1] <= limit) --g;
        std::vector<double> values;
        gather(lo + (static_cast<uint64_t>(g) << shift), lo + (static_cast<uint64_t>(b + 1) << shift),
               before[b + 1] - before[g], values);
        gathered += static_cast<int64_t>(values.size());
        largest = std::max(largest, static_cast<int64_t>(values.size()));
        if (bh_cutoff(values, before[g], m, fdr, cutoff, rank)) return true;
        b = g - 1;
    }
    return false;
}

// The cutoff p_(k) and its rank k of the Benjamini-Hochberg step from the counts of bh_bucket_count(fdr) buckets of
// the leading bits (kBucketShift) of the p-values below fdr, with at most `limit` p-values gathered at a time
// (kGatherLimit when `limit` is not positive, see bh_search_window), and finer counts of 2^refine_bits buckets.
// Returns false when no rank qualifies.
template <class Histogram, class Gather>
bool bh_search(Histogram& histogram, Gather& gather, const std::vector<uint64_t>& counts, int64_t m, double fdr,
               int64_t limit, double& cutoff, int64_t& rank, int64_t& gathered, int64_t& largest,
               int refine_bits = kRefineBits) {
    return bh_search_window(histogram, gather, 0, kBucketShift, counts, 0, m, fdr, limit > 0 ? limit : kGatherLimit,
                            cutoff, rank, gathered, largest, std::max(1, std::min(refine_bits, kRefineBits)));
}

}  // namespace tnx_fdr
