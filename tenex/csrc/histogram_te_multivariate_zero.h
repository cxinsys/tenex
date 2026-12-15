// Exact zero coefficients of the summaries of mHTE (host code shared by the CPU and CUDA paths).
//
// The design columns enter the regression as 63-bit integers (m = rint(x 2^(63 - e)) for a column of scale exponent
// e), and the Gram matrix, the cross products with the current and the future values of each target, and the target
// moments are exact integer sums before their single rounding. So every coefficient of xhat and yhat has an exact
// rational value on those integers, and a coefficient is exactly 0 or it is not. The float factorization gives an
// exact zero as a residue of about 1e-17, and on rows whose other terms vanish that residue alone decides the bin
// (two time points: z(t + 1) = -z(t) exactly). This test finds the exact zeros; the summaries then use 0 for them, and
// the float coefficients elsewhere.
//
// For a target with kept columns K (the drop rule of the float factorization), G the exact integer Gram matrix of the
// columns in K ([y_g(t), TFs, PCs, 1]), b the products with the future level, H = G^-1 and beta = H b, a source TF at
// column a has a_c = H_ca / H_aa (the column scales cancel), and for c in K, c != a:
//   u_c = -a_c                 is 0  <=>  N_u = adj(G)_ca = 0,
//   v_c = beta_c - beta_a a_c  is 0  <=>  N_v = (adj(G) b)_c adj(G)_aa - (adj(G) b)_a adj(G)_ca = 0,
// and in the change form v_0 = beta_0 - beta_a a_0 - 1 is 0 <=> ((adj(G) b)_0 - det G) adj(G)_aa - (adj(G) b)_a
// adj(G)_0a = 0. N_u and N_v are integers. Modulo a prime P that divides neither det G nor adj(G)_aa, N / det^2 is
// computed exactly in the field of P from H and beta (Gauss-Jordan, or for the Gram of the design factored once for
// the call: the drop of the target's own TF and the border of y_g(t) by Schur complements), so a nonzero residue
// proves N != 0. A zero residue modulo two primes (just below 2^62) makes the coefficient a candidate, and a candidate
// is 0 only when N = 0 modulo enough primes that their product exceeds the Hadamard bound of |N|:
//   |adj(G)_ij| <= prod_l |G_l|, |(adj(G) b)_c| <= |b| prod_l |G_l| (|G_l| the Euclidean norm of column l of G), so
//   |N| < (2 |b| + 1) (prod_l |G_l|)^2,
// and at most (log2 |det G| + log2 |adj(G)_aa|) / 61 primes above 2^61 divide det G or adj(G)_aa. Every decision is
// exact (no probability is involved); the cost of the bound is paid only for candidates, that is, for exact zeros.
#pragma once

#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

#include "histogram_te_canonical.h"
#include "histogram_te_host_fpu.h"
#include "histogram_te_multivariate_common.h"

namespace histogram_te {
namespace zero {

constexpr unsigned char kZeroU = 1, kZeroV = 2;   // bits of a mask entry: u_c (xhat) and v_c (yhat) are exactly 0
constexpr int kFilterPrimes = 2;
constexpr int kMostRemoved = 8;   // the design columns that the fast path drops for one target (more: Gauss-Jordan)
constexpr int kMostSupport = 8;   // the support of a float coefficient vector that a certificate takes (more: none)

// Montgomery arithmetic modulo an odd n < 2^62 (values in [0, n), in Montgomery form x 2^64 mod n). The products are
// 128-bit values as two 64-bit halves (canonical::mul64), and no step divides a 128-bit value, so the code is the same
// on every compiler.
struct Modulus {
    uint64_t n = 0, inv = 0, r2 = 0, one = 0, two64 = 0, two128 = 0;
    explicit Modulus(uint64_t modulus = 3) : n(modulus) {
        uint64_t x = 1;                                    // n^-1 mod 2^64 by Newton steps
        for (int i = 0; i < 7; ++i) x *= 2 - n * x;
        inv = 0 - x;
        const uint64_t r1 = (0 - n) % n;                   // 2^64 mod n = (2^64 - n) mod n
        uint64_t r = r1;                                   // 2^128 mod n: r1 doubled 64 times (2 r < 2 n < 2^63)
        for (int i = 0; i < 64; ++i) r = add(r, r);
        r2 = r;
        one = r1;
        two64 = mul(r1, r2);                                 // 2^64 in Montgomery form
        two128 = mul(r2, r2);                                // 2^128 in Montgomery form
    }
    // t 2^-64 mod n for t = hi 2^64 + lo < n^2: with m = lo inv mod 2^64, t + m n = 0 mod 2^64, (t + m n) / 2^64 < 2 n
    uint64_t reduce(uint64_t hi, uint64_t lo) const {
        uint64_t mh = 0, ml = 0;
        canonical::mul64(lo * inv, n, mh, ml);
        const uint64_t carry = lo + ml < lo ? 1u : 0u;
        const uint64_t r = hi + mh + carry;
        return r >= n ? r - n : r;
    }
    uint64_t mul(uint64_t a, uint64_t b) const {
        uint64_t hi = 0, lo = 0;
        canonical::mul64(a, b, hi, lo);
        return reduce(hi, lo);
    }
    uint64_t add(uint64_t a, uint64_t b) const {
        const uint64_t s = a + b;
        return s >= n ? s - n : s;
    }
    uint64_t sub(uint64_t a, uint64_t b) const { return a >= b ? a - b : a + n - b; }
    uint64_t of(uint64_t a) const { return mul(a % n, r2); }
    uint64_t inverse(uint64_t a) const {                     // a^(n - 2), a != 0
        uint64_t result = one, base = a, e = n - 2;
        while (e) {
            if (e & 1) result = mul(result, base);
            base = mul(base, base);
            e >>= 1;
        }
        return result;
    }
    // a 192-bit two's complement integer
    uint64_t of(const Wide& x) const {
        const bool negative = (x.w[2] >> 63) != 0;
        uint64_t m[3] = {x.w[0], x.w[1], x.w[2]};
        if (negative) {
            uint64_t carry = 1;
            for (int i = 0; i < 3; ++i) {
                const uint64_t v = ~m[i] + carry;
                carry = (carry && v == 0) ? 1ull : 0ull;
                m[i] = v;
            }
        }
        const uint64_t value = add(of(m[0]), add(mul(of(m[1]), two64), mul(of(m[2]), two128)));
        return negative ? sub(0, value) : value;
    }
};

// a b mod n for any n > 0: the 128-bit product hi 2^64 + lo (hi < n), then its remainder by 64 steps of shift and
// subtract (each step keeps the remainder below n; a carry out of bit 63 means a value of at least 2^64 > n)
inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t n) {
    uint64_t hi = 0, lo = 0;
    canonical::mul64(a % n, b % n, hi, lo);
    uint64_t r = hi;
    for (int i = 63; i >= 0; --i) {
        const uint64_t carry = r >> 63;
        r = (r << 1) | ((lo >> i) & 1u);
        if (carry || r >= n) r -= n;
    }
    return r;
}
inline uint64_t power_mod(uint64_t a, uint64_t e, uint64_t n) {
    uint64_t result = 1 % n, base = a % n;
    while (e) {
        if (e & 1) result = mul_mod(result, base, n);
        base = mul_mod(base, base, n);
        e >>= 1;
    }
    return result;
}
// Miller-Rabin with the first 12 prime bases: exact for every n < 2^64
inline bool is_prime(uint64_t n) {
    if (n < 2) return false;
    static const uint64_t bases[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t b : bases)
        if (n % b == 0) return n == b;
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        ++s;
    }
    for (uint64_t b : bases) {
        uint64_t x = power_mod(b, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s && composite; ++r) {
            x = mul_mod(x, x, n);
            composite = x != n - 1;
        }
        if (composite) return false;
    }
    return true;
}
// the primes below 2^62 in descending order: the first `count` (each above 2^61)
inline std::vector<Modulus> primes(size_t count) {
    static std::mutex mutex;
    static std::vector<Modulus> list;
    static uint64_t next = (uint64_t(1) << 62) - 1;
    const std::lock_guard<std::mutex> lock(mutex);
    while (list.size() < count) {
        if (is_prime(next)) list.emplace_back(next);
        next -= 2;
    }
    return std::vector<Modulus>(list.begin(), list.begin() + count);
}

// The exact integer data of a target: the Gram matrix of the design (q x q, column c at c q), the products of the
// design with the current and the future values of the target (q each) and its two moments (current x current,
// current x future).
struct Target {
    const Wide* gram;
    const Wide* own;
    const Wide* future;
    const Wide* moments;
};

// One solution modulo a prime of a target: beta (p) and the elements H(c, a) of the inverse that the tests need.
// The fast path holds no q^2 copy: M' = M - X M_R. (X = M_.R M_RR^-1 for the design columns R that the target drops
// from the common set, usually only its own TF), then the border B of the target's kept columns outside the common set
// (y_g(t), and design columns that its own factor keeps although the design factor drops them) as a Schur complement:
// W = M' G_.B (n x |B|), S = G_BB - G_B. W, and H = [M' + W S^-1 W', -W S^-1; -S^-1 W', S^-1]. The Gauss-Jordan path
// (when the fast path is singular modulo the prime) reads H from the shared buffer of the test.
struct Solution {
    bool valid = false;
    std::vector<uint64_t> beta;            // p
    bool fast = false;
    std::vector<int> removed;              // R, positions in the common set
    std::vector<uint64_t> x;               // X (n x r)
    int border = 0;                        // |B|
    std::vector<int> border_of;            // the position in B of each column (p; -1 for the others)
    std::vector<uint64_t> w, ws, s_inverse;  // W and W S^-1 (n x |B|), S^-1 (|B| x |B|)
    const uint64_t* h = nullptr;           // Gauss-Jordan: H over the kept columns (n x n)
    std::vector<int> index;                // Gauss-Jordan: the position in K of each column (p)
    int n = 0;
};

// The float input of one source of a tile: the support of its xhat coefficients u (more than kMostSupport columns:
// large) and the values of u there.
struct SourceSupport {
    bool large = true;
    std::vector<int> cols;
    std::vector<double> vals;
};
// The decision for one source: exact (every kept coefficient of u, or of v, that is not listed is exactly 0; the
// listed columns, at most kMostSupport for u and 2 kMostSupport + 1 for v, with their values, NaN where the float
// value stays) or not (the exact zeros of the Hadamard confirmation as a mask of p bits, empty without any).
struct Decision {
    bool u_exact = false, v_exact = false;
    std::vector<int> u_cols, v_cols;
    std::vector<double> u_vals, v_vals;
    std::vector<uint8_t> u_zero, v_zero;
};
// the most listed columns of a decision (u and v)
constexpr int kMostListed = 3 * kMostSupport + 1;
// An exact rational vector on a support (a certificate): numerators N_c and the denominator D modulo the first m
// primes (valid where D is not 0 modulo the prime), with log2 bounds of |N_c| and |D|.
struct Exact {
    bool ok = false;
    int m = 0, p = 0;
    const Modulus* moduli = nullptr;       // the first m primes (the list of the decision)
    std::vector<uint64_t> den, num;        // den[i], num[i p + c]
    std::vector<char> valid;
    double log_num = 0.0, log_den = 0.0;
};
// A rational N / D modulo the same primes (one coefficient of xhat or yhat)
struct Combined {
    const Modulus* moduli = nullptr;
    std::vector<uint64_t> n, d;
    std::vector<char> valid;
    double log_n = 0.0, log_d = 0.0;
};

// The host memory of one decision of an exact relation of the flags (ZeroTest::relation, design_exact and
// target_exact on one thread): the kept set, the support and its states (q each), the residues of the relation
// coefficients (q), the elimination of a support of at most kMostSupport columns and its prime table (at most 64
// primes: 2^61 each against bounds below 2^(9 x 195) and 2^(8 x 195)).
inline size_t relation_bytes(int q) {
    return size_t(q) * (2 * sizeof(int) + 2 + 2 * sizeof(uint64_t)) +
           size_t(kMostSupport) * (kMostSupport + 2) * sizeof(uint64_t) + 64 * sizeof(Modulus);
}

class ZeroTest {
  public:
    // keep_c (q): the design columns that the design factor keeps (the common set of the fast path)
    ZeroTest(int q, int k, const Wide* gram, const int* keep_c)
        : q_(q), k_(k), gram_(gram), filter_(primes(kFilterPrimes)) {
        for (int j = 0; j < q; ++j)
            if (keep_c[j]) common_.push_back(j);
        common_index_.assign(q, -1);
        for (size_t i = 0; i < common_.size(); ++i) common_index_[common_[i]] = int(i);
        const int n = int(common_.size());
        inverse_.resize(filter_.size());
        inverse_valid_.assign(filter_.size(), 0);
        for (size_t f = 0; f < filter_.size(); ++f) {
            const Modulus& P = filter_[f];
            std::vector<uint64_t> a(size_t(n) * n);
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c) a[size_t(r) * n + c] = P.of(gram[int64_t(common_[c]) * q + common_[r]]);
            std::vector<uint64_t> inv;
            if (invert(P, a, n, inv)) {
                inverse_[f] = std::move(inv);
                inverse_valid_[f] = 1;
            }
        }
        slow_a_.resize(size_t(q + 1) * (q + 1));
        slow_h_.resize(size_t(q + 1) * (q + 1));
    }

    // The exact zeros, and the exact short dyadic values, of the coefficients of the sources s0 .. s0 + count - 1 of a
    // target: one Decision for each source (supports[l]: the support of its float xhat coefficients u and their
    // values; beta_f: the float fit). keep (p) and flags (k) from the float solve. An exact zero becomes +0.0; a
    // coefficient whose exact value is a dyadic number of at most 31 significant bits (1, -1, 0.5, ...) becomes that
    // value; every other coefficient keeps its float value.
    void decide(const Target& t, const int* keep, const unsigned char* flags, bool change, int s0, int count,
                const double* beta_f, const SourceSupport* supports, Decision* out) const {
        const int p = q_ + 1;
        for (int l = 0; l < count; ++l) out[l] = Decision();
        std::vector<int> sources;                                  // local indices of the scored sources
        for (int l = 0; l < count; ++l)
            if (flags[s0 + l] == kScored) sources.push_back(l);
        if (sources.empty()) return;
        Tests T{s0, count, std::vector<unsigned char>(size_t(count) * p, 1),
                std::vector<unsigned char>(size_t(count) * p, 1)};
        for (int l : sources)
            for (int c = 0; c < p; ++c)
                if (keep[c] && c != 1 + s0 + l) T.u[size_t(l) * p + c] = T.v[size_t(l) * p + c] = 0;
        // the filter: a nonzero residue proves a nonzero coefficient
        for (size_t f = 0; f < filter_.size(); ++f) {
            const Solution S = solve_fast(f, t, keep);
            if (S.valid) apply(filter_[f], S, sources, keep, change, T, nullptr, nullptr);
            else solve_and_apply(filter_[f], t, keep, sources, change, T, nullptr, nullptr);
        }
        // certificates: the exact coefficients on the supports of the float ones (small supports only)
        std::vector<int> K;
        for (int c = 0; c < p; ++c)
            if (keep[c]) K.push_back(c);
        const std::vector<int> beta_support = support_of(beta_f, 1, K, -1);
        const bool beta_small = int(beta_support.size()) <= kMostSupport;
        int s_max = 0;
        bool any = beta_small;
        std::vector<char> columns(p, 0);
        for (int c : beta_support) columns[c] = 1;
        for (int l : sources) {
            if (supports[l].large) continue;
            any = true;
            s_max = std::max(s_max, int(supports[l].cols.size()));
            columns[1 + s0 + l] = 1;
            for (int c : supports[l].cols) columns[c] = 1;
        }
        if (any) {
            // the unit: log2 of the largest magnitude among the elements the certificates use, plus 3 bits
            double unit = 0.0;
            for (int r : K) {
                unit = std::max(unit, log2_bound(b_wide(t, r)));
                for (int c = 0; c < p; ++c)
                    if (columns[c] && keep[c]) unit = std::max(unit, log2_bound(g_wide(t, r, c)));
            }
            unit += 3.0;
            const int sb = beta_small ? int(beta_support.size()) : 0;
            const int m = int(std::ceil(((sb + s_max + 1) * unit + 240.0) / 61.0)) +
                          int(std::ceil((sb + s_max) * unit / 61.0)) + 2;
            const std::vector<Modulus> list = primes(size_t(m));      // one copy of the table for the target
            const Exact beta = beta_small ? certify(t, K, -1, beta_support, unit, list) : Exact();
            std::vector<char> listed(p, 0);
            for (int l : sources) {
                const int at = 1 + s0 + l;
                const SourceSupport& support = supports[l];
                Decision& d = out[l];
                Exact theta;
                if (!support.large) theta = certify(t, K, at, support.cols, unit, list);
                std::vector<double> u_f(p, 0.0);                   // the float u on the support (0 elsewhere)
                for (size_t j = 0; j < support.cols.size(); ++j) u_f[support.cols[j]] = support.vals[j];
                // u_c = theta_c (the coefficient of d_c in the prediction of the source): exactly 0 off the support
                if (theta.ok) {
                    d.u_exact = true;
                    for (int c : K)
                        if (c != at) T.u[size_t(l) * p + c] = 2;
                    for (int c : support.cols) {
                        double value = u_f[c];
                        const int state = settle(single(theta, c, false), value);
                        if (state) T.u[size_t(l) * p + c] = static_cast<unsigned char>(state == 2 ? 2 : 1);
                        d.u_cols.push_back(c);
                        d.u_vals.push_back(state == 2 ? 0.0 : state == 3 ? value : std::nan(""));
                    }
                }
                // v_c = beta_c - beta_at a_c (- 1 at c = 0 in the change form) = beta_c + beta_at theta_c - [c = 0]:
                // exactly 0 off the supports of beta and theta (and column 0 of the change form)
                if (!beta.ok) continue;
                double probe = 0.0;
                const bool beta_at_zero = settle(single(beta, at, false), probe) == 2;
                if (!beta_at_zero && !theta.ok) continue;
                d.v_exact = true;
                std::fill(listed.begin(), listed.end(), 0);
                for (int c : beta_support) listed[c] = 1;
                if (!beta_at_zero)
                    for (int c : support.cols) listed[c] = 1;
                if (change && keep[0]) listed[0] = 1;
                for (int c : K) {
                    if (c == at) continue;
                    if (!listed[c]) {
                        T.v[size_t(l) * p + c] = 2;
                        continue;
                    }
                    // the float value as the count passes form it (fma(-b, a_c, beta_c), less 1 at c = 0), from the
                    // float fit and u (a_c = -u_c; 0 off the support, where theta_c is exactly 0)
                    double value = std::fma(-beta_f[at], -u_f[c], beta_f[c]);
                    if (change && c == 0) value = value - 1.0;
                    const int state = settle(combine(beta, theta, c, at, beta_at_zero, change && c == 0), value);
                    if (state) T.v[size_t(l) * p + c] = static_cast<unsigned char>(state == 2 ? 2 : 1);
                    d.v_cols.push_back(c);
                    d.v_vals.push_back(state == 2 ? 0.0 : state == 3 ? value : std::nan(""));
                }
            }
        }
        bool undecided = false;
        for (int l : sources)
            for (int c = 0; c < p && !undecided; ++c)
                undecided = T.u[size_t(l) * p + c] == 0 || T.v[size_t(l) * p + c] == 0;
        if (!undecided) return;
        confirm(t, keep, change, sources, T);
        // the exact zeros of the sources without certificates, as masks
        for (int l : sources) {
            Decision& d = out[l];
            for (int c = 0; c < p; ++c)
                for (int side = 0; side < 2; ++side) {
                    if ((side == 0 ? d.u_exact : d.v_exact) || (side == 0 ? T.u : T.v)[size_t(l) * p + c] != 2) continue;
                    std::vector<uint8_t>& mask = side == 0 ? d.u_zero : d.v_zero;
                    if (mask.empty()) mask.assign(size_t(p + 7) / 8, 0);
                    mask[size_t(c) / 8] = static_cast<uint8_t>(mask[size_t(c) / 8] | (1u << (c % 8)));
                }
        }
    }

    // The support of the float xhat coefficients of the source at (column at of u with `stride`) over the kept columns:
    // the columns above 2^-30 of the largest magnitude (an exact zero of the float solve is about 1e-17 of it), large
    // above kMostSupport columns. The count kernel of the CUDA path forms the same support (hte_supports).
    static SourceSupport support_from(const double* u, int64_t stride, const int* keep, int p, int at) {
        SourceSupport support;
        double top = 0.0;
        for (int c = 0; c < p; ++c)
            if (keep[c] && c != at) top = std::max(top, std::fabs(u[int64_t(c) * stride]));
        support.large = false;
        if (!(top > 0.0) || !std::isfinite(top)) return support;
        for (int c = 0; c < p; ++c) {
            if (!keep[c] || c == at || !(std::fabs(u[int64_t(c) * stride]) > std::ldexp(top, -30))) continue;
            if (int(support.cols.size()) == kMostSupport) {
                support.large = true;
                support.cols.clear();
                support.vals.clear();
                return support;
            }
            support.cols.push_back(c);
            support.vals.push_back(u[int64_t(c) * stride]);
        }
        return support;
    }
    // A decision applied to the coefficients of the source at (columns of u and v with `stride`; kept columns only): a
    // coefficient that it fixes takes its exact zero or value, the others keep their values (NaN in v: not decided)
    static void apply_decision(const Decision& d, const int* keep, int p, int at, double* u, double* v, int64_t stride) {
        for (int c = 0; c < p; ++c) {
            if (!keep[c] || c == at) continue;
            for (int side = 0; side < 2; ++side) {
                const bool exact = side == 0 ? d.u_exact : d.v_exact;
                const std::vector<int>& cols = side == 0 ? d.u_cols : d.v_cols;
                const std::vector<double>& vals = side == 0 ? d.u_vals : d.v_vals;
                double& x = (side == 0 ? u : v)[int64_t(c) * stride];
                const std::vector<uint8_t>& mask = side == 0 ? d.u_zero : d.v_zero;
                const auto found = std::find(cols.begin(), cols.end(), c);
                if (found == cols.end()) {
                    if (exact || (!mask.empty() && ((mask[size_t(c) / 8] >> (c % 8)) & 1u))) x = 0.0;
                } else if (!std::isnan(vals[size_t(found - cols.begin())])) {
                    x = vals[size_t(found - cols.begin())];
                }
            }
        }
    }
    // the CPU path: decide on the float coefficients of the tile (u and v, p rows of `stride` columns) and apply
    void target(const Target& t, const int* keep, const unsigned char* flags, bool change, int s0, int count,
                const double* beta_f, double* u, double* v, int64_t stride) const {
        const int p = q_ + 1;
        std::vector<SourceSupport> supports(count);
        for (int l = 0; l < count; ++l)
            if (flags[s0 + l] == kScored) supports[l] = support_from(u + l, stride, keep, p, 1 + s0 + l);
        std::vector<Decision> decisions(count);
        decide(t, keep, flags, change, s0, count, beta_f, supports.data(), decisions.data());
        for (int l = 0; l < count; ++l)
            if (flags[s0 + l] == kScored) apply_decision(decisions[l], keep, p, 1 + s0 + l, u + l, v + l, stride);
    }

    // ------------------------------------------------------------ exact relations of the flags
    // The relations behind the flags of histogram_te::design_flags and target_flags: the column at (0 for y_g(t),
    // 1 + j for design column j) in the span of the columns K (p-indexed, without at; their Gram matrix nonsingular,
    // as the drop rule keeps them). For a support S of its coefficients on K (a superset of the support of the exact
    // coefficients), the certificate solves G_SS x = G_S,at exactly, modulo primes whose product exceeds every bound,
    // and checks the normal equations of every row of K and of at itself. When they hold, at = sum_{c in S} x_c d_c
    // exactly (the relation is exact; the equation of row at says that its residual has norm 0), x on S and 0
    // elsewhere are its unique coefficients, and nonzero[c] (p entries) tells whether x_c != 0. False when a residual
    // is not 0 (the relation is not exact, or S misses a column) or G_SS is singular.
    bool relation(const Target& t, const std::vector<int>& K, int at, const std::vector<int>& S,
                  std::vector<char>& nonzero) const {
        const int s = int(S.size());
        nonzero.assign(size_t(q_) + 1, 0);
        double unit = 0.0;                  // log2 of the largest magnitude of the elements used, plus 3 bits
        for (int r : K) {
            unit = std::max(unit, log2_bound(g_wide(t, r, at)));
            for (int c : S) unit = std::max(unit, log2_bound(g_wide(t, r, c)));
        }
        unit = std::max(unit, log2_bound(g_wide(t, at, at)));
        for (int c : S) unit = std::max(unit, log2_bound(g_wide(t, at, c)));
        unit += 3.0;
        // |D|, |N_c| < 2^(s unit); a residual sum_j G_rj N_j - G_r,at D < (s + 1) 2^((s + 1) unit - 3)
        const double residual_bits = (s + 1) * unit + std::log2(double(s + 1)) + 2.0;
        const int m = int(std::ceil(residual_bits / 61.0)) + int(std::ceil(s * unit / 61.0)) + 1;
        const std::vector<Modulus> list = primes(size_t(m));
        std::vector<uint64_t> a(size_t(s) * (s + 1)), num(s);
        double valid_bits = 0.0;
        for (int i = 0; i < m; ++i) {
            const Modulus& P = list[i];
            for (int r = 0; r < s; ++r) {
                for (int c = 0; c < s; ++c) a[size_t(r) * (s + 1) + c] = P.of(g_wide(t, S[r], S[c]));
                a[size_t(r) * (s + 1) + s] = P.of(g_wide(t, S[r], at));
            }
            uint64_t det = P.one;
            bool singular = false;
            for (int c = 0; c < s && !singular; ++c) {
                int pivot = -1;
                for (int r = c; r < s && pivot < 0; ++r)
                    if (a[size_t(r) * (s + 1) + c]) pivot = r;
                if (pivot < 0) {
                    singular = true;
                    break;
                }
                if (pivot != c) {
                    for (int j = 0; j <= s; ++j) std::swap(a[size_t(pivot) * (s + 1) + j], a[size_t(c) * (s + 1) + j]);
                    det = P.sub(0, det);
                }
                const uint64_t piv = a[size_t(c) * (s + 1) + c];
                det = P.mul(det, piv);
                const uint64_t inv = P.inverse(piv);
                for (int j = 0; j <= s; ++j) a[size_t(c) * (s + 1) + j] = P.mul(a[size_t(c) * (s + 1) + j], inv);
                for (int r = 0; r < s; ++r) {
                    if (r == c) continue;
                    const uint64_t f = a[size_t(r) * (s + 1) + c];
                    if (!f) continue;
                    for (int j = 0; j <= s; ++j)
                        a[size_t(r) * (s + 1) + j] = P.sub(a[size_t(r) * (s + 1) + j], P.mul(f, a[size_t(c) * (s + 1) + j]));
                }
            }
            if (singular) continue;                                // D = 0 modulo P: no information from P
            for (int j = 0; j < s; ++j) num[j] = P.mul(a[size_t(j) * (s + 1) + s], det);
            auto residual = [&](int r) {
                uint64_t value = P.sub(0, P.mul(P.of(g_wide(t, r, at)), det));
                for (int j = 0; j < s; ++j) value = P.add(value, P.mul(P.of(g_wide(t, r, S[j])), num[j]));
                return value;
            };
            if (residual(at)) return false;
            for (int r : K)
                if (residual(r)) return false;
            for (int j = 0; j < s; ++j)
                if (num[j]) nonzero[S[j]] = 1;
            valid_bits += 61.0;
        }
        return valid_bits > residual_bits;
    }
    // The exact relations of the design factor (design_flags): for each dropped design column of variance above the
    // floor (original, the diagonal of the factor), the support of its coefficients on the kept columns from the
    // residues of H g modulo the filter primes (a nonzero residue proves a nonzero coefficient), and the certificate of
    // that support when it has at most kMostSupport columns. exact (q + k): 1 at a column whose relation is exact, and
    // 1 at q + i for a TF i with a nonzero exact coefficient in one of them; 0 elsewhere (the float rule decides).
    void design_exact(const int* keep_c, const double* original, unsigned char* exact) const {
        const int n = int(common_.size());
        for (int e = 0; e < q_ + k_; ++e) exact[e] = 0;
        const Target t{gram_, nullptr, nullptr, nullptr};
        std::vector<int> K;
        for (int c : common_) K.push_back(1 + c);
        std::vector<char> support(q_), nonzero;
        std::vector<uint64_t> g(n);
        for (int dep = 0; dep < q_; ++dep) {
            if (keep_c[dep] || !(original[dep] > gaussian_te::kVarianceFloor)) continue;
            bool any = false;
            std::fill(support.begin(), support.end(), 0);
            for (size_t f = 0; f < filter_.size(); ++f) {
                if (!inverse_valid_[f]) continue;
                any = true;
                const Modulus& P = filter_[f];
                const uint64_t* h = inverse_[f].data();
                for (int r = 0; r < n; ++r) g[r] = P.of(gram_[int64_t(dep) * q_ + common_[r]]);
                for (int r = 0; r < n; ++r) {
                    uint64_t value = 0;
                    for (int c = 0; c < n; ++c) value = P.add(value, P.mul(h[size_t(r) * n + c], g[c]));
                    if (value) support[common_[r]] = 1;
                }
            }
            if (!any) continue;
            std::vector<int> S;
            for (int c = 0; c < q_; ++c)
                if (support[c]) S.push_back(1 + c);
            if (int(S.size()) > kMostSupport || !relation(t, K, 1 + dep, S, nonzero)) continue;
            exact[dep] = 1;
            for (int i = 0; i < k_; ++i)
                if (nonzero[1 + i]) exact[q_ + i] = 1;
        }
    }
    // The flags of a target whose y_g(t) the kept columns keep_t (q) of its factor determine (target_flags): theta (q),
    // the float coefficients of y_g(t) on them, give the support (the columns above 2^-30 of the largest magnitude, at
    // most kMostSupport); when its certificate shows the relation exact, flags (k) become the flags base (k, of the
    // design or of the own factor) with kSelf at self, and kUnidentifiable for every scored TF with a nonzero exact
    // coefficient. False (flags unchanged: the float rule of target_flags stands) otherwise.
    bool target_exact(const Target& t, const int* keep_t, const double* theta, const unsigned char* base, int self,
                      unsigned char* flags) const {
        std::vector<int> K;
        double top = 0.0;
        for (int c = 0; c < q_; ++c)
            if (keep_t[c]) {
                K.push_back(1 + c);
                top = std::max(top, std::fabs(theta[c]));
            }
        if (!(top > 0.0) || !std::isfinite(top)) return false;
        std::vector<int> S;
        for (int c = 0; c < q_; ++c)
            if (keep_t[c] && std::fabs(theta[c]) > std::ldexp(top, -30)) S.push_back(1 + c);
        std::vector<char> nonzero;
        if (int(S.size()) > kMostSupport || !relation(t, K, 0, S, nonzero)) return false;
        for (int i = 0; i < k_; ++i) {
            flags[i] = i == self ? kSelf : base[i];
            if (flags[i] == kScored && nonzero[1 + i]) flags[i] = kUnidentifiable;
        }
        return true;
    }

  private:
    // the states of the tests of a tile: 0 undecided, 1 nonzero, 2 zero (source l, column c at l p + c)
    struct Tests {
        int s0, count;
        std::vector<unsigned char> u, v;
    };
    int q_, k_;
    const Wide* gram_;
    std::vector<Modulus> filter_;
    std::vector<int> common_, common_index_;
    std::vector<std::vector<uint64_t>> inverse_;
    std::vector<char> inverse_valid_;
    // the Gauss-Jordan path, one target at a time (p^2 each, shared by the threads)
    mutable std::mutex slow_mutex_;
    mutable std::vector<uint64_t> slow_a_, slow_h_;

    // a^-1 (n x n, row-major) by Gauss-Jordan into out; false when singular modulo P
    static bool invert(const Modulus& P, std::vector<uint64_t>& a, int n, std::vector<uint64_t>& out) {
        out.assign(size_t(n) * n, 0);
        return invert_into(P, a.data(), n, out.data());
    }
    static bool invert_into(const Modulus& P, uint64_t* a, int n, uint64_t* out) {
        for (int64_t e = 0; e < int64_t(n) * n; ++e) out[e] = 0;
        for (int i = 0; i < n; ++i) out[size_t(i) * n + i] = P.one;
        for (int c = 0; c < n; ++c) {
            int pivot = -1;
            for (int r = c; r < n && pivot < 0; ++r)
                if (a[size_t(r) * n + c]) pivot = r;
            if (pivot < 0) return false;
            if (pivot != c)
                for (int j = 0; j < n; ++j) {
                    std::swap(a[size_t(pivot) * n + j], a[size_t(c) * n + j]);
                    std::swap(out[size_t(pivot) * n + j], out[size_t(c) * n + j]);
                }
            const uint64_t scale = P.inverse(a[size_t(c) * n + c]);
            for (int j = 0; j < n; ++j) {
                a[size_t(c) * n + j] = P.mul(a[size_t(c) * n + j], scale);
                out[size_t(c) * n + j] = P.mul(out[size_t(c) * n + j], scale);
            }
            // the other rows (independent of each other: on the threads of PyTorch for a large matrix)
            auto rows = [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    if (r == c) continue;
                    const uint64_t factor = a[size_t(r) * n + c];
                    if (!factor) continue;
                    for (int j = 0; j < n; ++j) {
                        a[size_t(r) * n + j] = P.sub(a[size_t(r) * n + j], P.mul(factor, a[size_t(c) * n + j]));
                        out[size_t(r) * n + j] = P.sub(out[size_t(r) * n + j], P.mul(factor, out[size_t(c) * n + j]));
                    }
                }
            };
            if (n >= 128) histogram_te::parallel_for(0, n, 16, rows);
            else rows(0, n);
        }
        return true;
    }

    // the element (c, d) of G and b over the columns 0 .. p - 1 of the target
    uint64_t gram_of(const Modulus& P, const Target& t, int c, int d) const {
        if (c == 0 && d == 0) return P.of(t.moments[0]);
        if (c == 0) return P.of(t.own[d - 1]);
        if (d == 0) return P.of(t.own[c - 1]);
        return P.of(t.gram[int64_t(d - 1) * q_ + c - 1]);
    }
    uint64_t right_of(const Modulus& P, const Target& t, int c) const {
        return c == 0 ? P.of(t.moments[1]) : P.of(t.future[c - 1]);
    }

    // Gauss-Jordan over the kept columns into the shared buffer (the caller holds slow_mutex_)
    Solution solve_shared(const Modulus& P, const Target& t, const int* keep) const {
        const int p = q_ + 1;
        Solution S;
        std::vector<int> K;
        S.index.assign(p, -1);
        for (int c = 0; c < p; ++c)
            if (keep[c]) {
                S.index[c] = int(K.size());
                K.push_back(c);
            }
        const int n = int(K.size());
        S.n = n;
        uint64_t* a = slow_a_.data();
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c) a[size_t(r) * n + c] = gram_of(P, t, K[r], K[c]);
        if (!invert_into(P, a, n, slow_h_.data())) return S;
        S.h = slow_h_.data();
        S.beta.assign(p, 0);
        for (int r = 0; r < n; ++r) {
            uint64_t value = 0;
            for (int c = 0; c < n; ++c) value = P.add(value, P.mul(S.h[size_t(r) * n + c], right_of(P, t, K[c])));
            S.beta[K[r]] = value;
        }
        S.valid = true;
        return S;
    }
    // Gauss-Jordan and the tests, one target at a time
    void solve_and_apply(const Modulus& P, const Target& t, const int* keep, const std::vector<int>& sources,
                         bool change, Tests& T, std::vector<uint32_t>* zero, const int* enough) const {
        const std::lock_guard<std::mutex> lock(slow_mutex_);
        const Solution S = solve_shared(P, t, keep);
        if (S.valid) apply(P, S, sources, keep, change, T, zero, enough);
    }

    // M' (a, b) over positions of the common set
    uint64_t m_prime(const Modulus& P, const uint64_t* m, const Solution& S, int a, int b) const {
        const int n = int(common_.size()), r = int(S.removed.size());
        uint64_t value = m[size_t(a) * n + b];
        for (int t = 0; t < r; ++t)
            value = P.sub(value, P.mul(S.x[size_t(a) * r + t], m[size_t(S.removed[t]) * n + b]));
        return value;
    }

    // The fast path (filter prime f): the Gram inverse of the common set, the target's removed columns as a Schur
    // complement (X), then its kept columns outside the common set and y_g(t) as a border (O(n^2 |B|)). Invalid when
    // more than kMostRemoved columns are removed or added, or a pivot is 0 modulo the prime.
    Solution solve_fast(size_t f, const Target& t, const int* keep) const {
        Solution S;
        if (!inverse_valid_[f]) return S;
        const Modulus& P = filter_[f];
        const int n = int(common_.size()), p = q_ + 1;
        const uint64_t* m = inverse_[f].data();
        int added = 0;
        for (int j = 0; j < q_; ++j) {
            if (keep[1 + j] && common_index_[j] < 0) ++added;
            if (!keep[1 + j] && common_index_[j] >= 0) S.removed.push_back(common_index_[j]);
        }
        const int r = int(S.removed.size());
        if (r > kMostRemoved || added > kMostRemoved) return S;
        if (r > 0) {                                               // X = M_.R (M_RR)^-1
            std::vector<uint64_t> mrr(size_t(r) * r), inv;
            for (int i = 0; i < r; ++i)
                for (int j = 0; j < r; ++j) mrr[size_t(i) * r + j] = m[size_t(S.removed[i]) * n + S.removed[j]];
            if (!invert(P, mrr, r, inv)) return S;
            S.x.assign(size_t(n) * r, 0);
            for (int a = 0; a < n; ++a)
                for (int j = 0; j < r; ++j) {
                    uint64_t value = 0;
                    for (int i = 0; i < r; ++i)
                        value = P.add(value, P.mul(m[size_t(a) * n + S.removed[i]], inv[size_t(i) * r + j]));
                    S.x[size_t(a) * r + j] = value;
                }
        }
        S.fast = true;
        S.n = n;
        S.beta.assign(p, 0);
        // the border: the kept design columns outside the common set, then y_g(t)
        std::vector<int> border;
        for (int j = 0; j < q_; ++j)
            if (keep[1 + j] && common_index_[j] < 0) border.push_back(1 + j);
        if (keep[0]) border.push_back(0);
        const int rb = int(border.size());
        S.border = rb;
        S.border_of.assign(p, -1);
        for (int i = 0; i < rb; ++i) S.border_of[border[i]] = i;
        std::vector<char> kept(n, 0);
        std::vector<uint64_t> rhs(n, 0);
        for (int j = 0; j < q_; ++j)
            if (keep[1 + j] && common_index_[j] >= 0) {
                kept[common_index_[j]] = 1;
                rhs[common_index_[j]] = P.of(t.future[j]);
            }
        // G_.B over the common positions, W = M' G_.B and z = M' b
        std::vector<uint64_t> g(size_t(n) * rb, 0), z(n, 0);
        for (int i = 0; i < rb; ++i)
            for (int a = 0; a < n; ++a)
                if (kept[a]) g[size_t(a) * rb + i] = P.of(g_wide(t, border[i], 1 + common_[a]));
        S.w.assign(size_t(n) * rb, 0);
        for (int a = 0; a < n; ++a) {
            if (!kept[a]) continue;
            uint64_t vz = 0;
            std::vector<uint64_t> vw(rb, 0);
            for (int b = 0; b < n; ++b) {
                if (!kept[b]) continue;
                const uint64_t mab = m_prime(P, m, S, a, b);
                vz = P.add(vz, P.mul(mab, rhs[b]));
                for (int i = 0; i < rb; ++i) vw[i] = P.add(vw[i], P.mul(mab, g[size_t(b) * rb + i]));
            }
            z[a] = vz;
            for (int i = 0; i < rb; ++i) S.w[size_t(a) * rb + i] = vw[i];
        }
        if (rb > 0) {
            // S = G_BB - G_B. W, its inverse, and beta_B = S^-1 (b_B - W' b)
            std::vector<uint64_t> schur(size_t(rb) * rb), t_b(rb);
            for (int i = 0; i < rb; ++i) {
                uint64_t tb = P.of(b_wide(t, border[i]));
                for (int a = 0; a < n; ++a)
                    if (kept[a]) tb = P.sub(tb, P.mul(g[size_t(a) * rb + i], z[a]));
                t_b[i] = tb;
                for (int k = 0; k < rb; ++k) {
                    uint64_t value = P.of(g_wide(t, border[i], border[k]));
                    for (int a = 0; a < n; ++a)
                        if (kept[a]) value = P.sub(value, P.mul(g[size_t(a) * rb + i], S.w[size_t(a) * rb + k]));
                    schur[size_t(i) * rb + k] = value;
                }
            }
            if (!invert(P, schur, rb, S.s_inverse)) return Solution();
            std::vector<uint64_t> beta_b(rb, 0);
            for (int i = 0; i < rb; ++i)
                for (int k = 0; k < rb; ++k)
                    beta_b[i] = P.add(beta_b[i], P.mul(S.s_inverse[size_t(i) * rb + k], t_b[k]));
            for (int i = 0; i < rb; ++i) S.beta[border[i]] = beta_b[i];
            S.ws.assign(size_t(n) * rb, 0);
            for (int a = 0; a < n; ++a) {
                if (!kept[a]) continue;
                for (int i = 0; i < rb; ++i) {
                    uint64_t value = 0;
                    for (int k = 0; k < rb; ++k)
                        value = P.add(value, P.mul(S.w[size_t(a) * rb + k], S.s_inverse[size_t(k) * rb + i]));
                    S.ws[size_t(a) * rb + i] = value;
                }
                uint64_t correction = 0;
                for (int i = 0; i < rb; ++i)
                    correction = P.add(correction, P.mul(S.w[size_t(a) * rb + i], beta_b[i]));
                z[a] = P.sub(z[a], correction);
            }
        }
        for (int j = 0; j < q_; ++j)
            if (keep[1 + j] && common_index_[j] >= 0) S.beta[1 + j] = z[common_index_[j]];
        S.valid = true;
        return S;
    }

    // H(c, a) of a solution (c, a kept columns of the target)
    uint64_t h_of(const Modulus& P, const Solution& S, const uint64_t* m, int c, int a) const {
        if (!S.fast) return S.h[size_t(S.index[c]) * S.n + S.index[a]];
        const int rb = S.border, bc = S.border_of[c], ba = S.border_of[a];
        if (bc >= 0 && ba >= 0) return S.s_inverse[size_t(bc) * rb + ba];
        if (bc >= 0) return P.sub(0, S.ws[size_t(common_index_[a - 1]) * rb + bc]);
        if (ba >= 0) return P.sub(0, S.ws[size_t(common_index_[c - 1]) * rb + ba]);
        const int ic = common_index_[c - 1], ia = common_index_[a - 1];
        uint64_t value = m_prime(P, m, S, ic, ia);
        for (int i = 0; i < rb; ++i)
            value = P.add(value, P.mul(S.ws[size_t(ic) * rb + i], S.w[size_t(ia) * rb + i]));
        return value;
    }

    // the residues of the tests of the undecided coefficients: a nonzero residue decides nonzero; with `zero` and
    // `enough`, a zero residue counts and a test whose count reaches `enough` is decided zero
    void apply(const Modulus& P, const Solution& S, const std::vector<int>& sources, const int* keep, bool change,
               Tests& T, std::vector<uint32_t>* zero, const int* enough) const {
        const int p = q_ + 1;
        const uint64_t* m = S.fast ? inverse_[size_t(&P - filter_.data())].data() : nullptr;
        for (int l : sources) {
            const int at = 1 + T.s0 + l;
            bool open = false;
            for (int c = 0; c < p && !open; ++c) open = T.u[size_t(l) * p + c] == 0 || T.v[size_t(l) * p + c] == 0;
            if (!open) continue;
            const uint64_t haa = h_of(P, S, m, at, at);
            if (!haa) continue;                       // the prime divides adj(G)_aa: no information
            const uint64_t beta_a = S.beta[at];
            for (int c = 0; c < p; ++c) {
                if (!keep[c] || c == at) continue;
                const size_t id = size_t(l) * p + c;
                if (T.u[id] != 0 && T.v[id] != 0) continue;
                const uint64_t hca = h_of(P, S, m, c, at);
                if (T.u[id] == 0) {
                    if (hca) T.u[id] = 1;
                    else if (zero && ++(*zero)[2 * id] >= uint32_t(*enough)) T.u[id] = 2;
                }
                if (T.v[id] == 0) {
                    const uint64_t beta_c = change && c == 0 ? P.sub(S.beta[0], P.one) : S.beta[c];
                    const uint64_t value = P.sub(P.mul(beta_c, haa), P.mul(beta_a, hca));
                    if (value) T.v[id] = 1;
                    else if (zero && ++(*zero)[2 * id + 1] >= uint32_t(*enough)) T.v[id] = 2;
                }
            }
        }
    }

    // log2 of an upper bound of |x| (x a 192-bit integer)
    static double log2_bound(const Wide& x) {
        const double value = std::fabs(wide_to_double(x, 0));
        return value == 0.0 ? -1e300 : std::log2(value) + 1e-9;
    }

    // ------------------------------------------------------------ certificates
    // the element (r, c) of G over the columns 0 .. p - 1 of the target, and b (r)
    const Wide& g_wide(const Target& t, int r, int c) const {
        if (r == 0 && c == 0) return t.moments[0];
        if (r == 0) return t.own[c - 1];
        if (c == 0) return t.own[r - 1];
        return t.gram[int64_t(c - 1) * q_ + r - 1];
    }
    static const Wide& b_wide(const Target& t, int r) { return r == 0 ? t.moments[1] : t.future[r - 1]; }
    const Wide& rhs_wide(const Target& t, int r, int at) const { return at < 0 ? b_wide(t, r) : g_wide(t, r, at); }

    // the support of a float coefficient vector over the kept columns (other than at): the columns above 2^-30 of its
    // largest magnitude (an exact zero of the float solve is about 1e-17 of it); empty for a zero vector
    static std::vector<int> support_of(const double* coefficients, int64_t stride, const std::vector<int>& K, int at) {
        double top = 0.0;
        for (int c : K)
            if (c != at) top = std::max(top, std::fabs(coefficients[int64_t(c) * stride]));
        std::vector<int> support;
        if (top == 0.0 || !std::isfinite(top)) return support;
        for (int c : K)
            if (c != at && std::fabs(coefficients[int64_t(c) * stride]) > std::ldexp(top, -30)) support.push_back(c);
        return support;
    }

    // The certificate of a support S: the exact solution of G_SS x = r_S (r = b for beta, at < 0; r = G_.at for the
    // prediction of the source at) checked against the normal equations of every kept row: G_(R,S) x = r_R with R = K
    // (without at). When they hold exactly, x on S and 0 elsewhere is the exact solution of the whole system (G_K is
    // nonsingular). Modulo each of m primes: D = det G_SS by elimination, x = G_SS^-1 r_S, N = x D, and the residuals
    // G_rS N - r_r D; the primes number enough that their product exceeds every bound (unit: log2 of the largest
    // magnitude of the elements used, plus 3 bits; |D|, |N| < 2^(|S| unit), a residual < 2^((|S| + 1) unit + 5)).
    Exact certify(const Target& t, const std::vector<int>& K, int at, const std::vector<int>& S, double unit,
                  const std::vector<Modulus>& list) const {
        const int p = q_ + 1, s = int(S.size()), m = int(list.size());
        Exact e;
        e.p = p;
        e.m = m;
        e.moduli = list.data();
        e.log_den = s * unit;
        e.log_num = s * unit;
        e.den.assign(m, 0);
        e.num.assign(size_t(m) * p, 0);
        e.valid.assign(m, 0);
        std::vector<uint64_t> a(size_t(s) * (s + 1));
        double valid_bits = 0.0;
        for (int i = 0; i < m; ++i) {
            const Modulus& P = list[i];
            for (int r = 0; r < s; ++r) {
                for (int c = 0; c < s; ++c) a[size_t(r) * (s + 1) + c] = P.of(g_wide(t, S[r], S[c]));
                a[size_t(r) * (s + 1) + s] = P.of(rhs_wide(t, S[r], at));
            }
            // elimination with the determinant (row swaps change its sign)
            uint64_t det = P.one;
            bool singular = false;
            for (int c = 0; c < s && !singular; ++c) {
                int pivot = -1;
                for (int r = c; r < s && pivot < 0; ++r)
                    if (a[size_t(r) * (s + 1) + c]) pivot = r;
                if (pivot < 0) {
                    singular = true;
                    break;
                }
                if (pivot != c) {
                    for (int j = 0; j <= s; ++j) std::swap(a[size_t(pivot) * (s + 1) + j], a[size_t(c) * (s + 1) + j]);
                    det = P.sub(0, det);
                }
                const uint64_t piv = a[size_t(c) * (s + 1) + c];
                det = P.mul(det, piv);
                const uint64_t inv = P.inverse(piv);
                for (int j = 0; j <= s; ++j) a[size_t(c) * (s + 1) + j] = P.mul(a[size_t(c) * (s + 1) + j], inv);
                for (int r = 0; r < s; ++r) {
                    if (r == c) continue;
                    const uint64_t f = a[size_t(r) * (s + 1) + c];
                    if (!f) continue;
                    for (int j = 0; j <= s; ++j)
                        a[size_t(r) * (s + 1) + j] = P.sub(a[size_t(r) * (s + 1) + j], P.mul(f, a[size_t(c) * (s + 1) + j]));
                }
            }
            if (singular) continue;                                // D = 0 modulo P: no information from P
            e.valid[i] = 1;
            e.den[i] = det;
            for (int j = 0; j < s; ++j) e.num[size_t(i) * p + S[j]] = P.mul(a[size_t(j) * (s + 1) + s], det);
            for (int r : K) {
                if (r == at) continue;
                uint64_t value = P.sub(0, P.mul(P.of(rhs_wide(t, r, at)), det));
                for (int j = 0; j < s; ++j)
                    value = P.add(value, P.mul(P.of(g_wide(t, r, S[j])), e.num[size_t(i) * p + S[j]]));
                if (value) return Exact();                         // a residual is not 0: the support is not exact
            }
            valid_bits += 61.0;
        }
        e.ok = valid_bits > (s + 1) * unit + 6.0;
        return e;
    }

    // N / D of one coefficient: theta_c (prediction of the source) or beta_c - [minus_one] D
    static Combined single(const Exact& x, int c, bool minus_one) {
        Combined v;
        v.moduli = x.moduli;
        v.n.resize(x.m);
        v.d = x.den;
        v.valid = x.valid;
        for (int i = 0; i < x.m; ++i) {
            const uint64_t n = x.num[size_t(i) * x.p + c];
            v.n[i] = minus_one ? x.moduli[i].sub(n, x.den[i]) : n;
        }
        v.log_n = std::max(x.log_num, x.log_den) + 1.0;
        v.log_d = x.log_den;
        return v;
    }
    // v_c = beta_c + beta_at theta_c - [minus_one] as N / D (beta_at exactly 0: beta_c - [minus_one])
    static Combined combine(const Exact& beta, const Exact& theta, int c, int at, bool beta_at_zero, bool minus_one) {
        if (beta_at_zero) return single(beta, c, minus_one);
        Combined v;
        const int m = std::min(beta.m, theta.m);
        const Modulus* list = beta.moduli;
        v.moduli = list;
        v.n.resize(m);
        v.d.resize(m);
        v.valid.resize(m);
        for (int i = 0; i < m; ++i) {
            const Modulus& P = list[i];
            v.valid[i] = beta.valid[i] && theta.valid[i];
            const uint64_t nb = beta.num[size_t(i) * beta.p + c], nba = beta.num[size_t(i) * beta.p + at];
            const uint64_t nt = theta.num[size_t(i) * theta.p + c];
            const uint64_t d = P.mul(beta.den[i], theta.den[i]);
            uint64_t n = P.add(P.mul(nb, theta.den[i]), P.mul(nba, nt));
            if (minus_one) n = P.sub(n, d);
            v.n[i] = n;
            v.d[i] = d;
        }
        v.log_n = std::max(beta.log_num + theta.log_den, std::max(beta.log_num + theta.log_num,
                                                                  beta.log_den + theta.log_den)) + 2.0;
        v.log_d = beta.log_den + theta.log_den;
        return v;
    }
    // 2 when N = 0 exactly (residues 0 modulo valid primes whose product exceeds the bound of |N|), 1 when N != 0 (a
    // nonzero residue); 3 when moreover the float value has a dyadic neighbor r with 31 significant bits and
    // N - r D = 0 exactly (the value becomes r). 0 when the primes do not decide (never with the primes of the
    // certificates).
    static int settle(const Combined& v, double& value) {
        const int m = int(v.n.size());
        const Modulus* list = v.moduli;
        double bits = 0.0;
        bool zero = true;
        for (int i = 0; i < m; ++i) {
            if (!v.valid[i]) continue;
            bits += 61.0;
            if (v.n[i]) zero = false;
        }
        if (zero) return bits > v.log_n + 1.0 ? 2 : 0;
        if (value == 0.0 || !std::isfinite(value)) return 1;
        const int e = std::ilogb(value);
        const int64_t mantissa = std::llrint(std::ldexp(value, 30 - e));
        const int exponent = e - 30;
        if (exponent > 200 || exponent < -200) return 1;
        const double test_bits = std::max(v.log_n + std::max(0, -exponent), 32.0 + std::max(0, exponent) + v.log_d) + 2.0;
        if (bits <= test_bits) return 1;
        for (int i = 0; i < m; ++i) {
            if (!v.valid[i]) continue;
            const Modulus& P = list[i];
            const uint64_t r = mantissa < 0 ? P.sub(0, P.of(uint64_t(-mantissa))) : P.of(uint64_t(mantissa));
            uint64_t two = P.one, base = P.of(2);
            for (int b = std::abs(exponent); b > 0; b >>= 1, base = P.mul(base, base))
                if (b & 1) two = P.mul(two, base);
            const uint64_t lhs = exponent >= 0 ? v.n[i] : P.mul(v.n[i], two);
            const uint64_t rhs = exponent >= 0 ? P.mul(P.mul(r, two), v.d[i]) : P.mul(r, v.d[i]);
            if (lhs != rhs) return 1;
        }
        value = std::ldexp(double(mantissa), exponent);
        return 3;
    }

    // The candidates (and the tests that no filter prime could decide) of a target: residues modulo the primes below
    // 2^62 in turn, by Gauss-Jordan, until each test is nonzero modulo one prime or zero modulo primes whose product
    // exceeds the Hadamard bound of its integer. A test that no prime decides (G or the Gram matrix without the source
    // singular) keeps its float coefficient.
    void confirm(const Target& t, const int* keep, bool change, const std::vector<int>& sources, Tests& T) const {
        const int p = q_ + 1;
        std::vector<int> K;
        for (int c = 0; c < p; ++c)
            if (keep[c]) K.push_back(c);
        // the Hadamard bound: sum of log2 of the column norms of G and log2 of the norm of b (upper bounds)
        double log_columns = 0.0, b_squares = 0.0;
        std::vector<double> logs;
        for (int l : K) {
            double squares = 0.0, top = -1e300;
            logs.clear();
            for (int c : K) {
                const Wide& x = c == 0 && l == 0 ? t.moments[0] : c == 0 ? t.own[l - 1] : l == 0 ? t.own[c - 1]
                              : t.gram[int64_t(l - 1) * q_ + c - 1];
                logs.push_back(log2_bound(x));
                top = std::max(top, logs.back());
            }
            for (double v : logs) squares += std::exp2(2.0 * (v - top));
            log_columns += std::max(0.0, top + 0.5 * std::log2(squares) + 1e-9);
        }
        double b_top = -1e300;
        logs.clear();
        for (int c : K) {
            logs.push_back(log2_bound(c == 0 ? t.moments[1] : t.future[c - 1]));
            b_top = std::max(b_top, logs.back());
        }
        for (double v : logs) b_squares += std::exp2(2.0 * (v - b_top));
        const double log_b = b_top < -1e299 ? 0.0 : std::max(0.0, b_top + 0.5 * std::log2(b_squares) + 1e-9);
        const double bound = log_b + 2.0 + 2.0 * log_columns + 1.0;       // log2 of (2 |b| + 1) prod^2, with slack
        const int enough = int(std::floor(bound / 61.0)) + 1;             // primes above 2^61 with a product above it
        const int most = enough + int(std::ceil(2.0 * log_columns / 61.0)) + 2;
        const std::vector<Modulus> list = primes(size_t(most));
        std::vector<uint32_t> zero(2 * T.u.size(), 0);
        for (int f = 0; f < most; ++f) {
            bool open = false;
            for (int l : sources)
                for (int c = 0; c < p && !open; ++c) open = T.u[size_t(l) * p + c] == 0 || T.v[size_t(l) * p + c] == 0;
            if (!open) break;
            solve_and_apply(list[f], t, keep, sources, change, T, &zero, &enough);
        }
        for (int l : sources)
            for (int c = 0; c < p; ++c) {
                if (T.u[size_t(l) * p + c] == 0) T.u[size_t(l) * p + c] = 1;
                if (T.v[size_t(l) * p + c] == 0) T.v[size_t(l) * p + c] = 1;
            }
    }
};

}  // namespace zero
}  // namespace histogram_te
